//! Target-independent lowering from Zig AIR (post-legalize) to ZestSSA IR.
//!
//! M7 full coverage:
//! - Scalars (bool/u1, unsigned u2..u64, signed i8/i16/i32/i64, f32/f64, enums, error sets,
//!   pointers, ptr-like optionals, optional error sets, packed structs/unions <= 64b)
//! - Slices (`[]T` and `?[]T`) lowered directly to scalar `(ptr, len)` SSA pairs
//! - 128-bit integers (`u128`/`i128`) lowered to `(lo: i64, hi: i64)` SSA pairs (with 1-inst `mul_hi_u`)
//! - Aggregates (structs, tuples, non-packed tagged/bare/extern unions, arrays, non-ptr optionals,
//!   non-void error unions) lowered to memory slots (`.mem`), automatically scalarized by M5 SROA+mem2reg
//! - Full `.auto` (`zigcc`) ABI: `sret`, register-pair slices, `<= 8B` GP reg aggregates,
//!   incoming/outgoing stack args (`arg_addr`/`call_arg_addr`), `call_indirect`, `call_ret2`,
//!   `ret_ptr`, `ret_load`, and `any_error_tracing` (`r9` preservation)
//! - Structured control flow (`block`, `loop`, `br`, `repeat`, `cond_br`, `switch_br` incl. signed ranges,
//!   `loop_switch_br`/`switch_dispatch`, `try`/`try_cold`/`try_ptr`/`try_ptr_cold`, `dbg_inline_block`,
//!   `ret`, `ret_safe`, `ret_load`, `trap`, `unreach`)
//! - UAV & recursive constant pointers, `aggregate_init`, `union_init`, `set_union_tag`, `get_union_tag`,
//!   `agg_field_val`, `memcpy`, `memset`/`memset_safe`, `select`, overflow/saturating arithmetic
//!
//! Any remaining unsupported AIR tag or type returns `error.Unsupported` cleanly so the caller
//! falls back per-function to the existing backend with zero side effects.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const InternPool = @import("../InternPool.zig");
const Type = @import("../Type.zig");
const Value = @import("../Value.zig");
const Zcu = @import("../Zcu.zig");
const ZestCommon = @import("../zest_common.zig");
const codegen = @import("../codegen.zig");
const x86_64_abi = @import("../codegen/x86_64/abi.zig");

const ir = @import("ir.zig");
const a64_target = @import("arch/aarch64/target.zig");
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

pub const LowerOptions = struct {
    any_error_tracing: bool = false,
    has_avx2: bool = false,
    /// When true, lowers a `spirv64-vulkan` `callconv(.spirv_kernel)` entry point:
    /// permits `.global`/`.physical_storage_buffer` pointers, tracks `.push_constant`
    /// struct byte offsets as `gpu_push_const`, and lowers GPU work-item builtins and `.exp`.
    is_spirv_kernel: bool = false,
    why_out: ?*?[]const u8 = null,
};

const LoweredVal = union(enum) {
    none,
    void,
    scalar: InstId,
    slice: struct { ptr: InstId, len: InstId },
    pair128: struct { lo: InstId, hi: InstId },
    mem: struct { ptr: InstId, ty: Type },
    /// Lane-mask SIMD vector for `@Vector(N, bool)` produced by `cmp_vector`.
    /// Each lane of width `elem` in `mask` is all-1s (`true`) or all-0s (`false`),
    /// logically negated when `inverted == true` so `a != b` needs zero extra ops
    /// beyond `vcmp(.eq)`. Never stored directly as a bit-packed bool vector.
    vec_mask: struct {
        mask: InstId,
        sty: ScalarType,
        elem: ir.VecElem,
        len: u32,
        inverted: bool,
    },
    /// Bit-packed `@Vector(N, bool)` or `@Vector(N, u1)` (`1 <= N <= 64`) stored in the low
    /// `len` bits of an `.i64` SSA value (upper bits `len..64` guaranteed zero).
    vec_bits: struct {
        bits: InstId,
        len: u8,
    },
    /// Pointer into the SPIR-V `push_constant` root block at a statically known byte offset.
    /// Materialized directly as `gpu_push_const(byte_off)` on `.load` so no dummy pointer SSA
    /// value enters ZestSSA (preserving `.grid_uniform` provenance and clean GVN/LICM).
    push_const_ptr: u32,
    /// Pointer into a SPIR-V `Workgroup` (`addrspace(.shared)`) array slot.
    /// Preserves `gpu_shared_ptr` provenance across `ptr_cast`/`ptr_elem_ptr`/`ptr_add` so
    /// loads and stores always tag `flags.addr_space = .shared` and emit `OpAccessChain`.
    shared_ptr: struct {
        slot: ir.SlotId,
        ptr: InstId,
    },
};

const BlockTarget = struct {
    cont_bb: BlockId,
    result_kind: ResultKind,
    result_val: LoweredVal,
    result_ty: Type,
    has_incoming: bool = false,
};

const ResultKind = enum {
    void,
    scalar,
    slice,
    pair128,
    mem,
    vec_mask,
    vec_bits,
};

const RetAbi = enum {
    none,
    scalar,
    slice,
    /// Non-scalar aggregate with `abiSize <= 8` passed in 1 GP reg (`rax` / `x0`).
    gp_agg,
    /// AArch64 AAPCS64 `.auto` `double_integer` (128-bit int or 9..16B non-HFA aggregate)
    /// returned in two GP regs (`x0:x1`).
    gp_pair,
    /// AArch64 `.auto` 1-element HFA/HVA (e.g. `crypto.aes.armcrypto.Block` or `BlockVec(1)`)
    /// returned in a single FP/SIMD register (`v0`).
    fp_single,
    /// AArch64 2-element HFA/HVA (e.g. `Complex(f128)`, `Modf(f64)`, `BlockVec(2)`)
    /// returned in two consecutive FP/SIMD registers (`v0, v1`).
    fp_pair,
    /// Non-slice GP-class type with `abiSize > 8` (or `> 16` on AArch64) returned via
    /// hidden `sret_ptr` (`param_gpr[0]` on x86_64, `x8` on AArch64).
    sret,
};

const LowerCtx = struct {
    gpa: Allocator,
    pt: Zcu.PerThread,
    zcu: *Zcu,
    ip: *const InternPool,
    air: *const Air,
    func: *Func,
    target: TargetConfig,
    any_error_tracing: bool,
    has_avx2: bool,
    /// True iff lowering a `spirv64-vulkan` compute kernel (`callconv(.spirv_kernel)`).
    is_spirv_kernel: bool = false,
    /// Single `addrspace(.push_constant)` extern nav permitted per SPIR-V kernel; any second
    /// distinct nav is rejected so two push-constant blocks can never alias to byte offset 0.
    push_const_nav: ?InternPool.Nav.Index = null,
    /// Maps each `addrspace(.shared)` global array nav to its deduplicated `GpuSharedSlot` index
    /// so repeated references (direct, constant-indexed, dynamic-indexed) alias one SPIR-V `Variable`.
    shared_nav_slots: std.AutoHashMapUnmanaged(InternPool.Nav.Index, ir.SlotId) = .empty,
    /// True iff the current function uses `.aarch64_aapcs_darwin` C calling convention.
    is_darwin_aapcs64: bool = false,
    /// True iff the owning module is compiled in `.debug` or `.safe` mode (for backend-side
    /// safety checks when `Sema` did not emit them, e.g. non-exhaustive `@tagName` on AArch64).
    is_safe_mode: bool = false,
    why_out: ?*?[]const u8,

    /// Lowered value for each `Air.Inst.Index`.
    vals: []LoweredVal,
    /// Active AIR `.block`/`.dbg_inline_block` -> continuation `BlockId` + result.
    blocks: std.AutoHashMapUnmanaged(Air.Inst.Index, BlockTarget) = .empty,
    /// Active AIR `.loop` -> loop header `BlockId`.
    loops: std.AutoHashMapUnmanaged(Air.Inst.Index, BlockId) = .empty,
    /// Active AIR `.loop_switch_br` -> header `BlockId` (with 1 discriminant block param).
    loop_switches: std.AutoHashMapUnmanaged(Air.Inst.Index, BlockId) = .empty,

    /// Return ABI metadata for the current function.
    fn_ret_ty: Type,
    fn_ret_abi: RetAbi,
    sret_ptr: InstId = .none,

    /// Running ABI counters for incoming `.arg` instructions.
    arg_gp_left: usize,
    arg_fp_left: usize,
    /// Positional slot index (`0..3` in registers, `4+` on stack) for `.win64` incoming args.
    win64_arg_slot: usize = 0,
    arg_stack_off: u32 = 0,

    cur_bb: BlockId,
    terminated: bool = false,

    fn deinit(self: *LowerCtx) void {
        self.gpa.free(self.vals);
        self.blocks.deinit(self.gpa);
        self.loops.deinit(self.gpa);
        self.loop_switches.deinit(self.gpa);
        self.shared_nav_slots.deinit(self.gpa);
    }

    fn fail(self: *const LowerCtx, reason: []const u8) LowerError {
        if (self.why_out) |out| {
            if (out.* == null) out.* = reason;
        }
        return error.Unsupported;
    }

    fn ptrIntTy(self: *const LowerCtx) ScalarType {
        return self.target.ptrIntType();
    }

    fn errIntTy(self: *const LowerCtx) ?ScalarType {
        const bits = Type.anyerror.intInfo(self.zcu).bits;
        return switch (bits) {
            8 => .i8,
            16 => .i16,
            32 => .i32,
            64 => .i64,
            else => null,
        };
    }

    fn intTyForBytes(n: u64) ?ScalarType {
        return switch (n) {
            1 => .i8,
            2 => .i16,
            3, 4 => .i32,
            5, 6, 7, 8 => .i64,
            else => null,
        };
    }

    fn exactIntTyForBytes(n: u64) ?ScalarType {
        return switch (n) {
            1 => .i8,
            2 => .i16,
            4 => .i32,
            8 => .i64,
            else => null,
        };
    }

    /// Returns true iff `ty` is a non-slice, non-packed pointer in the `push_constant` address space.
    fn isPushConstPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        return info.flags.size != .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            info.flags.address_space == .push_constant;
    }

    /// Returns true iff `ty` is a non-slice, non-packed pointer in the `shared` (Workgroup) address space.
    fn isSharedPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        return info.flags.size != .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            info.flags.address_space == .shared;
    }

    /// Returns the underlying scalar element byte size for a `shared` pointer target
    /// (unwrapping single-level arrays), or `null` if unsupported in `Workgroup` memory.
    fn sharedScalarByteSize(self: *const LowerCtx, ptr_ty: Type) ?u64 {
        const zcu = self.zcu;
        if (!self.isSharedPtr(ptr_ty)) return null;
        var elem_ty = ptr_ty.childType(zcu);
        if (elem_ty.zigTypeTag(zcu) == .array) {
            elem_ty = elem_ty.childType(zcu);
        }
        const sty = self.mapScalarType(elem_ty) orelse return null;
        return switch (sty) {
            .i8, .i16, .i32, .i64, .f32, .f64 => sty.byteSize(self.target),
            else => null,
        };
    }

    /// Returns true iff `ty` is a GPU global-memory pointer (`.global` or `.physical_storage_buffer`)
    /// valid when lowering a `spirv64-vulkan` compute kernel.
    fn isGlobalGpuPtr(self: *const LowerCtx, ty: Type) bool {
        if (!self.is_spirv_kernel) return false;
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        return info.flags.size != .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            (info.flags.address_space == .global or info.flags.address_space == .physical_storage_buffer);
    }

    fn isSupportedScalarPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        const as_ok = info.flags.address_space == .generic or
            (self.is_spirv_kernel and (info.flags.address_space == .global or info.flags.address_space == .physical_storage_buffer));
        return info.flags.size != .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            as_ok;
    }

    fn isSupportedPackedPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        if (info.flags.size == .slice or info.flags.vector_index != .none or info.flags.address_space != .generic) {
            return false;
        }
        return switch (info.packed_offset.host_size) {
            1, 2, 4, 8 => true,
            3, 5, 6, 7, 9...16 => self.zcu.getTarget().cpu.arch.endian() == .little and !ty.isVolatilePtr(zcu),
            else => false,
        };
    }

    fn isZeroBitOffsetPackedPtr(self: *const LowerCtx, ty: Type) bool {
        if (!self.isSupportedPackedPtr(ty)) return false;
        return ty.ptrInfo(self.zcu).packed_offset.bit_offset == 0;
    }

    /// Returns true iff `ty` is a compile-time-indexed vector element pointer produced by
    /// `elemPtrVector` (`info.flags.vector_index != .none`, where `packed_offset.host_size`
    /// stores the vector length and `bit_offset == 0`). Accepts byte-aligned scalar elements
    /// and little-endian bit-packed odd-width unsigned integer vectors fitting in `<= 64` bits.
    fn isVectorElemPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        if (info.flags.size != .one or info.flags.vector_index == .none or info.flags.address_space != .generic) {
            return false;
        }
        if (info.packed_offset.bit_offset != 0) return false;
        const elem_idx: u64 = @backingInt(info.flags.vector_index);
        if (elem_idx >= info.packed_offset.host_size) return false;
        const elem_ty = ty.childType(zcu);
        const elem_sty = self.mapScalarType(elem_ty) orelse return false;
        if (elem_sty == .void or elem_sty.isVector() or elem_sty == .i128) return false;
        const abi_bytes = elem_ty.abiSize(zcu);
        if (abi_bytes == 0) return false;
        if (abi_bytes * 8 == elem_ty.bitSize(zcu)) {
            return std.math.cast(i32, elem_idx * abi_bytes) != null;
        }
        // Little-endian bit-packed vector (`bool`/`u1` or odd-width unsigned int such as `@Vector(3, u10)`).
        const elem_bits = self.packedVecElemBits(elem_ty) orelse return false;
        const total_bits = @as(u64, info.packed_offset.host_size) * elem_bits;
        return packedStoreStyForBits(total_bits) != null;
    }

    /// Returns the lane bit width for a little-endian bit-packed vector element
    /// (`bool`/`u1` -> 1, or odd-width unsigned int `u2..u63` -> `bits`).
    fn packedVecElemBits(self: *const LowerCtx, elem_ty: Type) ?u16 {
        if (self.target.endian != .little) return null;
        if (elem_ty.zigTypeTag(self.zcu) == .bool) return 1;
        if (elem_ty.zigTypeTag(self.zcu) == .int) {
            const info = elem_ty.intInfo(self.zcu);
            if (info.signedness == .unsigned and info.bits == 1) return 1;
        }
        return self.oddUnsignedBits(elem_ty);
    }

    fn packedStoreStyForBits(total_bits: u64) ?ScalarType {
        if (total_bits == 0 or total_bits > 64) return null;
        if (total_bits <= 8) return .i8;
        if (total_bits <= 16) return .i16;
        if (total_bits <= 32) return .i32;
        return .i64;
    }

    /// Maximum single stack allocation / memory-value size allowed during AIR lowering.
    /// AArch64 `frame_layout.zig` supports up to 16 MiB frames; keep an 8 MiB per-slot ceiling
    /// there while preserving x86_64's 256 KiB ceiling.
    fn maxStackAllocSize(self: *const LowerCtx) u64 {
        return if (self.isAarch64()) 8 * 1024 * 1024 else 262144;
    }

    /// Returns true iff `ty` is a little-endian byte-aligned wide integer (`> 128` bits,
    /// multiple of 64 bits, e.g. `u256`, `u384`, `u512`) lowered as a `.mem` array of 64-bit limbs.
    fn isWideMemInt(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (self.target.endian != .little) return false;
        if (ty.zigTypeTag(zcu) != .int) return false;
        const bits = ty.intInfo(zcu).bits;
        if (bits <= 128 or bits % 64 != 0) return false;
        const bytes: u64 = @as(u64, bits) / 8;
        return bytes == ty.abiSize(zcu) and bytes <= self.maxStackAllocSize();
    }

    /// Returns vector length `1..64` iff `ty` is `@Vector(N, bool)` or `@Vector(N, u1)`.
    fn isBoolOrU1Vec(self: *const LowerCtx, ty: Type) ?u8 {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .vector) return null;
        const len = ty.vectorLen(zcu);
        if (len == 0 or len > 64) return null;
        const child = ty.childType(zcu);
        const ok = switch (child.zigTypeTag(zcu)) {
            .bool => true,
            .int => child.intInfo(zcu).signedness == .unsigned and child.intInfo(zcu).bits == 1,
            else => false,
        };
        return if (ok) @intCast(len) else null;
    }

    fn vecBitsMask(len: u8) u64 {
        return if (len == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(len)) - 1;
    }

    /// Returns layout info for a little-endian bit-packed odd-width unsigned integer vector
    /// fitting in `<= 64` total bits (e.g. `@Vector(3, u10)` in `http.Client.parseInt3`).
    fn packedIntVecInfo(self: *const LowerCtx, ty: Type) ?struct {
        len: usize,
        elem_ty: Type,
        elem_sty: ScalarType,
        elem_bits: u16,
        store_sty: ScalarType,
    } {
        const zcu = self.zcu;
        if (self.target.endian != .little) return null;
        if (ty.zigTypeTag(zcu) != .vector) return null;
        if (self.mapVectorType(ty) != null) return null;
        const len: usize = @intCast(ty.vectorLen(zcu));
        if (len == 0 or len > 64) return null;
        const elem_ty = ty.childType(zcu);
        const ob = self.oddUnsignedBits(elem_ty) orelse return null;
        const elem_sty = self.mapScalarType(elem_ty) orelse return null;
        if (!elem_sty.isInt() or elem_sty == .i1) return null;
        const total_bits: u64 = @as(u64, len) * ob;
        const store_sty = packedStoreStyForBits(total_bits) orelse return null;
        if (ty.abiSize(zcu) != store_sty.byteSize(self.target)) return null;
        return .{
            .len = len,
            .elem_ty = elem_ty,
            .elem_sty = elem_sty,
            .elem_bits = ob,
            .store_sty = store_sty,
        };
    }

    fn isScalarPtrLike(self: *const LowerCtx, ty: Type) bool {
        return self.isSupportedScalarPtr(ty) or self.isSupportedPtrLikeOptional(ty) or self.isZeroBitOffsetPackedPtr(ty);
    }

    /// Maps a Zig `@Vector` type to a single native SSA vector register type (`.v128`, or `.v256`
    /// only when the target supports 256-bit SIMD via `self.has_avx2`). On targets without 256-bit
    /// vectors (such as AArch64 NEON or x86_64 without AVX2), 32-byte vectors return `null` so
    /// they route through `wideIntVecInfo` (`.mem` slot + 16-byte `.v128` chunks) rather than
    /// emitting `.v256` instructions that backend isel must reject.
    fn mapVectorType(self: *const LowerCtx, ty: Type) ?struct { sty: ScalarType, elem: ir.VecElem } {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .vector) return null;
        const len = ty.vectorLen(zcu);
        if (len == 0) return null;
        const elem_ty = ty.childType(zcu);
        const elem: ir.VecElem = switch (elem_ty.zigTypeTag(zcu)) {
            .int => switch (elem_ty.intInfo(zcu).bits) {
                8 => .i8,
                16 => .i16,
                32 => .i32,
                64 => .i64,
                else => return null,
            },
            else => return null,
        };
        const total_bytes = len * elem.byteSize();
        const sty: ScalarType = switch (total_bytes) {
            16 => .v128,
            32 => if (self.has_avx2) .v256 else return null,
            else => return null,
        };
        return .{ .sty = sty, .elem = elem };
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

    fn isSliceLikeOptional(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .optional) return false;
        if (!ty.optionalReprIsPayload(zcu)) return false;
        return self.isSliceType(ty.optionalChild(zcu));
    }

    fn isSliceRep(self: *const LowerCtx, ty: Type) bool {
        return self.isSliceType(ty) or self.isSliceLikeOptional(ty);
    }

    fn isSupportedPtrLikeOptional(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (!ty.isPtrLikeOptional(zcu)) return false;
        if (ty.zigTypeTag(zcu) == .pointer) return self.isSupportedScalarPtr(ty);
        return self.isSupportedScalarPtr(ty.optionalChild(zcu));
    }

    fn isErrSetOptional(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .optional) return false;
        if (!ty.optionalReprIsPayload(zcu)) return false;
        return ty.optionalChild(zcu).zigTypeTag(zcu) == .error_set;
    }

    /// Returns the bit width (`65..128`) if `ty` is a wide integer/enum lowered as a `(lo, hi)` `i64` pair.
    /// For `65..127`-bit integers (including `u65` from `std.math.ceilPowerOfTwoPromote`, `i96`/`u96`,
    /// and `packed struct`/`packed union` types such as `compiler_rt.f80.Repr` / `f128.Repr`),
    /// `hi` is kept canonically sign- or zero-extended from its low `bits - 64` bits so comparisons,
    /// bitwise ops, shifts, and wrapping/checked add/sub share the exact 128-bit logic.
    fn pairIntBits(self: *const LowerCtx, ty: Type) ?u16 {
        const zcu = self.zcu;
        const bits: u16 = switch (ty.zigTypeTag(zcu)) {
            .int => ty.intInfo(zcu).bits,
            .@"enum" => Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type).intInfo(zcu).bits,
            .@"struct", .@"union" => if (ty.containerLayout(zcu) == .@"packed")
                ty.backingIntType(zcu).intInfo(zcu).bits
            else
                return null,
            else => return null,
        };
        return if (bits >= 65 and bits <= 128) bits else null;
    }

    fn is128Int(self: *const LowerCtx, ty: Type) bool {
        return self.pairIntBits(ty) != null;
    }

    /// Canonicalizes the upper `i64` lane of a `65..127`-bit integer pair to its valid
    /// `bits - 64` low bits (zero-extended for unsigned, sign-extended for signed).
    /// No-op for 128-bit integers; uses `trunc.i32` + `sext/zext.i64` for 96-bit.
    fn canonPairHi(self: *LowerCtx, hi: InstId, bits: u16, signed: bool) LowerError!InstId {
        if (bits == 128) return hi;
        if (bits == 96) {
            const h32 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i32, .{ .un = .{ .a = hi } });
            return self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
        }
        if (bits == 80) {
            const h16 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = hi } });
            return self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = h16 } });
        }
        std.debug.assert(bits > 64 and bits < 128);
        const hi_bits: u6 = @intCast(bits - 64);
        if (!signed) {
            const mask: u64 = (@as(u64, 1) << hi_bits) - 1;
            const m_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, mask);
            return self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = m_c } });
        }
        const sh: u64 = 64 - @as(u64, hi_bits);
        const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, sh);
        const tmp = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = hi, .b = sh_c } });
        return self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = tmp, .b = sh_c } });
    }

    /// Returns true for `f16` on AArch64, where `h0..h7` occupy bits `0..15` of `v0..v7`
    /// and memory/bitcast representations are bit-identical to `u16`.
    fn isA64F16(self: *const LowerCtx, ty: Type) bool {
        return self.isAarch64() and ty.zigTypeTag(self.zcu) == .float and ty.floatBits(self.zcu.getTarget()) == 16;
    }

    /// Returns true for `f80` on AArch64, which `Select.zig` lowers as `u80` in an
    /// even-aligned GP register pair (`x0:x1` etc.) with 10 significant bytes in memory.
    fn isA64F80(self: *const LowerCtx, ty: Type) bool {
        return self.isAarch64() and ty.zigTypeTag(self.zcu) == .float and ty.floatBits(self.zcu.getTarget()) == 80;
    }

    /// Returns true for `f128` on AArch64, where `q0..q7` occupy `v0..v7` and memory/bitcast
    /// representations are bit-identical to `pair128` (`u128`).
    fn isA64F128(self: *const LowerCtx, ty: Type) bool {
        return self.isAarch64() and ty.zigTypeTag(self.zcu) == .float and ty.floatBits(self.zcu.getTarget()) == 128;
    }

    /// Unpacks an AArch64 `f16` incoming FP register param (`v0..v7`) into an `i16` scalar
    /// via `vextract(.i16, lane=0)` (`umov wD, vN.h[0]`).
    fn emitUnpackA64F16Param(self: *LowerCtx) LowerError!InstId {
        const vp = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .v128);
        return self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
            .vextract = .{ .a = vp, .elem = .i16, .lane = 0 },
        });
    }

    /// Unpacks an AArch64 `f128` incoming FP register param (`v0..v7`) into a `(lo, hi)` `i64`
    /// pair via `vextract(.i64, lane=0/1)` (`umov xD, vN.d[lane]`).
    fn emitUnpackA64F128Param(self: *LowerCtx) LowerError!LoweredVal {
        const vp = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .v128);
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
            .vextract = .{ .a = vp, .elem = .i64, .lane = 0 },
        });
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
            .vextract = .{ .a = vp, .elem = .i64, .lane = 1 },
        });
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }

    /// Packs an `i16` bit-pattern scalar into `v0` (`h0`) as `.v128` for an AArch64 `f16` return.
    fn emitPackA64F16Ret(self: *LowerCtx, val: InstId) LowerError!InstId {
        return self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
            .vsplat = .{ .a = val, .elem = .i16 },
        });
    }

    /// Packs a `(lo, hi)` `i64` pair into `v0` (`q0`) as `.v128` for an AArch64 `f128` return.
    fn emitPackA64F128Ret(self: *LowerCtx, lo: InstId, hi: InstId) LowerError!InstId {
        const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
            .vsplat = .{ .a = lo, .elem = .i64 },
        });
        return self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
            .vinsert = .{ .vec = v0, .val = hi, .elem = .i64, .lane = 1 },
        });
    }

    /// Returns the bit width of an integer/enum/packed-struct type if it is an odd-width unsigned
    /// integer (`2..63` bits not equal to 8/16/32/64) that requires masking on wrapping ops.
    fn oddUnsignedBits(self: *const LowerCtx, ty: Type) ?u16 {
        const zcu = self.zcu;
        const int_ty: Type = switch (ty.zigTypeTag(zcu)) {
            .int => ty,
            .@"enum" => Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type),
            .@"struct", .@"union" => if (ty.containerLayout(zcu) == .@"packed")
                ty.backingIntType(zcu)
            else
                return null,
            else => return null,
        };
        const info = int_ty.intInfo(zcu);
        if (info.signedness != .unsigned) return null;
        return switch (info.bits) {
            2...7, 9...15, 17...31, 33...63 => info.bits,
            else => null,
        };
    }

    /// Returns the bit width of an integer/enum/packed-struct type if it is an odd-width signed
    /// integer (`1..63` bits not equal to 8/16/32/64) that requires sign-extension to its container.
    /// Signed `i1` lives sign-extended (`0x00` / `0xff`) in `.i8`, unlike unsigned `bool`/`u1`.
    fn oddSignedBits(self: *const LowerCtx, ty: Type) ?u16 {
        const zcu = self.zcu;
        const int_ty: Type = switch (ty.zigTypeTag(zcu)) {
            .int => ty,
            .@"enum" => Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type),
            .@"struct", .@"union" => if (ty.containerLayout(zcu) == .@"packed")
                ty.backingIntType(zcu)
            else
                return null,
            else => return null,
        };
        const info = int_ty.intInfo(zcu);
        if (info.signedness != .signed) return null;
        return switch (info.bits) {
            1...7, 9...15, 17...31, 33...63 => info.bits,
            else => null,
        };
    }

    /// Maps Zig scalar types (including odd-width ints `u2..u63` and `i1..i63`, enums, error sets,
    /// `E!void`, ptr-like optionals, optional error sets, and `<= 64`-bit packed structs/unions)
    /// to a ZestSSA `ScalarType`. Returns `null` for slices, 128-bit ints, vectors, and `.mem` aggregates.
    fn mapScalarType(self: *const LowerCtx, ty: Type) ?ScalarType {
        const zcu = self.zcu;
        if (!ty.hasRuntimeBits(zcu)) return .void;
        return switch (ty.zigTypeTag(zcu)) {
            .bool => .i1,
            .int => blk: {
                const info = ty.intInfo(zcu);
                break :blk switch (info.bits) {
                    // Signed 1-bit `i1` is stored sign-extended (0x00 / 0xff) in `.i8`, unlike `bool`/`u1`.
                    1 => if (info.signedness == .unsigned) .i1 else .i8,
                    8 => .i8,
                    16 => .i16,
                    32 => .i32,
                    64 => .i64,
                    else => if (info.bits >= 2 and info.bits <= 63)
                        if (info.bits <= 8)
                            .i8
                        else if (info.bits <= 16)
                            .i16
                        else if (info.bits <= 32)
                            .i32
                        else
                            .i64
                    else
                        null,
                };
            },
            .@"enum" => self.mapScalarType(Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type)),
            .error_set => self.errIntTy(),
            .error_union => if (!ty.errorUnionPayload(zcu).hasRuntimeBits(zcu)) self.errIntTy() else null,
            .float => switch (ty.floatBits(zcu.getTarget())) {
                32 => .f32,
                64 => .f64,
                else => null,
            },
            .pointer => if (self.isSupportedScalarPtr(ty) or self.isSupportedPackedPtr(ty) or self.isVectorElemPtr(ty)) .ptr else null,
            .vector => if (self.mapVectorType(ty)) |v| v.sty else null,
            .optional => if (self.isSupportedPtrLikeOptional(ty))
                .ptr
            else if (self.isErrSetOptional(ty))
                self.errIntTy()
            else
                null,
            .@"struct", .@"union" => if (ty.containerLayout(zcu) == .@"packed")
                self.mapScalarType(ty.backingIntType(zcu))
            else
                null,
            else => null,
        };
    }

    fn isSupportedMemType(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (!ty.hasRuntimeBits(zcu)) return false;
        if (ty.isVector(zcu)) return false;
        if (ty.abiSize(zcu) == 0 or ty.abiSize(zcu) > self.maxStackAllocSize()) return false;
        return switch (ty.zigTypeTag(zcu)) {
            .@"struct", .@"union" => ty.containerLayout(zcu) != .@"packed",
            .array => true,
            .optional => !ty.optionalReprIsPayload(zcu),
            .error_union => ty.errorUnionPayload(zcu).hasRuntimeBits(zcu),
            .int => self.isWideMemInt(ty),
            else => false,
        };
    }

    fn isAarch64(self: *const LowerCtx) bool {
        return self.zcu.getTarget().cpu.arch == .aarch64;
    }

    /// Recursively detects any floating-point or SIMD vector element inside `ty`
    /// (including nested structs, unions, arrays like `[2]f32`, and `@Vector(2, f32)`),
    /// matching `codegen/aarch64/Select.zig:CallAbiIterator.homogeneousAggregateBaseType`
    /// so HFAs/HVAs are never misclassified as GP `gp_agg`.
    fn containsFloatOrVector(ty: Type, zcu: *Zcu, depth: u8) bool {
        if (depth >= 16) return true; // Conservative bailout on deep nesting.
        if (!ty.hasRuntimeBits(zcu)) return false;
        return switch (ty.zigTypeTag(zcu)) {
            .float, .vector => true,
            .array => containsFloatOrVector(ty.childType(zcu), zcu, depth + 1),
            .@"struct" => {
                if (ty.containerLayout(zcu) == .@"packed") return false;
                const count = ty.structFieldCount(zcu);
                for (0..count) |fi| {
                    if (containsFloatOrVector(ty.fieldType(fi, zcu), zcu, depth + 1)) return true;
                }
                return false;
            },
            .@"union" => {
                if (ty.containerLayout(zcu) == .@"packed") return false;
                const ip = &zcu.intern_pool;
                const loaded = zcu.typeToUnion(ty) orelse return true;
                for (loaded.field_types.get(ip)) |ft| {
                    if (containsFloatOrVector(Type.fromInterned(ft), zcu, depth + 1)) return true;
                }
                return false;
            },
            else => false,
        };
    }

    /// Mirrors `Select.zig`'s `CallAbiIterator.homogeneousAggregateBaseType` verbatim
    /// (including `mergeHfaField`'s handling of leading non-float fields at
    /// `Select.zig:12413-12424`) so ZestSSA and upstream `Select.zig` never disagree on
    /// GP vs FP register placement across call boundaries.
    fn aarch64HfaBaseType(zcu: *Zcu, initial_ty: InternPool.Index) ?a64_target.HfaBase {
        const ip = &zcu.intern_pool;
        var ty = initial_ty;
        return type_key: switch (ip.indexToKey(ty)) {
            .array_type => |array_type| {
                ty = array_type.child;
                continue :type_key ip.indexToKey(ty);
            },
            .vector_type => switch (Type.fromInterned(ty).abiSize(zcu)) {
                8 => .vector64,
                16 => .vector128,
                else => null,
            },
            .simple_type => |simple_type| switch (simple_type) {
                .f16 => .half,
                .f32 => .single,
                .f64 => .double,
                .f128 => .quad,
                .c_longdouble => switch (zcu.getTarget().cTypeBitSize(.longdouble).?) {
                    64 => .double,
                    80 => null,
                    128 => .quad,
                    else => null,
                },
                else => null,
            },
            .struct_type => blk: {
                const loaded = ip.loadStructType(ty);
                if (loaded.layout == .@"packed") break :blk null;
                var common: ?a64_target.HfaBase = null;
                for (0.., loaded.field_types.get(ip)) |fi, ft| {
                    if (loaded.field_is_comptime_bits.get(ip, fi)) continue;
                    if (loaded.field_aligns.getOrNone(ip, fi) != .none) break :blk null;
                    if (!Type.fromInterned(ft).hasRuntimeBits(zcu)) continue;
                    const fdt = aarch64HfaBaseType(zcu, ft);
                    if (!a64_target.mergeHfaField(&common, fdt)) break :blk null;
                }
                break :blk common;
            },
            .tuple_type => |tuple_type| blk: {
                var common: ?a64_target.HfaBase = null;
                for (tuple_type.values.get(ip), tuple_type.types.get(ip)) |fv, ft| {
                    if (fv != .none) continue;
                    const fdt = aarch64HfaBaseType(zcu, ft);
                    if (!a64_target.mergeHfaField(&common, fdt)) break :blk null;
                }
                break :blk common;
            },
            else => null,
        };
    }

    /// Returns true if `ty` is classified as an AArch64 HFA/HVA (`v0..v3`) by
    /// `Select.zig`'s `CallAbiIterator` (and must therefore fall back).
    /// Non-HFA mixed-float structs (e.g. `math.frexp.Frexp(f64) = struct { significand: f64,
    /// exponent: i32 }`) return false so they classify as `.gp_agg` / `.gp_pair` / `.sret`.
    /// For Zig `.auto`, `Select.zig:12375` (`homogeneousAggregateBaseType`) never treats
    /// unions as HFAs, so they return false. Under real AAPCS64 C ABI (`is_c_abi`),
    /// `extern union` types containing floats or vectors stay fail-closed because a
    /// homogeneous float/vector `extern union` is an HFA/HVA passed/returned in `v0..v3`.
    fn isAarch64Hfa(self: *const LowerCtx, ty: Type, is_c_abi: bool) bool {
        const zcu = self.zcu;
        if (!ty.hasRuntimeBits(zcu)) return false;
        return switch (ty.zigTypeTag(zcu)) {
            .@"struct" => blk: {
                if (ty.containerLayout(zcu) == .@"packed") break :blk false;
                const fdt = aarch64HfaBaseType(zcu, ty.toIntern());
                break :blk a64_target.isHfaFromBase(ty.abiSize(zcu), fdt);
            },
            .@"union" => is_c_abi and ty.containerLayout(zcu) == .@"extern" and containsFloatOrVector(ty, zcu, 0),
            // Under Zig `.auto`, `Select.zig`'s `CallAbiIterator` never treats top-level
            // `.array_type` as an HFA/HVA (`1..8B` -> GP, `9..16B` -> GP pair, `>16B` -> indirect).
            // Nested arrays inside structs (like `BlockVec(N)`) are still inspected recursively
            // by `aarch64HfaBaseType`. Under C ABI (`is_c_abi`), keep float/vector arrays fail-closed.
            .array => is_c_abi and containsFloatOrVector(ty, zcu, 0),
            .float, .vector => true,
            else => false,
        };
    }

    /// Returns true if `ty` is an AArch64 2-element `f128` HFA (e.g. `Complex(f128)`),
    /// which AAPCS64 passes and returns in two consecutive Q registers (`v0, v1`).
    fn isAarch64F128PairHfa(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (!self.isAarch64()) return false;
        if (!ty.hasRuntimeBits(zcu)) return false;
        if (ty.abiSize(zcu) != 32) return false;
        const ip = self.ip;
        const intern = ty.toIntern();
        return switch (ip.indexToKey(intern)) {
            .struct_type => blk: {
                const loaded = ip.loadStructType(intern);
                if (loaded.layout == .@"packed") break :blk false;
                if (aarch64HfaBaseType(zcu, intern) != .quad) break :blk false;
                var rt_fields: usize = 0;
                for (0.., loaded.field_types.get(ip)) |fi, ft| {
                    if (loaded.field_is_comptime_bits.get(ip, fi)) continue;
                    const fty = Type.fromInterned(ft);
                    if (!fty.hasRuntimeBits(zcu)) continue;
                    if (!self.isA64F128(fty)) break :blk false;
                    rt_fields += 1;
                }
                break :blk rt_fields == 2;
            },
            else => false,
        };
    }

    const A64FloatHfa = struct {
        base: a64_target.HfaBase,
        elem_bytes: u64,
        count: u8,
    };

    /// Strict recursive base-type classifier for `.auto` AArch64 `f16`/`f32`/`f64`/`f128` HFAs.
    /// Unlike `aarch64HfaBaseType` (which mirrors `Select.zig`'s leading-non-float quirk
    /// to fail closed safely), this returns `null` on ANY non-float runtime field so
    /// mixed structs like `{ i32, f64 }`, `f80` aggregates, packed structs,
    /// custom-aligned fields, and unions stay fail-closed.
    fn aarch64StrictFloatHfaBase(zcu: *Zcu, initial_ty: InternPool.Index, depth: u8) ?a64_target.HfaBase {
        if (depth >= 16) return null;
        const ip = &zcu.intern_pool;
        var ty = initial_ty;
        return type_key: switch (ip.indexToKey(ty)) {
            .array_type => |array_type| {
                if (array_type.len == 0 or array_type.len > 4) return null;
                ty = array_type.child;
                continue :type_key ip.indexToKey(ty);
            },
            .simple_type => |simple_type| switch (simple_type) {
                .f16 => .half,
                .f32 => .single,
                .f64 => .double,
                .f128 => .quad,
                .c_longdouble => switch (zcu.getTarget().cTypeBitSize(.longdouble).?) {
                    64 => .double,
                    128 => .quad,
                    else => null,
                },
                else => null,
            },
            .struct_type => blk: {
                const loaded = ip.loadStructType(ty);
                if (loaded.layout == .@"packed") break :blk null;
                var common: ?a64_target.HfaBase = null;
                for (0.., loaded.field_types.get(ip)) |fi, ft| {
                    if (loaded.field_is_comptime_bits.get(ip, fi)) continue;
                    if (loaded.field_aligns.getOrNone(ip, fi) != .none) break :blk null;
                    if (!Type.fromInterned(ft).hasRuntimeBits(zcu)) continue;
                    const fdt = aarch64StrictFloatHfaBase(zcu, ft, depth + 1) orelse break :blk null;
                    if (common == null) common = fdt else if (fdt != common) break :blk null;
                }
                break :blk common;
            },
            .tuple_type => |tuple_type| blk: {
                var common: ?a64_target.HfaBase = null;
                for (tuple_type.values.get(ip), tuple_type.types.get(ip)) |fv, ft| {
                    if (fv != .none) continue;
                    // Match `Select.zig:12416-12425` (`homogeneousTupleBaseType`): tuples do NOT
                    // skip zero-bit fields, so `struct { f64, void }` is NOT an HFA.
                    const fdt = aarch64StrictFloatHfaBase(zcu, ft, depth + 1) orelse break :blk null;
                    if (common == null) common = fdt else if (fdt != common) break :blk null;
                }
                break :blk common;
            },
            else => null,
        };
    }

    /// Classifies a non-packed AArch64 `.auto` 1..4-element `f16`/`f32`/`f64`/`f128` HFA
    /// (e.g. `struct { f16 }`, `struct { f128 }`, `[2]f64`, `[3]f32`, `struct { x: f64, y: f64 }`)
    /// whose ABI size is exactly `count * elem_bytes`.
    fn a64FloatHfa(self: *const LowerCtx, ty: Type) ?A64FloatHfa {
        const zcu = self.zcu;
        if (!self.isAarch64() or !ty.hasRuntimeBits(zcu)) return null;
        const tag = ty.zigTypeTag(zcu);
        if (tag != .array and tag != .@"struct") return null;
        if (tag == .@"struct" and ty.containerLayout(zcu) == .@"packed") return null;
        const base = aarch64StrictFloatHfaBase(zcu, ty.toIntern(), 0) orelse return null;
        const elem_bytes: u64 = switch (base) {
            .half => 2,
            .single => 4,
            .double => 8,
            .quad => 16,
            else => return null,
        };
        const abi_size = ty.abiSize(zcu);
        if (abi_size == 0 or abi_size % elem_bytes != 0) return null;
        const count = abi_size / elem_bytes;
        if (count < 1 or count > 4) return null;
        return .{ .base = base, .elem_bytes = elem_bytes, .count = @intCast(count) };
    }

    /// Classifies a non-packed AArch64 `.auto` 1..4-element HFA/HVA using
    /// `Select.zig`'s exact `CallAbiIterator` rules (`Select.zig:12182-12194`,
    /// `12232-12240`, `12375-12425`), including `mergeHfaField`'s leading-non-float
    /// behavior (e.g. `struct { Type.Formatter, f128 }` -> 2x `.quad` in `v0, v1`)
    /// and `.vector64`/`.vector128` HVAs.
    ///
    /// ONLY valid for Zig `.auto` calling convention (never C ABI `is_c_abi`),
    /// where upstream `Select.zig` splits the aggregate into `count` consecutive
    /// `elem_bytes`-wide vector register parts (`v0..v7`) via `CallAbiIterator.vectors`.
    fn a64AutoHfa(self: *const LowerCtx, ty: Type) ?A64FloatHfa {
        if (self.a64FloatHfa(ty)) |hfa| return hfa;
        const zcu = self.zcu;
        if (!self.isAarch64() or !ty.hasRuntimeBits(zcu)) return null;
        if (ty.zigTypeTag(zcu) != .@"struct") return null;
        if (ty.containerLayout(zcu) == .@"packed") return null;
        const base = aarch64HfaBaseType(zcu, ty.toIntern()) orelse return null;
        const elem_bytes: u64 = @as(u64, 1) << base.log2Size();
        const abi_size = ty.abiSize(zcu);
        if (abi_size == 0 or abi_size % elem_bytes != 0) return null;
        const count = abi_size / elem_bytes;
        if (count < 1 or count > 4) return null;
        return .{ .base = base, .elem_bytes = elem_bytes, .count = @intCast(count) };
    }

    /// Returns scalar type and element byte stride for a 2-element AArch64 float HFA
    /// (`f16`, `f32`, `f64`, or `f128` pairs such as `Complex(f16)`, `Modf(f64)`, or
    /// `Complex(f128)`), returned in `v0, v1`. `f16` elements are carried as `.v128`
    /// (`vsplat(.i16)` / `vextract(.i16, 0)`) matching Ph49's `f16` HFA arg convention.
    fn a64FloatHfaPair(self: *const LowerCtx, ty: Type) ?struct { sty: ScalarType, elem_bytes: i32 } {
        const hfa = self.a64FloatHfa(ty) orelse return null;
        if (hfa.count != 2) return null;
        const sty: ScalarType = switch (hfa.base) {
            .half => .v128,
            .single => .f32,
            .double => .f64,
            .quad => .v128,
            else => return null,
        };
        return .{ .sty = sty, .elem_bytes = @intCast(hfa.elem_bytes) };
    }

    /// Returns layout info for a non-power-of-two/wide integer `@Vector` (such as
    /// `@Vector(6, usize)` in `Target.Cpu.Feature.Set`) that does not fit in a single
    /// `v128`/`v256` register and is instead stored in a `.mem` stack slot and scalarized.
    fn wideIntVecInfo(self: *const LowerCtx, ty: Type) ?struct { len: usize, elem_ty: Type, elem_sty: ScalarType, elem_bytes: u64 } {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .vector) return null;
        if (self.mapVectorType(ty) != null) return null;
        const len: usize = @intCast(ty.vectorLen(zcu));
        if (len == 0 or len > 64) return null;
        const elem_ty = ty.childType(zcu);
        if (elem_ty.zigTypeTag(zcu) != .int) return null;
        if (self.oddUnsignedBits(elem_ty) != null or self.oddSignedBits(elem_ty) != null) return null;
        const elem_sty = self.mapScalarType(elem_ty) orelse return null;
        if (!elem_sty.isInt() or elem_sty == .i1) return null;
        const elem_bytes = elem_ty.abiSize(zcu);
        if (elem_bytes == 0 or elem_bytes * len > ty.abiSize(zcu)) return null;
        return .{ .len = len, .elem_ty = elem_ty, .elem_sty = elem_sty, .elem_bytes = elem_bytes };
    }

    /// Darwin ARM64 C ABI (`.aarch64_aapcs_darwin`) requires callers to sign/zero-extend
    /// `< 32`-bit integer/bool register arguments and callees to extend `< 32`-bit returns
    /// to 32 bits. Return true if `ty` is a `< 32`-bit non-float scalar requiring extension.
    fn isSub32IntScalar(self: *const LowerCtx, ty: Type) bool {
        if (ty.zigTypeTag(self.zcu) == .float) return false;
        return ty.abiSize(self.zcu) < 4;
    }

    /// Extends a sub-32-bit non-float scalar value to `.i32` per Darwin AAPCS64
    /// (`sext` for signed integers/enums, `zext` for unsigned/bool/error_set;
    /// odd-width unsigned values are masked first so garbage upper bits never leak).
    fn extendDarwinSub32(self: *LowerCtx, val_id: InstId, ty: Type) LowerError!InstId {
        const sty = self.mapScalarType(ty) orelse return self.fail("darwin_sub32_ty");
        if (sty == .i32 or sty == .i64 or sty == .ptr or sty.isFloat() or sty.isVector() or sty == .void) {
            return val_id;
        }
        const canon = try self.canonOddIfNeeded(val_id, ty, sty);
        const op: ir.Opcode = if (self.isSignedIntType(ty)) .sext else .zext;
        return self.func.appendInst(self.gpa, self.cur_bb, op, .i32, .{ .un = .{ .a = canon } });
    }

    /// Returns per-register scalar type, element byte stride, and register count (1 or 2)
    /// for an AArch64 HFA/HVA returned in `v0` (`.fp_single`) or `v0, v1` (`.fp_pair`).
    /// Under Zig `.auto` (`!is_c_abi`), covers 1- and 2-element float/vector HVAs such as
    /// `crypto.aes.armcrypto.Block` (`struct { repr: @Vector(2, u64) }`), `BlockVec(1)`,
    /// and `BlockVec(2)`, matching `Select.zig`'s `CallAbiIterator.vectors`.
    fn a64HfaRetInfo(self: *const LowerCtx, ty: Type, is_c_abi: bool) ?struct { sty: ScalarType, elem_bytes: i32, count: u8 } {
        if (self.a64FloatHfaPair(ty)) |hp| {
            return .{ .sty = hp.sty, .elem_bytes = hp.elem_bytes, .count = 2 };
        }
        if (is_c_abi) return null;
        const hfa = self.a64AutoHfa(ty) orelse return null;
        if (hfa.count != 1 and hfa.count != 2) return null;
        const sty: ScalarType = switch (hfa.base) {
            .half => .v128,
            .single => .f32,
            .double, .vector64 => .f64,
            .quad, .vector128 => .v128,
        };
        return .{ .sty = sty, .elem_bytes = @intCast(hfa.elem_bytes), .count = hfa.count };
    }

    const SysVIntAggClass = enum {
        /// 1..8 bytes, single INTEGER eightbyte (`rdi..r9` or 8B stack slot, returns in `%rax`).
        one_gp,
        /// 9..16 bytes, two INTEGER eightbytes (2 GP regs iff `gp_left >= 2` else 16B stack slot
        /// leaving `gp_left` unchanged; returns in `%rax` + `%rdx`).
        two_gp,
    };

    /// Recursively verifies that every runtime leaf of `ty` placed at `base_off` satisfies
    /// AMD64 SysV ABI §3.2.3 pure-INTEGER classification with natural alignment and no
    /// eightbyte-boundary crossing (failing closed on floats, vectors, unaligned fields,
    /// slices, error unions, non-payload optionals, `.auto` aggregates, and >64-bit ints).
    fn sysVIntFieldsOk(self: *const LowerCtx, ty: Type, base_off: u64, depth: u8) bool {
        if (depth > 16) return false;
        const zcu = self.zcu;
        if (!ty.hasRuntimeBits(zcu)) return true;
        const sz = ty.abiSize(zcu);
        const nat_al = ty.abiAlignment(zcu).toByteUnits() orelse return false;
        if (nat_al == 0 or (base_off % nat_al) != 0) return false;

        return switch (ty.zigTypeTag(zcu)) {
            .bool, .@"enum", .error_set => sz >= 1 and sz <= 8 and (base_off / 8) == ((base_off + sz - 1) / 8),
            .pointer => ty.ptrSize(zcu) != .slice and sz >= 1 and sz <= 8 and (base_off / 8) == ((base_off + sz - 1) / 8),
            .int => ty.intInfo(zcu).bits <= 64 and sz >= 1 and sz <= 8 and (base_off / 8) == ((base_off + sz - 1) / 8),
            .optional => if (ty.optionalReprIsPayload(zcu))
                self.sysVIntFieldsOk(ty.optionalChild(zcu), base_off, depth + 1)
            else
                false,
            .@"struct" => switch (ty.containerLayout(zcu)) {
                .@"packed" => sz >= 1 and sz <= 8 and (base_off / 8) == ((base_off + sz - 1) / 8),
                .@"extern" => blk_s: {
                    const count = ty.structFieldCount(zcu);
                    for (0..count) |fi| {
                        if (ty.structFieldIsComptime(fi, zcu)) continue;
                        const ft = ty.fieldType(fi, zcu);
                        if (!ft.hasRuntimeBits(zcu)) continue;
                        const foff = base_off + ty.structFieldOffset(fi, zcu);
                        if (!self.sysVIntFieldsOk(ft, foff, depth + 1)) break :blk_s false;
                    }
                    break :blk_s true;
                },
                .auto => false,
            },
            .@"union" => switch (ty.containerLayout(zcu)) {
                .@"packed" => sz >= 1 and sz <= 8 and (base_off / 8) == ((base_off + sz - 1) / 8),
                .@"extern" => blk_u: {
                    const loaded = zcu.typeToUnion(ty) orelse break :blk_u false;
                    for (loaded.field_types.get(self.ip)) |ft| {
                        if (!self.sysVIntFieldsOk(.fromInterned(ft), base_off, depth + 1)) break :blk_u false;
                    }
                    break :blk_u true;
                },
                .auto => false,
            },
            .array => blk_a: {
                if (ty.sentinel(zcu) != null) break :blk_a false;
                const elem_ty = ty.childType(zcu);
                const elem_sz = elem_ty.abiSize(zcu);
                const len = ty.arrayLen(zcu);
                if (len > 16) break :blk_a false;
                for (0..@intCast(len)) |i| {
                    if (!self.sysVIntFieldsOk(elem_ty, base_off + @as(u64, i) * elem_sz, depth + 1)) break :blk_a false;
                }
                break :blk_a true;
            },
            else => false,
        };
    }

    /// Classifies a `1..16`-byte x86_64 SysV C-ABI aggregate whose every eightbyte is purely
    /// `INTEGER` (cross-checked against `codegen/x86_64/abi.zig:classifySystemV`).
    /// Returns `null` (fail closed to fallback) for any float/SSE/X87/MEMORY/unaligned/complex type.
    fn classifySysVIntAgg(self: *const LowerCtx, ty: Type, ctx: x86_64_abi.Context) ?SysVIntAggClass {
        const zcu = self.zcu;
        if (zcu.getTarget().cpu.arch != .x86_64) return null;
        if (!self.isSupportedMemType(ty)) return null;
        if (self.mapScalarType(ty) != null or self.isSliceRep(ty)) return null;
        switch (ty.zigTypeTag(zcu)) {
            .@"struct", .@"union" => if (ty.containerLayout(zcu) != .@"extern") return null,
            .array => {},
            else => return null,
        }
        const abi_size = ty.abiSize(zcu);
        if (abi_size == 0 or abi_size > 16) return null;
        if (!self.sysVIntFieldsOk(ty, 0, 0)) return null;

        const classes = x86_64_abi.classifySystemV(ty, zcu, zcu.getTarget(), ctx);
        if (abi_size <= 8) {
            if (classes[0] == .integer and classes[1] == .none) return .one_gp;
            return null;
        }
        if (classes[0] == .integer and classes[1] == .integer and classes[2] == .none) return .two_gp;
        return null;
    }

    fn classifyRetAbi(self: *const LowerCtx, ret_ty: Type, is_c_abi: bool, is_sysv_c_abi: bool) ?RetAbi {
        const zcu = self.zcu;
        if (!ret_ty.hasRuntimeBits(zcu)) return .none;
        if (ret_ty.isVector(zcu)) {
            if (self.isAarch64() and self.mapVectorType(ret_ty) != null and ret_ty.abiSize(zcu) == 16) return .scalar;
            return null;
        }
        if (ret_ty.zigTypeTag(zcu) == .float) {
            if (self.isA64F16(ret_ty) or self.isA64F128(ret_ty)) return .scalar;
            if (self.isA64F80(ret_ty)) return .gp_pair;
            return if (self.mapScalarType(ret_ty) != null) .scalar else null;
        }
        if (self.isSliceRep(ret_ty)) return .slice;
        if (self.mapScalarType(ret_ty) != null) return .scalar;
        const abi_size = ret_ty.abiSize(zcu);
        if (self.is128Int(ret_ty)) return if (self.isAarch64()) .gp_pair else .sret;
        if (!self.isSupportedMemType(ret_ty)) return null;
        if (self.isAarch64()) {
            // AArch64 HFAs/HVAs return in `v0..v3`; handle 1-element (`.fp_single` in `v0`)
            // and 2-element (`.fp_pair` in `v0, v1`) HFAs/HVAs directly, and defer 3/4-element
            // HFAs/HVAs to `Select.zig`.
            if (self.isAarch64Hfa(ret_ty, is_c_abi)) {
                if (self.a64HfaRetInfo(ret_ty, is_c_abi)) |hi| {
                    return if (hi.count == 1) .fp_single else .fp_pair;
                }
                return null;
            }
            if (abi_size <= self.target.ptrBytes()) return .gp_agg;
            if (abi_size <= self.target.ptrBytes() * 2) return .gp_pair;
            // Non-HFA >16B aggregate returns indirectly via `x8` (`sret`).
            return .sret;
        }
        if (is_sysv_c_abi) {
            if (self.classifySysVIntAgg(ret_ty, .ret)) |sysv_cls| {
                return switch (sysv_cls) {
                    .one_gp => .gp_agg,
                    .two_gp => .gp_pair,
                };
            }
        }
        if (abi_size <= self.target.ptrBytes()) return .gp_agg;
        return .sret;
    }

    /// Returns true if `ty` has signed integer semantics: signed integers, signed-backed
    /// enums, or packed structs/unions with an explicit signed backing integer (e.g.
    /// `packed union(i32)`). Keeping this aligned with `mapScalarType` ensures `intConstBits`
    /// extracts negative `.bitpack` constants via `toSignedInt` rather than `toUnsignedInt`.
    fn isSignedIntType(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        return switch (ty.zigTypeTag(zcu)) {
            .int => ty.intInfo(zcu).signedness == .signed,
            .@"enum" => Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type).intInfo(zcu).signedness == .signed,
            .@"struct", .@"union" => if (ty.containerLayout(zcu) == .@"packed")
                ty.backingIntType(zcu).intInfo(zcu).signedness == .signed
            else
                false,
            else => false,
        };
    }

    fn maskOddIfNeeded(self: *LowerCtx, id: InstId, ty: Type, sty: ScalarType) LowerError!InstId {
        const odd_bits = self.oddUnsignedBits(ty) orelse return id;
        const mask: u64 = (@as(u64, 1) << @intCast(odd_bits)) - 1;
        const m_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, mask);
        return self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = id, .b = m_c } });
    }

    /// Sign-extends an odd-width signed integer (`i2..i63` non-power-of-two) from its logical
    /// bit width to its enclosing container `ScalarType` via `(x << shift) >>s shift`.
    fn sextOddIfNeeded(self: *LowerCtx, id: InstId, ty: Type, sty: ScalarType) LowerError!InstId {
        const odd_bits = self.oddSignedBits(ty) orelse return id;
        const sty_bits = sty.bitSize(self.target);
        const shift_amt: u64 = sty_bits - odd_bits;
        if (shift_amt == 0) return id;
        const sh = try self.func.addIconst(self.gpa, self.cur_bb, sty, shift_amt);
        const shl_v = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = id, .b = sh } });
        return self.func.appendInst(self.gpa, self.cur_bb, .shr_s, sty, .{ .bin = .{ .a = shl_v, .b = sh } });
    }

    /// Canonicalizes odd-width integer values inside their enclosing container register:
    /// zero-masks unsigned widths and sign-extends signed widths.
    fn canonOddIfNeeded(self: *LowerCtx, id: InstId, ty: Type, sty: ScalarType) LowerError!InstId {
        if (self.oddUnsignedBits(ty) != null) return self.maskOddIfNeeded(id, ty, sty);
        if (self.oddSignedBits(ty) != null) return self.sextOddIfNeeded(id, ty, sty);
        return id;
    }

    fn intConstBits(self: *const LowerCtx, val: Value, ty: Type, sty: ScalarType) LowerError!u64 {
        const zcu = self.zcu;
        const bits_width = sty.bitSize(self.target);
        if (bits_width > 64) return self.fail("int_const_gt64");
        if (ty.zigTypeTag(zcu) == .error_set) {
            const err_name = val.getErrorName(zcu).unwrap() orelse return self.fail("err_const_noname");
            return try self.pt.getErrorValue(err_name);
        }
        if (ty.zigTypeTag(zcu) == .error_union) {
            // `E!void`
            const eu = self.ip.indexToKey(val.toIntern()).error_union;
            return switch (eu.val) {
                .payload => 0,
                .err_name => |err_name| try self.pt.getErrorValue(err_name),
            };
        }
        const raw_val = switch (self.ip.indexToKey(val.toIntern())) {
            .enum_tag => val.backingInt(zcu),
            .bitpack => |bp| Value.fromInterned(bp.backing_int_val),
            else => val,
        };
        if (raw_val.isUndef(zcu)) return self.fail("int_const_undef");
        const raw: u64 = if (self.isSignedIntType(ty))
            @bitCast(raw_val.toSignedInt(zcu))
        else
            raw_val.toUnsignedInt(zcu);
        const eff_bits: u16 = self.oddUnsignedBits(ty) orelse bits_width;
        const mask: u64 = if (eff_bits == 64)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(eff_bits)) - 1;
        return raw & mask;
    }

    /// Builds `MemFlags` for a `spirv64-vulkan` `addrspace(.shared)` pointer.
    fn memFlagsForSharedPtr(self: *const LowerCtx, ptr_ty: Type) LowerError!MemFlags {
        const zcu = self.zcu;
        if (!self.isSharedPtr(ptr_ty)) return self.fail("mem_flags_shared_ptr");
        const align_bytes: u64 = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
        if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
            return self.fail("mem_flags_align");
        }
        var flags = MemFlags.fromAlign(@intCast(align_bytes));
        flags.is_volatile = ptr_ty.isVolatilePtr(zcu);
        flags.addr_space = .shared;
        return flags;
    }

    fn memFlagsForPtr(self: *const LowerCtx, ptr_ty: Type) LowerError!MemFlags {
        const zcu = self.zcu;
        if (!self.isSupportedScalarPtr(ptr_ty) and !self.isSliceType(ptr_ty)) return self.fail("mem_flags_ptr");
        const align_bytes: u64 = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
        if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
            return self.fail("mem_flags_align");
        }
        var flags = MemFlags.fromAlign(@intCast(align_bytes));
        flags.is_volatile = ptr_ty.isVolatilePtr(zcu);
        if (self.isGlobalGpuPtr(ptr_ty)) flags.addr_space = .global;
        return flags;
    }

    fn memFlagsForAlign(align_bytes_in: u64, is_volatile: bool) MemFlags {
        const clamped: u64 = @min(@max(align_bytes_in, 1), 32768);
        const pow2: u32 = if (std.math.isPowerOfTwo(clamped)) @intCast(clamped) else 1;
        var flags = MemFlags.fromAlign(pow2);
        flags.is_volatile = is_volatile;
        return flags;
    }

    fn subFlags(base: MemFlags, off: u64) MemFlags {
        const eff_align: u64 = if (off == 0)
            base.alignment()
        else
            @min(@as(u64, base.alignment()), @as(u64, 1) << @intCast(@ctz(off)));
        var flags = memFlagsForAlign(eff_align, base.is_volatile);
        flags.addr_space = base.addr_space;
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
            .i1 => self.func.addIconst(self.gpa, self.cur_bb, .i1, 0),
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
            .v128, .v256 => blk: {
                const c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xaaaa_aaaa_aaaa_aaaa);
                break :blk self.func.appendInst(self.gpa, self.cur_bb, .vsplat, sty, .{
                    .vsplat = .{ .elem = .i64, .a = c },
                });
            },
            else => self.fail("safety_poison_ty"),
        };
    }

    fn resolveSafeVal(self: *LowerCtx, is_safe: bool, id: InstId) LowerError!InstId {
        if (!is_safe) return id;
        const inst = self.func.instConst(id);
        if (inst.op == .undef) return self.emitSafetyPoison(inst.ty);
        return id;
    }

    fn allocTempSlot(self: *LowerCtx, size: u64, align_bytes_in: u64) LowerError!InstId {
        if (size == 0 or size > self.maxStackAllocSize()) return self.fail("temp_slot_size");
        // Preserve up to 32B alignment for SIMD vector temp slots so non-escaping slots
        // promote via `mem2reg` (`size == 0`), while any surviving >16B-aligned slot is
        // cleanly rejected by `isel.zig` instead of silently under-aligning.
        const align_bytes: u64 = @min(@max(align_bytes_in, 1), 32);
        if (!std.math.isPowerOfTwo(align_bytes)) return self.fail("temp_slot_align");
        const slot = try self.func.addSlot(self.gpa, .{
            .size = @intCast(size),
            .alignment = @intCast(align_bytes),
        });
        return self.func.appendInst(self.gpa, self.cur_bb, .stack_addr, .ptr, .{
            .slot_off = .{ .slot = slot, .off = 0 },
        });
    }

    fn allocSlotForType(self: *LowerCtx, ty: Type) LowerError!InstId {
        const zcu = self.zcu;
        const size = ty.abiSize(zcu);
        const align_bytes = ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const max_align: u64 = if (self.isAarch64()) 32768 else if (self.mapVectorType(ty) != null or self.wideIntVecInfo(ty) != null) 32 else 16;
        if (align_bytes > max_align) return self.fail("slot_align_gt16");
        return self.allocTempSlot(size, align_bytes);
    }

    /// Recursively flattens a small aggregate (`ty`) into up to `max_leaves` (16) non-overlapping
    /// scalar leaf fields at exact byte offsets (`base_off + offset`).
    ///
    /// Supported:
    /// - `.@"struct"` with `.auto` or `.@"extern"` layout (never `.@"packed"`),
    /// - `.array` with `1..=16` elements (including any sentinel element),
    /// - scalar leaves (`mapScalarType`) with `abiSize` in `{1, 2, 4, 8}`.
    /// Returns `false` if depth exceeds 8, leaf count exceeds 16, offset overflows `i32`,
    /// any non-scalar/wide/vector/packed field is encountered, or any layout is ambiguous.
    fn flattenCopyLeaves(
        self: *const LowerCtx,
        ty: Type,
        base_off: u64,
        depth: u8,
        out: *[16]ir.CopyLeaf,
        count: *usize,
        saw_extern_struct: *bool,
    ) bool {
        if (depth > 8) return false;
        const zcu = self.zcu;
        if (!ty.hasRuntimeBits(zcu)) return true;

        switch (ty.zigTypeTag(zcu)) {
            .@"struct" => {
                const layout = ty.containerLayout(zcu);
                if (layout != .auto and layout != .@"extern") return false;
                if (layout == .@"extern") saw_extern_struct.* = true;
                const fcount = ty.structFieldCount(zcu);
                if (fcount == 0) return true;
                for (0..fcount) |fi| {
                    if (ty.structFieldIsComptime(fi, zcu)) continue;
                    const fty = ty.fieldType(fi, zcu);
                    if (!fty.hasRuntimeBits(zcu)) continue;
                    const foff = std.math.add(u64, base_off, ty.structFieldOffset(fi, zcu)) catch return false;
                    if (!self.flattenCopyLeaves(fty, foff, depth + 1, out, count, saw_extern_struct)) return false;
                }
                return true;
            },
            .array => {
                const total_len = ty.arrayLenIncludingSentinel(zcu);
                if (total_len == 0) return true;
                if (total_len > 16) return false;
                const elem_ty = ty.childType(zcu);
                const elem_sz = elem_ty.abiSize(zcu);
                if (elem_sz == 0) return true;
                for (0..@intCast(total_len)) |idx| {
                    const eoff = std.math.add(u64, base_off, idx * elem_sz) catch return false;
                    if (!self.flattenCopyLeaves(elem_ty, eoff, depth + 1, out, count, saw_extern_struct)) return false;
                }
                return true;
            },
            else => {
                const sty = self.mapScalarType(ty) orelse return false;
                if (sty == .void or sty == .i128 or sty.isVector()) return false;
                const sz = ty.abiSize(zcu);
                if (sz != 1 and sz != 2 and sz != 4 and sz != 8) return false;
                if (base_off > std.math.maxInt(i32)) return false;
                if (count.* >= out.len) return false;
                out[count.*] = .{
                    .off = @intCast(base_off),
                    .size = @intCast(sz),
                    .sty = sty,
                };
                count.* += 1;
                return true;
            },
        }
    }

    /// Attempts to copy `ty` from `src_ptr` to `dst_ptr` using flattened field-exact scalar
    /// loads/stores via `ir.emitCopyLeaves` (up to 16 leaves, `<= 128` bytes).
    /// Returns `true` if emitted, `false` if caller should fall back to `emitCopyBytes`/`memmove`.
    fn tryEmitCopyTypedLeaves(
        self: *LowerCtx,
        dst_ptr: InstId,
        src_ptr: InstId,
        ty: Type,
        dst_flags: MemFlags,
        src_flags: MemFlags,
    ) LowerError!bool {
        const zcu = self.zcu;
        if (src_flags.is_volatile or dst_flags.is_volatile or src_flags.is_atomic or dst_flags.is_atomic) return false;
        const size = ty.abiSize(zcu);
        if (size == 0 or size > 128) return false;
        var leaves: [16]ir.CopyLeaf = undefined;
        var count: usize = 0;
        var saw_extern = false;
        if (!self.flattenCopyLeaves(ty, 0, 0, &leaves, &count, &saw_extern)) return false;
        if (count == 0) return true;
        const slice = leaves[0..count];
        if (ir.leavesHaveOverlap(slice)) return false;
        // Preserve bit-exact padding bytes for `.extern` structs on host targets (e.g. C `memcmp`
        // or hashing) by falling back unless the leaves cover every byte of the aggregate.
        if (saw_extern and !self.is_spirv_kernel and ir.leavesHavePadding(slice, size)) return false;
        try ir.emitCopyLeaves(self.func, self.gpa, self.cur_bb, dst_ptr, src_ptr, slice, dst_flags, src_flags, self.sret_ptr);
        return true;
    }

    /// Copies a typed aggregate from `src_ptr` to `dst_ptr`, preferring field-exact
    /// scalar loads/stores for `.error_union`, nested `.auto`/`.extern` structs, and small
    /// fixed scalar arrays (up to 16 leaves, `<= 128` bytes) so:
    /// 1) M5 byte-slice SROA + mem2reg promotes temp aggregate slots to pure SSA regs, and
    /// 2) x86_64 never suffers store-to-load forwarding stalls across mixed widths (e.g. i8 -> i64).
    fn emitCopyTyped(
        self: *LowerCtx,
        dst_ptr: InstId,
        src_ptr: InstId,
        ty: Type,
        dst_flags: MemFlags,
        src_flags: MemFlags,
    ) LowerError!void {
        const zcu = self.zcu;
        switch (ty.zigTypeTag(zcu)) {
            .error_union => {
                const payload_ty = ty.errorUnionPayload(zcu);
                if (self.errIntTy()) |err_sty| {
                    const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    if (err_off <= std.math.maxInt(i32) and pay_off <= std.math.maxInt(i32)) {
                        if (!payload_ty.hasRuntimeBits(zcu)) {
                            const err_v = try self.func.appendInst(self.gpa, self.cur_bb, .load, err_sty, .{
                                .load = .{ .ptr = src_ptr, .off = @intCast(err_off), .flags = subFlags(src_flags, err_off) },
                            });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = dst_ptr, .val = err_v, .off = @intCast(err_off), .flags = subFlags(dst_flags, err_off) },
                            });
                            return;
                        } else if (self.mapScalarType(payload_ty)) |pay_sty| {
                            const pay_v = try self.func.appendInst(self.gpa, self.cur_bb, .load, pay_sty, .{
                                .load = .{ .ptr = src_ptr, .off = @intCast(pay_off), .flags = subFlags(src_flags, pay_off) },
                            });
                            const err_v = try self.func.appendInst(self.gpa, self.cur_bb, .load, err_sty, .{
                                .load = .{ .ptr = src_ptr, .off = @intCast(err_off), .flags = subFlags(src_flags, err_off) },
                            });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = dst_ptr, .val = pay_v, .off = @intCast(pay_off), .flags = subFlags(dst_flags, pay_off) },
                            });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = dst_ptr, .val = err_v, .off = @intCast(err_off), .flags = subFlags(dst_flags, err_off) },
                            });
                            return;
                        }
                    }
                }
            },
            .@"struct", .array => {
                if (try self.tryEmitCopyTypedLeaves(dst_ptr, src_ptr, ty, dst_flags, src_flags)) {
                    return;
                }
            },
            else => {},
        }
        try self.emitCopyBytes(dst_ptr, src_ptr, ty.abiSize(zcu), dst_flags, src_flags);
    }

    /// Copies `size` bytes from `src_ptr` to `dst_ptr`.
    /// For `size <= 64`, emits unrolled 8/4/2/1-byte scalar loads/stores so M5 SROA + mem2reg
    /// can completely eliminate non-escaping aggregate slots into pure SSA registers!
    fn emitCopyBytes(
        self: *LowerCtx,
        dst_ptr: InstId,
        src_ptr: InstId,
        size: u64,
        dst_flags: MemFlags,
        src_flags: MemFlags,
    ) LowerError!void {
        if (size == 0) return;
        if (size <= 64) {
            var off: u64 = 0;
            const allow_vec = !src_flags.is_volatile and !dst_flags.is_volatile;
            while (off < size) {
                const rem = size - off;
                // Prefer full-width SIMD chunks for 16B/32B non-volatile copies so
                // `[16]u8`/`[32]u8` loads bitcast to `@Vector(16/32, u8)` match
                // store/load widths and are promoted to pure SSA regs by `mem2reg`.
                const chunk: u64, const sty: ScalarType = if (allow_vec and rem >= 32 and self.has_avx2)
                    .{ 32, .v256 }
                else if (allow_vec and rem >= 16)
                    .{ 16, .v128 }
                else if (rem >= 8)
                    .{ 8, .i64 }
                else if (rem >= 4)
                    .{ 4, .i32 }
                else if (rem >= 2)
                    .{ 2, .i16 }
                else
                    .{ 1, .i8 };
                const off_i32: i32 = @intCast(off);
                const v = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                    .load = .{ .ptr = src_ptr, .off = off_i32, .flags = subFlags(src_flags, off) },
                });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = v, .off = off_i32, .flags = subFlags(dst_flags, off) },
                });
                off += chunk;
            }
            return;
        }
        const len_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), size);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .memcpy, .void, .{
            .mem_op = .{
                .dst = dst_ptr,
                .src_or_byte = src_ptr,
                .len = len_c,
                .flags = memFlagsForAlign(@min(dst_flags.alignment(), src_flags.alignment()), dst_flags.is_volatile or src_flags.is_volatile),
            },
        });
    }

    /// Fills `size` bytes at `dst_ptr` with constant `byte_val`.
    fn emitFillConstBytes(self: *LowerCtx, dst_ptr: InstId, byte_val: u8, size: u64, dst_flags: MemFlags) LowerError!void {
        if (size == 0) return;
        if (size <= 64) {
            const b64: u64 = @as(u64, byte_val) * 0x0101_0101_0101_0101;
            var off: u64 = 0;
            while (off < size) {
                const rem = size - off;
                const chunk: u64, const sty: ScalarType, const imm: u64 = if (rem >= 8)
                    .{ 8, .i64, b64 }
                else if (rem >= 4)
                    .{ 4, .i32, b64 & 0xffff_ffff }
                else if (rem >= 2)
                    .{ 2, .i16, b64 & 0xffff }
                else
                    .{ 1, .i8, byte_val };
                const val_id = try self.func.addIconst(self.gpa, self.cur_bb, sty, imm);
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = val_id, .off = @intCast(off), .flags = subFlags(dst_flags, off) },
                });
                off += chunk;
            }
            return;
        }
        if (self.is_spirv_kernel) return self.fail("gpu_memset");
        const bv = try self.func.addIconst(self.gpa, self.cur_bb, .i8, byte_val);
        const len_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), size);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .memset, .void, .{
            .mem_op = .{ .dst = dst_ptr, .src_or_byte = bv, .len = len_c, .flags = dst_flags },
        });
    }

    /// Loads `byte_count` (1..8) contiguous little-endian bytes starting at `ptr_id + base_off`
    /// into an `.i64` with upper unused bytes zeroed, without over-reading past `base_off + byte_count`.
    /// Decomposes greedily into power-of-2 chunks (8, 4, 2, 1) and adjusts alignment via `subFlags`.
    fn emitLoadBytesToU64(self: *LowerCtx, ptr_id: InstId, base_off: i32, byte_count: u64, base_flags: MemFlags) LowerError!InstId {
        if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("load_pair_odd_be");
        if (byte_count == 0 or byte_count > 8) return self.fail("load_pair_odd_bytes");
        if (base_flags.is_volatile and byte_count != 1 and byte_count != 2 and byte_count != 4 and byte_count != 8) {
            return self.fail("load_pair_odd_volatile");
        }
        var off: u64 = 0;
        var acc: ?InstId = null;
        while (off < byte_count) {
            const rem = byte_count - off;
            const chunk: u64, const sty: ScalarType = if (rem >= 8)
                .{ 8, .i64 }
            else if (rem >= 4)
                .{ 4, .i32 }
            else if (rem >= 2)
                .{ 2, .i16 }
            else
                .{ 1, .i8 };
            const cur_off = std.math.add(i32, base_off, @intCast(off)) catch return self.fail("load_off_ovf");
            const raw = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                .load = .{ .ptr = ptr_id, .off = cur_off, .flags = subFlags(base_flags, off) },
            });
            const ext = if (sty == .i64)
                raw
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw } });
            const part = if (off == 0) ext else blk: {
                const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, off * 8);
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = ext, .b = sh_c } });
            };
            acc = if (acc) |prev|
                try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = prev, .b = part } })
            else
                part;
            off += chunk;
        }
        return acc.?;
    }

    /// Stores the low `byte_count` (1..8) little-endian bytes of `.i64` `val` to `ptr_id + base_off`
    /// without over-writing past `base_off + byte_count`. Decomposes greedily into power-of-2 chunks.
    fn emitStoreU64Bytes(self: *LowerCtx, ptr_id: InstId, base_off: i32, val: InstId, byte_count: u64, base_flags: MemFlags) LowerError!void {
        if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("store_pair_odd_be");
        if (byte_count == 0 or byte_count > 8) return self.fail("store_pair_odd_bytes");
        if (base_flags.is_volatile and byte_count != 1 and byte_count != 2 and byte_count != 4 and byte_count != 8) {
            return self.fail("store_pair_odd_volatile");
        }
        var off: u64 = 0;
        while (off < byte_count) {
            const rem = byte_count - off;
            const chunk: u64, const sty: ScalarType = if (rem >= 8)
                .{ 8, .i64 }
            else if (rem >= 4)
                .{ 4, .i32 }
            else if (rem >= 2)
                .{ 2, .i16 }
            else
                .{ 1, .i8 };
            const shifted = if (off == 0) val else blk: {
                const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, off * 8);
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = val, .b = sh_c } });
            };
            const part = if (sty == .i64)
                shifted
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .trunc, sty, .{ .un = .{ .a = shifted } });
            const cur_off = std.math.add(i32, base_off, @intCast(off)) catch return self.fail("store_off_ovf");
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = ptr_id, .val = part, .off = cur_off, .flags = subFlags(base_flags, off) },
            });
            off += chunk;
        }
    }

    /// Attempts to fold a non-volatile, non-atomic scalar or pointer load at a constant byte
    /// offset from an immutable `.rodata` global (`const`, non-`extern`, non-`threadlocal`, no
    /// custom `linksection`, generic `addrspace` `.nav`, or `isConstPtr` `.uav`).
    ///
    /// Why: `StaticStringMap` metadata (`kvs.len`, `kvs.keys.ptr`, `kvs.values.ptr`) lives in
    /// immutable `.rodata` globals; folding these loads directly to `iconst`/`sym_addr` eliminates
    /// redundant `.rodata` loads and spills (e.g. the sole spill in `std.zig.Tokenizer.next`).
    fn tryFoldImmutableConstLoad(
        self: *LowerCtx,
        ptr_id: InstId,
        base_off: i32,
        ty: Type,
        flags: MemFlags,
    ) LowerError!?LoweredVal {
        if (flags.is_volatile or flags.is_atomic or base_off < 0) return null;
        if (self.is_spirv_kernel) return null;
        const zcu = self.zcu;
        const ip = self.ip;
        const sty = self.mapScalarType(ty) orelse return null;
        if (sty == .void or sty == .i128 or sty.isVector()) return null;

        var cur = ptr_id;
        var byte_off: u64 = @intCast(base_off);
        var root_val_ip: InternPool.Index = .none;
        var steps: usize = 0;
        while (steps < 8) : (steps += 1) {
            const inst = self.func.instConst(cur);
            switch (inst.op) {
                .ptr_add => {
                    const off = constIntVal(self.func, inst.data.bin.b, 8) orelse return null;
                    byte_off = std.math.add(u64, byte_off, off) catch return null;
                    cur = inst.data.bin.a;
                },
                .sym_addr => {
                    switch (inst.data.sym.kind) {
                        .nav => {
                            if (inst.data.sym.is_extern) return null;
                            const nav: InternPool.Nav.Index = @fromBackingInt(inst.data.sym.id);
                            const nav_obj = ip.getNav(nav);
                            const resolved = nav_obj.resolved orelse return null;
                            if (!resolved.@"const" or
                                resolved.is_extern_decl or
                                nav_obj.getExtern(ip) != null or
                                resolved.@"threadlocal" or
                                resolved.@"linksection" != .none or
                                resolved.@"addrspace" != .generic or
                                resolved.value == .none)
                            {
                                return null;
                            }
                            root_val_ip = resolved.value;
                        },
                        .uav => {
                            if (inst.data.sym.id >= self.func.uavs.items.len) return null;
                            const uav = self.func.uavs.items[inst.data.sym.id];
                            const orig_ty: Type = .fromInterned(@fromBackingInt(@intCast(uav.orig_ty)));
                            if (!orig_ty.isConstPtr(zcu)) return null;
                            root_val_ip = @fromBackingInt(@intCast(uav.val));
                        },
                        else => return null,
                    }
                    break;
                },
                else => return null,
            }
        }
        if (root_val_ip == .none) return null;

        // Walk down immutable aggregates/slices to locate the exact scalar or pointer leaf.
        var cur_val_ip = root_val_ip;
        var cur_off = byte_off;
        var depth: usize = 0;
        while (depth < 8) : (depth += 1) {
            const cur_val = Value.fromInterned(cur_val_ip);
            if (cur_val.isUndef(zcu)) return null;
            const cur_ty = cur_val.typeOf(zcu);
            if (!cur_ty.hasRuntimeBits(zcu)) return null;
            const cur_size = cur_ty.abiSize(zcu);
            if (cur_off >= cur_size) return null;

            // Slice metadata field extraction (`ptr` at 0, `len` at `ptrBytes`).
            if (self.isSliceRep(cur_ty)) {
                const key = ip.indexToKey(cur_val_ip);
                if (key != .slice) return null;
                if (cur_off == 0 and ty.zigTypeTag(zcu) == .pointer and !self.isSliceRep(ty)) {
                    const ptr_val = try self.tryLowerConstPtrNoFail(key.slice.ptr, 0);
                    return if (ptr_val) |p| .{ .scalar = p } else null;
                }
                if (cur_off == self.target.ptrBytes() and sty == self.ptrIntTy() and ty.zigTypeTag(zcu) == .int and
                    ty.intInfo(zcu).bits == self.target.ptr_bits)
                {
                    const len_val = Value.fromInterned(key.slice.len);
                    if (len_val.isUndef(zcu)) return null;
                    const len_u = len_val.toUnsignedInt(zcu);
                    const id = try self.func.addIconst(self.gpa, self.cur_bb, sty, len_u);
                    return .{ .scalar = id };
                }
                return null;
            }

            // Leaf match: exact offset 0 and compatible scalar/pointer type.
            if (cur_off == 0 and cur_size == ty.abiSize(zcu)) {
                if (cur_ty.toIntern() == ty.toIntern()) {
                    switch (ty.zigTypeTag(zcu)) {
                        .bool => {
                            const id = try self.func.addIconst(self.gpa, self.cur_bb, .i1, if (cur_val.toBool()) 1 else 0);
                            return .{ .scalar = id };
                        },
                        .int, .@"enum", .error_set => {
                            const saved_why = if (self.why_out) |out| out.* else null;
                            const bits = self.intConstBits(cur_val, ty, sty) catch |err| switch (err) {
                                error.OutOfMemory => return error.OutOfMemory,
                                error.Unsupported => {
                                    if (self.why_out) |out| out.* = saved_why;
                                    return null;
                                },
                            };
                            const id = try self.func.addIconst(self.gpa, self.cur_bb, sty, bits);
                            return .{ .scalar = id };
                        },
                        .float => {
                            const fbits: u64 = switch (sty) {
                                .f32 => @as(u32, @bitCast(cur_val.toFloat(f32, zcu))),
                                .f64 => @bitCast(cur_val.toFloat(f64, zcu)),
                                else => return null,
                            };
                            const id = try self.func.addFconst(self.gpa, self.cur_bb, sty, fbits);
                            return .{ .scalar = id };
                        },
                        .pointer => {
                            if (self.isSliceRep(ty)) return null;
                            const ptr_val = try self.tryLowerConstPtrNoFail(cur_val_ip, 0);
                            return if (ptr_val) |p| .{ .scalar = p } else null;
                        },
                        .optional => {
                            if (self.isSupportedPtrLikeOptional(ty)) {
                                if (cur_val.isNull(zcu)) {
                                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
                                    const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero } });
                                    return .{ .scalar = p };
                                }
                                const ok = ip.indexToKey(cur_val_ip);
                                if (ok == .opt) {
                                    const ptr_val = try self.tryLowerConstPtrNoFail(ok.opt.val, 0);
                                    return if (ptr_val) |p| .{ .scalar = p } else null;
                                }
                            }
                            return null;
                        },
                        else => return null,
                    }
                }
                // Compatible pointer load (e.g. `[*]const T` loaded from `*const [N]T`).
                if (ty.zigTypeTag(zcu) == .pointer and cur_ty.zigTypeTag(zcu) == .pointer and
                    !self.isSliceRep(ty) and !self.isSliceRep(cur_ty))
                {
                    const ptr_val = try self.tryLowerConstPtrNoFail(cur_val_ip, 0);
                    return if (ptr_val) |p| .{ .scalar = p } else null;
                }
            }

            // Descend into aggregate fields or array elements.
            const key = ip.indexToKey(cur_val_ip);
            if (key != .aggregate) return null;
            const agg = key.aggregate;
            switch (cur_ty.zigTypeTag(zcu)) {
                .@"struct" => {
                    if (cur_ty.containerLayout(zcu) == .@"packed") return null;
                    const fcount = cur_ty.structFieldCount(zcu);
                    var found = false;
                    for (0..fcount) |fi| {
                        if (cur_ty.structFieldIsComptime(fi, zcu)) continue;
                        const fty = cur_ty.fieldType(fi, zcu);
                        if (!fty.hasRuntimeBits(zcu)) continue;
                        const foff = cur_ty.structFieldOffset(fi, zcu);
                        const fsz = fty.abiSize(zcu);
                        if (cur_off >= foff and cur_off - foff < fsz) {
                            cur_val_ip = switch (agg.storage) {
                                .elems => |elems| elems[fi],
                                .repeated_elem => |e| e,
                                .bytes => return null,
                            };
                            cur_off -= foff;
                            found = true;
                            break;
                        }
                    }
                    if (!found) return null;
                },
                .array => {
                    const elem_ty = cur_ty.childType(zcu);
                    const elem_sz = elem_ty.abiSize(zcu);
                    if (elem_sz == 0) return null;
                    const total_len = cur_ty.arrayLenIncludingSentinel(zcu);
                    if (agg.storage == .bytes) {
                        if (elem_ty.toIntern() != .u8_type) return null;
                        const sz = ty.abiSize(zcu);
                        if (ty.zigTypeTag(zcu) != .int or (sz != 1 and sz != 2 and sz != 4 and sz != 8) or
                            ty.intInfo(zcu).bits != sz * 8) return null;
                        const bytes = agg.storage.bytes.toSlice(@intCast(total_len), ip);
                        if (cur_off > bytes.len or bytes.len - cur_off < sz) return null;
                        const slice = bytes[@intCast(cur_off)..][0..@intCast(sz)];
                        const end = self.target.endian;
                        const val: u64 = switch (sz) {
                            1 => slice[0],
                            2 => std.mem.readInt(u16, slice[0..2], end),
                            4 => std.mem.readInt(u32, slice[0..4], end),
                            8 => std.mem.readInt(u64, slice[0..8], end),
                            else => return null,
                        };
                        const id = try self.func.addIconst(self.gpa, self.cur_bb, sty, val);
                        return .{ .scalar = id };
                    }
                    const idx = cur_off / elem_sz;
                    if (idx >= total_len) return null;
                    cur_val_ip = switch (agg.storage) {
                        .elems => |elems| elems[@intCast(idx)],
                        .repeated_elem => |e| e,
                        .bytes => unreachable,
                    };
                    cur_off -= idx * elem_sz;
                },
                else => return null,
            }
        }
        return null;
    }

    /// Best-effort constant pointer lowering that returns `null` without recording `fail_reason`.
    fn tryLowerConstPtrNoFail(self: *LowerCtx, val_ip: InternPool.Index, extra_offset: u64) LowerError!?InstId {
        const zcu = self.zcu;
        const ip = self.ip;
        const val = Value.fromInterned(val_ip);
        if (val.isUndef(zcu)) return null;
        const key = ip.indexToKey(val_ip);
        if (key != .ptr) return null;
        const p = key.ptr;
        const total_off = std.math.add(u64, p.byte_offset, extra_offset) catch return null;
        switch (p.base_addr) {
            .int => {
                if (self.target.ptr_bits == 32 and total_off > std.math.maxInt(u32)) return null;
                const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), total_off);
                return try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
            },
            .nav => |nav| {
                const nav_obj = ip.getNav(nav);
                const resolved = nav_obj.resolved orelse return null;
                if (resolved.@"threadlocal") return null;
                const is_extern = nav_obj.getExtern(ip) != null;
                const nav_ty: Type = .fromInterned(resolved.type);
                if (!nav_ty.isRuntimeFnOrHasRuntimeBits(zcu) and !is_extern) return null;
                const base_id = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                    .sym = .{ .kind = .nav, .id = @backingInt(nav), .is_extern = is_extern },
                });
                return try self.emitPtrAddConst(base_id, total_off);
            },
            .uav => |uav| {
                const uav_ty = Value.fromInterned(uav.val).typeOf(zcu);
                if (!uav_ty.isRuntimeFnOrHasRuntimeBits(zcu)) return null;
                const uav_idx = try self.func.addUav(self.gpa, @backingInt(uav.val), @backingInt(uav.orig_ty));
                const base_id = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                    .sym = .{ .kind = .uav, .id = uav_idx },
                });
                return try self.emitPtrAddConst(base_id, total_off);
            },
            .opt_payload => |opt_ptr| return self.tryLowerConstPtrNoFail(opt_ptr, total_off),
            .eu_payload => |eu_ptr| {
                const eu_ty = Value.fromInterned(eu_ptr).typeOf(zcu).childType(zcu);
                const pay_off = codegen.errUnionPayloadOffset(eu_ty.errorUnionPayload(zcu), zcu);
                return self.tryLowerConstPtrNoFail(eu_ptr, std.math.add(u64, total_off, pay_off) catch return null);
            },
            .arr_elem => |arr_elem| {
                const base_ty = Value.fromInterned(arr_elem.base).typeOf(zcu).childType(zcu);
                const elem_size = base_ty.childType(zcu).abiSize(zcu);
                const elem_off = std.math.mul(u64, arr_elem.index, elem_size) catch return null;
                return self.tryLowerConstPtrNoFail(arr_elem.base, std.math.add(u64, total_off, elem_off) catch return null);
            },
            else => return null,
        }
    }

    /// Loads a value of type `ty` from `ptr_id + base_off`.
    fn emitLoadVal(self: *LowerCtx, ptr_id: InstId, base_off: i32, ty: Type, flags: MemFlags) LowerError!LoweredVal {
        const zcu = self.zcu;
        if (!ty.hasRuntimeBits(zcu)) return .void;
        if (try self.tryFoldImmutableConstLoad(ptr_id, base_off, ty, flags)) |folded| {
            return folded;
        }
        if (self.isSliceRep(ty)) {
            const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
            });
            const l = try self.func.appendInst(self.gpa, self.cur_bb, .load, self.ptrIntTy(), .{
                .load = .{
                    .ptr = ptr_id,
                    .off = std.math.add(i32, base_off, @intCast(self.target.ptrBytes())) catch return self.fail("load_off_ovf"),
                    .flags = self.sliceLenMemFlags(flags),
                },
            });
            return .{ .slice = .{ .ptr = p, .len = l } };
        }
        if (self.is128Int(ty) or self.isA64F128(ty)) {
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
            });
            const hi_off = std.math.add(i32, base_off, 8) catch return self.fail("load_off_ovf");
            const hi_flags = subFlags(flags, 8);
            const hi = if (self.pairIntBits(ty)) |bits| blk: {
                if (bits == 128) {
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                        .load = .{ .ptr = ptr_id, .off = hi_off, .flags = hi_flags },
                    });
                }
                if (bits == 96) {
                    // Load only the 4 defined bytes [8..12] so uninitialized padding [12..16] is never read.
                    const hi32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                        .load = .{ .ptr = ptr_id, .off = hi_off, .flags = hi_flags },
                    });
                    const ext_op: ir.Opcode = if (self.isSignedIntType(ty)) .sext else .zext;
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = hi32 } });
                }
                if (bits == 80) {
                    // Load only the 2 defined bytes [8..10] so uninitialized padding [10..16] is never read.
                    const hi16 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                        .load = .{ .ptr = ptr_id, .off = hi_off, .flags = hi_flags },
                    });
                    const ext_op: ir.Opcode = if (self.isSignedIntType(ty)) .sext else .zext;
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = hi16 } });
                }
                const hi_bytes: u64 = (@as(u64, bits - 64) + 7) / 8;
                const raw_hi = try self.emitLoadBytesToU64(ptr_id, hi_off, hi_bytes, hi_flags);
                break :blk try self.canonPairHi(raw_hi, bits, self.isSignedIntType(ty));
            } else try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = ptr_id, .off = hi_off, .flags = hi_flags },
            });
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        if (self.isA64F80(ty)) {
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
            });
            const hi16 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                .load = .{
                    .ptr = ptr_id,
                    .off = std.math.add(i32, base_off, 8) catch return self.fail("load_off_ovf"),
                    .flags = subFlags(flags, 8),
                },
            });
            const hi = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = hi16 } });
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        if (self.isA64F16(ty)) {
            const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
            });
            return .{ .scalar = ld };
        }
        if (self.mapScalarType(ty)) |sty| {
            const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
            });
            return .{ .scalar = ld };
        }
        if (self.isSupportedMemType(ty) or self.wideIntVecInfo(ty) != null or self.packedIntVecInfo(ty) != null) {
            const slot_ptr = try self.allocSlotForType(ty);
            const src_ptr = if (base_off == 0)
                ptr_id
            else if (base_off > 0)
                try self.emitPtrAddConst(ptr_id, @intCast(base_off))
            else
                return self.fail("load_neg_off");
            const align_b = ty.abiAlignment(zcu).toByteUnits() orelse 1;
            try self.emitCopyTyped(slot_ptr, src_ptr, ty, memFlagsForAlign(align_b, false), flags);
            return .{ .mem = .{ .ptr = slot_ptr, .ty = ty } };
        }
        return self.fail("load_ty");
    }

    /// Stores a `LoweredVal` of type `ty` into `ptr_id + base_off`.
    fn emitStoreVal(self: *LowerCtx, ptr_id: InstId, base_off: i32, ty: Type, val: LoweredVal, flags: MemFlags, is_safe: bool) LowerError!void {
        const zcu = self.zcu;
        if (!ty.hasRuntimeBits(zcu)) return;
        switch (val) {
            .void => {},
            .scalar => |raw_val| {
                // In unsafe/ReleaseFast (`!is_safe`), storing `undef` through a non-volatile,
                // non-atomic pointer has no observable effect and can be elided. Volatile/atomic
                // stores and `.store_safe` (`0xaa` poison) are NEVER skipped.
                if (!is_safe and !flags.is_volatile and !flags.is_atomic and self.func.instConst(raw_val).op == .undef) return;
                const val_id = try self.resolveSafeVal(is_safe, raw_val);
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = val_id, .off = base_off, .flags = flags },
                });
            },
            .slice => |sl| {
                if (!is_safe and !flags.is_volatile and !flags.is_atomic and
                    self.func.instConst(sl.ptr).op == .undef and self.func.instConst(sl.len).op == .undef) return;
                const p_val = try self.resolveSafeVal(is_safe, sl.ptr);
                const l_val = try self.resolveSafeVal(is_safe, sl.len);
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = p_val, .off = base_off, .flags = flags },
                });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{
                        .ptr = ptr_id,
                        .val = l_val,
                        .off = std.math.add(i32, base_off, @intCast(self.target.ptrBytes())) catch return self.fail("store_off_ovf"),
                        .flags = self.sliceLenMemFlags(flags),
                    },
                });
            },
            .pair128 => |p128| {
                if (!is_safe and !flags.is_volatile and !flags.is_atomic and
                    self.func.instConst(p128.lo).op == .undef and self.func.instConst(p128.hi).op == .undef) return;
                const lo = try self.resolveSafeVal(is_safe, p128.lo);
                const hi = try self.resolveSafeVal(is_safe, p128.hi);
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = lo, .off = base_off, .flags = flags },
                });
                const hi_off = std.math.add(i32, base_off, 8) catch return self.fail("store_off_ovf");
                const hi_flags = subFlags(flags, 8);
                if (self.isA64F80(ty)) {
                    const hi16 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = hi } });
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = ptr_id, .val = hi16, .off = hi_off, .flags = hi_flags },
                    });
                } else if (self.pairIntBits(ty)) |bits| {
                    const abi_size = ty.abiSize(zcu);
                    const hi_canon = if (bits == 128)
                        hi
                    else
                        try self.canonPairHi(hi, bits, self.isSignedIntType(ty));
                    if (abi_size >= 16) {
                        // All standard 65..128-bit integers (including `i96`, `u96`, `i80`, `u80`)
                        // have `@sizeOf(T) == 16` (`abiSize == 16`). Upstream `x86_64/CodeGen` and
                        // AArch64 `Select.zig` read the full 8-byte high word at `base_off + 8`
                        // (e.g. `movq 8(%rsp), %rdx` + `sbbq` / `seto` in `i96` `sub_safe`),
                        // relying on bytes `[8..16]` being canonically sign- or zero-extended.
                        // Storing only `bits - 64` bits leaves upper padding bytes as uninitialized
                        // stack garbage across `sret`/pointer boundaries and triggers spurious
                        // overflow panics.
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = ptr_id, .val = hi_canon, .off = hi_off, .flags = hi_flags },
                        });
                    } else {
                        if (abi_size <= 8) return self.fail("store_pair_abi_size");
                        const hi_bytes: u64 = abi_size - 8;
                        if (hi_bytes == 4) {
                            const hi32 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i32, .{ .un = .{ .a = hi_canon } });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = ptr_id, .val = hi32, .off = hi_off, .flags = hi_flags },
                            });
                        } else if (hi_bytes == 2) {
                            const hi16 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = hi_canon } });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = ptr_id, .val = hi16, .off = hi_off, .flags = hi_flags },
                            });
                        } else {
                            try self.emitStoreU64Bytes(ptr_id, hi_off, hi_canon, hi_bytes, hi_flags);
                        }
                    }
                } else {
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = ptr_id, .val = hi, .off = hi_off, .flags = hi_flags },
                    });
                }
            },
            .mem => |m| {
                const dst_ptr = if (base_off == 0)
                    ptr_id
                else if (base_off > 0)
                    try self.emitPtrAddConst(ptr_id, @intCast(base_off))
                else
                    return self.fail("store_neg_off");
                const src_align = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                try self.emitCopyTyped(dst_ptr, m.ptr, ty, flags, memFlagsForAlign(src_align, false));
            },
            .vec_mask => return self.fail("store_vec_mask"),
            .vec_bits => return self.fail("store_vec_bits"),
            .push_const_ptr => return self.fail("store_push_const_ptr"),
            .shared_ptr => return self.fail("store_shared_ptr"),
            .none => return self.fail("store_none"),
        }
    }

    /// Packs a `<= 8`-byte `.mem` aggregate into a single GP scalar (`i8`/`i16`/`i32`/`i64`)
    /// matching `.auto` ABI `registerAlias(rax, abiSize)`.
    fn packMemToGpReg(self: *LowerCtx, ptr_id: InstId, ty: Type) LowerError!InstId {
        const size = ty.abiSize(self.zcu);
        const reg_sty = intTyForBytes(size) orelse return self.fail("pack_gp_size");
        const align_b = ty.abiAlignment(self.zcu).toByteUnits() orelse 1;
        if (exactIntTyForBytes(size)) |exact_sty| {
            return self.func.appendInst(self.gpa, self.cur_bb, .load, exact_sty, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = memFlagsForAlign(align_b, false) },
            });
        }
        // Odd size (3, 5, 6, 7 bytes): copy into a zeroed 4B/8B slot then load the full reg.
        const reg_bytes = reg_sty.byteSize(self.target);
        const tmp = try self.allocTempSlot(reg_bytes, reg_bytes);
        try self.emitFillConstBytes(tmp, 0, reg_bytes, memFlagsForAlign(reg_bytes, false));
        try self.emitCopyBytes(tmp, ptr_id, size, memFlagsForAlign(reg_bytes, false), memFlagsForAlign(align_b, false));
        return self.func.appendInst(self.gpa, self.cur_bb, .load, reg_sty, .{
            .load = .{ .ptr = tmp, .off = 0, .flags = memFlagsForAlign(reg_bytes, false) },
        });
    }

    /// Unpacks a GP scalar (`i8`/`i16`/`i32`/`i64`) into a fresh `.mem` slot for a `<= 8`-byte aggregate.
    fn unpackGpRegToMem(self: *LowerCtx, reg_val: InstId, ty: Type) LowerError!LoweredVal {
        const size = ty.abiSize(self.zcu);
        const reg_sty = intTyForBytes(size) orelse return self.fail("unpack_gp_size");
        const reg_bytes = reg_sty.byteSize(self.target);
        const align_b = @max(ty.abiAlignment(self.zcu).toByteUnits() orelse 1, reg_bytes);
        const slot_ptr = try self.allocTempSlot(@max(size, reg_bytes), @min(align_b, 16));
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = reg_val, .off = 0, .flags = memFlagsForAlign(@min(align_b, 16), false) },
        });
        return .{ .mem = .{ .ptr = slot_ptr, .ty = ty } };
    }

    /// Packs a 9..16-byte non-HFA `.mem` aggregate into two GP scalars `(lo, hi)` (`x0:x1`)
    /// matching AAPCS64 `.auto` `CallAbiIterator.integers`.
    fn packMemToGpPair(self: *LowerCtx, ptr_id: InstId, ty: Type) LowerError!struct { lo: InstId, hi: InstId } {
        const size = ty.abiSize(self.zcu);
        if (size <= 8 or size > 16) return self.fail("pack_pair_size");
        const align_b = ty.abiAlignment(self.zcu).toByteUnits() orelse 1;
        if (size == 16) {
            const flags = memFlagsForAlign(align_b, false);
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            const hi = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = ptr_id, .off = 8, .flags = flags },
            });
            return .{ .lo = lo, .hi = hi };
        }
        // Sizes 9..15: copy into a zeroed 16B slot so trailing bytes in `hi` are defined zero.
        const tmp = try self.allocTempSlot(16, 8);
        const tmp_flags = memFlagsForAlign(8, false);
        try self.emitFillConstBytes(tmp, 0, 16, tmp_flags);
        try self.emitCopyBytes(tmp, ptr_id, size, tmp_flags, memFlagsForAlign(align_b, false));
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
            .load = .{ .ptr = tmp, .off = 0, .flags = tmp_flags },
        });
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
            .load = .{ .ptr = tmp, .off = 8, .flags = tmp_flags },
        });
        return .{ .lo = lo, .hi = hi };
    }

    /// Unpacks two GP scalars `(lo, hi)` (`x0:x1`) into a fresh 16B-backed `.mem` slot for a
    /// 9..16-byte non-HFA aggregate.
    fn unpackGpPairToMem(self: *LowerCtx, lo: InstId, hi: InstId, ty: Type) LowerError!LoweredVal {
        const size = ty.abiSize(self.zcu);
        if (size <= 8 or size > 16) return self.fail("unpack_pair_size");
        const align_b = @min(@max(ty.abiAlignment(self.zcu).toByteUnits() orelse 1, 8), 16);
        const slot_ptr = try self.allocTempSlot(16, align_b);
        const flags = memFlagsForAlign(align_b, false);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = lo, .off = 0, .flags = flags },
        });
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = hi, .off = 8, .flags = flags },
        });
        return .{ .mem = .{ .ptr = slot_ptr, .ty = ty } };
    }

    /// Materializes any `LoweredVal` into a memory pointer (zero-copy if already `.mem`).
    fn ensureMemPtr(self: *LowerCtx, val: LoweredVal, ty: Type) LowerError!InstId {
        if (val == .mem) return val.mem.ptr;
        const slot_ptr = try self.allocSlotForType(ty);
        const align_b = ty.abiAlignment(self.zcu).toByteUnits() orelse 1;
        try self.emitStoreVal(slot_ptr, 0, ty, val, memFlagsForAlign(align_b, false), false);
        return slot_ptr;
    }

    fn lowerRef(self: *LowerCtx, ref: Air.Inst.Ref) LowerError!LoweredVal {
        if (ref.toIndexAllowNone()) |idx| {
            const v = self.vals[@backingInt(idx)];
            if (v == .none) return self.fail("ref_none");
            return v;
        }
        const ip_idx = ref.toInterned() orelse return self.fail("ref_uninterned");
        return self.lowerInternedConst(ip_idx);
    }

    fn lowerScalarRef(self: *LowerCtx, ref: Air.Inst.Ref) LowerError!InstId {
        return switch (try self.lowerRef(ref)) {
            .scalar => |id| id,
            else => self.fail("expected_scalar"),
        };
    }

    fn lowerPair128Ref(self: *LowerCtx, ref: Air.Inst.Ref) LowerError!struct { lo: InstId, hi: InstId } {
        return switch (try self.lowerRef(ref)) {
            .pair128 => |p| .{ .lo = p.lo, .hi = p.hi },
            else => self.fail("expected_pair128"),
        };
    }

    /// Returns `b` iff every one of the low `byte_len` (1..8) little-endian bytes of `bits`
    /// equals `b` (e.g. `0` for all-zero scalars, `0xaa` for `u8`/`u32` `0xaaaa_aaaa`).
    fn uniformBytesOfU64(bits: u64, byte_len: u64) ?u8 {
        if (byte_len == 0 or byte_len > 8) return null;
        const b: u8 = @truncate(bits);
        var i: u64 = 1;
        while (i < byte_len) : (i += 1) {
            if (@as(u8, @truncate(bits >> @intCast(i * 8))) != b) return null;
        }
        return b;
    }

    /// Recursively detects whether compile-time constant `val_ip` has a uniform repeated byte
    /// pattern across all of its runtime bytes (e.g. all-zero `0`/`+0.0`/`null`/zero-struct/
    /// zero-array or uniform byte `0xaa`), enabling single-call `memset` lowering for `@splat`
    /// and large constant array initializers without `.rodata` UAV bloat.
    ///
    /// Respects instruction-level `is_safe` (e.g. `.store_safe` / `@setRuntimeSafety(true)`):
    /// when `is_safe` is true, optionals with undefined payload/len bytes (`?[]T = null`,
    /// non-payload `?T = null`) return `null` so safe-mode `0xaa` fill is preserved.
    fn uniformSplatByte(self: *const LowerCtx, val_ip: InternPool.Index, depth: u8, is_safe: bool) ?u8 {
        if (depth > 16) return null;
        const zcu = self.zcu;
        const ip = self.ip;
        const val = Value.fromInterned(val_ip);
        const ty = val.typeOf(zcu);
        if (!ty.hasRuntimeBits(zcu)) return null;
        if (val.isUndef(zcu)) return null;

        return switch (ty.zigTypeTag(zcu)) {
            .bool => if (val.toBool()) @as(u8, 1) else @as(u8, 0),
            .int, .@"enum", .error_set => blk_i: {
                const sz = ty.abiSize(zcu);
                if (sz >= 1 and sz <= 8) {
                    const sty = self.mapScalarType(ty) orelse break :blk_i null;
                    const bits = self.intConstBits(val, ty, sty) catch break :blk_i null;
                    break :blk_i uniformBytesOfU64(bits, sz);
                }
                if (sz == 16 and self.is128Int(ty)) {
                    const raw_val = switch (ip.indexToKey(val.toIntern())) {
                        .enum_tag => val.backingInt(zcu),
                        .bitpack => |bp| Value.fromInterned(bp.backing_int_val),
                        else => val,
                    };
                    if (raw_val.isUndef(zcu)) break :blk_i null;
                    var space: Value.BigIntSpace = undefined;
                    const bi_val = raw_val.toBigInt(&space, zcu);
                    var bytes: [16]u8 = @splat(0);
                    bi_val.writeTwosComplement(&bytes, .little);
                    const b0 = bytes[0];
                    for (bytes[1..]) |b| if (b != b0) break :blk_i null;
                    break :blk_i b0;
                }
                break :blk_i null;
            },
            .float => switch (ty.floatBits(zcu.getTarget())) {
                32 => uniformBytesOfU64(@as(u32, @bitCast(val.toFloat(f32, zcu))), 4),
                64 => uniformBytesOfU64(@bitCast(val.toFloat(f64, zcu)), 8),
                else => null,
            },
            .optional => blk_o: {
                if (val.isNull(zcu)) {
                    const child_ty = ty.optionalChild(zcu);
                    if (ty.isPtrLikeOptional(zcu) or child_ty.zigTypeTag(zcu) == .error_set or !child_ty.hasRuntimeBits(zcu)) {
                        break :blk_o @as(u8, 0);
                    }
                    // Optional slices (`?[]T = null`, where `.len` is undefined) and non-payload
                    // optionals (`{ payload, flag: u8 }`) only allow all-zero fill when `!is_safe`.
                    break :blk_o if (!is_safe) @as(u8, 0) else null;
                }
                if (ty.optionalReprIsPayload(zcu)) {
                    const opt = switch (ip.indexToKey(val_ip)) {
                        .opt => |o| o,
                        else => break :blk_o null,
                    };
                    break :blk_o self.uniformSplatByte(opt.val, depth + 1, is_safe);
                }
                break :blk_o null;
            },
            .@"struct" => blk_s: {
                if (ty.containerLayout(zcu) == .@"packed") {
                    const sz = ty.abiSize(zcu);
                    if (sz >= 1 and sz <= 8) {
                        const sty = self.mapScalarType(ty) orelse break :blk_s null;
                        const bits = self.intConstBits(val, ty, sty) catch break :blk_s null;
                        break :blk_s uniformBytesOfU64(bits, sz);
                    }
                    break :blk_s null;
                }
                const agg = switch (ip.indexToKey(val_ip)) {
                    .aggregate => |a| a,
                    else => break :blk_s null,
                };
                var common: ?u8 = null;
                const field_count = ty.structFieldCount(zcu);
                for (0..field_count) |fi| {
                    if (ty.structFieldIsComptime(fi, zcu)) continue;
                    const ft = ty.fieldType(fi, zcu);
                    if (!ft.hasRuntimeBits(zcu)) continue;
                    const elem_ip: InternPool.Index = switch (agg.storage) {
                        .elems => |elems| elems[fi],
                        .repeated_elem => |elem| elem,
                        .bytes => break :blk_s null,
                    };
                    const fb = self.uniformSplatByte(elem_ip, depth + 1, is_safe) orelse break :blk_s null;
                    if (common) |prev| {
                        if (prev != fb) break :blk_s null;
                    } else {
                        common = fb;
                    }
                }
                break :blk_s common;
            },
            .array => blk_a: {
                const agg = switch (ip.indexToKey(val_ip)) {
                    .aggregate => |a| a,
                    else => break :blk_a null,
                };
                const total_len = ty.arrayLenIncludingSentinel(zcu);
                if (total_len == 0) break :blk_a null;
                switch (agg.storage) {
                    .bytes => |bytes| {
                        const slice = bytes.toSlice(total_len, ip);
                        if (slice.len == 0) break :blk_a null;
                        const b0 = slice[0];
                        for (slice[1..]) |b| if (b != b0) break :blk_a null;
                        break :blk_a b0;
                    },
                    .repeated_elem => |elem| {
                        const b0 = self.uniformSplatByte(elem, depth + 1, is_safe) orelse break :blk_a null;
                        if (ty.sentinel(zcu)) |sent_val| {
                            const bs = self.uniformSplatByte(sent_val.toIntern(), depth + 1, is_safe) orelse break :blk_a null;
                            if (bs != b0) break :blk_a null;
                        }
                        break :blk_a b0;
                    },
                    .elems => |elems| {
                        var common: ?u8 = null;
                        for (0..@intCast(total_len)) |idx| {
                            const eb = self.uniformSplatByte(elems[idx], depth + 1, is_safe) orelse break :blk_a null;
                            if (common) |prev| {
                                if (prev != eb) break :blk_a null;
                            } else {
                                common = eb;
                            }
                        }
                        break :blk_a common;
                    },
                }
            },
            else => null,
        };
    }

    /// Stores an interned compile-time constant directly into `dst_ptr + base_off`.
    fn storeInternedConstInto(
        self: *LowerCtx,
        dst_ptr: InstId,
        base_off: u64,
        val_ip: InternPool.Index,
        dst_flags: MemFlags,
        is_safe: bool,
    ) LowerError!void {
        const zcu = self.zcu;
        const ip = self.ip;
        const val = Value.fromInterned(val_ip);
        const ty = val.typeOf(zcu);
        if (!ty.hasRuntimeBits(zcu)) return;

        if (val.isUndef(zcu)) {
            if (is_safe) {
                const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                try self.emitFillConstBytes(dst, 0xaa, ty.abiSize(zcu), subFlags(dst_flags, base_off));
            } else if (dst_flags.is_volatile) {
                const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                try self.emitFillConstBytes(dst, 0x00, ty.abiSize(zcu), subFlags(dst_flags, base_off));
            }
            return;
        }

        // Scalar / slice / 128-bit / AArch64 bit-transparent float fast path:
        if (self.isSliceRep(ty) or self.is128Int(ty) or self.isA64F16(ty) or self.isA64F80(ty) or self.isA64F128(ty) or self.mapScalarType(ty) != null) {
            const lv = try self.lowerInternedConst(val_ip);
            if (base_off > std.math.maxInt(i32)) return self.fail("const_store_off");
            try self.emitStoreVal(dst_ptr, @intCast(base_off), ty, lv, subFlags(dst_flags, base_off), is_safe);
            return;
        }

        switch (ip.indexToKey(val_ip)) {
            .opt => |opt| {
                const payload_ty = ty.optionalChild(zcu);
                const payload_size = payload_ty.abiSize(zcu);
                const is_non_null: u8 = if (opt.val != .none) 1 else 0;
                if (opt.val != .none and payload_ty.hasRuntimeBits(zcu)) {
                    try self.storeInternedConstInto(dst_ptr, base_off, opt.val, dst_flags, is_safe);
                } else if (is_safe and payload_ty.hasRuntimeBits(zcu)) {
                    const p = try self.emitPtrAddConst(dst_ptr, base_off);
                    try self.emitFillConstBytes(p, 0xaa, payload_size, subFlags(dst_flags, base_off));
                }
                const flag_off = base_off + payload_size;
                if (flag_off > std.math.maxInt(i32)) return self.fail("opt_flag_off");
                const flag_c = try self.func.addIconst(self.gpa, self.cur_bb, .i8, is_non_null);
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = flag_c, .off = @intCast(flag_off), .flags = subFlags(dst_flags, flag_off) },
                });
            },
            .error_union => |eu| {
                const payload_ty = ty.errorUnionPayload(zcu);
                const err_sty = self.errIntTy() orelse return self.fail("err_sty");
                const err_off = base_off + codegen.errUnionErrorOffset(payload_ty, zcu);
                const pay_off = base_off + codegen.errUnionPayloadOffset(payload_ty, zcu);
                const err_code: u64 = switch (eu.val) {
                    .err_name => |name| try self.pt.getErrorValue(name),
                    .payload => 0,
                };
                if (err_off > std.math.maxInt(i32)) return self.fail("eu_err_off");
                const ec = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, err_code);
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = ec, .off = @intCast(err_off), .flags = subFlags(dst_flags, err_off) },
                });
                switch (eu.val) {
                    .payload => |pay_ip| {
                        try self.storeInternedConstInto(dst_ptr, pay_off, pay_ip, dst_flags, is_safe);
                    },
                    .err_name => {
                        if (is_safe and payload_ty.hasRuntimeBits(zcu)) {
                            const p = try self.emitPtrAddConst(dst_ptr, pay_off);
                            try self.emitFillConstBytes(p, 0xaa, payload_ty.abiSize(zcu), subFlags(dst_flags, pay_off));
                        }
                    },
                }
            },
            .un => |un| {
                const layout = ty.unionGetLayout(zcu);
                if (layout.tag_size > 0) {
                    if (un.tag == .none) return self.fail("un_const_notag");
                    try self.storeInternedConstInto(dst_ptr, base_off + layout.tagOffset(), un.tag, dst_flags, is_safe);
                }
                if (layout.payload_size > 0) {
                    try self.storeInternedConstInto(dst_ptr, base_off + layout.payloadOffset(), un.val, dst_flags, is_safe);
                }
            },
            .aggregate => |agg| switch (ip.indexToKey(ty.toIntern())) {
                .struct_type, .tuple_type => {
                    if (ty.containerLayout(zcu) == .@"packed") return self.fail("agg_const_packed");
                    const field_count = ty.structFieldCount(zcu);
                    for (0..field_count) |fi| {
                        // Comptime fields occupy zero runtime bytes and report `structFieldOffset == 0`
                        // even when their field type has `hasRuntimeBits(zcu) == true` (e.g. `u64` or
                        // `*const [N:0]u8`); storing them would clobber offset 0 or overflow small slots.
                        if (ty.structFieldIsComptime(fi, zcu)) continue;
                        const field_ty = ty.fieldType(fi, zcu);
                        if (!field_ty.hasRuntimeBits(zcu)) continue;
                        const foff = ty.structFieldOffset(fi, zcu);
                        const elem_ip: InternPool.Index = switch (agg.storage) {
                            .elems => |elems| elems[fi],
                            .repeated_elem => |elem| elem,
                            .bytes => return self.fail("agg_struct_bytes"),
                        };
                        try self.storeInternedConstInto(dst_ptr, base_off + foff, elem_ip, dst_flags, is_safe);
                    }
                },
                .array_type => |arr| {
                    const total_len = arr.lenIncludingSentinel();
                    const elem_ty: Type = .fromInterned(arr.child);
                    const elem_size = elem_ty.abiSize(zcu);
                    if (total_len > 64) {
                        // Uniform-byte constant arrays (e.g. `[8192]u8 = @splat(0)` or zero-inited
                        // struct arrays like `[291]itemIdCompactData`) lower directly to `.memset`
                        // without materializing an 8 KiB `.rodata` UAV!
                        if (self.uniformSplatByte(val_ip, 0, is_safe)) |b| {
                            const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                            try self.emitFillConstBytes(dst, b, ty.abiSize(zcu), subFlags(dst_flags, base_off));
                            return;
                        }
                        // Large constant array: materialize as a UAV and memcpy from it!
                        const orig_ptr_ty = try self.pt.singleConstPtrType(ty);
                        const uav_idx = try self.func.addUav(self.gpa, @backingInt(val_ip), @backingInt(orig_ptr_ty.toIntern()));
                        const uav_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                            .sym = .{ .kind = .uav, .id = uav_idx },
                        });
                        const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                        const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        try self.emitCopyBytes(dst, uav_ptr, ty.abiSize(zcu), subFlags(dst_flags, base_off), memFlagsForAlign(al, false));
                        return;
                    }
                    switch (agg.storage) {
                        .bytes => |bytes| {
                            const slice = bytes.toSlice(total_len, ip);
                            for (slice, 0..) |b, idx| {
                                const b_off = base_off + idx;
                                if (b_off > std.math.maxInt(i32)) return self.fail("arr_byte_off");
                                const bc = try self.func.addIconst(self.gpa, self.cur_bb, .i8, b);
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = bc, .off = @intCast(b_off), .flags = subFlags(dst_flags, b_off) },
                                });
                            }
                        },
                        .elems => |elems| {
                            for (0..@intCast(total_len)) |idx| {
                                try self.storeInternedConstInto(dst_ptr, base_off + idx * elem_size, elems[idx], dst_flags, is_safe);
                            }
                        },
                        .repeated_elem => |elem| {
                            const repeated_bytes = arr.len * elem_size;
                            // Fast-path all-zero repeated array initializers (e.g. `@splat(0)`):
                            // emit wide 64-bit stores / `memset` instead of N scalar element stores.
                            const elem_val = Value.fromInterned(elem);
                            const is_zero_elem = !elem_val.isUndef(zcu) and blk: {
                                switch (elem_ty.zigTypeTag(zcu)) {
                                    .int => {
                                        if (elem_ty.intInfo(zcu).bits <= 64 and self.mapScalarType(elem_ty) != null) {
                                            break :blk (self.intConstBits(elem_val, elem_ty, self.mapScalarType(elem_ty).?) catch 1) == 0;
                                        }
                                        break :blk false;
                                    },
                                    .float => switch (elem_ty.floatBits(zcu.getTarget())) {
                                        32 => break :blk @as(u32, @bitCast(elem_val.toFloat(f32, zcu))) == 0,
                                        64 => break :blk @as(u64, @bitCast(elem_val.toFloat(f64, zcu))) == 0,
                                        else => break :blk false,
                                    },
                                    .bool => break :blk !elem_val.toBool(),
                                    else => break :blk false,
                                }
                            };
                            if (is_zero_elem and repeated_bytes >= 16) {
                                const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                                try self.emitFillConstBytes(dst, 0, repeated_bytes, subFlags(dst_flags, base_off));
                                if (arr.sentinel != .none) {
                                    try self.storeInternedConstInto(dst_ptr, base_off + repeated_bytes, arr.sentinel, dst_flags, is_safe);
                                }
                            } else {
                                for (0..@intCast(total_len)) |idx| {
                                    const e_ip = if (idx < arr.len) elem else arr.sentinel;
                                    try self.storeInternedConstInto(dst_ptr, base_off + idx * elem_size, e_ip, dst_flags, is_safe);
                                }
                            }
                        },
                    }
                },
                .vector_type => |vec| {
                    const total_len: u64 = vec.len;
                    const elem_ty: Type = .fromInterned(vec.child);
                    if (self.packedIntVecInfo(ty)) |pv| {
                        var packed_bits: u64 = 0;
                        const lane_mask: u64 = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
                        for (0..pv.len) |idx| {
                            const elem_ip: InternPool.Index = switch (agg.storage) {
                                .elems => |elems| elems[idx],
                                .repeated_elem => |elem| elem,
                                .bytes => |bytes| {
                                    const b = bytes.at(idx, ip);
                                    packed_bits |= (@as(u64, b) & lane_mask) << @intCast(idx * pv.elem_bits);
                                    continue;
                                },
                            };
                            const ev = Value.fromInterned(elem_ip);
                            const lane_val: u64 = if (ev.isUndef(zcu))
                                (if (is_safe) 0xaaaa_aaaa_aaaa_aaaa & lane_mask else 0)
                            else
                                (try self.intConstBits(ev, elem_ty, pv.elem_sty)) & lane_mask;
                            packed_bits |= lane_val << @intCast(idx * pv.elem_bits);
                        }
                        if (base_off > std.math.maxInt(i32)) return self.fail("vec_const_off");
                        const c = try self.func.addIconst(self.gpa, self.cur_bb, pv.store_sty, packed_bits);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = dst_ptr, .val = c, .off = @intCast(base_off), .flags = subFlags(dst_flags, base_off) },
                        });
                        return;
                    }
                    const elem_size = elem_ty.abiSize(zcu);
                    // Bit-packed vectors (e.g. `@Vector(32, bool)`, `@Vector(8, u4)`, `@Vector(4, u24)`)
                    // pack elements tighter than `elem_ty.abiSize`, so element-wise stores at
                    // `idx * elem_size` would overflow the destination slot and corrupt adjacent fields.
                    if (elem_size == 0 or elem_ty.bitSize(zcu) != elem_size * 8 or total_len * elem_size > ty.abiSize(zcu)) {
                        return self.fail("vec_const_packed");
                    }
                    if (total_len > 64) {
                        const orig_ptr_ty = try self.pt.singleConstPtrType(ty);
                        const uav_idx = try self.func.addUav(self.gpa, @backingInt(val_ip), @backingInt(orig_ptr_ty.toIntern()));
                        const uav_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                            .sym = .{ .kind = .uav, .id = uav_idx },
                        });
                        const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                        const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        try self.emitCopyBytes(dst, uav_ptr, ty.abiSize(zcu), subFlags(dst_flags, base_off), memFlagsForAlign(al, false));
                        return;
                    }
                    switch (agg.storage) {
                        .bytes => |bytes| {
                            const slice = bytes.toSlice(total_len, ip);
                            for (slice, 0..) |b, idx| {
                                const b_off = base_off + idx;
                                if (b_off > std.math.maxInt(i32)) return self.fail("arr_byte_off");
                                const bc = try self.func.addIconst(self.gpa, self.cur_bb, .i8, b);
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = bc, .off = @intCast(b_off), .flags = subFlags(dst_flags, b_off) },
                                });
                            }
                        },
                        .elems => |elems| {
                            for (0..@intCast(total_len)) |idx| {
                                try self.storeInternedConstInto(dst_ptr, base_off + idx * elem_size, elems[idx], dst_flags, is_safe);
                            }
                        },
                        .repeated_elem => |elem| {
                            for (0..@intCast(total_len)) |idx| {
                                try self.storeInternedConstInto(dst_ptr, base_off + idx * elem_size, elem, dst_flags, is_safe);
                            }
                        },
                    }
                },
                else => return self.fail("agg_const_ty"),
            },
            .int => {
                if (!self.isWideMemInt(ty)) return self.fail("mem_const_int");
                const orig_ptr_ty = try self.pt.singleConstPtrType(ty);
                const uav_idx = try self.func.addUav(self.gpa, @backingInt(val_ip), @backingInt(orig_ptr_ty.toIntern()));
                const uav_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                    .sym = .{ .kind = .uav, .id = uav_idx },
                });
                const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                try self.emitCopyBytes(dst, uav_ptr, ty.abiSize(zcu), subFlags(dst_flags, base_off), memFlagsForAlign(al, false));
            },
            else => return self.fail("mem_const_key"),
        }
    }

    fn lowerInternedConst(self: *LowerCtx, val_ip: InternPool.Index) LowerError!LoweredVal {
        const zcu = self.zcu;
        const ip = self.ip;
        const val = Value.fromInterned(val_ip);
        const ty = val.typeOf(zcu);

        if (!ty.hasRuntimeBits(zcu)) return .void;

        if (self.isSliceRep(ty)) {
            if (val.isUndef(zcu)) {
                const p = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .ptr, .{ .none = {} });
                const l = try self.func.appendInst(self.gpa, self.cur_bb, .undef, self.ptrIntTy(), .{ .none = {} });
                return .{ .slice = .{ .ptr = p, .len = l } };
            }
            if (self.isSliceLikeOptional(ty)) {
                if (val.isNull(zcu)) {
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
                    const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero } });
                    const l = try self.func.appendInst(self.gpa, self.cur_bb, .undef, self.ptrIntTy(), .{ .none = {} });
                    return .{ .slice = .{ .ptr = p, .len = l } };
                }
                if (ip.indexToKey(val_ip) == .opt) {
                    return self.lowerInternedConst(ip.indexToKey(val_ip).opt.val);
                }
                return self.fail("opt_slice_const");
            }
            if (ip.indexToKey(val_ip) == .slice) {
                const s = ip.indexToKey(val_ip).slice;
                const pv = try self.lowerInternedConst(s.ptr);
                const lv = try self.lowerInternedConst(s.len);
                if (pv == .scalar and lv == .scalar) {
                    return .{ .slice = .{ .ptr = pv.scalar, .len = lv.scalar } };
                }
            }
            return self.fail("slice_const");
        }

        if (self.is128Int(ty)) {
            const raw_val = switch (ip.indexToKey(val.toIntern())) {
                .enum_tag => val.backingInt(zcu),
                .bitpack => |bp| Value.fromInterned(bp.backing_int_val),
                else => val,
            };
            if (raw_val.isUndef(zcu)) {
                const lo = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .i64, .{ .none = {} });
                const hi = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .i64, .{ .none = {} });
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            }
            var space: Value.BigIntSpace = undefined;
            const bi_val = raw_val.toBigInt(&space, zcu);
            var bytes: [16]u8 = @splat(0);
            bi_val.writeTwosComplement(&bytes, .little);
            const lo_bits = std.mem.readInt(u64, bytes[0..8], .little);
            const hi_bits = std.mem.readInt(u64, bytes[8..16], .little);
            const lo = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lo_bits);
            const hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, hi_bits);
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        if (self.isA64F16(ty)) {
            if (val.isUndef(zcu)) {
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .i16, .{ .none = {} });
                return .{ .scalar = id };
            }
            const bits: u16 = @bitCast(val.toFloat(f16, zcu));
            const id = try self.func.addIconst(self.gpa, self.cur_bb, .i16, bits);
            return .{ .scalar = id };
        }
        if (self.isA64F80(ty) or self.isA64F128(ty)) {
            if (val.isUndef(zcu)) {
                const lo = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .i64, .{ .none = {} });
                const hi = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .i64, .{ .none = {} });
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            }
            const bits: u128 = if (self.isA64F80(ty))
                @as(u80, @bitCast(val.toFloat(f80, zcu)))
            else
                @bitCast(val.toFloat(f128, zcu));
            const lo = try self.func.addIconst(self.gpa, self.cur_bb, .i64, @truncate(bits));
            const hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, @truncate(bits >> 64));
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }

        // Push-constant pointers are tracked statically as byte offsets rather than SSA scalars.
        if (self.is_spirv_kernel and self.isPushConstPtr(ty)) {
            return self.lowerPushConstPtr(val_ip, 0);
        }
        // Workgroup-shared pointers stay tagged with their deduplicated `GpuSharedSlot` provenance.
        if (self.is_spirv_kernel and self.isSharedPtr(ty)) {
            return self.lowerSharedPtr(val_ip, 0);
        }

        if (self.mapScalarType(ty)) |sty| {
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
                .int, .@"enum", .error_set, .error_union, .@"struct", .@"union" => {
                    const bits = try self.intConstBits(val, ty, sty);
                    const id = try self.func.addIconst(self.gpa, self.cur_bb, sty, bits);
                    return .{ .scalar = id };
                },
                .float => {
                    const fbits: u64 = switch (sty) {
                        .f32 => @as(u32, @bitCast(val.toFloat(f32, zcu))),
                        .f64 => @bitCast(val.toFloat(f64, zcu)),
                        else => return self.fail("float_const"),
                    };
                    const id = try self.func.addFconst(self.gpa, self.cur_bb, sty, fbits);
                    return .{ .scalar = id };
                },
                .optional => {
                    if (self.isErrSetOptional(ty)) {
                        if (val.isNull(zcu)) {
                            const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                            return .{ .scalar = zero };
                        }
                        if (ip.indexToKey(val_ip) == .opt) {
                            return self.lowerInternedConst(ip.indexToKey(val_ip).opt.val);
                        }
                        return self.fail("opt_err_const");
                    }
                    // Pointer-like optional: null is 0, payload is the pointer value.
                    if (val.isNull(zcu)) {
                        const zero = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
                        const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero } });
                        return .{ .scalar = p };
                    }
                    if (ip.indexToKey(val_ip) == .opt) {
                        return self.lowerInternedConst(ip.indexToKey(val_ip).opt.val);
                    }
                    return self.fail("opt_ptr_const");
                },
                .pointer => {
                    return self.lowerConstPtr(val_ip, 0);
                },
                .vector => {
                    // Support zero-initialized SIMD vectors (e.g. `@splat(0)` / `.{ 0, 0, 0, 0 }`).
                    const elem_ty = ty.childType(zcu);
                    const signed_elem = self.isSignedIntType(elem_ty);
                    const key = ip.indexToKey(val_ip);
                    if (key == .aggregate) {
                        const is_all_zero = switch (key.aggregate.storage) {
                            .repeated_elem => |e| blk: {
                                if (elem_ty.zigTypeTag(zcu) != .int) break :blk false;
                                const ev = Value.fromInterned(e);
                                if (ev.isUndef(zcu)) break :blk false;
                                break :blk if (signed_elem) ev.toSignedInt(zcu) == 0 else ev.toUnsignedInt(zcu) == 0;
                            },
                            .elems => |elems| blk: {
                                if (elem_ty.zigTypeTag(zcu) != .int) break :blk false;
                                for (elems) |e| {
                                    const ev = Value.fromInterned(e);
                                    if (ev.isUndef(zcu)) break :blk false;
                                    const z = if (signed_elem) ev.toSignedInt(zcu) == 0 else ev.toUnsignedInt(zcu) == 0;
                                    if (!z) break :blk false;
                                }
                                break :blk true;
                            },
                            .bytes => |b| blk: {
                                for (b.toSlice(ty.vectorLen(zcu), ip)) |byte| {
                                    if (byte != 0) break :blk false;
                                }
                                break :blk true;
                            },
                        };
                        if (is_all_zero) {
                            const id = try self.func.appendInst(self.gpa, self.cur_bb, .vzero, sty, .{ .none = {} });
                            return .{ .scalar = id };
                        }
                    }
                    // Materialize non-zero 16-byte / 32-byte SIMD vector constants from a `.rodata` UAV
                    // via `.sym_addr` + `.load .v128/.v256` (endian-exact across all element types and
                    // aggregate storages: `.repeated_elem`, `.elems`, `.bytes`).
                    if (((sty == .v128 and ty.abiSize(zcu) == 16) or (sty == .v256 and ty.abiSize(zcu) == 32)) and !val.isUndef(zcu)) {
                        const orig_ptr_ty = try self.pt.singleConstPtrType(ty);
                        const uav_idx = try self.func.addUav(self.gpa, @backingInt(val_ip), @backingInt(orig_ptr_ty.toIntern()));
                        const uav_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                            .sym = .{ .kind = .uav, .id = uav_idx },
                        });
                        const default_al: u32 = if (sty == .v256) 32 else 16;
                        const al = ty.abiAlignment(zcu).toByteUnits() orelse default_al;
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                            .load = .{ .ptr = uav_ptr, .off = 0, .flags = memFlagsForAlign(al, false) },
                        });
                        return .{ .scalar = id };
                    }
                    return self.fail("vec_const");
                },
                else => return self.fail("scalar_const_tag"),
            }
        }

        if (self.isSupportedMemType(ty) or self.wideIntVecInfo(ty) != null or self.packedIntVecInfo(ty) != null) {
            // Compile-time constant arrays (e.g. lookup tables indexed via `array_elem_val`)
            // and large constant aggregates (>16B) are read-only values in AIR: emit a direct
            // `.rodata` UAV symbol address instead of allocating a stack slot and copying/storing
            // every element inside the current basic block (which could be inside a hot loop!).
            // Small non-array constants (<=16B) keep stack-slot materialization so SROA/mem2reg
            // can fold individual field reads directly to scalar immediates.
            if (!val.isUndef(zcu) and (ty.zigTypeTag(zcu) == .array or ty.abiSize(zcu) > 16)) {
                const orig_ptr_ty = try self.pt.singleConstPtrType(ty);
                const uav_idx = try self.func.addUav(self.gpa, @backingInt(val_ip), @backingInt(orig_ptr_ty.toIntern()));
                const uav_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                    .sym = .{ .kind = .uav, .id = uav_idx },
                });
                return .{ .mem = .{ .ptr = uav_ptr, .ty = ty } };
            }
            const slot_ptr = try self.allocSlotForType(ty);
            const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
            try self.storeInternedConstInto(slot_ptr, 0, val_ip, memFlagsForAlign(al, false), false);
            return .{ .mem = .{ .ptr = slot_ptr, .ty = ty } };
        }

        return self.fail("interned_const_ty");
    }

    /// Resolves a compile-time `push_constant` pointer derivation (`.nav`, `.field`, `.arr_elem`)
    /// into a flat byte offset inside the SPIR-V push-constant root block.
    fn lowerPushConstPtr(self: *LowerCtx, ptr_ip: InternPool.Index, extra_offset: u64) LowerError!LoweredVal {
        const zcu = self.zcu;
        const ip = self.ip;
        const key = ip.indexToKey(ptr_ip);
        if (key != .ptr) return self.fail("push_const_ptr_key");
        const p = key.ptr;
        if (!self.isPushConstPtr(.fromInterned(p.ty))) return self.fail("push_const_ptr_ty");
        const total_off = std.math.add(u64, p.byte_offset, extra_offset) catch return self.fail("push_const_off_ovf");
        switch (p.base_addr) {
            .nav => |nav| {
                const nav_obj = ip.getNav(nav);
                if (nav_obj.getExtern(ip) == null) return self.fail("push_const_non_extern");
                const resolved = nav_obj.resolved orelse return self.fail("push_const_unresolved");
                if (resolved.@"addrspace" != .push_constant) return self.fail("push_const_bad_as");
                if (self.push_const_nav) |prev| {
                    if (prev != nav) return self.fail("multiple_push_const_navs");
                } else {
                    self.push_const_nav = nav;
                }
                if (total_off > std.math.maxInt(u32)) return self.fail("push_const_off_u32");
                return .{ .push_const_ptr = @intCast(total_off) };
            },
            .field => |field| {
                const base_ty = Value.fromInterned(field.base).typeOf(zcu).childType(zcu);
                const field_off: u64 = switch (base_ty.zigTypeTag(zcu)) {
                    .@"struct" => if (base_ty.containerLayout(zcu) != .@"packed") blk: {
                        if (base_ty.structFieldIsComptime(@intCast(field.index), zcu)) return self.fail("push_const_comptime_field");
                        break :blk base_ty.structFieldOffset(@intCast(field.index), zcu);
                    } else return self.fail("push_const_packed_field"),
                    .@"union" => if (base_ty.containerLayout(zcu) != .@"packed")
                        base_ty.unionGetLayout(zcu).payloadOffset()
                    else
                        return self.fail("push_const_packed_union"),
                    else => return self.fail("push_const_field_base"),
                };
                return self.lowerPushConstPtr(field.base, std.math.add(u64, total_off, field_off) catch return self.fail("push_const_off_ovf"));
            },
            .arr_elem => |arr_elem| {
                const base_ty = Value.fromInterned(arr_elem.base).typeOf(zcu).childType(zcu);
                const elem_size = base_ty.childType(zcu).abiSize(zcu);
                const elem_off = std.math.mul(u64, arr_elem.index, elem_size) catch return self.fail("push_const_arr_ovf");
                return self.lowerPushConstPtr(arr_elem.base, std.math.add(u64, total_off, elem_off) catch return self.fail("push_const_off_ovf"));
            },
            else => return self.fail("push_const_ptr_base"),
        }
    }

    /// Resolves a compile-time `addrspace(.shared)` pointer derivation (`.nav`, `.arr_elem`)
    /// into a deduplicated `GpuSharedSlot` + `gpu_shared_ptr(slot, byte_off)` instruction.
    ///
    /// Deduplicating by `Nav.Index` ensures every reference to the same workgroup array
    /// targets a single SPIR-V `Workgroup` `OpVariable`, regardless of indexing form.
    fn lowerSharedPtr(self: *LowerCtx, ptr_ip: InternPool.Index, extra_offset: u64) LowerError!LoweredVal {
        const zcu = self.zcu;
        const ip = self.ip;
        const key = ip.indexToKey(ptr_ip);
        if (key != .ptr) return self.fail("shared_ptr_key");
        const p = key.ptr;
        if (!self.isSharedPtr(.fromInterned(p.ty))) return self.fail("shared_ptr_ty");
        const total_off = std.math.add(u64, p.byte_offset, extra_offset) catch return self.fail("shared_off_ovf");
        switch (p.base_addr) {
            .nav => |nav| {
                const nav_obj = ip.getNav(nav);
                if (nav_obj.getExtern(ip) == null) return self.fail("shared_non_extern");
                const resolved = nav_obj.resolved orelse return self.fail("shared_unresolved");
                if (resolved.@"addrspace" != .shared) return self.fail("shared_bad_as");
                const nav_ty: Type = .fromInterned(resolved.type);
                if (nav_ty.zigTypeTag(zcu) != .array) return self.fail("shared_non_array");
                const arr_len = nav_ty.arrayLen(zcu);
                if (arr_len == 0 or arr_len > std.math.maxInt(u32)) return self.fail("shared_arr_len");
                const elem_ty = nav_ty.childType(zcu);
                const elem_sty = self.mapScalarType(elem_ty) orelse return self.fail("shared_elem_ty");
                switch (elem_sty) {
                    .i8, .i16, .i32, .i64, .f32, .f64 => {},
                    else => return self.fail("shared_elem_ty"),
                }
                const elem_bytes = elem_sty.byteSize(self.target);
                if (elem_bytes == 0 or total_off > std.math.maxInt(u32) or (total_off % elem_bytes) != 0) {
                    return self.fail("shared_off_align");
                }
                const align_bytes: u64 = nav_ty.abiAlignment(zcu).toByteUnits() orelse elem_bytes;
                if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
                    return self.fail("shared_align");
                }
                const slot: ir.SlotId = if (self.shared_nav_slots.get(nav)) |existing|
                    existing
                else blk: {
                    // Reject distinct `addrspace(.shared)` extern navs that share the same
                    // symbol name so differently typed declarations cannot collide across backends.
                    const nav_name = nav_obj.getExtern(ip).?.name.toSlice(ip);
                    var prev_it = self.shared_nav_slots.keyIterator();
                    while (prev_it.next()) |prev_nav| {
                        if (ip.getNav(prev_nav.*).getExtern(ip)) |prev_ext| {
                            if (std.mem.eql(u8, prev_ext.name.toSlice(ip), nav_name)) {
                                return self.fail("shared_name_collision");
                            }
                        }
                    }
                    const id = try self.func.addGpuSharedSlot(self.gpa, .{
                        .elem_ty = elem_sty,
                        .len = @intCast(arr_len),
                        .alignment = @intCast(align_bytes),
                    });
                    try self.shared_nav_slots.put(self.gpa, nav, id);
                    break :blk id;
                };
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_shared_ptr, .ptr, .{
                    .slot_off = .{ .slot = slot, .off = @intCast(total_off) },
                });
                return .{ .shared_ptr = .{ .slot = slot, .ptr = ptr_id } };
            },
            .arr_elem => |arr_elem| {
                const base_ty = Value.fromInterned(arr_elem.base).typeOf(zcu).childType(zcu);
                const elem_size = base_ty.childType(zcu).abiSize(zcu);
                const elem_off = std.math.mul(u64, arr_elem.index, elem_size) catch return self.fail("shared_arr_ovf");
                return self.lowerSharedPtr(arr_elem.base, std.math.add(u64, total_off, elem_off) catch return self.fail("shared_off_ovf"));
            },
            else => return self.fail("shared_ptr_base"),
        }
    }

    fn lowerConstPtr(self: *LowerCtx, ptr_ip: InternPool.Index, extra_offset: u64) LowerError!LoweredVal {
        const zcu = self.zcu;
        const ip = self.ip;
        const key = ip.indexToKey(ptr_ip);
        if (key != .ptr) return self.fail("const_ptr_key");
        const p = key.ptr;
        if (!self.isSupportedScalarPtr(.fromInterned(p.ty))) return self.fail("const_ptr_unsup");
        const total_off = std.math.add(u64, p.byte_offset, extra_offset) catch return self.fail("const_ptr_off_ovf");
        switch (p.base_addr) {
            .int => {
                if (self.target.ptr_bits == 32 and total_off > std.math.maxInt(u32)) return self.fail("const_ptr_int32");
                const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), total_off);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
                return .{ .scalar = ptr_id };
            },
            .nav => |nav| {
                const nav_obj = ip.getNav(nav);
                const resolved = nav_obj.resolved orelse return self.fail("const_ptr_nav_unresolved");
                if (resolved.@"threadlocal") return self.fail("const_ptr_tls");
                const is_extern = nav_obj.getExtern(ip) != null;
                const nav_ty: Type = .fromInterned(resolved.type);
                if (!nav_ty.isRuntimeFnOrHasRuntimeBits(zcu) and !is_extern) {
                    return self.emitDanglingZstPtr(zcu.navAlignment(nav), total_off);
                }
                const base_id = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                    .sym = .{ .kind = .nav, .id = @backingInt(nav), .is_extern = is_extern },
                });
                return .{ .scalar = try self.emitPtrAddConst(base_id, total_off) };
            },
            .uav => |uav| {
                const uav_ty = Value.fromInterned(uav.val).typeOf(zcu);
                if (!uav_ty.isRuntimeFnOrHasRuntimeBits(zcu)) {
                    const alignment = Type.fromInterned(uav.orig_ty).ptrAlignment(zcu);
                    return self.emitDanglingZstPtr(alignment, total_off);
                }
                const uav_idx = try self.func.addUav(self.gpa, @backingInt(uav.val), @backingInt(uav.orig_ty));
                const base_id = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                    .sym = .{ .kind = .uav, .id = uav_idx },
                });
                return .{ .scalar = try self.emitPtrAddConst(base_id, total_off) };
            },
            .opt_payload => |opt_ptr| {
                return self.lowerConstPtr(opt_ptr, total_off);
            },
            .eu_payload => |eu_ptr| {
                const eu_ty = Value.fromInterned(eu_ptr).typeOf(zcu).childType(zcu);
                const pay_off = codegen.errUnionPayloadOffset(eu_ty.errorUnionPayload(zcu), zcu);
                return self.lowerConstPtr(eu_ptr, std.math.add(u64, total_off, pay_off) catch return self.fail("const_ptr_eu_ovf"));
            },
            .field => |field| {
                const base_ty = Value.fromInterned(field.base).typeOf(zcu).childType(zcu);
                const field_off: u64 = switch (base_ty.zigTypeTag(zcu)) {
                    .pointer => blk: {
                        if (!self.isSliceType(base_ty)) return self.fail("const_ptr_field_ptr");
                        break :blk switch (field.index) {
                            Value.slice_ptr_index => 0,
                            Value.slice_len_index => self.target.ptrBytes(),
                            else => return self.fail("const_ptr_field_slice_idx"),
                        };
                    },
                    .@"struct" => if (base_ty.containerLayout(zcu) != .@"packed") blk: {
                        // Comptime fields have no runtime storage and report `structFieldOffset == 0`.
                        if (base_ty.structFieldIsComptime(@intCast(field.index), zcu)) return self.fail("const_ptr_comptime_field");
                        break :blk base_ty.structFieldOffset(@intCast(field.index), zcu);
                    } else return self.fail("const_ptr_packed_field"),
                    .@"union" => if (base_ty.containerLayout(zcu) != .@"packed")
                        base_ty.unionGetLayout(zcu).payloadOffset()
                    else
                        return self.fail("const_ptr_packed_union"),
                    else => return self.fail("const_ptr_field_base"),
                };
                return self.lowerConstPtr(field.base, std.math.add(u64, total_off, field_off) catch return self.fail("const_ptr_field_ovf"));
            },
            .arr_elem => |arr_elem| {
                const base_ty = Value.fromInterned(arr_elem.base).typeOf(zcu).childType(zcu);
                const elem_size = base_ty.childType(zcu).abiSize(zcu);
                const elem_off = std.math.mul(u64, arr_elem.index, elem_size) catch return self.fail("const_ptr_arr_ovf");
                return self.lowerConstPtr(arr_elem.base, std.math.add(u64, total_off, elem_off) catch return self.fail("const_ptr_arr_ovf"));
            },
            else => return self.fail("const_ptr_base"),
        }
    }

    /// Emits an aligned `0xaa...` dangling pointer immediate for a zero-sized `.nav` or `.uav`
    /// constant pointer (matching upstream `codegen.lowerValue`). Linkers (especially COFF) never
    /// allocate storage or symbol nodes for zero-bit values, so emitting `.sym_addr` relocations
    /// to them causes undefined-symbol errors or crashes during relocation resolution.
    fn emitDanglingZstPtr(
        self: *LowerCtx,
        alignment: InternPool.Alignment,
        byte_off: u64,
    ) LowerError!LoweredVal {
        const ptr_bits = self.target.ptr_bits;
        if (ptr_bits == 32 and byte_off > std.math.maxInt(u32)) return self.fail("const_ptr_zst_off32");
        const eff_align: InternPool.Alignment = if (alignment == .none) .@"1" else alignment;
        // Require `log2_align <= ptr_bits - 2` so `eff_align.forward(0xaa...)` cannot overflow
        // `u64` or wrap a 32-bit pointer to 0 (Zig's max language alignment is `1 << 29`).
        if (ptr_bits < 2 or @backingInt(eff_align) >= ptr_bits - 1) return self.fail("const_ptr_zst_align");
        // Create the `0xaa...` bit pattern (0xaaaaaaaa for 32-bit, 0xaaaaaaaaaaaaaaaa for 64-bit),
        // align forward to `eff_align`, then apply any derived constant byte offset.
        const undef_ptr_bits: u64 = @intCast((@as(u66, 1) << @intCast(ptr_bits + 1)) / 3);
        const aligned_base = eff_align.forward(undef_ptr_bits);
        const addr: u64 = if (ptr_bits == 32)
            @as(u32, @truncate(aligned_base)) +% @as(u32, @truncate(byte_off))
        else
            aligned_base +% byte_off;
        const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), addr);
        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
        return .{ .scalar = ptr_id };
    }

    fn emitPtrAddConst(self: *LowerCtx, base: InstId, byte_off: u64) LowerError!InstId {
        if (byte_off == 0) return base;
        if (self.target.ptr_bits == 32 and byte_off > std.math.maxInt(u32)) return self.fail("ptr_add_32");
        const off_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), byte_off);
        return self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
            .bin = .{ .a = base, .b = off_c },
        });
    }

    fn emitPtrSubConst(self: *LowerCtx, base: InstId, byte_off: u64) LowerError!InstId {
        if (byte_off == 0) return base;
        const neg_off: u64 = 0 -% byte_off;
        if (self.target.ptr_bits == 32) {
            if (byte_off > std.math.maxInt(u32)) return self.fail("ptr_sub_32");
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
            return self.fail("scaled_idx_ty");

        if (elem_size == 1) return widened;
        if (self.target.ptr_bits == 32 and elem_size > std.math.maxInt(u32)) return self.fail("scaled_idx_32");
        const scale_c = try self.func.addIconst(self.gpa, self.cur_bb, pit, elem_size);
        return self.func.appendInst(self.gpa, self.cur_bb, .mul, pit, .{
            .bin = .{ .a = widened, .b = scale_c },
        });
    }

    fn emitIsNull(self: *LowerCtx, opt_val: LoweredVal, opt_ty: Type, invert: bool) LowerError!InstId {
        const zcu = self.zcu;
        const cond: ICmpCond = if (invert) .ne else .eq;
        if (self.isSupportedPtrLikeOptional(opt_ty)) {
            if (opt_val != .scalar) return self.fail("isnull_ptr_val");
            const zero_int = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
            const zero_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero_int } });
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = opt_val.scalar, .b = zero_ptr },
            });
        }
        if (self.isErrSetOptional(opt_ty)) {
            if (opt_val != .scalar) return self.fail("isnull_err_val");
            const sty = self.func.instConst(opt_val.scalar).ty;
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = opt_val.scalar, .b = zero },
            });
        }
        if (self.isSliceLikeOptional(opt_ty)) {
            if (opt_val != .slice) return self.fail("isnull_slice_val");
            const zero_int = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
            const zero_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero_int } });
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = opt_val.slice.ptr, .b = zero_ptr },
            });
        }
        // Non-ptr optional: `is_non_null` flag byte at offset `child.abiSize`.
        if (opt_val != .mem) return self.fail("isnull_mem_val");
        const child_size = opt_ty.optionalChild(zcu).abiSize(zcu);
        if (child_size > std.math.maxInt(i32)) return self.fail("isnull_off");
        const flag = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
            .load = .{ .ptr = opt_val.mem.ptr, .off = @intCast(child_size), .flags = MemFlags.fromAlign(1) },
        });
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 0);
        return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = cond, .a = flag, .b = zero },
        });
    }

    fn emitIsNullPtr(self: *LowerCtx, ptr_id: InstId, opt_ptr_ty: Type, invert: bool) LowerError!InstId {
        const zcu = self.zcu;
        if (!self.isSupportedScalarPtr(opt_ptr_ty)) return self.fail("isnull_ptr_ty");
        const opt_ty = opt_ptr_ty.childType(zcu);
        const flags = try self.memFlagsForPtr(opt_ptr_ty);
        const cond: ICmpCond = if (invert) .ne else .eq;
        if (self.isSupportedPtrLikeOptional(opt_ty) or self.isSliceLikeOptional(opt_ty)) {
            const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            const zero_int = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
            const zero_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero_int } });
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = p, .b = zero_ptr },
            });
        }
        if (self.isErrSetOptional(opt_ty)) {
            const err_sty = self.errIntTy() orelse return self.fail("isnull_ptr_err");
            const e = try self.func.appendInst(self.gpa, self.cur_bb, .load, err_sty, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = e, .b = zero },
            });
        }
        const child_size = opt_ty.optionalChild(zcu).abiSize(zcu);
        if (child_size > std.math.maxInt(i32)) return self.fail("isnull_ptr_off");
        const flag = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
            .load = .{ .ptr = ptr_id, .off = @intCast(child_size), .flags = subFlags(flags, child_size) },
        });
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 0);
        return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = cond, .a = flag, .b = zero },
        });
    }

    fn emitErrCodeOfEu(self: *LowerCtx, eu_val: LoweredVal, eu_ty: Type) LowerError!InstId {
        const zcu = self.zcu;
        const payload_ty = eu_ty.errorUnionPayload(zcu);
        if (!payload_ty.hasRuntimeBits(zcu)) {
            if (eu_val != .scalar) return self.fail("eu_void_scalar");
            return eu_val.scalar;
        }
        if (eu_val != .mem) return self.fail("eu_mem");
        const err_sty = self.errIntTy() orelse return self.fail("eu_err_sty");
        const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
        if (err_off > std.math.maxInt(i32)) return self.fail("eu_err_off");
        const al = eu_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        return self.func.appendInst(self.gpa, self.cur_bb, .load, err_sty, .{
            .load = .{ .ptr = eu_val.mem.ptr, .off = @intCast(err_off), .flags = subFlags(memFlagsForAlign(al, false), err_off) },
        });
    }

    fn emitErrCodeOfEuPtr(self: *LowerCtx, ptr_id: InstId, eu_ptr_ty: Type) LowerError!InstId {
        const zcu = self.zcu;
        if (!self.isSupportedScalarPtr(eu_ptr_ty)) return self.fail("eu_ptr_ty");
        const eu_ty = eu_ptr_ty.childType(zcu);
        const payload_ty = eu_ty.errorUnionPayload(zcu);
        const err_sty = self.errIntTy() orelse return self.fail("eu_ptr_err_sty");
        const flags = try self.memFlagsForPtr(eu_ptr_ty);
        const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
        if (err_off > std.math.maxInt(i32)) return self.fail("eu_ptr_err_off");
        return self.func.appendInst(self.gpa, self.cur_bb, .load, err_sty, .{
            .load = .{ .ptr = ptr_id, .off = @intCast(err_off), .flags = subFlags(flags, err_off) },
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
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline, .prefetch => {
                    self.vals[bi] = .void;
                },
                .err_return_trace, .set_err_return_trace, .save_err_return_trace_index => {
                    if (self.any_error_tracing) return self.fail("err_ret_trace_active");
                    self.vals[bi] = .void;
                },
                .arg => {
                    const arg_ty = datas[bi].arg.ty;
                    self.vals[bi] = try self.lowerArg(arg_ty);
                },
                .ret_ptr => {
                    const ptr_ty = datas[bi].ty;
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("ret_ptr_ty");
                    const ret_ty = ptr_ty.childType(zcu);
                    if (!ret_ty.hasRuntimeBits(zcu)) {
                        const align_bytes = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
                        if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
                            return self.fail("ret_ptr_zst_align");
                        }
                        const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0xaaaa_0000);
                        const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
                        self.vals[bi] = .{ .scalar = p };
                    } else if (self.fn_ret_abi == .sret) {
                        assert(self.sret_ptr != .none);
                        self.vals[bi] = .{ .scalar = self.sret_ptr };
                    } else {
                        const slot_ptr = try self.allocSlotForType(ret_ty);
                        self.vals[bi] = .{ .scalar = slot_ptr };
                    }
                },
                .alloc => {
                    const ptr_ty = datas[bi].ty;
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("alloc_ptr_ty");
                    const child_ty = ptr_ty.childType(zcu);
                    const align_bytes = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
                    if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
                        return self.fail("alloc_align");
                    }
                    if (!child_ty.hasRuntimeBits(zcu)) {
                        const aligned_sentinel: u64 = 0xaaaa_0000;
                        assert(aligned_sentinel % align_bytes == 0);
                        const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), aligned_sentinel);
                        const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
                        self.vals[bi] = .{ .scalar = p };
                    } else {
                        const size = child_ty.abiSize(zcu);
                        if (size > self.maxStackAllocSize()) return self.fail("alloc_size_huge");
                        const max_align: u64 = if (self.isAarch64()) 32768 else if (self.mapVectorType(child_ty) != null or self.wideIntVecInfo(child_ty) != null) 32 else 16;
                        if (align_bytes > max_align) return self.fail("alloc_align_gt16");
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
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (self.isVectorElemPtr(ptr_ty)) {
                        const info = ptr_ty.ptrInfo(zcu);
                        const elem_ty = ptr_ty.childType(zcu);
                        if (val_ty.toIntern() != elem_ty.toIntern()) return self.fail("vec_elem_load_ty");
                        const elem_idx: u64 = @backingInt(info.flags.vector_index);
                        const align_b = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
                        const base_ptr_id = try self.lowerScalarRef(ty_op.operand);
                        if (val_ty.abiSize(zcu) * 8 != val_ty.bitSize(zcu)) {
                            const ob = self.packedVecElemBits(val_ty) orelse return self.fail("vec_elem_load_ty");
                            const elem_sty = self.mapScalarType(val_ty) orelse return self.fail("vec_elem_load_ty");
                            const store_sty = packedStoreStyForBits(@as(u64, info.packed_offset.host_size) * ob) orelse return self.fail("vec_elem_load_ty");
                            const flags = memFlagsForAlign(align_b, ptr_ty.isVolatilePtr(zcu));
                            const raw = try self.func.appendInst(self.gpa, self.cur_bb, .load, store_sty, .{
                                .load = .{ .ptr = base_ptr_id, .off = 0, .flags = flags },
                            });
                            const raw64 = if (store_sty == .i64) raw else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw } });
                            const bit_off = elem_idx * ob;
                            const shifted = if (bit_off == 0) raw64 else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = raw64, .b = sh } });
                            };
                            const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, (@as(u64, 1) << @intCast(ob)) - 1);
                            const masked = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = mask_c } });
                            const res = if (elem_sty == .i64) masked else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, elem_sty, .{ .un = .{ .a = masked } });
                            self.vals[bi] = .{ .scalar = res };
                            continue;
                        }
                        const off: u64 = elem_idx * val_ty.abiSize(zcu);
                        const off_i32 = std.math.cast(i32, off) orelse return self.fail("vec_elem_load_off");
                        const flags = subFlags(memFlagsForAlign(align_b, ptr_ty.isVolatilePtr(zcu)), off);
                        self.vals[bi] = try self.emitLoadVal(base_ptr_id, off_i32, val_ty, flags);
                        continue;
                    }
                    if (self.isSupportedPackedPtr(ptr_ty)) {
                        self.vals[bi] = try self.lowerPackedLoad(ty_op.operand, ptr_ty, val_ty);
                        continue;
                    }
                    if (self.isPushConstPtr(ptr_ty)) {
                        if (!self.is_spirv_kernel) return self.fail("push_const_non_kernel");
                        const sty = self.mapScalarType(val_ty) orelse return self.fail("push_const_load_ty");
                        // Restrict frontend push-constant loads to 32/64-bit scalars and pointers;
                        // sub-word types (bool/i8/i16) risk adjacent-byte bleed or unmasked ABI layout.
                        switch (sty) {
                            .i32, .i64, .f32, .f64, .ptr => {},
                            else => return self.fail("push_const_load_ty"),
                        }
                        const byte_off = switch (try self.lowerRef(ty_op.operand)) {
                            .push_const_ptr => |off| off,
                            else => return self.fail("push_const_load_origin"),
                        };
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_push_const, sty, .{
                            .gpu_push_const = byte_off,
                        });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.isSharedPtr(ptr_ty)) {
                        if (!self.is_spirv_kernel) return self.fail("shared_non_kernel");
                        const sty = self.mapScalarType(val_ty) orelse return self.fail("shared_load_ty");
                        if (sty == .void or sty.isVector() or sty == .i128) return self.fail("shared_load_ty");
                        const sp = switch (try self.lowerRef(ty_op.operand)) {
                            .shared_ptr => |s| s,
                            else => return self.fail("shared_load_origin"),
                        };
                        const slot = self.func.gpu_shared_slots.items[sp.slot.index()];
                        if (sty == .i1 and slot.elem_ty != .i8) return self.fail("shared_load_ty");
                        if (sty != .i1 and sty.byteSize(self.target) != slot.elem_ty.byteSize(self.target)) {
                            return self.fail("shared_load_ty");
                        }
                        const flags = try self.memFlagsForSharedPtr(ptr_ty);
                        self.vals[bi] = try self.emitLoadVal(sp.ptr, 0, val_ty, flags);
                        continue;
                    }
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("load_ptr_ty");
                    const flags = try self.memFlagsForPtr(ptr_ty);
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    self.vals[bi] = try self.emitLoadVal(ptr_id, 0, val_ty, flags);
                },
                .atomic_load => {
                    const al = datas[bi].atomic_load;
                    const ptr_ty = self.air.typeOf(al.ptr, ip);
                    const val_ty = self.air.typeOfIndex(inst, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("atomic_load_ptr");
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const sty = self.mapScalarType(val_ty) orelse return self.fail("atomic_load_ty");
                    if (sty.isFloat() or sty.isVector()) return self.fail("atomic_load_sty");
                    var flags = try self.memFlagsForPtr(ptr_ty);
                    if (flags.alignment() < sty.byteSize(self.target)) return self.fail("atomic_load_align");
                    flags.is_atomic = true;
                    const ptr_id = try self.lowerScalarRef(al.ptr);
                    if (sty == .i1) {
                        // Lower atomic `bool`/`enum(u1)` loads as a 1-byte atomic load (`ldarb` on AArch64,
                        // `mov` on x86_64) followed by `trunc` to `.i1` so the SSA value stays canonical 0/1.
                        const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
                            .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                        });
                        const tr = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i1, .{
                            .un = .{ .a = ld },
                        });
                        self.vals[bi] = .{ .scalar = tr };
                    } else {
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
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (self.isVectorElemPtr(ptr_ty)) {
                        const info = ptr_ty.ptrInfo(zcu);
                        const elem_ty = ptr_ty.childType(zcu);
                        if (val_ty.toIntern() != elem_ty.toIntern()) return self.fail("vec_elem_store_ty");
                        if (tag == .store and !ptr_ty.isVolatilePtr(zcu)) {
                            if (bin.rhs.toInterned()) |rhs_ip| {
                                if (Value.fromInterned(rhs_ip).isUndef(zcu)) {
                                    self.vals[bi] = .void;
                                    continue;
                                }
                            }
                        }
                        const elem_idx: u64 = @backingInt(info.flags.vector_index);
                        const align_b = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
                        const base_ptr_id = try self.lowerScalarRef(bin.lhs);
                        const rhs = try self.lowerRef(bin.rhs);
                        if (val_ty.abiSize(zcu) * 8 != val_ty.bitSize(zcu)) {
                            const ob = self.packedVecElemBits(val_ty) orelse return self.fail("vec_elem_store_ty");
                            const elem_sty = self.mapScalarType(val_ty) orelse return self.fail("vec_elem_store_ty");
                            const store_sty = packedStoreStyForBits(@as(u64, info.packed_offset.host_size) * ob) orelse return self.fail("vec_elem_store_ty");
                            const raw_rhs = if (rhs == .scalar) rhs.scalar else return self.fail("vec_elem_store_ty");
                            const val_id = try self.resolveSafeVal(tag == .store_safe, raw_rhs);
                            const val64 = if (elem_sty == .i64) val_id else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = val_id } });
                            const flags = memFlagsForAlign(align_b, ptr_ty.isVolatilePtr(zcu));
                            const cur = try self.func.appendInst(self.gpa, self.cur_bb, .load, store_sty, .{
                                .load = .{ .ptr = base_ptr_id, .off = 0, .flags = flags },
                            });
                            const cur64 = if (store_sty == .i64) cur else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = cur } });
                            const bit_off = elem_idx * ob;
                            const lane_mask: u64 = (@as(u64, 1) << @intCast(ob)) - 1;
                            const clr_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, ~(lane_mask << @intCast(bit_off)));
                            const cleared = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = cur64, .b = clr_c } });
                            const m_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
                            const masked_val = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = val64, .b = m_c } });
                            const placed = if (bit_off == 0) masked_val else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = masked_val, .b = sh } });
                            };
                            const merged = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = cleared, .b = placed } });
                            const out_val = if (store_sty == .i64) merged else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, store_sty, .{ .un = .{ .a = merged } });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = base_ptr_id, .val = out_val, .off = 0, .flags = flags },
                            });
                            self.vals[bi] = .void;
                            continue;
                        }
                        const off: u64 = elem_idx * val_ty.abiSize(zcu);
                        const off_i32 = std.math.cast(i32, off) orelse return self.fail("vec_elem_store_off");
                        const flags = subFlags(memFlagsForAlign(align_b, ptr_ty.isVolatilePtr(zcu)), off);
                        try self.emitStoreVal(base_ptr_id, off_i32, val_ty, rhs, flags, tag == .store_safe);
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (self.isSupportedPackedPtr(ptr_ty)) {
                        try self.lowerPackedStore(bin.lhs, ptr_ty, bin.rhs, val_ty, tag == .store_safe);
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (self.isSharedPtr(ptr_ty)) {
                        if (!self.is_spirv_kernel) return self.fail("shared_non_kernel");
                        const sty = self.mapScalarType(val_ty) orelse return self.fail("shared_store_ty");
                        if (sty == .void or sty.isVector() or sty == .i128) return self.fail("shared_store_ty");
                        const sp = switch (try self.lowerRef(bin.lhs)) {
                            .shared_ptr => |s| s,
                            else => return self.fail("shared_store_origin"),
                        };
                        const slot = self.func.gpu_shared_slots.items[sp.slot.index()];
                        if (sty == .i1 and slot.elem_ty != .i8) return self.fail("shared_store_ty");
                        if (sty != .i1 and sty.byteSize(self.target) != slot.elem_ty.byteSize(self.target)) {
                            return self.fail("shared_store_ty");
                        }
                        const flags = try self.memFlagsForSharedPtr(ptr_ty);
                        const rhs = try self.lowerRef(bin.rhs);
                        try self.emitStoreVal(sp.ptr, 0, val_ty, rhs, flags, tag == .store_safe);
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("store_ptr_ty");
                    const is_safe = tag == .store_safe;
                    const flags = try self.memFlagsForPtr(ptr_ty);
                    // In unsafe/ReleaseFast (`.store`, NOT `.store_safe`), storing `undefined` through
                    // a non-volatile pointer is a no-op (matching `lowerMemset` and `storeInternedConstInto`).
                    // Volatile stores and `.store_safe` (which writes `0xaa` poison) are NEVER skipped.
                    if (!is_safe and !flags.is_volatile) {
                        if (bin.rhs.toInterned()) |rhs_ip| {
                            if (Value.fromInterned(rhs_ip).isUndef(zcu)) {
                                self.vals[bi] = .void;
                                continue;
                            }
                        }
                    }
                    const ptr_id = try self.lowerScalarRef(bin.lhs);
                    if (bin.rhs.toInterned()) |rhs_ip| {
                        if (self.isSupportedMemType(val_ty)) {
                            try self.storeInternedConstInto(ptr_id, 0, rhs_ip, flags, is_safe);
                            self.vals[bi] = .void;
                            continue;
                        }
                    }
                    const rhs = try self.lowerRef(bin.rhs);
                    try self.emitStoreVal(ptr_id, 0, val_ty, rhs, flags, is_safe);
                    self.vals[bi] = .void;
                },
                .atomic_store_unordered, .atomic_store_monotonic, .atomic_store_release, .atomic_store_seq_cst => {
                    // On AArch64, `stlr` / `ldar` are RCsc primitives that provide sequential
                    // consistency directly. Non-AArch64 targets stay fail-closed until they emit
                    // a full fence/`xchg`.
                    if (tag == .atomic_store_seq_cst and !self.isAarch64()) return self.fail("atomic_store_seq_cst");
                    const bin = datas[bi].bin_op;
                    const ptr_ty = self.air.typeOf(bin.lhs, ip);
                    const val_ty = self.air.typeOf(bin.rhs, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("atomic_store_ptr");
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const sty = self.mapScalarType(val_ty) orelse return self.fail("atomic_store_ty");
                    if (sty.isFloat() or sty.isVector()) return self.fail("atomic_store_sty");
                    var flags = try self.memFlagsForPtr(ptr_ty);
                    if (flags.alignment() < sty.byteSize(self.target)) return self.fail("atomic_store_align");
                    flags.is_atomic = true;
                    const ptr_id = try self.lowerScalarRef(bin.lhs);
                    const val_id = try self.lowerScalarRef(bin.rhs);
                    if (sty == .i1) {
                        // Lower atomic `bool`/`enum(u1)` stores by zero-extending to `.i8` and
                        // issuing a 1-byte atomic store (`stlrb` on AArch64, `mov` on x86_64).
                        const ext = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{
                            .un = .{ .a = val_id },
                        });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = ptr_id, .val = ext, .off = 0, .flags = flags },
                        });
                    } else {
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = ptr_id, .val = val_id, .off = 0, .flags = flags },
                        });
                    }
                    self.vals[bi] = .void;
                },
                .memcpy, .memmove => {
                    const bin = datas[bi].bin_op;
                    try self.lowerMemcopy(bin.lhs, bin.rhs, tag == .memmove);
                    self.vals[bi] = .void;
                },
                .memset, .memset_safe => {
                    const bin = datas[bi].bin_op;
                    try self.lowerMemset(bin.lhs, bin.rhs, tag == .memset_safe);
                    self.vals[bi] = .void;
                },
                .add, .add_wrap, .add_optimized, .sub, .sub_wrap, .sub_optimized, .mul, .mul_wrap, .mul_optimized => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    if (self.is128Int(ty)) {
                        self.vals[bi] = try self.lowerArith128(tag, ty, bin.lhs, bin.rhs);
                        continue;
                    }
                    if (self.mapVectorType(ty)) |vt| {
                        const target = zcu.getTarget();
                        const vec_mul_ok = target.cpu.arch == .x86_64 and switch (vt.elem) {
                            .f32, .f64, .i16 => true,
                            .i32 => vt.sty == .v256 or target.cpu.has(.x86, .sse4_1) or target.cpu.has(.x86, .avx),
                            else => false,
                        };
                        if ((tag == .mul or tag == .mul_wrap or tag == .mul_optimized) and !vec_mul_ok) {
                            const len: usize = @intCast(ty.vectorLen(zcu));
                            const elem_sty = vt.elem.scalarType();
                            const elem_bytes = vt.elem.byteSize();
                            const a_val = try self.lowerRef(bin.lhs);
                            const b_val = try self.lowerRef(bin.rhs);
                            const a_ptr = try self.ensureMemPtr(a_val, ty);
                            const b_ptr = try self.ensureMemPtr(b_val, ty);
                            const dst_ptr = try self.allocSlotForType(ty);
                            const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                            const base_flags = memFlagsForAlign(al, false);
                            for (0..len) |idx| {
                                const off: u64 = @as(u64, idx) * elem_bytes;
                                const fl = subFlags(base_flags, off);
                                const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                                    .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                                    .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const er = try self.func.appendInst(self.gpa, self.cur_bb, .mul, elem_sty, .{
                                    .bin = .{ .a = ea, .b = eb },
                                });
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = er, .off = @intCast(off), .flags = fl },
                                });
                            }
                            self.vals[bi] = try self.emitLoadVal(dst_ptr, 0, ty, base_flags);
                            continue;
                        }
                        const vop: ir.VecBinOp = switch (tag) {
                            .add, .add_wrap, .add_optimized => .add,
                            .sub, .sub_wrap, .sub_optimized => .sub,
                            .mul, .mul_wrap, .mul_optimized => .mul,
                            else => unreachable,
                        };
                        const a = try self.lowerScalarRef(bin.lhs);
                        const b = try self.lowerScalarRef(bin.rhs);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, vt.sty, .{
                            .vbin = .{ .op = vop, .elem = vt.elem, .a = a, .b = b },
                        });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.wideIntVecInfo(ty)) |wv| {
                        const sop: ir.Opcode = switch (tag) {
                            .add, .add_wrap, .add_optimized => .add,
                            .sub, .sub_wrap, .sub_optimized => .sub,
                            .mul, .mul_wrap, .mul_optimized => .mul,
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(bin.lhs);
                        const b_val = try self.lowerRef(bin.rhs);
                        const a_ptr = try self.ensureMemPtr(a_val, ty);
                        const b_ptr = try self.ensureMemPtr(b_val, ty);
                        const dst_ptr = try self.allocSlotForType(ty);
                        const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        for (0..wv.len) |idx| {
                            const off: u64 = @as(u64, idx) * wv.elem_bytes;
                            const fl = subFlags(base_flags, off);
                            const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                            });
                            const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                            });
                            const er = try self.func.appendInst(self.gpa, self.cur_bb, sop, wv.elem_sty, .{
                                .bin = .{ .a = ea, .b = eb },
                            });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = dst_ptr, .val = er, .off = @intCast(off), .flags = fl },
                            });
                        }
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = ty } };
                        continue;
                    }
                    if (self.packedIntVecInfo(ty)) |pv| {
                        const sop: ir.Opcode = switch (tag) {
                            .add, .add_wrap, .add_optimized => .add,
                            .sub, .sub_wrap, .sub_optimized => .sub,
                            .mul, .mul_wrap, .mul_optimized => .mul,
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(bin.lhs);
                        const b_val = try self.lowerRef(bin.rhs);
                        const a_ptr = try self.ensureMemPtr(a_val, ty);
                        const b_ptr = try self.ensureMemPtr(b_val, ty);
                        const dst_ptr = try self.allocSlotForType(ty);
                        const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        const raw_a = try self.func.appendInst(self.gpa, self.cur_bb, .load, pv.store_sty, .{
                            .load = .{ .ptr = a_ptr, .off = 0, .flags = base_flags },
                        });
                        const raw_b = try self.func.appendInst(self.gpa, self.cur_bb, .load, pv.store_sty, .{
                            .load = .{ .ptr = b_ptr, .off = 0, .flags = base_flags },
                        });
                        const a64 = if (pv.store_sty == .i64) raw_a else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw_a } });
                        const b64 = if (pv.store_sty == .i64) raw_b else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw_b } });
                        const lane_mask: u64 = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
                        const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
                        var acc = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                        for (0..pv.len) |idx| {
                            const bit_off: u64 = @as(u64, idx) * pv.elem_bits;
                            const ea_s = if (bit_off == 0) a64 else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = a64, .b = sh } });
                            };
                            const eb_s = if (bit_off == 0) b64 else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = b64, .b = sh } });
                            };
                            const ea = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = ea_s, .b = mask_c } });
                            const eb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = eb_s, .b = mask_c } });
                            const er_raw = try self.func.appendInst(self.gpa, self.cur_bb, sop, .i64, .{ .bin = .{ .a = ea, .b = eb } });
                            const er = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = er_raw, .b = mask_c } });
                            const placed = if (bit_off == 0) er else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = er, .b = sh } });
                            };
                            acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = placed } });
                        }
                        const out_val = if (pv.store_sty == .i64) acc else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, pv.store_sty, .{ .un = .{ .a = acc } });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = dst_ptr, .val = out_val, .off = 0, .flags = base_flags },
                        });
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = ty } };
                        continue;
                    }
                    if (self.isA64F16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(bin.lhs));
                        const b = try self.emitF16ToF32(try self.lowerScalarRef(bin.rhs));
                        const op: ir.Opcode = switch (tag) {
                            .add, .add_wrap, .add_optimized => .fadd,
                            .sub, .sub_wrap, .sub_optimized => .fsub,
                            .mul, .mul_wrap, .mul_optimized => .fmul,
                            else => unreachable,
                        };
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, op, .f32, .{ .bin = .{ .a = a, .b = b } });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = switch (tag) {
                            .add, .add_wrap, .add_optimized => if (is_f80) "__addxf3" else "__addtf3",
                            .sub, .sub_wrap, .sub_optimized => if (is_f80) "__subxf3" else "__subtf3",
                            .mul, .mul_wrap, .mul_optimized => if (is_f80) "__mulxf3" else "__multf3",
                            else => unreachable,
                        };
                        const a = try self.lowerRef(bin.lhs);
                        const b = try self.lowerRef(bin.rhs);
                        if (a != .pair128 or b != .pair128) return self.fail("arith_soft_float_val");
                        self.vals[bi] = try self.emitA64SoftFloatBinLibcall(sym_name, is_f80, a.pair128, b.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("arith_ty");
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
                    } else return self.fail("arith_op");
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
                    if (sty.isInt()) {
                        id = try self.canonOddIfNeeded(id, ty, sty);
                    }
                    self.vals[bi] = .{ .scalar = id };
                },
                .add_safe, .sub_safe => {
                    const bin = datas[bi].bin_op;
                    self.vals[bi] = try self.lowerSafeAddSub(tag, bin.lhs, bin.rhs);
                },
                .mul_safe => {
                    const bin = datas[bi].bin_op;
                    self.vals[bi] = try self.lowerSafeMul(bin.lhs, bin.rhs);
                },
                .atomic_rmw => {
                    if (!self.isAarch64() and !self.is_spirv_kernel) return self.fail("atomic_rmw");
                    const pl_op = datas[bi].pl_op;
                    const extra = self.air.extraData(Air.AtomicRmw, pl_op.payload).data;
                    const ptr_ty = self.air.typeOf(pl_op.operand, ip);
                    const val_ty = self.air.typeOfIndex(inst, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("atomic_rmw_ptr");
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (self.oddUnsignedBits(val_ty) != null or self.oddSignedBits(val_ty) != null) return self.fail("atomic_rmw_odd");
                    const sty = self.mapScalarType(val_ty) orelse return self.fail("atomic_rmw_ty");
                    var flags = try self.memFlagsForPtr(ptr_ty);
                    if (flags.alignment() < sty.byteSize(self.target)) return self.fail("atomic_rmw_align");
                    flags.is_atomic = true;
                    if (self.is_spirv_kernel) {
                        if (sty != .i32 and sty != .i64) return self.fail("atomic_rmw_gpu_ty");
                        // PTX `atom.global.*` emitted by ZestSSA carries no acquire/release/seq_cst
                        // scope or ordering qualifiers, so only unordered/monotonic map faithfully.
                        const ord = extra.ordering();
                        if (ord != .unordered and ord != .monotonic) return self.fail("atomic_rmw_gpu_ordering");
                        // Require proven global address space so local/shared/generic pointers never
                        // emit `atom.global.*` and fault on GPU silicon.
                        if (flags.addr_space != .global) return self.fail("atomic_rmw_gpu_addrspace");
                        const signed = self.isSignedIntType(val_ty);
                        const gpu_op: ir.GpuAtomicOp = switch (extra.op()) {
                            .Xchg => .xchg,
                            .Add => .add,
                            .Max => if (signed) return self.fail("atomic_rmw_gpu_signed") else .max,
                            .Min => if (signed) return self.fail("atomic_rmw_gpu_signed") else .min,
                            else => return self.fail("atomic_rmw_gpu_op"),
                        };
                        const ptr_id = try self.lowerScalarRef(pl_op.operand);
                        const val_id = try self.lowerScalarRef(extra.operand);
                        const old = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_atomic, sty, .{
                            .gpu_atomic = .{ .op = gpu_op, .flags = flags, .ptr = ptr_id, .val = val_id },
                        });
                        self.vals[bi] = .{ .scalar = old };
                        continue;
                    }
                    switch (sty) {
                        .i1 => switch (extra.op()) {
                            // `bool` in memory is 1 byte (`0`/`1`); only operations closed on `{0, 1}`
                            // can safely execute as 8-bit LL/SC without writing non-canonical bytes.
                            .Xchg, .And, .Or, .Xor => {},
                            else => return self.fail("atomic_rmw_sty"),
                        },
                        .i8, .i16, .i32, .i64 => {},
                        .ptr => if (extra.op() != .Xchg) return self.fail("atomic_rmw_ptr_op"),
                        else => return self.fail("atomic_rmw_sty"),
                    }
                    const signed = self.isSignedIntType(val_ty);
                    const op: ir.AtomicRmwOp = switch (extra.op()) {
                        .Xchg => .xchg,
                        .Add => .add,
                        .Sub => .sub,
                        .And => .bit_and,
                        .Nand => .bit_nand,
                        .Or => .bit_or,
                        .Xor => .bit_xor,
                        .Max => if (signed) .max_s else .max_u,
                        .Min => if (signed) .min_s else .min_u,
                    };
                    const ptr_id = try self.lowerScalarRef(pl_op.operand);
                    const val_id = try self.lowerScalarRef(extra.operand);
                    if (sty == .i1) {
                        const val_i8 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = val_id } });
                        const old_i8 = try self.func.appendInst(self.gpa, self.cur_bb, .atomic_rmw, .i8, .{
                            .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr_id, .val = val_i8 },
                        });
                        const old_i1 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i1, .{ .un = .{ .a = old_i8 } });
                        self.vals[bi] = .{ .scalar = old_i1 };
                    } else {
                        const old = try self.func.appendInst(self.gpa, self.cur_bb, .atomic_rmw, sty, .{
                            .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr_id, .val = val_id },
                        });
                        self.vals[bi] = .{ .scalar = old };
                    }
                },
                .cmpxchg_weak, .cmpxchg_strong => {
                    if (!self.isAarch64()) return self.fail("cmpxchg");
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.Cmpxchg, ty_pl.payload).data;
                    const ptr_ty = self.air.typeOf(extra.ptr, ip);
                    const opt_ty = self.air.typeOfIndex(inst, ip);
                    if (opt_ty.zigTypeTag(zcu) != .optional) return self.fail("cmpxchg_res_ty");
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("cmpxchg_ptr");
                    const val_ty = ptr_ty.childType(zcu);
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        // Zero-sized cmpxchg always succeeds and returns `null`.
                        // Non-payload optionals (`?void` / `?struct {}`) are stored as `.mem`
                        // with a 1-byte `is_non_null` flag at offset 0.
                        if (opt_ty.optionalReprIsPayload(zcu)) return self.fail("cmpxchg_zst");
                        const slot_ptr = try self.allocSlotForType(opt_ty);
                        const al = opt_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const opt_flags = memFlagsForAlign(al, false);
                        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 0);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot_ptr, .val = zero, .off = 0, .flags = opt_flags },
                        });
                        self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = opt_ty } };
                        continue;
                    }
                    if (self.oddUnsignedBits(val_ty) != null or self.oddSignedBits(val_ty) != null) return self.fail("cmpxchg_odd");
                    const sty = self.mapScalarType(val_ty) orelse return self.fail("cmpxchg_ty");
                    switch (sty) {
                        .i1, .i8, .i16, .i32, .i64, .ptr => {},
                        else => return self.fail("cmpxchg_sty"),
                    }
                    var flags = try self.memFlagsForPtr(ptr_ty);
                    if (flags.alignment() < sty.byteSize(self.target)) return self.fail("cmpxchg_align");
                    flags.is_atomic = true;
                    const ptr_id = try self.lowerScalarRef(extra.ptr);
                    const exp_id = try self.lowerScalarRef(extra.expected_value);
                    const new_id = try self.lowerScalarRef(extra.new_value);
                    // Lower atomic `bool`/`enum(u1)` cmpxchg via a 1-byte `.i8` `atomic_cmpxchg`,
                    // comparing the raw `.i8` result against zero-extended `expected` so any
                    // non-canonical byte in memory still reports failure.
                    const cmpxchg_sty: ScalarType = if (sty == .i1) .i8 else sty;
                    const exp_cmp = if (sty == .i1)
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = exp_id } })
                    else
                        exp_id;
                    const new_cmp = if (sty == .i1)
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = new_id } })
                    else
                        new_id;
                    const old_cmp = try self.func.appendInst(self.gpa, self.cur_bb, .atomic_cmpxchg, cmpxchg_sty, .{
                        .atomic_cmpxchg = .{
                            .is_weak = (tag == .cmpxchg_weak),
                            .flags = flags,
                            .ptr = ptr_id,
                            .expected = exp_cmp,
                            .new_val = new_cmp,
                        },
                    });
                    const old = if (sty == .i1)
                        try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i1, .{ .un = .{ .a = old_cmp } })
                    else
                        old_cmp;
                    if (opt_ty.optionalReprIsPayload(zcu)) {
                        const ok = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .eq, .a = old_cmp, .b = exp_cmp },
                        });
                        const zero = if (sty == .ptr) blk: {
                            const zero_int = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero_int } });
                        } else try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                        const res = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                            .select = .{ .cond = ok, .t = zero, .f = old },
                        });
                        self.vals[bi] = .{ .scalar = res };
                    } else {
                        const slot_ptr = try self.allocSlotForType(opt_ty);
                        const al = opt_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const opt_flags = memFlagsForAlign(al, false);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot_ptr, .val = old, .off = 0, .flags = opt_flags },
                        });
                        const child_size = val_ty.abiSize(zcu);
                        if (child_size > std.math.maxInt(i32)) return self.fail("cmpxchg_opt_off");
                        const failed = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .ne, .a = old_cmp, .b = exp_cmp },
                        });
                        const tag_u8 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = failed } });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot_ptr, .val = tag_u8, .off = @intCast(child_size), .flags = subFlags(opt_flags, child_size) },
                        });
                        self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = opt_ty } };
                    }
                },
                .add_with_overflow, .sub_with_overflow, .mul_with_overflow, .shl_with_overflow => {
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.Bin, ty_pl.payload).data;
                    self.vals[bi] = try self.lowerWithOverflow(tag, ty_pl.ty, extra.lhs, extra.rhs);
                },
                .add_sat, .sub_sat, .mul_sat, .shl_sat => {
                    const bin = datas[bi].bin_op;
                    self.vals[bi] = try self.lowerSatArith(tag, bin.lhs, bin.rhs);
                },
                .div_float, .div_float_optimized => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    if (self.isA64F16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(bin.lhs));
                        const b = try self.emitF16ToF32(try self.lowerScalarRef(bin.rhs));
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, .fdiv, .f32, .{ .bin = .{ .a = a, .b = b } });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = if (is_f80) "__divxf3" else "__divtf3";
                        const a = try self.lowerRef(bin.lhs);
                        const b = try self.lowerRef(bin.rhs);
                        if (a != .pair128 or b != .pair128) return self.fail("div_soft_float_val");
                        self.vals[bi] = try self.emitA64SoftFloatBinLibcall(sym_name, is_f80, a.pair128, b.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("div_float_ty");
                    if (!sty.isFloat()) return self.fail("div_float_nonfloat");
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .fdiv, sty, .{ .bin = .{ .a = a, .b = b } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .div_trunc,
                .div_trunc_optimized,
                .div_exact,
                .div_exact_optimized,
                .rem,
                .rem_optimized,
                .div_floor,
                .div_floor_optimized,
                .div_ceil,
                .div_ceil_optimized,
                .mod,
                .mod_optimized,
                => {
                    const bin = datas[bi].bin_op;
                    self.vals[bi] = try self.lowerDivMod(tag, bin.lhs, bin.rhs);
                },
                .bit_and, .bit_or, .xor => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    const op: ir.Opcode = switch (tag) {
                        .bit_and => .bit_and,
                        .bit_or => .bit_or,
                        .xor => .bit_xor,
                        else => unreachable,
                    };
                    if (self.is128Int(ty)) {
                        const a = try self.lowerPair128Ref(bin.lhs);
                        const b = try self.lowerPair128Ref(bin.rhs);
                        const lo = try self.func.appendInst(self.gpa, self.cur_bb, op, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, op, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
                        self.vals[bi] = .{ .pair128 = .{ .lo = lo, .hi = hi } };
                        continue;
                    }
                    if (self.isBoolOrU1Vec(ty)) |blen| {
                        const a_val = try self.lowerRef(bin.lhs);
                        const b_val = try self.lowerRef(bin.rhs);
                        const a_bits = try self.vecBoolToBits(a_val, blen);
                        const b_bits = try self.vecBoolToBits(b_val, blen);
                        const res = try self.func.appendInst(self.gpa, self.cur_bb, op, .i64, .{
                            .bin = .{ .a = a_bits, .b = b_bits },
                        });
                        self.vals[bi] = .{ .vec_bits = .{ .bits = res, .len = blen } };
                        continue;
                    }
                    if (self.mapVectorType(ty)) |vt| {
                        const vop: ir.VecBinOp = switch (tag) {
                            .bit_and => .bit_and,
                            .bit_or => .bit_or,
                            .xor => .bit_xor,
                            else => unreachable,
                        };
                        const a = try self.lowerScalarRef(bin.lhs);
                        const b = try self.lowerScalarRef(bin.rhs);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, vt.sty, .{
                            .vbin = .{ .op = vop, .elem = vt.elem, .a = a, .b = b },
                        });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.wideIntVecInfo(ty)) |wv| {
                        const a_val = try self.lowerRef(bin.lhs);
                        const b_val = try self.lowerRef(bin.rhs);
                        const a_ptr = try self.ensureMemPtr(a_val, ty);
                        const b_ptr = try self.ensureMemPtr(b_val, ty);
                        const dst_ptr = try self.allocSlotForType(ty);
                        const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        const total_bytes = wv.len * wv.elem_bytes;
                        // Bitwise ops are lane-size independent: process 16-byte-multiple wide
                        // vectors (e.g. `@Vector(32, u8)` on AArch64 NEON / non-AVX2 x86_64) as
                        // `.v128` chunks instead of scalarizing into 32 byte loads/ops/stores.
                        if (!self.is_spirv_kernel and total_bytes >= 16 and total_bytes % 16 == 0) {
                            const vop: ir.VecBinOp = switch (tag) {
                                .bit_and => .bit_and,
                                .bit_or => .bit_or,
                                .xor => .bit_xor,
                                else => unreachable,
                            };
                            var off: u64 = 0;
                            while (off < total_bytes) : (off += 16) {
                                const fl = subFlags(base_flags, off);
                                const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
                                    .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
                                    .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const er = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                                    .vbin = .{ .op = vop, .elem = .i8, .a = ea, .b = eb },
                                });
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = er, .off = @intCast(off), .flags = fl },
                                });
                            }
                        } else {
                            for (0..wv.len) |idx| {
                                const off: u64 = @as(u64, idx) * wv.elem_bytes;
                                const fl = subFlags(base_flags, off);
                                const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                    .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                    .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const er = try self.func.appendInst(self.gpa, self.cur_bb, op, wv.elem_sty, .{
                                    .bin = .{ .a = ea, .b = eb },
                                });
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = er, .off = @intCast(off), .flags = fl },
                                });
                            }
                        }
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = ty } };
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("bitop_ty");
                    if (!sty.isInt()) return self.fail("bitop_nonint");
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .shl, .shl_exact, .shr, .shr_exact => {
                    const bin = datas[bi].bin_op;
                    const lhs_ty = self.air.typeOf(bin.lhs, ip);
                    if (self.is128Int(lhs_ty)) {
                        self.vals[bi] = try self.lowerShift128(tag, lhs_ty, bin.lhs, bin.rhs);
                        continue;
                    }
                    if (self.mapVectorType(lhs_ty) != null) {
                        self.vals[bi] = try self.lowerVecShift(tag, lhs_ty, bin.lhs, bin.rhs);
                        continue;
                    }
                    const sty = self.mapScalarType(lhs_ty) orelse return self.fail("shift_ty");
                    if (!sty.isInt()) return self.fail("shift_nonint");
                    const raw_a = try self.lowerScalarRef(bin.lhs);
                    const a = try self.canonOddIfNeeded(raw_a, lhs_ty, sty);
                    const raw_b = try self.lowerShiftAmount(bin.rhs, sty);
                    const op: ir.Opcode = switch (tag) {
                        .shl, .shl_exact => .shl,
                        .shr, .shr_exact => if (self.isSignedIntType(lhs_ty)) .shr_s else .shr_u,
                        else => unreachable,
                    };
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = raw_b } });
                    if (op == .shl) {
                        id = try self.canonOddIfNeeded(id, lhs_ty, sty);
                    }
                    self.vals[bi] = .{ .scalar = id };
                },
                .not => {
                    const ty_op = datas[bi].ty_op;
                    if (self.isBoolOrU1Vec(ty_op.ty)) |blen| {
                        const op_val = try self.lowerRef(ty_op.operand);
                        switch (op_val) {
                            .vec_mask => |vm_in| {
                                var vm = vm_in;
                                vm.inverted = !vm.inverted;
                                self.vals[bi] = .{ .vec_mask = vm };
                                continue;
                            },
                            .vec_bits => |vb| {
                                const m = try self.func.addIconst(self.gpa, self.cur_bb, .i64, vecBitsMask(blen));
                                const res = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{
                                    .bin = .{ .a = vb.bits, .b = m },
                                });
                                self.vals[bi] = .{ .vec_bits = .{ .bits = res, .len = blen } };
                                continue;
                            },
                            else => return self.fail("not_vec_mask"),
                        }
                    }
                    if (self.is128Int(ty_op.ty)) {
                        const a = try self.lowerPair128Ref(ty_op.operand);
                        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, .i64, .{ .un = .{ .a = a.lo } });
                        const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, .i64, .{ .un = .{ .a = a.hi } });
                        const hi = if (self.pairIntBits(ty_op.ty)) |pbits|
                            try self.canonPairHi(raw_hi, pbits, self.isSignedIntType(ty_op.ty))
                        else
                            raw_hi;
                        self.vals[bi] = .{ .pair128 = .{ .lo = lo, .hi = hi } };
                        continue;
                    }
                    if (self.wideIntVecInfo(ty_op.ty)) |wv| {
                        const a_val = try self.lowerRef(ty_op.operand);
                        const a_ptr = try self.ensureMemPtr(a_val, ty_op.ty);
                        const dst_ptr = try self.allocSlotForType(ty_op.ty);
                        const al = ty_op.ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        for (0..wv.len) |idx| {
                            const off: u64 = @as(u64, idx) * wv.elem_bytes;
                            const fl = subFlags(base_flags, off);
                            const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                            });
                            const er = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, wv.elem_sty, .{
                                .un = .{ .a = ea },
                            });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = dst_ptr, .val = er, .off = @intCast(off), .flags = fl },
                            });
                        }
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = ty_op.ty } };
                        continue;
                    }
                    const sty = self.mapScalarType(ty_op.ty) orelse return self.fail("not_ty");
                    if (!sty.isInt()) return self.fail("not_nonint");
                    if (self.oddSignedBits(ty_op.ty) != null) return self.fail("odd_signed_not");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, sty, .{ .un = .{ .a = a } });
                    id = try self.maskOddIfNeeded(id, ty_op.ty, sty);
                    self.vals[bi] = .{ .scalar = id };
                },
                .neg, .neg_optimized => {
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (self.isA64F16(ty)) {
                        const a = try self.lowerScalarRef(un_op);
                        const sign_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 0x8000);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i16, .{ .bin = .{ .a = a, .b = sign_mask } });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.isA64F80(ty)) {
                        const p = try self.lowerPair128Ref(un_op);
                        const hi_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xFFFF);
                        const hi16 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = p.hi, .b = hi_mask } });
                        const sign_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x8000);
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = hi16, .b = sign_mask } });
                        self.vals[bi] = .{ .pair128 = .{ .lo = p.lo, .hi = hi } };
                        continue;
                    }
                    if (self.isA64F128(ty)) {
                        const p = try self.lowerPair128Ref(un_op);
                        const sign_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x8000_0000_0000_0000);
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = p.hi, .b = sign_mask } });
                        self.vals[bi] = .{ .pair128 = .{ .lo = p.lo, .hi = hi } };
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("neg_ty");
                    const a = try self.lowerScalarRef(un_op);
                    const op: ir.Opcode = if (sty.isFloat()) .fneg else if (sty.isInt()) .neg else return self.fail("neg_op");
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .un = .{ .a = a } });
                    if (sty.isInt()) {
                        if (self.oddSignedBits(ty) != null) return self.fail("odd_signed_neg");
                        id = try self.maskOddIfNeeded(id, ty, sty);
                    }
                    self.vals[bi] = .{ .scalar = id };
                },
                .abs => {
                    const ty_op = datas[bi].ty_op;
                    if (self.isA64F16(ty_op.ty)) {
                        const a = try self.lowerScalarRef(ty_op.operand);
                        const mask = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 0x7FFF);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i16, .{ .bin = .{ .a = a, .b = mask } });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.isA64F80(ty_op.ty)) {
                        const p = try self.lowerPair128Ref(ty_op.operand);
                        const mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF);
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = p.hi, .b = mask } });
                        self.vals[bi] = .{ .pair128 = .{ .lo = p.lo, .hi = hi } };
                        continue;
                    }
                    if (self.isA64F128(ty_op.ty)) {
                        const p = try self.lowerPair128Ref(ty_op.operand);
                        const mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = p.hi, .b = mask } });
                        self.vals[bi] = .{ .pair128 = .{ .lo = p.lo, .hi = hi } };
                        continue;
                    }
                    if (self.pairIntBits(ty_op.ty)) |dst_bits| {
                        const src_ty = self.air.typeOf(ty_op.operand, ip);
                        const src_bits = self.pairIntBits(src_ty) orelse return self.fail("abs_src_ty");
                        if (src_bits != dst_bits or !self.isSignedIntType(src_ty) or self.isSignedIntType(ty_op.ty)) {
                            return self.fail("abs_int_mismatch");
                        }
                        const p = try self.lowerPair128Ref(ty_op.operand);
                        const hi = try self.canonPairHi(p.hi, src_bits, true);
                        const sh63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                        const sign = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = hi, .b = sh63 } });
                        const inv_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = p.lo, .b = sign } });
                        const inv_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = hi, .b = sign } });
                        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
                        const carry_in = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = sign, .b = one } });
                        const res_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = inv_lo, .b = carry_in } });
                        const carry_out = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .ult, .a = res_lo, .b = inv_lo },
                        });
                        const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = carry_out } });
                        const raw_res_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = inv_hi, .b = carry_i64 } });
                        const res_hi = try self.canonPairHi(raw_res_hi, dst_bits, false);
                        self.vals[bi] = .{ .pair128 = .{ .lo = res_lo, .hi = res_hi } };
                        continue;
                    }
                    const sty = self.mapScalarType(ty_op.ty) orelse return self.fail("abs_ty");
                    if (sty.isFloat()) {
                        const a = try self.lowerScalarRef(ty_op.operand);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .fabs, sty, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                    } else if (sty.isInt()) {
                        const src_ty = self.air.typeOf(ty_op.operand, ip);
                        const src_sty = self.mapScalarType(src_ty) orelse return self.fail("abs_src_ty");
                        if (src_sty != sty or !self.isSignedIntType(src_ty)) return self.fail("abs_int_mismatch");
                        const raw_a = try self.lowerScalarRef(ty_op.operand);
                        const a = try self.canonOddIfNeeded(raw_a, src_ty, src_sty);
                        const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                        const neg_a = try self.func.appendInst(self.gpa, self.cur_bb, .neg, sty, .{ .un = .{ .a = a } });
                        const is_neg = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .slt, .a = a, .b = zero },
                        });
                        const res = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                            .select = .{ .cond = is_neg, .t = neg_a, .f = a },
                        });
                        self.vals[bi] = .{ .scalar = res };
                    } else return self.fail("abs_unsup");
                },
                .floor, .ceil, .trunc_float, .round => {
                    if (!self.isAarch64()) return self.fail(@tagName(tag));
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    const op: ir.Opcode = switch (tag) {
                        .floor => .ffloor,
                        .ceil => .fceil,
                        .trunc_float => .ftrunc,
                        .round => .fround,
                        else => unreachable,
                    };
                    if (self.isA64F16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(un_op));
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, op, .f32, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = switch (tag) {
                            .floor => if (is_f80) "__floorx" else "floorf128",
                            .ceil => if (is_f80) "__ceilx" else "ceilf128",
                            .trunc_float => if (is_f80) "__truncx" else "truncf128",
                            .round => if (is_f80) "__roundx" else "roundf128",
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(un_op);
                        if (a_val != .pair128) return self.fail(@tagName(tag));
                        self.vals[bi] = try self.emitA64SoftFloatUnLibcall(sym_name, is_f80, a_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail(@tagName(tag));
                    if (sty != .f32 and sty != .f64) return self.fail(@tagName(tag));
                    const a = try self.lowerScalarRef(un_op);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .sqrt => {
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (self.isA64F16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(un_op));
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, .fsqrt, .f32, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = if (is_f80) "__sqrtx" else "sqrtf128";
                        const a_val = try self.lowerRef(un_op);
                        if (a_val != .pair128) return self.fail("sqrt_ty");
                        self.vals[bi] = try self.emitA64SoftFloatUnLibcall(sym_name, is_f80, a_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("sqrt_ty");
                    if (!sty.isFloat()) return self.fail("sqrt_nonfloat");
                    const a = try self.lowerScalarRef(un_op);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .fsqrt, sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .log, .log2, .log10 => {
                    if (!self.isAarch64()) return self.fail(@tagName(tag));
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (self.isA64F16(ty)) {
                        const sym_name: [:0]const u8 = switch (tag) {
                            .log => "logf",
                            .log2 => "log2f",
                            .log10 => "log10f",
                            else => unreachable,
                        };
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(un_op));
                        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                        const res_f32 = try self.func.addCall(self.gpa, self.cur_bb, .f32, .extern_sym, sym_id, 0, &.{a});
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = switch (tag) {
                            .log => if (is_f80) "__logx" else "logf128",
                            .log2 => if (is_f80) "__log2x" else "log2f128",
                            .log10 => if (is_f80) "__log10x" else "log10f128",
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(un_op);
                        if (a_val != .pair128) return self.fail(@tagName(tag));
                        self.vals[bi] = try self.emitA64SoftFloatUnLibcall(sym_name, is_f80, a_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("log_ty");
                    if (sty != .f32 and sty != .f64) return self.fail("log_non_f32_f64");
                    const sym_name: [:0]const u8 = switch (tag) {
                        .log => if (sty == .f32) "logf" else "log",
                        .log2 => if (sty == .f32) "log2f" else "log2",
                        .log10 => if (sty == .f32) "log10f" else "log10",
                        else => unreachable,
                    };
                    const a = try self.lowerScalarRef(un_op);
                    const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                    const id = try self.func.addCall(self.gpa, self.cur_bb, sty, .extern_sym, sym_id, 0, &.{a});
                    self.vals[bi] = .{ .scalar = id };
                },
                .exp, .exp2 => {
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (self.is_spirv_kernel) {
                        if (tag != .exp) return self.fail("exp2_kernel");
                        const sty = self.mapScalarType(ty) orelse return self.fail("exp_ty");
                        if (sty != .f32) return self.fail("exp_non_f32");
                        const a = try self.lowerScalarRef(un_op);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .fexp, .f32, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (!self.isAarch64()) return self.fail(if (tag == .exp) "exp_non_kernel" else @tagName(tag));
                    if (self.isA64F16(ty)) {
                        const sym_name: [:0]const u8 = if (tag == .exp) "expf" else "exp2f";
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(un_op));
                        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                        const res_f32 = try self.func.addCall(self.gpa, self.cur_bb, .f32, .extern_sym, sym_id, 0, &.{a});
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = switch (tag) {
                            .exp => if (is_f80) "__expx" else "expf128",
                            .exp2 => if (is_f80) "__exp2x" else "exp2f128",
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(un_op);
                        if (a_val != .pair128) return self.fail(@tagName(tag));
                        self.vals[bi] = try self.emitA64SoftFloatUnLibcall(sym_name, is_f80, a_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("exp_ty");
                    if (sty != .f32 and sty != .f64) return self.fail("exp_non_f32_f64");
                    const sym_name: [:0]const u8 = switch (tag) {
                        .exp => if (sty == .f32) "expf" else "exp",
                        .exp2 => if (sty == .f32) "exp2f" else "exp2",
                        else => unreachable,
                    };
                    const a = try self.lowerScalarRef(un_op);
                    const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                    const id = try self.func.addCall(self.gpa, self.cur_bb, sty, .extern_sym, sym_id, 0, &.{a});
                    self.vals[bi] = .{ .scalar = id };
                },
                .sin, .cos, .tan => {
                    if (!self.isAarch64()) return self.fail(@tagName(tag));
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (self.isA64F16(ty)) {
                        const sym_name: [:0]const u8 = switch (tag) {
                            .sin => "sinf",
                            .cos => "cosf",
                            .tan => "tanf",
                            else => unreachable,
                        };
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(un_op));
                        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                        const res_f32 = try self.func.addCall(self.gpa, self.cur_bb, .f32, .extern_sym, sym_id, 0, &.{a});
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = switch (tag) {
                            .sin => if (is_f80) "__sinx" else "sinf128",
                            .cos => if (is_f80) "__cosx" else "cosf128",
                            .tan => if (is_f80) "__tanx" else "tanf128",
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(un_op);
                        if (a_val != .pair128) return self.fail(@tagName(tag));
                        self.vals[bi] = try self.emitA64SoftFloatUnLibcall(sym_name, is_f80, a_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("trig_ty");
                    if (sty != .f32 and sty != .f64) return self.fail("trig_non_f32_f64");
                    const sym_name: [:0]const u8 = switch (tag) {
                        .sin => if (sty == .f32) "sinf" else "sin",
                        .cos => if (sty == .f32) "cosf" else "cos",
                        .tan => if (sty == .f32) "tanf" else "tan",
                        else => unreachable,
                    };
                    const a = try self.lowerScalarRef(un_op);
                    const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                    const id = try self.func.addCall(self.gpa, self.cur_bb, sty, .extern_sym, sym_id, 0, &.{a});
                    self.vals[bi] = .{ .scalar = id };
                },
                .work_item_id, .work_group_size, .work_group_id => {
                    if (!self.is_spirv_kernel) return self.fail("gpu_builtin_non_kernel");
                    const dim = datas[bi].pl_op.payload;
                    const builtin_kind: ir.GpuBuiltin = switch (tag) {
                        .work_item_id => switch (dim) {
                            0 => .local_id_x,
                            1 => .local_id_y,
                            2 => .local_id_z,
                            else => return self.fail("gpu_builtin_dim"),
                        },
                        .work_group_size => switch (dim) {
                            0 => .workgroup_size_x,
                            1 => .workgroup_size_y,
                            2 => .workgroup_size_z,
                            else => return self.fail("gpu_builtin_dim"),
                        },
                        .work_group_id => switch (dim) {
                            0 => .group_id_x,
                            1 => .group_id_y,
                            2 => .group_id_z,
                            else => return self.fail("gpu_builtin_dim"),
                        },
                        else => unreachable,
                    };
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_builtin, .i32, .{
                        .gpu_builtin = builtin_kind,
                    });
                    self.vals[bi] = .{ .scalar = id };
                },
                .mul_add => {
                    const pl_op = datas[bi].pl_op;
                    const bin_op = self.air.extraData(Air.Bin, pl_op.payload).data;
                    const ty = self.air.typeOf(pl_op.operand, ip);
                    if (self.isA64F16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(bin_op.lhs));
                        const b = try self.emitF16ToF32(try self.lowerScalarRef(bin_op.rhs));
                        const c = try self.emitF16ToF32(try self.lowerScalarRef(pl_op.operand));
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, .fma, .f32, .{
                            .fma = .{ .a = a, .b = b, .c = c },
                        });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = if (is_f80) "__fmax" else "fmaf128";
                        const a_val = try self.lowerRef(bin_op.lhs);
                        const b_val = try self.lowerRef(bin_op.rhs);
                        const c_val = try self.lowerRef(pl_op.operand);
                        if (a_val != .pair128 or b_val != .pair128 or c_val != .pair128) return self.fail("mul_add_ty");
                        self.vals[bi] = try self.emitA64SoftFloatTerLibcall(sym_name, is_f80, a_val.pair128, b_val.pair128, c_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("mul_add_ty");
                    if (!sty.isFloat()) return self.fail("mul_add_nonfloat");
                    const a = try self.lowerScalarRef(bin_op.lhs);
                    const b = try self.lowerScalarRef(bin_op.rhs);
                    const c = try self.lowerScalarRef(pl_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .fma, sty, .{
                        .fma = .{ .a = a, .b = b, .c = c },
                    });
                    self.vals[bi] = .{ .scalar = id };
                },
                .min, .max => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    if (self.isA64F128(ty) or self.isA64F80(ty)) {
                        self.vals[bi] = try self.lowerMinMaxSoftFloat(tag, self.isA64F80(ty), bin.lhs, bin.rhs);
                        continue;
                    }
                    if (self.isA64F16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(bin.lhs));
                        const b = try self.emitF16ToF32(try self.lowerScalarRef(bin.rhs));
                        const op: ir.Opcode = if (tag == .min) .fmin else .fmax;
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, op, .f32, .{ .bin = .{ .a = a, .b = b } });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.pairIntBits(ty)) |bits| {
                        const a = try self.lowerPair128Ref(bin.lhs);
                        const b = try self.lowerPair128Ref(bin.rhs);
                        const signed = self.isSignedIntType(ty);
                        const a_hi = try self.canonPairHi(a.hi, bits, signed);
                        const b_hi = try self.canonPairHi(b.hi, bits, signed);
                        const hi_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .eq, .a = a_hi, .b = b_hi },
                        });
                        const hi_cond: ICmpCond = if (tag == .min)
                            (if (signed) .slt else .ult)
                        else
                            (if (signed) .sgt else .ugt);
                        const lo_cond: ICmpCond = if (tag == .min) .ult else .ugt;
                        const hi_win = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = hi_cond, .a = a_hi, .b = b_hi },
                        });
                        // Lower 64-bit lane is always compared unsigned for two's-complement pairs.
                        const lo_win = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = lo_cond, .a = a.lo, .b = b.lo },
                        });
                        const take_a = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{
                            .select = .{ .cond = hi_eq, .t = lo_win, .f = hi_win },
                        });
                        const r_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                            .select = .{ .cond = take_a, .t = a.lo, .f = b.lo },
                        });
                        const r_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                            .select = .{ .cond = take_a, .t = a_hi, .f = b_hi },
                        });
                        self.vals[bi] = .{ .pair128 = .{ .lo = r_lo, .hi = r_hi } };
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("minmax_ty");
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    if (sty.isFloat()) {
                        const op: ir.Opcode = if (tag == .min) .fmin else .fmax;
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
                        self.vals[bi] = .{ .scalar = id };
                    } else if (sty.isInt()) {
                        const ca = try self.canonOddIfNeeded(a, ty, sty);
                        const cb = try self.canonOddIfNeeded(b, ty, sty);
                        const signed = self.isSignedIntType(ty);
                        const cond: ICmpCond = if (tag == .min)
                            (if (signed) .slt else .ult)
                        else
                            (if (signed) .sgt else .ugt);
                        const cmp_id = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = cond, .a = ca, .b = cb },
                        });
                        const sel_id = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                            .select = .{ .cond = cmp_id, .t = ca, .f = cb },
                        });
                        self.vals[bi] = .{ .scalar = sel_id };
                    } else return self.fail("minmax_op");
                },
                .clz, .ctz, .popcount => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail("bitcnt_dst");
                    if (!dst_sty.isInt()) return self.fail("bitcnt_nonint");
                    if (self.pairIntBits(src_ty)) |bits| {
                        const p = try self.lowerPair128Ref(ty_op.operand);
                        // Always zero-extend unused upper bits for bit-count ops so signed
                        // `i65..i127` inspect only their `bits`-wide raw bit pattern.
                        const hi = try self.canonPairHi(p.hi, bits, false);
                        const raw: InstId = switch (tag) {
                            .clz => blk: {
                                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                                const sixty_four = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64);
                                const hi_clz = try self.func.appendInst(self.gpa, self.cur_bb, .clz, .i64, .{ .un = .{ .a = hi } });
                                const lo_clz = try self.func.appendInst(self.gpa, self.cur_bb, .clz, .i64, .{ .un = .{ .a = p.lo } });
                                const lo_plus_64 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = lo_clz, .b = sixty_four } });
                                const hi_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                    .icmp = .{ .cond = .eq, .a = hi, .b = zero },
                                });
                                const clz128 = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                                    .select = .{ .cond = hi_is_zero, .t = lo_plus_64, .f = hi_clz },
                                });
                                if (bits == 128) break :blk clz128;
                                const pad: u64 = 128 - @as(u64, bits);
                                const pad_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, pad);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = clz128, .b = pad_c } });
                            },
                            .ctz => blk: {
                                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                                const sixty_four = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64);
                                const lo_ctz = try self.func.appendInst(self.gpa, self.cur_bb, .ctz, .i64, .{ .un = .{ .a = p.lo } });
                                const hi_ctz = try self.func.appendInst(self.gpa, self.cur_bb, .ctz, .i64, .{ .un = .{ .a = hi } });
                                const hi_plus_64 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi_ctz, .b = sixty_four } });
                                const lo_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                    .icmp = .{ .cond = .eq, .a = p.lo, .b = zero },
                                });
                                const ctz128 = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                                    .select = .{ .cond = lo_is_zero, .t = hi_plus_64, .f = lo_ctz },
                                });
                                if (bits == 128) break :blk ctz128;
                                const hi_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                    .icmp = .{ .cond = .eq, .a = hi, .b = zero },
                                });
                                const both_zero = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
                                    .bin = .{ .a = lo_is_zero, .b = hi_is_zero },
                                });
                                const bits_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, @as(u64, bits));
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                                    .select = .{ .cond = both_zero, .t = bits_c, .f = ctz128 },
                                });
                            },
                            .popcount => blk: {
                                const lo_pop = try self.func.appendInst(self.gpa, self.cur_bb, .popcnt, .i64, .{ .un = .{ .a = p.lo } });
                                const hi_pop = try self.func.appendInst(self.gpa, self.cur_bb, .popcnt, .i64, .{ .un = .{ .a = hi } });
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = lo_pop, .b = hi_pop } });
                            },
                            else => unreachable,
                        };
                        const res = if (dst_sty == .i64)
                            raw
                        else if (dst_sty.bitSize(self.target) < 64)
                            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = raw } })
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .zext, dst_sty, .{ .un = .{ .a = raw } });
                        self.vals[bi] = .{ .scalar = res };
                        continue;
                    }
                    const src_sty = self.mapScalarType(src_ty) orelse return self.fail("bitcnt_src");
                    if (!src_sty.isInt()) return self.fail("bitcnt_nonint");
                    const raw_a = try self.lowerScalarRef(ty_op.operand);
                    if (self.oddSignedBits(src_ty) != null) return self.fail("odd_signed_bitcnt");
                    const odd_bits = self.oddUnsignedBits(src_ty);
                    const a = if (odd_bits != null) try self.maskOddIfNeeded(raw_a, src_ty, src_sty) else raw_a;
                    const op: ir.Opcode = switch (tag) {
                        .clz => .clz,
                        .ctz => .ctz,
                        .popcount => .popcnt,
                        else => unreachable,
                    };
                    const raw = if (odd_bits) |ob| switch (tag) {
                        .clz => blk: {
                            // `a` is masked to `ob` bits in a wider `src_sty` container, so
                            // `clz(a)` includes `container_bits - ob` leading zero padding bits.
                            const lead = try self.func.appendInst(self.gpa, self.cur_bb, .clz, src_sty, .{ .un = .{ .a = a } });
                            const pad: u64 = src_sty.bitSize(self.target) - ob;
                            const pad_c = try self.func.addIconst(self.gpa, self.cur_bb, src_sty, pad);
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .sub, src_sty, .{ .bin = .{ .a = lead, .b = pad_c } });
                        },
                        .ctz => blk: {
                            // Setting bit `ob` forces `ctz(0)` to return `ob` without a branch.
                            const sentinel_c = try self.func.addIconst(self.gpa, self.cur_bb, src_sty, @as(u64, 1) << @intCast(ob));
                            const with_sentinel = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, src_sty, .{ .bin = .{ .a = a, .b = sentinel_c } });
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .ctz, src_sty, .{ .un = .{ .a = with_sentinel } });
                        },
                        .popcount => try self.func.appendInst(self.gpa, self.cur_bb, .popcnt, src_sty, .{ .un = .{ .a = a } }),
                        else => unreachable,
                    } else try self.func.appendInst(self.gpa, self.cur_bb, op, src_sty, .{ .un = .{ .a = a } });
                    const res = if (dst_sty == src_sty)
                        raw
                    else if (dst_sty.bitSize(self.target) < src_sty.bitSize(self.target))
                        try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = raw } })
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, dst_sty, .{ .un = .{ .a = raw } });
                    self.vals[bi] = .{ .scalar = res };
                },
                .byte_swap => {
                    const ty_op = datas[bi].ty_op;
                    const ty = ty_op.ty;
                    if (self.pairIntBits(ty)) |bits| {
                        // Only unsigned byte-multiple widths (`u72`..`u128`) are valid `@byteSwap` targets.
                        // Swapping the two lanes and right-shifting by `128 - bits` drops swapped upper junk bits.
                        if (self.isSignedIntType(ty)) return self.fail("odd_signed_bswap");
                        if (bits % 8 != 0) return self.fail("bswap_odd");
                        const p = try self.lowerPair128Ref(ty_op.operand);
                        const new_lo_full = try self.func.appendInst(self.gpa, self.cur_bb, .bswap, .i64, .{ .un = .{ .a = p.hi } });
                        const new_hi_full = try self.func.appendInst(self.gpa, self.cur_bb, .bswap, .i64, .{ .un = .{ .a = p.lo } });
                        if (bits == 128) {
                            self.vals[bi] = .{ .pair128 = .{ .lo = new_lo_full, .hi = new_hi_full } };
                        } else {
                            const shift: u64 = 128 - @as(u64, bits);
                            const inv_shift: u64 = 64 - shift;
                            const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, shift);
                            const inv_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, inv_shift);
                            const lo_part = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = new_lo_full, .b = sh_c } });
                            const carry = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = new_hi_full, .b = inv_c } });
                            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = lo_part, .b = carry } });
                            const hi = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = new_hi_full, .b = sh_c } });
                            self.vals[bi] = .{ .pair128 = .{ .lo = lo, .hi = hi } };
                        }
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("bswap_ty");
                    if (!sty.isInt()) return self.fail("bswap_nonint");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, .bswap, sty, .{ .un = .{ .a = a } });
                    if (self.oddSignedBits(ty) != null) return self.fail("odd_signed_bswap");
                    if (self.oddUnsignedBits(ty)) |ob| {
                        // Only byte-multiple odd widths (`u24`/`u40`/`u48`/`u56`) are valid `@byteSwap` targets.
                        // Right-shifting the container bswap puts the swapped bytes in `[0..ob]` and zeroes upper bits.
                        if (ob % 8 != 0) return self.fail("bswap_odd");
                        const shift_amt = sty.bitSize(self.target) - ob;
                        const sh = try self.func.addIconst(self.gpa, self.cur_bb, sty, shift_amt);
                        id = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, sty, .{ .bin = .{ .a = id, .b = sh } });
                    }
                    self.vals[bi] = .{ .scalar = id };
                },
                .bit_reverse => {
                    if (!self.isAarch64()) return self.fail("bit_reverse");
                    const ty_op = datas[bi].ty_op;
                    const ty = ty_op.ty;
                    const sty = self.mapScalarType(ty) orelse return self.fail("bit_reverse_ty");
                    if (!sty.isInt()) return self.fail("bit_reverse_nonint");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, .bit_reverse, sty, .{ .un = .{ .a = a } });
                    if (self.oddUnsignedBits(ty)) |ob| {
                        // Reversing the container moves `[0..ob)` to `[sty_bits - ob .. sty_bits)`;
                        // logical right-shift restores them to `[0..ob)` with zeroed upper bits.
                        const shift_amt = sty.bitSize(self.target) - ob;
                        if (shift_amt != 0) {
                            const sh = try self.func.addIconst(self.gpa, self.cur_bb, sty, shift_amt);
                            id = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, sty, .{ .bin = .{ .a = id, .b = sh } });
                        }
                    } else if (self.oddSignedBits(ty)) |ob| {
                        // Reversing the container puts original bit 0 (the new sign bit) at `sty_bits - 1`;
                        // arithmetic right-shift moves `[0..ob)` into place and sign-extends the container.
                        const shift_amt = sty.bitSize(self.target) - ob;
                        if (shift_amt != 0) {
                            const sh = try self.func.addIconst(self.gpa, self.cur_bb, sty, shift_amt);
                            id = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, sty, .{ .bin = .{ .a = id, .b = sh } });
                        }
                    }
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
                    if (self.is128Int(lhs_ty)) {
                        self.vals[bi] = .{ .scalar = try self.lowerCmp128(tag, lhs_ty, bin.lhs, bin.rhs) };
                        continue;
                    }
                    if (self.isWideMemInt(lhs_ty)) {
                        self.vals[bi] = .{ .scalar = try self.lowerCmpWideInt(tag, lhs_ty, bin.lhs, bin.rhs) };
                        continue;
                    }
                    if (self.isA64F128(lhs_ty)) {
                        self.vals[bi] = .{ .scalar = try self.lowerCmpSoftF128(tag, bin.lhs, bin.rhs) };
                        continue;
                    }
                    if (self.isA64F80(lhs_ty)) {
                        self.vals[bi] = .{ .scalar = try self.lowerCmpSoftF80(tag, bin.lhs, bin.rhs) };
                        continue;
                    }
                    if (self.isA64F16(lhs_ty)) {
                        self.vals[bi] = .{ .scalar = try self.lowerCmpSoftF16(tag, bin.lhs, bin.rhs) };
                        continue;
                    }
                    if (lhs_ty.zigTypeTag(zcu) == .optional and
                        !self.isSupportedPtrLikeOptional(lhs_ty) and
                        !self.isErrSetOptional(lhs_ty))
                    {
                        const is_eq = switch (tag) {
                            .cmp_eq, .cmp_eq_optimized => true,
                            .cmp_neq, .cmp_neq_optimized => false,
                            else => return self.fail("cmp_opt_ord"),
                        };
                        self.vals[bi] = .{ .scalar = try self.lowerCmpOptional(lhs_ty, bin.lhs, bin.rhs, is_eq) };
                        continue;
                    }
                    const sty = self.mapScalarType(lhs_ty) orelse return self.fail("cmp_ty");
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
                        const a_cmp = if (sty.isInt()) try self.canonOddIfNeeded(a, lhs_ty, sty) else a;
                        const b_cmp = if (sty.isInt()) try self.canonOddIfNeeded(b, lhs_ty, sty) else b;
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
                            .icmp = .{ .cond = icond, .a = a_cmp, .b = b_cmp },
                        });
                        self.vals[bi] = .{ .scalar = id };
                    } else {
                        return self.fail("cmp_op");
                    }
                },
                .is_null, .is_non_null => {
                    const un_op = datas[bi].un_op;
                    const op_ty = self.air.typeOf(un_op, ip);
                    const v = try self.lowerRef(un_op);
                    self.vals[bi] = .{ .scalar = try self.emitIsNull(v, op_ty, tag == .is_non_null) };
                },
                .is_null_ptr, .is_non_null_ptr => {
                    const un_op = datas[bi].un_op;
                    const ptr_ty = self.air.typeOf(un_op, ip);
                    const ptr_id = try self.lowerScalarRef(un_op);
                    self.vals[bi] = .{ .scalar = try self.emitIsNullPtr(ptr_id, ptr_ty, tag == .is_non_null_ptr) };
                },
                .optional_payload => {
                    const ty_op = datas[bi].ty_op;
                    const opt_ty = self.air.typeOf(ty_op.operand, ip);
                    const child_ty = ty_op.ty;
                    if (!child_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (opt_ty.optionalReprIsPayload(zcu)) {
                        self.vals[bi] = try self.lowerRef(ty_op.operand);
                    } else {
                        const v = try self.lowerRef(ty_op.operand);
                        if (v != .mem) return self.fail("opt_pay_mem");
                        const al = opt_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        self.vals[bi] = try self.emitLoadVal(v.mem.ptr, 0, child_ty, memFlagsForAlign(al, false));
                    }
                },
                .optional_payload_ptr => {
                    const ty_op = datas[bi].ty_op;
                    const ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty) or !self.isSupportedScalarPtr(ty_op.ty)) return self.fail("opt_pay_ptr_ty");
                    // Payload is always at offset 0 for both ptr-like and non-ptr optionals!
                    self.vals[bi] = .{ .scalar = try self.lowerScalarRef(ty_op.operand) };
                },
                .optional_payload_ptr_set => {
                    const ty_op = datas[bi].ty_op;
                    const ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty) or !self.isSupportedScalarPtr(ty_op.ty)) return self.fail("opt_pay_ptr_set_ty");
                    const opt_ty = ptr_ty.childType(zcu);
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    if (!opt_ty.optionalReprIsPayload(zcu)) {
                        const child_size = opt_ty.optionalChild(zcu).abiSize(zcu);
                        if (child_size > std.math.maxInt(i32)) return self.fail("opt_set_off");
                        const flags = try self.memFlagsForPtr(ptr_ty);
                        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 1);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = ptr_id, .val = one, .off = @intCast(child_size), .flags = subFlags(flags, child_size) },
                        });
                    }
                    self.vals[bi] = .{ .scalar = ptr_id };
                },
                .wrap_optional => {
                    const ty_op = datas[bi].ty_op;
                    const opt_ty = ty_op.ty;
                    const child_ty = opt_ty.optionalChild(zcu);
                    if (opt_ty.optionalReprIsPayload(zcu)) {
                        self.vals[bi] = try self.lowerRef(ty_op.operand);
                    } else {
                        const slot_ptr = try self.allocSlotForType(opt_ty);
                        const al = opt_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const flags = memFlagsForAlign(al, false);
                        if (child_ty.hasRuntimeBits(zcu)) {
                            const pay_val = try self.lowerRef(ty_op.operand);
                            try self.emitStoreVal(slot_ptr, 0, child_ty, pay_val, flags, false);
                        }
                        const child_size = child_ty.abiSize(zcu);
                        if (child_size > std.math.maxInt(i32)) return self.fail("wrap_opt_off");
                        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 1);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot_ptr, .val = one, .off = @intCast(child_size), .flags = subFlags(flags, child_size) },
                        });
                        self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = opt_ty } };
                    }
                },
                .is_err, .is_non_err => {
                    const un_op = datas[bi].un_op;
                    const eu_ty = self.air.typeOf(un_op, ip);
                    const eu_val = try self.lowerRef(un_op);
                    const err_code = try self.emitErrCodeOfEu(eu_val, eu_ty);
                    const err_sty = self.func.instConst(err_code).ty;
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    const cond: ICmpCond = if (tag == .is_err) .ne else .eq;
                    self.vals[bi] = .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = cond, .a = err_code, .b = zero },
                    }) };
                },
                .is_err_ptr, .is_non_err_ptr => {
                    const un_op = datas[bi].un_op;
                    const eu_ptr_ty = self.air.typeOf(un_op, ip);
                    const ptr_id = try self.lowerScalarRef(un_op);
                    const err_code = try self.emitErrCodeOfEuPtr(ptr_id, eu_ptr_ty);
                    const err_sty = self.func.instConst(err_code).ty;
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    const cond: ICmpCond = if (tag == .is_err_ptr) .ne else .eq;
                    self.vals[bi] = .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = cond, .a = err_code, .b = zero },
                    }) };
                },
                .is_named_enum_value => {
                    const un_op = datas[bi].un_op;
                    const enum_ty = self.air.typeOf(un_op, ip);
                    if (ip.indexToKey(enum_ty.toIntern()) != .enum_type) return self.fail("is_named_enum_non_enum");
                    const loaded_enum = ip.loadEnumType(enum_ty.toIntern());
                    const tag_ty = Type.fromInterned(loaded_enum.int_tag_type);
                    const int_info = tag_ty.intInfo(zcu);
                    if (int_info.bits == 0) {
                        const c = try self.func.addIconst(self.gpa, self.cur_bb, .i1, if (loaded_enum.field_names.len > 0) 1 else 0);
                        self.vals[bi] = .{ .scalar = c };
                    } else {
                        if (int_info.bits > 64) return self.fail("is_named_enum_wide");
                        const sty = self.mapScalarType(tag_ty) orelse return self.fail("is_named_enum_ty");
                        const sty_bits = sty.bitSize(self.target);
                        var val = try self.lowerScalarRef(un_op);
                        if (int_info.bits < sty_bits) {
                            if (int_info.signedness == .unsigned) {
                                const mask: u64 = (@as(u64, 1) << @intCast(int_info.bits)) - 1;
                                const cm = try self.func.addIconst(self.gpa, self.cur_bb, sty, mask);
                                val = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = val, .b = cm } });
                            } else {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, sty, sty_bits - int_info.bits);
                                const shl_v = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = val, .b = sh } });
                                val = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, sty, .{ .bin = .{ .a = shl_v, .b = sh } });
                            }
                        }

                        if (loaded_enum.field_values.len == 0) {
                            const n_fields: u64 = loaded_enum.field_names.len;
                            if (n_fields == 0) {
                                self.vals[bi] = .{ .scalar = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 0) };
                            } else if (int_info.bits < 64 and n_fields == (@as(u64, 1) << @intCast(int_info.bits))) {
                                self.vals[bi] = .{ .scalar = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1) };
                            } else {
                                const cn = try self.func.addIconst(self.gpa, self.cur_bb, sty, n_fields);
                                self.vals[bi] = .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                    .icmp = .{ .cond = .ult, .a = val, .b = cn },
                                }) };
                            }
                        } else {
                            const fvals = loaded_enum.field_values.get(ip);
                            if (fvals.len == 0) {
                                self.vals[bi] = .{ .scalar = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 0) };
                            } else if (fvals.len <= 16) {
                                const sty_mask: u64 = if (sty_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(sty_bits)) - 1;
                                var acc: InstId = .none;
                                for (fvals) |fv_ip| {
                                    const fv = Value.fromInterned(fv_ip);
                                    const raw_bits: u64 = if (int_info.signedness == .signed)
                                        @bitCast(fv.toSignedInt(zcu))
                                    else
                                        fv.toUnsignedInt(zcu);
                                    const cf = try self.func.addIconst(self.gpa, self.cur_bb, sty, raw_bits & sty_mask);
                                    const eq_i = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                        .icmp = .{ .cond = .eq, .a = val, .b = cf },
                                    });
                                    acc = if (acc == .none)
                                        eq_i
                                    else
                                        try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = acc, .b = eq_i } });
                                }
                                self.vals[bi] = .{ .scalar = acc };
                            } else {
                                return self.fail("is_named_enum_large");
                            }
                        }
                    }
                },
                .error_name => {
                    if (!self.isAarch64()) return self.fail("error_name_arch");
                    const err_bits = zcu.errorSetBits();
                    if (err_bits == 0 or err_bits > 32) return self.fail("error_name_bits");
                    const un_op = datas[bi].un_op;
                    const err_ty = self.air.typeOf(un_op, ip);
                    const err_sty = self.mapScalarType(err_ty) orelse return self.fail("error_name_ty");
                    if (!err_sty.isInt()) return self.fail("error_name_nonint");
                    const raw_err = try self.lowerScalarRef(un_op);
                    const masked_err = try self.maskOddIfNeeded(raw_err, err_ty, err_sty);
                    const err_i64 = if (err_sty == .i64)
                        masked_err
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = masked_err } });

                    // Match `codegen/aarch64/Select.zig`'s `.error_name` table lookup:
                    // `LazySymbol{ .kind = .const_data (1), .ty = .anyerror_type }` holds a table of
                    // `u32` byte offsets indexed by error code followed by sentinel-0 strings relative
                    // to the same base address.
                    const lazy_id = try self.func.addLazySym(self.gpa, 1, @backingInt(InternPool.Index.anyerror_type));
                    const base = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                        .sym = .{ .kind = .lazy_sym, .id = lazy_id },
                    });
                    const sh2 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 2);
                    const entry_off = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{
                        .bin = .{ .a = err_i64, .b = sh2 },
                    });
                    const entry_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base, .b = entry_off },
                    });
                    const start_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                        .load = .{ .ptr = entry_ptr, .off = 0, .flags = MemFlags.fromAlign(4) },
                    });
                    const end_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                        .load = .{ .ptr = entry_ptr, .off = 4, .flags = MemFlags.fromAlign(4) },
                    });
                    const start_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{
                        .un = .{ .a = start_u32 },
                    });
                    const name_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base, .b = start_i64 },
                    });
                    const one_i32 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 1);
                    const end_m1 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{
                        .bin = .{ .a = end_u32, .b = one_i32 },
                    });
                    const len_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{
                        .bin = .{ .a = end_m1, .b = start_u32 },
                    });
                    const ptr_int_ty = self.ptrIntTy();
                    const name_len = if (ptr_int_ty == .i32)
                        len_u32
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, ptr_int_ty, .{ .un = .{ .a = len_u32 } });
                    self.vals[bi] = .{ .slice = .{ .ptr = name_ptr, .len = name_len } };
                },
                .tag_name => {
                    const un_op = datas[bi].un_op;
                    const enum_ty = self.air.typeOf(un_op, ip);
                    if (ip.indexToKey(enum_ty.toIntern()) != .enum_type) return self.fail("tag_name_non_enum");
                    const loaded_enum = ip.loadEnumType(enum_ty.toIntern());
                    const names = loaded_enum.field_names.get(ip);
                    if (names.len == 0) return self.fail("tag_name_empty");
                    const ptr_int_ty = self.ptrIntTy();

                    const tag_ty = Type.fromInterned(loaded_enum.int_tag_type);
                    const int_info = tag_ty.intInfo(zcu);
                    // On backends without `.is_named_enum_value` (e.g. AArch64), `Sema` does not
                    // emit a pre-check for `@tagName`, so trap here on unnamed values in safe builds.
                    const need_tag_safety = loaded_enum.nonexhaustive and
                        self.is_safe_mode and
                        !zcu.backendSupportsFeature(.is_named_enum_value);

                    if (names.len > 64) {
                        if (int_info.bits == 0 or int_info.bits > 64) return self.fail("tag_name_large");
                        const fvals = if (loaded_enum.field_values.len > 0) loaded_enum.field_values.get(ip) else &.{};
                        const sty = self.mapScalarType(tag_ty) orelse return self.fail("tag_name_ty");
                        const sty_bits = sty.bitSize(self.target);
                        const sty_mask: u64 = if (sty_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(sty_bits)) - 1;
                        // Check whether tag values are dense/contiguous so we can use an O(1) offset table;
                        // otherwise fall back to a sorted `(tags[], offsets[], blob)` UAV table with O(log N) binary search.
                        var base_bits: u64 = 0;
                        var is_contiguous = true;
                        if (fvals.len > 0) {
                            if (fvals.len != names.len) return self.fail("tag_name_large");
                            const fv0 = Value.fromInterned(fvals[0]);
                            base_bits = if (int_info.signedness == .signed)
                                @bitCast(fv0.toSignedInt(zcu))
                            else
                                fv0.toUnsignedInt(zcu);
                            for (fvals[1..], 1..) |fv_ip, i| {
                                const fv = Value.fromInterned(fv_ip);
                                const cur_bits: u64 = if (int_info.signedness == .signed)
                                    @bitCast(fv.toSignedInt(zcu))
                                else
                                    fv.toUnsignedInt(zcu);
                                if (cur_bits != base_bits +% @as(u64, i)) {
                                    is_contiguous = false;
                                    break;
                                }
                            }
                        }

                        var blob: std.ArrayList(u8) = .empty;
                        defer blob.deinit(self.gpa);
                        const off_elems = try self.gpa.alloc(InternPool.Index, names.len + 1);
                        defer self.gpa.free(off_elems);

                        var tag_uav: u32 = 0;
                        var tag_entry_shift: u64 = 0;
                        var tag_entry_align: u64 = 1;

                        if (is_contiguous) {
                            var cur_off: u32 = 0;
                            for (names, 0..) |name_ip, idx| {
                                const s = name_ip.toSlice(ip);
                                off_elems[idx] = try self.pt.intern(.{ .int = .{
                                    .ty = .u32_type,
                                    .storage = .{ .u64 = cur_off },
                                } });
                                try blob.appendSlice(self.gpa, s);
                                try blob.append(self.gpa, 0);
                                cur_off = std.math.add(u32, cur_off, @intCast(s.len + 1)) catch return self.fail("tag_name_large");
                            }
                            off_elems[names.len] = try self.pt.intern(.{ .int = .{
                                .ty = .u32_type,
                                .storage = .{ .u64 = cur_off },
                            } });
                        } else {
                            // Sort entries by canonical unsigned `sty`-width bit pattern so both
                            // signed and unsigned (and odd-width) enums share a single `.ult` binary search.
                            const TagNameEntry = struct {
                                bits: u64,
                                name_ip: InternPool.NullTerminatedString,
                                fn lessThan(_: void, a: @This(), b: @This()) bool {
                                    return a.bits < b.bits;
                                }
                            };
                            const tag_entry_bits: u16 = switch (sty) {
                                .i8 => 8,
                                .i16 => 16,
                                .i32 => 32,
                                .i64 => 64,
                                else => return self.fail("tag_name_ty"),
                            };
                            tag_entry_shift = switch (sty) {
                                .i8 => 0,
                                .i16 => 1,
                                .i32 => 2,
                                .i64 => 3,
                                else => unreachable,
                            };
                            tag_entry_align = tag_entry_bits / 8;
                            const tag_entry_ty = try self.pt.intType(.unsigned, tag_entry_bits);

                            const entries = try self.gpa.alloc(TagNameEntry, names.len);
                            defer self.gpa.free(entries);
                            for (names, 0..) |name_ip, i| {
                                const fv = Value.fromInterned(fvals[i]);
                                const raw_bits: u64 = if (int_info.signedness == .signed)
                                    @bitCast(fv.toSignedInt(zcu))
                                else
                                    fv.toUnsignedInt(zcu);
                                entries[i] = .{
                                    .bits = raw_bits & sty_mask,
                                    .name_ip = name_ip,
                                };
                            }
                            std.mem.sort(TagNameEntry, entries, {}, TagNameEntry.lessThan);

                            const tag_elems = try self.gpa.alloc(InternPool.Index, names.len);
                            defer self.gpa.free(tag_elems);
                            var cur_off: u32 = 0;
                            for (entries, 0..) |entry, idx| {
                                tag_elems[idx] = try self.pt.intern(.{ .int = .{
                                    .ty = tag_entry_ty.toIntern(),
                                    .storage = .{ .u64 = entry.bits },
                                } });
                                const s = entry.name_ip.toSlice(ip);
                                off_elems[idx] = try self.pt.intern(.{ .int = .{
                                    .ty = .u32_type,
                                    .storage = .{ .u64 = cur_off },
                                } });
                                try blob.appendSlice(self.gpa, s);
                                try blob.append(self.gpa, 0);
                                cur_off = std.math.add(u32, cur_off, @intCast(s.len + 1)) catch return self.fail("tag_name_large");
                            }
                            off_elems[names.len] = try self.pt.intern(.{ .int = .{
                                .ty = .u32_type,
                                .storage = .{ .u64 = cur_off },
                            } });

                            const tag_arr_ty = try self.pt.arrayType(.{
                                .len = names.len,
                                .child = tag_entry_ty.toIntern(),
                            });
                            const tag_ptr_ty = try self.pt.singleConstPtrType(tag_arr_ty);
                            const tag_arr_val = try self.pt.intern(.{ .aggregate = .{
                                .ty = tag_arr_ty.toIntern(),
                                .storage = .{ .elems = tag_elems },
                            } });
                            tag_uav = try self.func.addUav(self.gpa, @backingInt(tag_arr_val), @backingInt(tag_ptr_ty.toIntern()));
                        }

                        const blob_str = try zcu.intern_pool.getOrPutString(self.gpa, zcu.comp.io, self.pt.tid, blob.items, .maybe_embedded_nulls);
                        const blob_arr_ty = try self.pt.arrayType(.{
                            .len = blob.items.len,
                            .child = .u8_type,
                        });
                        const blob_ptr_ty = try self.pt.singleConstPtrType(blob_arr_ty);
                        const blob_arr_val = try self.pt.intern(.{ .aggregate = .{
                            .ty = blob_arr_ty.toIntern(),
                            .storage = .{ .bytes = blob_str },
                        } });
                        const blob_uav = try self.func.addUav(self.gpa, @backingInt(blob_arr_val), @backingInt(blob_ptr_ty.toIntern()));

                        const off_arr_ty = try self.pt.arrayType(.{
                            .len = names.len + 1,
                            .child = .u32_type,
                        });
                        const off_ptr_ty = try self.pt.singleConstPtrType(off_arr_ty);
                        const off_arr_val = try self.pt.intern(.{ .aggregate = .{
                            .ty = off_arr_ty.toIntern(),
                            .storage = .{ .elems = off_elems },
                        } });
                        const off_uav = try self.func.addUav(self.gpa, @backingInt(off_arr_val), @backingInt(off_ptr_ty.toIntern()));

                        const raw_val = try self.lowerScalarRef(un_op);
                        const val = try self.canonOddIfNeeded(raw_val, tag_ty, sty);
                        const ptr_int_bits = ptr_int_ty.bitSize(self.target);
                        // Compare at full `max(sty_bits, ptr_int_bits)` width so upper bits of
                        // 64-bit tags on 32-bit targets can never truncate/alias into a valid tag.
                        const cmp_sty = if (sty_bits > ptr_int_bits) sty else ptr_int_ty;

                        const idx_val = if (is_contiguous) blk_idx: {
                            const adj_val = if (base_bits == 0) val else blk_adj: {
                                const base_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, base_bits & sty_mask);
                                break :blk_adj try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = val, .b = base_c } });
                            };
                            if (need_tag_safety) {
                                const cmp_val = if (cmp_sty == sty)
                                    adj_val
                                else
                                    try self.func.appendInst(self.gpa, self.cur_bb, .zext, cmp_sty, .{ .un = .{ .a = adj_val } });
                                const count_c = try self.func.addIconst(self.gpa, self.cur_bb, cmp_sty, names.len);
                                const in_range = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                    .icmp = .{ .cond = .ult, .a = cmp_val, .b = count_c },
                                });
                                const ok_bb = try self.func.addBlock(self.gpa);
                                const trap_bb = try self.func.addBlock(self.gpa);
                                _ = try self.func.addBrIf(self.gpa, self.cur_bb, in_range, ok_bb, &.{}, trap_bb, &.{});
                                _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
                                self.cur_bb = ok_bb;
                            }
                            break :blk_idx if (sty == ptr_int_ty)
                                adj_val
                            else if (sty_bits < ptr_int_bits)
                                try self.func.appendInst(self.gpa, self.cur_bb, .zext, ptr_int_ty, .{ .un = .{ .a = adj_val } })
                            else
                                try self.func.appendInst(self.gpa, self.cur_bb, .trunc, ptr_int_ty, .{ .un = .{ .a = adj_val } });
                        } else blk_idx: {
                            const val_u = if (cmp_sty == sty)
                                val
                            else
                                try self.func.appendInst(self.gpa, self.cur_bb, .zext, cmp_sty, .{ .un = .{ .a = val } });
                            const tag_base = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                                .sym = .{ .kind = .uav, .id = tag_uav },
                            });
                            const zero_p = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, 0);
                            const len_p = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, names.len);
                            const one_p = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, 1);
                            const tag_sh = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, tag_entry_shift);

                            const hdr_bb = try self.func.addBlock(self.gpa);
                            const lo_p = try self.func.addBlockParam(self.gpa, hdr_bb, ptr_int_ty);
                            const hi_p = try self.func.addBlockParam(self.gpa, hdr_bb, ptr_int_ty);
                            const body_bb = try self.func.addBlock(self.gpa);
                            const step_bb = try self.func.addBlock(self.gpa);
                            const found_bb = try self.func.addBlock(self.gpa);
                            const idx_found = try self.func.addBlockParam(self.gpa, found_bb, ptr_int_ty);
                            const trap_bb = try self.func.addBlock(self.gpa);

                            _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{ zero_p, len_p });

                            const has_more = try self.func.appendInst(self.gpa, hdr_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .ult, .a = lo_p, .b = hi_p },
                            });
                            _ = try self.func.addBrIf(self.gpa, hdr_bb, has_more, body_bb, &.{}, trap_bb, &.{});
                            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });

                            const span = try self.func.appendInst(self.gpa, body_bb, .sub, ptr_int_ty, .{
                                .bin = .{ .a = hi_p, .b = lo_p },
                            });
                            const half = try self.func.appendInst(self.gpa, body_bb, .shr_u, ptr_int_ty, .{
                                .bin = .{ .a = span, .b = one_p },
                            });
                            const mid = try self.func.appendInst(self.gpa, body_bb, .add, ptr_int_ty, .{
                                .bin = .{ .a = lo_p, .b = half },
                            });
                            const byte_off = if (tag_entry_shift == 0)
                                mid
                            else
                                try self.func.appendInst(self.gpa, body_bb, .shl, ptr_int_ty, .{
                                    .bin = .{ .a = mid, .b = tag_sh },
                                });
                            const cur_ptr = try self.func.appendInst(self.gpa, body_bb, .ptr_add, .ptr, .{
                                .bin = .{ .a = tag_base, .b = byte_off },
                            });
                            const cur_raw = try self.func.appendInst(self.gpa, body_bb, .load, sty, .{
                                .load = .{ .ptr = cur_ptr, .off = 0, .flags = MemFlags.fromAlign(@intCast(tag_entry_align)) },
                            });
                            const cur_val = if (cmp_sty == sty)
                                cur_raw
                            else
                                try self.func.appendInst(self.gpa, body_bb, .zext, cmp_sty, .{ .un = .{ .a = cur_raw } });
                            const is_eq = try self.func.appendInst(self.gpa, body_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .eq, .a = cur_val, .b = val_u },
                            });
                            _ = try self.func.addBrIf(self.gpa, body_bb, is_eq, found_bb, &.{mid}, step_bb, &.{});

                            const is_lt = try self.func.appendInst(self.gpa, step_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .ult, .a = cur_val, .b = val_u },
                            });
                            const mid_p1 = try self.func.appendInst(self.gpa, step_bb, .add, ptr_int_ty, .{
                                .bin = .{ .a = mid, .b = one_p },
                            });
                            const new_lo = try self.func.appendInst(self.gpa, step_bb, .select, ptr_int_ty, .{
                                .select = .{ .cond = is_lt, .t = mid_p1, .f = lo_p },
                            });
                            const new_hi = try self.func.appendInst(self.gpa, step_bb, .select, ptr_int_ty, .{
                                .select = .{ .cond = is_lt, .t = hi_p, .f = mid },
                            });
                            _ = try self.func.addJmp(self.gpa, step_bb, hdr_bb, &.{ new_lo, new_hi });

                            self.cur_bb = found_bb;
                            break :blk_idx idx_found;
                        };
                        const off_base = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                            .sym = .{ .kind = .uav, .id = off_uav },
                        });
                        const sh2 = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, 2);
                        const entry_off = try self.func.appendInst(self.gpa, self.cur_bb, .shl, ptr_int_ty, .{
                            .bin = .{ .a = idx_val, .b = sh2 },
                        });
                        const entry_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                            .bin = .{ .a = off_base, .b = entry_off },
                        });
                        const start_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                            .load = .{ .ptr = entry_ptr, .off = 0, .flags = MemFlags.fromAlign(4) },
                        });
                        const end_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                            .load = .{ .ptr = entry_ptr, .off = 4, .flags = MemFlags.fromAlign(4) },
                        });
                        const one_u32 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 1);
                        const end_m1 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{
                            .bin = .{ .a = end_u32, .b = one_u32 },
                        });
                        const len_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{
                            .bin = .{ .a = end_m1, .b = start_u32 },
                        });
                        const blob_base = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                            .sym = .{ .kind = .uav, .id = blob_uav },
                        });
                        const start_p = if (ptr_int_ty == .i32)
                            start_u32
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .zext, ptr_int_ty, .{ .un = .{ .a = start_u32 } });
                        const name_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                            .bin = .{ .a = blob_base, .b = start_p },
                        });
                        const name_len = if (ptr_int_ty == .i32)
                            len_u32
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .zext, ptr_int_ty, .{ .un = .{ .a = len_u32 } });
                        self.vals[bi] = .{ .slice = .{ .ptr = name_ptr, .len = name_len } };
                        continue;
                    }

                    // Helper closure isn't available in Zig, so materialize each field's
                    // sentinel-0 byte array UAV directly and fold into a branchless select chain.
                    const first_name_ip = names[0];
                    const first_len = first_name_ip.length(ip);
                    const first_arr_ty = try self.pt.arrayType(.{
                        .len = first_len,
                        .sentinel = .zero_u8,
                        .child = .u8_type,
                    });
                    const first_ptr_ty = try self.pt.singleConstPtrType(first_arr_ty);
                    const first_arr_val = try self.pt.intern(.{ .aggregate = .{
                        .ty = first_arr_ty.toIntern(),
                        .storage = .{ .bytes = first_name_ip.toString() },
                    } });
                    const first_uav = try self.func.addUav(self.gpa, @backingInt(first_arr_val), @backingInt(first_ptr_ty.toIntern()));
                    var acc_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                        .sym = .{ .kind = .uav, .id = first_uav },
                    });
                    var acc_len = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, first_len);

                    if (int_info.bits != 0 and (names.len > 1 or need_tag_safety)) {
                        if (int_info.bits > 64) return self.fail("tag_name_wide");
                        const sty = self.mapScalarType(tag_ty) orelse return self.fail("tag_name_ty");
                        const sty_bits = sty.bitSize(self.target);
                        const sty_mask: u64 = if (sty_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(sty_bits)) - 1;
                        const raw_val = try self.lowerScalarRef(un_op);
                        const val = try self.canonOddIfNeeded(raw_val, tag_ty, sty);
                        const fvals = if (loaded_enum.field_values.len > 0) loaded_enum.field_values.get(ip) else &.{};
                        var matched: InstId = .none;
                        if (need_tag_safety) {
                            const first_raw_bits: u64 = if (fvals.len > 0) blk_fv0: {
                                const fv0 = Value.fromInterned(fvals[0]);
                                break :blk_fv0 if (int_info.signedness == .signed)
                                    @bitCast(fv0.toSignedInt(zcu))
                                else
                                    fv0.toUnsignedInt(zcu);
                            } else 0;
                            const cf0 = try self.func.addIconst(self.gpa, self.cur_bb, sty, first_raw_bits & sty_mask);
                            matched = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .eq, .a = val, .b = cf0 },
                            });
                        }
                        for (names[1..], 1..) |name_ip, idx| {
                            const name_len = name_ip.length(ip);
                            const arr_ty = try self.pt.arrayType(.{
                                .len = name_len,
                                .sentinel = .zero_u8,
                                .child = .u8_type,
                            });
                            const ptr_ty = try self.pt.singleConstPtrType(arr_ty);
                            const arr_val = try self.pt.intern(.{ .aggregate = .{
                                .ty = arr_ty.toIntern(),
                                .storage = .{ .bytes = name_ip.toString() },
                            } });
                            const uav_idx = try self.func.addUav(self.gpa, @backingInt(arr_val), @backingInt(ptr_ty.toIntern()));
                            const cand_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                                .sym = .{ .kind = .uav, .id = uav_idx },
                            });
                            const cand_len = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, name_len);
                            const raw_bits: u64 = if (fvals.len > 0) blk_fv: {
                                const fv = Value.fromInterned(fvals[idx]);
                                break :blk_fv if (int_info.signedness == .signed)
                                    @bitCast(fv.toSignedInt(zcu))
                                else
                                    fv.toUnsignedInt(zcu);
                            } else @intCast(idx);
                            const cf = try self.func.addIconst(self.gpa, self.cur_bb, sty, raw_bits & sty_mask);
                            const is_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .eq, .a = val, .b = cf },
                            });
                            acc_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .select, .ptr, .{
                                .select = .{ .cond = is_eq, .t = cand_ptr, .f = acc_ptr },
                            });
                            acc_len = try self.func.appendInst(self.gpa, self.cur_bb, .select, ptr_int_ty, .{
                                .select = .{ .cond = is_eq, .t = cand_len, .f = acc_len },
                            });
                            if (need_tag_safety) {
                                matched = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{
                                    .bin = .{ .a = matched, .b = is_eq },
                                });
                            }
                        }
                        if (need_tag_safety) {
                            const ok_bb = try self.func.addBlock(self.gpa);
                            const trap_bb = try self.func.addBlock(self.gpa);
                            _ = try self.func.addBrIf(self.gpa, self.cur_bb, matched, ok_bb, &.{}, trap_bb, &.{});
                            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
                            self.cur_bb = ok_bb;
                        }
                    }
                    self.vals[bi] = .{ .slice = .{ .ptr = acc_ptr, .len = acc_len } };
                },
                .unwrap_errunion_err => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ty = self.air.typeOf(ty_op.operand, ip);
                    const eu_val = try self.lowerRef(ty_op.operand);
                    self.vals[bi] = .{ .scalar = try self.emitErrCodeOfEu(eu_val, eu_ty) };
                },
                .unwrap_errunion_err_ptr => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    self.vals[bi] = .{ .scalar = try self.emitErrCodeOfEuPtr(ptr_id, eu_ptr_ty) };
                },
                .unwrap_errunion_payload => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ty = self.air.typeOf(ty_op.operand, ip);
                    const payload_ty = ty_op.ty;
                    if (!payload_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const eu_val = try self.lowerRef(ty_op.operand);
                    if (eu_val != .mem) return self.fail("unwrap_eu_pay_mem");
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    if (pay_off > std.math.maxInt(i32)) return self.fail("unwrap_eu_pay_off");
                    const al = eu_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    self.vals[bi] = try self.emitLoadVal(eu_val.mem.ptr, @intCast(pay_off), payload_ty, subFlags(memFlagsForAlign(al, false), pay_off));
                },
                .unwrap_errunion_payload_ptr => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(eu_ptr_ty) or !self.isSupportedScalarPtr(ty_op.ty)) return self.fail("unwrap_eu_pay_ptr_ty");
                    const payload_ty = eu_ptr_ty.childType(zcu).errorUnionPayload(zcu);
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    self.vals[bi] = .{ .scalar = try self.emitPtrAddConst(ptr_id, pay_off) };
                },
                .errunion_payload_ptr_set => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(eu_ptr_ty) or !self.isSupportedScalarPtr(ty_op.ty)) return self.fail("eu_pay_ptr_set_ty");
                    const payload_ty = eu_ptr_ty.childType(zcu).errorUnionPayload(zcu);
                    const err_sty = self.errIntTy() orelse return self.fail("eu_set_err_sty");
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    const flags = try self.memFlagsForPtr(eu_ptr_ty);
                    const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    if (err_off > std.math.maxInt(i32)) return self.fail("eu_set_err_off");
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = ptr_id, .val = zero, .off = @intCast(err_off), .flags = subFlags(flags, err_off) },
                    });
                    self.vals[bi] = .{ .scalar = try self.emitPtrAddConst(ptr_id, pay_off) };
                },
                .wrap_errunion_err => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ty = ty_op.ty;
                    const payload_ty = eu_ty.errorUnionPayload(zcu);
                    const err_id = try self.lowerScalarRef(ty_op.operand);
                    if (!payload_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .{ .scalar = err_id };
                        continue;
                    }
                    const slot_ptr = try self.allocSlotForType(eu_ty);
                    const al = eu_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    const flags = memFlagsForAlign(al, false);
                    const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
                    if (err_off > std.math.maxInt(i32)) return self.fail("wrap_eu_err_off");
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot_ptr, .val = err_id, .off = @intCast(err_off), .flags = subFlags(flags, err_off) },
                    });
                    self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = eu_ty } };
                },
                .wrap_errunion_payload => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ty = ty_op.ty;
                    const payload_ty = eu_ty.errorUnionPayload(zcu);
                    const err_sty = self.errIntTy() orelse return self.fail("wrap_eu_pay_err_sty");
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    if (!payload_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .{ .scalar = zero };
                        continue;
                    }
                    const slot_ptr = try self.allocSlotForType(eu_ty);
                    const al = eu_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    const flags = memFlagsForAlign(al, false);
                    const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    if (err_off > std.math.maxInt(i32) or pay_off > std.math.maxInt(i32)) return self.fail("wrap_eu_pay_off");
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot_ptr, .val = zero, .off = @intCast(err_off), .flags = subFlags(flags, err_off) },
                    });
                    const pay_val = try self.lowerRef(ty_op.operand);
                    try self.emitStoreVal(slot_ptr, @intCast(pay_off), payload_ty, pay_val, subFlags(flags, pay_off), false);
                    self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = eu_ty } };
                },
                .error_cast => {
                    const ty_op = datas[bi].ty_op;
                    const v = try self.lowerRef(ty_op.operand);
                    // All Zig error sets share the global u16 error table; re-tag `.mem` with `ty_op.ty`.
                    self.vals[bi] = switch (v) {
                        .mem => |m| .{ .mem = .{ .ptr = m.ptr, .ty = ty_op.ty } },
                        else => v,
                    };
                },
                .@"try", .try_cold => {
                    const unwrapped = self.air.unwrapTry(inst);
                    const eu_ty = self.air.typeOf(unwrapped.error_union, ip);
                    const payload_ty = eu_ty.errorUnionPayload(zcu);
                    const eu_val = try self.lowerRef(unwrapped.error_union);
                    const err_code = try self.emitErrCodeOfEu(eu_val, eu_ty);
                    const err_sty = self.func.instConst(err_code).ty;
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    const is_err = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ne, .a = err_code, .b = zero },
                    });
                    const err_bb = try self.func.addBlock(self.gpa);
                    const ok_bb = try self.func.addBlock(self.gpa);
                    _ = try self.func.addBrIf(self.gpa, self.cur_bb, is_err, err_bb, &.{}, ok_bb, &.{});

                    self.cur_bb = err_bb;
                    self.terminated = false;
                    try self.lowerBody(unwrapped.else_body);
                    if (!self.terminated) return self.fail("try_else_unterm");

                    self.cur_bb = ok_bb;
                    self.terminated = false;
                    if (!payload_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                    } else {
                        if (eu_val != .mem) return self.fail("try_pay_mem");
                        const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                        if (pay_off > std.math.maxInt(i32)) return self.fail("try_pay_off");
                        const al = eu_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        self.vals[bi] = try self.emitLoadVal(eu_val.mem.ptr, @intCast(pay_off), payload_ty, subFlags(memFlagsForAlign(al, false), pay_off));
                    }
                },
                .try_ptr, .try_ptr_cold => {
                    const unwrapped = self.air.unwrapTryPtr(inst);
                    const eu_ptr_ty = self.air.typeOf(unwrapped.error_union_ptr, ip);
                    const eu_ty = eu_ptr_ty.childType(zcu);
                    const payload_ty = eu_ty.errorUnionPayload(zcu);
                    const ptr_id = try self.lowerScalarRef(unwrapped.error_union_ptr);
                    const err_code = try self.emitErrCodeOfEuPtr(ptr_id, eu_ptr_ty);
                    const err_sty = self.func.instConst(err_code).ty;
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    const is_err = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ne, .a = err_code, .b = zero },
                    });
                    const err_bb = try self.func.addBlock(self.gpa);
                    const ok_bb = try self.func.addBlock(self.gpa);
                    _ = try self.func.addBrIf(self.gpa, self.cur_bb, is_err, err_bb, &.{}, ok_bb, &.{});

                    self.cur_bb = err_bb;
                    self.terminated = false;
                    try self.lowerBody(unwrapped.else_body);
                    if (!self.terminated) return self.fail("try_ptr_else_unterm");

                    self.cur_bb = ok_bb;
                    self.terminated = false;
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    self.vals[bi] = .{ .scalar = try self.emitPtrAddConst(ptr_id, pay_off) };
                },
                .int_cast, .int_cast_safe, .trunc => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    self.vals[bi] = try self.lowerIntCastOrTrunc(src_ty, dst_ty, ty_op.operand);
                },
                .bit_cast => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    self.vals[bi] = try self.lowerBitCast(src_ty, dst_ty, ty_op.operand);
                },
                .reduce, .reduce_optimized => {
                    const red = datas[bi].reduce;
                    const vec_ty = self.air.typeOf(red.operand, ip);
                    if (self.isBoolOrU1Vec(vec_ty)) |blen| {
                        const op_val = try self.lowerRef(red.operand);
                        if (op_val == .vec_bits) {
                            const bits = op_val.vec_bits.bits;
                            const id: InstId = switch (red.operation) {
                                .Or => blk: {
                                    const z = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                        .icmp = .{ .cond = .ne, .a = bits, .b = z },
                                    });
                                },
                                .And => blk: {
                                    const fm = try self.func.addIconst(self.gpa, self.cur_bb, .i64, vecBitsMask(blen));
                                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                        .icmp = .{ .cond = .eq, .a = bits, .b = fm },
                                    });
                                },
                                .Xor => blk: {
                                    const pc = try self.func.appendInst(self.gpa, self.cur_bb, .popcnt, .i64, .{ .un = .{ .a = bits } });
                                    const one = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
                                    const parity = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = pc, .b = one } });
                                    const z = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                        .icmp = .{ .cond = .ne, .a = parity, .b = z },
                                    });
                                },
                                else => return self.fail("reduce_bool_op"),
                            };
                            self.vals[bi] = .{ .scalar = id };
                            continue;
                        }
                        // Reduce a lane-mask vector (`cmp_vector`) to `i1` via `vmovemask` + `icmp`.
                        // Because every lane is all-1s or all-0s, every byte's MSB equals its lane's
                        // truth value regardless of element width (`i8`/`i16`/`i32`/`i64`).
                        if (op_val != .vec_mask) return self.fail("reduce_bool_vec");
                        const vm = op_val.vec_mask;
                        const full_mask: u64 = if (vm.sty == .v256) 0xFFFF_FFFF else 0xFFFF;
                        const bits = try self.func.appendInst(self.gpa, self.cur_bb, .vmovemask, .i32, .{
                            .un = .{ .a = vm.mask },
                        });
                        const rhs_val: u64, const cond: ir.ICmpCond = switch (red.operation) {
                            .Or => if (!vm.inverted) .{ 0, .ne } else .{ full_mask, .ne },
                            .And => if (!vm.inverted) .{ full_mask, .eq } else .{ 0, .eq },
                            else => return self.fail("reduce_bool_op"),
                        };
                        const rhs = try self.func.addIconst(self.gpa, self.cur_bb, .i32, rhs_val);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = cond, .a = bits, .b = rhs },
                        });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.wideIntVecInfo(vec_ty)) |wv| {
                        const signed = self.isSignedIntType(wv.elem_ty);
                        const op_val = try self.lowerRef(red.operand);
                        const ptr = try self.ensureMemPtr(op_val, vec_ty);
                        const al = vec_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        var acc = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                            .load = .{ .ptr = ptr, .off = 0, .flags = base_flags },
                        });
                        for (1..wv.len) |idx| {
                            const off: u64 = @as(u64, idx) * wv.elem_bytes;
                            const lane = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = ptr, .off = @intCast(off), .flags = subFlags(base_flags, off) },
                            });
                            acc = try self.emitScalarReduceStep(red.operation, wv.elem_sty, signed, acc, lane);
                        }
                        self.vals[bi] = .{ .scalar = acc };
                        continue;
                    }
                    if (self.packedIntVecInfo(vec_ty)) |pv| {
                        const op_val = try self.lowerRef(red.operand);
                        const ptr = try self.ensureMemPtr(op_val, vec_ty);
                        const al = vec_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const raw = try self.func.appendInst(self.gpa, self.cur_bb, .load, pv.store_sty, .{
                            .load = .{ .ptr = ptr, .off = 0, .flags = memFlagsForAlign(al, false) },
                        });
                        const raw64 = if (pv.store_sty == .i64) raw else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw } });
                        const lane_mask: u64 = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
                        const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
                        var acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = raw64, .b = mask_c } });
                        for (1..pv.len) |idx| {
                            const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, @as(u64, idx) * pv.elem_bits);
                            const shifted = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = raw64, .b = sh } });
                            const lane = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = mask_c } });
                            acc = try self.emitScalarReduceStep(red.operation, .i64, false, acc, lane);
                            acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = acc, .b = mask_c } });
                        }
                        const res = if (pv.elem_sty == .i64) acc else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, pv.elem_sty, .{ .un = .{ .a = acc } });
                        self.vals[bi] = .{ .scalar = res };
                        continue;
                    }
                    const vt = self.mapVectorType(vec_ty) orelse return self.fail("reduce_ty");
                    if (red.operation == .Min or red.operation == .Max) {
                        const len: usize = @intCast(vec_ty.vectorLen(zcu));
                        const elem_sty = vt.elem.scalarType();
                        const elem_bytes = vt.elem.byteSize();
                        const signed = self.isSignedIntType(vec_ty.childType(zcu));
                        const op_val = try self.lowerRef(red.operand);
                        const ptr = try self.ensureMemPtr(op_val, vec_ty);
                        const al = vec_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        var acc = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                            .load = .{ .ptr = ptr, .off = 0, .flags = base_flags },
                        });
                        for (1..len) |idx| {
                            const off: u64 = @as(u64, idx) * elem_bytes;
                            const lane = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                                .load = .{ .ptr = ptr, .off = @intCast(off), .flags = subFlags(base_flags, off) },
                            });
                            acc = try self.emitScalarReduceStep(red.operation, elem_sty, signed, acc, lane);
                        }
                        self.vals[bi] = .{ .scalar = acc };
                        continue;
                    }
                    const rop: ir.VecRedOp = switch (red.operation) {
                        .Add => .add,
                        .And => .bit_and,
                        .Or => .bit_or,
                        .Xor => .bit_xor,
                        else => return self.fail("reduce_op"),
                    };
                    const a = try self.lowerScalarRef(red.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .vreduce, vt.elem.scalarType(), .{
                        .vred = .{ .op = rop, .elem = vt.elem, .a = a },
                    });
                    self.vals[bi] = .{ .scalar = id };
                },
                .splat => {
                    const ty_op = datas[bi].ty_op;
                    if (self.wideIntVecInfo(ty_op.ty)) |wv| {
                        const a = try self.lowerScalarRef(ty_op.operand);
                        const dst_ptr = try self.allocSlotForType(ty_op.ty);
                        const al = ty_op.ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        const total_bytes = wv.len * wv.elem_bytes;
                        const vec_elem: ?ir.VecElem = switch (wv.elem_sty) {
                            .i8 => .i8,
                            .i16 => .i16,
                            .i32 => .i32,
                            .i64 => .i64,
                            else => null,
                        };
                        if (!self.is_spirv_kernel and vec_elem != null and total_bytes >= 16 and total_bytes % 16 == 0) {
                            const v = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                                .vsplat = .{ .elem = vec_elem.?, .a = a },
                            });
                            var off: u64 = 0;
                            while (off < total_bytes) : (off += 16) {
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = v, .off = @intCast(off), .flags = subFlags(base_flags, off) },
                                });
                            }
                        } else {
                            for (0..wv.len) |idx| {
                                const off: u64 = @as(u64, idx) * wv.elem_bytes;
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = a, .off = @intCast(off), .flags = subFlags(base_flags, off) },
                                });
                            }
                        }
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = ty_op.ty } };
                        continue;
                    }
                    if (ty_op.ty.zigTypeTag(zcu) == .array) {
                        const arr_ty = ty_op.ty;
                        if (!arr_ty.hasRuntimeBits(zcu)) {
                            self.vals[bi] = .void;
                            continue;
                        }
                        if (!self.isSupportedMemType(arr_ty)) return self.fail("splat_ty");
                        const dst_ptr = try self.allocSlotForType(arr_ty);
                        const al = arr_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        try self.lowerArraySplatInto(dst_ptr, arr_ty, ty_op.operand, memFlagsForAlign(al, false), self.is_safe_mode);
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = arr_ty } };
                        continue;
                    }
                    const vt = self.mapVectorType(ty_op.ty) orelse return self.fail("splat_ty");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, vt.sty, .{
                        .vsplat = .{ .elem = vt.elem, .a = a },
                    });
                    self.vals[bi] = .{ .scalar = id };
                },
                .array_to_vector => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    if (self.mapVectorType(dst_ty) == null and self.wideIntVecInfo(dst_ty) == null) return self.fail("array_to_vec_ty");
                    const src_size = src_ty.abiSize(zcu);
                    const dst_size = dst_ty.abiSize(zcu);
                    if (src_size != dst_size) {
                        const wv = self.wideIntVecInfo(dst_ty) orelse return self.fail("array_to_vec_size");
                        if (src_size != wv.len * wv.elem_bytes or src_size > dst_size) return self.fail("array_to_vec_size");
                        const src_val = try self.lowerRef(ty_op.operand);
                        const ptr = try self.ensureMemPtr(src_val, src_ty);
                        const slot_ptr = try self.allocSlotForType(dst_ty);
                        const dst_al = dst_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const src_al = src_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        try self.emitCopyBytes(slot_ptr, ptr, src_size, memFlagsForAlign(dst_al, false), memFlagsForAlign(src_al, false));
                        self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = dst_ty } };
                        continue;
                    }
                    const src_val = try self.lowerRef(ty_op.operand);
                    const ptr = try self.ensureMemPtr(src_val, src_ty);
                    const al = @min(src_ty.abiAlignment(zcu).toByteUnits() orelse 1, dst_ty.abiAlignment(zcu).toByteUnits() orelse 1);
                    self.vals[bi] = try self.emitLoadVal(ptr, 0, dst_ty, memFlagsForAlign(al, false));
                },
                .cmp_vector, .cmp_vector_optimized => {
                    const ty_pl = datas[bi].ty_pl;
                    const vc = self.air.extraData(Air.VectorCmp, ty_pl.payload).data;
                    const lhs_ty = self.air.typeOf(vc.lhs, ip);
                    const is_signed = self.isSignedIntType(lhs_ty.childType(zcu));
                    if (self.wideIntVecInfo(lhs_ty)) |wv| {
                        const icond: ir.ICmpCond = switch (vc.compareOperator()) {
                            .eq => .eq,
                            .neq => .ne,
                            .gt => if (is_signed) .sgt else .ugt,
                            .lt => if (is_signed) .slt else .ult,
                            .lte => if (is_signed) .sle else .ule,
                            .gte => if (is_signed) .sge else .uge,
                        };
                        const a_val = try self.lowerRef(vc.lhs);
                        const b_val = try self.lowerRef(vc.rhs);
                        const a_ptr = try self.ensureMemPtr(a_val, lhs_ty);
                        const b_ptr = try self.ensureMemPtr(b_val, lhs_ty);
                        const al = lhs_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        var acc = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                        for (0..wv.len) |idx| {
                            const off: u64 = @as(u64, idx) * wv.elem_bytes;
                            const fl = subFlags(base_flags, off);
                            const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                            });
                            const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                            });
                            const cmp = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = icond, .a = ea, .b = eb },
                            });
                            const bit = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = cmp } });
                            const placed = if (idx == 0) bit else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, idx);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = bit, .b = sh } });
                            };
                            acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = placed } });
                        }
                        self.vals[bi] = .{ .vec_bits = .{ .bits = acc, .len = @intCast(wv.len) } };
                        continue;
                    }
                    const vt = self.mapVectorType(lhs_ty) orelse return self.fail("cmp_vec_ty");
                    const cmp_op = vc.compareOperator();
                    const needs_sign_bias = !is_signed and (cmp_op == .gt or cmp_op == .lt or cmp_op == .lte or cmp_op == .gte);
                    const icond: ir.ICmpCond, const inverted: bool = switch (cmp_op) {
                        .eq => .{ .eq, false },
                        .neq => .{ .eq, true },
                        .gt => .{ .sgt, false },
                        .lt => .{ .slt, false },
                        .lte => .{ .sgt, true },
                        .gte => .{ .slt, true },
                    };
                    var a = try self.lowerScalarRef(vc.lhs);
                    var b = try self.lowerScalarRef(vc.rhs);
                    if (needs_sign_bias) {
                        // Unsigned ordering reduces to signed ordering after biasing both operands
                        // by XORing each lane's sign bit (`a >_u b` <=> `(a ^ S) >_s (b ^ S)`).
                        const sign_bit_val: u64 = switch (vt.elem) {
                            .i8 => 0x80,
                            .i16 => 0x8000,
                            .i32 => 0x8000_0000,
                            .i64 => 0x8000_0000_0000_0000,
                            .f32, .f64 => return self.fail("cmp_vec_float"),
                        };
                        const sb_scalar = try self.func.addIconst(self.gpa, self.cur_bb, vt.elem.scalarType(), sign_bit_val);
                        const sb_vec = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, vt.sty, .{
                            .vsplat = .{ .elem = vt.elem, .a = sb_scalar },
                        });
                        a = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, vt.sty, .{
                            .vbin = .{ .op = .bit_xor, .elem = vt.elem, .a = a, .b = sb_vec },
                        });
                        b = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, vt.sty, .{
                            .vbin = .{ .op = .bit_xor, .elem = vt.elem, .a = b, .b = sb_vec },
                        });
                    }
                    const mask = try self.func.appendInst(self.gpa, self.cur_bb, .vcmp, vt.sty, .{
                        .vcmp = .{
                            .elem = vt.elem,
                            .is_float = false,
                            .cond = @backingInt(icond),
                            .a = a,
                            .b = b,
                        },
                    });
                    self.vals[bi] = .{ .vec_mask = .{
                        .mask = mask,
                        .sty = vt.sty,
                        .elem = vt.elem,
                        .len = @intCast(lhs_ty.vectorLen(zcu)),
                        .inverted = inverted,
                    } };
                },
                .ptr_cast => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    if (self.is_spirv_kernel and self.isPushConstPtr(src_ty) and self.isPushConstPtr(dst_ty)) {
                        self.vals[bi] = switch (try self.lowerRef(ty_op.operand)) {
                            .push_const_ptr => |off| .{ .push_const_ptr = off },
                            else => return self.fail("push_const_cast_origin"),
                        };
                    } else if (self.is_spirv_kernel and self.isSharedPtr(src_ty) and self.isSharedPtr(dst_ty)) {
                        const src_bytes = self.sharedScalarByteSize(src_ty) orelse return self.fail("shared_cast_ty");
                        const dst_bytes = self.sharedScalarByteSize(dst_ty) orelse return self.fail("shared_cast_ty");
                        if (src_bytes != dst_bytes) return self.fail("shared_cast_ty");
                        self.vals[bi] = switch (try self.lowerRef(ty_op.operand)) {
                            .shared_ptr => |sp| .{ .shared_ptr = sp },
                            else => return self.fail("shared_cast_origin"),
                        };
                    } else if (self.isSliceRep(src_ty) and self.isSliceRep(dst_ty)) {
                        self.vals[bi] = try self.lowerRef(ty_op.operand);
                    } else if (self.isVectorElemPtr(src_ty) or self.isVectorElemPtr(dst_ty)) {
                        const src_is_vep = self.isVectorElemPtr(src_ty);
                        const dst_is_vep = self.isVectorElemPtr(dst_ty);
                        if (src_is_vep and dst_is_vep) {
                            const src_info = src_ty.ptrInfo(zcu);
                            const dst_info = dst_ty.ptrInfo(zcu);
                            if (src_info.flags.vector_index != dst_info.flags.vector_index or
                                src_ty.childType(zcu).abiSize(zcu) != dst_ty.childType(zcu).abiSize(zcu))
                            {
                                return self.fail("ptr_cast_ty");
                            }
                            const a = try self.lowerScalarRef(ty_op.operand);
                            self.vals[bi] = .{ .scalar = a };
                        } else if (src_is_vep and self.isScalarPtrLike(dst_ty)) {
                            // Materialize the lane byte offset when dropping `vector_index` metadata
                            // so subsequent loads/stores through the plain pointer access the right lane.
                            // Bit-packed odd-width vector lanes cannot be addressed by a plain byte pointer.
                            const src_elem = src_ty.childType(zcu);
                            if (src_elem.abiSize(zcu) * 8 != src_elem.bitSize(zcu)) return self.fail("ptr_cast_ty");
                            const src_info = src_ty.ptrInfo(zcu);
                            const off = @as(u64, @backingInt(src_info.flags.vector_index)) * src_elem.abiSize(zcu);
                            const a = try self.lowerScalarRef(ty_op.operand);
                            const res = try self.emitPtrAddConst(a, off);
                            self.vals[bi] = .{ .scalar = res };
                        } else if (dst_is_vep and self.isSupportedScalarPtr(src_ty) and
                            src_ty.childType(zcu).zigTypeTag(zcu) == .vector)
                        {
                            // Exact `Sema.elemPtrVector` cast (`*@Vector(N, T)` -> lane-indexed `*T`):
                            // keep the vector base pointer intact; lane offset stays in type metadata.
                            const vec_ty = src_ty.childType(zcu);
                            const dst_info = dst_ty.ptrInfo(zcu);
                            if (dst_info.packed_offset.host_size != vec_ty.vectorLen(zcu) or
                                dst_ty.childType(zcu).abiSize(zcu) != vec_ty.childType(zcu).abiSize(zcu))
                            {
                                return self.fail("ptr_cast_ty");
                            }
                            const a = try self.lowerScalarRef(ty_op.operand);
                            self.vals[bi] = .{ .scalar = a };
                        } else {
                            return self.fail("ptr_cast_ty");
                        }
                    } else if ((self.isScalarPtrLike(src_ty) or self.isSupportedPackedPtr(src_ty)) and
                        (self.isScalarPtrLike(dst_ty) or self.isSupportedPackedPtr(dst_ty)))
                    {
                        const a = try self.lowerScalarRef(ty_op.operand);
                        self.vals[bi] = .{ .scalar = a };
                    } else {
                        return self.fail("ptr_cast_ty");
                    }
                },
                .int_from_ptr => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isScalarPtrLike(src_ty)) return self.fail("int_from_ptr_ty");
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail("int_from_ptr_dst");
                    if (dst_sty != self.ptrIntTy()) return self.fail("int_from_ptr_dst");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, dst_sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .ptr_from_int => {
                    const ty_op = datas[bi].ty_op;
                    if (!self.isScalarPtrLike(ty_op.ty)) return self.fail("ptr_from_int_ty");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .float_from_int => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    if (self.isAarch64()) {
                        if (try self.emitA64FloatFromInt(src_ty, ty_op.ty, ty_op.operand)) |val| {
                            self.vals[bi] = val;
                            continue;
                        }
                    }
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail("f2i_dst");
                    if (!dst_sty.isFloat()) return self.fail("f2i_nonfloat");
                    const raw = try self.lowerScalarRef(ty_op.operand);
                    const raw_ty = self.func.instConst(raw).ty;
                    const a = try self.canonOddIfNeeded(raw, src_ty, raw_ty);
                    const op: ir.Opcode = if (self.isSignedIntType(src_ty)) .int_to_float_s else .int_to_float_u;
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .int_from_float, .int_from_float_optimized, .int_from_float_safe, .int_from_float_optimized_safe => {
                    const ty_op = datas[bi].ty_op;
                    const is_safe_conv = tag == .int_from_float_safe or tag == .int_from_float_optimized_safe;
                    if (!is_safe_conv and self.isAarch64()) {
                        const src_ty = self.air.typeOf(ty_op.operand, ip);
                        if (try self.emitA64IntFromFloat(src_ty, ty_op.ty, ty_op.operand)) |val| {
                            self.vals[bi] = val;
                            continue;
                        }
                    }
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail(if (is_safe_conv) "int_from_float_safe" else "i2f_dst");
                    if (!dst_sty.isInt()) return self.fail(if (is_safe_conv) "int_from_float_safe" else "i2f_nonint");
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    if (is_safe_conv) {
                        const src_f16 = self.isA64F16(src_ty);
                        const f_val = if (src_f16)
                            try self.emitF16ToF32(try self.lowerScalarRef(ty_op.operand))
                        else
                            try self.lowerScalarRef(ty_op.operand);
                        const f_sty = self.func.instConst(f_val).ty;
                        if (f_sty != .f32 and f_sty != .f64) return self.fail("int_from_float_safe");
                        const dst_info = ty_op.ty.intInfo(zcu);
                        const w = dst_info.bits;
                        if (w == 0 or w > 64) return self.fail("int_from_float_safe");
                        const signed = dst_info.signedness == .signed;
                        // Exact IEEE-754 range checks for `trunc(x)` in `[minInt(T), maxInt(T)]`
                        // (ordered comparisons also reject NaN and infinities):
                        // - unsigned uW: `x > -1.0 && x < 2^W`
                        // - signed iW: `x < 2^(W-1)` and lower bound `x > -(2^(W-1)+1)` when exact
                        //   in `f_sty` (`W <= mantissa_bits`), else `x >= -2^(W-1)`.
                        const mant_bits: u16 = if (f_sty == .f32) 24 else 53;
                        const lo_f64: f64 = if (!signed)
                            -1.0
                        else if (w <= mant_bits)
                            -(std.math.ldexp(@as(f64, 1.0), @as(i32, @intCast(w - 1))) + 1.0)
                        else
                            -std.math.ldexp(@as(f64, 1.0), @as(i32, @intCast(w - 1)));
                        const hi_exp: i32 = if (!signed) @intCast(w) else @intCast(w - 1);
                        const hi_f64: f64 = std.math.ldexp(@as(f64, 1.0), hi_exp);
                        const lo_bits: u64 = if (f_sty == .f32) @as(u32, @bitCast(@as(f32, @floatCast(lo_f64)))) else @bitCast(lo_f64);
                        const hi_bits: u64 = if (f_sty == .f32) @as(u32, @bitCast(@as(f32, @floatCast(hi_f64)))) else @bitCast(hi_f64);
                        const lo_c = try self.func.addFconst(self.gpa, self.cur_bb, f_sty, lo_bits);
                        const hi_c = try self.func.addFconst(self.gpa, self.cur_bb, f_sty, hi_bits);
                        const lo_cond: ir.FCmpCond = if (signed and w > mant_bits) .oge else .ogt;
                        const lo_ok = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{
                            .fcmp = .{ .cond = lo_cond, .a = f_val, .b = lo_c },
                        });
                        const hi_ok = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{
                            .fcmp = .{ .cond = .olt, .a = f_val, .b = hi_c },
                        });
                        const ok = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
                            .bin = .{ .a = lo_ok, .b = hi_ok },
                        });
                        const ok_bb = try self.func.addBlock(self.gpa);
                        const trap_bb = try self.func.addBlock(self.gpa);
                        _ = try self.func.addBrIf(self.gpa, self.cur_bb, ok, ok_bb, &.{}, trap_bb, &.{});
                        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
                        self.cur_bb = ok_bb;
                        const op: ir.Opcode = if (signed) .float_to_int_s else .float_to_int_u;
                        const raw_id = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = f_val } });
                        const id = try self.canonOddIfNeeded(raw_id, ty_op.ty, dst_sty);
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const op: ir.Opcode = if (self.isSignedIntType(ty_op.ty)) .float_to_int_s else .float_to_int_u;
                    const raw_id = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = a } });
                    const id = try self.canonOddIfNeeded(raw_id, ty_op.ty, dst_sty);
                    self.vals[bi] = .{ .scalar = id };
                },
                .fpext, .fptrunc => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const src_is_f80 = self.isA64F80(src_ty);
                    const src_is_f128 = self.isA64F128(src_ty);
                    const dst_is_f80 = self.isA64F80(ty_op.ty);
                    const dst_is_f128 = self.isA64F128(ty_op.ty);
                    if (src_is_f80 or src_is_f128 or dst_is_f80 or dst_is_f128) {
                        self.vals[bi] = try self.emitA64SoftFloatCastLibcall(src_ty, ty_op.ty, ty_op.operand);
                        continue;
                    }
                    const src_is_f16 = self.isA64F16(src_ty);
                    const dst_is_f16 = self.isA64F16(ty_op.ty);
                    if (src_is_f16 and dst_is_f16) {
                        self.vals[bi] = .{ .scalar = try self.lowerScalarRef(ty_op.operand) };
                        continue;
                    }
                    if (src_is_f16) {
                        const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail("fpcast_dst");
                        if (dst_sty != .f32 and dst_sty != .f64) return self.fail("fpcast_nonfloat");
                        const h = try self.lowerScalarRef(ty_op.operand);
                        const f = try self.emitF16ToF32(h);
                        self.vals[bi] = .{ .scalar = if (dst_sty == .f32)
                            f
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .float_cast, .f64, .{ .un = .{ .a = f } }) };
                        continue;
                    }
                    if (dst_is_f16) {
                        const src_sty = self.mapScalarType(src_ty) orelse return self.fail("fpcast_src");
                        if (src_sty != .f32 and src_sty != .f64) return self.fail("fpcast_nonfloat");
                        const f = try self.lowerScalarRef(ty_op.operand);
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(f, src_sty) };
                        continue;
                    }
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail("fpcast_dst");
                    if (!dst_sty.isFloat()) return self.fail("fpcast_nonfloat");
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
                    if (self.is_spirv_kernel and self.isPushConstPtr(base_ptr_ty) and self.isPushConstPtr(res_ptr_ty)) {
                        const agg_ty = base_ptr_ty.childType(zcu);
                        const off: u64 = switch (agg_ty.zigTypeTag(zcu)) {
                            .@"struct" => if (agg_ty.containerLayout(zcu) != .@"packed") blk: {
                                if (agg_ty.structFieldIsComptime(field_idx, zcu)) return self.fail("sfp_comptime_field");
                                break :blk agg_ty.structFieldOffset(field_idx, zcu);
                            } else return self.fail("push_const_packed_field"),
                            .@"union" => if (agg_ty.containerLayout(zcu) != .@"packed")
                                agg_ty.unionGetLayout(zcu).payloadOffset()
                            else
                                return self.fail("push_const_packed_union"),
                            else => return self.fail("sfp_agg_ty"),
                        };
                        const base_off = switch (try self.lowerRef(base_ref)) {
                            .push_const_ptr => |bo| bo,
                            else => return self.fail("push_const_sfp_origin"),
                        };
                        const total = std.math.add(u64, base_off, off) catch return self.fail("push_const_off_ovf");
                        if (total > std.math.maxInt(u32)) return self.fail("push_const_off_u32");
                        self.vals[bi] = .{ .push_const_ptr = @intCast(total) };
                        continue;
                    }
                    const base_ok = self.isSupportedScalarPtr(base_ptr_ty) or self.isSupportedPackedPtr(base_ptr_ty);
                    const res_ok = self.isSupportedScalarPtr(res_ptr_ty) or self.isSupportedPackedPtr(res_ptr_ty);
                    if (!base_ok or !res_ok) {
                        return self.fail("sfp_ptr_ty");
                    }
                    const agg_ty = base_ptr_ty.childType(zcu);
                    const off: u64 = switch (agg_ty.zigTypeTag(zcu)) {
                        .@"struct" => if (agg_ty.containerLayout(zcu) != .@"packed") blk: {
                            // Comptime fields have no runtime storage and report `structFieldOffset == 0`.
                            if (agg_ty.structFieldIsComptime(field_idx, zcu)) return self.fail("sfp_comptime_field");
                            break :blk agg_ty.structFieldOffset(field_idx, zcu);
                        } else codegen.fieldOffset(base_ptr_ty, res_ptr_ty, field_idx, zcu),
                        .@"union" => if (agg_ty.containerLayout(zcu) != .@"packed")
                            agg_ty.unionGetLayout(zcu).payloadOffset()
                        else
                            codegen.fieldOffset(base_ptr_ty, res_ptr_ty, field_idx, zcu),
                        else => return self.fail("sfp_agg_ty"),
                    };
                    const base_id = try self.lowerScalarRef(base_ref);
                    const res_id = try self.emitPtrAddConst(base_id, off);
                    self.vals[bi] = .{ .scalar = res_id };
                },
                .field_parent_ptr => {
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.FieldParentPtr, ty_pl.payload).data;
                    const field_ptr_ty = self.air.typeOf(extra.field_ptr, ip);
                    if (!self.isSupportedScalarPtr(field_ptr_ty) or !self.isSupportedScalarPtr(ty_pl.ty)) {
                        return self.fail("fpp_ptr_ty");
                    }
                    const parent_ty = ty_pl.ty.childType(zcu);
                    const off: u64 = switch (parent_ty.zigTypeTag(zcu)) {
                        .@"struct" => if (parent_ty.containerLayout(zcu) != .@"packed") blk: {
                            if (parent_ty.structFieldIsComptime(extra.field_index, zcu)) return self.fail("fpp_comptime_field");
                            break :blk parent_ty.structFieldOffset(extra.field_index, zcu);
                        } else return self.fail("fpp_packed"),
                        .@"union" => if (parent_ty.containerLayout(zcu) != .@"packed")
                            parent_ty.unionGetLayout(zcu).payloadOffset()
                        else
                            return self.fail("fpp_packed_u"),
                        else => return self.fail("fpp_parent"),
                    };
                    const base_id = try self.lowerScalarRef(extra.field_ptr);
                    self.vals[bi] = .{ .scalar = try self.emitPtrSubConst(base_id, off) };
                },
                .agg_field_val => {
                    const ty_pl = datas[bi].ty_pl;
                    const sf = self.air.extraData(Air.StructField, ty_pl.payload).data;
                    const field_ty = ty_pl.ty;
                    if (!field_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const agg_ty = self.air.typeOf(sf.struct_operand, ip);
                    if (agg_ty.zigTypeTag(zcu) == .@"struct" and agg_ty.structFieldIsComptime(sf.field_index, zcu)) {
                        // Comptime fields carry zero runtime storage and report `structFieldOffset == 0`
                        // even when their type has runtime bits; materialize their compile-time value
                        // directly instead of reading offset 0 of the aggregate slot.
                        const cval = (try agg_ty.structFieldValueComptime(self.pt, sf.field_index)) orelse
                            return self.fail("afv_comptime_noval");
                        self.vals[bi] = try self.lowerInternedConst(cval.toIntern());
                        continue;
                    }
                    const agg_val = try self.lowerRef(sf.struct_operand);
                    self.vals[bi] = try self.lowerAggFieldVal(agg_ty, agg_val, sf.field_index, field_ty);
                },
                .aggregate_init => {
                    const ty_pl = datas[bi].ty_pl;
                    self.vals[bi] = try self.lowerAggregateInit(ty_pl.ty, ty_pl.payload);
                },
                .union_init => {
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.UnionInit, ty_pl.payload).data;
                    self.vals[bi] = try self.lowerUnionInit(ty_pl.ty, extra.field_index, extra.init);
                },
                .set_union_tag => {
                    const bin = datas[bi].bin_op;
                    const ptr_ty = self.air.typeOf(bin.lhs, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("set_utag_ptr");
                    const u_ty = ptr_ty.childType(zcu);
                    const layout = u_ty.unionGetLayout(zcu);
                    if (layout.tag_size > 0) {
                        // Use `unionTagTypeRuntime` (not `unionTagType`) so untagged unions carrying
                        // a runtime safety tag in Debug/ReleaseSafe still store their tag.
                        const tag_ty = u_ty.unionTagTypeRuntime(zcu) orelse return self.fail("set_utag_notag");
                        const tag_val = try self.lowerRef(bin.rhs);
                        const ptr_id = try self.lowerScalarRef(bin.lhs);
                        const flags = try self.memFlagsForPtr(ptr_ty);
                        const tag_off = layout.tagOffset();
                        if (tag_off > std.math.maxInt(i32)) return self.fail("set_utag_off");
                        try self.emitStoreVal(ptr_id, @intCast(tag_off), tag_ty, tag_val, subFlags(flags, tag_off), false);
                    }
                    self.vals[bi] = .void;
                },
                .get_union_tag => {
                    const ty_op = datas[bi].ty_op;
                    const tag_ty = ty_op.ty;
                    if (!tag_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const u_ty = self.air.typeOf(ty_op.operand, ip);
                    const layout = u_ty.unionGetLayout(zcu);
                    const u_val = try self.lowerRef(ty_op.operand);
                    if (u_val != .mem) return self.fail("get_utag_mem");
                    const tag_off = layout.tagOffset();
                    if (tag_off > std.math.maxInt(i32)) return self.fail("get_utag_off");
                    const al = u_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    self.vals[bi] = try self.emitLoadVal(u_val.mem.ptr, @intCast(tag_off), tag_ty, subFlags(memFlagsForAlign(al, false), tag_off));
                },
                .array_elem_val => {
                    const bin = datas[bi].bin_op;
                    const arr_ty = self.air.typeOf(bin.lhs, ip);
                    const is_wide_vec = self.wideIntVecInfo(arr_ty) != null;
                    const is_vec = self.mapVectorType(arr_ty) != null;
                    if (arr_ty.zigTypeTag(zcu) != .array and !is_wide_vec and !is_vec) return self.fail("arr_elem_nonarr");
                    const elem_ty = arr_ty.childType(zcu);
                    if (!elem_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const arr_val = try self.lowerRef(bin.lhs);
                    const arr_ptr = if (is_wide_vec or is_vec)
                        try self.ensureMemPtr(arr_val, arr_ty)
                    else if (arr_val == .mem)
                        arr_val.mem.ptr
                    else
                        return self.fail("arr_elem_mem");
                    const elem_size = elem_ty.abiSize(zcu);
                    const idx_id = try self.lowerScalarRef(bin.rhs);
                    const scaled = try self.emitScaledIndex(idx_id, elem_size);
                    const elem_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = arr_ptr, .b = scaled },
                    });
                    const al = elem_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    self.vals[bi] = try self.emitLoadVal(elem_ptr, 0, elem_ty, memFlagsForAlign(al, false));
                },
                .ptr_add, .ptr_sub => {
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.Bin, ty_pl.payload).data;
                    const base_ty = self.air.typeOf(extra.lhs, ip);
                    if (self.is_spirv_kernel and self.isPushConstPtr(ty_pl.ty) and self.isPushConstPtr(base_ty)) {
                        const base_off = switch (try self.lowerRef(extra.lhs)) {
                            .push_const_ptr => |bo| bo,
                            else => return self.fail("push_const_ptr_add_origin"),
                        };
                        const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                        if (elem_size == 0) {
                            self.vals[bi] = .{ .push_const_ptr = base_off };
                            continue;
                        }
                        const rhs_ip = extra.rhs.toInterned() orelse return self.fail("push_const_ptr_add_rt");
                        const rhs_val = Value.fromInterned(rhs_ip);
                        if (rhs_val.isUndef(zcu)) return self.fail("push_const_ptr_add_undef");
                        const n_elems = rhs_val.getUnsignedInt(zcu) orelse return self.fail("push_const_ptr_add_rhs");
                        const delta = std.math.mul(u64, n_elems, elem_size) catch return self.fail("push_const_off_ovf");
                        const total: u64 = if (tag == .ptr_add)
                            std.math.add(u64, base_off, delta) catch return self.fail("push_const_off_ovf")
                        else
                            std.math.sub(u64, base_off, delta) catch return self.fail("push_const_off_ovf");
                        if (total > std.math.maxInt(u32)) return self.fail("push_const_off_u32");
                        self.vals[bi] = .{ .push_const_ptr = @intCast(total) };
                        continue;
                    }
                    if (self.is_spirv_kernel and self.isSharedPtr(ty_pl.ty) and self.isSharedPtr(base_ty)) {
                        const sp = switch (try self.lowerRef(extra.lhs)) {
                            .shared_ptr => |s| s,
                            else => return self.fail("shared_ptr_add_origin"),
                        };
                        const slot_bytes = self.func.gpu_shared_slots.items[sp.slot.index()].elem_ty.byteSize(self.target);
                        const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                        if (elem_size == 0) {
                            self.vals[bi] = .{ .shared_ptr = sp };
                            continue;
                        }
                        if (slot_bytes == 0 or (elem_size % slot_bytes) != 0) {
                            return self.fail("shared_elem_stride");
                        }
                        if (extra.rhs.toInterned()) |rhs_ip| {
                            const rhs_val = Value.fromInterned(rhs_ip);
                            if (!rhs_val.isUndef(zcu)) {
                                const n_elems = rhs_val.getUnsignedInt(zcu) orelse return self.fail("ptr_add_rhs");
                                const byte_off = std.math.mul(u64, n_elems, elem_size) catch return self.fail("ptr_add_ovf");
                                if ((byte_off % slot_bytes) != 0) return self.fail("shared_off_align");
                                const res = if (tag == .ptr_add)
                                    try self.emitPtrAddConst(sp.ptr, byte_off)
                                else
                                    try self.emitPtrSubConst(sp.ptr, byte_off);
                                self.vals[bi] = .{ .shared_ptr = .{ .slot = sp.slot, .ptr = res } };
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
                            .bin = .{ .a = sp.ptr, .b = offset_id },
                        });
                        self.vals[bi] = .{ .shared_ptr = .{ .slot = sp.slot, .ptr = res } };
                        continue;
                    }
                    if (!self.isSupportedScalarPtr(ty_pl.ty)) return self.fail("ptr_add_ty");
                    if (!self.isSupportedScalarPtr(base_ty)) return self.fail("ptr_add_lhs");
                    const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                    const base_id = try self.lowerScalarRef(extra.lhs);
                    if (elem_size == 0) {
                        self.vals[bi] = .{ .scalar = base_id };
                        continue;
                    }
                    if (extra.rhs.toInterned()) |rhs_ip| {
                        const rhs_val = Value.fromInterned(rhs_ip);
                        if (!rhs_val.isUndef(zcu)) {
                            const n_elems = rhs_val.getUnsignedInt(zcu) orelse return self.fail("ptr_add_rhs");
                            const byte_off = std.math.mul(u64, n_elems, elem_size) catch return self.fail("ptr_add_ovf");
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
                    const extra = self.air.extraData(Air.Bin, ty_pl.payload).data;
                    const base_ty = self.air.typeOf(extra.lhs, ip);
                    if (tag == .ptr_elem_ptr and self.is_spirv_kernel and self.isSharedPtr(ty_pl.ty) and self.isSharedPtr(base_ty)) {
                        const sp = switch (try self.lowerRef(extra.lhs)) {
                            .shared_ptr => |s| s,
                            else => return self.fail("shared_elem_ptr_origin"),
                        };
                        const slot_bytes = self.func.gpu_shared_slots.items[sp.slot.index()].elem_ty.byteSize(self.target);
                        const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                        if (elem_size == 0) {
                            self.vals[bi] = .{ .shared_ptr = sp };
                            continue;
                        }
                        if (slot_bytes == 0 or (elem_size % slot_bytes) != 0) {
                            return self.fail("shared_elem_stride");
                        }
                        const idx_id = try self.lowerScalarRef(extra.rhs);
                        const scaled = try self.emitScaledIndex(idx_id, elem_size);
                        const res = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                            .bin = .{ .a = sp.ptr, .b = scaled },
                        });
                        self.vals[bi] = .{ .shared_ptr = .{ .slot = sp.slot, .ptr = res } };
                        continue;
                    }
                    if (!self.isSupportedScalarPtr(ty_pl.ty)) return self.fail("elem_ptr_ty");
                    if (tag == .ptr_elem_ptr and !self.isSupportedScalarPtr(base_ty)) return self.fail("ptr_elem_base");
                    if (tag == .slice_elem_ptr and !self.isSliceType(base_ty)) return self.fail("slice_elem_base");
                    const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                    const base_id: InstId = if (tag == .ptr_elem_ptr)
                        try self.lowerScalarRef(extra.lhs)
                    else switch (try self.lowerRef(extra.lhs)) {
                        .slice => |sl| sl.ptr,
                        else => return self.fail("slice_elem_val"),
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
                    if (tag == .ptr_elem_val and self.is_spirv_kernel and self.isSharedPtr(base_ty)) {
                        const elem_ty = base_ty.childType(zcu);
                        if (!elem_ty.hasRuntimeBits(zcu)) {
                            self.vals[bi] = .void;
                            continue;
                        }
                        const sty = self.mapScalarType(elem_ty) orelse return self.fail("shared_load_ty");
                        if (sty == .void or sty.isVector() or sty == .i128) return self.fail("shared_load_ty");
                        const sp = switch (try self.lowerRef(bin.lhs)) {
                            .shared_ptr => |s| s,
                            else => return self.fail("shared_eval_origin"),
                        };
                        const slot = self.func.gpu_shared_slots.items[sp.slot.index()];
                        if (sty == .i1 and slot.elem_ty != .i8) return self.fail("shared_load_ty");
                        if (sty != .i1 and sty.byteSize(self.target) != slot.elem_ty.byteSize(self.target)) {
                            return self.fail("shared_load_ty");
                        }
                        const base_flags = try self.memFlagsForSharedPtr(base_ty);
                        const elem_size = elem_ty.abiSize(zcu);
                        const stride_align: u64 = if (elem_size > 0) @as(u64, 1) << @intCast(@ctz(elem_size)) else 1;
                        var flags = MemFlags.fromAlign(@intCast(@min(base_flags.alignment(), stride_align)));
                        flags.is_volatile = base_flags.is_volatile;
                        flags.addr_space = .shared;
                        const idx_id = try self.lowerScalarRef(bin.rhs);
                        const scaled = try self.emitScaledIndex(idx_id, elem_size);
                        const elem_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                            .bin = .{ .a = sp.ptr, .b = scaled },
                        });
                        self.vals[bi] = try self.emitLoadVal(elem_ptr, 0, elem_ty, flags);
                        continue;
                    }
                    if (tag == .ptr_elem_val and !self.isSupportedScalarPtr(base_ty)) return self.fail("ptr_eval_base");
                    if (tag == .slice_elem_val and !self.isSliceType(base_ty)) return self.fail("slice_eval_base");
                    const elem_ty = base_ty.childType(zcu);
                    if (!elem_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const base_flags = try self.memFlagsForPtr(base_ty);
                    const elem_size = elem_ty.abiSize(zcu);
                    const stride_align: u64 = if (elem_size > 0) @as(u64, 1) << @intCast(@ctz(elem_size)) else 1;
                    var flags = MemFlags.fromAlign(@intCast(@min(base_flags.alignment(), stride_align)));
                    flags.is_volatile = base_flags.is_volatile;
                    flags.addr_space = base_flags.addr_space;
                    const base_id: InstId = if (tag == .ptr_elem_val)
                        try self.lowerScalarRef(bin.lhs)
                    else switch (try self.lowerRef(bin.lhs)) {
                        .slice => |sl| sl.ptr,
                        else => return self.fail("slice_eval_sl"),
                    };
                    const idx_id = try self.lowerScalarRef(bin.rhs);
                    const scaled = try self.emitScaledIndex(idx_id, elem_size);
                    const elem_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base_id, .b = scaled },
                    });
                    self.vals[bi] = try self.emitLoadVal(elem_ptr, 0, elem_ty, flags);
                },
                .slice => {
                    // Sema also emits `.slice` with an optional slice destination type (`?[]T`)
                    // when lowering `@ptrCast` to `?[]T` (e.g. `mem.Allocator.remap`).
                    if (!self.isSliceRep(datas[bi].ty_pl.ty)) return self.fail("slice_ty");
                    const extra = self.air.extraData(Air.Bin, datas[bi].ty_pl.payload).data;
                    const ptr_id = try self.lowerScalarRef(extra.lhs);
                    const len_id = try self.lowerScalarRef(extra.rhs);
                    self.vals[bi] = .{ .slice = .{ .ptr = ptr_id, .len = len_id } };
                },
                .slice_ptr => {
                    const sl = try self.lowerRef(datas[bi].ty_op.operand);
                    if (sl != .slice) return self.fail("slice_ptr_op");
                    self.vals[bi] = .{ .scalar = sl.slice.ptr };
                },
                .slice_len => {
                    const sl = try self.lowerRef(datas[bi].ty_op.operand);
                    if (sl != .slice) return self.fail("slice_len_op");
                    self.vals[bi] = .{ .scalar = sl.slice.len };
                },
                .ptr_slice_ptr_ptr => {
                    const ptr_ty = self.air.typeOf(datas[bi].ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("pspp_ty");
                    const ptr_id = try self.lowerScalarRef(datas[bi].ty_op.operand);
                    self.vals[bi] = .{ .scalar = ptr_id };
                },
                .ptr_slice_len_ptr => {
                    const ptr_ty = self.air.typeOf(datas[bi].ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("pslp_ty");
                    const ptr_id = try self.lowerScalarRef(datas[bi].ty_op.operand);
                    const res = try self.emitPtrAddConst(ptr_id, self.target.ptrBytes());
                    self.vals[bi] = .{ .scalar = res };
                },
                .array_to_slice => {
                    const ty_op = datas[bi].ty_op;
                    const arr_ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(arr_ptr_ty) or !self.isSliceType(ty_op.ty)) return self.fail("a2s_ty");
                    const arr_ty = arr_ptr_ty.childType(zcu);
                    if (arr_ty.zigTypeTag(zcu) != .array) return self.fail("a2s_nonarr");
                    const arr_len = arr_ty.arrayLen(zcu);
                    if (self.target.ptr_bits == 32 and arr_len > std.math.maxInt(u32)) return self.fail("a2s_len32");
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
                    else if (self.isSliceRep(blk_ty)) blk: {
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, .ptr);
                        const l = try self.func.addBlockParam(self.gpa, cont_bb, self.ptrIntTy());
                        break :blk .{ .slice, .{ .slice = .{ .ptr = p, .len = l } } };
                    } else if (self.is128Int(blk_ty) or self.isA64F80(blk_ty) or self.isA64F128(blk_ty)) blk: {
                        const lo = try self.func.addBlockParam(self.gpa, cont_bb, .i64);
                        const hi = try self.func.addBlockParam(self.gpa, cont_bb, .i64);
                        break :blk .{ .pair128, .{ .pair128 = .{ .lo = lo, .hi = hi } } };
                    } else if (self.isA64F16(blk_ty)) blk: {
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, .i16);
                        break :blk .{ .scalar, .{ .scalar = p } };
                    } else if (self.mapScalarType(blk_ty)) |sty| blk: {
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, sty);
                        break :blk .{ .scalar, .{ .scalar = p } };
                    } else if (blk_ty.isVector(zcu) and blk_ty.childType(zcu).zigTypeTag(zcu) == .bool and
                        (blk_ty.vectorLen(zcu) == 16 or (self.has_avx2 and blk_ty.vectorLen(zcu) == 32)))
                    blk: {
                        const vlen: u32 = @intCast(blk_ty.vectorLen(zcu));
                        const vsty: ScalarType = if (vlen == 32) .v256 else .v128;
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, vsty);
                        break :blk .{ .vec_mask, .{ .vec_mask = .{
                            .mask = p,
                            .sty = vsty,
                            .elem = .i8,
                            .len = vlen,
                            .inverted = false,
                        } } };
                    } else if (self.isBoolOrU1Vec(blk_ty)) |blen| blk: {
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, .i64);
                        break :blk .{ .vec_bits, .{ .vec_bits = .{ .bits = p, .len = blen } } };
                    } else if (self.isSupportedMemType(blk_ty) or self.wideIntVecInfo(blk_ty) != null or self.packedIntVecInfo(blk_ty) != null) blk: {
                        // Allocate dominating result slot; M5 SROA + mem2reg promotes it into pure SSA!
                        const slot_ptr = try self.allocSlotForType(blk_ty);
                        break :blk .{ .mem, .{ .mem = .{ .ptr = slot_ptr, .ty = blk_ty } } };
                    } else return self.fail("block_res_ty");

                    try self.blocks.put(self.gpa, inst, .{
                        .cont_bb = cont_bb,
                        .result_kind = res_kind,
                        .result_val = res_val,
                        .result_ty = blk_ty,
                    });
                    try self.lowerBody(child_body);
                    const bt = self.blocks.get(inst).?;
                    _ = self.blocks.remove(inst);

                    self.vals[bi] = bt.result_val;
                    self.cur_bb = cont_bb;
                    if (!bt.has_incoming) {
                        _ = try self.func.appendInst(self.gpa, cont_bb, .unreach, .void, .{ .none = {} });
                        self.terminated = true;
                    } else {
                        self.terminated = false;
                    }
                },
                .br => {
                    const br = datas[bi].br;
                    const bt = self.blocks.getPtr(br.block_inst) orelse return self.fail("br_target");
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
                            if (v != .slice) return self.fail("br_slice");
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{ v.slice.ptr, v.slice.len });
                        },
                        .pair128 => {
                            const v = try self.lowerPair128Ref(br.operand);
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{ v.lo, v.hi });
                        },
                        .mem => {
                            const res_ptr = bt.result_val.mem.ptr;
                            const al = bt.result_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                            const flags = memFlagsForAlign(al, false);
                            if (br.operand.toInterned()) |op_ip| {
                                try self.storeInternedConstInto(res_ptr, 0, op_ip, flags, false);
                            } else {
                                const v = try self.lowerRef(br.operand);
                                try self.emitStoreVal(res_ptr, 0, bt.result_ty, v, flags, false);
                            }
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{});
                        },
                        .vec_mask => {
                            const v = try self.lowerRef(br.operand);
                            if (v != .vec_mask) return self.fail("br_vec_mask");
                            const dst_vm = bt.result_val.vec_mask;
                            const src_vm = v.vec_mask;
                            if (src_vm.sty != dst_vm.sty or src_vm.len != dst_vm.len) return self.fail("br_vec_mask_ty");
                            var m = src_vm.mask;
                            if (src_vm.inverted) {
                                // Materialize logical NOT of an all-1s/all-0s lane mask via `vcmp(.eq, m, 0)`.
                                const vz = try self.func.appendInst(self.gpa, self.cur_bb, .vzero, src_vm.sty, .{ .none = {} });
                                m = try self.func.appendInst(self.gpa, self.cur_bb, .vcmp, src_vm.sty, .{
                                    .vcmp = .{
                                        .elem = .i8,
                                        .is_float = false,
                                        .cond = @backingInt(ir.ICmpCond.eq),
                                        .a = m,
                                        .b = vz,
                                    },
                                });
                            }
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{m});
                        },
                        .vec_bits => {
                            const v = try self.lowerRef(br.operand);
                            const bits = try self.vecBoolToBits(v, bt.result_val.vec_bits.len);
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{bits});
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
                    if (!self.terminated) return self.fail("loop_unterm");
                    self.terminated = true;
                },
                .repeat => {
                    const hdr_bb = self.loops.get(datas[bi].repeat.loop_inst) orelse return self.fail("repeat_target");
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
                    if (!self.terminated) return self.fail("cond_br_then_unterm");

                    self.cur_bb = else_bb;
                    self.terminated = false;
                    try self.lowerBody(cb.else_body);
                    if (!self.terminated) return self.fail("cond_br_else_unterm");

                    self.terminated = true;
                },
                .switch_br => {
                    try self.lowerSwitchBr(inst, false);
                },
                .loop_switch_br => {
                    try self.lowerSwitchBr(inst, true);
                },
                .switch_dispatch => {
                    const br = datas[bi].br;
                    const hdr_bb = self.loop_switches.get(br.block_inst) orelse return self.fail("sw_dispatch_target");
                    const new_disc = try self.lowerScalarRef(br.operand);
                    _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{new_disc});
                    self.terminated = true;
                },
                .call, .call_never_tail, .call_never_inline => {
                    try self.lowerCall(inst);
                },
                .ret, .ret_safe => {
                    const op = datas[bi].un_op;
                    try self.lowerRet(op, tag == .ret_safe);
                    self.terminated = true;
                },
                .ret_load => {
                    const ptr_ref = datas[bi].un_op;
                    try self.lowerRetLoad(ptr_ref);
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
                .ret_addr => {
                    const arch = self.zcu.getTarget().cpu.arch;
                    if (arch == .aarch64) {
                        const ra = try self.func.appendInst(self.gpa, self.cur_bb, .ret_addr, .ptr, .{ .none = {} });
                        self.vals[bi] = .{ .scalar = ra };
                    } else if (arch == .x86_64) {
                        // `arg_addr(0)` forces a frame pointer (`has_arg_addr` -> `push rbp; mov rbp, rsp`)
                        // and yields `rbp + 16`; loading at offset `-8` reads the saved return address at `8(%rbp)`.
                        const p = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = 0 });
                        const ra = try self.func.appendInst(self.gpa, self.cur_bb, .load, self.ptrIntTy(), .{
                            .load = .{ .ptr = p, .off = -8, .flags = .{ .align_log2 = 3 } },
                        });
                        self.vals[bi] = .{ .scalar = ra };
                    } else {
                        return self.fail("ret_addr");
                    }
                },
                .assembly => {
                    try self.lowerAssembly(inst, datas[bi].ty_pl.ty);
                },
                .runtime_nav_ptr => {
                    const ty_nav = datas[bi].ty_nav;
                    if (!self.isSupportedScalarPtr(ty_nav.ty)) return self.fail("runtime_nav_ptr_ty");
                    const nav_obj = ip.getNav(ty_nav.nav);
                    const resolved = nav_obj.resolved orelse return self.fail("runtime_nav_ptr_unresolved");
                    if (resolved.@"threadlocal") {
                        if (!self.isAarch64() or !self.zcu.getTarget().os.tag.isDarwin()) {
                            return self.fail("runtime_nav_ptr_tls");
                        }
                        const is_extern = nav_obj.getExtern(ip) != null;
                        const nav_ty: Type = .fromInterned(resolved.type);
                        if (!nav_ty.isRuntimeFnOrHasRuntimeBits(zcu) and !is_extern) {
                            self.vals[bi] = try self.emitDanglingZstPtr(zcu.navAlignment(ty_nav.nav), 0);
                            continue;
                        }
                        // Local threadlocal vars live in __data/__bss in single-threaded Mach-O
                        // builds (ZigObject.zig:1134), whereas extern threadlocal symbols remain
                        // TLV descriptors unconditionally (ZigObject.zig:631).
                        const use_tlv = zcu.comp.config.any_non_single_threaded or is_extern;
                        const op: ir.Opcode = if (use_tlv) .tls_addr else .sym_addr;
                        const base_id = try self.func.appendInst(self.gpa, self.cur_bb, op, .ptr, .{
                            .sym = .{ .kind = .nav, .id = @backingInt(ty_nav.nav), .is_extern = is_extern },
                        });
                        self.vals[bi] = .{ .scalar = base_id };
                        continue;
                    }
                    const is_extern = nav_obj.getExtern(ip) != null;
                    const nav_ty: Type = .fromInterned(resolved.type);
                    if (!nav_ty.isRuntimeFnOrHasRuntimeBits(zcu) and !is_extern) {
                        self.vals[bi] = try self.emitDanglingZstPtr(zcu.navAlignment(ty_nav.nav), 0);
                        continue;
                    }
                    const base_id = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                        .sym = .{ .kind = .nav, .id = @backingInt(ty_nav.nav), .is_extern = is_extern },
                    });
                    self.vals[bi] = .{ .scalar = base_id };
                },
                else => return self.fail(@tagName(tag)),
            }
        }
    }

    /// Loads a packed host integer of 1..8 bytes from `ptr_id`.
    /// For non-power-of-two hosts (3, 5, 6, 7), performs strict little-endian sub-loads
    /// so bytes at or beyond `host_bytes` are never read.
    fn emitLoadHostInt(self: *LowerCtx, ptr_id: InstId, host_bytes: u64, flags: MemFlags) LowerError!InstId {
        if (host_bytes == 3) {
            if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("packed_load_be");
            if (flags.is_volatile) return self.fail("packed_load_volatile_3");
            const lo16 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            const lo32 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i32, .{ .un = .{ .a = lo16 } });
            const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
                .load = .{ .ptr = ptr_id, .off = 2, .flags = subFlags(flags, 2) },
            });
            const hi32 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i32, .{ .un = .{ .a = hi8 } });
            const sh16 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 16);
            const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = hi32, .b = sh16 } });
            return self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{ .bin = .{ .a = lo32, .b = hi_sh } });
        }
        if (host_bytes == 5 or host_bytes == 6 or host_bytes == 7) {
            if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("packed_load_be");
            if (flags.is_volatile) return self.fail("packed_load_volatile_odd");
            const lo32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            var acc = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = lo32 } });
            const sh32 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 32);
            if (host_bytes == 5) {
                const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
                    .load = .{ .ptr = ptr_id, .off = 4, .flags = subFlags(flags, 4) },
                });
                const hi64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = hi8 } });
                const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = hi64, .b = sh32 } });
                acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = hi_sh } });
            } else {
                const mid16 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                    .load = .{ .ptr = ptr_id, .off = 4, .flags = subFlags(flags, 4) },
                });
                const mid64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = mid16 } });
                const mid_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = mid64, .b = sh32 } });
                acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = mid_sh } });
                if (host_bytes == 7) {
                    const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
                        .load = .{ .ptr = ptr_id, .off = 6, .flags = subFlags(flags, 6) },
                    });
                    const hi64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = hi8 } });
                    const sh48 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 48);
                    const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = hi64, .b = sh48 } });
                    acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = hi_sh } });
                }
            }
            return acc;
        }
        const host_sty = exactIntTyForBytes(host_bytes) orelse return self.fail("packed_load_host");
        return self.func.appendInst(self.gpa, self.cur_bb, .load, host_sty, .{
            .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
        });
    }

    /// Stores a packed host integer of 1..8 bytes to `ptr_id`.
    /// For non-power-of-two hosts (3, 5, 6, 7), stores strictly bytes `[0..host_bytes)` on little-endian.
    fn emitStoreHostInt(self: *LowerCtx, ptr_id: InstId, host_bytes: u64, val: InstId, flags: MemFlags) LowerError!void {
        if (host_bytes == 3) {
            if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("packed_store_be");
            if (flags.is_volatile) return self.fail("packed_store_volatile_3");
            const lo16 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = val } });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = ptr_id, .val = lo16, .off = 0, .flags = flags },
            });
            const sh16 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 16);
            const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i32, .{ .bin = .{ .a = val, .b = sh16 } });
            const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i8, .{ .un = .{ .a = hi_sh } });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = ptr_id, .val = hi8, .off = 2, .flags = subFlags(flags, 2) },
            });
            return;
        }
        if (host_bytes == 5 or host_bytes == 6 or host_bytes == 7) {
            if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("packed_store_be");
            if (flags.is_volatile) return self.fail("packed_store_volatile_odd");
            const lo32 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i32, .{ .un = .{ .a = val } });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = ptr_id, .val = lo32, .off = 0, .flags = flags },
            });
            const sh32 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 32);
            const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = val, .b = sh32 } });
            if (host_bytes == 5) {
                const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i8, .{ .un = .{ .a = hi_sh } });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = hi8, .off = 4, .flags = subFlags(flags, 4) },
                });
            } else {
                const mid16 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = hi_sh } });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = mid16, .off = 4, .flags = subFlags(flags, 4) },
                });
                if (host_bytes == 7) {
                    const sh48 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 48);
                    const top_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = val, .b = sh48 } });
                    const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i8, .{ .un = .{ .a = top_sh } });
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = ptr_id, .val = hi8, .off = 6, .flags = subFlags(flags, 6) },
                    });
                }
            }
            return;
        }
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = ptr_id, .val = val, .off = 0, .flags = flags },
        });
    }

    const PackedWindow = struct {
        byte_off: u64,
        win_bytes: u64,
        local_bit_off: u16,
        host_sty: ScalarType,
        host_bits: u16,
    };

    /// Computes a non-overflowing scalar load/store window strictly inside `[0, host_bytes)`.
    ///
    /// For 10- and 16-byte packed hosts (e.g. `compiler_rt.f80.Repr` and `f128.Repr`),
    /// byte-aligned scalar fields (8/16/32/64-bit) map directly to their exact bytes so
    /// unrelated bytes are never touched and RMW loads are skipped. Non-byte-aligned fields
    /// are contained in the smallest 1/2/3/4/8-byte LE window inside `[0, host_bytes)`.
    fn packedWindow(
        self: *const LowerCtx,
        host_bytes: u64,
        bit_off: u16,
        fbits: u64,
        is_volatile: bool,
    ) ?PackedWindow {
        if (fbits == 0) return null;
        if (host_bytes <= 8) {
            const host_sty: ScalarType = switch (host_bytes) {
                3 => .i32,
                5, 6, 7 => .i64,
                else => exactIntTyForBytes(host_bytes) orelse return null,
            };
            const host_bits: u16 = switch (host_bytes) {
                3, 5, 6, 7 => @intCast(host_bytes * 8),
                else => host_sty.bitSize(self.target),
            };
            if (host_bytes == 5 or host_bytes == 6 or host_bytes == 7) {
                if (self.zcu.getTarget().cpu.arch.endian() != .little or is_volatile) return null;
            }
            if (fbits > host_bits or bit_off > host_bits - fbits) return null;
            return .{
                .byte_off = 0,
                .win_bytes = host_bytes,
                .local_bit_off = bit_off,
                .host_sty = host_sty,
                .host_bits = host_bits,
            };
        }
        if (host_bytes < 9 or host_bytes > 16) return null;
        if (self.zcu.getTarget().cpu.arch.endian() != .little or is_volatile) return null;
        const total_bits: u64 = host_bytes * 8;
        if (fbits > total_bits or bit_off > total_bits - fbits) return null;
        // Fast path: byte-aligned scalar-width fields touch only their own exact bytes.
        if (bit_off % 8 == 0 and (fbits == 8 or fbits == 16 or fbits == 32 or fbits == 64)) {
            const win_bytes = fbits / 8;
            const host_sty = exactIntTyForBytes(win_bytes) orelse return null;
            return .{
                .byte_off = bit_off / 8,
                .win_bytes = win_bytes,
                .local_bit_off = 0,
                .host_sty = host_sty,
                .host_bits = @intCast(fbits),
            };
        }
        const start_byte: u64 = bit_off / 8;
        const end_byte: u64 = (bit_off + fbits + 7) / 8;
        const span_bytes: u64 = end_byte - start_byte;
        const win_bytes: u64 = switch (span_bytes) {
            1, 2, 3, 4 => span_bytes,
            5...8 => 8,
            else => return null,
        };
        const win_byte_off: u64 = if (start_byte + win_bytes <= host_bytes)
            start_byte
        else if (host_bytes >= win_bytes)
            host_bytes - win_bytes
        else
            return null;
        const local_bit_off: u64 = bit_off - (win_byte_off * 8);
        const host_sty: ScalarType = if (win_bytes == 3) .i32 else exactIntTyForBytes(win_bytes) orelse return null;
        const host_bits: u16 = if (win_bytes == 3) 24 else host_sty.bitSize(self.target);
        if (fbits > host_bits or local_bit_off > host_bits - fbits) return null;
        return .{
            .byte_off = win_byte_off,
            .win_bytes = win_bytes,
            .local_bit_off = @intCast(local_bit_off),
            .host_sty = host_sty,
            .host_bits = host_bits,
        };
    }

    fn lowerPackedLoad(self: *LowerCtx, ptr_ref: Air.Inst.Ref, ptr_ty: Type, val_ty: Type) LowerError!LoweredVal {
        const zcu = self.zcu;
        const info = ptr_ty.ptrInfo(zcu);
        const host_bytes = info.packed_offset.host_size;
        const bit_off = info.packed_offset.bit_offset;
        const is_volatile = ptr_ty.isVolatilePtr(zcu);
        if (self.pairIntBits(val_ty)) |fbits| {
            if (host_bytes != 16 or self.zcu.getTarget().cpu.arch.endian() != .little or is_volatile) {
                return self.fail("packed_load_dst");
            }
            if (fbits > 128 or bit_off > 128 - fbits) return self.fail("packed_load_bits");
            const align_b = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
            const base_ptr_id = try self.lowerScalarRef(ptr_ref);
            const lo_flags = subFlags(memFlagsForAlign(align_b, is_volatile), 0);
            const hi_flags = subFlags(memFlagsForAlign(align_b, is_volatile), 8);
            const raw_lo = try self.emitLoadHostInt(base_ptr_id, 8, lo_flags);
            const hi_ptr_id = try self.emitPtrAddConst(base_ptr_id, 8);
            const raw_hi = try self.emitLoadHostInt(hi_ptr_id, 8, hi_flags);
            var lo: InstId = undefined;
            var hi: InstId = undefined;
            if (bit_off == 0) {
                lo = raw_lo;
                hi = raw_hi;
            } else if (bit_off < 64) {
                const sh_r = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                const sh_l = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - bit_off);
                const lo_part = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = raw_lo, .b = sh_r } });
                const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = raw_hi, .b = sh_l } });
                lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = lo_part, .b = hi_part } });
                hi = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = raw_hi, .b = sh_r } });
            } else {
                const sh_r = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off - 64);
                lo = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = raw_hi, .b = sh_r } });
                hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            }
            if (fbits < 128) {
                if (self.isSignedIntType(val_ty)) {
                    const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 128 - fbits);
                    const up = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = hi, .b = sh_c } });
                    hi = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = up, .b = sh_c } });
                } else {
                    const hi_bits: u6 = @intCast(fbits - 64);
                    const mask = (@as(u64, 1) << hi_bits) - 1;
                    const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, mask);
                    hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = mask_c } });
                }
            }
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        const dst_sty = self.mapScalarType(val_ty) orelse return self.fail("packed_load_dst");
        if (!dst_sty.isInt()) return self.fail("packed_load_nonint");
        const fbits = val_ty.bitSize(zcu);
        const win = self.packedWindow(host_bytes, bit_off, fbits, is_volatile) orelse return self.fail("packed_load_bits");
        const host_sty = win.host_sty;
        const align_b = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
        const win_flags = subFlags(memFlagsForAlign(align_b, is_volatile), win.byte_off);
        const base_ptr_id = try self.lowerScalarRef(ptr_ref);
        const win_ptr_id = try self.emitPtrAddConst(base_ptr_id, win.byte_off);
        const host_val = try self.emitLoadHostInt(win_ptr_id, win.win_bytes, win_flags);
        const shifted = if (win.local_bit_off == 0) host_val else blk: {
            const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, host_sty, win.local_bit_off);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, host_sty, .{ .bin = .{ .a = host_val, .b = sh_c } });
        };
        const host_reg_bits = host_sty.bitSize(self.target);
        const dst_bits = dst_sty.bitSize(self.target);
        var res = if (dst_bits == host_reg_bits)
            shifted
        else if (dst_bits < host_reg_bits)
            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = shifted } })
        else
            try self.func.appendInst(self.gpa, self.cur_bb, .zext, dst_sty, .{ .un = .{ .a = shifted } });
        if (self.isSignedIntType(val_ty)) {
            if (fbits < dst_bits) {
                const lsh = try self.func.addIconst(self.gpa, self.cur_bb, dst_sty, dst_bits - fbits);
                const up = try self.func.appendInst(self.gpa, self.cur_bb, .shl, dst_sty, .{ .bin = .{ .a = res, .b = lsh } });
                res = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, dst_sty, .{ .bin = .{ .a = up, .b = lsh } });
            }
        } else {
            res = try self.maskOddIfNeeded(res, val_ty, dst_sty);
        }
        return .{ .scalar = res };
    }

    fn lowerPackedStore(self: *LowerCtx, ptr_ref: Air.Inst.Ref, ptr_ty: Type, val_ref: Air.Inst.Ref, val_ty: Type, is_safe: bool) LowerError!void {
        const zcu = self.zcu;
        const info = ptr_ty.ptrInfo(zcu);
        const host_bytes = info.packed_offset.host_size;
        const bit_off = info.packed_offset.bit_offset;
        const is_volatile = ptr_ty.isVolatilePtr(zcu);
        const fbits = val_ty.bitSize(zcu);
        const win = self.packedWindow(host_bytes, bit_off, fbits, is_volatile) orelse return self.fail("packed_store_bits");
        if (!is_safe and !is_volatile) {
            if (val_ref.toInterned()) |val_ip| {
                if (Value.fromInterned(val_ip).isUndef(zcu)) return;
            }
        }
        const host_sty = win.host_sty;
        const host_bits = win.host_bits;
        const raw_val = try self.lowerScalarRef(val_ref);
        var fv = try self.resolveSafeVal(is_safe, raw_val);
        if (self.func.instConst(fv).ty == .ptr) {
            fv = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, self.ptrIntTy(), .{ .un = .{ .a = fv } });
        }
        const fsty = self.func.instConst(fv).ty;
        if (!fsty.isInt()) return self.fail("packed_store_nonint");
        const host_reg_bits = host_sty.bitSize(self.target);
        const widened = if (fsty == host_sty)
            fv
        else if (fsty.bitSize(self.target) < host_reg_bits)
            try self.func.appendInst(self.gpa, self.cur_bb, .zext, host_sty, .{ .un = .{ .a = fv } })
        else
            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, host_sty, .{ .un = .{ .a = fv } });
        const fmask: u64 = if (fbits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(fbits)) - 1;
        const masked = if (fbits < host_bits) blk: {
            const mc = try self.func.addIconst(self.gpa, self.cur_bb, host_sty, fmask);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, host_sty, .{ .bin = .{ .a = widened, .b = mc } });
        } else widened;
        const placed = if (win.local_bit_off == 0) masked else blk: {
            const sh = try self.func.addIconst(self.gpa, self.cur_bb, host_sty, win.local_bit_off);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, host_sty, .{ .bin = .{ .a = masked, .b = sh } });
        };

        const align_b = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
        const win_flags = subFlags(memFlagsForAlign(align_b, is_volatile), win.byte_off);
        const base_ptr_id = try self.lowerScalarRef(ptr_ref);
        const win_ptr_id = try self.emitPtrAddConst(base_ptr_id, win.byte_off);
        const host_mask: u64 = if (host_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(host_bits)) - 1;
        const clear_mask: u64 = (~(fmask << @intCast(win.local_bit_off))) & host_mask;
        const new_host = if (clear_mask == 0) placed else blk: {
            const old = try self.emitLoadHostInt(win_ptr_id, win.win_bytes, win_flags);
            const cm = try self.func.addIconst(self.gpa, self.cur_bb, host_sty, clear_mask);
            const cleared = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, host_sty, .{ .bin = .{ .a = old, .b = cm } });
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, host_sty, .{ .bin = .{ .a = cleared, .b = placed } });
        };
        try self.emitStoreHostInt(win_ptr_id, win.win_bytes, new_host, win_flags);
    }

    /// Records Core Zest immutability (`param_const_ro_mask`) or exclusive-mutable noalias
    /// (`param_mut_noalias_mask`) metadata for an entry `.ptr` block parameter when the
    /// enclosing function passed Core Zest verification (`self.func.zest_verified`).
    ///
    /// Why: Core Zest enforces RW exclusivity (`zest.core.alias_conflict`), forbids `@constCast`,
    /// and restricts interior mutability and mutable globals exclusively to `std.atomic.Value`
    /// and `std.zest.Mutex`. Filtering out `many`/`c`/volatile/allowzero/opaque/interior-mutable
    /// pointees ensures every set bit is 100% sound for alias, LICM, and SIMD overlap elision.
    fn recordZestPtrParamMeta(self: *LowerCtx, param_inst: InstId, arg_ty: Type) void {
        if (!self.func.zest_verified) return;
        const inst = self.func.instConst(param_inst);
        assert(inst.op == .block_param and inst.ty == .ptr and inst.block.index() == 0);
        const pidx = inst.data.param_index;
        if (pidx >= 64) return;

        const zcu = self.zcu;
        // Unwrap ptr-like/slice-like optional (`?*T`, `?[]T`) to inspect the underlying pointer.
        const ptr_ty: Type = if (arg_ty.zigTypeTag(zcu) == .optional)
            arg_ty.optionalChild(zcu)
        else
            arg_ty;
        if (ptr_ty.zigTypeTag(zcu) != .pointer) return;

        const ptr_info = ptr_ty.ptrInfo(zcu);
        if (ptr_info.flags.size != .one and ptr_info.flags.size != .slice) return;
        if (ptr_info.flags.is_volatile or ptr_info.flags.is_allowzero) return;
        if (ptr_info.packed_offset.host_size != 0 or ptr_info.flags.vector_index != .none) return;
        if (ptr_info.flags.address_space != .generic) return;

        const child_ty = ptr_ty.childType(zcu);
        if (!child_ty.hasRuntimeBits(zcu)) return;
        if (!ZestCommon.isDeeplyInteriorImmutable(zcu, child_ty, 0)) return;

        const bit: u64 = @as(u64, 1) << @intCast(pidx);
        if (ptr_info.flags.is_const) {
            self.func.param_const_ro_mask |= bit;
        } else {
            self.func.param_mut_noalias_mask |= bit;
        }

        // Non-optional single-item `*T` / `*const T` pointers are guaranteed valid and
        // mapped for `@sizeOf(T)` bytes on function entry (never null, never 0-length slices).
        if (arg_ty.zigTypeTag(zcu) == .pointer and ptr_info.flags.size == .one and pidx < self.func.param_deref.len) {
            const abi_sz = child_ty.abiSize(zcu);
            const align_bytes = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
            if (abi_sz > 0 and align_bytes > 0 and std.math.isPowerOfTwo(align_bytes)) {
                const shift: u5 = @intCast(@min(@ctz(align_bytes), 15));
                const capped_sz: u28 = @intCast(@min(abi_sz, std.math.maxInt(u28)));
                self.func.param_deref[pidx] = .{
                    .bytes = capped_sz,
                    .align_log2 = @intCast(shift),
                };
            }
        }
    }

    /// Enforces AAPCS64 rule C.8 on 16B-aligned GP-pair parameters (`f80`, 16B-aligned `pairIntBits`,
    /// and 16B-aligned `9..16B` aggregates): when `arg_gp_left` is odd (`7, 5, 3, 1`), inserts an
    /// unused `.i64` padding parameter on the entry block so `isel.zig`'s sequential `x0..x7` mapping
    /// advances past the skipped register (and drives `ngrn == 7` to `0` so the pair spills to stack).
    fn alignA64GpPair(self: *LowerCtx) LowerError!void {
        if ((self.arg_gp_left & 1) == 1) {
            _ = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
            self.arg_gp_left -= 1;
        }
    }

    /// Enforces AAPCS64 rule C.8 on 16B-aligned GP-pair call arguments (`f80`, 16B-aligned
    /// `pairIntBits`, and 16B-aligned `9..16B` aggregates): when `gp_left` is odd (`7, 5, 3`),
    /// emits a dummy zero `.i64` argument into `reg_args` so `aarch64/isel.zig`'s sequential
    /// `x0..x7` assignment skips the odd register (`x1`, `x3`, `x5`). When `gp_left == 1`
    /// (`ngrn == 7`), rounds `gp_left` down to `0` so the entire pair spills to the stack
    /// (matching `Select.zig`'s `CallAbiIterator.integers` without emitting an unused `x7` move).
    fn alignA64CallGpPair(
        self: *LowerCtx,
        gp_left: *usize,
        reg_args: *std.ArrayListUnmanaged(InstId),
    ) LowerError!void {
        if ((gp_left.* & 1) == 1) {
            if (gp_left.* > 1) {
                const pad = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                try reg_args.append(self.gpa, pad);
            }
            gp_left.* -= 1;
        }
    }

    fn lowerArg(self: *LowerCtx, arg_ty: Type) LowerError!LoweredVal {
        const zcu = self.zcu;
        if (!arg_ty.hasRuntimeBits(zcu)) return .void;
        if (self.is_spirv_kernel) return self.fail("spirv_kernel_arg");
        if (arg_ty.isVector(zcu)) {
            if (self.isAarch64() and self.mapVectorType(arg_ty) != null and arg_ty.abiSize(zcu) == 16 and self.arg_fp_left >= 1) {
                self.arg_fp_left -= 1;
                return .{ .scalar = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .v128) };
            }
            if (self.isAarch64() and self.func.abi_cc == .auto and self.arg_gp_left >= 1 and
                (self.wideIntVecInfo(arg_ty) != null or self.packedIntVecInfo(arg_ty) != null))
            {
                const gp_sty: ?ScalarType = switch (arg_ty.abiSize(zcu)) {
                    1 => .i8,
                    2 => .i16,
                    4 => .i32,
                    8 => .i64,
                    else => null,
                };
                if (gp_sty) |sty| {
                    self.arg_gp_left -= 1;
                    const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty);
                    const slot_ptr = try self.allocSlotForType(arg_ty);
                    const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot_ptr, .val = p, .off = 0, .flags = memFlagsForAlign(al, false) },
                    });
                    return .{ .mem = .{ .ptr = slot_ptr, .ty = arg_ty } };
                }
            }
            return self.fail("arg_vec");
        }

        // Under System V AMD64 C ABI, support scalar GP/FP parameters (registers + 8B stack slots)
        // and <= 16B pure-INTEGER aggregates (1 GP reg / 2 GP regs / 8B or 16B stack slot,
        // strictly never splitting a 2-eightbyte struct across `%r9` + stack).
        if (self.func.abi_cc == .sysv) {
            if (arg_ty.zigTypeTag(zcu) == .float) {
                const sty = self.mapScalarType(arg_ty) orelse return self.fail("sysv_arg");
                if (self.arg_fp_left >= 1) {
                    self.arg_fp_left -= 1;
                    return .{ .scalar = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty) };
                }
                const off = self.arg_stack_off;
                self.arg_stack_off = std.math.add(u32, off, 8) catch return self.fail("sysv_arg_ovf");
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
            }
            if (self.mapScalarType(arg_ty)) |sty| {
                if (sty.isFloat() or sty.isVector()) return self.fail("sysv_arg");
                if (self.arg_gp_left >= 1) {
                    self.arg_gp_left -= 1;
                    const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty);
                    return .{ .scalar = p };
                }
                const off = self.arg_stack_off;
                self.arg_stack_off = std.math.add(u32, off, 8) catch return self.fail("sysv_arg_ovf");
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
            }
            if (self.classifySysVIntAgg(arg_ty, .arg)) |sysv_cls| {
                const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const param_align: u64 = @max(@as(u64, 8), nat_align);
                if (!std.math.isPowerOfTwo(param_align) or param_align > 64) return self.fail("sysv_arg_align");
                switch (sysv_cls) {
                    .one_gp => {
                        if (self.arg_gp_left >= 1) {
                            self.arg_gp_left -= 1;
                            const reg_sty = intTyForBytes(arg_ty.abiSize(zcu)) orelse return self.fail("sysv_arg");
                            const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), reg_sty);
                            return self.unpackGpRegToMem(p, arg_ty);
                        }
                        const off_u64 = std.mem.alignForward(u64, self.arg_stack_off, param_align);
                        const next_u64 = std.math.add(u64, off_u64, 8) catch return self.fail("sysv_arg_ovf");
                        if (next_u64 > std.math.maxInt(u32)) return self.fail("sysv_arg_ovf");
                        self.arg_stack_off = @intCast(next_u64);
                        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = @intCast(off_u64) });
                        return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
                    },
                    .two_gp => {
                        if (self.arg_gp_left >= 2) {
                            self.arg_gp_left -= 2;
                            const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                            const hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                            return self.unpackGpPairToMem(lo, hi, arg_ty);
                        }
                        // AMD64 SysV ABI §3.2.3: never split a 2-eightbyte struct across `%r9` + stack;
                        // place all 16 bytes on the stack (aligned to `max(8, abiAlignment)`) and
                        // leave `arg_gp_left` unchanged.
                        const off_u64 = std.mem.alignForward(u64, self.arg_stack_off, param_align);
                        const next_u64 = std.math.add(u64, off_u64, 16) catch return self.fail("sysv_arg_ovf");
                        if (next_u64 > std.math.maxInt(u32)) return self.fail("sysv_arg_ovf");
                        self.arg_stack_off = @intCast(next_u64);
                        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = @intCast(off_u64) });
                        return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
                    },
                }
            }
            return self.fail("sysv_arg");
        }

        // Under Win64 C ABI (`callconv(.c)` / `.x86_64_win`), parameters use strict positional
        // register pairing: slots 0..3 go in `rcx/xmm0`, `rdx/xmm1`, `r8/xmm2`, `r9/xmm3`;
        // slots 4+ sit in 8-byte stack slots starting at `[rbp + 48]` (above the 32B home space).
        // Non-scalar/aggregate >8B args (passed by hidden reference) fall back cleanly.
        if (self.func.abi_cc == .win64) {
            const sty = self.mapScalarType(arg_ty) orelse return self.fail("win64_arg");
            if (sty.isVector()) return self.fail("win64_arg");
            if (self.win64_arg_slot < 4) {
                self.win64_arg_slot += 1;
                const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty);
                return .{ .scalar = p };
            }
            // Stack-passed Win64 arg: each parameter occupies an 8-byte aligned 8-byte slot.
            const off = self.arg_stack_off;
            self.arg_stack_off = std.math.add(u32, off, 8) catch return self.fail("win64_arg_ovf");
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }

        // Under AAPCS64 C ABI (`callconv(.c)` on AArch64), support scalar GP/FP parameters
        // in `x0..x7` / `v0..v7`, plus 8-byte aligned stack slots on Linux AAPCS64.
        // Under `.aarch64_aapcs_darwin`, sub-32-bit integer register args require caller
        // extension and <8B stack args pack tightly, so both fall back cleanly to `Select.zig`.
        if (self.func.abi_cc == .aapcs64) {
            if (arg_ty.zigTypeTag(zcu) == .float) {
                if (self.isA64F80(arg_ty)) {
                    // `Select.zig:12150` lowers `f80` as `u80` in an even-aligned GP pair.
                    try self.alignA64GpPair();
                    if (self.arg_gp_left >= 2) {
                        self.arg_gp_left -= 2;
                        const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                        const hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
                    }
                    const off = try self.allocIncomingStackArg(arg_ty);
                    const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                    const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
                }
                if (self.isA64F16(arg_ty)) {
                    if (self.arg_fp_left >= 1) {
                        self.arg_fp_left -= 1;
                        return .{ .scalar = try self.emitUnpackA64F16Param() };
                    }
                    if (self.is_darwin_aapcs64 and arg_ty.abiSize(zcu) < 8) return self.fail("aapcs64_darwin_stack");
                    const off = try self.allocIncomingStackArg(arg_ty);
                    const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                    const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
                }
                if (self.isA64F128(arg_ty)) {
                    if (self.arg_fp_left >= 1) {
                        self.arg_fp_left -= 1;
                        return self.emitUnpackA64F128Param();
                    }
                    const off = try self.allocIncomingStackArg(arg_ty);
                    const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                    const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
                }
                const sty = self.mapScalarType(arg_ty) orelse return self.fail("aapcs64_arg");
                if (self.arg_fp_left >= 1) {
                    self.arg_fp_left -= 1;
                    return .{ .scalar = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty) };
                }
                if (self.is_darwin_aapcs64 and arg_ty.abiSize(zcu) < 8) return self.fail("aapcs64_darwin_stack");
                const off = try self.allocIncomingStackArg(arg_ty);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
            }
            if (self.is128Int(arg_ty)) {
                const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                if (nat_align == 16) try self.alignA64GpPair();
                if (self.arg_gp_left >= 2) {
                    self.arg_gp_left -= 2;
                    const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    const raw_hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    const hi = if (self.pairIntBits(arg_ty)) |pbits|
                        try self.canonPairHi(raw_hi, pbits, self.isSignedIntType(arg_ty))
                    else
                        raw_hi;
                    return .{ .pair128 = .{ .lo = lo, .hi = hi } };
                }
                if (self.arg_gp_left == 1) return self.fail("a64_arg_i128_split");
                const off = try self.allocIncomingStackArg(arg_ty);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
            }
            const sty = self.mapScalarType(arg_ty) orelse {
                // AAPCS64 B.4 / C.7 / C.8 / C.9: non-HFA composite parameters.
                // HFAs/HVAs (and mixed-float unions/arrays) stay fail-closed here.
                if (self.isSupportedMemType(arg_ty)) {
                    switch (arg_ty.zigTypeTag(zcu)) {
                        .@"struct", .@"union", .array => {},
                        else => return self.fail("aapcs64_arg"),
                    }
                    if (self.isAarch64Hfa(arg_ty, true)) return self.fail("aapcs64_arg_hfa");
                    const abi_size = arg_ty.abiSize(zcu);
                    if (abi_size == 0) return .void;
                    if (abi_size > self.target.ptrBytes() * 2) {
                        // AAPCS64 B.4: >16B non-HFA composite passed by indirect pointer.
                        if (self.arg_gp_left >= 1) {
                            self.arg_gp_left -= 1;
                            const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .ptr);
                            return .{ .mem = .{ .ptr = p, .ty = arg_ty } };
                        }
                        const off = try self.allocIncomingStackArg(Type.usize);
                        const addr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                        const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                            .load = .{ .ptr = addr_id, .off = 0, .flags = memFlagsForAlign(self.target.ptrBytes(), false) },
                        });
                        return .{ .mem = .{ .ptr = p, .ty = arg_ty } };
                    }
                    if (abi_size > self.target.ptrBytes()) {
                        // AAPCS64 C.8 / C.9: 9..16B non-HFA composite in GP pair (even-aligned
                        // if naturally 16B-aligned), or stack if no pair fits. Fail closed when
                        // only 1 GP register remains (Select.zig diverges from C.9 on split).
                        const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        if (nat_align == 16) try self.alignA64GpPair();
                        if (self.arg_gp_left >= 2) {
                            self.arg_gp_left -= 2;
                            const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                            const hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                            return self.unpackGpPairToMem(lo, hi, arg_ty);
                        }
                        if (self.arg_gp_left == 1) return self.fail("aapcs64_arg_pair_split");
                        const off = try self.allocIncomingStackArg(arg_ty);
                        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                        return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
                    }
                    // <= 8B non-HFA composite: 1 GP reg if available, else stack (fail closed on Darwin <8B stack).
                    if (self.arg_gp_left >= 1) {
                        self.arg_gp_left -= 1;
                        const reg_sty = intTyForBytes(abi_size) orelse return self.fail("arg_gp_agg_sz");
                        const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), reg_sty);
                        return self.unpackGpRegToMem(p, arg_ty);
                    }
                    if (self.is_darwin_aapcs64 and abi_size < 8) return self.fail("aapcs64_darwin_stack");
                    const off = try self.allocIncomingStackArg(arg_ty);
                    const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                    return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
                }
                return self.fail("aapcs64_arg");
            };
            if (sty.isFloat() or sty.isVector()) return self.fail("aapcs64_arg");
            if (self.arg_gp_left >= 1) {
                self.arg_gp_left -= 1;
                if (self.is_darwin_aapcs64 and self.isSub32IntScalar(arg_ty)) {
                    const p32 = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i32);
                    const p = if (sty != .i32)
                        try self.func.appendInst(self.gpa, self.cur_bb, .trunc, sty, .{ .un = .{ .a = p32 } })
                    else
                        p32;
                    return .{ .scalar = try self.canonOddIfNeeded(p, arg_ty, sty) };
                }
                const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty);
                if (sty == .ptr) self.recordZestPtrParamMeta(p, arg_ty);
                return .{ .scalar = p };
            }
            if (self.is_darwin_aapcs64 and arg_ty.abiSize(zcu) < 8) return self.fail("aapcs64_darwin_stack");
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }

        // Float parameter: SSE/FP reg if available, else stack.
        if (arg_ty.zigTypeTag(zcu) == .float) {
            if (self.isA64F80(arg_ty)) {
                // `Select.zig:12150` lowers `f80` as `u80` in an even-aligned GP pair.
                try self.alignA64GpPair();
                if (self.arg_gp_left >= 2) {
                    self.arg_gp_left -= 2;
                    const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    const hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    return .{ .pair128 = .{ .lo = lo, .hi = hi } };
                }
                const off = try self.allocIncomingStackArg(arg_ty);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
            }
            if (self.isA64F16(arg_ty)) {
                if (self.arg_fp_left >= 1) {
                    self.arg_fp_left -= 1;
                    return .{ .scalar = try self.emitUnpackA64F16Param() };
                }
                const off = try self.allocIncomingStackArg(arg_ty);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
            }
            if (self.isA64F128(arg_ty)) {
                if (self.arg_fp_left >= 1) {
                    self.arg_fp_left -= 1;
                    return self.emitUnpackA64F128Param();
                }
                const off = try self.allocIncomingStackArg(arg_ty);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
            }
            const sty = self.mapScalarType(arg_ty) orelse return self.fail("arg_float_ty");
            if (self.arg_fp_left >= 1) {
                self.arg_fp_left -= 1;
                return .{ .scalar = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty) };
            }
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }

        // Slice (or `?[]T`) parameter: 2 GP regs if >= 2 left, else stack (16B).
        if (self.isSliceRep(arg_ty)) {
            if (self.arg_gp_left >= 2) {
                self.arg_gp_left -= 2;
                const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .ptr);
                const l = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), self.ptrIntTy());
                self.recordZestPtrParamMeta(p, arg_ty);
                // Record paired `(ptr_pidx -> len_pidx)` for non-optional 1-byte slices (`[]u8` / `[]const u8`)
                // so speculative byte-scanning SIMD loops can prove `[ptr, ptr + len)` is dereferenceable.
                if (arg_ty.zigTypeTag(zcu) == .pointer) {
                    const pinfo = arg_ty.ptrInfo(zcu);
                    const child_ty = arg_ty.childType(zcu);
                    if (pinfo.flags.size == .slice and !pinfo.flags.is_volatile and !pinfo.flags.is_allowzero and
                        pinfo.flags.address_space == .generic and pinfo.packed_offset.host_size == 0 and
                        pinfo.flags.vector_index == .none and child_ty.hasRuntimeBits(zcu) and child_ty.abiSize(zcu) == 1)
                    {
                        const ptr_pidx = self.func.instConst(p).data.param_index;
                        const len_pidx = self.func.instConst(l).data.param_index;
                        if (ptr_pidx < self.func.param_slice_len.len and len_pidx < 0xff) {
                            self.func.param_slice_len[ptr_pidx] = @intCast(len_pidx);
                        }
                    }
                }
                return .{ .slice = .{ .ptr = p, .len = l } };
            }
            // On AArch64 `.auto`, `Select.zig:12463` (`CallAbiIterator.integers`) splits a slice
            // across `x7` (`ptr`) + `[sp + alignForward(nsaa, 8)]` (`len`) when `arg_gp_left == 1`.
            // Keep C / `aarch64_aapcs*` fail-closed.
            if (self.isAarch64() and self.arg_gp_left == 1) {
                if (self.func.abi_cc != .auto) return self.fail("a64_slice_split");
                self.arg_gp_left = 0;
                const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .ptr);
                self.recordZestPtrParamMeta(p, arg_ty);
                const len_ty = self.target.ptrIntType();
                const off = try self.allocIncomingStackArg(Type.usize);
                const addr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const l = try self.func.appendInst(self.gpa, self.cur_bb, .load, len_ty, .{
                    .load = .{ .ptr = addr_id, .off = 0, .flags = memFlagsForAlign(self.target.ptrBytes(), false) },
                });
                return .{ .slice = .{ .ptr = p, .len = l } };
            }
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(self.target.ptrBytes(), false));
        }

        // Scalar GP parameter (<= 8 bytes).
        if (self.mapScalarType(arg_ty)) |sty| {
            if (self.arg_gp_left >= 1) {
                self.arg_gp_left -= 1;
                const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty);
                if (sty == .ptr) self.recordZestPtrParamMeta(p, arg_ty);
                return .{ .scalar = p };
            }
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }

        // 128-bit integer parameter:
        // - On x86_64 `.auto`: always on stack (abiSize == 16 > 8).
        // - On AArch64 `.auto`: `CallAbiIterator.integers` aligns `ngrn` to even when natural
        //   alignment is 16B and passes `(lo, hi)` in an even GP register pair (or stack if none left).
        if (self.is128Int(arg_ty)) {
            if (self.isAarch64()) {
                const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                // Align odd `ngrn` with a dummy entry block param so `isel.zig` sequential GP mapping matches C.8.
                if (nat_align == 16) try self.alignA64GpPair();
                if (self.arg_gp_left >= 2) {
                    self.arg_gp_left -= 2;
                    const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    const raw_hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    const hi = if (self.pairIntBits(arg_ty)) |pbits|
                        try self.canonPairHi(raw_hi, pbits, self.isSignedIntType(arg_ty))
                    else
                        raw_hi;
                    return .{ .pair128 = .{ .lo = lo, .hi = hi } };
                }
                if (self.arg_gp_left == 1) return self.fail("a64_arg_i128_split");
            }
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }

        // Non-scalar `.mem` aggregate: <= 8B in GP reg if available, else stack!
        if (self.isSupportedMemType(arg_ty)) {
            const abi_size = arg_ty.abiSize(zcu);
            if (self.isAarch64()) {
                if (self.isAarch64Hfa(arg_ty, false)) {
                    if (self.isAarch64F128PairHfa(arg_ty) and self.arg_fp_left >= 2) {
                        self.arg_fp_left -= 2;
                        const entry_bb = BlockId.fromIndex(0);
                        const v0 = try self.func.addBlockParam(self.gpa, entry_bb, .v128);
                        const v1 = try self.func.addBlockParam(self.gpa, entry_bb, .v128);
                        const slot = try self.allocSlotForType(arg_ty);
                        const flags = memFlagsForAlign(16, false);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot, .val = v0, .off = 0, .flags = flags },
                        });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot, .val = v1, .off = 16, .flags = flags },
                        });
                        return .{ .mem = .{ .ptr = slot, .ty = arg_ty } };
                    }
                    if (self.func.abi_cc == .auto) {
                        if (self.a64AutoHfa(arg_ty)) |hfa| {
                            if (self.arg_fp_left >= hfa.count) {
                                self.arg_fp_left -= hfa.count;
                                const entry_bb = BlockId.fromIndex(0);
                                const slot = try self.allocSlotForType(arg_ty);
                                const flags = memFlagsForAlign(@min(arg_ty.abiAlignment(zcu).toByteUnits() orelse 1, hfa.elem_bytes), false);
                                for (0..hfa.count) |i| {
                                    const v = switch (hfa.base) {
                                        .half => try self.emitUnpackA64F16Param(),
                                        .single => try self.func.addBlockParam(self.gpa, entry_bb, .f32),
                                        .double, .vector64 => try self.func.addBlockParam(self.gpa, entry_bb, .f64),
                                        .quad, .vector128 => try self.func.addBlockParam(self.gpa, entry_bb, .v128),
                                    };
                                    const off: i32 = @intCast(i * hfa.elem_bytes);
                                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                        .store = .{ .ptr = slot, .val = v, .off = off, .flags = flags },
                                    });
                                }
                                return .{ .mem = .{ .ptr = slot, .ty = arg_ty } };
                            }
                        }
                    }
                    return self.fail("a64_arg_hfa");
                }
                if (abi_size > self.target.ptrBytes() * 2) {
                    // `CallAbiIterator.indirect`: >16B non-HFA aggregate passed by pointer.
                    if (self.arg_gp_left >= 1) {
                        self.arg_gp_left -= 1;
                        const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .ptr);
                        return .{ .mem = .{ .ptr = p, .ty = arg_ty } };
                    }
                    const off = try self.allocIncomingStackArg(Type.usize);
                    const addr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                    const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                        .load = .{ .ptr = addr_id, .off = 0, .flags = memFlagsForAlign(self.target.ptrBytes(), false) },
                    });
                    return .{ .mem = .{ .ptr = p, .ty = arg_ty } };
                }
                if (abi_size > self.target.ptrBytes()) {
                    const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    if (nat_align == 16) try self.alignA64GpPair();
                    if (self.arg_gp_left >= 2) {
                        self.arg_gp_left -= 2;
                        const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                        const hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                        return self.unpackGpPairToMem(lo, hi, arg_ty);
                    }
                    if (self.arg_gp_left == 1) {
                        // Upstream `Select.zig:12463` (`CallAbiIterator.integers`) splits `<=8B`-aligned
                        // `9..16B` non-HFA `.auto` aggregates across `x7` (part 0, 8B) and `[sp + alignForward(nsaa, 8)]`
                        // (part 1, `hi_size = abi_size - 8`), advancing `nsaa` by `hi_size` (diverging from AAPCS64 C.9).
                        // Match that convention on `.auto` so ZestSSA stays ABI-compatible with internal Zig calls,
                        // while keeping C / `aarch64_aapcs*` fail-closed.
                        if (self.func.abi_cc != .auto) return self.fail("a64_arg_pair_split");
                        self.arg_gp_left = 0;
                        const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                        const hi_size = abi_size - 8;
                        const aligned = std.mem.alignForward(u64, self.arg_stack_off, 8);
                        const end = std.math.add(u64, aligned, hi_size) catch return self.fail("arg_stack_ovf");
                        if (end > std.math.maxInt(i32) - 64) return self.fail("arg_stack_huge");
                        self.arg_stack_off = @intCast(end);
                        const hi_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = @intCast(aligned) });
                        const slot_align = @min(@max(nat_align, 8), 16);
                        const slot_ptr = try self.allocTempSlot(abi_size, slot_align);
                        const slot_flags = memFlagsForAlign(slot_align, false);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot_ptr, .val = lo, .off = 0, .flags = slot_flags },
                        });
                        const hi_dst = try self.emitPtrAddConst(slot_ptr, 8);
                        try self.emitCopyBytes(hi_dst, hi_ptr, hi_size, subFlags(slot_flags, 8), memFlagsForAlign(8, false));
                        return .{ .mem = .{ .ptr = slot_ptr, .ty = arg_ty } };
                    }
                    const off = try self.allocIncomingStackArg(arg_ty);
                    const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                    return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
                }
            }
            if (abi_size <= self.target.ptrBytes() and self.arg_gp_left >= 1) {
                self.arg_gp_left -= 1;
                const reg_sty = intTyForBytes(abi_size) orelse return self.fail("arg_gp_agg_sz");
                const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), reg_sty);
                return self.unpackGpRegToMem(p, arg_ty);
            }
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
        }

        return self.fail("arg_ty");
    }

    fn allocIncomingStackArg(self: *LowerCtx, param_ty: Type) LowerError!u32 {
        const zcu = self.zcu;
        const natural_align: u64 = param_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        // On AArch64 (`Select.zig:CallAbiIterator`), every stack-passed parameter aligns
        // to at least 8 bytes (matching AAPCS64 stack slot stride).
        const param_align: u64 = if (self.isAarch64()) @max(natural_align, 8) else natural_align;
        if (param_align == 0 or !std.math.isPowerOfTwo(param_align)) return self.fail("arg_stack_align");
        const aligned = std.mem.alignForward(u64, self.arg_stack_off, param_align);
        const end = std.math.add(u64, aligned, param_ty.abiSize(zcu)) catch return self.fail("arg_stack_ovf");
        if (end > std.math.maxInt(i32) - 64) return self.fail("arg_stack_huge");
        self.arg_stack_off = @intCast(end);
        return @intCast(aligned);
    }

    fn lowerRet(self: *LowerCtx, op: Air.Inst.Ref, is_safe: bool) LowerError!void {
        const zcu = self.zcu;
        const ret_ty = self.fn_ret_ty;
        switch (self.fn_ret_abi) {
            .none => {
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
            },
            .scalar => {
                if (self.isA64F16(ret_ty)) {
                    const raw = try self.lowerScalarRef(op);
                    const v16 = try self.resolveSafeVal(is_safe, raw);
                    const pv = try self.emitPackA64F16Ret(v16);
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{pv});
                } else if (self.isA64F128(ret_ty)) {
                    const p = try self.lowerPair128Ref(op);
                    const lo = try self.resolveSafeVal(is_safe, p.lo);
                    const hi = try self.resolveSafeVal(is_safe, p.hi);
                    const pv = try self.emitPackA64F128Ret(lo, hi);
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{pv});
                } else {
                    const raw = try self.lowerScalarRef(op);
                    const v0 = try self.resolveSafeVal(is_safe, raw);
                    const v = if (self.is_darwin_aapcs64 and self.isSub32IntScalar(ret_ty))
                        try self.extendDarwinSub32(v0, ret_ty)
                    else
                        v0;
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v});
                }
            },
            .slice => {
                const v = try self.lowerRef(op);
                if (v != .slice) return self.fail("ret_slice");
                const p_val = try self.resolveSafeVal(is_safe, v.slice.ptr);
                const l_val = try self.resolveSafeVal(is_safe, v.slice.len);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ p_val, l_val });
            },
            .gp_agg => {
                const ptr_id = if (is_safe and op.toInterned() != null) blk: {
                    const op_ip = op.toInterned().?;
                    const tmp_ptr = try self.allocSlotForType(ret_ty);
                    const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    try self.storeInternedConstInto(tmp_ptr, 0, op_ip, memFlagsForAlign(al, false), true);
                    break :blk tmp_ptr;
                } else blk: {
                    const v = try self.lowerRef(op);
                    if (v != .mem) return self.fail("ret_gp_agg");
                    break :blk v.mem.ptr;
                };
                const packed_reg = try self.packMemToGpReg(ptr_id, ret_ty);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{packed_reg});
            },
            .gp_pair => {
                if (self.is128Int(ret_ty) or self.isA64F80(ret_ty)) {
                    const p = try self.lowerPair128Ref(op);
                    const lo = try self.resolveSafeVal(is_safe, p.lo);
                    const raw_hi = try self.resolveSafeVal(is_safe, p.hi);
                    // Mask `f80` exponent word to 16 bits so uninitialized/non-zero upper
                    // 48 bits in `x1[63:16]` never leak out in an `f80` return value.
                    const hi = if (self.isA64F80(ret_ty)) blk: {
                        const mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xFFFF);
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{
                            .bin = .{ .a = raw_hi, .b = mask },
                        });
                    } else raw_hi;
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ lo, hi });
                } else {
                    const ptr_id = if (is_safe and op.toInterned() != null) blk: {
                        const op_ip = op.toInterned().?;
                        const tmp_ptr = try self.allocSlotForType(ret_ty);
                        const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        try self.storeInternedConstInto(tmp_ptr, 0, op_ip, memFlagsForAlign(al, false), true);
                        break :blk tmp_ptr;
                    } else blk: {
                        const v = try self.lowerRef(op);
                        if (v != .mem) return self.fail("ret_gp_pair");
                        break :blk v.mem.ptr;
                    };
                    const pair = try self.packMemToGpPair(ptr_id, ret_ty);
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ pair.lo, pair.hi });
                }
            },
            .fp_single => {
                const hs = self.a64HfaRetInfo(ret_ty, self.func.abi_cc == .aapcs64) orelse return self.fail("ret_fp_single");
                const ptr_id = if (is_safe and op.toInterned() != null) blk: {
                    const op_ip = op.toInterned().?;
                    const tmp_ptr = try self.allocSlotForType(ret_ty);
                    const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    try self.storeInternedConstInto(tmp_ptr, 0, op_ip, memFlagsForAlign(al, false), true);
                    break :blk tmp_ptr;
                } else blk: {
                    const v = try self.lowerRef(op);
                    if (v != .mem) return self.fail("ret_fp_single");
                    break :blk v.mem.ptr;
                };
                const flags = memFlagsForAlign(@min(ret_ty.abiAlignment(zcu).toByteUnits() orelse 1, @as(u64, @intCast(hs.elem_bytes))), false);
                if (hs.elem_bytes == 2) {
                    const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                        .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                    });
                    const v0 = try self.emitPackA64F16Ret(h0);
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v0});
                } else {
                    const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hs.sty, .{
                        .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                    });
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v0});
                }
            },
            .fp_pair => {
                const hp = self.a64HfaRetInfo(ret_ty, self.func.abi_cc == .aapcs64) orelse return self.fail("ret_fp_pair");
                const ptr_id = if (is_safe and op.toInterned() != null) blk: {
                    const op_ip = op.toInterned().?;
                    const tmp_ptr = try self.allocSlotForType(ret_ty);
                    const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    try self.storeInternedConstInto(tmp_ptr, 0, op_ip, memFlagsForAlign(al, false), true);
                    break :blk tmp_ptr;
                } else blk: {
                    const v = try self.lowerRef(op);
                    if (v != .mem) return self.fail("ret_fp_pair");
                    break :blk v.mem.ptr;
                };
                const flags = memFlagsForAlign(@min(ret_ty.abiAlignment(zcu).toByteUnits() orelse 1, @as(u64, @intCast(hp.elem_bytes))), false);
                if (hp.elem_bytes == 2) {
                    const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                        .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                    });
                    const h1 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                        .load = .{ .ptr = ptr_id, .off = 2, .flags = flags },
                    });
                    const v0 = try self.emitPackA64F16Ret(h0);
                    const v1 = try self.emitPackA64F16Ret(h1);
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ v0, v1 });
                } else {
                    const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hp.sty, .{
                        .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                    });
                    const v1 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hp.sty, .{
                        .load = .{ .ptr = ptr_id, .off = hp.elem_bytes, .flags = flags },
                    });
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ v0, v1 });
                }
            },
            .sret => {
                assert(self.sret_ptr != .none);
                const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const flags = memFlagsForAlign(al, false);
                if (op.toInterned()) |op_ip| {
                    if (self.isSupportedMemType(ret_ty)) {
                        try self.storeInternedConstInto(self.sret_ptr, 0, op_ip, flags, is_safe);
                        if (self.func.a64_sret) {
                            _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
                        } else {
                            _ = try self.func.addRet(self.gpa, self.cur_bb, &.{self.sret_ptr});
                        }
                        return;
                    }
                }
                const v = try self.lowerRef(op);
                try self.emitStoreVal(self.sret_ptr, 0, ret_ty, v, flags, is_safe);
                if (self.func.a64_sret) {
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
                } else {
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{self.sret_ptr});
                }
            },
        }
    }

    fn lowerRetLoad(self: *LowerCtx, ptr_ref: Air.Inst.Ref) LowerError!void {
        const zcu = self.zcu;
        const ptr_ty = self.air.typeOf(ptr_ref, self.ip);
        if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("ret_load_ptr");
        const ret_ty = ptr_ty.childType(zcu);
        switch (self.fn_ret_abi) {
            .none => {
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
            },
            .sret => {
                const ptr_id = try self.lowerScalarRef(ptr_ref);
                if (self.func.a64_sret) {
                    if (ptr_id != self.sret_ptr) {
                        const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const size = ret_ty.abiSize(zcu);
                        const dst_flags = memFlagsForAlign(al, false);
                        const src_flags = try self.memFlagsForPtr(ptr_ty);
                        if (!try self.tryEmitCopyTypedLeaves(self.sret_ptr, ptr_id, ret_ty, dst_flags, src_flags)) {
                            if (size > 64) {
                                const len_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), size);
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .memmove, .void, .{
                                    .mem_op = .{
                                        .dst = self.sret_ptr,
                                        .src_or_byte = ptr_id,
                                        .len = len_c,
                                        .flags = memFlagsForAlign(@min(dst_flags.alignment(), src_flags.alignment()), dst_flags.is_volatile or src_flags.is_volatile),
                                    },
                                });
                            } else {
                                try self.emitCopyTyped(self.sret_ptr, ptr_id, ret_ty, dst_flags, src_flags);
                            }
                        }
                    }
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
                } else {
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ptr_id});
                }
            },
            .gp_pair => {
                const ptr_id = try self.lowerScalarRef(ptr_ref);
                if (self.is128Int(ret_ty) or self.isA64F80(ret_ty)) {
                    const flags = try self.memFlagsForPtr(ptr_ty);
                    const lv = try self.emitLoadVal(ptr_id, 0, ret_ty, flags);
                    if (lv != .pair128) return self.fail("ret_load_pair128");
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ lv.pair128.lo, lv.pair128.hi });
                } else {
                    const pair = try self.packMemToGpPair(ptr_id, ret_ty);
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ pair.lo, pair.hi });
                }
            },
            .fp_single => {
                const hs = self.a64HfaRetInfo(ret_ty, self.func.abi_cc == .aapcs64) orelse return self.fail("ret_fp_single");
                const ptr_id = try self.lowerScalarRef(ptr_ref);
                const flags = try self.memFlagsForPtr(ptr_ty);
                if (hs.elem_bytes == 2) {
                    const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                        .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                    });
                    const v0 = try self.emitPackA64F16Ret(h0);
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v0});
                } else {
                    const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hs.sty, .{
                        .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                    });
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v0});
                }
            },
            .fp_pair => {
                const hp = self.a64HfaRetInfo(ret_ty, self.func.abi_cc == .aapcs64) orelse return self.fail("ret_fp_pair");
                const ptr_id = try self.lowerScalarRef(ptr_ref);
                const flags = try self.memFlagsForPtr(ptr_ty);
                if (hp.elem_bytes == 2) {
                    const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                        .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                    });
                    const h1 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                        .load = .{ .ptr = ptr_id, .off = 2, .flags = flags },
                    });
                    const v0 = try self.emitPackA64F16Ret(h0);
                    const v1 = try self.emitPackA64F16Ret(h1);
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ v0, v1 });
                } else {
                    const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hp.sty, .{
                        .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                    });
                    const v1 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hp.sty, .{
                        .load = .{ .ptr = ptr_id, .off = hp.elem_bytes, .flags = flags },
                    });
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ v0, v1 });
                }
            },
            .gp_agg => {
                const ptr_id = try self.lowerScalarRef(ptr_ref);
                const packed_reg = try self.packMemToGpReg(ptr_id, ret_ty);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{packed_reg});
            },
            .slice => {
                const flags = try self.memFlagsForPtr(ptr_ty);
                const ptr_id = try self.lowerScalarRef(ptr_ref);
                const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                const l = try self.func.appendInst(self.gpa, self.cur_bb, .load, self.ptrIntTy(), .{
                    .load = .{ .ptr = ptr_id, .off = @intCast(self.target.ptrBytes()), .flags = self.sliceLenMemFlags(flags) },
                });
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ p, l });
            },
            .scalar => {
                const flags = try self.memFlagsForPtr(ptr_ty);
                const ptr_id = try self.lowerScalarRef(ptr_ref);
                if (self.isA64F16(ret_ty)) {
                    const v16 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                        .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                    });
                    const pv = try self.emitPackA64F16Ret(v16);
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{pv});
                } else if (self.isA64F128(ret_ty)) {
                    const lv = try self.emitLoadVal(ptr_id, 0, ret_ty, flags);
                    if (lv != .pair128) return self.fail("ret_load_f128");
                    const pv = try self.emitPackA64F128Ret(lv.pair128.lo, lv.pair128.hi);
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{pv});
                } else {
                    const sty = self.mapScalarType(ret_ty) orelse return self.fail("ret_load_scalar");
                    const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                        .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                    });
                    const v = if (self.is_darwin_aapcs64 and self.isSub32IntScalar(ret_ty))
                        try self.extendDarwinSub32(v0, ret_ty)
                    else
                        v0;
                    _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v});
                }
            },
        }
    }

    fn lowerAggFieldVal(self: *LowerCtx, agg_ty: Type, agg_val: LoweredVal, field_idx: u32, field_ty: Type) LowerError!LoweredVal {
        const zcu = self.zcu;
        if (agg_ty.zigTypeTag(zcu) == .@"struct" and agg_ty.containerLayout(zcu) == .@"packed") {
            const loaded = zcu.typeToPackedStruct(agg_ty) orelse return self.fail("afv_packed_load");
            const bit_off = zcu.structPackedFieldBitOffset(loaded, field_idx);
            const dst_sty = self.mapScalarType(field_ty) orelse return self.fail("afv_packed_dst");
            if (!dst_sty.isInt()) return self.fail("afv_packed_nonint");
            const back_id, const back_sty = switch (agg_val) {
                .scalar => |id| .{ id, self.func.instConst(id).ty },
                .pair128 => |p| blk: {
                    if (bit_off >= 128) return self.fail("afv_packed_bit_off");
                    const shifted_lo = if (bit_off == 0)
                        p.lo
                    else if (bit_off == 64)
                        p.hi
                    else if (bit_off < 64) sblk: {
                        const rsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                        const lsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - bit_off);
                        const lo_part = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = p.lo, .b = rsh } });
                        const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = p.hi, .b = lsh } });
                        break :sblk try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = lo_part, .b = hi_part } });
                    } else sblk: {
                        const rsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off - 64);
                        break :sblk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = p.hi, .b = rsh } });
                    };
                    break :blk .{ shifted_lo, ScalarType.i64 };
                },
                else => return self.fail("afv_packed_nonscalar"),
            };
            const shifted = if (agg_val == .pair128 or bit_off == 0) back_id else blk: {
                const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, back_sty, bit_off);
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, back_sty, .{ .bin = .{ .a = back_id, .b = sh_c } });
            };
            const src_bits = back_sty.bitSize(self.target);
            const dst_bits = dst_sty.bitSize(self.target);
            var res = if (dst_bits == src_bits)
                shifted
            else if (dst_bits < src_bits)
                try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = shifted } })
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .zext, dst_sty, .{ .un = .{ .a = shifted } });
            if (self.isSignedIntType(field_ty)) {
                const fbits = field_ty.intInfo(zcu).bits;
                if (fbits < dst_bits) {
                    const lsh = try self.func.addIconst(self.gpa, self.cur_bb, dst_sty, dst_bits - fbits);
                    const up = try self.func.appendInst(self.gpa, self.cur_bb, .shl, dst_sty, .{ .bin = .{ .a = res, .b = lsh } });
                    res = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, dst_sty, .{ .bin = .{ .a = up, .b = lsh } });
                }
            } else {
                res = try self.maskOddIfNeeded(res, field_ty, dst_sty);
            }
            return .{ .scalar = res };
        }

        if (agg_val != .mem) return self.fail("afv_nonmem");
        const off: u64 = switch (agg_ty.zigTypeTag(zcu)) {
            .@"struct" => agg_ty.structFieldOffset(field_idx, zcu),
            .@"union" => agg_ty.unionGetLayout(zcu).payloadOffset(),
            else => return self.fail("afv_agg_ty"),
        };
        if (off > std.math.maxInt(i32)) return self.fail("afv_off");
        const al = agg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        return self.emitLoadVal(agg_val.mem.ptr, @intCast(off), field_ty, subFlags(memFlagsForAlign(al, false), off));
    }

    fn lowerAggregateInit(self: *LowerCtx, agg_ty: Type, payload: u32) LowerError!LoweredVal {
        const zcu = self.zcu;
        if (!agg_ty.hasRuntimeBits(zcu)) return .void;
        if (agg_ty.isVector(zcu)) {
            if (self.packedIntVecInfo(agg_ty)) |pv| {
                const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[payload..][0..pv.len]);
                const slot_ptr = try self.allocSlotForType(agg_ty);
                const vec_align = agg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const lane_mask: u64 = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
                const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
                var acc = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                for (elems, 0..) |er, idx| {
                    const ev = try self.lowerScalarRef(er);
                    const ev64 = if (pv.elem_sty == .i64) ev else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = ev } });
                    const masked = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = ev64, .b = mask_c } });
                    const bit_off: u64 = @as(u64, idx) * pv.elem_bits;
                    const placed = if (bit_off == 0) masked else blk: {
                        const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = masked, .b = sh } });
                    };
                    acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = placed } });
                }
                const out_val = if (pv.store_sty == .i64) acc else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, pv.store_sty, .{ .un = .{ .a = acc } });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = slot_ptr, .val = out_val, .off = 0, .flags = memFlagsForAlign(vec_align, false) },
                });
                return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
            }
            const is_wide_int_vec = self.mapVectorType(agg_ty) == null;
            if (is_wide_int_vec and self.wideIntVecInfo(agg_ty) == null) return self.fail("agg_init_vec");
            const len: usize = @intCast(agg_ty.vectorLen(zcu));
            const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[payload..][0..len]);
            const elem_ty = agg_ty.childType(zcu);
            const elem_size = elem_ty.abiSize(zcu);

            // Fast-path: contiguous array-to-vector coercion lowered as `aggregate_init` of
            // `array_elem_val(base, 0), ..., array_elem_val(base, len - 1)` -> single vector load!
            if (len > 0) blk: {
                var common_base: ?Air.Inst.Ref = null;
                const tags_arr = self.air.instructions.items(.tag);
                const datas_arr = self.air.instructions.items(.data);
                for (elems, 0..) |er, idx| {
                    const inst_idx = er.toIndexAllowNone() orelse break :blk;
                    const raw_i = @backingInt(inst_idx);
                    if (tags_arr[raw_i] != .array_elem_val) break :blk;
                    const bin = datas_arr[raw_i].bin_op;
                    const idx_ip = bin.rhs.toInterned() orelse break :blk;
                    const idx_val: Value = .fromInterned(idx_ip);
                    if (idx_val.isUndef(zcu)) break :blk;
                    if ((idx_val.getUnsignedInt(zcu) orelse break :blk) != idx) break :blk;
                    if (common_base) |cb| {
                        if (cb != bin.lhs) break :blk;
                    } else {
                        common_base = bin.lhs;
                    }
                }
                if (common_base) |base_ref| {
                    const base_ty = self.air.typeOf(base_ref, self.ip);
                    const base_tag = base_ty.zigTypeTag(zcu);
                    if ((base_tag == .array or base_tag == .vector) and
                        base_ty.childType(zcu).toIntern() == elem_ty.toIntern() and
                        base_ty.abiSize(zcu) == agg_ty.abiSize(zcu))
                    {
                        const base_val = try self.lowerRef(base_ref);
                        const ptr = try self.ensureMemPtr(base_val, base_ty);
                        const al = @min(base_ty.abiAlignment(zcu).toByteUnits() orelse 1, agg_ty.abiAlignment(zcu).toByteUnits() orelse 1);
                        if (is_wide_int_vec) {
                            const slot_ptr = try self.allocSlotForType(agg_ty);
                            const dst_flags = memFlagsForAlign(agg_ty.abiAlignment(zcu).toByteUnits() orelse 1, false);
                            try self.emitCopyBytes(slot_ptr, ptr, agg_ty.abiSize(zcu), dst_flags, memFlagsForAlign(al, false));
                            return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
                        }
                        return self.emitLoadVal(ptr, 0, agg_ty, memFlagsForAlign(al, false));
                    }
                }
            }

            // General vector aggregate_init: populate a temp stack slot and load as `vt.sty`
            // (or keep as `.mem` for wide integer vectors).
            const slot_ptr = try self.allocSlotForType(agg_ty);
            const vec_align = agg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const base_flags = memFlagsForAlign(vec_align, false);
            for (elems, 0..) |er, idx| {
                const ev = try self.lowerRef(er);
                const off: u64 = @as(u64, idx) * elem_size;
                try self.emitStoreVal(slot_ptr, @intCast(off), elem_ty, ev, subFlags(base_flags, off), false);
            }
            if (is_wide_int_vec) return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
            return self.emitLoadVal(slot_ptr, 0, agg_ty, base_flags);
        }

        switch (agg_ty.zigTypeTag(zcu)) {
            .@"struct" => {
                const field_count = agg_ty.structFieldCount(zcu);
                const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[payload..][0..field_count]);
                if (agg_ty.containerLayout(zcu) == .@"packed") {
                    const back_ty = agg_ty.backingIntType(zcu);
                    const loaded = zcu.typeToPackedStruct(agg_ty) orelse return self.fail("agg_init_packed_load");
                    if (self.pairIntBits(back_ty)) |pbits| {
                        var acc_lo = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                        var acc_hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                        for (elems, 0..) |elem_ref, fi| {
                            if (agg_ty.structFieldIsComptime(fi, zcu)) continue;
                            const fty = agg_ty.fieldType(fi, zcu);
                            if (!fty.hasRuntimeBits(zcu)) continue;
                            const bit_off = zcu.structPackedFieldBitOffset(loaded, @intCast(fi));
                            if (bit_off >= 128) return self.fail("agg_init_packed_bit_off");
                            const fbits = fty.bitSize(zcu);
                            if (fbits > 128) return self.fail("agg_init_packed_field");
                            const raw_val = try self.lowerRef(elem_ref);
                            // Wide fields (e.g. `u112` mantissa in `FloatRepr(f128)`) lower to `.pair128`.
                            // Zero-extend `hi` to `fbits - 64` so signed/unmasked upper bits never leak into
                            // higher packed fields (such as `exponent` and `sign`).
                            if (raw_val == .pair128) {
                                const p = raw_val.pair128;
                                if (fbits > 64) {
                                    const val_lo = p.lo;
                                    const val_hi = try self.canonPairHi(p.hi, @intCast(fbits), false);
                                    if (bit_off == 0) {
                                        acc_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_lo, .b = val_lo } });
                                        acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = val_hi } });
                                    } else if (bit_off == 64) {
                                        acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = val_lo } });
                                    } else if (bit_off < 64) {
                                        const lsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                        const rsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - bit_off);
                                        const lo_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = val_lo, .b = lsh } });
                                        const carry = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = val_lo, .b = rsh } });
                                        const hi_shifted = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = val_hi, .b = lsh } });
                                        const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = hi_shifted, .b = carry } });
                                        acc_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_lo, .b = lo_part } });
                                        acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = hi_part } });
                                    } else {
                                        const lsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off - 64);
                                        const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = val_lo, .b = lsh } });
                                        acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = hi_part } });
                                    }
                                    continue;
                                }
                            }
                            var fv = switch (raw_val) {
                                .scalar => |id| id,
                                .pair128 => |p| p.lo,
                                else => return self.fail("expected_scalar"),
                            };
                            const fsty = self.func.instConst(fv).ty;
                            if (fsty == .ptr) {
                                fv = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, self.ptrIntTy(), .{ .un = .{ .a = fv } });
                            }
                            const cur_sty = self.func.instConst(fv).ty;
                            if (!cur_sty.isInt()) return self.fail("agg_init_packed_field");
                            const widened = if (cur_sty == .i64)
                                fv
                            else if (cur_sty.bitSize(self.target) < 64)
                                try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = fv } })
                            else
                                try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i64, .{ .un = .{ .a = fv } });
                            const masked = if (fbits < 64) blk: {
                                const m = try self.func.addIconst(self.gpa, self.cur_bb, .i64, (@as(u64, 1) << @intCast(fbits)) - 1);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = widened, .b = m } });
                            } else widened;
                            if (bit_off == 0) {
                                acc_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_lo, .b = masked } });
                            } else if (bit_off == 64) {
                                acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = masked } });
                            } else if (bit_off < 64) {
                                const lsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                const lo_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = masked, .b = lsh } });
                                acc_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_lo, .b = lo_part } });
                                if (bit_off + fbits > 64) {
                                    const rsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - bit_off);
                                    const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = masked, .b = rsh } });
                                    acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = hi_part } });
                                }
                            } else {
                                const lsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off - 64);
                                const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = masked, .b = lsh } });
                                acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = hi_part } });
                            }
                        }
                        acc_hi = try self.canonPairHi(acc_hi, pbits, self.isSignedIntType(agg_ty));
                        return .{ .pair128 = .{ .lo = acc_lo, .hi = acc_hi } };
                    }
                    const back_sty = self.mapScalarType(back_ty) orelse return self.fail("agg_init_packed_ty");
                    var acc = try self.func.addIconst(self.gpa, self.cur_bb, back_sty, 0);
                    for (elems, 0..) |elem_ref, fi| {
                        if (agg_ty.structFieldIsComptime(fi, zcu)) continue;
                        const fty = agg_ty.fieldType(fi, zcu);
                        if (!fty.hasRuntimeBits(zcu)) continue;
                        const bit_off = zcu.structPackedFieldBitOffset(loaded, @intCast(fi));
                        var fv = try self.lowerScalarRef(elem_ref);
                        const fsty = self.func.instConst(fv).ty;
                        if (fsty == .ptr) {
                            fv = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, self.ptrIntTy(), .{ .un = .{ .a = fv } });
                        }
                        const cur_sty = self.func.instConst(fv).ty;
                        if (!cur_sty.isInt()) return self.fail("agg_init_packed_field");
                        const widened = if (cur_sty == back_sty)
                            fv
                        else if (cur_sty.bitSize(self.target) < back_sty.bitSize(self.target))
                            try self.func.appendInst(self.gpa, self.cur_bb, .zext, back_sty, .{ .un = .{ .a = fv } })
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, back_sty, .{ .un = .{ .a = fv } });
                        const fbits = fty.bitSize(zcu);
                        const masked = if (fbits < back_sty.bitSize(self.target)) blk: {
                            const m = try self.func.addIconst(self.gpa, self.cur_bb, back_sty, (@as(u64, 1) << @intCast(fbits)) - 1);
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, back_sty, .{ .bin = .{ .a = widened, .b = m } });
                        } else widened;
                        const placed = if (bit_off == 0) masked else blk: {
                            const sh = try self.func.addIconst(self.gpa, self.cur_bb, back_sty, bit_off);
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, back_sty, .{ .bin = .{ .a = masked, .b = sh } });
                        };
                        acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, back_sty, .{ .bin = .{ .a = acc, .b = placed } });
                    }
                    return .{ .scalar = acc };
                }

                const slot_ptr = try self.allocSlotForType(agg_ty);
                const al = agg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const flags = memFlagsForAlign(al, false);
                for (elems, 0..) |elem_ref, fi| {
                    // Comptime fields occupy zero runtime bytes and report `structFieldOffset == 0`
                    // even when their field type has `hasRuntimeBits(zcu) == true` (e.g. `u64` or
                    // `*const [N:0]u8`); storing them would clobber offset 0 or overflow small slots.
                    if (agg_ty.structFieldIsComptime(fi, zcu)) continue;
                    const fty = agg_ty.fieldType(fi, zcu);
                    if (!fty.hasRuntimeBits(zcu)) continue;
                    const off = agg_ty.structFieldOffset(fi, zcu);
                    if (off > std.math.maxInt(i32)) return self.fail("agg_init_off");
                    const ev = try self.lowerRef(elem_ref);
                    try self.emitStoreVal(slot_ptr, @intCast(off), fty, ev, subFlags(flags, off), false);
                }
                return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
            },
            .array => {
                if (!agg_ty.hasRuntimeBits(zcu)) return .void;
                const arr_len: usize = @intCast(agg_ty.arrayLen(zcu));
                const elem_ty = agg_ty.childType(zcu);
                const elem_size = elem_ty.abiSize(zcu);
                const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[payload..][0..arr_len]);
                const slot_ptr = try self.allocSlotForType(agg_ty);
                const al = agg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const flags = memFlagsForAlign(al, false);

                // `Air/Legalize.zig` expands x86_64 runtime array `@splat(elem)` into an
                // `.aggregate_init` whose `elems` slice repeats `elem` `arr_len` times.
                // Recognize repeated-ref initializers (e.g. `zestDefaultInit([8192]u8)` or
                // `[291]itemIdCompactData`) and lower via `lowerArraySplatInto` (single `.memset`
                // for uniform/1B fills, or a compact counted loop for large non-uniform elements)
                // instead of emitting `arr_len` unrolled scalar stores.
                if (arr_len > 0) {
                    const first = elems[0];
                    var all_same_ref = true;
                    for (elems[1..]) |e| {
                        if (e != first) {
                            all_same_ref = false;
                            break;
                        }
                    }
                    if (all_same_ref) {
                        try self.lowerArraySplatInto(slot_ptr, agg_ty, first, flags, self.is_safe_mode);
                        return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
                    }
                    // Distinct interned constants that all share one uniform byte pattern
                    // (e.g. `[1024]u8{ 0, 0, ... }` with non-deduplicated refs) also fold to `.memset`
                    // on CPU targets (GPU backends do not implement `.memset`).
                    if (!self.is_spirv_kernel and arr_len > 16 and elem_size > 0) {
                        var common_byte: ?u8 = null;
                        var all_uniform = true;
                        for (elems) |elem_ref| {
                            const e_ip = elem_ref.toInterned() orelse {
                                all_uniform = false;
                                break;
                            };
                            const eb = self.uniformSplatByte(e_ip, 0, self.is_safe_mode) orelse {
                                all_uniform = false;
                                break;
                            };
                            if (common_byte) |prev| {
                                if (prev != eb) {
                                    all_uniform = false;
                                    break;
                                }
                            } else {
                                common_byte = eb;
                            }
                        }
                        if (all_uniform) {
                            if (common_byte) |b| {
                                const data_bytes = std.math.mul(u64, arr_len, elem_size) catch return self.fail("arr_init_off");
                                try self.emitFillConstBytes(slot_ptr, b, data_bytes, flags);
                                if (agg_ty.sentinel(zcu)) |sent| {
                                    try self.storeInternedConstInto(slot_ptr, data_bytes, sent.toIntern(), flags, self.is_safe_mode);
                                }
                                return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
                            }
                        }
                    }
                }

                for (elems, 0..) |elem_ref, idx| {
                    const off = idx * elem_size;
                    if (off > std.math.maxInt(i32)) return self.fail("arr_init_off");
                    if (elem_ref.toInterned()) |e_ip| {
                        if (self.mapScalarType(elem_ty) == null and self.isSupportedMemType(elem_ty)) {
                            try self.storeInternedConstInto(slot_ptr, off, e_ip, flags, self.is_safe_mode);
                            continue;
                        }
                    }
                    const ev = try self.lowerRef(elem_ref);
                    try self.emitStoreVal(slot_ptr, @intCast(off), elem_ty, ev, subFlags(flags, off), self.is_safe_mode);
                }
                if (agg_ty.sentinel(zcu)) |sent| {
                    const sent_off = arr_len * elem_size;
                    try self.storeInternedConstInto(slot_ptr, sent_off, sent.toIntern(), flags, self.is_safe_mode);
                }
                return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
            },
            else => return self.fail("agg_init_ty"),
        }
    }

    /// Emits a compact counted loop storing `elem_val` into `dst_ptr[0..data_bytes)` in steps of
    /// `elem_size`, using `subFlags(dst_flags, elem_size)` so alignment, `is_volatile`, and
    /// `addr_space` are all preserved accurately across every iteration.
    fn emitArraySplatLoop(
        self: *LowerCtx,
        dst_ptr: InstId,
        elem_ty: Type,
        elem_size: u64,
        data_bytes: u64,
        elem_val: LoweredVal,
        dst_flags: MemFlags,
        is_safe: bool,
    ) LowerError!void {
        const loop_bb = try self.func.addBlock(self.gpa);
        const done_bb = try self.func.addBlock(self.gpa);
        const ptr_ty = self.ptrIntTy();
        const zero_idx = try self.func.addIconst(self.gpa, self.cur_bb, ptr_ty, 0);
        const end_off = try self.func.addIconst(self.gpa, self.cur_bb, ptr_ty, data_bytes);
        const step_c = try self.func.addIconst(self.gpa, self.cur_bb, ptr_ty, elem_size);
        _ = try self.func.addJmp(self.gpa, self.cur_bb, loop_bb, &.{zero_idx});

        self.cur_bb = loop_bb;
        const cur_off = try self.func.addBlockParam(self.gpa, loop_bb, ptr_ty);
        const elem_ptr = try self.func.appendInst(self.gpa, loop_bb, .ptr_add, .ptr, .{
            .bin = .{ .a = dst_ptr, .b = cur_off },
        });
        try self.emitStoreVal(elem_ptr, 0, elem_ty, elem_val, subFlags(dst_flags, elem_size), is_safe);
        const next_off = try self.func.appendInst(self.gpa, self.cur_bb, .add, ptr_ty, .{
            .bin = .{ .a = cur_off, .b = step_c },
        });
        const more = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .ult, .a = next_off, .b = end_off },
        });
        _ = try self.func.addBrIf(self.gpa, self.cur_bb, more, loop_bb, &.{next_off}, done_bb, &.{});
        self.cur_bb = done_bb;
    }

    /// Fills an array stack slot `dst_ptr` of type `arr_ty` with repeated element `elem_ref`
    /// (plus any array sentinel at offset `arr_len * elem_size`).
    ///
    /// Shared by AIR `.splat` and `Air/Legalize`-expanded `.aggregate_init` `.array`:
    /// - Small arrays (`<= 16` elems and `<= 128B`) emit element-typed stores so `mem2reg`/SROA
    ///   promotes local accumulators (`[4]f32`, `[4]u32`, `[1..16]u8`) to SSA registers on both
    ///   CPU and GPU, avoiding wide-chunk store-to-load stalls and avoiding `rep stosb` on tiny
    ///   runtime byte literals.
    /// - Large uniform/1B CPU arrays lower to a single `.memset` (`rep stosb` on x86_64).
    /// - Large non-uniform runtime arrays (and large GPU arrays) lower to a compact counted loop.
    fn lowerArraySplatInto(
        self: *LowerCtx,
        dst_ptr: InstId,
        arr_ty: Type,
        elem_ref: Air.Inst.Ref,
        dst_flags: MemFlags,
        is_safe: bool,
    ) LowerError!void {
        const zcu = self.zcu;
        const elem_ty = arr_ty.childType(zcu);
        const arr_len = arr_ty.arrayLen(zcu);
        const elem_size = elem_ty.abiSize(zcu);
        const data_bytes = std.math.mul(u64, arr_len, elem_size) catch return self.fail("splat_size_ovf");
        if (self.target.ptr_bits == 32 and data_bytes > std.math.maxInt(u32)) return self.fail("splat_size_ovf");
        const is_small = arr_len <= 16 and data_bytes <= 128;

        payload: {
            if (arr_len == 0 or elem_size == 0 or !elem_ty.hasRuntimeBits(zcu)) break :payload;

            // Step 1: Handle compile-time `undefined` before lowering so Debug/ReleaseSafe always
            // poisons with `0xaa` (even for struct/aggregate elements, never copying an uninitialized
            // temp slot or emitting an 8192-iter byte loop), while unsafe mode stays a zero-cost no-op.
            if (elem_ref.toInterned()) |op_ip| {
                if (Value.fromInterned(op_ip).isUndef(zcu)) {
                    if (is_safe) {
                        // Small scalar arrays keep element-typed poison stores so `mem2reg` can
                        // still promote them on CPU and GPU.
                        if (is_small) {
                            if (self.mapScalarType(elem_ty)) |sty| {
                                const poison = try self.emitSafetyPoison(sty);
                                for (0..@intCast(arr_len)) |idx| {
                                    const off: u64 = @as(u64, idx) * elem_size;
                                    try self.emitStoreVal(dst_ptr, @intCast(off), elem_ty, .{ .scalar = poison }, subFlags(dst_flags, off), false);
                                }
                                break :payload;
                            }
                        }
                        if (!self.is_spirv_kernel or data_bytes <= 64) {
                            try self.emitFillConstBytes(dst_ptr, 0xaa, data_bytes, dst_flags);
                            break :payload;
                        }
                        if (self.mapScalarType(elem_ty)) |sty| {
                            const poison = try self.emitSafetyPoison(sty);
                            try self.emitArraySplatLoop(dst_ptr, elem_ty, elem_size, data_bytes, .{ .scalar = poison }, dst_flags, false);
                            break :payload;
                        }
                        return self.fail("gpu_splat_undef");
                    } else if (dst_flags.is_volatile) {
                        if (!self.is_spirv_kernel or data_bytes <= 64) {
                            try self.emitFillConstBytes(dst_ptr, 0, data_bytes, dst_flags);
                            break :payload;
                        }
                        if (self.mapScalarType(elem_ty)) |sty| {
                            const zero_v = if (sty.isFloat())
                                try self.func.addFconst(self.gpa, self.cur_bb, sty, 0)
                            else
                                try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                            try self.emitArraySplatLoop(dst_ptr, elem_ty, elem_size, data_bytes, .{ .scalar = zero_v }, dst_flags, false);
                            break :payload;
                        }
                        return self.fail("gpu_splat_undef");
                    } else {
                        break :payload;
                    }
                }
            }

            // Step 2: Small arrays (`<= 16` elems and `<= 128B`) ALWAYS emit element-typed stores
            // so `mem2reg`/SROA promotes `[4]f32{ 0, ... }`, `[4]u32{ 0, ... }`, and `[1]u8{ c }`
            // cleanly on both CPU and GPU without store-to-load stalls or `rep stosb`.
            if (is_small) {
                if (elem_ref.toInterned()) |op_ip| {
                    if (self.mapScalarType(elem_ty) == null and self.isSupportedMemType(elem_ty)) {
                        for (0..@intCast(arr_len)) |idx| {
                            try self.storeInternedConstInto(dst_ptr, @as(u64, idx) * elem_size, op_ip, dst_flags, is_safe);
                        }
                        break :payload;
                    }
                }
                const elem_val = try self.lowerRef(elem_ref);
                for (0..@intCast(arr_len)) |idx| {
                    const off: u64 = @as(u64, idx) * elem_size;
                    try self.emitStoreVal(dst_ptr, @intCast(off), elem_ty, elem_val, subFlags(dst_flags, off), is_safe);
                }
                break :payload;
            }

            // Step 3: Large arrays (`arr_len > 16` or `data_bytes > 128`):
            // Fast path A (CPU only — GPU backends have no `.memset`): uniform-byte compile-time
            // constant -> single `emitFillConstBytes` (`.memset` / `rep stosb`).
            if (!self.is_spirv_kernel) {
                if (elem_ref.toInterned()) |op_ip| {
                    if (self.uniformSplatByte(op_ip, 0, is_safe)) |b| {
                        try self.emitFillConstBytes(dst_ptr, b, data_bytes, dst_flags);
                        break :payload;
                    }
                }
            }

            // Fast path B: runtime scalar `.undef`, uniform `.iconst`, `+0.0` `.fconst`, or
            // 1-byte scalar (`u8`/`i8`/`bool`) -> single `emitFillConstBytes` / `.memset` (CPU).
            const elem_val = try self.lowerRef(elem_ref);
            if (elem_val == .scalar) {
                const elem_id = elem_val.scalar;
                const elem_inst = self.func.instConst(elem_id);
                if (elem_inst.op == .undef) {
                    if (is_safe) {
                        if (!self.is_spirv_kernel) {
                            try self.emitFillConstBytes(dst_ptr, 0xaa, data_bytes, dst_flags);
                            break :payload;
                        }
                    } else if (dst_flags.is_volatile) {
                        if (!self.is_spirv_kernel) {
                            try self.emitFillConstBytes(dst_ptr, 0, data_bytes, dst_flags);
                            break :payload;
                        }
                    } else {
                        break :payload;
                    }
                }
                if (!self.is_spirv_kernel) {
                    if (elem_inst.op == .iconst and elem_size >= 1 and elem_size <= 8) {
                        if (uniformBytesOfU64(elem_inst.data.imm64, elem_size)) |b| {
                            try self.emitFillConstBytes(dst_ptr, b, data_bytes, dst_flags);
                            break :payload;
                        }
                    }
                    if (elem_inst.op == .fconst and elem_inst.data.imm64 == 0 and
                        (elem_inst.ty == .f32 or elem_inst.ty == .f64) and
                        (elem_size == 4 or elem_size == 8))
                    {
                        try self.emitFillConstBytes(dst_ptr, 0, data_bytes, dst_flags);
                        break :payload;
                    }
                    if (elem_size == 1 and elem_inst.op != .undef and (elem_inst.ty == .i8 or elem_inst.ty == .i1)) {
                        const byte_id = if (elem_inst.ty == .i8)
                            elem_id
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = elem_id } });
                        const len_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), data_bytes);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .memset, .void, .{
                            .mem_op = .{ .dst = dst_ptr, .src_or_byte = byte_id, .len = len_c, .flags = dst_flags },
                        });
                        break :payload;
                    }
                }
            }

            // Step 4: General large non-uniform runtime array (or large GPU array): compact
            // counted loop filling `dst_ptr[0..data_bytes)` in steps of `elem_size`.
            try self.emitArraySplatLoop(dst_ptr, elem_ty, elem_size, data_bytes, elem_val, dst_flags, is_safe);
        }

        if (arr_ty.sentinel(zcu)) |sent| {
            if (elem_ty.hasRuntimeBits(zcu)) {
                try self.storeInternedConstInto(dst_ptr, data_bytes, sent.toIntern(), dst_flags, is_safe);
            }
        }
    }

    fn lowerUnionInit(self: *LowerCtx, u_ty: Type, field_idx: u32, init_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const zcu = self.zcu;
        if (u_ty.containerLayout(zcu) == .@"packed") return self.fail("union_init_packed");
        const layout = u_ty.unionGetLayout(zcu);
        const slot_ptr = try self.allocSlotForType(u_ty);
        const al = u_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const flags = memFlagsForAlign(al, false);

        const init_ty = self.air.typeOf(init_ref, self.ip);
        if (init_ty.hasRuntimeBits(zcu)) {
            const pay_off = layout.payloadOffset();
            if (pay_off > std.math.maxInt(i32)) return self.fail("uinit_pay_off");
            const iv = try self.lowerRef(init_ref);
            try self.emitStoreVal(slot_ptr, @intCast(pay_off), init_ty, iv, subFlags(flags, pay_off), false);
        }

        if (layout.tag_size > 0) {
            // Use `unionTagTypeRuntime` so untagged unions with a Debug/ReleaseSafe safety tag
            // also initialize their runtime tag slot.
            const tag_ty = u_ty.unionTagTypeRuntime(zcu) orelse return self.fail("uinit_notag");
            const tag_val = try self.pt.enumValueFieldIndex(tag_ty, field_idx);
            const tag_off = layout.tagOffset();
            try self.storeInternedConstInto(slot_ptr, tag_off, tag_val.toIntern(), flags, false);
        }

        return .{ .mem = .{ .ptr = slot_ptr, .ty = u_ty } };
    }

    /// Lower AIR `.memcpy` or `.memmove` to IR `.memcpy`/`.memmove`.
    /// Fixed-length `.memcpy` uses `emitCopyBytes` for inline chunked loads/stores;
    /// `.memmove` always emits IR `.memmove` so overlapping ranges stay direction-safe.
    fn lowerMemcopy(self: *LowerCtx, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref, is_memmove: bool) LowerError!void {
        const zcu = self.zcu;
        const ip = self.ip;
        const dst_ty = self.air.typeOf(lhs_ref, ip);
        const src_ty = self.air.typeOf(rhs_ref, ip);
        if (dst_ty.zigTypeTag(zcu) != .pointer) {
            return self.fail(if (is_memmove) "memmove_dst_ptr" else "memcpy_dst_ptr");
        }
        if (src_ty.zigTypeTag(zcu) != .pointer) {
            return self.fail(if (is_memmove) "memmove_src_ptr" else "memcpy_src_ptr");
        }
        const elem_ty: Type = switch (dst_ty.ptrSize(zcu)) {
            .slice => dst_ty.childType(zcu),
            .one => blk: {
                const arr_ty = dst_ty.childType(zcu);
                if (arr_ty.zigTypeTag(zcu) != .array) {
                    return self.fail(if (is_memmove) "memmove_dst_ptr" else "memcpy_dst_ptr");
                }
                break :blk arr_ty.childType(zcu);
            },
            else => return self.fail(if (is_memmove) "memmove_dst_ptr" else "memcpy_dst_ptr"),
        };
        const elem_size = elem_ty.abiSize(zcu);
        if (elem_size == 0) return;

        const dst_ptr: InstId, const count_opt: ?InstId, const const_count: ?u64 = switch (dst_ty.ptrSize(zcu)) {
            .slice => blk: {
                const sl = try self.lowerRef(lhs_ref);
                if (sl != .slice) return self.fail(if (is_memmove) "memmove_dst_sl" else "memcpy_dst_sl");
                break :blk .{ sl.slice.ptr, sl.slice.len, null };
            },
            .one => .{ try self.lowerScalarRef(lhs_ref), null, dst_ty.childType(zcu).arrayLen(zcu) },
            else => unreachable,
        };
        const src_ptr: InstId = switch (src_ty.ptrSize(zcu)) {
            .slice => blk: {
                const sl = try self.lowerRef(rhs_ref);
                if (sl != .slice) return self.fail(if (is_memmove) "memmove_src_sl" else "memcpy_src_sl");
                break :blk sl.slice.ptr;
            },
            else => try self.lowerScalarRef(rhs_ref),
        };

        const dst_flags = try self.memFlagsForPtr(dst_ty);
        const src_flags = try self.memFlagsForPtr(src_ty);
        if (dst_flags.is_atomic or src_flags.is_atomic) {
            return self.fail(if (is_memmove) "memmove_atomic" else "memcpy_atomic");
        }
        const op: ir.Opcode = if (is_memmove) .memmove else .memcpy;
        const flags = memFlagsForAlign(@min(dst_flags.alignment(), src_flags.alignment()), dst_flags.is_volatile or src_flags.is_volatile);
        if (const_count) |n| {
            const total = std.math.mul(u64, n, elem_size) catch {
                return self.fail(if (is_memmove) "memmove_const_ovf" else "memcpy_const_ovf");
            };
            if (total == 0) return;
            if (self.target.ptr_bits == 32 and total > std.math.maxInt(u32)) {
                return self.fail(if (is_memmove) "memmove_len32" else "memcpy_len32");
            }
            if (!is_memmove) {
                try self.emitCopyBytes(dst_ptr, src_ptr, total, dst_flags, src_flags);
                return;
            }
            const len_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), total);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, op, .void, .{
                .mem_op = .{
                    .dst = dst_ptr,
                    .src_or_byte = src_ptr,
                    .len = len_c,
                    .flags = flags,
                },
            });
            return;
        }
        const byte_len = try self.emitScaledIndex(count_opt.?, elem_size);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, op, .void, .{
            .mem_op = .{
                .dst = dst_ptr,
                .src_or_byte = src_ptr,
                .len = byte_len,
                .flags = flags,
            },
        });
    }

    fn lowerMemset(self: *LowerCtx, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref, is_safe: bool) LowerError!void {
        const zcu = self.zcu;
        const ip = self.ip;
        const dst_ty = self.air.typeOf(lhs_ref, ip);
        const elem_ty = self.air.typeOf(rhs_ref, ip);
        const elem_size = elem_ty.abiSize(zcu);
        if (elem_size == 0) return;

        const is_undef = if (rhs_ref.toInterned()) |rip| Value.fromInterned(rip).isUndef(zcu) else false;
        if (is_undef and !is_safe) return;

        const dst_ptr: InstId, const count_opt: ?InstId, const const_count: ?u64 = switch (dst_ty.ptrSize(zcu)) {
            .slice => blk: {
                const sl = try self.lowerRef(lhs_ref);
                if (sl != .slice) return self.fail("memset_dst_sl");
                break :blk .{ sl.slice.ptr, sl.slice.len, null };
            },
            .one => .{ try self.lowerScalarRef(lhs_ref), null, dst_ty.childType(zcu).arrayLen(zcu) },
            else => return self.fail("memset_dst_ptr"),
        };
        const dst_flags = try self.memFlagsForPtr(dst_ty);

        if (is_undef and is_safe) {
            if (const_count) |n| {
                const total = std.math.mul(u64, n, elem_size) catch return self.fail("memset_ovf");
                try self.emitFillConstBytes(dst_ptr, 0xaa, total, dst_flags);
                return;
            }
            const byte_len = try self.emitScaledIndex(count_opt.?, elem_size);
            const poison = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 0xaa);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .memset, .void, .{
                .mem_op = .{ .dst = dst_ptr, .src_or_byte = poison, .len = byte_len, .flags = dst_flags },
            });
            return;
        }

        if (elem_size == 1) {
            const raw_byte = try self.lowerScalarRef(rhs_ref);
            const byte_val = if (self.func.instConst(raw_byte).ty == .i8)
                raw_byte
            else if (self.func.instConst(raw_byte).ty == .i1)
                try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = raw_byte } })
            else
                return self.fail("memset_byte_ty");
            const len_id = if (const_count) |n|
                try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), n)
            else
                count_opt.?;
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .memset, .void, .{
                .mem_op = .{ .dst = dst_ptr, .src_or_byte = byte_val, .len = len_id, .flags = dst_flags },
            });
            return;
        }

        // Multi-byte element memset: emit a small counted loop storing `elem_val`!
        const elem_val = try self.lowerRef(rhs_ref);
        const total_count = if (const_count) |n|
            try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), n)
        else
            count_opt.?;
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
        const one = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 1);
        const hdr_bb = try self.func.addBlock(self.gpa);
        const body_bb = try self.func.addBlock(self.gpa);
        const exit_bb = try self.func.addBlock(self.gpa);
        const idx_p = try self.func.addBlockParam(self.gpa, hdr_bb, self.ptrIntTy());

        _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{zero});

        self.cur_bb = hdr_bb;
        const cond = try self.func.appendInst(self.gpa, hdr_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .ult, .a = idx_p, .b = total_count },
        });
        _ = try self.func.addBrIf(self.gpa, hdr_bb, cond, body_bb, &.{}, exit_bb, &.{});

        self.cur_bb = body_bb;
        const scaled = try self.emitScaledIndex(idx_p, elem_size);
        const ep = try self.func.appendInst(self.gpa, body_bb, .ptr_add, .ptr, .{
            .bin = .{ .a = dst_ptr, .b = scaled },
        });
        const stride_align: u64 = @as(u64, 1) << @intCast(@ctz(elem_size));
        try self.emitStoreVal(ep, 0, elem_ty, elem_val, memFlagsForAlign(@min(dst_flags.alignment(), stride_align), dst_flags.is_volatile), is_safe);
        const next_idx = try self.func.appendInst(self.gpa, body_bb, .add, self.ptrIntTy(), .{
            .bin = .{ .a = idx_p, .b = one },
        });
        _ = try self.func.addJmp(self.gpa, body_bb, hdr_bb, &.{next_idx});

        self.cur_bb = exit_bb;
    }

    fn lowerIntCastOrTrunc(self: *LowerCtx, src_ty: Type, dst_ty: Type, op_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const zcu = self.zcu;
        // Vector-to-vector integer cast / truncate (e.g., `@Vector(8, u16) -> @Vector(8, u8)`).
        // Lower lane-by-lane through stack slots so SROA eliminates the temporary when non-escaping
        // and non-128-bit result vectors (like `@Vector(8, u8)`) stay supported.
        if (src_ty.isVector(zcu) and dst_ty.isVector(zcu)) {
            const len = src_ty.vectorLen(zcu);
            if (len == 0 or len > 64 or len != dst_ty.vectorLen(zcu)) return self.fail("icast_vec_len");
            if (self.isBoolOrU1Vec(src_ty)) |blen| {
                const src_val = try self.lowerRef(op_ref);
                const bits = try self.vecBoolToBits(src_val, blen);
                if (self.isBoolOrU1Vec(dst_ty) != null) {
                    return .{ .vec_bits = .{ .bits = bits, .len = blen } };
                }
                if (self.packedIntVecInfo(dst_ty)) |pv| {
                    const dst_ptr = try self.allocSlotForType(dst_ty);
                    const dst_align = dst_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    const one64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
                    var acc = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    for (0..len) |i| {
                        const shifted = if (i == 0) bits else blk: {
                            const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, i);
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = bits, .b = sh } });
                        };
                        const bit = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = one64 } });
                        const bit_off: u64 = @as(u64, i) * pv.elem_bits;
                        const placed = if (bit_off == 0) bit else blk: {
                            const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = bit, .b = sh } });
                        };
                        acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = placed } });
                    }
                    const out_val = if (pv.store_sty == .i64) acc else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, pv.store_sty, .{ .un = .{ .a = acc } });
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = dst_ptr, .val = out_val, .off = 0, .flags = memFlagsForAlign(dst_align, false) },
                    });
                    return .{ .mem = .{ .ptr = dst_ptr, .ty = dst_ty } };
                }
                const dst_elem_ty = dst_ty.childType(zcu);
                const dst_elem_sty = self.mapScalarType(dst_elem_ty) orelse return self.fail("icast_vec_dst");
                if (!dst_elem_sty.isInt() or dst_elem_sty == .i1) return self.fail("icast_vec_dst");
                const dst_elem_size = dst_elem_ty.abiSize(zcu);
                if (dst_elem_size == 0 or dst_elem_size * 8 != dst_elem_ty.bitSize(zcu) or dst_elem_size * len > dst_ty.abiSize(zcu)) return self.fail("icast_vec_stride");
                const dst_ptr = try self.allocSlotForType(dst_ty);
                const dst_align = dst_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const base_flags = memFlagsForAlign(dst_align, false);
                const one64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
                for (0..len) |i| {
                    const shifted = if (i == 0) bits else blk: {
                        const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, i);
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = bits, .b = sh } });
                    };
                    const bit = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = one64 } });
                    const val_s = if (dst_elem_sty == .i64) bit else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_elem_sty, .{ .un = .{ .a = bit } });
                    const off: u64 = @as(u64, i) * dst_elem_size;
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = dst_ptr, .val = val_s, .off = @intCast(off), .flags = subFlags(base_flags, off) },
                    });
                }
                if (self.mapScalarType(dst_ty) == null) {
                    return .{ .mem = .{ .ptr = dst_ptr, .ty = dst_ty } };
                }
                return self.emitLoadVal(dst_ptr, 0, dst_ty, base_flags);
            }
            const src_elem_ty = src_ty.childType(zcu);
            const dst_elem_ty = dst_ty.childType(zcu);
            const src_elem_sty = self.mapScalarType(src_elem_ty) orelse return self.fail("icast_vec_src");
            const dst_elem_sty = self.mapScalarType(dst_elem_ty) orelse return self.fail("icast_vec_dst");
            if (!src_elem_sty.isInt() or !dst_elem_sty.isInt()) return self.fail("icast_vec_nonint");
            if (src_elem_sty == .i1 or dst_elem_sty == .i1) return self.fail("icast_vec_i1");
            const src_pv = self.packedIntVecInfo(src_ty);
            const src_elem_size = src_elem_ty.abiSize(zcu);
            if (src_pv == null and (src_elem_size == 0 or src_elem_size * 8 != src_elem_ty.bitSize(zcu) or src_elem_size * len > src_ty.abiSize(zcu))) return self.fail("icast_vec_stride");

            const dst_pv = self.packedIntVecInfo(dst_ty);
            const dst_elem_size = dst_elem_ty.abiSize(zcu);
            if (dst_pv == null and (dst_elem_size == 0 or dst_elem_size * 8 != dst_elem_ty.bitSize(zcu) or dst_elem_size * len > dst_ty.abiSize(zcu))) return self.fail("icast_vec_stride");

            const src_val = try self.lowerRef(op_ref);
            const src_ptr = try self.ensureMemPtr(src_val, src_ty);
            const src_elem_align = src_elem_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const src_align = @min(src_ty.abiAlignment(zcu).toByteUnits() orelse 1, src_elem_align);
            const src_bits = src_elem_sty.bitSize(self.target);
            const dst_bits = dst_elem_sty.bitSize(self.target);
            const src_signed = self.isSignedIntType(src_elem_ty);

            // If the source vector is bit-packed, load the backing integer once and unpack per lane.
            const src_packed64: InstId, const src_packed_mask_c: InstId = if (src_pv) |spv| blk: {
                const raw = try self.func.appendInst(self.gpa, self.cur_bb, .load, spv.store_sty, .{
                    .load = .{ .ptr = src_ptr, .off = 0, .flags = memFlagsForAlign(src_ty.abiAlignment(zcu).toByteUnits() orelse 1, false) },
                });
                const raw64 = if (spv.store_sty == .i64) raw else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw } });
                const smask: u64 = (@as(u64, 1) << @intCast(spv.elem_bits)) - 1;
                const smask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, smask);
                break :blk .{ raw64, smask_c };
            } else .{ .none, .none };

            if (dst_pv) |pv| {
                const dst_ptr = try self.allocSlotForType(dst_ty);
                const dst_align = dst_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const lane_mask: u64 = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
                const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
                var acc = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                const src_elem_bytes: i32 = @intCast(src_elem_size);
                for (0..len) |i| {
                    const a64: InstId = if (src_pv) |spv| blk: {
                        const bit_off: u64 = @as(u64, i) * spv.elem_bits;
                        const shifted = if (bit_off == 0) src_packed64 else shblk: {
                            const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                            break :shblk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = src_packed64, .b = sh } });
                        };
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = src_packed_mask_c } });
                    } else blk: {
                        const idx: i32 = @intCast(i);
                        const raw_elem = try self.emitLoadVal(src_ptr, idx * src_elem_bytes, src_elem_ty, memFlagsForAlign(src_align, false));
                        const raw_id = if (raw_elem == .scalar) raw_elem.scalar else return self.fail("icast_vec_load");
                        const a = try self.canonOddIfNeeded(raw_id, src_elem_ty, src_elem_sty);
                        break :blk if (src_elem_sty == .i64) a else try self.func.appendInst(self.gpa, self.cur_bb, if (src_signed) .sext else .zext, .i64, .{ .un = .{ .a = a } });
                    };
                    const masked = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = a64, .b = mask_c } });
                    const bit_off: u64 = @as(u64, i) * pv.elem_bits;
                    const placed = if (bit_off == 0) masked else blk: {
                        const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = masked, .b = sh } });
                    };
                    acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = placed } });
                }
                const out_val = if (pv.store_sty == .i64) acc else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, pv.store_sty, .{ .un = .{ .a = acc } });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = out_val, .off = 0, .flags = memFlagsForAlign(dst_align, false) },
                });
                return .{ .mem = .{ .ptr = dst_ptr, .ty = dst_ty } };
            }

            const dst_elem_align = dst_elem_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const dst_align = @max(dst_ty.abiAlignment(zcu).toByteUnits() orelse 1, dst_elem_align);
            const dst_size = dst_ty.abiSize(zcu);
            const dst_slot = try self.func.addSlot(self.gpa, .{ .size = @intCast(dst_size), .alignment = @intCast(dst_align) });
            const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .stack_addr, .ptr, .{
                .slot_off = .{ .slot = dst_slot, .off = 0 },
            });
            const src_elem_bytes: i32 = @intCast(src_elem_size);
            const dst_elem_bytes: i32 = @intCast(dst_elem_size);
            for (0..len) |i| {
                const idx: i32 = @intCast(i);
                const a: InstId = if (src_pv) |spv| blk: {
                    const bit_off: u64 = @as(u64, i) * spv.elem_bits;
                    const shifted = if (bit_off == 0) src_packed64 else shblk: {
                        const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                        break :shblk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = src_packed64, .b = sh } });
                    };
                    const lane64 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = src_packed_mask_c } });
                    break :blk if (src_elem_sty == .i64) lane64 else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, src_elem_sty, .{ .un = .{ .a = lane64 } });
                } else blk: {
                    const raw_elem = try self.emitLoadVal(src_ptr, idx * src_elem_bytes, src_elem_ty, memFlagsForAlign(src_align, false));
                    const raw_id = if (raw_elem == .scalar) raw_elem.scalar else return self.fail("icast_vec_load");
                    break :blk try self.canonOddIfNeeded(raw_id, src_elem_ty, src_elem_sty);
                };
                var res = if (src_bits == dst_bits)
                    a
                else if (src_bits < dst_bits) blk: {
                    const op: ir.Opcode = if (src_signed) .sext else .zext;
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, op, dst_elem_sty, .{ .un = .{ .a = a } });
                } else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_elem_sty, .{ .un = .{ .a = a } });
                res = try self.canonOddIfNeeded(res, dst_elem_ty, dst_elem_sty);
                try self.emitStoreVal(dst_ptr, idx * dst_elem_bytes, dst_elem_ty, .{ .scalar = res }, memFlagsForAlign(dst_elem_align, false), false);
            }
            if (self.mapScalarType(dst_ty) == null) {
                return .{ .mem = .{ .ptr = dst_ptr, .ty = dst_ty } };
            }
            return self.emitLoadVal(dst_ptr, 0, dst_ty, memFlagsForAlign(dst_align, false));
        }

        // 128-bit / 96-bit conversions
        const src_pair_bits = self.pairIntBits(src_ty);
        const dst_pair_bits = self.pairIntBits(dst_ty);
        const src_128 = src_pair_bits != null;
        const dst_128 = dst_pair_bits != null;
        if (src_128 and dst_128) {
            if (dst_pair_bits.? < 128) {
                const p = try self.lowerPair128Ref(op_ref);
                const hi = try self.canonPairHi(p.hi, dst_pair_bits.?, self.isSignedIntType(dst_ty));
                return .{ .pair128 = .{ .lo = p.lo, .hi = hi } };
            }
            return self.lowerRef(op_ref);
        }
        if (src_128) {
            const p = try self.lowerPair128Ref(op_ref);
            const dst_sty = self.mapScalarType(dst_ty) orelse return self.fail("trunc128_dst");
            if (!dst_sty.isInt()) return self.fail("trunc128_nonint");
            var res = if (dst_sty == .i64)
                p.lo
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = p.lo } });
            res = try self.canonOddIfNeeded(res, dst_ty, dst_sty);
            return .{ .scalar = res };
        }
        if (dst_128) {
            const src_sty = self.mapScalarType(src_ty) orelse return self.fail("widen128_src");
            if (!src_sty.isInt()) return self.fail("widen128_nonint");
            const raw_a = try self.lowerScalarRef(op_ref);
            const a = try self.canonOddIfNeeded(raw_a, src_ty, src_sty);
            const signed = self.isSignedIntType(src_ty);
            const lo = if (src_sty == .i64)
                a
            else
                try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = a } });
            const hi = if (signed) blk: {
                const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = lo, .b = c63 } });
            } else try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }

        const src_sty = self.mapScalarType(src_ty) orelse return self.fail("icast_src");
        const dst_sty = self.mapScalarType(dst_ty) orelse return self.fail("icast_dst");
        if (!src_sty.isInt() or !dst_sty.isInt()) return self.fail("icast_nonint");
        const raw_a = try self.lowerScalarRef(op_ref);
        const a = try self.canonOddIfNeeded(raw_a, src_ty, src_sty);
        const src_bits = src_sty.bitSize(self.target);
        const dst_bits = dst_sty.bitSize(self.target);
        var res = if (src_bits == dst_bits)
            a
        else if (src_bits < dst_bits) blk: {
            const op: ir.Opcode = if (self.isSignedIntType(src_ty)) .sext else .zext;
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = a } });
        } else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = a } });
        res = try self.canonOddIfNeeded(res, dst_ty, dst_sty);
        return .{ .scalar = res };
    }

    fn lowerBitCast(self: *LowerCtx, src_ty: Type, dst_ty: Type, op_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const zcu = self.zcu;
        if (!dst_ty.hasRuntimeBits(zcu)) return .void;

        const src_sty_opt = self.mapScalarType(src_ty);
        const dst_sty_opt = self.mapScalarType(dst_ty);
        if (src_sty_opt != null and dst_sty_opt != null) {
            const src_sty = src_sty_opt.?;
            const dst_sty = dst_sty_opt.?;
            const a = try self.lowerScalarRef(op_ref);
            if (src_sty == dst_sty) {
                const res = if (dst_sty.isInt()) try self.canonOddIfNeeded(a, dst_ty, dst_sty) else a;
                return .{ .scalar = res };
            } else if (src_sty == .ptr and dst_sty.isInt() and dst_sty.bitSize(self.target) == self.target.ptr_bits) {
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, dst_sty, .{ .un = .{ .a = a } });
                return .{ .scalar = id };
            } else if (src_sty.isInt() and dst_sty == .ptr and src_sty.bitSize(self.target) == self.target.ptr_bits) {
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = a } });
                return .{ .scalar = id };
            } else if (src_sty == .i8 and dst_sty == .i1 and
                src_ty.bitSize(zcu) == 1 and dst_ty.bitSize(zcu) == 1)
            {
                // Signed `i1` (`.i8` sign-extended) -> unsigned `u1`/`bool`/`enum(u1)`/1b packed (`.i1`):
                // truncate directly to bit 0 so upper sign bits never leak into `.i1`.
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i1, .{ .un = .{ .a = a } });
                return .{ .scalar = id };
            } else if (src_sty == .i1 and dst_sty == .i8 and
                src_ty.bitSize(zcu) == 1 and dst_ty.bitSize(zcu) == 1)
            {
                // Unsigned `u1`/`bool`/`enum(u1)`/1b packed (`.i1`) -> signed `i1` (`.i8` sign-extended):
                // zero-extend to `.i8` and canonicalize via `(x << 7) >>s 7` without a stack slot.
                const ext = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = a } });
                return .{ .scalar = try self.canonOddIfNeeded(ext, dst_ty, .i8) };
            } else if (src_sty != .ptr and dst_sty != .ptr and
                src_sty.bitSize(self.target) == dst_sty.bitSize(self.target))
            {
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .bitcast, dst_sty, .{ .un = .{ .a = a } });
                return .{ .scalar = id };
            }
        }

        // `@as(u16/u32, @bitCast(bool_vec16/32))` from `cmp_vector` -> `vmovemask`!
        // Bitcast `@Vector(N, bool)` / `@Vector(N, u1)` <-> `@Vector(N, u1)` / `@Vector(N, bool)` or `uN`.
        if (self.isBoolOrU1Vec(src_ty)) |src_blen| {
            const src_val = try self.lowerRef(op_ref);
            if (self.isBoolOrU1Vec(dst_ty)) |dst_blen| {
                if (src_blen == dst_blen) {
                    const bits = try self.vecBoolToBits(src_val, src_blen);
                    return .{ .vec_bits = .{ .bits = bits, .len = dst_blen } };
                }
            }
            if (dst_ty.zigTypeTag(zcu) == .int and dst_ty.intInfo(zcu).bits == src_blen) {
                if (src_val == .vec_mask and src_val.vec_mask.elem == .i8) {
                    const vm = src_val.vec_mask;
                    var bits = try self.func.appendInst(self.gpa, self.cur_bb, .vmovemask, .i32, .{
                        .un = .{ .a = vm.mask },
                    });
                    if (vm.inverted) {
                        const full_mask: u64 = if (vm.sty == .v256) 0xFFFF_FFFF else 0xFFFF;
                        const fm = try self.func.addIconst(self.gpa, self.cur_bb, .i32, full_mask);
                        bits = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i32, .{
                            .bin = .{ .a = bits, .b = fm },
                        });
                    }
                    const dst_sty = self.mapScalarType(dst_ty) orelse return self.fail("bitcast_ty");
                    if (dst_sty != .i32) {
                        bits = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{
                            .un = .{ .a = bits },
                        });
                    }
                    return .{ .scalar = bits };
                }
                if (src_val == .vec_bits) {
                    const dst_sty = self.mapScalarType(dst_ty) orelse return self.fail("bitcast_ty");
                    var bits = src_val.vec_bits.bits;
                    if (dst_sty != .i64) {
                        bits = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{
                            .un = .{ .a = bits },
                        });
                    }
                    return .{ .scalar = try self.canonOddIfNeeded(bits, dst_ty, dst_sty) };
                }
            }
        }

        // General same-ABI-size bitcast via stack slot (M5 SROA eliminates the slot when non-escaping!).
        // Supported non-bool SIMD vectors (`mapVectorType != null`) have identical memory layout to `[N]T`.
        const src_size = src_ty.abiSize(zcu);
        const dst_size = dst_ty.abiSize(zcu);
        const max_alloc = self.maxStackAllocSize();
        const src_vec_ok = !src_ty.isVector(zcu) or self.mapVectorType(src_ty) != null or self.wideIntVecInfo(src_ty) != null or self.packedIntVecInfo(src_ty) != null;
        const dst_vec_ok = !dst_ty.isVector(zcu) or self.mapVectorType(dst_ty) != null or self.wideIntVecInfo(dst_ty) != null or self.packedIntVecInfo(dst_ty) != null;
        if (src_size == dst_size and src_size > 0 and src_size <= max_alloc and src_vec_ok and dst_vec_ok) {
            const src_val = try self.lowerRef(op_ref);
            const ptr = try self.ensureMemPtr(src_val, src_ty);
            const al = @min(src_ty.abiAlignment(zcu).toByteUnits() orelse 1, dst_ty.abiAlignment(zcu).toByteUnits() orelse 1);
            const loaded = try self.emitLoadVal(ptr, 0, dst_ty, memFlagsForAlign(al, false));
            if (loaded == .scalar) {
                if (self.mapScalarType(dst_ty)) |dst_sty| {
                    if (dst_sty.isInt()) {
                        return .{ .scalar = try self.canonOddIfNeeded(loaded.scalar, dst_ty, dst_sty) };
                    }
                }
            }
            return loaded;
        }

        // Same-bit-width bitcast where `abiSize` differs due to ABI rounding on non-power-of-two
        // byte-sized types (e.g. `[3]u8` <-> `u24`, `[5]u8` <-> `u40`, `[3]u32` <-> `u96`/`i96`,
        // `[10]u8` <-> `f80`). On little-endian targets, copy through a zero-padded slot of size
        // `@max(src_size, dst_size)` so trailing padding bytes are never read out of bounds or
        // leaked into upper bits.
        if (self.target.endian == .little and src_size != dst_size and
            src_size > 0 and dst_size > 0 and src_size <= max_alloc and dst_size <= max_alloc and
            src_vec_ok and dst_vec_ok and
            self.canBitCastMemType(src_ty) and self.canBitCastMemType(dst_ty) and
            src_ty.bitSize(zcu) == dst_ty.bitSize(zcu))
        {
            const src_align = src_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const dst_align = dst_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const slot_align = @max(src_align, dst_align);
            const max_align: u64 = if (self.isAarch64()) 32768 else if (self.mapVectorType(src_ty) != null or self.mapVectorType(dst_ty) != null or self.wideIntVecInfo(src_ty) != null or self.wideIntVecInfo(dst_ty) != null) 32 else 16;
            if (slot_align > max_align) return self.fail("slot_align_gt16");

            const slot_size = @max(src_size, dst_size);
            const slot_ptr = try self.allocTempSlot(slot_size, slot_align);
            const slot_flags = memFlagsForAlign(slot_align, false);
            if (dst_size > src_size) {
                try self.emitFillConstBytes(slot_ptr, 0, slot_size, slot_flags);
            }
            const src_val = try self.lowerRef(op_ref);
            try self.emitStoreVal(slot_ptr, 0, src_ty, src_val, slot_flags, false);
            const loaded = try self.emitLoadVal(slot_ptr, 0, dst_ty, slot_flags);
            if (loaded == .scalar) {
                if (self.mapScalarType(dst_ty)) |dst_sty| {
                    if (dst_sty.isInt()) {
                        return .{ .scalar = try self.canonOddIfNeeded(loaded.scalar, dst_ty, dst_sty) };
                    }
                }
            }
            return loaded;
        }

        return self.fail("bitcast_ty");
    }

    fn canBitCastMemType(self: *const LowerCtx, ty: Type) bool {
        return self.is128Int(ty) or self.isA64F128(ty) or self.isA64F80(ty) or self.isA64F16(ty) or
            self.mapScalarType(ty) != null or self.isSupportedMemType(ty) or self.wideIntVecInfo(ty) != null or self.packedIntVecInfo(ty) != null;
    }

    fn lowerArith128(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const a = try self.lowerPair128Ref(lhs_ref);
        const b = try self.lowerPair128Ref(rhs_ref);
        const pair_bits = self.pairIntBits(lhs_ty) orelse 128;
        const signed = self.isSignedIntType(lhs_ty);
        switch (tag) {
            .add, .add_wrap, .add_optimized => {
                const lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
                const carry1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ult, .a = lo, .b = a.lo },
                });
                const carry = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = carry1 } });
                const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
                const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
                const hi = try self.canonPairHi(raw_hi, pair_bits, signed);
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            },
            .sub, .sub_wrap, .sub_optimized => {
                const borrow1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ult, .a = a.lo, .b = b.lo },
                });
                const borrow = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = borrow1 } });
                const lo = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
                const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
                const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
                const hi = try self.canonPairHi(raw_hi, pair_bits, signed);
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            },
            .mul, .mul_wrap, .mul_optimized => {
                // lo = a.lo * b.lo
                // hi = mul_hi_u(a.lo, b.lo) + a.lo * b.hi + a.hi * b.lo
                // (When a.hi == 0 and b.hi == 0, GVN folds cross-terms away leaving just mul + mul_hi_u!)
                const lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
                var hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
                const a_hi_zero = self.func.instConst(a.hi).op == .iconst and self.func.instConst(a.hi).data.imm64 == 0;
                const b_hi_zero = self.func.instConst(b.hi).op == .iconst and self.func.instConst(b.hi).data.imm64 == 0;
                if (!b_hi_zero) {
                    const t1 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a.lo, .b = b.hi } });
                    hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi, .b = t1 } });
                }
                if (!a_hi_zero) {
                    const t2 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a.hi, .b = b.lo } });
                    hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi, .b = t2 } });
                }
                hi = try self.canonPairHi(hi, pair_bits, signed);
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            },
            else => unreachable,
        }
    }

    /// Lowers division and remainder AIR ops (`div_trunc`, `div_exact`, `div_floor`,
    /// `div_ceil`, `rem`, `mod`, plus their `*_optimized` variants) for scalar ints,
    /// 96/128-bit integer pairs, and AArch64 floats (`f16`/`f32`/`f64`/`f80`/`f128`).
    /// Scalar ints delegate to `ir.Func.emitScalarDivMod`; 96/128-bit integer pairs with
    /// a positive `u32` constant divisor delegate to `ir.Func.emitPairDivModConstU32`
    /// (handling `Io.Threaded.timestampToPosix` / `sleepNanosleep` division by
    /// `std.time.ns_per_s` with zero libcalls); AArch64 `f16` widens through `f32`
    /// (exact for `fmodf` and matching `Select.zig` on non-FP16 targets), while
    /// `f80`/`f128` lower to `compiler_rt` soft/hard-ABI libcalls.
    fn lowerDivMod(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const ty = self.air.typeOf(lhs_ref, self.ip);
        const kind: ir.DivModKind = switch (tag) {
            .div_trunc, .div_trunc_optimized, .div_exact, .div_exact_optimized => .trunc,
            .rem, .rem_optimized => .rem,
            .div_floor, .div_floor_optimized => .floor,
            .div_ceil, .div_ceil_optimized => .ceil,
            .mod, .mod_optimized => .mod,
            else => unreachable,
        };
        const fail_reason: []const u8 = switch (tag) {
            .div_floor, .div_floor_optimized => "div_floor",
            .div_ceil, .div_ceil_optimized => "div_ceil",
            .mod, .mod_optimized => "mod",
            else => "div_ty",
        };
        if (self.pairIntBits(ty)) |bits| {
            const d_opt: ?u32 = if (bits == 96 or bits == 128) blk: {
                const rip = rhs_ref.toInterned() orelse break :blk null;
                const val = Value.fromInterned(rip);
                if (val.isUndef(self.zcu)) break :blk null;
                var space: Value.BigIntSpace = undefined;
                const bi_val = val.toBigInt(&space, self.zcu);
                if (!bi_val.positive) break :blk null;
                var bytes: [16]u8 = @splat(0);
                bi_val.writeTwosComplement(&bytes, .little);
                const lo_bits = std.mem.readInt(u64, bytes[0..8], .little);
                const hi_bits = std.mem.readInt(u64, bytes[8..16], .little);
                if (hi_bits != 0 or lo_bits == 0 or lo_bits > std.math.maxInt(u32)) break :blk null;
                break :blk @intCast(lo_bits);
            } else null;
            if (d_opt) |d| {
                const a = try self.lowerPair128Ref(lhs_ref);
                const signed = self.isSignedIntType(ty);
                const out = try self.func.emitPairDivModConstU32(self.gpa, self.cur_bb, a.lo, a.hi, bits, signed, kind, d);
                return .{ .pair128 = .{ .lo = out.lo, .hi = out.hi } };
            }
            if (self.isAarch64()) {
                const a = try self.lowerPair128Ref(lhs_ref);
                const b = try self.lowerPair128Ref(rhs_ref);
                const signed = self.isSignedIntType(ty);
                const is_be = self.target.endian == .big;
                // Canonicalize upper halves for 65..127-bit ints so stale high bits cannot
                // corrupt the 128-bit `__*divti3` / `__*modti3` libcall result.
                const a_hi = try self.canonPairHi(a.hi, bits, signed);
                const b_hi = try self.canonPairHi(b.hi, bits, signed);
                const args = if (is_be)
                    [4]InstId{ a_hi, a.lo, b_hi, b.lo }
                else
                    [4]InstId{ a.lo, a_hi, b.lo, b_hi };
                const div_sym_name: [:0]const u8 = if (signed) "__divti3" else "__udivti3";
                const mod_sym_name: [:0]const u8 = if (signed) "__modti3" else "__umodti3";
                if (kind == .trunc or (kind == .floor and !signed)) {
                    const sym_id = try self.func.addExternSym(self.gpa, div_sym_name);
                    const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, &args);
                    const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                        .un = .{ .a = r0 },
                    });
                    return .{ .pair128 = .{ .lo = if (is_be) r1 else r0, .hi = if (is_be) r0 else r1 } };
                }
                if (kind == .floor or kind == .ceil) {
                    const div_sym_id = try self.func.addExternSym(self.gpa, div_sym_name);
                    const q0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, div_sym_id, 0, &args);
                    const q1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                        .un = .{ .a = q0 },
                    });
                    const q_lo = if (is_be) q1 else q0;
                    const q_hi = if (is_be) q0 else q1;
                    const mod_sym_id = try self.func.addExternSym(self.gpa, mod_sym_name);
                    const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, mod_sym_id, 0, &args);
                    const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                        .un = .{ .a = r0 },
                    });
                    const rem_lo = if (is_be) r1 else r0;
                    const rem_hi = if (is_be) r0 else r1;
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    const one = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
                    const r_any = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{
                        .bin = .{ .a = rem_lo, .b = rem_hi },
                    });
                    const r_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ne, .a = r_any, .b = zero },
                    });
                    const need_adj: InstId = if (signed) blk: {
                        const sign_diff = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{
                            .bin = .{ .a = rem_hi, .b = b_hi },
                        });
                        const sign_match = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = if (kind == .floor) .slt else .sge, .a = sign_diff, .b = zero },
                        });
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
                            .bin = .{ .a = r_nz, .b = sign_match },
                        });
                    } else r_nz;
                    const adj_lo, const adj_hi = if (kind == .floor) blk: {
                        // Signed floor adjustment: q = q - 1 (borrow from q_hi when q_lo == 0).
                        const d_lo = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{
                            .bin = .{ .a = q_lo, .b = one },
                        });
                        const borrow = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .eq, .a = q_lo, .b = zero },
                        });
                        const borrow_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{
                            .un = .{ .a = borrow },
                        });
                        const d_hi = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{
                            .bin = .{ .a = q_hi, .b = borrow_i64 },
                        });
                        break :blk .{ d_lo, d_hi };
                    } else blk: {
                        // Ceil adjustment: q = q + 1 (carry into q_hi when q_lo + 1 == 0).
                        const d_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{
                            .bin = .{ .a = q_lo, .b = one },
                        });
                        const carry = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .eq, .a = d_lo, .b = zero },
                        });
                        const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{
                            .un = .{ .a = carry },
                        });
                        const d_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{
                            .bin = .{ .a = q_hi, .b = carry_i64 },
                        });
                        break :blk .{ d_lo, d_hi };
                    };
                    const out_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                        .select = .{ .cond = need_adj, .t = adj_lo, .f = q_lo },
                    });
                    const out_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                        .select = .{ .cond = need_adj, .t = adj_hi, .f = q_hi },
                    });
                    return .{ .pair128 = .{ .lo = out_lo, .hi = out_hi } };
                }
                const sym_id = try self.func.addExternSym(self.gpa, mod_sym_name);
                const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, &args);
                const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                    .un = .{ .a = r0 },
                });
                const rem_lo = if (is_be) r1 else r0;
                const rem_hi = if (is_be) r0 else r1;
                if (kind == .mod and signed) {
                    // Convert truncated remainder `r` from `__modti3` into floored modulo:
                    // if `r != 0` and `r` has the opposite sign of `b`, return `r + b`.
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    const r_any = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{
                        .bin = .{ .a = rem_lo, .b = rem_hi },
                    });
                    const r_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ne, .a = r_any, .b = zero },
                    });
                    const sign_diff = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{
                        .bin = .{ .a = rem_hi, .b = b_hi },
                    });
                    const opp_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .slt, .a = sign_diff, .b = zero },
                    });
                    const need_adj = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
                        .bin = .{ .a = r_nz, .b = opp_sign },
                    });
                    const adj_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{
                        .bin = .{ .a = rem_lo, .b = b.lo },
                    });
                    const carry = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ult, .a = adj_lo, .b = rem_lo },
                    });
                    const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{
                        .un = .{ .a = carry },
                    });
                    const adj_hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{
                        .bin = .{ .a = rem_hi, .b = b_hi },
                    });
                    const adj_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{
                        .bin = .{ .a = adj_hi0, .b = carry_i64 },
                    });
                    const out_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                        .select = .{ .cond = need_adj, .t = adj_lo, .f = rem_lo },
                    });
                    const out_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                        .select = .{ .cond = need_adj, .t = adj_hi, .f = rem_hi },
                    });
                    return .{ .pair128 = .{ .lo = out_lo, .hi = out_hi } };
                }
                return .{ .pair128 = .{ .lo = rem_lo, .hi = rem_hi } };
            }
            return self.fail(fail_reason);
        }
        if (self.isAarch64()) {
            if (self.isA64F16(ty)) {
                const a_f32 = try self.emitF16ToF32(try self.lowerScalarRef(lhs_ref));
                const b_f32 = try self.emitF16ToF32(try self.lowerScalarRef(rhs_ref));
                const res_f32 = try self.emitA64FloatDivMod(tag, .f32, a_f32, b_f32);
                return .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
            }
            if (self.isA64F80(ty) or self.isA64F128(ty)) {
                const is_f80 = self.isA64F80(ty);
                const a_val = try self.lowerRef(lhs_ref);
                const b_val = try self.lowerRef(rhs_ref);
                if (a_val != .pair128 or b_val != .pair128) return self.fail(fail_reason);
                return switch (tag) {
                    .div_exact, .div_exact_optimized => self.emitA64SoftFloatBinLibcall(
                        if (is_f80) "__divxf3" else "__divtf3",
                        is_f80,
                        a_val.pair128,
                        b_val.pair128,
                    ),
                    .div_trunc, .div_trunc_optimized, .div_floor, .div_floor_optimized, .div_ceil, .div_ceil_optimized => blk: {
                        const q = try self.emitA64SoftFloatBinLibcall(
                            if (is_f80) "__divxf3" else "__divtf3",
                            is_f80,
                            a_val.pair128,
                            b_val.pair128,
                        );
                        const round_sym: [:0]const u8 = switch (tag) {
                            .div_trunc, .div_trunc_optimized => if (is_f80) "__truncx" else "truncf128",
                            .div_floor, .div_floor_optimized => if (is_f80) "__floorx" else "floorf128",
                            .div_ceil, .div_ceil_optimized => if (is_f80) "__ceilx" else "ceilf128",
                            else => unreachable,
                        };
                        break :blk try self.emitA64SoftFloatUnLibcall(round_sym, is_f80, q.pair128);
                    },
                    .rem, .rem_optimized => self.emitA64SoftFloatBinLibcall(
                        if (is_f80) "__fmodx" else "fmodf128",
                        is_f80,
                        a_val.pair128,
                        b_val.pair128,
                    ),
                    .mod, .mod_optimized => self.emitA64SoftFloatMod(is_f80, a_val.pair128, b_val.pair128),
                    else => unreachable,
                };
            }
        }
        const sty = self.mapScalarType(ty) orelse return self.fail(fail_reason);
        if (sty.isFloat()) {
            const a = try self.lowerScalarRef(lhs_ref);
            const b = try self.lowerScalarRef(rhs_ref);
            if (tag == .div_exact or tag == .div_exact_optimized) {
                return .{
                    .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .fdiv, sty, .{ .bin = .{ .a = a, .b = b } }),
                };
            }
            if (self.isAarch64() and (sty == .f32 or sty == .f64)) {
                return .{ .scalar = try self.emitA64FloatDivMod(tag, sty, a, b) };
            }
            return switch (tag) {
                .div_floor, .div_floor_optimized => self.fail("div_floor"),
                .div_ceil, .div_ceil_optimized => self.fail("div_ceil"),
                .mod, .mod_optimized => self.fail("mod"),
                else => self.fail("div_float_trunc"),
            };
        }
        if (!sty.isInt()) return self.fail("div_op");
        const is_odd_s = self.oddSignedBits(ty) != null;
        const is_odd = self.oddUnsignedBits(ty) != null or is_odd_s;
        const a_raw = try self.lowerScalarRef(lhs_ref);
        const b_raw = try self.lowerScalarRef(rhs_ref);
        // Canonicalize odd-width operands into the container integer width:
        // unsigned [0, 2^k) zero-extended and signed [-2^(k-1), 2^(k-1)) sign-extended.
        // Container div/rem/floor/ceil/mod then compute exact results without wrapping.
        const a = if (is_odd) try self.canonOddIfNeeded(a_raw, ty, sty) else a_raw;
        const b = if (is_odd) try self.canonOddIfNeeded(b_raw, ty, sty) else b_raw;
        const signed = self.isSignedIntType(ty);
        const raw_res = try self.func.emitScalarDivMod(self.gpa, self.cur_bb, sty, signed, kind, a, b);
        const res = if (is_odd_s) try self.canonOddIfNeeded(raw_res, ty, sty) else raw_res;
        return .{ .scalar = res };
    }

    /// Lowers safety-checked `add_safe` / `sub_safe` for scalar integers and 96/128-bit integer pairs,
    /// branching to a `.trap` block on overflow.
    fn lowerSafeAddSub(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const ty = self.air.typeOf(lhs_ref, self.ip);
        const signed = self.isSignedIntType(ty);
        if (self.pairIntBits(ty)) |bits| {
            const a = try self.lowerPair128Ref(lhs_ref);
            const b = try self.lowerPair128Ref(rhs_ref);
            const is_add = tag == .add_safe;
            const lo: InstId, const raw_hi: InstId = if (is_add) blk: {
                const l = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
                const c1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = l, .b = a.lo } });
                const carry = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = c1 } });
                const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
                const h = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
                break :blk .{ l, h };
            } else blk: {
                const b1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a.lo, .b = b.lo } });
                const borrow = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = b1 } });
                const l = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
                const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
                const h = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
                break :blk .{ l, h };
            };
            const hi: InstId, const ovf: InstId = if (bits < 128) blk: {
                // Because a.hi and b.hi are canonically extended from `bits - 64` bits, raw_hi never overflows i64/u64;
                // it overflows `bits` bits iff raw_hi differs from its canonicalized form.
                const canon = try self.canonPairHi(raw_hi, bits, signed);
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon } });
                break :blk .{ canon, o };
            } else if (!signed) blk: {
                const o = if (is_add) blk2: {
                    const hi_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = raw_hi, .b = a.hi } });
                    const hi_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = raw_hi, .b = a.hi } });
                    const lo_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a.lo } });
                    const eq_and_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_lt } });
                    break :blk2 try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = hi_lt, .b = eq_and_lo } });
                } else blk2: {
                    const hi_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a.hi, .b = b.hi } });
                    const hi_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a.hi, .b = b.hi } });
                    const lo_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a.lo, .b = b.lo } });
                    const eq_and_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_lt } });
                    break :blk2 try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = hi_lt, .b = eq_and_lo } });
                };
                break :blk .{ raw_hi, o };
            } else blk: {
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                const x1 = if (is_add)
                    try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = raw_hi, .b = a.hi } })
                else
                    try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
                const x2 = if (is_add)
                    try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = raw_hi, .b = b.hi } })
                else
                    try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a.hi, .b = raw_hi } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = x1, .b = x2 } });
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                break :blk .{ raw_hi, o };
            };
            const trap_bb = try self.func.addBlock(self.gpa);
            const ok_bb = try self.func.addBlock(self.gpa);
            _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
            self.cur_bb = ok_bb;
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        const sty = self.mapScalarType(ty) orelse return self.fail(if (tag == .add_safe) "add_safe" else "sub_safe");
        if (!sty.isInt()) return self.fail(if (tag == .add_safe) "add_safe" else "sub_safe");
        if (sty == .i1) {
            // Unsigned 1-bit (`u1`) checked add/sub (e.g. `EnumIndexer.indexOf` on 2-variant
            // enums like `link.File.LazySymbol.Kind`). `mapScalarType` already rejects signed `i1`.
            // Lower via pure `.i1` bitwise ops so ISel and `eval` never see `.add`/`.sub` on `.i1`.
            if (signed) return self.fail(if (tag == .add_safe) "add_safe" else "sub_safe");
            const a = try self.lowerScalarRef(lhs_ref);
            const b = try self.lowerScalarRef(rhs_ref);
            const res = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = a, .b = b } });
            const ovf = if (tag == .add_safe)
                try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = a, .b = b } })
            else blk: {
                const one = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1);
                const not_a = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = a, .b = one } });
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = not_a, .b = b } });
            };
            const trap_bb = try self.func.addBlock(self.gpa);
            const ok_bb = try self.func.addBlock(self.gpa);
            _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
            self.cur_bb = ok_bb;
            return .{ .scalar = res };
        }
        if (self.oddSignedBits(ty) != null) {
            // Odd-width signed ints live in the next power-of-two container (`ob < sty_bits`),
            // so sign-extending both operands guarantees `a + b` / `a - b` cannot wrap the
            // container. Comparing `res` against its re-canonicalized form detects exact signed
            // overflow/underflow for every `i2..i63`, and `res` is already sign-extended on `ok_bb`.
            const raw_a = try self.lowerScalarRef(lhs_ref);
            const raw_b = try self.lowerScalarRef(rhs_ref);
            const a = try self.canonOddIfNeeded(raw_a, ty, sty);
            const b = try self.canonOddIfNeeded(raw_b, ty, sty);
            const op: ir.Opcode = if (tag == .add_safe) .add else .sub;
            const res = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
            const canon = try self.canonOddIfNeeded(res, ty, sty);
            const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = res, .b = canon } });
            const trap_bb = try self.func.addBlock(self.gpa);
            const ok_bb = try self.func.addBlock(self.gpa);
            _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
            self.cur_bb = ok_bb;
            return .{ .scalar = res };
        }
        if (self.oddUnsignedBits(ty)) |ob| {
            // Odd-width unsigned ints live in the next power-of-two container (`ob < sty_bits`),
            // so masking both operands guarantees `a + b <= 2 * (2^ob - 1) < 2^sty_bits` and never
            // wraps the container. Overflow/underflow checks therefore compare directly against
            // `all_ones` (add) or `b` (sub) without risking container wraparound.
            const raw_a = try self.lowerScalarRef(lhs_ref);
            const raw_b = try self.lowerScalarRef(rhs_ref);
            const a = try self.maskOddIfNeeded(raw_a, ty, sty);
            const b = try self.maskOddIfNeeded(raw_b, ty, sty);
            const all_ones: u64 = (@as(u64, 1) << @intCast(ob)) - 1;
            const res: InstId, const ovf: InstId = if (tag == .add_safe) blk: {
                const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
                const max_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = max_c } });
                break :blk .{ s, o };
            } else blk: {
                const s = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
                break :blk .{ s, o };
            };
            const trap_bb = try self.func.addBlock(self.gpa);
            const ok_bb = try self.func.addBlock(self.gpa);
            _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
            self.cur_bb = ok_bb;
            return .{ .scalar = res };
        }
        const a = try self.lowerScalarRef(lhs_ref);
        const b = try self.lowerScalarRef(rhs_ref);
        const res: InstId, const ovf: InstId = if (tag == .add_safe) blk: {
            const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
            const o = if (!signed)
                try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = a } })
            else ov: {
                const xa = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = a } });
                const xb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = b } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xa, .b = xb } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            };
            break :blk .{ s, o };
        } else blk: {
            const s = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
            const o = if (!signed)
                try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } })
            else ov: {
                const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
                const xas = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = s } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xab, .b = xas } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            };
            break :blk .{ s, o };
        };
        const trap_bb = try self.func.addBlock(self.gpa);
        const ok_bb = try self.func.addBlock(self.gpa);
        _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
        self.cur_bb = ok_bb;
        return .{ .scalar = res };
    }

    /// Emits overflow-checked multiplication for already-masked odd-width unsigned integers
    /// (`ob` in `2..7, 9..15, 17..31, 33..63`). For `ob <= 31`, widening to `.i64` cannot wrap
    /// `u64`, so a single `ugt` against `all_ones` suffices. For `33 <= ob <= 63`, uses
    /// `mul_hi_u != 0 || lo >u all_ones`. Callers must mask `a` and `b` to `ob` bits first;
    /// `lo` is truncated to `sty` and may contain upper bits above `ob` when `ovf == 1`.
    fn emitOddUnsignedMulOvf(
        self: *LowerCtx,
        sty: ScalarType,
        ob: u16,
        a: InstId,
        b: InstId,
    ) LowerError!struct { lo: InstId, ovf: InstId } {
        const all_ones: u64 = (@as(u64, 1) << @intCast(ob)) - 1;
        if (ob <= 31) {
            const a64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = a } });
            const b64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = b } });
            const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
            const max_c64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, all_ones);
            const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = p64, .b = max_c64 } });
            const lo = if (sty == .i64)
                p64
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .trunc, sty, .{ .un = .{ .a = p64 } });
            return .{ .lo = lo, .ovf = ovf };
        }
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        const max_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, all_ones);
        const hi_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = zero } });
        const lo_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = lo, .b = max_c } });
        const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = hi_nz, .b = lo_gt } });
        return .{ .lo = lo, .ovf = ovf };
    }

    /// Lowers safety-checked `mul_safe` for scalar integers (`i8..i64` / `u8..u64`),
    /// odd-width unsigned integers (`2..63` non-power-of-two), and 96/128-bit integer pairs
    /// (`i96`/`u96`/`i128`/`u128`), branching to `.trap` on overflow.
    fn lowerSafeMul(self: *LowerCtx, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const ty = self.air.typeOf(lhs_ref, self.ip);
        if (ty.isVector(self.zcu)) {
            const is_native = self.mapVectorType(ty) != null;
            const len: usize, const elem_ty: Type, const elem_sty: ScalarType, const elem_bytes: u64 = if (self.mapVectorType(ty)) |vt|
                .{ @intCast(ty.vectorLen(self.zcu)), ty.childType(self.zcu), vt.elem.scalarType(), vt.elem.byteSize() }
            else if (self.wideIntVecInfo(ty)) |wv|
                .{ wv.len, wv.elem_ty, wv.elem_sty, wv.elem_bytes }
            else
                return self.fail("mul_safe");
            const signed = self.isSignedIntType(elem_ty);
            const bits = elem_sty.bitSize(self.target);
            const a_val = try self.lowerRef(lhs_ref);
            const b_val = try self.lowerRef(rhs_ref);
            const a_ptr = try self.ensureMemPtr(a_val, ty);
            const b_ptr = try self.ensureMemPtr(b_val, ty);
            const dst_ptr = try self.allocSlotForType(ty);
            const al = ty.abiAlignment(self.zcu).toByteUnits() orelse 1;
            const base_flags = memFlagsForAlign(al, false);
            var any_ovf = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 0);
            for (0..len) |idx| {
                const off: u64 = @as(u64, idx) * elem_bytes;
                const fl = subFlags(base_flags, off);
                const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                    .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                });
                const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                    .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                });
                const ep = try self.func.appendInst(self.gpa, self.cur_bb, .mul, elem_sty, .{
                    .bin = .{ .a = ea, .b = eb },
                });
                const lane_ovf: InstId = if (bits < 64) ov: {
                    const ext_op: ir.Opcode = if (signed) .sext else .zext;
                    const a64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = ea } });
                    const b64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = eb } });
                    const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
                    const p_ext = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = ep } });
                    break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p64, .b = p_ext } });
                } else ov: {
                    const hi = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .mul_hi_s else .mul_hi_u, .i64, .{ .bin = .{ .a = ea, .b = eb } });
                    const expected_hi = if (signed) exp: {
                        const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                        break :exp try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = ep, .b = c63 } });
                    } else try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = expected_hi } });
                };
                any_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = any_ovf, .b = lane_ovf } });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = ep, .off = @intCast(off), .flags = fl },
                });
            }
            const trap_bb = try self.func.addBlock(self.gpa);
            const ok_bb = try self.func.addBlock(self.gpa);
            _ = try self.func.addBrIf(self.gpa, self.cur_bb, any_ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
            self.cur_bb = ok_bb;
            if (is_native) return self.emitLoadVal(dst_ptr, 0, ty, base_flags);
            return .{ .mem = .{ .ptr = dst_ptr, .ty = ty } };
        }
        if (self.pairIntBits(ty)) |bits| {
            if (bits != 96 and bits != 128) return self.fail("mul_safe");
            const signed = self.isSignedIntType(ty);
            const a = try self.lowerPair128Ref(lhs_ref);
            const b = try self.lowerPair128Ref(rhs_ref);
            const res = try self.func.emitPairSafeMul(self.gpa, self.cur_bb, a.lo, a.hi, b.lo, b.hi, bits, signed);
            const trap_bb = try self.func.addBlock(self.gpa);
            const ok_bb = try self.func.addBlock(self.gpa);
            _ = try self.func.addBrIf(self.gpa, self.cur_bb, res.ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
            self.cur_bb = ok_bb;
            return .{ .pair128 = .{ .lo = res.lo, .hi = res.hi } };
        }
        const sty = self.mapScalarType(ty) orelse return self.fail("mul_safe");
        if (!sty.isInt() or sty == .i1) return self.fail("mul_safe");
        if (self.oddSignedBits(ty) != null) return self.fail("odd_signed_mul_safe");
        if (self.oddUnsignedBits(ty)) |ob| {
            const raw_a = try self.lowerScalarRef(lhs_ref);
            const raw_b = try self.lowerScalarRef(rhs_ref);
            const a = try self.maskOddIfNeeded(raw_a, ty, sty);
            const b = try self.maskOddIfNeeded(raw_b, ty, sty);
            const res = try self.emitOddUnsignedMulOvf(sty, ob, a, b);
            const trap_bb = try self.func.addBlock(self.gpa);
            const ok_bb = try self.func.addBlock(self.gpa);
            _ = try self.func.addBrIf(self.gpa, self.cur_bb, res.ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
            self.cur_bb = ok_bb;
            return .{ .scalar = res.lo };
        }
        const signed = self.isSignedIntType(ty);
        const a = try self.lowerScalarRef(lhs_ref);
        const b = try self.lowerScalarRef(rhs_ref);
        const p = try self.func.appendInst(self.gpa, self.cur_bb, .mul, sty, .{ .bin = .{ .a = a, .b = b } });
        const bits = sty.bitSize(self.target);
        const ovf: InstId = if (bits < 64) ov: {
            const ext_op: ir.Opcode = if (signed) .sext else .zext;
            const a64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = a } });
            const b64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = b } });
            const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
            const p_ext = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = p } });
            break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p64, .b = p_ext } });
        } else ov: {
            const hi = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .mul_hi_s else .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
            const expected_hi = if (signed) exp: {
                const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                break :exp try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = p, .b = c63 } });
            } else try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = expected_hi } });
        };
        const trap_bb = try self.func.addBlock(self.gpa);
        const ok_bb = try self.func.addBlock(self.gpa);
        _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
        self.cur_bb = ok_bb;
        return .{ .scalar = p };
    }

    /// Lowers `.shl`/`.shl_exact`/`.shr`/`.shr_exact` on a 128-bit or 256-bit integer `@Vector`.
    /// Uniform compile-time constant shifts on supported integer elements (`.i16`/`.i32`, plus
    /// `.i64` for `shl`/`shr_u`) lower directly to a single `.vshift_imm` (`[v]psll/psrl/psra`)
    /// on x86_64 (or identity for `amt == 0`). Non-uniform or `.i8`/AArch64 `.v128` shifts fall
    /// back to lane-by-lane `vextract` + scalar shift + `vinsert`; unsupported `.v256` shifts
    /// fail closed.
    fn lowerVecShift(
        self: *LowerCtx,
        tag: Air.Inst.Tag,
        lhs_ty: Type,
        lhs_ref: Air.Inst.Ref,
        rhs_ref: Air.Inst.Ref,
    ) LowerError!LoweredVal {
        const vt = self.mapVectorType(lhs_ty) orelse return self.fail("shift_nonint");
        if (vt.sty != .v128 and vt.sty != .v256) return self.fail("shift_nonint");
        const zcu = self.zcu;
        const elem_ty = lhs_ty.childType(zcu);
        const elem_sty = vt.elem.scalarType();
        const vec_bytes: usize = if (vt.sty == .v256) 32 else 16;
        const len: usize = vec_bytes / vt.elem.byteSize();
        const op: ir.Opcode = switch (tag) {
            .shl, .shl_exact => .shl,
            .shr, .shr_exact => if (self.isSignedIntType(elem_ty)) .shr_s else .shr_u,
            else => unreachable,
        };
        const rhs_ty = self.air.typeOf(rhs_ref, self.ip);
        if (!rhs_ty.isVector(zcu)) return self.fail("shift_nonint");
        const rhs_elem_ty = rhs_ty.childType(zcu);
        const a_vec = try self.lowerScalarRef(lhs_ref);
        if (rhs_ref.toInterned()) |rip| {
            const key = self.ip.indexToKey(rip);
            if (key != .aggregate) return self.fail("shift_nonint");
            const rhs_elem_sty = self.mapScalarType(rhs_elem_ty) orelse return self.fail("shift_nonint");
            var uniform_amt: ?u64 = null;
            var all_same = true;
            switch (key.aggregate.storage) {
                .repeated_elem => |elem| {
                    uniform_amt = try self.intConstBits(Value.fromInterned(elem), rhs_elem_ty, rhs_elem_sty);
                },
                .elems => |elems| {
                    for (0..len) |idx| {
                        const amt_i = try self.intConstBits(Value.fromInterned(elems[idx]), rhs_elem_ty, rhs_elem_sty);
                        if (uniform_amt) |prev| {
                            if (amt_i != prev) {
                                all_same = false;
                                break;
                            }
                        } else {
                            uniform_amt = amt_i;
                        }
                    }
                },
                .bytes => |bytes| {
                    if (rhs_elem_ty.bitSize(zcu) > 8) return self.fail("shift_nonint");
                    const slice = bytes.toSlice(len, self.ip);
                    for (0..len) |idx| {
                        const amt_i: u64 = slice[idx];
                        if (uniform_amt) |prev| {
                            if (amt_i != prev) {
                                all_same = false;
                                break;
                            }
                        } else {
                            uniform_amt = amt_i;
                        }
                    }
                },
            }
            if (all_same) {
                const shift_amt = uniform_amt.?;
                if (shift_amt == 0) return .{ .scalar = a_vec };
                const shift_op: ir.VecShiftOp = switch (op) {
                    .shl => .shl,
                    .shr_u => .shr_u,
                    .shr_s => .shr_s,
                    else => unreachable,
                };
                const arch = zcu.getTarget().cpu.arch;
                const elem_ok = switch (vt.elem) {
                    .i16, .i32 => true,
                    .i64 => shift_op != .shr_s,
                    else => false,
                };
                if (arch == .x86_64 and elem_ok and shift_amt < vt.elem.bitWidth()) {
                    const res_v = try self.func.appendInst(self.gpa, self.cur_bb, .vshift_imm, vt.sty, .{
                        .vshift_imm = .{
                            .op = shift_op,
                            .elem = vt.elem,
                            .amt = @intCast(shift_amt),
                            .a = a_vec,
                        },
                    });
                    return .{ .scalar = res_v };
                }
            }
            if (vt.sty != .v128) return self.fail("shift_nonint");
            var res = a_vec;
            for (0..len) |idx| {
                const shift_amt: u64 = switch (key.aggregate.storage) {
                    .elems => |elems| try self.intConstBits(Value.fromInterned(elems[idx]), rhs_elem_ty, rhs_elem_sty),
                    .repeated_elem => |elem| try self.intConstBits(Value.fromInterned(elem), rhs_elem_ty, rhs_elem_sty),
                    .bytes => |bytes| if (rhs_elem_ty.bitSize(zcu) <= 8 and idx < len) bytes.toSlice(len, self.ip)[idx] else return self.fail("shift_nonint"),
                };
                const a_i = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, elem_sty, .{
                    .vextract = .{ .elem = vt.elem, .lane = @intCast(idx), .a = a_vec },
                });
                const b_i = try self.func.addIconst(self.gpa, self.cur_bb, elem_sty, shift_amt);
                const r_i = try self.func.appendInst(self.gpa, self.cur_bb, op, elem_sty, .{
                    .bin = .{ .a = a_i, .b = b_i },
                });
                res = try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
                    .vinsert = .{ .elem = vt.elem, .lane = @intCast(idx), .vec = res, .val = r_i },
                });
            }
            return .{ .scalar = res };
        }
        if (vt.sty != .v128) return self.fail("shift_nonint");
        var res = a_vec;
        if (self.mapVectorType(rhs_ty)) |rvt| {
            if (rvt.sty == .v128 and rvt.elem == vt.elem) {
                const b_vec = try self.lowerScalarRef(rhs_ref);
                for (0..len) |idx| {
                    const a_i = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, elem_sty, .{
                        .vextract = .{ .elem = vt.elem, .lane = @intCast(idx), .a = a_vec },
                    });
                    const b_i = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, elem_sty, .{
                        .vextract = .{ .elem = vt.elem, .lane = @intCast(idx), .a = b_vec },
                    });
                    const r_i = try self.func.appendInst(self.gpa, self.cur_bb, op, elem_sty, .{
                        .bin = .{ .a = a_i, .b = b_i },
                    });
                    res = try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
                        .vinsert = .{ .elem = vt.elem, .lane = @intCast(idx), .vec = res, .val = r_i },
                    });
                }
                return .{ .scalar = res };
            }
        }
        return self.fail("shift_nonint");
    }

    fn lowerShift128(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const a = try self.lowerPair128Ref(lhs_ref);
        const signed = self.isSignedIntType(lhs_ty);
        const bits = self.pairIntBits(lhs_ty) orelse 128;
        // Fast path for constant shift amounts (e.g. `m >> 64` in Wyhash.mum!).
        if (rhs_ref.toInterned()) |rip| {
            const v = Value.fromInterned(rip);
            if (!v.isUndef(self.zcu)) {
                const k = v.toUnsignedInt(self.zcu);
                if (k == 0) return .{ .pair128 = .{ .lo = a.lo, .hi = a.hi } };
                if (k >= bits) return self.fail("shift128_oob");
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                if (tag == .shl or tag == .shl_exact) {
                    if (k == 64) {
                        const hi = try self.canonPairHi(a.lo, bits, signed);
                        return .{ .pair128 = .{ .lo = zero, .hi = hi } };
                    } else if (k > 64) {
                        const sk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, k - 64);
                        const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.lo, .b = sk } });
                        const hi = try self.canonPairHi(raw_hi, bits, signed);
                        return .{ .pair128 = .{ .lo = zero, .hi = hi } };
                    } else {
                        const sk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, k);
                        const rk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - k);
                        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.lo, .b = sk } });
                        const hi1 = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.hi, .b = sk } });
                        const hi2 = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = a.lo, .b = rk } });
                        const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = hi1, .b = hi2 } });
                        const hi = try self.canonPairHi(raw_hi, bits, signed);
                        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
                    }
                } else {
                    const shr_op: ir.Opcode = if (signed) .shr_s else .shr_u;
                    const sign_fill = if (signed) blk: {
                        const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = a.hi, .b = c63 } });
                    } else zero;
                    if (k == 64) {
                        return .{ .pair128 = .{ .lo = a.hi, .hi = sign_fill } };
                    } else if (k > 64) {
                        const sk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, k - 64);
                        const lo = try self.func.appendInst(self.gpa, self.cur_bb, shr_op, .i64, .{ .bin = .{ .a = a.hi, .b = sk } });
                        return .{ .pair128 = .{ .lo = lo, .hi = sign_fill } };
                    } else {
                        const sk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, k);
                        const lk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - k);
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, shr_op, .i64, .{ .bin = .{ .a = a.hi, .b = sk } });
                        const lo1 = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = a.lo, .b = sk } });
                        const lo2 = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.hi, .b = lk } });
                        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = lo1, .b = lo2 } });
                        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
                    }
                }
            }
        }
        // Branchless dynamic 65..128-bit shift with every lane shift strictly in 0..63.
        // Splitting the cross-lane carry as `(x >> 1) >> (63 - sh64)` (or `<<`) guarded by
        // `select(sh64 == 0, 0, ...)` avoids the `64 - sh64 == 64` modulo-64 wrap bug on
        // AArch64 and x86_64 hardware shift instructions.
        const rhs_ty = self.air.typeOf(rhs_ref, self.ip);
        const raw_sh = try self.lowerShiftAmount(rhs_ref, .i64);
        const sh = try self.maskOddIfNeeded(raw_sh, rhs_ty, .i64);

        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
        const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
        const c64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64);

        const sh64 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = sh, .b = c63 } });
        const inv = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
        const is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = zero } });
        const is_big = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = sh, .b = c64 } });

        if (tag == .shl or tag == .shl_exact) {
            const lo_small = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.lo, .b = sh64 } });
            const lo_shr1 = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = a.lo, .b = one } });
            const carry_raw = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = lo_shr1, .b = inv } });
            const carry = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
            const hi_shift = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.hi, .b = sh64 } });
            const hi_small = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = hi_shift, .b = carry } });
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = zero, .f = lo_small } });
            const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = lo_small, .f = hi_small } });
            const hi = try self.canonPairHi(raw_hi, bits, signed);
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        } else {
            const shr_op: ir.Opcode = if (signed) .shr_s else .shr_u;
            const a_hi = try self.canonPairHi(a.hi, bits, signed);
            const sign_fill = if (signed)
                try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = a_hi, .b = c63 } })
            else
                zero;
            const hi_small = try self.func.appendInst(self.gpa, self.cur_bb, shr_op, .i64, .{ .bin = .{ .a = a_hi, .b = sh64 } });
            const hi_shl1 = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a_hi, .b = one } });
            const carry_raw = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = hi_shl1, .b = inv } });
            const carry = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
            const lo_shift = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = a.lo, .b = sh64 } });
            const lo_small = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = lo_shift, .b = carry } });
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = hi_small, .f = lo_small } });
            const hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = sign_fill, .f = hi_small } });
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
    }

    /// Lowers `==` / `!=` for non-ptr-like, non-error-set optionals (`?bool`, `?usize`,
    /// `?uN`, `?iN`, `?enum`, `?f32`, `?f64`, `?void`, etc.) backed by `.mem` slots.
    /// Branches before loading the payload so uninitialized/poison payload bytes are never
    /// read when either operand is `null`. Odd-width unsigned payloads are masked before `icmp`.
    fn lowerCmpOptional(self: *LowerCtx, opt_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref, is_eq: bool) LowerError!InstId {
        const zcu = self.zcu;
        const child_ty = opt_ty.optionalChild(zcu);
        const child_has_bits = child_ty.hasRuntimeBits(zcu);
        const pay_sty_opt: ?ScalarType = if (child_has_bits) blk: {
            const s = self.mapScalarType(child_ty) orelse return self.fail("cmp_opt_pay_ty");
            if (s == .void or s.isVector() or s == .i128) return self.fail("cmp_opt_pay_ty");
            break :blk s;
        } else null;
        if (child_ty.abiSize(zcu) > std.math.maxInt(i32)) return self.fail("cmp_opt_off");

        const a = try self.lowerRef(lhs_ref);
        const b = try self.lowerRef(rhs_ref);
        if (a != .mem or b != .mem) return self.fail("cmp_opt_val");

        const a_nn = try self.emitIsNull(a, opt_ty, true);
        const b_nn = try self.emitIsNull(b, opt_ty, true);
        if (!child_has_bits) {
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = if (is_eq) .eq else .ne, .a = a_nn, .b = b_nn },
            });
        }

        const pay_sty = pay_sty_opt.?;
        const same_tag = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .eq, .a = a_nn, .b = b_nn },
        });
        const both_nn = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
            .bin = .{ .a = a_nn, .b = b_nn },
        });
        const bb_pay = try self.func.addBlock(self.gpa);
        const bb_tag = try self.func.addBlock(self.gpa);
        const bb_merge = try self.func.addBlock(self.gpa);
        const res_param = try self.func.addBlockParam(self.gpa, bb_merge, .i1);

        _ = try self.func.addBrIf(self.gpa, self.cur_bb, both_nn, bb_pay, &.{}, bb_tag, &.{});

        // Tag-only path: at least one operand is null, so equality is true iff both are null.
        self.cur_bb = bb_tag;
        const tag_res = if (is_eq) same_tag else blk: {
            const one = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = same_tag, .b = one } });
        };
        _ = try self.func.addJmp(self.gpa, self.cur_bb, bb_merge, &.{tag_res});

        // Payload path: both operands are non-null, safe to load and compare payloads.
        self.cur_bb = bb_pay;
        const al = child_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const flags = memFlagsForAlign(al, false);
        var a_pay = try self.func.appendInst(self.gpa, self.cur_bb, .load, pay_sty, .{
            .load = .{ .ptr = a.mem.ptr, .off = 0, .flags = flags },
        });
        var b_pay = try self.func.appendInst(self.gpa, self.cur_bb, .load, pay_sty, .{
            .load = .{ .ptr = b.mem.ptr, .off = 0, .flags = flags },
        });
        const pay_res = if (pay_sty.isFloat())
            try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{
                .fcmp = .{ .cond = if (is_eq) .oeq else .une, .a = a_pay, .b = b_pay },
            })
        else blk: {
            a_pay = try self.canonOddIfNeeded(a_pay, child_ty, pay_sty);
            b_pay = try self.canonOddIfNeeded(b_pay, child_ty, pay_sty);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = if (is_eq) .eq else .ne, .a = a_pay, .b = b_pay },
            });
        };
        _ = try self.func.addJmp(self.gpa, self.cur_bb, bb_merge, &.{pay_res});

        self.cur_bb = bb_merge;
        return res_param;
    }

    fn lowerCmp128(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!InstId {
        const a = try self.lowerPair128Ref(lhs_ref);
        const b = try self.lowerPair128Ref(rhs_ref);
        const signed = self.isSignedIntType(lhs_ty);
        switch (tag) {
            .cmp_eq, .cmp_eq_optimized => {
                const eq_lo = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a.lo, .b = b.lo } });
                const eq_hi = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a.hi, .b = b.hi } });
                return self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = eq_lo, .b = eq_hi } });
            },
            .cmp_neq, .cmp_neq_optimized => {
                const ne_lo = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a.lo, .b = b.lo } });
                const ne_hi = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a.hi, .b = b.hi } });
                return self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = ne_lo, .b = ne_hi } });
            },
            .cmp_lt, .cmp_lt_optimized, .cmp_lte, .cmp_lte_optimized, .cmp_gt, .cmp_gt_optimized, .cmp_gte, .cmp_gte_optimized => {
                const hi_cond: ICmpCond = switch (tag) {
                    .cmp_lt, .cmp_lt_optimized, .cmp_lte, .cmp_lte_optimized => if (signed) .slt else .ult,
                    .cmp_gt, .cmp_gt_optimized, .cmp_gte, .cmp_gte_optimized => if (signed) .sgt else .ugt,
                    else => unreachable,
                };
                const lo_cond: ICmpCond = switch (tag) {
                    .cmp_lt, .cmp_lt_optimized => .ult,
                    .cmp_lte, .cmp_lte_optimized => .ule,
                    .cmp_gt, .cmp_gt_optimized => .ugt,
                    .cmp_gte, .cmp_gte_optimized => .uge,
                    else => unreachable,
                };
                const eq_hi = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a.hi, .b = b.hi } });
                const cmp_hi = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = hi_cond, .a = a.hi, .b = b.hi } });
                const cmp_lo = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = lo_cond, .a = a.lo, .b = b.lo } });
                return self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{ .select = .{ .cond = eq_hi, .t = cmp_lo, .f = cmp_hi } });
            },
            else => unreachable,
        }
    }

    /// Masks the upper 48 bits of an `f80` exponent word so non-zero junk never leaks
    /// into `compiler_rt.f80.Abi` inputs or out of libcall return values.
    fn emitMaskF80Hi(self: *LowerCtx, hi: InstId) LowerError!InstId {
        const mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xffff);
        return self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = mask } });
    }

    /// Calls a `compiler_rt` builtin returning `f80` or `f128` on AArch64, honoring
    /// `compilerRtFloatAbi` for both `.soft` (`x0:x1` via `call_ret2`) and `.hard`
    /// (`v0` extracted via `vextract`). Masks `f80` high limbs to 16 bits.
    fn emitA64SoftFloatPairRet(
        self: *LowerCtx,
        sym_name: [:0]const u8,
        is_f80: bool,
        args: []const InstId,
    ) LowerError!LoweredVal {
        const target = self.zcu.getTarget();
        const is_soft = std.zig.target.compilerRtFloatAbi(target, if (is_f80) 80 else 128) == .soft;
        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
        if (is_soft) {
            const is_be = !is_f80 and target.cpu.arch.endian() == .big;
            const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, args);
            const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                .un = .{ .a = r0 },
            });
            if (is_be) {
                return .{ .pair128 = .{ .lo = r1, .hi = r0 } };
            }
            return .{ .pair128 = .{ .lo = r0, .hi = if (is_f80) try self.emitMaskF80Hi(r1) else r1 } };
        }
        const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, args);
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
            .vextract = .{ .a = vr, .elem = .i64, .lane = 0 },
        });
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
            .vextract = .{ .a = vr, .elem = .i64, .lane = 1 },
        });
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }

    /// Lowers unary `f80`/`f128` rounding (`floor`/`ceil`/`trunc_float`/`round`) on AArch64
    /// to the exact `compiler_rt` symbol (`__floorx`/`floorf128`, etc.).
    fn emitA64SoftFloatUnLibcall(
        self: *LowerCtx,
        sym_name: [:0]const u8,
        is_f80: bool,
        a: @FieldType(LoweredVal, "pair128"),
    ) LowerError!LoweredVal {
        const target = self.zcu.getTarget();
        const is_soft = std.zig.target.compilerRtFloatAbi(target, if (is_f80) 80 else 128) == .soft;
        if (is_soft) {
            const is_be = !is_f80 and target.cpu.arch.endian() == .big;
            const a_hi = if (is_f80) try self.emitMaskF80Hi(a.hi) else a.hi;
            const args = if (is_be) [2]InstId{ a_hi, a.lo } else [2]InstId{ a.lo, a_hi };
            return self.emitA64SoftFloatPairRet(sym_name, is_f80, &args);
        }
        const va = try self.emitPackA64F128Ret(a.lo, a.hi);
        return self.emitA64SoftFloatPairRet(sym_name, is_f80, &.{va});
    }

    /// Computes IEEE-754 `@rem(a, b)` for `f32`/`f64` on AArch64 via `fmodf`/`fmod`.
    fn emitA64FloatRem(self: *LowerCtx, sty: ScalarType, a: InstId, b: InstId) LowerError!InstId {
        std.debug.assert(sty == .f32 or sty == .f64);
        const sym_name: [:0]const u8 = if (sty == .f32) "fmodf" else "fmod";
        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
        return self.func.addCall(self.gpa, self.cur_bb, sty, .extern_sym, sym_id, 0, &.{ a, b });
    }

    /// Lowers float division/remainder AIR ops (`div_exact`, `div_trunc`, `div_floor`,
    /// `div_ceil`, `rem`, `mod`, plus `*_optimized` variants) for `f32`/`f64` on AArch64.
    /// Rounding divisions emit `fdiv` followed by the corresponding `frint{z,m,p}` op;
    /// `rem` calls `fmodf`/`fmod` directly; `mod` adds the ordered-comparison sign fixup.
    fn emitA64FloatDivMod(self: *LowerCtx, tag: Air.Inst.Tag, sty: ScalarType, a: InstId, b: InstId) LowerError!InstId {
        std.debug.assert(sty == .f32 or sty == .f64);
        return switch (tag) {
            .div_exact, .div_exact_optimized => self.func.appendInst(self.gpa, self.cur_bb, .fdiv, sty, .{ .bin = .{ .a = a, .b = b } }),
            .div_trunc, .div_trunc_optimized, .div_floor, .div_floor_optimized, .div_ceil, .div_ceil_optimized => blk: {
                const q = try self.func.appendInst(self.gpa, self.cur_bb, .fdiv, sty, .{ .bin = .{ .a = a, .b = b } });
                const round_op: ir.Opcode = switch (tag) {
                    .div_trunc, .div_trunc_optimized => .ftrunc,
                    .div_floor, .div_floor_optimized => .ffloor,
                    .div_ceil, .div_ceil_optimized => .fceil,
                    else => unreachable,
                };
                break :blk self.func.appendInst(self.gpa, self.cur_bb, round_op, sty, .{ .un = .{ .a = q } });
            },
            .rem, .rem_optimized => self.emitA64FloatRem(sty, a, b),
            .mod, .mod_optimized => self.emitA64FloatMod(sty, a, b),
            else => unreachable,
        };
    }

    /// Computes IEEE-754 `@mod(a, b)` for `f32`/`f64` on AArch64 via `fmodf`/`fmod` plus
    /// an ordered-comparison sign fixup that leaves NaN and `±0.0` untouched.
    fn emitA64FloatMod(self: *LowerCtx, sty: ScalarType, a: InstId, b: InstId) LowerError!InstId {
        const rem = try self.emitA64FloatRem(sty, a, b);
        // Ordered comparisons keep NaN and ±0.0 untouched: adjust only when
        // `rem` and `b` are strictly nonzero with opposite signs.
        const zero = try self.func.addFconst(self.gpa, self.cur_bb, sty, 0);
        const rem_lt = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = rem, .b = zero } });
        const rem_gt = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = rem, .b = zero } });
        const b_lt = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = b, .b = zero } });
        const b_gt = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = b, .b = zero } });
        const adj1 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = rem_lt, .b = b_gt } });
        const adj2 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = rem_gt, .b = b_lt } });
        const adj = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = adj1, .b = adj2 } });
        const rem_plus_b = try self.func.appendInst(self.gpa, self.cur_bb, .fadd, sty, .{ .bin = .{ .a = rem, .b = b } });
        return self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
            .select = .{ .cond = adj, .t = rem_plus_b, .f = rem },
        });
    }

    /// Computes IEEE-754 `@mod(a, b)` for soft-float `f80`/`f128` on AArch64 via
    /// `__fmodx`/`fmodf128` and `__addxf3`/`__addtf3`. Uses exact bit-level NaN/zero/sign
    /// checks matching `lowerCmpSoftF80`/`lowerCmpSoftF128` so NaN and `±0.0` are untouched
    /// and unmasked upper bits in `f80.hi` cannot affect the adjustment predicate.
    fn emitA64SoftFloatMod(
        self: *LowerCtx,
        is_f80: bool,
        a: @FieldType(LoweredVal, "pair128"),
        b: @FieldType(LoweredVal, "pair128"),
    ) LowerError!LoweredVal {
        const fmod_sym: [:0]const u8 = if (is_f80) "__fmodx" else "fmodf128";
        const add_sym: [:0]const u8 = if (is_f80) "__addxf3" else "__addtf3";
        const rem_val = try self.emitA64SoftFloatBinLibcall(fmod_sym, is_f80, a, b);
        const rem = rem_val.pair128;
        const rem_plus_b = (try self.emitA64SoftFloatBinLibcall(add_sym, is_f80, rem, b)).pair128;

        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        const exp_inf = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF);
        const one_i1 = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1);

        const classify = struct {
            fn f(
                ctx: *LowerCtx,
                is_f80_arg: bool,
                lo: InstId,
                hi: InstId,
                zero_: InstId,
                exp_inf_: InstId,
                one_i1_: InstId,
            ) LowerError!struct { active: InstId, sign: InstId } {
                if (is_f80_arg) {
                    const es_mask = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 0xFFFF);
                    const frac_mask = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
                    const sh_sign = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 15);
                    const es = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = es_mask } });
                    const exp = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = es, .b = exp_inf_ } });
                    const frac = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = lo, .b = frac_mask } });
                    const sbit = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = es, .b = sh_sign } });
                    const sign = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sbit, .b = zero_ } });
                    const is_exp_inf = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_inf_ } });
                    const has_frac = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = frac, .b = zero_ } });
                    const is_nan = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_frac } });
                    const exp_or_mant = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = exp, .b = lo } });
                    const is_zero = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp_or_mant, .b = zero_ } });
                    const inactive = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = is_nan, .b = is_zero } });
                    const active = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = inactive, .b = one_i1_ } });
                    return .{ .active = active, .sign = sign };
                }
                const abs_mask = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
                const mant_mask = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 0x0000_FFFF_FFFF_FFFF);
                const sh_sign = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 63);
                const sh_exp = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 48);
                const abs_hi = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = abs_mask } });
                const exp = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = abs_hi, .b = sh_exp } });
                const mant_hi = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = mant_mask } });
                const mant_or = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = mant_hi, .b = lo } });
                const sbit = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = hi, .b = sh_sign } });
                const sign = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sbit, .b = zero_ } });
                const is_exp_inf = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_inf_ } });
                const has_mant = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = mant_or, .b = zero_ } });
                const is_nan = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_mant } });
                const abs_or = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = abs_hi, .b = lo } });
                const is_zero = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = abs_or, .b = zero_ } });
                const inactive = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = is_nan, .b = is_zero } });
                const active = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = inactive, .b = one_i1_ } });
                return .{ .active = active, .sign = sign };
            }
        }.f;

        const dr = try classify(self, is_f80, rem.lo, rem.hi, zero, exp_inf, one_i1);
        const db = try classify(self, is_f80, b.lo, b.hi, zero, exp_inf, one_i1);
        const both_active = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = dr.active, .b = db.active } });
        const opp_sign = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = dr.sign, .b = db.sign } });
        const adj = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = both_active, .b = opp_sign } });
        const out_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = adj, .t = rem_plus_b.lo, .f = rem.lo } });
        const out_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = adj, .t = rem_plus_b.hi, .f = rem.hi } });
        return .{ .pair128 = .{ .lo = out_lo, .hi = out_hi } };
    }

    /// Lowers `float_from_int` on AArch64 when the destination is `f16`/`f80`/`f128` or the
    /// source is a `65..128`-bit integer pair. Returns `null` to fall back to the generic scalar path.
    ///
    /// For `f16` with `<= 53`-bit integer sources, converts via `.f64` and `emitFloatToF16(.f64)`
    /// because `f64` represents every `<= 53`-bit integer exactly (zero double rounding, zero
    /// libcalls). Larger integers (canonicalized to 128 bits via `canonPairHi` when `65..127`-bit)
    /// and `f80`/`f128` destinations call the matching `compiler_rt` `__float*` builtin.
    fn emitA64FloatFromInt(
        self: *LowerCtx,
        src_ty: Type,
        dst_ty: Type,
        operand: Air.Inst.Ref,
    ) LowerError!?LoweredVal {
        if (src_ty.zigTypeTag(self.zcu) != .int) return null;
        if (dst_ty.zigTypeTag(self.zcu) != .float) return null;
        const target = self.zcu.getTarget();
        const is_be = target.cpu.arch.endian() == .big;
        const src_info = src_ty.intInfo(self.zcu);
        const src_bits = src_info.bits;
        const signed = src_info.signedness == .signed;

        if (self.isA64F16(dst_ty)) {
            if (src_bits <= 53) {
                const raw = try self.lowerScalarRef(operand);
                const raw_ty = self.func.instConst(raw).ty;
                const a = try self.canonOddIfNeeded(raw, src_ty, raw_ty);
                const op: ir.Opcode = if (signed) .int_to_float_s else .int_to_float_u;
                const f = try self.func.appendInst(self.gpa, self.cur_bb, op, .f64, .{ .un = .{ .a = a } });
                return .{ .scalar = try self.emitFloatToF16(f, .f64) };
            }
            if (src_bits <= 64) {
                const raw = try self.lowerScalarRef(operand);
                const raw_ty = self.func.instConst(raw).ty;
                const canon = try self.canonOddIfNeeded(raw, src_ty, raw_ty);
                const a = if (raw_ty == .i64)
                    canon
                else
                    try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = canon } });
                const sym_name: [:0]const u8 = if (signed) "__floatdihf" else "__floatundihf";
                const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, &.{a});
                const h = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                    .vextract = .{ .a = vr, .elem = .i16, .lane = 0 },
                });
                return .{ .scalar = h };
            }
            if (src_bits > 64 and src_bits <= 128) {
                const sym_name: [:0]const u8 = if (signed) "__floattihf" else "__floatuntihf";
                const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                const v = try self.lowerRef(operand);
                if (v != .pair128) return self.fail("f2i_src");
                const hi = try self.canonPairHi(v.pair128.hi, src_bits, signed);
                const args = if (is_be) [2]InstId{ hi, v.pair128.lo } else [2]InstId{ v.pair128.lo, hi };
                const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, &args);
                const h = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                    .vextract = .{ .a = vr, .elem = .i16, .lane = 0 },
                });
                return .{ .scalar = h };
            }
            return null;
        }

        if (self.isA64F80(dst_ty) or self.isA64F128(dst_ty)) {
            const is_f80 = self.isA64F80(dst_ty);
            if (src_bits <= 32) {
                const raw = try self.lowerScalarRef(operand);
                const raw_ty = self.func.instConst(raw).ty;
                const canon = try self.canonOddIfNeeded(raw, src_ty, raw_ty);
                const a = if (raw_ty == .i32)
                    canon
                else
                    try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i32, .{ .un = .{ .a = canon } });
                const sym_name: [:0]const u8 = if (is_f80)
                    (if (signed) "__floatsixf" else "__floatunsixf")
                else
                    (if (signed) "__floatsitf" else "__floatunsitf");
                return try self.emitA64SoftFloatPairRet(sym_name, is_f80, &.{a});
            }
            if (src_bits <= 64) {
                const raw = try self.lowerScalarRef(operand);
                const raw_ty = self.func.instConst(raw).ty;
                const canon = try self.canonOddIfNeeded(raw, src_ty, raw_ty);
                const a = if (raw_ty == .i64)
                    canon
                else
                    try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = canon } });
                const sym_name: [:0]const u8 = if (is_f80)
                    (if (signed) "__floatdixf" else "__floatundixf")
                else
                    (if (signed) "__floatditf" else "__floatunditf");
                return try self.emitA64SoftFloatPairRet(sym_name, is_f80, &.{a});
            }
            if (src_bits > 64 and src_bits <= 128) {
                const v = try self.lowerRef(operand);
                if (v != .pair128) return self.fail("f2i_src");
                const hi = try self.canonPairHi(v.pair128.hi, src_bits, signed);
                const args = if (is_be) [2]InstId{ hi, v.pair128.lo } else [2]InstId{ v.pair128.lo, hi };
                const sym_name: [:0]const u8 = if (is_f80)
                    (if (signed) "__floattixf" else "__floatuntixf")
                else
                    (if (signed) "__floattitf" else "__floatuntitf");
                return try self.emitA64SoftFloatPairRet(sym_name, is_f80, &args);
            }
            return null;
        }

        if (src_bits > 64 and src_bits <= 128) {
            const dst_sty = self.mapScalarType(dst_ty) orelse return null;
            if (dst_sty != .f32 and dst_sty != .f64) return null;
            const v = try self.lowerRef(operand);
            if (v != .pair128) return self.fail("f2i_src");
            const hi = try self.canonPairHi(v.pair128.hi, src_bits, signed);
            const args = if (is_be) [2]InstId{ hi, v.pair128.lo } else [2]InstId{ v.pair128.lo, hi };
            const sym_name: [:0]const u8 = if (dst_sty == .f32)
                (if (signed) "__floattisf" else "__floatuntisf")
            else
                (if (signed) "__floattidf" else "__floatuntidf");
            const sym_id = try self.func.addExternSym(self.gpa, sym_name);
            return .{ .scalar = try self.func.addCall(self.gpa, self.cur_bb, dst_sty, .extern_sym, sym_id, 0, &args) };
        }
        return null;
    }

    /// Lowers `int_from_float` / `int_from_float_optimized` on AArch64 when the source is
    /// `f16`/`f80`/`f128` or the destination is a `65..128`-bit integer pair. Returns `null`
    /// to fall back to the generic scalar path.
    ///
    /// For `f16` -> `<= 64`-bit integers, widens via `emitF16ToF32` (exact for all `f16`
    /// values) and uses hardware `fcvtzs`/`fcvtzu`. All other combinations call the matching
    /// `compiler_rt` `__fix*` builtin, canonicalizing the upper limb via `canonPairHi` when
    /// `dst_bits` is `65..127`.
    fn emitA64IntFromFloat(
        self: *LowerCtx,
        src_ty: Type,
        dst_ty: Type,
        operand: Air.Inst.Ref,
    ) LowerError!?LoweredVal {
        if (src_ty.zigTypeTag(self.zcu) != .float) return null;
        if (dst_ty.zigTypeTag(self.zcu) != .int) return null;
        const target = self.zcu.getTarget();
        const is_be = target.cpu.arch.endian() == .big;
        const dst_info = dst_ty.intInfo(self.zcu);
        const dst_bits = dst_info.bits;
        const signed = dst_info.signedness == .signed;

        if (self.isA64F16(src_ty)) {
            if (dst_bits <= 64) {
                const dst_sty = self.mapScalarType(dst_ty) orelse return null;
                const f = try self.emitF16ToF32(try self.lowerScalarRef(operand));
                const op: ir.Opcode = if (signed) .float_to_int_s else .float_to_int_u;
                const raw = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = f } });
                return .{ .scalar = try self.canonOddIfNeeded(raw, dst_ty, dst_sty) };
            }
            if (dst_bits > 64 and dst_bits <= 128) {
                const vh = try self.emitPackA64F16Ret(try self.lowerScalarRef(operand));
                const sym_name: [:0]const u8 = if (signed) "__fixhfti" else "__fixunshfti";
                const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, &.{vh});
                const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                    .un = .{ .a = r0 },
                });
                const lo = if (is_be) r1 else r0;
                const hi = try self.canonPairHi(if (is_be) r0 else r1, dst_bits, signed);
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            }
            return null;
        }

        if (self.isA64F80(src_ty) or self.isA64F128(src_ty)) {
            const is_f80 = self.isA64F80(src_ty);
            const v = try self.lowerRef(operand);
            if (v != .pair128) return self.fail("i2f_src");
            var args_buf: [2]InstId = undefined;
            var arg_count: usize = 0;
            if (is_f80) {
                args_buf[0] = v.pair128.lo;
                args_buf[1] = try self.emitMaskF80Hi(v.pair128.hi);
                arg_count = 2;
            } else if (std.zig.target.compilerRtFloatAbi(target, 128) == .soft) {
                args_buf[0] = if (is_be) v.pair128.hi else v.pair128.lo;
                args_buf[1] = if (is_be) v.pair128.lo else v.pair128.hi;
                arg_count = 2;
            } else {
                args_buf[0] = try self.emitPackA64F128Ret(v.pair128.lo, v.pair128.hi);
                arg_count = 1;
            }
            const args = args_buf[0..arg_count];

            if (dst_bits <= 32) {
                const dst_sty = self.mapScalarType(dst_ty) orelse return null;
                const sym_name: [:0]const u8 = if (is_f80)
                    (if (signed) "__fixxfsi" else "__fixunsxfsi")
                else
                    (if (signed) "__fixtfsi" else "__fixunstfsi");
                const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                const r = try self.func.addCall(self.gpa, self.cur_bb, .i32, .extern_sym, sym_id, 0, args);
                const raw = if (dst_sty == .i32) r else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = r } });
                return .{ .scalar = try self.canonOddIfNeeded(raw, dst_ty, dst_sty) };
            }
            if (dst_bits <= 64) {
                const dst_sty = self.mapScalarType(dst_ty) orelse return null;
                const sym_name: [:0]const u8 = if (is_f80)
                    (if (signed) "__fixxfdi" else "__fixunsxfdi")
                else
                    (if (signed) "__fixtfdi" else "__fixunstfdi");
                const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                const r = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, args);
                const raw = if (dst_sty == .i64) r else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = r } });
                return .{ .scalar = try self.canonOddIfNeeded(raw, dst_ty, dst_sty) };
            }
            if (dst_bits > 64 and dst_bits <= 128) {
                const sym_name: [:0]const u8 = if (is_f80)
                    (if (signed) "__fixxfti" else "__fixunsxfti")
                else
                    (if (signed) "__fixtfti" else "__fixunstfti");
                const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, args);
                const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                    .un = .{ .a = r0 },
                });
                const lo = if (is_be) r1 else r0;
                const hi = try self.canonPairHi(if (is_be) r0 else r1, dst_bits, signed);
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            }
            return null;
        }

        if (dst_bits > 64 and dst_bits <= 128) {
            const src_sty = self.mapScalarType(src_ty) orelse return null;
            if (src_sty != .f32 and src_sty != .f64) return null;
            const a = try self.lowerScalarRef(operand);
            const sym_name: [:0]const u8 = if (src_sty == .f32)
                (if (signed) "__fixsfti" else "__fixunssfti")
            else
                (if (signed) "__fixdfti" else "__fixunsdfti");
            const sym_id = try self.func.addExternSym(self.gpa, sym_name);
            const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, &.{a});
            const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                .un = .{ .a = r0 },
            });
            const lo = if (is_be) r1 else r0;
            const hi = try self.canonPairHi(if (is_be) r0 else r1, dst_bits, signed);
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        return null;
    }

    /// Lowers binary `f80`/`f128` arithmetic (`add`/`sub`/`mul`/`div`) on AArch64 to a
    /// direct `.extern_sym` call to the corresponding `compiler_rt` builtin (`__addxf3`,
    /// `__addtf3`, etc.), respecting `std.zig.target.compilerRtFloatAbi` for both `.soft`
    /// (`x0:x1`, `x2:x3` -> `x0:x1`) and `.hard` (`v0`, `v1` -> `v0`) ABIs.
    fn emitA64SoftFloatBinLibcall(
        self: *LowerCtx,
        sym_name: [:0]const u8,
        is_f80: bool,
        a: @FieldType(LoweredVal, "pair128"),
        b: @FieldType(LoweredVal, "pair128"),
    ) LowerError!LoweredVal {
        const target = self.zcu.getTarget();
        const is_soft = std.zig.target.compilerRtFloatAbi(target, if (is_f80) 80 else 128) == .soft;
        const sym_id = try self.func.addExternSym(self.gpa, sym_name);

        if (is_soft) {
            const is_be = !is_f80 and target.cpu.arch.endian() == .big;
            const a_hi = if (is_f80) try self.emitMaskF80Hi(a.hi) else a.hi;
            const b_hi = if (is_f80) try self.emitMaskF80Hi(b.hi) else b.hi;
            const args = if (is_be)
                [4]InstId{ a_hi, a.lo, b_hi, b.lo }
            else
                [4]InstId{ a.lo, a_hi, b.lo, b_hi };
            const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, &args);
            const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                .un = .{ .a = r0 },
            });
            if (is_be) {
                return .{ .pair128 = .{ .lo = r1, .hi = r0 } };
            }
            return .{ .pair128 = .{ .lo = r0, .hi = if (is_f80) try self.emitMaskF80Hi(r1) else r1 } };
        }

        // Hard ABI for `f128` (e.g. `aarch64-linux`): `q0`/`q1` -> `q0`.
        const va = try self.emitPackA64F128Ret(a.lo, a.hi);
        const vb = try self.emitPackA64F128Ret(b.lo, b.hi);
        const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, &.{ va, vb });
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
            .vextract = .{ .a = vr, .elem = .i64, .lane = 0 },
        });
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
            .vextract = .{ .a = vr, .elem = .i64, .lane = 1 },
        });
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }

    /// Lowers ternary `f80`/`f128` fused multiply-add (`mul_add`) on AArch64 to the exact
    /// `compiler_rt` symbol (`__fmax`/`fmaf128`), honoring `compilerRtFloatAbi` for `.soft`
    /// (`x0:x1`, `x2:x3`, `x4:x5`) and `.hard` (`q0`, `q1`, `q2`).
    fn emitA64SoftFloatTerLibcall(
        self: *LowerCtx,
        sym_name: [:0]const u8,
        is_f80: bool,
        a: @FieldType(LoweredVal, "pair128"),
        b: @FieldType(LoweredVal, "pair128"),
        c: @FieldType(LoweredVal, "pair128"),
    ) LowerError!LoweredVal {
        const target = self.zcu.getTarget();
        const is_soft = std.zig.target.compilerRtFloatAbi(target, if (is_f80) 80 else 128) == .soft;
        if (is_soft) {
            const is_be = !is_f80 and target.cpu.arch.endian() == .big;
            const a_hi = if (is_f80) try self.emitMaskF80Hi(a.hi) else a.hi;
            const b_hi = if (is_f80) try self.emitMaskF80Hi(b.hi) else b.hi;
            const c_hi = if (is_f80) try self.emitMaskF80Hi(c.hi) else c.hi;
            const args = if (is_be)
                [6]InstId{ a_hi, a.lo, b_hi, b.lo, c_hi, c.lo }
            else
                [6]InstId{ a.lo, a_hi, b.lo, b_hi, c.lo, c_hi };
            return self.emitA64SoftFloatPairRet(sym_name, is_f80, &args);
        }
        const va = try self.emitPackA64F128Ret(a.lo, a.hi);
        const vb = try self.emitPackA64F128Ret(b.lo, b.hi);
        const vc = try self.emitPackA64F128Ret(c.lo, c.hi);
        return self.emitA64SoftFloatPairRet(sym_name, is_f80, &.{ va, vb, vc });
    }

    /// Lowers `fpext`/`fptrunc` when either source or destination is `f80` or `f128` on AArch64
    /// via a `.extern_sym` call to the exact `compiler_rt` conversion builtin (`__extend*`,
    /// `__trunc*`), honoring `compilerRtFloatAbi` and `f16Conv` (`.hard` on AArch64).
    fn emitA64SoftFloatCastLibcall(
        self: *LowerCtx,
        src_ty: Type,
        dst_ty: Type,
        operand: Air.Inst.Ref,
    ) LowerError!LoweredVal {
        const target = self.zcu.getTarget();
        if (src_ty.zigTypeTag(self.zcu) != .float or dst_ty.zigTypeTag(self.zcu) != .float) {
            return self.fail("fpcast_nonfloat");
        }
        const src_bits = src_ty.floatBits(target);
        const dst_bits = dst_ty.floatBits(target);
        if (src_bits == dst_bits) {
            return self.lowerRef(operand);
        }

        const sym_name: [:0]const u8 = switch (src_bits) {
            16 => switch (dst_bits) {
                80 => "__extendhfxf2",
                128 => "__extendhftf2",
                else => return self.fail("fpcast_dst"),
            },
            32 => switch (dst_bits) {
                80 => "__extendsfxf2",
                128 => "__extendsftf2",
                else => return self.fail("fpcast_dst"),
            },
            64 => switch (dst_bits) {
                80 => "__extenddfxf2",
                128 => "__extenddftf2",
                else => return self.fail("fpcast_dst"),
            },
            80 => switch (dst_bits) {
                16 => "__truncxfhf2",
                32 => "__truncxfsf2",
                64 => "__truncxfdf2",
                128 => "__extendxftf2",
                else => return self.fail("fpcast_dst"),
            },
            128 => switch (dst_bits) {
                16 => "__trunctfhf2",
                32 => "__trunctfsf2",
                64 => "__trunctfdf2",
                80 => "__trunctfxf2",
                else => return self.fail("fpcast_dst"),
            },
            else => return self.fail("fpcast_src"),
        };

        const src_val = try self.lowerRef(operand);
        const is_be = target.cpu.arch.endian() == .big;
        var args_buf: [2]InstId = undefined;
        var arg_count: usize = 0;

        switch (src_bits) {
            16 => {
                if (src_val != .scalar) return self.fail("fpcast_src");
                args_buf[0] = try self.emitPackA64F16Ret(src_val.scalar);
                arg_count = 1;
            },
            32, 64 => {
                if (src_val != .scalar) return self.fail("fpcast_src");
                args_buf[0] = src_val.scalar;
                arg_count = 1;
            },
            80 => {
                if (src_val != .pair128) return self.fail("fpcast_src");
                args_buf[0] = src_val.pair128.lo;
                args_buf[1] = try self.emitMaskF80Hi(src_val.pair128.hi);
                arg_count = 2;
            },
            128 => {
                if (src_val != .pair128) return self.fail("fpcast_src");
                if (std.zig.target.compilerRtFloatAbi(target, 128) == .soft) {
                    args_buf[0] = if (is_be) src_val.pair128.hi else src_val.pair128.lo;
                    args_buf[1] = if (is_be) src_val.pair128.lo else src_val.pair128.hi;
                    arg_count = 2;
                } else {
                    args_buf[0] = try self.emitPackA64F128Ret(src_val.pair128.lo, src_val.pair128.hi);
                    arg_count = 1;
                }
            },
            else => unreachable,
        }

        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
        switch (dst_bits) {
            16 => {
                const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
                const h = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                    .vextract = .{ .a = vr, .elem = .i16, .lane = 0 },
                });
                return .{ .scalar = h };
            },
            32 => {
                const r = try self.func.addCall(self.gpa, self.cur_bb, .f32, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
                return .{ .scalar = r };
            },
            64 => {
                const r = try self.func.addCall(self.gpa, self.cur_bb, .f64, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
                return .{ .scalar = r };
            },
            80 => {
                const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
                const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                    .un = .{ .a = r0 },
                });
                return .{ .pair128 = .{ .lo = r0, .hi = try self.emitMaskF80Hi(r1) } };
            },
            128 => {
                if (std.zig.target.compilerRtFloatAbi(target, 128) == .soft) {
                    const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
                    const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                        .un = .{ .a = r0 },
                    });
                    return if (is_be)
                        .{ .pair128 = .{ .lo = r1, .hi = r0 } }
                    else
                        .{ .pair128 = .{ .lo = r0, .hi = r1 } };
                }
                const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
                const lo = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
                    .vextract = .{ .a = vr, .elem = .i64, .lane = 0 },
                });
                const hi = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
                    .vextract = .{ .a = vr, .elem = .i64, .lane = 1 },
                });
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            },
            else => unreachable,
        }
    }

    /// Emits branchless, zero-libcall IEEE-754 comparison for soft-float types
    /// (`f16`, `f80`, `f128`) given pre-decomposed NaN/zero/sign flags (`.i1`) and
    /// unsigned magnitude ordering (`.i1`). Sharing this logic guarantees identical
    /// signed-zero and NaN semantics across all three formats and keeps `compiler_rt`
    /// free of recursive soft-float libcalls.
    fn emitSoftFloatCmp(
        self: *LowerCtx,
        tag: Air.Inst.Tag,
        a_nan: InstId,
        b_nan: InstId,
        a_zero: InstId,
        b_zero: InstId,
        a_sign: InstId,
        b_sign: InstId,
        mag_eq: InstId,
        mag_lt: InstId,
        mag_gt: InstId,
    ) LowerError!InstId {
        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1);
        const either_nan = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = a_nan, .b = b_nan } });
        const no_nan = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = either_nan, .b = one } });
        const both_zero = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = a_zero, .b = b_zero } });
        const same_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_sign, .b = b_sign } });
        const diff_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_sign, .b = b_sign } });

        const emitEq = struct {
            fn f(ctx: *LowerCtx, no_nan_: InstId, both_zero_: InstId, same_sign_: InstId, mag_eq_: InstId) LowerError!InstId {
                const same_bits = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = mag_eq_, .b = same_sign_ } });
                const raw_eq = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = both_zero_, .b = same_bits } });
                return ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = no_nan_, .b = raw_eq } });
            }
        }.f;

        const emitOrd = struct {
            fn f(
                ctx: *LowerCtx,
                no_nan_: InstId,
                both_zero_: InstId,
                diff_sign_: InstId,
                one_: InstId,
                first_sign: InstId,
                first_mag_lt: InstId,
                first_mag_gt: InstId,
            ) LowerError!InstId {
                // With matching signs: positive values compare `|a| < |b|`, negative
                // values reverse to `|a| > |b|`. With differing signs (and not both zero),
                // `first < second` iff `first` is negative.
                const not_both_zero = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = both_zero_, .b = one_ } });
                const ordered = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = no_nan_, .b = not_both_zero } });
                const same_sign_lt = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .select, .i1, .{
                    .select = .{ .cond = first_sign, .t = first_mag_gt, .f = first_mag_lt },
                });
                const raw_lt = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .select, .i1, .{
                    .select = .{ .cond = diff_sign_, .t = first_sign, .f = same_sign_lt },
                });
                return ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = ordered, .b = raw_lt } });
            }
        }.f;

        return switch (tag) {
            .cmp_eq, .cmp_eq_optimized => emitEq(self, no_nan, both_zero, same_sign, mag_eq),
            .cmp_neq, .cmp_neq_optimized => blk: {
                const eq = try emitEq(self, no_nan, both_zero, same_sign, mag_eq);
                break :blk self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = eq, .b = one } });
            },
            .cmp_lt, .cmp_lt_optimized => emitOrd(self, no_nan, both_zero, diff_sign, one, a_sign, mag_lt, mag_gt),
            .cmp_lte, .cmp_lte_optimized => blk: {
                const lt = try emitOrd(self, no_nan, both_zero, diff_sign, one, a_sign, mag_lt, mag_gt);
                const eq = try emitEq(self, no_nan, both_zero, same_sign, mag_eq);
                break :blk self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = lt, .b = eq } });
            },
            .cmp_gt, .cmp_gt_optimized => emitOrd(self, no_nan, both_zero, diff_sign, one, b_sign, mag_gt, mag_lt),
            .cmp_gte, .cmp_gte_optimized => blk: {
                const gt = try emitOrd(self, no_nan, both_zero, diff_sign, one, b_sign, mag_gt, mag_lt);
                const eq = try emitEq(self, no_nan, both_zero, same_sign, mag_eq);
                break :blk self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = gt, .b = eq } });
            },
            else => unreachable,
        };
    }

    /// Computes unsigned `(hi, lo)` magnitude relations (`mag_eq`, `mag_lt`, `mag_gt`)
    /// for decomposed `f128`/`f80` pairs.
    fn emitPairMagCmp(
        self: *LowerCtx,
        a_hi: InstId,
        a_lo: InstId,
        b_hi: InstId,
        b_lo: InstId,
    ) LowerError!struct { eq: InstId, lt: InstId, gt: InstId } {
        const hi_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_hi, .b = b_hi } });
        const lo_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_lo, .b = b_lo } });
        const mag_eq = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_eq } });
        const hi_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_hi, .b = b_hi } });
        const lo_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const mag_lt = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_lt, .f = hi_lt } });
        const hi_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_hi, .b = b_hi } });
        const lo_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_lo, .b = b_lo } });
        const mag_gt = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_gt, .f = hi_gt } });
        return .{ .eq = mag_eq, .lt = mag_lt, .gt = mag_gt };
    }

    const SoftFloatDecomp = struct {
        mag_hi: InstId,
        sign: InstId,
        is_nan: InstId,
        is_zero: InstId,
    };

    /// Decomposes an `f128` `(lo, hi)` pair into unsigned magnitude high limb, sign, NaN, and zero flags.
    fn decomposeSoftF128(self: *LowerCtx, lo: InstId, hi: InstId) LowerError!SoftFloatDecomp {
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        const abs_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
        const mant_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x0000_FFFF_FFFF_FFFF);
        const exp_inf = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF);
        const sh_sign = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
        const sh_exp = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 48);

        const sign_bit = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = hi, .b = sh_sign } });
        const sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sign_bit, .b = zero } });
        const abs_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = abs_mask } });
        const exp = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = abs_hi, .b = sh_exp } });
        const mant_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = abs_hi, .b = mant_mask } });
        const mant_any = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = mant_hi, .b = lo } });
        const is_exp_inf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_inf } });
        const has_mant = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = mant_any, .b = zero } });
        const is_nan = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_mant } });
        const abs_or_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = abs_hi, .b = lo } });
        const is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = abs_or_lo, .b = zero } });
        return .{ .mag_hi = abs_hi, .sign = sign, .is_nan = is_nan, .is_zero = is_zero };
    }

    /// Decomposes an `f80` `(mant, exp_sign)` pair into masked exponent, sign, NaN, and zero flags.
    /// Masks `hi` to 16 bits so any junk upper 48 bits in the container register cannot affect
    /// sign, exponent, zero, or NaN classification.
    fn decomposeSoftF80(self: *LowerCtx, mant: InstId, hi: InstId) LowerError!SoftFloatDecomp {
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        const es_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xFFFF);
        const exp_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF);
        const frac_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
        const sh_sign = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 15);

        const es = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = es_mask } });
        const sign_bit = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = es, .b = sh_sign } });
        const sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sign_bit, .b = zero } });
        const exp = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = es, .b = exp_mask } });
        const frac = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = mant, .b = frac_mask } });
        const is_exp_inf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_mask } });
        const has_frac = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = frac, .b = zero } });
        const is_nan = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_frac } });
        const exp_or_mant = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = exp, .b = mant } });
        const is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp_or_mant, .b = zero } });
        return .{ .mag_hi = exp, .sign = sign, .is_nan = is_nan, .is_zero = is_zero };
    }

    /// Lowers AArch64 `f128` comparisons via branchless integer operations on `(lo, hi)`.
    fn lowerCmpSoftF128(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!InstId {
        const a = try self.lowerPair128Ref(lhs_ref);
        const b = try self.lowerPair128Ref(rhs_ref);
        const da = try self.decomposeSoftF128(a.lo, a.hi);
        const db = try self.decomposeSoftF128(b.lo, b.hi);
        const mag = try self.emitPairMagCmp(da.mag_hi, a.lo, db.mag_hi, b.lo);
        return self.emitSoftFloatCmp(tag, da.is_nan, db.is_nan, da.is_zero, db.is_zero, da.sign, db.sign, mag.eq, mag.lt, mag.gt);
    }

    /// Lowers AArch64 `f80` comparisons via branchless integer operations on `(mant, exp_sign)`.
    fn lowerCmpSoftF80(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!InstId {
        const a = try self.lowerPair128Ref(lhs_ref);
        const b = try self.lowerPair128Ref(rhs_ref);
        const da = try self.decomposeSoftF80(a.lo, a.hi);
        const db = try self.decomposeSoftF80(b.lo, b.hi);
        const mag = try self.emitPairMagCmp(da.mag_hi, a.lo, db.mag_hi, b.lo);
        return self.emitSoftFloatCmp(tag, da.is_nan, db.is_nan, da.is_zero, db.is_zero, da.sign, db.sign, mag.eq, mag.lt, mag.gt);
    }

    /// Lowers AArch64 `f80`/`f128` `@min`/`@max` via branchless IEEE-754 `minNum`/`maxNum`:
    /// if one operand is NaN the other is returned; for `±0.0`, `@min` returns `-0.0` and
    /// `@max` returns `+0.0`.
    fn lowerMinMaxSoftFloat(self: *LowerCtx, tag: Air.Inst.Tag, is_f80: bool, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const a = try self.lowerPair128Ref(lhs_ref);
        const b = try self.lowerPair128Ref(rhs_ref);
        const da = if (is_f80) try self.decomposeSoftF80(a.lo, a.hi) else try self.decomposeSoftF128(a.lo, a.hi);
        const db = if (is_f80) try self.decomposeSoftF80(b.lo, b.hi) else try self.decomposeSoftF128(b.lo, b.hi);
        const mag = try self.emitPairMagCmp(da.mag_hi, a.lo, db.mag_hi, b.lo);
        const cmp_tag: Air.Inst.Tag = if (tag == .min) .cmp_lt else .cmp_gt;
        const ord_pick = try self.emitSoftFloatCmp(cmp_tag, da.is_nan, db.is_nan, da.is_zero, db.is_zero, da.sign, db.sign, mag.eq, mag.lt, mag.gt);
        const both_zero = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = da.is_zero, .b = db.is_zero } });
        const zero_pick_a = if (tag == .min) da.sign else db.sign;
        const ord_or_zero = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{
            .select = .{ .cond = both_zero, .t = zero_pick_a, .f = ord_pick },
        });
        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1);
        const a_not_nan = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = da.is_nan, .b = one } });
        const b_nan_or_ord = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = db.is_nan, .b = ord_or_zero } });
        const pick_a = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = a_not_nan, .b = b_nan_or_ord } });
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = pick_a, .t = a.lo, .f = b.lo } });
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = pick_a, .t = a.hi, .f = b.hi } });
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }

    /// Lowers AArch64 `f16` comparisons via branchless 16-bit integer operations.
    fn lowerCmpSoftF16(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!InstId {
        const a = try self.lowerScalarRef(lhs_ref);
        const b = try self.lowerScalarRef(rhs_ref);
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 0);
        const abs_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 0x7FFF);
        const inf_bits = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 0x7C00);
        const sh_sign = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 15);

        const a_sign_bit = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i16, .{ .bin = .{ .a = a, .b = sh_sign } });
        const b_sign_bit = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i16, .{ .bin = .{ .a = b, .b = sh_sign } });
        const a_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_sign_bit, .b = zero } });
        const b_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b_sign_bit, .b = zero } });
        const a_abs = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i16, .{ .bin = .{ .a = a, .b = abs_mask } });
        const b_abs = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i16, .{ .bin = .{ .a = b, .b = abs_mask } });
        const a_nan = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_abs, .b = inf_bits } });
        const b_nan = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = b_abs, .b = inf_bits } });
        const a_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_abs, .b = zero } });
        const b_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b_abs, .b = zero } });
        const mag_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_abs, .b = b_abs } });
        const mag_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_abs, .b = b_abs } });
        const mag_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_abs, .b = b_abs } });
        return self.emitSoftFloatCmp(tag, a_nan, b_nan, a_zero, b_zero, a_sign, b_sign, mag_eq, mag_lt, mag_gt);
    }

    /// Converts an IEEE-754 binary16 bit pattern (`.i16`) to `.f32` using pure branchless
    /// integer operations (zero libcalls, zero `FEAT_FP16` instructions). Exact for all
    /// 65,536 `f16` values; sNaN inputs are quieted by setting bit 22 (`0x0040_0000`).
    fn emitF16ToF32(self: *LowerCtx, h: InstId) LowerError!InstId {
        const w = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i32, .{ .un = .{ .a = h } });
        const c0 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0);
        const c10 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 10);
        const c13 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 13);
        const c16 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 16);
        const c21 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 21);
        const c23 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 23);
        const c112 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 112);
        const c113 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 113);
        const m_sign = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0x8000);
        const m_exp = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0x1F);
        const m_mant = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0x03FF);
        const c_inf = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0x7F80_0000);
        const c_qnan = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0x7FC0_0000);

        const sign_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i32, .{ .bin = .{ .a = w, .b = m_sign } });
        const sign = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = sign_lo, .b = c16 } });
        const exp_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i32, .{ .bin = .{ .a = w, .b = c10 } });
        const exp = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i32, .{ .bin = .{ .a = exp_sh, .b = m_exp } });
        const mant = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i32, .{ .bin = .{ .a = w, .b = m_mant } });
        const mant_sh13 = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = mant, .b = c13 } });

        // Normal case: rebias exponent from 15 to 127 (+112) and shift mantissa left by 13.
        const norm_exp_val = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i32, .{ .bin = .{ .a = exp, .b = c112 } });
        const norm_exp = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = norm_exp_val, .b = c23 } });
        const norm = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{ .bin = .{ .a = norm_exp, .b = mant_sh13 } });

        // Subnormal case: `mant` is in 1..1023 so `clz32(mant)` is in 22..31 and `shift` is in 1..10.
        // (`mant == 0` yields `shift == 11`, harmless because it is masked out by `mant_is_zero`.)
        const lz = try self.func.appendInst(self.gpa, self.cur_bb, .clz, .i32, .{ .un = .{ .a = mant } });
        const shift = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{ .bin = .{ .a = lz, .b = c21 } });
        const sub_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = mant, .b = shift } });
        const sub_masked = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i32, .{ .bin = .{ .a = sub_sh, .b = m_mant } });
        const sub_mant = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = sub_masked, .b = c13 } });
        const sub_exp_val = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{ .bin = .{ .a = c113, .b = shift } });
        const sub_exp = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = sub_exp_val, .b = c23 } });
        const sub = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{ .bin = .{ .a = sub_exp, .b = sub_mant } });

        const mant_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mant, .b = c0 } });
        const exp_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = c0 } });
        const exp_is_max = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = m_exp } });
        const nan_bits = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{ .bin = .{ .a = c_qnan, .b = mant_sh13 } });
        const inf_or_nan = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i32, .{ .select = .{ .cond = mant_is_zero, .t = c_inf, .f = nan_bits } });
        const zero_or_sub = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i32, .{ .select = .{ .cond = mant_is_zero, .t = c0, .f = sub } });
        const finite = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i32, .{ .select = .{ .cond = exp_is_zero, .t = zero_or_sub, .f = norm } });
        const mag = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i32, .{ .select = .{ .cond = exp_is_max, .t = inf_or_nan, .f = finite } });
        const bits = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{ .bin = .{ .a = sign, .b = mag } });
        return self.func.appendInst(self.gpa, self.cur_bb, .bitcast, .f32, .{ .un = .{ .a = bits } });
    }

    /// Converts `.f32` or `.f64` directly to an IEEE-754 binary16 bit pattern (`.i16`) with
    /// exact round-to-nearest-even semantics using pure branchless integer operations. Converting
    /// `.f64` directly avoids `f64 -> f32 -> f16` double rounding.
    fn emitFloatToF16(self: *LowerCtx, f: InstId, src_sty: ScalarType) LowerError!InstId {
        const is_f64 = src_sty == .f64;
        const inty: ScalarType = if (is_f64) .i64 else .i32;
        const exp_shift: u64 = if (is_f64) 52 else 23;
        const exp_mask: u64 = if (is_f64) 0x7FF else 0xFF;
        const exp_bias: u64 = exp_mask >> 1;
        const sign_shift: u64 = if (is_f64) 48 else 16;
        const mant_mask: u64 = (@as(u64, 1) << @intCast(exp_shift)) - 1;
        const implicit_bit: u64 = @as(u64, 1) << @intCast(exp_shift);
        const bias_diff: u64 = exp_bias - 15;
        const min_norm_exp: u64 = exp_bias - 14;
        const max_norm_exp: u64 = exp_bias + 15;
        const min_sub_exp: u64 = exp_bias - 25;
        const mant_drop: u64 = exp_shift - 10;
        const drop_mask: u64 = (@as(u64, 1) << @intCast(mant_drop)) - 1;
        const drop_half: u64 = @as(u64, 1) << @intCast(mant_drop - 1);
        const sub_rsh_base: u64 = min_norm_exp + mant_drop;
        const rsh_lo: u64 = mant_drop + 1;
        const rsh_hi: u64 = exp_shift + 1;

        const bits = try self.func.appendInst(self.gpa, self.cur_bb, .bitcast, inty, .{ .un = .{ .a = f } });
        const c0 = try self.func.addIconst(self.gpa, self.cur_bb, inty, 0);
        const c1 = try self.func.addIconst(self.gpa, self.cur_bb, inty, 1);
        const c10 = try self.func.addIconst(self.gpa, self.cur_bb, inty, 10);
        const c_sign_sh = try self.func.addIconst(self.gpa, self.cur_bb, inty, sign_shift);
        const c_sign_mask = try self.func.addIconst(self.gpa, self.cur_bb, inty, 0x8000);
        const c_exp_sh = try self.func.addIconst(self.gpa, self.cur_bb, inty, exp_shift);
        const c_exp_mask = try self.func.addIconst(self.gpa, self.cur_bb, inty, exp_mask);
        const c_mant_mask = try self.func.addIconst(self.gpa, self.cur_bb, inty, mant_mask);
        const c_implicit = try self.func.addIconst(self.gpa, self.cur_bb, inty, implicit_bit);
        const c_bias_diff = try self.func.addIconst(self.gpa, self.cur_bb, inty, bias_diff);
        const c_min_norm = try self.func.addIconst(self.gpa, self.cur_bb, inty, min_norm_exp);
        const c_max_norm = try self.func.addIconst(self.gpa, self.cur_bb, inty, max_norm_exp);
        const c_min_sub = try self.func.addIconst(self.gpa, self.cur_bb, inty, min_sub_exp);
        const c_mant_drop = try self.func.addIconst(self.gpa, self.cur_bb, inty, mant_drop);
        const c_drop_mask = try self.func.addIconst(self.gpa, self.cur_bb, inty, drop_mask);
        const c_drop_half = try self.func.addIconst(self.gpa, self.cur_bb, inty, drop_half);
        const c_rsh_base = try self.func.addIconst(self.gpa, self.cur_bb, inty, sub_rsh_base);
        const c_rsh_lo = try self.func.addIconst(self.gpa, self.cur_bb, inty, rsh_lo);
        const c_rsh_hi = try self.func.addIconst(self.gpa, self.cur_bb, inty, rsh_hi);
        const c_h_mant_mask = try self.func.addIconst(self.gpa, self.cur_bb, inty, 0x03FF);
        const c_h_inf = try self.func.addIconst(self.gpa, self.cur_bb, inty, 0x7C00);
        const c_h_qnan = try self.func.addIconst(self.gpa, self.cur_bb, inty, 0x7E00);

        const sign_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, inty, .{ .bin = .{ .a = bits, .b = c_sign_sh } });
        const sign = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = sign_sh, .b = c_sign_mask } });
        const exp_sh_v = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, inty, .{ .bin = .{ .a = bits, .b = c_exp_sh } });
        const exp = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = exp_sh_v, .b = c_exp_mask } });
        const mant = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = bits, .b = c_mant_mask } });
        const mant_kept = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, inty, .{ .bin = .{ .a = mant, .b = c_mant_drop } });

        // Normal range: round-to-nearest-even; mantissa carry naturally increments exponent
        // and overflows `exp == max_norm_exp, mant == 0x3FF` straight into `0x7C00` (inf).
        const h_exp_val = try self.func.appendInst(self.gpa, self.cur_bb, .sub, inty, .{ .bin = .{ .a = exp, .b = c_bias_diff } });
        const h_exp = try self.func.appendInst(self.gpa, self.cur_bb, .shl, inty, .{ .bin = .{ .a = h_exp_val, .b = c10 } });
        const n_rem = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = mant, .b = c_drop_mask } });
        const n_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = n_rem, .b = c_drop_half } });
        const n_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n_rem, .b = c_drop_half } });
        const n_lsb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = mant_kept, .b = c1 } });
        const n_odd = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = n_lsb, .b = c0 } });
        const n_tie = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = n_eq, .b = n_odd } });
        const n_rnd = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = n_gt, .b = n_tie } });
        const n_rnd_i = try self.func.appendInst(self.gpa, self.cur_bb, .zext, inty, .{ .un = .{ .a = n_rnd } });
        const norm_base = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, inty, .{ .bin = .{ .a = h_exp, .b = mant_kept } });
        const norm = try self.func.appendInst(self.gpa, self.cur_bb, .add, inty, .{ .bin = .{ .a = norm_base, .b = n_rnd_i } });

        // Subnormal range (`min_sub_exp <= exp < min_norm_exp`): clamp `rsh` into `[rsh_lo, rsh_hi]`
        // so out-of-range inputs never invoke modulo-width shift behavior.
        const full_mant = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, inty, .{ .bin = .{ .a = mant, .b = c_implicit } });
        const rsh_raw = try self.func.appendInst(self.gpa, self.cur_bb, .sub, inty, .{ .bin = .{ .a = c_rsh_base, .b = exp } });
        const is_below_sub = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = exp, .b = c_min_sub } });
        const is_ge_norm = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = exp, .b = c_min_norm } });
        const rsh_c1 = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_below_sub, .t = c_rsh_hi, .f = rsh_raw } });
        const rsh = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_ge_norm, .t = c_rsh_lo, .f = rsh_c1 } });
        const s_kept = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, inty, .{ .bin = .{ .a = full_mant, .b = rsh } });
        const s_pow = try self.func.appendInst(self.gpa, self.cur_bb, .shl, inty, .{ .bin = .{ .a = c1, .b = rsh } });
        const s_mask = try self.func.appendInst(self.gpa, self.cur_bb, .sub, inty, .{ .bin = .{ .a = s_pow, .b = c1 } });
        const rsh_m1 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, inty, .{ .bin = .{ .a = rsh, .b = c1 } });
        const s_half = try self.func.appendInst(self.gpa, self.cur_bb, .shl, inty, .{ .bin = .{ .a = c1, .b = rsh_m1 } });
        const s_rem = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = full_mant, .b = s_mask } });
        const s_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s_rem, .b = s_half } });
        const s_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = s_rem, .b = s_half } });
        const s_lsb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = s_kept, .b = c1 } });
        const s_odd = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = s_lsb, .b = c0 } });
        const s_tie = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = s_eq, .b = s_odd } });
        const s_rnd = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = s_gt, .b = s_tie } });
        const s_rnd_i = try self.func.appendInst(self.gpa, self.cur_bb, .zext, inty, .{ .un = .{ .a = s_rnd } });
        const sub = try self.func.appendInst(self.gpa, self.cur_bb, .add, inty, .{ .bin = .{ .a = s_kept, .b = s_rnd_i } });

        const mant_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mant, .b = c0 } });
        const is_inf_nan = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = c_exp_mask } });
        const is_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = exp, .b = c_max_norm } });
        const nan_payload = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = mant_kept, .b = c_h_mant_mask } });
        const nan_bits = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, inty, .{ .bin = .{ .a = c_h_qnan, .b = nan_payload } });
        const inf_or_nan = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = mant_is_zero, .t = c_h_inf, .f = nan_bits } });
        const sub_or_zero = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_below_sub, .t = c0, .f = sub } });
        const fin_low = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_ge_norm, .t = norm, .f = sub_or_zero } });
        const finite = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_ovf, .t = c_h_inf, .f = fin_low } });
        const mag = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_inf_nan, .t = inf_or_nan, .f = finite } });
        const res = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, inty, .{ .bin = .{ .a = sign, .b = mag } });
        return self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = res } });
    }

    /// Computes the two's-complement negation of a 128-bit `(lo, hi)` pair.
    fn emitPairNeg128(self: *LowerCtx, lo: InstId, hi: InstId) LowerError!struct { lo: InstId, hi: InstId } {
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
        const inv_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, .i64, .{ .un = .{ .a = lo } });
        const inv_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, .i64, .{ .un = .{ .a = hi } });
        const neg_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = inv_lo, .b = one } });
        const carry = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .eq, .a = neg_lo, .b = zero },
        });
        const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = carry } });
        const neg_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = inv_hi, .b = carry_i64 } });
        return .{ .lo = neg_lo, .hi = neg_hi };
    }

    /// Computes the exact unsigned 128-bit product `(lo, hi)` and overflow bit for two
    /// 64-bit limb pairs. Overflow fires if any term contributes at or above bit 128.
    fn emitPairMulU128WithOvf(
        self: *LowerCtx,
        a_lo: InstId,
        a_hi: InstId,
        b_lo: InstId,
        b_hi: InstId,
    ) LowerError!struct { lo: InstId, hi: InstId, ovf: InstId } {
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        const p_lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const p00_hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const p01_lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a_lo, .b = b_hi } });
        const p01_hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a_lo, .b = b_hi } });
        const p10_lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a_hi, .b = b_lo } });
        const p10_hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a_hi, .b = b_lo } });
        const t1 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = p00_hi, .b = p01_lo } });
        const c1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = t1, .b = p00_hi } });
        const p_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = t1, .b = p10_lo } });
        const c2 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_hi, .b = t1 } });
        const a_hi_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_hi, .b = zero } });
        const b_hi_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b_hi, .b = zero } });
        const both_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = a_hi_nz, .b = b_hi_nz } });
        const p01_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p01_hi, .b = zero } });
        const p10_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p10_hi, .b = zero } });
        var ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = both_hi, .b = c1 } });
        ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = ovf, .b = c2 } });
        ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = ovf, .b = p01_ovf } });
        ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = ovf, .b = p10_ovf } });
        return .{ .lo = p_lo, .hi = p_hi, .ovf = ovf };
    }

    /// Lowers `add_with_overflow` / `sub_with_overflow` / `mul_with_overflow` for
    /// `65..128`-bit integer pairs, storing the resulting `{ int, u1 }` tuple in a stack slot.
    fn lowerPairWithOverflow(
        self: *LowerCtx,
        tag: Air.Inst.Tag,
        res_ty: Type,
        lhs_ty: Type,
        bits: u16,
        lhs_ref: Air.Inst.Ref,
        rhs_ref: Air.Inst.Ref,
    ) LowerError!LoweredVal {
        const zcu = self.zcu;
        if (tag != .add_with_overflow and tag != .sub_with_overflow and tag != .mul_with_overflow) {
            return self.fail("ovf_pair_op");
        }
        const signed = self.isSignedIntType(lhs_ty);
        const a_raw = try self.lowerPair128Ref(lhs_ref);
        const b_raw = try self.lowerPair128Ref(rhs_ref);
        const a_lo = a_raw.lo;
        const b_lo = b_raw.lo;
        const a_hi = try self.canonPairHi(a_raw.hi, bits, signed);
        const b_hi = try self.canonPairHi(b_raw.hi, bits, signed);

        const res_lo: InstId, const res_hi: InstId, const ovf: InstId = switch (tag) {
            .add_with_overflow => blk: {
                const sum_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
                const carry1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum_lo, .b = a_lo } });
                const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = carry1 } });
                const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
                const r_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry_i64 } });
                const ovf_full: InstId = if (!signed) o: {
                    const c_hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi0, .b = a_hi } });
                    const c_hi1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = r_hi, .b = hi0 } });
                    break :o try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = c_hi0, .b = c_hi1 } });
                } else o: {
                    const xa = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = a_hi } });
                    const xb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = b_hi } });
                    const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = xa, .b = xb } });
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    break :o try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                };
                const canon_hi = try self.canonPairHi(r_hi, bits, signed);
                const o: InstId = if (bits == 128)
                    ovf_full
                else
                    try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r_hi, .b = canon_hi } });
                break :blk .{ sum_lo, canon_hi, o };
            },
            .sub_with_overflow => blk: {
                const borrow1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
                const borrow_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = borrow1 } });
                const diff_lo = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
                const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
                const r_hi = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow_i64 } });
                const ovf_full: InstId = if (!signed) o: {
                    const b_hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_hi, .b = b_hi } });
                    const b_hi1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi0, .b = borrow_i64 } });
                    break :o try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = b_hi0, .b = b_hi1 } });
                } else o: {
                    const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
                    const xad = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = r_hi } });
                    const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = xab, .b = xad } });
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    break :o try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                };
                const canon_hi = try self.canonPairHi(r_hi, bits, signed);
                const o: InstId = if (bits == 128 or !signed)
                    ovf_full
                else
                    try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r_hi, .b = canon_hi } });
                break :blk .{ diff_lo, canon_hi, o };
            },
            .mul_with_overflow => blk: {
                if (!signed) {
                    const m = try self.emitPairMulU128WithOvf(a_lo, a_hi, b_lo, b_hi);
                    const canon_hi = try self.canonPairHi(m.hi, bits, false);
                    const o: InstId = if (bits == 128) m.ovf else o_odd: {
                        const hi_trunc = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m.hi, .b = canon_hi } });
                        break :o_odd try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = m.ovf, .b = hi_trunc } });
                    };
                    break :blk .{ m.lo, canon_hi, o };
                }
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                const neg_a = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a_hi, .b = zero } });
                const neg_b = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = b_hi, .b = zero } });
                const neg_res = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = neg_a, .b = neg_b } });
                const na = try self.emitPairNeg128(a_lo, a_hi);
                const nb = try self.emitPairNeg128(b_lo, b_hi);
                const abs_a_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_a, .t = na.lo, .f = a_lo } });
                const abs_a_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_a, .t = na.hi, .f = a_hi } });
                const abs_b_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_b, .t = nb.lo, .f = b_lo } });
                const abs_b_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_b, .t = nb.hi, .f = b_hi } });
                const m = try self.emitPairMulU128WithOvf(abs_a_lo, abs_a_hi, abs_b_lo, abs_b_hi);
                const nm = try self.emitPairNeg128(m.lo, m.hi);
                const p_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_res, .t = nm.lo, .f = m.lo } });
                const p_hi_raw = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_res, .t = nm.hi, .f = m.hi } });
                const p_hi = try self.canonPairHi(p_hi_raw, bits, true);
                const hi_bits: u16 = bits - 64;
                const sign_hi_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, @as(u64, 1) << @intCast(hi_bits - 1));
                const ovf_pos = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = m.hi, .b = sign_hi_c } });
                const gt_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = m.hi, .b = sign_hi_c } });
                const eq_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m.hi, .b = sign_hi_c } });
                const lo_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m.lo, .b = zero } });
                const eq_and_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = eq_sign, .b = lo_nz } });
                const ovf_neg = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = gt_sign, .b = eq_and_lo } });
                const ovf_sign = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{ .select = .{ .cond = neg_res, .t = ovf_neg, .f = ovf_pos } });
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = m.ovf, .b = ovf_sign } });
                break :blk .{ p_lo, p_hi, o };
            },
            else => unreachable,
        };

        const slot_ptr = try self.allocSlotForType(res_ty);
        const al = res_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const flags = memFlagsForAlign(al, false);
        const off0 = res_ty.structFieldOffset(0, zcu);
        const off1 = res_ty.structFieldOffset(1, zcu);
        try self.emitStoreVal(slot_ptr, @intCast(off0), lhs_ty, .{ .pair128 = .{ .lo = res_lo, .hi = res_hi } }, subFlags(flags, off0), false);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = ovf, .off = @intCast(off1), .flags = subFlags(flags, off1) },
        });
        return .{ .mem = .{ .ptr = slot_ptr, .ty = res_ty } };
    }

    fn lowerWithOverflow(self: *LowerCtx, tag: Air.Inst.Tag, res_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const zcu = self.zcu;
        const lhs_ty = self.air.typeOf(lhs_ref, self.ip);
        if (self.pairIntBits(lhs_ty)) |bits| {
            return self.lowerPairWithOverflow(tag, res_ty, lhs_ty, bits, lhs_ref, rhs_ref);
        }
        const sty = self.mapScalarType(lhs_ty) orelse return self.fail("ovf_ty");
        if (!sty.isInt() or sty == .i1) return self.fail("ovf_nonint");
        const signed = self.isSignedIntType(lhs_ty);
        const a = try self.lowerScalarRef(lhs_ref);

        const res: InstId, const ovf: InstId = if (self.oddSignedBits(lhs_ty)) |ob| blk_sodd: {
            // Odd-width signed ints live in the next power-of-two container (`ob < sty_bits`).
            // Sign-extending both operands guarantees `a + b` / `a - b` cannot wrap the container,
            // and comparing the raw result against its re-sign-extended canonical form detects
            // exact signed overflow/underflow for every `i2..i63`.
            const am = try self.sextOddIfNeeded(a, lhs_ty, sty);
            break :blk_sodd switch (tag) {
                .add_with_overflow => blk: {
                    const bm = try self.sextOddIfNeeded(try self.lowerScalarRef(rhs_ref), lhs_ty, sty);
                    const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = am, .b = bm } });
                    const r = try self.sextOddIfNeeded(s, lhs_ty, sty);
                    const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = s, .b = r } });
                    break :blk .{ r, o };
                },
                .sub_with_overflow => blk: {
                    const bm = try self.sextOddIfNeeded(try self.lowerScalarRef(rhs_ref), lhs_ty, sty);
                    const d = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = am, .b = bm } });
                    const r = try self.sextOddIfNeeded(d, lhs_ty, sty);
                    const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = d, .b = r } });
                    break :blk .{ r, o };
                },
                .mul_with_overflow => blk: {
                    const bm = try self.sextOddIfNeeded(try self.lowerScalarRef(rhs_ref), lhs_ty, sty);
                    if (ob <= 31) {
                        const a64 = if (sty == .i64) am else try self.func.appendInst(self.gpa, self.cur_bb, .sext, .i64, .{ .un = .{ .a = am } });
                        const b64 = if (sty == .i64) bm else try self.func.appendInst(self.gpa, self.cur_bb, .sext, .i64, .{ .un = .{ .a = bm } });
                        const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
                        const p_sty = if (sty == .i64) p64 else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, sty, .{ .un = .{ .a = p64 } });
                        const r = try self.sextOddIfNeeded(p_sty, lhs_ty, sty);
                        const r64 = if (sty == .i64) r else try self.func.appendInst(self.gpa, self.cur_bb, .sext, .i64, .{ .un = .{ .a = r } });
                        const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p64, .b = r64 } });
                        break :blk .{ r, o };
                    }
                    const lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = am, .b = bm } });
                    const hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_s, .i64, .{ .bin = .{ .a = am, .b = bm } });
                    const r = try self.sextOddIfNeeded(lo, lhs_ty, .i64);
                    const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                    const exp_hi = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = r, .b = c63 } });
                    const hi_bad = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = exp_hi } });
                    const lo_bad = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = lo, .b = r } });
                    const o = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = hi_bad, .b = lo_bad } });
                    break :blk .{ r, o };
                },
                .shl_with_overflow => blk: {
                    const sh = try self.lowerShiftAmount(rhs_ref, sty);
                    const raw_r = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = am, .b = sh } });
                    const r = try self.sextOddIfNeeded(raw_r, lhs_ty, sty);
                    const back = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, sty, .{ .bin = .{ .a = r, .b = sh } });
                    const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = back, .b = am } });
                    break :blk .{ r, o };
                },
                else => return self.fail("odd_signed_ovf"),
            };
        } else if (self.oddUnsignedBits(lhs_ty)) |ob| blk_odd: {
            // Odd-width unsigned ints live in the next power-of-two container (`ob < sty_bits`).
            // Mask both operands so dirty upper bits cannot affect arithmetic or overflow flags,
            // and mask the wrapped result back to `0..all_ones`.
            const all_ones: u64 = (@as(u64, 1) << @intCast(ob)) - 1;
            const max_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
            break :blk_odd switch (tag) {
                .add_with_overflow => blk: {
                    const am = try self.maskOddIfNeeded(a, lhs_ty, sty);
                    const raw_b = try self.lowerScalarRef(rhs_ref);
                    const bm = try self.maskOddIfNeeded(raw_b, lhs_ty, sty);
                    const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = am, .b = bm } });
                    const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = max_c } });
                    const r = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = s, .b = max_c } });
                    break :blk .{ r, o };
                },
                .sub_with_overflow => blk: {
                    const am = try self.maskOddIfNeeded(a, lhs_ty, sty);
                    const raw_b = try self.lowerScalarRef(rhs_ref);
                    const bm = try self.maskOddIfNeeded(raw_b, lhs_ty, sty);
                    const d = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = am, .b = bm } });
                    const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = am, .b = bm } });
                    const r = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = d, .b = max_c } });
                    break :blk .{ r, o };
                },
                .mul_with_overflow => blk: {
                    const am = try self.maskOddIfNeeded(a, lhs_ty, sty);
                    const raw_b = try self.lowerScalarRef(rhs_ref);
                    const bm = try self.maskOddIfNeeded(raw_b, lhs_ty, sty);
                    const m = try self.emitOddUnsignedMulOvf(sty, ob, am, bm);
                    const r = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = m.lo, .b = max_c } });
                    break :blk .{ r, m.ovf };
                },
                .shl_with_overflow => blk: {
                    const am = try self.maskOddIfNeeded(a, lhs_ty, sty);
                    const sh = try self.lowerShiftAmount(rhs_ref, sty);
                    const raw_r = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = am, .b = sh } });
                    const r = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = raw_r, .b = max_c } });
                    const back = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, sty, .{ .bin = .{ .a = r, .b = sh } });
                    const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = back, .b = am } });
                    break :blk .{ r, o };
                },
                else => return self.fail("ovf_odd"),
            };
        } else switch (tag) {
            .add_with_overflow => blk: {
                const b = try self.lowerScalarRef(rhs_ref);
                const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
                const o = if (!signed)
                    try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = a } })
                else ov: {
                    // Signed add overflow iff ((s ^ a) & (s ^ b)) < 0
                    const xa = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = a } });
                    const xb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = b } });
                    const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xa, .b = xb } });
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                    break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                };
                break :blk .{ s, o };
            },
            .sub_with_overflow => blk: {
                const b = try self.lowerScalarRef(rhs_ref);
                const d = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
                const o = if (!signed)
                    try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } })
                else ov: {
                    // Signed sub overflow iff ((a ^ b) & (a ^ d)) < 0
                    const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
                    const xad = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = d } });
                    const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xab, .b = xad } });
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                    break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                };
                break :blk .{ d, o };
            },
            .mul_with_overflow => blk: {
                const b = try self.lowerScalarRef(rhs_ref);
                const p = try self.func.appendInst(self.gpa, self.cur_bb, .mul, sty, .{ .bin = .{ .a = a, .b = b } });
                const bits = sty.bitSize(self.target);
                const o: InstId = if (bits < 64) ov: {
                    const ext_op: ir.Opcode = if (signed) .sext else .zext;
                    const a64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = a } });
                    const b64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = b } });
                    const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
                    const p_ext = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = p } });
                    break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p64, .b = p_ext } });
                } else ov: {
                    const hi = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .mul_hi_s else .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
                    const expected_hi = if (signed) exp: {
                        const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                        break :exp try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = p, .b = c63 } });
                    } else try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = expected_hi } });
                };
                break :blk .{ p, o };
            },
            .shl_with_overflow => blk: {
                const sh = try self.lowerShiftAmount(rhs_ref, sty);
                const r = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = a, .b = sh } });
                const back = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .shr_s else .shr_u, sty, .{ .bin = .{ .a = r, .b = sh } });
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = back, .b = a } });
                break :blk .{ r, o };
            },
            else => unreachable,
        };

        const slot_ptr = try self.allocSlotForType(res_ty);
        const al = res_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const flags = memFlagsForAlign(al, false);
        const off0 = res_ty.structFieldOffset(0, zcu);
        const off1 = res_ty.structFieldOffset(1, zcu);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = res, .off = @intCast(off0), .flags = subFlags(flags, off0) },
        });
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = ovf, .off = @intCast(off1), .flags = subFlags(flags, off1) },
        });
        return .{ .mem = .{ .ptr = slot_ptr, .ty = res_ty } };
    }

    fn lowerSatArith(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
        const lhs_ty = self.air.typeOf(lhs_ref, self.ip);
        if (self.pairIntBits(lhs_ty)) |bits| {
            return self.lowerPairSatArith(tag, lhs_ty, bits, lhs_ref, rhs_ref);
        }
        const odd_bits = self.oddUnsignedBits(lhs_ty);
        const sty = self.mapScalarType(lhs_ty) orelse return self.fail("sat_ty");
        if (!sty.isInt()) return self.fail("sat_nonint");
        if (sty == .i1) {
            // For 1-bit integers (`u1` and `i1`), `a <<| b == a` for every shift amount `b`:
            // `0 <<| b == 0`, `1 <<| b == 1` (saturates to max `1`), `-1 <<| b == -1` (saturates to min `-1`).
            if (tag == .shl_sat) return .{ .scalar = try self.lowerScalarRef(lhs_ref) };
            return self.fail("sat_nonint");
        }
        if (self.oddSignedBits(lhs_ty) != null) return self.fail("odd_signed_sat");
        const signed = self.isSignedIntType(lhs_ty);
        const sty_bits = sty.bitSize(self.target);
        const bits = odd_bits orelse sty_bits;
        const all_ones: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
        const sign_bit: u64 = @as(u64, 1) << @intCast(bits - 1);
        const smax: u64 = sign_bit - 1;
        const smin: u64 = sign_bit;
        const a_raw = try self.lowerScalarRef(lhs_ref);
        const a = if (odd_bits != null) try self.maskOddIfNeeded(a_raw, lhs_ty, sty) else a_raw;

        switch (tag) {
            .add_sat => {
                const b_raw = try self.lowerScalarRef(rhs_ref);
                const b = if (odd_bits != null) try self.maskOddIfNeeded(b_raw, lhs_ty, sty) else b_raw;
                const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
                if (!signed) {
                    const max_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
                    // Odd-width unsigned operands are masked strictly narrower than `sty`, so
                    // `a + b` cannot wrap in `sty` and overflow is simply `s > all_ones`.
                    const ovf = if (odd_bits != null)
                        try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = max_c } })
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = a } });
                    return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = max_c, .f = s } }) };
                }
                const xa = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = a } });
                const xb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = b } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xa, .b = xb } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                const a_neg = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a, .b = zero } });
                const c_min = try self.func.addIconst(self.gpa, self.cur_bb, sty, smin);
                const c_max = try self.func.addIconst(self.gpa, self.cur_bb, sty, smax);
                const sat = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = a_neg, .t = c_min, .f = c_max } });
                return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = sat, .f = s } }) };
            },
            .sub_sat => {
                const b_raw = try self.lowerScalarRef(rhs_ref);
                const b = if (odd_bits != null) try self.maskOddIfNeeded(b_raw, lhs_ty, sty) else b_raw;
                const d = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
                if (!signed) {
                    const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                    return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = zero, .f = d } }) };
                }
                const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
                const xad = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = d } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xab, .b = xad } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                const a_neg = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a, .b = zero } });
                const c_min = try self.func.addIconst(self.gpa, self.cur_bb, sty, smin);
                const c_max = try self.func.addIconst(self.gpa, self.cur_bb, sty, smax);
                const sat = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = a_neg, .t = c_min, .f = c_max } });
                return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = sat, .f = d } }) };
            },
            .mul_sat => {
                const b_raw = try self.lowerScalarRef(rhs_ref);
                const b = if (odd_bits != null) try self.maskOddIfNeeded(b_raw, lhs_ty, sty) else b_raw;
                const p = try self.func.appendInst(self.gpa, self.cur_bb, .mul, sty, .{ .bin = .{ .a = a, .b = b } });
                const ovf: InstId = if (sty_bits < 64) ov: {
                    const ext_op: ir.Opcode = if (signed) .sext else .zext;
                    const a64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = a } });
                    const b64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = b } });
                    const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
                    if (odd_bits != null) {
                        const max_c64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, all_ones);
                        break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = p64, .b = max_c64 } });
                    }
                    const p_ext = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = p } });
                    break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p64, .b = p_ext } });
                } else ov: {
                    const hi = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .mul_hi_s else .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
                    const expected_hi = if (signed) exp: {
                        const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                        break :exp try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = p, .b = c63 } });
                    } else try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    const hi_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = expected_hi } });
                    if (odd_bits != null) {
                        const max_c64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, all_ones);
                        const lo_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = p, .b = max_c64 } });
                        break :ov try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = hi_ovf, .b = lo_ovf } });
                    }
                    break :ov hi_ovf;
                };
                if (!signed) {
                    const max_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
                    return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = max_c, .f = p } }) };
                }
                const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                const neg_res = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = xab, .b = zero } });
                const c_min = try self.func.addIconst(self.gpa, self.cur_bb, sty, smin);
                const c_max = try self.func.addIconst(self.gpa, self.cur_bb, sty, smax);
                const sat = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = neg_res, .t = c_min, .f = c_max } });
                return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = sat, .f = p } }) };
            },
            .shl_sat => {
                // `shl_sat` allows an arbitrary unsigned integer shift amount `rhs` (not necessarily
                // the same width as `lhs`). Widen `rhs` to `.i64` before testing `b >= bits` so wide
                // shift counts (e.g. `u64` value `256` shifting a `u8`) never truncate to `0`.
                const rhs_ty = self.air.typeOf(rhs_ref, self.ip);
                const rhs_sty = self.mapScalarType(rhs_ty) orelse return self.fail("shl_sat_rhs");
                if (!rhs_sty.isInt()) return self.fail("shl_sat_rhs");
                const b_raw = try self.lowerScalarRef(rhs_ref);
                const b_masked = try self.maskOddIfNeeded(b_raw, rhs_ty, rhs_sty);
                const b64 = if (rhs_sty == .i64)
                    b_masked
                else
                    try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = b_masked } });
                const c_bits64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bits);
                const ge_bits = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .uge, .a = b64, .b = c_bits64 },
                });
                const zero64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                // Clamp shift amount to 0 when `b >= bits` so hardware shifts never see out-of-range
                // counts, and `a == 0` with `b >= bits` naturally yields `res = 0` with `ovf = false`.
                const sh_amt64 = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                    .select = .{ .cond = ge_bits, .t = zero64, .f = b64 },
                });
                const sh_amt = if (sty == .i64)
                    sh_amt64
                else
                    try self.func.appendInst(self.gpa, self.cur_bb, .trunc, sty, .{ .un = .{ .a = sh_amt64 } });
                const raw_res = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = a, .b = sh_amt } });
                const res = if (odd_bits != null) blk: {
                    const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = raw_res, .b = mask_c } });
                } else raw_res;
                const back = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .shr_s else .shr_u, sty, .{
                    .bin = .{ .a = res, .b = sh_amt },
                });
                const shift_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ne, .a = back, .b = a },
                });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                const a_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ne, .a = a, .b = zero },
                });
                const ge_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
                    .bin = .{ .a = ge_bits, .b = a_nz },
                });
                const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{
                    .bin = .{ .a = shift_ovf, .b = ge_ovf },
                });
                if (!signed) {
                    const max_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
                    return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                        .select = .{ .cond = ovf, .t = max_c, .f = res },
                    }) };
                }
                const a_neg = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .slt, .a = a, .b = zero },
                });
                const c_min = try self.func.addIconst(self.gpa, self.cur_bb, sty, smin);
                const c_max = try self.func.addIconst(self.gpa, self.cur_bb, sty, smax);
                const sat = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                    .select = .{ .cond = a_neg, .t = c_min, .f = c_max },
                });
                return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                    .select = .{ .cond = ovf, .t = sat, .f = res },
                }) };
            },
            else => return self.fail("shl_sat"),
        }
    }

    /// Converts a `.vec_bits` or byte-lane `.vec_mask` (`@Vector(N, bool)` / `@Vector(N, u1)`)
    /// into a canonical `.i64` bitmask with lane `i` in bit `i` and upper bits `len..64` zeroed.
    fn vecBoolToBits(self: *LowerCtx, val: LoweredVal, len: u8) LowerError!InstId {
        switch (val) {
            .vec_bits => |vb| {
                if (vb.len != len) return self.fail("vec_bits_len");
                return vb.bits;
            },
            .vec_mask => |vm| {
                if (vm.elem != .i8 or vm.len != len) return self.fail("vec_mask_to_bits");
                var bits32 = try self.func.appendInst(self.gpa, self.cur_bb, .vmovemask, .i32, .{
                    .un = .{ .a = vm.mask },
                });
                if (vm.inverted) {
                    const full_mask: u64 = if (vm.sty == .v256) 0xFFFF_FFFF else 0xFFFF;
                    const fm = try self.func.addIconst(self.gpa, self.cur_bb, .i32, full_mask);
                    bits32 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i32, .{
                        .bin = .{ .a = bits32, .b = fm },
                    });
                }
                return self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = bits32 } });
            },
            else => return self.fail("vec_bool_val"),
        }
    }

    /// Emits one scalar reduction step (`Add`/`And`/`Or`/`Xor`/`Min`/`Max`) for lane-by-lane
    /// vector reductions on `wideIntVecInfo`, `packedIntVecInfo`, and `Min`/`Max` on `v128`.
    fn emitScalarReduceStep(
        self: *LowerCtx,
        op: std.builtin.ReduceOp,
        sty: ScalarType,
        signed: bool,
        acc: InstId,
        lane: InstId,
    ) LowerError!InstId {
        return switch (op) {
            .Add => self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = acc, .b = lane } }),
            .And => self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = acc, .b = lane } }),
            .Or => self.func.appendInst(self.gpa, self.cur_bb, .bit_or, sty, .{ .bin = .{ .a = acc, .b = lane } }),
            .Xor => self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = acc, .b = lane } }),
            .Min => blk: {
                const cond = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = if (signed) .slt else .ult, .a = lane, .b = acc },
                });
                break :blk self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                    .select = .{ .cond = cond, .t = lane, .f = acc },
                });
            },
            .Max => blk: {
                const cond = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = if (signed) .sgt else .ugt, .a = lane, .b = acc },
                });
                break :blk self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                    .select = .{ .cond = cond, .t = lane, .f = acc },
                });
            },
            else => self.fail("reduce_op"),
        };
    }

    /// Lowers equality and ordering comparisons on little-endian `> 128`-bit byte-aligned integers
    /// (`u256`, `u384`, `i256`, etc.) branchlessly across their 64-bit limbs.
    fn lowerCmpWideInt(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!InstId {
        const zcu = self.zcu;
        const limbs: usize = @intCast(lhs_ty.intInfo(zcu).bits / 64);
        const signed = self.isSignedIntType(lhs_ty);
        const a_val = try self.lowerRef(lhs_ref);
        const b_val = try self.lowerRef(rhs_ref);
        const a_ptr = try self.ensureMemPtr(a_val, lhs_ty);
        const b_ptr = try self.ensureMemPtr(b_val, lhs_ty);
        const al = lhs_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const base_flags = memFlagsForAlign(al, false);

        if (tag == .cmp_eq or tag == .cmp_eq_optimized or tag == .cmp_neq or tag == .cmp_neq_optimized) {
            var diff = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            for (0..limbs) |i| {
                const off: u64 = @as(u64, i) * 8;
                const fl = subFlags(base_flags, off);
                const la = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                    .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                });
                const lb = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                    .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                });
                const x = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = la, .b = lb } });
                diff = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = diff, .b = x } });
            }
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            const cond: ir.ICmpCond = if (tag == .cmp_eq or tag == .cmp_eq_optimized) .eq else .ne;
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = diff, .b = zero },
            });
        }

        // Branchless bottom-up limb recurrence:
        // `res[i] = if (lhs[i] == rhs[i]) res[i-1] else (lhs[i] < rhs[i])`
        // with `res[-1] = false` for `<` / `>` and `res[-1] = true` for `<=` / `>=`.
        // Swapping `(a, b)` maps `>` -> `<` and `>=` -> `<=`.
        const swap = (tag == .cmp_gt or tag == .cmp_gt_optimized or tag == .cmp_gte or tag == .cmp_gte_optimized);
        const or_eq = (tag == .cmp_lte or tag == .cmp_lte_optimized or tag == .cmp_gte or tag == .cmp_gte_optimized);
        const lhs_p = if (swap) b_ptr else a_ptr;
        const rhs_p = if (swap) a_ptr else b_ptr;
        var res = try self.func.addIconst(self.gpa, self.cur_bb, .i1, if (or_eq) 1 else 0);
        for (0..limbs) |i| {
            const off: u64 = @as(u64, i) * 8;
            const fl = subFlags(base_flags, off);
            const la = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = lhs_p, .off = @intCast(off), .flags = fl },
            });
            const lb = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = rhs_p, .off = @intCast(off), .flags = fl },
            });
            const lt_cond: ir.ICmpCond = if (signed and i == limbs - 1) .slt else .ult;
            const is_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = lt_cond, .a = la, .b = lb },
            });
            const is_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .eq, .a = la, .b = lb },
            });
            res = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{
                .select = .{ .cond = is_eq, .t = res, .f = is_lt },
            });
        }
        return res;
    }

    /// Lowers saturating `add_sat` / `sub_sat` for `65..128`-bit integer pairs
    /// (e.g., `i96` timestamps/durations inside `Compilation.Timer.finish`).
    ///
    /// Both high lanes are canonicalized first so `bits < 128` overflow reduces
    /// cleanly to `raw_hi != canon_hi` (since the full 128-bit sum/diff cannot
    /// wrap for inputs `<= 127` bits). Full 128-bit ops detect carry/borrow out
    /// of bit 127 (unsigned) or sign-bit flip (signed).
    fn lowerPairSatArith(
        self: *LowerCtx,
        tag: Air.Inst.Tag,
        lhs_ty: Type,
        bits: u16,
        lhs_ref: Air.Inst.Ref,
        rhs_ref: Air.Inst.Ref,
    ) LowerError!LoweredVal {
        if (tag != .add_sat and tag != .sub_sat) return self.fail("sat_pair_op");
        const signed = self.isSignedIntType(lhs_ty);
        const a_raw = try self.lowerPair128Ref(lhs_ref);
        const b_raw = try self.lowerPair128Ref(rhs_ref);
        const a_lo = a_raw.lo;
        const b_lo = b_raw.lo;
        const a_hi = try self.canonPairHi(a_raw.hi, bits, signed);
        const b_hi = try self.canonPairHi(b_raw.hi, bits, signed);
        const hi_bits: u16 = bits - 64;

        const lo: InstId, const raw_hi: InstId, const ovf_full: InstId = switch (tag) {
            .add_sat => blk: {
                const sum_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
                const carry1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ult, .a = sum_lo, .b = a_lo },
                });
                const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = carry1 } });
                const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
                const r_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry_i64 } });
                const ovf: InstId = if (!signed) o: {
                    const c_hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ult, .a = hi0, .b = a_hi },
                    });
                    const c_hi1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ult, .a = r_hi, .b = hi0 },
                    });
                    break :o try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{
                        .bin = .{ .a = c_hi0, .b = c_hi1 },
                    });
                } else o: {
                    // Signed 128-bit add overflows iff ((r_hi ^ a_hi) & (r_hi ^ b_hi)) < 0.
                    const xa = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = a_hi } });
                    const xb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = b_hi } });
                    const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = xa, .b = xb } });
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    break :o try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .slt, .a = both, .b = zero },
                    });
                };
                break :blk .{ sum_lo, r_hi, ovf };
            },
            .sub_sat => blk: {
                const borrow1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo },
                });
                const borrow_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = borrow1 } });
                const diff_lo = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
                const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
                const r_hi = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow_i64 } });
                const ovf: InstId = if (!signed) o: {
                    const b_hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ult, .a = a_hi, .b = b_hi },
                    });
                    const b_hi1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ult, .a = hi0, .b = borrow_i64 },
                    });
                    break :o try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{
                        .bin = .{ .a = b_hi0, .b = b_hi1 },
                    });
                } else o: {
                    // Signed 128-bit sub overflows iff ((a_hi ^ b_hi) & (a_hi ^ r_hi)) < 0.
                    const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
                    const xad = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = r_hi } });
                    const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = xab, .b = xad } });
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    break :o try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .slt, .a = both, .b = zero },
                    });
                };
                break :blk .{ diff_lo, r_hi, ovf };
            },
            else => unreachable,
        };

        const canon_hi = try self.canonPairHi(raw_hi, bits, signed);
        // For `bits < 128`, unsigned `sub_sat` underflows when `ovf_full` (borrow out of bit 127);
        // all other `bits < 128` ops cannot wrap 128 bits, so `raw_hi != canon_hi` is exact.
        const ovf: InstId = if (bits == 128 or (!signed and tag == .sub_sat))
            ovf_full
        else
            try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi },
            });

        if (!signed) {
            const sat_lo_val: u64 = if (tag == .add_sat) std.math.maxInt(u64) else 0;
            const sat_hi_val: u64 = if (tag == .add_sat)
                (if (hi_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(hi_bits)) - 1)
            else
                0;
            const c_sat_lo = try self.func.addIconst(self.gpa, self.cur_bb, .i64, sat_lo_val);
            const c_sat_hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, sat_hi_val);
            const res_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                .select = .{ .cond = ovf, .t = c_sat_lo, .f = lo },
            });
            const res_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                .select = .{ .cond = ovf, .t = c_sat_hi, .f = canon_hi },
            });
            return .{ .pair128 = .{ .lo = res_lo, .hi = res_hi } };
        }

        const smax_hi: u64 = (@as(u64, 1) << @intCast(hi_bits - 1)) - 1;
        const smin_hi: u64 = 0 -% (@as(u64, 1) << @intCast(hi_bits - 1));
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        const a_neg = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .slt, .a = a_hi, .b = zero },
        });
        const c_max_lo = try self.func.addIconst(self.gpa, self.cur_bb, .i64, std.math.maxInt(u64));
        const c_min_hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, smin_hi);
        const c_max_hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, smax_hi);
        const sat_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
            .select = .{ .cond = a_neg, .t = zero, .f = c_max_lo },
        });
        const sat_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
            .select = .{ .cond = a_neg, .t = c_min_hi, .f = c_max_hi },
        });
        const res_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
            .select = .{ .cond = ovf, .t = sat_lo, .f = lo },
        });
        const res_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
            .select = .{ .cond = ovf, .t = sat_hi, .f = canon_hi },
        });
        return .{ .pair128 = .{ .lo = res_lo, .hi = res_hi } };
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
        const rhs_sty = self.mapScalarType(rhs_ty) orelse return self.fail("shift_amt_ty");
        const raw = try self.lowerScalarRef(rhs_ref);
        if (rhs_sty == target_sty) return raw;
        if (rhs_sty.bitSize(self.target) < target_sty.bitSize(self.target)) {
            return self.func.appendInst(self.gpa, self.cur_bb, .zext, target_sty, .{ .un = .{ .a = raw } });
        }
        return self.func.appendInst(self.gpa, self.cur_bb, .trunc, target_sty, .{ .un = .{ .a = raw } });
    }

    fn lowerSwitchBr(self: *LowerCtx, inst: Air.Inst.Index, is_loop_switch: bool) LowerError!void {
        const ip = self.ip;
        const sw = self.air.unwrapSwitch(inst);
        const op_ty = self.air.typeOf(sw.operand, ip);
        const sty = self.mapScalarType(op_ty) orelse return self.fail("switch_ty");
        if (!sty.isInt() or sty.bitSize(self.target) > 64) return self.fail("switch_nonint");
        const raw_init_disc_id = try self.lowerScalarRef(sw.operand);
        const init_disc_id = try self.canonOddIfNeeded(raw_init_disc_id, op_ty, sty);

        const signed = self.isSignedIntType(op_ty);
        const bits = sty.bitSize(self.target);
        var has_signed_range = false;
        if (signed) {
            var chk = sw.iterateCases();
            while (chk.next()) |case| {
                if (case.ranges.len > 0) {
                    has_signed_range = true;
                    break;
                }
            }
        }
        const bias: u64 = if (has_signed_range) (@as(u64, 1) << @intCast(bits - 1)) else 0;

        var disc_id = init_disc_id;
        if (is_loop_switch) {
            const hdr_bb = try self.func.addBlock(self.gpa);
            const disc_param = try self.func.addBlockParam(self.gpa, hdr_bb, sty);
            _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{init_disc_id});
            try self.loop_switches.put(self.gpa, inst, hdr_bb);
            self.cur_bb = hdr_bb;
            disc_id = try self.canonOddIfNeeded(disc_param, op_ty, sty);
        }
        defer if (is_loop_switch) {
            _ = self.loop_switches.remove(inst);
        };

        const cmp_disc = if (has_signed_range) blk: {
            const bias_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, bias);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = disc_id, .b = bias_c } });
        } else disc_id;

        const default_bb = try self.func.addBlock(self.gpa);
        var case_inputs: std.ArrayListUnmanaged(Func.SwitchCaseInput) = .empty;
        defer case_inputs.deinit(self.gpa);

        const CaseBody = struct { bb: BlockId, body: []const Air.Inst.Index };
        var case_bodies: std.ArrayListUnmanaged(CaseBody) = .empty;
        defer case_bodies.deinit(self.gpa);

        var it = sw.iterateCases();
        while (it.next()) |case| {
            const case_bb = try self.func.addBlock(self.gpa);
            try case_bodies.append(self.gpa, .{ .bb = case_bb, .body = case.body });
            for (case.items) |item_ref| {
                const item_ip = item_ref.toInterned() orelse return self.fail("switch_item_nonconst");
                const v = Value.fromInterned(item_ip);
                const u = (try self.intConstBits(v, op_ty, sty)) ^ bias;
                try case_inputs.append(self.gpa, .{ .lo = u, .hi = u, .target = case_bb });
            }
            for (case.ranges) |r| {
                const lo_ip = r[0].toInterned() orelse return self.fail("switch_range_lo");
                const hi_ip = r[1].toInterned() orelse return self.fail("switch_range_hi");
                const lo = (try self.intConstBits(Value.fromInterned(lo_ip), op_ty, sty)) ^ bias;
                const hi = (try self.intConstBits(Value.fromInterned(hi_ip), op_ty, sty)) ^ bias;
                if (lo > hi) return self.fail("switch_range_inv");
                try case_inputs.append(self.gpa, .{ .lo = lo, .hi = hi, .target = case_bb });
            }
        }
        const else_body = it.elseBody();

        _ = try self.func.addBrTable(self.gpa, self.cur_bb, cmp_disc, default_bb, &.{}, case_inputs.items);

        for (case_bodies.items) |cb| {
            self.cur_bb = cb.bb;
            self.terminated = false;
            try self.lowerBody(cb.body);
            if (!self.terminated) return self.fail("switch_case_unterm");
        }

        self.cur_bb = default_bb;
        self.terminated = false;
        if (else_body.len > 0) {
            try self.lowerBody(else_body);
            if (!self.terminated) return self.fail("switch_else_unterm");
        } else {
            _ = try self.func.appendInst(self.gpa, default_bb, .unreach, .void, .{ .none = {} });
        }
        self.terminated = true;
    }

    /// Evaluates a simple constant integer SSA value (`iconst`, `copy`, or `mul`/`add`/`sub`
    /// of constants, up to bounded depth) for compile-time length recognition during AIR lowering.
    fn constIntVal(func: *const ir.Func, start_id: InstId, depth: u8) ?u64 {
        if (depth == 0) return null;
        const inst = func.instConst(start_id);
        return switch (inst.op) {
            .iconst => inst.data.imm64,
            .mul => blk: {
                const a = constIntVal(func, inst.data.bin.a, depth - 1) orelse break :blk null;
                const b = constIntVal(func, inst.data.bin.b, depth - 1) orelse break :blk null;
                break :blk a *% b;
            },
            .add => blk: {
                const a = constIntVal(func, inst.data.bin.a, depth - 1) orelse break :blk null;
                const b = constIntVal(func, inst.data.bin.b, depth - 1) orelse break :blk null;
                break :blk a +% b;
            },
            .sub => blk: {
                const a = constIntVal(func, inst.data.bin.a, depth - 1) orelse break :blk null;
                const b = constIntVal(func, inst.data.bin.b, depth - 1) orelse break :blk null;
                break :blk a -% b;
            },
            else => null,
        };
    }

    /// If `ptr_id` addresses a read-only byte-array UAV (e.g. a string literal) with at least
    /// `need_len` bytes available at its offset, returns that constant byte slice so
    /// `emitConstEqlBytes` can fold comparisons into immediate integer constants.
    fn tryExtractConstBytes(self: *const LowerCtx, ptr_id: InstId, need_len: u64) ?[]const u8 {
        const zcu = self.zcu;
        const ip = self.ip;
        var cur = ptr_id;
        var byte_off: u64 = 0;
        var depth: u8 = 0;
        while (depth < 4) : (depth += 1) {
            const inst = self.func.instConst(cur);
            switch (inst.op) {
                .ptr_add => {
                    const off = constIntVal(self.func, inst.data.bin.b, 4) orelse return null;
                    byte_off = std.math.add(u64, byte_off, off) catch return null;
                    cur = inst.data.bin.a;
                },
                .sym_addr => {
                    if (inst.data.sym.kind != .uav) return null;
                    if (inst.data.sym.id >= self.func.uavs.items.len) return null;
                    const uav = self.func.uavs.items[inst.data.sym.id];
                    const orig_ty: Type = .fromInterned(@fromBackingInt(@intCast(uav.orig_ty)));
                    if (!orig_ty.isConstPtr(zcu)) return null;
                    const key = ip.indexToKey(@fromBackingInt(@intCast(uav.val)));
                    if (key != .aggregate) return null;
                    const agg = key.aggregate;
                    if (agg.storage != .bytes) return null;
                    const agg_ty: Type = .fromInterned(agg.ty);
                    if (agg_ty.zigTypeTag(zcu) != .array) return null;
                    if (agg_ty.childType(zcu).toIntern() != .u8_type) return null;
                    const arr_len: usize = @intCast(agg_ty.arrayLenIncludingSentinel(zcu));
                    const bytes = agg.storage.bytes.toSlice(arr_len, ip);
                    if (byte_off > bytes.len or bytes.len - byte_off < need_len) return null;
                    return bytes[@intCast(byte_off)..][0..@intCast(need_len)];
                },
                else => return null,
            }
        }
        return null;
    }

    /// Returns true iff `nav` is `std.mem.eqlBytes` with `([]const u8, []const u8) bool` signature.
    fn isStdEqlBytesCall(
        self: *const LowerCtx,
        nav: InternPool.Nav.Index,
        ret_ty: Type,
        a_ty: Type,
        a_val: LoweredVal,
        b_ty: Type,
        b_val: LoweredVal,
    ) bool {
        const zcu = self.zcu;
        const ip = self.ip;
        if (ret_ty.toIntern() != .bool_type) return false;
        if (a_val != .slice or b_val != .slice) return false;
        if (zcu.fileByIndex(zcu.navFileScopeIndex(nav)).mod != zcu.std_mod) return false;
        if (!std.mem.eql(u8, ip.getNav(nav).fqn.toSlice(ip), "mem.eqlBytes")) return false;
        if (a_ty.childType(zcu).toIntern() != .u8_type or b_ty.childType(zcu).toIntern() != .u8_type) return false;
        return true;
    }

    /// Recognizes direct calls to `std.mem.eqlBytes(a, b)` with compile-time constant slice
    /// lengths (`<= 16` bytes, or mismatched constant lengths) and lowers them directly in SSA
    /// via `ir.emitConstEqlBytes` instead of emitting an out-of-line call.
    fn tryLowerConstEqlBytes(
        self: *LowerCtx,
        inst: Air.Inst.Index,
        a_val: LoweredVal,
        b_val: LoweredVal,
    ) LowerError!bool {
        const len1 = constIntVal(self.func, a_val.slice.len, 4) orelse return false;
        const len2 = constIntVal(self.func, b_val.slice.len, 4) orelse return false;
        if (len1 != len2) {
            const c_false = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 0);
            self.vals[@backingInt(inst)] = .{ .scalar = c_false };
            return true;
        }
        if (len1 > 16) return false;

        const lhs_bytes = self.tryExtractConstBytes(a_val.slice.ptr, len1);
        const rhs_bytes = self.tryExtractConstBytes(b_val.slice.ptr, len1);
        const eq_id = try ir.emitConstEqlBytes(
            self.func,
            self.gpa,
            self.cur_bb,
            a_val.slice.ptr,
            b_val.slice.ptr,
            len1,
            lhs_bytes,
            rhs_bytes,
        );
        self.vals[@backingInt(inst)] = .{ .scalar = eq_id };
        return true;
    }

    /// Recognizes the exact safe AArch64 inline assembly forms emitted by `std` and lowers
    /// them to dedicated ZestSSA IR ops. Any unrecognized template, constraint, or clobber
    /// fails closed with `"assembly"`.
    fn lowerAssembly(self: *LowerCtx, inst: Air.Inst.Index, ty: Type) LowerError!void {
        if (self.zcu.getTarget().cpu.arch != .aarch64) return self.fail("assembly");
        const bi = @backingInt(inst);
        const unwrapped = self.air.unwrapAsm(inst);
        const ip = &self.zcu.intern_pool;

        // Collect the set of active clobber field names without allocating.
        var has_memory_clobber = false;
        var has_x1_clobber = false;
        var has_x16_clobber = false;
        var has_v0_clobber = false;
        var has_other_clobber = false;
        {
            const clobbers_val: Value = .fromInterned(unwrapped.clobbers);
            const clobbers_ty = clobbers_val.typeOf(self.zcu);
            var space: Value.BigIntSpace = undefined;
            const clobbers_bi = clobbers_val.toBigInt(&space, self.zcu);
            const limb_bits = @bitSizeOf(std.math.big.Limb);
            for (0..clobbers_ty.structFieldCount(self.zcu)) |field_idx| {
                if (field_idx / limb_bits >= clobbers_bi.limbs.len) break;
                const bit: u1 = @truncate(clobbers_bi.limbs[field_idx / limb_bits] >> @intCast(field_idx % limb_bits));
                if (bit == 0) continue;
                const cname = clobbers_ty.structFieldName(field_idx, self.zcu).toSlice(ip) orelse {
                    has_other_clobber = true;
                    break;
                };
                if (std.mem.eql(u8, cname, "memory")) {
                    has_memory_clobber = true;
                } else if (std.mem.eql(u8, cname, "x1")) {
                    has_x1_clobber = true;
                } else if (std.mem.eql(u8, cname, "x16")) {
                    has_x16_clobber = true;
                } else if (std.mem.eql(u8, cname, "v0")) {
                    has_v0_clobber = true;
                } else {
                    has_other_clobber = true;
                    break;
                }
            }
        }
        if (has_other_clobber) return self.fail("assembly");

        const src_trimmed = std.mem.trim(u8, unwrapped.source, " \t\r\n");

        // Form 1: Empty volatile compiler barrier (`std.mem.doNotOptimizeAway`).
        if (src_trimmed.len == 0 and
            unwrapped.is_volatile and
            ty.toIntern() == .void_type and
            unwrapped.outputs.len == 0 and
            unwrapped.inputs.len == 1 and
            !has_x1_clobber and !has_x16_clobber and !has_v0_clobber)
        {
            var in_it = unwrapped.iterateInputs();
            const inp = in_it.next().?;
            const is_ok_constraint = std.mem.eql(u8, inp.constraint, "r") or
                std.mem.eql(u8, inp.constraint, "m") or
                std.mem.eql(u8, inp.constraint, "rm");
            if (!is_ok_constraint) return self.fail("assembly");
            const in_ty = self.air.typeOf(inp.operand, ip);
            if (self.mapScalarType(in_ty) == null) return self.fail("assembly");
            const v = try self.lowerScalarRef(inp.operand);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .asm_barrier, .void, .{ .un = .{ .a = v } });
            self.vals[bi] = .void;
            return;
        }

        // Form 2: `isb` instruction synchronization barrier (`std.atomic.spinLoopHint`).
        if (std.mem.eql(u8, src_trimmed, "isb") and
            unwrapped.is_volatile and
            ty.toIntern() == .void_type and
            unwrapped.outputs.len == 0 and
            unwrapped.inputs.len == 0 and
            !has_memory_clobber and !has_x1_clobber and !has_x16_clobber and !has_v0_clobber)
        {
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .a64_isb, .void, .{ .none = {} });
            self.vals[bi] = .void;
            return;
        }

        // Form 3: `std.debug.stripInstructionPtrAuthCode` (`hint 0x07` / `xpaclri`).
        const xpaclri_lines: []const []const u8 = &.{
            "mov x16, x30",
            "mov x30, x15",
            "hint 0x07",
            "mov x15, x30",
            "mov x30, x16",
        };
        if (!unwrapped.is_volatile and
            unwrapped.outputs.len == 1 and
            unwrapped.inputs.len == 1 and
            unwrapped.outputs[0] == .none and
            !has_memory_clobber and !has_x1_clobber and has_x16_clobber and !has_v0_clobber and
            asmLinesMatchNormalized(unwrapped.source, xpaclri_lines))
        {
            const out_sty = self.mapScalarType(ty) orelse return self.fail("assembly");
            if (out_sty != .i64 and out_sty != .ptr) return self.fail("assembly");
            var out_it = unwrapped.iterateOutputs();
            const outp = out_it.next().?;
            var in_it = unwrapped.iterateInputs();
            const inp = in_it.next().?;
            if (!std.mem.eql(u8, outp.constraint, "={x15}") or !std.mem.eql(u8, inp.constraint, "{x15}")) {
                return self.fail("assembly");
            }
            const in_sty = self.mapScalarType(self.air.typeOf(inp.operand, ip)) orelse return self.fail("assembly");
            if (in_sty != out_sty) return self.fail("assembly");
            const v = try self.lowerScalarRef(inp.operand);
            const res = try self.func.appendInst(self.gpa, self.cur_bb, .a64_xpaclri, out_sty, .{ .un = .{ .a = v } });
            self.vals[bi] = .{ .scalar = res };
            return;
        }

        // Form 4: `std.debug.cpu_context.Aarch64.current()` full GPR/SP/PC snapshot.
        const capture_ctx_lines: []const []const u8 = &.{
            "stp x0, x1, [x0, #0x000]",
            "stp x2, x3, [x0, #0x010]",
            "stp x4, x5, [x0, #0x020]",
            "stp x6, x7, [x0, #0x030]",
            "stp x8, x9, [x0, #0x040]",
            "stp x10, x11, [x0, #0x050]",
            "stp x12, x13, [x0, #0x060]",
            "stp x14, x15, [x0, #0x070]",
            "stp x16, x17, [x0, #0x080]",
            "stp x18, x19, [x0, #0x090]",
            "stp x20, x21, [x0, #0x0a0]",
            "stp x22, x23, [x0, #0x0b0]",
            "stp x24, x25, [x0, #0x0c0]",
            "stp x26, x27, [x0, #0x0d0]",
            "stp x28, x29, [x0, #0x0e0]",
            "str x30, [x0, #0x0f0]",
            "mov x1, sp",
            "str x1, [x0, #0x0f8]",
            "adr x1, .",
            "str x1, [x0, #0x100]",
        };
        if (unwrapped.is_volatile and
            ty.toIntern() == .void_type and
            unwrapped.outputs.len == 0 and
            unwrapped.inputs.len == 1 and
            has_memory_clobber and has_x1_clobber and !has_x16_clobber and !has_v0_clobber and
            asmLinesMatchNormalized(unwrapped.source, capture_ctx_lines))
        {
            var in_it = unwrapped.iterateInputs();
            const inp = in_it.next().?;
            if (!std.mem.eql(u8, inp.constraint, "{x0}")) return self.fail("assembly");
            const in_sty = self.mapScalarType(self.air.typeOf(inp.operand, ip)) orelse return self.fail("assembly");
            if (in_sty != .ptr) return self.fail("assembly");
            const base = try self.lowerScalarRef(inp.operand);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .a64_capture_context, .void, .{ .un = .{ .a = base } });
            self.vals[bi] = .void;
            return;
        }

        // Form 5: `std.crypto.sha2` AArch64 SHA-256 message schedule update (`sha256su0` + `sha256su1`).
        const sha256_su_lines: []const []const u8 = &.{
            "sha256su0.4s %[w0_3], %[w4_7]",
            "sha256su1.4s %[w0_3], %[w8_11], %[w12_15]",
        };
        if (self.zcu.getTarget().cpu.has(.aarch64, .sha2) and
            !unwrapped.is_volatile and
            unwrapped.outputs.len == 1 and
            unwrapped.inputs.len == 4 and
            unwrapped.outputs[0] == .none and
            !has_memory_clobber and !has_x1_clobber and !has_x16_clobber and !has_v0_clobber and
            asmLinesMatchNormalized(unwrapped.source, sha256_su_lines))
        {
            const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
            if (vt.sty != .v128 or vt.elem != .i32) return self.fail("assembly");
            var out_it = unwrapped.iterateOutputs();
            const outp = out_it.next().?;
            var in_it = unwrapped.iterateInputs();
            const in0 = in_it.next().?;
            const in1 = in_it.next().?;
            const in2 = in_it.next().?;
            const in3 = in_it.next().?;
            if (!std.mem.eql(u8, outp.constraint, "=&w") or
                !std.mem.eql(u8, outp.name, "w0_3") or
                !std.mem.eql(u8, in0.constraint, "0") or
                !std.mem.eql(u8, in1.constraint, "w") or
                !std.mem.eql(u8, in1.name, "w4_7") or
                !std.mem.eql(u8, in2.constraint, "w") or
                !std.mem.eql(u8, in2.name, "w8_11") or
                !std.mem.eql(u8, in3.constraint, "w") or
                !std.mem.eql(u8, in3.name, "w12_15"))
            {
                return self.fail("assembly");
            }
            const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
            const t1 = self.mapVectorType(self.air.typeOf(in1.operand, ip)) orelse return self.fail("assembly");
            const t2 = self.mapVectorType(self.air.typeOf(in2.operand, ip)) orelse return self.fail("assembly");
            const t3 = self.mapVectorType(self.air.typeOf(in3.operand, ip)) orelse return self.fail("assembly");
            if (t0.sty != .v128 or t0.elem != .i32 or
                t1.sty != .v128 or t1.elem != .i32 or
                t2.sty != .v128 or t2.elem != .i32 or
                t3.sty != .v128 or t3.elem != .i32)
            {
                return self.fail("assembly");
            }
            const w0_3 = try self.lowerScalarRef(in0.operand);
            const w4_7 = try self.lowerScalarRef(in1.operand);
            const w8_11 = try self.lowerScalarRef(in2.operand);
            const w12_15 = try self.lowerScalarRef(in3.operand);
            const tmp = try self.func.appendInst(self.gpa, self.cur_bb, .a64_sha256su0, .v128, .{
                .bin = .{ .a = w0_3, .b = w4_7 },
            });
            const res = try self.func.appendInst(self.gpa, self.cur_bb, .a64_sha256su1, .v128, .{
                .fma = .{ .a = tmp, .b = w8_11, .c = w12_15 },
            });
            self.vals[bi] = .{ .scalar = res };
            return;
        }

        // Form 6: `std.crypto.sha2` AArch64 SHA-256 compression round (`sha256h` + `sha256h2`).
        // Lowers directly to pure SSA ops without clobbering `v0`.
        const sha256_h_lines: []const []const u8 = &.{
            "mov.4s v0, %[x]",
            "sha256h.4s %[x], %[y], %[w]",
            "sha256h2.4s %[y], v0, %[w]",
        };
        if (self.zcu.getTarget().cpu.has(.aarch64, .sha2) and
            unwrapped.is_volatile and
            ty.toIntern() == .void_type and
            unwrapped.outputs.len == 2 and
            unwrapped.inputs.len == 3 and
            unwrapped.outputs[0] != .none and
            unwrapped.outputs[1] != .none and
            !has_memory_clobber and !has_x1_clobber and !has_x16_clobber and has_v0_clobber and
            asmLinesMatchNormalized(unwrapped.source, sha256_h_lines))
        {
            var out_it = unwrapped.iterateOutputs();
            const out_x = out_it.next().?;
            const out_y = out_it.next().?;
            var in_it = unwrapped.iterateInputs();
            const in_x = in_it.next().?;
            const in_y = in_it.next().?;
            const in_w = in_it.next().?;
            if (!std.mem.eql(u8, out_x.constraint, "=w") or
                !std.mem.eql(u8, out_x.name, "x") or
                !std.mem.eql(u8, out_y.constraint, "=w") or
                !std.mem.eql(u8, out_y.name, "y") or
                !std.mem.eql(u8, in_x.constraint, "0") or
                !std.mem.eql(u8, in_y.constraint, "1") or
                !std.mem.eql(u8, in_w.constraint, "w") or
                !std.mem.eql(u8, in_w.name, "w"))
            {
                return self.fail("assembly");
            }
            const x_ptr_ty = self.air.typeOf(out_x.operand, ip);
            const y_ptr_ty = self.air.typeOf(out_y.operand, ip);
            if (!self.isSupportedScalarPtr(x_ptr_ty) or !self.isSupportedScalarPtr(y_ptr_ty)) {
                return self.fail("assembly");
            }
            const x_ty = self.air.typeOf(in_x.operand, ip);
            const y_ty = self.air.typeOf(in_y.operand, ip);
            const w_ty = self.air.typeOf(in_w.operand, ip);
            const vx = self.mapVectorType(x_ty) orelse return self.fail("assembly");
            const vy = self.mapVectorType(y_ty) orelse return self.fail("assembly");
            const vw = self.mapVectorType(w_ty) orelse return self.fail("assembly");
            if (vx.sty != .v128 or vx.elem != .i32 or
                vy.sty != .v128 or vy.elem != .i32 or
                vw.sty != .v128 or vw.elem != .i32)
            {
                return self.fail("assembly");
            }
            const x_ptr = try self.lowerScalarRef(out_x.operand);
            const y_ptr = try self.lowerScalarRef(out_y.operand);
            const x_in = try self.lowerScalarRef(in_x.operand);
            const y_in = try self.lowerScalarRef(in_y.operand);
            const w_in = try self.lowerScalarRef(in_w.operand);
            const x_new = try self.func.appendInst(self.gpa, self.cur_bb, .a64_sha256h, .v128, .{
                .fma = .{ .a = x_in, .b = y_in, .c = w_in },
            });
            const y_new = try self.func.appendInst(self.gpa, self.cur_bb, .a64_sha256h2, .v128, .{
                .fma = .{ .a = y_in, .b = x_in, .c = w_in },
            });
            const x_flags = memFlagsForAlign(x_ptr_ty.ptrAlignment(self.zcu).toByteUnits() orelse 1, x_ptr_ty.isVolatilePtr(self.zcu));
            const y_flags = memFlagsForAlign(y_ptr_ty.ptrAlignment(self.zcu).toByteUnits() orelse 1, y_ptr_ty.isVolatilePtr(self.zcu));
            try self.emitStoreVal(x_ptr, 0, x_ty, .{ .scalar = x_new }, x_flags, false);
            try self.emitStoreVal(y_ptr, 0, y_ty, .{ .scalar = y_new }, y_flags, false);
            self.vals[bi] = .void;
            return;
        }

        // Forms 7–14: ARMv8-A `+aes` / `+pmull` crypto inline assembly in
        // `std.crypto.aes.armcrypto` and `std.crypto.ghash_polyval`.
        if (self.zcu.getTarget().cpu.has(.aarch64, .aes) and
            !unwrapped.is_volatile and
            !has_memory_clobber and !has_x1_clobber and !has_x16_clobber and !has_v0_clobber)
        {
            const aes_enc_lines: []const []const u8 = &.{
                "mov %[out].16b, %[in].16b",
                "aese %[out].16b, %[zero].16b",
                "aesmc %[out].16b, %[out].16b",
            };
            const aes_enc_last_lines: []const []const u8 = &.{
                "mov %[out].16b, %[in].16b",
                "aese %[out].16b, %[zero].16b",
            };
            const aes_dec_lines: []const []const u8 = &.{
                "mov %[out].16b, %[in].16b",
                "aesd %[out].16b, %[zero].16b",
                "aesimc %[out].16b, %[out].16b",
            };
            const aes_dec_last_lines: []const []const u8 = &.{
                "mov %[out].16b, %[in].16b",
                "aesd %[out].16b, %[zero].16b",
            };
            const aes_imc_lines: []const []const u8 = &.{
                "aesimc %[out].16b, %[in].16b",
            };
            const aes_imc_rk_lines: []const []const u8 = &.{
                "aesimc %[inv_rk].16b, %[rk].16b",
            };
            const pmull_lines: []const []const u8 = &.{
                "pmull %[out].1q, %[x].1d, %[y].1d",
            };
            const pmull2_lines: []const []const u8 = &.{
                "pmull2 %[out].1q, %[x].2d, %[y].2d",
            };
            const drc128_lines: []const []const u8 = &.{
                "movi %[v2].4s, %[rc]",
                "tbl %[v4].16b, {%[t].16b}, %[mask].16b",
                "ext %[r].16b, %[zero].16b, %[t].16b, #12",
                "aese %[v4].16b, %[zero].16b",
                "eor %[v2].16b, %[r].16b, %[v2].16b",
                "ext %[r].16b, %[zero].16b, %[r].16b, #12",
                "eor %[v1].16b, %[v2].16b, %[t].16b",
                "ext %[v3].16b, %[zero].16b, %[r].16b, #12",
                "eor %[v1].16b, %[v1].16b, %[r].16b",
                "eor %[r].16b, %[v1].16b, %[v3].16b",
                "eor %[r].16b, %[r].16b, %[v4].16b",
            };
            const drc256_lines: []const []const u8 = &.{
                "movi %[v2].4s, %[rc]",
                "tbl %[v4].16b, {%[t].16b}, %[mask].16b",
                "ext %[r].16b, %[zero].16b, %[tx].16b, #12",
                "aese %[v4].16b, %[zero].16b",
                "eor %[v1].16b, %[tx].16b, %[r].16b",
                "ext %[r].16b, %[zero].16b, %[r].16b, #12",
                "eor %[v1].16b, %[v1].16b, %[r].16b",
                "ext %[v3].16b, %[zero].16b, %[r].16b, #12",
                "eor %[v1].16b, %[v1].16b, %[v2].16b",
                "eor %[v1].16b, %[v1].16b, %[v3].16b",
                "eor %[r].16b, %[v1].16b, %[v4].16b",
            };

            // Forms 7–10: `Block.{encrypt, encryptLast, decrypt, decryptLast}`.
            const AesRoundKind = enum { enc, enc_last, dec, dec_last };
            const aes_round: ?AesRoundKind = if (unwrapped.outputs.len == 1 and unwrapped.inputs.len == 2 and unwrapped.outputs[0] == .none) blk: {
                if (asmLinesMatchNormalized(unwrapped.source, aes_enc_lines)) break :blk .enc;
                if (asmLinesMatchNormalized(unwrapped.source, aes_enc_last_lines)) break :blk .enc_last;
                if (asmLinesMatchNormalized(unwrapped.source, aes_dec_lines)) break :blk .dec;
                if (asmLinesMatchNormalized(unwrapped.source, aes_dec_last_lines)) break :blk .dec_last;
                break :blk null;
            } else null;
            if (aes_round) |kind| {
                const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
                if (vt.sty != .v128) return self.fail("assembly");
                var out_it = unwrapped.iterateOutputs();
                const outp = out_it.next().?;
                var in_it = unwrapped.iterateInputs();
                const in0 = in_it.next().?;
                const in1 = in_it.next().?;
                if (!std.mem.eql(u8, outp.constraint, "=&x") or !std.mem.eql(u8, outp.name, "out") or
                    !std.mem.eql(u8, in0.constraint, "x") or !std.mem.eql(u8, in0.name, "in") or
                    !std.mem.eql(u8, in1.constraint, "x") or !std.mem.eql(u8, in1.name, "zero"))
                {
                    return self.fail("assembly");
                }
                const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
                const t1 = self.mapVectorType(self.air.typeOf(in1.operand, ip)) orelse return self.fail("assembly");
                if (t0.sty != .v128 or t1.sty != .v128) return self.fail("assembly");
                const in_v = try self.lowerScalarRef(in0.operand);
                const zero_v = try self.lowerScalarRef(in1.operand);
                const round_op: ir.Opcode = switch (kind) {
                    .enc, .enc_last => .a64_aese,
                    .dec, .dec_last => .a64_aesd,
                };
                const stage1 = try self.func.appendInst(self.gpa, self.cur_bb, round_op, .v128, .{
                    .bin = .{ .a = in_v, .b = zero_v },
                });
                const res = switch (kind) {
                    .enc => try self.func.appendInst(self.gpa, self.cur_bb, .a64_aesmc, .v128, .{ .un = .{ .a = stage1 } }),
                    .dec => try self.func.appendInst(self.gpa, self.cur_bb, .a64_aesimc, .v128, .{ .un = .{ .a = stage1 } }),
                    .enc_last, .dec_last => stage1,
                };
                self.vals[bi] = .{ .scalar = res };
                return;
            }

            // Form 11: `Block.invMixColumns` and `KeySchedule.invert` (`aesimc`).
            const is_imc_block = unwrapped.outputs.len == 1 and unwrapped.inputs.len == 1 and unwrapped.outputs[0] == .none and
                asmLinesMatchNormalized(unwrapped.source, aes_imc_lines);
            const is_imc_rk = !is_imc_block and unwrapped.outputs.len == 1 and unwrapped.inputs.len == 1 and unwrapped.outputs[0] == .none and
                asmLinesMatchNormalized(unwrapped.source, aes_imc_rk_lines);
            if (is_imc_block or is_imc_rk) {
                const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
                if (vt.sty != .v128) return self.fail("assembly");
                var out_it = unwrapped.iterateOutputs();
                const outp = out_it.next().?;
                var in_it = unwrapped.iterateInputs();
                const in0 = in_it.next().?;
                const exp_out_name: []const u8 = if (is_imc_block) "out" else "inv_rk";
                const exp_in_name: []const u8 = if (is_imc_block) "in" else "rk";
                if (!std.mem.eql(u8, outp.constraint, "=x") or !std.mem.eql(u8, outp.name, exp_out_name) or
                    !std.mem.eql(u8, in0.constraint, "x") or !std.mem.eql(u8, in0.name, exp_in_name))
                {
                    return self.fail("assembly");
                }
                const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
                if (t0.sty != .v128) return self.fail("assembly");
                const in_v = try self.lowerScalarRef(in0.operand);
                const res = try self.func.appendInst(self.gpa, self.cur_bb, .a64_aesimc, .v128, .{ .un = .{ .a = in_v } });
                self.vals[bi] = .{ .scalar = res };
                return;
            }

            // Form 12: `std.crypto.ghash_polyval.clmulPmull` (`pmull` / `pmull2`).
            const is_pmull = unwrapped.outputs.len == 1 and unwrapped.inputs.len == 2 and unwrapped.outputs[0] == .none and
                asmLinesMatchNormalized(unwrapped.source, pmull_lines);
            const is_pmull2 = !is_pmull and unwrapped.outputs.len == 1 and unwrapped.inputs.len == 2 and unwrapped.outputs[0] == .none and
                asmLinesMatchNormalized(unwrapped.source, pmull2_lines);
            if (is_pmull or is_pmull2) {
                const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
                if (vt.sty != .v128) return self.fail("assembly");
                var out_it = unwrapped.iterateOutputs();
                const outp = out_it.next().?;
                var in_it = unwrapped.iterateInputs();
                const in0 = in_it.next().?;
                const in1 = in_it.next().?;
                if (!std.mem.eql(u8, outp.constraint, "=w") or !std.mem.eql(u8, outp.name, "out") or
                    !std.mem.eql(u8, in0.constraint, "w") or !std.mem.eql(u8, in0.name, "x") or
                    !std.mem.eql(u8, in1.constraint, "w") or !std.mem.eql(u8, in1.name, "y"))
                {
                    return self.fail("assembly");
                }
                const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
                const t1 = self.mapVectorType(self.air.typeOf(in1.operand, ip)) orelse return self.fail("assembly");
                if (t0.sty != .v128 or t1.sty != .v128) return self.fail("assembly");
                const x_v = try self.lowerScalarRef(in0.operand);
                const y_v = try self.lowerScalarRef(in1.operand);
                const pmull_op: ir.Opcode = if (is_pmull2) .a64_pmull2 else .a64_pmull;
                const res = try self.func.appendInst(self.gpa, self.cur_bb, pmull_op, .v128, .{
                    .bin = .{ .a = x_v, .b = y_v },
                });
                self.vals[bi] = .{ .scalar = res };
                return;
            }

            // Forms 13 & 14: `KeySchedule.drc128` and `KeySchedule.drc256` key-expansion steps.
            // Lowered directly to pure SSA ops (`vsplat`, `a64_tbl`, `a64_ext12`, `a64_aese`, `vbin .bit_xor`).
            const is_drc128 = unwrapped.outputs.len == 5 and unwrapped.inputs.len == 4 and
                unwrapped.outputs[0] == .none and
                unwrapped.outputs[1] != .none and unwrapped.outputs[2] != .none and
                unwrapped.outputs[3] != .none and unwrapped.outputs[4] != .none and
                asmLinesMatchNormalized(unwrapped.source, drc128_lines);
            const is_drc256 = !is_drc128 and unwrapped.outputs.len == 5 and unwrapped.inputs.len == 5 and
                unwrapped.outputs[0] == .none and
                unwrapped.outputs[1] != .none and unwrapped.outputs[2] != .none and
                unwrapped.outputs[3] != .none and unwrapped.outputs[4] != .none and
                asmLinesMatchNormalized(unwrapped.source, drc256_lines);
            if (is_drc128 or is_drc256) {
                const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
                if (vt.sty != .v128) return self.fail("assembly");
                var out_it = unwrapped.iterateOutputs();
                const out_r = out_it.next().?;
                const out_v1 = out_it.next().?;
                const out_v2 = out_it.next().?;
                const out_v3 = out_it.next().?;
                const out_v4 = out_it.next().?;
                if (!std.mem.eql(u8, out_r.constraint, "=&x") or !std.mem.eql(u8, out_r.name, "r") or
                    !std.mem.eql(u8, out_v1.constraint, "=&x") or !std.mem.eql(u8, out_v1.name, "v1") or
                    !std.mem.eql(u8, out_v2.constraint, "=&x") or !std.mem.eql(u8, out_v2.name, "v2") or
                    !std.mem.eql(u8, out_v3.constraint, "=&x") or !std.mem.eql(u8, out_v3.name, "v3") or
                    !std.mem.eql(u8, out_v4.constraint, "=&x") or !std.mem.eql(u8, out_v4.name, "v4"))
                {
                    return self.fail("assembly");
                }
                const out_ptrs = [_]Air.Inst.Ref{ out_v1.operand, out_v2.operand, out_v3.operand, out_v4.operand };
                for (out_ptrs) |op_ref| {
                    const pty = self.air.typeOf(op_ref, ip);
                    if (!self.isSupportedScalarPtr(pty)) return self.fail("assembly");
                    const cvt = self.mapVectorType(pty.childType(self.zcu)) orelse return self.fail("assembly");
                    if (cvt.sty != .v128) return self.fail("assembly");
                }

                var in_it = unwrapped.iterateInputs();
                const in_rc = in_it.next().?;
                const in_t = in_it.next().?;
                const in_tx_opt = if (is_drc256) in_it.next().? else null;
                const in_zero = in_it.next().?;
                const in_mask = in_it.next().?;
                if (!std.mem.eql(u8, in_rc.constraint, "N") or !std.mem.eql(u8, in_rc.name, "rc") or
                    !std.mem.eql(u8, in_t.constraint, "x") or !std.mem.eql(u8, in_t.name, "t") or
                    !std.mem.eql(u8, in_zero.constraint, "x") or !std.mem.eql(u8, in_zero.name, "zero") or
                    !std.mem.eql(u8, in_mask.constraint, "x") or !std.mem.eql(u8, in_mask.name, "mask"))
                {
                    return self.fail("assembly");
                }
                if (in_tx_opt) |in_tx| {
                    if (!std.mem.eql(u8, in_tx.constraint, "x") or !std.mem.eql(u8, in_tx.name, "tx")) {
                        return self.fail("assembly");
                    }
                    const tx_vt = self.mapVectorType(self.air.typeOf(in_tx.operand, ip)) orelse return self.fail("assembly");
                    if (tx_vt.sty != .v128) return self.fail("assembly");
                }
                const rc_ty = self.air.typeOf(in_rc.operand, ip);
                const rc_sty = self.mapScalarType(rc_ty) orelse return self.fail("assembly");
                if (rc_sty != .i8 or self.isSignedIntType(rc_ty)) return self.fail("assembly");
                const t_vt = self.mapVectorType(self.air.typeOf(in_t.operand, ip)) orelse return self.fail("assembly");
                const z_vt = self.mapVectorType(self.air.typeOf(in_zero.operand, ip)) orelse return self.fail("assembly");
                const m_vt = self.mapVectorType(self.air.typeOf(in_mask.operand, ip)) orelse return self.fail("assembly");
                if (t_vt.sty != .v128 or z_vt.sty != .v128 or m_vt.sty != .v128) return self.fail("assembly");

                const rc_i8 = try self.lowerScalarRef(in_rc.operand);
                const rc_i32 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i32, .{ .un = .{ .a = rc_i8 } });
                const v2_0 = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                    .vsplat = .{ .a = rc_i32, .elem = .i32 },
                });
                const t_v = try self.lowerScalarRef(in_t.operand);
                const tx_v = if (in_tx_opt) |in_tx| try self.lowerScalarRef(in_tx.operand) else t_v;
                const zero_v = try self.lowerScalarRef(in_zero.operand);
                const mask_v = try self.lowerScalarRef(in_mask.operand);

                // Common prefix:
                //   tbl  v4.16b, {t.16b}, mask.16b
                //   ext  r.16b, zero.16b, (t or tx).16b, #12
                //   aese v4.16b, zero.16b
                const v4_0 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_tbl, .v128, .{
                    .bin = .{ .a = t_v, .b = mask_v },
                });
                const r_0 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_ext12, .v128, .{
                    .bin = .{ .a = zero_v, .b = tx_v },
                });
                const v4_1 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_aese, .v128, .{
                    .bin = .{ .a = v4_0, .b = zero_v },
                });

                var v1_final: InstId = .none;
                var v2_final: InstId = v2_0;
                var v3_final: InstId = .none;
                var r_final: InstId = .none;

                if (is_drc128) {
                    const v2_1 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                        .vbin = .{ .op = .bit_xor, .elem = .i8, .a = r_0, .b = v2_0 },
                    });
                    const r_1 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_ext12, .v128, .{
                        .bin = .{ .a = zero_v, .b = r_0 },
                    });
                    const v1_0 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                        .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v2_1, .b = t_v },
                    });
                    const v3_0 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_ext12, .v128, .{
                        .bin = .{ .a = zero_v, .b = r_1 },
                    });
                    const v1_1 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                        .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_0, .b = r_1 },
                    });
                    const r_2 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                        .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_1, .b = v3_0 },
                    });
                    const r_3 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                        .vbin = .{ .op = .bit_xor, .elem = .i8, .a = r_2, .b = v4_1 },
                    });
                    v1_final = v1_1;
                    v2_final = v2_1;
                    v3_final = v3_0;
                    r_final = r_3;
                } else {
                    const v1_0 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                        .vbin = .{ .op = .bit_xor, .elem = .i8, .a = tx_v, .b = r_0 },
                    });
                    const r_1 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_ext12, .v128, .{
                        .bin = .{ .a = zero_v, .b = r_0 },
                    });
                    const v1_1 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                        .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_0, .b = r_1 },
                    });
                    const v3_0 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_ext12, .v128, .{
                        .bin = .{ .a = zero_v, .b = r_1 },
                    });
                    const v1_2 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                        .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_1, .b = v2_0 },
                    });
                    const v1_3 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                        .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_2, .b = v3_0 },
                    });
                    const r_2 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                        .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_3, .b = v4_1 },
                    });
                    v1_final = v1_3;
                    v2_final = v2_0;
                    v3_final = v3_0;
                    r_final = r_2;
                }

                const out_vals = [_]InstId{ v1_final, v2_final, v3_final, v4_1 };
                for (out_ptrs, out_vals) |op_ref, val_id| {
                    const pty = self.air.typeOf(op_ref, ip);
                    const ptr_id = try self.lowerScalarRef(op_ref);
                    const flags = memFlagsForAlign(pty.ptrAlignment(self.zcu).toByteUnits() orelse 1, pty.isVolatilePtr(self.zcu));
                    try self.emitStoreVal(ptr_id, 0, pty.childType(self.zcu), .{ .scalar = val_id }, flags, false);
                }
                self.vals[bi] = .{ .scalar = r_final };
                return;
            }
        }

        return self.fail("assembly");
    }

    /// Compares non-empty lines of `src` against `expected`, collapsing consecutive spaces/tabs
    /// within each line so formatting whitespace cannot reject an exact match while any altered
    /// mnemonic, register, or immediate fails closed.
    fn asmLinesMatchNormalized(src: []const u8, expected: []const []const u8) bool {
        var line_it = std.mem.splitScalar(u8, src, '\n');
        var idx: usize = 0;
        while (line_it.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r");
            if (line.len == 0) continue;
            if (idx >= expected.len) return false;
            var got_toks = std.mem.tokenizeAny(u8, line, " \t");
            var exp_toks = std.mem.tokenizeAny(u8, expected[idx], " \t");
            while (true) {
                const g = got_toks.next();
                const e = exp_toks.next();
                if (g == null and e == null) break;
                if (g == null or e == null) return false;
                if (!std.mem.eql(u8, g.?, e.?)) return false;
            }
            idx += 1;
        }
        return idx == expected.len;
    }

    /// Intercepts calls to the `__zest_gpu_*` extern wrappers declared in `std.zest.gpu.intrinsics`
    /// when lowering a `spirv64-vulkan` kernel, emitting `.gpu_barrier`, `.gpu_subgroup`, or
    /// `.gpu_builtin` directly with zero external call in the resulting SPIR-V module.
    fn tryLowerGpuIntrinsic(
        self: *LowerCtx,
        inst: Air.Inst.Index,
        direct_nav: ?InternPool.Nav.Index,
        fn_info: InternPool.Key.FuncType,
        args: []const Air.Inst.Ref,
    ) LowerError!bool {
        if (!self.is_spirv_kernel) return false;
        const nav = direct_nav orelse return false;
        const ip = self.ip;
        const zcu = self.zcu;
        const nav_obj = ip.getNav(nav);
        const ext = nav_obj.getExtern(ip) orelse return false;
        const name = nav_obj.name.toSlice(ip);
        const bi = @backingInt(inst);

        const Kind = union(enum) {
            barrier: ir.GpuBarrierKind,
            subgroup: ir.GpuSubgroupOp,
            builtin: ir.GpuBuiltin,
            f16_to_f32,
            pack_f16x2,
            mma_m16n8k16_f16_f32,
            mma_extract_f32,
            cp_async: ir.GpuCpAsyncMode,
            cp_async_ctl: ir.GpuCpAsyncCtl,
            ldmatrix: ir.GpuLdMatrixKind,
            ldmatrix_extract_u32,
        };
        const kind: Kind = if (std.mem.eql(u8, name, "__zest_gpu_barrier_wg"))
            .{ .barrier = .workgroup }
        else if (std.mem.eql(u8, name, "__zest_gpu_barrier_sg"))
            .{ .barrier = .subgroup }
        else if (std.mem.eql(u8, name, "__zest_gpu_subgroup_fadd"))
            .{ .subgroup = .fadd }
        else if (std.mem.eql(u8, name, "__zest_gpu_subgroup_fmax"))
            .{ .subgroup = .fmax }
        else if (std.mem.eql(u8, name, "__zest_gpu_quad_fadd"))
            .{ .subgroup = .quad_add }
        else if (std.mem.eql(u8, name, "__zest_gpu_quad_fmax"))
            .{ .subgroup = .quad_max }
        else if (std.mem.eql(u8, name, "__zest_gpu_subgroup_lane_id"))
            .{ .builtin = .subgroup_lane_id }
        else if (std.mem.eql(u8, name, "__zest_gpu_subgroup_id"))
            .{ .builtin = .subgroup_id }
        else if (std.mem.eql(u8, name, "__zest_gpu_num_subgroups"))
            .{ .builtin = .num_subgroups }
        else if (std.mem.eql(u8, name, "__zest_gpu_subgroup_size"))
            .{ .builtin = .subgroup_size }
        else if (std.mem.eql(u8, name, "__zest_gpu_f16_to_f32") or std.mem.eql(u8, name, "__zest_gpu_f16_to_f32_u16"))
            .f16_to_f32
        else if (std.mem.eql(u8, name, "__zest_gpu_pack_f16x2"))
            .pack_f16x2
        else if (std.mem.eql(u8, name, "__zest_gpu_mma_m16n8k16_f16_f32"))
            .mma_m16n8k16_f16_f32
        else if (std.mem.eql(u8, name, "__zest_gpu_mma_extract_f32"))
            .mma_extract_f32
        else if (std.mem.eql(u8, name, "__zest_gpu_cp_async_16_l2_128b"))
            .{ .cp_async = .cg_16_l2_128b }
        else if (std.mem.eql(u8, name, "__zest_gpu_cp_async_commit_group"))
            .{ .cp_async_ctl = .commit_group }
        else if (std.mem.eql(u8, name, "__zest_gpu_cp_async_wait_group"))
            .{ .cp_async_ctl = .wait_group }
        else if (std.mem.eql(u8, name, "__zest_gpu_ldmatrix_m8n8_x4"))
            .{ .ldmatrix = .m8n8_x4 }
        else if (std.mem.eql(u8, name, "__zest_gpu_ldmatrix_m8n8_x4_trans"))
            .{ .ldmatrix = .m8n8_x4_trans }
        else if (std.mem.eql(u8, name, "__zest_gpu_ldmatrix_m8n8_x2"))
            .{ .ldmatrix = .m8n8_x2 }
        else if (std.mem.eql(u8, name, "__zest_gpu_ldmatrix_m8n8_x2_trans"))
            .{ .ldmatrix = .m8n8_x2_trans }
        else if (std.mem.eql(u8, name, "__zest_gpu_ldmatrix_extract_u32"))
            .ldmatrix_extract_u32
        else
            return false;

        if (ext.lib_name != .none or fn_info.cc != .spirv_device or fn_info.is_var_args or fn_info.comptime_bits != 0) {
            return self.fail("gpu_intrinsic_sig");
        }
        const ret_ty: Type = .fromInterned(fn_info.return_type);

        switch (kind) {
            .barrier => |bkind| {
                if (args.len != 0 or fn_info.param_types.len != 0 or ret_ty.toIntern() != .void_type) {
                    return self.fail("gpu_intrinsic_sig");
                }
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_barrier, .void, .{
                    .gpu_barrier = bkind,
                });
                self.vals[bi] = .void;
                return true;
            },
            .subgroup => |sg_op| {
                if (args.len != 1 or fn_info.param_types.len != 1) return self.fail("gpu_intrinsic_sig");
                const param_ty: Type = .fromInterned(fn_info.param_types.get(ip)[0]);
                if (param_ty.toIntern() != .f32_type or ret_ty.toIntern() != .f32_type) {
                    return self.fail("gpu_intrinsic_sig");
                }
                if (self.air.typeOf(args[0], ip).toIntern() != .f32_type) {
                    return self.fail("gpu_intrinsic_sig");
                }
                const a = try self.lowerScalarRef(args[0]);
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_subgroup, .f32, .{
                    .gpu_subgroup = .{ .op = sg_op, .a = a },
                });
                self.vals[bi] = .{ .scalar = id };
                return true;
            },
            .builtin => |bk| {
                if (args.len != 0 or fn_info.param_types.len != 0) return self.fail("gpu_intrinsic_sig");
                if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                const info = ret_ty.intInfo(zcu);
                if (info.signedness != .unsigned or info.bits != 32) return self.fail("gpu_intrinsic_sig");
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_builtin, .i32, .{
                    .gpu_builtin = bk,
                });
                self.vals[bi] = .{ .scalar = id };
                return true;
            },
            .f16_to_f32 => {
                if (args.len != 1 or fn_info.param_types.len != 1) return self.fail("gpu_intrinsic_sig");
                const param_ty: Type = .fromInterned(fn_info.param_types.get(ip)[0]);
                if (param_ty.zigTypeTag(zcu) != .int or ret_ty.toIntern() != .f32_type) {
                    return self.fail("gpu_intrinsic_sig");
                }
                const info = param_ty.intInfo(zcu);
                if (info.signedness != .unsigned or (info.bits != 16 and info.bits != 32)) {
                    return self.fail("gpu_intrinsic_sig");
                }
                const a_ty = self.air.typeOf(args[0], ip);
                if (a_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                const a_info = a_ty.intInfo(zcu);
                if (a_info.signedness != .unsigned or (a_info.bits != 16 and a_info.bits != 32)) {
                    return self.fail("gpu_intrinsic_sig");
                }
                const a = try self.lowerScalarRef(args[0]);
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .f16_to_f32, .f32, .{
                    .un = .{ .a = a },
                });
                self.vals[bi] = .{ .scalar = id };
                return true;
            },
            .pack_f16x2 => {
                if (args.len != 2 or fn_info.param_types.len != 2) return self.fail("gpu_intrinsic_sig");
                if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                const ret_info = ret_ty.intInfo(zcu);
                if (ret_info.signedness != .unsigned or ret_info.bits != 32) return self.fail("gpu_intrinsic_sig");
                const ptypes = fn_info.param_types.get(ip);
                if (Type.fromInterned(ptypes[0]).toIntern() != .f32_type or
                    Type.fromInterned(ptypes[1]).toIntern() != .f32_type)
                {
                    return self.fail("gpu_intrinsic_sig");
                }
                if (self.air.typeOf(args[0], ip).toIntern() != .f32_type or
                    self.air.typeOf(args[1], ip).toIntern() != .f32_type)
                {
                    return self.fail("gpu_intrinsic_sig");
                }
                const lo = try self.lowerScalarRef(args[0]);
                const hi = try self.lowerScalarRef(args[1]);
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_pack_f16x2, .i32, .{
                    .bin = .{ .a = lo, .b = hi },
                });
                self.vals[bi] = .{ .scalar = id };
                return true;
            },
            .mma_m16n8k16_f16_f32 => {
                if (args.len != 10 or fn_info.param_types.len != 10) return self.fail("gpu_intrinsic_sig");
                if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                const ret_info = ret_ty.intInfo(zcu);
                if (ret_info.signedness != .unsigned or ret_info.bits != 64) return self.fail("gpu_intrinsic_sig");

                const ptypes = fn_info.param_types.get(ip);
                var mma_args: [10]InstId = undefined;
                for (0..6) |idx| {
                    const pty: Type = .fromInterned(ptypes[idx]);
                    const aty = self.air.typeOf(args[idx], ip);
                    if (pty.zigTypeTag(zcu) != .int or aty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                    const pinfo = pty.intInfo(zcu);
                    const ainfo = aty.intInfo(zcu);
                    if (pinfo.signedness != .unsigned or pinfo.bits != 32) return self.fail("gpu_intrinsic_sig");
                    if (ainfo.signedness != .unsigned or ainfo.bits != 32) return self.fail("gpu_intrinsic_sig");
                    mma_args[idx] = try self.lowerScalarRef(args[idx]);
                }
                for (6..10) |idx| {
                    const pty: Type = .fromInterned(ptypes[idx]);
                    const aty = self.air.typeOf(args[idx], ip);
                    if (pty.toIntern() != .f32_type or aty.toIntern() != .f32_type) return self.fail("gpu_intrinsic_sig");
                    mma_args[idx] = try self.lowerScalarRef(args[idx]);
                }
                const range = try self.func.addInstList(self.gpa, &mma_args);
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_mma, .i64, .{
                    .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = range },
                });
                self.vals[bi] = .{ .scalar = id };
                return true;
            },
            .mma_extract_f32 => {
                if (args.len != 2 or fn_info.param_types.len != 2) return self.fail("gpu_intrinsic_sig");
                if (ret_ty.toIntern() != .f32_type) return self.fail("gpu_intrinsic_sig");
                const ptypes = fn_info.param_types.get(ip);
                const tok_pty: Type = .fromInterned(ptypes[0]);
                const lane_pty: Type = .fromInterned(ptypes[1]);
                if (tok_pty.zigTypeTag(zcu) != .int or lane_pty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                if (tok_pty.intInfo(zcu).signedness != .unsigned or tok_pty.intInfo(zcu).bits != 64) return self.fail("gpu_intrinsic_sig");
                if (lane_pty.intInfo(zcu).signedness != .unsigned or lane_pty.intInfo(zcu).bits != 32) return self.fail("gpu_intrinsic_sig");

                const lane_u8: u8 = blk: {
                    if (args[1].toInterned()) |rip| {
                        const val = Value.fromInterned(rip);
                        if (val.isUndef(zcu)) return self.fail("gpu_intrinsic_sig");
                        const lane_u64 = val.toUnsignedInt(zcu);
                        if (lane_u64 >= 4) return self.fail("gpu_intrinsic_sig");
                        break :blk @intCast(lane_u64);
                    }
                    const lane_id = try self.lowerScalarRef(args[1]);
                    const lane_inst = self.func.instConst(lane_id);
                    if (lane_inst.op != .iconst or lane_inst.data.imm64 >= 4) return self.fail("gpu_intrinsic_sig");
                    break :blk @intCast(lane_inst.data.imm64);
                };

                const tok = try self.lowerScalarRef(args[0]);
                if (self.func.instConst(tok).op != .gpu_mma) return self.fail("gpu_intrinsic_sig");
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_mma_extract, .f32, .{
                    .gpu_mma_extract = .{ .mma = tok, .lane = lane_u8 },
                });
                self.vals[bi] = .{ .scalar = id };
                return true;
            },
            .cp_async => |mode| {
                if (args.len != 2 or fn_info.param_types.len != 2 or ret_ty.toIntern() != .void_type) {
                    return self.fail("gpu_intrinsic_sig");
                }
                const ptypes = fn_info.param_types.get(ip);
                const dst_pty: Type = .fromInterned(ptypes[0]);
                const src_pty: Type = .fromInterned(ptypes[1]);
                if (!self.isSharedPtr(dst_pty) or !self.isGlobalGpuPtr(src_pty)) {
                    return self.fail("gpu_intrinsic_sig");
                }
                const dst_val = try self.lowerRef(args[0]);
                const dst_sh = switch (dst_val) {
                    .shared_ptr => |sp| sp.ptr,
                    else => return self.fail("gpu_intrinsic_sig"),
                };
                const src_ty = self.air.typeOf(args[1], ip);
                if (!self.isGlobalGpuPtr(src_ty)) return self.fail("gpu_intrinsic_sig");
                const src_gl = try self.lowerScalarRef(args[1]);
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_cp_async, .void, .{
                    .gpu_cp_async = .{
                        .dst_shared = dst_sh,
                        .src_global = src_gl,
                        .mode = mode,
                    },
                });
                self.vals[bi] = .void;
                return true;
            },
            .cp_async_ctl => |ctl_op| {
                if (ret_ty.toIntern() != .void_type) return self.fail("gpu_intrinsic_sig");
                switch (ctl_op) {
                    .commit_group => {
                        if (args.len != 0 or fn_info.param_types.len != 0) return self.fail("gpu_intrinsic_sig");
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_cp_async_ctl, .void, .{
                            .gpu_cp_async_ctl = .{ .op = .commit_group, .count = 0 },
                        });
                    },
                    .wait_group => {
                        if (args.len != 1 or fn_info.param_types.len != 1) return self.fail("gpu_intrinsic_sig");
                        const cnt_pty: Type = .fromInterned(fn_info.param_types.get(ip)[0]);
                        if (cnt_pty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                        const cinfo = cnt_pty.intInfo(zcu);
                        if (cinfo.signedness != .unsigned or cinfo.bits != 32) return self.fail("gpu_intrinsic_sig");
                        const count_u8: u8 = blk: {
                            if (args[0].toInterned()) |rip| {
                                const val = Value.fromInterned(rip);
                                if (val.isUndef(zcu)) return self.fail("gpu_intrinsic_sig");
                                const n_u64 = val.toUnsignedInt(zcu);
                                if (n_u64 > std.math.maxInt(u8)) return self.fail("gpu_intrinsic_sig");
                                break :blk @intCast(n_u64);
                            }
                            const cnt_id = try self.lowerScalarRef(args[0]);
                            const cnt_inst = self.func.instConst(cnt_id);
                            if (cnt_inst.op != .iconst or cnt_inst.data.imm64 > std.math.maxInt(u8)) {
                                return self.fail("gpu_intrinsic_sig");
                            }
                            break :blk @intCast(cnt_inst.data.imm64);
                        };
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_cp_async_ctl, .void, .{
                            .gpu_cp_async_ctl = .{ .op = .wait_group, .count = count_u8 },
                        });
                    },
                }
                self.vals[bi] = .void;
                return true;
            },
            .ldmatrix => |lm_kind| {
                if (args.len != 1 or fn_info.param_types.len != 1) return self.fail("gpu_intrinsic_sig");
                if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                const ret_info = ret_ty.intInfo(zcu);
                if (ret_info.signedness != .unsigned or ret_info.bits != 64) return self.fail("gpu_intrinsic_sig");
                const ptr_pty: Type = .fromInterned(fn_info.param_types.get(ip)[0]);
                if (!self.isSharedPtr(ptr_pty)) return self.fail("gpu_intrinsic_sig");
                const ptr_val = try self.lowerRef(args[0]);
                const sh_ptr = switch (ptr_val) {
                    .shared_ptr => |sp| sp.ptr,
                    else => return self.fail("gpu_intrinsic_sig"),
                };
                const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_ldmatrix, .i64, .{
                    .gpu_ldmatrix = .{ .ptr = sh_ptr, .kind = lm_kind },
                });
                self.vals[bi] = .{ .scalar = id };
                return true;
            },
            .ldmatrix_extract_u32 => {
                if (args.len != 2 or fn_info.param_types.len != 2) return self.fail("gpu_intrinsic_sig");
                if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                const rinfo = ret_ty.intInfo(zcu);
                if (rinfo.signedness != .unsigned or rinfo.bits != 32) return self.fail("gpu_intrinsic_sig");
                const ptypes = fn_info.param_types.get(ip);
                const tok_pty: Type = .fromInterned(ptypes[0]);
                const lane_pty: Type = .fromInterned(ptypes[1]);
                if (tok_pty.zigTypeTag(zcu) != .int or lane_pty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                if (tok_pty.intInfo(zcu).signedness != .unsigned or tok_pty.intInfo(zcu).bits != 64) return self.fail("gpu_intrinsic_sig");
                if (lane_pty.intInfo(zcu).signedness != .unsigned or lane_pty.intInfo(zcu).bits != 32) return self.fail("gpu_intrinsic_sig");

                const tok = try self.lowerScalarRef(args[0]);
                const tok_inst = self.func.instConst(tok);
                if (tok_inst.op != .gpu_ldmatrix) return self.fail("gpu_intrinsic_sig");
                const max_lanes = tok_inst.data.gpu_ldmatrix.kind.numRegs();

                const lane_u8: u8 = blk: {
                    if (args[1].toInterned()) |rip| {
                        const val = Value.fromInterned(rip);
                        if (val.isUndef(zcu)) return self.fail("gpu_intrinsic_sig");
                        const lane_u64 = val.toUnsignedInt(zcu);
                        if (lane_u64 >= max_lanes) return self.fail("gpu_intrinsic_sig");
                        break :blk @intCast(lane_u64);
                    }
                    const lane_id = try self.lowerScalarRef(args[1]);
                    const lane_inst = self.func.instConst(lane_id);
                    if (lane_inst.op != .iconst or lane_inst.data.imm64 >= max_lanes) return self.fail("gpu_intrinsic_sig");
                    break :blk @intCast(lane_inst.data.imm64);
                };

                const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_ldmatrix_extract, .i32, .{
                    .gpu_ldmatrix_extract = .{ .tok = tok, .lane = lane_u8 },
                });
                self.vals[bi] = .{ .scalar = id };
                return true;
            },
        }
    }

    fn lowerCall(self: *LowerCtx, inst: Air.Inst.Index) LowerError!void {
        const zcu = self.zcu;
        const ip = self.ip;
        const unwrapped = self.air.unwrapCall(inst);
        const callee_ty = self.air.typeOf(unwrapped.callee, ip);
        const fn_ty = if (callee_ty.zigTypeTag(zcu) == .pointer) blk: {
            if (!self.isSupportedScalarPtr(callee_ty)) return self.fail("call_callee_ptr");
            break :blk callee_ty.childType(zcu);
        } else callee_ty;
        const fn_info = zcu.typeToFunc(fn_ty) orelse return self.fail("call_fn_info");

        const direct_nav: ?InternPool.Nav.Index = if (unwrapped.callee.toInterned()) |c_ip| switch (ip.indexToKey(c_ip)) {
            .func => |f| f.owner_nav,
            .@"extern" => |e| e.owner_nav,
            .ptr => |p| if (p.byte_offset == 0 and p.base_addr == .nav) p.base_addr.nav else null,
            else => null,
        } else null;

        if (try self.tryLowerGpuIntrinsic(inst, direct_nav, fn_info, unwrapped.args)) {
            return;
        }

        const is_sysv_call = (fn_info.cc == .x86_64_sysv) and !self.any_error_tracing and self.zcu.getTarget().cpu.arch == .x86_64;
        const is_win64_call = (fn_info.cc == .x86_64_win) and !self.any_error_tracing and self.zcu.getTarget().cpu.arch == .x86_64;
        const is_aapcs64_call = (fn_info.cc == .aarch64_aapcs or fn_info.cc == .aarch64_aapcs_darwin) and !self.any_error_tracing and self.isAarch64();
        // Darwin ARM64 passes all variadic arguments on the stack in 8-byte aligned slots
        // (matching `Select.zig`'s `CallAbiIterator.nonSysvVarArg`).
        const is_aapcs64_darwin_varargs = fn_info.is_var_args and fn_info.cc == .aarch64_aapcs_darwin and !self.any_error_tracing and self.isAarch64();
        // System V AMD64 C variadic calls pass fixed and variadic scalar arguments using the
        // exact same GP (`rdi..r9`) / SSE (`xmm0..xmm7`) / 8-byte stack-slot rules, and pass
        // the exact count (`0..8`) of SSE register arguments in `%al`.
        const is_sysv_varargs = fn_info.is_var_args and is_sysv_call;
        if ((fn_info.is_var_args and !is_aapcs64_darwin_varargs and !is_sysv_varargs) or (fn_info.cc != .auto and !is_sysv_call and !is_win64_call and !is_aapcs64_call)) return self.fail("call_cc");

        const ret_ty: Type = .fromInterned(fn_info.return_type);
        const ret_abi = self.classifyRetAbi(ret_ty, is_aapcs64_call, is_sysv_call) orelse return self.fail("call_ret_abi");
        const sysv_ret_agg_ok = is_sysv_call and (ret_abi == .gp_agg or ret_abi == .gp_pair) and self.classifySysVIntAgg(ret_ty, .ret) != null;
        if ((is_sysv_call or is_win64_call or is_aapcs64_call) and ret_abi != .none and ret_abi != .scalar and !sysv_ret_agg_ok and !(is_aapcs64_call and ret_abi == .gp_pair and (self.isA64F80(ret_ty) or self.is128Int(ret_ty)))) return self.fail("call_cc");
        const is_darwin_sub32_ret = fn_info.cc == .aarch64_aapcs_darwin and ret_abi == .scalar and self.isSub32IntScalar(ret_ty);

        var reg_args: std.ArrayListUnmanaged(InstId) = .empty;
        defer reg_args.deinit(self.gpa);

        if (direct_nav == null) {
            const callee_ptr = try self.lowerScalarRef(unwrapped.callee);
            try reg_args.append(self.gpa, callee_ptr);
        }

        var gp_left: usize = if (is_sysv_call) 6 else if (is_win64_call) 4 else if (self.any_error_tracing) 7 else 8;
        var fp_left: usize = if (is_win64_call) 4 else 8;
        // Win64 mandates 32 bytes of caller-allocated shadow/home space at `[rsp + 0..32)`
        // before every outgoing `call`, with stack args starting at `[rsp + 32]`.
        var stack_off: u64 = if (is_win64_call) 32 else 0;
        var win64_slot: usize = 0;
        var max_stack_align: u64 = 16;

        // Allocate sret slot and pass as first GP param if needed.
        // On AArch64 AAPCS64, `sret` is passed in `x8` and does NOT consume `x0..x7`.
        const is_a64_sret_call = self.isAarch64() and ret_abi == .sret;
        var sret_slot_ptr: InstId = .none;
        if (ret_abi == .sret) {
            sret_slot_ptr = try self.allocSlotForType(ret_ty);
            try reg_args.append(self.gpa, sret_slot_ptr);
            if (!is_a64_sret_call) gp_left -= 1;
        }

        // First lower all arguments before storing into call_frame (so nested/complex evals stay clean).
        const LoweredArg = struct {
            ty: Type,
            val: LoweredVal,
            ref: Air.Inst.Ref,
            is_a64_darwin_vararg: bool,
            is_sysv_vararg: bool,
        };
        var eval_args: std.ArrayListUnmanaged(LoweredArg) = .empty;
        defer eval_args.deinit(self.gpa);
        for (unwrapped.args, 0..) |arg_ref, raw_idx| {
            const arg_ty = self.air.typeOf(arg_ref, ip);
            if (!arg_ty.hasRuntimeBits(zcu)) continue;
            if (arg_ty.isVector(zcu)) {
                const ok_16b = self.isAarch64() and self.mapVectorType(arg_ty) != null and arg_ty.abiSize(zcu) == 16;
                const ok_small = self.isAarch64() and fn_info.cc == .auto and
                    (self.wideIntVecInfo(arg_ty) != null or self.packedIntVecInfo(arg_ty) != null) and
                    switch (arg_ty.abiSize(zcu)) {
                        1, 2, 4, 8 => true,
                        else => false,
                    };
                if (!ok_16b and !ok_small) {
                    return self.fail("call_arg_vec");
                }
            }
            const is_a64_darwin_vararg = is_aapcs64_darwin_varargs and raw_idx >= fn_info.param_types.len;
            const is_sysv_vararg = is_sysv_varargs and raw_idx >= fn_info.param_types.len;
            const sysv_arg_agg_ok = is_sysv_call and !is_sysv_vararg and self.classifySysVIntAgg(arg_ty, .arg) != null;
            if ((is_sysv_call or is_win64_call or is_aapcs64_call) and self.mapScalarType(arg_ty) == null and !sysv_arg_agg_ok and !(is_aapcs64_call and self.is128Int(arg_ty))) return self.fail("call_cc");
            if (is_a64_darwin_vararg and (arg_ty.zigTypeTag(zcu) == .float or arg_ty.abiSize(zcu) > 8)) return self.fail("call_a64_darwin_vararg_ty");
            if (self.isAarch64() and self.isSupportedMemType(arg_ty) and self.isAarch64Hfa(arg_ty, is_aapcs64_call) and
                !self.isAarch64F128PairHfa(arg_ty) and
                !(fn_info.cc == .auto and self.a64AutoHfa(arg_ty) != null))
            {
                return self.fail("call_a64_hfa");
            }
            const v = try self.lowerRef(arg_ref);
            try eval_args.append(self.gpa, .{
                .ty = arg_ty,
                .val = v,
                .ref = arg_ref,
                .is_a64_darwin_vararg = is_a64_darwin_vararg,
                .is_sysv_vararg = is_sysv_vararg,
            });
        }

        // Inline small constant-length `std.mem.eqlBytes(a, b)` calls (0..16B) directly in SSA
        // before emitting a call instruction, or tag the call so post-GVN `lowerConstEqlBytesCalls`
        // can inline it once `sliceAsBytes` diamonds fold to constant lengths.
        const is_std_eql_bytes: bool = if (direct_nav) |nav|
            eval_args.items.len == 2 and self.isStdEqlBytesCall(
                nav,
                ret_ty,
                eval_args.items[0].ty,
                eval_args.items[0].val,
                eval_args.items[1].ty,
                eval_args.items[1].val,
            )
        else
            false;
        if (is_std_eql_bytes) {
            if (try self.tryLowerConstEqlBytes(inst, eval_args.items[0].val, eval_args.items[1].val)) {
                return;
            }
        }

        const callee_nc: u32 = if (direct_nav) |nav|
            zcu.zest_inline_cache.getParamNoCapture(zcu.comp.io, nav)
        else
            0;
        // When a `zest_verified` function calls another non-extern Core Zest function whose
        // return type contains no pointers or slices AND none of its arguments can carry a
        // `std.zest.Scope` (which could spawn a thread capturing another pointer argument
        // past the call's return until `scope.waitAll()` / `scope.deinit()`), Core Zest's
        // 3-universe type wall and global rules prove no pointer argument can escape the call.
        // (`AliasCtx.mayCallClobber` still invalidates slots passed directly to *this* call!)
        const zest_call_all_nc: bool = blk_nc: {
            if (!self.func.zest_verified) break :blk_nc false;
            const nav = direct_nav orelse break :blk_nc false;
            const nav_obj = ip.getNav(nav);
            if (nav_obj.getExtern(ip) != null) break :blk_nc false;
            if (nav_obj.resolved) |r| {
                if (r.is_extern_decl) break :blk_nc false;
            }
            if (!zcu.fileByIndex(zcu.navFileScopeIndex(nav)).isZest()) break :blk_nc false;
            if (ZestCommon.typeCanContainPtrOrSlice(ret_ty, zcu, 0, .{
                .allow_opaque = true,
                .max_depth = 16,
                .unknown_fallback = true,
            })) break :blk_nc false;
            for (eval_args.items) |ea| {
                if (ZestCommon.typeCanContainScope(ea.ty, zcu, 0)) break :blk_nc false;
            }
            break :blk_nc true;
        };
        var ssa_nc_mask: u32 = if (ret_abi == .sret and zest_call_all_nc) 1 else 0;

        for (eval_args.items, 0..) |ea, arg_idx| {
            const is_nc = zest_call_all_nc or (arg_idx < 32 and ((callee_nc & (@as(u32, 1) << @intCast(arg_idx))) != 0));
            const arg_ty = ea.ty;
            if (ea.is_a64_darwin_vararg) {
                // Apple ARM64 varargs ABI places each variadic scalar in an 8-byte aligned 8-byte stack slot.
                if (ea.val != .scalar) return self.fail("call_a64_darwin_vararg_ty");
                stack_off = std.mem.alignForward(u64, stack_off, 8);
                max_stack_align = @max(max_stack_align, 8);
                if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                    .param_index = @intCast(stack_off),
                });
                const sty = self.mapScalarType(arg_ty) orelse return self.fail("call_a64_darwin_vararg_ty");
                if (sty.isFloat() or sty.isVector() or sty == .void or sty == .i128) return self.fail("call_a64_darwin_vararg_ty");
                // Always write the full 8-byte variadic stack slot (extending all <64-bit ints,
                // including 32-bit `i32`/`u32`/`c_int`/`c_uint` and odd-width ints, to `.i64`).
                const store_val = if (sty != .i64 and sty != .ptr) blk_ext: {
                    const canon = try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty);
                    break :blk_ext try self.func.appendInst(self.gpa, self.cur_bb, if (self.isSignedIntType(arg_ty)) .sext else .zext, .i64, .{
                        .un = .{ .a = canon },
                    });
                } else if (sty == .i64)
                    try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty)
                else
                    ea.val.scalar;
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = store_val, .off = 0, .flags = memFlagsForAlign(8, false) },
                });
                stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
                continue;
            }
            if (is_win64_call) {
                if (ea.val != .scalar) return self.fail("call_win64_val");
                if (win64_slot < 4) {
                    win64_slot += 1;
                    if (is_nc and reg_args.items.len < 32) {
                        ssa_nc_mask |= @as(u32, 1) << @intCast(reg_args.items.len);
                    }
                    try reg_args.append(self.gpa, ea.val.scalar);
                } else {
                    // Win64 stack argument in 8-byte slot at `[rsp + 32 + (slot - 4) * 8]`.
                    if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                    const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                        .param_index = @intCast(stack_off),
                    });
                    const param_align: u64 = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    try self.emitStoreVal(dst_ptr, 0, arg_ty, ea.val, memFlagsForAlign(param_align, false), false);
                    stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
                }
                continue;
            }
            if (self.isAarch64() and arg_ty.isVector(zcu)) {
                if (self.mapVectorType(arg_ty) != null and arg_ty.abiSize(zcu) == 16 and fp_left >= 1) {
                    fp_left -= 1;
                    if (ea.val != .scalar) return self.fail("call_a64_vec_val");
                    try reg_args.append(self.gpa, ea.val.scalar);
                    continue;
                }
                if (fn_info.cc == .auto and gp_left >= 1 and
                    (self.wideIntVecInfo(arg_ty) != null or self.packedIntVecInfo(arg_ty) != null))
                {
                    const gp_sty: ?ScalarType = switch (arg_ty.abiSize(zcu)) {
                        1 => .i8,
                        2 => .i16,
                        4 => .i32,
                        8 => .i64,
                        else => null,
                    };
                    if (gp_sty) |sty| {
                        gp_left -= 1;
                        const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
                        const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const raw = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                            .load = .{ .ptr = src_ptr, .off = 0, .flags = memFlagsForAlign(al, false) },
                        });
                        try reg_args.append(self.gpa, raw);
                        continue;
                    }
                }
                return self.fail("call_arg_vec");
            }
            if (arg_ty.zigTypeTag(zcu) == .float) {
                if (self.isA64F80(arg_ty)) {
                    try self.alignA64CallGpPair(&gp_left, &reg_args);
                    if (gp_left >= 2) {
                        gp_left -= 2;
                        if (ea.val != .pair128) return self.fail("call_a64_f80_val");
                        try reg_args.append(self.gpa, ea.val.pair128.lo);
                        try reg_args.append(self.gpa, ea.val.pair128.hi);
                        continue;
                    }
                } else if (self.isA64F16(arg_ty)) {
                    if (fp_left >= 1) {
                        fp_left -= 1;
                        if (ea.val != .scalar) return self.fail("call_a64_f16_val");
                        const vp = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                            .vsplat = .{ .a = ea.val.scalar, .elem = .i16 },
                        });
                        try reg_args.append(self.gpa, vp);
                        continue;
                    }
                } else if (self.isA64F128(arg_ty)) {
                    if (fp_left >= 1) {
                        fp_left -= 1;
                        if (ea.val != .pair128) return self.fail("call_a64_f128_val");
                        const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                            .vsplat = .{ .a = ea.val.pair128.lo, .elem = .i64 },
                        });
                        const vp = try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
                            .vinsert = .{ .vec = v0, .val = ea.val.pair128.hi, .elem = .i64, .lane = 1 },
                        });
                        try reg_args.append(self.gpa, vp);
                        continue;
                    }
                } else if (fp_left >= 1) {
                    fp_left -= 1;
                    if (ea.val != .scalar) return self.fail("call_fp_val");
                    // C default argument promotion: ensure any variadic `f32` is promoted to `f64`.
                    const fp_val = if (ea.is_sysv_vararg and self.func.instConst(ea.val.scalar).ty == .f32)
                        try self.func.appendInst(self.gpa, self.cur_bb, .float_cast, .f64, .{
                            .un = .{ .a = ea.val.scalar },
                        })
                    else
                        ea.val.scalar;
                    try reg_args.append(self.gpa, fp_val);
                    continue;
                }
            } else if (self.isSliceRep(arg_ty)) {
                if (gp_left >= 2) {
                    gp_left -= 2;
                    if (ea.val != .slice) return self.fail("call_slice_val");
                    if (is_nc and reg_args.items.len < 32) {
                        ssa_nc_mask |= @as(u32, 1) << @intCast(reg_args.items.len);
                    }
                    try reg_args.append(self.gpa, ea.val.slice.ptr);
                    try reg_args.append(self.gpa, ea.val.slice.len);
                    continue;
                }
                if (self.isAarch64() and gp_left == 1) {
                    // Match upstream `Select.zig:12463` (`CallAbiIterator.integers`) on `.auto` calls:
                    // `ptr` goes in `x7`, `len` goes at `[sp + alignForward(nsaa, 8)]`.
                    // Keep C / `aarch64_aapcs*` fail-closed.
                    if (fn_info.cc != .auto) return self.fail("call_a64_slice_split");
                    if (ea.val != .slice) return self.fail("call_slice_val");
                    gp_left = 0;
                    if (is_nc and reg_args.items.len < 32) {
                        ssa_nc_mask |= @as(u32, 1) << @intCast(reg_args.items.len);
                    }
                    try reg_args.append(self.gpa, ea.val.slice.ptr);
                    stack_off = std.mem.alignForward(u64, stack_off, 8);
                    max_stack_align = @max(max_stack_align, 8);
                    if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                    const len_dst = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                        .param_index = @intCast(stack_off),
                    });
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = len_dst, .val = ea.val.slice.len, .off = 0, .flags = memFlagsForAlign(8, false) },
                    });
                    stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
                    continue;
                }
            } else if (self.mapScalarType(arg_ty) != null) {
                if (gp_left >= 1) {
                    gp_left -= 1;
                    if (ea.val != .scalar) return self.fail("call_scalar_val");
                    if (is_nc and reg_args.items.len < 32) {
                        ssa_nc_mask |= @as(u32, 1) << @intCast(reg_args.items.len);
                    }
                    const passed_val = if (fn_info.cc == .aarch64_aapcs_darwin and self.isSub32IntScalar(arg_ty))
                        try self.extendDarwinSub32(ea.val.scalar, arg_ty)
                    else if (ea.is_sysv_vararg) blk_va_gp: {
                        const sty = self.mapScalarType(arg_ty) orelse return self.fail("call_cc");
                        if (sty == .i1 or sty == .i8 or sty == .i16) {
                            const canon = try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty);
                            break :blk_va_gp try self.func.appendInst(self.gpa, self.cur_bb, if (self.isSignedIntType(arg_ty)) .sext else .zext, .i32, .{
                                .un = .{ .a = canon },
                            });
                        }
                        if (sty == .i32 or sty == .i64) {
                            break :blk_va_gp try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty);
                        }
                        break :blk_va_gp ea.val.scalar;
                    } else ea.val.scalar;
                    try reg_args.append(self.gpa, passed_val);
                    continue;
                }
            } else if (self.isAarch64() and self.is128Int(arg_ty)) {
                const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                if (nat_align == 16) try self.alignA64CallGpPair(&gp_left, &reg_args);
                if (gp_left >= 2) {
                    gp_left -= 2;
                    if (ea.val != .pair128) return self.fail("call_a64_i128_val");
                    try reg_args.append(self.gpa, ea.val.pair128.lo);
                    try reg_args.append(self.gpa, ea.val.pair128.hi);
                    continue;
                }
                if (gp_left == 1) return self.fail("call_a64_i128_split");
            } else if (self.isAarch64() and self.isAarch64F128PairHfa(arg_ty)) {
                if (fp_left < 2) return self.fail("call_a64_hfa");
                fp_left -= 2;
                const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
                const flags = memFlagsForAlign(16, false);
                const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
                    .load = .{ .ptr = src_ptr, .off = 0, .flags = flags },
                });
                const v1 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
                    .load = .{ .ptr = src_ptr, .off = 16, .flags = flags },
                });
                try reg_args.append(self.gpa, v0);
                try reg_args.append(self.gpa, v1);
                continue;
            } else if (self.isAarch64() and fn_info.cc == .auto and self.isSupportedMemType(arg_ty) and self.isAarch64Hfa(arg_ty, is_aapcs64_call) and self.a64AutoHfa(arg_ty) != null) {
                const hfa = self.a64AutoHfa(arg_ty).?;
                if (fp_left < hfa.count) return self.fail("call_a64_hfa");
                if (ea.val != .mem) return self.fail("call_a64_hfa");
                fp_left -= hfa.count;
                const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
                const flags = memFlagsForAlign(@min(arg_ty.abiAlignment(zcu).toByteUnits() orelse 1, hfa.elem_bytes), false);
                for (0..hfa.count) |i| {
                    const off: i32 = @intCast(i * hfa.elem_bytes);
                    const v: InstId = switch (hfa.base) {
                        .half => blk_h: {
                            const bits = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                                .load = .{ .ptr = src_ptr, .off = off, .flags = flags },
                            });
                            break :blk_h try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                                .vsplat = .{ .a = bits, .elem = .i16 },
                            });
                        },
                        .single => try self.func.appendInst(self.gpa, self.cur_bb, .load, .f32, .{
                            .load = .{ .ptr = src_ptr, .off = off, .flags = flags },
                        }),
                        .double, .vector64 => try self.func.appendInst(self.gpa, self.cur_bb, .load, .f64, .{
                            .load = .{ .ptr = src_ptr, .off = off, .flags = flags },
                        }),
                        .quad, .vector128 => try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
                            .load = .{ .ptr = src_ptr, .off = off, .flags = flags },
                        }),
                    };
                    try reg_args.append(self.gpa, v);
                }
                continue;
            } else if (self.isAarch64() and self.isSupportedMemType(arg_ty) and arg_ty.abiSize(zcu) > self.target.ptrBytes() * 2) {
                // `CallAbiIterator.indirect`: copy >16B non-HFA aggregate into a temp slot and pass its pointer.
                const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
                const tmp_ptr = try self.allocSlotForType(arg_ty);
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const flags = memFlagsForAlign(al, false);
                try self.emitCopyBytes(tmp_ptr, src_ptr, arg_ty.abiSize(zcu), flags, flags);
                if (gp_left >= 1) {
                    gp_left -= 1;
                    try reg_args.append(self.gpa, tmp_ptr);
                    continue;
                }
                // No GP regs left: store the pointer into the next 8-byte stack argument slot.
                stack_off = std.mem.alignForward(u64, stack_off, 8);
                max_stack_align = @max(max_stack_align, 8);
                if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                    .param_index = @intCast(stack_off),
                });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = tmp_ptr, .off = 0, .flags = memFlagsForAlign(8, false) },
                });
                stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
                continue;
            } else if (self.isAarch64() and self.isSupportedMemType(arg_ty) and arg_ty.abiSize(zcu) > self.target.ptrBytes()) {
                const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                if (nat_align == 16) try self.alignA64CallGpPair(&gp_left, &reg_args);
                if (gp_left >= 2) {
                    gp_left -= 2;
                    if (ea.val != .mem) return self.fail("call_a64_pair_val");
                    const pair = try self.packMemToGpPair(ea.val.mem.ptr, arg_ty);
                    try reg_args.append(self.gpa, pair.lo);
                    try reg_args.append(self.gpa, pair.hi);
                    continue;
                }
                if (gp_left == 1) {
                    // Match upstream `Select.zig:12463` (`CallAbiIterator.integers`) on `.auto` calls:
                    // part 0 (8B) goes in `x7`, part 1 (`hi_size = abi_size - 8`) goes at
                    // `[sp + alignForward(nsaa, 8)]`, advancing `nsaa` by `hi_size`.
                    // Keep C / `aarch64_aapcs*` fail-closed.
                    if (fn_info.cc != .auto) return self.fail("call_a64_pair_split");
                    if (ea.val != .mem) return self.fail("call_a64_pair_val");
                    gp_left = 0;
                    const src_ptr = ea.val.mem.ptr;
                    const src_flags = memFlagsForAlign(nat_align, false);
                    const lo = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                        .load = .{ .ptr = src_ptr, .off = 0, .flags = src_flags },
                    });
                    try reg_args.append(self.gpa, lo);
                    const hi_size = arg_ty.abiSize(zcu) - 8;
                    stack_off = std.mem.alignForward(u64, stack_off, 8);
                    max_stack_align = @max(max_stack_align, 8);
                    if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                    const hi_dst = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                        .param_index = @intCast(stack_off),
                    });
                    const hi_src = try self.emitPtrAddConst(src_ptr, 8);
                    try self.emitCopyBytes(hi_dst, hi_src, hi_size, memFlagsForAlign(8, false), subFlags(src_flags, 8));
                    stack_off = std.math.add(u64, stack_off, hi_size) catch return self.fail("call_stack_end_ovf");
                    continue;
                }
            } else if (is_sysv_call and self.classifySysVIntAgg(arg_ty, .arg) != null) {
                const sysv_cls = self.classifySysVIntAgg(arg_ty, .arg).?;
                const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
                const src_al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const param_align: u64 = @max(@as(u64, 8), src_al);
                if (!std.math.isPowerOfTwo(param_align) or param_align > 64) return self.fail("call_stack_align");
                switch (sysv_cls) {
                    .one_gp => {
                        if (gp_left >= 1) {
                            gp_left -= 1;
                            const packed_reg = try self.packMemToGpReg(src_ptr, arg_ty);
                            try reg_args.append(self.gpa, packed_reg);
                            continue;
                        }
                        stack_off = std.mem.alignForward(u64, stack_off, param_align);
                        max_stack_align = @max(max_stack_align, param_align);
                        if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                        const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                            .param_index = @intCast(stack_off),
                        });
                        try self.emitCopyBytes(dst_ptr, src_ptr, arg_ty.abiSize(zcu), memFlagsForAlign(param_align, false), memFlagsForAlign(src_al, false));
                        stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
                        continue;
                    },
                    .two_gp => {
                        // AMD64 SysV ABI §3.2.3: a 2-eightbyte INTEGER aggregate passes in 2 GP
                        // regs ONLY when `gp_left >= 2`. If `gp_left < 2` (including `gp_left == 1`),
                        // the whole aggregate goes onto the stack in 16 bytes (aligned to `max(8, abiAlignment)`)
                        // and `gp_left` is NOT decremented so a subsequent 1-reg arg still gets `%r9`.
                        if (gp_left >= 2) {
                            gp_left -= 2;
                            const pair = try self.packMemToGpPair(src_ptr, arg_ty);
                            try reg_args.append(self.gpa, pair.lo);
                            try reg_args.append(self.gpa, pair.hi);
                            continue;
                        }
                        stack_off = std.mem.alignForward(u64, stack_off, param_align);
                        max_stack_align = @max(max_stack_align, param_align);
                        if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                        const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                            .param_index = @intCast(stack_off),
                        });
                        try self.emitCopyBytes(dst_ptr, src_ptr, arg_ty.abiSize(zcu), memFlagsForAlign(param_align, false), memFlagsForAlign(src_al, false));
                        stack_off = std.math.add(u64, stack_off, 16) catch return self.fail("call_stack_end_ovf");
                        continue;
                    },
                }
            } else if (self.isSupportedMemType(arg_ty) and arg_ty.abiSize(zcu) <= self.target.ptrBytes()) {
                if (gp_left >= 1) {
                    gp_left -= 1;
                    if (ea.val != .mem) return self.fail("call_gp_agg_val");
                    const packed_reg = try self.packMemToGpReg(ea.val.mem.ptr, arg_ty);
                    try reg_args.append(self.gpa, packed_reg);
                    continue;
                }
            }

            if (is_sysv_call) {
                // System V AMD64 ABI places every register-overflow scalar argument (GP or SSE,
                // fixed or variadic) in an 8-byte aligned 8-byte stack slot at `[rsp + stack_off]`.
                if (ea.val != .scalar) return self.fail("call_cc");
                const sty = self.mapScalarType(arg_ty) orelse return self.fail("call_cc");
                if (sty.isVector() or sty == .void or sty == .i128) return self.fail("call_cc");
                stack_off = std.mem.alignForward(u64, stack_off, 8);
                max_stack_align = @max(max_stack_align, 8);
                if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                    .param_index = @intCast(stack_off),
                });
                const store_val: InstId = if (sty == .f32)
                    if (ea.is_sysv_vararg)
                        try self.func.appendInst(self.gpa, self.cur_bb, .float_cast, .f64, .{ .un = .{ .a = ea.val.scalar } })
                    else
                        ea.val.scalar
                else if (sty == .f64 or sty == .ptr)
                    ea.val.scalar
                else if (sty == .i64)
                    try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty)
                else blk_ext: {
                    const canon = try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty);
                    break :blk_ext try self.func.appendInst(self.gpa, self.cur_bb, if (self.isSignedIntType(arg_ty)) .sext else .zext, .i64, .{
                        .un = .{ .a = canon },
                    });
                };
                const store_align: u64 = if (self.func.instConst(store_val).ty == .f32) 4 else 8;
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = store_val, .off = 0, .flags = memFlagsForAlign(store_align, false) },
                });
                stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
                continue;
            }
            if (fn_info.cc == .aarch64_aapcs_darwin and arg_ty.abiSize(zcu) < 8) return self.fail("call_a64_darwin_stack");
            // Stack-passed argument (large aggregate, u128, or reg overflow)!
            const natural_align: u64 = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const param_align: u64 = if (self.isAarch64()) @max(natural_align, 8) else natural_align;
            if (param_align == 0 or param_align > 64 or !std.math.isPowerOfTwo(param_align)) {
                return self.fail("call_stack_align");
            }
            stack_off = std.mem.alignForward(u64, stack_off, param_align);
            max_stack_align = @max(max_stack_align, param_align);
            if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
            const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                .param_index = @intCast(stack_off),
            });
            try self.emitStoreVal(dst_ptr, 0, arg_ty, ea.val, memFlagsForAlign(param_align, false), false);
            stack_off = std.math.add(u64, stack_off, arg_ty.abiSize(zcu)) catch return self.fail("call_stack_end_ovf");
        }

        if (stack_off > 0) {
            if (stack_off > 65536) return self.fail("call_stack_huge");
            self.func.call_stack_bytes = @max(self.func.call_stack_bytes, @as(u32, @intCast(stack_off)));
            self.func.call_stack_align = @max(self.func.call_stack_align, @as(u16, @intCast(max_stack_align)));
        }

        const call_ret_sty: ScalarType = switch (ret_abi) {
            .none => .void,
            .scalar => if (self.isA64F16(ret_ty) or self.isA64F128(ret_ty))
                .v128
            else if (is_darwin_sub32_ret)
                .i32
            else
                self.mapScalarType(ret_ty) orelse return self.fail("call_ret_scalar"),
            .slice => .ptr,
            .gp_agg => intTyForBytes(ret_ty.abiSize(zcu)) orelse return self.fail("call_ret_gp_agg"),
            .gp_pair => .i64,
            .fp_single => (self.a64HfaRetInfo(ret_ty, is_aapcs64_call) orelse return self.fail("call_ret_fp_single")).sty,
            .fp_pair => (self.a64HfaRetInfo(ret_ty, is_aapcs64_call) orelse return self.fail("call_ret_fp_pair")).sty,
            .sret => if (is_a64_sret_call) .void else .ptr,
        };

        const cc_u8: u8 = @intCast(@backingInt(fn_info.cc));
        // Under x86_64 SysV varargs ABI, `%al` carries the exact count (`0..8`) of SSE
        // register arguments passed in `xmm0..xmm7` (never counting stack-spilled floats).
        const sysv_varargs_fp_count: ir.SysVVarArgsFpCount = if (is_sysv_varargs)
            ir.SysVVarArgsFpCount.fromCount(@intCast(8 - fp_left))
        else
            .none;
        const call_id = if (direct_nav) |nav| blk: {
            const cid = try self.func.addCall(self.gpa, self.cur_bb, call_ret_sty, .nav, @backingInt(nav), cc_u8, reg_args.items);
            self.func.instPtr(cid).data.call.nocapture_mask = ssa_nc_mask;
            self.func.instPtr(cid).data.call.flags = .{
                .is_std_eql_bytes = is_std_eql_bytes,
                .is_a64_sret = is_a64_sret_call,
            };
            self.func.instPtr(cid).data.call.sysv_varargs_fp_count = sysv_varargs_fp_count;
            break :blk cid;
        } else blk: {
            const range = try self.func.addInstList(self.gpa, reg_args.items);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .call_indirect, call_ret_sty, .{
                .call = .{
                    .sym_kind = .nav,
                    .sym_id = 0,
                    .args = range,
                    .cc = cc_u8,
                    .flags = .{ .is_a64_sret = is_a64_sret_call },
                    .sysv_varargs_fp_count = sysv_varargs_fp_count,
                },
            });
        };

        const bi = @backingInt(inst);
        switch (ret_abi) {
            .none => self.vals[bi] = .void,
            .scalar => if (self.isA64F16(ret_ty)) {
                const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                    .vextract = .{ .a = call_id, .elem = .i16, .lane = 0 },
                });
                self.vals[bi] = .{ .scalar = h0 };
            } else if (self.isA64F128(ret_ty)) {
                const lo = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
                    .vextract = .{ .a = call_id, .elem = .i64, .lane = 0 },
                });
                const hi = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
                    .vextract = .{ .a = call_id, .elem = .i64, .lane = 1 },
                });
                self.vals[bi] = .{ .pair128 = .{ .lo = lo, .hi = hi } };
            } else if (is_darwin_sub32_ret) {
                const nat_sty = self.mapScalarType(ret_ty) orelse return self.fail("call_ret_scalar");
                const v = if (nat_sty != .i32)
                    try self.func.appendInst(self.gpa, self.cur_bb, .trunc, nat_sty, .{ .un = .{ .a = call_id } })
                else
                    call_id;
                self.vals[bi] = .{ .scalar = try self.canonOddIfNeeded(v, ret_ty, nat_sty) };
            } else {
                self.vals[bi] = .{ .scalar = call_id };
            },
            .slice => {
                const len_id = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, self.ptrIntTy(), .{
                    .un = .{ .a = call_id },
                });
                self.vals[bi] = .{ .slice = .{ .ptr = call_id, .len = len_id } };
            },
            .gp_agg => {
                self.vals[bi] = try self.unpackGpRegToMem(call_id, ret_ty);
            },
            .gp_pair => {
                const hi_id = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                    .un = .{ .a = call_id },
                });
                if (self.is128Int(ret_ty) or self.isA64F80(ret_ty)) {
                    const hi = if (self.pairIntBits(ret_ty)) |pbits|
                        try self.canonPairHi(hi_id, pbits, self.isSignedIntType(ret_ty))
                    else
                        hi_id;
                    self.vals[bi] = .{ .pair128 = .{ .lo = call_id, .hi = hi } };
                } else {
                    self.vals[bi] = try self.unpackGpPairToMem(call_id, hi_id, ret_ty);
                }
            },
            .fp_single => {
                const hs = self.a64HfaRetInfo(ret_ty, is_aapcs64_call) orelse return self.fail("call_ret_fp_single");
                const slot = try self.allocSlotForType(ret_ty);
                const flags = memFlagsForAlign(@min(ret_ty.abiAlignment(zcu).toByteUnits() orelse 1, @as(u64, @intCast(hs.elem_bytes))), false);
                if (hs.elem_bytes == 2) {
                    const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                        .vextract = .{ .a = call_id, .elem = .i16, .lane = 0 },
                    });
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot, .val = h0, .off = 0, .flags = flags },
                    });
                } else {
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot, .val = call_id, .off = 0, .flags = flags },
                    });
                }
                self.vals[bi] = .{ .mem = .{ .ptr = slot, .ty = ret_ty } };
            },
            .fp_pair => {
                const hp = self.a64HfaRetInfo(ret_ty, is_aapcs64_call) orelse return self.fail("call_ret_fp_pair");
                const v1_id = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, hp.sty, .{
                    .un = .{ .a = call_id },
                });
                const slot = try self.allocSlotForType(ret_ty);
                const flags = memFlagsForAlign(@min(ret_ty.abiAlignment(zcu).toByteUnits() orelse 1, @as(u64, @intCast(hp.elem_bytes))), false);
                if (hp.elem_bytes == 2) {
                    const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                        .vextract = .{ .a = call_id, .elem = .i16, .lane = 0 },
                    });
                    const h1 = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                        .vextract = .{ .a = v1_id, .elem = .i16, .lane = 0 },
                    });
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot, .val = h0, .off = 0, .flags = flags },
                    });
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot, .val = h1, .off = 2, .flags = flags },
                    });
                } else {
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot, .val = call_id, .off = 0, .flags = flags },
                    });
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot, .val = v1_id, .off = hp.elem_bytes, .flags = flags },
                    });
                }
                self.vals[bi] = .{ .mem = .{ .ptr = slot, .ty = ret_ty } };
            },
            .sret => {
                if (self.is128Int(ret_ty)) {
                    self.vals[bi] = try self.emitLoadVal(sret_slot_ptr, 0, ret_ty, memFlagsForAlign(16, false));
                } else {
                    self.vals[bi] = .{ .mem = .{ .ptr = sret_slot_ptr, .ty = ret_ty } };
                }
            },
        }

        if (ret_ty.isNoReturn(zcu)) {
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .unreach, .void, .{ .none = {} });
            self.terminated = true;
        }
    }
};

pub fn lowerAirToSsa(
    gpa: Allocator,
    pt: Zcu.PerThread,
    func_index: InternPool.Index,
    air: *const Air,
    target: TargetConfig,
    opts: LowerOptions,
) LowerError!Func {
    const zcu = pt.zcu;
    const ip = &zcu.intern_pool;
    const func_info = zcu.funcInfo(func_index);
    const fn_ty: Type = .fromInterned(func_info.ty);
    const fn_info = zcu.typeToFunc(fn_ty) orelse return error.Unsupported;
    const is_spirv_kernel = opts.is_spirv_kernel;
    const is_aarch64 = zcu.getTarget().cpu.arch == .aarch64;
    if (is_spirv_kernel) {
        const tgt = zcu.getTarget();
        if (opts.any_error_tracing or
            fn_info.is_var_args or
            fn_info.cc != .spirv_kernel or
            tgt.cpu.arch != .spirv64 or
            tgt.os.tag != .vulkan)
        {
            if (opts.why_out) |w| w.* = "spirv_kernel_cfg";
            return error.Unsupported;
        }
    }
    if (is_aarch64 and opts.any_error_tracing) {
        if (opts.why_out) |w| w.* = "a64_err_trace";
        return error.Unsupported;
    }
    const is_sysv_cc = fn_info.cc == .x86_64_sysv and !opts.any_error_tracing and !is_aarch64 and !is_spirv_kernel;
    const is_win64_cc = fn_info.cc == .x86_64_win and !opts.any_error_tracing and !is_aarch64 and !is_spirv_kernel;
    const is_aapcs64_cc = (fn_info.cc == .aarch64_aapcs or fn_info.cc == .aarch64_aapcs_darwin) and !opts.any_error_tracing and is_aarch64 and !is_spirv_kernel;
    if (fn_info.is_var_args or (!is_spirv_kernel and fn_info.cc != .auto and !is_sysv_cc and !is_win64_cc and !is_aapcs64_cc)) {
        if (opts.why_out) |w| w.* = "fn_cc";
        return error.Unsupported;
    }

    const owner_nav = func_info.owner_nav;
    const owner_nav_obj = ip.getNav(owner_nav);
    const fqn = owner_nav_obj.fqn.toSlice(ip);
    var out = Func.init(fqn, target);
    errdefer out.deinit(gpa);
    out.abi_cc = if (is_sysv_cc) .sysv else if (is_win64_cc) .win64 else if (is_aapcs64_cc) .aapcs64 else .auto;

    const is_extern = (owner_nav_obj.getExtern(ip) != null) or
        (if (owner_nav_obj.resolved) |r| r.is_extern_decl else false);
    const owner_file = zcu.fileByIndex(zcu.navFileScopeIndex(owner_nav));
    out.zest_verified = owner_file.isZest() and
        !is_extern and
        !zcu.failed_analysis.contains(.wrap(.{ .func = func_index }));

    const entry_bb = try out.addBlock(gpa);
    const vals = try gpa.alloc(LoweredVal, air.instructions.len);
    @memset(vals, .none);

    const ret_ty: Type = .fromInterned(fn_info.return_type);
    var ctx: LowerCtx = .{
        .gpa = gpa,
        .pt = pt,
        .zcu = zcu,
        .ip = ip,
        .air = air,
        .func = &out,
        .target = target,
        .any_error_tracing = opts.any_error_tracing,
        .has_avx2 = opts.has_avx2,
        .is_spirv_kernel = is_spirv_kernel,
        .is_darwin_aapcs64 = fn_info.cc == .aarch64_aapcs_darwin,
        .is_safe_mode = if (owner_file.mod) |m| (m.optimize_mode == .debug or m.optimize_mode == .safe) else true,
        .why_out = opts.why_out,
        .vals = vals,
        .fn_ret_ty = ret_ty,
        .fn_ret_abi = .none,
        .arg_gp_left = if (is_sysv_cc) 6 else if (is_win64_cc) 4 else if (opts.any_error_tracing) 7 else 8,
        .arg_fp_left = if (is_win64_cc) 4 else 8,
        // Win64 incoming stack args start above the caller's 32-byte home/shadow space (`[rbp + 48]`).
        .arg_stack_off = if (is_win64_cc) 32 else 0,
        .cur_bb = entry_bb,
    };
    defer ctx.deinit();

    const ret_abi = ctx.classifyRetAbi(ret_ty, is_aapcs64_cc, is_sysv_cc) orelse return ctx.fail("fn_ret_abi");
    if (is_spirv_kernel and ret_abi != .none) return ctx.fail("spirv_kernel_ret");
    // On AAPCS64 (Linux and Darwin), `.gp_agg` (x0), `.gp_pair` (x0:x1 for i128/non-HFA 9..16B),
    // and `.sret` (x8 for >16B non-HFA) match Zig `.auto` verbatim.
    // On x86_64 SysV C ABI, pure-INTEGER <=16B aggregates return in `%rax` (`.gp_agg`) or
    // `%rax:%rdx` (`.gp_pair`).
    const sysv_ret_agg_ok = is_sysv_cc and (ret_abi == .gp_agg or ret_abi == .gp_pair) and ctx.classifySysVIntAgg(ret_ty, .ret) != null;
    if ((is_sysv_cc or is_win64_cc) and ret_abi != .none and ret_abi != .scalar and !sysv_ret_agg_ok) return ctx.fail("c_ret_abi");
    ctx.fn_ret_abi = ret_abi;

    switch (ret_abi) {
        .none => {},
        .scalar => {
            const ret_sty: ScalarType = if (ctx.isA64F16(ret_ty) or ctx.isA64F128(ret_ty))
                .v128
            else if (ctx.is_darwin_aapcs64 and ctx.isSub32IntScalar(ret_ty))
                .i32
            else
                ctx.mapScalarType(ret_ty) orelse return ctx.fail("fn_ret_scalar");
            if (ret_sty != .void) try out.addRetType(gpa, ret_sty);
        },
        .slice => {
            try out.addRetType(gpa, .ptr);
            try out.addRetType(gpa, target.ptrIntType());
        },
        .gp_agg => {
            const reg_sty = LowerCtx.intTyForBytes(ret_ty.abiSize(zcu)) orelse return ctx.fail("fn_ret_gp_agg");
            try out.addRetType(gpa, reg_sty);
        },
        .gp_pair => {
            try out.addRetType(gpa, .i64);
            try out.addRetType(gpa, .i64);
        },
        .fp_single => {
            const hs = ctx.a64HfaRetInfo(ret_ty, is_aapcs64_cc) orelse return ctx.fail("fn_ret_fp_single");
            try out.addRetType(gpa, hs.sty);
        },
        .fp_pair => {
            const hp = ctx.a64HfaRetInfo(ret_ty, is_aapcs64_cc) orelse return ctx.fail("fn_ret_fp_pair");
            try out.addRetType(gpa, hp.sty);
            try out.addRetType(gpa, hp.sty);
        },
        .sret => {
            // Hidden sret pointer is passed in:
            // - x86_64: `param_gpr[0]` (`rax`/`rdi`) and returned in `rax`.
            // - AArch64: `x8` (does NOT consume `x0..x7`, returns void).
            ctx.sret_ptr = try out.addBlockParam(gpa, entry_bb, .ptr);
            if (is_aarch64) {
                out.a64_sret = true;
            } else {
                ctx.arg_gp_left -= 1;
                try out.addRetType(gpa, .ptr);
            }
            if (out.zest_verified) {
                const pidx = out.instConst(ctx.sret_ptr).data.param_index;
                if (pidx < 64) {
                    out.param_mut_noalias_mask |= @as(u64, 1) << @intCast(pidx);
                }
                if (pidx < out.param_deref.len) {
                    const abi_sz = ret_ty.abiSize(zcu);
                    const align_bytes = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    if (abi_sz > 0 and align_bytes > 0 and std.math.isPowerOfTwo(align_bytes)) {
                        const shift: u5 = @intCast(@min(@ctz(align_bytes), 15));
                        out.param_deref[pidx] = .{
                            .bytes = @intCast(@min(abi_sz, std.math.maxInt(u28))),
                            .align_log2 = @intCast(shift),
                        };
                    }
                }
            }
        },
    }

    try ctx.lowerBody(air.getMainBody());
    if (!ctx.terminated) return ctx.fail("fn_unterm");

    return out;
}
