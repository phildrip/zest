//! Safe Core Zest (`.zest` / `-fzest`) GPU kernel substrate wrappers.
//!
//! Why: `.zest` / `-fzest` forbids raw `@ptrFromInt`, unbounded many-item pointers
//! (`[*]T`), `@extern`, and direct `addrspace(...)` manipulation in user code.
//! Just like `std.zest.Uring` and `std.zest.OwnedSlice`, this `.zig` stdlib module
//! sits at the trusted substrate boundary so user `.zest` compute kernels compile
//! zero-LLVM through `-fzest -> AIR -> ZestSSA -> gpu_uniformity -> SPIR-V 1.6`
//! in every optimization mode (`ReleaseFast`, `ReleaseSafe`, `Debug`).
//!
//! How:
//! - Every wrapper method is `inline` and lowers directly to ZestSSA GPU ops
//!   (`gpu_push_const`, `gpu_shared_ptr`, `int_to_ptr` in `physical_storage_buffer`,
//!   `gpu_barrier`, `gpu_subgroup`, and `gpu_builtin`).
//! - `GlobalSlice` and `ConstGlobalSlice` carry an explicit `_pad: u32 = 0` so host
//!   push-constant root structs satisfy `std.zest.pod.isPod` with zero implicit padding.
//!   Inside `.zest` / `-fzest`, Core Zest (`zest_core.zig` / `zest_check.zig`) treats
//!   them as opaque capabilities: `.init`, struct-literal construction, direct field
//!   access/mutation (`.addr`/`.elem_count`/`._pad`), `@bitCast`, and `std.mem.bytesToValue`
//!   are all rejected so user code can only obtain slices from `PushRoot.field` and
//!   read their length via `.len()`.
//! - Checked builds (`Debug` / `ReleaseSafe`) use predicated, overflow-free structured
//!   bounds/null/alignment guards instead of `@trap()` (`OpUnreachable` UB). Invalid loads
//!   deterministically yield zero and invalid stores are dropped, keeping control flow
//!   diamond-structured so `gpu_uniformity` and ZestSSA SPIR-V emission succeed without
//!   fallback. `-OReleaseFast` compiles away the guards completely (zero overhead).

const std = @import("../../std.zig");
const builtin = @import("builtin");
const pod = @import("../../zest.zig").pod;
const intrinsics = @import("intrinsics.zig");

const assert = std.debug.assert;
const runtime_safety = std.debug.runtime_safety;

/// Returns `true` when `T` is a scalar element type supported by ZestSSA SPIR-V
/// `PhysicalStorageBuffer64` loads/stores (8/16/32/64-bit ints, `f32`, or `f64`).
fn isValidGlobalElem(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .int => |info| info.bits == 8 or info.bits == 16 or info.bits == 32 or info.bits == 64,
        .float => |info| info.bits == 32 or info.bits == 64,
        else => false,
    };
}

/// Validates `T` is unsigned `u32` or `u64` for safe global atomic RMW operations.
fn assertUnsignedAtomicElem(comptime T: type) void {
    comptime {
        const ok = switch (@typeInfo(T)) {
            .int => |info| info.signedness == .unsigned and (info.bits == 32 or info.bits == 64),
            else => false,
        };
        if (!ok) @compileError("GlobalSlice atomic ops require unsigned u32 or u64 elements");
    }
}

/// Validates `isValidGlobalElem(T)` at comptime with a clear diagnostic.
fn assertValidGlobalElem(comptime T: type) void {
    comptime {
        if (!isValidGlobalElem(T)) {
            @compileError("GlobalSlice element type must be an 8/16/32/64-bit int or f32/f64");
        }
    }
}

/// Returns typed zero for a validated GPU scalar without calling non-inline `std.mem.zeroes`,
/// which would emit an extra helper definition rejected by standalone `ZEST_SSA_SPIRV=1`.
inline fn zeroScalar(comptime T: type) T {
    return switch (@typeInfo(T)) {
        .int => 0,
        .float => 0.0,
        else => comptime unreachable,
    };
}

/// Returns `true` iff `T` is an exact `GlobalSlice(E)` or `ConstGlobalSlice(E)` type
/// created by this module, preventing user structs from spoofing split push-constant loads.
fn isGlobalSliceType(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct") return false;
    if (!@hasDecl(T, "_zest_gpu_global_slice") or !@hasDecl(T, "Element")) return false;
    const Elem = T.Element;
    if (@TypeOf(Elem) != type or !isValidGlobalElem(Elem)) return false;
    return T == GlobalSlice(Elem) or T == ConstGlobalSlice(Elem);
}

/// Overflow-free checked-mode validator for `PhysicalStorageBuffer64` element accesses.
///
/// Verifies `addr != 0`, natural alignment for `T`, `idx < len`, and that the full byte
/// range `[addr + idx * @sizeOf(T), addr + (idx + 1) * @sizeOf(T) - 1]` fits within `u64`
/// without wraparound or arithmetic overflow panics in `Debug`/`ReleaseSafe`.
inline fn isValidGlobalAccess(comptime T: type, addr: u64, len: u32, idx: u32) bool {
    const elem_bytes: u64 = @sizeOf(T);
    const max_addr: u64 = std.math.maxInt(u64);
    const avail: u64 = max_addr - addr;
    const min_span: u64 = elem_bytes - 1;
    const room_ok: bool = avail >= min_span;
    const rem: u64 = if (room_ok) avail - min_span else 0;
    const range_ok: bool = @as(u64, idx) <= rem / elem_bytes;
    return (@intFromBool(addr != 0) &
        @intFromBool((addr & (@alignOf(T) - 1)) == 0) &
        @intFromBool(idx < len) &
        @intFromBool(room_ok) &
        @intFromBool(range_ok)) != 0;
}

/// Mutable, length-tagged 64-bit `PhysicalStorageBuffer64` slice safe for Core `.zest` kernels.
///
/// Layout is `extern struct { addr: u64, elem_count: u32, _pad: u32 = 0 }` (16 bytes, 8-byte aligned):
/// explicit `_pad` removes 4 bytes of implicit trailing padding so host structs containing
/// `GlobalSlice(T)` satisfy `std.zest.pod.isPod` for `CmdBuf.dispatch`.
///
/// In `.zest` / `-fzest`, Core Zest blocks `.init`, literal construction, field access/mutation,
/// `@bitCast`, and `std.mem.bytesToValue` so slices are unforgeable views from `PushRoot.field`.
pub fn GlobalSlice(comptime T: type) type {
    assertValidGlobalElem(T);
    return extern struct {
        const Self = @This();

        /// Internal marker read by `PushRoot.field` for split scalar push-constant loading.
        pub const _zest_gpu_global_slice = true;
        /// Element type addressed by this slice.
        pub const Element = T;
        /// Mutable slices permit both `load` and `store`.
        pub const is_const: bool = false;

        /// 64-bit GPU virtual address (`PhysicalStorageBuffer64`) of element `0`.
        addr: u64,
        /// Number of accessible elements of type `T` starting at `addr`.
        elem_count: u32,
        /// Explicit zero padding keeping `@sizeOf == 16` free of implicit padding bytes.
        _pad: u32 = 0,

        comptime {
            assert(@sizeOf(Self) == 16);
            assert(@alignOf(Self) == 8);
            assert(@offsetOf(Self, "addr") == 0);
            assert(@offsetOf(Self, "elem_count") == 8);
            assert(@offsetOf(Self, "_pad") == 12);
        }

        /// Constructs a mutable global slice for host-side push-constant initialization.
        /// Forbidden in `.zest` / `-fzest` code by Core Zest (`zest.core.untrusted_call`).
        pub inline fn init(addr: u64, count: u32) Self {
            return .{ .addr = addr, .elem_count = count, ._pad = 0 };
        }

        /// Returns the number of elements covered by this slice.
        pub inline fn len(self: Self) u32 {
            return self.elem_count;
        }

        /// Compatibility alias for `len()`; preserved for existing kernels.
        pub inline fn length(self: Self) u32 {
            return self.len();
        }

        /// Returns `true` iff this slice's device base address is aligned to `alignment` bytes
        /// (compile-time power of two), without exposing raw 64-bit GPU address bits to Core `.zest`.
        pub inline fn isAligned(self: Self, comptime alignment: u32) bool {
            comptime {
                if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) {
                    @compileError("GlobalSlice.isAligned requires a non-zero power-of-two alignment");
                }
            }
            return (self.addr & (@as(u64, alignment) - 1)) == 0;
        }

        /// Returns a read-only view over the same GPU address and element count.
        pub inline fn asConst(self: Self) ConstGlobalSlice(T) {
            return ConstGlobalSlice(T).init(self.addr, self.elem_count);
        }

        /// Loads element `idx` from global device memory (`PhysicalStorageBuffer64`).
        ///
        /// In `Debug`/`ReleaseSafe`, returns `0` without touching memory when `addr` is null,
        /// misaligned for `T`, `idx >= elem_count`, or byte offset calculation would overflow `u64`.
        /// In `ReleaseFast`, compiles directly to an unguarded device load.
        pub inline fn load(self: Self, idx: u32) T {
            if (runtime_safety) {
                if (isValidGlobalAccess(T, self.addr, self.elem_count, idx)) {
                    // Explicit predicated guard above already proved non-null, aligned,
                    // in-bounds, and overflow-free; disable Zig's implicit `@ptrFromInt`
                    // `@trap()` (`OpUnreachable`) so checked GPU builds stay structured
                    // and uniform on ZestSSA -> SPIR-V 1.6.
                    @setRuntimeSafety(false);
                    const base: [*]addrspace(.physical_storage_buffer) const T = @ptrFromInt(self.addr);
                    return base[idx];
                }
                return zeroScalar(T);
            }
            const base: [*]addrspace(.physical_storage_buffer) const T = @ptrFromInt(self.addr);
            return base[idx];
        }

        /// Stores `val` into element `idx` of global device memory (`PhysicalStorageBuffer64`).
        ///
        /// In `Debug`/`ReleaseSafe`, drops the write when `addr` is null, misaligned for `T`,
        /// `idx >= elem_count`, or byte offset calculation would overflow `u64`.
        /// In `ReleaseFast`, compiles directly to an unguarded device store.
        pub inline fn store(self: Self, idx: u32, val: T) void {
            if (runtime_safety) {
                if (isValidGlobalAccess(T, self.addr, self.elem_count, idx)) {
                    @setRuntimeSafety(false);
                    const base: [*]addrspace(.physical_storage_buffer) T = @ptrFromInt(self.addr);
                    base[idx] = val;
                }
                return;
            }
            const base: [*]addrspace(.physical_storage_buffer) T = @ptrFromInt(self.addr);
            base[idx] = val;
        }

        /// Atomically computes `slot += val` on global memory and returns the previous value.
        /// Restricted to unsigned `u32`/`u64` matching ZestSSA `.gpu_atomic` semantics.
        pub inline fn atomicAdd(self: Self, idx: u32, val: T) T {
            comptime assertUnsignedAtomicElem(T);
            if (runtime_safety) {
                if (isValidGlobalAccess(T, self.addr, self.elem_count, idx)) {
                    @setRuntimeSafety(false);
                    const base: [*]addrspace(.physical_storage_buffer) T = @ptrFromInt(self.addr);
                    return @atomicRmw(T, &base[idx], .Add, val, .monotonic);
                }
                return 0;
            }
            const base: [*]addrspace(.physical_storage_buffer) T = @ptrFromInt(self.addr);
            return @atomicRmw(T, &base[idx], .Add, val, .monotonic);
        }

        /// Workgroup-uniform global `u32` atomic add: thread 0 claims from global memory and
        /// broadcasts the previous value to every thread in the workgroup (returning a
        /// `.group_uniform` value safe to guard persistent-workgroup loops and barriers).
        pub inline fn workgroupAtomicAdd(self: Self, idx: u32, val: u32) u32 {
            comptime {
                if (T != u32) @compileError("workgroupAtomicAdd requires GlobalSlice(u32)");
            }
            if (comptime builtin.cpu.arch == .spirv64) {
                if (runtime_safety) {
                    if (isValidGlobalAccess(T, self.addr, self.elem_count, idx)) {
                        @setRuntimeSafety(false);
                        const base: [*]addrspace(.physical_storage_buffer) u32 = @ptrFromInt(self.addr);
                        return intrinsics.wgAtomicAdd(&base[idx], val);
                    }
                    return 0;
                }
                const base: [*]addrspace(.physical_storage_buffer) u32 = @ptrFromInt(self.addr);
                return intrinsics.wgAtomicAdd(&base[idx], val);
            }
            return self.atomicAdd(idx, val);
        }

        /// Atomically computes `slot = @max(slot, val)` on global memory and returns the previous value.
        /// Restricted to unsigned `u32`/`u64` matching ZestSSA `.gpu_atomic` unsigned max semantics.
        pub inline fn atomicMax(self: Self, idx: u32, val: T) T {
            comptime assertUnsignedAtomicElem(T);
            if (runtime_safety) {
                if (isValidGlobalAccess(T, self.addr, self.elem_count, idx)) {
                    @setRuntimeSafety(false);
                    const base: [*]addrspace(.physical_storage_buffer) T = @ptrFromInt(self.addr);
                    return @atomicRmw(T, &base[idx], .Max, val, .monotonic);
                }
                return 0;
            }
            const base: [*]addrspace(.physical_storage_buffer) T = @ptrFromInt(self.addr);
            return @atomicRmw(T, &base[idx], .Max, val, .monotonic);
        }

        /// Atomically computes `slot = @min(slot, val)` on global memory and returns the previous value.
        /// Restricted to unsigned `u32`/`u64` matching ZestSSA `.gpu_atomic` unsigned min semantics.
        pub inline fn atomicMin(self: Self, idx: u32, val: T) T {
            comptime assertUnsignedAtomicElem(T);
            if (runtime_safety) {
                if (isValidGlobalAccess(T, self.addr, self.elem_count, idx)) {
                    @setRuntimeSafety(false);
                    const base: [*]addrspace(.physical_storage_buffer) T = @ptrFromInt(self.addr);
                    return @atomicRmw(T, &base[idx], .Min, val, .monotonic);
                }
                return 0;
            }
            const base: [*]addrspace(.physical_storage_buffer) T = @ptrFromInt(self.addr);
            return @atomicRmw(T, &base[idx], .Min, val, .monotonic);
        }
    };
}

/// Read-only, length-tagged 64-bit `PhysicalStorageBuffer64` slice safe for Core `.zest` kernels.
///
/// Shares the exact 16-byte padding-free `extern struct` layout of `GlobalSlice(T)` so host
/// push-constant structs can pass `ConstGlobalSlice(T)` directly to `CmdBuf.dispatch`.
///
/// In `.zest` / `-fzest`, Core Zest blocks `.init`, literal construction, field access
/// (`.addr`/`.elem_count`/`._pad`), `@bitCast`, and `std.mem.bytesToValue` so callers cannot strip
/// constness or forge writable aliases over input buffers.
pub fn ConstGlobalSlice(comptime T: type) type {
    assertValidGlobalElem(T);
    return extern struct {
        const Self = @This();

        /// Internal marker read by `PushRoot.field` for split scalar push-constant loading.
        pub const _zest_gpu_global_slice = true;
        /// Element type addressed by this slice.
        pub const Element = T;
        /// Read-only slices expose `load`, `len`, and `length` only.
        pub const is_const: bool = true;

        /// 64-bit GPU virtual address (`PhysicalStorageBuffer64`) of element `0`.
        addr: u64,
        /// Number of accessible elements of type `T` starting at `addr`.
        elem_count: u32,
        /// Explicit zero padding keeping `@sizeOf == 16` free of implicit padding bytes.
        _pad: u32 = 0,

        comptime {
            assert(@sizeOf(Self) == 16);
            assert(@alignOf(Self) == 8);
            assert(@offsetOf(Self, "addr") == 0);
            assert(@offsetOf(Self, "elem_count") == 8);
            assert(@offsetOf(Self, "_pad") == 12);
        }

        /// Constructs a read-only global slice for host-side push-constant initialization.
        /// Forbidden in `.zest` / `-fzest` code by Core Zest (`zest.core.untrusted_call`).
        pub inline fn init(addr: u64, count: u32) Self {
            return .{ .addr = addr, .elem_count = count, ._pad = 0 };
        }

        /// Returns the number of elements covered by this slice.
        pub inline fn len(self: Self) u32 {
            return self.elem_count;
        }

        /// Compatibility alias for `len()`; preserved for existing kernels.
        pub inline fn length(self: Self) u32 {
            return self.len();
        }

        /// Returns `true` iff this slice's device base address is aligned to `alignment` bytes
        /// (compile-time power of two), without exposing raw 64-bit GPU address bits to Core `.zest`.
        pub inline fn isAligned(self: Self, comptime alignment: u32) bool {
            comptime {
                if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) {
                    @compileError("GlobalSlice.isAligned requires a non-zero power-of-two alignment");
                }
            }
            return (self.addr & (@as(u64, alignment) - 1)) == 0;
        }

        /// Loads element `idx` from read-only global device memory (`PhysicalStorageBuffer64`).
        ///
        /// In `Debug`/`ReleaseSafe`, returns `0` without touching memory when `addr` is null,
        /// misaligned for `T`, `idx >= elem_count`, or byte offset calculation would overflow `u64`.
        /// In `ReleaseFast`, compiles directly to an unguarded device load.
        pub inline fn load(self: Self, idx: u32) T {
            if (runtime_safety) {
                if (isValidGlobalAccess(T, self.addr, self.elem_count, idx)) {
                    @setRuntimeSafety(false);
                    const base: [*]addrspace(.physical_storage_buffer) const T = @ptrFromInt(self.addr);
                    return base[idx];
                }
                return zeroScalar(T);
            }
            const base: [*]addrspace(.physical_storage_buffer) const T = @ptrFromInt(self.addr);
            return base[idx];
        }
    };
}

/// Workgroup-shared SRAM array (`addrspace(.shared) [N]T`) safe for Core `.zest` kernels.
///
/// Encapsulates `@extern(*addrspace(.shared) [N]T, .{ .name = name })` inside this `.zig`
/// substrate module so `.zest` code never writes `@extern` or `addrspace(.shared)`.
///
/// Note on naming: Zig memoizes `SharedBuf(T, N, name)` by exact `(T, N, name)` tuple, so
/// two declarations with identical `(T, N, name)` intentionally alias the same `Workgroup`
/// array; give independent buffers distinct `name` strings. ZestSSA rejects distinct
/// declarations (different `T` or `N`) sharing the same `name` with `shared_name_collision`.
pub fn SharedBuf(comptime T: type, comptime N: u32, comptime name: []const u8) type {
    comptime {
        if (N == 0) @compileError("SharedBuf length N must be greater than 0");
        if (!isValidGlobalElem(T)) {
            @compileError("SharedBuf element type must be an 8/16/32/64-bit int or f32/f64");
        }
        if (@as(u64, N) * @as(u64, @sizeOf(T)) > std.math.maxInt(u32)) {
            @compileError("SharedBuf total byte size must fit within u32");
        }
    }
    return struct {
        /// Element type stored in workgroup shared memory.
        pub const Element = T;
        /// Compile-time element count of the workgroup array.
        pub const len: u32 = N;

        const buf = @extern(*addrspace(.shared) [N]T, .{ .name = name });

        /// Loads element `idx` from workgroup shared memory.
        ///
        /// In `Debug`/`ReleaseSafe`, returns `0` when `idx >= N` without emitting UB `OpUnreachable`.
        /// In `ReleaseFast`, callers must uphold `idx < N` (prevents `u32` byte-offset wrapping).
        pub inline fn load(idx: u32) T {
            if (runtime_safety) {
                if (idx < N) {
                    // Explicit `idx < N` guard above already proved in-bounds; suppress
                    // Zig's redundant index `@trap()` so checked builds avoid `OpUnreachable`.
                    @setRuntimeSafety(false);
                    return buf[idx];
                }
                return zeroScalar(T);
            }
            return buf[idx];
        }

        /// Stores `val` into element `idx` of workgroup shared memory.
        ///
        /// In `Debug`/`ReleaseSafe`, drops the write when `idx >= N`.
        /// In `ReleaseFast`, callers must uphold `idx < N` (prevents `u32` byte-offset wrapping).
        pub inline fn store(idx: u32, val: T) void {
            if (runtime_safety) {
                if (idx < N) {
                    @setRuntimeSafety(false);
                    buf[idx] = val;
                }
                return;
            }
            buf[idx] = val;
        }

        /// Copies 16 bytes (8 `u16`s = 4 `u32`s) asynchronously from `src[src_u16_idx..]`
        /// into `buf[dst_u32_idx..]` via hardware `cp.async.cg.shared.global.L2::128B` (`sm_80+`).
        ///
        /// Caller preconditions (verified in `Debug`/`ReleaseSafe`): `T == u32`,
        /// `(dst_u32_idx & 3) == 0`, `dst_u32_idx + 4 <= N`, `(src.addr & 15) == 0`,
        /// `(src_u16_idx & 7) == 0`, and `src_u16_idx + 8 <= src.len()`.
        pub inline fn cpAsync16FromGlobal(
            dst_u32_idx: u32,
            src: ConstGlobalSlice(u16),
            src_u16_idx: u32,
        ) void {
            comptime {
                if (T != u32) @compileError("SharedBuf.cpAsync16FromGlobal requires SharedBuf(u32, ...)");
                if (N < 4) @compileError("SharedBuf.cpAsync16FromGlobal requires N >= 4 u32s (16 bytes)");
            }
            if (runtime_safety) {
                const dst_ok = (@intFromBool((dst_u32_idx & 3) == 0) &
                    @intFromBool(dst_u32_idx <= N - 4)) != 0;
                const src_ok = (@intFromBool((src.addr & 15) == 0) &
                    @intFromBool((src_u16_idx & 7) == 0) &
                    @intFromBool(src_u16_idx <= std.math.maxInt(u32) - 7) &
                    @intFromBool(isValidGlobalAccess(u16, src.addr, src.elem_count, src_u16_idx +% 7))) != 0;
                if (dst_ok and src_ok) {
                    @setRuntimeSafety(false);
                    const base: [*]addrspace(.physical_storage_buffer) const u16 = @ptrFromInt(src.addr);
                    intrinsics.cpAsync16L2_128B(&buf[dst_u32_idx], &base[src_u16_idx]);
                }
                return;
            }
            const base: [*]addrspace(.physical_storage_buffer) const u16 = @ptrFromInt(src.addr);
            intrinsics.cpAsync16L2_128B(&buf[dst_u32_idx], &base[src_u16_idx]);
        }

        /// Executes warp-collective `ldmatrix.sync.aligned.m8n8.x4.shared.b16` from
        /// 16-byte-aligned shared offset `u32_idx` (4 `u32`s per row), returning 4 packed `f16x2` regs.
        pub inline fn ldMatrixX4(u32_idx: u32) LdMatrix4 {
            comptime {
                if (T != u32 or N < 4) @compileError("SharedBuf.ldMatrixX4 requires SharedBuf(u32, N >= 4, ...)");
            }
            const safe_idx = if (runtime_safety and (u32_idx > N - 4 or (u32_idx & 3) != 0)) 0 else u32_idx;
            if (runtime_safety) @setRuntimeSafety(false);
            const tok = intrinsics.ldmatrixM8N8X4(&buf[safe_idx]);
            return .{
                .r0 = intrinsics.ldmatrixExtractU32(tok, 0),
                .r1 = intrinsics.ldmatrixExtractU32(tok, 1),
                .r2 = intrinsics.ldmatrixExtractU32(tok, 2),
                .r3 = intrinsics.ldmatrixExtractU32(tok, 3),
            };
        }

        /// Executes warp-collective `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` from
        /// 16-byte-aligned shared offset `u32_idx`, transposing four `8x8` FP16 tiles in hardware.
        pub inline fn ldMatrixX4Trans(u32_idx: u32) LdMatrix4 {
            comptime {
                if (T != u32 or N < 4) @compileError("SharedBuf.ldMatrixX4Trans requires SharedBuf(u32, N >= 4, ...)");
            }
            const safe_idx = if (runtime_safety and (u32_idx > N - 4 or (u32_idx & 3) != 0)) 0 else u32_idx;
            if (runtime_safety) @setRuntimeSafety(false);
            const tok = intrinsics.ldmatrixM8N8X4Trans(&buf[safe_idx]);
            return .{
                .r0 = intrinsics.ldmatrixExtractU32(tok, 0),
                .r1 = intrinsics.ldmatrixExtractU32(tok, 1),
                .r2 = intrinsics.ldmatrixExtractU32(tok, 2),
                .r3 = intrinsics.ldmatrixExtractU32(tok, 3),
            };
        }

        /// Executes warp-collective `ldmatrix.sync.aligned.m8n8.x2.shared.b16` from
        /// 16-byte-aligned shared offset `u32_idx`, returning 2 packed `f16x2` regs.
        pub inline fn ldMatrixX2(u32_idx: u32) LdMatrix2 {
            comptime {
                if (T != u32 or N < 4) @compileError("SharedBuf.ldMatrixX2 requires SharedBuf(u32, N >= 4, ...)");
            }
            const safe_idx = if (runtime_safety and (u32_idx > N - 4 or (u32_idx & 3) != 0)) 0 else u32_idx;
            if (runtime_safety) @setRuntimeSafety(false);
            const tok = intrinsics.ldmatrixM8N8X2(&buf[safe_idx]);
            return .{
                .r0 = intrinsics.ldmatrixExtractU32(tok, 0),
                .r1 = intrinsics.ldmatrixExtractU32(tok, 1),
            };
        }

        /// Executes warp-collective `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` from
        /// 16-byte-aligned shared offset `u32_idx`, transposing two `8x8` FP16 tiles in hardware.
        pub inline fn ldMatrixX2Trans(u32_idx: u32) LdMatrix2 {
            comptime {
                if (T != u32 or N < 4) @compileError("SharedBuf.ldMatrixX2Trans requires SharedBuf(u32, N >= 4, ...)");
            }
            const safe_idx = if (runtime_safety and (u32_idx > N - 4 or (u32_idx & 3) != 0)) 0 else u32_idx;
            if (runtime_safety) @setRuntimeSafety(false);
            const tok = intrinsics.ldmatrixM8N8X2Trans(&buf[safe_idx]);
            return .{
                .r0 = intrinsics.ldmatrixExtractU32(tok, 0),
                .r1 = intrinsics.ldmatrixExtractU32(tok, 1),
            };
        }
    };
}

/// Validates that a push-constant root struct `T` is padding-free, within the guaranteed
/// 128-byte Vulkan minimum push-constant limit, and contains only `GlobalSlice`,
/// `ConstGlobalSlice`, or 32/64-bit scalar fields supported by ZestSSA `gpu_push_const`.
fn assertValidPushRoot(comptime T: type) void {
    comptime {
        const info = @typeInfo(T);
        if (info != .@"struct" or info.@"struct".layout != .@"extern") {
            @compileError("PushRoot requires an extern struct push-constant root type");
        }
        if (@sizeOf(T) > 128) {
            @compileError("PushRoot struct exceeds Vulkan guaranteed 128-byte push-constant limit");
        }
        var expected_off: usize = 0;
        for (info.@"struct".field_names, info.@"struct".field_types, info.@"struct".field_attrs) |fname, fty, attr| {
            if (attr.@"comptime") @compileError("PushRoot fields cannot be comptime");
            if (@offsetOf(T, fname) != expected_off) {
                @compileError("PushRoot struct must have no implicit padding bytes");
            }
            if (isGlobalSliceType(fty)) {
                expected_off += @sizeOf(fty);
                continue;
            }
            if (!pod.isPod(fty)) {
                @compileError("PushRoot field must be GlobalSlice, ConstGlobalSlice, or a POD 32/64-bit scalar");
            }
            const field_ok = switch (@typeInfo(fty)) {
                .int => |ii| ii.bits == 32 or ii.bits == 64,
                .float => |fi| fi.bits == 32 or fi.bits == 64,
                else => false,
            };
            if (!field_ok) {
                @compileError("PushRoot scalar fields must be 32-bit or 64-bit ints/floats");
            }
            expected_off += @sizeOf(fty);
        }
        if (expected_off != @sizeOf(T)) {
            @compileError("PushRoot struct must have no implicit trailing padding bytes");
        }
    }
}

/// Descriptor-free Vulkan push-constant root wrapper (`addrspace(.push_constant)`) for `.zest` kernels.
///
/// Isolates `@extern(*align(4) addrspace(.push_constant) const T, ...)` inside this `.zig`
/// substrate module without exposing raw `push_constant` pointers. Calling `field("name")`
/// splits `GlobalSlice`/`ConstGlobalSlice` reads into scalar `.addr` (`u64`) and `.elem_count` (`u32`)
/// loads so ZestSSA lowers every push-constant access directly to `.gpu_push_const`.
pub fn PushRoot(comptime T: type, comptime name: []const u8) type {
    assertValidPushRoot(T);
    return struct {
        /// Host-matching `extern struct` push-constant root type.
        pub const Root = T;

        const root = @extern(*align(4) addrspace(.push_constant) const T, .{ .name = name });

        /// Reads a single field from the push-constant root without exposing `addrspace(.push_constant)`
        /// pointers to callers. Splits `GlobalSlice`/`ConstGlobalSlice` reads into scalar
        /// `.addr` and `.elem_count` loads so ZestSSA lowers every read to `.gpu_push_const`.
        pub inline fn field(comptime field_name: []const u8) @FieldType(T, field_name) {
            const FieldTy = @FieldType(T, field_name);
            if (comptime isGlobalSliceType(FieldTy)) {
                const fp = &@field(root.*, field_name);
                return FieldTy.init(fp.addr, fp.elem_count);
            }
            return @field(root.*, field_name);
        }
    };
}

/// Four packed `f16x2` (`u32`) registers produced per lane by `SharedBuf.ldMatrixX4*`.
pub const LdMatrix4 = struct {
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,
};

/// Two packed `f16x2` (`u32`) registers produced per lane by `SharedBuf.ldMatrixX2*`.
pub const LdMatrix2 = struct {
    r0: u32,
    r1: u32,
};

/// Per-lane packed FP16 fragment for `A` in `mma.sync.aligned.m16n8k16` (`4 x f16x2`).
pub const MmaFragA = struct {
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
};

/// Per-lane packed FP16 fragment for `B` in `mma.sync.aligned.m16n8k16` (`2 x f16x2`).
pub const MmaFragB = struct {
    b0: u32,
    b1: u32,
};

/// Per-lane FP32 accumulator/output fragment for `C`/`D` in `mma.sync.aligned.m16n8k16`.
pub const MmaAcc4 = struct {
    c0: f32,
    c1: f32,
    c2: f32,
    c3: f32,

    /// Returns a zero-initialized accumulator fragment.
    pub inline fn zero() MmaAcc4 {
        return .{ .c0 = 0.0, .c1 = 0.0, .c2 = 0.0, .c3 = 0.0 };
    }
};

/// Compute-dispatch built-ins, barriers, and subgroup collectives safe for Core `.zest` kernels.
///
/// Wrapping `@workGroupId`/`@workItemId`/`@workGroupSize` and `std.zest.gpu.intrinsics`
/// inside this `.zig` substrate lets `.zest` kernels stay inside the strict Core Zest
/// AIR allowlist while still enforcing `gpu_uniformity` statically in ZestSSA.
pub const Dispatch = struct {
    /// Returns the 1D global invocation index `groupIdX() * workgroupSizeX() + localIdX()`.
    ///
    /// Precondition: `grid_x * workgroup_size_x <= std.math.maxInt(u32)` (wraps in
    /// `ReleaseFast` or traps in safe modes if the dispatch exceeds 32-bit invocation count).
    pub inline fn globalIdX() u32 {
        return @workGroupId(0) *% @workGroupSize(0) +% @workItemId(0);
    }

    /// Returns the X workgroup index within the dispatch grid.
    pub inline fn groupIdX() u32 {
        return @workGroupId(0);
    }

    /// Returns the Y workgroup index within the dispatch grid.
    pub inline fn groupIdY() u32 {
        return @workGroupId(1);
    }

    /// Returns the Z workgroup index within the dispatch grid (used for Split-K slices).
    pub inline fn groupIdZ() u32 {
        return @workGroupId(2);
    }

    /// Returns the X local invocation index within the current workgroup.
    pub inline fn localIdX() u32 {
        return @workItemId(0);
    }

    /// Returns the Y local invocation index within the current workgroup.
    pub inline fn localIdY() u32 {
        return @workItemId(1);
    }

    /// Returns the X dimension of the workgroup (`LocalSize.x`).
    pub inline fn workgroupSizeX() u32 {
        return @workGroupSize(0);
    }

    /// Returns the Y dimension of the workgroup (`LocalSize.y`).
    pub inline fn workgroupSizeY() u32 {
        return @workGroupSize(1);
    }

    /// Synchronizes execution and workgroup-shared memory across all invocations in the workgroup.
    /// Must only be called in group-uniform control flow (enforced by `gpu_uniformity`).
    pub inline fn barrierWorkgroup() void {
        intrinsics.barrierWorkgroup();
    }

    /// Synchronizes execution and subgroup memory across all invocations in the subgroup.
    pub inline fn barrierSubgroup() void {
        intrinsics.barrierSubgroup();
    }

    /// Commits all prior uncommitted `cp.async` copies into one group (`cp.async.commit_group`).
    /// Must be called in warp-uniform control flow (enforced statically by `gpu_uniformity`).
    pub inline fn cpAsyncCommit() void {
        intrinsics.cpAsyncCommitGroup();
    }

    /// Waits until at most `n` committed `cp.async` groups remain in flight (`cp.async.wait_group n`).
    /// Must be called in warp-uniform control flow (enforced statically by `gpu_uniformity`).
    pub inline fn cpAsyncWaitGroup(comptime n: u8) void {
        intrinsics.cpAsyncWaitGroup(n);
    }

    /// Reduces `x` via floating-point sum across all active lanes in the current subgroup.
    pub inline fn subgroupAdd(x: f32) f32 {
        return intrinsics.subgroupAdd(x);
    }

    /// Reduces `x` via floating-point maximum across all active lanes in the current subgroup.
    pub inline fn subgroupMax(x: f32) f32 {
        return intrinsics.subgroupMax(x);
    }

    /// Reduces `x` via floating-point sum across the caller's 4-lane MMA quad (`lanes 4*g..4*g+3`, PTX only).
    pub inline fn quadAdd(x: f32) f32 {
        return intrinsics.quadAdd(x);
    }

    /// Reduces `x` via floating-point maximum across the caller's 4-lane MMA quad (`lanes 4*g..4*g+3`, PTX only).
    pub inline fn quadMax(x: f32) f32 {
        return intrinsics.quadMax(x);
    }

    /// Returns the caller's lane index (`0..subgroupSize()-1`) within the current subgroup.
    pub inline fn laneId() u32 {
        return intrinsics.laneId();
    }

    /// Returns the caller's subgroup index (`0..numSubgroups()-1`) within the current workgroup.
    pub inline fn subgroupId() u32 {
        return intrinsics.subgroupId();
    }

    /// Returns the number of subgroups in the current workgroup.
    pub inline fn numSubgroups() u32 {
        return intrinsics.numSubgroups();
    }

    /// Returns the hardware subgroup width (e.g. 64 on AMD RADV wave64, 32 on wave32/NVIDIA).
    pub inline fn subgroupSize() u32 {
        return intrinsics.subgroupSize();
    }

    /// Converts IEEE-754 binary16 in the low 16 bits of `bits` to `f32` via hardware
    /// `v_cvt_f32_f16` on AMDGCN (upper 16 bits are ignored).
    pub inline fn f16ToF32(bits: u32) f32 {
        return intrinsics.f16ToF32(bits);
    }

    /// Converts a `u16` IEEE-754 binary16 bit pattern directly to `f32` via hardware
    /// `v_cvt_f32_f16` without emitting a redundant `u16 -> u32` zero-extension.
    pub inline fn f16ToF32U16(bits: u16) f32 {
        return intrinsics.f16ToF32U16(bits);
    }

    /// Packs two `f32` scalars `(lo, hi)` into one IEEE-754 `f16x2` (`u32`, `lo` in bits `[15:0]`,
    /// `hi` in bits `[31:16]`) via hardware `cvt.rn.f16x2.f32` (`sm_80+` PTX only).
    pub inline fn packF16x2(lo: f32, hi: f32) u32 {
        return intrinsics.packF16x2(lo, hi);
    }

    /// Packed 2×FP16 fused multiply-add (`lo = a_lo*b_lo + c_lo`, `hi = a_hi*b_hi + c_hi`).
    /// Lowers to GFX9 `v_pk_fma_f16` on AMDGCN (`spirv64` kernel target); falls back to
    /// exact IEEE-754 binary16 FMA in software on CPU/SimGpu.
    pub inline fn pkFmaF16(a: u32, b: u32, c: u32) u32 {
        return pkFmaF16Top(a, b, c);
    }

    /// Executes one warp-synchronous Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
    /// step (`D = A * B + C`), returning the updated 4-lane FP32 accumulator fragment.
    ///
    /// Must be called in warp-uniform control flow (statically enforced by `gpu_uniformity`).
    /// Safe for Core `.zest` kernels: zero raw pointers, zero `@extern`.
    pub inline fn mmaM16N8K16F16(a: MmaFragA, b: MmaFragB, c: MmaAcc4) MmaAcc4 {
        const tok = intrinsics.mmaM16N8K16F16F32(
            a.a0,
            a.a1,
            a.a2,
            a.a3,
            b.b0,
            b.b1,
            c.c0,
            c.c1,
            c.c2,
            c.c3,
        );
        return .{
            .c0 = intrinsics.mmaExtractF32(tok, 0),
            .c1 = intrinsics.mmaExtractF32(tok, 1),
            .c2 = intrinsics.mmaExtractF32(tok, 2),
            .c3 = intrinsics.mmaExtractF32(tok, 3),
        };
    }

    /// Scalar-register variant of `mmaM16N8K16F16` updating `c0..c3` in place so
    /// ZestSSA `mem2reg` SROAs every accumulator cleanly into `%f` registers.
    pub inline fn mmaM16N8K16F16InPlace(
        a0: u32,
        a1: u32,
        a2: u32,
        a3: u32,
        b0: u32,
        b1: u32,
        c0: *f32,
        c1: *f32,
        c2: *f32,
        c3: *f32,
    ) void {
        const tok = intrinsics.mmaM16N8K16F16F32(
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            c0.*,
            c1.*,
            c2.*,
            c3.*,
        );
        c0.* = intrinsics.mmaExtractF32(tok, 0);
        c1.* = intrinsics.mmaExtractF32(tok, 1);
        c2.* = intrinsics.mmaExtractF32(tok, 2);
        c3.* = intrinsics.mmaExtractF32(tok, 3);
    }
};

/// Packed 2×FP16 fused multiply-add (`lo = a_lo*b_lo + c_lo`, `hi = a_hi*b_hi + c_hi`)
/// exposed at `std.zest.gpu.kernel.pkFmaF16`. Lowers directly to GFX9 `v_pk_fma_f16` on
/// AMDGCN (`spirv64` kernel target) with an exact software fallback on CPU/SimGpu.
pub inline fn pkFmaF16(a: u32, b: u32, c: u32) u32 {
    return pkFmaF16Top(a, b, c);
}

inline fn fmaF16Exact(a: f16, b: f16, c: f16) u16 {
    // Exact binary16 FMA via Boldo-Melquiond round-to-odd in f64 (zero double rounding):
    // `p = f64(a) * f64(b)` is exact (<= 22 significand bits); Knuth TwoSum produces
    // `s + e == p + c` exactly; nudging even `s` toward `sign(e)` makes `f16(s)` exact.
    const af: f64 = @floatCast(a);
    const bf: f64 = @floatCast(b);
    const cf: f64 = @floatCast(c);
    const p: f64 = af * bf;
    const s: f64 = p + cf;
    if (!std.math.isFinite(s)) return @bitCast(@as(f16, @floatCast(s)));
    const v: f64 = s - p;
    const e: f64 = (p - (s - v)) + (cf - v);
    var bits: u64 = @bitCast(s);
    if (e != 0.0 and s != 0.0 and (bits & 1) == 0) {
        if ((e > 0.0) == (s > 0.0)) {
            bits +%= 1;
        } else {
            bits -%= 1;
        }
    }
    return @bitCast(@as(f16, @floatCast(@as(f64, @bitCast(bits)))));
}

inline fn pkFmaF16Top(a: u32, b: u32, c: u32) u32 {
    if (comptime builtin.cpu.arch == .spirv64) {
        return intrinsics.pkFmaF16(a, b, c);
    }
    const a_lo: f16 = @bitCast(@as(u16, @truncate(a)));
    const a_hi: f16 = @bitCast(@as(u16, @truncate(a >> 16)));
    const b_lo: f16 = @bitCast(@as(u16, @truncate(b)));
    const b_hi: f16 = @bitCast(@as(u16, @truncate(b >> 16)));
    const c_lo: f16 = @bitCast(@as(u16, @truncate(c)));
    const c_hi: f16 = @bitCast(@as(u16, @truncate(c >> 16)));
    const d_lo: u16 = fmaF16Exact(a_lo, b_lo, c_lo);
    const d_hi: u16 = fmaF16Exact(a_hi, b_hi, c_hi);
    return @as(u32, d_lo) | (@as(u32, d_hi) << 16);
}
