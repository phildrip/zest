//! Safe, zero-overhead, libc-free primitives designed for Zest and low-allocation Zig.
//!
//! Provides:
//! - `PoolHandle(T, capacity)` and `Pool(T, capacity)`: fixed-capacity generational arena with ABA protection.
//! - `Handle(T)` and `SlotMap(T)`: data-oriented growable generational handle arena with ABA protection.
//! - `OutSlice(T)`: bounded initialized-prefix writer over a caller-owned slice.
//! - `BoundedArray(T, capacity)`: fixed-capacity array-backed list tracking an initialized prefix.
//! - `Box(T)` and `OwnedSlice(T)`: affine single-item and slice heap owners with recursive cleanup.
//! - `replace`, `deinitOwned`, `deinitOwnedList`/`clearOwnedList`, `deinitOwnedMap`/`clearOwnedMap`:
//!   leak-proof ownership helpers for Owner-element containers and recursive structs.
//! - `pod`: alignment-safe, bounds-checked byte views for plain-old-data types.
//! - `splitAt` and `splitAtConst`: bounds-checked disjoint slice splitting.
//! - Structured async primitives on Zig 0.17 `std.Io`: `Future`, `TaskGroup`, `Channel`,
//!   `AsyncMutex`, `async`, `concurrent`, `selectFirst`, and `SimIo` deterministic simulator.

const std = @import("std.zig");
const builtin = @import("builtin");
const assert = std.debug.assert;
const native_endian = builtin.target.cpu.arch.endian();

/// Single-threaded deterministic cooperative-fiber `std.Io` runtime for simulation testing.
pub const SimIo = @import("zest/sim_io.zig").SimIo;

/// Native M:N Linux `io_uring` async runtime with Core `.zest` scheduler and `PBUF_RING`.
pub const uring = @import("zest/uring.zig");
pub const Uring = uring.Uring;

/// Native Windows IOCP async reactor sharing Core `.zest` `FiberId` / `StackClass` primitives.
pub const iocp = @import("zest/iocp.zig");
pub const Iocp = iocp.Iocp;

/// Native Darwin kqueue async reactor sharing Core `.zest` `FiberId` / `StackClass` primitives.
pub const kqueue = @import("zest/kqueue.zig");
pub const Kqueue = kqueue.Kqueue;

/// Zero-privilege Go-style CPU (`SIGPROF`) and heap/allocator profiler emitting `.pb.gz` profiles.
pub const pprof = @import("zest/pprof.zig");

/// Layer 0 ("No Graphics API") GPU runtime with live Vulkan 1.2+ and deterministic `SimGpu` backends.
pub const gpu = @import("zest/gpu.zig");

/// Zero-overhead allocation budget and leak assertions for unit tests.
pub const AllocBudget = @import("zest/alloc_budget.zig").AllocBudget;

/// Thin unsafe substrate for Core `.zest` Go-style structural interfaces (sealed to `std_mod`).
const interface = @import("zest/interface.zig");

fn assertInterfaceOrOptionalInterface(comptime T: type, comptime fn_name: []const u8) void {
    comptime {
        var Cur = T;
        while (@typeInfo(Cur) == .optional) {
            Cur = @typeInfo(Cur).optional.child;
        }
        if (!@hasDecl(Cur, "__zest_is_interface")) {
            @compileError(fn_name ++ ": expected a Core '.zest' interface (or optional interface), found '" ++ @typeName(T) ++ "'");
        }
    }
}

/// Safe identity equality for Core `.zest` structural interfaces (and optionals
/// thereof): returns `true` iff both values share the same concrete pointer and
/// canonical static VTable (or both are `null`), with zero raw pointer casts.
pub fn interfaceEql(a: anytype, b: @TypeOf(a)) bool {
    comptime assertInterfaceOrOptionalInterface(@TypeOf(a), "std.zest.interfaceEql");
    return interface.eql(a, b);
}

/// Safe identity hash for Core `.zest` structural interfaces (and optionals
/// thereof): hashes `(@intFromPtr(val.ptr), @intFromPtr(val.vtable))` inside
/// `std_mod` so `HashMap` / `AutoHashMap` and generic hashers work in Core `.zest`
/// with zero `zest.raw.ptr_cast` escape hatches.
pub fn interfaceHash(hasher: anytype, val: anytype) void {
    comptime assertInterfaceOrOptionalInterface(@TypeOf(val), "std.zest.interfaceHash");
    interface.hash(hasher, val);
}

/// Opaque, non-dereferenceable identity token for pointers and Core `.zest` interfaces.
///
/// Pure `Value` type (`raw: u64`, zero padding) safe for `HashMap`/`AutoHashMap` visited
/// sets and cache keys in Core `.zest`. Because `Identity` can never be converted back to
/// a pointer, storing or returning it cannot create dangling references or lifetime escapes.
pub const Identity = struct {
    raw: u64,

    /// Returns `true` iff both tokens denote the same object identity.
    pub fn eql(a: Identity, b: Identity) bool {
        return a.raw == b.raw;
    }

    /// Returns a 64-bit hash of this identity token.
    pub fn hash(self: Identity) u64 {
        return self.raw;
    }
};

fn isInterfaceType(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct", .@"union", .@"enum", .@"opaque" => @hasDecl(T, "__zest_is_interface"),
        else => false,
    };
}

/// Returns a non-dereferenceable identity token for a single pointer (`*T` / `*const T`),
/// optional single pointer (`?*T` / `?*const T`, returning `0` for `null`), or Core `.zest`
/// interface (`I` / `?I`, returning its erased object pointer identity, or `0` for `null`).
///
/// Why: Cycle-detection visited sets (`std::set<const Node*>`) and pointer-keyed caches
/// (`KeyForCache`) cannot use raw `@intFromPtr` or `HashMap(*T, ...)` in Core `.zest`.
/// `identityOf` computes an opaque `Value`-universe `Identity` inside `std_mod` without
/// mutating or consuming its argument.
pub inline fn identityOf(val: anytype) Identity {
    const T = @TypeOf(val);
    const info = @typeInfo(T);
    if (info == .optional) {
        const Child = info.optional.child;
        const cinfo = @typeInfo(Child);
        if (cinfo == .pointer) {
            if (cinfo.pointer.size != .one or @typeInfo(cinfo.pointer.child) == .@"fn") {
                @compileError("std.zest.identityOf: expected single pointer (*T / *const T), optional single pointer (?*T), or Core '.zest' interface (I / ?I), found '" ++ @typeName(T) ++ "'");
            }
            const p = val orelse return .{ .raw = 0 };
            return .{ .raw = @as(u64, @intFromPtr(p)) };
        }
        if (comptime isInterfaceType(Child)) {
            const inner = val orelse return .{ .raw = 0 };
            return .{ .raw = @as(u64, @intFromPtr(inner.ptr)) };
        }
        @compileError("std.zest.identityOf: expected single pointer (*T / *const T), optional single pointer (?*T), or Core '.zest' interface (I / ?I), found '" ++ @typeName(T) ++ "'");
    }
    if (info == .pointer) {
        if (info.pointer.size != .one or @typeInfo(info.pointer.child) == .@"fn") {
            @compileError("std.zest.identityOf: expected single pointer (*T / *const T), optional single pointer (?*T), or Core '.zest' interface (I / ?I), found '" ++ @typeName(T) ++ "'");
        }
        return .{ .raw = @as(u64, @intFromPtr(val)) };
    }
    if (comptime isInterfaceType(T)) {
        return .{ .raw = @as(u64, @intFromPtr(val.ptr)) };
    }
    @compileError("std.zest.identityOf: expected single pointer (*T / *const T), optional single pointer (?*T), or Core '.zest' interface (I / ?I), found '" ++ @typeName(T) ++ "'");
}

/// A generational handle referencing a slot inside `Pool(T, capacity)`.
///
/// Parameterizing by both `T` and `capacity` isolates handle types across pools
/// of different capacities at compile time. Generation `0` is reserved as the
/// invalid/empty sentinel; valid handles always have `generation >= 1`.
pub fn PoolHandle(comptime T: type, comptime capacity: usize) type {
    return struct {
        const Self = @This();

        /// Type of the value referenced by this handle.
        pub const Value = T;
        /// Capacity of the `Pool` type this handle belongs to, isolating handles across capacities.
        pub const pool_capacity: usize = capacity;

        /// Zero-based slot index within the owning `Pool`.
        index: u32,
        /// Non-zero generation counter used to detect stale handles (ABA).
        generation: u32,

        /// Canonical invalid handle sentinel.
        pub const invalid: Self = .{
            .index = 0,
            .generation = 0,
        };

        /// Returns `true` if this handle carries a non-zero generation sentinel.
        pub fn isValid(self: Self) bool {
            return self.generation != 0;
        }
    };
}

/// Typed 32-bit generational handle (`index: u20`, `gen: u12`) referencing a slot in `SlotMap(T)`.
pub const Handle = @import("zest/slot_map.zest").Handle;

/// Data-oriented growable generational handle arena (`Owner` universe) with ABA protection.
pub const SlotMap = @import("zest/slot_map_arena.zig").SlotMap;

/// First-class chunked bump allocator (`Owner` universe) with scope-bound borrows in Core `.zest`.
pub const Arena = @import("zest/arena.zig").Arena;

/// Fixed-capacity, zero-allocation generational object pool indexed by `Pool(T, capacity).Handle`.
///
/// Each slot stores an explicit `generation` (`0` = invalid/retired, `>= 1` = active or
/// reusable) and an optional payload `?T` so no `undefined` slot memory is ever read.
/// On removal, a slot's generation is incremented; if `generation` reaches
/// `std.math.maxInt(u32)`, the slot is permanently retired (marked `generation = 0` and
/// withheld from the free list) rather than wrapped, making ABA collisions impossible
/// even after `2^32 - 1` removals on a single slot.
pub fn Pool(comptime T: type, comptime capacity: usize) type {
    comptime {
        assert(capacity > 0);
        assert(capacity <= std.math.maxInt(u32));
    }

    return struct {
        const Self = @This();

        /// Handle type bound to this pool's element type and capacity.
        pub const Handle = PoolHandle(T, capacity);

        const Slot = struct {
            generation: u32 = 1,
            occupied: bool = false,
            next_free: ?u32 = null,
            value: ?T = null,
        };

        slots: [capacity]Slot = @splat(.{}),
        free_head: ?u32 = null,
        next_fresh: u32 = 0,
        count: usize = 0,

        /// Initializes an empty pool with all slots available and zero active entries.
        pub fn init() Self {
            return .{};
        }

        /// Inserts `val` into a free or fresh slot and returns its generational handle.
        ///
        /// Returns `error.PoolFull` if all non-retired slots are currently occupied.
        pub fn insert(self: *Self, val: T) error{PoolFull}!Self.Handle {
            assert(self.count <= capacity);
            assert(self.next_fresh <= capacity);

            if (self.free_head) |idx| {
                assert(idx < capacity);
                const slot = &self.slots[idx];
                assert(!slot.occupied);
                assert(slot.value == null);
                // Free-list slots must always hold a valid non-zero generation.
                assert(slot.generation >= 1);

                self.free_head = slot.next_free;
                slot.next_free = null;
                slot.occupied = true;
                slot.value = val;
                self.count += 1;

                assert(self.count <= capacity);
                return .{
                    .index = idx,
                    .generation = slot.generation,
                };
            }

            if (self.next_fresh < capacity) {
                const idx = self.next_fresh;
                self.next_fresh += 1;

                const slot = &self.slots[idx];
                assert(!slot.occupied);
                assert(slot.value == null);
                assert(slot.generation == 1);

                slot.occupied = true;
                slot.value = val;
                self.count += 1;

                assert(self.count <= capacity);
                return .{
                    .index = idx,
                    .generation = slot.generation,
                };
            }

            return error.PoolFull;
        }

        /// Returns a shared pointer to the value referenced by `h`, or `null` if `h` is
        /// invalid, out of range, or stale.
        pub fn get(self: *const Self, h: Self.Handle) ?*const T {
            assert(self.count <= capacity);
            if (h.generation == 0) return null;
            if (h.index >= capacity) return null;

            const slot = &self.slots[h.index];
            if (!slot.occupied) return null;
            if (slot.generation != h.generation) return null;

            if (slot.value) |*val| {
                return val;
            }
            unreachable;
        }

        /// Returns a mutable pointer to the value referenced by `h`, or `null` if `h` is
        /// invalid, out of range, or stale.
        pub fn getMut(self: *Self, h: Self.Handle) ?*T {
            assert(self.count <= capacity);
            if (h.generation == 0) return null;
            if (h.index >= capacity) return null;

            const slot = &self.slots[h.index];
            if (!slot.occupied) return null;
            if (slot.generation != h.generation) return null;

            if (slot.value) |*val| {
                return val;
            }
            unreachable;
        }

        /// Removes the entry referenced by `h`.
        ///
        /// Returns `true` if the entry was live and removed, or `false` if `h` was invalid
        /// or stale. When a slot's generation reaches `std.math.maxInt(u32)`, the slot is
        /// permanently retired (`generation = 0`) instead of wrapping so ABA is impossible.
        pub fn remove(self: *Self, h: Self.Handle) bool {
            assert(self.count <= capacity);
            if (h.generation == 0) return false;
            if (h.index >= capacity) return false;

            const slot = &self.slots[h.index];
            if (!slot.occupied) return false;
            if (slot.generation != h.generation) return false;

            assert(slot.value != null);
            assert(self.count > 0);

            slot.occupied = false;
            slot.value = null;
            self.count -= 1;

            if (slot.generation == std.math.maxInt(u32)) {
                // Retire slot permanently once generation is exhausted to guarantee no ABA reuse.
                slot.generation = 0;
                slot.next_free = null;
            } else {
                slot.generation += 1;
                assert(slot.generation >= 2);
                slot.next_free = self.free_head;
                self.free_head = h.index;
            }

            return true;
        }

        /// Returns the number of live entries currently stored in the pool.
        pub fn len(self: *const Self) usize {
            assert(self.count <= capacity);
            return self.count;
        }
    };
}

/// Bounded writer tracking an initialized prefix inside a caller-owned slice `buf`.
pub fn OutSlice(comptime T: type) type {
    return struct {
        const Self = @This();

        buf: []T,
        pos: usize = 0,

        /// Creates a new `OutSlice` writing into `buf` starting at offset `0`.
        pub fn init(buf: []T) Self {
            return .{
                .buf = buf,
                .pos = 0,
            };
        }

        /// Appends a single `item`, returning `error.NoSpaceLeft` if `buf` is full.
        pub fn append(self: *Self, item: T) error{NoSpaceLeft}!void {
            assert(self.pos <= self.buf.len);
            if (self.pos >= self.buf.len) return error.NoSpaceLeft;

            self.buf[self.pos] = item;
            self.pos += 1;
            assert(self.pos <= self.buf.len);
        }

        /// Appends `items`, returning `error.NoSpaceLeft` without partial writes if there
        /// is insufficient remaining capacity.
        pub fn appendSlice(self: *Self, items: []const T) error{NoSpaceLeft}!void {
            assert(self.pos <= self.buf.len);
            // Compare against remaining() rather than computing pos + items.len to avoid overflow.
            if (items.len > self.remaining()) return error.NoSpaceLeft;
            if (items.len == 0) return;

            @memmove(self.buf[self.pos..][0..items.len], items);
            self.pos += items.len;
            assert(self.pos <= self.buf.len);
        }

        /// Returns a read-only slice of the items written so far.
        pub fn written(self: *const Self) []const T {
            assert(self.pos <= self.buf.len);
            return self.buf[0..self.pos];
        }

        /// Returns a mutable slice of the items written so far.
        pub fn writtenMut(self: *Self) []T {
            assert(self.pos <= self.buf.len);
            return self.buf[0..self.pos];
        }

        /// Returns the number of element slots still available before reaching `buf.len`.
        pub fn remaining(self: *const Self) usize {
            assert(self.pos <= self.buf.len);
            return self.buf.len - self.pos;
        }

        /// Resets the write cursor to `0` without modifying the backing slice.
        pub fn reset(self: *Self) void {
            assert(self.pos <= self.buf.len);
            self.pos = 0;
        }
    };
}

/// Fixed-capacity array-backed list tracking an initialized prefix `0..len` without
/// exposing uninitialized tail storage.
pub fn BoundedArray(comptime T: type, comptime capacity: usize) type {
    return struct {
        const Self = @This();

        /// Maximum number of elements this array can store.
        pub const Capacity: usize = capacity;

        buffer: [capacity]T = undefined,
        len: usize = 0,

        /// Initializes an empty `BoundedArray` with `len == 0`.
        pub fn init() Self {
            return .{};
        }

        /// Returns a mutable slice over the initialized elements `0..self.len`.
        pub fn slice(self: *Self) []T {
            assert(self.len <= capacity);
            return self.buffer[0..self.len];
        }

        /// Returns a read-only slice over the initialized elements `0..self.len`.
        pub fn constSlice(self: *const Self) []const T {
            assert(self.len <= capacity);
            return self.buffer[0..self.len];
        }

        /// Returns the element at `index` within `0..self.len`.
        pub fn get(self: *const Self, index: usize) T {
            assert(self.len <= capacity);
            if (index >= self.len) @panic("BoundedArray: index out of bounds");
            if (comptime capacity == 0) unreachable;
            return self.buffer[index];
        }

        /// Overwrites the element at `index` within `0..self.len`.
        pub fn set(self: *Self, index: usize, item: T) void {
            assert(self.len <= capacity);
            if (index >= self.len) @panic("BoundedArray: index out of bounds");
            if (comptime capacity == 0) unreachable;
            self.buffer[index] = item;
        }

        /// Appends `item` to the end of the array, returning `error.Overflow` if full.
        pub fn append(self: *Self, item: T) error{Overflow}!void {
            assert(self.len <= capacity);
            if (comptime capacity == 0) return error.Overflow;
            if (self.len >= capacity) return error.Overflow;

            self.buffer[self.len] = item;
            self.len += 1;
            assert(self.len <= capacity);
        }

        /// Appends `item` assuming spare capacity exists (`self.len < capacity`).
        pub fn appendAssumeCapacity(self: *Self, item: T) void {
            if (self.len >= capacity) @panic("BoundedArray: out of capacity");
            if (comptime capacity == 0) unreachable;
            self.buffer[self.len] = item;
            self.len += 1;
            assert(self.len <= capacity);
        }

        /// Appends all elements of `items`, returning `error.Overflow` without partial writes
        /// if remaining capacity is insufficient.
        pub fn appendSlice(self: *Self, items: []const T) error{Overflow}!void {
            assert(self.len <= capacity);
            if (comptime capacity == 0) {
                return if (items.len == 0) {} else error.Overflow;
            }
            // Subtract rather than adding self.len + items.len to avoid usize overflow.
            if (items.len > capacity - self.len) return error.Overflow;
            if (items.len == 0) return;

            @memmove(self.buffer[self.len..][0..items.len], items);
            self.len += items.len;
            assert(self.len <= capacity);
        }

        /// Removes and returns the last element, or `null` if the array is empty.
        pub fn pop(self: *Self) ?T {
            assert(self.len <= capacity);
            if (comptime capacity == 0) return null;
            if (self.len == 0) return null;

            self.len -= 1;
            const item = self.buffer[self.len];
            self.buffer[self.len] = undefined;
            return item;
        }

        /// Removes and returns the element at `index`, shifting subsequent elements left.
        pub fn orderedRemove(self: *Self, index: usize) T {
            assert(self.len <= capacity);
            if (index >= self.len) @panic("BoundedArray: index out of bounds");
            if (comptime capacity == 0) unreachable;

            const item = self.buffer[index];
            const tail_start = index + 1;
            if (tail_start < self.len) {
                @memmove(self.buffer[index .. self.len - 1], self.buffer[tail_start..self.len]);
            }
            self.len -= 1;
            self.buffer[self.len] = undefined;
            return item;
        }

        /// Removes and returns the element at `index` by swapping in the last element in O(1).
        pub fn swapRemove(self: *Self, index: usize) T {
            assert(self.len <= capacity);
            if (index >= self.len) @panic("BoundedArray: index out of bounds");
            if (comptime capacity == 0) unreachable;

            const item = self.buffer[index];
            self.len -= 1;
            if (index < self.len) {
                self.buffer[index] = self.buffer[self.len];
            }
            self.buffer[self.len] = undefined;
            return item;
        }

        /// Resets `len` to `0`, discarding all elements.
        pub fn clear(self: *Self) void {
            assert(self.len <= capacity);
            const old_len = self.len;
            self.len = 0;
            for (self.buffer[0..old_len]) |*slot| {
                slot.* = undefined;
            }
        }
    };
}

/// Alignment-safe, bounds-checked byte-view helpers for plain-old-data (POD) types.
///
/// Rejects pointers, slices, optionals, error unions, unions, booleans, enums,
/// auto-layout structs, and types containing padding bytes.
pub const pod = struct {
    fn isPodFloatBits(bits: u16) bool {
        return bits == 16 or bits == 32 or bits == 64 or bits == 128;
    }

    fn isPackedFieldPod(comptime T: type) bool {
        return switch (@typeInfo(T)) {
            .int => |info| info.bits > 0,
            .float => |info| isPodFloatBits(info.bits),
            .@"struct" => |info| blk: {
                if (info.layout != .@"packed") break :blk false;
                if (info.backing_integer == null) break :blk false;
                inline for (info.field_types, info.field_attrs) |field_ty, attr| {
                    if (attr.@"comptime") break :blk false;
                    if (!isPackedFieldPod(field_ty)) break :blk false;
                }
                break :blk true;
            },
            else => false,
        };
    }

    /// Returns `true` if `T` is a plain-old-data type with no pointers, no padding bytes,
    /// and no invalid bit patterns.
    pub fn isPod(comptime T: type) bool {
        return switch (@typeInfo(T)) {
            .int => |info| info.bits > 0 and info.bits % 8 == 0 and @sizeOf(T) * 8 == info.bits,
            .float => |info| isPodFloatBits(info.bits) and @sizeOf(T) * 8 == info.bits,
            .array => |info| info.sentinel() == null and
                info.len > 0 and
                isPod(info.child) and
                @sizeOf(T) == info.len * @sizeOf(info.child),
            .@"struct" => |info| blk: {
                if (@sizeOf(T) == 0) break :blk false;
                if (info.layout == .@"packed") {
                    if (info.backing_integer == null) break :blk false;
                    if (@sizeOf(T) * 8 != @bitSizeOf(T)) break :blk false;
                    if (!std.meta.hasUniqueRepresentation(T)) break :blk false;
                    inline for (info.field_types, info.field_attrs) |field_ty, attr| {
                        if (attr.@"comptime") break :blk false;
                        if (!isPackedFieldPod(field_ty)) break :blk false;
                    }
                    break :blk true;
                }
                if (info.layout == .@"extern") {
                    var sum_size: usize = 0;
                    inline for (
                        info.field_names,
                        info.field_types,
                        info.field_attrs,
                    ) |name, field_ty, attr| {
                        if (attr.@"comptime") break :blk false;
                        if (!isPod(field_ty)) break :blk false;
                        if (@offsetOf(T, name) != sum_size) break :blk false;
                        sum_size += @sizeOf(field_ty);
                    }
                    break :blk sum_size == @sizeOf(T);
                }
                break :blk false;
            },
            else => false,
        };
    }

    /// Reads an integer of type `T` from `bytes` at byte `offset` using `endian` byte order.
    pub fn readInt(
        comptime T: type,
        bytes: []const u8,
        offset: usize,
        endian: std.builtin.Endian,
    ) error{OutOfBounds}!T {
        const byte_len = comptime blk: {
            const info = @typeInfo(T);
            if (info != .int or info.int.bits == 0 or info.int.bits % 8 != 0) {
                @compileError(
                    "pod.readInt requires non-zero byte-aligned int",
                );
            }
            break :blk @divExact(info.int.bits, 8);
        };

        if (offset > bytes.len or bytes.len - offset < byte_len) {
            return error.OutOfBounds;
        }
        return std.mem.readInt(T, bytes[offset..][0..byte_len], endian);
    }

    /// Writes `value` of integer type `T` into `bytes` at byte `offset` using `endian` byte order.
    pub fn writeInt(
        comptime T: type,
        bytes: []u8,
        offset: usize,
        value: T,
        endian: std.builtin.Endian,
    ) error{OutOfBounds}!void {
        const byte_len = comptime blk: {
            const info = @typeInfo(T);
            if (info != .int or info.int.bits == 0 or info.int.bits % 8 != 0) {
                @compileError(
                    "pod.writeInt requires non-zero byte-aligned int",
                );
            }
            break :blk @divExact(info.int.bits, 8);
        };

        if (offset > bytes.len or bytes.len - offset < byte_len) {
            return error.OutOfBounds;
        }
        std.mem.writeInt(T, bytes[offset..][0..byte_len], value, endian);
    }

    fn zeroPod(comptime T: type) T {
        comptime assert(isPod(T));
        return switch (@typeInfo(T)) {
            .int => 0,
            .float => 0.0,
            .array => |info| @splat(zeroPod(info.child)),
            .@"struct" => |info| blk: {
                if (info.layout == .@"packed") {
                    const Backing = info.backing_integer.?;
                    break :blk @bitCast(@as(Backing, 0));
                }
                var out: T = undefined;
                inline for (info.field_names, info.field_types) |name, field_ty| {
                    @field(out, name) = zeroPod(field_ty);
                }
                break :blk out;
            },
            else => unreachable,
        };
    }

    fn readPodValue(comptime T: type, src: *const [@sizeOf(T)]u8) T {
        comptime assert(isPod(T));
        return switch (@typeInfo(T)) {
            .int => std.mem.readInt(T, src, native_endian),
            .float => |info| blk: {
                const Bits = @Int(.unsigned, info.bits);
                break :blk @bitCast(std.mem.readInt(Bits, src, native_endian));
            },
            .array => |info| blk: {
                if (info.child == u8) {
                    var out: T = undefined;
                    @memcpy(&out, src);
                    break :blk out;
                }
                var out: T = comptime zeroPod(T);
                const elem_size = @sizeOf(info.child);
                for (&out, 0..) |*elem, i| {
                    elem.* = readPodValue(info.child, src[i * elem_size ..][0..elem_size]);
                }
                break :blk out;
            },
            .@"struct" => |info| blk: {
                if (info.layout == .@"packed") {
                    const Backing = info.backing_integer.?;
                    break :blk @bitCast(std.mem.readInt(Backing, src, native_endian));
                }
                var out: T = comptime zeroPod(T);
                inline for (info.field_names, info.field_types) |name, field_ty| {
                    const field_off = @offsetOf(T, name);
                    @field(out, name) = readPodValue(
                        field_ty,
                        src[field_off..][0..@sizeOf(field_ty)],
                    );
                }
                break :blk out;
            },
            else => unreachable,
        };
    }

    fn writePodValue(comptime T: type, dst: *[@sizeOf(T)]u8, value: T) void {
        comptime assert(isPod(T));
        switch (@typeInfo(T)) {
            .int => std.mem.writeInt(T, dst, value, native_endian),
            .float => |info| {
                const Bits = @Int(.unsigned, info.bits);
                std.mem.writeInt(Bits, dst, @as(Bits, @bitCast(value)), native_endian);
            },
            .array => |info| {
                if (info.child == u8) {
                    @memcpy(dst, &value);
                    return;
                }
                const elem_size = @sizeOf(info.child);
                for (value, 0..) |elem, i| {
                    writePodValue(info.child, dst[i * elem_size ..][0..elem_size], elem);
                }
            },
            .@"struct" => |info| {
                if (info.layout == .@"packed") {
                    const Backing = info.backing_integer.?;
                    std.mem.writeInt(Backing, dst, @as(Backing, @bitCast(value)), native_endian);
                    return;
                }
                inline for (info.field_names, info.field_types) |name, field_ty| {
                    const field_off = @offsetOf(T, name);
                    writePodValue(
                        field_ty,
                        dst[field_off..][0..@sizeOf(field_ty)],
                        @field(value, name),
                    );
                }
            },
            else => unreachable,
        }
    }

    /// Reads a POD value or struct `T` from `bytes` at `offset` in native memory layout
    /// without alignment requirements or `@ptrCast`.
    pub fn readStruct(comptime T: type, bytes: []const u8, offset: usize) error{OutOfBounds}!T {
        comptime {
            if (!isPod(T)) {
                @compileError("pod.readStruct requires a POD type with unique representation");
            }
        }
        if (offset > bytes.len or bytes.len - offset < @sizeOf(T)) {
            return error.OutOfBounds;
        }
        return readPodValue(T, bytes[offset..][0..@sizeOf(T)]);
    }

    /// Writes a POD value or struct `value` of type `T` into `bytes` at `offset` in native
    /// memory layout without alignment requirements or `@ptrCast`.
    pub fn writeStruct(
        comptime T: type,
        bytes: []u8,
        offset: usize,
        value: T,
    ) error{OutOfBounds}!void {
        comptime {
            if (!isPod(T)) {
                @compileError("pod.writeStruct requires a POD type with unique representation");
            }
        }
        if (offset > bytes.len or bytes.len - offset < @sizeOf(T)) {
            return error.OutOfBounds;
        }
        writePodValue(T, bytes[offset..][0..@sizeOf(T)], value);
    }
};

/// Splits mutable `slice` into two disjoint slices `[0..mid]` and `[mid..]` at `mid`.
///
/// Returns `error.OutOfBounds` if `mid > slice.len`.
pub fn splitAt(
    comptime T: type,
    slice: []T,
    mid: usize,
) error{OutOfBounds}!struct { left: []T, right: []T } {
    if (mid > slice.len) return error.OutOfBounds;
    return .{
        .left = slice[0..mid],
        .right = slice[mid..],
    };
}

/// Splits constant `slice` into two disjoint slices `[0..mid]` and `[mid..]` at `mid`.
///
/// Returns `error.OutOfBounds` if `mid > slice.len`.
pub fn splitAtConst(
    comptime T: type,
    slice: []const T,
    mid: usize,
) error{OutOfBounds}!struct { left: []const T, right: []const T } {
    if (mid > slice.len) return error.OutOfBounds;
    return .{
        .left = slice[0..mid],
        .right = slice[mid..],
    };
}

test "Pool insert, get, getMut, remove, PoolFull, and ABA protection" {
    // Verify basic lifecycle, capacity exhaustion, stale handle rejection, and slot reuse.
    const Item = struct { id: u32, weight: u64 };
    const ItemPool = Pool(Item, 2);
    comptime assert(ItemPool.Handle != Pool(Item, 4).Handle);

    var pool = ItemPool.init();
    try std.testing.expectEqual(@as(usize, 0), pool.len());
    try std.testing.expect(pool.get(ItemPool.Handle.invalid) == null);
    try std.testing.expect(!pool.remove(ItemPool.Handle.invalid));

    const h1 = try pool.insert(.{ .id = 1, .weight = 10 });
    const h2 = try pool.insert(.{ .id = 2, .weight = 20 });
    try std.testing.expectEqual(@as(usize, 2), pool.len());
    try std.testing.expectError(error.PoolFull, pool.insert(.{ .id = 3, .weight = 30 }));

    const p1 = pool.getMut(h1).?;
    p1.weight += 5;
    try std.testing.expectEqual(@as(u64, 15), pool.get(h1).?.weight);

    try std.testing.expect(pool.remove(h1));
    try std.testing.expect(!pool.remove(h1));
    try std.testing.expect(pool.get(h1) == null);
    try std.testing.expect(pool.getMut(h1) == null);
    try std.testing.expectEqual(@as(usize, 1), pool.len());

    const h3 = try pool.insert(.{ .id = 3, .weight = 99 });
    try std.testing.expectEqual(h1.index, h3.index);
    try std.testing.expect(h3.generation != h1.generation);
    try std.testing.expect(pool.get(h1) == null);
    try std.testing.expectEqual(@as(u64, 99), pool.get(h3).?.weight);
    try std.testing.expectEqual(@as(u64, 20), pool.get(h2).?.weight);

    const out_of_range: ItemPool.Handle = .{ .index = 99, .generation = 1 };
    try std.testing.expect(pool.get(out_of_range) == null);
    try std.testing.expect(!pool.remove(out_of_range));
}

test "Pool retires slot at maxInt(u32) generation without wrapping" {
    // Verify that exhausting u32 generations retires the slot rather than wrapping to 0 or 1.
    var pool = Pool(u32, 1).init();
    const h0 = try pool.insert(1);
    try std.testing.expect(pool.remove(h0));

    // Simulate reaching the final valid u32 generation on the free-list slot.
    pool.slots[h0.index].generation = std.math.maxInt(u32);

    const h = try pool.insert(42);
    try std.testing.expectEqual(std.math.maxInt(u32), h.generation);
    try std.testing.expect(pool.remove(h));
    try std.testing.expectEqual(@as(usize, 0), pool.len());
    try std.testing.expect(pool.get(h) == null);
    try std.testing.expectError(error.PoolFull, pool.insert(99));
}

test "OutSlice append, appendSlice, written, remaining, reset, and NoSpaceLeft" {
    // Verify bounded appends, overflow-safe slice checks, mutable access, and reset.
    var buf: [5]u8 = @splat(0);
    var out = OutSlice(u8).init(&buf);

    try std.testing.expectEqual(@as(usize, 5), out.remaining());
    try out.append('a');
    try out.appendSlice("bc");
    try std.testing.expectEqual(@as(usize, 2), out.remaining());
    try std.testing.expectEqualSlices(u8, "abc", out.written());

    try std.testing.expectError(error.NoSpaceLeft, out.appendSlice("def"));
    try std.testing.expectEqualSlices(u8, "abc", out.written());

    out.writtenMut()[0] = 'A';
    try out.appendSlice("de");
    try std.testing.expectEqual(@as(usize, 0), out.remaining());
    try std.testing.expectEqualSlices(u8, "Abcde", out.written());
    try std.testing.expectError(error.NoSpaceLeft, out.append('f'));

    out.reset();
    try std.testing.expectEqual(@as(usize, 5), out.remaining());
    try std.testing.expectEqual(@as(usize, 0), out.written().len);
}

test "pod isPod, readInt/writeInt, and readStruct/writeStruct" {
    // Verify POD validation, bounds checks including usize overflow offsets, and struct roundtrips.
    const Header = extern struct {
        magic: u32,
        flags: u16,
        version: u8,
        reserved: u8,
    };
    const Padded = extern struct {
        a: u8,
        b: u32,
    };
    const AutoStruct = struct {
        a: u32,
        b: u32,
    };
    const PackedFlags = packed struct(u16) {
        kind: u4,
        count: u12,
    };
    const OddPacked = packed struct {
        a: u3,
        b: u4,
    };
    const Color = enum(u8) { red = 0, blue = 1 };

    comptime {
        assert(pod.isPod(u8));
        assert(pod.isPod(u32));
        assert(pod.isPod(i64));
        assert(pod.isPod(f32));
        assert(pod.isPod(f64));
        assert(pod.isPod([4]u16));
        assert(pod.isPod(Header));
        assert(pod.isPod(PackedFlags));

        assert(!pod.isPod(*u8));
        assert(!pod.isPod([]const u8));
        assert(!pod.isPod(?u32));
        assert(!pod.isPod(bool));
        assert(!pod.isPod(Color));
        assert(!pod.isPod(u24));
        assert(!pod.isPod(Padded));
        assert(!pod.isPod(AutoStruct));
        assert(!pod.isPod(OddPacked));
        assert(!pod.isPod([0]u8));
    }

    var buf: [24]u8 = @splat(0);
    try pod.writeInt(u32, &buf, 1, 0x12345678, .big);
    try std.testing.expectEqual(@as(u32, 0x12345678), try pod.readInt(u32, &buf, 1, .big));
    try std.testing.expectEqual(@as(u32, 0x78563412), try pod.readInt(u32, &buf, 1, .little));

    try std.testing.expectError(error.OutOfBounds, pod.readInt(u32, &buf, 21, .little));
    try std.testing.expectError(error.OutOfBounds, pod.writeInt(u32, &buf, 21, 1, .little));
    const max_u = std.math.maxInt(usize);
    try std.testing.expectError(error.OutOfBounds, pod.readInt(u32, &buf, max_u, .little));
    try std.testing.expectError(error.OutOfBounds, pod.readInt(u32, &buf, max_u - 1, .little));

    const hdr: Header = .{
        .magic = 0x5a455354,
        .flags = 0x1234,
        .version = 3,
        .reserved = 0,
    };
    try pod.writeStruct(Header, &buf, 3, hdr);
    const decoded_hdr = try pod.readStruct(Header, &buf, 3);
    try std.testing.expectEqual(hdr, decoded_hdr);

    const pflags: PackedFlags = .{ .kind = 9, .count = 1234 };
    try pod.writeStruct(PackedFlags, &buf, 11, pflags);
    try std.testing.expectEqual(pflags, try pod.readStruct(PackedFlags, &buf, 11));

    const Outer = extern struct {
        tag: [4]u8,
        hdr: Header,
        val: f32,
    };
    comptime assert(pod.isPod(Outer));
    comptime assert(pod.isPod([2]Header));
    const outer: Outer = .{ .tag = "ZEST".*, .hdr = hdr, .val = 3.25 };
    try pod.writeStruct(Outer, &buf, 2, outer);
    try std.testing.expectEqual(outer, try pod.readStruct(Outer, &buf, 2));

    try std.testing.expectError(error.OutOfBounds, pod.readStruct(Header, &buf, 17));
    try std.testing.expectError(error.OutOfBounds, pod.writeStruct(Header, &buf, 17, hdr));
    try std.testing.expectError(error.OutOfBounds, pod.readStruct(Header, &buf, max_u - 2));
}

test "splitAt and splitAtConst" {
    // Verify disjoint splitting at boundaries, middle, and OutOfBounds handling.
    var data = [_]u8{ 10, 20, 30, 40, 50 };

    const mid = try splitAt(u8, &data, 2);
    try std.testing.expectEqualSlices(u8, &.{ 10, 20 }, mid.left);
    try std.testing.expectEqualSlices(u8, &.{ 30, 40, 50 }, mid.right);
    mid.left[0] = 11;
    mid.right[0] = 31;

    const at_zero = try splitAtConst(u8, &data, 0);
    try std.testing.expectEqual(@as(usize, 0), at_zero.left.len);
    try std.testing.expectEqualSlices(u8, &.{ 11, 20, 31, 40, 50 }, at_zero.right);

    const at_end = try splitAtConst(u8, &data, data.len);
    try std.testing.expectEqual(@as(usize, 5), at_end.left.len);
    try std.testing.expectEqual(@as(usize, 0), at_end.right.len);

    try std.testing.expectError(error.OutOfBounds, splitAt(u8, &data, data.len + 1));
    try std.testing.expectError(error.OutOfBounds, splitAtConst(u8, &data, data.len + 1));
}

test "BoundedArray init, append, appendAssumeCapacity, appendSlice, get, set, pop, remove, and clear" {
    // Verify capacity invariants, overflow rejection, element mutation, removals, and zero-capacity.
    const BA = BoundedArray(u32, 4);
    comptime assert(BA.Capacity == 4);

    var ba = BA.init();
    try std.testing.expectEqual(@as(usize, 0), ba.constSlice().len);
    try std.testing.expect(ba.pop() == null);

    try ba.append(10);
    ba.appendAssumeCapacity(20);
    try ba.appendSlice(&.{ 30, 40 });
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30, 40 }, ba.constSlice());
    try std.testing.expectError(error.Overflow, ba.append(50));
    try std.testing.expectError(error.Overflow, ba.appendSlice(&.{50}));
    try ba.appendSlice(&.{});

    try std.testing.expectEqual(@as(u32, 20), ba.get(1));
    ba.set(1, 25);
    ba.slice()[2] = 35;
    try std.testing.expectEqualSlices(u32, &.{ 10, 25, 35, 40 }, ba.constSlice());

    try std.testing.expectEqual(@as(?u32, 40), ba.pop());
    try std.testing.expectEqualSlices(u32, &.{ 10, 25, 35 }, ba.constSlice());

    try std.testing.expectEqual(@as(u32, 10), ba.swapRemove(0));
    try std.testing.expectEqualSlices(u32, &.{ 35, 25 }, ba.constSlice());

    try std.testing.expectEqual(@as(u32, 35), ba.orderedRemove(0));
    try std.testing.expectEqualSlices(u32, &.{25}, ba.constSlice());
    try std.testing.expectEqual(@as(u32, 25), ba.orderedRemove(0));
    try std.testing.expectEqual(@as(usize, 0), ba.constSlice().len);

    try ba.append(99);
    ba.clear();
    try std.testing.expectEqual(@as(usize, 0), ba.constSlice().len);
    try std.testing.expect(ba.pop() == null);

    var zero = BoundedArray(u8, 0){};
    try std.testing.expectEqual(@as(usize, 0), zero.slice().len);
    try std.testing.expect(zero.pop() == null);
    try zero.appendSlice(&.{});
    try std.testing.expectError(error.Overflow, zero.append(1));
}

fn isStdZestBoxType(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct" or !@hasDecl(T, "Child")) return false;
    if (@TypeOf(T.Child) != type) return false;
    return T == Box(T.Child);
}

fn isStdZestRcType(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct" or !@hasDecl(T, "Child")) return false;
    if (@TypeOf(T.Child) != type) return false;
    return T == Rc(T.Child);
}

fn isStdZestWeakType(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct" or !@hasDecl(T, "Child")) return false;
    if (@TypeOf(T.Child) != type) return false;
    return T == Weak(T.Child);
}

fn isStdZestCellType(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct" or !@hasDecl(T, "__zest_is_cell") or !@hasDecl(T, "Child")) return false;
    if (@TypeOf(T.Child) != type) return false;
    return T == Cell(T.Child);
}

fn isStdZestRefCellType(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct" or !@hasDecl(T, "__zest_is_refcell") or !@hasDecl(T, "Child")) return false;
    if (@TypeOf(T.Child) != type) return false;
    return T == RefCell(T.Child);
}

fn isStdZestRefCellGuardType(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct" or !@hasDecl(T, "__zest_is_refcell_guard") or !@hasDecl(T, "Child")) return false;
    if (@TypeOf(T.Child) != type) return false;
    return T == RefCell(T.Child).Ref or T == RefCell(T.Child).RefMut;
}

fn isStdZestNonValueStruct(comptime T: type) bool {
    if (T == Scope or T == TaskGroup or T == std.Io.Group or
        T == SimIo or T == Uring or T == Uring.ProvidedPacket or
        T == std.mem.Allocator or T == std.Io or T == std.Io.Writer or
        T == std.Io.Reader or T == std.heap.FixedBufferAllocator or
        T == std.heap.ArenaAllocator or T == std.heap.SafeAllocator or
        T == std.Io.Writer.Allocating)
    {
        return true;
    }
    if (isStdZestRefCellType(T) or isStdZestRefCellGuardType(T)) return true;
    if (@hasDecl(T, "Capacity") and @hasField(T, "buffer") and @hasField(T, "len")) {
        const buf_info = @typeInfo(@FieldType(T, "buffer"));
        if (buf_info == .array and T == BoundedArray(buf_info.array.child, T.Capacity)) return true;
    }
    if (@hasDecl(T, "Handle") and @hasField(T, "slots") and @hasField(T, "next_fresh")) {
        const slots_info = @typeInfo(@FieldType(T, "slots"));
        if (slots_info == .array and @hasDecl(T.Handle, "Value") and @hasDecl(T.Handle, "pool_capacity")) {
            if (T == Pool(T.Handle.Value, T.Handle.pool_capacity)) return true;
        }
    }
    if (@hasField(T, "raw") and @hasField(T, "value")) {
        if (T == Mutex(@FieldType(T, "value"))) return true;
    }
    if (@hasDecl(T, "Result") and @TypeOf(T.Result) == type) {
        if (T == Future(T.Result) or T == std.Io.Future(T.Result)) return true;
    }
    return false;
}

fn validateCellPayload(comptime T: type) void {
    comptime {
        switch (@typeInfo(T)) {
            .int, .float, .bool, .@"enum", .error_set, .void => {},
            .optional => |opt| validateCellPayload(opt.child),
            .error_union => |eu| validateCellPayload(eu.payload),
            .array => |arr| validateCellPayload(arr.child),
            .vector => |vec| validateCellPayload(vec.child),
            .@"struct" => |info| {
                if (isInterfaceType(T)) {
                    @compileError("std.zest.Cell: requires a copyable pure Value type, cannot store interface '" ++ @typeName(T) ++ "'");
                }
                if (typeRequiresOwnedDeinit(T) or isStdZestNonValueStruct(T)) {
                    @compileError("std.zest.Cell: requires a copyable pure Value type, cannot store non-Value/Owner type '" ++ @typeName(T) ++ "'");
                }
                for (info.field_types, info.field_attrs) |fty, attr| {
                    if (!attr.@"comptime") validateCellPayload(fty);
                }
            },
            .@"union" => |info| {
                if (info.layout != .@"packed" and info.tag_type == null) {
                    @compileError("std.zest.Cell: cannot store untagged union '" ++ @typeName(T) ++ "'");
                }
                for (info.field_types) |fty| {
                    validateCellPayload(fty);
                }
            },
            else => {
                @compileError("std.zest.Cell: requires a copyable pure Value type (no pointers, slices, interfaces, or Owners), found '" ++ @typeName(T) ++ "'");
            },
        }
    }
}

fn isStdZestOwnedSliceType(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct" or !@hasDecl(T, "Child")) return false;
    if (@TypeOf(T.Child) != type) return false;
    return T == OwnedSlice(T.Child);
}

fn isStdZestSlotMapType(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct" or !@hasDecl(T, "Child")) return false;
    if (@TypeOf(T.Child) != type) return false;
    return T == SlotMap(T.Child);
}

fn isStdZestArenaType(comptime T: type) bool {
    return T == Arena;
}

fn isStdArrayListUnmanaged(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct") return false;
    if (!@hasDecl(T, "Slice") or !@hasField(T, "items") or !@hasField(T, "capacity")) return false;
    const slice_info = @typeInfo(T.Slice);
    if (slice_info != .pointer or slice_info.pointer.size != .slice) return false;
    const Elem = slice_info.pointer.child;
    const align_bytes = slice_info.pointer.attrs.@"align" orelse @alignOf(Elem);
    const a = std.mem.Alignment.fromByteUnits(align_bytes);
    return T == std.array_list.Aligned(Elem, null) or T == std.array_list.Aligned(Elem, a);
}

fn isStdArrayListManaged(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct") return false;
    if (!@hasDecl(T, "Slice") or !@hasField(T, "items") or !@hasField(T, "capacity") or !@hasField(T, "allocator")) return false;
    const slice_info = @typeInfo(T.Slice);
    if (slice_info != .pointer or slice_info.pointer.size != .slice) return false;
    const Elem = slice_info.pointer.child;
    const align_bytes = slice_info.pointer.attrs.@"align" orelse @alignOf(Elem);
    const a = std.mem.Alignment.fromByteUnits(align_bytes);
    return T == std.array_list.AlignedManaged(Elem, null) or T == std.array_list.AlignedManaged(Elem, a);
}

fn isStdHashMapManaged(comptime T: type) bool {
    return @typeInfo(T) == .@"struct" and
        @hasDecl(T, "KV") and
        @hasDecl(T, "Unmanaged") and
        @hasField(T, "unmanaged") and
        @hasField(T, "allocator") and
        @hasDecl(T, "valueIterator") and
        @hasDecl(T, "deinit");
}

fn isStdHashMapUnmanaged(comptime T: type) bool {
    return @typeInfo(T) == .@"struct" and
        @hasDecl(T, "KV") and
        @hasField(T, "metadata") and
        @hasField(T, "size") and
        @hasField(T, "available") and
        @hasDecl(T, "valueIterator") and
        @hasDecl(T, "deinit");
}

fn isStdArrayHashMapUnmanaged(comptime T: type) bool {
    return @typeInfo(T) == .@"struct" and
        @hasDecl(T, "KV") and
        @hasField(T, "entries") and
        @hasField(T, "index_header") and
        @hasDecl(T, "values") and
        @hasDecl(T, "deinit");
}

fn isStdHashMapLike(comptime T: type) bool {
    return isStdHashMapManaged(T) or isStdHashMapUnmanaged(T) or isStdArrayHashMapUnmanaged(T);
}

/// Returns `true` at comptime if values of type `T` own heap resources that must be
/// destroyed via `deinitOwned(T, ptr, alloc)` rather than silently dropped.
///
/// Why: Enables zero-overhead comptime elision of element cleanup loops on plain `Value`
/// types (`Box(u64)`, `OwnedSlice(u8)`, `ArrayList(i32)`) while guaranteeing recursive
/// destruction of owned payloads (`Box`, `OwnedSlice`, `ArrayList`, `HashMap`, or structs/
/// unions/optionals/arrays containing them).
///
/// How: Terminates immediately with `true` on owning heap handles (`Box`, `OwnedSlice`,
/// `ArrayList`, `HashMap`) without recursing into their element types, so self-referential
/// recursive structs like `const Node = struct { val: i32, next: ?Box(Node) };` never
/// trigger a comptime dependency cycle.
pub fn typeRequiresOwnedDeinit(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .optional => |opt| typeRequiresOwnedDeinit(opt.child),
        .error_union => |eu| typeRequiresOwnedDeinit(eu.payload),
        .array => |arr| arr.len > 0 and typeRequiresOwnedDeinit(arr.child),
        .@"struct" => |info| blk: {
            if (info.layout == .@"packed") break :blk false;
            if (isStdZestBoxType(T) or
                isStdZestRcType(T) or
                isStdZestWeakType(T) or
                isStdZestOwnedSliceType(T) or
                isStdZestSlotMapType(T) or
                isStdZestArenaType(T) or
                isStdArrayListUnmanaged(T) or
                isStdArrayListManaged(T) or
                isStdHashMapLike(T))
            {
                break :blk true;
            }
            if (isStdZestRefCellType(T)) {
                break :blk typeRequiresOwnedDeinit(T.Child);
            }
            if (isStdZestCellType(T)) {
                break :blk false;
            }
            inline for (info.field_types, info.field_attrs) |fty, attr| {
                if (!attr.@"comptime" and typeRequiresOwnedDeinit(fty)) break :blk true;
            }
            break :blk false;
        },
        .@"union" => |info| blk: {
            if (info.layout == .@"packed" or info.tag_type == null) break :blk false;
            inline for (info.field_types) |fty| {
                if (typeRequiresOwnedDeinit(fty)) break :blk true;
            }
            break :blk false;
        },
        else => false,
    };
}

/// Recursively destroys any heap-owned resources inside `ptr.*` using `alloc`.
///
/// Why: Provides a uniform, zero-leak teardown primitive used by `Box(T).deinit`,
/// `OwnedSlice(T).deinit`, `deinitOwnedList`, and `deinitOwnedMap` so arbitrarily nested
/// and self-referential `Owner` types (such as `Box(Node)`, `ArrayList(Box(OwnedSlice(u8)))`,
/// `ArrayList(anyerror!Box(u32))`, and `AutoHashMapUnmanaged(u64, Box(Node))`) never leak memory.
///
/// How: Specializes completely at comptime. Plain `Value` types compile to an empty no-op.
/// Trusted standard containers (`Box`, `OwnedSlice`, `ArrayList`, `HashMap`/`ArrayHashMap`)
/// recursively destroy their owned elements before freeing their own storage; user structs
/// and tagged unions always recurse into their owned fields / active payloads directly rather
/// than trusting arbitrary user `deinit` methods (which could be no-ops or have mismatched args).
pub fn deinitOwned(comptime T: type, ptr: *T, alloc: std.mem.Allocator) void {
    if (comptime !typeRequiresOwnedDeinit(T)) return;
    switch (@typeInfo(T)) {
        .optional => |opt| {
            if (ptr.*) |*inner| {
                deinitOwned(opt.child, inner, alloc);
                ptr.* = null;
            }
        },
        .error_union => |eu| {
            if (ptr.*) |*inner| {
                deinitOwned(eu.payload, inner, alloc);
            } else |_| {}
        },
        .array => |arr| {
            for (ptr) |*elem| {
                deinitOwned(arr.child, elem, alloc);
            }
        },
        .@"struct" => |info| {
            if (comptime isStdZestBoxType(T) or isStdZestRcType(T) or isStdZestWeakType(T) or isStdZestRefCellType(T) or isStdZestOwnedSliceType(T) or isStdZestSlotMapType(T)) {
                ptr.deinit(alloc);
                return;
            }
            if (comptime isStdZestArenaType(T)) {
                ptr.deinit();
                return;
            }
            if (comptime isStdArrayListUnmanaged(T) or isStdArrayListManaged(T)) {
                deinitOwnedList(ptr, alloc);
                return;
            }
            if (comptime isStdHashMapLike(T)) {
                deinitOwnedMap(ptr, alloc);
                return;
            }
            inline for (info.field_names, info.field_types, info.field_attrs) |fname, fty, attr| {
                if (!attr.@"comptime") {
                    deinitOwned(fty, &@field(ptr.*, fname), alloc);
                }
            }
        },
        .@"union" => |info| {
            if (comptime info.tag_type != null) {
                switch (ptr.*) {
                    inline else => |*payload| {
                        deinitOwned(@TypeOf(payload.*), payload, alloc);
                    },
                }
            }
        },
        else => {},
    }
}

/// Replaces `dest.*` with `value` in place and returns the previous value.
///
/// Why: In Core Zest, directly assigning `slot.* = new_owner` through a borrowed pointer
/// (`Box.getMut()`, `&list.items[i]`, `map.getPtr(k).?`, or `node.next`) would silently
/// clobber and leak the previous `Owner`. `replace` atomically swaps in `value` and returns
/// the previous value as a tracked `Owner` so the caller must consume or destroy it.
pub fn replace(
    dest: anytype,
    value: @typeInfo(@TypeOf(dest)).pointer.child,
) @typeInfo(@TypeOf(dest)).pointer.child {
    const PtrInfo = @typeInfo(@TypeOf(dest));
    comptime {
        if (PtrInfo != .pointer or PtrInfo.pointer.size != .one or PtrInfo.pointer.attrs.@"const") {
            @compileError("std.zest.replace expects a mutable single-item pointer *T");
        }
    }
    const prev = dest.*;
    dest.* = value;
    return prev;
}

/// Destroys every owned element stored in `list` using `alloc`, then frees `list`'s
/// backing storage.
///
/// Why: Zig's `std.ArrayList.deinit` only frees the outer slice buffer and leaks
/// heap-owning elements. Core Zest requires Owner-element `ArrayList`s to be torn down
/// via `deinitOwnedList` so every element is recursively destroyed without leaks.
pub fn deinitOwnedList(list: anytype, alloc: std.mem.Allocator) void {
    const PtrInfo = @typeInfo(@TypeOf(list));
    comptime {
        if (PtrInfo != .pointer or PtrInfo.pointer.size != .one or PtrInfo.pointer.attrs.@"const") {
            @compileError("std.zest.deinitOwnedList expects a mutable single-item pointer *std.ArrayList(T)");
        }
    }
    const List = PtrInfo.pointer.child;
    comptime {
        if (!isStdArrayListUnmanaged(List) and !isStdArrayListManaged(List)) {
            @compileError("std.zest.deinitOwnedList expects *std.ArrayList(T)");
        }
    }
    const Elem = @typeInfo(List.Slice).pointer.child;
    if (comptime typeRequiresOwnedDeinit(Elem)) {
        for (list.items) |*elem| {
            deinitOwned(Elem, elem, alloc);
        }
    }
    if (comptime isStdArrayListManaged(List)) {
        list.deinit();
    } else {
        list.deinit(alloc);
    }
}

/// Destroys every owned element stored in `list` using `alloc` and resets `list.items.len`
/// to `0` while retaining allocated capacity for reuse.
pub fn clearOwnedList(list: anytype, alloc: std.mem.Allocator) void {
    const PtrInfo = @typeInfo(@TypeOf(list));
    comptime {
        if (PtrInfo != .pointer or PtrInfo.pointer.size != .one or PtrInfo.pointer.attrs.@"const") {
            @compileError("std.zest.clearOwnedList expects a mutable single-item pointer *std.ArrayList(T)");
        }
    }
    const List = PtrInfo.pointer.child;
    comptime {
        if (!isStdArrayListUnmanaged(List) and !isStdArrayListManaged(List)) {
            @compileError("std.zest.clearOwnedList expects *std.ArrayList(T)");
        }
    }
    const Elem = @typeInfo(List.Slice).pointer.child;
    if (comptime typeRequiresOwnedDeinit(Elem)) {
        for (list.items) |*elem| {
            deinitOwned(Elem, elem, alloc);
        }
    }
    list.clearRetainingCapacity();
}

/// Destroys every owned value stored in `map` using `alloc`, then frees `map`'s backing
/// hash table storage.
///
/// Why: Zig's `HashMap.deinit` and `ArrayHashMap.deinit` only free the table arrays and
/// leak heap-owning values. Core Zest requires Owner-value maps to be torn down via
/// `deinitOwnedMap` so every value is recursively destroyed without leaks.
pub fn deinitOwnedMap(map: anytype, alloc: std.mem.Allocator) void {
    const PtrInfo = @typeInfo(@TypeOf(map));
    comptime {
        if (PtrInfo != .pointer or PtrInfo.pointer.size != .one or PtrInfo.pointer.attrs.@"const") {
            @compileError("std.zest.deinitOwnedMap expects a mutable single-item pointer to a std HashMap/ArrayHashMap");
        }
    }
    const Map = PtrInfo.pointer.child;
    comptime {
        if (!isStdHashMapLike(Map)) {
            @compileError("std.zest.deinitOwnedMap expects a pointer to a std HashMap or ArrayHashMap");
        }
    }
    const Val = @FieldType(Map.KV, "value");
    if (comptime typeRequiresOwnedDeinit(Val)) {
        if (comptime isStdArrayHashMapUnmanaged(Map)) {
            for (map.values()) |*v| {
                deinitOwned(Val, v, alloc);
            }
        } else {
            var it = map.valueIterator();
            while (it.next()) |v| {
                deinitOwned(Val, v, alloc);
            }
        }
    }
    if (comptime isStdHashMapManaged(Map)) {
        map.deinit();
    } else {
        map.deinit(alloc);
    }
}

/// Destroys every owned value stored in `map` using `alloc` and clears all entries while
/// retaining backing capacity for reuse.
pub fn clearOwnedMap(map: anytype, alloc: std.mem.Allocator) void {
    const PtrInfo = @typeInfo(@TypeOf(map));
    comptime {
        if (PtrInfo != .pointer or PtrInfo.pointer.size != .one or PtrInfo.pointer.attrs.@"const") {
            @compileError("std.zest.clearOwnedMap expects a mutable single-item pointer to a std HashMap/ArrayHashMap");
        }
    }
    const Map = PtrInfo.pointer.child;
    comptime {
        if (!isStdHashMapLike(Map)) {
            @compileError("std.zest.clearOwnedMap expects a pointer to a std HashMap or ArrayHashMap");
        }
    }
    const Val = @FieldType(Map.KV, "value");
    if (comptime typeRequiresOwnedDeinit(Val)) {
        if (comptime isStdArrayHashMapUnmanaged(Map)) {
            for (map.values()) |*v| {
                deinitOwned(Val, v, alloc);
            }
        } else {
            var it = map.valueIterator();
            while (it.next()) |v| {
                deinitOwned(Val, v, alloc);
            }
        }
    }
    map.clearRetainingCapacity();
}

/// Single-item affine owning heap pointer for Core Zest (`Owner` universe).
///
/// Why: Provides a safe, zero-overhead, leak-proof heap allocation primitive equivalent
/// to Rust's `Box<T>` / C++'s `std::unique_ptr<T>`. Supports both `Value` payloads and
/// nested/recursive `Owner` payloads (such as `const Node = struct { val: i32, next: ?Box(Node) };`).
///
/// How: Stores `ptr: ?*T` (same size and alignment as `*T` via null-pointer optimization).
/// Always initialized via `init` (never `undefined`), clears `self.ptr = null` on `deinit`
/// and `intoInner` so misuse from unsafe `.zig` panics deterministically instead of
/// double-freeing, and lazily inspects `T` inside methods so recursive structs never hit
/// comptime dependency loops.
pub fn Box(comptime T: type) type {
    if (@hasDecl(T, "__zest_is_interface")) {
        return struct {
            const Self = @This();
            const is_mut = T.__zest_is_mut;
            const ViewSelf = if (is_mut) *Self else *const Self;

            /// Interface type owned on the heap by this `Box`.
            pub const Child = T;

            const BoxVTable = struct {
                iface_vtable: *const T.VTable,
                destroy: *const fn (*anyopaque, std.mem.Allocator) void,
            };

            ptr: ?*anyopaque,
            vtable: *const BoxVTable,

            /// Validates at comptime that `Concrete` satisfies interface `T` and conforms
            /// to `Box(T)`'s 1-arg ownership teardown contract (`fn deinit(Self) void` for
            /// heap-owning types except `std.zest.Arena`; optional 1-arg `deinit` for plain
            /// `Value` types; allocator-taking `deinit` is always rejected).
            fn validateBoxedConcrete(comptime Concrete: type) void {
                comptime {
                    T.assertImpl(Concrete);
                    const cinfo = @typeInfo(Concrete);
                    const is_container = cinfo == .@"struct" or cinfo == .@"union" or cinfo == .@"enum" or cinfo == .@"opaque";
                    const needs_deinit = typeRequiresOwnedDeinit(Concrete);
                    if (needs_deinit) {
                        if (!is_container) {
                            @compileError("std.zest.Box(" ++ @typeName(T) ++ "): non-container type '" ++ @typeName(Concrete) ++ "' owns heap resources and cannot define a 1-arg 'deinit' method");
                        }
                        if (!@hasDecl(Concrete, "deinit")) {
                            @compileError("std.zest.Box(" ++ @typeName(T) ++ "): concrete type '" ++ @typeName(Concrete) ++ "' owns heap resources but has no 1-arg consuming 'fn deinit(Self) void'");
                        }
                        const deinit_info = @typeInfo(@TypeOf(@field(Concrete, "deinit")));
                        if (deinit_info != .@"fn") {
                            @compileError("std.zest.Box(" ++ @typeName(T) ++ "): concrete type '" ++ @typeName(Concrete) ++ "' decl 'deinit' must be 'fn (Self) void'");
                        }
                        const fn_info = deinit_info.@"fn";
                        const allow_ptr_deinit = Concrete == Arena;
                        const valid_param = fn_info.param_types.len == 1 and
                            (fn_info.param_types[0] == Concrete or (allow_ptr_deinit and fn_info.param_types[0] == *Concrete));
                        if (!valid_param or fn_info.return_type != void) {
                            @compileError("std.zest.Box(" ++ @typeName(T) ++ "): concrete type '" ++ @typeName(Concrete) ++ "' owns heap resources and must define a consuming 1-arg 'fn deinit(Self) void' (pointer-taking 'fn (*Self) void' and allocator-taking 'deinit' are rejected)");
                        }
                    } else if (is_container and @hasDecl(Concrete, "deinit")) {
                        const deinit_info = @typeInfo(@TypeOf(@field(Concrete, "deinit")));
                        if (deinit_info != .@"fn") {
                            @compileError("std.zest.Box(" ++ @typeName(T) ++ "): concrete type '" ++ @typeName(Concrete) ++ "' decl 'deinit' must be 'fn (*Self) void' or 'fn (Self) void'");
                        }
                        const fn_info = deinit_info.@"fn";
                        if (fn_info.param_types.len != 1 or
                            (fn_info.param_types[0] != *Concrete and fn_info.param_types[0] != Concrete) or
                            fn_info.return_type != void)
                        {
                            @compileError("std.zest.Box(" ++ @typeName(T) ++ "): concrete type '" ++ @typeName(Concrete) ++ "' has unsupported 'deinit' signature; boxed interface types must have either no 'deinit' or a 1-arg 'fn (*Self) void' / 'fn (Self) void' (allocator-taking 'deinit' cannot be boxed)");
                        }
                    }
                }
            }

            /// Returns the canonical static `.rodata` `BoxVTable` pairing `T.vtableFor(Concrete)`
            /// with the typed destructor thunk so `init` and `fromBox` share one static table.
            fn boxVTableFor(comptime Concrete: type) *const BoxVTable {
                const Holder = struct {
                    fn destroy(raw: *anyopaque, box_alloc: std.mem.Allocator) void {
                        const typed: *Concrete = @ptrCast(@alignCast(raw));
                        const cinfo = @typeInfo(Concrete);
                        if (comptime (cinfo == .@"struct" or cinfo == .@"union" or cinfo == .@"enum" or cinfo == .@"opaque") and @hasDecl(Concrete, "deinit")) {
                            const fn_info = @typeInfo(@TypeOf(@field(Concrete, "deinit"))).@"fn";
                            if (comptime fn_info.param_types[0] == Concrete) {
                                Concrete.deinit(typed.*);
                            } else {
                                typed.deinit();
                            }
                        }
                        box_alloc.destroy(typed);
                    }

                    const vtable: BoxVTable = .{
                        .iface_vtable = T.vtableFor(Concrete),
                        .destroy = &destroy,
                    };
                };
                return &Holder.vtable;
            }

            /// Allocates heap storage for concrete `value` implementing `T` using `alloc`
            /// and packs an owned 16-byte `{ ptr, vtable }` interface box.
            ///
            /// Boxed concrete types that own heap resources (`typeRequiresOwnedDeinit(Concrete)`)
            /// MUST be container types providing a consuming 1-arg `fn deinit(self: Concrete) void`
            /// (except `std.zest.Arena` whose stdlib `deinit` takes `*Arena`) so Core `.zest`
            /// statically proves every owned field is destroyed without leaking. Plain `Value`
            /// types may omit `deinit` or provide a 1-arg `fn (*Self) void` / `fn (Self) void`.
            /// Allocator-taking `deinit(self, alloc)` is always rejected at compile time.
            pub fn init(alloc: std.mem.Allocator, value: anytype) std.mem.Allocator.Error!Self {
                const Concrete = @TypeOf(value);
                comptime validateBoxedConcrete(Concrete);

                const p = try alloc.create(Concrete);
                p.* = value;
                return .{
                    .ptr = @ptrCast(p),
                    .vtable = boxVTableFor(Concrete),
                };
            }

            /// Transfers ownership of a heap-allocated `std.zest.Box(Concrete)` directly into
            /// a 16-byte `std.zest.Box(T)` with zero copies and zero heap reallocation.
            ///
            /// Why: Polymorphic factories frequently allocate `Box(Concrete)`, run fallible
            /// initialization through `box.getMut()`, and then return `Box(Iface)` without
            /// unboxing or reallocating the concrete object.
            ///
            /// How: Consumes `box` by value (enforcing Core `.zest` affine move semantics and
            /// propagating `box`'s allocator origin), validates `T.assertImpl(Concrete)` and
            /// `Box(T)`'s 1-arg `deinit` contract at comptime, and reuses the existing heap
            /// pointer paired with `boxVTableFor(Concrete)`.
            pub fn fromBox(box: anytype) Self {
                const BoxType = @TypeOf(box);
                comptime {
                    if (!isStdZestBoxType(BoxType)) {
                        @compileError("std.zest.Box(" ++ @typeName(T) ++ ").fromBox: expected concrete 'std.zest.Box(Concrete)', found '" ++ @typeName(BoxType) ++ "'");
                    }
                    if (@hasDecl(BoxType.Child, "__zest_is_interface")) {
                        @compileError("std.zest.Box(" ++ @typeName(T) ++ ").fromBox: cannot convert interface box '" ++ @typeName(BoxType) ++ "' (expected concrete 'std.zest.Box(Concrete)')");
                    }
                    validateBoxedConcrete(BoxType.Child);
                }

                const p = box.ptr orelse @panic("std.zest.Box(" ++ @typeName(T) ++ ").fromBox: empty or already-moved Box");
                return .{
                    .ptr = @ptrCast(p),
                    .vtable = boxVTableFor(BoxType.Child),
                };
            }

            /// Invokes `Concrete.deinit(self)` (if defined) and frees the boxed concrete
            /// allocation using `alloc`. Panics on double-free.
            pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
                const p = self.ptr orelse @panic("std.zest.Box: double-free");
                self.ptr = null;
                self.vtable.destroy(p, alloc);
            }

            /// Borrows a View-universe interface `T` backed by this box's heap object
            /// and canonical static VTable.
            pub fn view(self: ViewSelf) T {
                const p = self.ptr orelse @panic("std.zest.Box: use after deinit");
                return interface.make(T, p, self.vtable.iface_vtable);
            }

            /// Borrows a read-only View-universe interface `T.Const` backed by this `Box`.
            /// Always allowed through `*const Self`, even when `T` has mutable methods.
            pub fn viewConst(self: *const Self) T.Const {
                const p = self.ptr orelse @panic("std.zest.Box: use after deinit");
                return interface.make(T.Const, p, self.vtable.iface_vtable);
            }

            /// Zero-cost downcast convenience forwarding to `self.view().as(Concrete)`.
            pub fn as(self: ViewSelf, comptime Concrete: type) if (is_mut) ?*Concrete else ?*const Concrete {
                return self.view().as(Concrete);
            }
        };
    }

    return struct {
        const Self = @This();

        /// Element type owned on the heap by this `Box`.
        pub const Child = T;

        ptr: ?*T,

        /// Allocates heap storage for `value` using `alloc` and moves `value` into it.
        /// On `error.OutOfMemory`, `value` is NOT destroyed (caller retains ownership).
        pub fn init(alloc: std.mem.Allocator, value: T) std.mem.Allocator.Error!Self {
            const p = try alloc.create(T);
            p.* = value;
            return .{ .ptr = p };
        }

        /// Recursively destroys the owned payload `T` (if `T` owns heap resources) and
        /// frees the box allocation using `alloc`. Panics on double-free or use after `intoInner`.
        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            const p = self.ptr orelse @panic("std.zest.Box: double-free or use after intoInner");
            self.ptr = null;
            deinitOwned(T, p, alloc);
            alloc.destroy(p);
        }

        /// Returns a shared borrowed pointer to the boxed value.
        pub fn get(self: *const Self) *const T {
            return self.ptr orelse @panic("std.zest.Box: use after deinit/intoInner");
        }

        /// Returns an exclusive mutable borrowed pointer to the boxed value.
        pub fn getMut(self: *Self) *T {
            return self.ptr orelse @panic("std.zest.Box: use after deinit/intoInner");
        }

        /// Moves the owned value `T` out of the box and frees only the box shell using `alloc`
        /// without destroying `T`. Consumes `self`.
        pub fn intoInner(self: *Self, alloc: std.mem.Allocator) T {
            const p = self.ptr orelse @panic("std.zest.Box: use after deinit/intoInner");
            self.ptr = null;
            const val = p.*;
            alloc.destroy(p);
            return val;
        }

        /// Replaces the boxed value in place with `value` without reallocating and returns
        /// the previous `T` so an `Owner` payload is never silently leaked.
        pub fn replace(self: *Self, value: T) T {
            const p = self.ptr orelse @panic("std.zest.Box: use after deinit/intoInner");
            const prev = p.*;
            p.* = value;
            return prev;
        }

        /// Allocates a new `Box(T)` containing a bitwise copy of the payload.
        /// Only allowed for copyable `Value` types; compile-errors on `Owner` types to
        /// prevent shallow-copy double-frees.
        pub fn clone(self: *const Self, alloc: std.mem.Allocator) std.mem.Allocator.Error!Self {
            comptime {
                if (typeRequiresOwnedDeinit(T)) {
                    @compileError("std.zest.Box.clone requires a copyable Value type (cannot shallow-copy an Owner)");
                }
            }
            const p = self.ptr orelse @panic("std.zest.Box: use after deinit/intoInner");
            return init(alloc, p.*);
        }
    };
}

/// Zero-cost single-threaded interior mutability cell for copyable pure-`Value` types.
///
/// Why: Enables interior mutation of scalar/Value fields (e.g., lock counters, cached
/// flags, metrics, generation IDs) through shared `*const` references without `@constCast`,
/// heap allocation, or runtime borrow panics. Because `Cell(T)` always copies `T` by value
/// and never hands out interior references, aliasing pointers cannot be formed.
///
/// How: Strictly non-Send (rejected across `Scope`/`TaskGroup`/`Future`/`Channel`/`Mutex`
/// boundaries by Core `.zest`) and restricted to pure copyable `Value` payloads (pointers,
/// slices, interfaces, and `Owner`/`View` types are rejected at comptime and by Core
/// `.zest`'s Type Wall). Calling `.get()`, `.set()`, or `.replace()` on `*const Cell(T)`
/// is allowed inside `std_mod` without triggering `zest.core.const_interior_mut`.
pub fn Cell(comptime T: type) type {
    return struct {
        const Self = @This();

        /// Pure-`Value` payload type stored inside this cell.
        pub const Child = T;

        /// Internal marker recognized by Core `.zest` (non-Send pure-`Value` interior cell).
        pub const __zest_is_cell = true;

        value: T,

        /// Initializes a new `Cell(T)` holding `val`.
        pub fn init(val: T) Self {
            comptime validateCellPayload(T);
            return .{ .value = val };
        }

        /// Returns a bitwise copy of the stored value.
        pub fn get(self: *const Self) T {
            comptime validateCellPayload(T);
            return self.value;
        }

        /// Overwrites the stored value through a shared `*const Self` pointer.
        pub fn set(self: *const Self, val: T) void {
            comptime validateCellPayload(T);
            @constCast(&self.value).* = val;
        }

        /// Replaces the stored value with `val` through `*const Self` and returns the
        /// previous value.
        pub fn replace(self: *const Self, val: T) T {
            comptime validateCellPayload(T);
            const old = self.value;
            @constCast(&self.value).* = val;
            return old;
        }
    };
}

/// Shared reference-count control block header for concrete `std.zest.Rc(T)` /
/// `std.zest.Weak(T)` and polymorphic interface `std.zest.Rc(I)` / `std.zest.Weak(I)`.
///
/// Why: Storing `strong`, `weak`, `data_ptr`, `destroy_value`, and `free_block` directly
/// in the heap control block enables zero-copy, zero-reallocation `Rc(I).fromRc`,
/// `Weak(I).fromWeak`, `Rc(Sub).upcast(Super)`, and `Weak(Sub).upcast(Super)` while
/// keeping concrete handles at 8 bytes and interface handles at 16 bytes, AND ensuring
/// the payload destructor runs deterministically as soon as `strong` hits `0` even while
/// `Weak` handles keep the control block alive.
///
/// How: `weak` starts at `1`, representing the collective hold of all strong `Rc` handles.
/// When `strong` drops `1 -> 0`, `destroy_value(hdr, alloc)` runs while that collective
/// `weak` hold is still active (preventing reentrant self-`Weak` destructors from freeing
/// the block mid-teardown); only after `destroy_value` returns is `weak` decremented,
/// calling `free_block(hdr, alloc)` iff `weak` reaches `0`.
const RcHeader = struct {
    strong: usize,
    weak: usize,
    data_ptr: *anyopaque,
    destroy_value: *const fn (*RcHeader, std.mem.Allocator) void,
    free_block: *const fn (*RcHeader, std.mem.Allocator) void,
};

/// Inline heap control+value allocation shared by concrete `Rc(T)` and `Weak(T)` so
/// `downgrade`, `upgrade`, `Rc(I).fromRc`, and `Weak(I).fromWeak` share one layout with
/// zero copies and zero casts.
fn RcBlock(comptime T: type) type {
    return struct {
        header: RcHeader,
        value: T,
    };
}

/// Validates at comptime that `Concrete` satisfies interface `Iface` and conforms to
/// `Rc(Iface)` / `Weak(Iface)`'s 1-arg ownership teardown contract (identical to `Box(I)`).
fn validateRcInterfaceConcrete(comptime Iface: type, comptime Concrete: type, comptime kind_name: []const u8) void {
    comptime {
        Iface.assertImpl(Concrete);
        const cinfo = @typeInfo(Concrete);
        const is_container = cinfo == .@"struct" or cinfo == .@"union" or cinfo == .@"enum" or cinfo == .@"opaque";
        const needs_deinit = typeRequiresOwnedDeinit(Concrete);
        if (needs_deinit) {
            if (!is_container) {
                @compileError("std.zest." ++ kind_name ++ "(" ++ @typeName(Iface) ++ "): non-container type '" ++ @typeName(Concrete) ++ "' owns heap resources and cannot define a 1-arg 'deinit' method");
            }
            if (!@hasDecl(Concrete, "deinit")) {
                @compileError("std.zest." ++ kind_name ++ "(" ++ @typeName(Iface) ++ "): concrete type '" ++ @typeName(Concrete) ++ "' owns heap resources but has no 1-arg consuming 'fn deinit(Self) void'");
            }
            const deinit_info = @typeInfo(@TypeOf(@field(Concrete, "deinit")));
            if (deinit_info != .@"fn") {
                @compileError("std.zest." ++ kind_name ++ "(" ++ @typeName(Iface) ++ "): concrete type '" ++ @typeName(Concrete) ++ "' decl 'deinit' must be 'fn (Self) void'");
            }
            const fn_info = deinit_info.@"fn";
            const allow_ptr_deinit = Concrete == Arena;
            const valid_param = !fn_info.is_generic and !fn_info.attrs.varargs and
                fn_info.param_types.len == 1 and
                (fn_info.param_types[0] == Concrete or (allow_ptr_deinit and fn_info.param_types[0] == *Concrete));
            if (!valid_param or fn_info.return_type != void) {
                @compileError("std.zest." ++ kind_name ++ "(" ++ @typeName(Iface) ++ "): concrete type '" ++ @typeName(Concrete) ++ "' owns heap resources and must define a consuming 1-arg 'fn deinit(Self) void' (pointer-taking 'fn (*Self) void' and allocator-taking 'deinit' are rejected)");
            }
        } else if (is_container and @hasDecl(Concrete, "deinit")) {
            const deinit_info = @typeInfo(@TypeOf(@field(Concrete, "deinit")));
            if (deinit_info != .@"fn") {
                @compileError("std.zest." ++ kind_name ++ "(" ++ @typeName(Iface) ++ "): concrete type '" ++ @typeName(Concrete) ++ "' decl 'deinit' must be 'fn (*Self) void' or 'fn (Self) void'");
            }
            const fn_info = deinit_info.@"fn";
            if (fn_info.is_generic or fn_info.attrs.varargs or
                fn_info.param_types.len != 1 or
                (fn_info.param_types[0] != *Concrete and fn_info.param_types[0] != Concrete) or
                fn_info.return_type != void)
            {
                @compileError("std.zest." ++ kind_name ++ "(" ++ @typeName(Iface) ++ "): concrete type '" ++ @typeName(Concrete) ++ "' has unsupported 'deinit' signature; Rc/Weak interface types must have either no 'deinit' or a 1-arg 'fn (*Self) void' / 'fn (Self) void' (allocator-taking 'deinit' cannot be stored in Rc/Weak(I))");
            }
        }
    }
}

/// Tears down a heap-stored `Rc` payload `Concrete` inside `destroyValue` when `strong`
/// reaches `0` (before the control block itself is freed once `weak` reaches `0`).
///
/// Why: Because a concrete `Rc(Concrete)` can be cloned and converted into `Rc(I)` via
/// `Rc(I).fromRc` (and subsequently upcast via `rc_sub.upcast(Super)`), concrete and
/// interface handles share one `RcHeader.destroy_value` callback. User containers declaring
/// a valid 1-arg `deinit` (`fn (Self) void`, or `fn (*Self) void` for non-owning `Value`
/// types) run their `deinit` hook cleanly; stdlib owners (including `RefCell`, `Weak`) and
/// types without a 1-arg `deinit` fall back to recursive `deinitOwned`.
fn destroyRcPayload(comptime Concrete: type, ptr: *Concrete, alloc: std.mem.Allocator) void {
    if (comptime isStdZestRefCellType(Concrete)) {
        ptr.deinit(alloc);
        return;
    }
    const is_std_owner = comptime (isStdZestBoxType(Concrete) or
        isStdZestRcType(Concrete) or
        isStdZestWeakType(Concrete) or
        isStdZestOwnedSliceType(Concrete) or
        isStdZestSlotMapType(Concrete) or
        isStdZestArenaType(Concrete) or
        isStdArrayListUnmanaged(Concrete) or
        isStdArrayListManaged(Concrete) or
        isStdHashMapLike(Concrete));
    if (comptime is_std_owner) {
        deinitOwned(Concrete, ptr, alloc);
        return;
    }
    const cinfo = @typeInfo(Concrete);
    const is_container = comptime (cinfo == .@"struct" or cinfo == .@"union" or cinfo == .@"enum" or cinfo == .@"opaque");
    if (comptime is_container and @hasDecl(Concrete, "deinit")) {
        const deinit_info = @typeInfo(@TypeOf(@field(Concrete, "deinit")));
        if (comptime deinit_info == .@"fn") {
            const fn_info = deinit_info.@"fn";
            if (comptime !fn_info.is_generic and !fn_info.attrs.varargs and
                fn_info.param_types.len == 1 and fn_info.return_type == void)
            {
                if (comptime fn_info.param_types[0] == Concrete) {
                    Concrete.deinit(ptr.*);
                    return;
                }
                if (comptime !typeRequiresOwnedDeinit(Concrete) and fn_info.param_types[0] == *Concrete) {
                    ptr.deinit();
                    return;
                }
            }
        }
    }
    deinitOwned(Concrete, ptr, alloc);
}

/// Single-threaded, affine reference-counted heap owner (`Owner` universe) for both
/// concrete types `Rc(T)` and Core `.zest` structural interfaces `Rc(I)`.
///
/// Why: Enables safe shared heap ownership (equivalent to Rust's `std::rc::Rc<T>` /
/// `Rc<dyn Trait>` and C++'s `RetainPtr<T>` / `std::shared_ptr<Base>`) without leaks,
/// double-frees, or aliasing mutable references, with cycle-breaking `Weak(T)`/`Weak(I)`.
///
/// How:
/// - **Non-Send:** uses non-atomic `strong`/`weak` counters and is statically rejected
///   across `Scope.spawn` / `TaskGroup` / `Channel` / `Mutex` boundaries by Core `.zest`.
/// - **Unified single allocation:** both `Rc(T)` and `Rc(I)` allocate the same inline
///   `RcBlock(Concrete) = struct { header: RcHeader, value: Concrete }` (8-byte handle for
///   `Rc(T)`/`Weak(T)`; 16-byte `{ ctrl, iface_vtable }` handle for `Rc(I)`/`Weak(I)`),
///   enabling zero-copy `fromRc`/`fromWeak` and O(1) `upcast(Super)`.
/// - **Aliasing soundness:** shared reads (`get`, read-only `view`, `viewConst`, `as`) are
///   always valid; exclusive mutation (`getMut`, `viewMut`, `asMut`) succeeds ONLY when
///   `strong == 1` and zero live `Weak` handles exist (`weak == 1`), matching Rust
///   `Rc::get_mut` so a `Weak.upgrade()` can never alias an active exclusive borrow.
pub fn Rc(comptime T: type) type {
    if (@hasDecl(T, "__zest_is_interface")) {
        return struct {
            const Self = @This();

            /// Interface type owned on the heap by this `Rc`.
            pub const Child = T;

            ctrl: ?*RcHeader,
            iface_vtable: *const T.VTable,

            /// Allocates a single inline control+value block for concrete `value`
            /// implementing `T` with `strong = 1`, `weak = 1` (collective strong hold).
            ///
            /// Enforces the exact same `T.assertImpl(Concrete)` and 1-arg `deinit`
            /// ownership rules as `std.zest.Box(I).init`.
            pub fn init(alloc: std.mem.Allocator, value: anytype) std.mem.Allocator.Error!Self {
                const Concrete = @TypeOf(value);
                comptime validateRcInterfaceConcrete(T, Concrete, "Rc");
                const concrete_rc = try Rc(Concrete).init(alloc, value);
                return fromRc(concrete_rc);
            }

            /// Transfers ownership of a concrete `std.zest.Rc(Concrete)` directly into a
            /// 16-byte `std.zest.Rc(T)` with zero copies and zero heap reallocation.
            ///
            /// Why: Factories and builders commonly allocate `Rc(Concrete)`, initialize it
            /// via `getMut()` (or retain a typed clone), and expose a polymorphic `Rc(I)`
            /// handle without copying or reallocating the reference-counted object.
            ///
            /// How: Consumes `rc` by value (enforcing Core `.zest` affine move semantics
            /// and propagating `rc`'s allocator origin), validates `T.assertImpl(Concrete)`
            /// and `Rc(T)`'s 1-arg `deinit` contract at comptime, and reuses `&blk.header`
            /// paired with the canonical static `T.vtableFor(Concrete)`.
            pub fn fromRc(rc: anytype) Self {
                const RcType = @TypeOf(rc);
                comptime {
                    if (!isStdZestRcType(RcType)) {
                        @compileError("std.zest.Rc(" ++ @typeName(T) ++ ").fromRc: expected concrete 'std.zest.Rc(Concrete)', found '" ++ @typeName(RcType) ++ "'");
                    }
                    if (@hasDecl(RcType.Child, "__zest_is_interface")) {
                        @compileError("std.zest.Rc(" ++ @typeName(T) ++ ").fromRc: cannot convert interface Rc '" ++ @typeName(RcType) ++ "' (use 'rc.upcast(" ++ @typeName(T) ++ ")' for embedded super-interfaces)");
                    }
                    validateRcInterfaceConcrete(T, RcType.Child, "Rc");
                }

                const blk = rc.ctrl orelse @panic("std.zest.Rc(" ++ @typeName(T) ++ ").fromRc: empty or already-moved Rc");
                return .{
                    .ctrl = &blk.header,
                    .iface_vtable = T.vtableFor(RcType.Child),
                };
            }

            /// Upcasts this polymorphic `Rc(T)` to an embedded super-interface `Rc(Super)`
            /// in O(1) with zero allocation and zero copies.
            ///
            /// Why: Enables polymorphic hierarchies (`Rc(Element)` -> `Rc(Node)`) to share
            /// one reference-counted heap block across base and derived containers without
            /// wrapper allocations.
            ///
            /// How: Consumes `self` by value, reuses the exact same `*RcHeader` (whose
            /// `destroy_value` callback still tears down the original `Concrete` type), and
            /// loads the canonical embedded `*const Super.VTable` via `interface.upcastVTable`
            /// so `as(Concrete)` / `asMut(Concrete)` remain exact on the returned `Rc(Super)`.
            pub fn upcast(self: Self, comptime Super: type) Rc(Super) {
                comptime {
                    if (!@hasDecl(Super, "__zest_is_interface")) {
                        @compileError("std.zest.Rc(" ++ @typeName(T) ++ ").upcast: target type '" ++ @typeName(Super) ++ "' is not a Core .zest interface");
                    }
                }
                const hdr = self.ctrl orelse @panic("std.zest.Rc(" ++ @typeName(T) ++ ").upcast: empty or already-moved Rc");
                return .{
                    .ctrl = hdr,
                    .iface_vtable = interface.upcastVTable(T, Super, self.iface_vtable),
                };
            }

            /// Increments the strong reference count (overflow-checked) and returns a
            /// new affine `Rc(T)` handle sharing the same heap allocation.
            pub fn clone(self: *const Self) Self {
                const hdr = self.ctrl orelse @panic("std.zest.Rc: clone after deinit");
                if (hdr.strong == std.math.maxInt(usize)) @panic("std.zest.Rc: reference count overflow");
                hdr.strong += 1;
                return .{
                    .ctrl = hdr,
                    .iface_vtable = self.iface_vtable,
                };
            }

            /// Creates a non-owning `Weak(T)` handle sharing the same control block and
            /// canonical VTable without keeping the payload alive.
            pub fn downgrade(self: *const Self) Weak(T) {
                const hdr = self.ctrl orelse @panic("std.zest.Rc: downgrade after deinit");
                if (hdr.weak == std.math.maxInt(usize)) @panic("std.zest.Rc: weak reference count overflow");
                hdr.weak += 1;
                return .{
                    .ctrl = hdr,
                    .iface_vtable = self.iface_vtable,
                };
            }

            /// Decrements the strong reference count; when it reaches `0`, immediately
            /// destroys the payload via `destroy_value`, then releases the collective weak
            /// hold and frees the control block iff no `Weak` handles remain.
            /// Panics on double-free.
            pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
                const hdr = self.ctrl orelse @panic("std.zest.Rc: double-free");
                self.ctrl = null;
                assert(hdr.strong > 0);
                hdr.strong -= 1;
                if (hdr.strong == 0) {
                    hdr.destroy_value(hdr, alloc);
                    assert(hdr.weak > 0);
                    hdr.weak -= 1;
                    if (hdr.weak == 0) {
                        hdr.free_block(hdr, alloc);
                    }
                }
            }

            /// Borrows a read-only View-universe interface `T` backed by this `Rc`.
            /// Compile-errors if `T` is a mutable interface (use `viewMut()` or `viewConst()` instead).
            pub fn view(self: *const Self) T {
                comptime {
                    if (T.__zest_is_mut) {
                        @compileError("std.zest.Rc(" ++ @typeName(T) ++ ").view(): cannot create shared view of mutable interface '" ++ @typeName(T) ++ "' (use 'viewMut()' which checks strongCount() == 1)");
                    }
                }
                const hdr = self.ctrl orelse @panic("std.zest.Rc: use after deinit");
                return interface.make(T, hdr.data_ptr, self.iface_vtable);
            }

            /// Borrows a read-only View-universe interface `T.Const` backed by this `Rc`.
            /// Always allowed through `*const Self` EVEN WHEN `strongCount() > 1`, because
            /// `T.Const` exposes only `*const Self` methods and cannot mutate the payload.
            pub fn viewConst(self: *const Self) T.Const {
                const hdr = self.ctrl orelse @panic("std.zest.Rc: use after deinit");
                return interface.make(T.Const, hdr.data_ptr, self.iface_vtable);
            }

            /// Borrows a mutable View-universe interface `T` ONLY when `strongCount() == 1`
            /// and `weakCount() == 0`, returning `null` when other strong or weak handles
            /// exist so mutable aliasing (including via `Weak.upgrade`) is impossible.
            /// Compile-errors if `T` is read-only (use `view()` instead).
            pub fn viewMut(self: *Self) ?T {
                comptime {
                    if (!T.__zest_is_mut) {
                        @compileError("std.zest.Rc(" ++ @typeName(T) ++ ").viewMut(): interface '" ++ @typeName(T) ++ "' is read-only (use 'view()' instead)");
                    }
                }
                const hdr = self.ctrl orelse @panic("std.zest.Rc: use after deinit");
                if (hdr.strong != 1 or hdr.weak != 1) return null;
                return interface.make(T, hdr.data_ptr, self.iface_vtable);
            }

            /// Zero-cost shared downcast to `?*const Concrete` via canonical VTable equality.
            /// Safe even when `strongCount() > 1` and even for mutable interfaces.
            pub fn as(self: *const Self, comptime Concrete: type) ?*const Concrete {
                const hdr = self.ctrl orelse @panic("std.zest.Rc: use after deinit");
                if (self.iface_vtable != T.vtableFor(Concrete)) return null;
                return @as(*const Concrete, @ptrCast(@alignCast(hdr.data_ptr)));
            }

            /// Zero-cost exclusive downcast to `?*Concrete` ONLY when `strongCount() == 1`,
            /// `weakCount() == 0`, and the canonical VTable matches `Concrete`.
            pub fn asMut(self: *Self, comptime Concrete: type) ?*Concrete {
                const hdr = self.ctrl orelse @panic("std.zest.Rc: use after deinit");
                if (hdr.strong != 1 or hdr.weak != 1) return null;
                if (self.iface_vtable != T.vtableFor(Concrete)) return null;
                return @as(*Concrete, @ptrCast(@alignCast(hdr.data_ptr)));
            }

            /// Returns the current strong reference count (`0` if already deinited).
            pub fn strongCount(self: *const Self) usize {
                const hdr = self.ctrl orelse return 0;
                return hdr.strong;
            }

            /// Returns the current number of live user `Weak` handles (`0` if already deinited).
            pub fn weakCount(self: *const Self) usize {
                const hdr = self.ctrl orelse return 0;
                return if (hdr.strong > 0) hdr.weak - 1 else hdr.weak;
            }

            /// Returns the non-dereferenceable `Identity` of the underlying heap object
            /// (matching `std.zest.identityOf` on any borrowed view or downcast pointer).
            pub fn identity(self: *const Self) Identity {
                const hdr = self.ctrl orelse return .{ .raw = 0 };
                return .{ .raw = @as(u64, @intFromPtr(hdr.data_ptr)) };
            }
        };
    }

    return struct {
        const Self = @This();

        /// Element type owned on the heap by this `Rc`.
        pub const Child = T;

        const Block = RcBlock(T);

        ctrl: ?*Block,

        fn destroyValue(hdr: *RcHeader, rc_alloc: std.mem.Allocator) void {
            const blk: *Block = @alignCast(@fieldParentPtr("header", hdr));
            destroyRcPayload(T, &blk.value, rc_alloc);
        }

        fn freeBlock(hdr: *RcHeader, rc_alloc: std.mem.Allocator) void {
            const blk: *Block = @alignCast(@fieldParentPtr("header", hdr));
            rc_alloc.destroy(blk);
        }

        /// Allocates heap storage for `value` with `strong = 1`, `weak = 1` using the
        /// unified `RcHeader`. On `error.OutOfMemory`, `value` is NOT destroyed.
        pub fn init(alloc: std.mem.Allocator, value: T) std.mem.Allocator.Error!Self {
            const blk = try alloc.create(Block);
            blk.value = value;
            blk.header = .{
                .strong = 1,
                .weak = 1,
                .data_ptr = @ptrCast(&blk.value),
                .destroy_value = &destroyValue,
                .free_block = &freeBlock,
            };
            return .{ .ctrl = blk };
        }

        /// Increments the strong reference count (overflow-checked) and returns a new
        /// affine `Rc(T)` handle sharing the same heap allocation.
        pub fn clone(self: *const Self) Self {
            const blk = self.ctrl orelse @panic("std.zest.Rc: clone after deinit");
            if (blk.header.strong == std.math.maxInt(usize)) @panic("std.zest.Rc: reference count overflow");
            blk.header.strong += 1;
            return .{ .ctrl = blk };
        }

        /// Creates a non-owning `Weak(T)` handle sharing the same control block without
        /// keeping the payload alive.
        pub fn downgrade(self: *const Self) Weak(T) {
            const blk = self.ctrl orelse @panic("std.zest.Rc: downgrade after deinit");
            if (blk.header.weak == std.math.maxInt(usize)) @panic("std.zest.Rc: weak reference count overflow");
            blk.header.weak += 1;
            return .{ .ctrl = blk };
        }

        /// Decrements the strong reference count; when it reaches `0`, immediately
        /// destroys `value` via `destroy_value`, then releases the collective weak hold
        /// and frees the control block iff no `Weak` handles remain. Panics on double-free.
        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            const blk = self.ctrl orelse @panic("std.zest.Rc: double-free");
            self.ctrl = null;
            assert(blk.header.strong > 0);
            blk.header.strong -= 1;
            if (blk.header.strong == 0) {
                const hdr = &blk.header;
                hdr.destroy_value(hdr, alloc);
                assert(hdr.weak > 0);
                hdr.weak -= 1;
                if (hdr.weak == 0) {
                    hdr.free_block(hdr, alloc);
                }
            }
        }

        /// Returns a shared borrowed pointer to the reference-counted value.
        pub fn get(self: *const Self) *const T {
            const blk = self.ctrl orelse @panic("std.zest.Rc: use after deinit");
            return &blk.value;
        }

        /// Returns an exclusive mutable borrowed pointer ONLY when `strongCount() == 1`
        /// and `weakCount() == 0`, else `null` (Rust `Rc::get_mut` soundness).
        pub fn getMut(self: *Self) ?*T {
            const blk = self.ctrl orelse @panic("std.zest.Rc: use after deinit");
            if (blk.header.strong != 1 or blk.header.weak != 1) return null;
            return &blk.value;
        }

        /// Returns the current strong reference count (`0` if already deinited).
        pub fn strongCount(self: *const Self) usize {
            const blk = self.ctrl orelse return 0;
            return blk.header.strong;
        }

        /// Returns the current number of live user `Weak` handles (`0` if already deinited).
        pub fn weakCount(self: *const Self) usize {
            const blk = self.ctrl orelse return 0;
            return if (blk.header.strong > 0) blk.header.weak - 1 else blk.header.weak;
        }

        /// Returns the non-dereferenceable `Identity` of the underlying heap object
        /// (matching `std.zest.identityOf(self.get())`).
        pub fn identity(self: *const Self) Identity {
            const blk = self.ctrl orelse return .{ .raw = 0 };
            return .{ .raw = @as(u64, @intFromPtr(blk.header.data_ptr)) };
        }
    };
}

/// Non-owning, single-threaded weak reference handle (`Owner` universe) paired with
/// `std.zest.Rc(T)` / `std.zest.Rc(I)`.
///
/// Why: Breaks reference cycles (parent back-pointers, observer registries, caches like
/// PDFium's `WeakPtr` / `ObservedPtr`) without leaks or dangling pointers. When the last
/// strong `Rc` drops, the payload destructor runs deterministically right away while the
/// control block stays allocated until the last `Weak` handle is deinited.
///
/// How: Non-Send affine `Owner` (8 bytes for concrete `Weak(T)`, 16 bytes for polymorphic
/// `Weak(I)`). Supports `clone`, `deinit`, `upgrade` (`?Rc(T)`), `isAlive`, `strongCount`,
/// `weakCount`, `identity`, and on `Weak(I)` zero-copy `fromWeak` and O(1) `upcast`.
pub fn Weak(comptime T: type) type {
    if (@hasDecl(T, "__zest_is_interface")) {
        return struct {
            const Self = @This();

            /// Interface type referenced weakly by this handle.
            pub const Child = T;

            ctrl: ?*RcHeader,
            iface_vtable: *const T.VTable,

            /// Transfers a concrete `std.zest.Weak(Concrete)` directly into a 16-byte
            /// `std.zest.Weak(T)` with zero copies and zero heap reallocation.
            pub fn fromWeak(w: anytype) Self {
                const WeakType = @TypeOf(w);
                comptime {
                    if (!isStdZestWeakType(WeakType)) {
                        @compileError("std.zest.Weak(" ++ @typeName(T) ++ ").fromWeak: expected concrete 'std.zest.Weak(Concrete)', found '" ++ @typeName(WeakType) ++ "'");
                    }
                    if (@hasDecl(WeakType.Child, "__zest_is_interface")) {
                        @compileError("std.zest.Weak(" ++ @typeName(T) ++ ").fromWeak: cannot convert interface Weak '" ++ @typeName(WeakType) ++ "' (use 'w.upcast(" ++ @typeName(T) ++ ")' for embedded super-interfaces)");
                    }
                    validateRcInterfaceConcrete(T, WeakType.Child, "Weak");
                }

                const blk = w.ctrl orelse @panic("std.zest.Weak(" ++ @typeName(T) ++ ").fromWeak: empty or already-moved Weak");
                return .{
                    .ctrl = &blk.header,
                    .iface_vtable = T.vtableFor(WeakType.Child),
                };
            }

            /// Upcasts this polymorphic `Weak(T)` to an embedded super-interface
            /// `Weak(Super)` in O(1) with zero allocation and zero copies.
            /// Rejects read-only -> mutable upcasts (`Weak(Sub.Const).upcast(MutSuper)`).
            pub fn upcast(self: Self, comptime Super: type) Weak(Super) {
                comptime {
                    if (!@hasDecl(Super, "__zest_is_interface")) {
                        @compileError("std.zest.Weak(" ++ @typeName(T) ++ ").upcast: target type '" ++ @typeName(Super) ++ "' is not a Core .zest interface");
                    }
                }
                const hdr = self.ctrl orelse @panic("std.zest.Weak(" ++ @typeName(T) ++ ").upcast: empty or already-moved Weak");
                return .{
                    .ctrl = hdr,
                    .iface_vtable = interface.upcastVTable(T, Super, self.iface_vtable),
                };
            }

            /// Increments the weak reference count (overflow-checked) and returns a new
            /// affine `Weak(T)` handle referencing the same control block.
            pub fn clone(self: *const Self) Self {
                const hdr = self.ctrl orelse @panic("std.zest.Weak: clone after deinit");
                if (hdr.weak == std.math.maxInt(usize)) @panic("std.zest.Weak: weak reference count overflow");
                hdr.weak += 1;
                return .{
                    .ctrl = hdr,
                    .iface_vtable = self.iface_vtable,
                };
            }

            /// Decrements the weak reference count and frees the control block iff `weak`
            /// reaches `0` (never touching an already-destroyed payload). Panics on double-free.
            pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
                const hdr = self.ctrl orelse @panic("std.zest.Weak: double-free");
                self.ctrl = null;
                assert(hdr.weak > 0);
                hdr.weak -= 1;
                if (hdr.weak == 0) {
                    hdr.free_block(hdr, alloc);
                }
            }

            /// Attempts to upgrade this `Weak(T)` to a strong `Rc(T)`. Returns `null` if
            /// the underlying object has already been destroyed (`strong == 0`).
            pub fn upgrade(self: *const Self) ?Rc(T) {
                const hdr = self.ctrl orelse @panic("std.zest.Weak: upgrade after deinit");
                if (hdr.strong == 0) return null;
                if (hdr.strong == std.math.maxInt(usize)) @panic("std.zest.Rc: reference count overflow");
                hdr.strong += 1;
                return .{
                    .ctrl = hdr,
                    .iface_vtable = self.iface_vtable,
                };
            }

            /// Returns `true` iff at least one strong `Rc` still keeps the payload alive.
            pub fn isAlive(self: *const Self) bool {
                const hdr = self.ctrl orelse return false;
                return hdr.strong > 0;
            }

            /// Returns the current strong reference count (`0` if expired or deinited).
            pub fn strongCount(self: *const Self) usize {
                const hdr = self.ctrl orelse return 0;
                return hdr.strong;
            }

            /// Returns the exact number of live user `Weak` handles (`0` if deinited).
            pub fn weakCount(self: *const Self) usize {
                const hdr = self.ctrl orelse return 0;
                return if (hdr.strong > 0) hdr.weak - 1 else hdr.weak;
            }

            /// Returns the non-dereferenceable `Identity` matching `Rc.identity()`.
            pub fn identity(self: *const Self) Identity {
                const hdr = self.ctrl orelse return .{ .raw = 0 };
                return .{ .raw = @as(u64, @intFromPtr(hdr.data_ptr)) };
            }
        };
    }

    return struct {
        const Self = @This();

        /// Concrete element type referenced weakly by this handle.
        pub const Child = T;

        const Block = RcBlock(T);

        ctrl: ?*Block,

        /// Increments the weak reference count (overflow-checked) and returns a new
        /// affine `Weak(T)` handle referencing the same control block.
        pub fn clone(self: *const Self) Self {
            const blk = self.ctrl orelse @panic("std.zest.Weak: clone after deinit");
            if (blk.header.weak == std.math.maxInt(usize)) @panic("std.zest.Weak: weak reference count overflow");
            blk.header.weak += 1;
            return .{ .ctrl = blk };
        }

        /// Decrements the weak reference count and frees the control block iff `weak`
        /// reaches `0` (never touching an already-destroyed payload). Panics on double-free.
        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            const blk = self.ctrl orelse @panic("std.zest.Weak: double-free");
            self.ctrl = null;
            assert(blk.header.weak > 0);
            blk.header.weak -= 1;
            if (blk.header.weak == 0) {
                const hdr = &blk.header;
                hdr.free_block(hdr, alloc);
            }
        }

        /// Attempts to upgrade this `Weak(T)` to a strong `Rc(T)`. Returns `null` if the
        /// underlying object has already been destroyed (`strong == 0`).
        pub fn upgrade(self: *const Self) ?Rc(T) {
            const blk = self.ctrl orelse @panic("std.zest.Weak: upgrade after deinit");
            if (blk.header.strong == 0) return null;
            if (blk.header.strong == std.math.maxInt(usize)) @panic("std.zest.Rc: reference count overflow");
            blk.header.strong += 1;
            return .{ .ctrl = blk };
        }

        /// Returns `true` iff at least one strong `Rc` still keeps the payload alive.
        pub fn isAlive(self: *const Self) bool {
            const blk = self.ctrl orelse return false;
            return blk.header.strong > 0;
        }

        /// Returns the current strong reference count (`0` if expired or deinited).
        pub fn strongCount(self: *const Self) usize {
            const blk = self.ctrl orelse return 0;
            return blk.header.strong;
        }

        /// Returns the exact number of live user `Weak` handles (`0` if deinited).
        pub fn weakCount(self: *const Self) usize {
            const blk = self.ctrl orelse return 0;
            return if (blk.header.strong > 0) blk.header.weak - 1 else blk.header.weak;
        }

        /// Returns the non-dereferenceable `Identity` matching `Rc.identity()`.
        pub fn identity(self: *const Self) Identity {
            const blk = self.ctrl orelse return .{ .raw = 0 };
            return .{ .raw = @as(u64, @intFromPtr(blk.header.data_ptr)) };
        }
    };
}

/// Single-threaded dynamically borrow-checked interior mutability container.
///
/// Why: Enables shared mutable object graphs (`std.zest.Rc(std.zest.RefCell(T))`, such as
/// PDFium's `CPDF_Array`/`CPDF_Dictionary` graphs) where static exclusivity is too rigid
/// yet single-threaded aliasing and reference-invalidation safety must still hold.
///
/// How: Tracks active borrows in `borrow_state: isize` (`0` = unborrowed, `>0` = number of
/// active shared `Ref` guards, `-1` = active exclusive `RefMut` guard). Both `Ref` and
/// `RefMut` are affine RAII borrow guards statically enforced by Core `.zest`:
/// - Every guard must be `.deinit()`'d (no leaks) and cannot be double-deinited.
/// - Guards hold a shared borrow on the `RefCell` (and any enclosing `Rc`), statically
///   preventing moving or deiniting the `RefCell`/`Rc` while a guard is live and blocking
///   guards from escaping their owning scope.
/// - `Ref.get(self: *const Ref) *const T` returns a read-only pointer anchored to `Ref`
///   (`readonly_view = true`, blocking interior mutation).
/// - `RefMut.get(self: *RefMut) *T` borrows `RefMut` mutably so two aliased `*T` pointers
///   cannot be created simultaneously from the same guard.
/// - Strictly non-Send: rejected across `Scope`/`TaskGroup`/`Future`/`Channel`/`Mutex`.
pub fn RefCell(comptime T: type) type {
    return struct {
        const Self = @This();

        /// Payload type owned inline by this `RefCell`.
        pub const Child = T;

        /// Internal marker recognized by Core `.zest`.
        pub const __zest_is_refcell = true;

        value: T,
        borrow_state: isize = 0, // 0 = unborrowed, >0 = shared readers, -1 = exclusive writer

        /// Affine shared borrow guard returned by `RefCell(T).borrow` / `tryBorrow`.
        pub const Ref = struct {
            cell: ?*const Self,

            /// Payload type referenced by this guard.
            pub const Child = T;

            /// Internal markers recognized by Core `.zest`.
            pub const __zest_is_refcell_guard = true;
            pub const __zest_guard_is_mut = false;

            /// Returns a read-only pointer to the borrowed payload.
            pub fn get(self: *const @This()) *const T {
                const c = self.cell orelse @panic("std.zest.RefCell.Ref: use after deinit");
                assert(c.borrow_state > 0);
                return &c.value;
            }

            /// Releases this shared borrow. Panics on double-deinit.
            pub fn deinit(self: *@This()) void {
                const c = self.cell orelse @panic("std.zest.RefCell.Ref: double-deinit");
                self.cell = null;
                assert(c.borrow_state > 0);
                @constCast(&c.borrow_state).* -= 1;
            }
        };

        /// Affine exclusive mutable borrow guard returned by `RefCell(T).borrowMut` / `tryBorrowMut`.
        pub const RefMut = struct {
            cell: ?*const Self,

            /// Payload type referenced by this guard.
            pub const Child = T;

            /// Internal markers recognized by Core `.zest`.
            pub const __zest_is_refcell_guard = true;
            pub const __zest_guard_is_mut = true;

            /// Returns an exclusive mutable pointer to the borrowed payload.
            /// Takes `self: *RefMut` so two simultaneous `*T` pointers from one guard
            /// are statically rejected as `zest.core.alias_conflict`.
            pub fn get(self: *@This()) *T {
                const c = self.cell orelse @panic("std.zest.RefCell.RefMut: use after deinit");
                assert(c.borrow_state == -1);
                return @constCast(&c.value);
            }

            /// Returns a read-only pointer to the borrowed payload.
            pub fn getConst(self: *const @This()) *const T {
                const c = self.cell orelse @panic("std.zest.RefCell.RefMut: use after deinit");
                assert(c.borrow_state == -1);
                return &c.value;
            }

            /// Releases this exclusive borrow. Panics on double-deinit.
            pub fn deinit(self: *@This()) void {
                const c = self.cell orelse @panic("std.zest.RefCell.RefMut: double-deinit");
                self.cell = null;
                assert(c.borrow_state == -1);
                @constCast(&c.borrow_state).* = 0;
            }
        };

        /// Initializes an unborrowed `RefCell(T)` owning `val`.
        pub fn init(val: T) Self {
            return .{
                .value = val,
                .borrow_state = 0,
            };
        }

        /// Verifies no borrows remain active and recursively destroys owned resources in `T`.
        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            if (self.borrow_state != 0) @panic("std.zest.RefCell: deinit while borrowed");
            deinitOwned(T, &self.value, alloc);
        }

        /// Acquires a shared borrow guard, panicking if an exclusive `RefMut` is active
        /// or the shared reader count overflows.
        pub fn borrow(self: *const Self) Ref {
            if (self.borrow_state < 0) @panic("std.zest.RefCell: already mutably borrowed");
            if (self.borrow_state == std.math.maxInt(isize)) @panic("std.zest.RefCell: borrow count overflow");
            @constCast(&self.borrow_state).* += 1;
            return .{ .cell = self };
        }

        /// Attempts to acquire a shared borrow guard, returning `null` if an exclusive
        /// `RefMut` is active or the shared reader count would overflow.
        pub fn tryBorrow(self: *const Self) ?Ref {
            if (self.borrow_state < 0 or self.borrow_state == std.math.maxInt(isize)) return null;
            @constCast(&self.borrow_state).* += 1;
            return .{ .cell = self };
        }

        /// Acquires an exclusive mutable borrow guard, panicking if any borrow is active.
        pub fn borrowMut(self: *const Self) RefMut {
            if (self.borrow_state != 0) @panic("std.zest.RefCell: already borrowed");
            @constCast(&self.borrow_state).* = -1;
            return .{ .cell = self };
        }

        /// Attempts to acquire an exclusive mutable borrow guard, returning `null` if any
        /// borrow is currently active.
        pub fn tryBorrowMut(self: *const Self) ?RefMut {
            if (self.borrow_state != 0) return null;
            @constCast(&self.borrow_state).* = -1;
            return .{ .cell = self };
        }
    };
}

/// Affine owned heap slice for Core Zest (`Owner` universe).
///
/// Supports both `Value` and `Owner` elements. When `T` owns heap resources, `deinit`
/// recursively destroys every element before freeing the slice buffer, `init` only allows
/// optional `?Owner` (initializing every slot to `null`), `fromArrayList` transfers
/// initialized elements cleanly from a `std.ArrayList(T)`, and `swap` replaces an element
/// in place without leaking the previous `Owner`.
pub fn OwnedSlice(comptime T: type) type {
    return struct {
        const Self = @This();

        /// Element type stored in this owned slice.
        pub const Child = T;

        items: []T = &.{},

        pub const empty: Self = .{ .items = &.{} };

        /// Allocates a slice of `n` elements. For optional `Owner` element types (`?Box(U)`),
        /// initializes all slots to `null` so `deinit` never inspects uninitialized memory.
        /// Compile-errors for non-optional `Owner` types (use `fromArrayList` instead).
        pub fn init(alloc: std.mem.Allocator, n: usize) std.mem.Allocator.Error!Self {
            if (comptime typeRequiresOwnedDeinit(T)) {
                if (comptime @typeInfo(T) != .optional) {
                    @compileError("std.zest.OwnedSlice.init cannot allocate uninitialized Owner elements (use OwnedSlice(?T).init or OwnedSlice(T).fromArrayList)");
                }
                if (n == 0) return .empty;
                const buf = try alloc.alloc(T, n);
                @memset(buf, null);
                return .{ .items = buf };
            }
            if (n == 0) return .empty;
            return .{ .items = try alloc.alloc(T, n) };
        }

        /// Duplicates `src` into a newly allocated `OwnedSlice(T)`.
        /// Only allowed for copyable `Value` types; compile-errors on `Owner` types.
        pub fn dupe(alloc: std.mem.Allocator, src: []const T) std.mem.Allocator.Error!Self {
            comptime {
                if (typeRequiresOwnedDeinit(T)) {
                    @compileError("std.zest.OwnedSlice.dupe requires a copyable Value type (cannot shallow-copy Owner elements)");
                }
            }
            if (src.len == 0) return .empty;
            return .{ .items = try alloc.dupe(T, src) };
        }

        /// Transfers ownership of all initialized elements from `list` into an `OwnedSlice(T)`
        /// and resets `list` to `.empty`. On `error.OutOfMemory`, `list` remains intact.
        pub fn fromArrayList(alloc: std.mem.Allocator, list: *std.ArrayList(T)) std.mem.Allocator.Error!Self {
            const owned = try list.toOwnedSlice(alloc);
            return .{ .items = owned };
        }

        /// Replaces `self.items[index]` with `value` and returns the previous element without
        /// leaking owned resources. Panics if `index >= self.items.len`.
        pub fn swap(self: *Self, index: usize, value: T) T {
            if (index >= self.items.len) @panic("std.zest.OwnedSlice: index out of bounds");
            const prev = self.items[index];
            self.items[index] = value;
            return prev;
        }

        pub fn len(self: *const Self) usize {
            return self.items.len;
        }

        pub fn slice(self: *Self) []T {
            return self.items;
        }

        pub fn constSlice(self: *const Self) []const T {
            return self.items;
        }

        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            if (self.items.len > 0) {
                if (comptime typeRequiresOwnedDeinit(T)) {
                    for (self.items) |*elem| {
                        deinitOwned(T, elem, alloc);
                    }
                }
                alloc.free(self.items);
            }
            self.items = &.{};
        }
    };
}

test "OwnedSlice init, dupe, slice, and deinit" {
    var os = try OwnedSlice(u8).dupe(std.testing.allocator, "zest");
    defer os.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 4), os.len());
    try std.testing.expectEqualSlices(u8, "zest", os.constSlice());
    os.slice()[0] = 'Z';
    try std.testing.expectEqualSlices(u8, "Zest", os.constSlice());
}

test "Box(Value) init, get, getMut, replace, clone, intoInner, and deinit" {
    const alloc = std.testing.allocator;

    var b = try Box(u64).init(alloc, 42);
    defer b.deinit(alloc);
    try std.testing.expectEqual(@as(u64, 42), b.get().*);
    b.getMut().* = 99;
    try std.testing.expectEqual(@as(u64, 99), b.get().*);

    const prev = b.replace(123);
    try std.testing.expectEqual(@as(u64, 99), prev);
    try std.testing.expectEqual(@as(u64, 123), b.get().*);

    var cloned = try b.clone(alloc);
    try std.testing.expectEqual(@as(u64, 123), cloned.get().*);
    cloned.getMut().* = 456;
    try std.testing.expectEqual(@as(u64, 123), b.get().*);
    const inner = cloned.intoInner(alloc);
    try std.testing.expectEqual(@as(u64, 456), inner);

    // Zero-sized payload works without leaking or panicking.
    var z = try Box(void).init(alloc, {});
    z.deinit(alloc);
}

test "Box(Owner) recursive Node linked list, replace, intoInner, and zero-leak deinit" {
    const alloc = std.testing.allocator;
    const Node = struct {
        val: i32,
        next: ?Box(@This()) = null,
    };

    // Build a 4-node chain: 1 -> 2 -> 3 -> 4.
    const n4 = try Box(Node).init(alloc, .{ .val = 4, .next = null });
    const n3 = try Box(Node).init(alloc, .{ .val = 3, .next = n4 });
    const n2 = try Box(Node).init(alloc, .{ .val = 2, .next = n3 });
    var head = try Box(Node).init(alloc, .{ .val = 1, .next = n2 });
    defer head.deinit(alloc);

    // Traverse with immutable get().
    var sum: i32 = 0;
    var cur: ?*const Box(Node) = &head;
    while (cur) |node_box| {
        const node = node_box.get();
        sum += node.val;
        cur = if (node.next) |*nxt| nxt else null;
    }
    try std.testing.expectEqual(@as(i32, 10), sum);

    // Splice using std.zest.replace on nested optional Box without leaking.
    const detached = replace(&head.getMut().next, null);
    try std.testing.expect(head.get().next == null);
    try std.testing.expect(detached != null);
    var detached_box = detached.?;
    try std.testing.expectEqual(@as(i32, 2), detached_box.get().val);

    // Move out via intoInner without destroying children, then destroy child manually.
    var moved_node = detached_box.intoInner(alloc);
    try std.testing.expectEqual(@as(i32, 2), moved_node.val);
    try std.testing.expect(moved_node.next != null);
    moved_node.next.?.deinit(alloc);
}

test "Box(OwnedSlice), OwnedSlice(Box), OwnedSlice(?Box), and nested Owner containers" {
    const alloc = std.testing.allocator;

    // Box(OwnedSlice(u8)) recursive cleanup.
    {
        var s = try OwnedSlice(u8).dupe(alloc, "hello");
        errdefer s.deinit(alloc);
        var b = try Box(OwnedSlice(u8)).init(alloc, s);
        defer b.deinit(alloc);
        try std.testing.expectEqualSlices(u8, "hello", b.get().constSlice());
        b.getMut().slice()[0] = 'H';
        try std.testing.expectEqualSlices(u8, "Hello", b.get().constSlice());

        var s2 = try OwnedSlice(u8).dupe(alloc, "world");
        errdefer s2.deinit(alloc);
        var old = b.replace(s2);
        defer old.deinit(alloc);
        try std.testing.expectEqualSlices(u8, "Hello", old.constSlice());
        try std.testing.expectEqualSlices(u8, "world", b.get().constSlice());
    }

    // OwnedSlice(Box(u32)) via fromArrayList + swap + recursive deinit.
    {
        var list: std.ArrayList(Box(u32)) = .empty;
        defer deinitOwnedList(&list, alloc);
        for (0..3) |i| {
            var item = try Box(u32).init(alloc, @intCast(i * 10));
            errdefer item.deinit(alloc);
            try list.append(alloc, item);
        }
        var os = try OwnedSlice(Box(u32)).fromArrayList(alloc, &list);
        defer os.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 0), list.items.len);
        try std.testing.expectEqual(@as(usize, 3), os.len());
        try std.testing.expectEqual(@as(u32, 20), os.constSlice()[2].get().*);

        var repl = try Box(u32).init(alloc, 999);
        errdefer repl.deinit(alloc);
        var prev = os.swap(1, repl);
        defer prev.deinit(alloc);
        try std.testing.expectEqual(@as(u32, 10), prev.get().*);
        try std.testing.expectEqual(@as(u32, 999), os.constSlice()[1].get().*);
    }

    // OwnedSlice(?Box(u32)).init initializes all slots to null and frees populated ones.
    {
        var opt_slice = try OwnedSlice(?Box(u32)).init(alloc, 4);
        defer opt_slice.deinit(alloc);
        try std.testing.expect(opt_slice.constSlice()[0] == null);
        var b = try Box(u32).init(alloc, 77);
        errdefer b.deinit(alloc);
        const old = opt_slice.swap(2, b);
        try std.testing.expect(old == null);
        try std.testing.expectEqual(@as(u32, 77), opt_slice.constSlice()[2].?.get().*);
    }
}

test "deinitOwnedList, clearOwnedList, deinitOwnedMap, clearOwnedMap, and OOM safety" {
    const alloc = std.testing.allocator;

    // ArrayList(ArrayList(Box(u32))) nested teardown + clear.
    {
        var outer: std.ArrayList(std.ArrayList(Box(u32))) = .empty;
        defer deinitOwnedList(&outer, alloc);

        var inner: std.ArrayList(Box(u32)) = .empty;
        errdefer deinitOwnedList(&inner, alloc);
        var b1 = try Box(u32).init(alloc, 11);
        errdefer b1.deinit(alloc);
        try inner.append(alloc, b1);
        try outer.append(alloc, inner);

        clearOwnedList(&outer, alloc);
        try std.testing.expectEqual(@as(usize, 0), outer.items.len);

        var inner2: std.ArrayList(Box(u32)) = .empty;
        errdefer deinitOwnedList(&inner2, alloc);
        var b2 = try Box(u32).init(alloc, 22);
        errdefer b2.deinit(alloc);
        try inner2.append(alloc, b2);
        try outer.append(alloc, inner2);
    }

    // AutoHashMapUnmanaged(u64, Box(OwnedSlice(u8))) and AutoArrayHashMapUnmanaged(u32, Box(u32)).
    {
        var map: std.AutoHashMapUnmanaged(u64, Box(OwnedSlice(u8))) = .empty;
        defer deinitOwnedMap(&map, alloc);

        var s1 = try OwnedSlice(u8).dupe(alloc, "alpha");
        var b1 = Box(OwnedSlice(u8)).init(alloc, s1) catch |err| {
            s1.deinit(alloc);
            return err;
        };
        map.putNoClobber(alloc, 1, b1) catch |err| {
            b1.deinit(alloc);
            return err;
        };

        var s2 = try OwnedSlice(u8).dupe(alloc, "beta");
        var b2 = Box(OwnedSlice(u8)).init(alloc, s2) catch |err| {
            s2.deinit(alloc);
            return err;
        };
        const displaced = map.fetchPut(alloc, 1, b2) catch |err| {
            b2.deinit(alloc);
            return err;
        };
        if (displaced) |old_kv| {
            var old = old_kv;
            defer old.value.deinit(alloc);
            try std.testing.expectEqualSlices(u8, "alpha", old.value.get().constSlice());
        } else {
            return error.ExpectedExistingEntry;
        }

        clearOwnedMap(&map, alloc);
        try std.testing.expectEqual(@as(u32, 0), map.count());

        var arr_map: std.AutoArrayHashMapUnmanaged(u32, Box(u32)) = .empty;
        defer deinitOwnedMap(&arr_map, alloc);
        var bx = try Box(u32).init(alloc, 55);
        errdefer bx.deinit(alloc);
        try arr_map.putNoClobber(alloc, 7, bx);
        try std.testing.expectEqual(@as(u32, 55), arr_map.getPtr(7).?.get().*);
    }

    // OOM check via FailingAllocator: zero leaks and zero double-frees across every failure point.
    {
        const runOom = struct {
            fn f(a: std.mem.Allocator) !void {
                var list: std.ArrayList(Box(OwnedSlice(u8))) = .empty;
                defer deinitOwnedList(&list, a);
                for (0..4) |_| {
                    var b = blk: {
                        var s = try OwnedSlice(u8).dupe(a, "oom-check");
                        errdefer s.deinit(a);
                        break :blk try Box(OwnedSlice(u8)).init(a, s);
                    };
                    errdefer b.deinit(a);
                    try list.append(a, b);
                }
            }
        }.f;
        try std.testing.checkAllAllocationFailures(alloc, runOom, .{});
    }
}

test "deinitOwned handles error_union payloads and ignores arbitrary user deinit methods" {
    const alloc = std.testing.allocator;

    // 1. Error-union payloads inside ArrayList and Box must be recursively destroyed (0 leaks).
    {
        var list: std.ArrayList(anyerror!Box(u32)) = .empty;
        defer deinitOwnedList(&list, alloc);
        var b_ok = try Box(u32).init(alloc, 123);
        errdefer b_ok.deinit(alloc);
        try list.append(alloc, b_ok);
        try list.append(alloc, error.OutOfMemory);
        try std.testing.expect(typeRequiresOwnedDeinit(anyerror!Box(u32)));

        var b_eu_ok = try Box(anyerror!Box(u32)).init(alloc, try Box(u32).init(alloc, 456));
        defer b_eu_ok.deinit(alloc);
        var b_eu_err = try Box(anyerror!Box(u32)).init(alloc, error.OutOfMemory);
        defer b_eu_err.deinit(alloc);
    }

    // 2. Arbitrary user `pub fn deinit` must NOT override recursive field teardown (prevents
    //    no-op user `deinit` from silently leaking inner owned fields).
    {
        const Leaky = struct {
            inner: Box(u32),
            pub fn deinit(self: *@This()) void {
                _ = self;
            }
        };
        var b = try Box(Leaky).init(alloc, .{ .inner = try Box(u32).init(alloc, 77) });
        defer b.deinit(alloc);

        var list: std.ArrayList(Leaky) = .empty;
        defer deinitOwnedList(&list, alloc);
        try list.append(alloc, .{ .inner = try Box(u32).init(alloc, 88) });
    }

    // 3. Value struct with a custom `pub fn deinit` still counts as non-owning so Box.clone works.
    {
        const ValWithCustomDeinit = struct {
            x: u32,
            pub fn deinit(self: *@This(), tag: u32) void {
                self.x = tag;
            }
        };
        try std.testing.expect(!typeRequiresOwnedDeinit(ValWithCustomDeinit));
        var b1 = try Box(ValWithCustomDeinit).init(alloc, .{ .x = 9 });
        defer b1.deinit(alloc);
        var b2 = try b1.clone(alloc);
        defer b2.deinit(alloc);
        try std.testing.expectEqual(@as(u32, 9), b2.get().x);
    }
}

/// Lock-bound mutex owner for Core Zest: data can only be accessed inside `withLock`.
pub fn Mutex(comptime T: type) type {
    return struct {
        const Self = @This();

        raw: std.atomic.Mutex = .unlocked,
        value: T,

        pub fn init(value: T) Self {
            return .{ .value = value };
        }

        pub fn withLock(
            self: *Self,
            comptime func: anytype,
            ctx: anytype,
        ) @typeInfo(@TypeOf(func)).@"fn".return_type.? {
            while (!self.raw.tryLock()) std.atomic.spinLoopHint();
            defer self.raw.unlock();
            if (@TypeOf(ctx) == void) {
                return func(&self.value);
            } else {
                return func(&self.value, ctx);
            }
        }
    };
}

/// Fixed-capacity structured concurrency scope that joins all spawned tasks before exit.
pub const Scope = struct {
    pub const max_tasks = 16;

    threads: [max_tasks]?std.Thread = @splat(null),
    len: usize = 0,

    pub fn init() Scope {
        return .{};
    }

    pub fn spawn(self: *Scope, comptime func: anytype, args: anytype) !void {
        if (self.len >= max_tasks) return error.ScopeFull;
        const t = try std.Thread.spawn(.{}, func, args);
        self.threads[self.len] = t;
        self.len += 1;
    }

    pub fn waitAll(self: *Scope) void {
        for (self.threads[0..self.len]) |*slot| {
            if (slot.*) |t| {
                t.join();
                slot.* = null;
            }
        }
        self.len = 0;
    }

    pub fn deinit(self: *Scope) void {
        self.waitAll();
    }
};

/// Run `body(&scope, ctx)` (or `body(&scope)` when `ctx` is `{}`) and join all spawned tasks on exit.
pub fn scope(
    comptime body: anytype,
    ctx: anytype,
) @typeInfo(@TypeOf(body)).@"fn".return_type.? {
    var s: Scope = .{};
    defer s.deinit();
    if (@TypeOf(ctx) == void) {
        return body(&s);
    } else {
        return body(&s, ctx);
    }
}

/// Affine structured-concurrency handle wrapping `std.Io.Future(T)`.
///
/// Why: Plain `std.Io.Future(T)` provides zero compile-time leak or borrow safety.
/// Core Zest tracks `std.zest.Future(T)` (and `std.Io.Future(T)`) as an affine `Owner`:
/// every future must be joined via `.await(io)` or `.cancel(io)` on every control-flow
/// path (including `try` early returns), and borrowed stack arguments passed into the
/// spawned task remain read-locked until completion.
///
/// How: Zero-overhead wrapper directly embedding `std.Io.Future(T)` with no extra
/// runtime state or heap allocation.
pub fn Future(comptime T: type) type {
    return struct {
        const Self = @This();

        /// Result type produced when this future completes.
        pub const Result = T;

        raw: std.Io.Future(T),

        /// Waits (yielding the active `std.Io` task/fiber) until the task finishes and
        /// returns its result. Safe to pair with `defer _ = fut.cancel(io);`.
        pub fn await(self: *Self, io: std.Io) T {
            return self.raw.await(io);
        }

        /// Requests cooperative cancellation (`error.Canceled` at the task's next `std.Io`
        /// cancellation point) and waits until the task exits before returning its result.
        /// Idempotent when called after `await` (e.g. from `defer _ = fut.cancel(io);`).
        pub fn cancel(self: *Self, io: std.Io) T {
            return self.raw.cancel(io);
        }
    };
}

/// Spawns `func` with `args` asynchronously on `io` and returns an affine `Future`.
///
/// Why: Provides opportunistic concurrency (may execute inline on single-threaded `Io`
/// backends without failing with `ConcurrencyUnavailable`) while enforcing Core Zest's
/// affine join and Send-safety rules.
pub fn async(
    io: std.Io,
    comptime func: anytype,
    args: std.meta.ArgsTuple(@TypeOf(func)),
) Future(@typeInfo(@TypeOf(func)).@"fn".return_type.?) {
    return .{ .raw = io.async(func, args) };
}

/// Spawns `func` with `args` with guaranteed concurrency on `io` and returns an affine `Future`.
///
/// Why: Required when caller and callee communicate concurrently (e.g. via `Channel` or
/// `AsyncMutex`) so single-threaded backends fail explicitly with `error.ConcurrencyUnavailable`
/// instead of deadlocking.
pub fn concurrent(
    io: std.Io,
    comptime func: anytype,
    args: std.meta.ArgsTuple(@TypeOf(func)),
) std.Io.ConcurrentError!Future(@typeInfo(@TypeOf(func)).@"fn".return_type.?) {
    return .{ .raw = try io.concurrent(func, args) };
}

/// Affine structured-concurrency task group wrapping `std.Io.Group`.
///
/// Why: Lets a scope fan out arbitrary concurrent tasks that safely borrow caller stack
/// state without `Arc` or heap reference counting. Core Zest tracks `TaskGroup` as an
/// affine `Owner` that must be joined via `.await(io)` or `.cancel(io)` on every path
/// (canonically `var g = TaskGroup.init(); defer g.cancel(io); ... try g.await(io);`).
///
/// How: Zero-overhead wrapper directly embedding `std.Io.Group`.
pub const TaskGroup = struct {
    raw: std.Io.Group = .init,

    /// Initializes an empty `TaskGroup` with no pending tasks.
    pub fn init() TaskGroup {
        return .{ .raw = .init };
    }

    /// Spawns `func` with `args` asynchronously into this group.
    /// `func` must return `void` or `std.Io.Cancelable!void`.
    pub fn async(
        self: *TaskGroup,
        io: std.Io,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) void {
        self.raw.async(io, func, args);
    }

    /// Spawns `func` with `args` with guaranteed concurrency into this group.
    /// `func` must return `void` or `std.Io.Cancelable!void`.
    pub fn concurrent(
        self: *TaskGroup,
        io: std.Io,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) std.Io.ConcurrentError!void {
        return self.raw.concurrent(io, func, args);
    }

    /// Blocks until every task spawned in this group finishes, propagating cancellation
    /// requests to member tasks. Safe to pair with `defer group.cancel(io);`.
    pub fn await(self: *TaskGroup, io: std.Io) std.Io.Cancelable!void {
        return self.raw.await(io);
    }

    /// Requests cooperative cancellation on all pending tasks and waits until every
    /// task exits so borrowed stack locals are never accessed after return.
    pub fn cancel(self: *TaskGroup, io: std.Io) void {
        self.raw.cancel(io);
    }
};

/// Send-safe bounded MPMC channel wrapping `std.Io.Queue(T)`.
///
/// Why: Enables safe producer/consumer communication between concurrent tasks without
/// raw shared mutable pointers or OS-thread-blocking locks; full/empty contention yields
/// the executing `std.Io` task/fiber.
///
/// How: Borrows a caller-owned ring buffer `[]T` (classified as a synchronized `View`
/// in Core Zest, which also enforces that `T` is a Send-safe `Value` type and prevents
/// unsynchronized direct access to the backing buffer while the channel is live).
pub fn Channel(comptime T: type) type {
    comptime {
        if (@sizeOf(T) == 0) {
            @compileError("std.zest.Channel requires a non-zero-sized element type");
        }
    }
    return struct {
        const Self = @This();

        /// Element type transmitted through this channel.
        pub const Elem = T;

        raw: std.Io.Queue(T),

        /// Initializes a bounded channel backed by caller-owned `buffer`.
        pub fn init(buffer: []T) Self {
            return .{ .raw = .init(buffer) };
        }

        /// Appends `item` to the channel, yielding if full until space frees up, the
        /// channel is closed (`error.Closed`), or the task is canceled (`error.Canceled`).
        pub fn putOne(self: *Self, io: std.Io, item: T) (std.Io.Cancelable || std.Io.QueueClosedError)!void {
            return self.raw.putOne(io, item);
        }

        /// Receives one item from the channel, yielding if empty until an item arrives,
        /// the channel is closed and drained (`error.Closed`), or the task is canceled (`error.Canceled`).
        pub fn getOne(self: *Self, io: std.Io) (std.Io.Cancelable || std.Io.QueueClosedError)!T {
            return self.raw.getOne(io);
        }

        /// Marks the channel closed and wakes all blocked senders and receivers.
        /// Any items already buffered remain readable via `getOne` before `error.Closed`.
        pub fn close(self: *Self, io: std.Io) void {
            self.raw.close(io);
        }

        /// Returns the fixed buffer capacity in elements of `T`.
        pub fn capacity(self: *const Self) usize {
            return self.raw.capacity();
        }
    };
}

fn AsyncMutexReturn(comptime R: type) type {
    return switch (@typeInfo(R)) {
        .error_union => |eu| (std.Io.Cancelable || eu.error_set)!eu.payload,
        else => std.Io.Cancelable!R,
    };
}

/// Data-owning async mutex wrapping `std.Io.Mutex` and payload `T`.
///
/// Why: Unlike `std.zest.Mutex(T)` (which spins on an atomic flag), `AsyncMutex(T)` uses
/// `std.Io.Mutex` so lock contention yields the active `std.Io` task/fiber instead of
/// burning CPU or blocking carrier threads. Core Zest forbids direct `.raw`/`.value`
/// field access (`zest.core.mutex_bypass`), guaranteeing all accesses hold the lock.
pub fn AsyncMutex(comptime T: type) type {
    return struct {
        const Self = @This();

        raw: std.Io.Mutex = .init,
        value: T,

        /// Initializes an unlocked `AsyncMutex` owning `value`.
        pub fn init(value: T) Self {
            return .{ .value = value };
        }

        /// Acquires the lock (yielding on contention, cancelable via `error.Canceled`),
        /// invokes `func(&self.value)` (or `func(&self.value, ctx)` when `ctx` is non-`void`),
        /// and unlocks on return.
        pub fn withLock(
            self: *Self,
            io: std.Io,
            comptime func: anytype,
            ctx: anytype,
        ) AsyncMutexReturn(@typeInfo(@TypeOf(func)).@"fn".return_type.?) {
            try self.raw.lock(io);
            defer self.raw.unlock(io);
            if (@TypeOf(ctx) == void) {
                return func(&self.value);
            } else {
                return func(&self.value, ctx);
            }
        }

        /// Same as `withLock`, except acquiring the lock does not introduce a cancellation
        /// point (useful inside `defer` cleanup blocks).
        pub fn withLockUncancelable(
            self: *Self,
            io: std.Io,
            comptime func: anytype,
            ctx: anytype,
        ) @typeInfo(@TypeOf(func)).@"fn".return_type.? {
            self.raw.lockUncancelable(io);
            defer self.raw.unlock(io);
            if (@TypeOf(ctx) == void) {
                return func(&self.value);
            } else {
                return func(&self.value, ctx);
            }
        }
    };
}

/// Computes the tagged union returned by `selectFirst(io, tasks)`, with one variant per
/// task spec field whose payload type matches that task function's return type.
pub fn SelectFirstResult(comptime Tasks: type) type {
    const info = switch (@typeInfo(Tasks)) {
        .@"struct" => |s| s,
        else => @compileError("selectFirst expects a struct or tuple of .{ func, args } task specs"),
    };
    const count = info.field_names.len;
    if (count == 0) @compileError("selectFirst requires at least one task");

    var field_types: [count]type = undefined;
    for (info.field_types, &field_types) |spec_ty, *out_ty| {
        const spec_info = switch (@typeInfo(spec_ty)) {
            .@"struct" => |s| s,
            else => @compileError("each selectFirst entry must be a .{ func, args } tuple"),
        };
        if (!spec_info.is_tuple or spec_info.field_types.len != 2) {
            @compileError("each selectFirst entry must be a 2-tuple .{ func, args }");
        }
        const fn_info = switch (@typeInfo(spec_info.field_types[0])) {
            .@"fn" => |f| f,
            else => @compileError("first element of each selectFirst entry must be a function"),
        };
        out_ty.* = fn_info.return_type orelse @compileError("selectFirst task function must have a concrete return type");
    }
    const Tag = @Enum(u32, .exhaustive, info.field_names, &std.simd.iota(u32, count));
    return @Union(.auto, Tag, info.field_names, &field_types, &@splat(.{}));
}

fn SelectWireUnion(comptime Tasks: type, comptime U: type) type {
    if (@sizeOf(U) > 0) return U;
    // `std.Io.Select(U)` routes completions through `std.Io.Queue(U)` which divides by
    // `@sizeOf(U)`. When `U` is zero-sized (e.g. a 1-branch `void` select), append a
    // never-constructed `u8` padding variant so the wire union is non-zero-sized while
    // preserving exact `std.Io.Select` cancellation and concurrency semantics.
    const info = @typeInfo(Tasks).@"struct";
    const count = info.field_names.len;
    const u_info = @typeInfo(U).@"union";
    var wire_names: [count + 1][]const u8 = undefined;
    var wire_types: [count + 1]type = undefined;
    for (u_info.field_names, u_info.field_types, 0..) |fname, fty, i| {
        wire_names[i] = fname;
        wire_types[i] = fty;
    }
    wire_names[count] = "_zest_zst_pad";
    wire_types[count] = u8;
    const WireTag = @Enum(u32, .exhaustive, &wire_names, &std.simd.iota(u32, count + 1));
    return @Union(.auto, WireTag, &wire_names, &wire_types, &@splat(.{}));
}

/// Structured race helper: spawns every `.{ func, args }` branch concurrently via
/// `std.Io.Select`, awaits the first branch to complete, and **cancels and joins all
/// remaining losers** before returning so borrowed stack state is never accessed after return.
///
/// How: Allocates a stack-resident result buffer sized for all branches and uses
/// `defer sel.cancelDiscard()` (which closes the internal queue prior to canceling the
/// group) so losers cannot deadlock even if multiple tasks complete simultaneously.
/// Zero-sized result unions (such as a 1-branch `void` select) transparently route through
/// a non-zero-sized `SelectWireUnion` so `std.Io.Queue` never divides by zero.
pub fn selectFirst(
    io: std.Io,
    tasks: anytype,
) (std.Io.ConcurrentError || std.Io.Cancelable)!SelectFirstResult(@TypeOf(tasks)) {
    const Tasks = @TypeOf(tasks);
    const U = SelectFirstResult(Tasks);
    const WireU = SelectWireUnion(Tasks, U);
    const info = @typeInfo(Tasks).@"struct";
    var buf: [info.field_names.len]WireU = undefined;
    var sel = std.Io.Select(WireU).init(io, &buf);
    defer sel.cancelDiscard();
    inline for (info.field_names) |name| {
        const spec = @field(tasks, name);
        try sel.concurrent(@field(std.Io.Select(WireU).Field, name), spec[0], spec[1]);
    }
    const raw = try sel.await();
    if (comptime WireU == U) {
        return raw;
    }
    inline for (info.field_names) |name| {
        if (raw == @field(std.Io.Select(WireU).Field, name)) {
            return @unionInit(U, name, @field(raw, name));
        }
    }
    unreachable;
}

test "Mutex and Scope basic usage" {
    var m = Mutex(u32).init(10);
    const inc = struct {
        fn run(v: *u32, d: u32) u32 {
            v.* += d;
            return v.*;
        }
    }.run;
    try std.testing.expectEqual(@as(u32, 15), m.withLock(inc, @as(u32, 5)));
}

test "zest Future, async, concurrent, and idempotent cancel after await" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const Helpers = struct {
        fn addConfig(cfg: *const u32, delta: u32) u32 {
            return cfg.* + delta;
        }
        fn setFlag(flag: *std.atomic.Value(u32)) void {
            flag.store(1, .release);
        }
        fn waitUntilCanceled(inner_io: std.Io, done: *std.atomic.Value(u32)) std.Io.Cancelable!u32 {
            defer done.store(1, .release);
            try inner_io.sleep(.fromSeconds(60), .awake);
            return 99;
        }
    };

    var cfg: u32 = 30;
    var f_val: Future(u32) = async(io, Helpers.addConfig, .{ &cfg, 12 });
    defer _ = f_val.cancel(io);
    try std.testing.expectEqual(@as(u32, 42), f_val.await(io));
    // Mutating cfg after await is safe once the future has completed.
    cfg = 100;
    try std.testing.expectEqual(@as(u32, 100), cfg);

    // Void-returning future.
    var flag: std.atomic.Value(u32) = .init(0);
    var f_void: Future(void) = async(io, Helpers.setFlag, .{&flag});
    f_void.await(io);
    try std.testing.expectEqual(@as(u32, 1), flag.load(.acquire));

    // Cancellation path via concurrent future.
    var canceled_done: std.atomic.Value(u32) = .init(0);
    var f_cancel = try concurrent(io, Helpers.waitUntilCanceled, .{ io, &canceled_done });
    try std.testing.expectError(error.Canceled, f_cancel.cancel(io));
    try std.testing.expectEqual(@as(u32, 1), canceled_done.load(.acquire));
}

test "zest TaskGroup async, concurrent, await, and structured cancel" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const Workers = struct {
        fn addAtomic(acc: *std.atomic.Value(u32), val: *const u32) void {
            _ = acc.fetchAdd(val.*, .acq_rel);
        }
        fn sleepCanceled(inner_io: std.Io, exited: *std.atomic.Value(u32)) std.Io.Cancelable!void {
            defer exited.store(1, .release);
            try inner_io.sleep(.fromSeconds(60), .awake);
        }
    };

    var total: std.atomic.Value(u32) = .init(0);
    const a: u32 = 15;
    const b: u32 = 27;
    {
        var group = TaskGroup.init();
        defer group.cancel(io);
        group.async(io, Workers.addAtomic, .{ &total, &a });
        try group.concurrent(io, Workers.addAtomic, .{ &total, &b });
        try group.await(io);
    }
    try std.testing.expectEqual(@as(u32, 42), total.load(.acquire));

    // Structured cancellation joins member tasks before returning.
    var exited: std.atomic.Value(u32) = .init(0);
    {
        var group = TaskGroup.init();
        try group.concurrent(io, Workers.sleepCanceled, .{ io, &exited });
        group.cancel(io);
    }
    try std.testing.expectEqual(@as(u32, 1), exited.load(.acquire));
}

test "zest Channel producer/consumer and close semantics" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const Workers = struct {
        fn producer(inner_io: std.Io, ch: *Channel(u32)) std.Io.Cancelable!void {
            defer ch.close(inner_io);
            var i: u32 = 1;
            while (i <= 10) : (i += 1) {
                ch.putOne(inner_io, i) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
            }
        }
        fn consumer(inner_io: std.Io, ch: *Channel(u32), sum: *std.atomic.Value(u32)) std.Io.Cancelable!void {
            while (true) {
                const item = ch.getOne(inner_io) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
                _ = sum.fetchAdd(item, .acq_rel);
            }
        }
    };

    var buf: [3]u32 = undefined;
    var ch = Channel(u32).init(&buf);
    try std.testing.expectEqual(@as(usize, 3), ch.capacity());

    var sum: std.atomic.Value(u32) = .init(0);
    var group = TaskGroup.init();
    defer group.cancel(io);
    try group.concurrent(io, Workers.producer, .{ io, &ch });
    try group.concurrent(io, Workers.consumer, .{ io, &ch, &sum });
    try group.await(io);

    try std.testing.expectEqual(@as(u32, 55), sum.load(.acquire));
    try std.testing.expectError(error.Closed, ch.getOne(io));
    try std.testing.expectError(error.Closed, ch.putOne(io, 99));
}

test "zest AsyncMutex concurrent updates" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const Workers = struct {
        fn addOne(v: *u32, delta: u32) u32 {
            v.* += delta;
            return v.*;
        }
        fn readVal(v: *u32) u32 {
            return v.*;
        }
        fn worker(inner_io: std.Io, mu: *AsyncMutex(u32), iters: u32) std.Io.Cancelable!void {
            var i: u32 = 0;
            while (i < iters) : (i += 1) {
                _ = try mu.withLock(inner_io, addOne, @as(u32, 1));
            }
        }
    };

    var mu = AsyncMutex(u32).init(0);
    var group = TaskGroup.init();
    defer group.cancel(io);
    try group.concurrent(io, Workers.worker, .{ io, &mu, 200 });
    try group.concurrent(io, Workers.worker, .{ io, &mu, 200 });
    try group.await(io);

    try std.testing.expectEqual(@as(u32, 400), try mu.withLock(io, Workers.readVal, {}));
    try std.testing.expectEqual(@as(u32, 400), mu.withLockUncancelable(io, Workers.readVal, {}));
}

test "zest selectFirst returns winner and cancels+joins losers before return" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const Workers = struct {
        fn fast(cfg: *const u32) u32 {
            return cfg.* + 1;
        }
        fn slow(inner_io: std.Io, loser_joined: *std.atomic.Value(u32)) std.Io.Cancelable!u32 {
            defer loser_joined.store(1, .release);
            try inner_io.sleep(.fromSeconds(60), .awake);
            return 0;
        }
    };

    const cfg: u32 = 41;
    var loser_joined: std.atomic.Value(u32) = .init(0);
    const winner = try selectFirst(io, .{
        .fast = .{ Workers.fast, .{&cfg} },
        .slow = .{ Workers.slow, .{ io, &loser_joined } },
    });

    switch (winner) {
        .fast => |v| try std.testing.expectEqual(@as(u32, 42), v),
        .slow => return error.UnexpectedWinner,
    }
    // Loser MUST have been canceled and joined before selectFirst returned.
    try std.testing.expectEqual(@as(u32, 1), loser_joined.load(.acquire));
}

test "zest selectFirst handles 1-branch void result without ZST division by zero" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const Workers = struct {
        fn setFlag(flag: *std.atomic.Value(u32)) void {
            flag.store(7, .release);
        }
    };

    var flag: std.atomic.Value(u32) = .init(0);
    const winner = try selectFirst(io, .{
        .only = .{ Workers.setFlag, .{&flag} },
    });
    switch (winner) {
        .only => {},
    }
    try std.testing.expectEqual(@as(u32, 7), flag.load(.acquire));
}

test "zest SimIo virtual time travel completes 24h in under 5ms wall clock" {
    const wall_start = std.Io.Clock.awake.now(std.testing.io);

    var sim = SimIo.init(std.testing.allocator, .{
        .seed = 42,
        .schedule_strategy = .random,
        .initial_time_ns = 0,
    });
    defer sim.deinit();
    const io = sim.io();

    const Record = struct {
        id: u8,
        done_ns: i96,
    };
    const State = struct {
        order: [3]Record = undefined,
        len: usize = 0,
    };
    const Workers = struct {
        fn sleepAndRecord(
            inner_io: std.Io,
            state: *State,
            id: u8,
            duration: std.Io.Duration,
        ) std.Io.Cancelable!void {
            try inner_io.sleep(duration, .awake);
            const now = std.Io.Clock.awake.now(inner_io).toNanoseconds();
            state.order[state.len] = .{ .id = id, .done_ns = now };
            state.len += 1;
        }
    };

    var state: State = .{};
    var group = TaskGroup.init();
    defer group.cancel(io);
    try group.concurrent(io, Workers.sleepAndRecord, .{ io, &state, 1, std.Io.Duration.fromSeconds(3600) }); // 1 hour
    try group.concurrent(io, Workers.sleepAndRecord, .{ io, &state, 2, std.Io.Duration.fromSeconds(600) }); // 10 minutes
    try group.concurrent(io, Workers.sleepAndRecord, .{ io, &state, 3, std.Io.Duration.fromSeconds(86400) }); // 1 day
    try group.await(io);

    const wall_elapsed_ns = wall_start.durationTo(std.Io.Clock.awake.now(std.testing.io)).toNanoseconds();
    try std.testing.expect(wall_elapsed_ns < 5 * std.time.ns_per_ms);

    try std.testing.expectEqual(@as(usize, 3), state.len);
    try std.testing.expectEqual(@as(u8, 2), state.order[0].id);
    try std.testing.expectEqual(@as(i96, 600 * std.time.ns_per_s), state.order[0].done_ns);
    try std.testing.expectEqual(@as(u8, 1), state.order[1].id);
    try std.testing.expectEqual(@as(i96, 3600 * std.time.ns_per_s), state.order[1].done_ns);
    try std.testing.expectEqual(@as(u8, 3), state.order[2].id);
    try std.testing.expectEqual(@as(i96, 86_400_000_000_000), state.order[2].done_ns);
    try std.testing.expectEqual(@as(i96, 86_400_000_000_000), sim.nowNs());

    const st = sim.stats();
    try std.testing.expectEqual(@as(u64, 3), st.tasks_spawned);
    try std.testing.expectEqual(@as(u64, 3), st.tasks_completed);
    try std.testing.expectEqual(@as(u64, 3), st.virtual_sleeps);
    try std.testing.expectEqual(@as(i96, 86_400_000_000_000), st.current_time_ns);
}

test "zest SimIo bounded Channel multiple producers and consumers" {
    var sim = SimIo.init(std.testing.allocator, .{ .seed = 1337, .schedule_strategy = .random });
    defer sim.deinit();
    const io = sim.io();

    const Workers = struct {
        fn producer(
            inner_io: std.Io,
            ch: *Channel(u32),
            start_val: u32,
            count: u32,
            remaining_producers: *std.atomic.Value(u32),
        ) std.Io.Cancelable!void {
            defer {
                if (remaining_producers.fetchSub(1, .acq_rel) == 1) {
                    ch.close(inner_io);
                }
            }
            var i: u32 = 0;
            while (i < count) : (i += 1) {
                ch.putOne(inner_io, start_val + i) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
            }
        }
        fn consumer(
            inner_io: std.Io,
            ch: *Channel(u32),
            sum: *std.atomic.Value(u64),
            consumed: *std.atomic.Value(u32),
        ) std.Io.Cancelable!void {
            while (true) {
                const item = ch.getOne(inner_io) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
                _ = sum.fetchAdd(item, .acq_rel);
                _ = consumed.fetchAdd(1, .acq_rel);
            }
        }
    };

    var buf: [4]u32 = undefined;
    var ch = Channel(u32).init(&buf);
    var remaining_producers: std.atomic.Value(u32) = .init(4);
    var sum: std.atomic.Value(u64) = .init(0);
    var consumed: std.atomic.Value(u32) = .init(0);

    var group = TaskGroup.init();
    defer group.cancel(io);
    // 4 producers * 25 items = 100 items: 1..=100, sum = 5050.
    try group.concurrent(io, Workers.producer, .{ io, &ch, 1, 25, &remaining_producers });
    try group.concurrent(io, Workers.producer, .{ io, &ch, 26, 25, &remaining_producers });
    try group.concurrent(io, Workers.producer, .{ io, &ch, 51, 25, &remaining_producers });
    try group.concurrent(io, Workers.producer, .{ io, &ch, 76, 25, &remaining_producers });
    // 3 concurrent consumers draining the capacity-4 channel.
    try group.concurrent(io, Workers.consumer, .{ io, &ch, &sum, &consumed });
    try group.concurrent(io, Workers.consumer, .{ io, &ch, &sum, &consumed });
    try group.concurrent(io, Workers.consumer, .{ io, &ch, &sum, &consumed });
    try group.await(io);

    try std.testing.expectEqual(@as(u32, 100), consumed.load(.acquire));
    try std.testing.expectEqual(@as(u64, 5050), sum.load(.acquire));
    try std.testing.expectError(error.Closed, ch.getOne(io));
    try std.testing.expect(sim.stats().futex_waits > 0);
    try std.testing.expect(sim.stats().futex_wakes > 0);
}

test "zest SimIo AsyncMutex contention with 8 concurrent tasks and sleeps" {
    var sim = SimIo.init(std.testing.allocator, .{ .seed = 9001, .schedule_strategy = .random });
    defer sim.deinit();
    const io = sim.io();

    const Workers = struct {
        fn incWithYield(v: *u64, inner_io: std.Io) std.Io.Cancelable!void {
            const cur = v.*;
            // Sleep while holding the mutex to force deterministic contention across fibers.
            try inner_io.sleep(.fromMicroseconds(10), .awake);
            v.* = cur + 1;
        }
        fn readVal(v: *u64) u64 {
            return v.*;
        }
        fn worker(inner_io: std.Io, mu: *AsyncMutex(u64), iters: u32) std.Io.Cancelable!void {
            var i: u32 = 0;
            while (i < iters) : (i += 1) {
                try mu.withLock(inner_io, incWithYield, inner_io);
                try inner_io.sleep(.zero, .awake);
            }
        }
    };

    var mu = AsyncMutex(u64).init(0);
    var group = TaskGroup.init();
    defer group.cancel(io);
    var t: u32 = 0;
    while (t < 8) : (t += 1) {
        try group.concurrent(io, Workers.worker, .{ io, &mu, 50 });
    }
    try group.await(io);

    try std.testing.expectEqual(@as(u64, 400), try mu.withLock(io, Workers.readVal, {}));
    try std.testing.expectEqual(@as(i96, 400 * 10 * std.time.ns_per_us), sim.nowNs());
    try std.testing.expect(sim.stats().futex_waits > 0);
}

test "zest SimIo TaskGroup selectFirst races fast 10ms vs slow 10h and cancels loser" {
    var sim = SimIo.init(std.testing.allocator, .{ .seed = 777, .schedule_strategy = .random });
    defer sim.deinit();
    const io = sim.io();

    const Workers = struct {
        fn fast(inner_io: std.Io) std.Io.Cancelable!u32 {
            try inner_io.sleep(.fromMilliseconds(10), .awake);
            return 101;
        }
        fn slow(inner_io: std.Io, canceled_flag: *std.atomic.Value(u32)) std.Io.Cancelable!u32 {
            defer canceled_flag.store(1, .release);
            try inner_io.sleep(.fromSeconds(10 * 3600), .awake);
            return 999;
        }
    };

    var canceled_flag: std.atomic.Value(u32) = .init(0);
    const winner = try selectFirst(io, .{
        .fast = .{ Workers.fast, .{io} },
        .slow = .{ Workers.slow, .{ io, &canceled_flag } },
    });

    switch (winner) {
        .fast => |res| try std.testing.expectEqual(@as(u32, 101), try res),
        .slow => return error.UnexpectedWinner,
    }
    try std.testing.expectEqual(@as(u32, 1), canceled_flag.load(.acquire));
    try std.testing.expectEqual(@as(i96, 10 * std.time.ns_per_ms), sim.nowNs());
    try std.testing.expect(sim.stats().tasks_canceled >= 1);
}

test "zest SimIo bit-for-bit seed reproducibility and interleaving diversity" {
    const TraceEvent = struct {
        task_id: u8,
        step: u8,
        rand_byte: u8,
        time_ns: i96,
    };

    const Harness = struct {
        const TraceLog = struct {
            events: [96]TraceEvent = undefined,
            len: usize = 0,
            checksum: u64 = 0,

            fn append(self: *@This(), ev: TraceEvent) void {
                self.events[self.len] = ev;
                self.len += 1;
            }
        };

        const Ctx = struct {
            io: std.Io,
            mu: *AsyncMutex(TraceLog),
            ch: *Channel(u32),
            remaining_senders: *std.atomic.Value(u32),
            consumed_sum: *std.atomic.Value(u64),
        };

        fn record(log: *TraceLog, ev: TraceEvent) void {
            log.append(ev);
        }

        fn addCheck(log: *TraceLog, val: u64) void {
            log.checksum += val;
        }

        fn senderTask(ctx: *const Ctx, id: u8) std.Io.Cancelable!void {
            defer {
                if (ctx.remaining_senders.fetchSub(1, .acq_rel) == 1) {
                    ctx.ch.close(ctx.io);
                }
            }
            var step: u8 = 0;
            while (step < 4) : (step += 1) {
                var rbuf: [1]u8 = undefined;
                ctx.io.random(&rbuf);
                const delay_us: i64 = @as(i64, rbuf[0] % 5) + 1;
                try ctx.io.sleep(.fromMicroseconds(delay_us), .awake);
                const now = std.Io.Clock.awake.now(ctx.io).toNanoseconds();
                try ctx.mu.withLock(ctx.io, record, TraceEvent{
                    .task_id = id,
                    .step = step,
                    .rand_byte = rbuf[0],
                    .time_ns = now,
                });
                const val: u32 = @as(u32, id) * 10 + step + 1;
                ctx.ch.putOne(ctx.io, val) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
            }
        }

        fn receiverTask(ctx: *const Ctx, id: u8) std.Io.Cancelable!void {
            var step: u8 = 0;
            while (true) : (step += 1) {
                const item = ctx.ch.getOne(ctx.io) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
                var rbuf: [1]u8 = undefined;
                ctx.io.random(&rbuf);
                const now = std.Io.Clock.awake.now(ctx.io).toNanoseconds();
                try ctx.mu.withLock(ctx.io, record, TraceEvent{
                    .task_id = id,
                    .step = step,
                    .rand_byte = rbuf[0],
                    .time_ns = now,
                });
                try ctx.mu.withLock(ctx.io, addCheck, @as(u64, item));
                _ = ctx.consumed_sum.fetchAdd(item, .acq_rel);
            }
        }

        fn runSeed(seed: u64) !struct { log: TraceLog, end_ns: i96, sum: u64 } {
            var sim = SimIo.init(std.testing.allocator, .{
                .seed = seed,
                .schedule_strategy = .random,
            });
            defer sim.deinit();
            const io = sim.io();

            var mu = AsyncMutex(TraceLog).init(.{});
            var buf: [2]u32 = undefined;
            var ch = Channel(u32).init(&buf);
            var remaining_senders: std.atomic.Value(u32) = .init(4);
            var consumed_sum: std.atomic.Value(u64) = .init(0);
            const ctx: Ctx = .{
                .io = io,
                .mu = &mu,
                .ch = &ch,
                .remaining_senders = &remaining_senders,
                .consumed_sum = &consumed_sum,
            };

            var group = TaskGroup.init();
            defer group.cancel(io);
            // 4 senders + 2 receivers = 6 concurrent tasks.
            try group.concurrent(io, senderTask, .{ &ctx, 1 });
            try group.concurrent(io, senderTask, .{ &ctx, 2 });
            try group.concurrent(io, senderTask, .{ &ctx, 3 });
            try group.concurrent(io, senderTask, .{ &ctx, 4 });
            try group.concurrent(io, receiverTask, .{ &ctx, 10 });
            try group.concurrent(io, receiverTask, .{ &ctx, 11 });
            try group.await(io);

            const readLog = struct {
                fn get(l: *TraceLog) TraceLog {
                    return l.*;
                }
            }.get;
            return .{
                .log = try mu.withLock(io, readLog, {}),
                .end_ns = sim.nowNs(),
                .sum = consumed_sum.load(.acquire),
            };
        }
    };

    // Expected sum: for id in 1..=4, step in 0..4 => sum(id*10 + step + 1)
    // = 4*(10+20+30+40) + 4*(1+2+3+4) = 400 + 40 = 440.
    const run_a = try Harness.runSeed(0xCAFE_BABE);
    const run_b = try Harness.runSeed(0xCAFE_BABE);

    try std.testing.expectEqual(@as(u64, 440), run_a.sum);
    try std.testing.expectEqual(@as(u64, 440), run_a.log.checksum);
    try std.testing.expectEqual(@as(usize, 32), run_a.log.len); // 16 sends + 16 recvs
    try std.testing.expectEqual(run_a.end_ns, run_b.end_ns);
    try std.testing.expectEqual(run_a.log.len, run_b.log.len);
    for (run_a.log.events[0..run_a.log.len], run_b.log.events[0..run_b.log.len]) |ea, eb| {
        try std.testing.expectEqual(ea, eb);
    }

    // Across 10 distinct seeds, all produce the exact invariant sum (440) while exploring
    // genuinely distinct interleavings (task_id order sequences).
    var distinct_orders: usize = 0;
    var first_order: [32]u8 = undefined;
    var seed_idx: u64 = 1;
    while (seed_idx <= 10) : (seed_idx += 1) {
        const res = try Harness.runSeed(seed_idx *% 0x9E37_79B9_7F4A_7C15);
        try std.testing.expectEqual(@as(u64, 440), res.sum);
        try std.testing.expectEqual(@as(u64, 440), res.log.checksum);
        try std.testing.expectEqual(@as(usize, 32), res.log.len);

        var cur_order: [32]u8 = undefined;
        for (res.log.events[0..32], 0..) |ev, i| {
            cur_order[i] = ev.task_id;
        }
        if (seed_idx == 1) {
            first_order = cur_order;
            distinct_orders = 1;
        } else if (!std.mem.eql(u8, &first_order, &cur_order)) {
            distinct_orders += 1;
        }
    }
    try std.testing.expect(distinct_orders >= 5);
}

test "zest SimIo cancel protection, recancel, and futexWaitTimeout virtual deadline" {
    var sim = SimIo.init(std.testing.allocator, .{
        .seed = 2026,
        .schedule_strategy = .fifo,
        .initial_time_ns = 1_000_000,
    });
    defer sim.deinit();
    const io = sim.io();

    const Workers = struct {
        fn protectedTask(
            inner_io: std.Io,
            protected_completed: *std.atomic.Value(u32),
            saw_first_cancel: *std.atomic.Value(u32),
            saw_recancel: *std.atomic.Value(u32),
        ) std.Io.Cancelable!void {
            // Protected section must finish its full 20ms virtual sleep despite cancel at t=+5ms.
            {
                const old = inner_io.swapCancelProtection(.blocked);
                defer _ = inner_io.swapCancelProtection(old);
                try inner_io.sleep(.fromMilliseconds(20), .awake);
                protected_completed.store(1, .release);
            }
            // Now unblocked: first cancelation point must observe error.Canceled.
            inner_io.checkCancel() catch |err| switch (err) {
                error.Canceled => {
                    saw_first_cancel.store(1, .release);
                    // One-shot: next checkCancel without recancel must succeed.
                    try inner_io.checkCancel();
                    // Re-arm cancellation and observe it again.
                    inner_io.recancel();
                    inner_io.checkCancel() catch |err2| switch (err2) {
                        error.Canceled => {
                            saw_recancel.store(1, .release);
                            return error.Canceled;
                        },
                    };
                },
            };
        }
    };

    var protected_completed: std.atomic.Value(u32) = .init(0);
    var saw_first_cancel: std.atomic.Value(u32) = .init(0);
    var saw_recancel: std.atomic.Value(u32) = .init(0);

    var fut = try concurrent(io, Workers.protectedTask, .{
        io,
        &protected_completed,
        &saw_first_cancel,
        &saw_recancel,
    });
    // Sleep 5ms, then cancel while protectedTask is inside its 20ms cancel-protected sleep.
    try io.sleep(.fromMilliseconds(5), .awake);
    try std.testing.expectEqual(@as(i96, 1_000_000 + 5 * std.time.ns_per_ms), sim.nowNs());
    try std.testing.expectError(error.Canceled, fut.cancel(io));

    try std.testing.expectEqual(@as(u32, 1), protected_completed.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), saw_first_cancel.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), saw_recancel.load(.acquire));
    // Virtual clock must have advanced to 1ms + 20ms for the protected sleep!
    try std.testing.expectEqual(@as(i96, 1_000_000 + 20 * std.time.ns_per_ms), sim.nowNs());

    // Now verify futexWaitTimeout wakes precisely at the virtual deadline.
    var futex_word: u32 = 42;
    const before_ns = sim.nowNs();
    try io.futexWaitTimeout(u32, &futex_word, 42, .{
        .duration = .{ .raw = .fromMilliseconds(35), .clock = .awake },
    });
    try std.testing.expectEqual(before_ns + 35 * std.time.ns_per_ms, sim.nowNs());

    // Also verify Io.Event.waitTimeout returns error.Timeout at exact virtual deadline.
    var ev: std.Io.Event = .unset;
    const ev_start = sim.nowNs();
    try std.testing.expectError(error.Timeout, ev.waitTimeout(io, .{
        .duration = .{ .raw = .fromMilliseconds(15), .clock = .awake },
    }));
    try std.testing.expectEqual(ev_start + 15 * std.time.ns_per_ms, sim.nowNs());
}

test "zest SimIo edge cases: cancel never-started, cancel finished, large aligned args, nested group cancel" {
    var sim = SimIo.init(std.testing.allocator, .{ .seed = 1234, .schedule_strategy = .fifo });
    defer sim.deinit();
    const io = sim.io();

    const LargeAligned = struct {
        data: [2048]u8 align(64),
    };
    const Workers = struct {
        fn checkCancelImmediate(inner_io: std.Io) std.Io.Cancelable!u32 {
            try inner_io.checkCancel();
            return 7;
        }
        fn instantVal() u32 {
            return 55;
        }
        fn transformLarge(in: LargeAligned) LargeAligned {
            var out = in;
            out.data[0] ^= 0xFF;
            out.data[2047] ^= 0xAA;
            return out;
        }
        fn innerSleep(inner_io: std.Io, exited: *std.atomic.Value(u32)) std.Io.Cancelable!void {
            defer exited.store(1, .release);
            try inner_io.sleep(.fromSeconds(3600), .awake);
        }
        fn outerAwaitingGroup(inner_io: std.Io, inner_exited: *std.atomic.Value(u32)) std.Io.Cancelable!u32 {
            var g = TaskGroup.init();
            defer g.cancel(inner_io);
            g.concurrent(inner_io, innerSleep, .{ inner_io, inner_exited }) catch return 0;
            try g.await(inner_io);
            return 99;
        }
    };

    // 1. Cancel a never-started future (still queued in FIFO ready_queue).
    var f_never = try concurrent(io, Workers.checkCancelImmediate, .{io});
    try std.testing.expectError(error.Canceled, f_never.cancel(io));

    // 2. Cancel an already-completed future (yield to let it complete first).
    var f_done = try concurrent(io, Workers.instantVal, .{});
    try io.sleep(.zero, .awake);
    try std.testing.expectEqual(@as(u32, 55), f_done.cancel(io));

    // 3. Large (2 KiB) and over-aligned (align(64)) context and result buffers.
    var payload: LargeAligned = .{ .data = @splat(0x5A) };
    payload.data[0] = 0x0F;
    payload.data[2047] = 0x55;
    var f_big = try concurrent(io, Workers.transformLarge, .{payload});
    const res_big = f_big.await(io);
    try std.testing.expectEqual(@as(u8, 0xF0), res_big.data[0]);
    try std.testing.expectEqual(@as(u8, 0xFF), res_big.data[2047]);
    try std.testing.expectEqual(@as(u8, 0x5A), res_big.data[100]);

    // 4. Nested TaskGroup cancellation propagation.
    var inner_exited: std.atomic.Value(u32) = .init(0);
    var f_nested = try concurrent(io, Workers.outerAwaitingGroup, .{ io, &inner_exited });
    try io.sleep(.fromMilliseconds(1), .awake);
    try std.testing.expectError(error.Canceled, f_nested.cancel(io));
    try std.testing.expectEqual(@as(u32, 1), inner_exited.load(.acquire));
    try std.testing.expectEqual(@as(i96, std.time.ns_per_ms), sim.nowNs());
}

test "zest SimIo FIFO vs LIFO order, randomSecure determinism, max_context_switches, and futex tombstone stress" {
    const OrderRecorder = struct {
        buf: [4]u8 = undefined,
        len: usize = 0,
        fn push(self: *@This(), id: u8) void {
            self.buf[self.len] = id;
            self.len += 1;
        }
    };

    // FIFO order: spawned 1, 2, 3 -> runs 1, 2, 3.
    {
        var sim = SimIo.init(std.testing.allocator, .{
            .schedule_strategy = .fifo,
            .max_context_switches = 64,
        });
        defer sim.deinit();
        const io = sim.io();
        var rec: OrderRecorder = .{};
        var g = TaskGroup.init();
        defer g.cancel(io);
        try g.concurrent(io, OrderRecorder.push, .{ &rec, 1 });
        try g.concurrent(io, OrderRecorder.push, .{ &rec, 2 });
        try g.concurrent(io, OrderRecorder.push, .{ &rec, 3 });
        try g.await(io);
        try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3 }, rec.buf[0..rec.len]);
    }

    // LIFO order: spawned 1, 2, 3 -> runs 3, 2, 1.
    {
        var sim = SimIo.init(std.testing.allocator, .{
            .schedule_strategy = .lifo,
            .max_context_switches = 64,
        });
        defer sim.deinit();
        const io = sim.io();
        var rec: OrderRecorder = .{};
        var g = TaskGroup.init();
        defer g.cancel(io);
        try g.concurrent(io, OrderRecorder.push, .{ &rec, 1 });
        try g.concurrent(io, OrderRecorder.push, .{ &rec, 2 });
        try g.concurrent(io, OrderRecorder.push, .{ &rec, 3 });
        try g.await(io);
        try std.testing.expectEqualSlices(u8, &.{ 3, 2, 1 }, rec.buf[0..rec.len]);
    }

    // Deterministic `randomSecure` across identical seeds + distinct futex address tombstone stress.
    var r1: [32]u8 = undefined;
    var r2: [32]u8 = undefined;
    {
        var sim1 = SimIo.init(std.testing.allocator, .{ .seed = 0xDEADBEEF });
        defer sim1.deinit();
        try sim1.io().randomSecure(&r1);

        var sim2 = SimIo.init(std.testing.allocator, .{ .seed = 0xDEADBEEF });
        defer sim2.deinit();
        try sim2.io().randomSecure(&r2);
        try std.testing.expectEqualSlices(u8, &r1, &r2);

        // Stress 256 distinct futex addresses inserting and removing via virtual timeouts
        // to ensure open-addressing tombstones never exhaust `futex_queues`.
        var words: [256]u32 = @splat(0);
        const io2 = sim2.io();
        for (&words) |*w| {
            try io2.futexWaitTimeout(u32, w, 0, .{
                .duration = .{ .raw = .fromNanoseconds(10), .clock = .awake },
            });
        }
        try std.testing.expectEqual(@as(i96, 256 * 10), sim2.nowNs());
    }
}

test "zest SimIo fiber_stack_size clamps minimum and avoids maxInt alignment overflow" {
    // Small stack sizes clamp cleanly to >= 16 KiB and 16-byte alignment.
    {
        var sim_small = SimIo.init(std.testing.allocator, .{ .fiber_stack_size = 0 });
        defer sim_small.deinit();
        const io = sim_small.io();
        const work = struct {
            fn f() u32 {
                return 123;
            }
        }.f;
        var fut = try concurrent(io, work, .{});
        try std.testing.expectEqual(@as(u32, 123), fut.await(io));
    }

    // Near-maxInt(usize) stack size must NOT panic with integer overflow in SimIo.init!
    // (No task is spawned so no allocation of maxInt bytes is attempted.)
    {
        var sim_huge = SimIo.init(std.testing.allocator, .{
            .fiber_stack_size = std.math.maxInt(usize),
        });
        defer sim_huge.deinit();
        try std.testing.expectEqual(@as(i96, 0), sim_huge.nowNs());
    }
    {
        var sim_huge2 = SimIo.init(std.testing.allocator, .{
            .fiber_stack_size = std.math.maxInt(usize) - 7,
        });
        defer sim_huge2.deinit();
        try std.testing.expectEqual(@as(i96, 0), sim_huge2.nowNs());
    }

    // `fiber_stack_size = maxInt(usize)` with `guard_pages = true` must NOT overflow usize
    // when aligning up and prepending the guard page; `concurrent` returns ConcurrencyUnavailable
    // cleanly and `deinit` asserts `mapped_stacks == 0`.
    {
        var sim_guarded_huge = SimIo.init(std.testing.allocator, .{
            .fiber_stack_size = std.math.maxInt(usize),
            .guard_pages = true,
            .measure_stack_watermark = true,
        });
        defer sim_guarded_huge.deinit();
        const io = sim_guarded_huge.io();
        const work = struct {
            fn f() u32 {
                return 7;
            }
        }.f;
        try std.testing.expectError(error.ConcurrencyUnavailable, concurrent(io, work, .{}));
        try std.testing.expectEqual(@as(u64, 0), sim_guarded_huge.stats().tasks_spawned);
        try std.testing.expectEqual(@as(usize, 0), sim_guarded_huge.stats().peak_fiber_stack_bytes);
    }
}

test "zest SimIo remains safely movable after tasks finish" {
    const Helpers = struct {
        fn sleepMs(inner_io: std.Io, ms: i64) std.Io.Cancelable!u32 {
            try inner_io.sleep(.fromMilliseconds(ms), .awake);
            return @intCast(ms);
        }
        fn makeWarmedSim(gpa: std.mem.Allocator) !SimIo {
            var sim = SimIo.init(gpa, .{ .seed = 55 });
            errdefer sim.deinit();
            const io = sim.io();
            var fut = try concurrent(io, sleepMs, .{ io, 10 });
            const r = try fut.await(io);
            try std.testing.expectEqual(@as(u32, 10), r);
            // Return `sim` by value after tasks finished -> moves `sim` to caller's frame!
            return sim;
        }
    };

    var moved_sim = try Helpers.makeWarmedSim(std.testing.allocator);
    defer moved_sim.deinit();
    try std.testing.expectEqual(@as(i96, 10 * std.time.ns_per_ms), moved_sim.nowNs());

    const io2 = moved_sim.io();
    var fut2 = try concurrent(io2, Helpers.sleepMs, .{ io2, 25 });
    const r2 = try fut2.await(io2);
    try std.testing.expectEqual(@as(u32, 25), r2);
    try std.testing.expectEqual(@as(i96, 35 * std.time.ns_per_ms), moved_sim.nowNs());
}

test "zest SimIo guard_pages and measure_stack_watermark tracking and stack recycling" {
    const stack_size: usize = 64 * 1024;
    const Workers = struct {
        noinline fn heavyStackTask(inner_io: std.Io) std.Io.Cancelable!u32 {
            var buf: [4096]u8 = undefined;
            // Prevent LLVM SROA in ReleaseFast/ReleaseSafe from shrinking `buf` to 3 scalar slots.
            std.mem.doNotOptimizeAway(&buf);
            const vol: [*]volatile u8 = &buf;
            vol[0] = 0x11;
            vol[2048] = 0x22;
            vol[4095] = 0x33;
            try inner_io.sleep(.fromMilliseconds(1), .awake);
            return @as(u32, vol[0]) + @as(u32, vol[2048]) + @as(u32, vol[4095]);
        }

        noinline fn lightStackTask(x: u32) u32 {
            return x * 3 + 1;
        }

        fn addToMutex(v: *u64, delta: u64) void {
            v.* += delta;
        }

        fn producer(
            inner_io: std.Io,
            ch: *Channel(u32),
            val: u32,
            remaining: *std.atomic.Value(u32),
        ) std.Io.Cancelable!void {
            defer {
                if (remaining.fetchSub(1, .acq_rel) == 1) ch.close(inner_io);
            }
            try inner_io.sleep(.fromMicroseconds(val * 10), .awake);
            ch.putOne(inner_io, val) catch |err| switch (err) {
                error.Closed => return,
                error.Canceled => return error.Canceled,
            };
        }

        fn consumer(inner_io: std.Io, ch: *Channel(u32), mu: *AsyncMutex(u64)) std.Io.Cancelable!void {
            while (true) {
                const item = ch.getOne(inner_io) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
                try mu.withLock(inner_io, addToMutex, @as(u64, item));
            }
        }
    };

    // 1. Default (`measure_stack_watermark = false`) reports 0 watermark bytes.
    {
        var sim_off = SimIo.init(std.testing.allocator, .{ .seed = 1 });
        defer sim_off.deinit();
        const io = sim_off.io();
        var f = try concurrent(io, Workers.lightStackTask, .{10});
        try std.testing.expectEqual(@as(u32, 31), f.await(io));
        try std.testing.expectEqual(@as(usize, 0), sim_off.stats().peak_fiber_stack_bytes);
        try std.testing.expectEqual(@as(usize, 0), sim_off.stats().last_fiber_stack_bytes);
    }

    // 2. Guard pages + watermark tracking + stack recycling accuracy.
    {
        var sim = SimIo.init(std.testing.allocator, .{
            .seed = 42,
            .schedule_strategy = .fifo,
            .fiber_stack_size = stack_size,
            .guard_pages = true,
            .measure_stack_watermark = true,
        });
        defer sim.deinit();
        const io = sim.io();

        // Phase A: heavy stack fiber (> 4 KiB frame).
        var f_heavy = try concurrent(io, Workers.heavyStackTask, .{io});
        try std.testing.expectEqual(@as(u32, 0x11 + 0x22 + 0x33), try f_heavy.await(io));
        const st_heavy = sim.stats();
        try std.testing.expect(st_heavy.last_fiber_stack_bytes >= 4096);
        try std.testing.expect(st_heavy.last_fiber_stack_bytes < stack_size);
        try std.testing.expectEqual(st_heavy.last_fiber_stack_bytes, st_heavy.peak_fiber_stack_bytes);

        // Phase B: light fiber reuses the exact recycled guarded stack; watermark MUST reset
        // so `last_fiber_stack_bytes` drops sharply while `peak_fiber_stack_bytes` stays high!
        var f_light = try concurrent(io, Workers.lightStackTask, .{14});
        try std.testing.expectEqual(@as(u32, 43), f_light.await(io));
        const st_light = sim.stats();
        try std.testing.expect(st_light.last_fiber_stack_bytes > 0);
        try std.testing.expect(st_light.last_fiber_stack_bytes < st_heavy.last_fiber_stack_bytes);
        try std.testing.expectEqual(st_heavy.peak_fiber_stack_bytes, st_light.peak_fiber_stack_bytes);

        // Phase C: concurrent TaskGroup with Channel, AsyncMutex, and sleep on guarded stacks.
        var buf: [4]u32 = undefined;
        var ch = Channel(u32).init(&buf);
        var mu = AsyncMutex(u64).init(0);
        var remaining: std.atomic.Value(u32) = .init(8);
        var group = TaskGroup.init();
        defer group.cancel(io);
        var i: u32 = 1;
        while (i <= 8) : (i += 1) {
            try group.concurrent(io, Workers.producer, .{ io, &ch, i, &remaining });
        }
        var c: u32 = 0;
        while (c < 4) : (c += 1) {
            try group.concurrent(io, Workers.consumer, .{ io, &ch, &mu });
        }
        try group.await(io);

        const readVal = struct {
            fn f(v: *u64) u64 {
                return v.*;
            }
        }.f;
        try std.testing.expectEqual(@as(u64, 36), try mu.withLock(io, readVal, {}));
        const st_final = sim.stats();
        try std.testing.expectEqual(@as(u64, 14), st_final.tasks_completed);
        try std.testing.expect(st_final.peak_fiber_stack_bytes >= st_heavy.peak_fiber_stack_bytes);
        try std.testing.expect(st_final.peak_fiber_stack_bytes < stack_size);
    }
}

test "zest SimIo 1000-fiber stress with Channel, AsyncMutex, virtual sleeps, guard pages, and watermark" {
    const num_producers: u32 = 500;
    const num_consumers: u32 = 500;
    const total_fibers: u64 = num_producers + num_consumers;
    const stack_size: usize = 64 * 1024;

    const wall_start = std.Io.Clock.awake.now(std.testing.io);

    var sim = SimIo.init(std.testing.allocator, .{
        .seed = 20260417,
        .schedule_strategy = .random,
        .fiber_stack_size = stack_size,
        .guard_pages = true,
        .measure_stack_watermark = true,
    });
    defer sim.deinit();
    const io = sim.io();

    const Workers = struct {
        fn addItem(total: *u64, item: u64) void {
            total.* += item;
        }
        fn readTotal(total: *u64) u64 {
            return total.*;
        }
        fn producer(
            inner_io: std.Io,
            ch: *Channel(u32),
            id: u32,
            remaining: *std.atomic.Value(u32),
        ) std.Io.Cancelable!void {
            defer {
                if (remaining.fetchSub(1, .acq_rel) == 1) {
                    ch.close(inner_io);
                }
            }
            const delay_us: i64 = @intCast(((id % 17) + 1) * 10);
            try inner_io.sleep(.fromMicroseconds(delay_us), .awake);
            ch.putOne(inner_io, id) catch |err| switch (err) {
                error.Closed => return,
                error.Canceled => return error.Canceled,
            };
        }
        fn consumer(
            inner_io: std.Io,
            ch: *Channel(u32),
            mu: *AsyncMutex(u64),
        ) std.Io.Cancelable!void {
            while (true) {
                const item = ch.getOne(inner_io) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
                try inner_io.sleep(.fromMicroseconds(5), .awake);
                try mu.withLock(inner_io, addItem, @as(u64, item));
            }
        }
    };

    var ch_buf: [16]u32 = undefined;
    var ch = Channel(u32).init(&ch_buf);
    var mu = AsyncMutex(u64).init(0);
    var remaining: std.atomic.Value(u32) = .init(num_producers);

    var group = TaskGroup.init();
    defer group.cancel(io);

    var id: u32 = 1;
    while (id <= num_producers) : (id += 1) {
        try group.concurrent(io, Workers.producer, .{ io, &ch, id, &remaining });
    }
    var ci: u32 = 0;
    while (ci < num_consumers) : (ci += 1) {
        try group.concurrent(io, Workers.consumer, .{ io, &ch, &mu });
    }
    try group.await(io);

    const wall_elapsed_ns = wall_start.durationTo(std.Io.Clock.awake.now(std.testing.io)).toNanoseconds();

    const expected_sum: u64 = (@as(u64, num_producers) * (@as(u64, num_producers) + 1)) / 2;
    try std.testing.expectEqual(expected_sum, try mu.withLock(io, Workers.readTotal, {}));

    const st = sim.stats();
    try std.testing.expectEqual(total_fibers, st.tasks_spawned);
    try std.testing.expectEqual(total_fibers, st.tasks_completed);
    try std.testing.expect(st.peak_fiber_stack_bytes > 0);
    try std.testing.expect(st.peak_fiber_stack_bytes < stack_size);
    try std.testing.expect(st.futex_waits > 0);
    try std.testing.expect(st.futex_wakes > 0);
    // 1,000 cooperative fibers should complete in milliseconds of real wall-clock time.
    try std.testing.expect(wall_elapsed_ns < 5 * std.time.ns_per_s);
}

test "zest SimIo timer_jitter_ns and traceHash determinism, RNG independence, and saturation" {
    const Workload = struct {
        const Outcome = struct {
            trace_hash: u64,
            now_ns: i96,
            sum: u64,
            winner: u32,
            canceled: u64,
        };

        fn addLocked(v: *u64, delta: u64) void {
            v.* += delta;
        }
        fn readLocked(v: *u64) u64 {
            return v.*;
        }
        fn producer(
            inner_io: std.Io,
            ch: *Channel(u32),
            id: u32,
            remaining: *std.atomic.Value(u32),
        ) std.Io.Cancelable!void {
            defer {
                if (remaining.fetchSub(1, .acq_rel) == 1) ch.close(inner_io);
            }
            try inner_io.sleep(.fromMilliseconds(@as(i64, id)), .awake);
            ch.putOne(inner_io, id) catch |err| switch (err) {
                error.Closed => return,
                error.Canceled => return error.Canceled,
            };
        }
        fn consumer(
            inner_io: std.Io,
            ch: *Channel(u32),
            mu: *AsyncMutex(u64),
        ) std.Io.Cancelable!void {
            while (true) {
                const item = ch.getOne(inner_io) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
                try inner_io.sleep(.fromMicroseconds(500), .awake);
                try mu.withLock(inner_io, addLocked, @as(u64, item));
            }
        }
        fn fastArm(inner_io: std.Io) std.Io.Cancelable!u32 {
            try inner_io.sleep(.fromMilliseconds(10), .awake);
            return 77;
        }
        fn slowArm(inner_io: std.Io) std.Io.Cancelable!u32 {
            try inner_io.sleep(.fromSeconds(60), .awake);
            return 999;
        }

        fn run(seed: u64, jitter_ns: u64) !Outcome {
            var sim = SimIo.init(std.testing.allocator, .{
                .seed = seed,
                .schedule_strategy = .random,
                .timer_jitter_ns = jitter_ns,
            });
            defer sim.deinit();
            const io = sim.io();

            var ch_buf: [2]u32 = undefined;
            var ch = Channel(u32).init(&ch_buf);
            var mu = AsyncMutex(u64).init(0);
            var remaining: std.atomic.Value(u32) = .init(6);

            var group = TaskGroup.init();
            defer group.cancel(io);
            var i: u32 = 1;
            while (i <= 6) : (i += 1) {
                try group.concurrent(io, producer, .{ io, &ch, i, &remaining });
            }
            var c: u32 = 0;
            while (c < 3) : (c += 1) {
                try group.concurrent(io, consumer, .{ io, &ch, &mu });
            }
            try group.await(io);

            // Also exercise jittered futexWaitTimeout.
            var futex_word: u32 = 1;
            try io.futexWaitTimeout(u32, &futex_word, 1, .{
                .duration = .{ .raw = .fromMilliseconds(2), .clock = .awake },
            });

            const race = try selectFirst(io, .{
                .fast = .{ fastArm, .{io} },
                .slow = .{ slowArm, .{io} },
            });
            const winner: u32 = switch (race) {
                .fast => |r| try r,
                .slow => unreachable,
            };

            const st = sim.stats();
            try std.testing.expectEqual(sim.traceHash(), st.trace_hash);

            return .{
                .trace_hash = sim.traceHash(),
                .now_ns = sim.nowNs(),
                .sum = try mu.withLock(io, readLocked, {}),
                .winner = winner,
                .canceled = st.tasks_canceled,
            };
        }
    };

    // 1. Exact determinism: same seed + timer_jitter_ns = 5ms produces identical traceHash & nowNs.
    const r1 = try Workload.run(0x1234_5678, 5_000_000);
    const r2 = try Workload.run(0x1234_5678, 5_000_000);
    try std.testing.expectEqual(@as(u64, 21), r1.sum);
    try std.testing.expectEqual(@as(u32, 77), r1.winner);
    try std.testing.expect(r1.canceled >= 1);
    try std.testing.expectEqual(r1.trace_hash, r2.trace_hash);
    try std.testing.expectEqual(r1.now_ns, r2.now_ns);

    // 2. Across 20 different seeds, all meet invariants while exploring many distinct traces & virtual times.
    var hashes: [20]u64 = undefined;
    var times: [20]i96 = undefined;
    var distinct_hashes: usize = 0;
    var distinct_times: usize = 0;
    var s: u64 = 0;
    while (s < 20) : (s += 1) {
        const out = try Workload.run(1000 + s, 5_000_000);
        try std.testing.expectEqual(@as(u64, 21), out.sum);
        try std.testing.expectEqual(@as(u32, 77), out.winner);
        try std.testing.expect(out.canceled >= 1);

        var seen_h = false;
        for (hashes[0..distinct_hashes]) |prev| {
            if (prev == out.trace_hash) {
                seen_h = true;
                break;
            }
        }
        if (!seen_h) {
            hashes[distinct_hashes] = out.trace_hash;
            distinct_hashes += 1;
        }

        var seen_t = false;
        for (times[0..distinct_times]) |prev| {
            if (prev == out.now_ns) {
                seen_t = true;
                break;
            }
        }
        if (!seen_t) {
            times[distinct_times] = out.now_ns;
            distinct_times += 1;
        }
    }
    try std.testing.expect(distinct_hashes >= 15);
    try std.testing.expect(distinct_times >= 15);

    // 3. `io.random` stream stays independent of `timer_jitter_ns`.
    {
        var sim_no_jitter = SimIo.init(std.testing.allocator, .{ .seed = 777, .timer_jitter_ns = 0 });
        defer sim_no_jitter.deinit();
        var sim_jitter = SimIo.init(std.testing.allocator, .{ .seed = 777, .timer_jitter_ns = 5_000_000 });
        defer sim_jitter.deinit();

        try sim_no_jitter.io().sleep(.fromMilliseconds(1), .awake);
        try sim_jitter.io().sleep(.fromMilliseconds(1), .awake);

        var b1: [32]u8 = undefined;
        var b2: [32]u8 = undefined;
        sim_no_jitter.io().random(&b1);
        sim_jitter.io().random(&b2);
        try std.testing.expectEqualSlices(u8, &b1, &b2);
    }

    // 4. Saturation safety near maxInt(i96) & maxInt(u64) jitter, and sleep(.zero) stays immediate yield.
    {
        var sim_sat = SimIo.init(std.testing.allocator, .{
            .seed = 99,
            .initial_time_ns = std.math.maxInt(i96) - 10,
            .timer_jitter_ns = std.math.maxInt(u64),
        });
        defer sim_sat.deinit();
        const io = sim_sat.io();
        // Zero sleep remains immediate yield (does not advance clock).
        try io.sleep(.zero, .awake);
        try std.testing.expectEqual(@as(i96, std.math.maxInt(i96) - 10), sim_sat.nowNs());
        // Positive sleep saturates cleanly to maxInt(i96) without integer overflow.
        try io.sleep(.fromNanoseconds(5), .awake);
        try std.testing.expectEqual(@as(i96, std.math.maxInt(i96)), sim_sat.nowNs());
    }
}

test "zest 50-seed bounded concurrent RPC fan-out pipeline on both Threaded and SimIo" {
    const Pipeline = struct {
        const Job = struct {
            id: u32,
            payload: u64,
            work_us: i64,
        };

        const Summary = struct {
            completed: u32 = 0,
            checksum: u64 = 0,
            timed_out_rpcs: u32 = 0,
            slow_canceled: u32 = 0,
        };

        const UpdateArg = struct {
            payload: u64,
        };

        fn recordJob(sum: *Summary, arg: UpdateArg) void {
            sum.completed += 1;
            sum.checksum +%= arg.payload;
        }

        fn recordTimeout(sum: *Summary) void {
            sum.timed_out_rpcs += 1;
        }

        fn readSummary(sum: *Summary) Summary {
            return sum.*;
        }

        fn dispatcher(inner_io: std.Io, ch: *Channel(Job), num_jobs: u32) std.Io.Cancelable!void {
            defer ch.close(inner_io);
            var id: u32 = 1;
            while (id <= num_jobs) : (id += 1) {
                const job: Job = .{
                    .id = id,
                    .payload = @as(u64, id) * 100 + 7,
                    .work_us = @intCast(((id % 4) + 1) * 50),
                };
                ch.putOne(inner_io, job) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
            }
        }

        fn worker(inner_io: std.Io, ch: *Channel(Job), mu: *AsyncMutex(Summary)) std.Io.Cancelable!void {
            while (true) {
                const job = ch.getOne(inner_io) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
                try inner_io.sleep(.fromMicroseconds(job.work_us), .awake);
                try mu.withLock(inner_io, recordJob, UpdateArg{ .payload = job.payload });
            }
        }

        fn slowRpc(inner_io: std.Io, canceled_flag: *std.atomic.Value(u32)) std.Io.Cancelable!u32 {
            inner_io.sleep(.fromMilliseconds(250), .awake) catch |err| switch (err) {
                error.Canceled => {
                    canceled_flag.store(1, .release);
                    return error.Canceled;
                },
            };
            return 999;
        }

        fn rpcTimeout(inner_io: std.Io) std.Io.Cancelable!u32 {
            try inner_io.sleep(.fromMilliseconds(3), .awake);
            return 0;
        }

        /// Generic structured-async RPC fan-out pipeline running identically on any `std.Io`.
        fn run(io: std.Io) !Summary {
            const num_jobs: u32 = 16;
            const num_workers: u32 = 4;

            var ch_buf: [4]Job = undefined;
            var ch = Channel(Job).init(&ch_buf);
            var mu = AsyncMutex(Summary).init(.{});

            var group = TaskGroup.init();
            defer group.cancel(io);

            try group.concurrent(io, dispatcher, .{ io, &ch, num_jobs });
            var w: u32 = 0;
            while (w < num_workers) : (w += 1) {
                try group.concurrent(io, worker, .{ io, &ch, &mu });
            }
            try group.await(io);

            var slow_canceled: std.atomic.Value(u32) = .init(0);
            const race = try selectFirst(io, .{
                .timeout = .{ rpcTimeout, .{io} },
                .slow_rpc = .{ slowRpc, .{ io, &slow_canceled } },
            });
            switch (race) {
                .timeout => |r| {
                    try std.testing.expectEqual(@as(u32, 0), try r);
                    try mu.withLock(io, recordTimeout, {});
                },
                .slow_rpc => return error.SlowRpcShouldHaveTimedOut,
            }

            var out = try mu.withLock(io, readSummary, {});
            out.slow_canceled = slow_canceled.load(.acquire);
            return out;
        }

        fn expectedChecksum() u64 {
            var acc: u64 = 0;
            var id: u32 = 1;
            while (id <= 16) : (id += 1) {
                acc +%= @as(u64, id) * 100 + 7;
            }
            return acc;
        }
    };

    const expected_checksum = Pipeline.expectedChecksum();

    // 1. Run on real OS threads (`std.Io.Threaded`).
    {
        var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
        defer threaded.deinit();
        const res = try Pipeline.run(threaded.io());
        try std.testing.expectEqual(@as(u32, 16), res.completed);
        try std.testing.expectEqual(expected_checksum, res.checksum);
        try std.testing.expectEqual(@as(u32, 1), res.timed_out_rpcs);
        try std.testing.expectEqual(@as(u32, 1), res.slow_canceled);
    }

    // 2. Run across 50 deterministic `SimIo` chaos seeds with guard pages, watermarks, and timer jitter!
    const num_seeds: usize = 50;
    const stack_size: usize = 64 * 1024;
    var seen_hashes: [num_seeds]u64 = undefined;
    var distinct_hashes: usize = 0;
    var peak_stack_overall: usize = 0;
    var seed17_hash: u64 = 0;
    var seed17_time: i96 = 0;

    var seed: u64 = 1;
    while (seed <= num_seeds) : (seed += 1) {
        var sim = SimIo.init(std.testing.allocator, .{
            .seed = seed,
            .schedule_strategy = .random,
            .fiber_stack_size = stack_size,
            .guard_pages = true,
            .measure_stack_watermark = true,
            .timer_jitter_ns = 1_000_000,
        });
        defer sim.deinit();

        const res = try Pipeline.run(sim.io());
        try std.testing.expectEqual(@as(u32, 16), res.completed);
        try std.testing.expectEqual(expected_checksum, res.checksum);
        try std.testing.expectEqual(@as(u32, 1), res.timed_out_rpcs);
        try std.testing.expectEqual(@as(u32, 1), res.slow_canceled);

        const st = sim.stats();
        try std.testing.expectEqual(sim.traceHash(), st.trace_hash);
        try std.testing.expect(st.peak_fiber_stack_bytes > 0);
        try std.testing.expect(st.peak_fiber_stack_bytes < stack_size);
        if (st.peak_fiber_stack_bytes > peak_stack_overall) {
            peak_stack_overall = st.peak_fiber_stack_bytes;
        }

        if (seed == 17) {
            seed17_hash = sim.traceHash();
            seed17_time = sim.nowNs();
        }

        var found = false;
        for (seen_hashes[0..distinct_hashes]) |h| {
            if (h == st.trace_hash) {
                found = true;
                break;
            }
        }
        if (!found) {
            seen_hashes[distinct_hashes] = st.trace_hash;
            distinct_hashes += 1;
        }
    }

    try std.testing.expect(distinct_hashes >= 40);
    try std.testing.expect(peak_stack_overall > 0);

    // 3. Exact replay verification for seed 17.
    {
        var replay = SimIo.init(std.testing.allocator, .{
            .seed = 17,
            .schedule_strategy = .random,
            .fiber_stack_size = stack_size,
            .guard_pages = true,
            .measure_stack_watermark = true,
            .timer_jitter_ns = 1_000_000,
        });
        defer replay.deinit();

        const res = try Pipeline.run(replay.io());
        try std.testing.expectEqual(@as(u32, 16), res.completed);
        try std.testing.expectEqual(expected_checksum, res.checksum);
        try std.testing.expectEqual(seed17_hash, replay.traceHash());
        try std.testing.expectEqual(seed17_time, replay.nowNs());
    }
}

test {
    _ = @import("zest/arena_math.zest");
    _ = @import("zest/arena_test.zig");
    _ = @import("zest/slot_map.zest");
    _ = @import("zest/slot_map_test.zig");
    _ = @import("zest/pprof_test.zig");
    _ = @import("zest/alloc_budget.zig");
    if (builtin.os.tag == .linux) {
        _ = @import("zest/uring_test.zig");
    }
}
