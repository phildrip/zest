//! Safe, zero-overhead, libc-free primitives designed for Zest and low-allocation Zig.
//!
//! Provides:
//! - `PoolHandle(T, capacity)`, `Handle(T)`, and `Pool(T, capacity)`: generational index/slot arena with ABA protection.
//! - `OutSlice(T)`: bounded initialized-prefix writer over a caller-owned slice.
//! - `BoundedArray(T, capacity)`: fixed-capacity array-backed list tracking an initialized prefix.
//! - `pod`: alignment-safe, bounds-checked byte views for plain-old-data types.
//! - `splitAt` and `splitAtConst`: bounds-checked disjoint slice splitting.

const std = @import("std.zig");
const builtin = @import("builtin");
const assert = std.debug.assert;
const native_endian = builtin.target.cpu.arch.endian();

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

/// A generational handle type for `T` uncoupled from a specific pool capacity.
pub fn Handle(comptime T: type) type {
    return PoolHandle(T, 0);
}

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

/// Affine owned heap slice for Core Zest (`Owner` universe).
pub fn OwnedSlice(comptime T: type) type {
    return struct {
        const Self = @This();
        items: []T = &.{},

        pub const empty: Self = .{ .items = &.{} };

        pub fn init(alloc: std.mem.Allocator, n: usize) std.mem.Allocator.Error!Self {
            if (n == 0) return .empty;
            return .{ .items = try alloc.alloc(T, n) };
        }

        pub fn dupe(alloc: std.mem.Allocator, src: []const T) std.mem.Allocator.Error!Self {
            if (src.len == 0) return .empty;
            return .{ .items = try alloc.dupe(T, src) };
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
            if (self.items.len > 0) alloc.free(self.items);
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

