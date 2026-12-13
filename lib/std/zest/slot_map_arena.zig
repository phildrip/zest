//! Audited growable SoA arena shell for `std.zest.SlotMap(T)`.
//!
//! Why: All generational handle packing (`Handle(T)`), `SlotMeta` state
//! transitions, ABA-proof generation retirement, capacity bounds, disjointness
//! checks, and cursor scanning live in 100% Core `.zest` (`slot_map.zest`).
//! This thin `.zig` container facade provides the stdlib heap-owner container
//! plumbing (`deinitOwnedList`, OOM-atomic pre-reservation, `get`/`getMut`/
//! `getTwoMut`, and `swap` for arbitrary `Value` and `Owner` element types),
//! mirroring `Box(T)`, `OwnedSlice(T)`, and `Uring`.
//!
//! How:
//! - Stores `meta: ArrayListUnmanaged(SlotMeta)` (2B/slot), `values: ArrayListUnmanaged(?T)`,
//!   and `free_slots: ArrayListUnmanaged(u32)` in separate SoA buffers.
//! - Maintains the invariant `free_slots.capacity >= values.items.len` via
//!   pre-reservation in `insert` so `remove` and `clearRetainingCapacity` never
//!   allocate when recycling slots.
//! - Rolls back initial allocations on OOM when `self` started `.empty` so
//!   failed first inserts leave zero heap allocations behind.

const std = @import("../std.zig");
const assert = std.debug.assert;
const core = @import("slot_map.zest");

/// Typed 32-bit generational handle (`index: u20`, `gen: u12`) from `slot_map.zest`.
pub const Handle = core.Handle;

/// Data-oriented generational handle arena (`Owner` universe) with ABA protection
/// and recursive `Owner` teardown.
///
/// Why: Enables O(1) insert/remove/lookup, borrow-free handle iteration (`nextHandle`),
/// and safe cyclic graphs (`parent: ?Handle(Node)`, `children: ArrayListUnmanaged(Handle(Node))`)
/// inside Core `.zest` without raw pointers or reference-cycle leaks.
///
/// How: Delegates all generational validation, retirement, capacity bounds,
/// disjointness proofs, and cursor scanning to the `-fzest`-verified `slot_map.zest`
/// engine while managing SoA `ArrayListUnmanaged` backing storage and recursive
/// `std.zest.deinitOwned` cleanup.
pub fn SlotMap(comptime T: type) type {
    return struct {
        const Self = @This();

        /// Element type owned by this `SlotMap` (inspected by `std.zest.deinitOwned`).
        pub const Child = T;

        /// Pair of simultaneous disjoint mutable pointers returned by `getTwoMut`.
        pub const TwoMut = struct {
            first: *T,
            second: *T,
        };

        meta: std.ArrayListUnmanaged(core.SlotMeta) = .empty,
        values: std.ArrayListUnmanaged(?T) = .empty,
        free_slots: std.ArrayListUnmanaged(u32) = .empty,
        live_count: usize = 0,

        /// Empty zero-allocation `SlotMap(T)` constant.
        pub const empty: Self = .{};

        /// Initializes an empty `SlotMap(T)` with zero heap allocations.
        pub fn init() Self {
            return .empty;
        }

        /// Recursively destroys every live `T` (via `std.zest.deinitOwnedList` when
        /// `T` owns heap resources) and frees all backing SoA buffers.
        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            std.zest.deinitOwnedList(&self.values, alloc);
            self.meta.deinit(alloc);
            self.free_slots.deinit(alloc);
            self.* = .empty;
        }

        /// Inserts `value` into a recycled free slot (zero allocation) or appends a
        /// fresh slot at the tail, returning its generational `Handle(T)`.
        ///
        /// Why: Pre-reserves `meta`, `values`, and `free_slots` BEFORE moving `value`
        /// so `error.OutOfMemory` leaves both `self` and `value` intact with zero leaks
        /// (including when `self` started `.empty` or `T` is an affine `Owner`).
        ///
        /// How: Rejects `index > max_slot_index` (`maxInt(u20)`) with `error.OutOfMemory`
        /// so 20-bit indices never truncate. On an `.empty` map, `errdefer` rolls back
        /// earlier buffer allocations if a subsequent reservation fails.
        pub fn insert(self: *Self, alloc: std.mem.Allocator, value: T) std.mem.Allocator.Error!Handle(T) {
            if (self.free_slots.items.len > 0) {
                const idx_u32 = self.free_slots.pop().?;
                const idx: usize = idx_u32;
                assert(idx < self.meta.items.len);
                assert(idx < self.values.items.len);
                assert(self.values.items[idx] == null);

                const gen = core.occupyFreeSlot(&self.meta.items[idx]);
                self.values.items[idx] = value;
                self.live_count += 1;
                return .{
                    .index = @intCast(idx_u32),
                    .gen = gen,
                };
            }

            const next_idx = self.values.items.len;
            if (!core.canAllocateIndex(next_idx)) return error.OutOfMemory;

            // Pre-reserve all three SoA buffers before moving `value` so OOM never
            // leaks `value` or leaves partial allocations when `self` started `.empty`.
            const meta_was_empty = self.meta.capacity == 0;
            const values_was_empty = self.values.capacity == 0;
            try self.meta.ensureUnusedCapacity(alloc, 1);
            errdefer if (meta_was_empty) {
                self.meta.deinit(alloc);
                self.meta = .empty;
            };
            try self.values.ensureUnusedCapacity(alloc, 1);
            errdefer if (values_was_empty) {
                self.values.deinit(alloc);
                self.values = .empty;
            };
            try self.free_slots.ensureTotalCapacity(alloc, next_idx + 1);

            self.meta.appendAssumeCapacity(.{ .gen = 1, .occupied = true });
            self.values.appendAssumeCapacity(value);
            self.live_count += 1;
            return .{
                .index = @intCast(next_idx),
                .gen = 1,
            };
        }

        /// Removes and returns the value referenced by `handle`, or `null` if `handle`
        /// is invalid (`gen == 0`), out of range, unoccupied, or stale.
        ///
        /// How: Moves `T` out so affine `Owner` elements transfer cleanly to the caller.
        /// Delegates generation bump/retirement to `core.releaseOccupiedSlot`; retired
        /// slots (`maxInt(u12)`) are withheld from `free_slots` so ABA wraparound is
        /// impossible.
        pub fn remove(self: *Self, handle: Handle(T)) ?T {
            if (!core.isValidSlot(self.meta.items, handle.index, handle.gen)) return null;
            const idx: usize = handle.index;
            assert(self.live_count > 0);

            switch (core.releaseOccupiedSlot(&self.meta.items[idx])) {
                .reusable => self.free_slots.appendAssumeCapacity(handle.index),
                .retired => {},
            }
            self.live_count -= 1;
            const prev = self.values.items[idx];
            self.values.items[idx] = null;
            return prev;
        }

        /// Returns `true` iff `handle` currently refers to a live slot in `self`.
        pub fn contains(self: *const Self, handle: Handle(T)) bool {
            return core.isValidSlot(self.meta.items, handle.index, handle.gen);
        }

        /// Returns the number of currently live entries stored in `self`.
        pub fn count(self: *const Self) usize {
            return self.live_count;
        }

        /// Returns a shared borrowed pointer to the value referenced by `handle`, or
        /// `null` if `handle` is invalid, out of range, unoccupied, or stale.
        pub fn get(self: *const Self, handle: Handle(T)) ?*const T {
            if (!core.isValidSlot(self.meta.items, handle.index, handle.gen)) return null;
            const idx: usize = handle.index;
            if (self.values.items[idx]) |*val| {
                return val;
            }
            unreachable;
        }

        /// Returns an exclusive mutable borrowed pointer to the value referenced by
        /// `handle`, or `null` if `handle` is invalid, out of range, unoccupied, or stale.
        pub fn getMut(self: *Self, handle: Handle(T)) ?*T {
            if (!core.isValidSlot(self.meta.items, handle.index, handle.gen)) return null;
            const idx: usize = handle.index;
            if (self.values.items[idx]) |*val| {
                return val;
            }
            unreachable;
        }

        /// Returns simultaneous disjoint mutable pointers to two distinct live slots
        /// `a` and `b`, or `null` if `a.index == b.index` or either handle is invalid/stale.
        ///
        /// Why: Enables simultaneous mutable access to two nodes in the same arena (e.g.,
        /// parent + child or two graph peers) without violating exclusive aliasing.
        ///
        /// How: Validates distinctness (`a.index != b.index`) and both generations via
        /// `core.areDistinctValidSlots` before indexing the two non-overlapping slots.
        pub fn getTwoMut(self: *Self, a: Handle(T), b: Handle(T)) ?TwoMut {
            if (!core.areDistinctValidSlots(self.meta.items, a.index, a.gen, b.index, b.gen)) {
                return null;
            }
            const first_ptr = if (self.values.items[a.index]) |*val| val else unreachable;
            const second_ptr = if (self.values.items[b.index]) |*val| val else unreachable;
            return .{
                .first = first_ptr,
                .second = second_ptr,
            };
        }

        /// Swaps the values stored at two live slots `a` and `b` in place.
        ///
        /// Returns `true` iff both handles are valid and live (when `a.eql(b)` and live,
        /// performs a no-op and returns `true`). Returns `false` without mutating either
        /// slot if either handle is invalid or stale.
        pub fn swap(self: *Self, a: Handle(T), b: Handle(T)) bool {
            if (!core.isValidSlot(self.meta.items, a.index, a.gen) or
                !core.isValidSlot(self.meta.items, b.index, b.gen))
            {
                return false;
            }
            if (a.index == b.index) return true;
            const first_ptr = if (self.values.items[a.index]) |*val| val else unreachable;
            const second_ptr = if (self.values.items[b.index]) |*val| val else unreachable;
            std.mem.swap(T, first_ptr, second_ptr);
            return true;
        }

        /// Destroys every live entry (recursively via `std.zest.deinitOwned` when `T` is
        /// an `Owner`), invalidates all previously issued handles by incrementing each
        /// cleared live slot's generation (retiring slots at `maxInt(u12)`), and retains
        /// allocated backing capacity for reuse.
        pub fn clearRetainingCapacity(self: *Self, alloc: std.mem.Allocator) void {
            const len = self.meta.items.len;
            var i: usize = 0;
            while (i < len) : (i += 1) {
                if (self.meta.items[i].occupied) {
                    switch (core.releaseOccupiedSlot(&self.meta.items[i])) {
                        .reusable => self.free_slots.appendAssumeCapacity(@intCast(i)),
                        .retired => {},
                    }
                    if (comptime std.zest.typeRequiresOwnedDeinit(T)) {
                        if (self.values.items[i]) |*val| {
                            std.zest.deinitOwned(T, val, alloc);
                        }
                    }
                    self.values.items[i] = null;
                }
            }
            self.live_count = 0;
        }

        /// Borrow-free handle iteration: advances `cursor.*` past empty/retired slots
        /// and returns the next live `Handle(T)`, or `null` when iteration is complete.
        ///
        /// Why: Returning a copyable 4-byte `Handle(T)` releases the shared borrow on
        /// `self` immediately, allowing callers to safely call `getMut(h)` or `remove(h)`
        /// inside a `while (map.nextHandle(&cursor)) |h|` loop.
        pub fn nextHandle(self: *const Self, cursor: *usize) ?Handle(T) {
            const found = core.nextLiveSlot(self.meta.items, cursor) orelse return null;
            return .{
                .index = found.index,
                .gen = found.gen,
            };
        }
    };
}
