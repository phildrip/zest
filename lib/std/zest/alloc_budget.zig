//! `std.zest.AllocBudget` — Zero-overhead allocation budget and leak assertions for tests.
//!
//! Why:
//! - Hot-path and zero-allocation invariants (`expectZeroAllocs`, `expectMaxPeakBytes`)
//!   are fragile unless enforced by automated tests. `AllocBudget` wraps any backing
//!   `std.mem.Allocator` (typically `std.testing.allocator`) with zero heap allocations
//!   of its own, deterministic OOM cap enforcement, and exact byte/count accounting.
//!
//! How:
//! - Stores flat counters and optional caps directly in the struct (no extra indirection).
//! - Checks `max_allocs`, `max_peak_bytes`, and `max_total_bytes` *before* forwarding
//!   `alloc`, `resize` (growth), or `remap` (growth) to the backing allocator so denied
//!   requests never mutate live/total counters and always increment `denied_count`.
//!
//! Thread-safety:
//! - `AllocBudget` is **single-threaded / not thread-safe**: counters are plain non-atomic
//!   `usize` fields for zero hot-path overhead. Use external synchronization if sharing
//!   an `AllocBudget` across threads.

const std = @import("../std.zig");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;

/// Single-threaded allocation budget tracker and deterministic OOM enforcer.
///
/// Counter semantics:
/// - `total_allocated_bytes`: cumulative bytes from `alloc` plus positive `resize`/`remap`
///   growth deltas since `init()` or the last `reset()`.
/// - `denied_count`: requests rejected by `AllocBudget` caps (`max_allocs`,
///   `max_peak_bytes`, `max_total_bytes`) only; backing-allocator OOMs are not counted.
pub const AllocBudget = struct {
    backing: Allocator,
    max_allocs: ?usize = null,
    max_peak_bytes: ?usize = null,
    max_total_bytes: ?usize = null,

    alloc_count: usize = 0,
    resize_count: usize = 0,
    remap_count: usize = 0,
    free_count: usize = 0,
    live_allocs: usize = 0,
    live_bytes: usize = 0,
    peak_bytes: usize = 0,
    total_allocated_bytes: usize = 0,
    denied_count: usize = 0,

    /// Optional hard caps enforced before forwarding to `backing`.
    pub const Options = struct {
        max_allocs: ?usize = null,
        max_peak_bytes: ?usize = null,
        max_total_bytes: ?usize = null,
    };

    const vtable: Allocator.VTable = .{
        .alloc = allocFn,
        .resize = resizeFn,
        .remap = remapFn,
        .free = freeFn,
    };

    /// Initializes an `AllocBudget` wrapping `backing` with optional hard caps.
    pub fn init(backing: Allocator, opts: Options) AllocBudget {
        return .{
            .backing = backing,
            .max_allocs = opts.max_allocs,
            .max_peak_bytes = opts.max_peak_bytes,
            .max_total_bytes = opts.max_total_bytes,
        };
    }

    /// Returns a `std.mem.Allocator` interface backed by this budget tracker.
    /// The returned `Allocator` borrows `self` and remains valid while `self` is pinned.
    pub fn allocator(self: *AllocBudget) Allocator {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    /// Resets per-phase counters to zero while preserving `backing`, configured caps,
    /// and currently live allocations (`live_allocs`, `live_bytes`), setting
    /// `peak_bytes = live_bytes` so pre-reset fixtures cannot bypass `max_peak_bytes`
    /// or mask post-reset leaks.
    pub fn reset(self: *AllocBudget) void {
        self.alloc_count = 0;
        self.resize_count = 0;
        self.remap_count = 0;
        self.free_count = 0;
        self.peak_bytes = self.live_bytes;
        self.total_allocated_bytes = 0;
        self.denied_count = 0;
    }

    /// Fails with `error.AllocationBudgetExceeded` if any allocations or positive
    /// `resize`/`remap` growth occurred (`alloc_count != 0 or total_allocated_bytes != 0`).
    pub fn expectZeroAllocs(self: *const AllocBudget) !void {
        if (self.alloc_count != 0 or self.total_allocated_bytes != 0) {
            return error.AllocationBudgetExceeded;
        }
    }

    /// Fails with `error.AllocationBudgetExceeded` if `alloc_count > max`.
    pub fn expectMaxAllocs(self: *const AllocBudget, max: usize) !void {
        if (self.alloc_count > max) return error.AllocationBudgetExceeded;
    }

    /// Fails with `error.AllocationBudgetExceeded` if `peak_bytes > max`.
    pub fn expectMaxPeakBytes(self: *const AllocBudget, max: usize) !void {
        if (self.peak_bytes > max) return error.AllocationBudgetExceeded;
    }

    /// Fails with `error.MemoryLeakDetected` if any live allocations or bytes remain.
    pub fn expectZeroLeaks(self: *const AllocBudget) !void {
        if (self.live_allocs != 0 or self.live_bytes != 0) return error.MemoryLeakDetected;
    }

    /// Checks whether increasing live and total bytes by `delta` would exceed configured caps.
    fn wouldExceedByteCaps(self: *const AllocBudget, delta: usize) bool {
        if (self.max_peak_bytes) |cap| {
            const new_live = std.math.add(usize, self.live_bytes, delta) catch return true;
            if (new_live > cap) return true;
        }
        if (self.max_total_bytes) |cap| {
            const new_total = std.math.add(usize, self.total_allocated_bytes, delta) catch return true;
            if (new_total > cap) return true;
        }
        return false;
    }

    /// Updates `live_bytes`, `total_allocated_bytes`, and `peak_bytes` after a
    /// successful `alloc`, `resize` growth, or `remap` growth of `delta` bytes.
    fn recordGrowth(self: *AllocBudget, delta: usize) void {
        self.live_bytes +|= delta;
        self.total_allocated_bytes +|= delta;
        if (self.live_bytes > self.peak_bytes) {
            self.peak_bytes = self.live_bytes;
        }
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: Alignment, ret_addr: usize) ?[*]u8 {
        const self: *AllocBudget = @ptrCast(@alignCast(ctx));
        if (self.max_allocs) |cap| {
            if (self.alloc_count >= cap) {
                self.denied_count += 1;
                return null;
            }
        }
        if (self.wouldExceedByteCaps(len)) {
            self.denied_count += 1;
            return null;
        }

        const ptr = self.backing.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.alloc_count += 1;
        self.live_allocs += 1;
        self.recordGrowth(len);
        return ptr;
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *AllocBudget = @ptrCast(@alignCast(ctx));
        if (new_len > memory.len) {
            const delta = new_len - memory.len;
            if (self.wouldExceedByteCaps(delta)) {
                self.denied_count += 1;
                return false;
            }
            if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) return false;
            self.resize_count += 1;
            self.recordGrowth(delta);
            return true;
        }

        if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.resize_count += 1;
        self.live_bytes -|= (memory.len - new_len);
        return true;
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *AllocBudget = @ptrCast(@alignCast(ctx));
        if (new_len > memory.len) {
            const delta = new_len - memory.len;
            if (self.wouldExceedByteCaps(delta)) {
                self.denied_count += 1;
                return null;
            }
            const ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
            self.remap_count += 1;
            self.recordGrowth(delta);
            return ptr;
        }

        const ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.remap_count += 1;
        self.live_bytes -|= (memory.len - new_len);
        return ptr;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: Alignment, ret_addr: usize) void {
        const self: *AllocBudget = @ptrCast(@alignCast(ctx));
        self.backing.rawFree(memory, alignment, ret_addr);
        self.free_count += 1;
        self.live_allocs -|= 1;
        self.live_bytes -|= memory.len;
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "AllocBudget: zero-alloc pass and fail" {
    const testing = std.testing;

    var budget = AllocBudget.init(testing.allocator, .{});
    try budget.expectZeroAllocs();
    try budget.expectZeroLeaks();

    const alloc = budget.allocator();
    const buf = try alloc.alloc(u8, 32);
    defer alloc.free(buf);

    try testing.expectError(error.AllocationBudgetExceeded, budget.expectZeroAllocs());
    try testing.expectError(error.MemoryLeakDetected, budget.expectZeroLeaks());
}

test "AllocBudget: live and peak bytes across alloc, resize grow/shrink, remap, free" {
    const testing = std.testing;

    var raw_buf: [512]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&raw_buf);
    var budget = AllocBudget.init(fba.allocator(), .{});
    const alloc = budget.allocator();

    var slice = try alloc.alloc(u8, 64);
    try testing.expectEqual(@as(usize, 1), budget.alloc_count);
    try testing.expectEqual(@as(usize, 1), budget.live_allocs);
    try testing.expectEqual(@as(usize, 64), budget.live_bytes);
    try testing.expectEqual(@as(usize, 64), budget.peak_bytes);
    try testing.expectEqual(@as(usize, 64), budget.total_allocated_bytes);

    // FixedBufferAllocator supports in-place resize on the last allocation.
    try testing.expect(alloc.resize(slice, 96));
    slice = slice.ptr[0..96];
    try testing.expectEqual(@as(usize, 1), budget.resize_count);
    try testing.expectEqual(@as(usize, 96), budget.live_bytes);
    try testing.expectEqual(@as(usize, 96), budget.peak_bytes);
    try testing.expectEqual(@as(usize, 96), budget.total_allocated_bytes);

    try testing.expect(alloc.resize(slice, 32));
    slice = slice[0..32];
    try testing.expectEqual(@as(usize, 2), budget.resize_count);
    try testing.expectEqual(@as(usize, 32), budget.live_bytes);
    try testing.expectEqual(@as(usize, 96), budget.peak_bytes);

    // Remap to larger size
    const remapped = alloc.remap(slice, 128).?;
    slice = remapped;
    try testing.expectEqual(@as(usize, 1), budget.remap_count);
    try testing.expectEqual(@as(usize, 1), budget.live_allocs);
    try testing.expectEqual(@as(usize, 128), budget.live_bytes);
    try testing.expectEqual(@as(usize, 128), budget.peak_bytes);
    try testing.expectEqual(@as(usize, 192), budget.total_allocated_bytes);

    alloc.free(slice);
    try testing.expectEqual(@as(usize, 1), budget.free_count);
    try testing.expectEqual(@as(usize, 0), budget.live_allocs);
    try testing.expectEqual(@as(usize, 0), budget.live_bytes);
    try budget.expectZeroLeaks();
}

test "AllocBudget: hard cap OOM enforcement without corrupting counters" {
    const testing = std.testing;

    var budget = AllocBudget.init(testing.allocator, .{
        .max_allocs = 2,
        .max_peak_bytes = 128,
        .max_total_bytes = 160,
    });
    const alloc = budget.allocator();

    const a = try alloc.alloc(u8, 64);
    defer alloc.free(a);

    // Exceeds max_peak_bytes (64 + 80 = 144 > 128)
    try testing.expectError(error.OutOfMemory, alloc.alloc(u8, 80));
    try testing.expectEqual(@as(usize, 1), budget.denied_count);
    try testing.expectEqual(@as(usize, 1), budget.alloc_count);
    try testing.expectEqual(@as(usize, 64), budget.live_bytes);

    // Growth via resize/remap that would exceed max_peak_bytes is also denied.
    try testing.expect(!alloc.resize(a, 130));
    try testing.expectEqual(@as(usize, 2), budget.denied_count);
    try testing.expectEqual(@as(?[]u8, null), alloc.remap(a, 130));
    try testing.expectEqual(@as(usize, 3), budget.denied_count);

    // Second alloc succeeds (64 + 64 = 128 <= 128, total 128 <= 160, allocs 2 <= 2)
    const b = try alloc.alloc(u8, 64);
    defer alloc.free(b);

    // Third alloc denied by max_allocs
    try testing.expectError(error.OutOfMemory, alloc.alloc(u8, 8));
    try testing.expectEqual(@as(usize, 4), budget.denied_count);
    try testing.expectEqual(@as(usize, 2), budget.alloc_count);
    try testing.expectEqual(@as(usize, 128), budget.peak_bytes);

    try budget.expectMaxAllocs(2);
    try budget.expectMaxPeakBytes(128);
    try testing.expectError(error.AllocationBudgetExceeded, budget.expectMaxAllocs(1));
    try testing.expectError(error.AllocationBudgetExceeded, budget.expectMaxPeakBytes(64));
}

test "AllocBudget: reset clears counters while preserving caps" {
    const testing = std.testing;

    var budget = AllocBudget.init(testing.allocator, .{ .max_allocs = 1 });
    const alloc = budget.allocator();

    const a = try alloc.alloc(u8, 16);
    alloc.free(a);
    try testing.expectError(error.OutOfMemory, alloc.alloc(u8, 16));
    try testing.expectEqual(@as(usize, 1), budget.denied_count);

    budget.reset();
    try testing.expectEqual(@as(usize, 0), budget.alloc_count);
    try testing.expectEqual(@as(usize, 0), budget.free_count);
    try testing.expectEqual(@as(usize, 0), budget.denied_count);
    try testing.expectEqual(@as(usize, 0), budget.peak_bytes);

    const b = try alloc.alloc(u8, 16);
    alloc.free(b);
    try budget.expectZeroLeaks();
}

test "AllocBudget: reset preserves live_allocs/live_bytes and sets peak_bytes = live_bytes" {
    const testing = std.testing;

    var budget = AllocBudget.init(testing.allocator, .{ .max_peak_bytes = 128 });
    const alloc = budget.allocator();

    // Allocate a fixture that stays live across reset().
    const fixture = try alloc.alloc(u8, 80);
    defer alloc.free(fixture);

    budget.reset();
    try testing.expectEqual(@as(usize, 1), budget.live_allocs);
    try testing.expectEqual(@as(usize, 80), budget.live_bytes);
    try testing.expectEqual(@as(usize, 80), budget.peak_bytes);
    try testing.expectEqual(@as(usize, 0), budget.alloc_count);
    try testing.expectEqual(@as(usize, 0), budget.total_allocated_bytes);
    try testing.expectEqual(@as(usize, 0), budget.denied_count);

    // max_peak_bytes (128) must NOT be bypassed: 80 + 64 = 144 > 128.
    try testing.expectError(error.OutOfMemory, alloc.alloc(u8, 64));
    try testing.expectEqual(@as(usize, 1), budget.denied_count);

    // Post-reset leaks must NOT be masked when fixture is still live.
    try testing.expectError(error.MemoryLeakDetected, budget.expectZeroLeaks());
}

test "AllocBudget: expectZeroAllocs catches in-place resize/remap growth after reset but allows shrink" {
    const testing = std.testing;

    var raw_buf: [512]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&raw_buf);
    var budget = AllocBudget.init(fba.allocator(), .{});
    const alloc = budget.allocator();

    var slice = try alloc.alloc(u8, 64);
    budget.reset();

    // In-place shrink is allowed under expectZeroAllocs().
    try testing.expect(alloc.resize(slice, 32));
    slice = slice[0..32];
    try budget.expectZeroAllocs();

    // In-place growth allocates new heap/arena capacity and must fail expectZeroAllocs().
    try testing.expect(alloc.resize(slice, 96));
    slice = slice.ptr[0..96];
    try testing.expectError(error.AllocationBudgetExceeded, budget.expectZeroAllocs());

    alloc.free(slice);
}
