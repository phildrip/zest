//! First-class, data-oriented, chunked bump allocator (`std.zest.Arena`) with
//! compile-time scope-bound borrows in Core `.zest` (`-fzest`).
//!
//! Why: Request handlers, parsers, and Winnow-lifted C context pools need O(1)
//! bump allocation and O(1) bulk `reset()` / `deinit()` without paying per-object
//! free overhead or risking use-after-reset / use-after-deinit bugs.
//!
//! How:
//! - All alignment rounding, cursor bump checks, checked size multiplication, and
//!   geometric chunk growth live in pure Core `.zest` (`arena_math.zest`).
//! - Each backing chunk is a single `backing.rawAlloc` slab with an inline
//!   `ChunkHeader` at offset 0 so metadata and payload share one allocation and
//!   OOM paths can never partially leak a header.
//! - Allocation methods (`create`, `alloc`, `dupe`, `dupeZ`, `allocBytes`) enforce
//!   `!std.zest.typeRequiresOwnedDeinit(T)` at comptime so affine heap Owners can
//!   never be silently leaked inside an arena.
//! - In Core `.zest`, the compiler models each allocation call as a disjoint
//!   `.arena_alloc(inst)` borrow tied to `self`, allowing multiple allocations to
//!   coexist and mutate independently while statically rejecting any use across
//!   `reset()`, `deinit()`, or scope escape (`dangling_return`).

const std = @import("../std.zig");
const assert = std.debug.assert;
const math = @import("arena_math.zest");

/// Snapshot of `Arena` memory utilization.
pub const ArenaStats = math.ArenaStats;

/// Chunked bump allocator backed by a parent `std.mem.Allocator`.
///
/// Why: Provides O(1) bump allocation for plain `Value` types with O(1) steady-state
/// `reset()` and compile-time scope-bound borrow enforcement in Core `.zest`.
///
/// How: Maintains an intrusive singly-linked list of inline-header slabs allocated
/// from `backing`. `reset()` rewinds the bump cursor to the start of the original
/// first chunk and releases any overflow chunks; `deinit()` frees every chunk.
pub const Arena = struct {
    const ChunkHeader = struct {
        prev: ?*ChunkHeader,
        /// Total slab allocation size in bytes (including this `ChunkHeader`).
        total_len: usize,
        /// Alignment passed to `backing.rawAlloc` and required for `backing.rawFree`.
        alignment: std.mem.Alignment,
    };

    backing: std.mem.Allocator,
    /// Most recently allocated chunk; bump cursor advances inside this chunk.
    current: ?*ChunkHeader = null,
    /// Current byte offset within `current` (`@sizeOf(ChunkHeader) ..= current.total_len`).
    offset: usize = 0,
    /// Total live bytes handed out since `init` or the most recent `reset()`.
    used_bytes: usize = 0,
    /// Total usable payload capacity across all currently held chunks.
    total_capacity: usize = 0,
    /// Number of currently held chunks.
    chunks: usize = 0,

    /// Initializes an empty `Arena` backed by `backing`. Performs zero heap
    /// allocations until the first non-empty allocation request.
    pub fn init(backing: std.mem.Allocator) Arena {
        return .{
            .backing = backing,
        };
    }

    /// Initializes an `Arena` with a pre-allocated first chunk capable of holding
    /// at least `initial_bytes` of payload. If `initial_bytes == 0`, behaves like `init`.
    pub fn initWithCapacity(backing: std.mem.Allocator, initial_bytes: usize) std.mem.Allocator.Error!Arena {
        if (initial_bytes == 0) return init(backing);
        const header_len = @sizeOf(ChunkHeader);
        const total_res = @addWithOverflow(header_len, initial_bytes);
        if (total_res[1] != 0) return error.OutOfMemory;
        const total_len = total_res[0];
        const chunk_align = std.mem.Alignment.fromByteUnits(@alignOf(ChunkHeader));
        const raw = backing.rawAlloc(total_len, chunk_align, @returnAddress()) orelse return error.OutOfMemory;
        const header: *ChunkHeader = @ptrCast(@alignCast(raw));
        header.* = .{
            .prev = null,
            .total_len = total_len,
            .alignment = chunk_align,
        };
        return .{
            .backing = backing,
            .current = header,
            .offset = header_len,
            .used_bytes = 0,
            .total_capacity = initial_bytes,
            .chunks = 1,
        };
    }

    /// Releases every chunk held by this arena back to `backing`.
    pub fn deinit(self: *Arena) void {
        var node = self.current;
        while (node) |chunk| {
            const prev = chunk.prev;
            const base: [*]u8 = @ptrCast(chunk);
            self.backing.rawFree(base[0..chunk.total_len], chunk.alignment, @returnAddress());
            node = prev;
        }
        self.current = null;
        self.offset = 0;
        self.used_bytes = 0;
        self.total_capacity = 0;
        self.chunks = 0;
    }

    /// Resets the arena for reuse, invalidating all prior arena borrows at compile
    /// time in Core `.zest`.
    ///
    /// In the common single-chunk steady state this is O(1) with zero frees or
    /// allocations. If overflow chunks were allocated, they are freed back to
    /// `backing` while the original first chunk is retained for reuse.
    pub fn reset(self: *Arena) void {
        const cur = self.current orelse {
            assert(self.offset == 0);
            assert(self.used_bytes == 0);
            assert(self.total_capacity == 0);
            assert(self.chunks == 0);
            return;
        };
        if (cur.prev == null) {
            self.offset = @sizeOf(ChunkHeader);
            self.used_bytes = 0;
            assert(self.chunks == 1);
            return;
        }
        // Release overflow chunks and keep the original first chunk.
        var node: *ChunkHeader = cur;
        while (node.prev) |prev| {
            const base: [*]u8 = @ptrCast(node);
            self.backing.rawFree(base[0..node.total_len], node.alignment, @returnAddress());
            node = prev;
        }
        self.current = node;
        self.offset = @sizeOf(ChunkHeader);
        self.used_bytes = 0;
        self.total_capacity = node.total_len - @sizeOf(ChunkHeader);
        self.chunks = 1;
    }

    /// Allocates and initializes a single `T` inside the arena, returning a
    /// scope-bound `*T` borrowing `self`.
    ///
    /// Rejects affine heap `Owner` types at comptime so they cannot leak on
    /// `reset()` / `deinit()`.
    pub fn create(self: *Arena, comptime T: type, value: T) std.mem.Allocator.Error!*T {
        comptime assertValueType(T);
        if (@sizeOf(T) == 0) {
            const ptr: *T = @ptrFromInt(@alignOf(T));
            ptr.* = value;
            return ptr;
        }
        const raw = try self.allocRaw(@sizeOf(T), @alignOf(T));
        const ptr: *T = @ptrCast(@alignCast(raw));
        ptr.* = value;
        return ptr;
    }

    /// Allocates a zero-initialized slice of `n` elements of type `T` inside the
    /// arena, returning a scope-bound `[]T` borrowing `self`. Never returns
    /// uninitialized memory, and validates at comptime via `std.mem.zeroes(T)`
    /// that `T` has a valid zero/sentinel representation.
    pub fn alloc(self: *Arena, comptime T: type, n: usize) std.mem.Allocator.Error![]T {
        comptime assertValueType(T);
        const zero_val: T = comptime std.mem.zeroes(T);
        if (n == 0) {
            return @as([*]T, @ptrFromInt(@alignOf(T)))[0..0];
        }
        if (@sizeOf(T) == 0) {
            return @as([*]T, @ptrFromInt(@alignOf(T)))[0..n];
        }
        const total_bytes = math.checkedTotalBytes(n, @sizeOf(T)) orelse return error.OutOfMemory;
        const raw = try self.allocRaw(total_bytes, @alignOf(T));
        const ptr: [*]T = @ptrCast(@alignCast(raw));
        const slice = ptr[0..n];
        @memset(slice, zero_val);
        return slice;
    }

    /// Copies `src` into the arena and returns a mutable scope-bound `[]T`
    /// borrowing `self`.
    pub fn dupe(self: *Arena, comptime T: type, src: []const T) std.mem.Allocator.Error![]T {
        comptime assertValueType(T);
        if (src.len == 0) {
            return @as([*]T, @ptrFromInt(@alignOf(T)))[0..0];
        }
        if (@sizeOf(T) == 0) {
            return @as([*]T, @ptrFromInt(@alignOf(T)))[0..src.len];
        }
        const total_bytes = math.checkedTotalBytes(src.len, @sizeOf(T)) orelse return error.OutOfMemory;
        const raw = try self.allocRaw(total_bytes, @alignOf(T));
        const ptr: [*]T = @ptrCast(@alignCast(raw));
        const dst = ptr[0..src.len];
        @memcpy(dst, src);
        return dst;
    }

    /// Copies `src` into the arena with a trailing `0` sentinel element and
    /// returns a mutable scope-bound `[:0]T` borrowing `self`.
    pub fn dupeZ(self: *Arena, comptime T: type, src: []const T) std.mem.Allocator.Error![:0]T {
        comptime assertValueType(T);
        const len_plus_1_res = @addWithOverflow(src.len, 1);
        if (len_plus_1_res[1] != 0) return error.OutOfMemory;
        const total_elems = len_plus_1_res[0];
        if (@sizeOf(T) == 0) {
            const ptr: [*]T = @ptrFromInt(@alignOf(T));
            return ptr[0..src.len :0];
        }
        const total_bytes = math.checkedTotalBytes(total_elems, @sizeOf(T)) orelse return error.OutOfMemory;
        const raw = try self.allocRaw(total_bytes, @alignOf(T));
        const ptr: [*]T = @ptrCast(@alignCast(raw));
        if (src.len > 0) {
            @memcpy(ptr[0..src.len], src);
        }
        ptr[src.len] = 0;
        return ptr[0..src.len :0];
    }

    /// Allocates `n` zero-initialized bytes inside the arena, returning a
    /// scope-bound `[]u8` borrowing `self`.
    pub fn allocBytes(self: *Arena, n: usize) std.mem.Allocator.Error![]u8 {
        return self.alloc(u8, n);
    }

    /// Returns the total live bytes handed out since initialization or last `reset()`.
    pub fn bytesUsed(self: *const Arena) usize {
        return self.used_bytes;
    }

    /// Returns the total usable payload capacity across all currently held chunks.
    pub fn capacity(self: *const Arena) usize {
        return self.total_capacity;
    }

    /// Returns the number of currently held backing chunks.
    pub fn chunkCount(self: *const Arena) usize {
        return self.chunks;
    }

    /// Returns a snapshot of `(bytes_used, capacity, chunk_count)`.
    pub fn stats(self: *const Arena) ArenaStats {
        return .{
            .bytes_used = self.used_bytes,
            .capacity = self.total_capacity,
            .chunk_count = self.chunks,
        };
    }

    /// Returns a `std.mem.Allocator` interface backed by this `Arena` for
    /// `.zig` substrate code. Forbidden in Core `.zest` (`zest.core.raw_alloc`)
    /// so raw heap pointers cannot escape compile-time scope-bound tracking.
    pub fn allocator(self: *Arena) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = vtableAlloc,
        .resize = vtableResize,
        .remap = vtableRemap,
        .free = vtableFree,
    };

    fn vtableAlloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        _ = ret_addr;
        const self: *Arena = @ptrCast(@alignCast(ctx));
        return self.allocRaw(len, alignment.toByteUnits()) catch null;
    }

    fn vtableResize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        _ = alignment;
        _ = ret_addr;
        const self: *Arena = @ptrCast(@alignCast(ctx));
        const chunk = self.current orelse return false;
        const base: [*]u8 = @ptrCast(chunk);
        const base_addr = @intFromPtr(base);
        const mem_addr = @intFromPtr(memory.ptr);
        const end_addr = base_addr + self.offset;
        if (mem_addr < base_addr + @sizeOf(ChunkHeader) or mem_addr + memory.len != end_addr) {
            return false;
        }
        const mem_off = mem_addr - base_addr;
        const new_end_res = @addWithOverflow(mem_off, new_len);
        if (new_end_res[1] != 0 or new_end_res[0] > chunk.total_len) return false;
        self.offset = new_end_res[0];
        if (new_len >= memory.len) {
            self.used_bytes += new_len - memory.len;
        } else {
            self.used_bytes -= memory.len - new_len;
        }
        return true;
    }

    fn vtableRemap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        return if (vtableResize(ctx, memory, alignment, new_len, ret_addr)) memory.ptr else null;
    }

    fn vtableFree(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        _ = alignment;
        _ = ret_addr;
        const self: *Arena = @ptrCast(@alignCast(ctx));
        const chunk = self.current orelse return;
        const base: [*]u8 = @ptrCast(chunk);
        const base_addr = @intFromPtr(base);
        const mem_addr = @intFromPtr(memory.ptr);
        if (mem_addr >= base_addr + @sizeOf(ChunkHeader) and mem_addr + memory.len == base_addr + self.offset) {
            self.offset = mem_addr - base_addr;
            self.used_bytes -= memory.len;
        }
    }

    fn assertValueType(comptime T: type) void {
        if (std.zest.typeRequiresOwnedDeinit(T)) {
            @compileError("std.zest.Arena cannot allocate Owner type '" ++ @typeName(T) ++ "' (would leak on reset/deinit)");
        }
    }

    fn allocRaw(self: *Arena, len: usize, alignment: usize) std.mem.Allocator.Error![*]u8 {
        assert(len > 0);
        assert(math.isPowerOfTwo(alignment));

        // Fast path: bump within the current chunk using actual address alignment
        // so over-aligned requests work even in a chunk allocated for smaller alignment.
        if (self.current) |chunk| {
            assert(self.offset >= @sizeOf(ChunkHeader));
            assert(self.offset <= chunk.total_len);
            const base_ptr: [*]u8 = @ptrCast(chunk);
            const base_addr = @intFromPtr(base_ptr);
            const cur_addr = base_addr + self.offset;
            if (math.alignForwardChecked(cur_addr, alignment)) |aligned_addr| {
                const pad = aligned_addr - cur_addr;
                if (math.tryBump(self.offset, chunk.total_len, pad, 1)) |padded| {
                    if (math.tryBump(padded.new_offset, chunk.total_len, len, 1)) |bumped| {
                        self.offset = bumped.new_offset;
                        self.used_bytes += len;
                        assert((@intFromPtr(base_ptr + padded.new_offset) & (alignment - 1)) == 0);
                        return base_ptr + padded.new_offset;
                    }
                }
            }
        }

        // Slow path: allocate a new chunk large enough for `len` with alignment >= `alignment`.
        const chunk_align_bytes = @max(@alignOf(ChunkHeader), alignment);
        const chunk_align = std.mem.Alignment.fromByteUnits(chunk_align_bytes);
        const header_aligned = math.alignForwardChecked(@sizeOf(ChunkHeader), alignment) orelse return error.OutOfMemory;
        const prev_payload_cap = if (self.current) |c| c.total_len - @sizeOf(ChunkHeader) else 0;
        const payload_len = math.nextChunkSize(prev_payload_cap, len) orelse return error.OutOfMemory;
        const total_len_res = @addWithOverflow(header_aligned, payload_len);
        if (total_len_res[1] != 0) return error.OutOfMemory;
        const total_len = total_len_res[0];

        const raw = self.backing.rawAlloc(total_len, chunk_align, @returnAddress()) orelse return error.OutOfMemory;
        const header: *ChunkHeader = @ptrCast(@alignCast(raw));
        header.* = .{
            .prev = self.current,
            .total_len = total_len,
            .alignment = chunk_align,
        };
        self.current = header;
        self.offset = header_aligned + len;
        self.used_bytes += len;
        self.total_capacity += total_len - @sizeOf(ChunkHeader);
        self.chunks += 1;
        assert(self.offset <= total_len);
        assert((@intFromPtr(raw + header_aligned) & (alignment - 1)) == 0);
        return raw + header_aligned;
    }
};
