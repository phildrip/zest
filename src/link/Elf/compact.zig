//! Exact-layout file compaction for non-incremental ELF outputs.
//!
//! Why: Zig's self-hosted ELF linker places sections incrementally during
//! compilation via `findFreeSpace`/`growSection`. When `.text` or `.debug_info`
//! grows past an earlier gap, it moves to EOF and leaves megabytes of dead zero
//! padding behind (e.g. a stripped `ReleaseFast` hello world had `.text` at file
//! offset `0x3a5000` with >3 MiB of empty holes).
//!
//! How:
//! - On non-incremental builds (`cache_use != .incremental`), once all sections,
//!   relocations, and synthetic sections have been written, we collect every
//!   live disjoint file region (one per movable `PT_LOAD` segment so intra-segment
//!   and TLS relative offsets stay identical, plus one per non-alloc section).
//! - `planRegions` sorts regions by `old_offset` ascending and packs them tightly
//!   from `start_offset`, preserving `new_offset % alignment == vaddr % alignment`
//!   for `PT_LOAD` segments and `new_offset % alignment == 0` for non-alloc sections.
//! - `applyCompaction` uses a two-pass overlap-safe copy with a 64 KiB stack buffer:
//!   forward for left-moving regions, backward for right-moving regions, then
//!   zero-fills any alignment padding gaps and truncates EOF to `end_offset`.

const std = @import("std");
const mem = std.mem;
const Io = std.Io;
const assert = std.debug.assert;

/// A contiguous, non-overlapping file region to relocate during compaction.
pub const Region = struct {
    /// Original file offset of the region start (`> 0`).
    old_offset: u64,
    /// Size of the region in bytes (`> 0`).
    size: u64,
    /// Required alignment (power of two or positive integer; `0` treated as `1`).
    alignment: u64,
    /// Virtual address for `PT_LOAD` congruence (`new_offset % alignment == vaddr % alignment`).
    /// Must be `0` for non-alloc sections.
    vaddr: u64,
    /// Caller-assigned identifier (e.g. phdr index or section index).
    id: u32,
    /// Whether `id` identifies a `PT_LOAD` segment (`true`) or a non-alloc section (`false`).
    is_load: bool,
    /// Computed target file offset populated by `planRegions`.
    new_offset: u64 = 0,
};

/// Rounds `addr` upward to the smallest value `>= addr` satisfying
/// `result % alignment == vaddr % alignment`.
pub fn alignForwardCongruent(addr: u64, alignment: u64, vaddr: u64) u64 {
    return alignForwardCongruentChecked(addr, alignment, vaddr) orelse std.math.maxInt(u64);
}

/// Overflow-checked variant of `alignForwardCongruent`.
pub fn alignForwardCongruentChecked(addr: u64, alignment: u64, vaddr: u64) ?u64 {
    const a = if (alignment == 0) 1 else alignment;
    if (a == 1) return addr;
    const rem = vaddr % a;
    const cur_rem = addr % a;
    const delta = if (rem >= cur_rem) rem - cur_rem else a - (cur_rem - rem);
    return std.math.add(u64, addr, delta) catch null;
}

/// Returns the maximum `old_offset + size` across all non-empty regions.
pub fn maxOldEnd(regions: []const Region) PlanError!u64 {
    var max_end: u64 = 0;
    for (regions) |r| {
        if (r.size == 0) continue;
        const end = std.math.add(u64, r.old_offset, r.size) catch return error.InvalidLayout;
        if (end > max_end) max_end = end;
    }
    return max_end;
}

fn regionLessThan(_: void, lhs: Region, rhs: Region) bool {
    if (lhs.old_offset != rhs.old_offset) return lhs.old_offset < rhs.old_offset;
    return lhs.id < rhs.id;
}

/// Errors returned when input regions cannot be safely compacted in-place.
pub const PlanError = error{
    /// Two input regions overlap, start before `start_offset`, or overflow `u64`.
    InvalidLayout,
};

/// Computes tightly packed, alignment-valid `new_offset` values for `regions`
/// starting at `start_offset`, sorting `regions` by `old_offset` ascending.
/// Returns the exact compacted EOF offset.
pub fn planRegions(regions: []Region, start_offset: u64) PlanError!u64 {
    mem.sortUnstable(Region, regions, {}, regionLessThan);

    var prev_old_end: u64 = start_offset;
    for (regions) |r| {
        if (r.size == 0) continue;
        if (r.old_offset < prev_old_end) return error.InvalidLayout;
        prev_old_end = std.math.add(u64, r.old_offset, r.size) catch return error.InvalidLayout;
    }

    var cursor: u64 = start_offset;
    for (regions) |*r| {
        if (r.size == 0) {
            r.new_offset = r.old_offset;
            continue;
        }
        const aligned = alignForwardCongruentChecked(cursor, r.alignment, r.vaddr) orelse return error.InvalidLayout;
        r.new_offset = aligned;
        cursor = std.math.add(u64, aligned, r.size) catch return error.InvalidLayout;
    }
    return cursor;
}

/// Copies `size` bytes from `old_offset` to `new_offset` inside `file` using a
/// stack buffer so overlapping ranges within the same file never corrupt data.
pub fn copyWithinFileOverlapSafe(
    io: Io,
    file: Io.File,
    old_offset: u64,
    new_offset: u64,
    size: u64,
) !void {
    if (size == 0 or old_offset == new_offset) return;

    var buf: [64 * 1024]u8 = undefined;
    if (new_offset < old_offset) {
        var copied: u64 = 0;
        while (copied < size) {
            const chunk_len: usize = @intCast(@min(size - copied, buf.len));
            const n = try file.readPositionalAll(io, buf[0..chunk_len], old_offset + copied);
            if (n != chunk_len) return error.UnexpectedEndOfFile;
            try file.writePositionalAll(io, buf[0..chunk_len], new_offset + copied);
            copied += chunk_len;
        }
    } else {
        var remaining: u64 = size;
        while (remaining > 0) {
            const chunk_len: usize = @intCast(@min(remaining, buf.len));
            const off = remaining - chunk_len;
            const n = try file.readPositionalAll(io, buf[0..chunk_len], old_offset + off);
            if (n != chunk_len) return error.UnexpectedEndOfFile;
            try file.writePositionalAll(io, buf[0..chunk_len], new_offset + off);
            remaining = off;
        }
    }
}

/// Zero-fills `[start, end)` in `file` using a static zero buffer.
fn zeroRange(io: Io, file: Io.File, start: u64, end: u64) !void {
    if (end <= start) return;
    const zeros: [4096]u8 = @splat(0);
    var pos = start;
    while (pos < end) {
        const chunk_len: usize = @intCast(@min(end - pos, zeros.len));
        try file.writePositionalAll(io, zeros[0..chunk_len], pos);
        pos += chunk_len;
    }
}

/// Applies a plan previously produced by `planRegions` to `file` in-place:
/// 1. Forward pass moves every region with `new_offset < old_offset`.
/// 2. Backward pass moves every region with `new_offset > old_offset`.
/// 3. Zero-fills every alignment gap between `start_offset` and `end_offset`.
/// 4. Truncates `file` to `end_offset`.
///
/// Precondition: `regions` must be sorted by `old_offset` ascending and disjoint
/// (guaranteed when produced by `planRegions`).
pub fn applyCompaction(
    io: Io,
    file: Io.File,
    regions: []const Region,
    start_offset: u64,
    end_offset: u64,
) !void {
    // Pass 1: left moves (ascending). Because `new_offset[i] < old_offset[i] <= old_offset[j]`
    // for all j > i, and `new_offset[i] >= new_end[j] > old_end[j]` for any right-moving j < i,
    // no unread source bytes are ever overwritten.
    for (regions) |r| {
        if (r.size == 0 or r.new_offset >= r.old_offset) continue;
        try copyWithinFileOverlapSafe(io, file, r.old_offset, r.new_offset, r.size);
    }

    // Pass 2: right moves (descending). Symmetrically, `new_offset[i] > old_offset[i] >= old_end[j]`
    // for all j < i, and all j > i already occupy non-overlapping final slots >= new_end[i].
    var i: usize = regions.len;
    while (i > 0) {
        i -= 1;
        const r = regions[i];
        if (r.size == 0 or r.new_offset <= r.old_offset) continue;
        try copyWithinFileOverlapSafe(io, file, r.old_offset, r.new_offset, r.size);
    }

    // Pass 3: zero-fill alignment gaps between compacted regions.
    var cursor = start_offset;
    for (regions) |r| {
        if (r.size == 0) continue;
        assert(r.new_offset >= cursor);
        if (r.new_offset > cursor) {
            try zeroRange(io, file, cursor, r.new_offset);
        }
        cursor = r.new_offset + r.size;
    }
    if (end_offset > cursor) {
        try zeroRange(io, file, cursor, end_offset);
    }

    // Pass 4: truncate file to exact compacted EOF.
    try file.setLength(io, end_offset);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "alignForwardCongruent preserves virtual address congruence" {
    const testing = std.testing;
    try testing.expectEqual(@as(u64, 0x1000), alignForwardCongruent(0x218, 0x1000, 0x1001000));
    try testing.expectEqual(@as(u64, 0x234), alignForwardCongruent(0x218, 0x1000, 0x1001234));
    try testing.expectEqual(@as(u64, 0x2234), alignForwardCongruent(0x1300, 0x1000, 0x1001234));
    try testing.expectEqual(@as(u64, 0x100), alignForwardCongruent(0x100, 8, 0));
    try testing.expectEqual(@as(u64, 0x108), alignForwardCongruent(0x101, 8, 0));
    try testing.expectEqual(@as(u64, 0x103), alignForwardCongruent(0x103, 0, 0));
}

test "planRegions and applyCompaction compact holes with left, right, and mixed moves" {
    const testing = std.testing;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Case 1: Large holes mimicking hello_rf_zssa (.tdata @ 0x1f000, .text @ 0x3a5000).
    {
        const file = try tmp.dir.createFile(io, "holes.bin", .{ .read = true });
        defer file.close(io);

        const header = "HEADER_DATA_1234";
        const seg_a = "SEGMENT_A_PAYLOAD_BYTES!";
        const seg_b = "SEGMENT_B_CODE_SECTION_CONTENT_1234567890";
        const sym_c = "SYMTAB";

        try file.writePositionalAll(io, header, 0);
        try file.writePositionalAll(io, seg_a, 0x1f000);
        try file.writePositionalAll(io, sym_c, 0x30000);
        try file.writePositionalAll(io, seg_b, 0x50000);
        try file.setLength(io, 0x50000 + seg_b.len);

        var regions = [_]Region{
            .{ .old_offset = 0x50000, .size = seg_b.len, .alignment = 0x1000, .vaddr = 0x1001000, .id = 2, .is_load = true },
            .{ .old_offset = 0x1f000, .size = seg_a.len, .alignment = 0x1000, .vaddr = 0x1100000, .id = 1, .is_load = true },
            .{ .old_offset = 0x30000, .size = sym_c.len, .alignment = 8, .vaddr = 0, .id = 3, .is_load = false },
        };

        const end_off = try planRegions(&regions, 0x200);
        try applyCompaction(io, file, &regions, 0x200, end_off);

        try testing.expectEqual(end_off, try file.length(io));
        try testing.expect(end_off < 0x3000); // shrank from >320 KiB to <12 KiB

        var out_hdr: [header.len]u8 = undefined;
        try testing.expectEqual(header.len, try file.readPositionalAll(io, &out_hdr, 0));
        try testing.expectEqualStrings(header, &out_hdr);

        for (regions) |r| {
            const expected: []const u8 = switch (r.id) {
                1 => seg_a,
                2 => seg_b,
                3 => sym_c,
                else => unreachable,
            };
            try testing.expectEqual(r.vaddr % r.alignment, r.new_offset % r.alignment);
            var got: [64]u8 = undefined;
            try testing.expectEqual(expected.len, try file.readPositionalAll(io, got[0..expected.len], r.new_offset));
            try testing.expectEqualStrings(expected, got[0..expected.len]);
        }
    }

    // Case 2: Mixed left + right moves (region 1 shifts right for alignment while region 2 shifts left).
    {
        const file = try tmp.dir.createFile(io, "mixed.bin", .{ .read = true });
        defer file.close(io);

        const r0 = "R0_DATA_1234";
        const r1 = "R1_RIGHT_SHIFT_ME";
        const r2 = "R2_LEFT_SHIFT_FROM_FAR_AWAY";

        try file.writePositionalAll(io, r0, 0x40);
        try file.writePositionalAll(io, r1, 0x50);
        try file.writePositionalAll(io, r2, 0x4000);

        var regions = [_]Region{
            .{ .old_offset = 0x40, .size = r0.len, .alignment = 1, .vaddr = 0, .id = 0, .is_load = false },
            .{ .old_offset = 0x50, .size = r1.len, .alignment = 0x1000, .vaddr = 0x1000, .id = 1, .is_load = true },
            .{ .old_offset = 0x4000, .size = r2.len, .alignment = 8, .vaddr = 0, .id = 2, .is_load = false },
        };

        const end_off = try planRegions(&regions, 0x20);
        try testing.expect(regions[1].new_offset > regions[1].old_offset);
        try testing.expect(regions[2].new_offset < regions[2].old_offset);
        try applyCompaction(io, file, &regions, 0x20, end_off);

        var got: [64]u8 = undefined;
        for (regions) |r| {
            const expected: []const u8 = switch (r.id) {
                0 => r0,
                1 => r1,
                2 => r2,
                else => unreachable,
            };
            try testing.expectEqual(expected.len, try file.readPositionalAll(io, got[0..expected.len], r.new_offset));
            try testing.expectEqualStrings(expected, got[0..expected.len]);
        }

        // Verify alignment gap before r1 is zero-filled (no stale bytes).
        var gap_byte: [16]u8 = undefined;
        try testing.expectEqual(gap_byte.len, try file.readPositionalAll(io, &gap_byte, 0x50));
        try testing.expectEqualSlices(u8, &@as([16]u8, @splat(0)), &gap_byte);
    }

    // Case 3: Overlapping input regions are rejected.
    {
        var bad = [_]Region{
            .{ .old_offset = 0x100, .size = 0x50, .alignment = 1, .vaddr = 0, .id = 0, .is_load = false },
            .{ .old_offset = 0x120, .size = 0x50, .alignment = 1, .vaddr = 0, .id = 1, .is_load = false },
        };
        try testing.expectError(error.InvalidLayout, planRegions(&bad, 0x40));
    }

    // Case 4: Overflowing offset+size is rejected instead of panicking.
    {
        var overflow = [_]Region{
            .{ .old_offset = std.math.maxInt(u64) - 8, .size = 32, .alignment = 1, .vaddr = 0, .id = 0, .is_load = false },
        };
        try testing.expectError(error.InvalidLayout, planRegions(&overflow, 0x40));
    }

    // Case 5: Trailing padding where old_offset + size exceeds EOF must zero-extend safely.
    {
        const file = try tmp.dir.createFile(io, "short_tail.bin", .{ .read = true });
        defer file.close(io);

        try file.writePositionalAll(io, "HEADER", 0);
        try file.writePositionalAll(io, "DATA", 0x1000);
        // Simulate unwritten trailing padding in a segment whose filesz ends at 0x1100 while file length is 0x1004.
        try file.setLength(io, 0x1004);

        var regions = [_]Region{
            .{ .old_offset = 0x1000, .size = 0x100, .alignment = 0x1000, .vaddr = 0x1000, .id = 1, .is_load = true },
        };
        const end_off = try planRegions(&regions, 0x40);
        const max_old = try maxOldEnd(&regions);
        try testing.expectEqual(@as(u64, 0x1100), max_old);
        const orig_len = try file.length(io);
        try testing.expect(max_old > orig_len);
        try file.setLength(io, max_old);
        try applyCompaction(io, file, &regions, 0x40, end_off);
        try testing.expectEqual(end_off, try file.length(io));
    }
}

test "copyWithinFileOverlapSafe handles overlapping forward and backward copies" {
    const testing = std.testing;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const payload_len = 150 * 1024; // > 64 KiB buffer to test multi-chunk overlap
    const payload = try testing.allocator.alloc(u8, payload_len);
    defer testing.allocator.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate(i * 31 + 7);

    const file = try tmp.dir.createFile(io, "overlap.bin", .{ .read = true });
    defer file.close(io);

    // Forward overlapping copy (shift left by 1000 bytes).
    try file.writePositionalAll(io, payload, 2000);
    try copyWithinFileOverlapSafe(io, file, 2000, 1000, payload_len);
    const out = try testing.allocator.alloc(u8, payload_len);
    defer testing.allocator.free(out);
    try testing.expectEqual(payload_len, try file.readPositionalAll(io, out, 1000));
    try testing.expectEqualSlices(u8, payload, out);

    // Backward overlapping copy (shift right by 1000 bytes).
    try file.writePositionalAll(io, payload, 1000);
    try copyWithinFileOverlapSafe(io, file, 1000, 2000, payload_len);
    try testing.expectEqual(payload_len, try file.readPositionalAll(io, out, 2000));
    try testing.expectEqualSlices(u8, payload, out);
}
