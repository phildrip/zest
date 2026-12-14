const std = @import("std");
const Arena = std.zest.Arena;

test "Arena: create, alloc, dupe, dupeZ, allocBytes, and stats" {
    var arena = Arena.init(std.testing.allocator);
    defer arena.deinit();

    try std.testing.expectEqual(@as(usize, 0), arena.bytesUsed());
    try std.testing.expectEqual(@as(usize, 0), arena.capacity());
    try std.testing.expectEqual(@as(usize, 0), arena.chunkCount());

    const p = try arena.create(u64, 0xdead_beef_cafe_babe);
    try std.testing.expectEqual(@as(u64, 0xdead_beef_cafe_babe), p.*);
    p.* += 1;
    try std.testing.expectEqual(@as(u64, 0xdead_beef_cafe_babf), p.*);

    const zeros = try arena.alloc(u32, 16);
    try std.testing.expectEqual(@as(usize, 16), zeros.len);
    for (zeros) |v| try std.testing.expectEqual(@as(u32, 0), v);
    zeros[3] = 42;
    try std.testing.expectEqual(@as(u32, 42), zeros[3]);

    const s1 = try arena.dupe(u8, "hello");
    const s2 = try arena.dupe(u8, "world");
    s1[0] = 'H';
    s2[0] = 'W';
    try std.testing.expectEqualStrings("Hello", s1);
    try std.testing.expectEqualStrings("World", s2);

    const z = try arena.dupeZ(u8, "cstr");
    try std.testing.expectEqualStrings("cstr", z);
    try std.testing.expectEqual(@as(u8, 0), z[4]);

    const bytes = try arena.allocBytes(32);
    try std.testing.expectEqual(@as(usize, 32), bytes.len);
    for (bytes) |b| try std.testing.expectEqual(@as(u8, 0), b);

    const st = arena.stats();
    try std.testing.expect(st.bytes_used >= 8 + 64 + 5 + 5 + 5 + 32);
    try std.testing.expect(st.capacity >= 4096);
    try std.testing.expectEqual(@as(usize, 1), st.chunk_count);
}

test "Arena: zero-length allocations and empty reset/deinit" {
    var arena = Arena.init(std.testing.allocator);
    defer arena.deinit();

    // Resetting an empty arena is a safe no-op.
    arena.reset();
    try std.testing.expectEqual(@as(usize, 0), arena.chunkCount());

    const e1 = try arena.alloc(u8, 0);
    const e2 = try arena.alloc(u64, 0);
    const e3 = try arena.dupe(u8, "");
    const e4 = try arena.allocBytes(0);
    try std.testing.expectEqual(@as(usize, 0), e1.len);
    try std.testing.expectEqual(@as(usize, 0), e2.len);
    try std.testing.expectEqual(@as(usize, 0), e3.len);
    try std.testing.expectEqual(@as(usize, 0), e4.len);
    try std.testing.expectEqual(@as(usize, 0), arena.chunkCount());

    // dupeZ("") still allocates the 1-byte NUL terminator.
    const ez = try arena.dupeZ(u8, "");
    try std.testing.expectEqual(@as(usize, 0), ez.len);
    try std.testing.expectEqual(@as(u8, 0), ez[0]);
    try std.testing.expectEqual(@as(usize, 1), arena.chunkCount());
}

test "Arena: multi-chunk geometric growth, oversized allocation, and reset chunk retention" {
    var arena = try Arena.initWithCapacity(std.testing.allocator, 256);
    defer arena.deinit();

    try std.testing.expectEqual(@as(usize, 1), arena.chunkCount());
    try std.testing.expectEqual(@as(usize, 256), arena.capacity());

    // Fill first chunk and spill into overflow chunks.
    const a = try arena.allocBytes(200);
    a[0] = 0xAA;
    a[199] = 0x55;
    try std.testing.expectEqual(@as(usize, 1), arena.chunkCount());

    const b = try arena.allocBytes(500);
    b[0] = 0xBB;
    try std.testing.expectEqual(@as(usize, 2), arena.chunkCount());

    // Single oversized allocation larger than default chunk size (4096).
    const big = try arena.allocBytes(16_384);
    big[0] = 1;
    big[16_383] = 2;
    try std.testing.expectEqual(@as(usize, 3), arena.chunkCount());
    try std.testing.expectEqual(@as(u8, 0xAA), a[0]);
    try std.testing.expectEqual(@as(u8, 0xBB), b[0]);

    // Reset frees overflow chunks and retains the original 256-byte first chunk.
    arena.reset();
    try std.testing.expectEqual(@as(usize, 1), arena.chunkCount());
    try std.testing.expectEqual(@as(usize, 0), arena.bytesUsed());
    try std.testing.expectEqual(@as(usize, 256), arena.capacity());

    // Subsequent allocation fits inside the retained first chunk without growing.
    const reused = try arena.allocBytes(128);
    try std.testing.expectEqual(@as(usize, 1), arena.chunkCount());
    try std.testing.expectEqual(@as(usize, 128), arena.bytesUsed());
    for (reused) |byte| try std.testing.expectEqual(@as(u8, 0), byte);
}

test "Arena: strict alignment for u8, u64, u128, @Vector(4, f64), and 64-byte aligned struct" {
    const CacheLine = struct {
        data: [64]u8 align(64),
    };

    var arena = Arena.init(std.testing.allocator);
    defer arena.deinit();

    const p1 = try arena.create(u8, 7);
    const p8 = try arena.create(u64, 0x1234_5678_9abc_def0);
    const p16 = try arena.create(u128, 0x1111_2222_3333_4444_5555_6666_7777_8888);
    const p32 = try arena.create(@Vector(4, f64), .{ 1.0, 2.0, 3.0, 4.0 });
    const p64 = try arena.alloc(CacheLine, 2);

    try std.testing.expectEqual(@as(u8, 7), p1.*);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(p8) % @alignOf(u64));
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(p16) % @alignOf(u128));
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(p32) % @alignOf(@Vector(4, f64)));
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(p64.ptr) % 64);

    try std.testing.expectEqual(@as(u64, 0x1234_5678_9abc_def0), p8.*);
    try std.testing.expectEqual(@as(u128, 0x1111_2222_3333_4444_5555_6666_7777_8888), p16.*);
    try std.testing.expectEqual(@as(f64, 4.0), p32.*[3]);
    try std.testing.expectEqual(@as(u8, 0), p64[1].data[63]);
}

test "Arena: substrate std.mem.Allocator interface and typeRequiresOwnedDeinit" {
    comptime {
        std.debug.assert(std.zest.typeRequiresOwnedDeinit(Arena));
    }

    var arena = Arena.init(std.testing.allocator);
    defer arena.deinit();

    const a = arena.allocator();
    var list: std.ArrayListUnmanaged(u32) = .empty;
    for (0..64) |i| {
        try list.append(a, @intCast(i * 3));
    }
    try std.testing.expectEqual(@as(usize, 64), list.items.len);
    try std.testing.expectEqual(@as(u32, 189), list.items[63]);
}

test "Arena: OOM injection via checkAllAllocationFailures leaves zero leaks" {
    const TestImpl = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var arena = try Arena.initWithCapacity(alloc, 128);
            defer arena.deinit();

            const p = try arena.create(u64, 99);
            try std.testing.expectEqual(@as(u64, 99), p.*);

            const s = try arena.dupe(u8, "zest-arena-oom-test");
            try std.testing.expectEqualStrings("zest-arena-oom-test", s);

            // Force overflow chunk allocation.
            const big = try arena.alloc(u64, 1024);
            big[1023] = 777;
            try std.testing.expectEqual(@as(u64, 777), big[1023]);

            arena.reset();

            const z = try arena.dupeZ(u8, "after-reset");
            try std.testing.expectEqualStrings("after-reset", z);
        }
    };

    try std.testing.checkAllAllocationFailures(std.testing.allocator, TestImpl.run, .{});
}

test "Arena: over-aligned 4096-byte struct on empty arena, reset, and deinit" {
    const PageAligned = struct {
        data: [4096]u8 align(4096),
    };

    var arena = Arena.init(std.testing.allocator);
    defer arena.deinit();

    const p = try arena.alloc(PageAligned, 1);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(p.ptr) % 4096);
    try std.testing.expectEqual(@as(u8, 0), p[0].data[0]);
    try std.testing.expectEqual(@as(u8, 0), p[0].data[4095]);
    p[0].data[0] = 0xAB;
    p[0].data[4095] = 0xCD;

    // Resetting retains the 4096-aligned first chunk and clears used_bytes.
    arena.reset();
    try std.testing.expectEqual(@as(usize, 1), arena.chunkCount());
    try std.testing.expectEqual(@as(usize, 0), arena.bytesUsed());

    // Subsequent 4096-aligned allocation succeeds cleanly in the retained chunk.
    const p2 = try arena.alloc(PageAligned, 1);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(p2.ptr) % 4096);
    try std.testing.expectEqual(@as(u8, 0), p2[0].data[0]);
    try std.testing.expectEqual(@as(u8, 0), p2[0].data[4095]);
}

test "Arena: Box(Arena) and deinitOwned recursively release arena chunks" {
    var boxed = try std.zest.Box(Arena).init(std.testing.allocator, Arena.init(std.testing.allocator));
    defer boxed.deinit(std.testing.allocator);

    const s = try boxed.getMut().dupe(u8, "boxed-arena-payload");
    try std.testing.expectEqualStrings("boxed-arena-payload", s);

    var direct = Arena.init(std.testing.allocator);
    _ = try direct.allocBytes(256);
    std.zest.deinitOwned(Arena, &direct, std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 0), direct.chunkCount());
}

test "Arena: alloc preserves sentinel arrays ([4:1]u8) and optionals (?u32)" {
    var arena = Arena.init(std.testing.allocator);
    defer arena.deinit();

    const sentinels = try arena.alloc([4:1]u8, 3);
    try std.testing.expectEqual(@as(usize, 3), sentinels.len);
    for (sentinels) |arr| {
        for (arr[0..4]) |b| try std.testing.expectEqual(@as(u8, 0), b);
        try std.testing.expectEqual(@as(u8, 1), arr[4]);
    }

    const opts = try arena.alloc(?u32, 4);
    try std.testing.expectEqual(@as(usize, 4), opts.len);
    for (opts) |v| try std.testing.expectEqual(@as(?u32, null), v);
}
