const std = @import("std");
const Handle = std.zest.Handle;
const SlotMap = std.zest.SlotMap;
const Box = std.zest.Box;
const OwnedSlice = std.zest.OwnedSlice;

test "SlotMap: Handle size, type isolation, zero sentinel, and eql" {
    comptime {
        std.debug.assert(@sizeOf(Handle(u32)) == 4);
        std.debug.assert(@sizeOf(Handle(u64)) == 4);
        std.debug.assert(Handle(u32) != Handle(u64));
        std.debug.assert(Handle(u32).Tag == u32);
        std.debug.assert(std.zest.typeRequiresOwnedDeinit(SlotMap(u32)));
        std.debug.assert(std.zest.typeRequiresOwnedDeinit(SlotMap(Box(u64))));
    }

    const zero: Handle(u32) = @bitCast(@as(u32, 0));
    try std.testing.expect(zero.eql(Handle(u32).invalid));
    try std.testing.expectEqual(@as(u20, 0), zero.index);
    try std.testing.expectEqual(@as(u12, 0), zero.gen);

    const a: Handle(u32) = .{ .index = 3, .gen = 1 };
    const b: Handle(u32) = .{ .index = 3, .gen = 1 };
    const c: Handle(u32) = .{ .index = 3, .gen = 2 };
    const d: Handle(u32) = .{ .index = 4, .gen = 1 };
    try std.testing.expect(a.eql(b));
    try std.testing.expect(!a.eql(c));
    try std.testing.expect(!a.eql(d));
}

test "SlotMap: POD insert, get, getMut, remove, count, contains, clearRetainingCapacity, nextHandle" {
    const alloc = std.testing.allocator;
    var map: SlotMap(u64) = .empty;
    defer map.deinit(alloc);

    try std.testing.expectEqual(@as(usize, 0), map.count());
    const zero_h: Handle(u64) = @bitCast(@as(u32, 0));
    try std.testing.expect(!map.contains(zero_h));
    try std.testing.expect(map.get(zero_h) == null);
    try std.testing.expect(map.getMut(zero_h) == null);
    try std.testing.expect(map.remove(zero_h) == null);

    const h1 = try map.insert(alloc, 10);
    const h2 = try map.insert(alloc, 20);
    const h3 = try map.insert(alloc, 30);
    try std.testing.expectEqual(@as(usize, 3), map.count());
    try std.testing.expect(map.contains(h1));
    try std.testing.expect(map.contains(h2));
    try std.testing.expect(map.contains(h3));
    try std.testing.expectEqual(@as(u64, 10), map.get(h1).?.*);
    try std.testing.expectEqual(@as(u64, 20), map.get(h2).?.*);
    try std.testing.expectEqual(@as(u64, 30), map.get(h3).?.*);

    map.getMut(h2).?.* = 25;
    try std.testing.expectEqual(@as(u64, 25), map.get(h2).?.*);

    // Borrow-free iteration via nextHandle allows getMut inside the loop.
    var cursor: usize = 0;
    var visited: usize = 0;
    while (map.nextHandle(&cursor)) |h| {
        map.getMut(h).?.* += 1;
        visited += 1;
    }
    try std.testing.expectEqual(@as(usize, 3), visited);
    try std.testing.expectEqual(@as(u64, 11), map.get(h1).?.*);
    try std.testing.expectEqual(@as(u64, 26), map.get(h2).?.*);
    try std.testing.expectEqual(@as(u64, 31), map.get(h3).?.*);

    // Remove middle element and verify dangling handle rejection.
    try std.testing.expectEqual(@as(?u64, 26), map.remove(h2));
    try std.testing.expectEqual(@as(usize, 2), map.count());
    try std.testing.expect(!map.contains(h2));
    try std.testing.expect(map.get(h2) == null);
    try std.testing.expect(map.getMut(h2) == null);
    try std.testing.expect(map.remove(h2) == null);

    // Reuse freed slot: same index, strictly incremented generation; old handle still rejected.
    const h4 = try map.insert(alloc, 400);
    try std.testing.expectEqual(h2.index, h4.index);
    try std.testing.expect(h4.gen == h2.gen + 1);
    try std.testing.expect(!map.contains(h2));
    try std.testing.expect(map.get(h2) == null);
    try std.testing.expectEqual(@as(u64, 400), map.get(h4).?.*);

    // clearRetainingCapacity invalidates all live handles and resets count to 0.
    map.clearRetainingCapacity(alloc);
    try std.testing.expectEqual(@as(usize, 0), map.count());
    try std.testing.expect(!map.contains(h1));
    try std.testing.expect(!map.contains(h3));
    try std.testing.expect(!map.contains(h4));
    try std.testing.expect(map.get(h1) == null);
    try std.testing.expect(map.get(h4) == null);

    var c2: usize = 0;
    try std.testing.expect(map.nextHandle(&c2) == null);

    // Re-inserting after clearRetainingCapacity reuses slots with bumped generations.
    const h5 = try map.insert(alloc, 500);
    try std.testing.expectEqual(@as(usize, 1), map.count());
    try std.testing.expectEqual(@as(u64, 500), map.get(h5).?.*);
    try std.testing.expect(!map.contains(h1));
    try std.testing.expect(!map.contains(h3));
    try std.testing.expect(!map.contains(h4));
}

test "SlotMap: generation retirement at maxInt(u12) prevents ABA wrap" {
    const alloc = std.testing.allocator;
    var map = SlotMap(u32).init();
    defer map.deinit(alloc);

    const h0 = try map.insert(alloc, 1);
    try std.testing.expectEqual(@as(u20, 0), h0.index);
    try std.testing.expectEqual(@as(u12, 1), h0.gen);

    // Drive slot 0 all the way to maxInt(u12) (4095) and verify retirement on remove.
    var cur = h0;
    var step: u32 = 1;
    while (step < std.math.maxInt(u12)) : (step += 1) {
        try std.testing.expectEqual(@as(?u32, step), map.remove(cur));
        cur = try map.insert(alloc, step + 1);
        try std.testing.expectEqual(@as(u20, 0), cur.index);
        try std.testing.expectEqual(@as(u12, @intCast(step + 1)), cur.gen);
    }

    try std.testing.expectEqual(std.math.maxInt(u12), cur.gen);
    try std.testing.expectEqual(@as(?u32, std.math.maxInt(u12)), map.remove(cur));
    try std.testing.expectEqual(@as(usize, 0), map.count());
    try std.testing.expect(!map.contains(cur));
    try std.testing.expect(!map.contains(h0));

    // Next insert MUST NOT reuse retired slot 0 (must allocate slot 1 instead).
    const fresh = try map.insert(alloc, 9999);
    try std.testing.expectEqual(@as(u20, 1), fresh.index);
    try std.testing.expectEqual(@as(u12, 1), fresh.gen);
    try std.testing.expect(!map.contains(h0));
    try std.testing.expect(!map.contains(cur));
    try std.testing.expectEqual(@as(u32, 9999), map.get(fresh).?.*);
}

test "SlotMap: getTwoMut and swap edge cases" {
    const alloc = std.testing.allocator;
    var map: SlotMap(u32) = .empty;
    defer map.deinit(alloc);

    const a = try map.insert(alloc, 10);
    const b = try map.insert(alloc, 20);
    const c = try map.insert(alloc, 30);

    // Distinct handles (a.index < b.index).
    const pair_ab = map.getTwoMut(a, b).?;
    pair_ab.first.* += 1;
    pair_ab.second.* += 2;
    try std.testing.expectEqual(@as(u32, 11), map.get(a).?.*);
    try std.testing.expectEqual(@as(u32, 22), map.get(b).?.*);

    // Distinct handles in reverse index order (c.index > a.index).
    const pair_ca = map.getTwoMut(c, a).?;
    pair_ca.first.* += 3;
    pair_ca.second.* += 4;
    try std.testing.expectEqual(@as(u32, 33), map.get(c).?.*);
    try std.testing.expectEqual(@as(u32, 15), map.get(a).?.*);

    // Equal handles MUST return null (no mutable aliasing).
    try std.testing.expect(map.getTwoMut(a, a) == null);

    // Stale or zero handles MUST return null.
    _ = map.remove(b);
    try std.testing.expect(map.getTwoMut(a, b) == null);
    try std.testing.expect(map.getTwoMut(b, a) == null);
    try std.testing.expect(map.getTwoMut(a, Handle(u32).invalid) == null);

    // swap: distinct valid handles.
    try std.testing.expect(map.swap(a, c));
    try std.testing.expectEqual(@as(u32, 33), map.get(a).?.*);
    try std.testing.expectEqual(@as(u32, 15), map.get(c).?.*);

    // swap: equal valid handle is a no-op returning true.
    try std.testing.expect(map.swap(a, a));
    try std.testing.expectEqual(@as(u32, 33), map.get(a).?.*);

    // swap: invalid/stale handle returns false without mutating.
    try std.testing.expect(!map.swap(a, b));
    try std.testing.expect(!map.swap(b, a));
    try std.testing.expect(!map.swap(b, b));
    try std.testing.expectEqual(@as(u32, 33), map.get(a).?.*);
}

test "SlotMap: Owner elements (Box, OwnedSlice, nested SlotMap)" {
    const alloc = std.testing.allocator;

    // 1. SlotMap(Box(u64))
    {
        var map: SlotMap(Box(u64)) = .empty;
        defer map.deinit(alloc);

        const h1 = try map.insert(alloc, try Box(u64).init(alloc, 100));
        const h2 = try map.insert(alloc, try Box(u64).init(alloc, 200));
        const h3 = try map.insert(alloc, try Box(u64).init(alloc, 300));

        try std.testing.expect(map.swap(h1, h3));
        try std.testing.expectEqual(@as(u64, 300), map.get(h1).?.get().*);
        try std.testing.expectEqual(@as(u64, 100), map.get(h3).?.get().*);

        var removed = map.remove(h2).?;
        try std.testing.expectEqual(@as(u64, 200), removed.get().*);
        removed.deinit(alloc);

        // Reuse freed slot with a fresh Box.
        const h4 = try map.insert(alloc, try Box(u64).init(alloc, 400));
        try std.testing.expectEqual(h2.index, h4.index);
        try std.testing.expectEqual(@as(u64, 400), map.get(h4).?.get().*);

        // clearRetainingCapacity destroys remaining live Boxes with zero leaks.
        map.clearRetainingCapacity(alloc);
        try std.testing.expectEqual(@as(usize, 0), map.count());

        // Insert one more to verify deinit destroys remaining Boxes cleanly.
        _ = try map.insert(alloc, try Box(u64).init(alloc, 500));
    }

    // 2. SlotMap(OwnedSlice(u8))
    {
        var map: SlotMap(OwnedSlice(u8)) = .empty;
        defer map.deinit(alloc);

        const h1 = try map.insert(alloc, try OwnedSlice(u8).dupe(alloc, "alpha"));
        const h2 = try map.insert(alloc, try OwnedSlice(u8).dupe(alloc, "beta"));
        try std.testing.expectEqualSlices(u8, "alpha", map.get(h1).?.constSlice());
        try std.testing.expectEqualSlices(u8, "beta", map.get(h2).?.constSlice());
    }

    // 3. Nested SlotMap(SlotMap(u32)) and Box(SlotMap(u32)) via deinitOwned
    {
        var outer: SlotMap(SlotMap(u32)) = .empty;
        defer outer.deinit(alloc);

        var inner: SlotMap(u32) = .empty;
        _ = try inner.insert(alloc, 7);
        _ = try inner.insert(alloc, 8);
        const oh = try outer.insert(alloc, inner);
        try std.testing.expectEqual(@as(usize, 2), outer.get(oh).?.count());

        var boxed_map = try Box(SlotMap(u32)).init(alloc, .empty);
        defer boxed_map.deinit(alloc);
        _ = try boxed_map.getMut().insert(alloc, 99);
        try std.testing.expectEqual(@as(usize, 1), boxed_map.get().count());
    }
}

test "SlotMap: cyclic parent/child graph with zero leaks" {
    const Node = struct {
        val: i32,
        parent: ?Handle(@This()) = null,
        children: std.ArrayListUnmanaged(Handle(@This())) = .empty,
    };

    const alloc = std.testing.allocator;
    var arena: SlotMap(Node) = .empty;
    defer arena.deinit(alloc);

    const root = try arena.insert(alloc, .{ .val = 1 });
    const left = try arena.insert(alloc, .{ .val = 2, .parent = root });
    const right = try arena.insert(alloc, .{ .val = 3, .parent = root });

    try arena.getMut(root).?.children.append(alloc, left);
    try arena.getMut(root).?.children.append(alloc, right);
    // Add a cyclic back-edge from `left` to `root` to verify cyclic graphs tear down cleanly!
    try arena.getMut(left).?.children.append(alloc, root);

    // Mutate parent and child simultaneously via getTwoMut.
    const pair = arena.getTwoMut(root, left).?;
    pair.first.val += 10;
    pair.second.val += 20;

    try std.testing.expectEqual(@as(i32, 11), arena.get(root).?.val);
    try std.testing.expectEqual(@as(i32, 22), arena.get(left).?.val);
    try std.testing.expect(arena.get(left).?.parent.?.eql(root));
    try std.testing.expectEqual(@as(usize, 2), arena.get(root).?.children.items.len);
}

test "SlotMap: OOM injection leaves POD and Box elements leak-free and untouched" {
    const podScenario = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var map: SlotMap(u64) = .empty;
            defer map.deinit(alloc);

            const h1 = try map.insert(alloc, 10);
            const h2 = try map.insert(alloc, 20);
            const h3 = try map.insert(alloc, 30);
            _ = map.remove(h2);
            const h4 = try map.insert(alloc, 40);
            try std.testing.expectEqual(@as(u64, 10), map.get(h1).?.*);
            try std.testing.expectEqual(@as(u64, 30), map.get(h3).?.*);
            try std.testing.expectEqual(@as(u64, 40), map.get(h4).?.*);
        }
    }.run;

    const ownerScenario = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var map: SlotMap(Box(u64)) = .empty;
            defer map.deinit(alloc);

            var i: u64 = 0;
            while (i < 8) : (i += 1) {
                var b = try Box(u64).init(alloc, i * 10);
                errdefer b.deinit(alloc);
                _ = try map.insert(alloc, b);
            }
            try std.testing.expectEqual(@as(usize, 8), map.count());
        }
    }.run;

    try std.testing.checkAllAllocationFailures(std.testing.allocator, podScenario, .{});
    try std.testing.checkAllAllocationFailures(std.testing.allocator, ownerScenario, .{});

    // Also explicitly verify OOM on first insert into an `.empty` map leaves zero allocations
    // even if caller does NOT call `deinit` on the `.empty` map.
    var fail_index: usize = 0;
    while (fail_index < 3) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{
            .fail_index = fail_index,
        });
        var map: SlotMap(u64) = .empty;
        try std.testing.expectError(error.OutOfMemory, map.insert(failing.allocator(), 42));
        try std.testing.expectEqual(@as(usize, 0), map.count());
    }
}
