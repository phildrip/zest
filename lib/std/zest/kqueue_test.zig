//! Unit & live Darwin kqueue integration tests for `std.zest.Kqueue`.
//!
//! Runs both natively on Linux/Windows (testing the portable in-memory reactor,
//! thread-safe `post()`, timer wheel ordering & cancellation, slot-table
//! accounting, and Core `.zest` `StackClass`/`FiberId` integration) AND live on
//! macOS / Darwin (exercising real `kqueue()`, `kevent()`, `EVFILT_USER` +
//! `NOTE_TRIGGER`, `EVFILT_READ` / `EVFILT_WRITE` over a POSIX `pipe()`,
//! `cancelOp`, and timer expiration with zero leaks under `std.testing.allocator`).

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const kqueue_mod = std.zest.kqueue;
const Kqueue = std.zest.Kqueue;
const Completion = kqueue_mod.Completion;

test {
    testing.refAllDecls(kqueue_mod);
}

test "Kqueue: init/deinit, invalid options, and Core .zest StackClass integration" {
    const gpa = testing.allocator;

    try testing.expectError(error.InvalidOptions, Kqueue.init(gpa, .{ .max_ops = 0 }));

    var reactor = try Kqueue.init(gpa, .{ .max_ops = 16 });
    defer reactor.deinit();

    try testing.expectEqual(Kqueue.StackClass.small_4k, Kqueue.stackClassForBudget(2048));
    try testing.expectEqual(Kqueue.StackClass.medium_8k, Kqueue.stackClassForBudget(8192));
    try testing.expectEqual(Kqueue.StackClass.large_16k, Kqueue.stackClassForBudget(20000));
    try testing.expectEqual(Kqueue.StackClass.xl_64k, Kqueue.stackClassForBudget(40000));
    try testing.expect(!Kqueue.FiberId.invalid.isValid());
}

test "Kqueue: post and batched poll preserve key, user_data, and bytes_transferred" {
    const gpa = testing.allocator;
    var reactor = try Kqueue.init(gpa, .{ .max_ops = 32 });
    defer reactor.deinit();

    try reactor.post(0x1001, 0xDEAD_BEEF_CAFE_0001, 128);
    try reactor.post(0x1002, 0xDEAD_BEEF_CAFE_0002, 256);
    try reactor.post(0x1003, 0, 512);

    var events: [8]Completion = undefined;
    var got: usize = 0;
    while (got < 3) {
        const n = try reactor.poll(events[got..], 1000);
        try testing.expect(n > 0);
        got += n;
    }

    try testing.expectEqual(@as(usize, 3), got);
    try testing.expectEqual(@as(usize, 0x1001), events[0].key);
    try testing.expectEqual(@as(u64, 0xDEAD_BEEF_CAFE_0001), events[0].user_data);
    try testing.expectEqual(@as(u32, 128), events[0].bytes_transferred);
    try testing.expectEqual(Completion.Kind.posted, events[0].kind);

    try testing.expectEqual(@as(usize, 0x1002), events[1].key);
    try testing.expectEqual(@as(u64, 0xDEAD_BEEF_CAFE_0002), events[1].user_data);
    try testing.expectEqual(@as(u32, 256), events[1].bytes_transferred);

    try testing.expectEqual(@as(usize, 0x1003), events[2].key);
    try testing.expectEqual(@as(u64, 0), events[2].user_data);
    try testing.expectEqual(@as(u32, 512), events[2].bytes_transferred);

    // Non-blocking poll on empty reactor returns 0 immediately.
    const empty_n = try reactor.poll(&events, 0);
    try testing.expectEqual(@as(usize, 0), empty_n);

    const st = reactor.stats();
    try testing.expectEqual(@as(u64, 3), st.posted_events);
    try testing.expectEqual(@as(u32, 0), st.in_flight_ops);
}

test "Kqueue: unaligned odd user_data and multi-threaded concurrent post()" {
    const gpa = testing.allocator;
    var reactor = try Kqueue.init(gpa, .{ .max_ops = 16 });
    defer reactor.deinit();

    // Explicitly exercise non-8-byte-aligned `user_data` tags (1, 3, 5, 7).
    const odd_tags = [_]u64{ 1, 3, 5, 7 };
    for (odd_tags, 0..) |tag, i| {
        try reactor.post(0x2000 + i, tag, @intCast(i + 1));
    }

    var events: [8]Completion = undefined;
    var got: usize = 0;
    while (got < odd_tags.len) {
        const n = try reactor.poll(events[got..], 1000);
        try testing.expect(n > 0);
        got += n;
    }
    try testing.expectEqual(odd_tags.len, got);
    for (odd_tags, 0..) |tag, i| {
        try testing.expectEqual(tag, events[i].user_data);
        try testing.expectEqual(Completion.Kind.posted, events[i].kind);
    }
    try testing.expectEqual(@as(u64, odd_tags.len), reactor.stats().posted_events);

    // Verify `post()` is thread-safe across OS threads on BOTH Darwin (EVFILT_USER)
    // and non-Darwin portable hosts (mutex-protected posted queue).
    // Guarded by `!builtin.single_threaded` so single-threaded targets (e.g.
    // `.stage2_aarch64` / `-fsingle-threaded`) compile cleanly.
    if (!builtin.single_threaded) {
        const Worker = struct {
            fn run(r: *Kqueue) void {
                for (0..16) |idx| {
                    r.post(0x3000 + idx, 0xCAFE_0001 + idx * 2, 1) catch unreachable;
                }
            }
        };
        const t = try std.Thread.spawn(.{}, Worker.run, .{&reactor});
        defer t.join();

        var thread_got: usize = 0;
        var sum_keys: usize = 0;
        while (thread_got < 16) {
            const n = try reactor.poll(&events, 100);
            for (events[0..n]) |ev| {
                try testing.expectEqual(Completion.Kind.posted, ev.kind);
                sum_keys += ev.key;
                thread_got += 1;
            }
            if (n == 0) std.Thread.yield() catch {};
        }
        try testing.expectEqual(@as(usize, 16), thread_got);
        var expected_sum: usize = 0;
        for (0..16) |idx| expected_sum += 0x3000 + idx;
        try testing.expectEqual(expected_sum, sum_keys);
        try testing.expectEqual(@as(u64, odd_tags.len + 16), reactor.stats().posted_events);
    }
}

test "Kqueue: repeated partial drains compact posted_queue with bounded capacity" {
    const gpa = testing.allocator;
    var reactor = try Kqueue.init(gpa, .{ .max_ops = 16, .initial_posted_capacity = 64 });
    defer reactor.deinit();

    // Seed 2 items so the queue stays non-empty across every partial poll.
    try reactor.post(1, 1, 1);
    try reactor.post(2, 2, 1);

    var one: [1]Completion = undefined;
    for (0..300) |i| {
        try reactor.post(100 + i, @intCast(i), 1);
        const n = try reactor.poll(&one, 0);
        try testing.expectEqual(@as(usize, 1), n);
        try testing.expectEqual(Completion.Kind.posted, one[0].kind);
    }

    // With prefix compaction, backing capacity stays bounded instead of growing
    // linearly with total posted count.
    try testing.expect(reactor.posted_queue.capacity <= 128);
}

test "Kqueue: timer wheel ordering and cancellation" {
    const gpa = testing.allocator;
    var reactor = try Kqueue.init(gpa, .{ .max_ops = 16 });
    defer reactor.deinit();

    const t_late = try reactor.scheduleTimer(20 * std.time.ns_per_ms, 300);
    const t_cancel = try reactor.scheduleTimer(5 * std.time.ns_per_ms, 200);
    const t_early = try reactor.scheduleTimer(1 * std.time.ns_per_ms, 100);
    _ = t_late;
    _ = t_early;

    try testing.expect(reactor.cancelTimer(t_cancel));
    try testing.expect(!reactor.cancelTimer(t_cancel)); // idempotent

    var fired: [4]u64 = undefined;
    var fired_len: usize = 0;
    var events: [4]Completion = undefined;
    var iters: usize = 0;
    while (fired_len < 2 and iters < 20) : (iters += 1) {
        const n = try reactor.poll(&events, 100);
        for (events[0..n]) |ev| {
            try testing.expectEqual(Completion.Kind.timer, ev.kind);
            try testing.expectEqual(kqueue_mod.timer_completion_key, ev.key);
            fired[fired_len] = ev.user_data;
            fired_len += 1;
        }
    }

    try testing.expectEqual(@as(usize, 2), fired_len);
    try testing.expectEqual(@as(u64, 100), fired[0]);
    try testing.expectEqual(@as(u64, 300), fired[1]);

    const st = reactor.stats();
    try testing.expectEqual(@as(u64, 3), st.timers_scheduled);
    try testing.expectEqual(@as(u64, 2), st.timers_fired);
    try testing.expectEqual(@as(u64, 1), st.timers_cancelled);
}

test "Kqueue: Darwin live pipe EVFILT_READ / EVFILT_WRITE / EVFILT_USER round-trip" {
    if (!builtin.os.tag.isDarwin()) return;

    const gpa = testing.allocator;
    var fds: [2]std.posix.fd_t = undefined;
    try testing.expectEqual(@as(c_int, 0), std.c.pipe(&fds));
    defer {
        _ = std.c.close(fds[0]);
        _ = std.c.close(fds[1]);
    }

    var reactor = try Kqueue.init(gpa, .{ .max_ops = 8 });
    defer reactor.deinit();

    const write_key: kqueue_mod.CompletionKey = 0x5151;
    const read_key: kqueue_mod.CompletionKey = 0x5252;

    // 1. Register EVFILT_WRITE readiness on the write end of the pipe.
    _ = try reactor.submitWrite(fds[1], write_key, 777);

    var events: [4]Completion = undefined;
    const nw = try reactor.poll(&events, 5000);
    try testing.expectEqual(@as(usize, 1), nw);
    try testing.expectEqual(Completion.Kind.io, events[0].kind);
    try testing.expectEqual(write_key, events[0].key);
    try testing.expectEqual(@as(u64, 777), events[0].user_data);
    try testing.expectEqual(@as(u32, 0), events[0].status);

    // 2. Write payload into the pipe and register EVFILT_READ on the read end.
    const payload = "Zest Darwin kqueue EVFILT_READ works!";
    const written = std.c.write(fds[1], payload.ptr, payload.len);
    try testing.expectEqual(@as(isize, @intCast(payload.len)), written);

    _ = try reactor.submitRead(fds[0], read_key, 888);

    const nr = try reactor.poll(&events, 5000);
    try testing.expectEqual(@as(usize, 1), nr);
    try testing.expectEqual(Completion.Kind.io, events[0].kind);
    try testing.expectEqual(read_key, events[0].key);
    try testing.expectEqual(@as(u64, 888), events[0].user_data);
    try testing.expectEqual(@as(u32, 0), events[0].status);
    try testing.expect(events[0].bytes_transferred >= payload.len);

    var read_buf: [64]u8 = @splat(0);
    const nread = std.c.read(fds[0], &read_buf, payload.len);
    try testing.expectEqual(@as(isize, @intCast(payload.len)), nread);
    try testing.expectEqualStrings(payload, read_buf[0..payload.len]);

    // 3. Register an EVFILT_READ on an empty pipe, verify duplicate (fd, filter)
    //    is rejected with `error.AlreadyRegistered` without leaking a slot, then cancel cleanly.
    const cancel_id = try reactor.submitRead(fds[0], read_key, 999);
    try testing.expectEqual(@as(u32, 1), reactor.stats().in_flight_ops);
    try testing.expectError(error.AlreadyRegistered, reactor.submitRead(fds[0], read_key, 1000));
    try testing.expectEqual(@as(u32, 1), reactor.stats().in_flight_ops);
    try testing.expect(reactor.cancelOp(cancel_id));
    try testing.expect(!reactor.cancelOp(cancel_id)); // idempotent
    try testing.expectEqual(@as(u32, 0), reactor.stats().in_flight_ops);

    // 4. Verify EVFILT_USER wakeups still deliver cleanly after I/O ops.
    try reactor.post(0x6001, 0xBEEF, 42);
    const np = try reactor.poll(&events, 5000);
    try testing.expectEqual(@as(usize, 1), np);
    try testing.expectEqual(Completion.Kind.posted, events[0].kind);
    try testing.expectEqual(@as(usize, 0x6001), events[0].key);
    try testing.expectEqual(@as(u64, 0xBEEF), events[0].user_data);
    try testing.expectEqual(@as(u32, 42), events[0].bytes_transferred);

    const st = reactor.stats();
    try testing.expectEqual(@as(u64, 3), st.submitted_ops);
    try testing.expectEqual(@as(u64, 2), st.completed_ops);
    try testing.expectEqual(@as(u32, 0), st.in_flight_ops);
}
