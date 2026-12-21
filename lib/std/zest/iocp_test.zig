//! Unit & live Windows IOCP integration tests for `std.zest.Iocp`.
//!
//! Runs both natively on Linux/macOS (testing the portable reactor, timer wheel,
//! cancellation, and Core `.zest` `StackClass`/`FiberId` integration) AND live on
//! Windows / Wine (exercising real `CreateIoCompletionPort`, `PostQueuedCompletionStatus`,
//! `GetQueuedCompletionStatusEx`, overlapped `CreateFileW`/`WriteFile`/`ReadFile`,
//! and timer expiration with zero leaks under `std.testing.allocator`).

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const iocp_mod = std.zest.iocp;
const Iocp = std.zest.Iocp;
const Completion = iocp_mod.Completion;

test "Iocp: init/deinit, invalid options, and Core .zest StackClass integration" {
    const gpa = testing.allocator;

    try testing.expectError(error.InvalidOptions, Iocp.init(gpa, .{ .max_ops = 0 }));

    var reactor = try Iocp.init(gpa, .{ .max_ops = 16 });
    defer reactor.deinit();

    try testing.expectEqual(Iocp.StackClass.small_4k, Iocp.stackClassForBudget(2048));
    try testing.expectEqual(Iocp.StackClass.medium_8k, Iocp.stackClassForBudget(8192));
    try testing.expectEqual(Iocp.StackClass.large_16k, Iocp.stackClassForBudget(20000));
    try testing.expectEqual(Iocp.StackClass.xl_64k, Iocp.stackClassForBudget(40000));
    try testing.expect(!Iocp.FiberId.invalid.isValid());
}

test "Iocp: post and batched poll preserve key, user_data, and bytes_transferred" {
    const gpa = testing.allocator;
    var reactor = try Iocp.init(gpa, .{ .max_ops = 32 });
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

test "Iocp: unaligned odd user_data and concurrent atomic post telemetry" {
    const gpa = testing.allocator;
    var reactor = try Iocp.init(gpa, .{ .max_ops = 16 });
    defer reactor.deinit();

    // Explicitly exercise non-8-byte-aligned `user_data` tags (1, 3, 5, 7) so
    // Debug/ReleaseSafe pointer-alignment checks never trip on `OVERLAPPED_ENTRY`.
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

    // On Windows, verify `post()` is safe to call concurrently from another OS thread
    // and satisfies the happens-before telemetry invariant before `t.join()`.
    if (builtin.os.tag == .windows) {
        const Worker = struct {
            fn run(r: *Iocp) void {
                for (0..8) |idx| {
                    r.post(0x3000 + idx, 0xCAFE_0001 + idx * 2, 1) catch unreachable;
                }
            }
        };
        const t = try std.Thread.spawn(.{}, Worker.run, .{&reactor});
        var joined = false;
        defer if (!joined) t.join();

        var thread_got: usize = 0;
        while (thread_got < 8) {
            const n = try reactor.poll(&events, 5000);
            try testing.expect(n > 0);
            thread_got += n;
        }
        try testing.expectEqual(@as(usize, 8), thread_got);
        // Pre-join happens-before invariant: every drained completion must already
        // be reflected in `posted_events` even before `t.join()` returns.
        try testing.expect(reactor.stats().posted_events >= odd_tags.len + 8);

        t.join();
        joined = true;
        try testing.expectEqual(@as(u64, odd_tags.len + 8), reactor.stats().posted_events);
    }
}

test "Iocp: Windows concurrent post telemetry happens-before stress" {
    if (builtin.os.tag != .windows) return;

    const gpa = testing.allocator;
    var reactor = try Iocp.init(gpa, .{ .max_ops = 16 });
    defer reactor.deinit();

    const num_workers = 4;
    const rounds = 64;
    const posts_per_round = 4;
    const round_events = num_workers * posts_per_round;

    const Shared = struct {
        reactor: *Iocp,
        round: std.atomic.Value(usize) = .init(0),
        stop: std.atomic.Value(bool) = .init(false),
        failed: std.atomic.Value(bool) = .init(false),
    };
    var shared: Shared = .{ .reactor = &reactor };

    const Worker = struct {
        fn run(ctx: *Shared, worker_id: usize) void {
            var next_round: usize = 1;
            while (true) {
                while (ctx.round.load(.acquire) < next_round) {
                    if (ctx.stop.load(.acquire)) return;
                    std.atomic.spinLoopHint();
                }
                for (0..posts_per_round) |p| {
                    const key: iocp_mod.CompletionKey = 0x4000 + worker_id * 0x100 + p;
                    const tag: iocp_mod.UserData = ((next_round << 16) | (worker_id << 8) | p) * 2 + 1;
                    ctx.reactor.post(key, tag, 1) catch {
                        ctx.failed.store(true, .release);
                        return;
                    };
                }
                next_round += 1;
            }
        }
    };

    var threads: [num_workers]?std.Thread = @splat(null);
    defer {
        shared.stop.store(true, .release);
        for (&threads) |*maybe_t| {
            if (maybe_t.*) |t| {
                t.join();
                maybe_t.* = null;
            }
        }
    }
    for (&threads, 0..) |*slot, wid| {
        slot.* = try std.Thread.spawn(.{}, Worker.run, .{ &shared, wid });
    }

    var events: [round_events]Completion = undefined;
    var total_drained: u64 = 0;

    for (1..rounds + 1) |r| {
        shared.round.store(r, .release);

        var drained: usize = 0;
        while (drained < round_events) {
            const n = try reactor.poll(events[drained..], 5000);
            try testing.expect(n > 0);
            drained += n;
            total_drained += n;
            // Happens-before invariant: any completion drained from the IOCP
            // must already be counted in `posted_events` (even pre-join).
            try testing.expect(reactor.stats().posted_events >= total_drained);
        }
    }

    shared.stop.store(true, .release);
    for (&threads) |*maybe_t| {
        if (maybe_t.*) |t| {
            t.join();
            maybe_t.* = null;
        }
    }
    try testing.expect(!shared.failed.load(.acquire));
    try testing.expectEqual(@as(u64, rounds * round_events), total_drained);
    try testing.expectEqual(total_drained, reactor.stats().posted_events);
}

test "Iocp: timer wheel ordering and cancellation" {
    const gpa = testing.allocator;
    var reactor = try Iocp.init(gpa, .{ .max_ops = 16 });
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
            try testing.expectEqual(iocp_mod.timer_completion_key, ev.key);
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

test "Iocp: Windows live overlapped file write + read round-trip" {
    if (builtin.os.tag != .windows) return;

    const gpa = testing.allocator;
    const w32 = iocp_mod.win32;

    const WinFileApi = struct {
        const GENERIC_READ: w32.DWORD = 0x8000_0000;
        const GENERIC_WRITE: w32.DWORD = 0x4000_0000;
        const FILE_SHARE_READ: w32.DWORD = 0x0000_0001;
        const FILE_SHARE_WRITE: w32.DWORD = 0x0000_0002;
        const CREATE_ALWAYS: w32.DWORD = 2;
        const FILE_FLAG_OVERLAPPED: w32.DWORD = 0x4000_0000;
        const FILE_FLAG_DELETE_ON_CLOSE: w32.DWORD = 0x0400_0000;

        extern "kernel32" fn CreateFileW(
            lpFileName: [*:0]const u16,
            dwDesiredAccess: w32.DWORD,
            dwShareMode: w32.DWORD,
            lpSecurityAttributes: ?*anyopaque,
            dwCreationDisposition: w32.DWORD,
            dwFlagsAndAttributes: w32.DWORD,
            hTemplateFile: ?w32.HANDLE,
        ) callconv(.winapi) w32.HANDLE;

        extern "kernel32" fn GetTempPathW(
            nBufferLength: w32.DWORD,
            lpBuffer: [*]u16,
        ) callconv(.winapi) w32.DWORD;
    };

    var temp_dir_w: [260]u16 = @splat(0);
    const dir_len = WinFileApi.GetTempPathW(240, &temp_dir_w);
    try testing.expect(dir_len > 0 and dir_len < 240);

    const suffix = std.unicode.utf8ToUtf16LeStringLiteral("zest_iocp_test.tmp");
    var path_w: [300]u16 = @splat(0);
    @memcpy(path_w[0..dir_len], temp_dir_w[0..dir_len]);
    @memcpy(path_w[dir_len..][0..suffix.len], suffix);
    path_w[dir_len + suffix.len] = 0;

    const handle = WinFileApi.CreateFileW(
        @ptrCast(&path_w),
        WinFileApi.GENERIC_READ | WinFileApi.GENERIC_WRITE,
        WinFileApi.FILE_SHARE_READ | WinFileApi.FILE_SHARE_WRITE,
        null,
        WinFileApi.CREATE_ALWAYS,
        WinFileApi.FILE_FLAG_OVERLAPPED | WinFileApi.FILE_FLAG_DELETE_ON_CLOSE,
        null,
    );
    try testing.expect(handle != w32.INVALID_HANDLE_VALUE);
    defer _ = w32.CloseHandle(handle);

    var reactor = try Iocp.init(gpa, .{ .max_ops = 8 });
    defer reactor.deinit();

    const file_key: iocp_mod.CompletionKey = 0x4242;
    try reactor.associateHandle(handle, file_key);

    const payload = "Zest IOCP overlapped file I/O works!";
    _ = try reactor.submitWriteFile(handle, payload, 0, 777);

    var events: [4]Completion = undefined;
    const nw = try reactor.poll(&events, 5000);
    try testing.expectEqual(@as(usize, 1), nw);
    try testing.expectEqual(Completion.Kind.io, events[0].kind);
    try testing.expectEqual(file_key, events[0].key);
    try testing.expectEqual(@as(u64, 777), events[0].user_data);
    try testing.expectEqual(@as(u32, payload.len), events[0].bytes_transferred);

    var read_buf: [64]u8 = @splat(0);
    _ = try reactor.submitReadFile(handle, read_buf[0..payload.len], 0, 888);

    const nr = try reactor.poll(&events, 5000);
    try testing.expectEqual(@as(usize, 1), nr);
    try testing.expectEqual(Completion.Kind.io, events[0].kind);
    try testing.expectEqual(file_key, events[0].key);
    try testing.expectEqual(@as(u64, 888), events[0].user_data);
    try testing.expectEqual(@as(u32, payload.len), events[0].bytes_transferred);
    try testing.expectEqualStrings(payload, read_buf[0..payload.len]);

    const st = reactor.stats();
    try testing.expectEqual(@as(u64, 2), st.submitted_ops);
    try testing.expectEqual(@as(u64, 2), st.completed_ops);
    try testing.expectEqual(@as(u32, 0), st.in_flight_ops);
}
