const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const testing = std.testing;

fn initUring(uring: *Io.Uring, alloc: std.mem.Allocator, thread_limit: usize, log2_ring_entries: u4) !void {
    try uring.init(alloc, .{
        .thread_limit = thread_limit,
        .log2_ring_entries = log2_ring_entries,
        .stack_size = 64 * 1024,
    });
}

test "Uring: init, deinit, and basic async/concurrent/await" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const Worker = struct {
        fn add(a: u64, b: u64) u64 {
            return a + b;
        }
    };

    var f1 = io.async(Worker.add, .{ 17, 25 });
    var f2 = try io.concurrent(Worker.add, .{ 100, 234 });
    try testing.expectEqual(@as(u64, 42), f1.await(io));
    try testing.expectEqual(@as(u64, 334), f2.await(io));
}

test "Uring: Group fanout-fanin across multiple worker threads" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const Worker = struct {
        fn run(i: u64, acc: *std.atomic.Value(u64)) void {
            _ = acc.fetchAdd(i *% 0x9e3779b97f4a7c15, .monotonic);
        }
    };

    var expected: u64 = 0;
    var acc: std.atomic.Value(u64) = .init(0);
    {
        var group: Io.Group = .init;
        defer group.cancel(io);
        for (0..256) |i| {
            expected +%= @as(u64, i) *% 0x9e3779b97f4a7c15;
            group.async(io, Worker.run, .{ @as(u64, i), &acc });
        }
        try group.await(io);
    }
    try testing.expectEqual(expected, acc.load(.acquire));
}

test "Uring: Queue producer-consumer and channel ring" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const ring_n = 16;
    const cap = 4;
    const hops: u64 = 512;

    var backings: [ring_n][cap]u64 = undefined;
    var chans: [ring_n]Io.Queue(u64) = undefined;
    for (0..ring_n) |i| {
        chans[i] = .init(&backings[i]);
    }

    const Node = struct {
        fn run(
            run_io: Io,
            rx: *Io.Queue(u64),
            tx: *Io.Queue(u64),
            iters: usize,
            done: *std.atomic.Value(u64),
        ) Io.Cancelable!void {
            for (0..iters) |_| {
                const v = rx.getOne(run_io) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
                if (v == 0) {
                    _ = done.fetchAdd(1, .monotonic);
                } else {
                    tx.putOne(run_io, v - 1) catch |err| switch (err) {
                        error.Closed => return,
                        error.Canceled => return error.Canceled,
                    };
                }
            }
        }
    };

    const tokens = 4;
    for (0..tokens) |_| {
        try chans[0].putOne(io, hops);
    }

    var done: std.atomic.Value(u64) = .init(0);
    {
        var group: Io.Group = .init;
        defer group.cancel(io);
        const full_laps = hops / ring_n;
        const final_node = hops % ring_n;
        for (0..ring_n) |i| {
            const extra: usize = if (i <= final_node) 1 else 0;
            try group.concurrent(io, Node.run, .{
                io,
                &chans[i],
                &chans[(i + 1) % ring_n],
                tokens * (full_laps + extra),
                &done,
            });
        }
        try group.await(io);
    }
    try testing.expectEqual(@as(u64, tokens), done.load(.acquire));
}

test "Uring: Mutex and std.zest.AsyncMutex contention" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    var mu = std.zest.AsyncMutex(u64).init(0);
    const Worker = struct {
        fn addOne(val: *u64, delta: u64) void {
            val.* += delta;
        }
        fn readVal(val: *u64) u64 {
            return val.*;
        }
        fn run(run_io: Io, m: *std.zest.AsyncMutex(u64)) Io.Cancelable!void {
            for (0..64) |_| {
                try m.withLock(run_io, addOne, @as(u64, 1));
            }
        }
    };

    {
        var group = std.zest.TaskGroup.init();
        defer group.cancel(io);
        for (0..16) |_| {
            try group.concurrent(io, Worker.run, .{ io, &mu });
        }
        try group.await(io);
    }
    const final_val = try mu.withLock(io, Worker.readVal, {});
    try testing.expectEqual(@as(u64, 16 * 64), final_val);
}

test "Uring: sleep completes and sleep cancellation returns error.Canceled promptly" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    // Short sleep succeeds.
    try io.sleep(.fromMilliseconds(5), .awake);

    // Long sleep canceled immediately must return error.Canceled (and not hang 10s).
    const Sleeper = struct {
        fn waitLong(run_io: Io) Io.Cancelable!u64 {
            try run_io.sleep(.fromSeconds(10), .awake);
            return 999;
        }
    };

    const t0 = Io.Clock.awake.now(io);
    var fut = try io.concurrent(Sleeper.waitLong, .{io});
    try io.sleep(.fromMilliseconds(2), .awake);
    const res = fut.cancel(io);
    const elapsed_ms = @divTrunc(t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds(), std.time.ns_per_ms);
    try testing.expectError(error.Canceled, res);
    try testing.expect(elapsed_ms < 2000);
}

test "Uring: selectFirst cancellation races with AsyncMutex" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const Race = struct {
        fn fast(x: u64) u64 {
            return x *% 3 +% 1;
        }
        fn slow(run_io: Io) Io.Cancelable!u64 {
            try run_io.sleep(.fromSeconds(10), .awake);
            return 0;
        }
        fn add(acc: *u64, v: u64) void {
            acc.* +%= v;
        }
        fn read(acc: *u64) u64 {
            return acc.*;
        }
        fn worker(run_io: Io, m: *std.zest.AsyncMutex(u64), tid: u64) Io.Cancelable!void {
            for (0..32) |r| {
                const w = std.zest.selectFirst(run_io, .{
                    .fast = .{ fast, .{tid * 100 + r} },
                    .slow = .{ slow, .{run_io} },
                }) catch |err| switch (err) {
                    error.Canceled => return error.Canceled,
                    error.ConcurrencyUnavailable => return error.Canceled,
                };
                const v: u64 = switch (w) {
                    .fast => |val| val,
                    .slow => 0,
                };
                try m.withLock(run_io, add, v);
            }
        }
    };

    var mu = std.zest.AsyncMutex(u64).init(0);
    {
        var group = std.zest.TaskGroup.init();
        defer group.cancel(io);
        for (0..16) |tid| {
            try group.concurrent(io, Race.worker, .{ io, &mu, @as(u64, tid) });
        }
        try group.await(io);
    }

    var expected: u64 = 0;
    for (0..16) |tid| {
        for (0..32) |r| {
            expected +%= (@as(u64, tid) * 100 + @as(u64, r)) *% 3 +% 1;
        }
    }
    try testing.expectEqual(expected, try mu.withLock(io, Race.read, {}));
}

test "Uring: futexWait cancellation returns error.Canceled cleanly and fiber remains reusable" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    var mu: Io.Mutex = .init;
    try mu.lock(io);
    defer mu.unlock(io);

    const Waiter = struct {
        fn lockAndCheck(run_io: Io, m: *Io.Mutex) Io.Cancelable!void {
            // Should return error.Canceled when canceled while blocked on mutex futex.
            if (m.lock(run_io)) |_| {
                m.unlock(run_io);
                return;
            } else |err| {
                // Verify fiber cancel_status is clean after error.Canceled by entering a
                // blocked cancel-protection region / short sleep.
                const prev = run_io.swapCancelProtection(.blocked);
                defer _ = run_io.swapCancelProtection(prev);
                run_io.sleep(.fromMilliseconds(1), .awake) catch {};
                return err;
            }
        }
    };

    var fut = try io.concurrent(Waiter.lockAndCheck, .{ io, &mu });
    try io.sleep(.fromMilliseconds(2), .awake);
    try testing.expectError(error.Canceled, fut.cancel(io));
}

test "Uring: TCP listen, accept, connect, read, write under concurrency" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 10);
    defer uring.deinit();
    const io = uring.io();

    const listen_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try listen_addr.listen(io, .{
        .reuse_address = true,
        .kernel_backlog = 256,
    });
    defer server.deinit(io);

    const port = server.socket.address.getPort();
    try testing.expect(port != 0);

    const num_clients: usize = 32;
    const reqs_per_client: usize = 8;

    const Net = struct {
        fn handleClient(run_io: Io, stream: Io.net.Stream) void {
            defer stream.close(run_io);
            var buf: [64]u8 = undefined;
            while (true) {
                var iov: [1][]u8 = .{&buf};
                const n = stream.read(run_io, &iov) catch return;
                if (n == 0) return;
                var off: usize = 0;
                while (off < n) {
                    const out_data: [1][]const u8 = .{buf[off..n]};
                    const res = run_io.operate(.{ .net_write = .{
                        .socket_handle = stream.socket.handle,
                        .header = &.{},
                        .data = &out_data,
                        .splat = 1,
                        .control = &.{},
                    } }) catch return;
                    const w = res.net_write catch return;
                    if (w == 0) return;
                    off += w;
                }
            }
        }

        fn acceptLoop(run_io: Io, srv: *Io.net.Server, count: usize) !void {
            var group: Io.Group = .init;
            defer group.cancel(run_io);
            for (0..count) |_| {
                const stream = try srv.accept(run_io);
                try group.concurrent(run_io, handleClient, .{ run_io, stream });
            }
            try group.await(run_io);
        }

        fn clientWorker(run_io: Io, target_port: u16, cid: usize, ok_count: *std.atomic.Value(usize)) void {
            const addr = Io.net.IpAddress.parseIp4("127.0.0.1", target_port) catch return;
            const stream = addr.connect(run_io, .{ .mode = .stream }) catch return;
            defer stream.close(run_io);

            var msg_buf: [32]u8 = undefined;
            var reply_buf: [32]u8 = undefined;
            for (0..reqs_per_client) |r| {
                const msg = std.fmt.bufPrint(&msg_buf, "hello-{d}-{d}\n", .{ cid, r }) catch unreachable;
                // Exercise header + scatter data on net_write too.
                const half = msg.len / 2;
                const rest: [1][]const u8 = .{msg[half..]};
                var written: usize = 0;
                while (written < msg.len) {
                    const res = if (written == 0)
                        run_io.operate(.{ .net_write = .{
                            .socket_handle = stream.socket.handle,
                            .header = msg[0..half],
                            .data = &rest,
                            .splat = 1,
                            .control = &.{},
                        } }) catch return
                    else blk: {
                        const rem: [1][]const u8 = .{msg[written..]};
                        break :blk run_io.operate(.{ .net_write = .{
                            .socket_handle = stream.socket.handle,
                            .header = &.{},
                            .data = &rem,
                            .splat = 1,
                            .control = &.{},
                        } }) catch return;
                    };
                    const w = res.net_write catch return;
                    if (w == 0) return;
                    written += w;
                }

                var got: usize = 0;
                while (got < msg.len) {
                    var iov: [1][]u8 = .{reply_buf[got..msg.len]};
                    const n = stream.read(run_io, &iov) catch return;
                    if (n == 0) return;
                    got += n;
                }
                if (!std.mem.eql(u8, msg, reply_buf[0..msg.len])) return;
                _ = ok_count.fetchAdd(1, .monotonic);
            }
        }
    };

    var srv_fut = try io.concurrent(Net.acceptLoop, .{ io, &server, num_clients });
    var ok_count: std.atomic.Value(usize) = .init(0);
    {
        var group: Io.Group = .init;
        defer group.cancel(io);
        for (0..num_clients) |cid| {
            try group.concurrent(io, Net.clientWorker, .{ io, port, cid, &ok_count });
        }
        try group.await(io);
    }
    try srv_fut.await(io);
    try testing.expectEqual(num_clients * reqs_per_client, ok_count.load(.acquire));
}

test "Uring: accept cancellation returns error.Canceled promptly" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const listen_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try listen_addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);

    const Acceptor = struct {
        fn waitAccept(run_io: Io, srv: *Io.net.Server) Io.net.Server.AcceptError!void {
            const s = try srv.accept(run_io);
            s.close(run_io);
        }
    };

    var fut = try io.concurrent(Acceptor.waitAccept, .{ io, &server });
    try io.sleep(.fromMilliseconds(2), .awake);
    try testing.expectError(error.Canceled, fut.cancel(io));
}

test "Uring: Group reuse across multiple await and cancel cycles" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const Worker = struct {
        fn bump(acc: *std.atomic.Value(u64)) void {
            _ = acc.fetchAdd(1, .monotonic);
        }
        fn sleepForever(run_io: Io) Io.Cancelable!void {
            try run_io.sleep(.fromSeconds(10), .awake);
        }
    };

    var acc: std.atomic.Value(u64) = .init(0);
    var group: Io.Group = .init;
    defer group.cancel(io);

    // Cycle 1: normal await.
    for (0..32) |_| {
        try group.concurrent(io, Worker.bump, .{&acc});
    }
    try group.await(io);
    try testing.expectEqual(@as(u64, 32), acc.load(.acquire));

    // Cycle 2: reuse the same group with cancel.
    for (0..8) |_| {
        try group.concurrent(io, Worker.sleepForever, .{io});
    }
    try io.sleep(.fromMilliseconds(2), .awake);
    group.cancel(io);

    // Cycle 3: reuse again with normal await.
    for (0..32) |_| {
        try group.concurrent(io, Worker.bump, .{&acc});
    }
    try group.await(io);
    try testing.expectEqual(@as(u64, 64), acc.load(.acquire));
}

test "Uring: Group.await propagates cancellation and returns error.Canceled" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const Nested = struct {
        fn child(run_io: Io, canceled_count: *std.atomic.Value(u32)) Io.Cancelable!void {
            run_io.sleep(.fromSeconds(10), .awake) catch |err| {
                _ = canceled_count.fetchAdd(1, .monotonic);
                return err;
            };
        }
        fn parent(run_io: Io, canceled_count: *std.atomic.Value(u32)) Io.Cancelable!void {
            var g: Io.Group = .init;
            defer g.cancel(run_io);
            for (0..4) |_| {
                g.concurrent(run_io, child, .{ run_io, canceled_count }) catch return error.Canceled;
            }
            return g.await(run_io);
        }
    };

    var canceled_count: std.atomic.Value(u32) = .init(0);
    var fut = try io.concurrent(Nested.parent, .{ io, &canceled_count });
    try io.sleep(.fromMilliseconds(5), .awake);
    try testing.expectError(error.Canceled, fut.cancel(io));
    try testing.expectEqual(@as(u32, 4), canceled_count.load(.acquire));
}

test "Uring: pre-canceled fiber cleanly resets cancel_status and supports recancel" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    var ready: std.atomic.Value(u32) = .init(0);
    var proceed: std.atomic.Value(u32) = .init(0);

    const PreCanceled = struct {
        fn run(
            run_io: Io,
            ready_flag: *std.atomic.Value(u32),
            proceed_flag: *std.atomic.Value(u32),
        ) Io.Cancelable!void {
            // Wait uncancelably until main has called requestCancel on us.
            const prev = run_io.swapCancelProtection(.blocked);
            ready_flag.store(1, .release);
            run_io.futexWake(u32, &ready_flag.raw, 1);
            while (proceed_flag.load(.acquire) == 0) {
                run_io.futexWaitUncancelable(u32, &proceed_flag.raw, 0);
            }
            _ = run_io.swapCancelProtection(prev);

            // Cancel was already requested before entering sleep; must fail immediately
            // AND leave fiber.cancel_status.awaiting == .nothing.
            if (run_io.sleep(.fromSeconds(10), .awake)) |_| {
                unreachable;
            } else |err| {
                if (err != error.Canceled) unreachable;
            }

            // Subsequent sleep while cancel is acknowledged (blocked) must succeed.
            try run_io.sleep(.fromMilliseconds(1), .awake);

            // Re-arm cancelation and verify checkCancel observes it cleanly.
            run_io.recancel();
            return run_io.checkCancel();
        }
    };

    var fut = try io.concurrent(PreCanceled.run, .{ io, &ready, &proceed });
    while (ready.load(.acquire) == 0) {
        try io.futexWait(u32, &ready.raw, 0);
    }
    // Kick off cancel while the fiber is uncancelably blocked on `proceed`, then release it.
    var canceler = try io.concurrent(struct {
        fn doCancel(run_io: Io, f: *Io.Future(Io.Cancelable!void)) Io.Cancelable!void {
            return f.cancel(run_io);
        }
    }.doCancel, .{ io, &fut });
    try io.sleep(.fromMilliseconds(2), .awake);
    proceed.store(1, .release);
    io.futexWake(u32, &proceed.raw, 1);
    try testing.expectError(error.Canceled, canceler.await(io));
}

test "Uring: UDP bind, net_send, and net_receive" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const bind_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const recv_sock = try bind_addr.bind(io, .{ .mode = .dgram });
    defer recv_sock.close(io);
    const send_sock = try bind_addr.bind(io, .{ .mode = .dgram });
    defer send_sock.close(io);

    const payload = "zest-uring-udp-payload";
    var out_msgs: [1]Io.net.OutgoingMessage = .{.{
        .address = &recv_sock.address,
        .data_ptr = payload.ptr,
        .data_len = payload.len,
    }};
    const send_res = (try io.operate(.{ .net_send = .{
        .socket_handle = send_sock.handle,
        .messages = &out_msgs,
        .flags = .{},
    } })).net_send;
    try testing.expectEqual(@as(?Io.net.Socket.SendError, null), send_res[0]);
    try testing.expectEqual(@as(usize, 1), send_res[1]);
    try testing.expectEqual(payload.len, out_msgs[0].data_len);

    var in_msgs: [1]Io.net.IncomingMessage = .{.init};
    var data_buf: [128]u8 = undefined;
    const recv_res = (try io.operate(.{ .net_receive = .{
        .socket_handle = recv_sock.handle,
        .message_buffer = &in_msgs,
        .data_buffer = &data_buf,
        .flags = .{},
    } })).net_receive;
    try testing.expectEqual(@as(?Io.net.Socket.ReceiveError, null), recv_res[0]);
    try testing.expectEqual(@as(usize, 1), recv_res[1]);
    try testing.expectEqualStrings(payload, in_msgs[0].data);
}

test "Uring: high concurrency TCP stress with small SQ ring (SQE wrap-around)" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    // Deliberately tiny ring (2^5 = 32 SQEs) with 128 concurrent connections to exercise
    // SQE backpressure/submit flushing and cross-thread fiber stealing under heavy load.
    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 5);
    defer uring.deinit();
    const io = uring.io();

    const listen_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try listen_addr.listen(io, .{
        .reuse_address = true,
        .kernel_backlog = 512,
    });
    defer server.deinit(io);
    const port = server.socket.address.getPort();

    const num_clients: usize = 128;
    const Stress = struct {
        fn handle(run_io: Io, stream: Io.net.Stream) void {
            defer stream.close(run_io);
            var buf: [16]u8 = undefined;
            var iov: [1][]u8 = .{&buf};
            const n = stream.read(run_io, &iov) catch return;
            if (n == 0) return;
            const out: [1][]const u8 = .{buf[0..n]};
            const res = run_io.operate(.{ .net_write = .{
                .socket_handle = stream.socket.handle,
                .header = &.{},
                .data = &out,
                .splat = 1,
                .control = &.{},
            } }) catch return;
            _ = res.net_write catch return;
        }
        fn acceptAll(run_io: Io, srv: *Io.net.Server) !void {
            var g: Io.Group = .init;
            defer g.cancel(run_io);
            for (0..num_clients) |_| {
                const s = try srv.accept(run_io);
                try g.concurrent(run_io, handle, .{ run_io, s });
            }
            try g.await(run_io);
        }
        fn client(run_io: Io, target_port: u16, ok: *std.atomic.Value(usize)) void {
            const addr = Io.net.IpAddress.parseIp4("127.0.0.1", target_port) catch return;
            const stream = addr.connect(run_io, .{ .mode = .stream }) catch return;
            defer stream.close(run_io);
            const ping = "ping";
            const out: [1][]const u8 = .{ping};
            const res = run_io.operate(.{ .net_write = .{
                .socket_handle = stream.socket.handle,
                .header = &.{},
                .data = &out,
                .splat = 1,
                .control = &.{},
            } }) catch return;
            const w = res.net_write catch return;
            if (w != ping.len) return;
            var reply: [16]u8 = undefined;
            var iov: [1][]u8 = .{&reply};
            const n = stream.read(run_io, &iov) catch return;
            if (n == ping.len and std.mem.eql(u8, reply[0..n], ping)) {
                _ = ok.fetchAdd(1, .monotonic);
            }
        }
    };

    var srv_fut = try io.concurrent(Stress.acceptAll, .{ io, &server });
    var ok: std.atomic.Value(usize) = .init(0);
    {
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..num_clients) |_| {
            try g.concurrent(io, Stress.client, .{ io, port, &ok });
        }
        try g.await(io);
    }
    try srv_fut.await(io);
    try testing.expectEqual(num_clients, ok.load(.acquire));
}

test "Uring: netConnectIp returns ConnectionRefused cleanly" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    // Bind and close an ephemeral port so connecting to it yields ConnectionRefused.
    const bind_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var srv = try bind_addr.listen(io, .{ .reuse_address = true });
    const unused_port = srv.socket.address.getPort();
    srv.deinit(io);

    const target = try Io.net.IpAddress.parseIp4("127.0.0.1", unused_port);
    try testing.expectError(error.ConnectionRefused, target.connect(io, .{ .mode = .stream }));
}

test "Uring: futexWaitTimeout expires cleanly without false error.Canceled even on minimal ring" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 1, 1);
    defer uring.deinit();
    const io = uring.io();

    var state: u32 = 0;
    try io.futexWaitTimeout(u32, &state, 0, .{ .duration = .{
        .raw = .fromMilliseconds(5),
        .clock = .awake,
    } });
}

test "Uring: contended Group.await and backing allocator mutex from idle context" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    // Deliberately hammers `Group.addFiber` / `Group.removeFiber` / `Group.await`
    // concurrently across 4 threads with `backing_allocator_needs_mutex = true`
    // (`testing.allocator`) so `SwitchMessage.handle(.group_await)` contends on
    // `Group.lock` while running on `thread.idle_context`.
    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 10);
    defer uring.deinit();
    const io = uring.io();

    const Worker = struct {
        fn run(batch: u64, idx: u64, acc: *std.atomic.Value(u64)) void {
            const v = (batch *% 0x9e3779b97f4a7c15) ^ idx;
            _ = acc.fetchAdd(v, .monotonic);
        }
    };

    var total: u64 = 0;
    var expected: u64 = 0;
    for (0..2000) |batch| {
        var acc: std.atomic.Value(u64) = .init(0);
        var group: Io.Group = .init;
        defer group.cancel(io);
        for (0..3) |idx| {
            expected +%= (@as(u64, batch) *% 0x9e3779b97f4a7c15) ^ @as(u64, idx);
            group.async(io, Worker.run, .{ @as(u64, batch), @as(u64, idx), &acc });
        }
        try group.await(io);
        total +%= acc.load(.acquire);
    }
    try testing.expectEqual(expected, total);
}

test "Uring: outer cancel racing with inner Group.cancel" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 10);
    defer uring.deinit();
    const io = uring.io();

    const Race = struct {
        fn slowChild(run_io: Io) Io.Cancelable!void {
            // Brief cancel-protected cleanup window so parent's `g.cancel(run_io)` is
            // guaranteed to be in flight when the outer fiber cancels the parent.
            const prev = run_io.swapCancelProtection(.blocked);
            defer _ = run_io.swapCancelProtection(prev);
            run_io.sleep(.fromMilliseconds(2), .awake) catch {};
        }
        fn parent(run_io: Io, entered_cancel: *std.atomic.Value(u32)) Io.Cancelable!void {
            var g: Io.Group = .init;
            defer g.cancel(run_io);
            for (0..4) |_| {
                g.concurrent(run_io, slowChild, .{run_io}) catch return error.Canceled;
            }
            entered_cancel.store(1, .release);
            run_io.futexWake(u32, &entered_cancel.raw, 1);
            g.cancel(run_io);
            return run_io.checkCancel();
        }
    };

    for (0..40) |_| {
        var entered: std.atomic.Value(u32) = .init(0);
        var fut = try io.concurrent(Race.parent, .{ io, &entered });
        while (entered.load(.acquire) == 0) {
            try io.futexWait(u32, &entered.raw, 0);
        }
        // Cancel parent right as it is inside `g.cancel(io)`!
        const res = fut.cancel(io);
        try testing.expectError(error.Canceled, res);
    }
}

test "Uring: Group.await while cancel_protection is blocked or cancel acknowledged" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const Blocked = struct {
        fn child(run_io: Io, ran: *std.atomic.Value(u32)) Io.Cancelable!void {
            try run_io.sleep(.fromMilliseconds(2), .awake);
            _ = ran.fetchAdd(1, .monotonic);
        }
        fn afterAck(run_io: Io, ran: *std.atomic.Value(u32)) Io.Cancelable!void {
            // 1. Trigger and catch error.Canceled so `cancel_protection.acknowledged == true`
            //    while `cancel_status.requested == true`.
            if (run_io.sleep(.fromSeconds(10), .awake)) |_| {
                unreachable;
            } else |err| {
                if (err != error.Canceled) return err;
            }
            // 2. Spawn tasks in a Group and await them while cancel is acknowledged.
            var g: Io.Group = .init;
            defer g.cancel(run_io);
            for (0..4) |_| {
                g.concurrent(run_io, child, .{ run_io, ran }) catch return error.Canceled;
            }
            try g.await(run_io);

            // 3. Also verify explicit `swapCancelProtection(.blocked)` after `recancel()`.
            run_io.recancel();
            const prev = run_io.swapCancelProtection(.blocked);
            defer _ = run_io.swapCancelProtection(prev);
            for (0..4) |_| {
                g.concurrent(run_io, child, .{ run_io, ran }) catch return error.Canceled;
            }
            try g.await(run_io);
            return error.Canceled;
        }
    };

    var ran: std.atomic.Value(u32) = .init(0);
    var fut = try io.concurrent(Blocked.afterAck, .{ io, &ran });
    try io.sleep(.fromMilliseconds(2), .awake);
    try testing.expectError(error.Canceled, fut.cancel(io));
    try testing.expectEqual(@as(u32, 8), ran.load(.acquire));
}

test "Uring: heap-allocated Io.Group destroyed immediately after await under contention" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 10);
    defer uring.deinit();
    const io = uring.io();

    const Worker = struct {
        fn run(acc: *std.atomic.Value(u64), val: u64) void {
            _ = acc.fetchAdd(val, .monotonic);
        }
    };

    // Allocate each `Io.Group` on the heap (`testing.allocator` poisons freed memory with
    // `0xaa` in Debug) and destroy it immediately upon `group.await(io)` returning.
    var total: u64 = 0;
    var expected: u64 = 0;
    for (0..1000) |iter| {
        const group = try testing.allocator.create(Io.Group);
        group.* = .init;
        var acc: std.atomic.Value(u64) = .init(0);
        for (0..4) |k| {
            const v = @as(u64, iter) * 4 + @as(u64, k);
            expected +%= v;
            group.async(io, Worker.run, .{ &acc, v });
        }
        try group.await(io);
        testing.allocator.destroy(group);
        total +%= acc.load(.acquire);
    }
    try testing.expectEqual(expected, total);
}

test "Uring: enqueuePair on minimal ring with 1 pending SQE" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    // Minimal ring (2^1 = 2 SQEs). Enqueue 1 unsubmitted SQE (`closeAsync` / `futexWake`
    // or pending fiber wakeup), then issue a linked `futexWaitTimeout` pair requiring 2 SQEs.
    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 1, 1);
    defer uring.deinit();
    const io = uring.io();

    const Pair = struct {
        fn waitShort(run_io: Io) Io.Cancelable!void {
            var x: u32 = 0;
            try run_io.futexWaitTimeout(u32, &x, 0, .{ .duration = .{
                .raw = .fromMilliseconds(2),
                .clock = .awake,
            } });
        }
    };

    // Spawn a fiber (leaving 1 MSG_RING / wakeup SQE queued on the 2-entry ring) while
    // concurrently calling `futexWaitTimeout` (`enqueuePair`) on the minimal ring.
    for (0..16) |_| {
        var f = try io.concurrent(Pair.waitShort, .{io});
        var local: u32 = 0;
        try io.futexWaitTimeout(u32, &local, 0, .{ .duration = .{
            .raw = .fromMilliseconds(2),
            .clock = .awake,
        } });
        try f.await(io);
    }
}

test "Uring: stale cross-thread MSG_RING cancel does not truncate subsequent sleep" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const Stale = struct {
        fn raceThenProtectedSleep(run_io: Io, elapsed_ms_out: *i64) Io.Cancelable!void {
            // Short sleep raced against cross-thread cancel so the MSG_RING cancel may arrive
            // just after the first TIMEOUT already completed.
            run_io.sleep(.fromMilliseconds(1), .awake) catch {};

            // Now enter a cancel-protected 20 ms sleep. Even if a stale cross-thread
            // MSG_RING -> ASYNC_CANCEL lands on this fiber's address, the sleep MUST NOT
            // return prematurely in ~0 ms.
            const prev = run_io.swapCancelProtection(.blocked);
            defer _ = run_io.swapCancelProtection(prev);

            const t0 = Io.Clock.awake.now(run_io);
            run_io.sleep(.fromMilliseconds(20), .awake) catch unreachable;
            elapsed_ms_out.* = @intCast(@divTrunc(t0.durationTo(Io.Clock.awake.now(run_io)).toNanoseconds(), std.time.ns_per_ms));
        }

        fn freshSleep(run_io: Io) Io.Cancelable!i64 {
            const t0 = Io.Clock.awake.now(run_io);
            try run_io.sleep(.fromMilliseconds(20), .awake);
            return @intCast(@divTrunc(t0.durationTo(Io.Clock.awake.now(run_io)).toNanoseconds(), std.time.ns_per_ms));
        }
    };

    for (0..12) |_| {
        var protected_ms: i64 = 0;
        var fut = try io.concurrent(Stale.raceThenProtectedSleep, .{ io, &protected_ms });
        try io.sleep(.fromMilliseconds(1), .awake);
        _ = fut.cancel(io) catch {};
        try testing.expect(protected_ms >= 15);

        // Immediately spawn a fresh fiber (reusing the recycled fiber slot) and verify its
        // 20 ms sleep is also not truncated by any stale cross-thread cancel.
        var recycled = try io.concurrent(Stale.freshSleep, .{io});
        const recycled_ms = try recycled.await(io);
        try testing.expect(recycled_ms >= 15);
    }
}

test "Uring: bounded sync_limit with concurrent TCP listen and connect" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try uring.init(testing.allocator, .{
        .thread_limit = 3,
        .sync_limit = .limited(1),
        .log2_ring_entries = 10,
        .stack_size = 64 * 1024,
    });
    defer uring.deinit();
    const io = uring.io();

    const listen_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try listen_addr.listen(io, .{
        .reuse_address = true,
        .kernel_backlog = 256,
    });
    defer server.deinit(io);
    const port = server.socket.address.getPort();

    const num_clients: usize = 64;
    const SyncNet = struct {
        fn acceptAll(run_io: Io, srv: *Io.net.Server) !void {
            for (0..num_clients) |_| {
                const s = try srv.accept(run_io);
                s.close(run_io);
            }
        }
        fn connectOne(run_io: Io, target_port: u16, ok: *std.atomic.Value(usize)) void {
            const addr = Io.net.IpAddress.parseIp4("127.0.0.1", target_port) catch return;
            const s = addr.connect(run_io, .{ .mode = .stream }) catch return;
            s.close(run_io);
            _ = ok.fetchAdd(1, .monotonic);
        }
    };

    var srv_fut = try io.concurrent(SyncNet.acceptAll, .{ io, &server });
    var ok: std.atomic.Value(usize) = .init(0);
    {
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..num_clients) |_| {
            try g.concurrent(io, SyncNet.connectOne, .{ io, port, &ok });
        }
        try g.await(io);
    }
    try srv_fut.await(io);
    try testing.expectEqual(num_clients, ok.load(.acquire));
}
