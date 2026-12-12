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

test "Uring: multi-core parallelism barrier proves all 4 worker threads run concurrently" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    // 4 fibers each increment `arrived` and spin purely in userspace (no `io` yield!)
    // until all 4 are simultaneously executing on the 4 OS threads. If local `runnext`
    // or `schedule` ever strands parallel work without waking workers, this deadlocks.
    const Barrier = struct {
        fn run(arrived: *std.atomic.Value(u32), completed: *std.atomic.Value(u32)) void {
            _ = arrived.fetchAdd(1, .acq_rel);
            while (arrived.load(.acquire) < 4) {
                std.atomic.spinLoopHint();
            }
            _ = completed.fetchAdd(1, .monotonic);
        }
    };

    var arrived: std.atomic.Value(u32) = .init(0);
    var completed: std.atomic.Value(u32) = .init(0);
    {
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..4) |_| {
            try g.concurrent(io, Barrier.run, .{ &arrived, &completed });
        }
        try g.await(io);
    }
    try testing.expectEqual(@as(u32, 4), completed.load(.acquire));
}

test "Uring: fairness anti-starvation under tight channel ping-pong loop" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    // Deliberately use a SINGLE OS thread (`thread_limit = 0`) so the tight channel
    // ping-pong loop runs on the exact same thread and io_uring ring as the `sleep`
    // and TCP accept/read CQEs. Without periodic SQE flush + CQE polling cadence,
    // local `runnext` hops would starve the I/O fibers forever.
    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 0, 8);
    defer uring.deinit();
    const io = uring.io();

    var stop: std.atomic.Value(bool) = .init(false);
    var hops: std.atomic.Value(u64) = .init(0);

    var buf_a: [4]u64 = undefined;
    var buf_b: [4]u64 = undefined;
    var ch_a: Io.Queue(u64) = .init(&buf_a);
    var ch_b: Io.Queue(u64) = .init(&buf_b);
    try ch_a.putOne(io, 1);

    const PingPong = struct {
        fn node(
            run_io: Io,
            rx: *Io.Queue(u64),
            tx: *Io.Queue(u64),
            stop_flag: *std.atomic.Value(bool),
            hop_count: *std.atomic.Value(u64),
        ) void {
            while (!stop_flag.load(.acquire)) {
                const v = rx.getOne(run_io) catch return;
                _ = hop_count.fetchAdd(1, .monotonic);
                tx.putOne(run_io, v + 1) catch return;
            }
        }
    };

    const listen_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try listen_addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);
    const port = server.socket.address.getPort();

    const TcpEcho = struct {
        fn acceptOne(run_io: Io, srv: *Io.net.Server) !void {
            const s = try srv.accept(run_io);
            defer s.close(run_io);
            var b: [16]u8 = undefined;
            var iov: [1][]u8 = .{&b};
            const n = try s.read(run_io, &iov);
            const out: [1][]const u8 = .{b[0..n]};
            const res = try run_io.operate(.{ .net_write = .{
                .socket_handle = s.socket.handle,
                .header = &.{},
                .data = &out,
                .splat = 1,
                .control = &.{},
            } });
            _ = try res.net_write;
        }
    };

    var g: Io.Group = .init;
    defer {
        stop.store(true, .release);
        ch_a.close(io);
        ch_b.close(io);
        g.cancel(io);
    }

    try g.concurrent(io, PingPong.node, .{ io, &ch_a, &ch_b, &stop, &hops });
    try g.concurrent(io, PingPong.node, .{ io, &ch_b, &ch_a, &stop, &hops });

    // Both `sleep` and TCP `accept`/`connect`/`read`/`write` must complete promptly
    // while the ping-pong fibers are spinning continuously on the same single thread.
    const t0 = Io.Clock.awake.now(io);
    try io.sleep(.fromMilliseconds(10), .awake);
    const sleep_ms = @divTrunc(t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds(), std.time.ns_per_ms);
    try testing.expect(sleep_ms < 2000);

    var srv_fut = try io.concurrent(TcpEcho.acceptOne, .{ io, &server });
    const addr = try Io.net.IpAddress.parseIp4("127.0.0.1", port);
    const cli = try addr.connect(io, .{ .mode = .stream });
    defer cli.close(io);
    const payload = "fairness";
    const out: [1][]const u8 = .{payload};
    const wres = try io.operate(.{ .net_write = .{
        .socket_handle = cli.socket.handle,
        .header = &.{},
        .data = &out,
        .splat = 1,
        .control = &.{},
    } });
    try testing.expectEqual(payload.len, try wres.net_write);
    var reply: [16]u8 = undefined;
    var riov: [1][]u8 = .{&reply};
    const rn = try cli.read(io, &riov);
    try testing.expectEqualStrings(payload, reply[0..rn]);
    try srv_fut.await(io);

    try testing.expect(hops.load(.acquire) > 100);
    stop.store(true, .release);
    ch_a.close(io);
    ch_b.close(io);
    try g.await(io);
}

test "Uring: netRead and netWrite hot single-buffer and cold scatter-gather/splat/header paths" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 2, 8);
    defer uring.deinit();
    const io = uring.io();

    const listen_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try listen_addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);
    const port = server.socket.address.getPort();

    const expected = "HDR:AB:XXXXX:YZYZYZ:TAIL";

    const Server = struct {
        fn run(run_io: Io, srv: *Io.net.Server, out_buf: []u8) !usize {
            const s = try srv.accept(run_io);
            defer s.close(run_io);

            // Read using cold scatter-gather path: leading empty slice + 2 non-empty slices.
            var total: usize = 0;
            var empty: [0]u8 = .{};
            while (total < out_buf.len) {
                const rem = out_buf[total..];
                const split = @min(rem.len, 7);
                var iovs: [3][]u8 = .{ &empty, rem[0..split], rem[split..] };
                const res = try run_io.operate(.{ .net_read = .{
                    .socket_handle = s.socket.handle,
                    .data = &iovs,
                    .control = &.{},
                } });
                const r = try res.net_read;
                if (r.data_len == 0) break;
                total += r.data_len;
            }

            // Echo back via fast 1-buffer `.SEND` hot path.
            var sent: usize = 0;
            while (sent < total) {
                const one: [1][]const u8 = .{out_buf[sent..total]};
                const wres = try run_io.operate(.{ .net_write = .{
                    .socket_handle = s.socket.handle,
                    .header = &.{},
                    .data = &one,
                    .splat = 1,
                    .control = &.{},
                } });
                const w = try wres.net_write;
                if (w == 0) break;
                sent += w;
            }
            return total;
        }
    };

    var srv_buf: [64]u8 = undefined;
    var srv_fut = try io.concurrent(Server.run, .{ io, &server, srv_buf[0..expected.len] });

    const addr = try Io.net.IpAddress.parseIp4("127.0.0.1", port);
    const cli = try addr.connect(io, .{ .mode = .stream });
    defer cli.close(io);

    // 1. Cold path: header + multi-data + 1-byte splat (splat=5 of "X").
    {
        const parts: [2][]const u8 = .{ "AB:", "X" };
        const res = try io.operate(.{ .net_write = .{
            .socket_handle = cli.socket.handle,
            .header = "HDR:",
            .data = &parts,
            .splat = 5,
            .control = &.{},
        } });
        try testing.expectEqual(@as(usize, "HDR:AB:XXXXX".len), try res.net_write);
    }
    // 2. Cold path: header + multi-byte splat (splat=3 of "YZ").
    {
        const parts: [1][]const u8 = .{"YZ"};
        const res = try io.operate(.{ .net_write = .{
            .socket_handle = cli.socket.handle,
            .header = ":",
            .data = &parts,
            .splat = 3,
            .control = &.{},
        } });
        try testing.expectEqual(@as(usize, ":YZYZYZ".len), try res.net_write);
    }
    // 3. Hot path: zero-header, single-buffer, splat=1, empty control.
    {
        const tail: [1][]const u8 = .{":TAIL"};
        const res = try io.operate(.{ .net_write = .{
            .socket_handle = cli.socket.handle,
            .header = &.{},
            .data = &tail,
            .splat = 1,
            .control = &.{},
        } });
        try testing.expectEqual(@as(usize, ":TAIL".len), try res.net_write);
    }
    // 4. Zero-length write returns 0 cleanly without error.
    {
        const empty_slice: [1][]const u8 = .{""};
        const res = try io.operate(.{ .net_write = .{
            .socket_handle = cli.socket.handle,
            .header = &.{},
            .data = &empty_slice,
            .splat = 1,
            .control = &.{},
        } });
        try testing.expectEqual(@as(usize, 0), try res.net_write);
    }

    // Read echo back via fast 1-buffer `.RECV` hot path.
    var reply: [64]u8 = undefined;
    var got: usize = 0;
    while (got < expected.len) {
        var iov: [1][]u8 = .{reply[got..expected.len]};
        const n = try cli.read(io, &iov);
        if (n == 0) break;
        got += n;
    }
    const srv_n = try srv_fut.await(io);
    try testing.expectEqual(expected.len, srv_n);
    try testing.expectEqualStrings(expected, srv_buf[0..srv_n]);
    try testing.expectEqualStrings(expected, reply[0..got]);
}

test "Uring: thread-local fiber freelist spill, steal, and leak-free deinit" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try uring.init(testing.allocator, .{
        .thread_limit = 3,
        .log2_ring_entries = 9,
        .stack_size = 16 * 1024,
    });
    defer uring.deinit();
    const io = uring.io();

    const Burst = struct {
        fn work(idx: u64, acc: *std.atomic.Value(u64)) void {
            _ = acc.fetchAdd(idx +% 1, .monotonic);
        }
    };

    // Burst > 256 concurrent fibers repeatedly so per-thread freelists exceed
    // `max_local_free`, spill batches to `free_queue`, refill across threads,
    // and then `uring.deinit()` frees every single cached fiber with 0 leaks.
    var total: u64 = 0;
    var expected: u64 = 0;
    for (0..4) |_| {
        var acc: std.atomic.Value(u64) = .init(0);
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..200) |i| {
            expected +%= @as(u64, i) +% 1;
            try g.concurrent(io, Burst.work, .{ @as(u64, i), &acc });
        }
        try g.await(io);
        total +%= acc.load(.acquire);
    }
    try testing.expectEqual(expected, total);
}

test "Uring: tight 16 KiB fiber stack TCP concurrency stress with 4 KiB read buffer" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    // Disable per-alloc DWARF stack-trace capture in Debug mode (its unwinder alone uses
    // ~15 KiB of stack inside `alloc()` when a child fiber spawns another fiber), while
    // keeping full leak, double-free, and safety checking active via `gpa.deinit()`.
    var gpa: std.heap.DebugAllocator(.{ .stack_trace_frames = 0 }) = .init;
    defer testing.expect(gpa.deinit() == .ok) catch @panic("leak detected in tight 16 KiB test");

    var uring: Io.Uring = undefined;
    try uring.init(gpa.allocator(), .{
        .thread_limit = 3,
        .log2_ring_entries = 9,
        .stack_size = 16 * 1024,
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
    const reqs_per_client: usize = 4;

    const TightStack = struct {
        fn handleConn(run_io: Io, stream: Io.net.Stream) void {
            defer stream.close(run_io);
            var read_buf: [4096]u8 = undefined;
            while (true) {
                var iov: [1][]u8 = .{&read_buf};
                const n = stream.read(run_io, &iov) catch return;
                if (n == 0) return;
                var off: usize = 0;
                while (off < n) {
                    const out: [1][]const u8 = .{read_buf[off..n]};
                    const res = run_io.operate(.{ .net_write = .{
                        .socket_handle = stream.socket.handle,
                        .header = &.{},
                        .data = &out,
                        .splat = 1,
                        .control = &.{},
                    } }) catch return;
                    const w = res.net_write catch return;
                    if (w == 0) return;
                    off += w;
                }
            }
        }

        fn acceptAll(run_io: Io, srv: *Io.net.Server) !void {
            var g: Io.Group = .init;
            defer g.cancel(run_io);
            for (0..num_clients) |_| {
                const s = try srv.accept(run_io);
                try g.concurrent(run_io, handleConn, .{ run_io, s });
            }
            try g.await(run_io);
        }

        fn client(run_io: Io, target_port: u16, cid: usize, ok: *std.atomic.Value(usize)) void {
            const addr = Io.net.IpAddress.parseIp4("127.0.0.1", target_port) catch return;
            const s = addr.connect(run_io, .{ .mode = .stream }) catch return;
            defer s.close(run_io);

            var msg_buf: [32]u8 = undefined;
            var rep_buf: [32]u8 = undefined;
            for (0..reqs_per_client) |r| {
                const msg = std.fmt.bufPrint(&msg_buf, "tight-{d}-{d}", .{ cid, r }) catch unreachable;
                const out: [1][]const u8 = .{msg};
                const res = run_io.operate(.{ .net_write = .{
                    .socket_handle = s.socket.handle,
                    .header = &.{},
                    .data = &out,
                    .splat = 1,
                    .control = &.{},
                } }) catch return;
                const w = res.net_write catch return;
                if (w != msg.len) return;
                var got: usize = 0;
                while (got < msg.len) {
                    var iov: [1][]u8 = .{rep_buf[got..msg.len]};
                    const n = s.read(run_io, &iov) catch return;
                    if (n == 0) return;
                    got += n;
                }
                if (!std.mem.eql(u8, msg, rep_buf[0..msg.len])) return;
                _ = ok.fetchAdd(1, .monotonic);
            }
        }
    };

    var srv_fut = try io.concurrent(TightStack.acceptAll, .{ io, &server });
    var ok: std.atomic.Value(usize) = .init(0);
    {
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..num_clients) |cid| {
            try g.concurrent(io, TightStack.client, .{ io, port, cid, &ok });
        }
        try g.await(io);
    }
    try srv_fut.await(io);
    try testing.expectEqual(num_clients * reqs_per_client, ok.load(.acquire));
}

test "Uring: userspace futex wait/wake, timed futex wake, and cancel race" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    // 1. Timed futexWaitTimeout woken early by futexWake (must NOT wait 10s!).
    {
        var val: std.atomic.Value(u32) = .init(0);
        const Timed = struct {
            fn wait(run_io: Io, v: *std.atomic.Value(u32)) Io.Cancelable!void {
                while (v.load(.acquire) == 0) {
                    try run_io.futexWaitTimeout(u32, &v.raw, 0, .{ .duration = .{
                        .raw = .fromSeconds(10),
                        .clock = .awake,
                    } });
                }
            }
        };
        const t0 = Io.Clock.awake.now(io);
        var fut = try io.concurrent(Timed.wait, .{ io, &val });
        try io.sleep(.fromMilliseconds(3), .awake);
        val.store(1, .release);
        io.futexWake(u32, &val.raw, 1);
        try fut.await(io);
        const elapsed_ms = @divTrunc(t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds(), std.time.ns_per_ms);
        try testing.expect(elapsed_ms < 2000);
    }

    // 2. Race futexWait cancellation against concurrent futexWake across many rounds.
    const Race = struct {
        fn waiter(run_io: Io, v: *std.atomic.Value(u32)) Io.Cancelable!void {
            while (v.load(.acquire) == 0) {
                try run_io.futexWait(u32, &v.raw, 0);
            }
        }
        fn waker(run_io: Io, v: *std.atomic.Value(u32)) void {
            v.store(1, .release);
            run_io.futexWake(u32, &v.raw, std.math.maxInt(u32));
        }
    };

    for (0..64) |_| {
        var v: std.atomic.Value(u32) = .init(0);
        var w_fut = try io.concurrent(Race.waiter, .{ io, &v });
        var wake_fut = try io.concurrent(Race.waker, .{ io, &v });
        const res = w_fut.cancel(io);
        wake_fut.await(io);
        if (res) |_| {} else |err| try testing.expectEqual(error.Canceled, err);
    }
}

test "Uring: SwitchMessage.handle post-task snapshot survives rapid finish_future and destroy reuse" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const Rapid = struct {
        fn tiny(x: u64) u64 {
            return x *% 0x9e3779b97f4a7c15 +% 1;
        }
        fn groupTiny(acc: *std.atomic.Value(u64), x: u64) void {
            _ = acc.fetchAdd(x, .monotonic);
        }
        fn driver(run_io: Io, base: u64, acc: *std.atomic.Value(u64)) Io.Cancelable!void {
            // Hammer `.finish_future`, `.destroy`, and `.futex_wait` across >64 switches
            // so `(local_ticks & 63) == 0` hits immediately after `handlePendingTask`
            // while peers immediately await, destroy, and recycle the outgoing fiber stack.
            for (0..160) |i| {
                var f = run_io.concurrent(tiny, .{base + i}) catch return error.Canceled;
                _ = acc.fetchAdd(f.await(run_io), .monotonic);
            }
            var g: Io.Group = .init;
            defer g.cancel(run_io);
            for (0..128) |i| {
                g.async(run_io, groupTiny, .{ acc, base + i });
            }
            try g.await(run_io);
        }
    };

    var acc: std.atomic.Value(u64) = .init(0);
    {
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..4) |t| {
            try g.concurrent(io, Rapid.driver, .{ io, @as(u64, t) * 1000, &acc });
        }
        try g.await(io);
    }
    try testing.expect(acc.load(.acquire) != 0);
}

test "Uring: idle Dekker check with IOSQE_CQE_SKIP_SUCCESS SQEs does not lose wakeups" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const SkipSqe = struct {
        fn cancelableSleep(run_io: Io) Io.Cancelable!void {
            try run_io.sleep(.fromSeconds(10), .awake);
        }
        fn barrierSpin(arrived: *std.atomic.Value(u32)) void {
            _ = arrived.fetchAdd(1, .acq_rel);
            while (arrived.load(.acquire) < 3) {
                std.atomic.spinLoopHint();
            }
        }
    };

    // Repeatedly queue `IOSQE_CQE_SKIP_SUCCESS` SQEs (`ASYNC_CANCEL` / `MSG_RING` / timed
    // `FUTEX_WAKE`) right as workers go idle and then immediately launch a 3-worker barrier.
    for (0..24) |_| {
        var sleeper = try io.concurrent(SkipSqe.cancelableSleep, .{io});
        try io.sleep(.fromMilliseconds(1), .awake);
        _ = sleeper.cancel(io) catch {};

        var arrived: std.atomic.Value(u32) = .init(0);
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..3) |_| {
            try g.concurrent(io, SkipSqe.barrierSpin, .{&arrived});
        }
        try g.await(io);
        try testing.expectEqual(@as(u32, 3), arrived.load(.acquire));
    }
}

test "Uring: Event broadcast wakes all parked and cold-start workers for 4-thread spin barrier" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    const BroadcastBarrier = struct {
        fn waiter(
            run_io: Io,
            ready_count: *std.atomic.Value(u32),
            go: *Io.Event,
            arrived: *std.atomic.Value(u32),
        ) Io.Cancelable!void {
            _ = ready_count.fetchAdd(1, .acq_rel);
            try go.wait(run_io);
            // Pure userspace spin barrier across all 4 OS threads: deadlocks if broadcast
            // only wakes/spawns 1 worker instead of all 3 needed peers.
            _ = arrived.fetchAdd(1, .acq_rel);
            while (arrived.load(.acquire) < 4) {
                std.atomic.spinLoopHint();
            }
        }
    };

    // Variant A: Warm parked workers — let workers park in `idle()` before broadcasting `Event.set()`.
    {
        var uring: Io.Uring = undefined;
        try initUring(&uring, testing.allocator, 3, 8);
        defer uring.deinit();
        const io = uring.io();

        for (0..8) |_| {
            var ready_count: std.atomic.Value(u32) = .init(0);
            var go: Io.Event = .unset;
            var arrived: std.atomic.Value(u32) = .init(0);

            var g: Io.Group = .init;
            defer g.cancel(io);
            for (0..3) |_| {
                try g.concurrent(io, BroadcastBarrier.waiter, .{ io, &ready_count, &go, &arrived });
            }
            while (ready_count.load(.acquire) < 3) {
                try io.sleep(.fromMilliseconds(1), .awake);
            }
            // Give workers time to finish adaptive spin and genuinely park in `submit_and_wait(1)`.
            try io.sleep(.fromMilliseconds(3), .awake);

            go.set(io);
            _ = arrived.fetchAdd(1, .acq_rel);
            while (arrived.load(.acquire) < 4) {
                std.atomic.spinLoopHint();
            }
            try g.await(io);
        }
    }

    // Variant B: Cold-start broadcast where workers have not been spawned before `Event.set()`
    // (spawn 3 waiters synchronously via a single-step helper so workers start cold or parked).
    {
        var uring: Io.Uring = undefined;
        try initUring(&uring, testing.allocator, 3, 8);
        defer uring.deinit();
        const io = uring.io();

        var ready_count: std.atomic.Value(u32) = .init(0);
        var go: Io.Event = .unset;
        var arrived: std.atomic.Value(u32) = .init(0);

        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..3) |_| {
            try g.concurrent(io, BroadcastBarrier.waiter, .{ io, &ready_count, &go, &arrived });
        }
        while (ready_count.load(.acquire) < 3) {
            try io.sleep(.fromMilliseconds(1), .awake);
        }
        go.set(io);
        _ = arrived.fetchAdd(1, .acq_rel);
        while (arrived.load(.acquire) < 4) {
            std.atomic.spinLoopHint();
        }
        try g.await(io);
    }
}

test "Uring: rapid lazy worker spawn and immediate deinit stress" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    const Tiny = struct {
        fn work(x: u64) u64 {
            return x +% 7;
        }
    };

    // Repeatedly init a fresh Uring, spawn 3 ultra-fast tasks triggering lazy worker spawns,
    // immediately await and `deinit()` to stress `trySpawnWorker` / `threadEntry` / `deinit`.
    for (0..32) |iter| {
        var uring: Io.Uring = undefined;
        // Small ring (`2^4 = 16` entries) keeps rapid create/destroy well under
        // Linux's `RLIMIT_MEMLOCK` while kernel RCU asynchronously reaps closed rings.
        try initUring(&uring, testing.allocator, 3, 4);
        defer uring.deinit();
        const io = uring.io();

        var f1 = try io.concurrent(Tiny.work, .{@as(u64, iter)});
        var f2 = try io.concurrent(Tiny.work, .{@as(u64, iter + 1)});
        var f3 = try io.concurrent(Tiny.work, .{@as(u64, iter + 2)});
        try testing.expectEqual(@as(u64, iter + 7), f1.await(io));
        try testing.expectEqual(@as(u64, iter + 8), f2.await(io));
        try testing.expectEqual(@as(u64, iter + 9), f3.await(io));
    }
}

test "Uring: futexWait cancel vs wake race with post-cancel secondary futex cleanup" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const CleanupRace = struct {
        fn waiter(
            run_io: Io,
            v1: *std.atomic.Value(u32),
            v2: *std.atomic.Value(u32),
            mu: *Io.Mutex,
        ) Io.Cancelable!void {
            // Wait on primary futex (races cancel vs futexWake).
            const res: ?error{Canceled} = blk: {
                while (v1.load(.acquire) == 0) {
                    run_io.futexWait(u32, &v1.raw, 0) catch |err| break :blk err;
                }
                break :blk null;
            };
            // Immediately mutate `fiber.status` via a second uncancelable futex + mutex lock
            // in a different bucket before exiting, catching any non-atomic `fiber.status`
            // read race in `Fiber.requestCancel`.
            const prev = run_io.swapCancelProtection(.blocked);
            defer _ = run_io.swapCancelProtection(prev);
            mu.lockUncancelable(run_io);
            defer mu.unlock(run_io);
            while (v2.load(.acquire) == 0) {
                run_io.futexWaitUncancelable(u32, &v2.raw, 0);
            }
            if (res) |err| return err;
        }
        fn waker(run_io: Io, v1: *std.atomic.Value(u32), v2: *std.atomic.Value(u32)) void {
            v1.store(1, .release);
            run_io.futexWake(u32, &v1.raw, std.math.maxInt(u32));
            v2.store(1, .release);
            run_io.futexWake(u32, &v2.raw, std.math.maxInt(u32));
        }
    };

    for (0..128) |_| {
        var v1: std.atomic.Value(u32) = .init(0);
        var v2: std.atomic.Value(u32) = .init(0);
        var mu: Io.Mutex = .init;
        var w_fut = try io.concurrent(CleanupRace.waiter, .{ io, &v1, &v2, &mu });
        var wake_fut = try io.concurrent(CleanupRace.waker, .{ io, &v1, &v2 });
        const res = w_fut.cancel(io);
        wake_fut.await(io);
        if (res) |_| {} else |err| try testing.expectEqual(error.Canceled, err);
    }
}

test "Uring: multi-wave runnext displacement into runq across oscillating parked workers" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 8);
    defer uring.deinit();
    const io = uring.io();

    const Wave = struct {
        fn bump(acc: *std.atomic.Value(u64), val: u64) void {
            _ = acc.fetchAdd(val, .monotonic);
        }
    };

    // Repeatedly spawn 4-fiber waves (filling `runnext` + displacing into `runq`) with
    // brief inter-wave pauses so workers oscillate between active and parked.
    var total: u64 = 0;
    var expected: u64 = 0;
    for (0..100) |w| {
        var acc: std.atomic.Value(u64) = .init(0);
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..4) |k| {
            const v = @as(u64, w) * 4 + @as(u64, k) + 1;
            expected +%= v;
            try g.concurrent(io, Wave.bump, .{ &acc, v });
        }
        try g.await(io);
        total +%= acc.load(.acquire);
        if ((w & 7) == 0) try io.sleep(.fromMicroseconds(50), .awake);
    }
    try testing.expectEqual(expected, total);
}

test "Uring: high-churn 512+ fiber runq steal stress" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 3, 10);
    defer uring.deinit();
    const io = uring.io();

    const Churn = struct {
        fn work(idx: u64, acc: *std.atomic.Value(u64)) void {
            var h = idx *% 0x9e3779b97f4a7c15;
            h ^= h >> 30;
            _ = acc.fetchAdd(h, .monotonic);
        }
    };

    // Spawn 1,200 tasks per wave (> 512 `runq_len`) across 4 waves so `runq` overflows,
    // wraps, and experiences heavy concurrent stealing without stalling.
    var total: u64 = 0;
    var expected: u64 = 0;
    for (0..4) |wave| {
        var acc: std.atomic.Value(u64) = .init(0);
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..1200) |i| {
            const idx = @as(u64, wave) * 1200 + @as(u64, i);
            var h = idx *% 0x9e3779b97f4a7c15;
            h ^= h >> 30;
            expected +%= h;
            g.async(io, Churn.work, .{ idx, &acc });
        }
        try g.await(io);
        total +%= acc.load(.acquire);
    }
    try testing.expectEqual(expected, total);
}

test "Uring: single-thread COOP_TASKRUN timer and TCP read completion during zero-syscall futex ping-pong" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    // Single OS thread (`thread_limit = 0`): arm a TCP `read` SQE (poll-based `COOP_TASKRUN`
    // task_work) AND a timer SQE, then spin continuously in a pure zero-syscall userspace
    // futex ping-pong while a separate OS thread writes to the TCP socket 15 ms later.
    // Under `IORING_SETUP_COOP_TASKRUN`, the TCP completion stays in pending kernel
    // `task_work` with `cq_ready() == 0` until `pollAfterSwitch` observes `IORING_SQ_TASKRUN`
    // and issues a non-blocking `io_uring_enter(GETEVENTS)`.
    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 0, 8);
    defer uring.deinit();
    const io = uring.io();

    const listen_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try listen_addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);
    const port = server.socket.address.getPort();

    var turn: std.atomic.Value(u32) = .init(0);
    var stop: std.atomic.Value(bool) = .init(false);
    var hops: std.atomic.Value(u64) = .init(0);

    const Helpers = struct {
        fn ping(
            run_io: Io,
            t: *std.atomic.Value(u32),
            stop_flag: *std.atomic.Value(bool),
            hop_count: *std.atomic.Value(u64),
            my_id: u32,
        ) void {
            const other_id: u32 = 1 - my_id;
            while (!stop_flag.load(.acquire)) {
                while (t.load(.acquire) != my_id) {
                    if (stop_flag.load(.acquire)) return;
                    run_io.futexWait(u32, &t.raw, other_id) catch return;
                }
                _ = hop_count.fetchAdd(1, .monotonic);
                t.store(other_id, .release);
                run_io.futexWake(u32, &t.raw, 1);
            }
        }

        fn delayedOsSender(client_fd: std.posix.socket_t) void {
            // Sleep 15 ms on a separate OS thread so the single Uring thread has already
            // submitted its `RECV` SQE and is deep inside the zero-syscall futex ping-pong.
            const ts: std.os.linux.timespec = .{ .sec = 0, .nsec = 15 * std.time.ns_per_ms };
            _ = std.os.linux.nanosleep(&ts, null);
            const msg = "coop";
            _ = std.os.linux.write(client_fd, msg.ptr, msg.len);
        }
    };

    const addr = try Io.net.IpAddress.parseIp4("127.0.0.1", port);
    var acc_fut = try io.concurrent(Io.net.Server.accept, .{ &server, io });
    const cli = try addr.connect(io, .{ .mode = .stream });
    defer cli.close(io);
    const srv_stream = try acc_fut.await(io);
    defer srv_stream.close(io);

    var g: Io.Group = .init;
    defer {
        stop.store(true, .release);
        turn.store(2, .release);
        io.futexWake(u32, &turn.raw, std.math.maxInt(u32));
        g.cancel(io);
    }

    try g.concurrent(io, Helpers.ping, .{ io, &turn, &stop, &hops, 0 });
    try g.concurrent(io, Helpers.ping, .{ io, &turn, &stop, &hops, 1 });

    // Spawn the OS sender thread BEFORE blocking on `srv_stream.read`.
    const sender = try std.Thread.spawn(.{}, Helpers.delayedOsSender, .{cli.socket.handle});
    defer sender.join();

    const t0 = Io.Clock.awake.now(io);
    var buf: [8]u8 = undefined;
    var iov: [1][]u8 = .{&buf};
    const n = try srv_stream.read(io, &iov);
    try testing.expectEqualStrings("coop", buf[0..n]);

    // Also verify timer completion under the same zero-syscall ping-pong.
    try io.sleep(.fromMilliseconds(10), .awake);
    const elapsed_ms = @divTrunc(t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds(), std.time.ns_per_ms);
    try testing.expect(elapsed_ms < 2000);
    try testing.expect(hops.load(.acquire) > 100);

    stop.store(true, .release);
    turn.store(2, .release);
    io.futexWake(u32, &turn.raw, std.math.maxInt(u32));
    try g.await(io);
}

test "Uring: multi-CQE batch in idle wakes all parked peers for 3-way spin barrier" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    // 3 OS threads total (W0, W1, W2). While W1 and W2 are temporarily pinned in
    // `holdWorker`, W0 runs all 3 reader fibers so readers 0 and 1 enqueue their `RECV`
    // SQEs onto W0's ring on EMPTY sockets (safe even if `pollAfterSwitch` flushes early).
    // The 3rd reader releases W1 and W2, waits until both park in `idle()`, writes 1 byte
    // to all 3 client sockets, and calls `read()` so W0's `idle()` reaps all 3 ready fibers
    // in one `copy_cqes` batch (`first_ready = f1`, `extra_queue = { f2, f3 }`). All 3
    // woken fibers then enter a pure-userspace 3-way spin barrier: if `idle()` calls
    // `schedule` with `caller_busy = false`, `scheduleBatch` computes `want_peers = 2 -| 1 = 1`,
    // leaving W2 asleep forever and deadlocking the barrier.
    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 2, 8);
    defer uring.deinit();
    const io = uring.io();

    const listen_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try listen_addr.listen(io, .{ .reuse_address = true, .kernel_backlog = 16 });
    defer server.deinit(io);
    const port = server.socket.address.getPort();
    const connect_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", port);

    var clients: [3]Io.net.Stream = undefined;
    var servers: [3]Io.net.Stream = undefined;
    for (0..3) |i| {
        var acc = try io.concurrent(Io.net.Server.accept, .{ &server, io });
        clients[i] = try connect_addr.connect(io, .{ .mode = .stream });
        servers[i] = try acc.await(io);
    }
    defer for (0..3) |i| {
        clients[i].close(io);
        servers[i].close(io);
    };

    const BatchBarrier = struct {
        fn holdWorker(
            holding: *std.atomic.Value(u32),
            release: *std.atomic.Value(bool),
            exited: *std.atomic.Value(u32),
        ) void {
            _ = holding.fetchAdd(1, .acq_rel);
            while (!release.load(.acquire)) {
                std.atomic.spinLoopHint();
            }
            _ = exited.fetchAdd(1, .acq_rel);
        }

        fn readerBarrier(
            run_io: Io,
            stream: Io.net.Stream,
            client_fds: *const [3]std.posix.fd_t,
            armed: *std.atomic.Value(u32),
            release: *std.atomic.Value(bool),
            holders_exited: *std.atomic.Value(u32),
            arrived: *std.atomic.Value(u32),
        ) Io.Cancelable!void {
            const idx = armed.fetchAdd(1, .acq_rel);
            if (idx == 2) {
                // Readers 0 and 1 already queued their `RECV` SQEs on W0's ring against
                // empty sockets. Release W1 and W2, wait until both exit and park in
                // `idle()`, then write 1 byte to all 3 sockets so W0 reaps all 3 CQEs
                // in a single `copy_cqes` batch.
                release.store(true, .release);
                while (holders_exited.load(.acquire) < 2) {
                    std.atomic.spinLoopHint();
                }
                const ts: std.os.linux.timespec = .{ .sec = 0, .nsec = 3 * std.time.ns_per_ms };
                _ = std.os.linux.nanosleep(&ts, null);
                const byte = "x";
                for (client_fds.*) |fd| {
                    if (std.os.linux.write(fd, byte.ptr, 1) != 1) unreachable;
                }
            }
            var buf: [4]u8 = undefined;
            var iov: [1][]u8 = .{&buf};
            const n = stream.read(run_io, &iov) catch return;
            if (n != 1 or buf[0] != 'x') unreachable;
            // Pure userspace 3-way spin barrier across W0, W1, W2.
            _ = arrived.fetchAdd(1, .acq_rel);
            while (arrived.load(.acquire) < 3) {
                std.atomic.spinLoopHint();
            }
        }
    };

    const client_fds: [3]std.posix.fd_t = .{
        clients[0].socket.handle,
        clients[1].socket.handle,
        clients[2].socket.handle,
    };

    for (0..8) |_| {
        var holding: std.atomic.Value(u32) = .init(0);
        var release: std.atomic.Value(bool) = .init(false);
        var holders_exited: std.atomic.Value(u32) = .init(0);
        var armed: std.atomic.Value(u32) = .init(0);
        var arrived: std.atomic.Value(u32) = .init(0);

        var holders: Io.Group = .init;
        defer {
            release.store(true, .release);
            holders.cancel(io);
        }
        try holders.concurrent(io, BatchBarrier.holdWorker, .{ &holding, &release, &holders_exited });
        try holders.concurrent(io, BatchBarrier.holdWorker, .{ &holding, &release, &holders_exited });
        while (holding.load(.acquire) < 2) {
            std.atomic.spinLoopHint();
        }

        // W1 and W2 are pinned spinning in `holdWorker`; only W0 can run these 3 readers,
        // so all 3 `RECV` SQEs are enqueued onto W0's single `io_uring` ring.
        var readers: Io.Group = .init;
        defer readers.cancel(io);
        for (0..3) |i| {
            try readers.concurrent(io, BatchBarrier.readerBarrier, .{
                io,
                servers[i],
                &client_fds,
                &armed,
                &release,
                &holders_exited,
                &arrived,
            });
        }
        try readers.await(io);
        try holders.await(io);
        try testing.expectEqual(@as(u32, 3), arrived.load(.acquire));
    }
}

test "Uring: multi-CQE batch in idle spawns cold worker for 2-way spin barrier" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    // 3 thread slots total (W0, W1, W2). Connect 2 socket pairs sequentially so only W1 is
    // spawned (`active == 2 < 3`, W2 still cold/unspawned). Arm reader 0 on W0's ring on an
    // empty socket while W1 is parked, then pin W1 in `holdWorker` (`parked == 0`, `active == 2`).
    // Write 1 byte to both sockets and have main call `servers[1].read()` on W0 so W0's `idle()`
    // reaps both CQEs (`first_ready = f1`, `extra_queue = { f2 }`). With `caller_busy = true`,
    // `scheduleWithCallerBusy` spawns W2 to run `f2` and satisfy the 2-way spin barrier.
    var uring: Io.Uring = undefined;
    try initUring(&uring, testing.allocator, 2, 8);
    defer uring.deinit();
    const io = uring.io();

    const listen_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try listen_addr.listen(io, .{ .reuse_address = true, .kernel_backlog = 16 });
    defer server.deinit(io);
    const port = server.socket.address.getPort();
    const connect_addr = try Io.net.IpAddress.parseIp4("127.0.0.1", port);

    const park_ts: std.os.linux.timespec = .{ .sec = 0, .nsec = 3 * std.time.ns_per_ms };
    var clients: [2]Io.net.Stream = undefined;
    var servers: [2]Io.net.Stream = undefined;
    for (0..2) |i| {
        var acc = try io.concurrent(Io.net.Server.accept, .{ &server, io });
        clients[i] = try connect_addr.connect(io, .{ .mode = .stream });
        servers[i] = try acc.await(io);
        // Let W1 park between sequential accepts so W2 stays unspawned (`active == 2`).
        _ = std.os.linux.nanosleep(&park_ts, null);
    }
    defer for (0..2) |i| {
        clients[i].close(io);
        servers[i].close(io);
    };

    const ColdBatch = struct {
        fn holdWorker(
            go: *Io.Event,
            run_io: Io,
            holding: *std.atomic.Value(u32),
            release: *std.atomic.Value(bool),
        ) Io.Cancelable!void {
            try go.wait(run_io);
            _ = holding.fetchAdd(1, .acq_rel);
            while (!release.load(.acquire)) {
                std.atomic.spinLoopHint();
            }
        }

        fn reader0(
            run_io: Io,
            stream: Io.net.Stream,
            r0_tid: *std.atomic.Value(std.Thread.Id),
            r0_armed: *Io.Event,
            arrived: *std.atomic.Value(u32),
        ) Io.Cancelable!void {
            // Wait briefly so W1 finishes waking from `io.concurrent` and parks (`parked == 1`)
            // BEFORE `r0_armed.set()` runs, ensuring W2 stays unspawned (`active == 2`).
            const ts: std.os.linux.timespec = .{ .sec = 0, .nsec = 3 * std.time.ns_per_ms };
            _ = std.os.linux.nanosleep(&ts, null);
            r0_tid.store(std.Thread.getCurrentId(), .release);
            r0_armed.set(run_io);
            var buf: [4]u8 = undefined;
            var iov: [1][]u8 = .{&buf};
            const n = stream.read(run_io, &iov) catch return;
            if (n != 1 or buf[0] != 'y') unreachable;
            _ = arrived.fetchAdd(1, .acq_rel);
            while (arrived.load(.acquire) < 2) {
                std.atomic.spinLoopHint();
            }
        }
    };

    var hold_go: Io.Event = .unset;
    var holding: std.atomic.Value(u32) = .init(0);
    var release: std.atomic.Value(bool) = .init(false);

    var hold_fut = try io.concurrent(ColdBatch.holdWorker, .{ &hold_go, io, &holding, &release });
    defer {
        release.store(true, .release);
        hold_go.set(io);
        hold_fut.cancel(io) catch {};
    }
    // Let `holdWorker` park on `hold_go` and W1 return to `idle()` (`active == 2`, `parked == 1`).
    _ = std.os.linux.nanosleep(&park_ts, null);

    // Ensure `reader0` and `main` are on the SAME OS thread (`T_main`) so both `RECV` SQEs
    // land on `T_main`'s ring and `holdWorker` pins the OTHER worker (`T_other`), never `T_main`.
    var tested = false;
    for (0..32) |_| {
        var r0_tid: std.atomic.Value(std.Thread.Id) = .init(0);
        var r0_armed: Io.Event = .unset;
        var arrived: std.atomic.Value(u32) = .init(0);

        var r0_fut = try io.concurrent(ColdBatch.reader0, .{ io, servers[0], &r0_tid, &r0_armed, &arrived });
        defer r0_fut.cancel(io) catch {};
        try r0_armed.wait(io);
        _ = std.os.linux.nanosleep(&park_ts, null);

        if (std.Thread.getCurrentId() != r0_tid.load(.acquire)) {
            // `main` migrated to `T_other`; cleanly drain `reader0` and retry while W2 is still cold.
            arrived.store(2, .release);
            const byte = "y";
            try testing.expectEqual(@as(usize, 1), std.os.linux.write(clients[0].socket.handle, byte.ptr, 1));
            try r0_fut.await(io);
            _ = std.os.linux.nanosleep(&park_ts, null);
            continue;
        }

        // Pin `T_other` in `holdWorker` while `main` spins on `T_main` (`parked == 0`,
        // `active == 2`, W2 still cold/unspawned).
        hold_go.set(io);
        while (holding.load(.acquire) == 0) {
            std.atomic.spinLoopHint();
        }
        try testing.expectEqual(@as(u32, 2), @atomicLoad(u32, &uring.threads.active, .acquire));

        // Write 1 byte to both sockets and issue `RECV` #1 on `T_main` so `T_main`'s `idle()`
        // reaps both `reader0` and `main` in one `copy_cqes` batch (`first_ready` + 1-fiber `extra_queue`).
        const byte = "y";
        for (clients) |cli| {
            try testing.expectEqual(@as(usize, 1), std.os.linux.write(cli.socket.handle, byte.ptr, 1));
        }
        var buf: [4]u8 = undefined;
        var iov: [1][]u8 = .{&buf};
        const n = try servers[1].read(io, &iov);
        try testing.expectEqual(@as(usize, 1), n);
        try testing.expectEqual(@as(u8, 'y'), buf[0]);

        _ = arrived.fetchAdd(1, .acq_rel);
        while (arrived.load(.acquire) < 2) {
            std.atomic.spinLoopHint();
        }

        release.store(true, .release);
        try r0_fut.await(io);
        try testing.expectEqual(@as(u32, 2), arrived.load(.acquire));
        try testing.expectEqual(@as(u32, 3), @atomicLoad(u32, &uring.threads.active, .acquire));
        tested = true;
        break;
    }
    try testing.expect(tested);
    try hold_fut.await(io);
}
