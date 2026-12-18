//! Comprehensive unit, safety, `PBUF_RING`, and concurrency stress test suite
//! for `std.zest.Uring`.

const std = @import("../std.zig");
const builtin = @import("builtin");
const testing = std.testing;
const linux = std.os.linux;
const Uring = std.zest.Uring;
const StackClass = Uring.StackClass;
const sched = @import("uring_sched.zest");

test {
    _ = sched;
}

/// Initializes a `Uring` in tests, briefly retrying `error.SystemResources`
/// (Linux `ENOMEM` when rapid back-to-back test teardown momentarily outruns
/// asynchronous kernel RCU `io_ring_exit_work` under tight `RLIMIT_MEMLOCK`).
fn initTestUring(rt: *Uring, alloc: std.mem.Allocator, opts: Uring.InitOptions) !void {
    var attempt: u32 = 0;
    while (true) : (attempt += 1) {
        rt.init(alloc, opts) catch |err| {
            if (err == error.SystemResources and attempt < 25) {
                const ts: linux.timespec = .{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
                _ = linux.nanosleep(&ts, null);
                continue;
            }
            return err;
        };
        return;
    }
}

test "std.zest.Uring: FiberId slab reuse, generation bump, and Page-0 untouched via mincore" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 0,
        .default_stack_class = .small_4k,
        .guard_pages = false,
        .log2_ring_entries = 6,
    });
    defer rt.deinit();

    const Work = struct {
        fn tiny(x: u32) u32 {
            return x * 3 + 7;
        }
    };

    var h1 = try rt.spawnSized(.small_4k, Work.tiny, .{10});
    const id1 = h1.fiber_id;
    try testing.expectEqual(@as(u32, 37), h1.await());

    // Reusing the same slot on worker 0's local freelist must reuse index and bump gen!
    var h2 = try rt.spawnSized(.small_4k, Work.tiny, .{20});
    const id2 = h2.fiber_id;
    try testing.expectEqual(id1.index(), id2.index());
    try testing.expectEqual(sched.FiberId.nextGen(id1.gen()), id2.gen());
    try testing.expectEqual(@as(u32, 67), h2.await());

    // Verify via Linux `mincore` that Page 0 of the 8 KiB (`small_4k`) stack was
    // NEVER touched (0 resident pages on Page 0) because freelist & FiberSlot live out-of-band!
    const slot = rt.kernel.slab.slotPtr(id1.index());
    const page_size = std.heap.pageSize();
    const expected_small_8k: usize = if (builtin.mode == .debug) 16 * 1024 else 8 * 1024;
    try testing.expectEqual(expected_small_8k, slot.stack_size);
    if (page_size == 4096) {
        const num_pages = slot.stack_size / page_size;
        var vec: [4]u8 = @splat(0);
        try testing.expect(num_pages >= 2 and num_pages <= vec.len);
        const rc = linux.syscall3(
            .mincore,
            @intFromPtr(slot.stack_base.?),
            slot.stack_size,
            @intFromPtr(&vec),
        );
        try testing.expectEqual(linux.E.SUCCESS, linux.errno(rc));
        // Page 0 (low 4 KiB) must NOT be resident (bit 0 == 0); top page IS resident!
        try testing.expectEqual(@as(u8, 0), vec[0] & 1);
        try testing.expectEqual(@as(u8, 1), vec[num_pages - 1] & 1);
    }
}

test "std.zest.Uring: all 4 StackClasses, spawnBudgeted, and automatic class promotion" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 1,
        .default_stack_class = .medium_8k,
        .guard_pages = true,
        .log2_ring_entries = 6,
    });
    defer rt.deinit();

    const LargePayload = struct {
        data: [8192]u8,
    };

    const Work = struct {
        fn add(a: u64, b: u64) u64 {
            return a + b;
        }
        fn xorLarge(p: LargePayload) u8 {
            return p.data[0] ^ p.data[8191];
        }
    };

    var h_small = try rt.spawnSized(.small_4k, Work.add, .{ 1, 2 });
    var h_med = try rt.spawnSized(.medium_8k, Work.add, .{ 3, 4 });
    var h_large = try rt.spawnSized(.large_16k, Work.add, .{ 5, 6 });
    var h_xl = try rt.spawnSized(.xl_64k, Work.add, .{ 7, 8 });
    var h_b1 = try rt.spawnBudgeted(256, Work.add, .{ 10, 20 });
    var h_b2 = try rt.spawnBudgeted(null, Work.add, .{ 30, 40 });

    try testing.expectEqual(@as(u64, 3), h_small.await());
    try testing.expectEqual(@as(u64, 7), h_med.await());
    try testing.expectEqual(@as(u64, 11), h_large.await());
    try testing.expectEqual(@as(u64, 15), h_xl.await());
    try testing.expectEqual(@as(u64, 30), h_b1.await());
    try testing.expectEqual(@as(u64, 70), h_b2.await());

    // Payload (8 KiB) requested on `small_4k` must auto-promote to a larger class safely!
    var payload: LargePayload = .{ .data = @splat(0x3C) };
    payload.data[0] = 0xAA;
    payload.data[8191] = 0x55;
    var h_promoted = try rt.spawnSized(.small_4k, Work.xorLarge, .{payload});
    try testing.expectEqual(@as(u8, 0xFF), h_promoted.await());

    const st = rt.stats();
    try testing.expect(st.minted_per_class[StackClass.small_4k.asIndex()] > 0);
    try testing.expect(st.minted_per_class[StackClass.medium_8k.asIndex()] > 0);
    try testing.expect(st.minted_per_class[StackClass.large_16k.asIndex()] > 0);
    try testing.expect(st.minted_per_class[StackClass.xl_64k.asIndex()] > 0);
}

test "std.zest.Uring: SwitchAction value handoff under rapid finish_future and destroy reuse" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 3,
        .default_stack_class = .medium_8k,
        .log2_ring_entries = 8,
    });
    defer rt.deinit();

    const Work = struct {
        fn compute(x: u32) u32 {
            return x *% 2654435761;
        }
        fn bump(acc: *std.atomic.Value(u32)) void {
            _ = acc.fetchAdd(1, .acq_rel);
        }
    };

    var round: u32 = 0;
    while (round < 25) : (round += 1) {
        var handles: [32]Uring.TaskHandle(u32) = undefined;
        for (&handles, 0..) |*h, i| {
            h.* = try rt.spawnSized(.small_4k, Work.compute, .{round * 32 + @as(u32, @intCast(i))});
        }
        for (&handles, 0..) |*h, i| {
            const expected = (round * 32 + @as(u32, @intCast(i))) *% 2654435761;
            try testing.expectEqual(expected, h.await());
        }

        var g: std.Io.Group = .init;
        var acc: std.atomic.Value(u32) = .init(0);
        for (0..32) |_| {
            try rt.spawnGroupSized(&g, .small_4k, Work.bump, .{&acc});
        }
        try g.await(rt.io());
        try testing.expectEqual(@as(u32, 32), acc.load(.acquire));
    }
}

test "std.zest.Uring: 4-worker broadcast spin barrier (parked and cold-start)" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    const BarrierCtx = struct {
        io: std.Io,
        gate: std.Io.Event = .unset,
        arrived: std.atomic.Value(u32) = .init(0),
        ready_waiters: std.atomic.Value(u32) = .init(0),
        target: u32 = 4,

        fn worker(self: *@This()) std.Io.Cancelable!void {
            _ = self.ready_waiters.fetchAdd(1, .acq_rel);
            try self.gate.wait(self.io);
            _ = self.arrived.fetchAdd(1, .acq_rel);
            // Spin-barrier: ONLY completes if all 4 workers run simultaneously!
            while (self.arrived.load(.acquire) < self.target) {
                std.atomic.spinLoopHint();
            }
        }
    };

    // Case 1: Cold-start broadcast (workers lazily spawned by scheduleBatch).
    {
        var rt: Uring = undefined;
        try initTestUring(&rt, testing.allocator, .{
            .thread_limit = 3,
            .default_stack_class = .medium_8k,
            .log2_ring_entries = 4,
            .enable_pbuf_ring = false,
        });
        defer rt.deinit();
        const io = rt.io();

        var ctx: BarrierCtx = .{ .io = io };
        var g: std.Io.Group = .init;
        defer g.cancel(io);
        for (0..4) |_| {
            try rt.spawnGroupSized(&g, .small_4k, BarrierCtx.worker, .{&ctx});
        }
        while (ctx.ready_waiters.load(.acquire) < 4) {
            rt.yield();
        }
        try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(5), .clock = .awake } });
        ctx.gate.set(io);
        try g.await(io);
        try testing.expectEqual(@as(u32, 4), ctx.arrived.load(.acquire));
    }

    // Case 2: All 3 peer workers already spawned and parked before broadcast!
    {
        var rt: Uring = undefined;
        try initTestUring(&rt, testing.allocator, .{
            .thread_limit = 3,
            .default_stack_class = .medium_8k,
            .log2_ring_entries = 4,
            .enable_pbuf_ring = false,
        });
        defer rt.deinit();
        const io = rt.io();

        // Warm up all 4 threads first.
        {
            var warm_arrived: std.atomic.Value(u32) = .init(0);
            const Warm = struct {
                fn run(a: *std.atomic.Value(u32)) void {
                    _ = a.fetchAdd(1, .acq_rel);
                    while (a.load(.acquire) < 4) std.atomic.spinLoopHint();
                }
            };
            var wg: std.Io.Group = .init;
            for (0..4) |_| try rt.spawnGroupSized(&wg, .small_4k, Warm.run, .{&warm_arrived});
            try wg.await(io);
        }

        // Let peer workers park in `submit_and_wait(1)`.
        try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(10), .clock = .awake } });

        var ctx: BarrierCtx = .{ .io = io };
        var g: std.Io.Group = .init;
        defer g.cancel(io);
        for (0..4) |_| {
            try rt.spawnGroupSized(&g, .small_4k, BarrierCtx.worker, .{&ctx});
        }
        try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(10), .clock = .awake } });
        ctx.gate.set(io);
        try g.await(io);
        try testing.expectEqual(@as(u32, 4), ctx.arrived.load(.acquire));
    }
}

test "std.zest.Uring: multi-CQE idle() spin barrier wakes all parked peers" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 2,
        .default_stack_class = .medium_8k,
        .log2_ring_entries = 4,
        .enable_pbuf_ring = false,
    });
    defer rt.deinit();
    const io = rt.io();

    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true, .kernel_backlog = 16 });
    defer rt.netClose(listen_sock.handle);

    var clients: [3]std.Io.net.Socket = undefined;
    var servers: [3]std.Io.net.Socket = undefined;
    for (0..3) |i| {
        var acc = try rt.spawnSized(.medium_8k, Uring.netAccept, .{ &rt, listen_sock.handle });
        clients[i] = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
        servers[i] = try acc.await();
    }
    defer for (0..3) |i| {
        rt.netClose(clients[i].handle);
        rt.netClose(servers[i].handle);
    };

    const client_fds = [3]std.Io.net.Socket.Handle{ clients[0].handle, clients[1].handle, clients[2].handle };
    var holding: std.atomic.Value(u32) = .init(0);
    var release_holders: std.atomic.Value(bool) = .init(false);
    var holders_exited: std.atomic.Value(u32) = .init(0);
    var armed: std.atomic.Value(u32) = .init(0);
    var arrived: std.atomic.Value(u32) = .init(0);

    const Batch = struct {
        fn hold(h: *std.atomic.Value(u32), rel: *std.atomic.Value(bool), ex: *std.atomic.Value(u32)) void {
            _ = h.fetchAdd(1, .acq_rel);
            while (!rel.load(.acquire)) std.atomic.spinLoopHint();
            _ = ex.fetchAdd(1, .acq_rel);
        }
        fn reader(
            u: *Uring,
            sfd: std.Io.net.Socket.Handle,
            cfds: *const [3]std.Io.net.Socket.Handle,
            arm: *std.atomic.Value(u32),
            rel: *std.atomic.Value(bool),
            ex: *std.atomic.Value(u32),
            arr: *std.atomic.Value(u32),
        ) void {
            if (arm.fetchAdd(1, .acq_rel) == 2) {
                rel.store(true, .release);
                while (ex.load(.acquire) < 2) std.atomic.spinLoopHint();
                const ts: linux.timespec = .{ .sec = 0, .nsec = 3 * std.time.ns_per_ms };
                _ = linux.nanosleep(&ts, null);
                const b = "x";
                for (cfds.*) |cfd| _ = linux.write(cfd, b.ptr, 1);
            }
            var rbuf: [4]u8 = undefined;
            _ = u.netRead(sfd, &rbuf) catch unreachable;
            _ = arr.fetchAdd(1, .acq_rel);
            while (arr.load(.acquire) < 3) std.atomic.spinLoopHint();
        }
    };

    var hg: std.Io.Group = .init;
    defer hg.cancel(io);
    try rt.spawnGroupSized(&hg, .small_4k, Batch.hold, .{ &holding, &release_holders, &holders_exited });
    try rt.spawnGroupSized(&hg, .small_4k, Batch.hold, .{ &holding, &release_holders, &holders_exited });
    while (holding.load(.acquire) < 2) std.atomic.spinLoopHint();

    var rg: std.Io.Group = .init;
    defer rg.cancel(io);
    for (0..3) |i| {
        try rt.spawnGroupSized(&rg, .medium_8k, Batch.reader, .{ &rt, servers[i].handle, &client_fds, &armed, &release_holders, &holders_exited, &arrived });
    }
    try rg.await(io);
    try hg.await(io);
    try testing.expectEqual(@as(u32, 3), arrived.load(.acquire));
}

test "std.zest.Uring: rapid lazy worker spawn and immediate deinit stress" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    const Noop = struct {
        fn run(x: u32) u32 {
            return x + 1;
        }
    };

    for (0..30) |iter| {
        var rt: Uring = undefined;
        try initTestUring(&rt, testing.allocator, .{
            .thread_limit = 3,
            .default_stack_class = .small_4k,
            .log2_ring_entries = 4,
            .enable_pbuf_ring = false,
        });
        var h1 = try rt.spawn(Noop.run, .{@as(u32, @intCast(iter))});
        var h2 = try rt.spawn(Noop.run, .{@as(u32, @intCast(iter + 1))});
        var h3 = try rt.spawn(Noop.run, .{@as(u32, @intCast(iter + 2))});
        try testing.expectEqual(@as(u32, @intCast(iter + 1)), h1.await());
        try testing.expectEqual(@as(u32, @intCast(iter + 2)), h2.await());
        try testing.expectEqual(@as(u32, @intCast(iter + 3)), h3.await());
        rt.deinit();
    }
}

test "std.zest.Uring: futexWait cancel-vs-wake race and timed futexWaitTimeout" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 3,
        .default_stack_class = .medium_8k,
        .log2_ring_entries = 6,
    });
    defer rt.deinit();

    const Waiter = struct {
        fn run(u: *Uring, word: *std.atomic.Value(u32), done: *std.atomic.Value(u32)) u32 {
            defer _ = done.fetchAdd(1, .acq_rel);
            u.futexWait(&word.raw, 0, .none) catch |err| switch (err) {
                error.Canceled => {
                    // Secondary uncancelable futex check after cancel must still work cleanly.
                    u.futexWaitUncancelable(&word.raw, 999);
                    return 2;
                },
            };
            return 1;
        }
    };

    for (0..40) |_| {
        var word: std.atomic.Value(u32) = .init(0);
        var done: std.atomic.Value(u32) = .init(0);
        var h = try rt.spawnSized(.medium_8k, Waiter.run, .{ &rt, &word, &done });
        // Race wake vs cancel concurrently!
        var waker = try rt.spawnSized(.small_4k, struct {
            fn wake(u: *Uring, w: *std.atomic.Value(u32)) void {
                w.store(1, .release);
                u.futexWake(&w.raw, 1);
            }
        }.wake, .{ &rt, &word });
        const res = h.cancel();
        waker.await();
        try testing.expect(res == 1 or res == 2);
        try testing.expectEqual(@as(u32, 1), done.load(.acquire));
    }

    // Verify timed futexWaitTimeout expires cleanly without false error.Canceled.
    var timed_word: std.atomic.Value(u32) = .init(42);
    try rt.futexWait(&timed_word.raw, 42, .{
        .duration = .{ .raw = .fromMilliseconds(5), .clock = .awake },
    });
}

test "std.zest.Uring: single-thread COOP_TASKRUN timer and TCP fairness during futex ping-pong" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 0, // single-threaded!
        .default_stack_class = .medium_8k,
        .log2_ring_entries = 6,
    });
    defer rt.deinit();
    const io = rt.io();

    var stop: std.atomic.Value(bool) = .init(false);
    var pings: std.atomic.Value(u32) = .init(0);
    var turn: std.atomic.Value(u32) = .init(0);

    const PingPong = struct {
        fn player(u: *Uring, my_turn: u32, t: *std.atomic.Value(u32), p: *std.atomic.Value(u32), st: *std.atomic.Value(bool)) void {
            while (!st.load(.acquire)) {
                while (!st.load(.acquire) and t.load(.acquire) != my_turn) {
                    u.futexWaitUncancelable(&t.raw, 1 - my_turn);
                }
                if (st.load(.acquire)) break;
                _ = p.fetchAdd(1, .monotonic);
                t.store(1 - my_turn, .release);
                u.futexWake(&t.raw, 1);
            }
            t.store(1 - my_turn, .release);
            u.futexWake(&t.raw, 1);
        }
    };

    // Listen on loopback TCP to verify TCP CQE also completes during tight futex loop!
    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true });
    defer rt.netClose(listen_sock.handle);

    var g: std.Io.Group = .init;
    defer g.cancel(io);
    try rt.spawnGroupSized(&g, .small_4k, PingPong.player, .{ &rt, 0, &turn, &pings, &stop });
    try rt.spawnGroupSized(&g, .small_4k, PingPong.player, .{ &rt, 1, &turn, &pings, &stop });

    // Perform a TCP connect + accept + send + recv AND a sleep while ping-pong spins!
    var server_echo = try rt.spawnSized(.medium_8k, struct {
        fn serveOne(u: *Uring, lfd: std.Io.net.Socket.Handle) !void {
            const conn = try u.netAccept(lfd);
            defer u.netClose(conn.handle);
            var pkt = try u.netRecvProvided(conn.handle);
            defer pkt.release();
            try u.netSendAll(conn.handle, pkt.bytes());
        }
    }.serveOne, .{ &rt, listen_sock.handle });

    const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
    defer rt.netClose(client.handle);
    try rt.netSendAll(client.handle, "fairness-ok");
    var rbuf: [32]u8 = undefined;
    const rn = try rt.netRead(client.handle, &rbuf);
    try testing.expectEqualStrings("fairness-ok", rbuf[0..rn]);
    try server_echo.await();

    try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(10), .clock = .awake } });
    stop.store(true, .release);
    rt.futexWake(&turn.raw, 2);
    try g.await(io);
    try testing.expect(pings.load(.monotonic) > 0);
}

test "std.zest.Uring: PBUF_RING ProvidedPacket TCP echo (incremental, cross-worker, EOF, non-inc, fallback)" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    const Modes = struct {
        fn runMode(enable_pbuf: bool, force_non_inc: bool, workers: usize) !void {
            var rt: Uring = undefined;
            try initTestUring(&rt, testing.allocator, .{
                .thread_limit = workers,
                .default_stack_class = .small_4k,
                .log2_ring_entries = 8,
                .enable_pbuf_ring = enable_pbuf,
                .force_non_incremental_pbuf = force_non_inc,
            });
            defer rt.deinit();
            const io = rt.io();

            const st0 = rt.stats();
            if (!enable_pbuf) {
                try testing.expectEqual(Uring.PbufMode.fallback_recv, st0.pbuf_mode);
            } else if (force_non_inc) {
                try testing.expectEqual(Uring.PbufMode.non_incremental, st0.pbuf_mode);
            }

            const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
            const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true });
            defer rt.netClose(listen_sock.handle);

            const num_conns: usize = 16;
            const msgs_per_conn: usize = 8;

            const Echo = struct {
                fn handleConn(u: *Uring, fd: std.Io.net.Socket.Handle) void {
                    defer u.netClose(fd);
                    while (true) {
                        var pkt = u.netRecvProvided(fd) catch return;
                        defer pkt.release();
                        if (pkt.isEmpty()) return; // Clean EOF!
                        // Copy briefly & yield once to encourage cross-worker release on multi-worker pools!
                        var tmp: [64]u8 = undefined;
                        const n = @min(pkt.len(), tmp.len);
                        @memcpy(tmp[0..n], pkt.bytes()[0..n]);
                        u.yield();
                        u.netSendAll(fd, tmp[0..n]) catch return;
                    }
                }

                fn acceptLoop(u: *Uring, lfd: std.Io.net.Socket.Handle, count: usize, conn_class: StackClass) !void {
                    var g: std.Io.Group = .init;
                    defer g.cancel(u.io());
                    for (0..count) |_| {
                        const c = try u.netAccept(lfd);
                        try u.spawnGroupSized(&g, conn_class, handleConn, .{ u, c.handle });
                    }
                    try g.await(u.io());
                }

                fn clientTask(u: *Uring, addr: std.Io.net.IpAddress, cid: usize) !void {
                    const sock = try u.netConnectIp(&addr, .{ .mode = .stream });
                    defer u.netClose(sock.handle);
                    var send_buf: [32]u8 = undefined;
                    var recv_buf: [32]u8 = undefined;
                    for (0..msgs_per_conn) |m| {
                        const msg = std.fmt.bufPrint(&send_buf, "c{d}-m{d}-hello!", .{ cid, m }) catch unreachable;
                        try u.netSendAll(sock.handle, msg);
                        var got: usize = 0;
                        while (got < msg.len) {
                            const n = try u.netRead(sock.handle, recv_buf[got..msg.len]);
                            if (n == 0) return error.UnexpectedEof;
                            got += n;
                        }
                        try testing.expectEqualStrings(msg, recv_buf[0..msg.len]);
                    }
                    // Half-close write to verify clean EOF delivery on server.
                    try u.netShutdown(sock.handle, .send);
                }
            };

            // PBUF_RING modes run zero-alloc on tight 8 KiB `.small_4k` stacks even in Debug!
            // Fallback mode calls `testing.allocator` (`SafeAllocator.captureCurrentStackTrace`),
            // which requires extra Debug unwind stack frames.
            const conn_class: StackClass = if (enable_pbuf) .small_4k else .xl_64k;
            var srv = try rt.spawnSized(.medium_8k, Echo.acceptLoop, .{ &rt, listen_sock.handle, num_conns, conn_class });

            var cg: std.Io.Group = .init;
            defer cg.cancel(io);
            for (0..num_conns) |cid| {
                try rt.spawnGroupSized(&cg, .medium_8k, struct {
                    fn run(u: *Uring, addr: std.Io.net.IpAddress, id: usize) void {
                        Echo.clientTask(u, addr, id) catch |err| @panic(@errorName(err));
                    }
                }.run, .{ &rt, listen_sock.address, cid });
            }
            try cg.await(io);
            try srv.await();

            const st1 = rt.stats();
            if (enable_pbuf) {
                try testing.expect(st1.pbuf_packets_served >= num_conns * msgs_per_conn);
                try testing.expectEqual(st1.pbuf_packets_served, st1.pbuf_packets_returned);
            }
        }
    };

    // 1. Default incremental PBUF_RING (Linux 6.12+) across 4 workers (cross-worker release!)
    try Modes.runMode(true, false, 3);
    // 2. Non-incremental PBUF_RING (Linux 5.19–6.11 compatibility path) across 2 workers
    try Modes.runMode(true, true, 1);
    // 3. Regular RECV fallback (pre-5.19 compatibility path)
    try Modes.runMode(false, false, 1);
}

test "std.zest.Uring: uring.io() adapter parity with TaskGroup, Future, Channel, AsyncMutex, selectFirst" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 3,
        .default_stack_class = .xl_64k,
        .log2_ring_entries = 8,
    });
    defer rt.deinit();
    const io = rt.io();

    const Pipeline = struct {
        fn addLocked(v: *u64, delta: u64) void {
            v.* += delta;
        }
        fn readLocked(v: *u64) u64 {
            return v.*;
        }
        fn producer(inner_io: std.Io, ch: *std.zest.Channel(u32), rem: *std.atomic.Value(u32), id: u32) std.Io.Cancelable!void {
            defer if (rem.fetchSub(1, .acq_rel) == 1) ch.close(inner_io);
            ch.putOne(inner_io, id) catch |err| switch (err) {
                error.Closed => return,
                error.Canceled => return error.Canceled,
            };
        }
        fn consumer(inner_io: std.Io, ch: *std.zest.Channel(u32), mu: *std.zest.AsyncMutex(u64)) std.Io.Cancelable!void {
            while (true) {
                const item = ch.getOne(inner_io) catch |err| switch (err) {
                    error.Closed => return,
                    error.Canceled => return error.Canceled,
                };
                try mu.withLock(inner_io, addLocked, @as(u64, item));
            }
        }
        fn fastArm(inner_io: std.Io) std.Io.Cancelable!u32 {
            try inner_io.sleep(.fromMilliseconds(2), .awake);
            return 77;
        }
        fn slowArm(inner_io: std.Io, canceled: *std.atomic.Value(u32)) std.Io.Cancelable!u32 {
            inner_io.sleep(.fromSeconds(10), .awake) catch |err| switch (err) {
                error.Canceled => {
                    canceled.store(1, .release);
                    return error.Canceled;
                },
            };
            return 999;
        }
    };

    var ch_buf: [4]u32 = undefined;
    var ch = std.zest.Channel(u32).init(&ch_buf);
    var mu = std.zest.AsyncMutex(u64).init(0);
    var rem: std.atomic.Value(u32) = .init(32);

    var group = std.zest.TaskGroup.init();
    defer group.cancel(io);
    var id: u32 = 1;
    while (id <= 32) : (id += 1) {
        try group.concurrent(io, Pipeline.producer, .{ io, &ch, &rem, id });
    }
    for (0..4) |_| {
        try group.concurrent(io, Pipeline.consumer, .{ io, &ch, &mu });
    }
    try group.await(io);

    // Sum 1..32 = 528.
    try testing.expectEqual(@as(u64, 528), try mu.withLock(io, Pipeline.readLocked, {}));

    // Verify `selectFirst` cancels slow arm cleanly.
    var slow_canceled: std.atomic.Value(u32) = .init(0);
    const race = try std.zest.selectFirst(io, .{
        .fast = .{ Pipeline.fastArm, .{io} },
        .slow = .{ Pipeline.slowArm, .{ io, &slow_canceled } },
    });
    switch (race) {
        .fast => |r| try testing.expectEqual(@as(u32, 77), try r),
        .slow => return error.TestUnexpectedResult,
    }
    try testing.expectEqual(@as(u32, 1), slow_canceled.load(.acquire));

    // Verify `std.zest.Future` and cancel protection + `recancel`.
    var fut = try std.zest.concurrent(io, struct {
        fn work(inner_io: std.Io) std.Io.Cancelable!u32 {
            {
                const prev = inner_io.swapCancelProtection(.blocked);
                defer _ = inner_io.swapCancelProtection(prev);
                try inner_io.sleep(.fromMilliseconds(5), .awake);
            }
            inner_io.checkCancel() catch |err| switch (err) {
                error.Canceled => {
                    try inner_io.checkCancel(); // one-shot
                    inner_io.recancel();
                    inner_io.checkCancel() catch return 42;
                    return 0;
                },
            };
            return 0;
        }
    }.work, .{io});
    try io.sleep(.fromMilliseconds(1), .awake);
    try testing.expectEqual(@as(u32, 42), try fut.cancel(io));
}

test "std.zest.Uring: PBUF_RING incremental multi-packet packing verifies offset > 0 on Linux 6.12+" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 0, // single worker so all packets hit worker 0's PBUF_RING
        .default_stack_class = .small_4k,
        .log2_ring_entries = 6,
    });
    defer rt.deinit();

    if (rt.stats().pbuf_mode != .incremental) return error.SkipZigTest;

    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true });
    defer rt.netClose(listen_sock.handle);

    const Harness = struct {
        fn receiver(u: *Uring, lfd: std.Io.net.Socket.Handle) !bool {
            const conn = try u.netAccept(lfd);
            defer u.netClose(conn.handle);

            // Receive two small messages while keeping packet 1 live so the kernel
            // packs packet 2 into the same 4 KiB buffer at offset > 0!
            var p1 = try u.netRecvProvided(conn.handle);
            defer p1.release();
            try testing.expectEqualStrings("pkt-one!", p1.bytes());
            try u.netSendAll(conn.handle, "ack1");

            var p2 = try u.netRecvProvided(conn.handle);
            defer p2.release();
            try testing.expectEqualStrings("pkt-two!", p2.bytes());
            try u.netSendAll(conn.handle, "ack2");

            const packed_same_buf = (p1.handle.bid == p2.handle.bid) and (p2.handle.offset == p1.len());
            return packed_same_buf or p1.hasMore();
        }
    };

    var srv = try rt.spawnSized(.medium_8k, Harness.receiver, .{ &rt, listen_sock.handle });
    const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
    defer rt.netClose(client.handle);

    try rt.netSendAll(client.handle, "pkt-one!");
    var ack: [4]u8 = undefined;
    _ = try rt.netRead(client.handle, &ack);
    try testing.expectEqualStrings("ack1", &ack);

    try rt.netSendAll(client.handle, "pkt-two!");
    _ = try rt.netRead(client.handle, &ack);
    try testing.expectEqualStrings("ack2", &ack);

    const saw_incremental = try srv.await();
    try testing.expect(saw_incremental);
}

test "std.zest.Uring: high-churn 640-fiber runq overflow, global spill, and heap Group teardown" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 3,
        .default_stack_class = .small_4k,
        .log2_ring_entries = 8,
    });
    defer rt.deinit();
    const io = rt.io();

    // 1. Spawn 640 fibers (> 512 runq_len) to exercise `pushLocalSlow` + `popGlobal` + stealing.
    const total_tasks: u32 = 640;
    var sum: std.atomic.Value(u64) = .init(0);
    const HeapGroup = struct {
        fn add(acc: *std.atomic.Value(u64), v: u64) void {
            _ = acc.fetchAdd(v, .acq_rel);
        }
    };

    // Allocate `Io.Group` on the heap and destroy immediately after `await` to stress
    // the `.draining` sentinel + shard-futex `GroupMutex` UAF protection!
    const heap_g = try testing.allocator.create(std.Io.Group);
    heap_g.* = .init;
    var i: u32 = 1;
    while (i <= total_tasks) : (i += 1) {
        try rt.spawnGroupSized(heap_g, .small_4k, HeapGroup.add, .{ &sum, @as(u64, i) });
    }
    try heap_g.await(io);
    testing.allocator.destroy(heap_g);

    const expected: u64 = (@as(u64, total_tasks) * (@as(u64, total_tasks) + 1)) / 2;
    try testing.expectEqual(expected, sum.load(.acquire));

    // 2. Multi-CQE cold-start spawn barrier on a fresh 2-worker runtime using 2 TCP sockets
    // (both RECV SQEs queued on Worker 0's ring before writing 1 byte to each so both CQEs
    // arrive together in one `idle()` batch and MUST lazily spawn Worker 1 for the 2-way barrier!).
    {
        var rt2: Uring = undefined;
        try initTestUring(&rt2, testing.allocator, .{
            .thread_limit = 1,
            .default_stack_class = .medium_8k,
            .log2_ring_entries = 6,
        });
        defer rt2.deinit();
        const io2 = rt2.io();

        const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
        const lfd = try rt2.netListenIp(&bind_addr, .{ .reuse_address = true, .kernel_backlog = 8 });
        defer rt2.netClose(lfd.handle);

        var cs: [2]std.Io.net.Socket = undefined;
        var ss: [2]std.Io.net.Socket = undefined;
        for (0..2) |k| {
            var acc = try rt2.spawnSized(.medium_8k, Uring.netAccept, .{ &rt2, lfd.handle });
            cs[k] = try rt2.netConnectIp(&lfd.address, .{ .mode = .stream });
            ss[k] = try acc.await();
        }
        defer for (0..2) |k| {
            rt2.netClose(cs[k].handle);
            rt2.netClose(ss[k].handle);
        };

        const cfds = [2]std.Io.net.Socket.Handle{ cs[0].handle, cs[1].handle };
        var armed: std.atomic.Value(u32) = .init(0);
        var arrived: std.atomic.Value(u32) = .init(0);
        const TwoBarrier = struct {
            fn run(u: *Uring, sfd: std.Io.net.Socket.Handle, c: *const [2]std.Io.net.Socket.Handle, arm: *std.atomic.Value(u32), a: *std.atomic.Value(u32)) void {
                if (arm.fetchAdd(1, .acq_rel) == 1) {
                    const b = "x";
                    _ = linux.write(c[0], b.ptr, 1);
                    _ = linux.write(c[1], b.ptr, 1);
                }
                var rbuf: [4]u8 = undefined;
                _ = u.netRead(sfd, &rbuf) catch unreachable;
                _ = a.fetchAdd(1, .acq_rel);
                while (a.load(.acquire) < 2) std.atomic.spinLoopHint();
            }
        };
        var g2: std.Io.Group = .init;
        defer g2.cancel(io2);
        try rt2.spawnGroupSized(&g2, .medium_8k, TwoBarrier.run, .{ &rt2, ss[0].handle, &cfds, &armed, &arrived });
        try rt2.spawnGroupSized(&g2, .medium_8k, TwoBarrier.run, .{ &rt2, ss[1].handle, &cfds, &armed, &arrived });
        try g2.await(io2);
        try testing.expectEqual(@as(u32, 2), arrived.load(.acquire));
    }
}

test "std.zest.Uring: Defect #1+#2 work-conservation multi-worker spin barrier (warm spinning peer & cold-start displacement)" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    // 1. Multi-CQE wake on Worker 0 while Worker 1 is warm & spinning in `idle_spin_iters`
    // (`parked_threads == 0`) — proves CQE-woken fibers beyond `first_ready` are published
    // to stealable `runq`/`runnext` rather than stranded in an unstealable private FIFO!
    for (0..10) |_| {
        var rt: Uring = undefined;
        try initTestUring(&rt, testing.allocator, .{
            .thread_limit = 1,
            .default_stack_class = .medium_8k,
            .log2_ring_entries = 4,
            .enable_pbuf_ring = false,
        });
        defer rt.deinit();
        const io = rt.io();

        const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
        const lfd = try rt.netListenIp(&bind_addr, .{ .reuse_address = true, .kernel_backlog = 8 });
        defer rt.netClose(lfd.handle);

        var cs: [2]std.Io.net.Socket = undefined;
        var ss: [2]std.Io.net.Socket = undefined;
        for (0..2) |k| {
            var acc = try rt.spawnSized(.medium_8k, Uring.netAccept, .{ &rt, lfd.handle });
            cs[k] = try rt.netConnectIp(&lfd.address, .{ .mode = .stream });
            ss[k] = try acc.await();
        }
        defer for (0..2) |k| {
            rt.netClose(cs[k].handle);
            rt.netClose(ss[k].handle);
        };

        const cfds = [2]std.Io.net.Socket.Handle{ cs[0].handle, cs[1].handle };
        var holding: std.atomic.Value(u32) = .init(0);
        var rel: std.atomic.Value(bool) = .init(false);
        var armed: std.atomic.Value(u32) = .init(0);
        var arrived: std.atomic.Value(u32) = .init(0);

        const W = struct {
            fn hold(h: *std.atomic.Value(u32), r: *std.atomic.Value(bool)) void {
                _ = h.fetchAdd(1, .acq_rel);
                while (!r.load(.acquire)) std.atomic.spinLoopHint();
            }
            fn reader(u: *Uring, sfd: std.Io.net.Socket.Handle, c: *const [2]std.Io.net.Socket.Handle, arm: *std.atomic.Value(u32), r: *std.atomic.Value(bool), arr: *std.atomic.Value(u32)) void {
                if (arm.fetchAdd(1, .acq_rel) == 1) {
                    // Release Worker 1 IMMEDIATELY (no sleep!) so Worker 1 enters `idle_spin_iters`
                    // with `parked_threads == 0` right as Worker 0 reaps BOTH CQEs!
                    r.store(true, .release);
                    const b = "x";
                    _ = linux.write(c[0], b.ptr, 1);
                    _ = linux.write(c[1], b.ptr, 1);
                }
                var rbuf: [4]u8 = undefined;
                _ = u.netRead(sfd, &rbuf) catch unreachable;
                _ = arr.fetchAdd(1, .acq_rel);
                while (arr.load(.acquire) < 2) std.atomic.spinLoopHint();
            }
        };

        var hg: std.Io.Group = .init;
        defer hg.cancel(io);
        try rt.spawnGroupSized(&hg, .small_4k, W.hold, .{ &holding, &rel });
        while (holding.load(.acquire) < 1) std.atomic.spinLoopHint();

        var rg: std.Io.Group = .init;
        defer rg.cancel(io);
        try rt.spawnGroupSized(&rg, .medium_8k, W.reader, .{ &rt, ss[0].handle, &cfds, &armed, &rel, &arrived });
        try rt.spawnGroupSized(&rg, .medium_8k, W.reader, .{ &rt, ss[1].handle, &cfds, &armed, &rel, &arrived });
        try rg.await(io);
        try hg.await(io);
        try testing.expectEqual(@as(u32, 2), arrived.load(.acquire));
    }

    // 2. Cold-start displacement with `active_workers = 2 < max_workers = 4` and 1 parked peer:
    // Warm up exactly 2 workers, let Worker 1 park, then rapidly spawn 3 spin-barrier fibers
    // from Worker 0 so `prev_raw != 0` displacement must BOTH wake Worker 1 AND spawn Worker 2!
    {
        var rt: Uring = undefined;
        try initTestUring(&rt, testing.allocator, .{
            .thread_limit = 3, // max_workers = 4
            .default_stack_class = .medium_8k,
            .log2_ring_entries = 4,
            .enable_pbuf_ring = false,
        });
        defer rt.deinit();
        const io = rt.io();

        // Warm up exactly 2 workers (Worker 0 + Worker 1).
        {
            var warm: std.atomic.Value(u32) = .init(0);
            const W2 = struct {
                fn run(a: *std.atomic.Value(u32)) void {
                    _ = a.fetchAdd(1, .acq_rel);
                    while (a.load(.acquire) < 2) std.atomic.spinLoopHint();
                }
            };
            var wg: std.Io.Group = .init;
            try rt.spawnGroupSized(&wg, .small_4k, W2.run, .{&warm});
            try rt.spawnGroupSized(&wg, .small_4k, W2.run, .{&warm});
            try wg.await(io);
        }
        // Let Worker 1 park (`parked_threads == 1`, `active_workers == 2 < 4`).
        try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(10), .clock = .awake } });

        var arrived: std.atomic.Value(u32) = .init(0);
        const Spin3 = struct {
            fn run(a: *std.atomic.Value(u32)) void {
                _ = a.fetchAdd(1, .acq_rel);
                while (a.load(.acquire) < 3) std.atomic.spinLoopHint();
            }
        };
        var g3: std.Io.Group = .init;
        defer g3.cancel(io);
        try rt.spawnGroupSized(&g3, .small_4k, Spin3.run, .{&arrived});
        try rt.spawnGroupSized(&g3, .small_4k, Spin3.run, .{&arrived});
        try rt.spawnGroupSized(&g3, .small_4k, Spin3.run, .{&arrived});
        try g3.await(io);
        try testing.expectEqual(@as(u32, 3), arrived.load(.acquire));
    }
}

test "std.zest.Uring: Defect #4 over-aligned align(4096) Args and Result on small_4k with guard_pages" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 1,
        .default_stack_class = .small_4k,
        .guard_pages = true,
        .log2_ring_entries = 6,
    });
    defer rt.deinit();

    const PageAligned = struct {
        val: u64 align(4096),
    };

    const Work = struct {
        fn transform(in: PageAligned) PageAligned {
            return .{ .val = in.val * 7 + 3 };
        }
        fn voidTask(in: PageAligned, out: *std.atomic.Value(u64)) void {
            out.store(in.val + 11, .release);
        }
    };

    var h = try rt.spawnSized(.small_4k, Work.transform, .{PageAligned{ .val = 6 }});
    const res = h.await();
    try testing.expectEqual(@as(u64, 45), res.val);

    var out_val: std.atomic.Value(u64) = .init(0);
    var g: std.Io.Group = .init;
    try rt.spawnGroupSized(&g, .small_4k, Work.voidTask, .{ PageAligned{ .val = 31 }, &out_val });
    try g.await(rt.io());
    try testing.expectEqual(@as(u64, 42), out_val.load(.acquire));
}

test "std.zest.Uring: Defect #9 operateOp net_read empty leading slice and net_write splat==0 and splat==3" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = undefined;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 1,
        .default_stack_class = .large_16k,
        .log2_ring_entries = 6,
    });
    defer rt.deinit();
    const io = rt.io();

    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true });
    defer rt.netClose(listen_sock.handle);

    var srv = try rt.spawnSized(.large_16k, struct {
        fn run(u: *Uring, inner_io: std.Io, lfd: std.Io.net.Socket.Handle) !void {
            const conn = try u.netAccept(lfd);
            defer u.netClose(conn.handle);

            // 1. `net_write` with `splat == 0` MUST write ONLY data[0] ("AB") and NOT data[1] ("BAD!")!
            const data_splat0 = [_][]const u8{ "AB", "BAD!" };
            const w0 = try inner_io.operate(.{ .net_write = .{
                .socket_handle = conn.handle,
                .header = &.{},
                .data = &data_splat0,
                .splat = 0,
                .control = &.{},
            } });
            try testing.expectEqual(@as(usize, 2), try w0.net_write);

            // 2. `net_write` with `splat == 3` MUST repeat the last slice ("XY") 3 times -> "XYXYXY"!
            const data_splat3 = [_][]const u8{"XY"};
            var sent: usize = 0;
            while (sent < 6) {
                const w3 = try inner_io.operate(.{ .net_write = .{
                    .socket_handle = conn.handle,
                    .header = &.{},
                    .data = &data_splat3,
                    .splat = 3,
                    .control = &.{},
                } });
                const n = try w3.net_write;
                try testing.expect(n > 0);
                sent += n;
                // Only one call needed if full splat fit in scratch buffer!
                if (sent == 6) break;
            }
            try testing.expectEqual(@as(usize, 6), sent);
        }
    }.run, .{ &rt, io, listen_sock.handle });

    const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
    defer rt.netClose(client.handle);

    // Receive using `operate(.net_read)` with an EMPTY leading slice `data[0]`!
    // Must skip `data[0]` and read into `data[1]` without returning spurious 0 (EOF)!
    var empty_buf: [0]u8 = .{};
    var real_buf: [16]u8 = @splat(0);
    var total: usize = 0;
    while (total < 8) {
        var iov = [_][]u8{ &empty_buf, real_buf[total..] };
        const r = try io.operate(.{ .net_read = .{
            .socket_handle = client.handle,
            .data = &iov,
            .control = &.{},
        } });
        const rr = try r.net_read;
        try testing.expect(rr.data_len > 0);
        total += rr.data_len;
    }
    try testing.expectEqualStrings("ABXYXYXY", real_buf[0..8]);
    try srv.await();
}

test "std.zest.Uring: TaskHandle defer cancel() is idempotent after await() (Neon R2 #1)" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = .uninit;
    try initTestUring(&rt, testing.allocator, .{ .thread_limit = 2, .default_stack_class = .small_8k });
    defer rt.deinit();

    const Helpers = struct {
        fn compute(x: u64) u64 {
            return x * 3 + 7;
        }
        fn runWithDeferCancel(r: *Uring, x: u64) !u64 {
            var h = try r.spawn(compute, .{x});
            defer _ = h.cancel();
            const v = h.await();
            // Explicitly calling cancel() again after await() must return the cached
            // result without asserting or corrupting slot 0.
            try testing.expectEqual(v, h.cancel());
            return v;
        }
    };

    const out = try Helpers.runWithDeferCancel(&rt, 13);
    try testing.expectEqual(@as(u64, 46), out);

    // Also verify early-return path where only `defer h.cancel()` runs (never awaited).
    var h2 = try rt.spawn(struct {
        fn slow(r: *Uring) std.Io.Cancelable!u64 {
            try r.sleep(.{ .duration = .{ .raw = .fromSeconds(5), .clock = .awake } });
            return 999;
        }
    }.slow, .{&rt});
    const canceled = h2.cancel();
    try testing.expectError(error.Canceled, canceled);
    // Repeated cancel() after cancel() also returns cached error.Canceled cleanly.
    try testing.expectError(error.Canceled, h2.cancel());
}

test "std.zest.Uring: RecvStream multishot keep-alive echo, pipelined >2 overflow queue, and clean null EOF" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = .uninit;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 3,
        .default_stack_class = .small_8k,
        .log2_ring_entries = 8,
        .enable_pbuf_ring = true,
        .eager_workers = true,
    });
    defer rt.deinit();
    const io = rt.io();

    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true, .kernel_backlog = 32 });
    defer rt.netClose(listen_sock.handle);

    // 1. Multi-connection keep-alive echo + clean null EOF across 4 workers.
    const num_conns: usize = 8;
    const msgs_per_conn: usize = 6;
    const Echo = struct {
        fn handleConn(u: *Uring, fd: std.Io.net.Socket.Handle) void {
            defer u.netClose(fd);
            var rx = u.netRecvStream(fd);
            defer rx.deinit();
            while (true) {
                var pkt = (rx.next() catch return) orelse return; // null == clean EOF
                var tmp: [64]u8 = undefined;
                const n = @min(pkt.len(), tmp.len);
                @memcpy(tmp[0..n], pkt.bytes()[0..n]);
                pkt.release();
                u.netSendAll(fd, tmp[0..n]) catch return;
            }
        }
        fn acceptLoop(u: *Uring, lfd: std.Io.net.Socket.Handle, count: usize) !void {
            var g: std.Io.Group = .init;
            defer g.cancel(u.io());
            for (0..count) |_| {
                const c = try u.netAccept(lfd);
                try u.spawnGroupSized(&g, .small_8k, handleConn, .{ u, c.handle });
            }
            try g.await(u.io());
        }
        fn clientTask(u: *Uring, addr: std.Io.net.IpAddress, cid: usize) !void {
            const sock = try u.netConnectIp(&addr, .{ .mode = .stream });
            defer u.netClose(sock.handle);
            var send_buf: [32]u8 = undefined;
            var recv_buf: [32]u8 = undefined;
            for (0..msgs_per_conn) |m| {
                const msg = std.fmt.bufPrint(&send_buf, "ms-{d}-{d}!", .{ cid, m }) catch unreachable;
                try u.netSendAll(sock.handle, msg);
                var got: usize = 0;
                while (got < msg.len) {
                    const n = try u.netRead(sock.handle, recv_buf[got..msg.len]);
                    if (n == 0) return error.UnexpectedEof;
                    got += n;
                }
                try testing.expectEqualStrings(msg, recv_buf[0..msg.len]);
            }
            try u.netShutdown(sock.handle, .send);
        }
    };

    var srv = try rt.spawnSized(.medium_8k, Echo.acceptLoop, .{ &rt, listen_sock.handle, num_conns });
    var cg: std.Io.Group = .init;
    defer cg.cancel(io);
    for (0..num_conns) |cid| {
        try rt.spawnGroupSized(&cg, .medium_8k, struct {
            fn run(u: *Uring, addr: std.Io.net.IpAddress, id: usize) void {
                Echo.clientTask(u, addr, id) catch |err| @panic(@errorName(err));
            }
        }.run, .{ &rt, listen_sock.address, cid });
    }
    try cg.await(io);
    try srv.await();

    // 2. Pipelined burst (>2 unread CQEs) exercising `RecvStreamOverflow` FIFO + EOF.
    {
        var acc = try rt.spawnSized(.medium_8k, Uring.netAccept, .{ &rt, listen_sock.handle });
        const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
        defer rt.netClose(client.handle);
        const server = try acc.await();
        defer rt.netClose(server.handle);

        var gate: std.atomic.Value(u32) = .init(0);
        var reader = try rt.spawnSized(.large_16k, struct {
            fn run(u: *Uring, sfd: std.Io.net.Socket.Handle, g: *std.atomic.Value(u32)) !usize {
                var rx = u.netRecvStream(sfd);
                defer rx.deinit();
                // Receive first priming chunk so multishot SQE is armed!
                var first = (try rx.next()) orelse return error.UnexpectedEof;
                var total: usize = first.len();
                first.release();
                // Wait while client sends 6 separate bursts (triggering >2 CQE overflow!).
                while (g.load(.acquire) == 0) {
                    try u.sleep(.{ .duration = .{ .raw = .fromMilliseconds(1), .clock = .awake } });
                }
                while (try rx.next()) |raw_pkt| {
                    var pkt = raw_pkt;
                    defer pkt.release();
                    total += pkt.len();
                }
                return total;
            }
        }.run, .{ &rt, server.handle, &gate });

        try rt.netSendAll(client.handle, "prime");
        for (0..6) |_| {
            try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(2), .clock = .awake } });
            try rt.netSendAll(client.handle, "0123456789");
        }
        try rt.netShutdown(client.handle, .send);
        try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(5), .clock = .awake } });
        gate.store(1, .release);

        const got_total = try reader.await();
        try testing.expectEqual(@as(usize, 5 + 6 * 10), got_total);
    }

    const st = rt.stats();
    try testing.expect(st.pbuf_packets_served >= num_conns * msgs_per_conn);
    try testing.expectEqual(st.pbuf_packets_served, st.pbuf_packets_returned);
}

test "std.zest.Uring: RecvStream early deinit cancels armed multishot SQE (same-worker and cross-worker)" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    const Runner = struct {
        fn run(workers: usize) !void {
            var rt: Uring = .uninit;
            try initTestUring(&rt, testing.allocator, .{
                .thread_limit = workers,
                .default_stack_class = .medium_8k,
                .log2_ring_entries = 6,
                .enable_pbuf_ring = true,
                .eager_workers = (workers > 0),
            });
            defer rt.deinit();

            const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
            const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true });
            defer rt.netClose(listen_sock.handle);

            for (0..4) |_| {
                var acc = try rt.spawnSized(.medium_8k, Uring.netAccept, .{ &rt, listen_sock.handle });
                const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
                defer rt.netClose(client.handle);
                const server = try acc.await();
                defer rt.netClose(server.handle);

                var task = try rt.spawnSized(.medium_8k, struct {
                    fn serveEarlyExit(u: *Uring, sfd: std.Io.net.Socket.Handle) !void {
                        var rx = u.netRecvStream(sfd);
                        defer rx.deinit();
                        // Receive 1 packet -> multishot SQE stays armed (`IORING_CQE_F_MORE`)!
                        var pkt = (try rx.next()) orelse return error.UnexpectedEof;
                        try testing.expectEqualStrings("hello", pkt.bytes());
                        pkt.release();
                        // Yield several times to encourage cross-worker migration before `defer rx.deinit()`.
                        for (0..8) |_| u.yield();
                        // Return early while client STILL holds socket open -> `rx.deinit()` MUST cancel!
                    }
                }.serveEarlyExit, .{ &rt, server.handle });

                try rt.netSendAll(client.handle, "hello");
                try task.await();
            }

            const st = rt.stats();
            try testing.expectEqual(st.pbuf_packets_served, st.pbuf_packets_returned);
        }
    };

    // Same-worker cancel (`thread_limit = 0`).
    try Runner.run(0);
    // Cross-worker `MSG_RING` cancel (`thread_limit = 3`).
    try Runner.run(3);
}

test "std.zest.Uring: RecvStream cancellation wakes fiber parked in rx.next() cleanly" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = .uninit;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 3,
        .default_stack_class = .medium_8k,
        .log2_ring_entries = 6,
        .enable_pbuf_ring = true,
        .eager_workers = true,
    });
    defer rt.deinit();
    const io = rt.io();

    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true });
    defer rt.netClose(listen_sock.handle);

    // 1. Direct `TaskHandle.cancel()` while parked inside `rx.next()`.
    {
        var acc = try rt.spawnSized(.medium_8k, Uring.netAccept, .{ &rt, listen_sock.handle });
        const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
        defer rt.netClose(client.handle);
        const server = try acc.await();
        defer rt.netClose(server.handle);

        var parked = try rt.spawnSized(.medium_8k, struct {
            fn waitRecv(u: *Uring, sfd: std.Io.net.Socket.Handle) !void {
                var rx = u.netRecvStream(sfd);
                defer rx.deinit();
                if (try rx.next()) |raw_pkt| {
                    var pkt = raw_pkt;
                    pkt.release();
                }
            }
        }.waitRecv, .{ &rt, server.handle });

        // Give the fiber time to arm multishot RECV and park in `rx.next()`.
        try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(5), .clock = .awake } });
        const res = parked.cancel();
        try testing.expectError(error.Canceled, res);
    }

    // 2. `std.zest.selectFirst` race cancelling a parked `rx.next()` arm.
    {
        var acc = try rt.spawnSized(.medium_8k, Uring.netAccept, .{ &rt, listen_sock.handle });
        const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
        defer rt.netClose(client.handle);
        const server = try acc.await();
        defer rt.netClose(server.handle);

        var saw_cancel: std.atomic.Value(u32) = .init(0);
        const Arms = struct {
            fn fastTimer(inner_io: std.Io) std.Io.Cancelable!u32 {
                try inner_io.sleep(.fromMilliseconds(5), .awake);
                return 99;
            }
            fn slowRecv(u: *Uring, sfd: std.Io.net.Socket.Handle, flag: *std.atomic.Value(u32)) std.Io.Cancelable!u32 {
                var rx = u.netRecvStream(sfd);
                defer rx.deinit();
                _ = rx.next() catch |err| switch (err) {
                    error.Canceled => {
                        flag.store(1, .release);
                        return error.Canceled;
                    },
                    else => return 0,
                };
                return 1;
            }
        };

        const winner = try std.zest.selectFirst(io, .{
            .timer = .{ Arms.fastTimer, .{io} },
            .recv = .{ Arms.slowRecv, .{ &rt, server.handle, &saw_cancel } },
        });
        switch (winner) {
            .timer => |r| try testing.expectEqual(@as(u32, 99), try r),
            .recv => return error.TestUnexpectedResult,
        }
        try testing.expectEqual(@as(u32, 1), saw_cancel.load(.acquire));
    }

    const st = rt.stats();
    try testing.expectEqual(st.pbuf_packets_served, st.pbuf_packets_returned);
}

test "std.zest.Uring: optimistic sendSingle EAGAIN fallback to IORING_OP_SEND preserves byte integrity" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = .uninit;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 1,
        .default_stack_class = .medium_8k,
        .log2_ring_entries = 6,
    });
    defer rt.deinit();

    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true });
    defer rt.netClose(listen_sock.handle);

    var acc = try rt.spawnSized(.medium_8k, Uring.netAccept, .{ &rt, listen_sock.handle });
    const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
    defer rt.netClose(client.handle);
    const server = try acc.await();
    defer rt.netClose(server.handle);

    // Shrink socket buffers so a 512 KiB write is guaranteed to fill the kernel
    // send buffer, hit `EAGAIN` on optimistic `sendto(MSG_DONTWAIT)`, and fall
    // back seamlessly to `IORING_OP_SEND`.
    const small_buf: c_int = 16 * 1024;
    _ = linux.setsockopt(client.handle, linux.SOL.SOCKET, linux.SO.SNDBUF, std.mem.asBytes(&small_buf), @sizeOf(c_int));
    _ = linux.setsockopt(server.handle, linux.SOL.SOCKET, linux.SO.RCVBUF, std.mem.asBytes(&small_buf), @sizeOf(c_int));

    const payload_len: usize = 512 * 1024;
    const send_buf = try testing.allocator.alloc(u8, payload_len);
    defer testing.allocator.free(send_buf);
    for (send_buf, 0..) |*b, i| {
        b.* = @truncate((i *% 31 +% 17) ^ (i >> 8));
    }

    var writer = try rt.spawnSized(.medium_8k, struct {
        fn run(u: *Uring, fd: std.Io.net.Socket.Handle, data: []const u8) !void {
            try u.netSendAll(fd, data);
            try u.netShutdown(fd, .send);
        }
    }.run, .{ &rt, client.handle, send_buf });

    // Brief delay so writer fills SO_SNDBUF and enters `IORING_OP_SEND` fallback!
    try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(5), .clock = .awake } });

    const recv_buf = try testing.allocator.alloc(u8, payload_len);
    defer testing.allocator.free(recv_buf);
    var total: usize = 0;
    while (total < payload_len) {
        const n = try rt.netRead(server.handle, recv_buf[total..]);
        if (n == 0) break;
        total += n;
    }
    try writer.await();
    try testing.expectEqual(payload_len, total);
    try testing.expectEqualSlices(u8, send_buf, recv_buf);
}

test "std.zest.Uring: RecvStream concurrent next/cancel/deinit stress across 4 workers (R1 #1)" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = .uninit;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 3,
        .default_stack_class = .medium_8k,
        .log2_ring_entries = 8,
        .enable_pbuf_ring = true,
        .eager_workers = true,
    });
    defer rt.deinit();

    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true, .kernel_backlog = 32 });
    defer rt.netClose(listen_sock.handle);

    const Race = struct {
        fn reader(u: *Uring, sfd: std.Io.net.Socket.Handle) u32 {
            var rx = u.netRecvStream(sfd);
            defer rx.deinit();
            var got: u32 = 0;
            while (got < 4) : (got += 1) {
                var pkt = (rx.next() catch return got) orelse return got;
                pkt.release();
            }
            return got;
        }
        fn sender(u: *Uring, cfd: std.Io.net.Socket.Handle) void {
            for (0..4) |_| {
                u.netSendAll(cfd, "ping") catch return;
                u.yield();
            }
        }
    };

    for (0..24) |_| {
        var acc = try rt.spawnSized(.medium_8k, Uring.netAccept, .{ &rt, listen_sock.handle });
        const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
        defer rt.netClose(client.handle);
        const server = try acc.await();
        defer rt.netClose(server.handle);

        var r_h = try rt.spawnSized(.medium_8k, Race.reader, .{ &rt, server.handle });
        var s_h = try rt.spawnSized(.small_8k, Race.sender, .{ &rt, client.handle });
        // Race `TaskHandle.cancel()` directly against live multishot CQE arrivals!
        rt.yield();
        _ = r_h.cancel();
        s_h.await();
    }

    const st = rt.stats();
    try testing.expectEqual(st.pbuf_packets_served, st.pbuf_packets_returned);
}

test "std.zest.Uring: RecvStream rapid cross-worker early-deinit stack-reuse ABA stress (R1 #2)" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    var rt: Uring = .uninit;
    try initTestUring(&rt, testing.allocator, .{
        .thread_limit = 3,
        .default_stack_class = .medium_8k,
        .log2_ring_entries = 8,
        .enable_pbuf_ring = true,
        .eager_workers = true,
    });
    defer rt.deinit();

    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true, .kernel_backlog = 32 });
    defer rt.netClose(listen_sock.handle);

    var acc = try rt.spawnSized(.medium_8k, Uring.netAccept, .{ &rt, listen_sock.handle });
    const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
    defer rt.netClose(client.handle);
    const server = try acc.await();
    defer rt.netClose(server.handle);

    // Re-arm and early-deinit `RecvStream` at the EXACT same stack address 16 times
    // in a row while yielding across workers. Without migrating to `owner_worker`
    // before `ASYNC_CANCEL`, a stale `MSG_RING` cancel could spuriously cancel the
    // next iteration's freshly-armed `RecvStream`!
    var worker_task = try rt.spawnSized(.medium_8k, struct {
        fn loop(u: *Uring, sfd: std.Io.net.Socket.Handle) !void {
            for (0..16) |_| {
                var rx = u.netRecvStream(sfd);
                defer rx.deinit();
                var pkt = (try rx.next()) orelse return error.UnexpectedEof;
                try testing.expectEqualStrings("aba!", pkt.bytes());
                pkt.release();
                try u.netSendAll(sfd, "ok");
                for (0..4) |_| u.yield();
            }
        }
    }.loop, .{ &rt, server.handle });

    var ack: [2]u8 = undefined;
    for (0..16) |_| {
        try rt.netSendAll(client.handle, "aba!");
        var got: usize = 0;
        while (got < 2) {
            const n = try rt.netRead(client.handle, ack[got..]);
            if (n == 0) return error.UnexpectedEof;
            got += n;
        }
        try testing.expectEqualStrings("ok", &ack);
    }
    try worker_task.await();

    const st = rt.stats();
    try testing.expectEqual(st.pbuf_packets_served, st.pbuf_packets_returned);
}

test "std.zest.Uring: RecvStream overflow OOM recovers gracefully without panic or PBUF_RING leak (R1 #4)" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;

    // Wrap `testing.allocator` in a `FailingAllocator` whose limit we tighten
    // right after `Uring.init` + fiber spawn so ONLY `RecvStreamOverflow` alloc fails!
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = std.math.maxInt(usize) });

    var rt: Uring = .uninit;
    try initTestUring(&rt, failing.allocator(), .{
        .thread_limit = 0, // single worker for deterministic overflow
        .default_stack_class = .large_16k,
        .log2_ring_entries = 6,
        .enable_pbuf_ring = true,
    });
    defer rt.deinit();

    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{ .reuse_address = true });
    defer rt.netClose(listen_sock.handle);

    var acc = try rt.spawnSized(.large_16k, Uring.netAccept, .{ &rt, listen_sock.handle });
    const client = try rt.netConnectIp(&listen_sock.address, .{ .mode = .stream });
    defer rt.netClose(client.handle);
    const server = try acc.await();
    defer rt.netClose(server.handle);

    var gate: std.atomic.Value(u32) = .init(0);
    var reader = try rt.spawnSized(.large_16k, struct {
        fn run(u: *Uring, sfd: std.Io.net.Socket.Handle, g: *std.atomic.Value(u32)) !void {
            var rx = u.netRecvStream(sfd);
            defer rx.deinit();
            var first = (try rx.next()) orelse return error.UnexpectedEof;
            first.release();
            while (g.load(.acquire) == 0) {
                try u.sleep(.{ .duration = .{ .raw = .fromMilliseconds(1), .clock = .awake } });
            }
            // Drain the 2 inline ring slots; then the overflow OOM must surface `error.SystemResources`!
            while (true) {
                var pkt = (try rx.next()) orelse return;
                pkt.release();
            }
        }
    }.run, .{ &rt, server.handle, &gate });

    try rt.netSendAll(client.handle, "prime");
    try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(3), .clock = .awake } });

    // Arm OOM right before sending 5 distinct bursts (> 2-slot inline ring!).
    failing.fail_index = failing.alloc_index;

    for (0..5) |_| {
        try rt.netSendAll(client.handle, "overflow!!");
        try rt.sleep(.{ .duration = .{ .raw = .fromMilliseconds(2), .clock = .awake } });
    }
    gate.store(1, .release);

    const res = reader.await();
    try testing.expectError(error.SystemResources, res);

    // Restore allocator limit for clean teardown; verify 0 PBUF_RING leaks!
    failing.fail_index = std.math.maxInt(usize);
    const st = rt.stats();
    try testing.expectEqual(st.pbuf_packets_served, st.pbuf_packets_returned);
}
