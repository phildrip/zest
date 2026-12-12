//! Upstream Zig 0.17.1 in-process async runtime micro-benchmark suite.
//!
//! Uses `std.Io.Threaded` (`async_limit = .limited(3)`, `std.heap.smp_allocator`)
//! with raw `std.Io.Group`, `std.Io.Queue`, `std.Io.Mutex`, and `std.Io.Select`.

const std = @import("std");
const builtin = @import("builtin");

const fanout_batches: u64 = 50;
const fanout_tasks_per_batch: u64 = 1000;
const fanout_total_ops: u64 = fanout_batches * fanout_tasks_per_batch;

const ring_size: usize = 64;
const ring_chan_cap: usize = 16;
const ring_in_flight: u64 = 8;
const ring_hops_per_token: u64 = 25000;
const ring_total_ops: u64 = ring_in_flight * ring_hops_per_token;

const race_tasks: u64 = 64;
const race_rounds: u64 = 100;
const race_total_ops: u64 = race_tasks * race_rounds;

const Workload = enum {
    all,
    fanout_fanin,
    channel_ring,
    mutex_cancel_race,
};

noinline fn taskHash(batch: u64, idx: u64) u64 {
    var h: u64 = 0xcbf29ce484222325 ^ (batch *% 0x9e3779b97f4a7c15) ^ idx;
    var r: u64 = 0;
    while (r < 8) : (r += 1) {
        h = (h ^ (r +% idx)) *% 0x100000001b3;
    }
    return h;
}

fn fanoutWorker(batch: u64, idx: u64, acc: *std.atomic.Value(u64)) void {
    const h = taskHash(batch, idx);
    _ = acc.fetchAdd(h, .monotonic);
}

fn runFanoutFanin(io: std.Io) std.Io.Cancelable!u64 {
    var total_checksum: u64 = 0;
    var batch: u64 = 0;
    while (batch < fanout_batches) : (batch += 1) {
        var batch_acc: std.atomic.Value(u64) = .init(0);
        {
            var group: std.Io.Group = .init;
            defer group.cancel(io);
            var idx: u64 = 0;
            while (idx < fanout_tasks_per_batch) : (idx += 1) {
                group.async(io, fanoutWorker, .{ batch, idx, &batch_acc });
            }
            try group.await(io);
        }
        total_checksum +%= batch_acc.load(.acquire);
    }
    return total_checksum;
}

const RingToken = struct {
    remaining: u64 = 0,
    value: u64 = 0,
};

fn ringWorker(
    io: std.Io,
    node_id: usize,
    recv_count: u64,
    rx: *std.Io.Queue(RingToken),
    tx: *std.Io.Queue(RingToken),
    checksum: *std.atomic.Value(u64),
) std.Io.Cancelable!void {
    const id_u64: u64 = @intCast(node_id);
    var count: u64 = 0;
    while (count < recv_count) : (count += 1) {
        const tok = rx.getOne(io) catch |err| switch (err) {
            error.Closed => return,
            error.Canceled => return error.Canceled,
        };
        if (tok.remaining == 0) {
            _ = checksum.fetchAdd(tok.value, .monotonic);
        } else {
            const next_val = (tok.value ^ (id_u64 +% tok.remaining)) *% 0x100000001b3;
            tx.putOne(io, .{
                .remaining = tok.remaining - 1,
                .value = next_val,
            }) catch |err| switch (err) {
                error.Closed => return,
                error.Canceled => return error.Canceled,
            };
        }
    }
}

fn runChannelRing(io: std.Io) (std.Io.ConcurrentError || std.Io.Cancelable)!u64 {
    var backing: [ring_size][ring_chan_cap]RingToken = undefined;
    var queues: [ring_size]std.Io.Queue(RingToken) = undefined;
    for (0..ring_size) |i| {
        queues[i] = .init(&backing[i]);
    }

    var k: u64 = 0;
    while (k < ring_in_flight) : (k += 1) {
        queues[0].putOne(io, .{
            .remaining = ring_hops_per_token,
            .value = 0xcbf29ce484222325 ^ (k + 1),
        }) catch |err| switch (err) {
            error.Closed => break,
            error.Canceled => return error.Canceled,
        };
    }

    var checksum: std.atomic.Value(u64) = .init(0);
    const full_laps: u64 = ring_hops_per_token / ring_size;
    const final_node: usize = @intCast(ring_hops_per_token % ring_size);

    {
        var group: std.Io.Group = .init;
        defer group.cancel(io);
        for (0..ring_size) |node| {
            const next_node = (node + 1) % ring_size;
            const extra: u64 = if (node <= final_node) 1 else 0;
            const recv_count: u64 = ring_in_flight * (full_laps + extra);
            try group.concurrent(io, ringWorker, .{
                io,
                node,
                recv_count,
                &queues[node],
                &queues[next_node],
                &checksum,
            });
        }
        try group.await(io);
    }

    return checksum.load(.acquire);
}

const SharedState = struct {
    mu: std.Io.Mutex = .init,
    ops: u64 = 0,
    checksum: u64 = 0,
};

noinline fn fastRaceWork(task_id: u64, round: u64) u64 {
    var h: u64 = 0xcbf29ce484222325 ^ (task_id *% 0x9e3779b97f4a7c15) ^ round;
    var i: u64 = 0;
    while (i < 16) : (i += 1) {
        h = (h ^ (i +% round)) *% 0x100000001b3;
    }
    return h;
}

fn slowCancelBranch(io: std.Io) std.Io.Cancelable!u64 {
    try io.sleep(.fromSeconds(10), .awake);
    return 0;
}

const RaceUnion = union(enum) {
    fast: u64,
    slow: std.Io.Cancelable!u64,
};

fn raceWorker(io: std.Io, state: *SharedState, task_id: u64) std.Io.Cancelable!void {
    var r: u64 = 0;
    while (r < race_rounds) : (r += 1) {
        var sel_buf: [2]RaceUnion = undefined;
        var sel = std.Io.Select(RaceUnion).init(io, &sel_buf);
        defer sel.cancelDiscard();
        sel.concurrent(.fast, fastRaceWork, .{ task_id, r }) catch return error.Canceled;
        sel.concurrent(.slow, slowCancelBranch, .{io}) catch return error.Canceled;
        const winner = try sel.await();
        const val: u64 = switch (winner) {
            .fast => |v| v,
            .slow => 0,
        };
        try state.mu.lock(io);
        defer state.mu.unlock(io);
        state.ops += 1;
        state.checksum +%= val;
    }
}

fn runMutexCancelRace(io: std.Io) (std.Io.ConcurrentError || std.Io.Cancelable)!u64 {
    var state: SharedState = .{};
    {
        var group: std.Io.Group = .init;
        defer group.cancel(io);
        var t: u64 = 0;
        while (t < race_tasks) : (t += 1) {
            try group.concurrent(io, raceWorker, .{ io, &state, t });
        }
        try group.await(io);
    }
    return state.checksum ^ (state.ops *% 0x9e3779b97f4a7c15);
}

fn readVmHwmKib() u64 {
    if (builtin.os.tag != .linux) return 0;
    const fd = std.os.linux.open("/proc/self/status", .{ .ACCMODE = .RDONLY }, 0);
    if (@as(isize, @bitCast(fd)) < 0) return 0;
    defer _ = std.os.linux.close(@intCast(fd));
    var buf: [4096]u8 = undefined;
    const rc = std.os.linux.read(@intCast(fd), &buf, buf.len);
    if (@as(isize, @bitCast(rc)) <= 0) return 0;
    const content = buf[0..rc];
    var it = std.mem.splitScalar(u8, content, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "VmHWM:")) {
            const rest = std.mem.trim(u8, line["VmHWM:".len..], " \t");
            var tok = std.mem.tokenizeScalar(u8, rest, ' ');
            if (tok.next()) |num_str| {
                return std.fmt.parseInt(u64, num_str, 10) catch 0;
            }
        }
    }
    return 0;
}

fn runWorkload(
    name: []const u8,
    ops: u64,
    io: std.Io,
    comptime func: anytype,
) !void {
    const t0 = std.Io.Clock.awake.now(io);
    const checksum = try func(io);
    const dt_ns = t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    const ms = @as(f64, @floatFromInt(dt_ns)) / 1_000_000.0;
    const vmhwm_kib = readVmHwmKib();

    var buf: [192]u8 = undefined;
    const line = try std.fmt.bufPrint(
        &buf,
        "WORKLOAD {s} ms={d:.3} ops={d} checksum=0x{x:0>16} vmhwm_kib={d}\n",
        .{ name, ms, ops, checksum, vmhwm_kib },
    );
    const stdout = std.Io.File.stdout();
    var wbuf: [192]u8 = undefined;
    var w = stdout.writer(io, &wbuf);
    try w.interface.writeAll(line);
    try w.interface.flush();
}

pub fn main(init: std.process.Init) !void {
    var workload: Workload = .all;
    var args_it = try init.minimal.args.iterateAllocator(init.gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--workload")) {
            const val = args_it.next() orelse return error.InvalidArgs;
            if (std.mem.eql(u8, val, "all")) {
                workload = .all;
            } else if (std.mem.eql(u8, val, "fanout_fanin")) {
                workload = .fanout_fanin;
            } else if (std.mem.eql(u8, val, "channel_ring")) {
                workload = .channel_ring;
            } else if (std.mem.eql(u8, val, "mutex_cancel_race")) {
                workload = .mutex_cancel_race;
            } else {
                return error.InvalidWorkload;
            }
        }
    }

    const alloc = std.heap.smp_allocator;
    var threaded: std.Io.Threaded = .init(alloc, .{
        .async_limit = .limited(3),
        .stack_size = 64 * 1024,
    });
    defer threaded.deinit();
    const io = threaded.io();

    if (workload == .all or workload == .fanout_fanin) {
        try runWorkload("fanout_fanin", fanout_total_ops, io, runFanoutFanin);
    }
    if (workload == .all or workload == .channel_ring) {
        try runWorkload("channel_ring", ring_total_ops, io, runChannelRing);
    }
    if (workload == .all or workload == .mutex_cancel_race) {
        try runWorkload("mutex_cancel_race", race_total_ops, io, runMutexCancelRace);
    }
}
