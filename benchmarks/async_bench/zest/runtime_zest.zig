//! Zest in-process async runtime benchmark harness.
//!
//! Drives the `-fzest`-verified `runtime_core.zest` workloads on:
//!   - `--mode threaded`: `std.Io.Threaded` (4-thread pool, `async_limit = .limited(3)`)
//!   - `--mode uring`: Zest's hardened `std.Io.Uring` M:N Linux `io_uring` fiber runtime (4 threads)
//!   - `--mode simio`: `std.zest.SimIo` (deterministic single-thread cooperative fibers)

const std = @import("std");
const builtin = @import("builtin");
const core = @import("runtime_core");

const Mode = enum {
    threaded,
    uring,
    simio,
};

const Workload = enum {
    all,
    fanout_fanin,
    channel_ring,
    mutex_cancel_race,
};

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
    timer_io: std.Io,
    work_io: std.Io,
    comptime func: anytype,
) !void {
    const t0 = std.Io.Clock.awake.now(timer_io);
    const checksum = try func(work_io);
    const dt_ns = t0.durationTo(std.Io.Clock.awake.now(timer_io)).toNanoseconds();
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
    var w = stdout.writer(timer_io, &wbuf);
    try w.interface.writeAll(line);
    try w.interface.flush();
}

pub fn main(init: std.process.Init) !void {
    var mode: Mode = .threaded;
    var workload: Workload = .all;

    var args_it = try init.minimal.args.iterateAllocator(init.gpa);
    defer args_it.deinit();
    _ = args_it.next(); // argv[0]
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--mode")) {
            const val = args_it.next() orelse return error.InvalidArgs;
            if (std.mem.eql(u8, val, "threaded")) {
                mode = .threaded;
            } else if (std.mem.eql(u8, val, "uring")) {
                mode = .uring;
            } else if (std.mem.eql(u8, val, "simio")) {
                mode = .simio;
            } else {
                return error.InvalidMode;
            }
        } else if (std.mem.eql(u8, arg, "--workload")) {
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
    // Dedicated real wall-clock timer Io (needed even when benchmarking SimIo's virtual clock).
    var timer_threaded: std.Io.Threaded = .init(alloc, .{
        .async_limit = .limited(3),
        .stack_size = 64 * 1024,
    });
    defer timer_threaded.deinit();
    const timer_io = timer_threaded.io();

    switch (mode) {
        .threaded => {
            if (workload == .all or workload == .fanout_fanin) {
                try runWorkload("fanout_fanin", core.fanout_total_ops, timer_io, timer_io, core.runFanoutFanin);
            }
            if (workload == .all or workload == .channel_ring) {
                try runWorkload("channel_ring", core.ring_total_ops, timer_io, timer_io, core.runChannelRing);
            }
            if (workload == .all or workload == .mutex_cancel_race) {
                try runWorkload("mutex_cancel_race", core.race_total_ops, timer_io, timer_io, core.runMutexCancelRace);
            }
        },
        .uring => {
            if (builtin.os.tag != .linux) return error.UnsupportedOs;
            var uring: std.Io.Uring = undefined;
            try uring.init(alloc, .{
                .backing_allocator_needs_mutex = false,
                .thread_limit = 3,
                .stack_size = 64 * 1024,
                .log2_ring_entries = 10,
            });
            defer uring.deinit();
            const uring_io = uring.io();

            if (workload == .all or workload == .fanout_fanin) {
                try runWorkload("fanout_fanin", core.fanout_total_ops, timer_io, uring_io, core.runFanoutFanin);
            }
            if (workload == .all or workload == .channel_ring) {
                try runWorkload("channel_ring", core.ring_total_ops, timer_io, uring_io, core.runChannelRing);
            }
            if (workload == .all or workload == .mutex_cancel_race) {
                try runWorkload("mutex_cancel_race", core.race_total_ops, timer_io, uring_io, core.runMutexCancelRace);
            }
        },
        .simio => {
            var sim = std.zest.SimIo.init(alloc, .{
                .seed = 42,
                .schedule_strategy = .fifo,
                .initial_time_ns = 0,
                .fiber_stack_size = 32 * 1024,
                .guard_pages = false,
                .measure_stack_watermark = false,
            });
            defer sim.deinit();
            const sim_io = sim.io();

            if (workload == .all or workload == .fanout_fanin) {
                try runWorkload("fanout_fanin", core.fanout_total_ops, timer_io, sim_io, core.runFanoutFanin);
            }
            if (workload == .all or workload == .channel_ring) {
                try runWorkload("channel_ring", core.ring_total_ops, timer_io, sim_io, core.runChannelRing);
            }
            if (workload == .all or workload == .mutex_cancel_race) {
                try runWorkload("mutex_cancel_race", core.race_total_ops, timer_io, sim_io, core.runMutexCancelRace);
            }
        },
    }
}
