# Deterministic Simulation Testing with `SimIo`

Because every async primitive in Zig 0.17 and Zest (`Future`, `TaskGroup`, `Channel`, `AsyncMutex`, `selectFirst`, `io.sleep`, `io.now`, `io.random`) flows through the `std.Io` capability, swapping the production runtime for **`std.zest.SimIo`** lets you run **24+ virtual hours of concurrent chaos in ~1 millisecond** — with zero OS threads, zero real sleeps, and bit-for-bit reproducible schedules.

## What `SimIo` Gives You

- **Instant virtual time travel:** Whenever all fibers are asleep, `SimIo` jumps the virtual clock directly to the earliest pending timer in O(log n).
- **Seeded interleaving exploration:** `.schedule_strategy = .random` (plus `.fifo` / `.lifo`) and `timer_jitter_ns` explore thousands of distinct task schedules deterministically from a single 64-bit `seed`.
- **Rolling `traceHash()`:** Every spawn, context switch, clock jump, timer expiry, futex wake, and cancellation folds into `sim.traceHash()`. Same seed ⇒ identical `traceHash()`; different seed ⇒ different interleaving.
- **Stack overflow & watermark telemetry:** Enable `.guard_pages = true` (`PROT_NONE` leading page) and `.measure_stack_watermark = true` (`0xA5` sentinel scan) to catch stack overflows and measure exact peak fiber stack bytes in CI.
- **Instant deadlock & livelock detection:** Deadlocks panic immediately when no fiber is runnable and no timers remain; `.max_context_switches` bounds livelocks.

---

## Complete Core `.zest` Example: 24 Virtual Hours in < 1 ms

This Core `.zest` test simulates a 24-hour leader/replica cluster with bounded `Channel` backpressure, `AsyncMutex` state commits, and `selectFirst` quorum races, then verifies bit-exact replay determinism across seeds:

```zig
const std = @import("std");

const Job = struct {
    hour: u32,
    seq: u32,
};

const ClusterState = struct {
    committed: u64 = 0,
    checksum: u64 = 0,
};

fn commitLocked(state: *ClusterState, job: Job) void {
    state.committed += 1;
    // Commutative checksum: invariant across any valid interleaving.
    state.checksum +%= (@as(u64, job.hour) +% 1) *% 1000 +% job.seq;
}

fn readStateLocked(state: *ClusterState) ClusterState {
    return state.*;
}

fn producer(io: std.Io, ch: *std.zest.Channel(Job)) std.Io.Cancelable!void {
    defer ch.close(io);
    var hour: u32 = 0;
    while (hour < 24) : (hour += 1) {
        var seq: u32 = 0;
        while (seq < 4) : (seq += 1) {
            ch.putOne(io, .{ .hour = hour, .seq = seq }) catch |err| switch (err) {
                error.Closed => return,
                error.Canceled => return error.Canceled,
            };
        }
        // Jump 1 simulated hour per batch (24 virtual hours total).
        try io.sleep(.fromSeconds(3600), .awake);
    }
}

fn worker(
    io: std.Io,
    ch: *std.zest.Channel(Job),
    mu: *std.zest.AsyncMutex(ClusterState),
) std.Io.Cancelable!void {
    while (true) {
        const job = ch.getOne(io) catch |err| switch (err) {
            error.Closed => return,
            error.Canceled => return error.Canceled,
        };
        try io.sleep(.fromMilliseconds(10), .awake);
        try mu.withLock(io, commitLocked, job);
    }
}

fn runSeed(alloc: std.mem.Allocator, seed: u64) !struct { trace: u64, state: ClusterState, sim_ns: i96 } {
    var sim = std.zest.SimIo.init(alloc, .{
        .seed = seed,
        .schedule_strategy = .random,
        .timer_jitter_ns = 5 * std.time.ns_per_ms,
        .guard_pages = true,
        .measure_stack_watermark = true,
    });
    defer sim.deinit();
    const io = sim.io();

    var ring: [8]Job = undefined;
    var ch = std.zest.Channel(Job).init(&ring);
    var mu = std.zest.AsyncMutex(ClusterState).init(.{});

    var group = std.zest.TaskGroup.init();
    defer group.cancel(io);

    try group.concurrent(io, producer, .{ io, &ch });
    try group.concurrent(io, worker, .{ io, &ch, &mu });
    try group.concurrent(io, worker, .{ io, &ch, &mu });
    try group.await(io);

    const final_state = try mu.withLock(io, readStateLocked, {});
    return .{
        .trace = sim.traceHash(),
        .state = final_state,
        .sim_ns = sim.nowNs(),
    };
}

test "SimIo replays 24 virtual hours deterministically" {
    const alloc = std.testing.allocator;

    const run_a = try runSeed(alloc, 42);
    const run_b = try runSeed(alloc, 42);
    const run_c = try runSeed(alloc, 43);

    // Same seed -> bit-exact execution trace and virtual clock.
    try std.testing.expectEqual(run_a.trace, run_b.trace);
    try std.testing.expectEqual(run_a.sim_ns, run_b.sim_ns);

    // Different seed -> different schedule, identical committed invariant.
    try std.testing.expect(run_a.trace != run_c.trace);
    try std.testing.expectEqual(@as(u64, 96), run_a.state.committed);
    try std.testing.expectEqual(run_a.state.checksum, run_c.state.checksum);
    try std.testing.expect(run_a.sim_ns >= 24 * 3600 * std.time.ns_per_s);
}
```

---

## Pinning Rule for `SimIo`

`SimIo.init(gpa, opts)` returns a movable affine `Owner` (always pair with `defer sim.deinit();`). Once you call `sim.io()`, keep `sim` at a stable stack/struct address until `sim.deinit()` runs after all tasks have joined.

## Tuning `SimIo.Options`

| Option | Default | Purpose |
|---|---|---|
| `seed` | `0` | 64-bit PRNG seed driving scheduler choices, `timer_jitter_ns`, and `io.random`. |
| `schedule_strategy` | `.random` | `.random` (chaos), `.fifo`, or `.lifo`. |
| `initial_time_ns` | `0` | Starting virtual timestamp (`i96`). |
| `fiber_stack_size` | `64 * 1024` | Per-fiber stack size (min 16 KiB, 16-byte aligned). |
| `max_context_switches` | `0` | Deterministic livelock cap (`0` = unlimited). |
| `guard_pages` | `false` | Maps a leading `PROT_NONE` guard page per fiber stack (POSIX). |
| `measure_stack_watermark` | `false` | Paints `0xA5` sentinel bytes to record `Stats.peak_fiber_stack_bytes`. |
| `timer_jitter_ns` | `0` | Upper bound of deterministic jitter added to virtual sleeps/timeouts. |

## See Also

- `benchmarks/async_simio_demo.zest` — Full Pillar 3 demo running 50 chaos seeds × 24+ virtual hours (1,200 simulated hours in ~15 ms).
- [Benchmarks & Methodology](../under-the-bonnet/benchmarks.md) — Verified Pillar 3 telemetry.
