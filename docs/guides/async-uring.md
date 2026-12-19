# High-Concurrency Networking with `std.zest.Uring` (+ `Kqueue` & `Iocp`)

Native async I/O lets a server handle thousands of concurrent network connections on a handful of CPU threads instead of allocating one OS thread per connection.

On Linux, `std.zest.Uring` pairs a thin, audited `.zig` `io_uring` micro-kernel (`lib/std/zest/uring_kernel.zig`) with a `-fzest`-verified Core `.zest` scheduler (`lib/std/zest/uring_sched.zest`). Using multishot receives (`IORING_RECV_MULTISHOT`), `IORING_SETUP_DEFER_TASKRUN`, and kernel-managed `PBUF_RING` buffer pools, it reaches **`255.8k req/s`** at **`12.30 MiB` RSS** and **`13.82 ms` p99** under `C = 2048` simultaneous HTTP/1.1 connections on 4 workers (see [Benchmarks](../under-the-bonnet/benchmarks.md)).

It exposes:

- **Direct zero-VTable APIs:** `spawn`, `spawnSized`, `spawnBudgeted`, `netListenIp`, `netAccept`, `netConnectIp`, `netRecvProvided`, `netSendAll`, `sleep`, `futexWait` / `futexWake`.
- **Standard `std.Io` interoperability:** `rt.io()` adapts `Uring` to Zig `0.17`'s `std.Io`, so `std.zest.TaskGroup`, `std.zest.Channel`, `std.zest.AsyncMutex`, and `std.zest.selectFirst` run directly on `Uring`.
- **Linear zero-copy `ProvidedPacket` (`PBUF_RING`):** `netRecvProvided(fd)` leases a buffer directly from the worker's kernel-managed `IORING_REGISTER_PBUF_RING` — eliminating per-connection idle read buffers on fiber stacks.

---

## Pinning & Lifecycle Rules in Core `.zest`

`Uring` worker threads and fibers hold pointers into `rt.kernel`, so Core Zest enforces three static invariants:

1. **Initialize in place:** Start with `var rt: std.zest.Uring = .uninit;`, call `try rt.init(alloc, .{ ... });`, and pair with `defer rt.deinit();`.
2. **Never move while live:** Moving or returning an initialized `Uring` by value is a compile error (`zest.core.use_after_move`).
3. **Linear packet release:** Every `ProvidedPacket` returned by `netRecvProvided` **must** be released via `defer pkt.release();` (or `pkt.deinit()`) on every path.

---

## Complete Core `.zest` Echo Server with `ProvidedPacket`

The following Core `.zest` test binds a loopback TCP listener, spawns a `small_8k` (`8 KiB` slab, ~4 KiB RSS) client fiber, and echoes a message using `netRecvProvided` + linear `pkt.release()`:

```zig
const std = @import("std");
const Uring = std.zest.Uring;
const net = std.Io.net;

fn clientTask(io: std.Io, addr: net.IpAddress) !usize {
    const stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);

    var write_buf: [64]u8 = @splat(0);
    var writer = stream.writer(io, &write_buf);
    try writer.interface.writeAll("ping-uring");
    try writer.interface.flush();

    var read_buf: [64]u8 = @splat(0);
    var reader = stream.reader(io, &read_buf);
    var reply: [10]u8 = @splat(0);
    try reader.interface.readSliceAll(&reply);
    return reply.len;
}

test "Uring TCP echo with small_8k stack class and linear ProvidedPacket" {
    if (comptime @import("builtin").os.tag != .linux) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    var rt: Uring = .uninit;
    try rt.init(alloc, .{
        .thread_limit = 2,
        .default_stack_class = .small_8k,
        .enable_pbuf_ring = true,
    });
    defer rt.deinit();

    const loopback: net.IpAddress = .{ .ip4 = net.Ip4Address.loopback(0) };
    const listener = try rt.netListenIp(&loopback, .{ .reuse_address = true });
    defer rt.netClose(listener.handle);

    // Spawn client on an explicit 8 KiB stack class using the Send-safe std.Io capability.
    const io = rt.io();
    var client_fut = try rt.spawnSized(.small_8k, clientTask, .{ io, listener.address });
    defer _ = client_fut.cancel() catch {};

    const conn = try rt.netAccept(listener.handle);
    defer rt.netClose(conn.handle);

    // Zero-copy receive from the worker's PBUF_RING (no 4 KiB stack buffer!).
    var pkt = try rt.netRecvProvided(conn.handle);
    defer pkt.release();

    try rt.netSendAll(conn.handle, pkt.bytes());

    const echoed_len = try client_fut.await();
    try std.testing.expectEqual(@as(usize, "ping-uring".len), echoed_len);
}
```

---

## Choosing a Stack Class (`StackClass`)

Instead of 60 MiB fixed virtual fiber stacks, `Uring` partitions stacks into four page-backed `mmap` classes:

| `StackClass` | Virtual Slab | Proven Budget Ceiling (+ 4 KiB margin) | Batch `mmap` Count |
|---|---:|---:|---:|
| `.small_4k` (alias `.small_8k`) | 8 KiB | 4 KiB | 64 |
| `.medium_8k` | 16 KiB | 12 KiB | 32 |
| `.large_16k` | 32 KiB | 28 KiB | 16 |
| `.xl_64k` | 64 KiB | Unbounded / recursion / indirect / extern | 8 |

Use `rt.spawnBudgeted(budget_bytes, func, args)` when pairing with `ZestSSA`'s compile-time call-graph stack analyzer (`ZEST_STACK_BUDGET=summary`).

## Observing Runtime Counters

Call `rt.stats()` to inspect live telemetry (`Uring.Stats`):

- `active_workers`, `max_workers`, `active_fibers`, `total_spawns`
- `pbuf_mode` (`.incremental` on Linux 6.12+, `.whole_buffer` on 5.19–6.11, `.disabled` fallback)
- `pbuf_packets_served`, `pbuf_packets_returned`
- `minted_per_class: [4]u64`

---

## Cross-Platform Native Reactors (`Kqueue` & `Iocp`)

For macOS and Windows, `std.zest` provides native reactors sharing the exact same `Completion` (`key`, `user_data`, `bytes_transferred`, `kind: enum { io, posted, timer }`, `status`) and `Stats` layouts as well as Core `.zest`'s `StackClass` helpers (`stackClassForBudget`):

### macOS / Darwin (`std.zest.Kqueue`, `lib/std/zest/kqueue.zig`)

Wraps Darwin `kqueue`/`kevent` with `EVFILT_USER` cross-thread wakeups and a min-heap timer wheel:

- Lifecycle: `Kqueue.init(gpa, .{ .max_ops = 256, .initial_timer_capacity = 32, .initial_posted_capacity = 64 })`, `deinit()`, `stats()`.
- Readiness I/O: `submitRead(fd, key, user_data) !OpId`, `submitWrite(fd, key, user_data) !OpId`, `cancelOp(op_id) bool`.
- Wakeups & timers: `post(key, user_data, bytes_transferred)`, `scheduleTimer(delay_ns, user_data) !TimerId`, `cancelTimer(id) bool`.
- Event loop: `poll(out: []Completion, timeout_ms: ?u32) !usize`.

### Windows (`std.zest.Iocp`, `lib/std/zest/iocp.zig`)

Wraps Win32 I/O Completion Ports directly via `kernel32.dll` / `ws2_32.dll` (zero libc):

- Lifecycle: `Iocp.init(gpa, .{ .max_ops = 256, .concurrency_hint = 0, .initial_timer_capacity = 32 })`, `deinit()`, `stats()`.
- Overlapped I/O: `associateHandle(handle, key)`, `submitReadFile(...)`, `submitWriteFile(...)`, `submitWsaRecv(...)`, `submitWsaSend(...)`, `cancelOp(handle, op_id) bool`.
- Wakeups & timers: `post(key, user_data, bytes_transferred)`, `scheduleTimer(delay_ns, user_data) !TimerId`, `cancelTimer(id) bool`.
- Event loop: `poll(out: []Completion, timeout_ms: ?u32) !usize`.

---

## Further Reading

- [`std.zest.Uring` Runtime Architecture](../under-the-bonnet/uring-runtime.md) — How out-of-band `FiberSlab`, 0 Page-0 RSS, and cross-worker `PBUF_RING` return masks work.
- [Deterministic Simulation with `SimIo`](deterministic-sim.md) — Test the same `std.Io`-based async code under deterministic virtual time before deploying on `Uring`.
