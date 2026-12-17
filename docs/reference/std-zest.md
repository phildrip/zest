# `std.zest` Standard Library Reference

`std.zest` (`lib/std/zest.zig` and `lib/std/zest/`) provides zero-overhead, libc-free safe containers, generational arenas, byte views, structured concurrency, deterministic simulation, and native Linux `io_uring` async networking.

---

## Heap Owners (`Owner` Universe)

### `Box(T)`
Single-item affine heap owner (`ptr: ?*T`, null-pointer optimized to 1 word). Supports recursive `Owner` types (e.g. `?Box(Node)`).

- `init(alloc, value: T) !Box(T)` — allocates and moves `value`; leaves `value` intact on OOM.
- `deinit(self: *Self, alloc) void` — recursively calls `deinitOwned` on `T` and frees the box.
- `get(self: *const Self) *const T` / `getMut(self: *Self) *T` — borrowed access.
- `intoInner(self: *Self, alloc) T` — consumes the box shell and returns owned `T`.
- `replace(self: *Self, value: T) T` — swaps payload in place without reallocating.
- `clone(self: *const Self, alloc) !Box(T)` — deep-copies `Value` payloads (compile-errors on `Owner` `T`).

### `OwnedSlice(T)`
Affine owned heap slice supporting both `Value` and `Owner` elements.

- `.empty` — zero-allocation empty slice.
- `init(alloc, n) !OwnedSlice(T)` — allocates `n` elements (`Value` or `?Owner` initialized to `null`).
- `dupe(alloc, src: []const T) !OwnedSlice(T)` — copies `Value` slice.
- `fromArrayList(alloc, list: *std.ArrayList(T)) !OwnedSlice(T)` — transfers ownership cleanly.
- `slice(*Self) []T`, `constSlice(*const Self) []const T`, `len(*const Self) usize`.
- `swap(*Self, index, value: T) T` — replaces element without leaking an `Owner`.
- `deinit(*Self, alloc) void` — recursively cleans up `Owner` elements and frees buffer.

### Ownership Cleanup Helpers
- `typeRequiresOwnedDeinit(comptime T: type) bool`
- `deinitOwned(comptime T: type, ptr: *T, alloc) void`
- `replace(comptime T: type, dst: *T, new_val: T) T`
- `deinitOwnedList(list, alloc)` / `clearOwnedList(list, alloc)`
- `deinitOwnedMap(map, alloc)` / `clearOwnedMap(map, alloc)`

---

## Generational Arenas & Graphs

### `SlotMap(T)` & `Handle(T)`
Data-oriented growable SoA arena (`lib/std/zest/slot_map.zest` + `slot_map_arena.zig`).

- **`Handle(T)`:** `packed struct(u32)` with `index: u20`, `gen: u12` (`gen == 0` is `.invalid`; `eql(a, b) bool`; `Tag == T`).
- **`SlotMap(T)`:** `.empty` / `init()`, `insert(alloc, val) !Handle(T)`, `remove(h) ?T`, `contains(h) bool`, `count() usize`, `get(h) ?*const T`, `getMut(h) ?*T`, `getTwoMut(a, b) ?TwoMut`, `swap(a, b) bool`, `nextHandle(cursor: *usize) ?Handle(T)`, `clearRetainingCapacity(alloc)`, `deinit(alloc)`.
- Permanent slot retirement at `gen == 4095` (`maxInt(u12)`) guarantees zero ABA wraparound.

### `Pool(T, capacity)` & `PoolHandle(T, capacity)`
Fixed-capacity, zero-heap-allocation generational pool (`index: u32`, `generation: u32`, retires at `maxInt(u32)`).

- `init()`, `insert(val) error{PoolFull}!Handle`, `get(h) ?*const T`, `getMut(h) ?*T`, `remove(h) bool`, `len() usize`.

---

## Buffers, Slices & POD Byte Views

### `OutSlice(T)`
Bounded initialized-prefix writer over a caller-owned `[]T` (`View` universe).

- `init(buf: []T) OutSlice(T)`, `append(item) !void`, `appendSlice(items) !void`, `written() []const T`, `writtenMut() []T`, `remaining() usize`, `reset() void`.

### `BoundedArray(T, capacity)`
Fixed-capacity stack-allocated growable list (`Value` universe when `T` is `Value`).

- `init()`, `slice() []T`, `constSlice() []const T`, `get(i) T`, `set(i, item)`, `append(item) !void`, `appendAssumeCapacity(item)`, `appendSlice(items) !void`, `pop() ?T`, `orderedRemove(i) T`.

### `splitAt` / `splitAtConst`
Bounds-checked disjoint slice splitting verified by the borrow checker:
- `splitAt(comptime T: type, slice: []T, mid: usize) error{OutOfBounds}!struct { left: []T, right: []T }`
- `splitAtConst(comptime T: type, slice: []const T, mid: usize) error{OutOfBounds}!struct { left: []const T, right: []const T }`

### `pod`
Alignment-safe, bounds-checked, comptime POD-verified byte reinterpretation (replaces `@ptrCast`/`@alignCast`):
- `pod.readStruct(comptime T: type, bytes: []const u8, offset: usize) !T` and related typed POD helpers.

---

## Structured Threading & Async (`std.Io`)

### Thread-Level Primitives
- **`Mutex(T)`:** Data-owning spinlock (`init(value)`, `withLock(comptime func, ctx)`). Direct `.value` access is a compile error (`zest.core.mutex_bypass`).
- **`Scope` / `scope(body, ctx)`:** Structured OS thread scope (`max_tasks = 16`, `init()`, `spawn(func, args)`, `waitAll()`, `deinit()`).

### Colorless Structured Async Primitives
All built on Zig 0.17's `std.Io` capability — run identically on `Uring`, `Threaded`, or `SimIo`:

- **`Future(T)`:** Affine future returned by `std.zest.async(io, func, args)` (opportunistic) or `std.zest.concurrent(io, func, args)` (guaranteed concurrent). Must be consumed via `.await(io)` or `.cancel(io)`.
- **`TaskGroup`:** Affine structured fan-out (`init()`, `async(io, func, args)`, `concurrent(io, func, args)`, `await(io)`, `cancel(io)`). Allows tasks to borrow caller stack locals without `Arc` or heap allocation.
- **`Channel(T)`:** Send-safe bounded MPMC queue wrapping `std.Io.Queue(T)` over a caller-owned `[]T` (`init(buffer)`, `putOne(io, item)`, `getOne(io)`, `close(io)`, `capacity()`). Requires non-zero-sized `Send`-safe `Value` `T`.
- **`AsyncMutex(T)`:** Fiber-yielding data-owning lock (`init(value)`, `withLock(io, func, ctx)`, `withLockUncancelable(io, func, ctx)`).
- **`selectFirst(io, tasks)`:** Structured race over `.{ .branch = .{ func, args }, ... }`; returns the winning tagged union variant and **cancels and joins all losing branches** before returning.

---

## Runtimes

### `SimIo` (`lib/std/zest/sim_io.zig`)
Single-threaded deterministic cooperative-fiber `std.Io` simulator.

- `init(gpa, options: SimIo.Options) SimIo`, `deinit(*SimIo)`, `io(*SimIo) std.Io`
- `nowNs(*const SimIo) i96`, `traceHash(*const SimIo) u64`, `stats(*const SimIo) SimIo.Stats`
- Key options: `seed`, `schedule_strategy` (`.random` / `.fifo` / `.lifo`), `initial_time_ns`, `fiber_stack_size`, `max_context_switches`, `guard_pages`, `measure_stack_watermark`, `timer_jitter_ns`.

### `Uring` (`lib/std/zest/uring.zig`)
Native Linux M:N `io_uring` runtime with Core `.zest` scheduler (`uring_sched.zest`), out-of-band `FiberSlab`, and `PBUF_RING`.

- Lifecycle: `var rt: std.zest.Uring = .uninit; try rt.init(alloc, opts); defer rt.deinit();`
- Interop & telemetry: `io(*Uring) std.Io`, `stats(*const Uring) Uring.Stats`
- Spawning: `spawn(func, args)`, `spawnSized(stack_class, func, args)`, `spawnBudgeted(budget_bytes, func, args)`, `spawnGroupSized(group, stack_class, func, args)`, `spawnDetached(stack_class, func, args)` → returns `TaskHandle(T)` (`await()`, `cancel()`).
- Scheduling & sync: `yield()`, `sleep(timeout)`, `now(clock)`, `checkCancel()`, `futexWait(ptr, expected, timeout)`, `futexWaitUncancelable(ptr, expected)`, `futexWake(ptr, max_waiters)`.
- Networking: `netListenIp(&addr, opts)`, `netAccept(fd)`, `netConnectIp(&addr, opts)`, `netRecvProvided(fd) !ProvidedPacket`, `netSend(fd, bytes)`, `netSendAll(fd, bytes)`, `netRead(fd, buf)`, `netWrite(fd, bytes)`, `netShutdown(fd, how)`, `netClose(fd)`.
- **`ProvidedPacket`:** Linear leased `PBUF_RING` packet (`bytes()`, `len()`, `isEmpty()`, `isIncremental()`, `hasMore()`, `isReleased()`, `release()` / `deinit()`).

---

## Profiling (`std.zest.pprof`)

Zero-privilege, libc-free Go-style CPU and heap/allocator profiler (`lib/std/zest/pprof.zig`) emitting standard Google `perftools.profiles.Profile` protobuf (`.pb`), RFC 1952 gzip-compressed protobuf (`.pb.gz`, directly consumable by `go tool pprof`), and built-in `pprof -top` text tables. Works under `perf_event_paranoid=4` and inside unprivileged containers.

### `CpuProfile`
Async-signal-safe Linux CPU sampler using `SIGPROF` + `ITIMER_PROF` with a lock-free static BSS ring buffer and safe monotonic frame-pointer unwinding (`x86`, `x86_64`, `aarch64`).

- `CpuProfile.start(gpa, .{ .hz = 250, .symbolize = true }) !CpuProfile` — installs the `SIGPROF` handler and arms `ITIMER_PROF` (`1..4000` Hz).
- `stop(*CpuProfile) !Profile` — disarms the timer, drains the ring buffer, resolves `/proc/self/maps` + `/proc/self/exe` ELF64 `.symtab`/`.strtab` symbols (graceful hex fallback when stripped), and returns an owned `Profile`.

### `AllocProfiler`
Thread-safe `std.mem.Allocator` wrapper tracking `alloc_objects`, `alloc_space`, `inuse_objects`, and `inuse_space` per call stack.

- `AllocProfiler.init(backing, .{ .sample_rate = 0, .symbolize = true }) AllocProfiler` — `sample_rate == 0` records 100% exact allocations; `> 0` enables Go-style integer Poisson byte-interval sampling.
- `allocator(*AllocProfiler) std.mem.Allocator` — returns the instrumented allocator interface.
- `stats(*AllocProfiler) AllocProfiler.Totals` — aggregate allocation/in-use counters.
- `snapshot(*AllocProfiler, gpa) !Profile` — captures a point-in-time heap `Profile`.
- `deinit(*AllocProfiler) void` — releases internal tracking tables.

### `Profile` Output
- `writePb(w)` / `writePbGz(w)` — stream uncompressed `.pb` or gzip-compressed `.pb.gz`.
- `writeFile(io, path)` — always writes a gzip-compressed `.pb.gz` profile directly to `path`.
- `formatTop(w, max_entries)` — render a `pprof -top` summary table.
- `deinit(*Profile)` — free profile buffers.
