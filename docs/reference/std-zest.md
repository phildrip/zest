# `std.zest` Standard Library Reference

`std.zest` (`lib/std/zest.zig` and `lib/std/zest/`) provides zero-overhead, libc-free safe containers, arenas, generational handle maps, byte views, structured concurrency, deterministic simulation, native async I/O (`Uring`, `Kqueue`, `Iocp`), zero-privilege `pprof` profiling, and experimental GPU compute & tracing.

---

## Heap Owners (`Owner` Universe)

All types in this section are **affine owners** in Core `.zest` (move-only; must be released via `deinit` or moved on every control-flow path) and are **single-threaded / externally synchronized** unless wrapped in `Mutex(T)` or `AsyncMutex(T)`.

### `Arena` (`lib/std/zest/arena.zig` + `arena_math.zest`)
Chunked bump allocator for plain `Value` types with compile-time scope-bound borrow enforcement in Core `.zest` (each allocation is modeled as a disjoint borrow tied to `self`, so multiple allocations coexist and mutate independently while any use across `reset()`, `deinit()`, or scope escape is a compile error). Rejects `Owner` element types at comptime (`!typeRequiresOwnedDeinit(T)`).

- `init(backing: Allocator) Arena` — zero allocations until first request.
- `initWithCapacity(backing: Allocator, initial_bytes: usize) !Arena` — pre-allocates first chunk.
- `create(T, value: T) !*T`, `alloc(T, n) ![]T`, `dupe(T, src) ![]T`, `dupeZ(T, src) ![:0]T`, `allocBytes(n) ![]u8`.
- `reset(*Arena) void` — O(1) cursor rewind in single-chunk steady state (frees overflow chunks, retains first chunk); invalidates all prior arena borrows at compile time.
- `deinit(*Arena) void` — frees all chunks back to `backing`.
- `bytesUsed()`, `capacity()`, `chunkCount()`, `stats() ArenaStats`, `allocator() std.mem.Allocator`.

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
Data-oriented growable SoA arena (`lib/std/zest/slot_map.zest` + `slot_map_arena.zig`). `SlotMap(T)` is an affine `Owner`; `Handle(T)` is a copyable 4-byte `Value`.

- **`Handle(T)`:** `packed struct(u32)` with `index: u20`, `gen: u12` (`gen == 0` is `.invalid`; `eql(a, b) bool`; `Tag == T`).
- **`SlotMap(T)`:** `.empty` / `init()`, `insert(alloc, val) !Handle(T)`, `remove(h) ?T`, `contains(h) bool`, `count() usize`, `get(h) ?*const T`, `getMut(h) ?*T`, `getTwoMut(a, b) ?TwoMut`, `swap(a, b) bool`, `nextHandle(cursor: *usize) ?Handle(T)`, `clearRetainingCapacity(alloc)`, `deinit(alloc)`.
- Permanent slot retirement at `gen == 4095` (`maxInt(u12)`) guarantees zero ABA wraparound (formally proved in `proofs/lean4/ZestProofs/SlotMap.lean`).

### `Pool(T, capacity)` & `PoolHandle(T, capacity)`
Fixed-capacity, zero-heap-allocation generational pool (`index: u32`, `generation: u32`, retires at `maxInt(u32)`).

- `init()`, `insert(val) error{PoolFull}!Handle`, `get(h) ?*const T`, `getMut(h) ?*T`, `remove(h) bool`, `len() usize`.

---

## Buffers, Slices & POD Byte Views

### `OutSlice(T)`
Bounded initialized-prefix writer over a caller-owned `[]T` (`View` universe).

- `init(buf: []T) OutSlice(T)`, `append(item) !void`, `appendSlice(items) !void`, `written() []const T`, `writtenMut() []T`, `remaining() usize`, `reset() void`.

### `BoundedArray(T, capacity)`
Fixed-capacity stack-allocated growable list (**non-heap `Owner`** — requires `Value` elements, needs no `deinit`, and is rejected in strict `Value`-only wrappers like `Mutex(T)` or `Channel(T)`).

- `init()`, `slice() []T`, `constSlice() []const T`, `get(i) T`, `set(i, item)`, `append(item) !void`, `appendAssumeCapacity(item)`, `appendSlice(items) !void`, `pop() ?T`, `orderedRemove(i) T`, `swapRemove(i) T`, `clear()`.

### `splitAt` / `splitAtConst`
Bounds-checked disjoint slice splitting verified by the borrow checker:
- `splitAt(comptime T: type, slice: []T, mid: usize) error{OutOfBounds}!struct { left: []T, right: []T }`
- `splitAtConst(comptime T: type, slice: []const T, mid: usize) error{OutOfBounds}!struct { left: []const T, right: []const T }`

### `pod`
Alignment-safe, bounds-checked, comptime POD-verified byte reinterpretation (replaces `@ptrCast`/`@alignCast`):
- `pod.isPod(comptime T: type) bool`
- `pod.readInt(T, bytes, offset, endian) !T` / `pod.writeInt(T, bytes, offset, value, endian) !void`
- `pod.readStruct(T, bytes, offset) !T` / `pod.writeStruct(T, bytes, offset, value) !void`

---

## Structured Threading & Async (`std.Io`)

### Thread-Level Primitives
- **`Mutex(T)`:** Thread-safe data-owning spinlock (`init(value)`, `withLock(comptime func, ctx)`). Direct `.value` access is a compile error (`zest.core.mutex_bypass`).
- **`Scope` / `scope(body, ctx)`:** Affine structured OS thread scope (`max_tasks = 16`, `init()`, `spawn(func, args)`, `waitAll()`, `deinit()`).

### Colorless Structured Async Primitives
All built on Zig `0.17`'s `std.Io` capability — run identically on `Uring`, `Threaded`, or `SimIo`:

- **`Future(T)`:** Affine future returned by `std.zest.async(io, func, args)` (opportunistic) or `std.zest.concurrent(io, func, args)` (guaranteed concurrent). Must be consumed via `.await(io)` or `.cancel(io)`.
- **`TaskGroup`:** Affine structured fan-out (`init()`, `async(io, func, args)`, `concurrent(io, func, args)`, `await(io)`, `cancel(io)`). Allows tasks to borrow caller stack locals without `Arc` or heap allocation.
- **`Channel(T)`:** Thread-safe / Send-safe bounded MPMC queue wrapping `std.Io.Queue(T)` over a caller-owned `[]T` (`init(buffer)`, `putOne(io, item)`, `getOne(io)`, `close(io)`, `capacity()`). Requires non-zero-sized `Send`-safe `Value` `T`.
- **`AsyncMutex(T)`:** Fiber-yielding data-owning lock (`init(value)`, `withLock(io, func, ctx)`, `withLockUncancelable(io, func, ctx)`).
- **`selectFirst(io, tasks)`:** Structured race over `.{ .branch = .{ func, args }, ... }`; returns the winning tagged union variant and **cancels and joins all losing branches** before returning.

---

## Async Runtimes & Reactors

### `SimIo` (`lib/std/zest/sim_io.zig`)
Single-threaded deterministic cooperative-fiber `std.Io` simulator (affine `Owner`).

- `init(gpa, options: SimIo.Options) SimIo`, `deinit(*SimIo)`, `io(*SimIo) std.Io`
- `nowNs(*const SimIo) i96`, `traceHash(*const SimIo) u64`, `stats(*const SimIo) SimIo.Stats`
- Key options: `seed`, `schedule_strategy` (`.random` / `.fifo` / `.lifo`), `initial_time_ns`, `fiber_stack_size`, `max_context_switches`, `guard_pages`, `measure_stack_watermark`, `timer_jitter_ns`.

### `Uring` (`lib/std/zest/uring.zig`)
Native Linux M:N `io_uring` runtime with Core `.zest` scheduler (`uring_sched.zest`), out-of-band `FiberSlab`, multishot receives, and `PBUF_RING`. **Pinned affine owner** — initialize in place (`var rt: std.zest.Uring = .uninit; try rt.init(alloc, opts); defer rt.deinit();`) and never move while live.

- Interop & telemetry: `io(*Uring) std.Io`, `stats(*const Uring) Uring.Stats`
- Spawning:
  - `spawn(func, args)`, `spawnSized(stack_class, func, args)`, `spawnBudgeted(budget_bytes, func, args)` → `!TaskHandle(T)` (`await()`, `cancel()`).
  - `spawnGroupSized(group, stack_class, func, args)` → `!void` (joins via `*std.Io.Group`).
  - `spawnDetached(stack_class, func, args)` → `!void` (**unchecked `.zig` only** — forbidden in Core `.zest` / `-fzest` via `zest.core.untrusted_call`).
- Scheduling & sync: `yield()`, `sleep(timeout)`, `now(clock)`, `checkCancel()`, `futexWait(ptr, expected, timeout)`, `futexWaitUncancelable(ptr, expected)`, `futexWake(ptr, max_waiters)`.
- Networking: `netListenIp(&addr, opts)`, `netAccept(fd)`, `netConnectIp(&addr, opts)`, `netRecvProvided(fd) !ProvidedPacket`, `netSend(fd, bytes)`, `netSendAll(fd, bytes)`, `netRead(fd, buf)`, `netWrite(fd, bytes)`, `netShutdown(fd, how)`, `netClose(fd)`.
- **`ProvidedPacket`:** Linear leased `PBUF_RING` packet (`bytes()`, `len()`, `isEmpty()`, `isIncremental()`, `hasMore()`, `isReleased()`, `release()` / `deinit()`).

### `Kqueue` (`lib/std/zest/kqueue.zig`)
Native macOS / Darwin `kqueue` async reactor sharing `Completion` and `Stats` layouts with `Iocp` and `StackClass` helpers with `Uring`. `post()` is cross-thread safe (wakes `kevent` via `EVFILT_USER`); all other methods are single-owner / externally synchronized.

- `init(gpa, InitOptions) !Kqueue`, `deinit(*Kqueue)`, `stats(*const Kqueue) Stats`, `stackClassForBudget(budget_bytes) StackClass`
- `submitRead(fd, key, user_data) !OpId`, `submitWrite(fd, key, user_data) !OpId`, `cancelOp(op_id) bool`
- `post(key, user_data, bytes_transferred) !void`, `scheduleTimer(delay_ns, user_data) !TimerId`, `cancelTimer(id) bool`, `poll(out: []Completion, timeout_ms: ?u32) !usize`

### `Iocp` (`lib/std/zest/iocp.zig`)
Native Windows I/O Completion Port reactor (`kernel32.dll` / `ws2_32.dll`, zero libc) sharing `Completion` and `Stats` layouts with `Kqueue`. `post()` is cross-thread safe; all other methods are single-owner / externally synchronized.

- `init(gpa, InitOptions) !Iocp`, `deinit(*Iocp)`, `stats(*const Iocp) Stats`, `stackClassForBudget(budget_bytes) StackClass`
- `associateHandle(handle, key)`, `submitReadFile(...)`, `submitWriteFile(...)`, `submitWsaRecv(...)`, `submitWsaSend(...)`, `cancelOp(handle, op_id) bool`
- `post(key, user_data, bytes_transferred) !void`, `scheduleTimer(delay_ns, user_data) !TimerId`, `cancelTimer(id) bool`, `poll(out: []Completion, timeout_ms: ?u32) !usize`

---

## Profiling (`std.zest.pprof`)

Zero-privilege, libc-free Go-style CPU and heap/allocator profiler (`lib/std/zest/pprof.zig`) emitting standard Google `perftools.profiles.Profile` protobuf (`.pb`), gzip-compressed `.pb.gz` (directly consumable by `go tool pprof`), and built-in `pprof -top` text tables. Works under `perf_event_paranoid=4` and inside unprivileged containers. See [Profiling CPU & Heap Memory with `std.zest.pprof`](../guides/profile-with-pprof.md).

### `CpuProfile`
Async-signal-safe Linux CPU sampler (`SIGPROF` + `ITIMER_PROF`) using a lock-free static BSS ring buffer and frame-pointer unwinding (`x86`, `x86_64`, `aarch64`). **Process-wide singleton** while running (`error.AlreadyRunning` on concurrent `start`, cleanly restartable after `stop()`).

- `CpuProfile.start(gpa, .{ .hz = 250, .symbolize = true }) !CpuProfile` (`hz` in `1..4000`, Linux only).
- `stop(*CpuProfile) !Profile` — disarms `ITIMER_PROF`, waits for in-flight signal handlers, resolves `/proc/self/maps` + `/proc/self/exe` ELF64 `.symtab`/`.strtab` symbols, and returns an owned `Profile`.

### `AllocProfiler`
Thread-safe, cross-platform `std.mem.Allocator` wrapper tracking `alloc_objects`, `alloc_space`, `inuse_objects`, and `inuse_space` per call stack.

- `AllocProfiler.init(backing, .{ .sample_rate = 0, .seed = ..., .max_stack_depth = 32, .symbolize = true }) AllocProfiler` — `sample_rate == 0` is 100% exact; `> 0` enables deterministic Poisson byte-interval sampling.
- `allocator(*AllocProfiler) std.mem.Allocator`, `stats(*AllocProfiler) AllocProfiler.Totals`, `snapshot(*AllocProfiler, gpa) !Profile`, `deinit(*AllocProfiler) void`.

### `Profile` Output
- `writePb(w)` / `writePbGz(w)` — stream uncompressed `.pb` or gzip-compressed `.pb.gz`.
- `writeFile(io, path)` — writes a gzip-compressed `.pb.gz` profile directly to `path`.
- `formatTop(w, max_entries)` — renders a `pprof -top` summary table.
- `deinit(*Profile)` — frees profile buffers.

---

## GPU Compute, Auto-Scheduling & Zero-Sync Tracing (`std.zest.gpu`, `std.zest.gpu.trace`)

Zero-LLVM, descriptor-free GPU compute stack written around one Core `.zest` kernel language (`-fzest`) targeting NVIDIA PTX 7.8, AMD AMDGCN `.hsaco`, Apple Metal MSL 2.4, Vulkan SPIR-V 1.6, deterministic `SimGpu`, and SIMD CPU execution:

- **`std.zest.gpu` & `std.zest.gpu.kernel`:** `GlobalSlice`, `ConstGlobalSlice` (`len`, `isAligned`, global `u32`/`u64` atomics), `SharedBuf` (`cpAsync16FromGlobal`, `ldMatrixX4*`, `ldMatrixX2*`), `PushRoot`, `Dispatch` (`groupIdZ`, `cpAsyncCommit`/`cpAsyncWaitGroup`, `mmaM16N8K16F16*`, `quadAdd`/`quadMax`, `packF16x2`, `f16ToF32`), Layer 0 `Device` (`SimGpu` / Vulkan 1.2+), `DevicePtr`, `gpu.Buffer` (alias `GpuBuffer`), `gpu.Arena` (alias `GpuArena`), bare-metal AMD `kfd.KfdDevice`, and `layout.Layout`/`Swizzle`.
- **`std.zest.gpu.cuda`:** Pure-Zest dynamic NVIDIA CUDA Driver API (`dlopen("libcuda.so.1")`, zero CUDA SDK/nvcc/LLVM) with `Device` (alias `CudaDevice`), `Error` (alias `CudaError`), `Buffer(T)` (`uploadAt`), `Module.loadPtx`, `Function` (`setMaxDynamicSharedBytes`, `launchWithShared`), and `Event`.
- **`std.zest.gpu.schedule` (`schedule.zest`):** Pure Core `.zest` capability descriptors (`DeviceCaps`, `CpuDeviceCaps`), composable schedule enums/structs (`GemmSchedule`, `GemvSchedule`, `MmaGemmSchedule`, `HeteroPlan`, `OpProfile`), and zero-allocation rankers (`rankGemmSchedules`, `rankGemvSchedules`, `rankMmaGemmSchedules`, `rankHeteroPlans`).
- **`std.zest.gpu.autotune` (`autotune.zig`):** 3-OS atomic disk-cached auto-tuner (`CacheKey`, `TunePolicy`, `TuneSource`, `tune()`, `resolveDefaultCacheDir()`).
- **`std.zest.gpu.graph` (`graph.zest`):** Pure Core `.zest` fixed-capacity lazy compute-graph op-fusion (`fuse()`) and 256-byte-aligned largest-first interval-coloring `GpuArena` planner (`planMemory()`, `verifyArenaPlan()`).
- **`std.zest.gpu.cpu_exec` (`cpu_exec.zig`):** `detectHostCpuCaps()`, zero-fallback `ZestSSA` SIMD `gemmF32Rows`, `q4GemvRows`, `moeExpertsQ4`, and concurrent `runHeteroSplit()`.
- **`std.zest.gpu.trace` (`trace.zest`):** Zero-sync Wave64 hardware execution tracer (`TraceSession`, `DispatchMeta`, `HostSpan`, `WaveRecord`, `KernargTrailer`, `ClockCalib`, `TraceSummary`, `PerfettoOptions`, `writeSummaryTable`, `writeSummaryJson`, `writePerfettoJson`, `writePerfettoProtoGz`).

See [GPU Kernel & Runtime API Reference](gpu-kernel-api.md), [Portable GPU Auto-Scheduling, Graph Fusion & Hetero CPU+GPU](../guides/portable-gpu-autosched.md), and [GPU Trace Reference](gpu-trace.md).
