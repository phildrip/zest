//! Single-threaded deterministic cooperative-fiber `std.Io` simulation runtime.
//!
//! Why: Because every concurrency primitive in Zig 0.17 and Zest (`Future`, `TaskGroup`,
//! `Channel`, `AsyncMutex`, `selectFirst`, `Io.Mutex`, `Io.Condition`, `Io.Event`,
//! `Io.Queue`, `Io.Select`, `sleep`, `now`, `random`) flows through the `std.Io` capability,
//! replacing the runtime with a deterministic single-threaded fiber scheduler unlocks
//! bit-for-bit reproducible concurrency testing, instant virtual time travel, and seeded
//! interleaving exploration with zero OS threads and zero real sleeps.
//!
//! How:
//! - Embeds the root fiber directly in `SimIo` (infallible `init`, zero allocations until
//!   the first task or timer is used) and spawns child fibers onto 16-byte-aligned stacks
//!   allocated from `gpa` and recycled via an O(1) free list.
//! - Uses Zig 0.17's `std.Io.fiber.contextSwitch` (supporting x86_64, aarch64, and riscv64)
//!   with exact ABI stack alignment at fiber entry and deferred reaping of finished group
//!   fibers on the next resumed fiber's stack.
//! - Maintains flat, cache-friendly scheduler structures (contiguous ready queue, indexed
//!   binary min-heap for O(log n) timer insert/pop/cancel, and intrusive doubly-linked
//!   futex wait queues keyed by address) with capacity pre-reserved at spawn time so hot-path
//!   yields, wakes, and cancellations never allocate or fail with OOM.
//! - Advances virtual time instantaneously to the earliest pending timer whenever no fiber
//!   is runnable, and detects deadlocks immediately when all fibers are blocked with no
//!   pending timers.

const std = @import("../std.zig");
const builtin = @import("builtin");
const Io = std.Io;
const Dir = Io.Dir;
const File = Io.File;
const net = Io.net;
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const assert = std.debug.assert;

/// Single-threaded deterministic cooperative-fiber `std.Io` runtime.
///
/// Ownership & Pinning:
/// - `SimIo` is an affine heap owner: always pair `SimIo.init(gpa, opts)` with `defer sim.deinit();`.
/// - `SimIo.init` does not store self-referential pointers, so the returned struct may be moved
///   freely until `sim.io()` is called. Once `sim.io()` is handed out, `sim` must stay at a
///   stable address until `sim.deinit()` (after all tasks using `io` have finished).
pub const SimIo = struct {
    /// Scheduling policy used to pick the next runnable fiber from the ready queue.
    pub const ScheduleStrategy = enum {
        /// Seeded PRNG selection from runnable fibers and random yield points on spawn/wake.
        random,
        /// Deterministic first-in, first-out queue order.
        fifo,
        /// Deterministic last-in, first-out stack order.
        lifo,
    };

    /// Configuration options for a `SimIo` simulation instance.
    pub const Options = struct {
        /// Deterministic 64-bit seed driving both scheduler choices and `io.random`/`randomSecure`.
        seed: u64 = 0,
        /// Ready-queue selection policy.
        schedule_strategy: ScheduleStrategy = .random,
        /// Starting virtual timestamp in nanoseconds for all clocks.
        initial_time_ns: i96 = 0,
        /// Stack size in bytes allocated per spawned fiber (clamped to at least 16 KiB and 16-byte aligned).
        fiber_stack_size: usize = 64 * 1024,
        /// Optional deterministic livelock budget (`0` = unlimited; non-zero panics once exceeded).
        max_context_switches: u64 = 0,
        /// When `true`, maps each fiber stack with a leading `PROT_NONE` OS guard page via
        /// POSIX `mmap`/`mprotect` so stack overflow traps deterministically instead of corrupting
        /// adjacent heap memory (falls back cleanly to `gpa` on non-POSIX targets). Defaults to
        /// `false` so `std.testing.allocator` tracks all stack memory by default.
        guard_pages: bool = false,
        /// When `true`, paints each fiber's usable stack with `0xA5` sentinel bytes before entry
        /// and scans upward from the stack bottom upon completion to record exact peak stack
        /// usage in `Stats.peak_fiber_stack_bytes` and `Stats.last_fiber_stack_bytes`.
        measure_stack_watermark: bool = false,
        /// Optional upper bound (in nanoseconds) of deterministic PRNG jitter added to future
        /// virtual timers in `sleep` and `futexWait` (`0` = disabled). Draws from a dedicated
        /// jitter PRNG stream seeded from `seed` so `io.random`/`randomSecure` stay independent.
        /// Saturates safely in `i96`; zero or already-elapsed deadlines stay immediate yields/returns.
        timer_jitter_ns: u64 = 0,
    };

    /// Runtime observability counters collected during a simulation run.
    pub const Stats = struct {
        context_switches: u64 = 0,
        tasks_spawned: u64 = 0,
        tasks_completed: u64 = 0,
        tasks_canceled: u64 = 0,
        virtual_sleeps: u64 = 0,
        futex_waits: u64 = 0,
        futex_wakes: u64 = 0,
        current_time_ns: i96 = 0,
        /// Highest single-fiber stack usage observed when `measure_stack_watermark = true`.
        peak_fiber_stack_bytes: usize = 0,
        /// Most recently completed fiber's stack usage when `measure_stack_watermark = true`.
        last_fiber_stack_bytes: usize = 0,
        /// Rolling 64-bit deterministic execution digest covering task spawns, context switches,
        /// virtual clock advances, timer expiries, futex wakes, and task cancellations.
        trace_hash: u64 = 0,
    };

    const min_fiber_stack_size: usize = 16 * 1024;
    const inline_payload_size: usize = 128;
    const stack_watermark_sentinel: u8 = 0xA5;
    /// True iff `std.posix.mmap` / `std.posix.system.mprotect` / `std.posix.munmap` are available.
    ///
    /// Why: In Zig 0.17 (`lib/std/posix.zig`), `std.posix.system` resolves to `std.os.linux`
    /// on Linux and to `std.c` on other POSIX OSes only when `builtin.link_libc` is true.
    /// Gating non-Linux POSIX targets on `builtin.link_libc` ensures `SimIo` compiles cleanly
    /// on non-libc BSD/Darwin builds even when `guard_pages = false`.
    const supports_posix_guard_pages = (builtin.os.tag == .linux) or
        (builtin.link_libc and switch (builtin.os.tag) {
            .macos, .freebsd, .netbsd, .openbsd, .dragonfly => true,
            else => false,
        });

    /// Backing allocation for a cooperative fiber stack.
    ///
    /// Why: Unifies `gpa`-allocated stacks and POSIX `mmap`-backed guarded stacks
    /// (`[PROT_NONE guard page | PROT_READ|WRITE usable stack]`) in a flat 4-word value with
    /// zero auxiliary heap indirection. Tracking `dirty_bytes` lets stack recycling repaint
    /// only the suffix actually touched by the previous fiber when watermark tracking is on.
    const FiberStack = struct {
        usable: []align(16) u8 = &.{},
        /// Leading `PROT_NONE` guard region size in bytes (`0` iff backed by `SimIo.gpa`).
        guard_bytes: usize = 0,
        /// High-water suffix bytes from the top of `usable` that may differ from `0xA5`.
        dirty_bytes: usize = 0,
    };

    /// Small-buffer-optimized byte storage supporting arbitrary runtime size and alignment.
    ///
    /// Why: Avoids Zig 0.17 `Uring`/`Dispatch`'s hardcoded 512B/1024B context/result caps
    /// while eliminating extra heap allocations for the common <= 128B, <= 16B-aligned case.
    const PayloadBuf = struct {
        inline_bytes: [inline_payload_size]u8 align(16) = undefined,
        heap_ptr: ?[*]u8 = null,
        len: usize = 0,
        alignment: Alignment = .@"1",

        fn initEmpty(gpa: Allocator, len: usize, alignment: Alignment) Allocator.Error!PayloadBuf {
            if (len == 0) {
                return .{
                    .heap_ptr = null,
                    .len = 0,
                    .alignment = alignment,
                };
            }
            if (len <= inline_payload_size and alignment.compare(.lte, .@"16")) {
                return .{
                    .heap_ptr = null,
                    .len = len,
                    .alignment = alignment,
                };
            }
            const raw = gpa.rawAlloc(len, alignment, @returnAddress()) orelse return error.OutOfMemory;
            return .{
                .heap_ptr = raw,
                .len = len,
                .alignment = alignment,
            };
        }

        fn initCopy(gpa: Allocator, src: []const u8, alignment: Alignment) Allocator.Error!PayloadBuf {
            var buf = try initEmpty(gpa, src.len, alignment);
            if (src.len > 0) {
                @memcpy(buf.slice(), src);
            }
            return buf;
        }

        fn slice(self: *PayloadBuf) []u8 {
            if (self.len == 0) return &.{};
            if (self.heap_ptr) |p| return p[0..self.len];
            return self.inline_bytes[0..self.len];
        }

        fn ptr(self: *PayloadBuf) *anyopaque {
            if (self.len == 0) return @ptrFromInt(self.alignment.toByteUnits());
            if (self.heap_ptr) |p| return @ptrCast(p);
            return @ptrCast(&self.inline_bytes);
        }

        fn constPtr(self: *const PayloadBuf) *const anyopaque {
            if (self.len == 0) return @ptrFromInt(self.alignment.toByteUnits());
            if (self.heap_ptr) |p| return @ptrCast(p);
            return @ptrCast(&self.inline_bytes);
        }

        fn deinit(self: *PayloadBuf, gpa: Allocator) void {
            if (self.heap_ptr) |p| {
                gpa.rawFree(p[0..self.len], self.alignment, @returnAddress());
            }
            self.heap_ptr = null;
            self.len = 0;
        }
    };

    const FiberKind = enum {
        root,
        future,
        group,
    };

    const FiberState = enum {
        running,
        runnable,
        sleeping,
        futex_wait,
        awaiting_future,
        awaiting_group,
        finished,
    };

    const WakeReason = enum {
        none,
        timer,
        futex,
        canceled,
        completed,
    };

    const StartFn = union(enum) {
        none: void,
        future: *const fn (context: *const anyopaque, result: *anyopaque) void,
        group: *const fn (context: *const anyopaque) void,
    };

    /// Per-task cooperative fiber control block.
    ///
    /// Intrusive links (`group_prev`/`group_next`, `futex_prev`/`futex_next`, and `timer_index`)
    /// keep wait-queue unlinking and timer cancellation O(1) / O(log n) with zero auxiliary
    /// node allocations.
    const Fiber = struct {
        sim: *SimIo = undefined,
        /// Deterministic monotonic task identifier (`0` for root fiber, `1..` for spawned fibers).
        /// Used for `trace_hash` so digests never depend on ASLR pointer addresses.
        id: u64 = 0,
        context: Io.fiber.Context = undefined,
        stack: FiberStack = .{},
        kind: FiberKind = .root,
        state: FiberState = .running,
        wake_reason: WakeReason = .none,

        cancel_requested: bool = false,
        cancel_acknowledged: bool = false,
        cancel_protection: Io.CancelProtection = .unblocked,
        wait_cancelable: bool = false,

        awaiter: ?*Fiber = null,
        awaiting_group: ?*GroupState = null,

        group_state: ?*GroupState = null,
        group_prev: ?*Fiber = null,
        group_next: ?*Fiber = null,

        futex_addr: usize = 0,
        futex_prev: ?*Fiber = null,
        futex_next: ?*Fiber = null,

        timer_index: ?usize = null,

        start: StartFn = .{ .none = {} },
        context_buf: PayloadBuf = .{},
        result_buf: PayloadBuf = .{},

        /// Returns true iff cancellation is neither user-blocked nor already acknowledged.
        /// Mirrors Zig 0.17 `Uring.Fiber.CancelProtection.check() == .unblocked`.
        inline fn isCancelUnblocked(self: *const Fiber) bool {
            return self.cancel_protection == .unblocked and !self.cancel_acknowledged;
        }

        /// Consumes a pending unblocked cancellation request (one-shot) and returns true.
        inline fn consumeCancelIfUnblocked(self: *Fiber) bool {
            if (self.cancel_requested and self.isCancelUnblocked()) {
                self.cancel_acknowledged = true;
                return true;
            }
            return false;
        }
    };

    /// Heap-allocated tracking block for a non-empty `std.Io.Group`, stored in `group.token`.
    /// Destroyed automatically as soon as the final member fiber exits (`active_count == 0`).
    const GroupState = struct {
        group: *Io.Group,
        head: ?*Fiber = null,
        tail: ?*Fiber = null,
        active_count: usize = 0,
        awaiter: ?*Fiber = null,
        awaiter_is_cancel: bool = false,
        cancel_requested: bool = false,
    };

    /// Intrusive doubly-linked queue of fibers parked in `futexWait` on a specific address.
    const FutexQueue = struct {
        head: ?*Fiber = null,
        tail: ?*Fiber = null,
        len: usize = 0,

        fn pushBack(self: *FutexQueue, fiber: *Fiber) void {
            assert(fiber.futex_prev == null and fiber.futex_next == null);
            fiber.futex_prev = self.tail;
            fiber.futex_next = null;
            if (self.tail) |t| {
                t.futex_next = fiber;
            } else {
                self.head = fiber;
            }
            self.tail = fiber;
            self.len += 1;
        }

        fn remove(self: *FutexQueue, fiber: *Fiber) void {
            if (fiber.futex_prev) |prev| {
                prev.futex_next = fiber.futex_next;
            } else {
                assert(self.head == fiber);
                self.head = fiber.futex_next;
            }
            if (fiber.futex_next) |next| {
                next.futex_prev = fiber.futex_prev;
            } else {
                assert(self.tail == fiber);
                self.tail = fiber.futex_prev;
            }
            fiber.futex_prev = null;
            fiber.futex_next = null;
            assert(self.len > 0);
            self.len -= 1;
        }

        fn popAt(self: *FutexQueue, index: usize) *Fiber {
            assert(index < self.len);
            var cur = self.head.?;
            var i: usize = 0;
            while (i < index) : (i += 1) {
                cur = cur.futex_next.?;
            }
            self.remove(cur);
            return cur;
        }
    };

    /// Entry in the indexed binary min-heap of pending virtual timers.
    const TimerEntry = struct {
        deadline_ns: i96,
        seq: u64,
        fiber: *Fiber,

        inline fn lessThan(a: TimerEntry, b: TimerEntry) bool {
            if (a.deadline_ns != b.deadline_ns) return a.deadline_ns < b.deadline_ns;
            return a.seq < b.seq;
        }
    };

    const TraceEvent = enum(u64) {
        task_spawn = 1,
        context_switch = 2,
        clock_advance = 3,
        timer_expiry = 4,
        futex_wake = 5,
        task_cancel = 6,
    };

    const trace_hash_init: u64 = 0xcbf29ce484222325;

    gpa: Allocator,
    options: Options,
    effective_stack_size: usize,

    root_fiber: Fiber,
    /// `null` means `&self.root_fiber` (avoids storing self-pointer during `init` by-value return).
    current_fiber: ?*Fiber,
    /// Group fiber awaiting destruction on the next resumed fiber's stack.
    reap_fiber: ?*Fiber,
    live_fibers: usize,
    next_task_id: u64,

    ready_queue: std.ArrayListUnmanaged(*Fiber),
    ready_head: usize,
    timers: std.ArrayListUnmanaged(TimerEntry),
    next_timer_seq: u64,
    futex_queues: std.AutoHashMapUnmanaged(usize, FutexQueue),
    free_stacks: std.ArrayListUnmanaged(FiberStack),
    /// Count of live POSIX `mmap` guarded stacks (asserted `0` in `deinit` to prove zero VM leaks).
    mapped_stacks: usize,

    sched_rng: std.Random.DefaultPrng,
    user_rng: std.Random.DefaultPrng,
    jitter_rng: std.Random.DefaultPrng,

    current_time_ns: i96,
    trace_hash: u64,
    stats_data: Stats,

    /// Initializes a deterministic simulation runtime with zero upfront heap allocations.
    ///
    /// Why: Returning `SimIo` infallibly by value matches `std.Io.Threaded.init` and lets
    /// callers write `var sim = SimIo.init(gpa, .{ .seed = 42 }); defer sim.deinit();`
    /// without error-handling boilerplate before handing out `sim.io()`.
    pub fn init(gpa: Allocator, options: Options) SimIo {
        const clamped_stack = @max(options.fiber_stack_size, min_fiber_stack_size);
        // Saturating add + alignBackward prevents usize overflow when `fiber_stack_size` is near `maxInt(usize)`.
        const aligned_stack = std.mem.alignBackward(usize, clamped_stack +| 15, 16);
        return .{
            .gpa = gpa,
            .options = options,
            .effective_stack_size = aligned_stack,
            .root_fiber = .{},
            .current_fiber = null,
            .reap_fiber = null,
            .live_fibers = 0,
            .next_task_id = 1,
            .ready_queue = .empty,
            .ready_head = 0,
            .timers = .empty,
            .next_timer_seq = 0,
            .futex_queues = .empty,
            .free_stacks = .empty,
            .mapped_stacks = 0,
            .sched_rng = std.Random.DefaultPrng.init(options.seed),
            .user_rng = std.Random.DefaultPrng.init(options.seed ^ 0x9E37_79B9_7F4A_7C15),
            .jitter_rng = std.Random.DefaultPrng.init(options.seed ^ 0xBF58_476D_1CE4_E5B9),
            .current_time_ns = options.initial_time_ns,
            .trace_hash = trace_hash_init,
            .stats_data = .{},
        };
    }

    /// Releases all recycled fiber stacks and scheduler tables.
    ///
    /// Asserts that all spawned tasks have completed/been joined (`live_fibers == 0`) and
    /// that `deinit` is invoked on the root fiber.
    pub fn deinit(self: *SimIo) void {
        assert(self.current_fiber == null);
        self.reapFinishedFiber();
        assert(self.live_fibers == 0);
        assert(self.timers.items.len == 0);
        assert(self.futex_queues.count() == 0);

        for (self.free_stacks.items) |stack| {
            self.freeStack(stack);
        }
        assert(self.mapped_stacks == 0);
        self.free_stacks.deinit(self.gpa);
        self.ready_queue.deinit(self.gpa);
        self.timers.deinit(self.gpa);
        self.futex_queues.deinit(self.gpa);
        self.* = undefined;
    }

    /// Returns the `std.Io` capability backed by this simulation runtime.
    pub fn io(self: *SimIo) Io {
        self.root_fiber.sim = self;
        return .{
            .userdata = self,
            .vtable = &vtable,
        };
    }

    /// Returns the current virtual clock timestamp in nanoseconds.
    pub fn nowNs(self: *const SimIo) i96 {
        return self.current_time_ns;
    }

    /// Returns the rolling 64-bit deterministic execution digest accumulated so far.
    ///
    /// Why: Enables O(1), zero-allocation determinism verification and replay auditing
    /// across chaos seeds. Two runs with identical `seed` and workload produce bit-for-bit
    /// identical digests; distinct interleavings or timer jitters produce distinct digests.
    pub fn traceHash(self: *const SimIo) u64 {
        return self.trace_hash;
    }

    /// Returns a snapshot of simulation statistics including the current virtual clock
    /// and rolling execution `trace_hash`.
    pub fn stats(self: *const SimIo) Stats {
        var out = self.stats_data;
        out.current_time_ns = self.current_time_ns;
        out.trace_hash = self.trace_hash;
        return out;
    }

    /// Mixes a 64-bit word into a rolling trace digest using FNV-1a prime multiplication
    /// followed by a splitmix64 avalanche finalizer so sequential task IDs and small
    /// timestamps diffuse uniformly across all 64 bits with zero allocations.
    inline fn mixTraceU64(h: u64, x: u64) u64 {
        var z = (h ^ x) *% 0x100000001b3;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }

    inline fn recordTrace1(self: *SimIo, event: TraceEvent, a: u64) void {
        const h = mixTraceU64(self.trace_hash, @backingInt(event));
        self.trace_hash = mixTraceU64(h, a);
    }

    inline fn recordTrace2(self: *SimIo, event: TraceEvent, a: u64, b: u64) void {
        var h = mixTraceU64(self.trace_hash, @backingInt(event));
        h = mixTraceU64(h, a);
        self.trace_hash = mixTraceU64(h, b);
    }

    // -------------------------------------------------------------------------
    // Core Fiber Scheduler & Context Switching
    // -------------------------------------------------------------------------

    inline fn fromUserdata(userdata: ?*anyopaque) *SimIo {
        return @ptrCast(@alignCast(userdata.?));
    }

    inline fn currentFiber(self: *SimIo) *Fiber {
        return self.current_fiber orelse &self.root_fiber;
    }

    inline fn readyLen(self: *const SimIo) usize {
        return self.ready_queue.items.len - self.ready_head;
    }

    fn enqueueReady(self: *SimIo, fiber: *Fiber) void {
        assert(fiber.state == .runnable);
        if (self.ready_queue.items.len == self.ready_queue.capacity and self.ready_head > 0) {
            // Compact consumed FIFO prefix in-place before appending so pre-reserved
            // capacity >= live_fibers + 2 never overflows on hot paths.
            const live = self.readyLen();
            if (live > 0) {
                std.mem.copyForwards(*Fiber, self.ready_queue.items[0..live], self.ready_queue.items[self.ready_head..]);
            }
            self.ready_queue.items.len = live;
            self.ready_head = 0;
        }
        self.ready_queue.appendAssumeCapacity(fiber);
    }

    fn popNextRunnable(self: *SimIo) ?*Fiber {
        const len = self.readyLen();
        if (len == 0) return null;

        const chosen: *Fiber = switch (self.options.schedule_strategy) {
            .fifo => blk: {
                const f = self.ready_queue.items[self.ready_head];
                self.ready_head += 1;
                break :blk f;
            },
            .lifo => self.ready_queue.pop().?,
            .random => blk: {
                const offset = self.sched_rng.random().uintLessThan(usize, len);
                const idx = self.ready_head + offset;
                const last = self.ready_queue.items.len - 1;
                const f = self.ready_queue.items[idx];
                self.ready_queue.items[idx] = self.ready_queue.items[last];
                self.ready_queue.items.len = last;
                break :blk f;
            },
        };
        if (self.ready_head == self.ready_queue.items.len) {
            self.ready_head = 0;
            self.ready_queue.items.len = 0;
        }
        return chosen;
    }

    /// Ensures scheduler tables have room for the root fiber even before any child spawn.
    fn ensureRootCapacity(self: *SimIo) void {
        const needed = self.live_fibers + 2;
        if (self.ready_queue.capacity < needed) {
            self.ready_queue.ensureTotalCapacity(self.gpa, needed) catch @panic("SimIo: out of memory resizing ready queue");
        }
        if (self.timers.capacity < needed) {
            self.timers.ensureTotalCapacity(self.gpa, needed) catch @panic("SimIo: out of memory resizing timer heap");
        }
        if (self.futex_queues.capacity() < needed) {
            self.futex_queues.ensureTotalCapacity(self.gpa, @intCast(needed)) catch @panic("SimIo: out of memory resizing futex table");
        }
    }

    fn ensureSpawnCapacity(self: *SimIo) Allocator.Error!void {
        const needed = self.live_fibers + 3;
        try self.ready_queue.ensureTotalCapacity(self.gpa, needed);
        try self.timers.ensureTotalCapacity(self.gpa, needed);
        try self.futex_queues.ensureTotalCapacity(self.gpa, @intCast(needed));
    }

    fn allocStack(self: *SimIo) Allocator.Error!FiberStack {
        if (comptime supports_posix_guard_pages) {
            comptime assert(std.heap.page_size_min >= 16);
            if (self.options.guard_pages) {
                const page_size = std.heap.pageSize();
                assert(std.math.isPowerOfTwo(page_size));
                assert(page_size >= std.heap.page_size_min);
                // Guard against usize overflow when rounding up and prepending the guard page.
                const max_usable = std.mem.alignBackward(usize, std.math.maxInt(usize) - page_size, page_size);
                if (self.effective_stack_size > max_usable) return error.OutOfMemory;
                const usable_len = std.mem.alignForward(usize, self.effective_stack_size, page_size);
                const total_len = usable_len + page_size;

                // Map entire region PROT_NONE first so the leading guard page is never committed,
                // then mark only the upper usable stack pages read/write.
                const mapped = std.posix.mmap(
                    null,
                    total_len,
                    .{},
                    .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                    -1,
                    0,
                ) catch return error.OutOfMemory;
                errdefer std.posix.munmap(mapped);

                const usable_region: []align(std.heap.page_size_min) u8 = @alignCast(mapped[page_size..total_len]);
                const rw: std.posix.PROT = .{ .READ = true, .WRITE = true };
                switch (std.posix.errno(std.posix.system.mprotect(usable_region.ptr, usable_region.len, rw))) {
                    .SUCCESS => {},
                    else => return error.OutOfMemory,
                }
                self.mapped_stacks += 1;
                return .{
                    .usable = @alignCast(usable_region),
                    .guard_bytes = page_size,
                    .dirty_bytes = usable_region.len,
                };
            }
        }
        const mem = try self.gpa.alignedAlloc(u8, .@"16", self.effective_stack_size);
        return .{
            .usable = mem,
            .guard_bytes = 0,
            .dirty_bytes = mem.len,
        };
    }

    fn freeStack(self: *SimIo, stack: FiberStack) void {
        if (stack.usable.len == 0) return;
        if (comptime supports_posix_guard_pages) {
            if (stack.guard_bytes > 0) {
                const base_addr = @intFromPtr(stack.usable.ptr) - stack.guard_bytes;
                const total_len = stack.usable.len + stack.guard_bytes;
                assert(base_addr % std.heap.page_size_min == 0);
                const mapped: [*]align(std.heap.page_size_min) const u8 = @ptrFromInt(base_addr);
                std.posix.munmap(mapped[0..total_len]);
                assert(self.mapped_stacks > 0);
                self.mapped_stacks -= 1;
                return;
            }
        }
        assert(stack.guard_bytes == 0);
        self.gpa.free(stack.usable);
    }

    fn acquireStack(self: *SimIo) Allocator.Error!FiberStack {
        if (self.free_stacks.pop()) |cached| {
            return cached;
        }
        return self.allocStack();
    }

    fn releaseStack(self: *SimIo, stack: FiberStack) void {
        self.free_stacks.append(self.gpa, stack) catch {
            self.freeStack(stack);
        };
    }

    /// Paints the dirty suffix of `stack.usable` with `0xA5` sentinel bytes before fiber entry
    /// when `measure_stack_watermark` is enabled.
    ///
    /// Why: On a freshly allocated stack, `dirty_bytes == usable.len` so the entire usable stack
    /// is painted. On a recycled stack, every byte below `len - dirty_bytes` was just verified
    /// untouched (`0xA5`) when the previous fiber exited, so repainting only the dirty tail keeps
    /// recycling fast while ensuring each fiber's `last_fiber_stack_bytes` is exact.
    fn prepareStackForRun(self: *const SimIo, stack: *FiberStack) void {
        if (!self.options.measure_stack_watermark) return;
        const len = stack.usable.len;
        const to_paint = @min(stack.dirty_bytes, len);
        @memset(stack.usable[len - to_paint ..], stack_watermark_sentinel);
        stack.dirty_bytes = len;
    }

    /// Scans a `0xA5`-painted downward-growing stack from its lowest address upward using
    /// word-sized (`usize`) comparisons first, returning the exact byte count from the stack
    /// top to the lowest modified byte.
    fn measureStackHighWaterMark(usable: []align(16) const u8) usize {
        const word_size = @sizeOf(usize);
        assert(usable.len % word_size == 0);
        const sentinel_word: usize = @bitCast(@as([word_size]u8, @splat(stack_watermark_sentinel)));
        const words: []const usize = std.mem.bytesAsSlice(usize, usable);

        var first_dirty: usize = usable.len;
        for (words, 0..) |w, wi| {
            if (w != sentinel_word) {
                const base = wi * word_size;
                var bi: usize = 0;
                while (bi < word_size) : (bi += 1) {
                    if (usable[base + bi] != stack_watermark_sentinel) {
                        first_dirty = base + bi;
                        break;
                    }
                }
                break;
            }
        }
        return usable.len - first_dirty;
    }

    fn destroyFiber(self: *SimIo, fiber: *Fiber) void {
        assert(fiber.kind != .root);
        assert(fiber.timer_index == null);
        assert(fiber.futex_addr == 0);
        assert(fiber.group_prev == null and fiber.group_next == null);
        fiber.context_buf.deinit(self.gpa);
        fiber.result_buf.deinit(self.gpa);
        if (fiber.stack.usable.len > 0) {
            if (self.options.measure_stack_watermark) {
                const used = measureStackHighWaterMark(fiber.stack.usable);
                self.stats_data.last_fiber_stack_bytes = used;
                if (used > self.stats_data.peak_fiber_stack_bytes) {
                    self.stats_data.peak_fiber_stack_bytes = used;
                }
                fiber.stack.dirty_bytes = used;
            }
            self.releaseStack(fiber.stack);
            fiber.stack = .{};
        }
        self.gpa.destroy(fiber);
        assert(self.live_fibers > 0);
        self.live_fibers -= 1;
    }

    inline fn reapFinishedFiber(self: *SimIo) void {
        if (self.reap_fiber) |dead| {
            self.reap_fiber = null;
            self.destroyFiber(dead);
        }
    }

    /// Initializes a freshly allocated fiber's CPU context and top-of-stack ABI frame.
    ///
    /// How: Places `*Fiber` in a 16-byte-aligned slot at the high end of the stack.
    /// On x86_64 SysV ABI, sets `rsp = slot_addr - 8` (with a zero return-address sentinel)
    /// so `%rsp % 16 == 8` upon entry to `fiberMain`, matching a `call` instruction.
    fn initFiberContext(fiber: *Fiber) void {
        const stack_end = @intFromPtr(fiber.stack.usable.ptr) + fiber.stack.usable.len;
        assert(stack_end % 16 == 0);
        const slot_addr = stack_end - 16;
        @as(**Fiber, @ptrFromInt(slot_addr)).* = fiber;

        fiber.context = switch (builtin.cpu.arch) {
            .x86_64 => blk: {
                const initial_rsp = slot_addr - @sizeOf(usize);
                @as(*usize, @ptrFromInt(initial_rsp)).* = 0;
                break :blk .{
                    .rsp = initial_rsp,
                    .rbp = 0,
                    .rip = @intFromPtr(&fiberEntry),
                };
            },
            .aarch64 => .{
                .sp = slot_addr,
                .fp = 0,
                .pc = @intFromPtr(&fiberEntry),
            },
            .riscv64 => .{
                .sp = slot_addr,
                .fp = 0,
                .pc = @intFromPtr(&fiberEntry),
            },
            else => |arch| @compileError("SimIo: unsupported architecture: " ++ @tagName(arch)),
        };
    }

    /// Naked assembly trampoline entered on a new fiber's first context switch.
    /// Loads the `*Fiber` pointer from the top-of-stack slot into arg0 while preserving
    /// `Io.fiber.contextSwitch`'s `*const Io.fiber.Switch` in arg1, then tail-jumps to `fiberMain`.
    fn fiberEntry() callconv(.naked) void {
        switch (builtin.cpu.arch) {
            .x86_64 => asm volatile (
                \\ movq 8(%%rsp), %%rdi
                \\ jmp %[fiberMain:P]
                :
                : [fiberMain] "X" (&fiberMain),
            ),
            .aarch64 => asm volatile (
                \\ ldr x0, [sp]
                \\ b %[fiberMain]
                :
                : [fiberMain] "X" (&fiberMain),
            ),
            .riscv64 => asm volatile (
                \\ ld a0, 0(sp)
                \\ tail %[fiberMain]@plt
                :
                : [fiberMain] "X" (&fiberMain),
            ),
            else => |arch| @compileError("SimIo: unsupported architecture: " ++ @tagName(arch)),
        }
    }

    /// Calling convention matching the argument registers populated by `fiberEntry` and
    /// `Io.fiber.contextSwitch`: on x86_64, `fiberEntry` passes `fiber` in `%rdi` and
    /// `contextSwitch` passes `switch_ctx` in `%rsi` (SysV ABI even on Windows targets).
    const fiber_main_cc: std.builtin.CallingConvention = if (builtin.cpu.arch == .x86_64) .{ .x86_64_sysv = .{} } else .c;

    /// Entry point executed on each spawned fiber's stack.
    fn fiberMain(fiber: *Fiber, switch_ctx: *const Io.fiber.Switch) callconv(fiber_main_cc) noreturn {
        _ = switch_ctx;
        const sim = fiber.sim;
        sim.current_fiber = fiber;
        fiber.state = .running;
        sim.reapFinishedFiber();

        switch (fiber.start) {
            .future => |start_fn| start_fn(fiber.context_buf.constPtr(), fiber.result_buf.ptr()),
            .group => |start_fn| start_fn(fiber.context_buf.constPtr()),
            .none => unreachable,
        }

        // Release context storage as soon as the task body returns.
        fiber.context_buf.deinit(sim.gpa);
        sim.stats_data.tasks_completed += 1;
        fiber.state = .finished;

        switch (fiber.kind) {
            .future => {
                if (fiber.awaiter) |awaiter| {
                    fiber.awaiter = null;
                    awaiter.wake_reason = .completed;
                    awaiter.state = .runnable;
                    sim.enqueueReady(awaiter);
                }
            },
            .group => {
                const gs = fiber.group_state.?;
                sim.removeFromGroup(gs, fiber);
                assert(sim.reap_fiber == null);
                sim.reap_fiber = fiber;
            },
            .root => unreachable,
        }

        sim.scheduleNext();
        unreachable;
    }

    /// Selects the next runnable fiber (advancing virtual time if needed), checks livelock
    /// and deadlock invariants, and performs the cooperative context switch.
    fn scheduleNext(self: *SimIo) void {
        self.wakeExpiredTimers();

        if (self.readyLen() == 0) {
            if (self.timers.items.len == 0) {
                @panic("SimIo deadlock detected: all fibers blocked with no pending timers");
            }
            const next_deadline = self.timers.items[0].deadline_ns;
            if (next_deadline > self.current_time_ns) {
                self.current_time_ns = next_deadline;
                const bits: u96 = @bitCast(self.current_time_ns);
                const lo: u64 = @truncate(bits);
                const hi: u64 = @intCast(bits >> 64);
                self.recordTrace2(.clock_advance, lo, hi);
            }
            self.wakeExpiredTimers();
        }

        const next = self.popNextRunnable() orelse
            @panic("SimIo deadlock detected: all fibers blocked with no pending timers");
        self.switchTo(next);
    }

    /// Switches execution from the current fiber to `next` and reaps any finished predecessor.
    fn switchTo(self: *SimIo, next: *Fiber) void {
        const prev = self.currentFiber();
        if (next == prev) {
            prev.state = .running;
            self.reapFinishedFiber();
            return;
        }

        if (self.options.max_context_switches > 0 and
            self.stats_data.context_switches >= self.options.max_context_switches)
        {
            @panic("SimIo livelock budget exceeded: max_context_switches reached");
        }
        self.stats_data.context_switches += 1;
        self.recordTrace2(.context_switch, prev.id, next.id);
        // Keep root fiber normalized to `null` so `SimIo` never retains a stale `&self.root_fiber`
        // self-pointer if moved by value after all tasks complete.
        self.current_fiber = if (next == &self.root_fiber) null else next;
        next.state = .running;

        const sw: Io.fiber.Switch = .{
            .old = &prev.context,
            .new = &next.context,
        };
        _ = Io.fiber.contextSwitch(&sw);

        // Resumed back onto `prev`.
        self.current_fiber = if (prev == &self.root_fiber) null else prev;
        prev.state = .running;
        self.reapFinishedFiber();
    }

    /// Cooperatively yields the current fiber back onto the ready queue when other fibers are ready.
    fn yieldCooperative(self: *SimIo) void {
        if (self.readyLen() == 0) return;
        const cur = self.currentFiber();
        cur.state = .runnable;
        self.enqueueReady(cur);
        self.scheduleNext();
    }

    /// Under `.random` scheduling, probabilistically yields to explore additional interleavings.
    inline fn maybeRandomYield(self: *SimIo) void {
        if (self.options.schedule_strategy == .random and
            self.readyLen() > 0 and
            self.sched_rng.random().boolean())
        {
            self.yieldCooperative();
        }
    }

    // -------------------------------------------------------------------------
    // Indexed Binary Min-Heap for Virtual Timers (O(log n) insert / pop / remove)
    // -------------------------------------------------------------------------

    fn timerSwap(self: *SimIo, a: usize, b: usize) void {
        const tmp = self.timers.items[a];
        self.timers.items[a] = self.timers.items[b];
        self.timers.items[b] = tmp;
        self.timers.items[a].fiber.timer_index = a;
        self.timers.items[b].fiber.timer_index = b;
    }

    fn timerSiftUp(self: *SimIo, start_idx: usize) void {
        var idx = start_idx;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (!TimerEntry.lessThan(self.timers.items[idx], self.timers.items[parent])) break;
            self.timerSwap(idx, parent);
            idx = parent;
        }
    }

    fn timerSiftDown(self: *SimIo, start_idx: usize) void {
        const len = self.timers.items.len;
        var idx = start_idx;
        while (true) {
            const left = idx * 2 + 1;
            if (left >= len) break;
            const right = left + 1;
            var smallest = left;
            if (right < len and TimerEntry.lessThan(self.timers.items[right], self.timers.items[left])) {
                smallest = right;
            }
            if (!TimerEntry.lessThan(self.timers.items[smallest], self.timers.items[idx])) break;
            self.timerSwap(idx, smallest);
            idx = smallest;
        }
    }

    fn timerInsert(self: *SimIo, fiber: *Fiber, deadline_ns: i96) void {
        assert(fiber.timer_index == null);
        const seq = self.next_timer_seq;
        self.next_timer_seq += 1;
        const idx = self.timers.items.len;
        self.timers.appendAssumeCapacity(.{
            .deadline_ns = deadline_ns,
            .seq = seq,
            .fiber = fiber,
        });
        fiber.timer_index = idx;
        self.timerSiftUp(idx);
    }

    fn timerPopMin(self: *SimIo) ?TimerEntry {
        if (self.timers.items.len == 0) return null;
        const min_entry = self.timers.items[0];
        min_entry.fiber.timer_index = null;
        const last_idx = self.timers.items.len - 1;
        if (last_idx == 0) {
            self.timers.items.len = 0;
            return min_entry;
        }
        self.timers.items[0] = self.timers.items[last_idx];
        self.timers.items[0].fiber.timer_index = 0;
        self.timers.items.len = last_idx;
        self.timerSiftDown(0);
        return min_entry;
    }

    fn timerRemove(self: *SimIo, fiber: *Fiber) void {
        const idx = fiber.timer_index orelse return;
        assert(self.timers.items[idx].fiber == fiber);
        fiber.timer_index = null;
        const last_idx = self.timers.items.len - 1;
        if (idx == last_idx) {
            self.timers.items.len = last_idx;
            return;
        }
        self.timers.items[idx] = self.timers.items[last_idx];
        self.timers.items[idx].fiber.timer_index = idx;
        self.timers.items.len = last_idx;
        self.timerSiftUp(idx);
        self.timerSiftDown(idx);
    }

    fn wakeExpiredTimers(self: *SimIo) void {
        while (self.timers.items.len > 0 and self.timers.items[0].deadline_ns <= self.current_time_ns) {
            const entry = self.timerPopMin().?;
            const fiber = entry.fiber;
            if (fiber.state == .futex_wait) {
                self.unlinkFromFutexQueue(fiber);
            } else {
                assert(fiber.state == .sleeping);
            }
            fiber.wake_reason = .timer;
            fiber.state = .runnable;
            self.recordTrace1(.timer_expiry, fiber.id);
            self.enqueueReady(fiber);
        }
    }

    // -------------------------------------------------------------------------
    // Futex Wait-Queue Helpers
    // -------------------------------------------------------------------------

    fn unlinkFromFutexQueue(self: *SimIo, fiber: *Fiber) void {
        const addr = fiber.futex_addr;
        assert(addr != 0);
        const q = self.futex_queues.getPtr(addr).?;
        q.remove(fiber);
        fiber.futex_addr = 0;
        if (q.len == 0) {
            _ = self.futex_queues.remove(addr);
        }
    }

    // -------------------------------------------------------------------------
    // Group & Cancellation Helpers
    // -------------------------------------------------------------------------

    fn addToGroup(self: *SimIo, gs: *GroupState, fiber: *Fiber) void {
        assert(fiber.group_state == null and fiber.group_prev == null and fiber.group_next == null);
        fiber.group_state = gs;
        fiber.group_prev = gs.tail;
        fiber.group_next = null;
        if (gs.tail) |t| {
            t.group_next = fiber;
        } else {
            gs.head = fiber;
        }
        gs.tail = fiber;
        gs.active_count += 1;
        if (gs.cancel_requested) {
            fiber.cancel_requested = true;
            self.stats_data.tasks_canceled += 1;
            self.recordTrace1(.task_cancel, fiber.id);
        }
    }

    fn removeFromGroup(self: *SimIo, gs: *GroupState, fiber: *Fiber) void {
        assert(fiber.group_state == gs);
        if (fiber.group_prev) |prev| {
            prev.group_next = fiber.group_next;
        } else {
            assert(gs.head == fiber);
            gs.head = fiber.group_next;
        }
        if (fiber.group_next) |next| {
            next.group_prev = fiber.group_prev;
        } else {
            assert(gs.tail == fiber);
            gs.tail = fiber.group_prev;
        }
        fiber.group_state = null;
        fiber.group_prev = null;
        fiber.group_next = null;
        assert(gs.active_count > 0);
        gs.active_count -= 1;

        if (gs.active_count == 0) {
            gs.group.token.store(null, .release);
            if (gs.awaiter) |awaiter| {
                gs.awaiter = null;
                assert(awaiter.awaiting_group == gs);
                awaiter.awaiting_group = null;
                awaiter.wake_reason = .completed;
                awaiter.state = .runnable;
                self.enqueueReady(awaiter);
            }
            self.gpa.destroy(gs);
        }
    }

    fn cancelGroupMembers(self: *SimIo, gs: *GroupState) void {
        gs.cancel_requested = true;
        var cur = gs.head;
        while (cur) |member| {
            const next = member.group_next;
            self.requestCancel(member);
            cur = next;
        }
    }

    /// Requests cooperative cancellation on `fiber`.
    ///
    /// If `fiber` is parked in a cancelable wait (`sleep` or `futexWait`) and is not
    /// cancel-protected, wakes it immediately with `wake_reason = .canceled`. If it is
    /// awaiting a `Group`, propagates cancellation recursively to all group members.
    fn requestCancel(self: *SimIo, fiber: *Fiber) void {
        if (fiber.state == .finished or fiber.cancel_requested) return;
        fiber.cancel_requested = true;
        self.stats_data.tasks_canceled += 1;
        self.recordTrace1(.task_cancel, fiber.id);

        if (!fiber.isCancelUnblocked()) return;

        switch (fiber.state) {
            .running, .runnable, .awaiting_future, .finished => {},
            .sleeping => {
                self.timerRemove(fiber);
                fiber.wake_reason = .canceled;
                fiber.state = .runnable;
                self.enqueueReady(fiber);
            },
            .futex_wait => {
                if (fiber.wait_cancelable) {
                    self.unlinkFromFutexQueue(fiber);
                    self.timerRemove(fiber);
                    fiber.wake_reason = .canceled;
                    fiber.state = .runnable;
                    self.enqueueReady(fiber);
                }
            },
            .awaiting_group => {
                if (fiber.awaiting_group) |gs| {
                    if (!gs.awaiter_is_cancel) {
                        self.cancelGroupMembers(gs);
                    }
                }
            },
        }
    }

    fn timeoutToDeadlineNs(self: *const SimIo, timeout: Io.Timeout) ?i96 {
        return switch (timeout) {
            .none => null,
            .duration => |d| self.current_time_ns +| d.raw.nanoseconds,
            .deadline => |d| d.raw.nanoseconds,
        };
    }

    /// Deterministically adds seeded PRNG jitter in `[0, options.timer_jitter_ns]` to a
    /// future timer deadline using `jitter_rng`, saturating safely in `i96`.
    inline fn applyTimerJitter(self: *SimIo, base_deadline: i96) i96 {
        if (self.options.timer_jitter_ns == 0) return base_deadline;
        const jitter = self.jitter_rng.random().uintAtMost(u64, self.options.timer_jitter_ns);
        return base_deadline +| @as(i96, jitter);
    }

    // -------------------------------------------------------------------------
    // `std.Io.VTable` Implementation
    // -------------------------------------------------------------------------

    fn crashHandler(userdata: ?*anyopaque) void {
        _ = userdata;
    }

    fn spawnFutureFiber(
        self: *SimIo,
        result_len: usize,
        result_alignment: Alignment,
        context: []const u8,
        context_alignment: Alignment,
        start: *const fn (context: *const anyopaque, result: *anyopaque) void,
    ) Allocator.Error!*Fiber {
        try self.ensureSpawnCapacity();

        const fiber = try self.gpa.create(Fiber);
        errdefer self.gpa.destroy(fiber);

        const stack = try self.acquireStack();
        errdefer self.releaseStack(stack);

        var ctx_buf = try PayloadBuf.initCopy(self.gpa, context, context_alignment);
        errdefer ctx_buf.deinit(self.gpa);

        const res_buf = try PayloadBuf.initEmpty(self.gpa, result_len, result_alignment);

        const task_id = self.next_task_id;
        self.next_task_id += 1;
        fiber.* = .{
            .sim = self,
            .id = task_id,
            .stack = stack,
            .kind = .future,
            .state = .runnable,
            .start = .{ .future = start },
            .context_buf = ctx_buf,
            .result_buf = res_buf,
        };
        self.prepareStackForRun(&fiber.stack);
        initFiberContext(fiber);

        self.live_fibers += 1;
        self.stats_data.tasks_spawned += 1;
        self.recordTrace1(.task_spawn, task_id);
        self.enqueueReady(fiber);
        self.maybeRandomYield();
        return fiber;
    }

    fn asyncOp(
        userdata: ?*anyopaque,
        result: []u8,
        result_alignment: Alignment,
        context: []const u8,
        context_alignment: Alignment,
        start: *const fn (context: *const anyopaque, result: *anyopaque) void,
    ) ?*Io.AnyFuture {
        const self = fromUserdata(userdata);
        const fiber = self.spawnFutureFiber(
            result.len,
            result_alignment,
            context,
            context_alignment,
            start,
        ) catch {
            // Opportunistic `async` may fall back to inline execution on OOM.
            start(context.ptr, result.ptr);
            return null;
        };
        return @ptrCast(fiber);
    }

    fn concurrentOp(
        userdata: ?*anyopaque,
        result_len: usize,
        result_alignment: Alignment,
        context: []const u8,
        context_alignment: Alignment,
        start: *const fn (context: *const anyopaque, result: *anyopaque) void,
    ) Io.ConcurrentError!*Io.AnyFuture {
        const self = fromUserdata(userdata);
        const fiber = self.spawnFutureFiber(
            result_len,
            result_alignment,
            context,
            context_alignment,
            start,
        ) catch return error.ConcurrencyUnavailable;
        return @ptrCast(fiber);
    }

    fn awaitOp(
        userdata: ?*anyopaque,
        any_future: *Io.AnyFuture,
        result: []u8,
        result_alignment: Alignment,
    ) void {
        _ = result_alignment;
        const self = fromUserdata(userdata);
        const target: *Fiber = @ptrCast(@alignCast(any_future));
        assert(target.kind == .future);

        if (target.state != .finished) {
            const cur = self.currentFiber();
            assert(target.awaiter == null);
            target.awaiter = cur;
            cur.state = .awaiting_future;
            cur.wake_reason = .none;
            self.scheduleNext();
        }

        assert(target.state == .finished);
        if (result.len > 0) {
            @memcpy(result, target.result_buf.slice());
        }
        self.destroyFiber(target);
    }

    fn cancelOp(
        userdata: ?*anyopaque,
        any_future: *Io.AnyFuture,
        result: []u8,
        result_alignment: Alignment,
    ) void {
        const self = fromUserdata(userdata);
        const target: *Fiber = @ptrCast(@alignCast(any_future));
        assert(target.kind == .future);
        self.requestCancel(target);
        awaitOp(userdata, any_future, result, result_alignment);
    }

    fn spawnGroupFiber(
        self: *SimIo,
        group: *Io.Group,
        context: []const u8,
        context_alignment: Alignment,
        start: *const fn (context: *const anyopaque) void,
    ) Allocator.Error!void {
        try self.ensureSpawnCapacity();

        const fiber = try self.gpa.create(Fiber);
        errdefer self.gpa.destroy(fiber);

        const stack = try self.acquireStack();
        errdefer self.releaseStack(stack);

        var ctx_buf = try PayloadBuf.initCopy(self.gpa, context, context_alignment);
        errdefer ctx_buf.deinit(self.gpa);

        const gs: *GroupState = if (group.token.load(.acquire)) |tok|
            @ptrCast(@alignCast(tok))
        else blk: {
            const created = try self.gpa.create(GroupState);
            created.* = .{ .group = group };
            group.token.store(@ptrCast(created), .release);
            break :blk created;
        };

        const task_id = self.next_task_id;
        self.next_task_id += 1;
        fiber.* = .{
            .sim = self,
            .id = task_id,
            .stack = stack,
            .kind = .group,
            .state = .runnable,
            .start = .{ .group = start },
            .context_buf = ctx_buf,
        };
        self.prepareStackForRun(&fiber.stack);
        initFiberContext(fiber);

        self.live_fibers += 1;
        self.stats_data.tasks_spawned += 1;
        self.recordTrace1(.task_spawn, task_id);
        self.addToGroup(gs, fiber);
        self.enqueueReady(fiber);
        self.maybeRandomYield();
    }

    fn groupAsyncOp(
        userdata: ?*anyopaque,
        group: *Io.Group,
        context: []const u8,
        context_alignment: Alignment,
        start: *const fn (context: *const anyopaque) void,
    ) void {
        const self = fromUserdata(userdata);
        self.spawnGroupFiber(group, context, context_alignment, start) catch {
            start(context.ptr);
        };
    }

    fn groupConcurrentOp(
        userdata: ?*anyopaque,
        group: *Io.Group,
        context: []const u8,
        context_alignment: Alignment,
        start: *const fn (context: *const anyopaque) void,
    ) Io.ConcurrentError!void {
        const self = fromUserdata(userdata);
        self.spawnGroupFiber(group, context, context_alignment, start) catch {
            return error.ConcurrencyUnavailable;
        };
    }

    fn groupAwaitOp(userdata: ?*anyopaque, group: *Io.Group, token: *anyopaque) Io.Cancelable!void {
        _ = token;
        const self = fromUserdata(userdata);
        const cur = self.currentFiber();

        if (group.token.load(.acquire)) |tok| {
            const gs: *GroupState = @ptrCast(@alignCast(tok));
            assert(gs.awaiter == null);
            gs.awaiter = cur;
            gs.awaiter_is_cancel = false;
            cur.state = .awaiting_group;
            cur.awaiting_group = gs;
            cur.wake_reason = .none;

            // If the awaiter already has an unblocked cancellation pending, propagate
            // it to all group members immediately while still joining them before return.
            if (cur.cancel_requested and cur.isCancelUnblocked()) {
                self.cancelGroupMembers(gs);
            }
            self.scheduleNext();
        }

        assert(cur.awaiting_group == null);
        assert(group.token.load(.acquire) == null);
        if (cur.consumeCancelIfUnblocked()) {
            return error.Canceled;
        }
    }

    fn groupCancelOp(userdata: ?*anyopaque, group: *Io.Group, token: *anyopaque) void {
        _ = token;
        const self = fromUserdata(userdata);
        const cur = self.currentFiber();

        if (group.token.load(.acquire)) |tok| {
            const gs: *GroupState = @ptrCast(@alignCast(tok));
            assert(gs.awaiter == null);
            gs.awaiter = cur;
            gs.awaiter_is_cancel = true;
            cur.state = .awaiting_group;
            cur.awaiting_group = gs;
            cur.wake_reason = .none;
            self.cancelGroupMembers(gs);
            self.scheduleNext();
        }

        assert(cur.awaiting_group == null);
        assert(group.token.load(.acquire) == null);
    }

    fn recancelOp(userdata: ?*anyopaque) void {
        const self = fromUserdata(userdata);
        const cur = self.currentFiber();
        assert(cur.cancel_acknowledged);
        cur.cancel_acknowledged = false;
    }

    fn swapCancelProtectionOp(userdata: ?*anyopaque, new: Io.CancelProtection) Io.CancelProtection {
        const self = fromUserdata(userdata);
        const cur = self.currentFiber();
        const prev = cur.cancel_protection;
        cur.cancel_protection = new;
        return prev;
    }

    fn checkCancelOp(userdata: ?*anyopaque) Io.Cancelable!void {
        const self = fromUserdata(userdata);
        const cur = self.currentFiber();
        if (cur.consumeCancelIfUnblocked()) {
            return error.Canceled;
        }
    }

    fn futexWaitOp(
        userdata: ?*anyopaque,
        ptr: *const u32,
        expected: u32,
        timeout: Io.Timeout,
    ) Io.Cancelable!void {
        const self = fromUserdata(userdata);
        self.ensureRootCapacity();
        const cur = self.currentFiber();
        if (cur.consumeCancelIfUnblocked()) {
            return error.Canceled;
        }

        if (@atomicLoad(u32, ptr, .acquire) != expected) {
            return;
        }

        const maybe_deadline: ?i96 = if (self.timeoutToDeadlineNs(timeout)) |base_deadline| blk: {
            if (base_deadline <= self.current_time_ns) {
                return;
            }
            break :blk self.applyTimerJitter(base_deadline);
        } else null;

        const addr = @intFromPtr(ptr);
        // Use `getOrPut` rather than `getOrPutAssumeCapacity` so repeated insert/remove
        // cycles on distinct stack futex addresses can rehash tombstones cleanly in-place.
        const gop = self.futex_queues.getOrPut(self.gpa, addr) catch
            @panic("SimIo: out of memory updating futex wait queue");
        if (!gop.found_existing) {
            gop.value_ptr.* = .{};
        }
        gop.value_ptr.pushBack(cur);

        cur.futex_addr = addr;
        cur.wait_cancelable = true;
        cur.state = .futex_wait;
        cur.wake_reason = .none;
        self.stats_data.futex_waits += 1;

        if (maybe_deadline) |deadline| {
            self.timerInsert(cur, deadline);
        }

        self.scheduleNext();

        assert(cur.futex_addr == 0);
        assert(cur.timer_index == null);
        if (cur.wake_reason == .canceled) {
            cur.cancel_acknowledged = true;
            return error.Canceled;
        }
    }

    fn futexWaitUncancelableOp(userdata: ?*anyopaque, ptr: *const u32, expected: u32) void {
        const self = fromUserdata(userdata);
        self.ensureRootCapacity();
        const cur = self.currentFiber();

        if (@atomicLoad(u32, ptr, .acquire) != expected) {
            return;
        }

        const addr = @intFromPtr(ptr);
        // Use `getOrPut` rather than `getOrPutAssumeCapacity` so repeated insert/remove
        // cycles on distinct stack futex addresses can rehash tombstones cleanly in-place.
        const gop = self.futex_queues.getOrPut(self.gpa, addr) catch
            @panic("SimIo: out of memory updating futex wait queue");
        if (!gop.found_existing) {
            gop.value_ptr.* = .{};
        }
        gop.value_ptr.pushBack(cur);

        cur.futex_addr = addr;
        cur.wait_cancelable = false;
        cur.state = .futex_wait;
        cur.wake_reason = .none;
        self.stats_data.futex_waits += 1;

        self.scheduleNext();

        assert(cur.futex_addr == 0);
        assert(cur.timer_index == null);
    }

    fn futexWakeOp(userdata: ?*anyopaque, ptr: *const u32, max_waiters: u32) void {
        if (max_waiters == 0) return;
        const self = fromUserdata(userdata);
        self.stats_data.futex_wakes += 1;

        const addr = @intFromPtr(ptr);
        const q = self.futex_queues.getPtr(addr) orelse return;

        var woken_count: u32 = 0;
        while (woken_count < max_waiters and q.len > 0) : (woken_count += 1) {
            const pick_idx: usize = switch (self.options.schedule_strategy) {
                .random => self.sched_rng.random().uintLessThan(usize, q.len),
                .fifo, .lifo => 0,
            };
            const waiter = q.popAt(pick_idx);
            waiter.futex_addr = 0;
            self.timerRemove(waiter);
            waiter.wake_reason = .futex;
            waiter.state = .runnable;
            self.recordTrace1(.futex_wake, waiter.id);
            self.enqueueReady(waiter);
        }

        if (q.len == 0) {
            _ = self.futex_queues.remove(addr);
        }

        if (woken_count > 0) {
            self.maybeRandomYield();
        }
    }

    fn nowOp(userdata: ?*anyopaque, clock: Io.Clock) Io.Timestamp {
        _ = clock;
        const self = fromUserdata(userdata);
        return .{ .nanoseconds = self.current_time_ns };
    }

    fn clockResolutionOp(userdata: ?*anyopaque, clock: Io.Clock) Io.Clock.ResolutionError!Io.Duration {
        _ = userdata;
        _ = clock;
        return .{ .nanoseconds = 1 };
    }

    fn sleepOp(userdata: ?*anyopaque, timeout: Io.Timeout) Io.Cancelable!void {
        const self = fromUserdata(userdata);
        self.ensureRootCapacity();
        const cur = self.currentFiber();
        if (cur.consumeCancelIfUnblocked()) {
            return error.Canceled;
        }

        self.stats_data.virtual_sleeps += 1;

        const maybe_deadline = self.timeoutToDeadlineNs(timeout);
        if (maybe_deadline) |base_deadline| {
            if (base_deadline <= self.current_time_ns) {
                // Zero or already-elapsed sleep acts as a clean cooperative yield point.
                cur.state = .runnable;
                self.enqueueReady(cur);
                self.scheduleNext();
                if (cur.consumeCancelIfUnblocked()) {
                    return error.Canceled;
                }
                return;
            }
            const deadline = self.applyTimerJitter(base_deadline);
            self.timerInsert(cur, deadline);
        }

        cur.state = .sleeping;
        cur.wake_reason = .none;
        self.scheduleNext();

        assert(cur.timer_index == null);
        if (cur.wake_reason == .canceled) {
            cur.cancel_acknowledged = true;
            return error.Canceled;
        }
    }

    fn randomOp(userdata: ?*anyopaque, buffer: []u8) void {
        const self = fromUserdata(userdata);
        self.user_rng.random().bytes(buffer);
    }

    fn randomSecureOp(userdata: ?*anyopaque, buffer: []u8) Io.RandomSecureError!void {
        const self = fromUserdata(userdata);
        const cur = self.currentFiber();
        if (cur.consumeCancelIfUnblocked()) {
            return error.Canceled;
        }
        self.user_rng.random().bytes(buffer);
    }

    // -------------------------------------------------------------------------
    // Unsupported OS-Only VTable Stubs (descriptive panics, no mystery unreachable)
    // -------------------------------------------------------------------------

    const Unsupported = struct {
        fn operate(_: ?*anyopaque, _: Io.Operation) Io.Cancelable!Io.Operation.Result {
            @panic("SimIo: unsupported vtable op operate");
        }
        fn batchAwaitAsync(_: ?*anyopaque, _: *Io.Batch) Io.Cancelable!void {
            @panic("SimIo: unsupported vtable op batchAwaitAsync");
        }
        fn batchAwaitConcurrent(_: ?*anyopaque, _: *Io.Batch, _: Io.Timeout) Io.Batch.AwaitConcurrentError!void {
            @panic("SimIo: unsupported vtable op batchAwaitConcurrent");
        }
        fn batchCancel(_: ?*anyopaque, _: *Io.Batch) void {
            @panic("SimIo: unsupported vtable op batchCancel");
        }

        fn dirCreateDir(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions) Dir.CreateDirError!void {
            @panic("SimIo: unsupported vtable op dirCreateDir");
        }
        fn dirCreateDirPath(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions) Dir.CreateDirPathError!Dir.CreatePathStatus {
            @panic("SimIo: unsupported vtable op dirCreateDirPath");
        }
        fn dirCreateDirPathOpen(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions, _: Dir.OpenOptions) Dir.CreateDirPathOpenError!Dir {
            @panic("SimIo: unsupported vtable op dirCreateDirPathOpen");
        }
        fn dirOpenDir(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.OpenOptions) Dir.OpenError!Dir {
            @panic("SimIo: unsupported vtable op dirOpenDir");
        }
        fn dirStat(_: ?*anyopaque, _: Dir) Dir.StatError!Dir.Stat {
            @panic("SimIo: unsupported vtable op dirStat");
        }
        fn dirStatFile(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.StatFileOptions) Dir.StatFileError!File.Stat {
            @panic("SimIo: unsupported vtable op dirStatFile");
        }
        fn dirAccess(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.AccessOptions) Dir.AccessError!void {
            @panic("SimIo: unsupported vtable op dirAccess");
        }
        fn dirCreateFile(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.CreateFileOptions) File.OpenError!File {
            @panic("SimIo: unsupported vtable op dirCreateFile");
        }
        fn dirCreateFileAtomic(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.CreateFileAtomicOptions) Dir.CreateFileAtomicError!File.Atomic {
            @panic("SimIo: unsupported vtable op dirCreateFileAtomic");
        }
        fn dirOpenFile(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.OpenFileOptions) File.OpenError!File {
            @panic("SimIo: unsupported vtable op dirOpenFile");
        }
        fn dirClose(_: ?*anyopaque, _: []const Dir) void {
            @panic("SimIo: unsupported vtable op dirClose");
        }
        fn dirRead(_: ?*anyopaque, _: *Dir.Reader, _: []Dir.Entry) Dir.Reader.Error!usize {
            @panic("SimIo: unsupported vtable op dirRead");
        }
        fn dirRealPath(_: ?*anyopaque, _: Dir, _: []u8) Dir.RealPathError!usize {
            @panic("SimIo: unsupported vtable op dirRealPath");
        }
        fn dirRealPathFile(_: ?*anyopaque, _: Dir, _: []const u8, _: []u8) Dir.RealPathFileError!usize {
            @panic("SimIo: unsupported vtable op dirRealPathFile");
        }
        fn dirDeleteFile(_: ?*anyopaque, _: Dir, _: []const u8) Dir.DeleteFileError!void {
            @panic("SimIo: unsupported vtable op dirDeleteFile");
        }
        fn dirDeleteDir(_: ?*anyopaque, _: Dir, _: []const u8) Dir.DeleteDirError!void {
            @panic("SimIo: unsupported vtable op dirDeleteDir");
        }
        fn dirRename(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8) Dir.RenameError!void {
            @panic("SimIo: unsupported vtable op dirRename");
        }
        fn dirRenamePreserve(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8) Dir.RenamePreserveError!void {
            @panic("SimIo: unsupported vtable op dirRenamePreserve");
        }
        fn dirSymLink(_: ?*anyopaque, _: Dir, _: []const u8, _: []const u8, _: Dir.SymLinkFlags) Dir.SymLinkError!void {
            @panic("SimIo: unsupported vtable op dirSymLink");
        }
        fn dirReadLink(_: ?*anyopaque, _: Dir, _: []const u8, _: []u8) Dir.ReadLinkError!usize {
            @panic("SimIo: unsupported vtable op dirReadLink");
        }
        fn dirSetOwner(_: ?*anyopaque, _: Dir, _: ?File.Uid, _: ?File.Gid) Dir.SetOwnerError!void {
            @panic("SimIo: unsupported vtable op dirSetOwner");
        }
        fn dirSetFileOwner(_: ?*anyopaque, _: Dir, _: []const u8, _: ?File.Uid, _: ?File.Gid, _: Dir.SetFileOwnerOptions) Dir.SetFileOwnerError!void {
            @panic("SimIo: unsupported vtable op dirSetFileOwner");
        }
        fn dirSetPermissions(_: ?*anyopaque, _: Dir, _: Dir.Permissions) Dir.SetPermissionsError!void {
            @panic("SimIo: unsupported vtable op dirSetPermissions");
        }
        fn dirSetFilePermissions(_: ?*anyopaque, _: Dir, _: []const u8, _: File.Permissions, _: Dir.SetFilePermissionsOptions) Dir.SetFilePermissionsError!void {
            @panic("SimIo: unsupported vtable op dirSetFilePermissions");
        }
        fn dirSetTimestamps(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.SetTimestampsOptions) Dir.SetTimestampsError!void {
            @panic("SimIo: unsupported vtable op dirSetTimestamps");
        }
        fn dirHardLink(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8, _: Dir.HardLinkOptions) Dir.HardLinkError!void {
            @panic("SimIo: unsupported vtable op dirHardLink");
        }

        fn fileStat(_: ?*anyopaque, _: File) File.StatError!File.Stat {
            @panic("SimIo: unsupported vtable op fileStat");
        }
        fn fileLength(_: ?*anyopaque, _: File) File.LengthError!u64 {
            @panic("SimIo: unsupported vtable op fileLength");
        }
        fn fileClose(_: ?*anyopaque, _: []const File) void {
            @panic("SimIo: unsupported vtable op fileClose");
        }
        fn fileWritePositional(_: ?*anyopaque, _: File, _: []const u8, _: []const []const u8, _: usize, _: u64) File.WritePositionalError!usize {
            @panic("SimIo: unsupported vtable op fileWritePositional");
        }
        fn fileWriteFileStreaming(_: ?*anyopaque, _: File, _: []const u8, _: *File.Reader, _: Io.Limit) File.Writer.WriteFileError!usize {
            @panic("SimIo: unsupported vtable op fileWriteFileStreaming");
        }
        fn fileWriteFilePositional(_: ?*anyopaque, _: File, _: []const u8, _: *File.Reader, _: Io.Limit, _: u64) File.WritePositionalError!usize {
            @panic("SimIo: unsupported vtable op fileWriteFilePositional");
        }
        fn fileReadPositional(_: ?*anyopaque, _: File, _: []const []u8, _: u64) File.ReadPositionalError!usize {
            @panic("SimIo: unsupported vtable op fileReadPositional");
        }
        fn fileSeekBy(_: ?*anyopaque, _: File, _: i64) File.SeekError!void {
            @panic("SimIo: unsupported vtable op fileSeekBy");
        }
        fn fileSeekTo(_: ?*anyopaque, _: File, _: u64) File.SeekError!void {
            @panic("SimIo: unsupported vtable op fileSeekTo");
        }
        fn fileSync(_: ?*anyopaque, _: File) File.SyncError!void {
            @panic("SimIo: unsupported vtable op fileSync");
        }
        fn fileIsTty(_: ?*anyopaque, _: File) Io.Cancelable!bool {
            @panic("SimIo: unsupported vtable op fileIsTty");
        }
        fn fileEnableAnsiEscapeCodes(_: ?*anyopaque, _: File) File.EnableAnsiEscapeCodesError!void {
            @panic("SimIo: unsupported vtable op fileEnableAnsiEscapeCodes");
        }
        fn fileSupportsAnsiEscapeCodes(_: ?*anyopaque, _: File) Io.Cancelable!bool {
            @panic("SimIo: unsupported vtable op fileSupportsAnsiEscapeCodes");
        }
        fn fileSetLength(_: ?*anyopaque, _: File, _: u64) File.SetLengthError!void {
            @panic("SimIo: unsupported vtable op fileSetLength");
        }
        fn fileSetOwner(_: ?*anyopaque, _: File, _: ?File.Uid, _: ?File.Gid) File.SetOwnerError!void {
            @panic("SimIo: unsupported vtable op fileSetOwner");
        }
        fn fileSetPermissions(_: ?*anyopaque, _: File, _: File.Permissions) File.SetPermissionsError!void {
            @panic("SimIo: unsupported vtable op fileSetPermissions");
        }
        fn fileSetTimestamps(_: ?*anyopaque, _: File, _: File.SetTimestampsOptions) File.SetTimestampsError!void {
            @panic("SimIo: unsupported vtable op fileSetTimestamps");
        }
        fn fileLock(_: ?*anyopaque, _: File, _: File.Lock) File.LockError!void {
            @panic("SimIo: unsupported vtable op fileLock");
        }
        fn fileTryLock(_: ?*anyopaque, _: File, _: File.Lock) File.LockError!bool {
            @panic("SimIo: unsupported vtable op fileTryLock");
        }
        fn fileUnlock(_: ?*anyopaque, _: File) void {
            @panic("SimIo: unsupported vtable op fileUnlock");
        }
        fn fileDowngradeLock(_: ?*anyopaque, _: File) File.DowngradeLockError!void {
            @panic("SimIo: unsupported vtable op fileDowngradeLock");
        }
        fn fileRealPath(_: ?*anyopaque, _: File, _: []u8) File.RealPathError!usize {
            @panic("SimIo: unsupported vtable op fileRealPath");
        }
        fn fileHardLink(_: ?*anyopaque, _: File, _: Dir, _: []const u8, _: File.HardLinkOptions) File.HardLinkError!void {
            @panic("SimIo: unsupported vtable op fileHardLink");
        }

        fn fileMemoryMapCreate(_: ?*anyopaque, _: File, _: File.MemoryMap.CreateOptions) File.MemoryMap.CreateError!File.MemoryMap {
            @panic("SimIo: unsupported vtable op fileMemoryMapCreate");
        }
        fn fileMemoryMapDestroy(_: ?*anyopaque, _: *File.MemoryMap) void {
            @panic("SimIo: unsupported vtable op fileMemoryMapDestroy");
        }
        fn fileMemoryMapSetLength(_: ?*anyopaque, _: *File.MemoryMap, _: usize) File.MemoryMap.SetLengthError!void {
            @panic("SimIo: unsupported vtable op fileMemoryMapSetLength");
        }
        fn fileMemoryMapRead(_: ?*anyopaque, _: *File.MemoryMap) File.ReadPositionalError!void {
            @panic("SimIo: unsupported vtable op fileMemoryMapRead");
        }
        fn fileMemoryMapWrite(_: ?*anyopaque, _: *File.MemoryMap) File.WritePositionalError!void {
            @panic("SimIo: unsupported vtable op fileMemoryMapWrite");
        }

        fn processExecutableOpen(_: ?*anyopaque, _: Dir.OpenFileOptions) std.process.OpenExecutableError!File {
            @panic("SimIo: unsupported vtable op processExecutableOpen");
        }
        fn processExecutablePath(_: ?*anyopaque, _: []u8) std.process.ExecutablePathError!usize {
            @panic("SimIo: unsupported vtable op processExecutablePath");
        }
        fn lockStderr(_: ?*anyopaque, _: ?Io.Terminal.Mode) Io.Cancelable!Io.LockedStderr {
            @panic("SimIo: unsupported vtable op lockStderr");
        }
        fn tryLockStderr(_: ?*anyopaque, _: ?Io.Terminal.Mode) Io.Cancelable!?Io.LockedStderr {
            @panic("SimIo: unsupported vtable op tryLockStderr");
        }
        fn unlockStderr(_: ?*anyopaque) void {
            @panic("SimIo: unsupported vtable op unlockStderr");
        }
        fn processCurrentPath(_: ?*anyopaque, _: []u8) std.process.CurrentPathError!usize {
            @panic("SimIo: unsupported vtable op processCurrentPath");
        }
        fn processSetCurrentDir(_: ?*anyopaque, _: Dir) std.process.SetCurrentDirError!void {
            @panic("SimIo: unsupported vtable op processSetCurrentDir");
        }
        fn processSetCurrentPath(_: ?*anyopaque, _: []const u8) std.process.SetCurrentPathError!void {
            @panic("SimIo: unsupported vtable op processSetCurrentPath");
        }
        fn processReplace(_: ?*anyopaque, _: std.process.ReplaceOptions) std.process.ReplaceError {
            @panic("SimIo: unsupported vtable op processReplace");
        }
        fn processSpawn(_: ?*anyopaque, _: std.process.SpawnOptions) std.process.SpawnError!std.process.Child {
            @panic("SimIo: unsupported vtable op processSpawn");
        }
        fn childWait(_: ?*anyopaque, _: *std.process.Child) std.process.Child.WaitError!std.process.Child.Term {
            @panic("SimIo: unsupported vtable op childWait");
        }
        fn childKill(_: ?*anyopaque, _: *std.process.Child) void {
            @panic("SimIo: unsupported vtable op childKill");
        }

        fn progressParentFile(_: ?*anyopaque) std.Progress.ParentFileError!File {
            @panic("SimIo: unsupported vtable op progressParentFile");
        }
        fn inheritParentDir(_: ?*anyopaque, _: Dir.Handle) Io.InheritParentHandleError!Dir {
            @panic("SimIo: unsupported vtable op inheritParentDir");
        }
        fn inheritParentFile(_: ?*anyopaque, _: File.Handle, _: File.Flags) Io.InheritParentHandleError!File {
            @panic("SimIo: unsupported vtable op inheritParentFile");
        }

        fn netListenIp(_: ?*anyopaque, _: *const net.IpAddress, _: net.IpAddress.ListenOptions) net.IpAddress.ListenError!net.Socket {
            @panic("SimIo: unsupported vtable op netListenIp");
        }
        fn netAccept(_: ?*anyopaque, _: net.Socket.Handle, _: net.Server.AcceptOptions) net.Server.AcceptError!net.Socket {
            @panic("SimIo: unsupported vtable op netAccept");
        }
        fn netBindIp(_: ?*anyopaque, _: *const net.IpAddress, _: net.IpAddress.BindOptions) net.IpAddress.BindError!net.Socket {
            @panic("SimIo: unsupported vtable op netBindIp");
        }
        fn netConnectIp(_: ?*anyopaque, _: *const net.IpAddress, _: net.IpAddress.ConnectOptions) net.IpAddress.ConnectError!net.Socket {
            @panic("SimIo: unsupported vtable op netConnectIp");
        }
        fn netListenUnix(_: ?*anyopaque, _: *const net.UnixAddress, _: net.UnixAddress.ListenOptions) net.UnixAddress.ListenError!net.Socket.Handle {
            @panic("SimIo: unsupported vtable op netListenUnix");
        }
        fn netConnectUnix(_: ?*anyopaque, _: *const net.UnixAddress) net.UnixAddress.ConnectError!net.Socket.Handle {
            @panic("SimIo: unsupported vtable op netConnectUnix");
        }
        fn netSocketCreatePair(_: ?*anyopaque, _: net.Socket.CreatePairOptions) net.Socket.CreatePairError![2]net.Socket {
            @panic("SimIo: unsupported vtable op netSocketCreatePair");
        }
        fn netWriteFile(_: ?*anyopaque, _: net.Socket.Handle, _: []const u8, _: *File.Reader, _: Io.Limit) net.Stream.Writer.WriteFileError!usize {
            @panic("SimIo: unsupported vtable op netWriteFile");
        }
        fn netClose(_: ?*anyopaque, _: []const net.Socket) void {
            @panic("SimIo: unsupported vtable op netClose");
        }
        fn netShutdown(_: ?*anyopaque, _: net.Socket.Handle, _: net.ShutdownHow) net.ShutdownError!void {
            @panic("SimIo: unsupported vtable op netShutdown");
        }
        fn netInterfaceNameResolve(_: ?*anyopaque, _: *const net.Interface.Name) net.Interface.Name.ResolveError!net.Interface {
            @panic("SimIo: unsupported vtable op netInterfaceNameResolve");
        }
        fn netInterfaceName(_: ?*anyopaque, _: net.Interface) net.Interface.NameError!net.Interface.Name {
            @panic("SimIo: unsupported vtable op netInterfaceName");
        }
        fn netLookup(_: ?*anyopaque, _: net.HostName, _: *Io.Queue(net.HostName.LookupResult), _: net.HostName.LookupOptions) net.HostName.LookupError!void {
            @panic("SimIo: unsupported vtable op netLookup");
        }
    };

    const vtable: Io.VTable = .{
        .crashHandler = crashHandler,

        .async = asyncOp,
        .concurrent = concurrentOp,
        .await = awaitOp,
        .cancel = cancelOp,

        .groupAsync = groupAsyncOp,
        .groupConcurrent = groupConcurrentOp,
        .groupAwait = groupAwaitOp,
        .groupCancel = groupCancelOp,

        .recancel = recancelOp,
        .swapCancelProtection = swapCancelProtectionOp,
        .checkCancel = checkCancelOp,

        .futexWait = futexWaitOp,
        .futexWaitUncancelable = futexWaitUncancelableOp,
        .futexWake = futexWakeOp,

        .operate = Unsupported.operate,
        .batchAwaitAsync = Unsupported.batchAwaitAsync,
        .batchAwaitConcurrent = Unsupported.batchAwaitConcurrent,
        .batchCancel = Unsupported.batchCancel,

        .dirCreateDir = Unsupported.dirCreateDir,
        .dirCreateDirPath = Unsupported.dirCreateDirPath,
        .dirCreateDirPathOpen = Unsupported.dirCreateDirPathOpen,
        .dirOpenDir = Unsupported.dirOpenDir,
        .dirStat = Unsupported.dirStat,
        .dirStatFile = Unsupported.dirStatFile,
        .dirAccess = Unsupported.dirAccess,
        .dirCreateFile = Unsupported.dirCreateFile,
        .dirCreateFileAtomic = Unsupported.dirCreateFileAtomic,
        .dirOpenFile = Unsupported.dirOpenFile,
        .dirClose = Unsupported.dirClose,
        .dirRead = Unsupported.dirRead,
        .dirRealPath = Unsupported.dirRealPath,
        .dirRealPathFile = Unsupported.dirRealPathFile,
        .dirDeleteFile = Unsupported.dirDeleteFile,
        .dirDeleteDir = Unsupported.dirDeleteDir,
        .dirRename = Unsupported.dirRename,
        .dirRenamePreserve = Unsupported.dirRenamePreserve,
        .dirSymLink = Unsupported.dirSymLink,
        .dirReadLink = Unsupported.dirReadLink,
        .dirSetOwner = Unsupported.dirSetOwner,
        .dirSetFileOwner = Unsupported.dirSetFileOwner,
        .dirSetPermissions = Unsupported.dirSetPermissions,
        .dirSetFilePermissions = Unsupported.dirSetFilePermissions,
        .dirSetTimestamps = Unsupported.dirSetTimestamps,
        .dirHardLink = Unsupported.dirHardLink,

        .fileStat = Unsupported.fileStat,
        .fileLength = Unsupported.fileLength,
        .fileClose = Unsupported.fileClose,
        .fileWritePositional = Unsupported.fileWritePositional,
        .fileWriteFileStreaming = Unsupported.fileWriteFileStreaming,
        .fileWriteFilePositional = Unsupported.fileWriteFilePositional,
        .fileReadPositional = Unsupported.fileReadPositional,
        .fileSeekBy = Unsupported.fileSeekBy,
        .fileSeekTo = Unsupported.fileSeekTo,
        .fileSync = Unsupported.fileSync,
        .fileIsTty = Unsupported.fileIsTty,
        .fileEnableAnsiEscapeCodes = Unsupported.fileEnableAnsiEscapeCodes,
        .fileSupportsAnsiEscapeCodes = Unsupported.fileSupportsAnsiEscapeCodes,
        .fileSetLength = Unsupported.fileSetLength,
        .fileSetOwner = Unsupported.fileSetOwner,
        .fileSetPermissions = Unsupported.fileSetPermissions,
        .fileSetTimestamps = Unsupported.fileSetTimestamps,
        .fileLock = Unsupported.fileLock,
        .fileTryLock = Unsupported.fileTryLock,
        .fileUnlock = Unsupported.fileUnlock,
        .fileDowngradeLock = Unsupported.fileDowngradeLock,
        .fileRealPath = Unsupported.fileRealPath,
        .fileHardLink = Unsupported.fileHardLink,

        .fileMemoryMapCreate = Unsupported.fileMemoryMapCreate,
        .fileMemoryMapDestroy = Unsupported.fileMemoryMapDestroy,
        .fileMemoryMapSetLength = Unsupported.fileMemoryMapSetLength,
        .fileMemoryMapRead = Unsupported.fileMemoryMapRead,
        .fileMemoryMapWrite = Unsupported.fileMemoryMapWrite,

        .processExecutableOpen = Unsupported.processExecutableOpen,
        .processExecutablePath = Unsupported.processExecutablePath,
        .lockStderr = Unsupported.lockStderr,
        .tryLockStderr = Unsupported.tryLockStderr,
        .unlockStderr = Unsupported.unlockStderr,
        .processCurrentPath = Unsupported.processCurrentPath,
        .processSetCurrentDir = Unsupported.processSetCurrentDir,
        .processSetCurrentPath = Unsupported.processSetCurrentPath,
        .processReplace = Unsupported.processReplace,
        .processSpawn = Unsupported.processSpawn,
        .childWait = Unsupported.childWait,
        .childKill = Unsupported.childKill,

        .progressParentFile = Unsupported.progressParentFile,
        .inheritParentDir = Unsupported.inheritParentDir,
        .inheritParentFile = Unsupported.inheritParentFile,

        .now = nowOp,
        .clockResolution = clockResolutionOp,
        .sleep = sleepOp,

        .random = randomOp,
        .randomSecure = randomSecureOp,

        .netListenIp = Unsupported.netListenIp,
        .netAccept = Unsupported.netAccept,
        .netBindIp = Unsupported.netBindIp,
        .netConnectIp = Unsupported.netConnectIp,
        .netListenUnix = Unsupported.netListenUnix,
        .netConnectUnix = Unsupported.netConnectUnix,
        .netSocketCreatePair = Unsupported.netSocketCreatePair,
        .netWriteFile = Unsupported.netWriteFile,
        .netClose = Unsupported.netClose,
        .netShutdown = Unsupported.netShutdown,
        .netInterfaceNameResolve = Unsupported.netInterfaceNameResolve,
        .netInterfaceName = Unsupported.netInterfaceName,
        .netLookup = Unsupported.netLookup,
    };
};
