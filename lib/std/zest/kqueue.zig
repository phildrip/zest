//! Native Darwin kqueue (`std.zest.Kqueue`) async reactor & timer wheel.
//!
//! Why: Provides a zero-allocation-per-op, batched macOS / Darwin `kqueue`
//! reactor (`kqueue`, `kevent`, `EVFILT_READ`, `EVFILT_WRITE`, `EVFILT_USER` +
//! `NOTE_TRIGGER`) mirroring `std.zest.Iocp`'s API shape, telemetry, binary
//! min-heap timer wheel, and `-fzest`-verified Core `.zest` scheduling
//! primitives (`FiberId`, `StackClass`, stack budgeting) without leaking any
//! raw pointers or OS file descriptors into `.zest` modules.
//!
//! How:
//! - Pre-allocates a flat, contiguous `OpSlot` pool (`[]OpSlot`) indexed by an
//!   O(1) freelist with per-slot 32-bit generation counters encoded into
//!   `kevent.udata`, giving ABA protection against stale or cancelled kernel
//!   readiness notifications with zero per-I/O heap allocations.
//! - Implements thread-safe cross-thread `post()` using a lightweight TTAS
//!   spinlock-protected MPSC completion queue paired with a single pre-registered
//!   `EVFILT_USER` (`EV_CLEAR`) wakeup identifier triggered via `NOTE_TRIGGER`.
//!   This prevents `EVFILT_USER` coalescing from ever dropping posted payloads
//!   while keeping the spinlock strictly out of kernel syscalls.
//! - Coalesces timer deadlines from an indexed binary min-heap into the
//!   `kevent` `timespec` timeout and retries transparently on `EINTR`.
//! - On non-Darwin targets (Linux/Windows), compiles a lightweight portable
//!   in-memory reactor with the exact same API (`init`/`deinit`/`post`/
//!   `scheduleTimer`/`cancelTimer`/`poll`/`stats`) so `std.zest` stays 100%
//!   cross-platform across Linux, macOS, and Windows.

const std = @import("../std.zig");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const is_darwin = builtin.os.tag.isDarwin();

/// Shared `-fzest`-verified Core `.zest` scheduler types (`FiberId`, `StackClass`).
pub const sched = @import("uring_sched.zest");

/// Reactor completion key associated with an I/O registration, `post()`, or timer.
pub const CompletionKey = usize;

/// Opaque 64-bit caller tag returned alongside each completed operation or timer.
pub const UserData = u64;

/// Index of a pinned `OpSlot` in `Kqueue.slots` (used for `cancelOp`).
pub const OpId = u32;

/// Unique monotonic timer identifier returned by `scheduleTimer` and passed to `cancelTimer`.
pub const TimerId = u64;

/// Platform file descriptor type (`std.posix.fd_t` on Darwin, `i32` on portable hosts).
pub const Fd = if (is_darwin) std.posix.fd_t else i32;

/// Sentinel completion key used when delivering expired timer wheel entries from `poll`.
pub const timer_completion_key: CompletionKey = std.math.maxInt(CompletionKey);

/// Reserved `EVFILT_USER` identifier (`"ZEST"`) used to wake a blocked `kevent` call
/// when any thread posts a completion event via `Kqueue.post`.
const wake_ident: usize = 0x5A45_5354;

/// Configuration options for `Kqueue.init`.
pub const InitOptions = struct {
    /// Maximum number of concurrent in-flight kqueue I/O registrations (`>= 1`).
    max_ops: u32 = 256,
    /// Initial capacity of the internal timer min-heap.
    initial_timer_capacity: u32 = 32,
    /// Initial capacity of the cross-thread posted-event queue.
    initial_posted_capacity: u32 = 64,
};

/// Single completion event drained by `Kqueue.poll`.
///
/// Matches `std.zest.iocp.Completion` field-for-field so cross-platform reactor
/// callers can share a single completion dispatch loop.
pub const Completion = struct {
    /// Completion key associated with the fd registration, passed to `post`, or `timer_completion_key`.
    key: CompletionKey,
    /// Caller-supplied `UserData` tag.
    user_data: UserData,
    /// Bytes available/writable reported by `kevent.data` (or `bytes_transferred` passed to `post`).
    bytes_transferred: u32,
    /// Completion kind (readiness I/O, posted wakeup/message, or expired timer).
    kind: Kind,
    /// OS errno (`0` on success; populated from `kevent.data` when `EV_ERROR` is set).
    status: u32 = 0,

    pub const Kind = enum(u8) {
        io,
        posted,
        timer,
    };
};

/// Operational telemetry counters exposed by `Kqueue.stats()`.
///
/// Matches `std.zest.iocp.Stats` field-for-field for uniform observability.
pub const Stats = struct {
    submitted_ops: u64 = 0,
    completed_ops: u64 = 0,
    posted_events: u64 = 0,
    timers_scheduled: u64 = 0,
    timers_fired: u64 = 0,
    timers_cancelled: u64 = 0,
    poll_calls: u64 = 0,
    in_flight_ops: u32 = 0,
};

/// Lightweight test-and-test-and-set spinlock protecting the short MPSC
/// `posted_queue` critical section without requiring libc or `std.Io`.
///
/// Why: `Kqueue.post()` must be safe to call concurrently from any OS thread
/// on both Darwin and portable hosts. Holding the lock only for an in-memory
/// slice append/drain (never across `kevent` syscalls) keeps contention
/// sub-microsecond and completely avoids deadlock.
const SpinLock = struct {
    state: std.atomic.Value(u32) = .init(0),

    fn lock(self: *SpinLock) void {
        while (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            while (self.state.load(.monotonic) != 0) {
                std.atomic.spinLoopHint();
            }
        }
    }

    fn unlock(self: *SpinLock) void {
        self.state.store(0, .release);
    }
};

/// Pre-allocated, pinned operation slot stored contiguously in `Kqueue.slots`.
///
/// Why: Storing all in-flight registration metadata in a flat array eliminates
/// per-I/O heap allocations and pointer chasing. A monotonically incremented
/// non-zero `gen` is packed into `kevent.udata` alongside the slot index so
/// stale completions arriving after `cancelOp` + slot reuse are rejected in O(1).
const OpSlot = struct {
    fd: Fd = 0,
    filter: i16 = 0,
    in_flight: bool = false,
    gen: u32 = 1,
    key: CompletionKey = 0,
    user_data: UserData = 0,
    next_free: u32 = sched.none_index,
};

/// Indexed binary min-heap entry for reactor timers.
const TimerEntry = struct {
    deadline_ns: i64,
    id: TimerId,
    user_data: UserData,
    cancelled: bool = false,
};

/// Monotonic nanosecond clock for timer wheel deadlines.
///
/// Why: Uses `clock_gettime(CLOCK_MONOTONIC)` on Darwin and Linux so timer
/// deadlines are immune to wall-clock adjustments and require no `std.Io`
/// instance; falls back to `0` on other hosts where `sim_now_ns` drives tests.
fn monotonicNowNs() i64 {
    if (is_darwin) {
        var ts: std.c.timespec = undefined;
        if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) return 0;
        return @as(i64, ts.sec) * std.time.ns_per_s + @as(i64, ts.nsec);
    } else if (builtin.os.tag == .linux) {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @as(i64, ts.sec) * std.time.ns_per_s + @as(i64, ts.nsec);
    } else {
        return 0;
    }
}

/// Packs `(op_id, gen)` into an opaque `kevent.udata` (`usize`) token.
///
/// How: On 64-bit targets (including `aarch64-macos` and `x86_64-macos`),
/// encodes `gen` in the upper 32 bits and `op_id` in the lower 32 bits for
/// full ABA protection. On 32-bit targets, stores `op_id` directly.
fn packOpTag(op_id: OpId, gen: u32) usize {
    if (@bitSizeOf(usize) >= 64) {
        return (@as(usize, gen) << 32) | @as(usize, op_id);
    }
    return @as(usize, op_id);
}

/// Native Darwin kqueue async reactor (`std.zest.Kqueue`) with Core `.zest`
/// `FiberId`/`StackClass` integration and an O(log n) timer wheel.
///
/// Pinning & ownership invariant: `Kqueue` owns its `kq_fd` (on Darwin) and
/// heap-allocated `slots`, `timers`, and `posted_queue` buffers. Always pair
/// `Kqueue.init` with `defer kq.deinit();`.
pub const Kqueue = struct {
    pub const StackClass = sched.StackClass;
    pub const FiberId = sched.FiberId;
    pub const Options = InitOptions;
    pub const Event = Completion;

    gpa: Allocator,
    kq_fd: if (is_darwin) std.posix.fd_t else i32,
    slots: []OpSlot,
    free_head: u32,
    timers: std.ArrayListUnmanaged(TimerEntry) = .empty,
    next_timer_id: TimerId = 1,
    /// Thread-safe FIFO queue of completions submitted via `post()`.
    /// Used on both Darwin (to prevent `EVFILT_USER` coalescing from losing
    /// payloads) and non-Darwin hosts (portable in-memory reactor).
    posted_lock: SpinLock = .{},
    posted_queue: std.ArrayListUnmanaged(Completion) = .empty,
    posted_head: usize = 0,
    /// Virtual monotonic clock offset used on non-Darwin hosts without real sleep.
    sim_now_ns: i64 = 0,
    /// Atomic counter for lock-free `post()` telemetry across worker threads.
    posted_events_atomic: std.atomic.Value(u64) = .init(0),
    metrics: Stats = .{},

    pub const InitError = error{
        InvalidOptions,
        KqueueCreateFailed,
    } || Allocator.Error;

    pub const PostError = error{
        PostFailed,
    } || Allocator.Error;

    pub const SubmitError = error{
        TooManyInFlightOps,
        AlreadyRegistered,
        SubmitFailed,
        UnsupportedPlatform,
    };

    pub const PollError = error{
        PollFailed,
    } || Allocator.Error;

    /// Initializes a new kqueue reactor, creating the kernel `kqueue` fd and
    /// registering the persistent `EVFILT_USER` wakeup event on Darwin, and
    /// pre-allocating `opts.max_ops` pinned `OpSlot` entries.
    ///
    /// Guarantees zero fd or memory leaks on any partial failure via `errdefer`.
    pub fn init(gpa: Allocator, opts: InitOptions) InitError!Kqueue {
        if (opts.max_ops == 0) return error.InvalidOptions;

        const slots = try gpa.alloc(OpSlot, opts.max_ops);
        errdefer gpa.free(slots);
        for (slots, 0..) |*slot, i| {
            slot.* = .{
                .next_free = if (i + 1 < slots.len) @intCast(i + 1) else sched.none_index,
            };
        }

        var timers: std.ArrayListUnmanaged(TimerEntry) = .empty;
        errdefer timers.deinit(gpa);
        if (opts.initial_timer_capacity > 0) {
            try timers.ensureTotalCapacity(gpa, opts.initial_timer_capacity);
        }

        var posted_queue: std.ArrayListUnmanaged(Completion) = .empty;
        errdefer posted_queue.deinit(gpa);
        if (opts.initial_posted_capacity > 0) {
            try posted_queue.ensureTotalCapacity(gpa, opts.initial_posted_capacity);
        }

        const kq_fd: if (is_darwin) std.posix.fd_t else i32 = if (is_darwin) blk: {
            const fd = std.c.kqueue();
            if (fd < 0) return error.KqueueCreateFailed;
            errdefer _ = std.c.close(fd);

            // Pre-register our edge-triggered (`EV_CLEAR`) `EVFILT_USER` wakeup
            // identifier once so `post()` only needs a single `NOTE_TRIGGER`
            // transition and never mutates kernel filter membership.
            const reg = [1]std.c.Kevent{.{
                .ident = wake_ident,
                .filter = std.c.EVFILT.USER,
                .flags = std.c.EV.ADD | std.c.EV.ENABLE | std.c.EV.CLEAR,
                .fflags = 0,
                .data = 0,
                .udata = 0,
            }};
            var dummy: [1]std.c.Kevent = undefined;
            while (true) {
                const rc = std.c.kevent(fd, &reg, 1, &dummy, 0, null);
                if (rc >= 0) break;
                if (std.c.errno(rc) == .INTR) continue;
                return error.KqueueCreateFailed;
            }
            break :blk fd;
        } else -1;

        return .{
            .gpa = gpa,
            .kq_fd = kq_fd,
            .slots = slots,
            .free_head = 0,
            .timers = timers,
            .posted_queue = posted_queue,
            .sim_now_ns = monotonicNowNs(),
        };
    }

    /// Closes the Darwin `kqueue` file descriptor and frees all slot, timer,
    /// and posted-queue memory.
    pub fn deinit(self: *Kqueue) void {
        if (is_darwin) {
            _ = std.c.close(self.kq_fd);
        }
        self.timers.deinit(self.gpa);
        self.posted_queue.deinit(self.gpa);
        self.gpa.free(self.slots);
        self.* = undefined;
    }

    /// Returns a snapshot of reactor telemetry counters.
    pub fn stats(self: *const Kqueue) Stats {
        var s = self.metrics;
        s.posted_events = self.posted_events_atomic.load(.monotonic);
        return s;
    }

    /// Selects the tightest Core `.zest` `StackClass` for a given static stack budget.
    pub fn stackClassForBudget(budget_bytes: usize) StackClass {
        return StackClass.forBudget(budget_bytes);
    }

    /// Posts a custom completion event `(key, user_data, bytes_transferred)` to the
    /// reactor. Safe to call concurrently from any OS thread.
    ///
    /// How: Enqueues the full payload into the spinlock-protected `posted_queue`,
    /// releases the lock, and on Darwin triggers `EVFILT_USER` (`NOTE_TRIGGER`)
    /// to wake any thread blocked in `kevent`.
    pub fn post(self: *Kqueue, key: CompletionKey, user_data: UserData, bytes_transferred: u32) PostError!void {
        {
            self.posted_lock.lock();
            defer self.posted_lock.unlock();
            try self.posted_queue.append(self.gpa, .{
                .key = key,
                .user_data = user_data,
                .bytes_transferred = bytes_transferred,
                .kind = .posted,
                .status = 0,
            });
        }
        _ = self.posted_events_atomic.fetchAdd(1, .monotonic);

        if (is_darwin) {
            const trigger = [1]std.c.Kevent{.{
                .ident = wake_ident,
                .filter = std.c.EVFILT.USER,
                .flags = 0,
                .fflags = std.c.NOTE.TRIGGER,
                .data = 0,
                .udata = 0,
            }};
            var dummy: [1]std.c.Kevent = undefined;
            while (true) {
                const rc = std.c.kevent(self.kq_fd, &trigger, 1, &dummy, 0, null);
                if (rc >= 0) break;
                if (std.c.errno(rc) == .INTR) continue;
                return error.PostFailed;
            }
        }
    }

    /// Registers a one-shot `EVFILT_READ` readiness watch on `fd` with caller
    /// `key` and `user_data`. Returns the `OpId` usable with `cancelOp`.
    /// Returns `error.UnsupportedPlatform` on non-Darwin targets.
    pub fn submitRead(self: *Kqueue, fd: Fd, key: CompletionKey, user_data: UserData) SubmitError!OpId {
        if (!is_darwin) return error.UnsupportedPlatform;
        return self.submitFilter(fd, std.c.EVFILT.READ, key, user_data);
    }

    /// Registers a one-shot `EVFILT_WRITE` readiness watch on `fd` with caller
    /// `key` and `user_data`. Returns the `OpId` usable with `cancelOp`.
    /// Returns `error.UnsupportedPlatform` on non-Darwin targets.
    pub fn submitWrite(self: *Kqueue, fd: Fd, key: CompletionKey, user_data: UserData) SubmitError!OpId {
        if (!is_darwin) return error.UnsupportedPlatform;
        return self.submitFilter(fd, std.c.EVFILT.WRITE, key, user_data);
    }

    /// Cancels an in-flight kqueue registration by `OpId`, deleting the filter
    /// from the kernel (`EV_DELETE`) and immediately releasing the slot with an
    /// incremented generation counter so any stale event is safely discarded.
    pub fn cancelOp(self: *Kqueue, op_id: OpId) bool {
        if (!is_darwin) return false;
        if (op_id >= self.slots.len) return false;
        const slot = &self.slots[op_id];
        if (!slot.in_flight) return false;

        const del = [1]std.c.Kevent{.{
            .ident = @intCast(slot.fd),
            .filter = slot.filter,
            .flags = std.c.EV.DELETE,
            .fflags = 0,
            .data = 0,
            .udata = 0,
        }};
        var dummy: [1]std.c.Kevent = undefined;
        while (true) {
            const rc = std.c.kevent(self.kq_fd, &del, 1, &dummy, 0, null);
            if (rc >= 0) break;
            if (std.c.errno(rc) == .INTR) continue;
            // ENOENT / EBADF means the kernel already removed or closed the filter;
            // either way we reclaim the slot safely below.
            break;
        }
        self.releaseSlot(op_id);
        return true;
    }

    /// Schedules a one-shot timer firing `delay_ns` nanoseconds from now.
    /// When expired, `poll` yields a `Completion` with `.kind = .timer`,
    /// `.key = timer_completion_key`, and `.user_data = user_data`.
    pub fn scheduleTimer(self: *Kqueue, delay_ns: u64, user_data: UserData) Allocator.Error!TimerId {
        const now = self.nowNs();
        const clamped_delay: i64 = @intCast(@min(delay_ns, @as(u64, std.math.maxInt(i64))));
        const deadline = now +| clamped_delay;
        const id = self.next_timer_id;
        self.next_timer_id += 1;

        try self.timers.append(self.gpa, .{
            .deadline_ns = deadline,
            .id = id,
            .user_data = user_data,
        });
        self.siftUp(self.timers.items.len - 1);
        self.metrics.timers_scheduled += 1;
        return id;
    }

    /// Lazily cancels a pending timer by `TimerId`. Returns `true` if found and cancelled.
    pub fn cancelTimer(self: *Kqueue, id: TimerId) bool {
        for (self.timers.items) |*t| {
            if (t.id == id and !t.cancelled) {
                t.cancelled = true;
                self.metrics.timers_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    /// Drains up to `out.len` completions (readiness I/O, posted events, and expired timers),
    /// waiting at most `timeout_ms` milliseconds (`null` = wait indefinitely until an event or timer fires).
    pub fn poll(self: *Kqueue, out: []Completion, timeout_ms: ?u32) PollError!usize {
        self.metrics.poll_calls += 1;
        if (out.len == 0) return 0;

        var count: usize = 0;

        // 1. Drain any already-expired timers first.
        count += self.drainExpiredTimers(out[count..]);
        if (count == out.len) return count;

        // 2. Drain any queued cross-thread posted completions.
        count += self.drainPosted(out[count..]);
        if (count == out.len) return count;

        if (is_darwin) {
            const start_ns = self.nowNs();
            const user_deadline_ns: ?i64 = if (timeout_ms) |ms|
                start_ns +| (@as(i64, ms) * std.time.ns_per_ms)
            else
                null;

            var stack_events: [64]std.c.Kevent = undefined;
            var empty_changes: [1]std.c.Kevent = undefined;

            while (count < out.len) {
                const wait_ns = self.computeWaitTimeoutNs(user_deadline_ns, count > 0);
                var ts: std.c.timespec = undefined;
                const ts_ptr: ?*const std.c.timespec = if (wait_ns) |ns| blk: {
                    ts = .{
                        .sec = @intCast(@divTrunc(ns, std.time.ns_per_s)),
                        .nsec = @intCast(@mod(ns, std.time.ns_per_s)),
                    };
                    break :blk &ts;
                } else null;

                const want: usize = @min(out.len - count, stack_events.len);
                const rc = std.c.kevent(
                    self.kq_fd,
                    &empty_changes,
                    0,
                    &stack_events,
                    @intCast(want),
                    ts_ptr,
                );
                if (rc < 0) {
                    if (std.c.errno(rc) == .INTR) continue;
                    return error.PollFailed;
                }

                const n_events: usize = @intCast(rc);
                var saw_user_wake = false;
                for (stack_events[0..n_events]) |ev| {
                    if (ev.filter == std.c.EVFILT.USER and ev.ident == wake_ident) {
                        saw_user_wake = true;
                        continue;
                    }
                    if (self.tryValidateOpTag(ev.udata)) |op_id| {
                        const slot = &self.slots[op_id];
                        const key = slot.key;
                        const ud = slot.user_data;
                        self.releaseSlot(op_id);
                        self.metrics.completed_ops += 1;

                        const is_err = (ev.flags & std.c.EV.ERROR) != 0;
                        const status: u32 = if (is_err and ev.data > 0)
                            @intCast(@min(ev.data, std.math.maxInt(u32)))
                        else
                            0;
                        const bytes: u32 = if (!is_err and ev.data > 0)
                            @intCast(@min(ev.data, std.math.maxInt(u32)))
                        else
                            0;

                        out[count] = .{
                            .key = key,
                            .user_data = ud,
                            .bytes_transferred = bytes,
                            .kind = .io,
                            .status = status,
                        };
                        count += 1;
                        if (count == out.len) break;
                    }
                }

                if (saw_user_wake and count < out.len) {
                    count += self.drainPosted(out[count..]);
                }
                if (count < out.len) {
                    count += self.drainExpiredTimers(out[count..]);
                }

                // Exit once we collected at least one completion, timed out
                // (`n_events == 0`), or did a non-blocking poll (`wait_ns == 0`).
                if (count > 0 or n_events == 0 or (wait_ns != null and wait_ns.? == 0)) {
                    break;
                }
                // Otherwise we only consumed a coalesced stale EVFILT_USER wakeup
                // or stale cancelled op while time remains; loop to avoid returning 0 early.
            }
            return count;
        } else {
            // Portable non-Darwin reactor: if no posted events or expired timers were
            // available yet, advance the virtual clock to the next timer within timeout_ms.
            if (count == 0) {
                self.pruneCancelledTop();
                if (self.timers.items.len > 0) {
                    const next_dl = self.timers.items[0].deadline_ns;
                    const now = self.nowNs();
                    if (timeout_ms == null or
                        (next_dl <= now +| @as(i64, timeout_ms.?) * std.time.ns_per_ms))
                    {
                        if (next_dl > self.sim_now_ns) self.sim_now_ns = next_dl;
                        count += self.drainExpiredTimers(out[count..]);
                    }
                }
            }
            return count;
        }
    }

    // ---- Internal helpers ----

    /// Registers a one-shot Darwin kqueue filter (`EVFILT_READ` or `EVFILT_WRITE`)
    /// into a pinned `OpSlot`. Rejects duplicate in-flight `(fd, filter)` pairs
    /// with `error.AlreadyRegistered` (preventing kernel knote `udata` overwrite
    /// and slot leaks) and rolls back slot allocation on any kernel error.
    fn submitFilter(self: *Kqueue, fd: Fd, filter: i16, key: CompletionKey, user_data: UserData) SubmitError!OpId {
        if (fd < 0) return error.SubmitFailed;
        if (self.hasInFlightFilter(fd, filter)) return error.AlreadyRegistered;
        const op_id = self.allocSlot(fd, filter, key, user_data) orelse return error.TooManyInFlightOps;
        const slot = &self.slots[op_id];

        const change = [1]std.c.Kevent{.{
            .ident = @intCast(fd),
            .filter = filter,
            .flags = std.c.EV.ADD | std.c.EV.ENABLE | std.c.EV.ONESHOT,
            .fflags = 0,
            .data = 0,
            .udata = packOpTag(op_id, slot.gen),
        }};
        var dummy: [1]std.c.Kevent = undefined;
        while (true) {
            const rc = std.c.kevent(self.kq_fd, &change, 1, &dummy, 0, null);
            if (rc >= 0) break;
            if (std.c.errno(rc) == .INTR) continue;
            self.releaseSlot(op_id);
            return error.SubmitFailed;
        }
        self.metrics.submitted_ops += 1;
        return op_id;
    }

    /// Drains up to `out.len` completions from the spinlock-protected `posted_queue`
    /// in FIFO order, resetting once empty and compacting the consumed prefix once
    /// `posted_head >= 64` and at least half the buffer is consumed so repeated
    /// partial drains never cause unbounded backing-buffer growth.
    fn drainPosted(self: *Kqueue, out: []Completion) usize {
        self.posted_lock.lock();
        defer self.posted_lock.unlock();

        var n: usize = 0;
        while (n < out.len and self.posted_head < self.posted_queue.items.len) {
            out[n] = self.posted_queue.items[self.posted_head];
            self.posted_head += 1;
            n += 1;
        }
        if (self.posted_head == self.posted_queue.items.len) {
            self.posted_queue.clearRetainingCapacity();
            self.posted_head = 0;
        } else if (self.posted_head >= 64 and self.posted_head * 2 >= self.posted_queue.items.len) {
            const rem = self.posted_queue.items.len - self.posted_head;
            std.mem.copyForwards(
                Completion,
                self.posted_queue.items[0..rem],
                self.posted_queue.items[self.posted_head..],
            );
            self.posted_queue.items.len = rem;
            self.posted_head = 0;
        }
        return n;
    }

    /// Returns `true` if any currently in-flight `OpSlot` is already registered
    /// for the exact `(fd, filter)` kernel knote key.
    fn hasInFlightFilter(self: *const Kqueue, fd: Fd, filter: i16) bool {
        if (self.metrics.in_flight_ops == 0) return false;
        for (self.slots) |*slot| {
            if (slot.in_flight and slot.fd == fd and slot.filter == filter) {
                return true;
            }
        }
        return false;
    }

    /// Returns the current monotonic timestamp in nanoseconds (or virtual clock on
    /// non-Darwin hosts where timers advance deterministically without sleeping).
    fn nowNs(self: *const Kqueue) i64 {
        if (is_darwin) {
            return monotonicNowNs();
        }
        return @max(self.sim_now_ns, monotonicNowNs());
    }

    /// Allocates a free `OpSlot` in O(1) from the intrusive freelist.
    fn allocSlot(self: *Kqueue, fd: Fd, filter: i16, key: CompletionKey, user_data: UserData) ?OpId {
        if (self.free_head == sched.none_index) return null;
        const id = self.free_head;
        const slot = &self.slots[id];
        assert(!slot.in_flight);
        self.free_head = slot.next_free;
        slot.next_free = sched.none_index;
        slot.fd = fd;
        slot.filter = filter;
        slot.key = key;
        slot.user_data = user_data;
        slot.in_flight = true;
        self.metrics.in_flight_ops += 1;
        return id;
    }

    /// Releases an in-flight `OpSlot` back to the freelist and bumps its generation
    /// counter (skipping `0`) so stale `kevent.udata` tags cannot alias reused slots.
    fn releaseSlot(self: *Kqueue, op_id: OpId) void {
        assert(op_id < self.slots.len);
        const slot = &self.slots[op_id];
        assert(slot.in_flight);
        slot.in_flight = false;
        slot.gen = if (slot.gen == std.math.maxInt(u32)) 1 else slot.gen + 1;
        slot.next_free = self.free_head;
        self.free_head = op_id;
        assert(self.metrics.in_flight_ops > 0);
        self.metrics.in_flight_ops -= 1;
    }

    /// Validates an opaque `kevent.udata` tag against `self.slots`, checking bounds,
    /// `in_flight` state, and (on 64-bit targets) exact 32-bit generation match.
    fn tryValidateOpTag(self: *const Kqueue, tag: usize) ?OpId {
        const idx: OpId = @truncate(tag);
        if (idx >= self.slots.len) return null;
        const slot = &self.slots[idx];
        if (!slot.in_flight) return null;
        if (@bitSizeOf(usize) >= 64) {
            const gen: u32 = @truncate(tag >> 32);
            if (slot.gen != gen) return null;
        }
        return idx;
    }

    /// Computes the safe non-negative `kevent` wait duration in nanoseconds, bounded
    /// by both the caller's optional `user_deadline_ns` and the earliest active timer.
    fn computeWaitTimeoutNs(self: *Kqueue, user_deadline_ns: ?i64, already_have_events: bool) ?i64 {
        if (already_have_events) return 0;
        self.pruneCancelledTop();

        const now = self.nowNs();
        var effective_deadline: ?i64 = user_deadline_ns;
        if (self.timers.items.len > 0) {
            const next_dl = self.timers.items[0].deadline_ns;
            effective_deadline = if (effective_deadline) |udl| @min(udl, next_dl) else next_dl;
        }

        const dl = effective_deadline orelse return null;
        if (dl <= now) return 0;
        return dl - now;
    }

    /// Drains all expired, non-cancelled timers from the binary min-heap into `out`.
    fn drainExpiredTimers(self: *Kqueue, out: []Completion) usize {
        var n: usize = 0;
        const now = self.nowNs();
        while (n < out.len) {
            self.pruneCancelledTop();
            if (self.timers.items.len == 0) break;
            if (self.timers.items[0].deadline_ns > now) break;
            const t = self.popMinTimer();
            self.metrics.timers_fired += 1;
            out[n] = .{
                .key = timer_completion_key,
                .user_data = t.user_data,
                .bytes_transferred = 0,
                .kind = .timer,
                .status = 0,
            };
            n += 1;
        }
        return n;
    }

    /// Pops lazily cancelled timer entries from the root of the min-heap.
    fn pruneCancelledTop(self: *Kqueue) void {
        while (self.timers.items.len > 0 and self.timers.items[0].cancelled) {
            _ = self.popMinTimer();
        }
    }

    /// Removes and returns the earliest-deadline `TimerEntry` in O(log n).
    fn popMinTimer(self: *Kqueue) TimerEntry {
        assert(self.timers.items.len > 0);
        const top = self.timers.items[0];
        const last = self.timers.pop().?;
        if (self.timers.items.len > 0) {
            self.timers.items[0] = last;
            self.siftDown(0);
        }
        return top;
    }

    /// Restores min-heap ordering upward from `start_idx` after insertion.
    fn siftUp(self: *Kqueue, start_idx: usize) void {
        var idx = start_idx;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (self.timers.items[idx].deadline_ns >= self.timers.items[parent].deadline_ns) break;
            std.mem.swap(TimerEntry, &self.timers.items[idx], &self.timers.items[parent]);
            idx = parent;
        }
    }

    /// Restores min-heap ordering downward from `start_idx` after root removal.
    fn siftDown(self: *Kqueue, start_idx: usize) void {
        var idx = start_idx;
        const len = self.timers.items.len;
        while (true) {
            const left = idx * 2 + 1;
            const right = left + 1;
            var smallest = idx;
            if (left < len and self.timers.items[left].deadline_ns < self.timers.items[smallest].deadline_ns) {
                smallest = left;
            }
            if (right < len and self.timers.items[right].deadline_ns < self.timers.items[smallest].deadline_ns) {
                smallest = right;
            }
            if (smallest == idx) break;
            std.mem.swap(TimerEntry, &self.timers.items[idx], &self.timers.items[smallest]);
            idx = smallest;
        }
    }
};

test "Kqueue internal: duplicate (fd, filter) detection prevents slot leaks" {
    const gpa = std.testing.allocator;
    var reactor = try Kqueue.init(gpa, .{ .max_ops = 4 });
    defer reactor.deinit();

    const fd: Fd = 7;
    const filt_read: i16 = -1;
    const filt_write: i16 = -2;

    try std.testing.expect(!reactor.hasInFlightFilter(fd, filt_read));
    const op_read = reactor.allocSlot(fd, filt_read, 0x10, 101).?;
    try std.testing.expect(reactor.hasInFlightFilter(fd, filt_read));
    // Different filter on the same fd is allowed (EVFILT_READ and EVFILT_WRITE are distinct knotes).
    try std.testing.expect(!reactor.hasInFlightFilter(fd, filt_write));
    const op_write = reactor.allocSlot(fd, filt_write, 0x20, 202).?;
    try std.testing.expect(reactor.hasInFlightFilter(fd, filt_write));
    try std.testing.expectEqual(@as(u32, 2), reactor.stats().in_flight_ops);

    // Releasing op_read clears its (fd, filter) registration and bumps generation.
    const old_tag = packOpTag(op_read, reactor.slots[op_read].gen);
    reactor.releaseSlot(op_read);
    try std.testing.expect(!reactor.hasInFlightFilter(fd, filt_read));
    try std.testing.expect(reactor.hasInFlightFilter(fd, filt_write));
    try std.testing.expectEqual(@as(?OpId, null), reactor.tryValidateOpTag(old_tag));

    reactor.releaseSlot(op_write);
    try std.testing.expectEqual(@as(u32, 0), reactor.stats().in_flight_ops);
}
