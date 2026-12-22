//! Native Windows IOCP (`std.zest.Iocp`) async reactor & timer wheel.
//!
//! Why: Provides a zero-allocation-per-op, batched Windows I/O Completion Port
//! reactor (`CreateIoCompletionPort`, `GetQueuedCompletionStatusEx`,
//! `PostQueuedCompletionStatus`, overlapped `ReadFile`/`WriteFile`, and
//! Winsock2 `WSARecv`/`WSASend`) that shares Zest's `-fzest`-verified Core
//! `.zest` scheduling primitives (`FiberId`, `StackClass`, stack budgeting)
//! without leaking any raw pointers or Win32 handles into `.zest` modules.
//!
//! How:
//! - Pre-allocates a flat, contiguous `OverlappedSlot` pool (`[]OverlappedSlot`)
//!   indexed by an O(1) free list so overlapped I/O operations never allocate
//!   on the hot path and `OVERLAPPED` / `WSABUF` structures remain pinned at
//!   stable addresses while in flight.
//! - Uses `GetQueuedCompletionStatusEx` to drain batches of completions in a
//!   single kernel transition, coalescing timer deadlines from an indexed
//!   binary min-heap into the IOCP wait timeout.
//! - On non-Windows targets, compiles a lightweight in-memory portable reactor
//!   with the exact same API (`init`/`deinit`/`post`/`scheduleTimer`/
//!   `cancelTimer`/`poll`/`stats`) so `std.zest` stays 100% cross-platform
//!   across Linux, macOS, and Windows.

const std = @import("../std.zig");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

/// Shared `-fzest`-verified Core `.zest` scheduler types (`FiberId`, `StackClass`).
pub const sched = @import("uring_sched.zest");

/// Windows IOCP completion key (`ULONG_PTR` on Windows, `usize` everywhere).
pub const CompletionKey = usize;

/// Opaque 64-bit caller tag returned alongside each completed operation or timer.
pub const UserData = u64;

/// Index of a pinned `OverlappedSlot` in `Iocp.slots` (used for `cancelOp`).
pub const OpId = u32;

/// Unique monotonic timer identifier returned by `scheduleTimer` and passed to `cancelTimer`.
pub const TimerId = u64;

/// Sentinel completion key used when delivering expired timer wheel entries from `poll`.
pub const timer_completion_key: CompletionKey = std.math.maxInt(CompletionKey);

/// Configuration options for `Iocp.init`.
pub const InitOptions = struct {
    /// Maximum number of concurrent in-flight overlapped I/O operations (`>= 1`).
    max_ops: u32 = 256,
    /// Windows IOCP `NumberOfConcurrentThreads` hint (`0` = OS chooses CPU count).
    concurrency_hint: u32 = 0,
    /// Initial capacity of the internal timer min-heap.
    initial_timer_capacity: u32 = 32,
};

/// Single completion event drained by `Iocp.poll`.
pub const Completion = struct {
    /// Completion key associated with the handle, passed to `post`, or `timer_completion_key`.
    key: CompletionKey,
    /// Caller-supplied `UserData` tag.
    user_data: UserData,
    /// Number of bytes transferred by the I/O operation (or `bytes_transferred` passed to `post`).
    bytes_transferred: u32,
    /// Completion kind (overlapped I/O, posted wakeup/message, or expired timer).
    kind: Kind,
    /// OS status / NTSTATUS low 32 bits (`0` on success).
    status: u32 = 0,

    pub const Kind = enum(u8) {
        io,
        posted,
        timer,
    };
};

/// Operational telemetry counters exposed by `Iocp.stats()`.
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

/// Win32 IOCP, overlapped file, and Winsock2 FFI declarations (Windows-only).
///
/// Why: Zig 0.17 keeps `std.os.windows.kernel32` minimal; declaring the exact
/// Win64 `callconv(.winapi)` signatures here avoids libc and links directly
/// against `kernel32.dll` (and `ws2_32.dll` only when `submitWsa*` is called).
pub const win32 = if (builtin.os.tag == .windows) struct {
    const windows = std.os.windows;

    pub const HANDLE = windows.HANDLE;
    pub const SOCKET = windows.ws2_32.SOCKET;
    pub const BOOL = windows.BOOL;
    pub const DWORD = windows.DWORD;
    pub const ULONG = u32;
    pub const ULONG_PTR = usize;
    pub const LPVOID = ?*anyopaque;

    pub const INVALID_HANDLE_VALUE: HANDLE = windows.INVALID_HANDLE_VALUE;
    pub const INFINITE: DWORD = 0xFFFF_FFFF;
    pub const ERROR_IO_PENDING: DWORD = 997;
    pub const WAIT_TIMEOUT: DWORD = 258;
    pub const SOCKET_ERROR: c_int = -1;
    pub const WSA_IO_PENDING: c_int = 997;

    /// Win32 `OVERLAPPED` structure (32 bytes on x86_64).
    pub const OVERLAPPED = extern struct {
        Internal: ULONG_PTR = 0,
        InternalHigh: ULONG_PTR = 0,
        DUMMYUNIONNAME: extern union {
            DUMMYSTRUCTNAME: extern struct {
                Offset: DWORD = 0,
                OffsetHigh: DWORD = 0,
            },
            Pointer: LPVOID,
        } = .{ .DUMMYSTRUCTNAME = .{} },
        hEvent: ?HANDLE = null,
    };

    /// Win32 `OVERLAPPED_ENTRY` returned in batches by `GetQueuedCompletionStatusEx`.
    ///
    /// Why `lpOverlapped: usize`: `PostQueuedCompletionStatus` passes arbitrary caller
    /// tags (including unaligned odd `user_data` values) verbatim in `lpOverlapped`.
    /// Storing the raw address as `usize` avoids Zig's pointer-alignment safety panics
    /// in `Debug`/`ReleaseSafe`; `trySlotFromOverlapped` validates bounds and stride
    /// alignment before indexing `Iocp.slots`.
    pub const OVERLAPPED_ENTRY = extern struct {
        lpCompletionKey: ULONG_PTR = 0,
        lpOverlapped: usize = 0,
        Internal: ULONG_PTR = 0,
        dwNumberOfBytesTransferred: DWORD = 0,
    };

    /// Winsock2 scatter/gather buffer descriptor (`WSABUF`).
    pub const WSABUF = extern struct {
        len: ULONG,
        buf: [*]u8,
    };

    pub extern "kernel32" fn CreateIoCompletionPort(
        FileHandle: HANDLE,
        ExistingCompletionPort: ?HANDLE,
        CompletionKey: ULONG_PTR,
        NumberOfConcurrentThreads: DWORD,
    ) callconv(.winapi) ?HANDLE;

    pub extern "kernel32" fn GetQueuedCompletionStatusEx(
        CompletionPort: HANDLE,
        lpCompletionPortEntries: [*]OVERLAPPED_ENTRY,
        ulCount: ULONG,
        ulNumEntriesRemoved: *ULONG,
        dwMilliseconds: DWORD,
        fAlertable: BOOL,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn PostQueuedCompletionStatus(
        CompletionPort: HANDLE,
        dwNumberOfBytesTransferred: DWORD,
        dwCompletionKey: ULONG_PTR,
        lpOverlapped: usize,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn ReadFile(
        hFile: HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: DWORD,
        lpNumberOfBytesRead: ?*DWORD,
        lpOverlapped: ?*OVERLAPPED,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: ?*DWORD,
        lpOverlapped: ?*OVERLAPPED,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn CancelIoEx(
        hFile: HANDLE,
        lpOverlapped: ?*OVERLAPPED,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn CloseHandle(
        hObject: HANDLE,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn GetLastError() callconv(.winapi) DWORD;

    pub extern "kernel32" fn QueryPerformanceCounter(
        lpPerformanceCount: *i64,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn QueryPerformanceFrequency(
        lpFrequency: *i64,
    ) callconv(.winapi) BOOL;

    pub extern "ws2_32" fn WSARecv(
        s: SOCKET,
        lpBuffers: [*]WSABUF,
        dwBufferCount: DWORD,
        lpNumberOfBytesRecvd: ?*DWORD,
        lpFlags: *DWORD,
        lpOverlapped: ?*OVERLAPPED,
        lpCompletionRoutine: ?*const anyopaque,
    ) callconv(.winapi) c_int;

    pub extern "ws2_32" fn WSASend(
        s: SOCKET,
        lpBuffers: [*]WSABUF,
        dwBufferCount: DWORD,
        lpNumberOfBytesSent: ?*DWORD,
        dwFlags: DWORD,
        lpOverlapped: ?*OVERLAPPED,
        lpCompletionRoutine: ?*const anyopaque,
    ) callconv(.winapi) c_int;

    pub extern "ws2_32" fn WSAGetLastError() callconv(.winapi) c_int;
} else struct {
    pub const HANDLE = usize;
    pub const SOCKET = usize;
};

/// Pinned overlapped I/O slot stored contiguously in `Iocp.slots`.
///
/// Layout invariant: `overlapped` MUST remain the first field (offset 0) so
/// `@fieldParentPtr("overlapped", ptr)` recovers the owning slot in O(1) from
/// the `*win32.OVERLAPPED` pointer returned by `GetQueuedCompletionStatusEx`.
const OverlappedSlot = if (builtin.os.tag == .windows) struct {
    overlapped: win32.OVERLAPPED = .{},
    wsabuf: win32.WSABUF = .{ .len = 0, .buf = undefined },
    wsa_flags: win32.DWORD = 0,
    user_data: UserData = 0,
    next_free: u32 = sched.none_index,
    in_flight: bool = false,
} else struct {
    user_data: UserData = 0,
    next_free: u32 = sched.none_index,
    in_flight: bool = false,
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
/// Why: Uses `QueryPerformanceCounter` on Windows (sub-microsecond, monotonic)
/// and `clock_gettime(MONOTONIC)` / portable fallback on POSIX so timer tests
/// work deterministically without requiring a `std.Io` instance.
fn monotonicNowNs() i64 {
    if (builtin.os.tag == .windows) {
        var freq: i64 = 1;
        var counter: i64 = 0;
        _ = win32.QueryPerformanceFrequency(&freq);
        _ = win32.QueryPerformanceCounter(&counter);
        if (freq <= 0) return 0;
        const scaled: i128 = @divTrunc(@as(i128, counter) * std.time.ns_per_s, @as(i128, freq));
        return @intCast(std.math.clamp(scaled, 0, std.math.maxInt(i64)));
    } else if (builtin.os.tag == .linux) {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @as(i64, ts.sec) * std.time.ns_per_s + @as(i64, ts.nsec);
    } else {
        return 0;
    }
}

/// Native Windows IOCP async reactor (`std.zest.Iocp`) with Core `.zest`
/// `FiberId`/`StackClass` integration and an O(log n) timer wheel.
///
/// Pinning invariant: Once overlapped operations are in flight on Windows,
/// `Iocp` owns its heap-allocated `slots` slice (which stays pinned at its
/// heap address even if `Iocp` is moved before `deinit()`). Always pair
/// `Iocp.init` with `defer iocp.deinit();`.
pub const Iocp = struct {
    pub const StackClass = sched.StackClass;
    pub const FiberId = sched.FiberId;
    pub const Options = InitOptions;
    pub const Event = Completion;

    gpa: Allocator,
    port: if (builtin.os.tag == .windows) win32.HANDLE else usize,
    slots: []OverlappedSlot,
    free_head: u32,
    timers: std.ArrayListUnmanaged(TimerEntry) = .empty,
    next_timer_id: TimerId = 1,
    /// Portable in-memory posted-event ring used on non-Windows hosts.
    sim_queue: std.ArrayListUnmanaged(Completion) = .empty,
    sim_head: usize = 0,
    /// Virtual monotonic clock offset used on non-Windows hosts without real sleep.
    sim_now_ns: i64 = 0,
    /// Atomic counter for thread-safe `post()` telemetry (Windows `PostQueuedCompletionStatus`
    /// may be invoked concurrently from any worker thread).
    posted_events_atomic: std.atomic.Value(u64) = .init(0),
    metrics: Stats = .{},

    pub const InitError = error{
        InvalidOptions,
        CreateCompletionPortFailed,
    } || Allocator.Error;

    pub const SubmitError = error{
        TooManyInFlightOps,
        SubmitFailed,
        UnsupportedPlatform,
    };

    pub const PollError = error{
        PollFailed,
    } || Allocator.Error;

    /// Initializes a new IOCP reactor, creating the OS completion port on Windows
    /// and pre-allocating `opts.max_ops` pinned `OverlappedSlot` entries.
    pub fn init(gpa: Allocator, opts: InitOptions) InitError!Iocp {
        if (opts.max_ops == 0) return error.InvalidOptions;

        const slots = try gpa.alloc(OverlappedSlot, opts.max_ops);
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

        const port = if (builtin.os.tag == .windows) blk: {
            const h = win32.CreateIoCompletionPort(
                win32.INVALID_HANDLE_VALUE,
                null,
                0,
                opts.concurrency_hint,
            ) orelse return error.CreateCompletionPortFailed;
            break :blk h;
        } else @as(usize, 0);

        return .{
            .gpa = gpa,
            .port = port,
            .slots = slots,
            .free_head = 0,
            .timers = timers,
            .sim_now_ns = monotonicNowNs(),
        };
    }

    /// Closes the IOCP handle (on Windows) and frees all slot and timer memory.
    pub fn deinit(self: *Iocp) void {
        if (builtin.os.tag == .windows) {
            _ = win32.CloseHandle(self.port);
        }
        self.timers.deinit(self.gpa);
        self.sim_queue.deinit(self.gpa);
        self.gpa.free(self.slots);
        self.* = undefined;
    }

    /// Returns a snapshot of reactor telemetry counters.
    ///
    /// Uses `.acquire` on `posted_events_atomic` to pair with `.release` in `post()`,
    /// ensuring any consumer observing a completion drained via `poll()` sees
    /// `posted_events` already incremented.
    pub fn stats(self: *const Iocp) Stats {
        var s = self.metrics;
        s.posted_events = self.posted_events_atomic.load(.acquire);
        return s;
    }

    /// Selects the tightest Core `.zest` `StackClass` for a given static stack budget.
    pub fn stackClassForBudget(budget_bytes: usize) StackClass {
        return StackClass.forBudget(budget_bytes);
    }

    /// Associates a Windows file/pipe/socket `handle` with this IOCP under `key`.
    /// Returns `error.UnsupportedPlatform` on non-Windows targets.
    pub fn associateHandle(self: *Iocp, handle: win32.HANDLE, key: CompletionKey) error{ AssociateFailed, UnsupportedPlatform }!void {
        if (builtin.os.tag != .windows) return error.UnsupportedPlatform;
        const res = win32.CreateIoCompletionPort(handle, self.port, key, 0);
        if (res == null) return error.AssociateFailed;
    }

    /// Posts a custom completion event `(key, user_data, bytes_transferred)` to the
    /// reactor. Safe to call from any thread on Windows via `PostQueuedCompletionStatus`.
    ///
    /// Happens-before invariant: on Windows, `posted_events_atomic` is incremented
    /// with `.release` *before* calling `PostQueuedCompletionStatus` (and rolled back
    /// on failure). Because enqueuing to and dequeuing from the IOCP kernel queue
    /// synchronizes producer and consumer threads, any consumer that drains a posted
    /// completion via `GetQueuedCompletionStatusEx` and then reads `stats()` (`.acquire`)
    /// is guaranteed to observe `posted_events` already incremented for that packet.
    pub fn post(self: *Iocp, key: CompletionKey, user_data: UserData, bytes_transferred: u32) !void {
        if (builtin.os.tag == .windows) {
            const ov_tag: usize = @truncate(user_data);
            _ = self.posted_events_atomic.fetchAdd(1, .release);
            if (win32.PostQueuedCompletionStatus(self.port, bytes_transferred, key, ov_tag) == .FALSE) {
                _ = self.posted_events_atomic.fetchSub(1, .monotonic);
                return error.PostFailed;
            }
        } else {
            try self.sim_queue.append(self.gpa, .{
                .key = key,
                .user_data = user_data,
                .bytes_transferred = bytes_transferred,
                .kind = .posted,
                .status = 0,
            });
            _ = self.posted_events_atomic.fetchAdd(1, .release);
        }
    }

    /// Submits an asynchronous overlapped `ReadFile` on an IOCP-associated handle
    /// opened with `FILE_FLAG_OVERLAPPED` at byte offset `offset`.
    ///
    /// Returns the `OpId` handle (usable with `cancelOp`). The caller must keep
    /// `buf` alive and pinned until the corresponding completion is drained by `poll`.
    pub fn submitReadFile(
        self: *Iocp,
        handle: win32.HANDLE,
        buf: []u8,
        offset: u64,
        user_data: UserData,
    ) SubmitError!OpId {
        if (builtin.os.tag != .windows) return error.UnsupportedPlatform;
        const op_id = self.allocSlot(user_data) orelse return error.TooManyInFlightOps;
        const slot = &self.slots[op_id];
        slot.overlapped = .{
            .DUMMYUNIONNAME = .{ .DUMMYSTRUCTNAME = .{
                .Offset = @truncate(offset),
                .OffsetHigh = @truncate(offset >> 32),
            } },
        };
        const len: win32.DWORD = @intCast(@min(buf.len, std.math.maxInt(win32.DWORD)));
        const ok = win32.ReadFile(handle, buf.ptr, len, null, &slot.overlapped);
        if (ok == .FALSE) {
            const err = win32.GetLastError();
            if (err != win32.ERROR_IO_PENDING) {
                self.releaseSlot(op_id);
                return error.SubmitFailed;
            }
        }
        self.metrics.submitted_ops += 1;
        return op_id;
    }

    /// Submits an asynchronous overlapped `WriteFile` on an IOCP-associated handle
    /// opened with `FILE_FLAG_OVERLAPPED` at byte offset `offset`.
    pub fn submitWriteFile(
        self: *Iocp,
        handle: win32.HANDLE,
        data: []const u8,
        offset: u64,
        user_data: UserData,
    ) SubmitError!OpId {
        if (builtin.os.tag != .windows) return error.UnsupportedPlatform;
        const op_id = self.allocSlot(user_data) orelse return error.TooManyInFlightOps;
        const slot = &self.slots[op_id];
        slot.overlapped = .{
            .DUMMYUNIONNAME = .{ .DUMMYSTRUCTNAME = .{
                .Offset = @truncate(offset),
                .OffsetHigh = @truncate(offset >> 32),
            } },
        };
        const len: win32.DWORD = @intCast(@min(data.len, std.math.maxInt(win32.DWORD)));
        const ok = win32.WriteFile(handle, data.ptr, len, null, &slot.overlapped);
        if (ok == .FALSE) {
            const err = win32.GetLastError();
            if (err != win32.ERROR_IO_PENDING) {
                self.releaseSlot(op_id);
                return error.SubmitFailed;
            }
        }
        self.metrics.submitted_ops += 1;
        return op_id;
    }

    /// Submits an asynchronous Winsock2 `WSARecv` on an IOCP-associated socket.
    pub fn submitWsaRecv(
        self: *Iocp,
        socket: win32.SOCKET,
        buf: []u8,
        user_data: UserData,
    ) SubmitError!OpId {
        if (builtin.os.tag != .windows) return error.UnsupportedPlatform;
        const op_id = self.allocSlot(user_data) orelse return error.TooManyInFlightOps;
        const slot = &self.slots[op_id];
        slot.overlapped = .{};
        slot.wsabuf = .{
            .len = @intCast(@min(buf.len, std.math.maxInt(win32.ULONG))),
            .buf = buf.ptr,
        };
        slot.wsa_flags = 0;
        const rc = win32.WSARecv(socket, @ptrCast(&slot.wsabuf), 1, null, &slot.wsa_flags, &slot.overlapped, null);
        if (rc == win32.SOCKET_ERROR) {
            const err = win32.WSAGetLastError();
            if (err != win32.WSA_IO_PENDING) {
                self.releaseSlot(op_id);
                return error.SubmitFailed;
            }
        }
        self.metrics.submitted_ops += 1;
        return op_id;
    }

    /// Submits an asynchronous Winsock2 `WSASend` on an IOCP-associated socket.
    pub fn submitWsaSend(
        self: *Iocp,
        socket: win32.SOCKET,
        data: []const u8,
        user_data: UserData,
    ) SubmitError!OpId {
        if (builtin.os.tag != .windows) return error.UnsupportedPlatform;
        const op_id = self.allocSlot(user_data) orelse return error.TooManyInFlightOps;
        const slot = &self.slots[op_id];
        slot.overlapped = .{};
        slot.wsabuf = .{
            .len = @intCast(@min(data.len, std.math.maxInt(win32.ULONG))),
            .buf = @constCast(data.ptr),
        };
        const rc = win32.WSASend(socket, @ptrCast(&slot.wsabuf), 1, null, 0, &slot.overlapped, null);
        if (rc == win32.SOCKET_ERROR) {
            const err = win32.WSAGetLastError();
            if (err != win32.WSA_IO_PENDING) {
                self.releaseSlot(op_id);
                return error.SubmitFailed;
            }
        }
        self.metrics.submitted_ops += 1;
        return op_id;
    }

    /// Requests cancellation of an in-flight overlapped operation via `CancelIoEx`.
    /// Note: The slot is still reclaimed only when `poll` drains the resulting completion.
    pub fn cancelOp(self: *Iocp, handle: win32.HANDLE, op_id: OpId) bool {
        if (builtin.os.tag != .windows) return false;
        if (op_id >= self.slots.len) return false;
        const slot = &self.slots[op_id];
        if (!slot.in_flight) return false;
        return win32.CancelIoEx(handle, &slot.overlapped) != .FALSE;
    }

    /// Schedules a one-shot timer firing `delay_ns` nanoseconds from now.
    /// When expired, `poll` yields a `Completion` with `.kind = .timer`,
    /// `.key = timer_completion_key`, and `.user_data = user_data`.
    pub fn scheduleTimer(self: *Iocp, delay_ns: u64, user_data: UserData) Allocator.Error!TimerId {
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
    pub fn cancelTimer(self: *Iocp, id: TimerId) bool {
        for (self.timers.items) |*t| {
            if (t.id == id and !t.cancelled) {
                t.cancelled = true;
                self.metrics.timers_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    /// Drains up to `out.len` completions (overlapped I/O, posted events, and expired timers),
    /// waiting at most `timeout_ms` milliseconds (`null` = wait indefinitely until an event or timer fires).
    pub fn poll(self: *Iocp, out: []Completion, timeout_ms: ?u32) PollError!usize {
        self.metrics.poll_calls += 1;
        if (out.len == 0) return 0;

        var count: usize = 0;

        // 1. Drain any already-expired timers first.
        count += self.drainExpiredTimers(out[count..]);
        if (count == out.len) return count;

        // 2. Compute effective kernel wait timeout bounded by the next active timer.
        const effective_timeout_ms: ?u32 = self.computeWaitTimeoutMs(timeout_ms, count > 0);

        if (builtin.os.tag == .windows) {
            var stack_entries: [64]win32.OVERLAPPED_ENTRY = undefined;
            const want: usize = @min(out.len - count, stack_entries.len);
            var removed: win32.ULONG = 0;
            const wait_ms: win32.DWORD = effective_timeout_ms orelse win32.INFINITE;

            const ok = win32.GetQueuedCompletionStatusEx(
                self.port,
                &stack_entries,
                @intCast(want),
                &removed,
                wait_ms,
                .FALSE,
            );
            if (ok == .FALSE) {
                const err = win32.GetLastError();
                if (err != win32.WAIT_TIMEOUT) return error.PollFailed;
            } else {
                for (stack_entries[0..removed]) |entry| {
                    if (self.trySlotFromOverlapped(entry.lpOverlapped)) |op_id| {
                        const ud = self.slots[op_id].user_data;
                        self.releaseSlot(op_id);
                        self.metrics.completed_ops += 1;
                        out[count] = .{
                            .key = entry.lpCompletionKey,
                            .user_data = ud,
                            .bytes_transferred = entry.dwNumberOfBytesTransferred,
                            .kind = .io,
                            .status = @truncate(entry.Internal),
                        };
                    } else {
                        out[count] = .{
                            .key = entry.lpCompletionKey,
                            .user_data = entry.lpOverlapped,
                            .bytes_transferred = entry.dwNumberOfBytesTransferred,
                            .kind = .posted,
                            .status = @truncate(entry.Internal),
                        };
                    }
                    count += 1;
                }
            }

            // 3. Re-check timers after waking from the kernel wait.
            if (count < out.len) {
                count += self.drainExpiredTimers(out[count..]);
            }
            return count;
        } else {
            // Portable non-Windows reactor: drain queued posted events, then advance
            // virtual clock if no posted events were available and a timer is pending.
            while (count < out.len and self.sim_head < self.sim_queue.items.len) {
                out[count] = self.sim_queue.items[self.sim_head];
                self.sim_head += 1;
                count += 1;
            }
            if (self.sim_head == self.sim_queue.items.len) {
                self.sim_queue.clearRetainingCapacity();
                self.sim_head = 0;
            }
            if (count == 0) {
                self.pruneCancelledTop();
                if (self.timers.items.len > 0) {
                    const next_dl = self.timers.items[0].deadline_ns;
                    const now = self.nowNs();
                    if (effective_timeout_ms == null or
                        (next_dl <= now +| @as(i64, effective_timeout_ms.?) * std.time.ns_per_ms))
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

    fn nowNs(self: *const Iocp) i64 {
        if (builtin.os.tag == .windows) {
            return monotonicNowNs();
        }
        return @max(self.sim_now_ns, monotonicNowNs());
    }

    fn allocSlot(self: *Iocp, user_data: UserData) ?OpId {
        if (self.free_head == sched.none_index) return null;
        const id = self.free_head;
        const slot = &self.slots[id];
        assert(!slot.in_flight);
        self.free_head = slot.next_free;
        slot.next_free = sched.none_index;
        slot.user_data = user_data;
        slot.in_flight = true;
        self.metrics.in_flight_ops += 1;
        return id;
    }

    fn releaseSlot(self: *Iocp, op_id: OpId) void {
        assert(op_id < self.slots.len);
        const slot = &self.slots[op_id];
        assert(slot.in_flight);
        slot.in_flight = false;
        slot.next_free = self.free_head;
        self.free_head = op_id;
        assert(self.metrics.in_flight_ops > 0);
        self.metrics.in_flight_ops -= 1;
    }

    fn trySlotFromOverlapped(self: *const Iocp, ov_addr: usize) ?OpId {
        if (builtin.os.tag != .windows) return null;
        if (ov_addr == 0) return null;
        const base = @intFromPtr(self.slots.ptr);
        const stride = @sizeOf(OverlappedSlot);
        const end = base + self.slots.len * stride;
        if (ov_addr < base or ov_addr >= end) return null;
        const diff = ov_addr - base;
        if (diff % stride != 0) return null;
        const idx: OpId = @intCast(diff / stride);
        if (!self.slots[idx].in_flight) return null;
        return idx;
    }

    fn computeWaitTimeoutMs(self: *Iocp, user_timeout_ms: ?u32, already_have_events: bool) ?u32 {
        // Non-blocking drain if we already collected expired timers in this poll call.
        if (already_have_events) return 0;
        self.pruneCancelledTop();
        if (self.timers.items.len == 0) return user_timeout_ms;

        const now = self.nowNs();
        const next_dl = self.timers.items[0].deadline_ns;
        if (next_dl <= now) return 0;

        const rem_ns: u64 = @intCast(next_dl - now);
        // Round up to avoid busy-spinning on sub-millisecond remainders.
        const rem_ms_u64 = (rem_ns + std.time.ns_per_ms - 1) / std.time.ns_per_ms;
        const timer_ms: u32 = @intCast(@min(rem_ms_u64, @as(u64, std.math.maxInt(u32) - 1)));
        if (user_timeout_ms) |u| {
            return @min(u, timer_ms);
        }
        return timer_ms;
    }

    fn drainExpiredTimers(self: *Iocp, out: []Completion) usize {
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

    fn pruneCancelledTop(self: *Iocp) void {
        while (self.timers.items.len > 0 and self.timers.items[0].cancelled) {
            _ = self.popMinTimer();
        }
    }

    fn popMinTimer(self: *Iocp) TimerEntry {
        assert(self.timers.items.len > 0);
        const top = self.timers.items[0];
        const last = self.timers.pop().?;
        if (self.timers.items.len > 0) {
            self.timers.items[0] = last;
            self.siftDown(0);
        }
        return top;
    }

    fn siftUp(self: *Iocp, start_idx: usize) void {
        var idx = start_idx;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (self.timers.items[idx].deadline_ns >= self.timers.items[parent].deadline_ns) break;
            std.mem.swap(TimerEntry, &self.timers.items[idx], &self.timers.items[parent]);
            idx = parent;
        }
    }

    fn siftDown(self: *Iocp, start_idx: usize) void {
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
