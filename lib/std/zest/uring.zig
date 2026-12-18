//! Native Zest M:N Linux `io_uring` async runtime (`std.zest.Uring`).
//!
//! Why: Provides direct, zero-VTable monomorphized async APIs (`spawn`,
//! `spawnSized`, `spawnBudgeted`, `netRecvProvided`, `netSend`, `sleep`,
//! `futexWait`/`futexWake`) backed by the `-fzest`-verified Core `.zest`
//! scheduler (`uring_sched.zest`) and the audited `.zig` micro-kernel
//! (`uring_kernel.zig`), PLUS a thin `uring.io() std.Io` adapter for seamless
//! interoperability with `std.zest.{TaskGroup,Future,Channel,AsyncMutex,selectFirst}`
//! and `std.Io.net`.
//!
//! How:
//! - Integrates with ZestSSA's compile-time transitive call-graph stack budget
//!   analyzer (`StackClass.forBudget`, `StackClass.forStackBudgetResult`,
//!   `spawnBudgeted`) so tasks run on tight page-backed slabs (8/16/32/64 KiB)
//!   with out-of-band `FiberSlot` metadata (zero Page-0 writes).
//! - Exposes zero-copy per-worker `IORING_REGISTER_PBUF_RING` receives via
//!   `netRecvProvided` -> `ProvidedPacket` (supporting Linux 6.12+ incremental
//!   consumption, 5.19–6.11 whole-buffer mode, and automatic fallback `RECV`).

const std = @import("../std.zig");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const Io = std.Io;
const Dir = Io.Dir;
const File = Io.File;
const net = Io.net;
const linux = std.os.linux;
const posix = std.posix;

pub const sched = @import("uring_sched.zest");
pub const kernel_mod = @import("uring_kernel.zig");

const Kernel = kernel_mod.Kernel;
const Worker = kernel_mod.Worker;
const CancelRegion = Kernel.CancelRegion;
const addressFromPosix = Io.Threaded.addressFromPosix;
const addressToPosix = Io.Threaded.addressToPosix;
const PosixAddress = Io.Threaded.PosixAddress;
const posixAddressFamily = Io.Threaded.posixAddressFamily;
const posixSocketModeProtocol = Io.Threaded.posixSocketModeProtocol;
const errnoBug = Io.Threaded.errnoBug;

/// Native Zest M:N Linux `io_uring` async runtime.
///
/// Pinning invariant: Once `init()` succeeds, `Uring` must stay at a stable
/// address until `deinit()` returns (worker threads and fibers hold pointers
/// into `self.kernel`).
pub const Uring = struct {
    pub const StackClass = sched.StackClass;
    pub const FiberId = sched.FiberId;
    pub const PbufMode = sched.PbufMode;
    pub const InitOptions = kernel_mod.KernelOptions;
    pub const Stats = kernel_mod.KernelStats;

    /// Zero-copy packet leased from a worker's `IORING_REGISTER_PBUF_RING` (or
    /// owned fallback buffer when `PBUF_RING` is unavailable or momentarily full).
    ///
    /// Lifecycle: Every `ProvidedPacket` returned by `netRecvProvided` MUST be
    /// explicitly released via `defer pkt.release();` (or `pkt.deinit()`) before
    /// returning or yielding across slow operations. Double-release and
    /// use-after-release are caught via `sched.ProvidedPacketHandle` assertions.
    pub const ProvidedPacket = struct {
        handle: sched.ProvidedPacketHandle,
        data: []const u8,
        kernel: *Kernel,
        fallback_buf: ?[]u8 = null,

        /// Returns the received payload bytes (empty slice on EOF).
        pub inline fn bytes(self: *const ProvidedPacket) []const u8 {
            self.handle.assertReadable();
            return self.data;
        }

        /// Returns the payload byte length (`0` indicates EOF).
        pub inline fn len(self: *const ProvidedPacket) usize {
            self.handle.assertReadable();
            return self.data.len;
        }

        /// Returns true iff this packet represents EOF (0 bytes received).
        pub inline fn isEmpty(self: *const ProvidedPacket) bool {
            self.handle.assertReadable();
            return self.data.len == 0;
        }

        /// Returns true iff the underlying ring negotiated Linux 6.12+
        /// incremental buffer consumption (`{ .inc = true }`).
        pub inline fn isIncremental(self: *const ProvidedPacket) bool {
            return self.handle.mode == .incremental;
        }

        /// Returns true iff the kernel retained this buffer for additional
        /// incremental receives (`IORING_CQE_F_BUF_MORE`).
        pub inline fn hasMore(self: *const ProvidedPacket) bool {
            return self.handle.has_more;
        }

        /// Returns true iff `release()` / `deinit()` has already been called.
        pub inline fn isReleased(self: *const ProvidedPacket) bool {
            return self.handle.isReleased();
        }

        /// Releases the borrowed slice back to its owning worker's `PBUF_RING`
        /// (local fast path on the same worker, lock-free `u64` return bitmask
        /// across workers) or frees the fallback buffer.
        pub fn release(self: *ProvidedPacket) void {
            const action = self.handle.consumeRelease();
            self.data = &.{};
            switch (action) {
                .none => {},
                .return_ring_buf => self.kernel.releasePbufLease(self.handle.owner_worker, self.handle.bid),
                .free_fallback_buf => if (self.fallback_buf) |buf| {
                    self.kernel.allocator().free(buf);
                    self.fallback_buf = null;
                },
            }
        }

        /// Alias for `release()` matching Zest/Zig RAII `defer pkt.deinit();`.
        pub inline fn deinit(self: *ProvidedPacket) void {
            self.release();
        }
    };

    /// Typed zero-VTable future handle returned by `Uring.spawn`, `spawnSized`,
    /// and `spawnBudgeted`.
    ///
    /// Lifecycle: Mirrors `std.Io.Future(T)`: `await()` writes the task's output
    /// into `self.result` and clears `fiber_id`, while `cancel()` is idempotent
    /// after `await()` so structured `defer _ = fut.cancel(); ... return fut.await();`
    /// works cleanly in all build modes without panicking or double-freeing a slot.
    pub fn TaskHandle(comptime T: type) type {
        return struct {
            const Self = @This();
            pub const Result = T;

            uring: *Uring,
            fiber_id: FiberId,
            result: T = undefined,

            /// Suspends until the spawned task finishes and returns its result.
            pub fn await(self: *Self) T {
                assert(self.fiber_id.isValid());
                const id = self.fiber_id;
                self.fiber_id = .invalid;
                self.uring.kernel.awaitFuture(id, std.mem.asBytes(&self.result), .of(T));
                return self.result;
            }

            /// Requests cooperative cancellation on the spawned task, awaits its
            /// completion, and returns its final result. Safe to call in a `defer`
            /// after `await()` has already completed (returns the cached `result`).
            pub fn cancel(self: *Self) T {
                if (!self.fiber_id.isValid()) return self.result;
                const id = self.fiber_id;
                self.fiber_id = .invalid;
                self.uring.kernel.cancelFuture(id, std.mem.asBytes(&self.result), .of(T));
                return self.result;
            }
        };
    }

    initialized: bool = false,
    kernel: Kernel = Kernel.uninit,

    /// Fully defined, uninitialized placeholder for Core `.zest` callers:
    /// `var rt: std.zest.Uring = .uninit; try rt.init(alloc, .{}); defer rt.deinit();`
    pub const uninit: Uring = .{
        .initialized = false,
        .kernel = Kernel.uninit,
    };

    /// Initializes the M:N `io_uring` runtime on the calling OS thread (worker 0).
    pub fn init(self: *Uring, backing_allocator: Allocator, options: InitOptions) !void {
        if (comptime builtin.os.tag != .linux) return error.UnsupportedOs;
        try self.kernel.init(backing_allocator, options);
        self.initialized = true;
    }

    /// Shuts down all worker threads, unregisters `PBUF_RING`s, unmaps all fiber
    /// stack slabs, and frees all runtime metadata.
    pub fn deinit(self: *Uring) void {
        assert(self.initialized);
        self.initialized = false;
        self.kernel.deinit();
    }

    /// Returns a snapshot of runtime counters and negotiated `PBUF_RING` mode.
    pub fn stats(self: *const Uring) Stats {
        return self.kernel.stats();
    }

    /// Returns the `std.Io` capability backed by this `Uring` runtime.
    pub fn io(self: *Uring) Io {
        return .{
            .userdata = self,
            .vtable = &io_vtable,
        };
    }

    // =========================================================================
    // Direct Zero-VTable Typed Task Spawning & Scheduling APIs
    // =========================================================================

    /// Spawns `func(args...)` onto a fiber with `default_stack_class`.
    pub fn spawn(
        self: *Uring,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) error{OutOfMemory}!TaskHandle(@typeInfo(@TypeOf(func)).@"fn".return_type.?) {
        return self.spawnSized(self.kernel.default_stack_class, func, args);
    }

    /// Spawns `func(args...)` onto a fiber with an explicit `StackClass`.
    pub fn spawnSized(
        self: *Uring,
        stack_class: StackClass,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) error{OutOfMemory}!TaskHandle(@typeInfo(@TypeOf(func)).@"fn".return_type.?) {
        const Args = @TypeOf(args);
        const Result = @typeInfo(@TypeOf(func)).@"fn".return_type.?;
        const Wrapper = struct {
            fn start(ctx_ptr: *const anyopaque, res_ptr: *anyopaque) void {
                const typed_args: *const Args = @ptrCast(@alignCast(ctx_ptr));
                const typed_res: *Result = @ptrCast(@alignCast(res_ptr));
                typed_res.* = @call(.auto, func, typed_args.*);
            }
        };
        const id = try self.kernel.spawnFuture(
            stack_class,
            @sizeOf(Result),
            .of(Result),
            std.mem.asBytes(&args),
            .of(Args),
            Wrapper.start,
        );
        return .{ .uring = self, .fiber_id = id };
    }

    /// Spawns `func(args...)` using a compile-time `stack_budget.zig` transitive
    /// bound (`null` = unbounded -> `xl_64k`, bounded `b` -> tightest `StackClass`
    /// covering `b + 4 KiB` safety margin).
    pub fn spawnBudgeted(
        self: *Uring,
        comptime budget_bytes: ?u64,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) error{OutOfMemory}!TaskHandle(@typeInfo(@TypeOf(func)).@"fn".return_type.?) {
        const class = comptime StackClass.forStackBudgetResult(budget_bytes);
        return self.spawnSized(class, func, args);
    }

    /// Spawns a member task into `group` (`std.Io.Group`) with an explicit
    /// `StackClass` (zero result-buffer reservation, zero VTable overhead).
    pub fn spawnGroupSized(
        self: *Uring,
        group: *Io.Group,
        stack_class: StackClass,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) error{OutOfMemory}!void {
        const Args = @TypeOf(args);
        const Wrapper = struct {
            fn start(ctx_ptr: *const anyopaque) void {
                const typed_args: *const Args = @ptrCast(@alignCast(ctx_ptr));
                _ = @as(Io.Cancelable!void, @call(.auto, func, typed_args.*)) catch {};
            }
        };
        _ = try self.kernel.spawnVoidTask(
            stack_class,
            .group,
            group,
            std.mem.asBytes(&args),
            .of(Args),
            Wrapper.start,
        );
    }

    /// Spawns a detached fire-and-forget fiber with an explicit `StackClass`.
    pub fn spawnDetached(
        self: *Uring,
        stack_class: StackClass,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) error{OutOfMemory}!void {
        const Args = @TypeOf(args);
        const Wrapper = struct {
            fn start(ctx_ptr: *const anyopaque) void {
                const typed_args: *const Args = @ptrCast(@alignCast(ctx_ptr));
                @call(.auto, func, typed_args.*);
            }
        };
        _ = try self.kernel.spawnVoidTask(
            stack_class,
            .detached,
            null,
            std.mem.asBytes(&args),
            .of(Args),
            Wrapper.start,
        );
    }

    /// Cooperatively yields the current fiber back onto the scheduler run queue.
    pub fn yield(self: *Uring) void {
        self.kernel.yieldSwitch(null, .reschedule);
    }

    /// Suspends the current fiber for `timeout` via `IORING_OP_TIMEOUT`.
    pub fn sleep(self: *Uring, timeout: Io.Timeout) Io.Cancelable!void {
        return self.kernel.sleep(timeout);
    }

    /// Reads the current timestamp for `clock`.
    pub fn now(_: *const Uring, clock: Io.Clock) Io.Timestamp {
        return Kernel.nowClock(clock);
    }

    /// Checks and acknowledges a pending unblocked cancellation on the current fiber.
    pub fn checkCancel(self: *Uring) Io.Cancelable!void {
        return self.kernel.checkCancel();
    }

    /// Userspace 128-shard fiber futex wait (zero syscalls when `timeout == .none`).
    pub fn futexWait(self: *Uring, ptr: *const u32, expected: u32, timeout: Io.Timeout) Io.Cancelable!void {
        return self.kernel.futexWait(ptr, expected, timeout);
    }

    /// Uncancelable userspace fiber futex wait.
    pub fn futexWaitUncancelable(self: *Uring, ptr: *const u32, expected: u32) void {
        self.kernel.futexWaitUncancelable(ptr, expected);
    }

    /// Wakes up to `max_waiters` fibers (and any timed kernel waiters) parked on `ptr`.
    pub fn futexWake(self: *Uring, ptr: *const u32, max_waiters: u32) void {
        self.kernel.futexWake(ptr, max_waiters);
    }

    // =========================================================================
    // Direct Zero-VTable Networking APIs (including PBUF_RING `netRecvProvided`)
    // =========================================================================

    /// Persistent `IORING_RECV_MULTISHOT` receive stream backed by a worker's
    /// `IORING_REGISTER_PBUF_RING` (zero per-request SQE resubmission while armed).
    ///
    /// Pinning invariant: Keep `RecvStream` at a stable address (e.g. local `var`
    /// with `defer rx.deinit();`) from the first `next()` until `deinit()` returns.
    pub const RecvStream = struct {
        raw: Kernel.RecvStream,

        /// Receives the next zero-copy `ProvidedPacket`, or `null` on clean peer EOF.
        /// Always pair a returned packet with `defer pkt.release();`.
        pub inline fn next(self: *RecvStream) !?ProvidedPacket {
            const res = (try self.raw.nextRaw()) orelse return null;
            return .{
                .handle = res.handle,
                .data = res.data,
                .kernel = self.raw.kernel,
                .fallback_buf = res.fallback_buf,
            };
        }

        /// Cancels any still-armed multishot SQE, awaits the terminal CQE, and
        /// releases any unread `PBUF_RING` leases.
        pub inline fn deinit(self: *RecvStream) void {
            self.raw.deinit();
        }
    };

    /// Creates a persistent `IORING_RECV_MULTISHOT` receive stream for `fd`.
    /// Pair with `defer rx.deinit();` and call `rx.next()` in a loop.
    pub inline fn netRecvStream(self: *Uring, fd: net.Socket.Handle) RecvStream {
        return .{ .raw = Kernel.RecvStream.init(&self.kernel, fd) };
    }

    /// Receives bytes from `fd` into a kernel-selected per-worker `PBUF_RING`
    /// buffer (zero per-fiber idle read buffer on stack!). Always pair with
    /// `defer pkt.release();`.
    pub fn netRecvProvided(self: *Uring, fd: net.Socket.Handle) !ProvidedPacket {
        const res = try self.kernel.recvProvidedRaw(fd);
        return .{
            .handle = res.handle,
            .data = res.data,
            .kernel = &self.kernel,
            .fallback_buf = res.fallback_buf,
        };
    }

    /// Sends `bytes` over `fd` via a single `IORING_OP_SEND` (`MSG_NOSIGNAL`).
    pub fn netSend(self: *Uring, fd: net.Socket.Handle, bytes: []const u8) !usize {
        return self.kernel.sendSingle(fd, bytes);
    }

    /// Sends all of `bytes` over `fd`, looping across short writes until done.
    pub fn netSendAll(self: *Uring, fd: net.Socket.Handle, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            const n = try self.kernel.sendSingle(fd, bytes[off..]);
            if (n == 0) return error.SocketUnconnected;
            off += n;
        }
    }

    /// Reads bytes from `fd` into caller-provided `buf` via `IORING_OP_RECV`.
    pub fn netRead(self: *Uring, fd: net.Socket.Handle, buf: []u8) !usize {
        return self.kernel.recvSingle(fd, buf);
    }

    /// Writes `bytes` to `fd` via `IORING_OP_SEND` (`MSG_NOSIGNAL`).
    pub fn netWrite(self: *Uring, fd: net.Socket.Handle, bytes: []const u8) !usize {
        return self.kernel.sendSingle(fd, bytes);
    }

    /// Creates, binds, and listens on an IP socket asynchronously via `io_uring`.
    pub fn netListenIp(
        self: *Uring,
        address: *const net.IpAddress,
        options: net.IpAddress.ListenOptions,
    ) net.IpAddress.ListenError!net.Socket {
        const family = posixAddressFamily(address);
        var cr = CancelRegion.init(&self.kernel);
        defer cr.deinit();

        const fd = try self.openSocket(&cr, family, options.mode, options.protocol);
        errdefer self.kernel.closeAsync(fd);

        if (options.reuse_address) {
            try self.setSockOptInt(fd, linux.SOL.SOCKET, linux.SO.REUSEADDR, 1);
            try self.setSockOptInt(fd, linux.SOL.SOCKET, linux.SO.REUSEPORT, 1);
        }

        var storage: PosixAddress = undefined;
        var addr_len = addressToPosix(address, &storage);
        try self.bindSocket(&cr, fd, &storage.any, addr_len);
        try self.listenSocket(&cr, fd, options.kernel_backlog);
        try getsocknameSync(fd, &storage.any, &addr_len);
        return .{ .handle = fd, .address = addressFromPosix(&storage) };
    }

    /// Accepts a new connection on `listen_handle` via `IORING_OP_ACCEPT`.
    pub fn netAccept(self: *Uring, listen_handle: net.Socket.Handle) net.Server.AcceptError!net.Socket {
        var cr = CancelRegion.init(&self.kernel);
        defer cr.deinit();

        var storage: PosixAddress = undefined;
        var addr_len: linux.socklen_t = @sizeOf(PosixAddress);
        while (true) {
            const worker = try cr.awaitIoUring();
            worker.enqueue().* = .{
                .opcode = .ACCEPT,
                .flags = 0,
                .ioprio = 0,
                .fd = listen_handle,
                .off = @intFromPtr(&addr_len),
                .addr = @intFromPtr(&storage.any),
                .len = 0,
                .rw_flags = linux.SOCK.CLOEXEC,
                .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            self.kernel.yieldSwitch(null, .none);
            switch (cr.errno()) {
                .SUCCESS => return .{
                    .handle = cr.slot.meta.io_result,
                    .address = addressFromPosix(&storage),
                },
                .INTR, .CANCELED => {},
                .AGAIN => return error.WouldBlock,
                .BADF, .FAULT, .NOTSOCK, .OPNOTSUPP => |err| return errnoBug(err),
                .CONNABORTED => return error.ConnectionAborted,
                .INVAL => return error.SocketNotListening,
                .MFILE => return error.ProcessFdQuotaExceeded,
                .NFILE => return error.SystemFdQuotaExceeded,
                .NOBUFS, .NOMEM => return error.SystemResources,
                .PROTO => return error.ProtocolFailure,
                .PERM => return error.BlockedByFirewall,
                else => |err| return posix.unexpectedErrno(err),
            }
        }
    }

    /// Connects asynchronously to `address` via `IORING_OP_CONNECT` (with
    /// optional `LINK_TIMEOUT`).
    pub fn netConnectIp(
        self: *Uring,
        address: *const net.IpAddress,
        options: net.IpAddress.ConnectOptions,
    ) net.IpAddress.ConnectError!net.Socket {
        const family = posixAddressFamily(address);
        var cr = CancelRegion.init(&self.kernel);
        defer cr.deinit();

        const fd = try self.openSocket(&cr, family, options.mode, options.protocol);
        errdefer self.kernel.closeAsync(fd);

        var storage: PosixAddress = undefined;
        var addr_len = addressToPosix(address, &storage);
        try self.connectSocket(&cr, fd, &storage.any, addr_len, options.timeout);
        try getsocknameSync(fd, &storage.any, &addr_len);
        return .{ .handle = fd, .address = addressFromPosix(&storage) };
    }

    /// Shuts down read/write halves of `fd` via `IORING_OP_SHUTDOWN`.
    pub fn netShutdown(self: *Uring, fd: net.Socket.Handle, how: net.ShutdownHow) net.ShutdownError!void {
        var cr = CancelRegion.init(&self.kernel);
        defer cr.deinit();
        while (true) {
            const worker = try cr.awaitIoUring();
            worker.enqueue().* = .{
                .opcode = .SHUTDOWN,
                .flags = 0,
                .ioprio = 0,
                .fd = fd,
                .off = 0,
                .addr = 0,
                .len = switch (how) {
                    .recv => linux.SHUT.RD,
                    .send => linux.SHUT.WR,
                    .both => linux.SHUT.RDWR,
                },
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            self.kernel.yieldSwitch(null, .none);
            switch (cr.errno()) {
                .SUCCESS => return,
                .INTR, .CANCELED => {},
                .BADF, .NOTSOCK, .INVAL => |err| return errnoBug(err),
                .NOTCONN => return error.SocketUnconnected,
                .NOBUFS => return error.SystemResources,
                else => |err| return posix.unexpectedErrno(err),
            }
        }
    }

    /// Closes a socket handle via `IORING_OP_CLOSE`.
    pub fn netClose(self: *Uring, fd: net.Socket.Handle) void {
        self.kernel.closeSync(fd);
    }

    // -------------------------------------------------------------------------
    // Socket Helpers
    // -------------------------------------------------------------------------

    fn openSocket(
        self: *Uring,
        cr: *CancelRegion,
        family: linux.sa_family_t,
        mode: net.Socket.Mode,
        protocol: ?net.Protocol,
    ) !linux.fd_t {
        const sock_type, const proto = try posixSocketModeProtocol(family, mode, protocol);
        while (true) {
            const worker = try cr.awaitIoUring();
            worker.enqueue().* = .{
                .opcode = .SOCKET,
                .flags = 0,
                .ioprio = 0,
                .fd = family,
                .off = sock_type | linux.SOCK.CLOEXEC,
                .addr = 0,
                .len = proto,
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            self.kernel.yieldSwitch(null, .none);
            switch (cr.errno()) {
                .SUCCESS => return cr.slot.meta.io_result,
                .INTR, .CANCELED => {},
                .OPNOTSUPP, .INVAL => {
                    // Older kernels without IORING_OP_SOCKET: fall back to socket syscall.
                    const rc = linux.socket(family, sock_type | linux.SOCK.CLOEXEC, proto);
                    switch (linux.errno(rc)) {
                        .SUCCESS => return @intCast(rc),
                        .AFNOSUPPORT => return error.AddressFamilyUnsupported,
                        .MFILE => return error.ProcessFdQuotaExceeded,
                        .NFILE => return error.SystemFdQuotaExceeded,
                        .NOBUFS, .NOMEM => return error.SystemResources,
                        .PROTONOSUPPORT => return error.ProtocolUnsupportedBySystem,
                        .PROTOTYPE => return error.ProtocolUnsupportedByAddressFamily,
                        .INVAL => return error.SocketModeUnsupported,
                        .ACCES => return error.AccessDenied,
                        else => |e2| return posix.unexpectedErrno(e2),
                    }
                },
                .AFNOSUPPORT => return error.AddressFamilyUnsupported,
                .MFILE => return error.ProcessFdQuotaExceeded,
                .NFILE => return error.SystemFdQuotaExceeded,
                .NOBUFS, .NOMEM => return error.SystemResources,
                .PROTONOSUPPORT => return error.ProtocolUnsupportedBySystem,
                .PROTOTYPE => return error.ProtocolUnsupportedByAddressFamily,
                .ACCES => return error.AccessDenied,
                else => |err| return posix.unexpectedErrno(err),
            }
        }
    }

    fn setSockOptInt(_: *Uring, fd: linux.fd_t, level: i32, optname: u32, value: i32) !void {
        const rc = linux.setsockopt(fd, level, optname, std.mem.asBytes(&value), @sizeOf(i32));
        switch (linux.errno(rc)) {
            .SUCCESS => return,
            .NOMEM, .NOBUFS => return error.SystemResources,
            else => |err| return posix.unexpectedErrno(err),
        }
    }

    fn bindSocket(self: *Uring, cr: *CancelRegion, fd: linux.fd_t, addr: *const linux.sockaddr, addr_len: linux.socklen_t) !void {
        while (true) {
            const worker = try cr.awaitIoUring();
            worker.enqueue().* = .{
                .opcode = .BIND,
                .flags = 0,
                .ioprio = 0,
                .fd = fd,
                .off = addr_len,
                .addr = @intFromPtr(addr),
                .len = 0,
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            self.kernel.yieldSwitch(null, .none);
            switch (cr.errno()) {
                .SUCCESS => return,
                .INTR, .CANCELED => {},
                .OPNOTSUPP, .INVAL => {
                    // Older kernels without IORING_OP_BIND: fall back to bind syscall.
                    const rc = linux.bind(fd, addr, addr_len);
                    switch (linux.errno(rc)) {
                        .SUCCESS => return,
                        .ADDRINUSE => return error.AddressInUse,
                        .ADDRNOTAVAIL => return error.AddressUnavailable,
                        .ACCES => return error.AccessDenied,
                        else => |e2| return posix.unexpectedErrno(e2),
                    }
                },
                .ADDRINUSE => return error.AddressInUse,
                .ADDRNOTAVAIL => return error.AddressUnavailable,
                .ACCES => return error.AccessDenied,
                .NOMEM => return error.SystemResources,
                else => |err| return posix.unexpectedErrno(err),
            }
        }
    }

    fn listenSocket(self: *Uring, cr: *CancelRegion, fd: linux.fd_t, backlog: u31) !void {
        while (true) {
            const worker = try cr.awaitIoUring();
            worker.enqueue().* = .{
                .opcode = .LISTEN,
                .flags = 0,
                .ioprio = 0,
                .fd = fd,
                .off = 0,
                .addr = 0,
                .len = backlog,
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            self.kernel.yieldSwitch(null, .none);
            switch (cr.errno()) {
                .SUCCESS => return,
                .INTR, .CANCELED => {},
                .OPNOTSUPP, .INVAL => {
                    const rc = linux.listen(fd, backlog);
                    switch (linux.errno(rc)) {
                        .SUCCESS => return,
                        .ADDRINUSE => return error.AddressInUse,
                        else => |e2| return posix.unexpectedErrno(e2),
                    }
                },
                .ADDRINUSE => return error.AddressInUse,
                else => |err| return posix.unexpectedErrno(err),
            }
        }
    }

    fn connectSocket(
        self: *Uring,
        cr: *CancelRegion,
        fd: linux.fd_t,
        addr: *const linux.sockaddr,
        addr_len: linux.socklen_t,
        timeout: Io.Timeout,
    ) !void {
        const timespec: ?linux.kernel_timespec, const clock: Io.Clock, const timeout_flags: u32 = switch (timeout) {
            .none => .{ null, .awake, 0 },
            .duration => |d| blk: {
                const ns = @max(d.raw.toNanoseconds(), 0);
                break :blk .{
                    .{ .sec = @intCast(@divFloor(ns, std.time.ns_per_s)), .nsec = @intCast(@mod(ns, std.time.ns_per_s)) },
                    d.clock,
                    0,
                };
            },
            .deadline => |d| blk: {
                const ns = d.raw.toNanoseconds();
                break :blk .{
                    .{ .sec = @intCast(@divFloor(ns, std.time.ns_per_s)), .nsec = @intCast(@mod(ns, std.time.ns_per_s)) },
                    d.clock,
                    linux.IORING_TIMEOUT_ABS,
                };
            },
        };
        while (true) {
            const worker = try cr.awaitIoUring();
            if (timespec) |*ts| {
                const c_sqe, const t_sqe = worker.enqueuePair();
                c_sqe.* = .{
                    .opcode = .CONNECT,
                    .flags = linux.IOSQE_IO_LINK,
                    .ioprio = 0,
                    .fd = fd,
                    .off = addr_len,
                    .addr = @intFromPtr(addr),
                    .len = 0,
                    .rw_flags = 0,
                    .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                    .buf_index = 0,
                    .personality = 0,
                    .splice_fd_in = 0,
                    .addr3 = 0,
                    .resv = 0,
                };
                t_sqe.* = .{
                    .opcode = .LINK_TIMEOUT,
                    .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                    .ioprio = 0,
                    .fd = 0,
                    .off = 0,
                    .addr = @intFromPtr(ts),
                    .len = 1,
                    .rw_flags = timeout_flags | @as(u32, switch (clock) {
                        .real => linux.IORING_TIMEOUT_REALTIME,
                        .boot => linux.IORING_TIMEOUT_BOOTTIME,
                        else => 0,
                    }),
                    .user_data = sched.CqeUserdata.wakeup,
                    .buf_index = 0,
                    .personality = 0,
                    .splice_fd_in = 0,
                    .addr3 = 0,
                    .resv = 0,
                };
            } else {
                worker.enqueue().* = .{
                    .opcode = .CONNECT,
                    .flags = 0,
                    .ioprio = 0,
                    .fd = fd,
                    .off = addr_len,
                    .addr = @intFromPtr(addr),
                    .len = 0,
                    .rw_flags = 0,
                    .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                    .buf_index = 0,
                    .personality = 0,
                    .splice_fd_in = 0,
                    .addr3 = 0,
                    .resv = 0,
                };
            }
            self.kernel.yieldSwitch(null, .none);
            switch (cr.errno()) {
                .SUCCESS => return,
                .INTR => {},
                .CANCELED => {
                    try cr.awaitTarget(sched.CancelAwaiting.nothing);
                    if (timespec != null) return error.Timeout;
                },
                .ADDRNOTAVAIL => return error.AddressUnavailable,
                .AFNOSUPPORT => return error.AddressFamilyUnsupported,
                .AGAIN, .INPROGRESS => return error.WouldBlock,
                .ALREADY => return error.ConnectionPending,
                .CONNREFUSED => return error.ConnectionRefused,
                .CONNRESET => return error.ConnectionResetByPeer,
                .HOSTUNREACH => return error.HostUnreachable,
                .NETUNREACH => return error.NetworkUnreachable,
                .TIMEDOUT => return error.Timeout,
                .ACCES => return error.AccessDenied,
                .NETDOWN => return error.NetworkDown,
                else => |err| return posix.unexpectedErrno(err),
            }
        }
    }

    fn getsocknameSync(fd: linux.fd_t, addr: *linux.sockaddr, addr_len: *linux.socklen_t) !void {
        const rc = linux.getsockname(fd, addr, addr_len);
        switch (linux.errno(rc)) {
            .SUCCESS => return,
            .NOBUFS => return error.SystemResources,
            else => |err| return posix.unexpectedErrno(err),
        }
    }

    // =========================================================================
    // Thin `std.Io` VTable Adapter
    // =========================================================================

    inline fn fromUserdata(userdata: ?*anyopaque) *Uring {
        return @ptrCast(@alignCast(userdata.?));
    }

    fn crashHandler(_: ?*anyopaque) void {
        const worker = Worker.tls_self orelse std.process.abort();
        if (!worker.current_fiber.isValid()) std.process.abort();
        std.process.abort();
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
        const id = self.kernel.spawnFuture(
            self.kernel.default_stack_class,
            result.len,
            result_alignment,
            context,
            context_alignment,
            start,
        ) catch {
            start(context.ptr, result.ptr);
            return null;
        };
        return @ptrFromInt(@as(usize, id.toU32()));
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
        const id = self.kernel.spawnFuture(
            self.kernel.default_stack_class,
            result_len,
            result_alignment,
            context,
            context_alignment,
            start,
        ) catch return error.ConcurrencyUnavailable;
        return @ptrFromInt(@as(usize, id.toU32()));
    }

    fn awaitOp(userdata: ?*anyopaque, future: *Io.AnyFuture, result: []u8, result_alignment: Alignment) void {
        const self = fromUserdata(userdata);
        const id = FiberId.fromU32(@intCast(@intFromPtr(future)));
        self.kernel.awaitFuture(id, result, result_alignment);
    }

    fn cancelOp(userdata: ?*anyopaque, future: *Io.AnyFuture, result: []u8, result_alignment: Alignment) void {
        const self = fromUserdata(userdata);
        const id = FiberId.fromU32(@intCast(@intFromPtr(future)));
        self.kernel.cancelFuture(id, result, result_alignment);
    }

    fn groupAsyncOp(
        userdata: ?*anyopaque,
        group: *Io.Group,
        context: []const u8,
        context_alignment: Alignment,
        start: *const fn (context: *const anyopaque) void,
    ) void {
        const self = fromUserdata(userdata);
        _ = self.kernel.spawnVoidTask(
            self.kernel.default_stack_class,
            .group,
            group,
            context,
            context_alignment,
            start,
        ) catch {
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
        _ = self.kernel.spawnVoidTask(
            self.kernel.default_stack_class,
            .group,
            group,
            context,
            context_alignment,
            start,
        ) catch return error.ConcurrencyUnavailable;
    }

    fn groupAwaitOp(userdata: ?*anyopaque, group: *Io.Group, _: *anyopaque) Io.Cancelable!void {
        const self = fromUserdata(userdata);
        self.kernel.yieldSwitch(null, .{ .group_await = @intFromPtr(group) });
        return self.kernel.checkCancel();
    }

    fn groupCancelOp(userdata: ?*anyopaque, group: *Io.Group, _: *anyopaque) void {
        const self = fromUserdata(userdata);
        self.kernel.yieldSwitch(null, .{ .group_cancel = @intFromPtr(group) });
    }

    fn recancelOp(userdata: ?*anyopaque) void {
        fromUserdata(userdata).kernel.recancel();
    }

    fn swapCancelProtectionOp(userdata: ?*anyopaque, new: Io.CancelProtection) Io.CancelProtection {
        return fromUserdata(userdata).kernel.swapCancelProtection(new);
    }

    fn checkCancelOp(userdata: ?*anyopaque) Io.Cancelable!void {
        return fromUserdata(userdata).kernel.checkCancel();
    }

    fn futexWaitOp(userdata: ?*anyopaque, ptr: *const u32, expected: u32, timeout: Io.Timeout) Io.Cancelable!void {
        return fromUserdata(userdata).kernel.futexWait(ptr, expected, timeout);
    }

    fn futexWaitUncancelableOp(userdata: ?*anyopaque, ptr: *const u32, expected: u32) void {
        fromUserdata(userdata).kernel.futexWaitUncancelable(ptr, expected);
    }

    fn futexWakeOp(userdata: ?*anyopaque, ptr: *const u32, max_waiters: u32) void {
        fromUserdata(userdata).kernel.futexWake(ptr, max_waiters);
    }

    fn nowOp(_: ?*anyopaque, clock: Io.Clock) Io.Timestamp {
        return Kernel.nowClock(clock);
    }

    fn clockResolutionOp(_: ?*anyopaque, clock: Io.Clock) Io.Clock.ResolutionError!Io.Duration {
        var ts: linux.timespec = undefined;
        const clock_id: linux.clockid_t = switch (clock) {
            .real => .REALTIME,
            .awake => .MONOTONIC,
            .boot => .BOOTTIME,
            .cpu_process => .PROCESS_CPUTIME_ID,
            .cpu_thread => .THREAD_CPUTIME_ID,
        };
        const rc = linux.clock_getres(clock_id, &ts);
        if (linux.errno(rc) != .SUCCESS) return error.ClockUnavailable;
        return .{ .nanoseconds = @as(i96, ts.sec) * std.time.ns_per_s + ts.nsec };
    }

    fn sleepOp(userdata: ?*anyopaque, timeout: Io.Timeout) Io.Cancelable!void {
        return fromUserdata(userdata).kernel.sleep(timeout);
    }

    fn randomOp(_: ?*anyopaque, buffer: []u8) void {
        var filled: usize = 0;
        while (filled < buffer.len) {
            const rc = linux.getrandom(buffer.ptr + filled, buffer.len - filled, 0);
            if (linux.errno(rc) == .SUCCESS) {
                filled += rc;
            } else if (linux.errno(rc) != .INTR) {
                @memset(buffer[filled..], 0xA5);
                return;
            }
        }
    }

    fn randomSecureOp(userdata: ?*anyopaque, buffer: []u8) Io.RandomSecureError!void {
        try fromUserdata(userdata).kernel.checkCancel();
        var filled: usize = 0;
        while (filled < buffer.len) {
            const rc = linux.getrandom(buffer.ptr + filled, buffer.len - filled, 0);
            switch (linux.errno(rc)) {
                .SUCCESS => filled += rc,
                .INTR => {},
                else => return error.EntropyUnavailable,
            }
        }
    }

    fn operateOp(userdata: ?*anyopaque, operation: Io.Operation) Io.Cancelable!Io.Operation.Result {
        const self = fromUserdata(userdata);
        return switch (operation) {
            .net_read => |o| blk: {
                if (o.control.len == 0) {
                    for (o.data) |slice| {
                        if (slice.len == 0) continue;
                        const n = self.netRead(o.socket_handle, slice) catch |err| switch (err) {
                            error.Canceled => return error.Canceled,
                            else => break :blk .{ .net_read = mapNetReadError(err) },
                        };
                        break :blk .{ .net_read = .{ .data_len = n, .control_len = 0, .control_truncated = false } };
                    }
                    break :blk .{ .net_read = .{ .data_len = 0, .control_len = 0, .control_truncated = false } };
                }
                break :blk .{ .net_read = error.Unexpected };
            },
            .net_write => |o| blk: {
                if (o.header.len > 0) {
                    const n = self.netWrite(o.socket_handle, o.header) catch |err| switch (err) {
                        error.Canceled => return error.Canceled,
                        else => break :blk .{ .net_write = mapNetWriteError(err) },
                    };
                    break :blk .{ .net_write = n };
                }
                const prefix = if (o.data.len > 0) o.data[0 .. o.data.len - 1] else &.{};
                for (prefix) |slice| {
                    if (slice.len == 0) continue;
                    const n = self.netWrite(o.socket_handle, slice) catch |err| switch (err) {
                        error.Canceled => return error.Canceled,
                        else => break :blk .{ .net_write = mapNetWriteError(err) },
                    };
                    break :blk .{ .net_write = n };
                }
                if (o.data.len > 0 and o.splat > 0) {
                    const pattern = o.data[o.data.len - 1];
                    if (pattern.len > 0) {
                        if (o.splat == 1) {
                            const n = self.netWrite(o.socket_handle, pattern) catch |err| switch (err) {
                                error.Canceled => return error.Canceled,
                                else => break :blk .{ .net_write = mapNetWriteError(err) },
                            };
                            break :blk .{ .net_write = n };
                        }
                        var splat_buf: [512]u8 = undefined;
                        const max_reps = splat_buf.len / pattern.len;
                        if (max_reps >= 2) {
                            const reps = @min(o.splat, max_reps);
                            var off: usize = 0;
                            for (0..reps) |_| {
                                @memcpy(splat_buf[off .. off + pattern.len], pattern);
                                off += pattern.len;
                            }
                            const n = self.netWrite(o.socket_handle, splat_buf[0..off]) catch |err| switch (err) {
                                error.Canceled => return error.Canceled,
                                else => break :blk .{ .net_write = mapNetWriteError(err) },
                            };
                            break :blk .{ .net_write = n };
                        }
                        const n = self.netWrite(o.socket_handle, pattern) catch |err| switch (err) {
                            error.Canceled => return error.Canceled,
                            else => break :blk .{ .net_write = mapNetWriteError(err) },
                        };
                        break :blk .{ .net_write = n };
                    }
                }
                break :blk .{ .net_write = 0 };
            },
            .file_write_streaming => |o| blk: {
                if (o.header.len > 0) {
                    const rc = linux.write(o.file.handle, o.header.ptr, o.header.len);
                    break :blk .{ .file_write_streaming = switch (linux.errno(rc)) {
                        .SUCCESS => rc,
                        else => error.InputOutput,
                    } };
                }
                const prefix = if (o.data.len > 0) o.data[0 .. o.data.len - 1] else &.{};
                for (prefix) |slice| {
                    if (slice.len == 0) continue;
                    const rc = linux.write(o.file.handle, slice.ptr, slice.len);
                    break :blk .{ .file_write_streaming = switch (linux.errno(rc)) {
                        .SUCCESS => rc,
                        else => error.InputOutput,
                    } };
                }
                if (o.data.len > 0 and o.splat > 0) {
                    const pattern = o.data[o.data.len - 1];
                    if (pattern.len > 0) {
                        if (o.splat == 1) {
                            const rc = linux.write(o.file.handle, pattern.ptr, pattern.len);
                            break :blk .{ .file_write_streaming = switch (linux.errno(rc)) {
                                .SUCCESS => rc,
                                else => error.InputOutput,
                            } };
                        }
                        var splat_buf: [512]u8 = undefined;
                        const max_reps = splat_buf.len / pattern.len;
                        if (max_reps >= 2) {
                            const reps = @min(o.splat, max_reps);
                            var off: usize = 0;
                            for (0..reps) |_| {
                                @memcpy(splat_buf[off .. off + pattern.len], pattern);
                                off += pattern.len;
                            }
                            const rc = linux.write(o.file.handle, &splat_buf, off);
                            break :blk .{ .file_write_streaming = switch (linux.errno(rc)) {
                                .SUCCESS => rc,
                                else => error.InputOutput,
                            } };
                        }
                        const rc = linux.write(o.file.handle, pattern.ptr, pattern.len);
                        break :blk .{ .file_write_streaming = switch (linux.errno(rc)) {
                            .SUCCESS => rc,
                            else => error.InputOutput,
                        } };
                    }
                }
                break :blk .{ .file_write_streaming = 0 };
            },
            .file_read_streaming => |o| blk: {
                for (o.data) |slice| {
                    if (slice.len == 0) continue;
                    const rc = linux.read(o.file.handle, slice.ptr, slice.len);
                    break :blk .{ .file_read_streaming = switch (linux.errno(rc)) {
                        .SUCCESS => if (rc == 0) error.EndOfStream else rc,
                        else => error.InputOutput,
                    } };
                }
                break :blk .{ .file_read_streaming = 0 };
            },
            else => @panic("std.zest.Uring: unsupported Io.Operation variant"),
        };
    }

    fn mapNetReadError(err: anyerror) Io.Operation.NetRead.Error {
        return switch (err) {
            error.ConnectionResetByPeer => error.ConnectionResetByPeer,
            error.SocketUnconnected => error.SocketUnconnected,
            error.ConnectionTimedOut => error.ConnectionTimedOut,
            error.NetworkDown => error.NetworkDown,
            error.SystemResources => error.SystemResources,
            error.AccessDenied => error.AccessDenied,
            else => error.Unexpected,
        };
    }

    fn mapNetWriteError(err: anyerror) Io.Operation.NetWrite.Error {
        return switch (err) {
            error.ConnectionResetByPeer => error.ConnectionResetByPeer,
            error.SocketUnconnected => error.SocketUnconnected,
            error.ConnectionTimedOut => error.ConnectionTimedOut,
            error.NetworkDown => error.NetworkDown,
            error.SystemResources => error.SystemResources,
            error.AddressFamilyUnsupported => error.AddressFamilyUnsupported,
            error.HostUnreachable => error.HostUnreachable,
            error.NetworkUnreachable => error.NetworkUnreachable,
            else => error.Unexpected,
        };
    }

    fn netListenIpOp(userdata: ?*anyopaque, address: *const net.IpAddress, options: net.IpAddress.ListenOptions) net.IpAddress.ListenError!net.Socket {
        return fromUserdata(userdata).netListenIp(address, options);
    }

    fn netAcceptOp(userdata: ?*anyopaque, listen_handle: net.Socket.Handle, _: net.Server.AcceptOptions) net.Server.AcceptError!net.Socket {
        return fromUserdata(userdata).netAccept(listen_handle);
    }

    fn netBindIpOp(userdata: ?*anyopaque, address: *const net.IpAddress, options: net.IpAddress.BindOptions) net.IpAddress.BindError!net.Socket {
        const self = fromUserdata(userdata);
        const family = posixAddressFamily(address);
        var cr = CancelRegion.init(&self.kernel);
        defer cr.deinit();
        const fd = try self.openSocket(&cr, family, options.mode, options.protocol);
        errdefer self.kernel.closeAsync(fd);
        var storage: PosixAddress = undefined;
        var addr_len = addressToPosix(address, &storage);
        try self.bindSocket(&cr, fd, &storage.any, addr_len);
        if (options.allow_broadcast) try self.setSockOptInt(fd, linux.SOL.SOCKET, linux.SO.BROADCAST, 1);
        try getsocknameSync(fd, &storage.any, &addr_len);
        return .{ .handle = fd, .address = addressFromPosix(&storage) };
    }

    fn netConnectIpOp(userdata: ?*anyopaque, address: *const net.IpAddress, options: net.IpAddress.ConnectOptions) net.IpAddress.ConnectError!net.Socket {
        return fromUserdata(userdata).netConnectIp(address, options);
    }

    fn netCloseOp(userdata: ?*anyopaque, sockets: []const net.Socket) void {
        const self = fromUserdata(userdata);
        for (sockets) |sock| self.netClose(sock.handle);
    }

    fn netShutdownOp(userdata: ?*anyopaque, handle: net.Socket.Handle, how: net.ShutdownHow) net.ShutdownError!void {
        return fromUserdata(userdata).netShutdown(handle, how);
    }

    fn fileCloseOp(userdata: ?*anyopaque, files: []const File) void {
        const self = fromUserdata(userdata);
        for (files) |f| self.kernel.closeSync(f.handle);
    }

    const Unsupported = struct {
        fn batchAwaitAsync(_: ?*anyopaque, _: *Io.Batch) Io.Cancelable!void {
            @panic("std.zest.Uring: unsupported vtable op batchAwaitAsync");
        }
        fn batchAwaitConcurrent(_: ?*anyopaque, _: *Io.Batch, _: Io.Timeout) Io.Batch.AwaitConcurrentError!void {
            @panic("std.zest.Uring: unsupported vtable op batchAwaitConcurrent");
        }
        fn batchCancel(_: ?*anyopaque, _: *Io.Batch) void {
            @panic("std.zest.Uring: unsupported vtable op batchCancel");
        }
        fn dirCreateDir(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions) Dir.CreateDirError!void {
            @panic("std.zest.Uring: unsupported vtable op dirCreateDir");
        }
        fn dirCreateDirPath(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions) Dir.CreateDirPathError!Dir.CreatePathStatus {
            @panic("std.zest.Uring: unsupported vtable op dirCreateDirPath");
        }
        fn dirCreateDirPathOpen(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions, _: Dir.OpenOptions) Dir.CreateDirPathOpenError!Dir {
            @panic("std.zest.Uring: unsupported vtable op dirCreateDirPathOpen");
        }
        fn dirOpenDir(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.OpenOptions) Dir.OpenError!Dir {
            @panic("std.zest.Uring: unsupported vtable op dirOpenDir");
        }
        fn dirStat(_: ?*anyopaque, _: Dir) Dir.StatError!Dir.Stat {
            @panic("std.zest.Uring: unsupported vtable op dirStat");
        }
        fn dirStatFile(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.StatFileOptions) Dir.StatFileError!File.Stat {
            @panic("std.zest.Uring: unsupported vtable op dirStatFile");
        }
        fn dirAccess(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.AccessOptions) Dir.AccessError!void {
            @panic("std.zest.Uring: unsupported vtable op dirAccess");
        }
        fn dirCreateFile(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.CreateFileOptions) File.OpenError!File {
            @panic("std.zest.Uring: unsupported vtable op dirCreateFile");
        }
        fn dirCreateFileAtomic(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.CreateFileAtomicOptions) Dir.CreateFileAtomicError!File.Atomic {
            @panic("std.zest.Uring: unsupported vtable op dirCreateFileAtomic");
        }
        fn dirOpenFile(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.OpenFileOptions) File.OpenError!File {
            @panic("std.zest.Uring: unsupported vtable op dirOpenFile");
        }
        fn dirClose(_: ?*anyopaque, _: []const Dir) void {
            @panic("std.zest.Uring: unsupported vtable op dirClose");
        }
        fn dirRead(_: ?*anyopaque, _: *Dir.Reader, _: []Dir.Entry) Dir.Reader.Error!usize {
            @panic("std.zest.Uring: unsupported vtable op dirRead");
        }
        fn dirRealPath(_: ?*anyopaque, _: Dir, _: []u8) Dir.RealPathError!usize {
            @panic("std.zest.Uring: unsupported vtable op dirRealPath");
        }
        fn dirRealPathFile(_: ?*anyopaque, _: Dir, _: []const u8, _: []u8) Dir.RealPathFileError!usize {
            @panic("std.zest.Uring: unsupported vtable op dirRealPathFile");
        }
        fn dirDeleteFile(_: ?*anyopaque, _: Dir, _: []const u8) Dir.DeleteFileError!void {
            @panic("std.zest.Uring: unsupported vtable op dirDeleteFile");
        }
        fn dirDeleteDir(_: ?*anyopaque, _: Dir, _: []const u8) Dir.DeleteDirError!void {
            @panic("std.zest.Uring: unsupported vtable op dirDeleteDir");
        }
        fn dirRename(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8) Dir.RenameError!void {
            @panic("std.zest.Uring: unsupported vtable op dirRename");
        }
        fn dirRenamePreserve(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8) Dir.RenamePreserveError!void {
            @panic("std.zest.Uring: unsupported vtable op dirRenamePreserve");
        }
        fn dirSymLink(_: ?*anyopaque, _: Dir, _: []const u8, _: []const u8, _: Dir.SymLinkFlags) Dir.SymLinkError!void {
            @panic("std.zest.Uring: unsupported vtable op dirSymLink");
        }
        fn dirReadLink(_: ?*anyopaque, _: Dir, _: []const u8, _: []u8) Dir.ReadLinkError!usize {
            @panic("std.zest.Uring: unsupported vtable op dirReadLink");
        }
        fn dirSetOwner(_: ?*anyopaque, _: Dir, _: ?File.Uid, _: ?File.Gid) Dir.SetOwnerError!void {
            @panic("std.zest.Uring: unsupported vtable op dirSetOwner");
        }
        fn dirSetFileOwner(_: ?*anyopaque, _: Dir, _: []const u8, _: ?File.Uid, _: ?File.Gid, _: Dir.SetFileOwnerOptions) Dir.SetFileOwnerError!void {
            @panic("std.zest.Uring: unsupported vtable op dirSetFileOwner");
        }
        fn dirSetPermissions(_: ?*anyopaque, _: Dir, _: Dir.Permissions) Dir.SetPermissionsError!void {
            @panic("std.zest.Uring: unsupported vtable op dirSetPermissions");
        }
        fn dirSetFilePermissions(_: ?*anyopaque, _: Dir, _: []const u8, _: File.Permissions, _: Dir.SetFilePermissionsOptions) Dir.SetFilePermissionsError!void {
            @panic("std.zest.Uring: unsupported vtable op dirSetFilePermissions");
        }
        fn dirSetTimestamps(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.SetTimestampsOptions) Dir.SetTimestampsError!void {
            @panic("std.zest.Uring: unsupported vtable op dirSetTimestamps");
        }
        fn dirHardLink(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8, _: Dir.HardLinkOptions) Dir.HardLinkError!void {
            @panic("std.zest.Uring: unsupported vtable op dirHardLink");
        }
        fn fileStat(_: ?*anyopaque, _: File) File.StatError!File.Stat {
            @panic("std.zest.Uring: unsupported vtable op fileStat");
        }
        fn fileLength(_: ?*anyopaque, _: File) File.LengthError!u64 {
            @panic("std.zest.Uring: unsupported vtable op fileLength");
        }
        fn fileWritePositional(_: ?*anyopaque, _: File, _: []const u8, _: []const []const u8, _: usize, _: u64) File.WritePositionalError!usize {
            @panic("std.zest.Uring: unsupported vtable op fileWritePositional");
        }
        fn fileWriteFileStreaming(_: ?*anyopaque, _: File, _: []const u8, _: *File.Reader, _: Io.Limit) File.Writer.WriteFileError!usize {
            @panic("std.zest.Uring: unsupported vtable op fileWriteFileStreaming");
        }
        fn fileWriteFilePositional(_: ?*anyopaque, _: File, _: []const u8, _: *File.Reader, _: Io.Limit, _: u64) File.WriteFilePositionalError!usize {
            @panic("std.zest.Uring: unsupported vtable op fileWriteFilePositional");
        }
        fn fileReadPositional(_: ?*anyopaque, _: File, _: []const []u8, _: u64) File.ReadPositionalError!usize {
            @panic("std.zest.Uring: unsupported vtable op fileReadPositional");
        }
        fn fileSeekBy(_: ?*anyopaque, _: File, _: i64) File.SeekError!void {
            @panic("std.zest.Uring: unsupported vtable op fileSeekBy");
        }
        fn fileSeekTo(_: ?*anyopaque, _: File, _: u64) File.SeekError!void {
            @panic("std.zest.Uring: unsupported vtable op fileSeekTo");
        }
        fn fileSync(_: ?*anyopaque, _: File) File.SyncError!void {
            @panic("std.zest.Uring: unsupported vtable op fileSync");
        }
        fn fileIsTty(_: ?*anyopaque, _: File) Io.Cancelable!bool {
            return false;
        }
        fn fileEnableAnsiEscapeCodes(_: ?*anyopaque, _: File) File.EnableAnsiEscapeCodesError!void {
            return;
        }
        fn fileSetLength(_: ?*anyopaque, _: File, _: u64) File.SetLengthError!void {
            @panic("std.zest.Uring: unsupported vtable op fileSetLength");
        }
        fn fileSetOwner(_: ?*anyopaque, _: File, _: ?File.Uid, _: ?File.Gid) File.SetOwnerError!void {
            @panic("std.zest.Uring: unsupported vtable op fileSetOwner");
        }
        fn fileSetPermissions(_: ?*anyopaque, _: File, _: File.Permissions) File.SetPermissionsError!void {
            @panic("std.zest.Uring: unsupported vtable op fileSetPermissions");
        }
        fn fileSetTimestamps(_: ?*anyopaque, _: File, _: File.SetTimestampsOptions) File.SetTimestampsError!void {
            @panic("std.zest.Uring: unsupported vtable op fileSetTimestamps");
        }
        fn fileLock(_: ?*anyopaque, _: File, _: File.Lock) File.LockError!void {
            @panic("std.zest.Uring: unsupported vtable op fileLock");
        }
        fn fileTryLock(_: ?*anyopaque, _: File, _: File.Lock) File.LockError!bool {
            @panic("std.zest.Uring: unsupported vtable op fileTryLock");
        }
        fn fileUnlock(_: ?*anyopaque, _: File) void {
            @panic("std.zest.Uring: unsupported vtable op fileUnlock");
        }
        fn fileDowngradeLock(_: ?*anyopaque, _: File) File.DowngradeLockError!void {
            @panic("std.zest.Uring: unsupported vtable op fileDowngradeLock");
        }
        fn fileRealPath(_: ?*anyopaque, _: File, _: []u8) File.RealPathError!usize {
            @panic("std.zest.Uring: unsupported vtable op fileRealPath");
        }
        fn fileHardLink(_: ?*anyopaque, _: File, _: Dir, _: []const u8, _: File.HardLinkOptions) File.HardLinkError!void {
            @panic("std.zest.Uring: unsupported vtable op fileHardLink");
        }
        fn fileMemoryMapCreate(_: ?*anyopaque, _: File, _: File.MemoryMap.CreateOptions) File.MemoryMap.CreateError!File.MemoryMap {
            @panic("std.zest.Uring: unsupported vtable op fileMemoryMapCreate");
        }
        fn fileMemoryMapDestroy(_: ?*anyopaque, _: *File.MemoryMap) void {
            @panic("std.zest.Uring: unsupported vtable op fileMemoryMapDestroy");
        }
        fn fileMemoryMapSetLength(_: ?*anyopaque, _: *File.MemoryMap, _: usize) File.MemoryMap.SetLengthError!void {
            @panic("std.zest.Uring: unsupported vtable op fileMemoryMapSetLength");
        }
        fn fileMemoryMapRead(_: ?*anyopaque, _: *File.MemoryMap) File.ReadPositionalError!void {
            @panic("std.zest.Uring: unsupported vtable op fileMemoryMapRead");
        }
        fn fileMemoryMapWrite(_: ?*anyopaque, _: *File.MemoryMap) File.WritePositionalError!void {
            @panic("std.zest.Uring: unsupported vtable op fileMemoryMapWrite");
        }
        fn processExecutableOpen(_: ?*anyopaque, _: Dir.OpenFileOptions) std.process.OpenExecutableError!File {
            @panic("std.zest.Uring: unsupported vtable op processExecutableOpen");
        }
        fn processExecutablePath(_: ?*anyopaque, _: []u8) std.process.ExecutablePathError!usize {
            @panic("std.zest.Uring: unsupported vtable op processExecutablePath");
        }
        fn lockStderr(_: ?*anyopaque, _: ?Io.Terminal.Mode) Io.Cancelable!Io.LockedStderr {
            @panic("std.zest.Uring: unsupported vtable op lockStderr");
        }
        fn tryLockStderr(_: ?*anyopaque, _: ?Io.Terminal.Mode) Io.Cancelable!?Io.LockedStderr {
            @panic("std.zest.Uring: unsupported vtable op tryLockStderr");
        }
        fn unlockStderr(_: ?*anyopaque) void {
            @panic("std.zest.Uring: unsupported vtable op unlockStderr");
        }
        fn processCurrentPath(_: ?*anyopaque, _: []u8) std.process.CurrentPathError!usize {
            @panic("std.zest.Uring: unsupported vtable op processCurrentPath");
        }
        fn processSetCurrentDir(_: ?*anyopaque, _: Dir) std.process.SetCurrentDirError!void {
            @panic("std.zest.Uring: unsupported vtable op processSetCurrentDir");
        }
        fn processSetCurrentPath(_: ?*anyopaque, _: []const u8) std.process.SetCurrentPathError!void {
            @panic("std.zest.Uring: unsupported vtable op processSetCurrentPath");
        }
        fn processReplace(_: ?*anyopaque, _: std.process.ReplaceOptions) std.process.ReplaceError {
            @panic("std.zest.Uring: unsupported vtable op processReplace");
        }
        fn processSpawn(_: ?*anyopaque, _: std.process.SpawnOptions) std.process.SpawnError!std.process.Child {
            @panic("std.zest.Uring: unsupported vtable op processSpawn");
        }
        fn childWait(_: ?*anyopaque, _: *std.process.Child) std.process.Child.WaitError!std.process.Child.Term {
            @panic("std.zest.Uring: unsupported vtable op childWait");
        }
        fn childKill(_: ?*anyopaque, _: *std.process.Child) void {
            @panic("std.zest.Uring: unsupported vtable op childKill");
        }
        fn progressParentFile(_: ?*anyopaque) std.Progress.ParentFileError!File {
            @panic("std.zest.Uring: unsupported vtable op progressParentFile");
        }
        fn inheritParentDir(_: ?*anyopaque, _: Dir.Handle) Io.InheritParentHandleError!Dir {
            @panic("std.zest.Uring: unsupported vtable op inheritParentDir");
        }
        fn inheritParentFile(_: ?*anyopaque, _: File.Handle, _: File.Flags) Io.InheritParentHandleError!File {
            @panic("std.zest.Uring: unsupported vtable op inheritParentFile");
        }
        fn netListenUnix(_: ?*anyopaque, _: *const net.UnixAddress, _: net.UnixAddress.ListenOptions) net.UnixAddress.ListenError!net.Socket.Handle {
            @panic("std.zest.Uring: unsupported vtable op netListenUnix");
        }
        fn netConnectUnix(_: ?*anyopaque, _: *const net.UnixAddress) net.UnixAddress.ConnectError!net.Socket.Handle {
            @panic("std.zest.Uring: unsupported vtable op netConnectUnix");
        }
        fn netSocketCreatePair(_: ?*anyopaque, _: net.Socket.CreatePairOptions) net.Socket.CreatePairError![2]net.Socket {
            @panic("std.zest.Uring: unsupported vtable op netSocketCreatePair");
        }
        fn netWriteFile(_: ?*anyopaque, _: net.Socket.Handle, _: []const u8, _: *File.Reader, _: Io.Limit) net.Stream.Writer.WriteFileError!usize {
            return error.Unimplemented;
        }
        fn netInterfaceNameResolve(_: ?*anyopaque, _: *const net.Interface.Name) net.Interface.Name.ResolveError!net.Interface {
            @panic("std.zest.Uring: unsupported vtable op netInterfaceNameResolve");
        }
        fn netInterfaceName(_: ?*anyopaque, _: net.Interface) net.Interface.NameError!net.Interface.Name {
            @panic("std.zest.Uring: unsupported vtable op netInterfaceName");
        }
        fn netLookup(_: ?*anyopaque, _: net.HostName, _: *Io.Queue(net.HostName.LookupResult), _: net.HostName.LookupOptions) net.HostName.LookupError!void {
            @panic("std.zest.Uring: unsupported vtable op netLookup");
        }
    };

    const io_vtable: Io.VTable = .{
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

        .operate = operateOp,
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
        .fileClose = fileCloseOp,
        .fileWritePositional = Unsupported.fileWritePositional,
        .fileWriteFileStreaming = Unsupported.fileWriteFileStreaming,
        .fileWriteFilePositional = Unsupported.fileWriteFilePositional,
        .fileReadPositional = Unsupported.fileReadPositional,
        .fileSeekBy = Unsupported.fileSeekBy,
        .fileSeekTo = Unsupported.fileSeekTo,
        .fileSync = Unsupported.fileSync,
        .fileIsTty = Unsupported.fileIsTty,
        .fileEnableAnsiEscapeCodes = Unsupported.fileEnableAnsiEscapeCodes,
        .fileSupportsAnsiEscapeCodes = Unsupported.fileIsTty,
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

        .netListenIp = netListenIpOp,
        .netAccept = netAcceptOp,
        .netBindIp = netBindIpOp,
        .netConnectIp = netConnectIpOp,
        .netListenUnix = Unsupported.netListenUnix,
        .netConnectUnix = Unsupported.netConnectUnix,
        .netSocketCreatePair = Unsupported.netSocketCreatePair,
        .netWriteFile = Unsupported.netWriteFile,
        .netClose = netCloseOp,
        .netShutdown = netShutdownOp,
        .netInterfaceNameResolve = Unsupported.netInterfaceNameResolve,
        .netInterfaceName = Unsupported.netInterfaceName,
        .netLookup = Unsupported.netLookup,
    };
};
