//! Native Zest HTTP/1.1 keep-alive benchmark server built directly on
//! `std.zest.Uring` (`PBUF_RING` `ProvidedPacket` + `StackClass.small_8k` +
//! `-fzest`-verified `server_core.zest`).
//!
//! Zero per-connection idle read buffer on heap: incoming requests are parsed
//! zero-copy straight out of the worker's `IORING_REGISTER_PBUF_RING` and
//! released immediately before sending the 79-byte response. Boundary-split
//! `IORING_PBUF_RING_INC` requests reassemble into a compact 256-byte inline
//! stack scratch (with cold heap spill only for >256 B headers), keeping every
//! connection strictly inside 1 OS page (4 KiB RSS) on an 8 KiB slab slot.

const std = @import("std");
const builtin = @import("builtin");
const core = @import("server_core");
const Uring = std.zest.Uring;

fn setTcpNoDelay(fd: std.posix.socket_t) void {
    const one: c_int = 1;
    _ = std.os.linux.setsockopt(
        fd,
        std.posix.IPPROTO.TCP,
        std.posix.TCP.NODELAY,
        std.mem.asBytes(&one),
        @sizeOf(c_int),
    );
}

/// Compact inline reassembly buffer for rare TCP/PBUF_RING_INC boundary splits.
/// Fits completely inside Page 1 of an 8 KiB fiber stack (zero heap allocations
/// on normal HTTP/1.1 keep-alive headers).
const PartialBuf = struct {
    inline_buf: [128]u8 = undefined,
    heap_buf: ?[]u8 = null,
    len: usize = 0,

    fn deinit(self: *PartialBuf) void {
        if (self.heap_buf) |b| {
            std.heap.smp_allocator.free(b);
            self.heap_buf = null;
        }
        self.len = 0;
    }

    inline fn slice(self: *const PartialBuf) []const u8 {
        if (self.heap_buf) |b| return b[0..self.len];
        return self.inline_buf[0..self.len];
    }

    noinline fn append(self: *PartialBuf, data: []const u8) bool {
        @branchHint(.cold);
        if (self.heap_buf == null and data.len <= self.inline_buf.len - self.len) {
            @memcpy(self.inline_buf[self.len .. self.len + data.len], data);
            self.len += data.len;
            return true;
        }
        if (self.heap_buf == null) {
            const b = std.heap.smp_allocator.alloc(u8, 4096) catch return false;
            if (self.len > 0) @memcpy(b[0..self.len], self.inline_buf[0..self.len]);
            self.heap_buf = b;
        }
        const b = self.heap_buf.?;
        if (data.len > b.len - self.len) return false;
        @memcpy(b[self.len .. self.len + data.len], data);
        self.len += data.len;
        return true;
    }

    noinline fn consume(self: *PartialBuf, n: usize) void {
        @branchHint(.cold);
        const rem = self.len - n;
        if (self.heap_buf) |b| {
            if (rem > 0) {
                std.mem.copyForwards(u8, b[0..rem], b[n..self.len]);
            }
            self.len = rem;
            if (rem == 0) {
                std.heap.smp_allocator.free(b);
                self.heap_buf = null;
            }
            return;
        }
        if (rem > 0) {
            std.mem.copyForwards(u8, self.inline_buf[0..rem], self.inline_buf[n..self.len]);
        }
        self.len = rem;
    }
};

fn handleConnection(rt: *Uring, fd: std.Io.net.Socket.Handle) void {
    defer rt.netClose(fd);
    setTcpNoDelay(fd);

    var resp_buf: [core.response_len]u8 = undefined;
    var partial: PartialBuf = .{};
    defer partial.deinit();
    var rx = rt.netRecvStream(fd);
    defer rx.deinit();

    while (true) {
        var pkt = (rx.next() catch return) orelse return;

        // Hot path (no leftover partial bytes): parse straight out of PBUF_RING!
        if (partial.len == 0) {
            @branchHint(.likely);
            const slice = pkt.bytes();
            switch (core.parseRequest(slice)) {
                .ok => |req| {
                    if (req.consumed == slice.len) {
                        @branchHint(.likely);
                        // Single complete request: release PBUF_RING lease BEFORE
                        // sending so the buffer is never pinned across `SEND` yield!
                        const work_n = req.n;
                        pkt.release();
                        core.handleWorkRequest(work_n, &resp_buf);
                        rt.netSendAll(fd, &resp_buf) catch return;
                        continue;
                    }
                    const work_n = req.n;
                    if (!partial.append(slice[req.consumed..])) {
                        pkt.release();
                        return;
                    }
                    pkt.release();
                    core.handleWorkRequest(work_n, &resp_buf);
                    rt.netSendAll(fd, &resp_buf) catch return;
                },
                .incomplete => {
                    if (!partial.append(slice)) {
                        pkt.release();
                        return;
                    }
                    pkt.release();
                    continue;
                },
                .invalid => {
                    pkt.release();
                    rt.netSendAll(fd, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch {};
                    return;
                },
            }
        } else {
            if (!partial.append(pkt.bytes())) {
                pkt.release();
                return;
            }
            pkt.release();
        }

        // Cold drain for pipelined or reassembled partial requests.
        while (partial.len > 0) {
            switch (core.parseRequest(partial.slice())) {
                .incomplete => break,
                .invalid => {
                    rt.netSendAll(fd, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch {};
                    return;
                },
                .ok => |req| {
                    core.handleWorkRequest(req.n, &resp_buf);
                    rt.netSendAll(fd, &resp_buf) catch return;
                    partial.consume(req.consumed);
                },
            }
        }
    }
}

pub fn main() !void {
    if (comptime builtin.os.tag != .linux) return error.UnsupportedOs;

    var rt: Uring = undefined;
    try rt.init(std.heap.smp_allocator, .{
        .backing_allocator_needs_mutex = false,
        .thread_limit = 3,
        .default_stack_class = .small_8k,
        .log2_ring_entries = 11,
        .guard_pages = false,
        .enable_pbuf_ring = true,
        .eager_workers = true,
    });
    defer rt.deinit();

    const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const listen_sock = try rt.netListenIp(&bind_addr, .{
        .reuse_address = true,
        .kernel_backlog = 4096,
    });
    defer rt.netClose(listen_sock.handle);

    const port = listen_sock.address.getPort();
    var ready_buf: [64]u8 = undefined;
    const ready_msg = try std.fmt.bufPrint(&ready_buf, "READY {d}\n", .{port});
    _ = std.os.linux.write(std.os.linux.STDOUT_FILENO, ready_msg.ptr, ready_msg.len);

    var group: std.Io.Group = .init;
    defer group.cancel(rt.io());

    while (true) {
        const stream = rt.netAccept(listen_sock.handle) catch |err| switch (err) {
            error.ConnectionAborted => continue,
            error.Canceled => break,
            else => return err,
        };
        rt.spawnGroupSized(&group, .small_8k, handleConnection, .{ &rt, stream.handle }) catch {
            rt.netClose(stream.handle);
            continue;
        };
    }
}
