//! Zest HTTP/1.1 keep-alive benchmark server substrate.
//!
//! Supports both:
//!   - `--mode threaded` (default): `std.Io.Threaded` (1:1 OS threads for `concurrent` tasks)
//!   - `--mode uring`: Zest's hardened `std.Io.Uring` M:N Linux `io_uring` fiber runtime (4 threads)
//!
//! Delegates all HTTP framing, work computation, and response formatting to the
//! `-fzest`-verified `server_core.zest` module.

const std = @import("std");
const builtin = @import("builtin");
const core = @import("server_core");

const Mode = enum {
    threaded,
    uring,
};

fn setTcpNoDelay(fd: std.posix.socket_t) void {
    if (builtin.os.tag == .linux) {
        const one: c_int = 1;
        _ = std.os.linux.setsockopt(
            fd,
            std.posix.IPPROTO.TCP,
            std.posix.TCP.NODELAY,
            std.mem.asBytes(&one),
            @sizeOf(c_int),
        );
    }
}

fn writeAllStream(io: std.Io, handle: std.Io.net.Socket.Handle, bytes: []const u8) bool {
    var offset: usize = 0;
    while (offset < bytes.len) {
        const data: [1][]const u8 = .{bytes[offset..]};
        const res = io.operate(.{ .net_write = .{
            .socket_handle = handle,
            .header = &.{},
            .data = &data,
            .splat = 1,
            .control = &.{},
        } }) catch return false;
        const n = res.net_write catch return false;
        if (n == 0) return false;
        offset += n;
    }
    return true;
}

fn handleConnection(io: std.Io, stream: std.Io.net.Stream) void {
    defer stream.close(io);
    setTcpNoDelay(stream.socket.handle);

    var read_buf: [4096]u8 = undefined;
    var resp_buf: [core.response_len]u8 = undefined;
    var filled: usize = 0;

    while (true) {
        // Drain any complete buffered requests first (handles pipelining & partial reads).
        while (filled > 0) {
            switch (core.parseRequest(read_buf[0..filled])) {
                .incomplete => break,
                .invalid => {
                    _ = writeAllStream(io, stream.socket.handle, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    return;
                },
                .ok => |req| {
                    core.handleWorkRequest(req.n, &resp_buf);
                    if (!writeAllStream(io, stream.socket.handle, &resp_buf)) return;
                    const rem = filled - req.consumed;
                    if (rem > 0) {
                        std.mem.copyForwards(u8, read_buf[0..rem], read_buf[req.consumed..filled]);
                    }
                    filled = rem;
                },
            }
        }

        if (filled == read_buf.len) return;
        var iov: [1][]u8 = .{read_buf[filled..]};
        const n = stream.read(io, &iov) catch return;
        if (n == 0) return;
        filled += n;
    }
}

fn serve(io: std.Io) !void {
    const addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try addr.listen(io, .{
        .reuse_address = true,
        .kernel_backlog = 4096,
    });
    defer server.deinit(io);

    const port = server.socket.address.getPort();
    var ready_buf: [64]u8 = undefined;
    const ready_msg = try std.fmt.bufPrint(&ready_buf, "READY {d}\n", .{port});
    const stdout = std.Io.File.stdout();
    var stdout_wbuf: [64]u8 = undefined;
    var stdout_w = stdout.writer(io, &stdout_wbuf);
    try stdout_w.interface.writeAll(ready_msg);
    try stdout_w.interface.flush();

    var group = std.zest.TaskGroup.init();
    defer group.cancel(io);

    while (true) {
        const stream = server.accept(io) catch |err| switch (err) {
            error.ConnectionAborted => continue,
            error.Canceled => break,
            else => return err,
        };
        group.concurrent(io, handleConnection, .{ io, stream }) catch {
            stream.close(io);
            continue;
        };
    }
}

pub fn main(init: std.process.Init) !void {
    var mode: Mode = .threaded;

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
            } else {
                return error.InvalidMode;
            }
        }
    }

    const alloc = std.heap.smp_allocator;
    switch (mode) {
        .threaded => {
            // Note: `std.Io.Threaded` runs 1:1 OS threads for `concurrent` connections;
            // the benchmark runner pins the server process to 4 CPU cores via `taskset -c 0-3`.
            // Use a 64 KiB thread stack so 2,048 concurrent connections keep RSS compact.
            var threaded: std.Io.Threaded = .init(alloc, .{
                .async_limit = .limited(3),
                .stack_size = 64 * 1024,
            });
            defer threaded.deinit();
            try serve(threaded.io());
        },
        .uring => {
            if (builtin.os.tag != .linux) return error.UnsupportedOs;
            // 1 main thread + 3 worker threads = 4 OS threads matching 4 pinned cores.
            // 2^11 = 2048 SQEs per ring avoids SQ backpressure even at C=2048.
            // With top-of-allocation Fiber headers and hot/cold `operate`/`netRead`/`netWrite`
            // stack-frame splits, 16 KiB usable fiber stacks leave >10 KiB headroom above
            // the 4096-byte `read_buf` while touching only 2 pages (8 KiB) per connection.
            var uring: std.Io.Uring = undefined;
            try uring.init(alloc, .{
                .backing_allocator_needs_mutex = false,
                .thread_limit = 3,
                .stack_size = 16 * 1024,
                .log2_ring_entries = 11,
            });
            defer uring.deinit();
            try serve(uring.io());
        },
    }
}
