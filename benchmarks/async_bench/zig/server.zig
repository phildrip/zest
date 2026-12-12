//! Upstream Zig 0.17.1 HTTP/1.1 keep-alive benchmark server.
//!
//! Uses `std.Io.Threaded` with `std.heap.smp_allocator` and identical minimal
//! raw-TCP HTTP/1.1 framing, FNV-1a work kernel, and response formatting as
//! Zest, Rust (Tokio), Go, and Pure C.

const std = @import("std");
const builtin = @import("builtin");

const response_prefix = "HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: keep-alive\r\n\r\n";
const response_len: usize = response_prefix.len + 16;
const request_prefix = "GET /work?n=";
const http_suffix = " HTTP/1.1\r\n";
const hex_digits = "0123456789abcdef";

const ParseResult = union(enum) {
    incomplete,
    invalid,
    ok: struct {
        n: u32,
        consumed: usize,
    },
};

fn findHeaderEnd(buf: []const u8) ?usize {
    if (buf.len < 4) return null;
    var i: usize = 0;
    const limit = buf.len - 3;
    while (i < limit) : (i += 1) {
        if (buf[i] == '\r' and buf[i + 1] == '\n' and buf[i + 2] == '\r' and buf[i + 3] == '\n') {
            return i + 4;
        }
    }
    return null;
}

fn parseRequest(buf: []const u8) ParseResult {
    const header_end = findHeaderEnd(buf) orelse return .incomplete;
    if (header_end < request_prefix.len + 1 + http_suffix.len) return .invalid;
    if (!std.mem.startsWith(u8, buf[0..header_end], request_prefix)) return .invalid;

    var p: usize = request_prefix.len;
    var n: u32 = 0;
    var digits: usize = 0;
    while (p < header_end) : (p += 1) {
        const ch = buf[p];
        if (ch == ' ') break;
        if (ch < '0' or ch > '9') return .invalid;
        const d: u32 = @intCast(ch - '0');
        const mul_res = @mulWithOverflow(n, @as(u32, 10));
        if (mul_res[1] != 0) return .invalid;
        const add_res = @addWithOverflow(mul_res[0], d);
        if (add_res[1] != 0) return .invalid;
        n = add_res[0];
        digits += 1;
    }
    if (digits == 0) return .invalid;
    if (p + http_suffix.len > header_end) return .invalid;
    if (!std.mem.eql(u8, buf[p .. p + http_suffix.len], http_suffix)) return .invalid;

    return .{ .ok = .{ .n = n, .consumed = header_end } };
}

noinline fn computeWork(n: u32) u64 {
    var h: u64 = 0xcbf29ce484222325;
    var i: u64 = 0;
    const limit: u64 = n;
    while (i < limit) : (i += 1) {
        h = (h ^ (i *% 0x9e3779b97f4a7c15 +% 0x517cc1b727220a95)) *% 0x100000001b3;
    }
    return h;
}

fn formatResponse(checksum: u64, out: *[response_len]u8) void {
    @memcpy(out[0..response_prefix.len], response_prefix);
    var shift: u6 = 60;
    var d: usize = 0;
    while (d < 16) : (d += 1) {
        const nibble: usize = @intCast((checksum >> shift) & 0x0f);
        out[response_prefix.len + d] = hex_digits[nibble];
        if (d < 15) {
            shift -= 4;
        }
    }
}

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
    var resp_buf: [response_len]u8 = undefined;
    var filled: usize = 0;

    while (true) {
        while (filled > 0) {
            switch (parseRequest(read_buf[0..filled])) {
                .incomplete => break,
                .invalid => {
                    _ = writeAllStream(io, stream.socket.handle, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    return;
                },
                .ok => |req| {
                    const checksum = computeWork(req.n);
                    formatResponse(checksum, &resp_buf);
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

pub fn main() !void {
    const alloc = std.heap.smp_allocator;
    var threaded: std.Io.Threaded = .init(alloc, .{
        .async_limit = .limited(3),
        .stack_size = 64 * 1024,
    });
    defer threaded.deinit();
    const io = threaded.io();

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

    var group: std.Io.Group = .init;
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
