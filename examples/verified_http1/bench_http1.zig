//! Throughput benchmark driver for the Lean-4-verified HTTP/1.1 parser
//! (`examples/verified_http1/http1.zest`, zero LLVM `ZestSSA`).
//!
//! Benchmarks 1,000,000 iterations each (median of 3 trials) of:
//! - A realistic ~600-byte HTTP/1.1 GET browser request
//! - A realistic ~450-byte HTTP/1.1 POST request with `Transfer-Encoding: gzip, chunked`
//!
//! Computes a bit-exact anti-DCE checksum matching `bench_http1.c` (GCC `-O3 -march=native`).

const std = @import("std");
const http1 = @import("http1");

const get_req: []const u8 =
    "GET /api/v2/projects/zest-verified-http1/issues?state=open&label=security&sort=updated&page=2 HTTP/1.1\r\n" ++
    "Host: api.example.com:8443\r\n" ++
    "User-Agent: Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0\r\n" ++
    "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8\r\n" ++
    "Accept-Language: en-US,en;q=0.9\r\n" ++
    "Accept-Encoding: gzip, deflate, br, zstd\r\n" ++
    "Referer: https://console.example.com/dashboard/security/audit-log\r\n" ++
    "Cookie: session=v2_9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08; theme=dark\r\n" ++
    "Connection: keep-alive\r\n" ++
    "\r\n";

const post_req: []const u8 =
    "POST /api/v2/telemetry/events/ingest?region=us-east-1&schema=v4 HTTP/1.1\r\n" ++
    "Host: ingest.example.com\r\n" ++
    "User-Agent: zest-agent/0.3.0 (linux-x86_64)\r\n" ++
    "Content-Type: application/x-ndjson; charset=utf-8\r\n" ++
    "Accept: application/json\r\n" ++
    "Authorization: Bearer tok_live_0123456789abcdef0123456789abcdef\r\n" ++
    "X-Request-Id: 550e8400-e29b-41d4-a716-446655440000\r\n" ++
    "X-Trace-Flags: 01\r\n" ++
    "Transfer-Encoding: gzip, chunked\r\n" ++
    "Connection: keep-alive\r\n" ++
    "\r\n";

const iters: usize = 1_000_000;
const trials: usize = 3;

/// Non-degenerate 64-bit multiplicative checksum mixing request metadata plus
/// both the first (`hdr0`) and last (`hdr_last`) parsed header spans so neither
/// compiler can dead-store-eliminate header table writes. Bit-exact with `bench_http1.c`.
inline fn mix(acc: u64, res: http1.RequestParseResult, hdr0: http1.Header, hdr_last: http1.Header) u64 {
    const r = res.request;
    const h = (@as(u64, r.bytes_consumed) *% 0x9e3779b97f4a7c15) +%
        (@as(u64, r.header_count) << 17) +%
        (@as(u64, @backingInt(r.framing)) << 9) +%
        r.content_length +%
        (@as(u64, hdr0.name_span.len) << 3) +%
        @as(u64, hdr0.value_span.len) +%
        (@as(u64, hdr_last.name_span.len) << 5) +%
        @as(u64, hdr_last.value_span.len);
    const a = (acc *% 0xbf58476d1ce4e5b9) +% h;
    return (a << 13) | (a >> 51);
}

/// Computes monotonic elapsed nanoseconds between `t0` and now, clamping to 0.
fn elapsedNs(io: std.Io, t0: std.Io.Timestamp) u64 {
    const t1 = std.Io.Clock.awake.now(io);
    const ns = t0.durationTo(t1).nanoseconds;
    return if (ns > 0) @intCast(ns) else 0;
}

/// Branch-minimal 3-element sorting network returning the median trial timing.
fn median3(a: u64, b: u64, c: u64) u64 {
    var x = a;
    var y = b;
    var z = c;
    if (x > y) {
        const t = x;
        x = y;
        y = t;
    }
    if (y > z) {
        const t = y;
        y = z;
        z = t;
    }
    if (x > y) {
        const t = x;
        x = y;
        y = t;
    }
    return y;
}

/// Runs warmup + 3 timed trials of `iters` full parses of `buf` and reports
/// median latency, request rate, GB/s throughput, and anti-DCE checksum.
fn runBench(io: std.Io, label: []const u8, buf: []const u8) void {
    var warm_hdrs: [32]http1.Header = @splat(http1.empty_header);
    var w: usize = 0;
    var warm_acc: u64 = 0;
    while (w < 10_000) : (w += 1) {
        const res = http1.parseRequest(buf, &warm_hdrs);
        if (res.status != .ok) unreachable;
        const last = warm_hdrs[res.request.header_count - 1];
        warm_acc = mix(warm_acc, res, warm_hdrs[0], last);
    }
    std.mem.doNotOptimizeAway(&warm_acc);

    var times: [trials]u64 = @splat(0);
    var checksum: u64 = 0;
    var t: usize = 0;
    while (t < trials) : (t += 1) {
        var hdrs: [32]http1.Header = @splat(http1.empty_header);
        var acc: u64 = 0;
        const t0 = std.Io.Clock.awake.now(io);
        var i: usize = 0;
        while (i < iters) : (i += 1) {
            var p = buf;
            std.mem.doNotOptimizeAway(&p);
            const res = http1.parseRequest(p, &hdrs);
            if (res.status != .ok) unreachable;
            const last = hdrs[res.request.header_count - 1];
            acc = mix(acc, res, hdrs[0], last);
        }
        const ns = elapsedNs(io, t0);
        std.mem.doNotOptimizeAway(&acc);
        times[t] = ns;
        checksum = acc;
    }
    const med_ns = median3(times[0], times[1], times[2]);
    const total_bytes: f64 = @as(f64, @floatFromInt(iters)) * @as(f64, @floatFromInt(buf.len));
    const secs: f64 = @as(f64, @floatFromInt(med_ns)) / 1e9;
    const gbps: f64 = (total_bytes / 1e9) / secs;
    const mreqs: f64 = (@as(f64, @floatFromInt(iters)) / 1e6) / secs;
    const ns_per_req: f64 = @as(f64, @floatFromInt(med_ns)) / @as(f64, @floatFromInt(iters));
    std.debug.print(
        "{s}: len={d}B iters={d} med_ms={d:.2} ns/req={d:.1} Mreq/s={d:.2} GB/s={d:.3} checksum=0x{x:0>16}\n",
        .{ label, buf.len, iters, secs * 1e3, ns_per_req, mreqs, gbps, checksum },
    );
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    runBench(io, "GET", get_req);
    runBench(io, "POST_TE", post_req);
}
