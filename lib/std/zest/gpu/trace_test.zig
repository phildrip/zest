//! Unit tests for `std.zest.gpu.trace`.
//!
//! Run:
//!   timeout -k 2s 120s ./zest-out/bin/zest test -OReleaseFast --zig-lib-dir lib lib/std/zest/gpu/trace_test.zig

const std = @import("std");
const testing = std.testing;
const trace = std.zest.gpu.trace;

test "trace ABI struct sizes and field offsets match AMDGCN epilogue layout" {
    try testing.expectEqual(@as(usize, 32), @sizeOf(trace.WaveRecord));
    try testing.expectEqual(@as(usize, 48), @sizeOf(trace.DispatchMeta));
    try testing.expectEqual(@as(usize, 32), @sizeOf(trace.HostSpan));
    try testing.expectEqual(@as(usize, 24), @sizeOf(trace.KernargTrailer));
}

test "WaveRecord decodes AMD GCN5 HW_REG_HW_ID fields accurately" {
    const hw_id: u32 =
        (@as(u32, 0x9) << 0) | // wave_id = 9
        (@as(u32, 0x2) << 4) | // simd_id = 2
        (@as(u32, 0x1) << 6) | // pipe_id = 1
        (@as(u32, 0x7) << 8) | // cu_id   = 7
        (@as(u32, 0x1) << 12) | // sh_id  = 1
        (@as(u32, 0x2) << 13); // se_id   = 2
    const w: trace.WaveRecord = .{
        .dispatch_id = 4,
        .wg_id = 12,
        .hw_id = hw_id,
        .wave_in_wg = 1,
        .t_start = 100,
        .t_end = 250,
    };
    try testing.expectEqual(@as(u32, 9), w.waveId());
    try testing.expectEqual(@as(u32, 2), w.simdId());
    try testing.expectEqual(@as(u32, 1), w.pipeId());
    try testing.expectEqual(@as(u32, 7), w.cuId());
    try testing.expectEqual(@as(u32, 1), w.shId());
    try testing.expectEqual(@as(u32, 2), w.seId());
    // globalCuId = ((se=2 * 2 + sh=1) * 16) + cu=7 = 87
    try testing.expectEqual(@as(u32, 87), w.globalCuId());
    try testing.expect(!w.isEmpty());
}

test "ClockCalib converts 100 MHz s_memrealtime ticks to host-aligned nanoseconds" {
    var calib = trace.ClockCalib.measureOrDefault(null);
    try testing.expectEqual(@as(u64, 100_000_000), calib.freq_hz);
    try testing.expectEqual(@as(u64, 10_000), calib.deltaTicksToNs(1000));
    calib.anchor(500, 1_000_000);
    try testing.expectEqual(@as(u64, 1_000_000), calib.ticksToNs(500));
    try testing.expectEqual(@as(u64, 1_005_000), calib.ticksToNs(1000));
    try testing.expectEqual(@as(u64, 999_000), calib.ticksToNs(400));
}

fn makeHwId(cu: u32, simd: u32, wave: u32) u32 {
    return (wave & 0xf) | ((simd & 0x3) << 4) | ((cu & 0xf) << 8);
}

test "TraceSession summarize computes merged busy/bubble, sweep-line concurrency, tail_ratio, and skips empty slots" {
    const gpa = testing.allocator;
    var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer sess.deinit();

    const k_gemv = try sess.internName("gemma4_q4_gemv");
    const k_norm = try sess.internName("gemma4_rmsnorm");
    // Interning same string returns identical ID.
    try testing.expectEqual(k_gemv, try sess.internName("gemma4_q4_gemv"));

    // Dispatch 0: q4_gemv with 3 waves (1000..2000, 1000..1500, 1000..2000 ticks -> 10us..20us).
    // Note: waves 0 & 1 on CU0, wave 2 on CU3 => peak 3 waves, 2 CUs.
    // sum_wave_ns = 10k + 5k + 10k = 25k; span = 10k; ideal = 25k/3 => tail_ratio = 1.2.
    const d0 = try sess.recordDispatch(.{
        .name_id = k_gemv,
        .layer_idx = 0,
        .grid_x = 192,
        .wg_size_x = 64,
        .base_slot = 0,
        .wave_count = 3,
        .bytes_moved = 1_000_000,
        .t_enqueue_ns = 500,
        .t_submit_ns = 800,
    });
    // Dispatch 1: rmsnorm after a 500-tick (5us) bubble: 2500..3000 ticks (25us..30us), CU1.
    const d1 = try sess.recordDispatch(.{
        .name_id = k_norm,
        .layer_idx = 0,
        .grid_x = 64,
        .wg_size_x = 64,
        .base_slot = 3,
        .wave_count = 1,
        .bytes_moved = 20_000,
        .t_enqueue_ns = 900,
        .t_submit_ns = 1000,
    });

    const ring = [_]trace.WaveRecord{
        .{ .dispatch_id = d0, .wg_id = 0, .hw_id = makeHwId(0, 0, 1), .wave_in_wg = 0, .t_start = 1000, .t_end = 2000 },
        .{ .dispatch_id = d0, .wg_id = 1, .hw_id = makeHwId(0, 1, 2), .wave_in_wg = 0, .t_start = 1000, .t_end = 1500 },
        .{ .dispatch_id = d0, .wg_id = 2, .hw_id = makeHwId(3, 0, 0), .wave_in_wg = 0, .t_start = 1000, .t_end = 2000 },
        .{ .dispatch_id = 0, .wg_id = 0, .hw_id = 0, .wave_in_wg = 0, .t_start = 0, .t_end = 0 }, // unwritten slot
        .{ .dispatch_id = d1, .wg_id = 0, .hw_id = makeHwId(1, 0, 0), .wave_in_wg = 0, .t_start = 2500, .t_end = 3000 },
    };
    const drained = try sess.drainWaves(&ring);
    try testing.expectEqual(@as(usize, 4), drained);

    var summary = try sess.summarize(gpa);
    defer summary.deinit(gpa);

    try testing.expectEqual(@as(u32, 2), summary.total_dispatches);
    try testing.expectEqual(@as(u64, 4), summary.total_waves);
    try testing.expectEqual(@as(u64, 20_000), summary.total_gpu_span_ns); // 10us..30us
    try testing.expectEqual(@as(u64, 15_000), summary.gpu_busy_ns); // 10us + 5us
    try testing.expectEqual(@as(u64, 5_000), summary.gpu_bubble_ns); // 20us..25us
    try testing.expectApproxEqAbs(@as(f64, 75.0), summary.gpu_active_pct, 0.01);
    try testing.expectEqual(@as(u32, 3), summary.max_concurrent_waves);
    try testing.expectEqual(@as(u32, 2), summary.max_concurrent_cus);
    try testing.expectEqual(@as(u32, 3), summary.unique_cus);

    // Kernels sorted descending by total_gpu_ns: gemv (10us) before rmsnorm (5us).
    try testing.expectEqualStrings("gemma4_q4_gemv", sess.nameOf(summary.kernels.items[0].name_id));
    try testing.expectApproxEqAbs(@as(f64, 100.0), summary.kernels.items[0].bw_gbs, 0.01); // 1 MB / 10 us = 100 GB/s
    try testing.expectApproxEqAbs(@as(f64, 1.2), summary.kernels.items[0].tail_ratio, 0.01);
    try testing.expectEqualStrings("gemma4_rmsnorm", sess.nameOf(summary.kernels.items[1].name_id));
    try testing.expectApproxEqAbs(@as(f64, 1.0), summary.kernels.items[1].tail_ratio, 0.01);
}

test "back-to-back waves do not inflate peak concurrency at shared boundary" {
    const gpa = testing.allocator;
    var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer sess.deinit();

    const k = try sess.internName("seq_k");
    const d0 = try sess.recordDispatch(.{ .name_id = k, .grid_x = 128, .wg_size_x = 64, .base_slot = 0, .wave_count = 2 });
    const ring = [_]trace.WaveRecord{
        .{ .dispatch_id = d0, .wg_id = 0, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 100, .t_end = 200 },
        .{ .dispatch_id = d0, .wg_id = 1, .hw_id = makeHwId(1, 0, 0), .wave_in_wg = 0, .t_start = 200, .t_end = 300 },
    };
    _ = try sess.drainWaves(&ring);
    var summary = try sess.summarize(gpa);
    defer summary.deinit(gpa);
    try testing.expectEqual(@as(u32, 1), summary.max_concurrent_waves);
    try testing.expectEqual(@as(u32, 1), summary.max_concurrent_cus);
    try testing.expectEqual(@as(u64, 0), summary.gpu_bubble_ns);
}

test "writeSummaryJson, writeSummaryTable, and writePerfettoJson produce valid output" {
    const gpa = testing.allocator;
    var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer sess.deinit();

    const k_name = try sess.internName("gemma4_moe_down_sum");
    const h_name = try sess.internName("embed_reconstruct");
    const d0 = try sess.recordDispatch(.{
        .name_id = k_name,
        .layer_idx = 3,
        .grid_x = 128,
        .grid_y = 2,
        .wg_size_x = 64,
        .base_slot = 0,
        .wave_count = 2,
        .bytes_moved = 2_000_000,
        .t_enqueue_ns = 100,
        .t_submit_ns = 300,
    });
    try sess.recordHostSpan(.{
        .name_id = h_name,
        .kind = 1,
        .lane_id = 0,
        .bytes = 11264,
        .t_start_ns = 0,
        .t_end_ns = 90,
    });
    const ring = [_]trace.WaveRecord{
        .{ .dispatch_id = d0, .wg_id = 0, .hw_id = makeHwId(2, 1, 3), .wave_in_wg = 0, .t_start = 100, .t_end = 200 },
        .{ .dispatch_id = d0, .wg_id = 1, .hw_id = makeHwId(5, 0, 1), .wave_in_wg = 0, .t_start = 120, .t_end = 240 },
    };
    _ = try sess.drainWaves(&ring);

    var summary = try sess.summarize(gpa);
    defer summary.deinit(gpa);

    var tbl_buf = std.Io.Writer.Allocating.init(gpa);
    defer tbl_buf.deinit();
    try sess.writeSummaryTable(&tbl_buf.writer, &summary);
    try testing.expect(std.mem.indexOf(u8, tbl_buf.written(), "gemma4_moe_down_sum") != null);
    try testing.expect(std.mem.indexOf(u8, tbl_buf.written(), "GPU Span:") != null);

    var json_buf = std.Io.Writer.Allocating.init(gpa);
    defer json_buf.deinit();
    try sess.writeSummaryJson(&json_buf.writer, &summary);
    const total_disp = try parseSummaryTotalDispatches(json_buf.written());
    try testing.expectEqual(@as(i64, 1), total_disp);

    var pf_buf = std.Io.Writer.Allocating.init(gpa);
    defer pf_buf.deinit();
    try sess.writePerfettoJson(gpa, &pf_buf.writer, .{ .max_wave_events = 1 });
    var events: std.ArrayListUnmanaged(ParsedEvent) = .empty;
    defer events.deinit(gpa);
    try parsePerfettoEvents(gpa, pf_buf.written(), &events);
    var wave_events: usize = 0;
    var has_flow_s = false;
    var has_flow_f = false;
    var has_active_waves = false;
    var has_active_cus = false;
    for (events.items) |ev| {
        if (ev.is_wave64) wave_events += 1;
        if (ev.ph == 's') has_flow_s = true;
        if (ev.ph == 'f') has_flow_f = true;
        if (ev.ph == 'C') {
            if (ev.is_active_waves) has_active_waves = true;
            if (ev.is_active_cus) has_active_cus = true;
        }
    }
    try testing.expectEqual(@as(usize, 1), wave_events); // respected max_wave_events cap
    try testing.expect(has_flow_s and has_flow_f);
    try testing.expect(has_active_waves and has_active_cus);
}

/// Pure Value representation of one Perfetto trace event (Core Zest `-fzest`-safe).
const ParsedEvent = struct {
    ph: u8 = 0,
    is_wave64: bool = false,
    is_active_waves: bool = false,
    is_active_cus: bool = false,
    pid: i64 = 0,
    tid: i64 = 0,
    ts_ns: i64 = 0,
    dur_ns: i64 = 0,
    has_value: bool = false,
    value: i64 = 0,
};

/// Minimal strict JSON cursor operating directly on `[]const u8` with zero heap DOM allocation.
const JsonCursor = struct {
    pos: usize = 0,

    fn skipWs(self: *JsonCursor, src: []const u8) void {
        while (self.pos < src.len) : (self.pos += 1) {
            switch (src[self.pos]) {
                ' ', '\t', '\r', '\n' => {},
                else => break,
            }
        }
    }

    fn expectByte(self: *JsonCursor, src: []const u8, ch: u8) !void {
        self.skipWs(src);
        if (self.pos >= src.len or src[self.pos] != ch) return error.InvalidJson;
        self.pos += 1;
    }

    /// Parses a JSON string token and returns its raw unquoted byte range `(start, end)`.
    fn parseStringRange(self: *JsonCursor, src: []const u8) !struct { start: usize, end: usize } {
        try self.expectByte(src, '"');
        const start = self.pos;
        while (self.pos < src.len) : (self.pos += 1) {
            const c = src[self.pos];
            if (c == '\\') {
                self.pos += 1;
                if (self.pos >= src.len) return error.InvalidJson;
                continue;
            }
            if (c == '"') {
                const end = self.pos;
                self.pos += 1;
                return .{ .start = start, .end = end };
            }
            if (c < 0x20) return error.InvalidJson;
        }
        return error.InvalidJson;
    }

    fn parseNumberSlice(self: *JsonCursor, src: []const u8) !struct { start: usize, end: usize } {
        self.skipWs(src);
        const start = self.pos;
        if (self.pos < src.len and src[self.pos] == '-') self.pos += 1;
        var digits: usize = 0;
        while (self.pos < src.len and src[self.pos] >= '0' and src[self.pos] <= '9') : (self.pos += 1) digits += 1;
        if (digits == 0) return error.InvalidJson;
        if (self.pos < src.len and src[self.pos] == '.') {
            self.pos += 1;
            var frac: usize = 0;
            while (self.pos < src.len and src[self.pos] >= '0' and src[self.pos] <= '9') : (self.pos += 1) frac += 1;
            if (frac == 0) return error.InvalidJson;
        }
        if (self.pos < src.len and (src[self.pos] == 'e' or src[self.pos] == 'E')) {
            self.pos += 1;
            if (self.pos < src.len and (src[self.pos] == '+' or src[self.pos] == '-')) self.pos += 1;
            var exp: usize = 0;
            while (self.pos < src.len and src[self.pos] >= '0' and src[self.pos] <= '9') : (self.pos += 1) exp += 1;
            if (exp == 0) return error.InvalidJson;
        }
        return .{ .start = start, .end = self.pos };
    }

    fn parseInt(self: *JsonCursor, src: []const u8) !i64 {
        const r = try self.parseNumberSlice(src);
        return std.fmt.parseInt(i64, src[r.start..r.end], 10);
    }

    fn parseMicrosToNs(self: *JsonCursor, src: []const u8) !i64 {
        const r = try self.parseNumberSlice(src);
        const f = try std.fmt.parseFloat(f64, src[r.start..r.end]);
        return @intFromFloat(@round(f * 1000.0));
    }

    fn skipValue(self: *JsonCursor, src: []const u8) !void {
        self.skipWs(src);
        if (self.pos >= src.len) return error.InvalidJson;
        switch (src[self.pos]) {
            '"' => _ = try self.parseStringRange(src),
            '{' => {
                self.pos += 1;
                self.skipWs(src);
                if (self.pos < src.len and src[self.pos] == '}') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    _ = try self.parseStringRange(src);
                    try self.expectByte(src, ':');
                    try self.skipValue(src);
                    self.skipWs(src);
                    if (self.pos < src.len and src[self.pos] == ',') {
                        self.pos += 1;
                        continue;
                    }
                    try self.expectByte(src, '}');
                    return;
                }
            },
            '[' => {
                self.pos += 1;
                self.skipWs(src);
                if (self.pos < src.len and src[self.pos] == ']') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.skipValue(src);
                    self.skipWs(src);
                    if (self.pos < src.len and src[self.pos] == ',') {
                        self.pos += 1;
                        continue;
                    }
                    try self.expectByte(src, ']');
                    return;
                }
            },
            't' => {
                if (!std.mem.startsWith(u8, src[self.pos..], "true")) return error.InvalidJson;
                self.pos += 4;
            },
            'f' => {
                if (!std.mem.startsWith(u8, src[self.pos..], "false")) return error.InvalidJson;
                self.pos += 5;
            },
            'n' => {
                if (!std.mem.startsWith(u8, src[self.pos..], "null")) return error.InvalidJson;
                self.pos += 4;
            },
            else => _ = try self.parseNumberSlice(src),
        }
    }
};

fn parseSummaryTotalDispatches(src: []const u8) !i64 {
    var cur: JsonCursor = .{};
    try cur.expectByte(src, '{');
    var found: ?i64 = null;
    while (true) {
        cur.skipWs(src);
        if (cur.pos < src.len and src[cur.pos] == '}') {
            cur.pos += 1;
            break;
        }
        const kr = try cur.parseStringRange(src);
        const key = src[kr.start..kr.end];
        try cur.expectByte(src, ':');
        if (std.mem.eql(u8, key, "total_dispatches")) {
            found = try cur.parseInt(src);
        } else {
            try cur.skipValue(src);
        }
        cur.skipWs(src);
        if (cur.pos < src.len and src[cur.pos] == ',') {
            cur.pos += 1;
            continue;
        }
        try cur.expectByte(src, '}');
        break;
    }
    cur.skipWs(src);
    if (cur.pos != src.len) return error.InvalidJson;
    return found orelse error.MissingField;
}

fn parsePerfettoEvent(cur: *JsonCursor, src: []const u8) !ParsedEvent {
    try cur.expectByte(src, '{');
    var ev: ParsedEvent = .{};
    while (true) {
        cur.skipWs(src);
        if (cur.pos < src.len and src[cur.pos] == '}') {
            cur.pos += 1;
            return ev;
        }
        const kr = try cur.parseStringRange(src);
        const key = src[kr.start..kr.end];
        try cur.expectByte(src, ':');
        if (std.mem.eql(u8, key, "ph")) {
            const vr = try cur.parseStringRange(src);
            if (vr.end > vr.start) ev.ph = src[vr.start];
        } else if (std.mem.eql(u8, key, "cat")) {
            const vr = try cur.parseStringRange(src);
            ev.is_wave64 = std.mem.eql(u8, src[vr.start..vr.end], "wave64");
        } else if (std.mem.eql(u8, key, "name")) {
            const vr = try cur.parseStringRange(src);
            const nm = src[vr.start..vr.end];
            ev.is_active_waves = std.mem.eql(u8, nm, "Active Waves");
            ev.is_active_cus = std.mem.eql(u8, nm, "Active CUs");
        } else if (std.mem.eql(u8, key, "pid")) {
            ev.pid = try cur.parseInt(src);
        } else if (std.mem.eql(u8, key, "tid")) {
            ev.tid = try cur.parseInt(src);
        } else if (std.mem.eql(u8, key, "ts")) {
            ev.ts_ns = try cur.parseMicrosToNs(src);
        } else if (std.mem.eql(u8, key, "dur")) {
            ev.dur_ns = try cur.parseMicrosToNs(src);
        } else if (std.mem.eql(u8, key, "args")) {
            try cur.expectByte(src, '{');
            while (true) {
                cur.skipWs(src);
                if (cur.pos < src.len and src[cur.pos] == '}') {
                    cur.pos += 1;
                    break;
                }
                const akr = try cur.parseStringRange(src);
                const akey = src[akr.start..akr.end];
                try cur.expectByte(src, ':');
                if (std.mem.eql(u8, akey, "value")) {
                    ev.value = try cur.parseInt(src);
                    ev.has_value = true;
                } else {
                    try cur.skipValue(src);
                }
                cur.skipWs(src);
                if (cur.pos < src.len and src[cur.pos] == ',') {
                    cur.pos += 1;
                    continue;
                }
                try cur.expectByte(src, '}');
                break;
            }
        } else {
            try cur.skipValue(src);
        }
        cur.skipWs(src);
        if (cur.pos < src.len and src[cur.pos] == ',') {
            cur.pos += 1;
            continue;
        }
        try cur.expectByte(src, '}');
        return ev;
    }
}

fn parsePerfettoEvents(gpa: std.mem.Allocator, src: []const u8, out: *std.ArrayListUnmanaged(ParsedEvent)) !void {
    var cur: JsonCursor = .{};
    try cur.expectByte(src, '{');
    var saw_events = false;
    while (true) {
        cur.skipWs(src);
        if (cur.pos < src.len and src[cur.pos] == '}') {
            cur.pos += 1;
            break;
        }
        const kr = try cur.parseStringRange(src);
        const key = src[kr.start..kr.end];
        try cur.expectByte(src, ':');
        if (std.mem.eql(u8, key, "traceEvents")) {
            saw_events = true;
            try cur.expectByte(src, '[');
            cur.skipWs(src);
            if (cur.pos < src.len and src[cur.pos] == ']') {
                cur.pos += 1;
            } else {
                while (true) {
                    const ev = try parsePerfettoEvent(&cur, src);
                    try out.append(gpa, ev);
                    cur.skipWs(src);
                    if (cur.pos < src.len and src[cur.pos] == ',') {
                        cur.pos += 1;
                        continue;
                    }
                    try cur.expectByte(src, ']');
                    break;
                }
            }
        } else {
            try cur.skipValue(src);
        }
        cur.skipWs(src);
        if (cur.pos < src.len and src[cur.pos] == ',') {
            cur.pos += 1;
            continue;
        }
        try cur.expectByte(src, '}');
        break;
    }
    cur.skipWs(src);
    if (cur.pos != src.len or !saw_events) return error.InvalidJson;
}

fn makeFullHwId(se: u32, sh: u32, cu: u32, simd: u32, wave: u32) u32 {
    return (wave & 0xf) | ((simd & 0x3) << 4) | ((cu & 0xf) << 8) | ((sh & 0x1) << 12) | ((se & 0x3) << 13);
}

/// Validates Perfetto's strict Complete (`"X"`) slice invariant: on every `(pid, tid)` track,
/// no pair of `"X"` events may partially overlap (`a.ts < b.ts < a.end < b.end`).
fn expectZeroPerfettoPartialOverlaps(gpa: std.mem.Allocator, perfetto_json: []const u8) !void {
    var events: std.ArrayListUnmanaged(ParsedEvent) = .empty;
    defer events.deinit(gpa);
    try parsePerfettoEvents(gpa, perfetto_json, &events);

    const SliceEv = struct {
        pid: i64,
        tid: i64,
        ts: i64,
        end: i64,
    };
    var slices: std.ArrayListUnmanaged(SliceEv) = .empty;
    defer slices.deinit(gpa);

    for (events.items) |ev| {
        if (ev.ph != 'X') continue;
        try testing.expect(ev.dur_ns >= 0);
        try slices.append(gpa, .{ .pid = ev.pid, .tid = ev.tid, .ts = ev.ts_ns, .end = ev.ts_ns + ev.dur_ns });
    }

    std.mem.sort(SliceEv, slices.items, {}, struct {
        fn lt(_: void, a: SliceEv, b: SliceEv) bool {
            if (a.pid != b.pid) return a.pid < b.pid;
            if (a.tid != b.tid) return a.tid < b.tid;
            if (a.ts != b.ts) return a.ts < b.ts;
            return a.end > b.end;
        }
    }.lt);

    // Check every track via nesting stack: any partial spill is a hard failure.
    var stack: std.ArrayListUnmanaged(SliceEv) = .empty;
    defer stack.deinit(gpa);
    var cur_pid: i64 = -1;
    var cur_tid: i64 = -1;
    for (slices.items) |s| {
        if (s.pid != cur_pid or s.tid != cur_tid) {
            cur_pid = s.pid;
            cur_tid = s.tid;
            while (stack.items.len > 0) _ = stack.pop();
        }
        while (stack.items.len > 0 and stack.items[stack.items.len - 1].end <= s.ts) {
            _ = stack.pop();
        }
        if (stack.items.len > 0) {
            const top = stack.items[stack.items.len - 1];
            // Partial overlap iff `top.ts < s.ts < top.end < s.end` (or `s.end > top.end`).
            if (s.end > top.end) {
                return error.PerfettoPartialOverlapDetected;
            }
        }
        try stack.append(gpa, s);
    }
}

test "zero-duration waves and invalid t_start=0 records never leak sweep-line state" {
    const gpa = testing.allocator;
    var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer sess.deinit();

    const k = try sess.internName("tiny_k");
    const d0 = try sess.recordDispatch(.{ .name_id = k, .grid_x = 192, .wg_size_x = 64, .base_slot = 0, .wave_count = 3 });
    const ring = [_]trace.WaveRecord{
        // Zero-duration wave on CU0.
        .{ .dispatch_id = d0, .wg_id = 0, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 100, .t_end = 100 },
        // Corrupt/invalid record with t_start == 0 and t_end > 0: must be ignored completely.
        .{ .dispatch_id = d0, .wg_id = 1, .hw_id = makeHwId(2, 0, 0), .wave_in_wg = 0, .t_start = 0, .t_end = 500 },
        // Later normal wave on CU1.
        .{ .dispatch_id = d0, .wg_id = 2, .hw_id = makeHwId(1, 0, 0), .wave_in_wg = 0, .t_start = 500, .t_end = 600 },
    };
    _ = try sess.drainWaves(&ring);

    var summary = try sess.summarize(gpa);
    defer summary.deinit(gpa);
    try testing.expectEqual(@as(u64, 2), summary.total_waves);
    try testing.expectEqual(@as(u32, 2), summary.unique_cus);
    try testing.expectEqual(@as(u32, 1), summary.max_concurrent_waves);
    try testing.expectEqual(@as(u32, 1), summary.max_concurrent_cus);

    var pf_buf = std.Io.Writer.Allocating.init(gpa);
    defer pf_buf.deinit();
    try sess.writePerfettoJson(gpa, &pf_buf.writer, .{});
    try expectZeroPerfettoPartialOverlaps(gpa, pf_buf.written());

    var events: std.ArrayListUnmanaged(ParsedEvent) = .empty;
    defer events.deinit(gpa);
    try parsePerfettoEvents(gpa, pf_buf.written(), &events);
    var last_active_waves: i64 = -1;
    var last_active_cus: i64 = -1;
    for (events.items) |ev| {
        if (ev.ph != 'C') continue;
        try testing.expect(ev.has_value and ev.value >= 0);
        if (ev.is_active_waves) last_active_waves = ev.value;
        if (ev.is_active_cus) last_active_cus = ev.value;
    }
    try testing.expectEqual(@as(i64, 0), last_active_waves);
    try testing.expectEqual(@as(i64, 0), last_active_cus);

    // Also verify a trace containing ONLY a zero-duration wave reports peak 1 wave / 1 CU.
    var solo = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer solo.deinit();
    const ks = try solo.internName("solo_zero");
    const ds = try solo.recordDispatch(.{ .name_id = ks, .grid_x = 64, .wg_size_x = 64, .base_slot = 0, .wave_count = 1 });
    _ = try solo.drainWaves(&.{
        .{ .dispatch_id = ds, .wg_id = 0, .hw_id = makeHwId(4, 0, 0), .wave_in_wg = 0, .t_start = 100, .t_end = 100 },
    });
    var solo_sum = try solo.summarize(gpa);
    defer solo_sum.deinit(gpa);
    try testing.expectEqual(@as(u32, 1), solo_sum.max_concurrent_waves);
    try testing.expectEqual(@as(u32, 1), solo_sum.max_concurrent_cus);
    try testing.expectEqual(@as(u32, 1), solo_sum.unique_cus);
}

test "SE 2/3 compute units (globalCuId >= 64) are tracked without truncation" {
    const gpa = testing.allocator;
    var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer sess.deinit();

    const k = try sess.internName("high_se_k");
    const d0 = try sess.recordDispatch(.{ .name_id = k, .grid_x = 64, .wg_size_x = 64, .base_slot = 0, .wave_count = 1 });
    // se=2, sh=1, cu=7 => globalCuId = ((2 * 2 + 1) * 16) + 7 = 87.
    const hw_id = makeFullHwId(2, 1, 7, 2, 5);
    _ = try sess.drainWaves(&.{
        .{ .dispatch_id = d0, .wg_id = 0, .hw_id = hw_id, .wave_in_wg = 0, .t_start = 1000, .t_end = 2000 },
    });

    var summary = try sess.summarize(gpa);
    defer summary.deinit(gpa);
    try testing.expectEqual(@as(u32, 1), summary.unique_cus);
    try testing.expectEqual(@as(u32, 1), summary.max_concurrent_cus);
    try testing.expectEqual(@as(u32, 1), summary.kernels.items[0].unique_cus);

    var pf_buf = std.Io.Writer.Allocating.init(gpa);
    defer pf_buf.deinit();
    try sess.writePerfettoJson(gpa, &pf_buf.writer, .{});
    try testing.expect(std.mem.indexOf(u8, pf_buf.written(), "CU87 SIMD2 W5") != null);

    var events: std.ArrayListUnmanaged(ParsedEvent) = .empty;
    defer events.deinit(gpa);
    try parsePerfettoEvents(gpa, pf_buf.written(), &events);
    var max_active_cus: i64 = 0;
    for (events.items) |ev| {
        if (ev.ph != 'C') continue;
        if (ev.is_active_cus and ev.has_value and ev.value > max_active_cus) {
            max_active_cus = ev.value;
        }
    }
    try testing.expectEqual(@as(i64, 1), max_active_cus);
}

test "monotonic counter downsampling emits regular points including first and last timestamps" {
    const gpa = testing.allocator;
    var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer sess.deinit();

    const k = try sess.internName("paired_ts_k");
    const d0 = try sess.recordDispatch(.{ .name_id = k, .grid_x = 1408, .wg_size_x = 64, .base_slot = 0, .wave_count = 22 });

    // 11 pairs of waves starting & ending on identical timestamps -> 22 unique timestamps
    // with 2 sweep events per timestamp (always even index steps, total 44 events).
    // With max_counter_events = 5, stride = ceil(44/5) = 9 (odd!) which previously starved
    // modulo-based `i % stride == 0` sampling and skipped the first timestamp.
    var ring: [22]trace.WaveRecord = @splat(std.mem.zeroes(trace.WaveRecord));
    for (0..11) |p| {
        const t_s: u64 = 1000 + @as(u64, @intCast(p)) * 100;
        const t_e: u64 = t_s + 50;
        ring[p * 2] = .{ .dispatch_id = d0, .wg_id = @intCast(p * 2), .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = t_s, .t_end = t_e };
        ring[p * 2 + 1] = .{ .dispatch_id = d0, .wg_id = @intCast(p * 2 + 1), .hw_id = makeHwId(1, 0, 1), .wave_in_wg = 0, .t_start = t_s, .t_end = t_e };
    }
    _ = try sess.drainWaves(&ring);

    var pf_buf = std.Io.Writer.Allocating.init(gpa);
    defer pf_buf.deinit();
    try sess.writePerfettoJson(gpa, &pf_buf.writer, .{
        .emit_waves = false,
        .emit_flows = false,
        .max_counter_events = 5,
    });

    var events: std.ArrayListUnmanaged(ParsedEvent) = .empty;
    defer events.deinit(gpa);
    try parsePerfettoEvents(gpa, pf_buf.written(), &events);
    var wave_ts: std.ArrayListUnmanaged(i64) = .empty;
    defer wave_ts.deinit(gpa);
    var last_val: i64 = -1;
    for (events.items) |ev| {
        if (ev.ph != 'C') continue;
        if (ev.is_active_waves and ev.has_value) {
            try wave_ts.append(gpa, ev.ts_ns);
            last_val = ev.value;
        }
    }

    // Must emit regular samples (>= 5), including first (0 ns relative) and last (10500 ns relative, value 0).
    try testing.expect(wave_ts.items.len >= 5);
    try testing.expectEqual(@as(i64, 0), wave_ts.items[0]);
    try testing.expectEqual(@as(i64, 10_500), wave_ts.items[wave_ts.items.len - 1]);
    try testing.expectEqual(@as(i64, 0), last_val);
    for (1..wave_ts.items.len) |idx| {
        try testing.expect(wave_ts.items[idx] > wave_ts.items[idx - 1]);
    }
}

test "Perfetto JSON has zero partial overlaps for concurrent waves, same-slot jitter, parallel dispatches, and host spans" {
    const gpa = testing.allocator;
    var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer sess.deinit();

    const k_q = try sess.internName("proj_q");
    const k_k = try sess.internName("proj_k");
    const h_a = try sess.internName("host_a");
    const h_b = try sess.internName("host_b");
    const h_c = try sess.internName("host_c");
    const h_d = try sess.internName("host_d");

    // 3-way and 4-way partially overlapping host spans on the same lane must be sanitized
    // cleanly with monotonic starts (B=[200,400] clamps to [250,400], C=[210,300] clamps to
    // [250,300] nested inside B, D=[220,500] clamps to [400,500] disjoint after B).
    try sess.recordHostSpan(.{ .name_id = h_a, .lane_id = 0, .t_start_ns = 100, .t_end_ns = 250 });
    try sess.recordHostSpan(.{ .name_id = h_b, .lane_id = 0, .t_start_ns = 200, .t_end_ns = 400 });
    try sess.recordHostSpan(.{ .name_id = h_c, .lane_id = 0, .t_start_ns = 210, .t_end_ns = 300 });
    try sess.recordHostSpan(.{ .name_id = h_d, .lane_id = 0, .t_start_ns = 220, .t_end_ns = 500 });

    // Two concurrent non-barrier GPU dispatches overlapping in wall time:
    // d0 runs [1000..2000] ticks, d1 runs [1400..2600] ticks -> must pack onto GPU Queue 0 & 1!
    const d0 = try sess.recordDispatch(.{ .name_id = k_q, .grid_x = 128, .wg_size_x = 64, .base_slot = 0, .wave_count = 3, .t_enqueue_ns = 120, .t_submit_ns = 300 });
    const d1 = try sess.recordDispatch(.{ .name_id = k_k, .grid_x = 64, .wg_size_x = 64, .base_slot = 3, .wave_count = 1, .t_enqueue_ns = 140, .t_submit_ns = 300 });

    const ring = [_]trace.WaveRecord{
        // W0 and W5 executing concurrently on the exact same CU0 SIMD0!
        .{ .dispatch_id = d0, .wg_id = 0, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 1000, .t_end = 1800 },
        .{ .dispatch_id = d0, .wg_id = 1, .hw_id = makeHwId(0, 0, 5), .wave_in_wg = 0, .t_start = 1200, .t_end = 2000 },
        // Back-to-back wave on the EXACT same (CU0, SIMD0, W0) slot with a 1-tick quantization overlap!
        .{ .dispatch_id = d0, .wg_id = 2, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 1799, .t_end = 2000 },
        // Concurrent second dispatch wave overlapping d0 in time.
        .{ .dispatch_id = d1, .wg_id = 0, .hw_id = makeHwId(1, 0, 0), .wave_in_wg = 0, .t_start = 1400, .t_end = 2600 },
    };
    _ = try sess.drainWaves(&ring);

    var pf_buf = std.Io.Writer.Allocating.init(gpa);
    defer pf_buf.deinit();
    try sess.writePerfettoJson(gpa, &pf_buf.writer, .{});

    // Strict Perfetto zero partial-overlap invariant across ALL (pid, tid) tracks.
    try expectZeroPerfettoPartialOverlaps(gpa, pf_buf.written());

    // Verify per-wave-slot metadata and dual GPU Queue lanes were emitted.
    try testing.expect(std.mem.indexOf(u8, pf_buf.written(), "\"GPU Queue 0\"") != null);
    try testing.expect(std.mem.indexOf(u8, pf_buf.written(), "\"GPU Queue 1\"") != null);
    try testing.expect(std.mem.indexOf(u8, pf_buf.written(), "\"CU0 SIMD0 W0\"") != null);
    try testing.expect(std.mem.indexOf(u8, pf_buf.written(), "\"CU0 SIMD0 W5\"") != null);
}
