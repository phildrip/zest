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

    fn parseU64(self: *JsonCursor, src: []const u8) !u64 {
        const r = try self.parseNumberSlice(src);
        return std.fmt.parseInt(u64, src[r.start..r.end], 10);
    }

    fn parseFloat(self: *JsonCursor, src: []const u8) !f64 {
        const r = try self.parseNumberSlice(src);
        return std.fmt.parseFloat(f64, src[r.start..r.end]);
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

// ============================================================================
// Protobuf Wire Decoder & Perfetto Binary / Gzip / Diagnostics Tests
// ============================================================================

/// Pure Value protobuf wire cursor (Core Zest `-fzest`-safe: no borrowed slice fields).
const PbReader = struct {
    pos: usize = 0,

    fn readVarint(self: *PbReader, buf: []const u8) !u64 {
        var result: u64 = 0;
        var shift: u6 = 0;
        while (self.pos < buf.len) {
            const b = buf[self.pos];
            self.pos += 1;
            result |= (@as(u64, b & 0x7f) << shift);
            if ((b & 0x80) == 0) return result;
            if (shift >= 63) return error.InvalidVarint;
            shift += 7;
        }
        return error.UnexpectedEof;
    }

    fn readFixed64(self: *PbReader, buf: []const u8) !u64 {
        if (self.pos + 8 > buf.len) return error.UnexpectedEof;
        const val = std.mem.readInt(u64, buf[self.pos..][0..8], .little);
        self.pos += 8;
        return val;
    }

    fn readBytesRange(self: *PbReader, buf: []const u8) !struct { start: usize, end: usize } {
        const len = try self.readVarint(buf);
        const len_usize = std.math.cast(usize, len) orelse return error.InvalidLength;
        const start = self.pos;
        const end = start + len_usize;
        if (end > buf.len) return error.UnexpectedEof;
        self.pos = end;
        return .{ .start = start, .end = end };
    }

    fn skipField(self: *PbReader, buf: []const u8, wire_type: u3) !void {
        switch (wire_type) {
            0 => _ = try self.readVarint(buf),
            1 => {
                if (self.pos + 8 > buf.len) return error.UnexpectedEof;
                self.pos += 8;
            },
            2 => _ = try self.readBytesRange(buf),
            5 => {
                if (self.pos + 4 > buf.len) return error.UnexpectedEof;
                self.pos += 4;
            },
            else => return error.UnsupportedWireType,
        }
    }
};

const DecodedTrackDesc = struct {
    uuid: u64 = 0,
    parent_uuid: u64 = 0,
    has_counter: bool = false,
};

const DecodedTrackEvent = struct {
    event_type: u64 = 0,
    name_iid: u64 = 0,
    track_uuid: u64 = 0,
    counter_value: i64 = 0,
    has_counter_value: bool = false,
    flow_count: usize = 0,
    first_flow_id: u64 = 0,
    term_flow_count: usize = 0,
    first_term_flow_id: u64 = 0,
};

const DecodedStats = struct {
    packet_count: usize = 0,
    interned_packet_count: usize = 0,
    seq_cleared_count: usize = 0,
    seq_needs_state_count: usize = 0,
    slice_begin_count: usize = 0,
    slice_end_count: usize = 0,
    counter_event_count: usize = 0,
    flow_start_count: usize = 0,
    flow_term_count: usize = 0,
    wave_track_count: usize = 0,
    counter_track_count: usize = 0,
    has_host_track: bool = false,
    has_gpu_disp_track: bool = false,
};

fn decodeAndVerifyPerfettoProto(gpa: std.mem.Allocator, data: []const u8) !DecodedStats {
    var stats: DecodedStats = .{};
    var track_uuids: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer track_uuids.deinit(gpa);
    var interned_name_hashes: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer interned_name_hashes.deinit(gpa);
    var interned_iids: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer interned_iids.deinit(gpa);
    var last_track_ts: std.AutoHashMapUnmanaged(u64, u64) = .empty;
    defer last_track_ts.deinit(gpa);
    var started_flows: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer started_flows.deinit(gpa);
    var started_flow_list: std.ArrayListUnmanaged(u64) = .empty;
    defer started_flow_list.deinit(gpa);
    var terminated_flows: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer terminated_flows.deinit(gpa);

    var r = PbReader{};
    while (r.pos < data.len) {
        const tag = try r.readVarint(data);
        const field_num = tag >> 3;
        const wire_type: u3 = @truncate(tag);
        try testing.expectEqual(@as(u64, 1), field_num); // Trace.packet
        try testing.expectEqual(@as(u3, 2), wire_type);

        const pkt_r = try r.readBytesRange(data);
        const pkt_bytes = data[pkt_r.start..pkt_r.end];
        stats.packet_count += 1;

        var pr = PbReader{};
        var ts: u64 = 0;
        var has_ts = false;
        var seq_id: u64 = 0;
        var seq_flags: u64 = 0;
        var has_interned = false;
        var has_track_event = false;
        var te: DecodedTrackEvent = .{};

        while (pr.pos < pkt_bytes.len) {
            const ptag = try pr.readVarint(pkt_bytes);
            const pfield = ptag >> 3;
            const pwt: u3 = @truncate(ptag);
            switch (pfield) {
                8 => {
                    try testing.expectEqual(@as(u3, 0), pwt);
                    ts = try pr.readVarint(pkt_bytes);
                    has_ts = true;
                },
                10 => {
                    try testing.expectEqual(@as(u3, 0), pwt);
                    seq_id = try pr.readVarint(pkt_bytes);
                },
                11 => {
                    try testing.expectEqual(@as(u3, 2), pwt);
                    has_track_event = true;
                    const te_r = try pr.readBytesRange(pkt_bytes);
                    const te_bytes = pkt_bytes[te_r.start..te_r.end];
                    var tr = PbReader{};
                    while (tr.pos < te_bytes.len) {
                        const ttag = try tr.readVarint(te_bytes);
                        const tfield = ttag >> 3;
                        const twt: u3 = @truncate(ttag);
                        switch (tfield) {
                            9 => {
                                try testing.expectEqual(@as(u3, 0), twt);
                                te.event_type = try tr.readVarint(te_bytes);
                            },
                            10 => {
                                try testing.expectEqual(@as(u3, 0), twt);
                                te.name_iid = try tr.readVarint(te_bytes);
                            },
                            11 => {
                                try testing.expectEqual(@as(u3, 0), twt);
                                te.track_uuid = try tr.readVarint(te_bytes);
                            },
                            30 => {
                                try testing.expectEqual(@as(u3, 0), twt);
                                te.counter_value = @bitCast(try tr.readVarint(te_bytes));
                                te.has_counter_value = true;
                            },
                            47 => {
                                // TrackEvent.flow_ids is fixed64 (wire type 1, 8-byte LE).
                                try testing.expectEqual(@as(u3, 1), twt);
                                const fid = try tr.readFixed64(te_bytes);
                                if (te.flow_count == 0) te.first_flow_id = fid;
                                te.flow_count += 1;
                                try started_flows.put(gpa, fid, {});
                                try started_flow_list.append(gpa, fid);
                            },
                            48 => {
                                // TrackEvent.terminating_flow_ids is fixed64 (wire type 1, 8-byte LE).
                                try testing.expectEqual(@as(u3, 1), twt);
                                const fid = try tr.readFixed64(te_bytes);
                                if (te.term_flow_count == 0) te.first_term_flow_id = fid;
                                te.term_flow_count += 1;
                                try terminated_flows.put(gpa, fid, {});
                            },
                            else => try tr.skipField(te_bytes, twt),
                        }
                    }
                },
                12 => {
                    try testing.expectEqual(@as(u3, 2), pwt);
                    has_interned = true;
                    const id_r = try pr.readBytesRange(pkt_bytes);
                    const id_bytes = pkt_bytes[id_r.start..id_r.end];
                    var ir = PbReader{};
                    while (ir.pos < id_bytes.len) {
                        const itag = try ir.readVarint(id_bytes);
                        const ifield = itag >> 3;
                        const iwt: u3 = @truncate(itag);
                        if (ifield == 2) {
                            try testing.expectEqual(@as(u3, 2), iwt);
                            const en_r = try ir.readBytesRange(id_bytes);
                            const en_bytes = id_bytes[en_r.start..en_r.end];
                            var er = PbReader{};
                            var en_iid: u64 = 0;
                            var en_nr: StrRange = .{};
                            while (er.pos < en_bytes.len) {
                                const etag = try er.readVarint(en_bytes);
                                const efield = etag >> 3;
                                const ewt: u3 = @truncate(etag);
                                switch (efield) {
                                    1 => {
                                        try testing.expectEqual(@as(u3, 0), ewt);
                                        en_iid = try er.readVarint(en_bytes);
                                    },
                                    2 => {
                                        try testing.expectEqual(@as(u3, 2), ewt);
                                        const nr = try er.readBytesRange(en_bytes);
                                        en_nr = .{ .start = nr.start, .end = nr.end };
                                    },
                                    else => try er.skipField(en_bytes, ewt),
                                }
                            }
                            const en_name = en_bytes[en_nr.start..en_nr.end];
                            try testing.expect(en_iid >= 1);
                            try testing.expect(en_name.len > 0);
                            const name_hash = std.hash.Wyhash.hash(0, en_name);
                            try testing.expect(!interned_iids.contains(en_iid));
                            try testing.expect(!interned_name_hashes.contains(name_hash));
                            try interned_iids.put(gpa, en_iid, {});
                            try interned_name_hashes.put(gpa, name_hash, {});
                        } else {
                            try ir.skipField(id_bytes, iwt);
                        }
                    }
                },
                13 => {
                    try testing.expectEqual(@as(u3, 0), pwt);
                    seq_flags = try pr.readVarint(pkt_bytes);
                },
                60 => {
                    try testing.expectEqual(@as(u3, 2), pwt);
                    const td_r = try pr.readBytesRange(pkt_bytes);
                    const td_bytes = pkt_bytes[td_r.start..td_r.end];
                    var dr = PbReader{};
                    var td: DecodedTrackDesc = .{};
                    var td_nr: StrRange = .{};
                    while (dr.pos < td_bytes.len) {
                        const dtag = try dr.readVarint(td_bytes);
                        const dfield = dtag >> 3;
                        const dwt: u3 = @truncate(dtag);
                        switch (dfield) {
                            1 => {
                                try testing.expectEqual(@as(u3, 0), dwt);
                                td.uuid = try dr.readVarint(td_bytes);
                            },
                            2 => {
                                try testing.expectEqual(@as(u3, 2), dwt);
                                const tnr = try dr.readBytesRange(td_bytes);
                                td_nr = .{ .start = tnr.start, .end = tnr.end };
                            },
                            5 => {
                                try testing.expectEqual(@as(u3, 0), dwt);
                                td.parent_uuid = try dr.readVarint(td_bytes);
                            },
                            8 => {
                                try testing.expectEqual(@as(u3, 2), dwt);
                                _ = try dr.readBytesRange(td_bytes);
                                td.has_counter = true;
                            },
                            else => try dr.skipField(td_bytes, dwt),
                        }
                    }
                    const td_name = td_bytes[td_nr.start..td_nr.end];
                    try testing.expect(td.uuid != 0);
                    try testing.expect(td_name.len > 0);
                    try testing.expect(!track_uuids.contains(td.uuid));
                    try track_uuids.put(gpa, td.uuid, {});
                    if (std.mem.eql(u8, td_name, "Host")) stats.has_host_track = true;
                    if (std.mem.eql(u8, td_name, "GPU Dispatches")) stats.has_gpu_disp_track = true;
                    if (std.mem.startsWith(u8, td_name, "CU")) stats.wave_track_count += 1;
                    if (td.has_counter) stats.counter_track_count += 1;
                },
                else => try pr.skipField(pkt_bytes, pwt),
            }
        }

        try testing.expectEqual(@as(u64, 1), seq_id);
        if (has_interned) {
            stats.interned_packet_count += 1;
            try testing.expectEqual(@as(u64, 1), seq_flags);
        }
        if (seq_flags == 1) stats.seq_cleared_count += 1;
        if (seq_flags == 2) stats.seq_needs_state_count += 1;

        if (has_track_event) {
            try testing.expect(has_ts);
            try testing.expect(te.track_uuid != 0);
            try testing.expect(track_uuids.contains(te.track_uuid));
            if (last_track_ts.get(te.track_uuid)) |prev_ts| {
                try testing.expect(ts >= prev_ts);
            }
            try last_track_ts.put(gpa, te.track_uuid, ts);

            switch (te.event_type) {
                1 => {
                    stats.slice_begin_count += 1;
                    try testing.expect(te.name_iid >= 1);
                    try testing.expect(interned_iids.contains(te.name_iid));
                    try testing.expectEqual(@as(u64, 2), seq_flags);
                    if (te.flow_count > 0) stats.flow_start_count += 1;
                    if (te.term_flow_count > 0) stats.flow_term_count += 1;
                },
                2 => stats.slice_end_count += 1,
                4 => {
                    stats.counter_event_count += 1;
                    try testing.expect(te.has_counter_value);
                },
                else => return error.UnexpectedTrackEventType,
            }
        }
    }
    try testing.expectEqual(started_flows.count(), terminated_flows.count());
    for (started_flow_list.items) |fk| {
        try testing.expect(terminated_flows.contains(fk));
    }
    return stats;
}

test "writePerfettoProto and writePerfettoProtoGz encode valid Perfetto protobuf and round-trip RFC 1952 gzip" {
    const gpa = testing.allocator;
    var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer sess.deinit();

    const k_gemv = try sess.internName("gemma4_q4_gemv");
    const k_norm = try sess.internName("gemma4_rmsnorm");
    const h_embed = try sess.internName("embed_reconstruct");

    try sess.recordHostSpan(.{
        .name_id = h_embed,
        .lane_id = 0,
        .bytes = 4096,
        .t_start_ns = 100,
        .t_end_ns = 250,
    });

    const d0 = try sess.recordDispatch(.{
        .name_id = k_gemv,
        .grid_x = 128,
        .wg_size_x = 64,
        .base_slot = 0,
        .wave_count = 2,
        .bytes_moved = 1_000_000,
        .t_enqueue_ns = 300,
        .t_submit_ns = 500,
    });
    const d1 = try sess.recordDispatch(.{
        .name_id = k_norm,
        .grid_x = 64,
        .wg_size_x = 64,
        .base_slot = 2,
        .wave_count = 1,
        .bytes_moved = 20_000,
        .t_enqueue_ns = 600,
        .t_submit_ns = 750,
    });

    const ring = [_]trace.WaveRecord{
        .{ .dispatch_id = d0, .wg_id = 0, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 1000, .t_end = 2000 },
        .{ .dispatch_id = d0, .wg_id = 1, .hw_id = makeHwId(1, 0, 1), .wave_in_wg = 0, .t_start = 1000, .t_end = 1500 },
        .{ .dispatch_id = d1, .wg_id = 0, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 2500, .t_end = 3000 },
    };
    _ = try sess.drainWaves(&ring);

    // Full .pftrace export
    var pb_buf = std.Io.Writer.Allocating.init(gpa);
    defer pb_buf.deinit();
    try sess.writePerfettoProto(gpa, &pb_buf.writer, .{});
    const stats = try decodeAndVerifyPerfettoProto(gpa, pb_buf.written());
    try testing.expectEqual(@as(usize, 1), stats.interned_packet_count);
    try testing.expect(stats.seq_cleared_count == 1);
    try testing.expect(stats.has_host_track);
    try testing.expect(stats.has_gpu_disp_track);
    try testing.expectEqual(@as(usize, 2), stats.wave_track_count); // (CU0,SIMD0,W0) & (CU1,SIMD0,W1)
    try testing.expectEqual(@as(usize, 2), stats.counter_track_count); // Active Waves & Active CUs
    try testing.expect(stats.slice_begin_count == stats.slice_end_count);
    try testing.expectEqual(@as(usize, 2), stats.flow_start_count); // 2 Host Enqueue
    try testing.expectEqual(@as(usize, 2), stats.flow_term_count); // 2 GPU Dispatches
    try testing.expect(stats.counter_event_count > 0);

    // Dispatch-only .pftrace export omits wave tracks/slices and shrinks output
    var pb_disp_buf = std.Io.Writer.Allocating.init(gpa);
    defer pb_disp_buf.deinit();
    try sess.writePerfettoProto(gpa, &pb_disp_buf.writer, .{ .dispatch_only = true });
    const disp_stats = try decodeAndVerifyPerfettoProto(gpa, pb_disp_buf.written());
    try testing.expectEqual(@as(usize, 0), disp_stats.wave_track_count);
    try testing.expectEqual(@as(usize, 0), disp_stats.counter_track_count);
    try testing.expectEqual(@as(usize, 0), disp_stats.counter_event_count);
    try testing.expect(disp_stats.slice_begin_count == disp_stats.slice_end_count);
    try testing.expect(pb_disp_buf.written().len < pb_buf.written().len);

    // .pftrace.gz RFC 1952 gzip export & round-trip via std.compress.flate.Decompress(.gzip)
    var gz_buf = std.Io.Writer.Allocating.init(gpa);
    defer gz_buf.deinit();
    try sess.writePerfettoProtoGz(gpa, &gz_buf.writer, .{});
    const gz_bytes = gz_buf.written();
    try testing.expect(gz_bytes.len >= 18);
    try testing.expectEqual(@as(u8, 0x1f), gz_bytes[0]);
    try testing.expectEqual(@as(u8, 0x8b), gz_bytes[1]);

    // Verify ISIZE trailer matches uncompressed byte length mod 2^32.
    const isize_trailer = std.mem.readInt(u32, gz_bytes[gz_bytes.len - 4 ..][0..4], .little);
    try testing.expectEqual(@as(u32, @truncate(pb_buf.written().len)), isize_trailer);

    // Decompress with std.compress.flate.Decompress(.gzip) and assert byte-for-byte parity.
    var gz_reader = std.Io.Reader.fixed(gz_bytes);
    var decomp_win_list: std.ArrayListUnmanaged(u8) = .empty;
    defer decomp_win_list.deinit(gpa);
    try decomp_win_list.appendNTimes(gpa, 0, std.compress.flate.max_window_len);
    var decomp = std.compress.flate.Decompress.init(&gz_reader, .gzip, decomp_win_list.items);
    var out_buf = std.Io.Writer.Allocating.init(gpa);
    defer out_buf.deinit();
    _ = try decomp.reader.streamRemaining(&out_buf.writer);
    try testing.expectEqualSlices(u8, pb_buf.written(), out_buf.written());
}

test "TraceOptions dispatch_only skips wave draining and allocation" {
    const gpa = testing.allocator;
    var sess = trace.TraceSession.initWithOptions(
        gpa,
        trace.ClockCalib.measureOrDefault(100_000_000),
        .{ .dispatch_only = true },
    );
    defer sess.deinit();

    try sess.reserve(4, 2, 1024);
    try testing.expectEqual(@as(usize, 0), sess.waves.capacity);

    const k = try sess.internName("matmul_q4");
    const d0 = try sess.recordDispatch(.{
        .name_id = k,
        .grid_x = 64,
        .wg_size_x = 64,
        .base_slot = 0,
        .wave_count = 1,
        .t_enqueue_ns = 100,
        .t_submit_ns = 500,
    });
    const ring = [_]trace.WaveRecord{
        .{ .dispatch_id = d0, .wg_id = 0, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 1000, .t_end = 2000 },
    };
    const drained = try sess.drainWaves(&ring);
    try testing.expectEqual(@as(usize, 0), drained);
    try testing.expectEqual(@as(usize, 0), sess.waves.items.len);

    var pb_buf = std.Io.Writer.Allocating.init(gpa);
    defer pb_buf.deinit();
    try sess.writePerfettoProto(gpa, &pb_buf.writer, .{});
    const stats = try decodeAndVerifyPerfettoProto(gpa, pb_buf.written());
    try testing.expectEqual(@as(usize, 0), stats.wave_track_count);
    try testing.expectEqual(@as(usize, 2), stats.slice_begin_count); // Host Enqueue + GPU Dispatch
}

const StrRange = struct {
    start: usize = 0,
    end: usize = 0,
};

const DiagBubble = struct {
    prev_kernel: StrRange = .{},
    next_kernel: StrRange = .{},
    gap_ns: u64 = 0,
};

const DiagStraggler = struct {
    kernel: StrRange = .{},
    dispatch_id: u32 = 0,
    median_ns: u64 = 0,
    max_ns: u64 = 0,
    skew_ratio: f64 = 0.0,
};

const ParsedDiagnostics = struct {
    total_dispatches: u32 = 0,
    total_waves: u64 = 0,
    gpu_busy_ns: u64 = 0,
    gpu_bubble_ns: u64 = 0,
    utilization_pct: f64 = 0.0,
    zero_cu_pct: f64 = 0.0,
    one_cu_pct: f64 = 0.0,
    mid_cu_pct: f64 = 0.0,
    full_cu_pct: f64 = 0.0,
    bubbles: std.ArrayListUnmanaged(DiagBubble) = .empty,
    stragglers: std.ArrayListUnmanaged(DiagStraggler) = .empty,

    fn deinit(self: ParsedDiagnostics, gpa: std.mem.Allocator) void {
        var s = self;
        s.bubbles.deinit(gpa);
        s.stragglers.deinit(gpa);
    }
};

fn unescapeJsonRange(gpa: std.mem.Allocator, src: []const u8, r: StrRange, out: *std.ArrayListUnmanaged(u8)) !void {
    const raw = src[r.start..r.end];
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        if (raw[i] != '\\') {
            try out.append(gpa, raw[i]);
            continue;
        }
        i += 1;
        if (i >= raw.len) return error.InvalidJson;
        switch (raw[i]) {
            '"', '\\', '/' => try out.append(gpa, raw[i]),
            'n' => try out.append(gpa, '\n'),
            'r' => try out.append(gpa, '\r'),
            't' => try out.append(gpa, '\t'),
            'b' => try out.append(gpa, 0x08),
            'f' => try out.append(gpa, 0x0c),
            'u' => {
                if (i + 4 >= raw.len) return error.InvalidJson;
                const cp = try std.fmt.parseInt(u21, raw[i + 1 .. i + 5], 16);
                var utf8_buf: [4]u8 = @splat(0);
                const n = try std.unicode.utf8Encode(cp, &utf8_buf);
                try out.appendSlice(gpa, utf8_buf[0..n]);
                i += 4;
            },
            else => return error.InvalidJson,
        }
    }
}

fn parseDiagnosticsJson(gpa: std.mem.Allocator, src: []const u8, out: *ParsedDiagnostics) !void {
    var cur: JsonCursor = .{};
    try cur.expectByte(src, '{');
    cur.skipWs(src);
    if (cur.pos < src.len and src[cur.pos] == '}') {
        cur.pos += 1;
        return;
    }

    while (true) {
        const kr = try cur.parseStringRange(src);
        const key = src[kr.start..kr.end];
        try cur.expectByte(src, ':');

        if (std.mem.eql(u8, key, "total_dispatches")) {
            out.total_dispatches = @intCast(try cur.parseU64(src));
        } else if (std.mem.eql(u8, key, "total_waves")) {
            out.total_waves = try cur.parseU64(src);
        } else if (std.mem.eql(u8, key, "gpu_busy_ns")) {
            out.gpu_busy_ns = try cur.parseU64(src);
        } else if (std.mem.eql(u8, key, "gpu_bubble_ns")) {
            out.gpu_bubble_ns = try cur.parseU64(src);
        } else if (std.mem.eql(u8, key, "utilization_pct")) {
            out.utilization_pct = try cur.parseFloat(src);
        } else if (std.mem.eql(u8, key, "cu_utilization_histogram")) {
            try cur.expectByte(src, '{');
            cur.skipWs(src);
            if (cur.pos < src.len and src[cur.pos] == '}') {
                cur.pos += 1;
            } else {
                while (true) {
                    const hkr = try cur.parseStringRange(src);
                    const hkey = src[hkr.start..hkr.end];
                    try cur.expectByte(src, ':');
                    if (std.mem.eql(u8, hkey, "zero_cu_pct")) {
                        out.zero_cu_pct = try cur.parseFloat(src);
                    } else if (std.mem.eql(u8, hkey, "one_cu_pct")) {
                        out.one_cu_pct = try cur.parseFloat(src);
                    } else if (std.mem.eql(u8, hkey, "mid_cu_pct")) {
                        out.mid_cu_pct = try cur.parseFloat(src);
                    } else if (std.mem.eql(u8, hkey, "full_cu_pct")) {
                        out.full_cu_pct = try cur.parseFloat(src);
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
            }
        } else if (std.mem.eql(u8, key, "top_bubbles")) {
            try cur.expectByte(src, '[');
            cur.skipWs(src);
            if (cur.pos < src.len and src[cur.pos] == ']') {
                cur.pos += 1;
            } else {
                while (true) {
                    try cur.expectByte(src, '{');
                    var b: DiagBubble = .{};
                    cur.skipWs(src);
                    if (cur.pos < src.len and src[cur.pos] == '}') {
                        cur.pos += 1;
                    } else {
                        while (true) {
                            const bkr = try cur.parseStringRange(src);
                            const bkey = src[bkr.start..bkr.end];
                            try cur.expectByte(src, ':');
                            if (std.mem.eql(u8, bkey, "prev_kernel")) {
                                const sr = try cur.parseStringRange(src);
                                b.prev_kernel = .{ .start = sr.start, .end = sr.end };
                            } else if (std.mem.eql(u8, bkey, "next_kernel")) {
                                const sr = try cur.parseStringRange(src);
                                b.next_kernel = .{ .start = sr.start, .end = sr.end };
                            } else if (std.mem.eql(u8, bkey, "gap_ns")) {
                                b.gap_ns = try cur.parseU64(src);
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
                    }
                    try out.bubbles.append(gpa, b);
                    cur.skipWs(src);
                    if (cur.pos < src.len and src[cur.pos] == ',') {
                        cur.pos += 1;
                        continue;
                    }
                    try cur.expectByte(src, ']');
                    break;
                }
            }
        } else if (std.mem.eql(u8, key, "top_stragglers")) {
            try cur.expectByte(src, '[');
            cur.skipWs(src);
            if (cur.pos < src.len and src[cur.pos] == ']') {
                cur.pos += 1;
            } else {
                while (true) {
                    try cur.expectByte(src, '{');
                    var st: DiagStraggler = .{};
                    cur.skipWs(src);
                    if (cur.pos < src.len and src[cur.pos] == '}') {
                        cur.pos += 1;
                    } else {
                        while (true) {
                            const skr = try cur.parseStringRange(src);
                            const skey = src[skr.start..skr.end];
                            try cur.expectByte(src, ':');
                            if (std.mem.eql(u8, skey, "kernel")) {
                                const sr = try cur.parseStringRange(src);
                                st.kernel = .{ .start = sr.start, .end = sr.end };
                            } else if (std.mem.eql(u8, skey, "dispatch_id")) {
                                st.dispatch_id = @intCast(try cur.parseU64(src));
                            } else if (std.mem.eql(u8, skey, "median_ns")) {
                                st.median_ns = try cur.parseU64(src);
                            } else if (std.mem.eql(u8, skey, "max_ns")) {
                                st.max_ns = try cur.parseU64(src);
                            } else if (std.mem.eql(u8, skey, "skew_ratio")) {
                                st.skew_ratio = try cur.parseFloat(src);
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
                    }
                    try out.stragglers.append(gpa, st);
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
    if (cur.pos != src.len) return error.InvalidJson;
}

test "writeDiagnosticsJson produces compact agent-friendly JSON with exact metrics" {
    const gpa = testing.allocator;
    var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer sess.deinit();

    const k_gemv = try sess.internName("gemv_straggler");
    const k_norm = try sess.internName("rmsnorm");

    // Dispatch 0: 3 waves at 1000..1500, 1000..1500, 1000..2000 ticks (5us, 5us, 10us) -> median=5000ns, max=10000ns, skew=2.0
    // CUs: 0, 1, 2 -> 3 active CUs during [1000..1500] (5us), 1 active CU during [1500..2000] (5us)
    const d0 = try sess.recordDispatch(.{
        .name_id = k_gemv,
        .grid_x = 192,
        .wg_size_x = 64,
        .base_slot = 0,
        .wave_count = 3,
    });
    // Bubble: [2000..2500] ticks = 5000 ns (0 active CUs)
    // Dispatch 1: 1 wave at [2500..3000] ticks = 5000 ns on CU0 (1 active CU)
    const d1 = try sess.recordDispatch(.{
        .name_id = k_norm,
        .grid_x = 64,
        .wg_size_x = 64,
        .base_slot = 3,
        .wave_count = 1,
    });

    const ring = [_]trace.WaveRecord{
        .{ .dispatch_id = d0, .wg_id = 0, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 1000, .t_end = 1500 },
        .{ .dispatch_id = d0, .wg_id = 1, .hw_id = makeHwId(1, 0, 0), .wave_in_wg = 0, .t_start = 1000, .t_end = 1500 },
        .{ .dispatch_id = d0, .wg_id = 2, .hw_id = makeHwId(2, 0, 0), .wave_in_wg = 0, .t_start = 1000, .t_end = 2000 },
        .{ .dispatch_id = d1, .wg_id = 0, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 2500, .t_end = 3000 },
    };
    _ = try sess.drainWaves(&ring);

    var diag_buf = std.Io.Writer.Allocating.init(gpa);
    defer diag_buf.deinit();
    try sess.writeDiagnosticsJson(gpa, &diag_buf.writer, .{ .top_n = 4, .total_cus = 8 });
    const diag_json = diag_buf.written();
    try testing.expect(diag_json.len < 15 * 1024);

    var v: ParsedDiagnostics = .{};
    defer v.deinit(gpa);
    try parseDiagnosticsJson(gpa, diag_json, &v);

    // Total span: 20_000 ns (10us..30us). Busy: 15_000 ns, Bubble: 5_000 ns, Util: 75%.
    try testing.expectEqual(@as(u32, 2), v.total_dispatches);
    try testing.expectEqual(@as(u64, 4), v.total_waves);
    try testing.expectEqual(@as(u64, 15_000), v.gpu_busy_ns);
    try testing.expectEqual(@as(u64, 5_000), v.gpu_bubble_ns);
    try testing.expectApproxEqAbs(@as(f64, 75.0), v.utilization_pct, 0.01);

    // Histogram: zero=5us(25%), one=5us+5us=10us(50%), mid=5us(25%, 3 CUs < 8), full=0%.
    try testing.expectApproxEqAbs(@as(f64, 25.0), v.zero_cu_pct, 0.01);
    try testing.expectApproxEqAbs(@as(f64, 50.0), v.one_cu_pct, 0.01);
    try testing.expectApproxEqAbs(@as(f64, 25.0), v.mid_cu_pct, 0.01);
    try testing.expectApproxEqAbs(@as(f64, 0.0), v.full_cu_pct, 0.01);

    try testing.expectEqual(@as(usize, 1), v.bubbles.items.len);
    try testing.expectEqualStrings("gemv_straggler", diag_json[v.bubbles.items[0].prev_kernel.start..v.bubbles.items[0].prev_kernel.end]);
    try testing.expectEqualStrings("rmsnorm", diag_json[v.bubbles.items[0].next_kernel.start..v.bubbles.items[0].next_kernel.end]);
    try testing.expectEqual(@as(u64, 5_000), v.bubbles.items[0].gap_ns);

    try testing.expect(v.stragglers.items.len >= 1);
    try testing.expectEqualStrings("gemv_straggler", diag_json[v.stragglers.items[0].kernel.start..v.stragglers.items[0].kernel.end]);
    try testing.expectEqual(@as(u32, 0), v.stragglers.items[0].dispatch_id);
    try testing.expectEqual(@as(u64, 5_000), v.stragglers.items[0].median_ns);
    try testing.expectEqual(@as(u64, 10_000), v.stragglers.items[0].max_ns);
    try testing.expectApproxEqAbs(@as(f64, 2.0), v.stragglers.items[0].skew_ratio, 0.01);
}

test "empty TraceSession and multi-wave wire size comparison (JSON vs .pftrace vs .pftrace.gz)" {
    const gpa = testing.allocator;

    // 1. Empty session edge case
    var empty_sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer empty_sess.deinit();

    var empty_pb = std.Io.Writer.Allocating.init(gpa);
    defer empty_pb.deinit();
    try empty_sess.writePerfettoProto(gpa, &empty_pb.writer, .{});
    const empty_stats = try decodeAndVerifyPerfettoProto(gpa, empty_pb.written());
    try testing.expectEqual(@as(usize, 2), empty_stats.packet_count);
    try testing.expectEqual(@as(usize, 0), empty_stats.interned_packet_count);

    var empty_gz = std.Io.Writer.Allocating.init(gpa);
    defer empty_gz.deinit();
    try empty_sess.writePerfettoProtoGz(gpa, &empty_gz.writer, .{});
    try testing.expect(empty_gz.written().len >= 18);

    var empty_diag = std.Io.Writer.Allocating.init(gpa);
    defer empty_diag.deinit();
    try empty_sess.writeDiagnosticsJson(gpa, &empty_diag.writer, .{});
    try testing.expect(std.mem.indexOf(u8, empty_diag.written(), "\"total_dispatches\": 0") != null);

    // 2. Multi-wave session wire-size comparison (8 dispatches, 200 waves)
    var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
    defer sess.deinit();
    const k_q = try sess.internName("gemma4_attention_qkv_proj");
    const k_m = try sess.internName("gemma4_moe_router_gate");

    var t: u64 = 1000;
    for (0..8) |di| {
        const nid = if (di % 2 == 0) k_q else k_m;
        const d_id = try sess.recordDispatch(.{
            .name_id = nid,
            .grid_x = 1600,
            .wg_size_x = 64,
            .base_slot = @intCast(di * 25),
            .wave_count = 25,
            .bytes_moved = 512_000,
            .t_enqueue_ns = t * 10,
            .t_submit_ns = t * 10 + 200,
        });
        var ring: [25]trace.WaveRecord = @splat(.{ .dispatch_id = 0, .wg_id = 0, .hw_id = 0, .wave_in_wg = 0, .t_start = 0, .t_end = 0 });
        for (0..25) |wi| {
            ring[wi] = .{
                .dispatch_id = d_id,
                .wg_id = @intCast(wi),
                .hw_id = makeHwId(@intCast(wi % 8), @intCast((wi / 8) % 4), @intCast(wi % 10)),
                .wave_in_wg = 0,
                .t_start = t + wi * 5,
                .t_end = t + wi * 5 + 40,
            };
        }
        _ = try sess.drainWaves(&ring);
        t += 200;
    }

    var json_buf = std.Io.Writer.Allocating.init(gpa);
    defer json_buf.deinit();
    try sess.writePerfettoJson(gpa, &json_buf.writer, .{});

    var pb_buf = std.Io.Writer.Allocating.init(gpa);
    defer pb_buf.deinit();
    try sess.writePerfettoProto(gpa, &pb_buf.writer, .{});

    var gz_buf = std.Io.Writer.Allocating.init(gpa);
    defer gz_buf.deinit();
    try sess.writePerfettoProtoGz(gpa, &gz_buf.writer, .{});

    try testing.expect(pb_buf.written().len < json_buf.written().len);
    try testing.expect(gz_buf.written().len < pb_buf.written().len);
    const stats = try decodeAndVerifyPerfettoProto(gpa, pb_buf.written());
    try testing.expect(stats.wave_track_count > 0);
    try testing.expectEqual(@as(usize, 1), stats.interned_packet_count);

    // Empty-session .pftrace.gz round-trip via std.compress.flate.Decompress(.gzip)
    {
        var gz_reader = std.Io.Reader.fixed(empty_gz.written());
        var win_list: std.ArrayListUnmanaged(u8) = .empty;
        defer win_list.deinit(gpa);
        try win_list.appendNTimes(gpa, 0, std.compress.flate.max_window_len);
        var decomp = std.compress.flate.Decompress.init(&gz_reader, .gzip, win_list.items);
        var out_buf = std.Io.Writer.Allocating.init(gpa);
        defer out_buf.deinit();
        _ = try decomp.reader.streamRemaining(&out_buf.writer);
        try testing.expectEqualSlices(u8, empty_pb.written(), out_buf.written());
    }
}

test "regression: UUID namespace partitioning, <unknown> dedup, dispatch_only wave bounds, >65KB gzip, zero-dur histogram, JSON escaping" {
    const gpa = testing.allocator;

    // 1. UUID namespace collision (lane_id = 0x1000_0000), pre-interned "<unknown>", out-of-bounds name_id,
    //    and dispatch_only=true preserving true GPU wave bounds.
    {
        var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
        defer sess.deinit();

        _ = try sess.internName("<unknown>");
        const k_ok = try sess.internName("k\"quoted\\slash\nctrl\x07");

        // Host span with lane_id = 0x1000_0000 and out-of-bounds name_id = 999
        try sess.recordHostSpan(.{ .name_id = 999, .lane_id = 0x1000_0000, .t_start_ns = 10, .t_end_ns = 50 });
        const d0 = try sess.recordDispatch(.{
            .name_id = k_ok,
            .grid_x = 64,
            .wg_size_x = 64,
            .base_slot = 0,
            .wave_count = 1,
            .t_enqueue_ns = 100,
            .t_submit_ns = 200,
        });
        const ring = [_]trace.WaveRecord{
            .{ .dispatch_id = d0, .wg_id = 0, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 1000, .t_end = 2000 },
        };
        _ = try sess.drainWaves(&ring);

        var pb_buf = std.Io.Writer.Allocating.init(gpa);
        defer pb_buf.deinit();
        try sess.writePerfettoProto(gpa, &pb_buf.writer, .{ .dispatch_only = true });
        const stats = try decodeAndVerifyPerfettoProto(gpa, pb_buf.written());
        try testing.expectEqual(@as(usize, 0), stats.wave_track_count);
        try testing.expectEqual(@as(usize, 1), stats.flow_start_count);
        try testing.expectEqual(@as(usize, 1), stats.flow_term_count);

        // Verify JSON escaping in writeDiagnosticsJson
        var diag_buf = std.Io.Writer.Allocating.init(gpa);
        defer diag_buf.deinit();
        try sess.writeDiagnosticsJson(gpa, &diag_buf.writer, .{});
        var parsed: ParsedDiagnostics = .{};
        defer parsed.deinit(gpa);
        try parseDiagnosticsJson(gpa, diag_buf.written(), &parsed);
        try testing.expect(parsed.stragglers.items.len >= 1);
        var decoded_k_buf: std.ArrayListUnmanaged(u8) = .empty;
        defer decoded_k_buf.deinit(gpa);
        try unescapeJsonRange(gpa, diag_buf.written(), parsed.stragglers.items[0].kernel, &decoded_k_buf);
        try testing.expectEqualStrings("k\"quoted\\slash\nctrl\x07", decoded_k_buf.items);
    }

    // 2. Leading & trailing zero-duration waves: CU utilization histogram must still sum to 100.0%.
    {
        var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
        defer sess.deinit();
        const k = try sess.internName("zero_dur_test");
        const d0 = try sess.recordDispatch(.{ .name_id = k, .grid_x = 192, .wg_size_x = 64, .base_slot = 0, .wave_count = 3 });
        const ring = [_]trace.WaveRecord{
            .{ .dispatch_id = d0, .wg_id = 0, .hw_id = makeHwId(0, 0, 0), .wave_in_wg = 0, .t_start = 1000, .t_end = 1000 }, // leading zero-dur
            .{ .dispatch_id = d0, .wg_id = 1, .hw_id = makeHwId(1, 0, 0), .wave_in_wg = 0, .t_start = 1500, .t_end = 2500 }, // 10us active
            .{ .dispatch_id = d0, .wg_id = 2, .hw_id = makeHwId(2, 0, 0), .wave_in_wg = 0, .t_start = 3000, .t_end = 3000 }, // trailing zero-dur
        };
        _ = try sess.drainWaves(&ring);

        var diag_buf = std.Io.Writer.Allocating.init(gpa);
        defer diag_buf.deinit();
        try sess.writeDiagnosticsJson(gpa, &diag_buf.writer, .{ .total_cus = 8 });
        var h: ParsedDiagnostics = .{};
        defer h.deinit(gpa);
        try parseDiagnosticsJson(gpa, diag_buf.written(), &h);
        const sum_pct = h.zero_cu_pct + h.one_cu_pct + h.mid_cu_pct + h.full_cu_pct;
        try testing.expectApproxEqAbs(@as(f64, 100.0), sum_pct, 0.01);
        try testing.expectApproxEqAbs(@as(f64, 50.0), h.zero_cu_pct, 0.01);
        try testing.expectApproxEqAbs(@as(f64, 50.0), h.one_cu_pct, 0.01);
    }

    // 3. >65,535-byte .pftrace.gz multi-block/large round-trip + real compression ratio check.
    {
        var sess = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(100_000_000));
        defer sess.deinit();
        const k = try sess.internName("big_trace_kernel");
        const d0 = try sess.recordDispatch(.{ .name_id = k, .grid_x = 64 * 1200, .wg_size_x = 64, .base_slot = 0, .wave_count = 1200 });
        var ring: [1200]trace.WaveRecord = @splat(.{ .dispatch_id = 0, .wg_id = 0, .hw_id = 0, .wave_in_wg = 0, .t_start = 0, .t_end = 0 });
        for (0..1200) |i| {
            ring[i] = .{
                .dispatch_id = d0,
                .wg_id = @intCast(i),
                .hw_id = makeHwId(@intCast(i % 8), @intCast((i / 8) % 4), @intCast(i % 10)),
                .wave_in_wg = 0,
                .t_start = 1000 + i * 20,
                .t_end = 1000 + i * 20 + 15,
            };
        }
        _ = try sess.drainWaves(&ring);

        var pb_buf = std.Io.Writer.Allocating.init(gpa);
        defer pb_buf.deinit();
        try sess.writePerfettoProto(gpa, &pb_buf.writer, .{});
        try testing.expect(pb_buf.written().len > 65_535);

        var gz_buf = std.Io.Writer.Allocating.init(gpa);
        defer gz_buf.deinit();
        try sess.writePerfettoProtoGz(gpa, &gz_buf.writer, .{});
        try testing.expect(gz_buf.written().len * 3 < pb_buf.written().len); // >3x compression!

        var gz_reader = std.Io.Reader.fixed(gz_buf.written());
        var win_list: std.ArrayListUnmanaged(u8) = .empty;
        defer win_list.deinit(gpa);
        try win_list.appendNTimes(gpa, 0, std.compress.flate.max_window_len);
        var decomp = std.compress.flate.Decompress.init(&gz_reader, .gzip, win_list.items);
        var out_buf = std.Io.Writer.Allocating.init(gpa);
        defer out_buf.deinit();
        _ = try decomp.reader.streamRemaining(&out_buf.writer);
        try testing.expectEqualSlices(u8, pb_buf.written(), out_buf.written());
    }
}
