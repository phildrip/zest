const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const pprof = @import("pprof.zig");

/// Minimal independent protobuf wire-format decoder used solely by tests to
/// verify that `pprof.Profile.writePb` emits spec-compliant `perftools.profiles.Profile`.
const WireReader = struct {
    buf: []const u8,
    pos: usize = 0,

    fn eof(self: *const WireReader) bool {
        return self.pos >= self.buf.len;
    }

    fn readVarint(self: *WireReader) !u64 {
        var result: u64 = 0;
        var shift: u6 = 0;
        var i: usize = 0;
        while (i < 10) : (i += 1) {
            if (self.pos >= self.buf.len) return error.UnexpectedEof;
            const b = self.buf[self.pos];
            self.pos += 1;
            result |= @as(u64, b & 0x7f) << shift;
            if ((b & 0x80) == 0) return result;
            if (shift == 63) return error.VarintOverflow;
            shift +|= 7;
        }
        return error.VarintOverflow;
    }

    fn readTag(self: *WireReader) !struct { field: u32, wire_type: u3 } {
        const tag = try self.readVarint();
        return .{
            .field = @intCast(tag >> 3),
            .wire_type = @intCast(tag & 0x7),
        };
    }

    fn readBytes(self: *WireReader) ![]const u8 {
        const len: usize = @intCast(try self.readVarint());
        if (len > self.buf.len - self.pos) return error.UnexpectedEof;
        const out = self.buf[self.pos..][0..len];
        self.pos += len;
        return out;
    }

    fn skipField(self: *WireReader, wire_type: u3) !void {
        switch (wire_type) {
            0 => _ = try self.readVarint(),
            1 => {
                if (8 > self.buf.len - self.pos) return error.UnexpectedEof;
                self.pos += 8;
            },
            2 => _ = try self.readBytes(),
            5 => {
                if (4 > self.buf.len - self.pos) return error.UnexpectedEof;
                self.pos += 4;
            },
            else => return error.UnsupportedWireType,
        }
    }
};

const DecodedProfileSummary = struct {
    sample_type_count: usize = 0,
    sample_count: usize = 0,
    mapping_count: usize = 0,
    location_count: usize = 0,
    function_count: usize = 0,
    string_count: usize = 0,
    first_string_empty: bool = false,
    time_nanos: i64 = 0,
    duration_nanos: i64 = 0,
    period: i64 = 0,
    has_period_type: bool = false,
    first_sample_loc_count: usize = 0,
    first_sample_val_sum: i64 = 0,
};

fn decodeProfileSummary(bytes: []const u8) !DecodedProfileSummary {
    var r: WireReader = .{ .buf = bytes };
    var summary: DecodedProfileSummary = .{};

    while (!r.eof()) {
        const tag = try r.readTag();
        switch (tag.field) {
            1 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                _ = try r.readBytes();
                summary.sample_type_count += 1;
            },
            2 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                const sample_bytes = try r.readBytes();
                if (summary.sample_count == 0) {
                    var sr: WireReader = .{ .buf = sample_bytes };
                    while (!sr.eof()) {
                        const stag = try sr.readTag();
                        switch (stag.field) {
                            1 => {
                                if (stag.wire_type == 2) {
                                    var pr: WireReader = .{ .buf = try sr.readBytes() };
                                    while (!pr.eof()) {
                                        _ = try pr.readVarint();
                                        summary.first_sample_loc_count += 1;
                                    }
                                } else {
                                    _ = try sr.readVarint();
                                    summary.first_sample_loc_count += 1;
                                }
                            },
                            2 => {
                                if (stag.wire_type == 2) {
                                    var pr: WireReader = .{ .buf = try sr.readBytes() };
                                    while (!pr.eof()) {
                                        const v: i64 = @bitCast(try pr.readVarint());
                                        summary.first_sample_val_sum += v;
                                    }
                                } else {
                                    const v: i64 = @bitCast(try sr.readVarint());
                                    summary.first_sample_val_sum += v;
                                }
                            },
                            else => try sr.skipField(stag.wire_type),
                        }
                    }
                }
                summary.sample_count += 1;
            },
            3 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                _ = try r.readBytes();
                summary.mapping_count += 1;
            },
            4 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                _ = try r.readBytes();
                summary.location_count += 1;
            },
            5 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                _ = try r.readBytes();
                summary.function_count += 1;
            },
            6 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                const s = try r.readBytes();
                if (summary.string_count == 0) {
                    summary.first_string_empty = (s.len == 0);
                }
                summary.string_count += 1;
            },
            9 => {
                try testing.expectEqual(@as(u3, 0), tag.wire_type);
                summary.time_nanos = @bitCast(try r.readVarint());
            },
            10 => {
                try testing.expectEqual(@as(u3, 0), tag.wire_type);
                summary.duration_nanos = @bitCast(try r.readVarint());
            },
            11 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                _ = try r.readBytes();
                summary.has_period_type = true;
            },
            12 => {
                try testing.expectEqual(@as(u3, 0), tag.wire_type);
                summary.period = @bitCast(try r.readVarint());
            },
            else => try r.skipField(tag.wire_type),
        }
    }
    return summary;
}

fn inflateGzip(allocator: std.mem.Allocator, gz_bytes: []const u8) ![]u8 {
    var input_reader = std.Io.Reader.fixed(gz_bytes);
    const window = try allocator.alloc(u8, std.compress.flate.max_window_len);
    defer allocator.free(window);

    var decomp = std.compress.flate.Decompress.init(&input_reader, .gzip, window);
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();

    _ = try decomp.reader.streamRemaining(&out.writer);
    return out.toOwnedSlice();
}

test "pprof protobuf wire-format and gzip round-trip" {
    const gpa = testing.allocator;

    var builder = try pprof.ProfileBuilder.init(gpa);
    defer builder.deinit();

    try builder.addSampleType("samples", "count");
    try builder.addSampleType("cpu", "nanoseconds");
    try builder.setPeriod("cpu", "nanoseconds", 4_000_000);
    builder.setTimeNanos(1_700_000_000_000_000_000);
    builder.setDurationNanos(100_000_000);

    const map_id = try builder.addMapping(0x400000, 0x500000, 0, "/usr/bin/zest_test");
    const fn_main = try builder.addFunction("main", "main", "src/main.zig", 10);
    const fn_hot = try builder.addFunction("hotLoop", "hotLoop", "src/hot.zig", 42);
    const loc_main = try builder.addLocation(map_id, 0x401000, fn_main, 12);
    const loc_hot = try builder.addLocation(map_id, 0x402000, fn_hot, 55);

    // Leaf-first stack: hotLoop called by main.
    try builder.addSample(&.{ loc_hot, loc_main }, &.{ 10, 40_000_000 });
    try builder.addSample(&.{loc_main}, &.{ 2, 8_000_000 });

    var profile = try builder.finish();
    defer profile.deinit();

    try testing.expectEqualStrings("", profile.string(0));

    // Uncompressed protobuf encoding.
    var pb_out: std.Io.Writer.Allocating = .init(gpa);
    defer pb_out.deinit();
    try profile.writePb(&pb_out.writer);
    const pb_bytes = pb_out.written();
    try testing.expect(pb_bytes.len > 0);

    const summary = try decodeProfileSummary(pb_bytes);
    try testing.expect(summary.first_string_empty);
    try testing.expectEqual(@as(usize, 2), summary.sample_type_count);
    try testing.expectEqual(@as(usize, 2), summary.sample_count);
    try testing.expectEqual(@as(usize, 1), summary.mapping_count);
    try testing.expectEqual(@as(usize, 2), summary.location_count);
    try testing.expectEqual(@as(usize, 2), summary.function_count);
    try testing.expectEqual(@as(i64, 1_700_000_000_000_000_000), summary.time_nanos);
    try testing.expectEqual(@as(i64, 100_000_000), summary.duration_nanos);
    try testing.expectEqual(@as(i64, 4_000_000), summary.period);
    try testing.expect(summary.has_period_type);
    try testing.expectEqual(@as(usize, 2), summary.first_sample_loc_count);
    try testing.expectEqual(@as(i64, 40_000_010), summary.first_sample_val_sum);

    // Gzip `.pb.gz` encoding and inflate round-trip back to identical protobuf bytes.
    var gz_out: std.Io.Writer.Allocating = .init(gpa);
    defer gz_out.deinit();
    try profile.writePbGz(&gz_out.writer);
    const gz_bytes = gz_out.written();
    try testing.expect(gz_bytes.len >= 18);
    try testing.expectEqual(@as(u8, 0x1f), gz_bytes[0]);
    try testing.expectEqual(@as(u8, 0x8b), gz_bytes[1]);
    try testing.expectEqual(@as(u8, 0x08), gz_bytes[2]);

    const inflated = try inflateGzip(gpa, gz_bytes);
    defer gpa.free(inflated);
    try testing.expectEqualSlices(u8, pb_bytes, inflated);

    // Text top summary formatting.
    var top_out: std.Io.Writer.Allocating = .init(gpa);
    defer top_out.deinit();
    try profile.formatTop(&top_out.writer, 10);
    const top_text = top_out.written();
    try testing.expect(std.mem.indexOf(u8, top_text, "hotLoop") != null);
    try testing.expect(std.mem.indexOf(u8, top_text, "main") != null);
    // hotLoop has higher flat count (10) than main (2), so hotLoop appears first.
    const hot_pos = std.mem.indexOf(u8, top_text, "hotLoop").?;
    const main_pos = std.mem.indexOf(u8, top_text, "main").?;
    try testing.expect(hot_pos < main_pos);
}

noinline fn cpuBurnWork(iters: usize) u64 {
    var acc: u64 = 0x1234_5678_9abc_def0;
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        acc = (acc *% 6364136223846793005) +% (i ^ 0x9e3779b97f4a7c15);
        acc ^= acc >> 29;
    }
    return acc;
}

fn burnForMs(target_ms: i64) u64 {
    const start_ns = blk: {
        var ts: std.os.linux.timespec = .{ .sec = 0, .nsec = 0 };
        _ = std.os.linux.clock_gettime(std.os.linux.CLOCK.MONOTONIC, &ts);
        break :blk @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
    };
    const deadline_ns = start_ns + target_ms * 1_000_000;
    var sink: u64 = 0;
    while (true) {
        sink ^= cpuBurnWork(50_000);
        var ts: std.os.linux.timespec = .{ .sec = 0, .nsec = 0 };
        _ = std.os.linux.clock_gettime(std.os.linux.CLOCK.MONOTONIC, &ts);
        const now_ns = @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
        if (now_ns >= deadline_ns) break;
    }
    return sink;
}

test "CpuProfile live sampling, validation, restartability, and pb.gz output" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    const gpa = testing.allocator;

    // Frequency bounds validation.
    try testing.expectError(error.InvalidFrequency, pprof.CpuProfile.start(gpa, .{ .hz = 0 }));
    try testing.expectError(error.InvalidFrequency, pprof.CpuProfile.start(gpa, .{ .hz = 5000 }));

    // Start profiler at 500 Hz.
    var cpu = try pprof.CpuProfile.start(gpa, .{ .hz = 500 });
    errdefer {
        if (cpu.stop()) |ignored| {
            var p = ignored;
            p.deinit();
        } else |_| {}
    }

    // Concurrent start must be rejected cleanly.
    try testing.expectError(error.AlreadyRunning, pprof.CpuProfile.start(gpa, .{ .hz = 250 }));

    // Burn ~60ms of real CPU time so ITIMER_PROF delivers dozens of SIGPROF ticks
    // regardless of Debug vs ReleaseFast optimization mode.
    const sink = burnForMs(60);
    std.mem.doNotOptimizeAway(sink);

    var profile = try cpu.stop();
    defer profile.deinit();

    try testing.expect(profile.total_samples > 0);
    try testing.expectEqual(@as(u64, 0), profile.dropped_samples);
    try testing.expect(profile.duration_nanos > 0);
    try testing.expectEqualStrings("", profile.string(0));

    // Verify `.pb.gz` round-trip on live CPU profile.
    var gz_out: std.Io.Writer.Allocating = .init(gpa);
    defer gz_out.deinit();
    try profile.writePbGz(&gz_out.writer);
    try testing.expectEqual(@as(u8, 0x1f), gz_out.written()[0]);
    try testing.expectEqual(@as(u8, 0x8b), gz_out.written()[1]);

    const pb_bytes = try inflateGzip(gpa, gz_out.written());
    defer gpa.free(pb_bytes);
    const summary = try decodeProfileSummary(pb_bytes);
    try testing.expect(summary.first_string_empty);
    try testing.expectEqual(@as(usize, 2), summary.sample_type_count);
    try testing.expect(summary.sample_count > 0);
    try testing.expect(summary.location_count > 0);
    try testing.expect(summary.function_count > 0);

    // Verify text summary works on live CPU profile.
    var top_out: std.Io.Writer.Allocating = .init(gpa);
    defer top_out.deinit();
    try profile.formatTop(&top_out.writer, 5);
    try testing.expect(top_out.written().len > 0);

    // Verify profiler is cleanly restartable after stop().
    var cpu2 = try pprof.CpuProfile.start(gpa, .{ .hz = 250 });
    const sink2 = burnForMs(25);
    std.mem.doNotOptimizeAway(sink2);
    var profile2 = try cpu2.stop();
    defer profile2.deinit();
    try testing.expect(profile2.duration_nanos > 0);
}

test "AllocProfiler exact mode tracks alloc, resize, remap, free with zero leaks" {
    const gpa = testing.allocator;

    var prof = pprof.AllocProfiler.init(gpa, .{ .sample_rate = 0 });
    defer prof.deinit();
    const alloc = prof.allocator();

    // 1. Allocate two buffers.
    var a = try alloc.alloc(u8, 128);
    errdefer alloc.free(a);
    var b = try alloc.alloc(u8, 256);
    errdefer alloc.free(b);

    const s1 = prof.stats();
    try testing.expectEqual(@as(i64, 2), s1.alloc_objects);
    try testing.expectEqual(@as(i64, 384), s1.alloc_space);
    try testing.expectEqual(@as(i64, 2), s1.inuse_objects);
    try testing.expectEqual(@as(i64, 384), s1.inuse_space);

    // 2. Shrink via resize (in-place shrink within the 256B bucket).
    const shrunk = alloc.resize(b, 192);
    if (shrunk) {
        b = b[0..192];
        const s2 = prof.stats();
        try testing.expectEqual(@as(i64, 2), s2.alloc_objects);
        try testing.expectEqual(@as(i64, 384), s2.alloc_space);
        try testing.expectEqual(@as(i64, 2), s2.inuse_objects);
        try testing.expectEqual(@as(i64, 320), s2.inuse_space);
    }

    // 3. Realloc / remap to grow `a` to 512 bytes.
    a = try alloc.realloc(a, 512);
    const expected_inuse: i64 = @intCast(a.len + b.len);
    const s3 = prof.stats();
    try testing.expectEqual(@as(i64, 2), s3.inuse_objects);
    try testing.expectEqual(expected_inuse, s3.inuse_space);
    try testing.expect(s3.alloc_space >= expected_inuse);

    // 4. Snapshot while live allocations exist and verify 4 heap sample types in pb.gz.
    {
        var snap = try prof.snapshot(gpa);
        defer snap.deinit();

        var gz_out: std.Io.Writer.Allocating = .init(gpa);
        defer gz_out.deinit();
        try snap.writePbGz(&gz_out.writer);

        const pb_bytes = try inflateGzip(gpa, gz_out.written());
        defer gpa.free(pb_bytes);
        const summary = try decodeProfileSummary(pb_bytes);
        try testing.expect(summary.first_string_empty);
        try testing.expectEqual(@as(usize, 4), summary.sample_type_count);
        try testing.expect(summary.sample_count > 0);
    }

    // 5. Free both allocations and confirm inuse drops to 0 while cumulative alloc remains.
    alloc.free(a);
    alloc.free(b);

    const s4 = prof.stats();
    try testing.expectEqual(@as(i64, 0), s4.inuse_objects);
    try testing.expectEqual(@as(i64, 0), s4.inuse_space);
    try testing.expect(s4.alloc_objects >= 2);
    try testing.expect(s4.alloc_space >= expected_inuse);
}

test "AllocProfiler sampled mode records Poisson-sampled allocations with zero leaks" {
    const gpa = testing.allocator;

    var prof = pprof.AllocProfiler.init(gpa, .{
        .sample_rate = 4096,
        .seed = 0xdead_beef_cafe_babe,
    });
    defer prof.deinit();
    const alloc = prof.allocator();

    var kept: std.ArrayList([]u8) = .empty;
    defer {
        for (kept.items) |buf| alloc.free(buf);
        kept.deinit(gpa);
    }

    // Allocate 256 x 1024 = 256 KiB total; keep half, free half.
    var i: usize = 0;
    while (i < 256) : (i += 1) {
        const buf = try alloc.alloc(u8, 1024);
        if ((i & 1) == 0) {
            try kept.append(gpa, buf);
        } else {
            alloc.free(buf);
        }
    }

    const st = prof.stats();
    try testing.expect(st.alloc_objects > 0);
    try testing.expect(st.alloc_space > 0);
    try testing.expect(st.inuse_objects > 0);
    try testing.expect(st.inuse_space > 0);
    try testing.expect(st.inuse_space <= st.alloc_space);

    var snap = try prof.snapshot(gpa);
    defer snap.deinit();

    var top_out: std.Io.Writer.Allocating = .init(gpa);
    defer top_out.deinit();
    try snap.formatTop(&top_out.writer, 10);
    try testing.expect(top_out.written().len > 0);
}

test "AllocProfiler max_stack_depth = 0 does not read undefined and snapshots cleanly" {
    const gpa = testing.allocator;

    var prof = pprof.AllocProfiler.init(gpa, .{
        .sample_rate = 0,
        .max_stack_depth = 0,
        .symbolize = false,
    });
    defer prof.deinit();
    const alloc = prof.allocator();

    const buf = try alloc.alloc(u8, 64);
    defer alloc.free(buf);

    const st = prof.stats();
    try testing.expectEqual(@as(i64, 1), st.alloc_objects);
    try testing.expectEqual(@as(i64, 64), st.alloc_space);
    try testing.expectEqual(@as(i64, 1), st.inuse_objects);
    try testing.expectEqual(@as(i64, 64), st.inuse_space);

    var snap = try prof.snapshot(gpa);
    defer snap.deinit();

    // Location must have a valid non-garbage PC (the caller's return address, not 0xaa..aa undefined fill).
    try testing.expectEqual(@as(usize, 1), snap.locations.len);
    const addr = snap.locations[0].address;
    try testing.expect(addr != 0);
    const undef_pattern: u64 = if (@sizeOf(usize) == 8) 0xaaaa_aaaa_aaaa_aaaa else 0xaaaa_aaaa;
    try testing.expect(addr != undef_pattern);
}

test "AllocProfiler multithreaded alloc/realloc/free stress has zero ABA drift and zero leaks" {
    const gpa = testing.allocator;

    var prof = pprof.AllocProfiler.init(gpa, .{
        .sample_rate = 0,
        .symbolize = false,
    });
    defer prof.deinit();

    const WorkerCtx = struct {
        alloc: std.mem.Allocator,
        tid: usize,
    };

    const workerFn = struct {
        fn run(ctx: WorkerCtx) void {
            var slots: [16]?[]u8 = @splat(null);
            defer {
                for (slots) |maybe_buf| {
                    if (maybe_buf) |b| ctx.alloc.free(b);
                }
            }

            var rng: u64 = 0x9e37_79b9_7f4a_7c15 ^ (@as(u64, ctx.tid + 1) *% 0xbf58_476d_1ce4_e5b9);
            var iter: usize = 0;
            while (iter < 1500) : (iter += 1) {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const r = rng *% 2685821657736338717;
                const slot_idx: usize = @intCast(r & 15);
                const size: usize = @intCast(16 + ((r >> 4) & 511));

                if (slots[slot_idx]) |existing| {
                    if (((r >> 16) & 1) == 0) {
                        // Exercise realloc / remap path heavily across threads.
                        if (ctx.alloc.realloc(existing, size)) |grown| {
                            slots[slot_idx] = grown;
                        } else |_| {}
                    } else {
                        ctx.alloc.free(existing);
                        slots[slot_idx] = null;
                    }
                } else {
                    if (ctx.alloc.alloc(u8, size)) |fresh| {
                        slots[slot_idx] = fresh;
                    } else |_| {}
                }
            }
        }
    }.run;

    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*t, i| {
        t.* = try std.Thread.spawn(.{}, workerFn, .{WorkerCtx{
            .alloc = prof.allocator(),
            .tid = i,
        }});
    }
    for (threads) |t| t.join();

    const st = prof.stats();
    try testing.expectEqual(@as(i64, 0), st.inuse_objects);
    try testing.expectEqual(@as(i64, 0), st.inuse_space);
    try testing.expect(st.alloc_objects > 0);
    try testing.expect(st.alloc_space > 0);
}

test "AllocProfiler sampled mode resize/remap avoids overflow and O(len/rate) spin" {
    const gpa = testing.allocator;

    var prof = pprof.AllocProfiler.init(gpa, .{
        .sample_rate = 64,
        .seed = 1,
        .symbolize = false,
    });
    defer prof.deinit();
    const alloc = prof.allocator();

    // Allocate many small 8B blocks so at least one is sampled with weight ~8, then grow it to 64 KiB.
    var bufs: [32][]u8 = undefined;
    var count: usize = 0;
    defer {
        for (bufs[0..count]) |b| alloc.free(b);
    }
    while (count < bufs.len) : (count += 1) {
        bufs[count] = try alloc.alloc(u8, 8);
    }
    for (&bufs) |*b| {
        b.* = try alloc.realloc(b.*, 64 * 1024);
    }

    // Also perform a 1 MiB allocation with sample_rate = 64 to verify O(1) interval reset
    // (previously spun ~16,384 iterations under mutex).
    const big = try alloc.alloc(u8, 1024 * 1024);
    defer alloc.free(big);

    const st = prof.stats();
    try testing.expect(st.inuse_space > 0);
    // Total actual live memory is 32 * 64 KiB + 1 MiB = 3 MiB.
    // Without weight-amplification fix, sampled 8B->64KiB would attribute 8x (up to ~16 MiB+).
    try testing.expect(st.inuse_space < 8 * 1024 * 1024);
}

test "walkFramePointers rejects adversarial frame pointers safely" {
    var pcs: [8]usize = @splat(0);
    const dummy_pc: usize = 0x0000_0000_0040_1234;
    const dummy_sp: usize = 0x0000_7fff_0000_1000;

    // 1. Null / low-page FP.
    try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, 0, dummy_sp, &pcs));
    try testing.expectEqual(dummy_pc, pcs[0]);

    // 2. Wraparound near maxInt(usize).
    try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, std.math.maxInt(usize) - 7, dummy_sp, &pcs));

    // 3. Non-canonical / kernel-space address on 64-bit.
    if (@sizeOf(usize) == 8) {
        try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, 0x0000_8000_0000_0000, dummy_sp, &pcs));
        try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, 0xffff_8000_0000_0000, dummy_sp, &pcs));
    }

    // 4. FP below SP.
    try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, dummy_sp - 64, dummy_sp, &pcs));

    // 5. FP too far above SP (>= 4 MiB).
    try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, dummy_sp + 4 * 1024 * 1024, dummy_sp, &pcs));

    // 6. Misaligned FP.
    try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, dummy_sp + 3, dummy_sp, &pcs));
}

test "PIE load bias and checked ELF bounds helpers reject overflow and foreign mappings" {
    const gpa = testing.allocator;

    // Overflow-safe ELF table bounds checks.
    try testing.expect(pprof.checkedElfTableRange(std.math.maxInt(u64) - 8, 2, 16, 4096) == null);
    try testing.expect(pprof.checkedElfTableRange(64, std.math.maxInt(u64), 64, 4096) == null);
    try testing.expect(pprof.checkedElfTableRange(4000, 2, 64, 4096) == null);
    const valid_range = pprof.checkedElfTableRange(64, 4, 56, 4096).?;
    try testing.expectEqual(@as(usize, 64), valid_range.start);
    try testing.expectEqual(@as(usize, 288), valid_range.end);

    // PIE load_bias must match only the exe mapping whose file range covers ph.offset,
    // ignoring earlier shared-library mappings and handling non-zero ph.offset / ph.vaddr.
    var builder = try pprof.ProfileBuilder.init(gpa);
    defer builder.deinit();

    _ = try builder.addMapping(0x7f00_0000_1000, 0x7f00_0001_0000, 0x1000, "/usr/lib/libc.so.6");
    _ = try builder.addMapping(0x5555_5555_6000, 0x5555_5556_6000, 0x1000, "/app/my_pie_bin");

    // PT_LOAD (X) with ph.offset = 0x1234, ph.vaddr = 0x2234 -> base = (0x5555_5555_6000 - 0x1000) - (0x2234 - 0x1234) = 0x5555_5555_4000.
    const bias = pprof.computePieLoadBias(&builder, "/app/my_pie_bin", 0x2234, 0x1234);
    try testing.expectEqual(@as(?u64, 0x5555_5555_4000), bias);

    // Non-matching exe path must return null.
    try testing.expectEqual(@as(?u64, null), pprof.computePieLoadBias(&builder, "/app/other_bin", 0x2234, 0x1234));
}
