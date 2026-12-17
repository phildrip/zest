//! Zero-privilege, libc-free Go-style CPU and heap/allocator profiler for Zest.
//!
//! Produces standard Google `perftools.profiles.Profile` (`profile.proto`) output in
//! uncompressed protobuf (`.pb`), RFC 1952 gzip-compressed protobuf (`.pb.gz`, directly
//! consumable by `go tool pprof`), and a built-in `pprof -top` text summary table.
//!
//! Components:
//! - `Profile` / `ProfileBuilder`: data-oriented protobuf + gzip encoder with `/proc/self/maps`
//!   mapping discovery, lock-free `/proc/self/exe` ELF64 `.symtab`/`.strtab` symbolization
//!   (graceful hex fallback when stripped or on non-Linux platforms), and `formatTop` text reporting.
//! - `CpuProfile`: zero-privilege Linux CPU sampler using `SIGPROF` + `ITIMER_PROF` with a
//!   100% async-signal-safe, lock-free ring buffer and safe monotonic frame-pointer unwinding on
//!   verified `[0]=prev_fp, [1]=ret_addr` ABIs (`x86`, `x86_64`, `aarch64`) when frame pointers
//!   are enabled (recording the interrupted PC alone on other architectures or when frame pointers
//!   are omitted). Works under `perf_event_paranoid=4` and inside unprivileged containers.
//! - `AllocProfiler`: thread-safe `std.mem.Allocator` wrapper tracking `alloc_objects`,
//!   `alloc_space`, `inuse_objects`, and `inuse_space` per call stack in exact (100%) or
//!   Go-style Poisson byte-interval sampled mode with zero float dependency.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

/// Maximum stack frames captured per CPU or allocation sample.
pub const max_stack_depth: usize = 64;

/// A `(type, unit)` pair stored as indices into `Profile.string_table`, matching
/// `perftools.profiles.ValueType`.
pub const ValueType = struct {
    /// String table index for the measurement name (e.g. `"samples"`, `"cpu"`, `"inuse_space"`).
    type: i64 = 0,
    /// String table index for the measurement unit (e.g. `"count"`, `"nanoseconds"`, `"bytes"`).
    unit: i64 = 0,
};

/// Contiguous slice descriptor into a `Profile`'s flat pools, avoiding per-sample or
/// per-string heap allocations for cache-friendly encoding and zero-overhead cleanup.
const Span = struct {
    start: u32,
    len: u32,
};

/// An aggregated stack sample referencing spans in `Profile.sample_loc_ids` (leaf-first)
/// and `Profile.sample_values`.
pub const Sample = struct {
    loc_start: u32,
    loc_len: u32,
    val_start: u32,
    val_len: u32,
};

/// An executable memory mapping (typically parsed from `/proc/self/maps` on Linux),
/// matching `perftools.profiles.Mapping`.
pub const Mapping = struct {
    /// Unique 1-based mapping identifier.
    id: u64,
    /// Inclusive virtual address where this mapping starts.
    memory_start: u64,
    /// Exclusive virtual address where this mapping ends.
    memory_limit: u64,
    /// File offset in bytes corresponding to `memory_start`.
    file_offset: u64,
    /// String table index for the mapped binary/shared-object path.
    filename: i64,
    has_functions: bool = false,
    has_filenames: bool = false,
    has_line_numbers: bool = false,
};

/// Source line attribution within a `Location`, matching `perftools.profiles.Line`.
pub const Line = struct {
    /// 1-based `Function.id`.
    function_id: u64,
    /// 1-based source line number (`0` if unknown).
    line: i64,
};

/// A unique instruction address observed in samples, matching `perftools.profiles.Location`.
pub const Location = struct {
    /// Unique 1-based location identifier.
    id: u64,
    /// Associated `Mapping.id`, or `0` if unmapped.
    mapping_id: u64,
    /// Virtual program counter address.
    address: u64,
    /// Span of `Line` entries in `Profile.lines`.
    line_start: u32,
    line_len: u32,
};

/// Symbol metadata for a function, matching `perftools.profiles.Function`.
pub const Function = struct {
    /// Unique 1-based function identifier.
    id: u64,
    /// String table index for human-readable function name.
    name: i64,
    /// String table index for mangled/system function name.
    system_name: i64,
    /// String table index for source file path.
    filename: i64,
    /// 1-based starting line number of the function (`0` if unknown).
    start_line: i64,
};

// ============================================================================
// Pure-Zig Protobuf Wire Encoder (perftools.profiles.Profile)
// ============================================================================

/// Low-level protobuf wire-format helpers.
///
/// Protobuf `int64` fields use standard two's-complement 64-bit unsigned varints
/// (never zigzag, which is only for `sint64`). Length-delimited submessages compute
/// their exact encoded byte length up front so emission streams in a single pass with
/// zero intermediate heap buffers.
const pb = struct {
    fn varintLen(v: u64) usize {
        if (v == 0) return 1;
        const bits = 64 - @clz(v);
        return (bits + 6) / 7;
    }

    fn writeVarint(w: *Writer, value: u64) Writer.Error!void {
        var v = value;
        var buf: [10]u8 = undefined;
        var i: usize = 0;
        while (v >= 0x80) {
            buf[i] = @as(u8, @truncate(v)) | 0x80;
            v >>= 7;
            i += 1;
        }
        buf[i] = @truncate(v);
        i += 1;
        try w.writeAll(buf[0..i]);
    }

    fn tagVal(field_num: u32, wire_type: u3) u64 {
        return (@as(u64, field_num) << 3) | @as(u64, wire_type);
    }

    fn fieldVarintLen(field_num: u32, v: u64) usize {
        if (v == 0) return 0;
        return varintLen(tagVal(field_num, 0)) + varintLen(v);
    }

    fn writeFieldVarint(w: *Writer, field_num: u32, v: u64) Writer.Error!void {
        if (v == 0) return;
        try writeVarint(w, tagVal(field_num, 0));
        try writeVarint(w, v);
    }

    fn writeFieldSignedVarint(w: *Writer, field_num: u32, v: i64) Writer.Error!void {
        if (v == 0) return;
        try writeVarint(w, tagVal(field_num, 0));
        try writeVarint(w, @bitCast(v));
    }

    fn fieldSignedVarintLen(field_num: u32, v: i64) usize {
        if (v == 0) return 0;
        return varintLen(tagVal(field_num, 0)) + varintLen(@bitCast(v));
    }

    fn fieldBytesLen(field_num: u32, payload_len: usize) usize {
        return varintLen(tagVal(field_num, 2)) + varintLen(payload_len) + payload_len;
    }

    fn writeFieldHeader(w: *Writer, field_num: u32, payload_len: usize) Writer.Error!void {
        try writeVarint(w, tagVal(field_num, 2));
        try writeVarint(w, payload_len);
    }

    fn valueTypeLen(vt: ValueType) usize {
        return fieldSignedVarintLen(1, vt.type) + fieldSignedVarintLen(2, vt.unit);
    }

    fn writeValueType(w: *Writer, field_num: u32, vt: ValueType) Writer.Error!void {
        const len = valueTypeLen(vt);
        try writeFieldHeader(w, field_num, len);
        try writeFieldSignedVarint(w, 1, vt.type);
        try writeFieldSignedVarint(w, 2, vt.unit);
    }

    fn lineLen(line: Line) usize {
        return fieldVarintLen(1, line.function_id) + fieldSignedVarintLen(2, line.line);
    }

    fn writeLine(w: *Writer, line: Line) Writer.Error!void {
        const len = lineLen(line);
        try writeFieldHeader(w, 4, len);
        try writeFieldVarint(w, 1, line.function_id);
        try writeFieldSignedVarint(w, 2, line.line);
    }
};

// ============================================================================
// Profile & ProfileBuilder
// ============================================================================

/// Owned, self-contained `pprof` profile stored in flat contiguous arrays.
///
/// Created by `ProfileBuilder.finish()`, `CpuProfile.stop()`, or `AllocProfiler.snapshot()`.
/// Supports emitting uncompressed protobuf (`writePb`), gzipped `.pb.gz` (`writePbGz`),
/// writing directly to disk (`writeFile`), and formatting a Go-style `pprof -top` table
/// (`formatTop`). Call `deinit()` to release all backing storage with zero leaks.
pub const Profile = struct {
    gpa: Allocator,

    sample_types: []ValueType,
    samples: []Sample,
    sample_loc_ids: []u64,
    sample_values: []i64,
    mappings: []Mapping,
    locations: []Location,
    lines: []Line,
    functions: []Function,
    string_bytes: []u8,
    string_spans: []Span,

    time_nanos: i64,
    duration_nanos: i64,
    period_type: ValueType,
    period: i64,
    /// Total raw sample count (for CPU profiles) or recorded sample groups.
    total_samples: u64,
    /// Number of samples dropped due to ring-buffer saturation (CPU profiles).
    dropped_samples: u64,

    /// Releases all memory owned by this `Profile`.
    pub fn deinit(self: *Profile) void {
        self.gpa.free(self.sample_types);
        self.gpa.free(self.samples);
        self.gpa.free(self.sample_loc_ids);
        self.gpa.free(self.sample_values);
        self.gpa.free(self.mappings);
        self.gpa.free(self.locations);
        self.gpa.free(self.lines);
        self.gpa.free(self.functions);
        self.gpa.free(self.string_bytes);
        self.gpa.free(self.string_spans);
        self.* = undefined;
    }

    /// Returns the string stored at `idx` in `string_table`, or `""` if out of range.
    /// Per the pprof specification, index `0` is always `""`.
    pub fn string(self: *const Profile, idx: i64) []const u8 {
        if (idx < 0) return "";
        const i: usize = @intCast(idx);
        if (i >= self.string_spans.len) return "";
        const sp = self.string_spans[i];
        return self.string_bytes[sp.start..][0..sp.len];
    }

    /// Encodes the profile in uncompressed `perftools.profiles.Profile` protobuf wire format.
    pub fn writePb(self: *const Profile, w: *Writer) Writer.Error!void {
        // Field 1: repeated ValueType sample_type
        for (self.sample_types) |st| {
            try pb.writeValueType(w, 1, st);
        }

        // Field 2: repeated Sample sample
        for (self.samples) |s| {
            const loc_ids = self.sample_loc_ids[s.loc_start..][0..s.loc_len];
            const values = self.sample_values[s.val_start..][0..s.val_len];

            var loc_packed_len: usize = 0;
            for (loc_ids) |id| loc_packed_len += pb.varintLen(id);
            var val_packed_len: usize = 0;
            for (values) |v| val_packed_len += pb.varintLen(@bitCast(v));

            var sample_len: usize = 0;
            if (loc_ids.len > 0) sample_len += pb.fieldBytesLen(1, loc_packed_len);
            if (values.len > 0) sample_len += pb.fieldBytesLen(2, val_packed_len);

            try pb.writeFieldHeader(w, 2, sample_len);
            if (loc_ids.len > 0) {
                try pb.writeFieldHeader(w, 1, loc_packed_len);
                for (loc_ids) |id| try pb.writeVarint(w, id);
            }
            if (values.len > 0) {
                try pb.writeFieldHeader(w, 2, val_packed_len);
                for (values) |v| try pb.writeVarint(w, @bitCast(v));
            }
        }

        // Field 3: repeated Mapping mapping
        for (self.mappings) |m| {
            const len = pb.fieldVarintLen(1, m.id) +
                pb.fieldVarintLen(2, m.memory_start) +
                pb.fieldVarintLen(3, m.memory_limit) +
                pb.fieldVarintLen(4, m.file_offset) +
                pb.fieldSignedVarintLen(5, m.filename) +
                pb.fieldVarintLen(7, @intFromBool(m.has_functions)) +
                pb.fieldVarintLen(8, @intFromBool(m.has_filenames)) +
                pb.fieldVarintLen(9, @intFromBool(m.has_line_numbers));
            try pb.writeFieldHeader(w, 3, len);
            try pb.writeFieldVarint(w, 1, m.id);
            try pb.writeFieldVarint(w, 2, m.memory_start);
            try pb.writeFieldVarint(w, 3, m.memory_limit);
            try pb.writeFieldVarint(w, 4, m.file_offset);
            try pb.writeFieldSignedVarint(w, 5, m.filename);
            try pb.writeFieldVarint(w, 7, @intFromBool(m.has_functions));
            try pb.writeFieldVarint(w, 8, @intFromBool(m.has_filenames));
            try pb.writeFieldVarint(w, 9, @intFromBool(m.has_line_numbers));
        }

        // Field 4: repeated Location location
        for (self.locations) |loc| {
            const loc_lines = self.lines[loc.line_start..][0..loc.line_len];
            var len = pb.fieldVarintLen(1, loc.id) +
                pb.fieldVarintLen(2, loc.mapping_id) +
                pb.fieldVarintLen(3, loc.address);
            for (loc_lines) |ln| {
                len += pb.fieldBytesLen(4, pb.lineLen(ln));
            }
            try pb.writeFieldHeader(w, 4, len);
            try pb.writeFieldVarint(w, 1, loc.id);
            try pb.writeFieldVarint(w, 2, loc.mapping_id);
            try pb.writeFieldVarint(w, 3, loc.address);
            for (loc_lines) |ln| {
                try pb.writeLine(w, ln);
            }
        }

        // Field 5: repeated Function function
        for (self.functions) |f| {
            const len = pb.fieldVarintLen(1, f.id) +
                pb.fieldSignedVarintLen(2, f.name) +
                pb.fieldSignedVarintLen(3, f.system_name) +
                pb.fieldSignedVarintLen(4, f.filename) +
                pb.fieldSignedVarintLen(5, f.start_line);
            try pb.writeFieldHeader(w, 5, len);
            try pb.writeFieldVarint(w, 1, f.id);
            try pb.writeFieldSignedVarint(w, 2, f.name);
            try pb.writeFieldSignedVarint(w, 3, f.system_name);
            try pb.writeFieldSignedVarint(w, 4, f.filename);
            try pb.writeFieldSignedVarint(w, 5, f.start_line);
        }

        // Field 6: repeated string string_table (index 0 MUST be emitted as empty string)
        for (self.string_spans) |sp| {
            const s = self.string_bytes[sp.start..][0..sp.len];
            try pb.writeFieldHeader(w, 6, s.len);
            try w.writeAll(s);
        }

        // Field 9: int64 time_nanos
        try pb.writeFieldSignedVarint(w, 9, self.time_nanos);
        // Field 10: int64 duration_nanos
        try pb.writeFieldSignedVarint(w, 10, self.duration_nanos);
        // Field 11: ValueType period_type
        if (self.period_type.type != 0 or self.period_type.unit != 0) {
            try pb.writeValueType(w, 11, self.period_type);
        }
        // Field 12: int64 period
        try pb.writeFieldSignedVarint(w, 12, self.period);
    }

    /// Encodes the profile as an RFC 1952 gzip-compressed `.pb.gz` stream compatible
    /// with `go tool pprof`.
    ///
    /// Allocates the ~224 KiB `flate.Compress` state and its 64 KiB sliding window on
    /// `self.gpa` so callers with small stacks never risk stack overflow, and buffers
    /// through an intermediate `Writer.Allocating` so `flate.Compress`'s minimum output
    /// buffer invariant (`output.buffer.len > 8`) is always satisfied.
    pub fn writePbGz(self: *const Profile, w: *Writer) (Writer.Error || Allocator.Error)!void {
        const comp = try self.gpa.create(std.compress.flate.Compress);
        defer self.gpa.destroy(comp);

        const window = try self.gpa.alloc(u8, std.compress.flate.max_window_len);
        defer self.gpa.free(window);

        var gz_buf = try Writer.Allocating.initCapacity(self.gpa, 4096);
        defer gz_buf.deinit();

        comp.* = try std.compress.flate.Compress.init(
            &gz_buf.writer,
            window,
            .gzip,
            .default,
        );
        try self.writePb(&comp.writer);
        try comp.finish();

        try w.writeAll(gz_buf.written());
    }

    /// Writes the gzip-compressed `.pb.gz` profile directly to `path` via `std.Io`.
    pub fn writeFile(self: *const Profile, io: std.Io, path: []const u8) !void {
        var gz_out: Writer.Allocating = .init(self.gpa);
        defer gz_out.deinit();
        try self.writePbGz(&gz_out.writer);

        if (std.fs.path.isAbsolute(path)) {
            var file = try std.Io.Dir.createFileAbsolute(io, path, .{});
            defer file.close(io);
            try file.writeStreamingAll(io, gz_out.written());
        } else {
            try std.Io.Dir.cwd().writeFile(io, .{
                .sub_path = path,
                .data = gz_out.written(),
            });
        }
    }

    /// Formats a Go-style `pprof -top` summary table sorted descending by flat value
    /// (breaking ties by cumulative value), using sample value index `0` (e.g. `samples`
    /// for CPU profiles or `alloc_objects` / primary metric for heap profiles).
    pub fn formatTop(self: *const Profile, w: *Writer, max_entries: usize) !void {
        const Entry = struct {
            func_idx: usize,
            flat: i64 = 0,
            cum: i64 = 0,
        };

        var entries = try self.gpa.alloc(Entry, self.functions.len);
        defer self.gpa.free(entries);
        for (entries, 0..) |*e, i| {
            e.* = .{ .func_idx = i };
        }

        // Track per-sample deduplication so recursive functions are only counted once in `cum`.
        var seen = try self.gpa.alloc(u32, self.functions.len);
        defer self.gpa.free(seen);
        @memset(seen, 0);

        var total_val: i64 = 0;
        for (self.samples, 0..) |s, sample_idx| {
            if (s.val_len == 0 or s.loc_len == 0) continue;
            const val = self.sample_values[s.val_start];
            total_val += val;

            const stamp: u32 = @intCast(sample_idx + 1);
            const loc_ids = self.sample_loc_ids[s.loc_start..][0..s.loc_len];
            for (loc_ids, 0..) |loc_id, depth| {
                if (loc_id == 0 or loc_id > self.locations.len) continue;
                const loc = self.locations[@intCast(loc_id - 1)];
                if (loc.line_len == 0) continue;
                const fn_id = self.lines[loc.line_start].function_id;
                if (fn_id == 0 or fn_id > self.functions.len) continue;
                const fn_idx: usize = @intCast(fn_id - 1);

                if (depth == 0) {
                    entries[fn_idx].flat += val;
                }
                if (seen[fn_idx] != stamp) {
                    seen[fn_idx] = stamp;
                    entries[fn_idx].cum += val;
                }
            }
        }

        std.mem.sort(Entry, entries, {}, struct {
            fn lessThan(_: void, a: Entry, b: Entry) bool {
                if (a.flat != b.flat) return a.flat > b.flat;
                return a.cum > b.cum;
            }
        }.lessThan);

        const type_name = if (self.sample_types.len > 0) self.string(self.sample_types[0].type) else "value";
        const unit_name = if (self.sample_types.len > 0) self.string(self.sample_types[0].unit) else "count";
        try w.print("Type: {s} ({s}) | Total: {d} | Dropped: {d}\n", .{
            type_name,
            unit_name,
            total_val,
            self.dropped_samples,
        });
        try w.print("{s:>10} {s:>7} {s:>10} {s:>7}  {s}\n", .{ "flat", "flat%", "cum", "cum%", "function" });

        const denom: f64 = if (total_val > 0) @floatFromInt(total_val) else 1.0;
        var printed: usize = 0;
        for (entries) |e| {
            if (printed >= max_entries) break;
            if (e.flat == 0 and e.cum == 0) continue;
            const flat_pct = (@as(f64, @floatFromInt(e.flat)) * 100.0) / denom;
            const cum_pct = (@as(f64, @floatFromInt(e.cum)) * 100.0) / denom;
            const fn_name = self.string(self.functions[e.func_idx].name);
            try w.print("{d:>10} {d:>6.2}% {d:>10} {d:>6.2}%  {s}\n", .{
                e.flat,
                flat_pct,
                e.cum,
                cum_pct,
                fn_name,
            });
            printed += 1;
        }
    }
};

/// Incremental builder for constructing a `Profile` with string interning and flat pools.
///
/// Guarantees `string_table[0] == ""` on initialization as required by `profile.proto`.
pub const ProfileBuilder = struct {
    gpa: Allocator,

    sample_types: std.ArrayList(ValueType) = .empty,
    samples: std.ArrayList(Sample) = .empty,
    sample_loc_ids: std.ArrayList(u64) = .empty,
    sample_values: std.ArrayList(i64) = .empty,
    mappings: std.ArrayList(Mapping) = .empty,
    locations: std.ArrayList(Location) = .empty,
    lines: std.ArrayList(Line) = .empty,
    functions: std.ArrayList(Function) = .empty,

    string_bytes: std.ArrayList(u8) = .empty,
    string_spans: std.ArrayList(Span) = .empty,
    string_map: std.HashMapUnmanaged(u32, i64, StringIndexContext, std.hash_map.default_max_load_percentage) = .empty,

    time_nanos: i64 = 0,
    duration_nanos: i64 = 0,
    period_type: ValueType = .{},
    period: i64 = 0,
    total_samples: u64 = 0,
    dropped_samples: u64 = 0,

    const StringIndexContext = struct {
        bytes: *const std.ArrayList(u8),
        spans: *const std.ArrayList(Span),

        pub fn hash(ctx: @This(), idx: u32) u64 {
            const sp = ctx.spans.items[idx];
            return std.hash.Wyhash.hash(0, ctx.bytes.items[sp.start..][0..sp.len]);
        }

        pub fn eql(ctx: @This(), a: u32, b: u32) bool {
            const sa = ctx.spans.items[a];
            const sb = ctx.spans.items[b];
            return std.mem.eql(
                u8,
                ctx.bytes.items[sa.start..][0..sa.len],
                ctx.bytes.items[sb.start..][0..sb.len],
            );
        }
    };

    const StringSliceAdapter = struct {
        bytes: *const std.ArrayList(u8),
        spans: *const std.ArrayList(Span),

        pub fn hash(_: @This(), s: []const u8) u64 {
            return std.hash.Wyhash.hash(0, s);
        }

        pub fn eql(ctx: @This(), s: []const u8, idx: u32) bool {
            const sp = ctx.spans.items[idx];
            return std.mem.eql(u8, s, ctx.bytes.items[sp.start..][0..sp.len]);
        }
    };

    /// Creates a new `ProfileBuilder` and seeds `string_table[0] = ""`.
    pub fn init(gpa: Allocator) Allocator.Error!ProfileBuilder {
        var b: ProfileBuilder = .{ .gpa = gpa };
        errdefer b.deinit();
        // Per profile.proto, string_table[0] MUST always be the empty string "".
        _ = try b.internString("");
        return b;
    }

    /// Frees any builder-owned memory not transferred via `finish()`.
    pub fn deinit(self: *ProfileBuilder) void {
        self.sample_types.deinit(self.gpa);
        self.samples.deinit(self.gpa);
        self.sample_loc_ids.deinit(self.gpa);
        self.sample_values.deinit(self.gpa);
        self.mappings.deinit(self.gpa);
        self.locations.deinit(self.gpa);
        self.lines.deinit(self.gpa);
        self.functions.deinit(self.gpa);
        self.string_bytes.deinit(self.gpa);
        self.string_spans.deinit(self.gpa);
        self.string_map.deinit(self.gpa);
    }

    /// Interns `s` into `string_table` and returns its stable index.
    pub fn internString(self: *ProfileBuilder, s: []const u8) Allocator.Error!i64 {
        const adapter: StringSliceAdapter = .{
            .bytes = &self.string_bytes,
            .spans = &self.string_spans,
        };
        if (self.string_map.getAdapted(s, adapter)) |existing| {
            return existing;
        }

        const start: u32 = @intCast(self.string_bytes.items.len);
        const len: u32 = @intCast(s.len);
        try self.string_bytes.appendSlice(self.gpa, s);
        const idx: u32 = @intCast(self.string_spans.items.len);
        try self.string_spans.append(self.gpa, .{ .start = start, .len = len });

        const ctx: StringIndexContext = .{
            .bytes = &self.string_bytes,
            .spans = &self.string_spans,
        };
        try self.string_map.putContext(self.gpa, idx, @intCast(idx), ctx);
        return @intCast(idx);
    }

    /// Returns the interned string at `idx`, or `""` if out of bounds.
    pub fn string(self: *const ProfileBuilder, idx: i64) []const u8 {
        if (idx < 0) return "";
        const u: usize = @intCast(idx);
        if (u >= self.string_spans.items.len) return "";
        const sp = self.string_spans.items[u];
        return self.string_bytes.items[sp.start..][0..sp.len];
    }

    /// Appends a `(type_name, unit_name)` column definition to `sample_type`.
    pub fn addSampleType(self: *ProfileBuilder, type_name: []const u8, unit_name: []const u8) Allocator.Error!void {
        const t = try self.internString(type_name);
        const u = try self.internString(unit_name);
        try self.sample_types.append(self.gpa, .{ .type = t, .unit = u });
    }

    /// Sets the profile's sampling period type and interval value.
    pub fn setPeriod(self: *ProfileBuilder, type_name: []const u8, unit_name: []const u8, period: i64) Allocator.Error!void {
        self.period_type = .{
            .type = try self.internString(type_name),
            .unit = try self.internString(unit_name),
        };
        self.period = period;
    }

    /// Sets the profile's collection timestamp in Unix nanoseconds.
    pub fn setTimeNanos(self: *ProfileBuilder, nanos: i64) void {
        self.time_nanos = nanos;
    }

    /// Sets the profile's collection duration in nanoseconds.
    pub fn setDurationNanos(self: *ProfileBuilder, nanos: i64) void {
        self.duration_nanos = nanos;
    }

    /// Adds a memory mapping and returns its 1-based `Mapping.id`.
    pub fn addMapping(
        self: *ProfileBuilder,
        memory_start: u64,
        memory_limit: u64,
        file_offset: u64,
        filename: []const u8,
    ) Allocator.Error!u64 {
        const id: u64 = self.mappings.items.len + 1;
        const fname_idx = try self.internString(filename);
        try self.mappings.append(self.gpa, .{
            .id = id,
            .memory_start = memory_start,
            .memory_limit = memory_limit,
            .file_offset = file_offset,
            .filename = fname_idx,
            .has_functions = true,
            .has_filenames = true,
            .has_line_numbers = true,
        });
        return id;
    }

    /// Adds a function symbol entry and returns its 1-based `Function.id`.
    pub fn addFunction(
        self: *ProfileBuilder,
        name: []const u8,
        system_name: []const u8,
        filename: []const u8,
        start_line: i64,
    ) Allocator.Error!u64 {
        const id: u64 = self.functions.items.len + 1;
        const name_idx = try self.internString(name);
        const sys_idx = try self.internString(system_name);
        const file_idx = try self.internString(filename);
        try self.functions.append(self.gpa, .{
            .id = id,
            .name = name_idx,
            .system_name = sys_idx,
            .filename = file_idx,
            .start_line = start_line,
        });
        return id;
    }

    /// Adds a location referencing `mapping_id`, `address`, and optional `(function_id, line_no)`,
    /// returning its 1-based `Location.id`.
    pub fn addLocation(
        self: *ProfileBuilder,
        mapping_id: u64,
        address: u64,
        function_id: u64,
        line_no: i64,
    ) Allocator.Error!u64 {
        const id: u64 = self.locations.items.len + 1;
        const line_start: u32 = @intCast(self.lines.items.len);
        var line_len: u32 = 0;
        if (function_id != 0) {
            try self.lines.append(self.gpa, .{
                .function_id = function_id,
                .line = line_no,
            });
            line_len = 1;
        }
        try self.locations.append(self.gpa, .{
            .id = id,
            .mapping_id = mapping_id,
            .address = address,
            .line_start = line_start,
            .line_len = line_len,
        });
        return id;
    }

    /// Appends a sample with leaf-first `location_ids` and `values` matching `sample_types`.
    pub fn addSample(
        self: *ProfileBuilder,
        location_ids: []const u64,
        values: []const i64,
    ) Allocator.Error!void {
        const loc_start: u32 = @intCast(self.sample_loc_ids.items.len);
        try self.sample_loc_ids.appendSlice(self.gpa, location_ids);
        const val_start: u32 = @intCast(self.sample_values.items.len);
        try self.sample_values.appendSlice(self.gpa, values);
        try self.samples.append(self.gpa, .{
            .loc_start = loc_start,
            .loc_len = @intCast(location_ids.len),
            .val_start = val_start,
            .val_len = @intCast(values.len),
        });
    }

    /// Transfers ownership of all flat buffers into an immutable `Profile`.
    /// The builder's `deinit()` remains safe to call afterwards.
    pub fn finish(self: *ProfileBuilder) Allocator.Error!Profile {
        const sample_types = try self.sample_types.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(sample_types);
        const samples = try self.samples.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(samples);
        const sample_loc_ids = try self.sample_loc_ids.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(sample_loc_ids);
        const sample_values = try self.sample_values.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(sample_values);
        const mappings = try self.mappings.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(mappings);
        const locations = try self.locations.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(locations);
        const lines = try self.lines.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(lines);
        const functions = try self.functions.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(functions);
        const string_bytes = try self.string_bytes.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(string_bytes);
        const string_spans = try self.string_spans.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(string_spans);

        self.string_map.clearAndFree(self.gpa);

        return .{
            .gpa = self.gpa,
            .sample_types = sample_types,
            .samples = samples,
            .sample_loc_ids = sample_loc_ids,
            .sample_values = sample_values,
            .mappings = mappings,
            .locations = locations,
            .lines = lines,
            .functions = functions,
            .string_bytes = string_bytes,
            .string_spans = string_spans,
            .time_nanos = self.time_nanos,
            .duration_nanos = self.duration_nanos,
            .period_type = self.period_type,
            .period = self.period,
            .total_samples = self.total_samples,
            .dropped_samples = self.dropped_samples,
        };
    }
};

// ============================================================================
// Symbolization & /proc/self/maps Discovery
// ============================================================================

/// Discovers executable memory mappings from `/proc/self/maps` on Linux using raw
/// syscalls (no libc, no `std.Io` dependency). Silently no-ops on failure or non-Linux.
fn populateLinuxMappings(builder: *ProfileBuilder) Allocator.Error!void {
    if (builtin.os.tag != .linux) return;

    const linux = std.os.linux;
    const fd_rc = linux.open("/proc/self/maps", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(builder.gpa);

    var chunk: [4096]u8 = undefined;
    while (true) {
        const n_rc = linux.read(fd, &chunk, chunk.len);
        const err = linux.errno(n_rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) break;
        if (n_rc == 0) break;
        try raw.appendSlice(builder.gpa, chunk[0..n_rc]);
        // Guard against absurdly huge proc maps in pathological environments.
        if (raw.items.len >= 4 * 1024 * 1024) break;
    }

    var line_it = std.mem.splitScalar(u8, raw.items, '\n');
    while (line_it.next()) |line| {
        if (line.len == 0) continue;
        // Format: start-end perms offset dev inode pathname
        var tok = std.mem.tokenizeScalar(u8, line, ' ');
        const range = tok.next() orelse continue;
        const perms = tok.next() orelse continue;
        const offset_str = tok.next() orelse continue;
        _ = tok.next() orelse continue; // dev
        _ = tok.next() orelse continue; // inode
        const path = std.mem.trim(u8, tok.rest(), " \t");

        // Only record executable mappings (`r-xp`, `--xp`, etc.).
        if (perms.len < 3 or perms[2] != 'x') continue;

        const dash = std.mem.indexOfScalar(u8, range, '-') orelse continue;
        const start = std.fmt.parseInt(u64, range[0..dash], 16) catch continue;
        const limit = std.fmt.parseInt(u64, range[dash + 1 ..], 16) catch continue;
        const file_off = std.fmt.parseInt(u64, offset_str, 16) catch 0;

        _ = try builder.addMapping(start, limit, file_off, if (path.len > 0) path else "[anon]");
    }
}

/// Finds the `Mapping.id` whose `[memory_start, memory_limit)` contains `addr`, or `0`.
fn findMappingId(mappings: []const Mapping, addr: u64) u64 {
    for (mappings) |m| {
        if (addr >= m.memory_start and addr < m.memory_limit) return m.id;
    }
    return 0;
}

/// Half-open byte range `[start, end)` validated against an ELF buffer's length.
pub const ElfRange = struct {
    start: usize,
    end: usize,
};

/// Overflow-checked byte range validation for an ELF table (`offset + count * entsize <= data_len`).
///
/// Why: corrupt or adversarial ELF headers can supply `u64` offsets, entry counts, or entry sizes
/// whose sum or product wraps around 64-bit arithmetic; using checked `std.math.mul`/`add`
/// guarantees every subsequent slice into `data` is in bounds without panic or wraparound.
pub fn checkedElfTableRange(offset: u64, count: u64, entsize: u64, data_len: usize) ?ElfRange {
    const total_bytes = std.math.mul(u64, count, entsize) catch return null;
    const end_u64 = std.math.add(u64, offset, total_bytes) catch return null;
    if (end_u64 > data_len) return null;
    return .{
        .start = @intCast(offset),
        .end = @intCast(end_u64),
    };
}

/// Computes the PIE relocation load bias for an executable `PT_LOAD` segment `(ph_vaddr, ph_offset)`
/// by finding the `/proc/self/maps` mapping in `builder` whose path matches `exe_path` and whose
/// mapped file range `[m.file_offset, m.file_offset + (m.memory_limit - m.memory_start))` covers
/// `ph_offset`.
///
/// How: for any byte at file offset `ph_offset`, its runtime address is
/// `m.memory_start + (ph_offset - m.file_offset)`, while its link-time virtual address is
/// `ph_vaddr`; subtracting gives `load_bias = (m.memory_start -% m.file_offset) -% (ph_vaddr -% ph_offset)`.
pub fn computePieLoadBias(
    builder: *const ProfileBuilder,
    exe_path: []const u8,
    ph_vaddr: u64,
    ph_offset: u64,
) ?u64 {
    if (exe_path.len == 0) return null;
    for (builder.mappings.items) |m| {
        if (!std.mem.eql(u8, builder.string(m.filename), exe_path)) continue;
        if (m.memory_limit <= m.memory_start) continue;
        const map_len = m.memory_limit - m.memory_start;
        const map_file_end = std.math.add(u64, m.file_offset, map_len) catch continue;
        if (ph_offset >= m.file_offset and ph_offset < map_file_end) {
            return (m.memory_start -% m.file_offset) -% (ph_vaddr -% ph_offset);
        }
    }
    return null;
}

/// Resolves unique PCs into deduplicated `Location` and `Function` records inside `builder`.
///
/// On Linux, reads `/proc/self/exe` ELF64 `.symtab`/`.strtab` once into a sorted table and
/// binary-searches `addr` (adjusted by PIE load bias from `/proc/self/maps`) in O(log N) time.
/// Why not `std.debug.SelfInfo.getSymbols`: `SelfInfo` acquires global debug-info locks that can
/// self-deadlock under Debug `SafeAllocator` and parses full DWARF (~100x slower). Reading
/// `.symtab` directly is lock-free, works in Debug/ReleaseSafe/ReleaseFast, and gracefully falls
/// back to `"0x<hex>"` when the binary is stripped or on non-Linux platforms.
const Symbolizer = struct {
    const ElfSym = struct {
        start: u64,
        end: u64,
        name: []const u8,
    };

    gpa: Allocator,
    builder: *ProfileBuilder,
    symbolize: bool,
    addr_to_loc: std.AutoHashMapUnmanaged(usize, u64) = .empty,
    fn_key_to_id: std.AutoHashMapUnmanaged(u64, u64) = .empty,
    exe_bytes: ?[]u8 = null,
    syms: std.ArrayList(ElfSym) = .empty,
    load_bias: u64 = 0,
    loaded_elf: bool = false,

    fn init(gpa: Allocator, builder: *ProfileBuilder, symbolize: bool) Symbolizer {
        return .{
            .gpa = gpa,
            .builder = builder,
            .symbolize = symbolize,
        };
    }

    fn deinit(self: *Symbolizer) void {
        self.addr_to_loc.deinit(self.gpa);
        self.fn_key_to_id.deinit(self.gpa);
        self.syms.deinit(self.gpa);
        if (self.exe_bytes) |buf| self.gpa.free(buf);
    }

    /// Lazily reads `/proc/self/exe` once on Linux, validates ELF64 headers with overflow-checked
    /// bounds, computes PIE `load_bias` by matching `/proc/self/exe` against `builder.mappings`,
    /// and builds a sorted flat array of `STT_FUNC` symbol ranges from `.symtab`/`.strtab`.
    ///
    /// Why: reading `.symtab` directly avoids global debug-info locks (no `SafeAllocator`
    /// self-deadlock) and skips DWARF parsing, keeping profile export fast and lock-free.
    /// Any I/O error, stripped binary, or corrupt/truncated ELF table degrades cleanly to hex PCs.
    fn loadSelfElf(self: *Symbolizer) void {
        if (self.loaded_elf) return;
        self.loaded_elf = true;
        if (!self.symbolize or builtin.os.tag != .linux) return;

        const linux = std.os.linux;
        var exe_path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const rl_rc = linux.readlink("/proc/self/exe", &exe_path_buf, exe_path_buf.len);
        const exe_path: []const u8 = if (linux.errno(rl_rc) == .SUCCESS and rl_rc <= exe_path_buf.len)
            exe_path_buf[0..rl_rc]
        else
            "";

        const fd_rc = linux.open("/proc/self/exe", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(fd_rc) != .SUCCESS) return;
        const fd: i32 = @intCast(fd_rc);
        defer _ = linux.close(fd);

        const end_rc = linux.lseek(fd, 0, linux.SEEK.END);
        if (linux.errno(end_rc) != .SUCCESS) return;
        const size_i64: i64 = @bitCast(end_rc);
        if (size_i64 <= 0 or size_i64 > 256 * 1024 * 1024) return;
        if (linux.errno(linux.lseek(fd, 0, linux.SEEK.SET)) != .SUCCESS) return;
        const file_len: usize = @intCast(size_i64);

        const buf = self.gpa.alloc(u8, file_len) catch return;
        var total: usize = 0;
        while (total < file_len) {
            const n_rc = linux.read(fd, buf.ptr + total, file_len - total);
            if (linux.errno(n_rc) != .SUCCESS) {
                self.gpa.free(buf);
                return;
            }
            if (n_rc == 0) break;
            total += n_rc;
        }
        self.exe_bytes = buf;
        const data = buf[0..total];
        if (data.len < @sizeOf(std.elf.Elf64.Ehdr)) return;
        const ehdr = std.mem.bytesToValue(std.elf.Elf64.Ehdr, data[0..@sizeOf(std.elf.Elf64.Ehdr)]);
        if (!std.mem.eql(u8, &ehdr.ident.magic, std.elf.MAGIC)) return;
        if (ehdr.ident.class != .@"64" or ehdr.ident.data != .@"2LSB") return;

        // Determine PIE load bias by matching the first executable PT_LOAD against the
        // `/proc/self/maps` mapping whose path matches `/proc/self/exe`.
        if (ehdr.type == .DYN and ehdr.phentsize >= @sizeOf(std.elf.Elf64.Phdr)) {
            if (checkedElfTableRange(ehdr.phoff, ehdr.phnum, ehdr.phentsize, data.len)) |ph_range| {
                const phentsize: usize = ehdr.phentsize;
                var pi: usize = 0;
                while (pi < ehdr.phnum) : (pi += 1) {
                    const poff = ph_range.start + pi * phentsize;
                    const ph = std.mem.bytesToValue(std.elf.Elf64.Phdr, data[poff .. poff + @sizeOf(std.elf.Elf64.Phdr)]);
                    if (ph.type == .LOAD and ph.flags.X) {
                        if (computePieLoadBias(self.builder, exe_path, ph.vaddr, ph.offset)) |bias| {
                            self.load_bias = bias;
                        }
                        break;
                    }
                }
            }
        }

        if (ehdr.shoff == 0 or ehdr.shnum == 0 or ehdr.shentsize < @sizeOf(std.elf.Elf64.Shdr)) return;
        const sh_range = checkedElfTableRange(ehdr.shoff, ehdr.shnum, ehdr.shentsize, data.len) orelse return;
        const shentsize: usize = ehdr.shentsize;

        var si: usize = 0;
        while (si < ehdr.shnum) : (si += 1) {
            const soff = sh_range.start + si * shentsize;
            const sh = std.mem.bytesToValue(std.elf.Elf64.Shdr, data[soff .. soff + @sizeOf(std.elf.Elf64.Shdr)]);
            if (sh.type != .SYMTAB or sh.entsize < @sizeOf(std.elf.Elf64.Sym)) continue;
            if (sh.link >= ehdr.shnum) continue;
            const sym_range = checkedElfTableRange(sh.offset, 1, sh.size, data.len) orelse continue;

            const str_soff = sh_range.start + @as(usize, @intCast(sh.link)) * shentsize;
            const str_sh = std.mem.bytesToValue(std.elf.Elf64.Shdr, data[str_soff .. str_soff + @sizeOf(std.elf.Elf64.Shdr)]);
            const str_range = checkedElfTableRange(str_sh.offset, 1, str_sh.size, data.len) orelse continue;
            const strtab = data[str_range.start..str_range.end];

            const sym_entsize: usize = @intCast(sh.entsize);
            const count: usize = (sym_range.end - sym_range.start) / sym_entsize;
            var ei: usize = 0;
            while (ei < count) : (ei += 1) {
                const eoff = sym_range.start + ei * sym_entsize;
                const sym = std.mem.bytesToValue(std.elf.Elf64.Sym, data[eoff .. eoff + @sizeOf(std.elf.Elf64.Sym)]);
                if (sym.info.type != .FUNC or sym.value == 0 or sym.size == 0) continue;
                if (sym.name >= strtab.len) continue;
                const name_z = std.mem.sliceTo(strtab[sym.name..], 0);
                if (name_z.len == 0) continue;
                const start = sym.value +% self.load_bias;
                const end = std.math.add(u64, start, sym.size) catch continue;
                self.syms.append(self.gpa, .{
                    .start = start,
                    .end = end,
                    .name = name_z,
                }) catch return;
            }
            break;
        }

        std.mem.sortUnstable(ElfSym, self.syms.items, {}, struct {
            fn lessThan(_: void, a: ElfSym, b: ElfSym) bool {
                return a.start < b.start;
            }
        }.lessThan);
    }

    /// Binary-searches the sorted `self.syms` table in O(log N) for the `STT_FUNC` symbol whose
    /// half-open runtime address range `[start, end)` contains `addr`, or returns `null`.
    fn lookupSym(self: *const Symbolizer, addr: u64) ?[]const u8 {
        const items = self.syms.items;
        if (items.len == 0) return null;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].start <= addr) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo == 0) return null;
        const cand = items[lo - 1];
        if (addr >= cand.start and addr < cand.end) return cand.name;
        return null;
    }

    /// Maps a virtual instruction address `addr` to a deduplicated 1-based `Location.id` in
    /// `self.builder`, lazily loading `/proc/self/exe` `.symtab` on first call and falling back
    /// to `"0x<hex>"` when no symbol covers `addr`.
    fn resolveAddress(self: *Symbolizer, addr: usize) Allocator.Error!u64 {
        if (self.addr_to_loc.get(addr)) |loc_id| return loc_id;
        self.loadSelfElf();

        var hex_buf: [24]u8 = undefined;
        const fn_name: []const u8 = self.lookupSym(@intCast(addr)) orelse
            (std.fmt.bufPrint(&hex_buf, "0x{x}", .{addr}) catch "0x0");
        const file_name: []const u8 = "";
        const line_no: i64 = 0;

        // Deduplicate functions by `(name, filename)`.
        var hasher = std.hash.Wyhash.init(0);
        hasher.update(fn_name);
        hasher.update(&.{0});
        hasher.update(file_name);
        const fn_key = hasher.final();

        const fn_id = if (self.fn_key_to_id.get(fn_key)) |existing|
            existing
        else blk: {
            const id = try self.builder.addFunction(fn_name, fn_name, file_name, line_no);
            try self.fn_key_to_id.put(self.gpa, fn_key, id);
            break :blk id;
        };

        const map_id = findMappingId(self.builder.mappings.items, @intCast(addr));
        const loc_id = try self.builder.addLocation(map_id, @intCast(addr), fn_id, line_no);
        try self.addr_to_loc.put(self.gpa, addr, loc_id);
        return loc_id;
    }
};

// ============================================================================
// Safe Frame-Pointer Unwinder (Async-Signal-Safe & Allocation-Free)
// ============================================================================

/// True only when the target ABI uses the standard `[0] = prev_fp, [1] = ret_addr` frame record
/// layout and frame pointers are not omitted. On all other targets or when `-fomit-frame-pointer`
/// is enabled, unwinding records `first_pc` alone without dereferencing `fp`.
const has_standard_fp_chain: bool = !builtin.omit_frame_pointer and switch (builtin.cpu.arch) {
    .x86, .x86_64, .aarch64 => true,
    else => false,
};

/// Validates that `fp` is a plausibly dereferenceable user-space stack frame pointer before
/// reading `[fp + 0]` and `[fp + @sizeOf(usize)]`.
///
/// Guards against null-page dereferences, misalignment, address wraparound near `maxInt(usize)`,
/// non-canonical / kernel-space 64-bit addresses (`>= 0x0000_8000_0000_0000`), and out-of-stack
/// pointers (`fp < sp` or `fp - sp >= 4 MiB` when `sp != 0`).
fn isValidFramePointer(fp: usize, sp: usize) bool {
    if (fp < 0x10000) return false;
    if ((fp & (@alignOf(usize) - 1)) != 0) return false;
    if (fp > std.math.maxInt(usize) - 2 * @sizeOf(usize)) return false;
    if (@sizeOf(usize) == 8 and fp >= 0x0000_8000_0000_0000) return false;
    if (sp != 0) {
        if (fp < sp) return false;
        if (fp - sp >= 4 * 1024 * 1024) return false;
    }
    return true;
}

/// Safely advances one frame from `cur_fp` to its caller's frame pointer, or returns `0` if
/// frame-pointer walking is disabled or `cur_fp` fails stack bounds validation.
fn callerFramePointer(cur_fp: usize) usize {
    if (!has_standard_fp_chain) return 0;
    if (!isValidFramePointer(cur_fp, cur_fp)) return 0;
    const frame: [*]const usize = @ptrFromInt(cur_fp);
    const next_fp = frame[0];
    if (next_fp <= cur_fp) return 0;
    if (next_fp - cur_fp >= 1024 * 1024) return 0;
    return next_fp;
}

/// Extracts the interrupted thread's stack pointer (`SP`) from a POSIX signal `cpu_context` on
/// supported frame-pointer architectures, or returns `0` when unavailable.
fn extractSp(ctx: *const std.debug.cpu_context.Native) usize {
    return switch (builtin.cpu.arch) {
        .x86_64 => @intCast(ctx.gprs.get(.rsp)),
        .x86 => ctx.gprs.get(.esp),
        .aarch64 => ctx.sp,
        else => 0,
    };
}

/// Walks the native frame-pointer chain starting from `(first_pc, start_fp)` bounded by `sp`
/// into `out_pcs`, returning the number of PCs written.
///
/// Safety invariants (critical inside `SIGPROF` handlers):
/// - Zero allocations, zero locks, zero syscalls, zero DWARF/debug-info calls.
/// - Only dereferences frame pointers on verified `[0] = prev_fp, [1] = ret_addr` ABIs
///   (`x86`, `x86_64`, `aarch64`) when `!builtin.omit_frame_pointer`; otherwise records
///   `first_pc` alone.
/// - Enforces alignment, non-null-page floor (`>= 0x10000`), wraparound ceiling, 64-bit
///   canonical user-space bound (`< 0x0000_8000_0000_0000`), `sp <= fp < sp + 4 MiB` (when
///   `sp != 0`), and strict monotonic upward stack progression (`next_fp > fp and
///   next_fp - fp < 1 MiB`) so omitted or corrupted frame pointers terminate immediately.
pub fn walkFramePointers(first_pc: usize, start_fp: usize, sp: usize, out_pcs: []usize) usize {
    if (out_pcs.len == 0 or first_pc == 0) return 0;

    out_pcs[0] = first_pc;
    var depth: usize = 1;
    if (!has_standard_fp_chain) return depth;

    var fp = start_fp;

    while (depth < out_pcs.len) {
        if (!isValidFramePointer(fp, sp)) break;

        // Verified ABI frame record layout: [0] = prev_fp, [1] = ret_addr.
        const frame: [*]const usize = @ptrFromInt(fp);
        const next_fp = frame[0];
        const ret_addr = frame[1];

        if (ret_addr < 0x1000) break;
        // Subtract 1 so the return address points inside the call instruction for accurate
        // symbol/line attribution (matching Go pprof and std.debug).
        out_pcs[depth] = ret_addr -| 1;
        depth += 1;

        if (next_fp <= fp) break;
        if (next_fp - fp >= 1024 * 1024) break;
        fp = next_fp;
    }

    return depth;
}

/// Returns current wall-clock Unix nanoseconds and monotonic nanoseconds on Linux
/// via raw `clock_gettime` syscalls (falls back to 0 on unsupported platforms).
fn readClocksNs() struct { real_ns: i64, mono_ns: i64 } {
    if (builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var rt: linux.timespec = .{ .sec = 0, .nsec = 0 };
        var mt: linux.timespec = .{ .sec = 0, .nsec = 0 };
        _ = linux.clock_gettime(linux.CLOCK.REALTIME, &rt);
        _ = linux.clock_gettime(linux.CLOCK.MONOTONIC, &mt);
        return .{
            .real_ns = @as(i64, @intCast(rt.sec)) * 1_000_000_000 + @as(i64, @intCast(rt.nsec)),
            .mono_ns = @as(i64, @intCast(mt.sec)) * 1_000_000_000 + @as(i64, @intCast(mt.nsec)),
        };
    }
    return .{ .real_ns = 0, .mono_ns = 0 };
}

// ============================================================================
// Zero-Privilege CPU Profiler (`CpuProfile`)
// ============================================================================

/// Zero-privilege CPU profiler driven by Linux `SIGPROF` + `ITIMER_PROF`.
///
/// Why this design:
/// - Works with `perf_event_paranoid = 4` and inside unprivileged Docker/Kubernetes containers
///   without `CAP_PERFMON` or `perf_event_open`.
/// - The signal handler is 100% async-signal-safe: it performs zero allocations, zero locks,
///   and zero syscalls, recording interrupted PC + frame-pointer-unwound stack into a static
///   lock-free ring buffer with per-slot atomic state (`0=free`, `1=writing`, `2=ready`).
/// - An `in_handler` atomic reference count ensures `stop()` waits for any concurrent thread
///   already inside `sigprofHandler` to exit before draining slots and restoring `sigaction`.
pub const CpuProfile = struct {
    /// Configuration for `CpuProfile.start`.
    pub const Options = struct {
        /// Sampling frequency in Hz (valid range: `1..4000`, default `250`).
        hz: u32 = 250,
        /// Resolve PCs via lock-free `/proc/self/exe` ELF64 `.symtab`/`.strtab` lookup and
        /// `/proc/self/maps` mapping discovery on `stop()`.
        symbolize: bool = true,
    };

    pub const StartError = error{
        Unsupported,
        InvalidFrequency,
        AlreadyRunning,
        SigactionFailed,
        SetitimerFailed,
    };

    pub const StopError = Allocator.Error || error{
        AlreadyStopped,
    };

    const ring_capacity: usize = 4096;
    const ring_mask: usize = ring_capacity - 1;

    const SampleSlot = struct {
        /// Slot publication state: `0 = free`, `1 = writing`, `2 = ready`.
        state: std.atomic.Value(u32) = .init(0),
        depth: u32 = 0,
        pcs: [max_stack_depth]usize = undefined,
    };

    /// Exact Linux kernel `struct __kernel_old_timeval` layout (`__kernel_long_t` = `isize`).
    /// Using `isize` matches the `setitimer` syscall ABI on both 32-bit and 64-bit Linux.
    const KernelOldTimeval = extern struct {
        sec: isize,
        usec: isize,
    };

    /// Exact Linux kernel `struct __kernel_old_itimerval` layout (`__kernel_old_timeval`, NOT
    /// `itimerspec`!). `std.os.linux.setitimer` is typed with `itimerspec` (`nsec`), whereas the
    /// kernel expects microseconds and returns `EINVAL` if `usec >= 1_000_000`.
    const Itimerval = extern struct {
        it_interval: KernelOldTimeval,
        it_value: KernelOldTimeval,
    };

    // Static BSS ring buffer & state (demand-paged; zero RSS until CpuProfile.start is called).
    // State: 0 = idle, 1 = running, 2 = stopping, 3 = initializing.
    var g_active: std.atomic.Value(u32) = .init(0);
    var g_in_handler: std.atomic.Value(u32) = .init(0);
    var g_write_idx: std.atomic.Value(u64) = .init(0);
    var g_dropped: std.atomic.Value(u64) = .init(0);
    var g_slots: [ring_capacity]SampleSlot = @splat(.{});
    var g_prev_sigaction: if (builtin.os.tag == .linux) std.os.linux.Sigaction else void = undefined;

    gpa: Allocator,
    options: Options,
    start_real_ns: i64,
    start_mono_ns: i64,
    stopped: bool = false,

    /// Safely restores the previous `SIGPROF` action without ever re-installing `SIG_DFL`.
    ///
    /// Why: `SIG_DFL` for `SIGPROF` terminates the process. Even after disarming `ITIMER_PROF`,
    /// another thread may still have an in-flight `SIGPROF` pending delivery; keeping
    /// `sigprofHandler` installed is completely safe because it returns immediately when
    /// `g_active != 1`.
    fn restoreSigprofAction() void {
        const linux = std.os.linux;
        if (g_prev_sigaction.handler.handler == linux.SIG.DFL) return;
        if (g_prev_sigaction.handler.sigaction == sigprofHandler) return;
        _ = linux.sigaction(linux.SIG.PROF, &g_prev_sigaction, null);
    }

    /// Installs the async-signal-safe `SIGPROF` handler and arms `ITIMER_PROF` at `options.hz`.
    ///
    /// Rejects invalid frequencies (`< 1` or `> 4000`), concurrent active profilers
    /// (`error.AlreadyRunning`), and non-Linux targets (`error.Unsupported`).
    pub fn start(gpa: Allocator, options: Options) StartError!CpuProfile {
        if (builtin.os.tag != .linux) return error.Unsupported;
        if (options.hz < 1 or options.hz > 4000) return error.InvalidFrequency;

        // Transition idle (0) -> initializing (3) so any stray SIGPROF delivered while we reset
        // the ring buffer or install sigaction observes state != 1 and exits immediately.
        if (g_active.cmpxchgStrong(0, 3, .seq_cst, .seq_cst) != null) {
            return error.AlreadyRunning;
        }

        // Reset ring buffer cleanly while in state 3 before publishing running state.
        g_write_idx.store(0, .monotonic);
        g_dropped.store(0, .monotonic);
        for (&g_slots) |*slot| {
            slot.state.store(0, .monotonic);
            slot.depth = 0;
        }

        const linux = std.os.linux;
        const sa: linux.Sigaction = .{
            .handler = .{ .sigaction = sigprofHandler },
            .mask = linux.sigemptyset(),
            .flags = linux.SA.SIGINFO | linux.SA.RESTART,
        };
        if (linux.errno(linux.sigaction(linux.SIG.PROF, &sa, &g_prev_sigaction)) != .SUCCESS) {
            g_active.store(0, .seq_cst);
            return error.SigactionFailed;
        }

        const interval_us: i64 = @divTrunc(1_000_000, @as(i64, options.hz));
        const tv: KernelOldTimeval = if (interval_us >= 1_000_000)
            .{ .sec = @intCast(@divTrunc(interval_us, 1_000_000)), .usec = @intCast(@mod(interval_us, 1_000_000)) }
        else
            .{ .sec = 0, .usec = @intCast(interval_us) };

        // Publish running state (1) with seq_cst right before arming ITIMER_PROF.
        g_active.store(1, .seq_cst);

        const itv: Itimerval = .{ .it_interval = tv, .it_value = tv };
        const timer_rc = linux.syscall3(
            .setitimer,
            @as(u32, @bitCast(@intFromEnum(linux.ITIMER.PROF))),
            @intFromPtr(&itv),
            0,
        );
        if (linux.errno(timer_rc) != .SUCCESS) {
            // Dekker shutdown: stop accepting samples, safely restore handler, drain any
            // concurrent handler invocation, then return to idle (0).
            g_active.store(2, .seq_cst);
            restoreSigprofAction();
            while (g_in_handler.load(.seq_cst) != 0) {
                std.atomic.spinLoopHint();
            }
            g_active.store(0, .seq_cst);
            return error.SetitimerFailed;
        }

        const clocks = readClocksNs();
        return .{
            .gpa = gpa,
            .options = options,
            .start_real_ns = clocks.real_ns,
            .start_mono_ns = clocks.mono_ns,
            .stopped = false,
        };
    }

    /// Disarms `ITIMER_PROF`, safely restores the previous `SIGPROF` action (never `SIG_DFL`),
    /// waits for any in-flight signal handler to finish via a `seq_cst` Dekker handshake,
    /// aggregates all captured stacks, and returns an owned `Profile`.
    pub fn stop(self: *CpuProfile) StopError!Profile {
        if (self.stopped) return error.AlreadyStopped;
        self.stopped = true;

        if (builtin.os.tag != .linux) unreachable;
        const linux = std.os.linux;

        // 1. Dekker handshake step 1: publish stopping state (2) with seq_cst so every handler
        //    entering after this point sees state != 1 and exits without touching ring slots.
        g_active.store(2, .seq_cst);

        // 2. Disarm ITIMER_PROF and restore previous SIGPROF handler (never SIG_DFL).
        const zero_itv: Itimerval = .{
            .it_interval = .{ .sec = 0, .usec = 0 },
            .it_value = .{ .sec = 0, .usec = 0 },
        };
        _ = linux.syscall3(
            .setitimer,
            @as(u32, @bitCast(@intFromEnum(linux.ITIMER.PROF))),
            @intFromPtr(&zero_itv),
            0,
        );
        restoreSigprofAction();

        // 3. Dekker handshake step 2: wait until all threads already inside `sigprofHandler`
        //    have exited. Paired with `g_in_handler.fetchAdd(1, .seq_cst)` -> `g_active.load(.seq_cst)`.
        while (g_in_handler.load(.seq_cst) != 0) {
            std.atomic.spinLoopHint();
        }

        const end_clocks = readClocksNs();
        const duration_ns = @max(@as(i64, 1), end_clocks.mono_ns - self.start_mono_ns);
        const written_total = g_write_idx.load(.acquire);
        const dropped_total = g_dropped.load(.acquire);
        const slot_count: usize = @intCast(@min(written_total, ring_capacity));

        // 4. Aggregate identical stack traces from the ring buffer into local storage,
        //    then release `g_active` so another profiler session can start immediately.
        const StackEntry = struct {
            pcs: [max_stack_depth]usize,
            depth: u32,
            count: i64,
        };
        var agg_stacks: std.ArrayList(StackEntry) = .empty;
        defer agg_stacks.deinit(self.gpa);

        const StackHashCtx = struct {
            entries: *const std.ArrayList(StackEntry),
            pub fn hash(ctx: @This(), idx: u32) u64 {
                const e = ctx.entries.items[idx];
                return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(e.pcs[0..e.depth]));
            }
            pub fn eql(ctx: @This(), a: u32, b: u32) bool {
                const ea = ctx.entries.items[a];
                const eb = ctx.entries.items[b];
                return std.mem.eql(usize, ea.pcs[0..ea.depth], eb.pcs[0..eb.depth]);
            }
        };
        const StackSliceAdapter = struct {
            entries: *const std.ArrayList(StackEntry),
            pub fn hash(_: @This(), pcs: []const usize) u64 {
                return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(pcs));
            }
            pub fn eql(ctx: @This(), pcs: []const usize, idx: u32) bool {
                const e = ctx.entries.items[idx];
                return std.mem.eql(usize, pcs, e.pcs[0..e.depth]);
            }
        };

        var stack_map: std.HashMapUnmanaged(u32, void, StackHashCtx, std.hash_map.default_max_load_percentage) = .empty;
        defer stack_map.deinit(self.gpa);

        var total_samples: u64 = 0;
        {
            defer g_active.store(0, .seq_cst);

            var i: usize = 0;
            while (i < slot_count) : (i += 1) {
                const slot = &g_slots[i];
                if (slot.state.load(.acquire) != 2) continue;
                const depth: usize = @min(@as(usize, slot.depth), max_stack_depth);
                if (depth == 0) {
                    slot.state.store(0, .release);
                    continue;
                }
                const pcs = slot.pcs[0..depth];
                total_samples += 1;

                const adapter: StackSliceAdapter = .{ .entries = &agg_stacks };
                if (stack_map.getKeyAdapted(pcs, adapter)) |existing_idx| {
                    agg_stacks.items[existing_idx].count += 1;
                } else {
                    var entry: StackEntry = .{
                        .pcs = undefined,
                        .depth = @intCast(depth),
                        .count = 1,
                    };
                    @memcpy(entry.pcs[0..depth], pcs);
                    const new_idx: u32 = @intCast(agg_stacks.items.len);
                    try agg_stacks.append(self.gpa, entry);
                    try stack_map.putContext(self.gpa, new_idx, {}, .{ .entries = &agg_stacks });
                }

                slot.state.store(0, .release);
            }
        }

        // 5. Build standard pprof Profile with mappings and symbolization.
        var builder = try ProfileBuilder.init(self.gpa);
        errdefer builder.deinit();

        const period_ns: i64 = @divTrunc(1_000_000_000, @as(i64, self.options.hz));
        try builder.addSampleType("samples", "count");
        try builder.addSampleType("cpu", "nanoseconds");
        try builder.setPeriod("cpu", "nanoseconds", period_ns);
        builder.setTimeNanos(self.start_real_ns);
        builder.setDurationNanos(duration_ns);
        builder.total_samples = total_samples;
        builder.dropped_samples = dropped_total;

        if (self.options.symbolize) {
            try populateLinuxMappings(&builder);
        }

        var sym = Symbolizer.init(self.gpa, &builder, self.options.symbolize);
        defer sym.deinit();

        var loc_buf: [max_stack_depth]u64 = undefined;
        for (agg_stacks.items) |entry| {
            const pcs = entry.pcs[0..entry.depth];
            for (pcs, 0..) |pc, k| {
                loc_buf[k] = try sym.resolveAddress(pc);
            }
            try builder.addSample(
                loc_buf[0..pcs.len],
                &.{ entry.count, entry.count * period_ns },
            );
        }

        return builder.finish();
    }

    /// Async-signal-safe `SIGPROF` handler.
    ///
    /// Performs zero allocations, zero locks, and zero syscalls. Extracts the interrupted
    /// register state via `std.debug.cpu_context.fromPosixSignalContext`, claims a slot in
    /// `g_slots` with atomic CAS, unwinds frame pointers safely, and publishes the slot.
    fn sigprofHandler(
        sig: std.os.linux.SIG,
        info: *const std.os.linux.siginfo_t,
        uctx_ptr: ?*anyopaque,
    ) callconv(.c) void {
        _ = sig;
        _ = info;

        // Dekker handshake: unconditionally increment `g_in_handler` with seq_cst BEFORE reading
        // `g_active` with seq_cst so `stop()` can never observe `g_in_handler == 0` while this
        // handler observes `g_active == 1`.
        _ = g_in_handler.fetchAdd(1, .seq_cst);
        defer _ = g_in_handler.fetchSub(1, .seq_cst);

        if (g_active.load(.seq_cst) != 1) return;

        const ctx = std.debug.cpu_context.fromPosixSignalContext(uctx_ptr) orelse return;
        const pc = ctx.getPc();
        const fp = ctx.getFp();
        const sp = extractSp(&ctx);
        if (pc == 0) return;

        // Reserve a slot without wrapping past `ring_capacity`.
        const cur_w = g_write_idx.load(.monotonic);
        if (cur_w >= ring_capacity) {
            _ = g_dropped.fetchAdd(1, .monotonic);
            return;
        }
        const idx = g_write_idx.fetchAdd(1, .acq_rel);
        if (idx >= ring_capacity) {
            _ = g_dropped.fetchAdd(1, .monotonic);
            return;
        }

        const slot = &g_slots[@intCast(idx & ring_mask)];
        if (slot.state.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) {
            _ = g_dropped.fetchAdd(1, .monotonic);
            return;
        }

        const depth = walkFramePointers(pc, fp, sp, &slot.pcs);
        slot.depth = @intCast(depth);
        slot.state.store(2, .release);
    }
};

// ============================================================================
// Lightweight Futex/Spin Mutex (Zero `std.Io` Dependency Inside Allocator)
// ============================================================================

/// Minimal 4-byte atomic mutex usable inside `Allocator.VTable` callbacks where no
/// `std.Io` handle is available. Uses `linux.futex` wait/wake on contention on Linux
/// and spin-hint fallback on other platforms.
const RawMutex = struct {
    /// `0` = unlocked, `1` = locked (uncontended), `2` = locked (contended).
    state: std.atomic.Value(u32) = .init(0),

    fn lock(self: *RawMutex) void {
        if (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
        self.lockSlow();
    }

    fn lockSlow(self: *RawMutex) void {
        if (builtin.os.tag == .linux) {
            const linux = std.os.linux;
            while (true) {
                var c = self.state.load(.monotonic);
                if (c == 0) {
                    if (self.state.cmpxchgWeak(0, 2, .acquire, .monotonic) == null) return;
                    continue;
                }
                if (c != 2) {
                    c = self.state.swap(2, .acquire);
                    if (c == 0) return;
                }
                _ = linux.futex_4arg(
                    &self.state.raw,
                    .{ .cmd = .WAIT, .private = true },
                    2,
                    null,
                );
            }
        } else {
            while (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
                std.atomic.spinLoopHint();
            }
        }
    }

    fn unlock(self: *RawMutex) void {
        if (self.state.swap(0, .release) == 2) {
            if (builtin.os.tag == .linux) {
                const linux = std.os.linux;
                _ = linux.futex_3arg(
                    &self.state.raw,
                    .{ .cmd = .WAKE, .private = true },
                    1,
                );
            }
        }
    }
};

// ============================================================================
// Heap / Allocator Profiler (`AllocProfiler`)
// ============================================================================

/// Thread-safe `std.mem.Allocator` wrapper that tracks Go-style heap profiles per call stack.
///
/// Tracks all 4 standard Go pprof heap metrics:
/// 1. `alloc_objects` (`count`)
/// 2. `alloc_space` (`bytes`)
/// 3. `inuse_objects` (`count`)
/// 4. `inuse_space` (`bytes`)
///
/// Modes:
/// - `sample_rate == 0`: exact 100% accounting of every `alloc`, `resize`, `remap`, and `free`.
/// - `sample_rate > 0`: Go-style Poisson/geometric byte-interval sampling (e.g. `512 * 1024`)
///   using a deterministic integer xorshift64* PRNG with zero float dependency.
///
/// All internal tracking tables allocate directly from `backing`, never re-entering
/// `AllocProfiler`, guaranteeing freedom from infinite recursion.
pub const AllocProfiler = struct {
    /// Configuration for `AllocProfiler.init`.
    pub const Options = struct {
        /// `0` = exact 100% mode; `> 0` = average bytes between sampled allocations.
        sample_rate: usize = 0,
        /// Deterministic seed for Poisson byte-interval sampling (must be non-zero; 0 uses default).
        seed: u64 = 0x9e37_79b9_7f4a_7c15,
        /// Maximum stack frames recorded per allocation site (clamped to `1..max_stack_depth`).
        max_stack_depth: u32 = 32,
        /// Resolve PCs via lock-free `/proc/self/exe` ELF64 `.symtab`/`.strtab` lookup and
        /// `/proc/self/maps` mapping discovery on `snapshot()`.
        symbolize: bool = true,
    };

    /// Aggregate heap counters across all recorded call stacks.
    pub const Totals = struct {
        alloc_objects: i64 = 0,
        alloc_space: i64 = 0,
        inuse_objects: i64 = 0,
        inuse_space: i64 = 0,
    };

    const StackRecord = struct {
        pc_start: u32,
        pc_len: u16,
        alloc_objects: i64 = 0,
        alloc_space: i64 = 0,
        inuse_objects: i64 = 0,
        inuse_space: i64 = 0,
    };

    const LiveAlloc = struct {
        stack_idx: u32,
        /// Actual byte size of the allocation (for resize/remap delta calculation).
        raw_size: usize,
        /// Attributed object count (1 in exact mode, upscaled in sampled mode).
        objects: i64,
        /// Attributed byte size (`raw_size` in exact mode, upscaled in sampled mode).
        attributed_size: i64,
    };

    const StackIndexCtx = struct {
        pc_pool: *const std.ArrayList(usize),
        records: *const std.ArrayList(StackRecord),

        pub fn hash(ctx: @This(), idx: u32) u64 {
            const r = ctx.records.items[idx];
            const pcs = ctx.pc_pool.items[r.pc_start..][0..r.pc_len];
            return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(pcs));
        }

        pub fn eql(ctx: @This(), a: u32, b: u32) bool {
            const ra = ctx.records.items[a];
            const rb = ctx.records.items[b];
            return std.mem.eql(
                usize,
                ctx.pc_pool.items[ra.pc_start..][0..ra.pc_len],
                ctx.pc_pool.items[rb.pc_start..][0..rb.pc_len],
            );
        }
    };

    const StackSliceAdapter = struct {
        pc_pool: *const std.ArrayList(usize),
        records: *const std.ArrayList(StackRecord),

        pub fn hash(_: @This(), pcs: []const usize) u64 {
            return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(pcs));
        }

        pub fn eql(ctx: @This(), pcs: []const usize, idx: u32) bool {
            const r = ctx.records.items[idx];
            return std.mem.eql(usize, pcs, ctx.pc_pool.items[r.pc_start..][0..r.pc_len]);
        }
    };

    backing: Allocator,
    options: Options,
    mutex: RawMutex = .{},
    rng_state: u64,
    next_sample_bytes: isize,
    start_real_ns: i64,
    start_mono_ns: i64,

    pc_pool: std.ArrayList(usize) = .empty,
    records: std.ArrayList(StackRecord) = .empty,
    stack_map: std.HashMapUnmanaged(u32, void, StackIndexCtx, std.hash_map.default_max_load_percentage) = .empty,
    live_allocs: std.AutoHashMapUnmanaged(usize, LiveAlloc) = .empty,

    /// Initializes an `AllocProfiler` wrapping `backing`.
    pub fn init(backing: Allocator, options: Options) AllocProfiler {
        const seed = if (options.seed == 0) 0x9e37_79b9_7f4a_7c15 else options.seed;
        const clocks = readClocksNs();
        var self: AllocProfiler = .{
            .backing = backing,
            .options = options,
            .rng_state = seed,
            .next_sample_bytes = 0,
            .start_real_ns = clocks.real_ns,
            .start_mono_ns = clocks.mono_ns,
        };
        if (options.sample_rate > 0) {
            self.next_sample_bytes = self.drawSampleInterval();
        }
        return self;
    }

    /// Releases all internal tracking tables back to `self.backing`.
    pub fn deinit(self: *AllocProfiler) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        self.live_allocs.deinit(self.backing);
        self.stack_map.deinit(self.backing);
        self.records.deinit(self.backing);
        self.pc_pool.deinit(self.backing);
    }

    /// Returns the instrumented `std.mem.Allocator` interface.
    pub fn allocator(self: *AllocProfiler) Allocator {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    /// Returns aggregate `alloc_objects`, `alloc_space`, `inuse_objects`, and `inuse_space`.
    pub fn stats(self: *AllocProfiler) Totals {
        self.mutex.lock();
        defer self.mutex.unlock();

        var totals: Totals = .{};
        for (self.records.items) |r| {
            totals.alloc_objects +|= r.alloc_objects;
            totals.alloc_space +|= r.alloc_space;
            totals.inuse_objects +|= r.inuse_objects;
            totals.inuse_space +|= r.inuse_space;
        }
        return totals;
    }

    /// Builds a standard Go-compatible heap `Profile` snapshot containing all 4 sample types
    /// (`alloc_objects`, `alloc_space`, `inuse_objects`, `inuse_space`).
    ///
    /// Copies the stack records under the mutex and releases the lock before performing
    /// symbolization so concurrent allocations on other threads are never stalled by ELF I/O.
    pub fn snapshot(self: *AllocProfiler, gpa: Allocator) Allocator.Error!Profile {
        var records_copy: std.ArrayList(StackRecord) = .empty;
        defer records_copy.deinit(gpa);
        var pcs_copy: std.ArrayList(usize) = .empty;
        defer pcs_copy.deinit(gpa);

        {
            self.mutex.lock();
            defer self.mutex.unlock();
            try records_copy.appendSlice(gpa, self.records.items);
            try pcs_copy.appendSlice(gpa, self.pc_pool.items);
        }

        const now_clocks = readClocksNs();
        const duration_ns = @max(@as(i64, 1), now_clocks.mono_ns - self.start_mono_ns);

        var builder = try ProfileBuilder.init(gpa);
        errdefer builder.deinit();

        try builder.addSampleType("alloc_objects", "count");
        try builder.addSampleType("alloc_space", "bytes");
        try builder.addSampleType("inuse_objects", "count");
        try builder.addSampleType("inuse_space", "bytes");
        try builder.setPeriod("space", "bytes", if (self.options.sample_rate == 0) 1 else @intCast(self.options.sample_rate));
        builder.setTimeNanos(now_clocks.real_ns);
        builder.setDurationNanos(duration_ns);

        if (self.options.symbolize) {
            try populateLinuxMappings(&builder);
        }

        var sym = Symbolizer.init(gpa, &builder, self.options.symbolize);
        defer sym.deinit();

        var loc_buf: [max_stack_depth]u64 = undefined;
        var total_groups: u64 = 0;

        for (records_copy.items) |r| {
            if (r.alloc_objects == 0 and r.inuse_objects == 0) continue;
            const pcs = pcs_copy.items[r.pc_start..][0..r.pc_len];
            for (pcs, 0..) |pc, k| {
                loc_buf[k] = try sym.resolveAddress(pc);
            }
            try builder.addSample(
                loc_buf[0..pcs.len],
                &.{ r.alloc_objects, r.alloc_space, r.inuse_objects, r.inuse_space },
            );
            total_groups += 1;
        }
        builder.total_samples = total_groups;

        return builder.finish();
    }

    /// Deterministic xorshift64* PRNG (zero float dependency).
    fn nextRand(self: *AllocProfiler) u64 {
        var x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        return x *% 2685821657736338717;
    }

    /// Draws an integer approximation of an exponential (Poisson inter-arrival) byte count
    /// with mean `sample_rate`, using zero floating-point operations:
    /// `-ln(U) = ln(2) * (-log2(U))`, where `-log2(U)` is approximated from `@clz(r)` plus
    /// 8 bits of linear mantissa interpolation.
    fn drawSampleInterval(self: *AllocProfiler) isize {
        const rate: u64 = @max(@as(u64, 1), @as(u64, self.options.sample_rate));
        const r = self.nextRand() | 1;
        // Integer part of -log2(U) in [0..63], scaled by 256 for 8-bit fractional precision.
        const lz: u64 = @clz(r);
        // Extract 8 bits below the leading 1 for smooth fractional interpolation.
        const shifted = r << @intCast(lz);
        const frac: u64 = 255 - ((shifted >> 55) & 0xff);
        const neg_log2_fp8: u64 = (lz << 8) + frac;
        // Multiply by ln(2) ≈ 177 / 256 (0.6914 vs 0.6931), clamped to at least 1 byte.
        const scaled: u128 = (@as(u128, rate) * @as(u128, neg_log2_fp8) * 177) >> 16;
        const clamped: u64 = @intCast(@min(@max(scaled, 1), @as(u128, std.math.maxInt(isize) / 2)));
        return @intCast(clamped);
    }

    /// Looks up or inserts `pcs` into `self.records` (caller must hold `self.mutex`).
    fn internStackLocked(self: *AllocProfiler, pcs: []const usize) ?u32 {
        const adapter: StackSliceAdapter = .{
            .pc_pool = &self.pc_pool,
            .records = &self.records,
        };
        if (self.stack_map.getKeyAdapted(pcs, adapter)) |idx| return idx;

        const pc_start: u32 = @intCast(self.pc_pool.items.len);
        self.pc_pool.appendSlice(self.backing, pcs) catch return null;
        const new_idx: u32 = @intCast(self.records.items.len);
        self.records.append(self.backing, .{
            .pc_start = pc_start,
            .pc_len = @intCast(pcs.len),
        }) catch {
            self.pc_pool.items.len = pc_start;
            return null;
        };
        self.stack_map.putContext(self.backing, new_idx, {}, .{
            .pc_pool = &self.pc_pool,
            .records = &self.records,
        }) catch {
            _ = self.records.pop();
            self.pc_pool.items.len = pc_start;
            return null;
        };
        return new_idx;
    }

    /// Computes the updated attributed byte size for a live allocation resized/remapped from
    /// `old_raw` bytes (currently attributed `old_attr` bytes) to `new_len` bytes.
    ///
    /// Why: in sampled mode, a small sampled allocation (e.g. 8 B with `objects = 65536` at
    /// `sample_rate = 512 KiB`) grown to 16 MiB must NOT multiply `objects * new_len` (which
    /// would overflow `i64` or attribute 1 TiB). Adding the raw growth delta (`new_len - old_raw`)
    /// when growing and scaling proportionally when shrinking is exact when `old_attr == old_raw`
    /// (exact mode) and overflow-free via `u128` clamping in sampled mode.
    fn computeResizedAttribution(old_raw: usize, old_attr: i64, new_len: usize) i64 {
        const max_i64: u128 = @intCast(std.math.maxInt(i64));
        const old_attr_u: u128 = @intCast(@max(@as(i64, 0), old_attr));
        if (new_len == 0) return 0;
        if (new_len >= old_raw) {
            const delta: u128 = @as(u128, new_len - old_raw);
            return @intCast(@min(old_attr_u + delta, max_i64));
        }
        if (old_raw == 0) return @intCast(@min(@as(u128, new_len), max_i64));
        const scaled: u128 = (old_attr_u * @as(u128, new_len)) / @as(u128, old_raw);
        return @intCast(@min(scaled, max_i64));
    }

    const vtable: Allocator.VTable = .{
        .alloc = allocFn,
        .resize = resizeFn,
        .remap = remapFn,
        .free = freeFn,
    };

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *AllocProfiler = @ptrCast(@alignCast(ctx));
        const ptr = self.backing.rawAlloc(len, alignment, ret_addr) orelse return null;
        if (len == 0) return ptr;

        const max_d: usize = @max(@as(usize, 1), @min(@as(usize, self.options.max_stack_depth), max_stack_depth));
        var pcs_buf: [max_stack_depth]usize = undefined;

        self.mutex.lock();
        defer self.mutex.unlock();

        const max_i64_u128: u128 = @intCast(std.math.maxInt(i64));
        var objects: i64 = 1;
        var attributed_size: i64 = @intCast(@min(@as(u128, len), max_i64_u128));

        if (self.options.sample_rate > 0) {
            self.next_sample_bytes -= @intCast(@min(len, std.math.maxInt(isize) / 2));
            if (self.next_sample_bytes > 0) {
                return ptr;
            }
            // Memoryless Poisson reset: a single O(1) draw avoids spinning `len / rate` times
            // under `self.mutex` when a large allocation exceeds `sample_rate`.
            self.next_sample_bytes = self.drawSampleInterval();
            const rate_u128: u128 = self.options.sample_rate;
            const len_u128: u128 = len;
            if (len_u128 < rate_u128) {
                const obj_u128 = @max(@as(u128, 1), (rate_u128 + (len_u128 >> 1)) / len_u128);
                const attr_u128 = obj_u128 * len_u128;
                objects = @intCast(@min(obj_u128, max_i64_u128));
                attributed_size = @intCast(@min(attr_u128, max_i64_u128));
            }
        }

        const my_fp = @frameAddress();
        const first_pc = if (ret_addr != 0) ret_addr -| 1 else @returnAddress() -| 1;
        // Advance one frame past `allocFn` so `allocFn`'s own return address is not duplicated
        // behind `first_pc` when walking caller frames.
        const start_fp = if (max_d > 1) callerFramePointer(my_fp) else 0;
        var depth = walkFramePointers(first_pc, start_fp, my_fp, pcs_buf[0..max_d]);
        if (depth == 0) {
            pcs_buf[0] = first_pc;
            depth = 1;
        }
        const stack_idx = self.internStackLocked(pcs_buf[0..depth]) orelse return ptr;

        self.live_allocs.put(self.backing, @intFromPtr(ptr), .{
            .stack_idx = stack_idx,
            .raw_size = len,
            .objects = objects,
            .attributed_size = attributed_size,
        }) catch return ptr;

        const rec = &self.records.items[stack_idx];
        rec.alloc_objects +|= objects;
        rec.alloc_space +|= attributed_size;
        rec.inuse_objects +|= objects;
        rec.inuse_space +|= attributed_size;
        return ptr;
    }

    fn resizeFn(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ret_addr: usize,
    ) bool {
        const self: *AllocProfiler = @ptrCast(@alignCast(ctx));
        if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) return false;

        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.live_allocs.getPtr(@intFromPtr(memory.ptr))) |live| {
            const rec = &self.records.items[live.stack_idx];
            const old_attr = live.attributed_size;
            const new_attr = computeResizedAttribution(live.raw_size, old_attr, new_len);

            if (new_attr > old_attr) {
                const delta = new_attr - old_attr;
                rec.alloc_space +|= delta;
                rec.inuse_space +|= delta;
            } else if (old_attr > new_attr) {
                const delta = old_attr - new_attr;
                rec.inuse_space = @max(@as(i64, 0), rec.inuse_space - delta);
            }
            live.raw_size = new_len;
            live.attributed_size = new_attr;
        }
        return true;
    }

    fn remapFn(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ret_addr: usize,
    ) ?[*]u8 {
        const self: *AllocProfiler = @ptrCast(@alignCast(ctx));
        const old_addr = @intFromPtr(memory.ptr);

        // Remove the old pointer entry BEFORE calling `backing.rawRemap` so that if `rawRemap`
        // moves the allocation and another thread immediately reuses `old_addr`, we cannot
        // mistakenly remove the other thread's new `live_allocs` entry (pointer-reuse ABA).
        const saved_live: ?LiveAlloc = blk: {
            self.mutex.lock();
            defer self.mutex.unlock();
            break :blk if (self.live_allocs.fetchRemove(old_addr)) |kv| kv.value else null;
        };

        const new_ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse {
            if (saved_live) |live| {
                self.mutex.lock();
                defer self.mutex.unlock();
                self.live_allocs.put(self.backing, old_addr, live) catch {
                    const rec = &self.records.items[live.stack_idx];
                    rec.inuse_objects = @max(@as(i64, 0), rec.inuse_objects - live.objects);
                    rec.inuse_space = @max(@as(i64, 0), rec.inuse_space - live.attributed_size);
                };
            }
            return null;
        };

        if (saved_live) |orig| {
            self.mutex.lock();
            defer self.mutex.unlock();

            var live = orig;
            const rec = &self.records.items[live.stack_idx];
            const old_attr = live.attributed_size;
            const new_attr = computeResizedAttribution(live.raw_size, old_attr, new_len);

            if (new_attr > old_attr) {
                const delta = new_attr - old_attr;
                rec.alloc_space +|= delta;
                rec.inuse_space +|= delta;
            } else if (old_attr > new_attr) {
                const delta = old_attr - new_attr;
                rec.inuse_space = @max(@as(i64, 0), rec.inuse_space - delta);
            }
            live.raw_size = new_len;
            live.attributed_size = new_attr;

            self.live_allocs.put(self.backing, @intFromPtr(new_ptr), live) catch {
                // If tracking table OOMs, undo inuse attribution so stats never drift permanently.
                rec.inuse_objects = @max(@as(i64, 0), rec.inuse_objects - live.objects);
                rec.inuse_space = @max(@as(i64, 0), rec.inuse_space - live.attributed_size);
            };
        }
        return new_ptr;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *AllocProfiler = @ptrCast(@alignCast(ctx));

        // Remove `memory.ptr` from `live_allocs` and decrement `inuse_*` BEFORE returning the
        // address to `backing.rawFree`, preventing another thread from reusing the address and
        // having its freshly-inserted tracking entry deleted (pointer-reuse ABA).
        {
            self.mutex.lock();
            defer self.mutex.unlock();

            if (self.live_allocs.fetchRemove(@intFromPtr(memory.ptr))) |kv| {
                const live = kv.value;
                const rec = &self.records.items[live.stack_idx];
                rec.inuse_objects = @max(@as(i64, 0), rec.inuse_objects - live.objects);
                rec.inuse_space = @max(@as(i64, 0), rec.inuse_space - live.attributed_size);
            }
        }

        self.backing.rawFree(memory, alignment, ret_addr);
    }
};
