//! Permanent 8-kernel runtime benchmark for ZestOpt (`-OReleaseFast -fno-llvm` vs `-fllvm`).
//!
//! Includes 4 tight numeric kernels + 4 realistic macro-kernels (Lexer, HashMap, AST Eval, Sort/Merge).
//!
//! Run with:
//!   ./zig-out/bin/zig build-exe -OReleaseFast -fno-llvm zest-tests/bench.zig -femit-bin=/tmp/zest_bench && /tmp/zest_bench
//!   zig build-exe -OReleaseFast -fllvm zest-tests/bench.zig -femit-bin=/tmp/llvm_bench && /tmp/llvm_bench

const std = @import("std");

// ============================================================================
// Part 1: Tight Numeric Kernels (1-4)
// ============================================================================

fn mixStep(acc: u64, byte: u8) u64 {
    return (acc ^ @as(u64, byte)) *% 0x100000001b3;
}

const Kalman = struct {
    est: f64,
    err_cov: f64,
    q: f64,
    r: f64,

    fn update(self: *Kalman, z: f64) f64 {
        const pred = self.err_cov + self.q;
        const k = pred / (pred + self.r);
        self.est = self.est + k * (z - self.est);
        self.err_cov = (1.0 - k) * pred;
        return self.est;
    }
};

noinline fn benchKalman(iters: usize) u64 {
    var kf: Kalman = .{ .est = -60.0, .err_cov = 16.0, .q = 2.0, .r = 36.0 };
    var acc: f64 = 0.0;
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const z: f64 = -70.0 + @as(f64, @floatFromInt(i & 15)) * 0.5;
        acc += kf.update(z);
    }
    return @bitCast(acc);
}

noinline fn benchChecksum(iters: usize, data: []const u8) u64 {
    var total: u64 = 0;
    var r: usize = 0;
    while (r < iters) : (r += 1) {
        var h: u64 = 0xcbf29ce484222325 ^ @as(u64, r);
        var i: usize = 0;
        while (i < data.len) : (i += 1) {
            h = mixStep(h, data[i]);
        }
        total +%= h;
    }
    return total;
}

noinline fn benchSliceSum(iters: usize, data: []const u64) u64 {
    var total: u64 = 0;
    var r: usize = 0;
    while (r < iters) : (r += 1) {
        var s: u64 = 0;
        var i: usize = 0;
        while (i < data.len) : (i += 1) {
            s +%= data[i];
        }
        total +%= s;
    }
    return total;
}

noinline fn benchStraightLine(iters: usize, data: []const u64) u64 {
    var total: u64 = 0;
    var r: usize = 0;
    while (r < iters) : (r += 1) {
        var a: u64 = r;
        var b: u64 = r +% 1;
        var i: usize = 0;
        while (i < data.len) : (i += 1) {
            const v = data[i];
            var t: u64 = v +% 0;
            t = t *% 1;
            t = t ^ 0;
            a = a +% t;
            b = b ^ (a *% 3);
            a = a +% (b >> 2);
        }
        total +%= a ^ b;
    }
    return total;
}

// ============================================================================
// Part 2: Realistic Macro-Kernels (5-8)
// ============================================================================

const Token = union(enum) {
    ident: u32,
    number: u64,
    punct: u8,
};

const Lexer = struct {
    src: []const u8,
    pos: usize = 0,

    fn skipWs(self: *Lexer) void {
        while (self.pos < self.src.len) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\n', '\r' => self.pos += 1,
                '/' => {
                    if (self.pos + 1 < self.src.len and self.src[self.pos + 1] == '/') {
                        self.pos += 2;
                        while (self.pos < self.src.len and self.src[self.pos] != '\n') : (self.pos += 1) {}
                    } else break;
                },
                else => break,
            }
        }
    }

    fn next(self: *Lexer) ?Token {
        self.skipWs();
        if (self.pos >= self.src.len) return null;
        const c = self.src[self.pos];
        if ((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_') {
            var h: u32 = 2166136261;
            while (self.pos < self.src.len) {
                const ch = self.src[self.pos];
                if ((ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9') or ch == '_') {
                    h = (h ^ ch) *% 16777619;
                    self.pos += 1;
                } else break;
            }
            return .{ .ident = h };
        }
        if (c >= '0' and c <= '9') {
            var v: u64 = 0;
            while (self.pos < self.src.len) {
                const ch = self.src[self.pos];
                if (ch >= '0' and ch <= '9') {
                    v = v *% 10 +% (ch - '0');
                    self.pos += 1;
                } else break;
            }
            return .{ .number = v };
        }
        self.pos += 1;
        return .{ .punct = c };
    }
};

const sample_src =
    \\// Realistic Zig-like source snippet for lexer state machine benchmarking
    \\const std = @import("std");
    \\pub fn evaluateNode(node_id: u32, depth: usize, acc: u64) u64 {
    \\    var total: u64 = acc + 42;
    \\    var idx: usize = 0;
    \\    while (idx < depth) : (idx += 1) {
    \\        const factor = (idx * 31 + 17) ^ node_id;
    \\        if (factor > 1024) {
    \\            total = total * 3 + factor;
    \\        } else {
    \\            total = total ^ (factor >> 2);
    \\        }
    \\    }
    \\    return total;
    \\}
    \\
;

noinline fn benchLexer(iters: usize) u64 {
    var acc: u64 = 0;
    var r: usize = 0;
    while (r < iters) : (r += 1) {
        var lex: Lexer = .{ .src = sample_src };
        while (lex.next()) |tok| {
            switch (tok) {
                .ident => |h| acc +%= h,
                .number => |n| acc = acc ^ (n *% 17),
                .punct => |p| acc +%= p,
            }
        }
    }
    return acc;
}

const MapEntry = struct {
    value: u64,
    version: u32,
    flags: u32,
};

noinline fn benchHashMap(iters: usize, backing: []u8) !u64 {
    var total: u64 = 0;
    var r: usize = 0;
    while (r < iters) : (r += 1) {
        var fba = std.heap.FixedBufferAllocator.init(backing);
        const alloc = fba.allocator();
        var map: std.AutoHashMapUnmanaged(u64, MapEntry) = .empty;
        try map.ensureTotalCapacity(alloc, 2048);

        var i: u64 = 0;
        while (i < 1024) : (i += 1) {
            const k = (i *% 2654435761) ^ @as(u64, r);
            try map.put(alloc, k, .{ .value = i *% 7 +% r, .version = @truncate(i), .flags = @truncate(r) });
        }

        var j: u64 = 0;
        while (j < 2048) : (j += 1) {
            const k = ((j & 1535) *% 2654435761) ^ @as(u64, r);
            if (map.getPtr(k)) |e| {
                e.value +%= 1;
                total +%= e.value;
            }
        }

        var it = map.iterator();
        while (it.next()) |kv| {
            total ^= kv.key_ptr.* +% kv.value_ptr.value;
        }
    }
    return total;
}

const AstNode = union(enum) {
    lit: i64,
    add: struct { lhs: u32, rhs: u32 },
    sub: struct { lhs: u32, rhs: u32 },
    mul: struct { lhs: u32, rhs: u32 },
    mux: struct { cond: u32, t: u32, f: u32 },
};

const EvalErr = error{InvalidNode};

fn evalAst(nodes: []const AstNode, idx: u32) EvalErr!i64 {
    if (idx >= nodes.len) return error.InvalidNode;
    return switch (nodes[idx]) {
        .lit => |v| v,
        .add => |b| (try evalAst(nodes, b.lhs)) +% (try evalAst(nodes, b.rhs)),
        .sub => |b| (try evalAst(nodes, b.lhs)) -% (try evalAst(nodes, b.rhs)),
        .mul => |b| (try evalAst(nodes, b.lhs)) *% (try evalAst(nodes, b.rhs)),
        .mux => |m| if ((try evalAst(nodes, m.cond)) & 1 != 0)
            try evalAst(nodes, m.t)
        else
            try evalAst(nodes, m.f),
    };
}

noinline fn benchAstEval(iters: usize, backing: []u8) !u64 {
    var fba = std.heap.FixedBufferAllocator.init(backing);
    const alloc = fba.allocator();
    var nodes: std.ArrayList(AstNode) = .empty;
    try nodes.ensureTotalCapacity(alloc, 1024);

    // Build a balanced-ish DAG of 1023 nodes (depth 10)
    var i: u32 = 0;
    while (i < 512) : (i += 1) {
        nodes.appendAssumeCapacity(.{ .lit = @as(i64, i) * 3 - 250 });
    }
    var cur_start: u32 = 0;
    var cur_len: u32 = 512;
    while (cur_len > 1) {
        const next_start: u32 = @intCast(nodes.items.len);
        var p: u32 = 0;
        while (p < cur_len) : (p += 2) {
            const l = cur_start + p;
            const r = cur_start + p + 1;
            const node: AstNode = switch ((p >> 1) & 3) {
                0 => .{ .add = .{ .lhs = l, .rhs = r } },
                1 => .{ .sub = .{ .lhs = l, .rhs = r } },
                2 => .{ .mul = .{ .lhs = l, .rhs = r } },
                else => .{ .mux = .{ .cond = l, .t = r, .f = l } },
            };
            nodes.appendAssumeCapacity(node);
        }
        cur_start = next_start;
        cur_len >>= 1;
    }
    const root: u32 = @intCast(nodes.items.len - 1);

    var total: u64 = 0;
    var iter: usize = 0;
    while (iter < iters) : (iter += 1) {
        nodes.items[iter & 511] = .{ .lit = @as(i64, @intCast(iter)) +% 17 };
        const v = try evalAst(nodes.items, root);
        total +%= @bitCast(v);
    }
    return total;
}

const Record = struct {
    key: u64,
    val: u64,
    tag: u32,
    flags: u32,

    fn lessThan(_: void, a: Record, b: Record) bool {
        if (a.key != b.key) return a.key < b.key;
        return a.tag < b.tag;
    }
};

noinline fn benchSortMerge(iters: usize) u64 {
    var recs: [1024]Record = undefined;
    var total: u64 = 0;
    var r: usize = 0;
    while (r < iters) : (r += 1) {
        var s: u64 = 0x9e3779b97f4a7c15 ^ @as(u64, r);
        for (&recs, 0..) |*rec, i| {
            s = (s ^ (s >> 12)) *% 0x2545f4914f6cdd1d;
            rec.* = .{
                .key = s,
                .val = @as(u64, i) *% 13 +% r,
                .tag = @truncate(i),
                .flags = @truncate(s),
            };
        }
        std.mem.sort(Record, &recs, {}, Record.lessThan);
        total +%= recs[0].key ^ recs[511].val ^ recs[1023].key;
    }
    return total;
}

// ============================================================================
// 9. InternPool-style MultiArrayList + AutoArrayHashMap (Zig compiler #1/#2 hotspot)
// ============================================================================

const PoolTag = enum(u8) { int_type, ptr_type, int_val, struct_type };

const PoolItem = struct {
    tag: PoolTag,
    data: u32,
};

const PoolKey = union(PoolTag) {
    int_type: struct { bits: u16, signed: bool },
    ptr_type: struct { child: u32, is_const: bool },
    int_val: u32,
    struct_type: u32,
};

const PoolIndex = enum(u32) {
    _,

    fn unwrap(idx: PoolIndex) usize {
        return @intFromEnum(idx);
    }

    fn getItem(idx: PoolIndex, pool: *const MiniInternPool) PoolItem {
        const s = pool.items.slice();
        const i = idx.unwrap();
        return .{
            .tag = s.items(.tag)[i],
            .data = s.items(.data)[i],
        };
    }
};

const MiniInternPool = struct {
    items: std.MultiArrayList(PoolItem) = .empty,
    extra: std.ArrayListUnmanaged(u32) = .empty,
    map: std.AutoArrayHashMapUnmanaged(PoolKey, PoolIndex) = .empty,

    fn intern(self: *MiniInternPool, gpa: std.mem.Allocator, key: PoolKey) !PoolIndex {
        const gop = try self.map.getOrPut(gpa, key);
        if (gop.found_existing) return gop.value_ptr.*;
        const idx: PoolIndex = @enumFromInt(self.items.len);
        const data: u32 = switch (key) {
            .int_type => |it| (@as(u32, it.bits) << 1) | @intFromBool(it.signed),
            .ptr_type => |pt| blk: {
                const extra_idx: u32 = @intCast(self.extra.items.len);
                try self.extra.append(gpa, pt.child);
                try self.extra.append(gpa, @intFromBool(pt.is_const));
                break :blk extra_idx;
            },
            .int_val => |v| v,
            .struct_type => |id| id,
        };
        try self.items.append(gpa, .{ .tag = std.meta.activeTag(key), .data = data });
        gop.value_ptr.* = idx;
        return idx;
    }

    fn indexToKey(self: *const MiniInternPool, idx: PoolIndex) PoolKey {
        const item = idx.getItem(self);
        return switch (item.tag) {
            .int_type => .{ .int_type = .{
                .bits = @truncate(item.data >> 1),
                .signed = (item.data & 1) != 0,
            } },
            .ptr_type => .{ .ptr_type = .{
                .child = self.extra.items[item.data],
                .is_const = self.extra.items[item.data + 1] != 0,
            } },
            .int_val => .{ .int_val = item.data },
            .struct_type => .{ .struct_type = item.data },
        };
    }

    fn typeOfTag(self: *const MiniInternPool, idx: PoolIndex) PoolTag {
        return self.items.items(.tag)[idx.unwrap()];
    }
};

noinline fn benchInternPool(iters: usize, scratch: []u8) !u64 {
    var total: u64 = 0;
    for (0..iters) |r| {
        var fba = std.heap.FixedBufferAllocator.init(scratch);
        const alloc = fba.allocator();
        var pool: MiniInternPool = .{};
        try pool.items.ensureTotalCapacity(alloc, 256);
        try pool.extra.ensureTotalCapacity(alloc, 256);
        try pool.map.ensureTotalCapacity(alloc, 256);

        var indices: [192]PoolIndex = undefined;
        for (0..192) |i| {
            const k: u32 = @intCast((i *% 37 +% r) & 63);
            const key: PoolKey = switch (i & 3) {
                0 => .{ .int_type = .{ .bits = @truncate(8 + (k & 63)), .signed = (k & 1) != 0 } },
                1 => .{ .ptr_type = .{ .child = k, .is_const = (k & 2) != 0 } },
                2 => .{ .int_val = k *% 17 +% 3 },
                else => .{ .struct_type = k +% 100 },
            };
            indices[i] = try pool.intern(alloc, key);
        }

        // Heavy lookup phase (mirrors Sema reading InternPool)
        for (0..4) |_| {
            for (indices) |idx| {
                const tag = pool.typeOfTag(idx);
                const key = pool.indexToKey(idx);
                total +%= @intFromEnum(tag);
                total +%= switch (key) {
                    .int_type => |it| @as(u64, it.bits) + @intFromBool(it.signed),
                    .ptr_type => |pt| @as(u64, pt.child) *% 3 +% @intFromBool(pt.is_const),
                    .int_val => |v| v,
                    .struct_type => |id| id *% 7,
                };
            }
        }
    }
    return total;
}

fn elapsedMs(io: std.Io, t0: std.Io.Timestamp) i64 {
    const t1 = std.Io.Clock.awake.now(io);
    return @intCast(@divTrunc(t0.durationTo(t1).nanoseconds, std.time.ns_per_ms));
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    var bytes: [1024]u8 = @splat(0);
    for (&bytes, 0..) |*b, i| b.* = @truncate(i *% 31 +% 17);

    var u64s: [1024]u64 = @splat(0);
    for (&u64s, 0..) |*v, i| v.* = @as(u64, i) *% 2654435761 +% 1;

    var scratch: [256 * 1024]u8 = undefined;

    const t_all = std.Io.Clock.awake.now(io);

    const t0 = std.Io.Clock.awake.now(io);
    const r0 = benchKalman(20_000_000);
    const ms0 = elapsedMs(io, t0);

    const t1 = std.Io.Clock.awake.now(io);
    const r1 = benchChecksum(200_000, &bytes);
    const ms1 = elapsedMs(io, t1);

    const t2 = std.Io.Clock.awake.now(io);
    const r2 = benchSliceSum(200_000, &u64s);
    const ms2 = elapsedMs(io, t2);

    const t3 = std.Io.Clock.awake.now(io);
    const r3 = benchStraightLine(100_000, &u64s);
    const ms3 = elapsedMs(io, t3);

    const t4 = std.Io.Clock.awake.now(io);
    const r4 = benchLexer(200_000);
    const ms4 = elapsedMs(io, t4);

    const t5 = std.Io.Clock.awake.now(io);
    const r5 = try benchHashMap(4_000, &scratch);
    const ms5 = elapsedMs(io, t5);

    const t6 = std.Io.Clock.awake.now(io);
    const r6 = try benchAstEval(40_000, &scratch);
    const ms6 = elapsedMs(io, t6);

    const t7 = std.Io.Clock.awake.now(io);
    const r7 = benchSortMerge(2_000);
    const ms7 = elapsedMs(io, t7);

    const t8 = std.Io.Clock.awake.now(io);
    const r8 = try benchInternPool(4_000, &scratch);
    const ms8 = elapsedMs(io, t8);

    const ms_all = elapsedMs(io, t_all);

    std.debug.print(
        \\benchKalman      : {d:>4} ms  (0x{x:0>16})
        \\benchChecksum    : {d:>4} ms  (0x{x:0>16})
        \\benchSliceSum    : {d:>4} ms  (0x{x:0>16})
        \\benchStraightLine: {d:>4} ms  (0x{x:0>16})
        \\benchLexer       : {d:>4} ms  (0x{x:0>16})
        \\benchHashMap     : {d:>4} ms  (0x{x:0>16})
        \\benchAstEval     : {d:>4} ms  (0x{x:0>16})
        \\benchSortMerge   : {d:>4} ms  (0x{x:0>16})
        \\benchInternPool  : {d:>4} ms  (0x{x:0>16})
        \\TOTAL            : {d:>4} ms
        \\
    , .{ ms0, r0, ms1, r1, ms2, r2, ms3, r3, ms4, r4, ms5, r5, ms6, r6, ms7, r7, ms8, r8, ms_all });

    if (r0 != 0xc1d3be794e54c034 or
        r1 != 0x866cae1bd9879960 or
        r2 != 0x12f0b36317628000 or
        r3 != 0x4818c4dbe9613830 or
        r4 != 0x003192821cd3b780 or
        r5 != 0x0000000436a01c00 or
        r6 != 0x38aeec743c3d624a or
        r7 != 0x30a70e2cc9cf8cdd or
        r8 != 0x00000000493e0000)
    {
        return error.GoldenMismatch;
    }
}
