//! Target-independent Dominator-Tree Value-Range Analysis & Guard Elimination.
//!
//! Propagates integer bounds (`[u_lo, u_hi]` and `[s_lo, s_hi]`), known boolean
//! conditions, and pairwise relational facts along single-predecessor `br_if`
//! and `br_table` dominator-tree edges to eliminate redundant bounds checks,
//! null checks, and `ReleaseSafe` integer overflow checks (`add`/`sub`/`mul`/`shl`).
//!
//! Zero target-arch coupling: operates purely on `ir.Func` and `cfg.Cfg`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const Cfg = cfg_mod.Cfg;

pub const Stats = struct {
    branches_folded: u32 = 0,
    icmps_folded: u32 = 0,
    overflows_eliminated: u32 = 0,
    u2f_narrowed: u32 = 0,

    pub fn changedAny(self: Stats) bool {
        return self.branches_folded > 0 or
            self.icmps_folded > 0 or
            self.overflows_eliminated > 0 or
            self.u2f_narrowed > 0;
    }
};

fn fullUnsignedMax(bits: u16) u64 {
    if (bits >= 64) return std.math.maxInt(u64);
    if (bits == 0) return 0;
    return (@as(u64, 1) << @intCast(bits)) - 1;
}

fn fullSignedMin(bits: u16) i64 {
    if (bits >= 64) return std.math.minInt(i64);
    if (bits == 0) return 0;
    return -(@as(i64, 1) << @intCast(bits - 1));
}

fn fullSignedMax(bits: u16) i64 {
    if (bits >= 64) return std.math.maxInt(i64);
    if (bits == 0) return 0;
    return (@as(i64, 1) << @intCast(bits - 1)) - 1;
}

fn signExtend(raw: u64, bits: u16) i64 {
    if (bits >= 64) return @bitCast(raw);
    if (bits == 0) return 0;
    const sh: u6 = @intCast(64 - bits);
    const s: i64 = @bitCast(raw << sh);
    return s >> sh;
}

const IntRange = struct {
    bits: u16 = 0,
    u_lo: u64 = 0,
    u_hi: u64 = 0,
    s_lo: i64 = 0,
    s_hi: i64 = 0,

    fn full(bits: u16) IntRange {
        return .{
            .bits = bits,
            .u_lo = 0,
            .u_hi = fullUnsignedMax(bits),
            .s_lo = fullSignedMin(bits),
            .s_hi = fullSignedMax(bits),
        };
    }

    fn singleton(bits: u16, raw: u64) IntRange {
        const u = raw & fullUnsignedMax(bits);
        const s = signExtend(u, bits);
        return .{
            .bits = bits,
            .u_lo = u,
            .u_hi = u,
            .s_lo = s,
            .s_hi = s,
        };
    }

    fn isValid(self: IntRange) bool {
        return self.bits > 0 and self.bits <= 64 and self.u_lo <= self.u_hi and self.s_lo <= self.s_hi;
    }

    fn syncCross(self: *IntRange) void {
        if (!self.isValid()) return;
        const smax_u: u64 = @intCast(fullSignedMax(self.bits));
        // If unsigned range is entirely non-negative in signed representation, tighten signed bounds.
        if (self.u_hi <= smax_u) {
            const nl: i64 = @intCast(self.u_lo);
            const nh: i64 = @intCast(self.u_hi);
            if (nl <= nh) {
                const s_lo = @max(self.s_lo, nl);
                const s_hi = @min(self.s_hi, nh);
                if (s_lo <= s_hi) {
                    self.s_lo = s_lo;
                    self.s_hi = s_hi;
                }
            }
        }
        // If signed range is entirely non-negative, tighten unsigned bounds.
        if (self.s_lo >= 0) {
            const nl: u64 = @intCast(self.s_lo);
            const nh: u64 = @intCast(self.s_hi);
            const u_lo = @max(self.u_lo, nl);
            const u_hi = @min(self.u_hi, nh);
            if (u_lo <= u_hi) {
                self.u_lo = u_lo;
                self.u_hi = u_hi;
            }
        }
    }

    fn tightenUnsigned(self: IntRange, lo: u64, hi: u64) IntRange {
        if (!self.isValid()) return self;
        const nl = @max(self.u_lo, lo);
        const nh = @min(self.u_hi, hi);
        if (nl > nh) return self;
        var out = self;
        out.u_lo = nl;
        out.u_hi = nh;
        out.syncCross();
        return out;
    }

    fn tightenSigned(self: IntRange, lo: i64, hi: i64) IntRange {
        if (!self.isValid()) return self;
        const nl = @max(self.s_lo, lo);
        const nh = @min(self.s_hi, hi);
        if (nl > nh) return self;
        var out = self;
        out.s_lo = nl;
        out.s_hi = nh;
        out.syncCross();
        return out;
    }
};

const RelKey = struct {
    a: u32,
    b: u32,
};

inline fn condBit(c: ICmpCond) u16 {
    return @as(u16, 1) << @intCast(@backingInt(c));
}

fn impliedMask(c: ICmpCond) u16 {
    return switch (c) {
        .eq => condBit(.eq) | condBit(.ule) | condBit(.uge) | condBit(.sle) | condBit(.sge),
        .ne => condBit(.ne),
        .ult => condBit(.ult) | condBit(.ule) | condBit(.ne),
        .ule => condBit(.ule),
        .ugt => condBit(.ugt) | condBit(.uge) | condBit(.ne),
        .uge => condBit(.uge),
        .slt => condBit(.slt) | condBit(.sle) | condBit(.ne),
        .sle => condBit(.sle),
        .sgt => condBit(.sgt) | condBit(.sge) | condBit(.ne),
        .sge => condBit(.sge),
    };
}

const RangeUndo = struct { id: u32, prev: IntRange };
const BoolUndo = struct { id: u32, prev: i8 };
const RelUndo = struct { key: RelKey, prev: u16 };
const ZeroBitUndo = struct { id: u32, prev: u64 };

const ScopeMark = struct {
    range_len: usize,
    bool_len: usize,
    rel_len: usize,
    zbit_len: usize,
};

fn swapMask(m: u16) u16 {
    var out: u16 = 0;
    if ((m & condBit(.eq)) != 0) out |= condBit(.eq);
    if ((m & condBit(.ne)) != 0) out |= condBit(.ne);
    if ((m & condBit(.ult)) != 0) out |= condBit(.ugt);
    if ((m & condBit(.ugt)) != 0) out |= condBit(.ult);
    if ((m & condBit(.ule)) != 0) out |= condBit(.uge);
    if ((m & condBit(.uge)) != 0) out |= condBit(.ule);
    if ((m & condBit(.slt)) != 0) out |= condBit(.sgt);
    if ((m & condBit(.sgt)) != 0) out |= condBit(.slt);
    if ((m & condBit(.sle)) != 0) out |= condBit(.sge);
    if ((m & condBit(.sge)) != 0) out |= condBit(.sle);
    return out;
}

fn composeRelMasks(m_am: u16, m_mb: u16) u16 {
    var out: u16 = 0;
    if ((m_am & condBit(.eq)) != 0) out |= m_mb;
    if ((m_mb & condBit(.eq)) != 0) out |= m_am;
    if (((m_am & condBit(.ult)) != 0 and (m_mb & condBit(.ule)) != 0) or
        ((m_am & condBit(.ule)) != 0 and (m_mb & condBit(.ult)) != 0))
    {
        out |= impliedMask(.ult);
    } else if ((m_am & condBit(.ule)) != 0 and (m_mb & condBit(.ule)) != 0) {
        out |= impliedMask(.ule);
    }
    if (((m_am & condBit(.ugt)) != 0 and (m_mb & condBit(.uge)) != 0) or
        ((m_am & condBit(.uge)) != 0 and (m_mb & condBit(.ugt)) != 0))
    {
        out |= impliedMask(.ugt);
    } else if ((m_am & condBit(.uge)) != 0 and (m_mb & condBit(.uge)) != 0) {
        out |= impliedMask(.uge);
    }
    if (((m_am & condBit(.slt)) != 0 and (m_mb & condBit(.sle)) != 0) or
        ((m_am & condBit(.sle)) != 0 and (m_mb & condBit(.slt)) != 0))
    {
        out |= impliedMask(.slt);
    } else if ((m_am & condBit(.sle)) != 0 and (m_mb & condBit(.sle)) != 0) {
        out |= impliedMask(.sle);
    }
    if (((m_am & condBit(.sgt)) != 0 and (m_mb & condBit(.sge)) != 0) or
        ((m_am & condBit(.sge)) != 0 and (m_mb & condBit(.sgt)) != 0))
    {
        out |= impliedMask(.sgt);
    } else if ((m_am & condBit(.sge)) != 0 and (m_mb & condBit(.sge)) != 0) {
        out |= impliedMask(.sge);
    }
    return out;
}

/// Returns a bitmask of contiguous trailing bit positions `0..k-1` that are all proven 0.
fn lowZeroMask(zbits: u64) u64 {
    const k = @ctz(~zbits);
    if (k >= 64) return std.math.maxInt(u64);
    return (@as(u64, 1) << @intCast(k)) - 1;
}

const Ctx = struct {
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    ranges: []IntRange,
    known_bool: []i8, // 0 = unknown, 1 = true, -1 = false
    zero_bits: []u64, // bit k == 1 means bit k of value is proven 0
    rel_map: std.AutoHashMapUnmanaged(RelKey, u16) = .empty,
    range_undo: std.ArrayListUnmanaged(RangeUndo) = .empty,
    bool_undo: std.ArrayListUnmanaged(BoolUndo) = .empty,
    rel_undo: std.ArrayListUnmanaged(RelUndo) = .empty,
    zbit_undo: std.ArrayListUnmanaged(ZeroBitUndo) = .empty,
    hoisted_consts: std.ArrayListUnmanaged(InstId) = .empty,
    stats: *Stats,

    fn deinit(self: *Ctx) void {
        self.rel_map.deinit(self.gpa);
        self.range_undo.deinit(self.gpa);
        self.bool_undo.deinit(self.gpa);
        self.rel_undo.deinit(self.gpa);
        self.zbit_undo.deinit(self.gpa);
        self.hoisted_consts.deinit(self.gpa);
    }

    fn mark(self: *const Ctx) ScopeMark {
        return .{
            .range_len = self.range_undo.items.len,
            .bool_len = self.bool_undo.items.len,
            .rel_len = self.rel_undo.items.len,
            .zbit_len = self.zbit_undo.items.len,
        };
    }

    fn rollback(self: *Ctx, m: ScopeMark) void {
        while (self.range_undo.items.len > m.range_len) {
            const u = self.range_undo.pop().?;
            self.ranges[u.id] = u.prev;
        }
        while (self.bool_undo.items.len > m.bool_len) {
            const u = self.bool_undo.pop().?;
            self.known_bool[u.id] = u.prev;
        }
        while (self.rel_undo.items.len > m.rel_len) {
            const u = self.rel_undo.pop().?;
            if (u.prev == 0) {
                _ = self.rel_map.remove(u.key);
            } else {
                self.rel_map.putAssumeCapacity(u.key, u.prev);
            }
        }
        while (self.zbit_undo.items.len > m.zbit_len) {
            const u = self.zbit_undo.pop().?;
            self.zero_bits[u.id] = u.prev;
        }
    }

    fn addZeroBits(self: *Ctx, id: InstId, mask: u64) Allocator.Error!void {
        const idx = id.index();
        if (idx >= self.zero_bits.len or mask == 0) return;
        const bits = intOrPtrBits(self.func.instConst(id).ty, self.func.target);
        if (bits == 0 or bits > 64) return;
        const clipped = mask & fullUnsignedMax(bits);
        const prev = self.zero_bits[idx];
        const next = prev | clipped;
        if (next == prev) return;
        try self.zbit_undo.append(self.gpa, .{ .id = idx, .prev = prev });
        self.zero_bits[idx] = next;
    }

    fn getZeroBits(self: *const Ctx, id: InstId) u64 {
        const inst = self.func.instConst(id);
        const bits = intOrPtrBits(inst.ty, self.func.target);
        if (bits == 0 or bits > 64) return 0;
        const full_mask = fullUnsignedMax(bits);
        if (inst.op == .iconst) return (~inst.data.imm64) & full_mask;
        const idx = id.index();
        return if (idx < self.zero_bits.len) (self.zero_bits[idx] & full_mask) else 0;
    }

    fn setRange(self: *Ctx, id: InstId, new_r: IntRange) Allocator.Error!void {
        const idx = id.index();
        if (idx >= self.ranges.len) return;
        const prev = self.ranges[idx];
        if (prev.bits == new_r.bits and prev.u_lo == new_r.u_lo and prev.u_hi == new_r.u_hi and
            prev.s_lo == new_r.s_lo and prev.s_hi == new_r.s_hi) return;
        try self.range_undo.append(self.gpa, .{ .id = idx, .prev = prev });
        self.ranges[idx] = new_r;
    }

    fn setBool(self: *Ctx, id: InstId, val: bool) Allocator.Error!void {
        const idx = id.index();
        if (idx >= self.known_bool.len) return;
        const enc: i8 = if (val) 1 else -1;
        if (self.known_bool[idx] == enc) return;
        try self.bool_undo.append(self.gpa, .{ .id = idx, .prev = self.known_bool[idx] });
        self.known_bool[idx] = enc;
    }

    fn addRel(self: *Ctx, a_in: InstId, b_in: InstId, cond_in: ICmpCond) Allocator.Error!void {
        if (a_in == b_in) return;
        var a = a_in.index();
        var b = b_in.index();
        var cond = cond_in;
        if (a > b) {
            std.mem.swap(u32, &a, &b);
            cond = cond.swap();
        }
        const key: RelKey = .{ .a = a, .b = b };
        const add_bits = impliedMask(cond);
        const gop = try self.rel_map.getOrPut(self.gpa, key);
        const prev: u16 = if (gop.found_existing) gop.value_ptr.* else 0;
        const next = prev | add_bits;
        if (next != prev) {
            try self.rel_undo.append(self.gpa, .{ .key = key, .prev = prev });
            gop.value_ptr.* = next;
        }
    }

    fn directRelMask(self: *const Ctx, a: u32, b: u32) u16 {
        if (a == b) return impliedMask(.eq);
        if (a < b) {
            return self.rel_map.get(.{ .a = a, .b = b }) orelse 0;
        }
        const m = self.rel_map.get(.{ .a = b, .b = a }) orelse return 0;
        return swapMask(m);
    }

    fn queryRel(self: *const Ctx, a_in: InstId, b_in: InstId, cond_in: ICmpCond) ?bool {
        if (a_in == b_in) {
            return switch (cond_in) {
                .eq, .ule, .uge, .sle, .sge => true,
                .ne, .ult, .ugt, .slt, .sgt => false,
            };
        }
        const a = a_in.index();
        const b = b_in.index();
        const direct = self.directRelMask(a, b);
        if ((direct & condBit(cond_in)) != 0) return true;
        if ((direct & condBit(cond_in.invert())) != 0) return false;

        // 1-hop transitive relational closure over active DomTree path relations
        // (e.g. `a <u m` and `m <=u b` => `a <u b`). Only compose same-type operands.
        const a_ty = self.func.instConst(a_in).ty;
        const b_ty = self.func.instConst(b_in).ty;
        if (a_ty != b_ty) return null;

        const undo_items = self.rel_undo.items;
        const scan_start = if (undo_items.len > 64) undo_items.len - 64 else 0;
        for (undo_items[scan_start..]) |u| {
            const m: u32 = if (u.key.a == a)
                u.key.b
            else if (u.key.b == a)
                u.key.a
            else
                continue;
            if (m == b) continue;
            if (self.func.instConst(InstId.fromIndex(m)).ty != a_ty) continue;
            const m_am = self.directRelMask(a, m);
            if (m_am == 0) continue;
            const m_mb = self.directRelMask(m, b);
            if (m_mb == 0) continue;
            const comp = composeRelMasks(m_am, m_mb);
            if ((comp & condBit(cond_in)) != 0) return true;
            if ((comp & condBit(cond_in.invert())) != 0) return false;
        }
        return null;
    }

    fn getRange(self: *const Ctx, id: InstId) IntRange {
        const idx = id.index();
        if (idx < self.ranges.len and self.ranges[idx].isValid()) {
            return self.ranges[idx];
        }
        const inst = self.func.instConst(id);
        const bits = intOrPtrBits(inst.ty, self.func.target);
        if (bits == 0) return .{};
        if (inst.op == .iconst) return IntRange.singleton(bits, inst.data.imm64);
        return IntRange.full(bits);
    }

    /// Record facts from knowing `cond_id == truth` along a single-predecessor edge.
    fn assumeCond(self: *Ctx, cond_id: InstId, truth: bool) Allocator.Error!void {
        try self.setBool(cond_id, truth);
        const ci = self.func.instConst(cond_id);
        if (ci.op != .icmp) return;

        const eff_cond = if (truth) ci.data.icmp.cond else ci.data.icmp.cond.invert();
        const a_id = ci.data.icmp.a;
        const b_id = ci.data.icmp.b;
        const a_ty = self.func.instConst(a_id).ty;
        const bits = intOrPtrBits(a_ty, self.func.target);
        if (bits == 0 or bits > 64) return;

        try self.addRel(a_id, b_id, eff_cond);

        const ra = self.getRange(a_id);
        const rb = self.getRange(b_id);
        if (!ra.isValid() or !rb.isValid()) return;

        const max_u = fullUnsignedMax(bits);
        const min_s = fullSignedMin(bits);
        const max_s = fullSignedMax(bits);

        switch (eff_cond) {
            .eq => {
                const nl_u = @max(ra.u_lo, rb.u_lo);
                const nh_u = @min(ra.u_hi, rb.u_hi);
                const nl_s = @max(ra.s_lo, rb.s_lo);
                const nh_s = @min(ra.s_hi, rb.s_hi);
                if (nl_u <= nh_u) {
                    try self.setRange(a_id, ra.tightenUnsigned(nl_u, nh_u).tightenSigned(nl_s, nh_s));
                    try self.setRange(b_id, rb.tightenUnsigned(nl_u, nh_u).tightenSigned(nl_s, nh_s));
                }
            },
            .ne => {
                if (rb.u_lo == rb.u_hi) {
                    const c = rb.u_lo;
                    if (c == ra.u_lo and c < max_u) try self.setRange(a_id, ra.tightenUnsigned(c + 1, ra.u_hi));
                    if (c == ra.u_hi and c > 0) try self.setRange(a_id, ra.tightenUnsigned(ra.u_lo, c - 1));
                }
                if (ra.u_lo == ra.u_hi) {
                    const c = ra.u_lo;
                    if (c == rb.u_lo and c < max_u) try self.setRange(b_id, rb.tightenUnsigned(c + 1, rb.u_hi));
                    if (c == rb.u_hi and c > 0) try self.setRange(b_id, rb.tightenUnsigned(rb.u_lo, c - 1));
                }
            },
            .ult => {
                if (rb.u_hi > 0) try self.setRange(a_id, ra.tightenUnsigned(ra.u_lo, rb.u_hi - 1));
                if (ra.u_lo < max_u) try self.setRange(b_id, rb.tightenUnsigned(ra.u_lo + 1, rb.u_hi));
            },
            .ule => {
                try self.setRange(a_id, ra.tightenUnsigned(ra.u_lo, rb.u_hi));
                try self.setRange(b_id, rb.tightenUnsigned(ra.u_lo, rb.u_hi));
            },
            .ugt => {
                if (rb.u_lo < max_u) try self.setRange(a_id, ra.tightenUnsigned(rb.u_lo + 1, ra.u_hi));
                if (ra.u_hi > 0) try self.setRange(b_id, rb.tightenUnsigned(rb.u_lo, ra.u_hi - 1));
            },
            .uge => {
                try self.setRange(a_id, ra.tightenUnsigned(rb.u_lo, ra.u_hi));
                try self.setRange(b_id, rb.tightenUnsigned(rb.u_lo, ra.u_hi));
            },
            .slt => {
                if (rb.s_hi > min_s) try self.setRange(a_id, ra.tightenSigned(ra.s_lo, rb.s_hi - 1));
                if (ra.s_lo < max_s) try self.setRange(b_id, rb.tightenSigned(ra.s_lo + 1, rb.s_hi));
            },
            .sle => {
                try self.setRange(a_id, ra.tightenSigned(ra.s_lo, rb.s_hi));
                try self.setRange(b_id, rb.tightenSigned(ra.s_lo, rb.s_hi));
            },
            .sgt => {
                if (rb.s_lo < max_s) try self.setRange(a_id, ra.tightenSigned(rb.s_lo + 1, ra.s_hi));
                if (ra.s_hi > min_s) try self.setRange(b_id, rb.tightenSigned(rb.s_lo, ra.s_hi - 1));
            },
            .sge => {
                try self.setRange(a_id, ra.tightenSigned(rb.s_lo, ra.s_hi));
                try self.setRange(b_id, rb.tightenSigned(rb.s_lo, ra.s_hi));
            },
        }

        // Modular range-shift implication:
        // `(x -% C) <=u K` (or `<u K+1`) with `C + K <= max_u` holds iff `C <=u x <=u C + K`.
        // Soundness: if `x < C`, then `(x -% C) = 2^bits + x - C >= 2^bits - C >= K + 1 > K`.
        const shift_cand: ?struct { sub_id: InstId, bound_hi: u64, strict: bool } = switch (eff_cond) {
            .ule => .{ .sub_id = a_id, .bound_hi = rb.u_hi, .strict = false },
            .ult => .{ .sub_id = a_id, .bound_hi = rb.u_hi, .strict = true },
            .uge => .{ .sub_id = b_id, .bound_hi = ra.u_hi, .strict = false },
            .ugt => .{ .sub_id = b_id, .bound_hi = ra.u_hi, .strict = true },
            else => null,
        };
        if (shift_cand) |sc| {
            if (!sc.strict or sc.bound_hi > 0) {
                const k: u64 = if (sc.strict) sc.bound_hi - 1 else sc.bound_hi;
                const si = self.func.instConst(sc.sub_id);
                if (si.op == .sub) {
                    const rc = self.getRange(si.data.bin.b);
                    if (rc.isValid() and rc.u_lo == rc.u_hi) {
                        const c = rc.u_lo;
                        const hi128: u128 = @as(u128, c) + @as(u128, k);
                        if (hi128 <= @as(u128, max_u)) {
                            const x_id = si.data.bin.a;
                            const rx = self.getRange(x_id);
                            if (rx.isValid()) {
                                try self.setRange(x_id, rx.tightenUnsigned(c, @intCast(hi128)));
                            }
                        }
                    }
                }
            }
        }

        // Unsigned add no-overflow implication:
        // For `s = x +% y`, `s >=u x` (or `s >=u y`) holds iff `x + y <= max_u` (no unsigned carry).
        // Therefore `s >=u x.u_lo + y.u_lo`, `x <=u max_u - y.u_lo`, and `y <=u max_u - x.u_lo`.
        const add_noovf: ?struct { sum_id: InstId, part_id: InstId } = switch (eff_cond) {
            .uge => .{ .sum_id = a_id, .part_id = b_id },
            .ule => .{ .sum_id = b_id, .part_id = a_id },
            else => null,
        };
        if (add_noovf) |an| {
            const si = self.func.instConst(an.sum_id);
            if (si.op == .add and (si.data.bin.a == an.part_id or si.data.bin.b == an.part_id)) {
                const other_id = if (si.data.bin.a == an.part_id) si.data.bin.b else si.data.bin.a;
                const r_part = self.getRange(an.part_id);
                const r_other = self.getRange(other_id);
                const r_sum = self.getRange(an.sum_id);
                if (r_part.isValid() and r_other.isValid() and r_sum.isValid()) {
                    const lo128: u128 = @as(u128, r_part.u_lo) + @as(u128, r_other.u_lo);
                    if (lo128 <= @as(u128, max_u)) {
                        const hi128: u128 = @min(@as(u128, max_u), @as(u128, r_part.u_hi) + @as(u128, r_other.u_hi));
                        try self.setRange(an.sum_id, r_sum.tightenUnsigned(@intCast(lo128), @intCast(hi128)));
                        try self.setRange(an.part_id, r_part.tightenUnsigned(r_part.u_lo, max_u - r_other.u_lo));
                        try self.setRange(other_id, r_other.tightenUnsigned(r_other.u_lo, max_u - r_part.u_lo));
                        // No unsigned overflow + positive addend implies strict inequality `part <u sum`.
                        if (r_other.u_lo >= 1) try self.addRel(an.part_id, an.sum_id, .ult);
                        if (r_part.u_lo >= 1) try self.addRel(other_id, an.sum_id, .ult);
                    }
                }
            }
        }

        // Stride-K bound propagation: if a non-overflowing sum `s = x + y` satisfies
        // `s <=u bound` (or `s <u bound`) and `x <u s` is already known, record the direct
        // edge `x <u bound` so 1-hop transitivity reaches `x <u bound <=u slice.len`!
        const sum_bound: ?struct { sum_id: InstId, bound_id: InstId, strict: bool } = switch (eff_cond) {
            .ule => .{ .sum_id = a_id, .bound_id = b_id, .strict = false },
            .ult => .{ .sum_id = a_id, .bound_id = b_id, .strict = true },
            .uge => .{ .sum_id = b_id, .bound_id = a_id, .strict = false },
            .ugt => .{ .sum_id = b_id, .bound_id = a_id, .strict = true },
            else => null,
        };
        if (sum_bound) |sb| {
            const si = self.func.instConst(sb.sum_id);
            if (si.op == .add) {
                const need_rel: ICmpCond = if (sb.strict) .ule else .ult;
                if (self.queryRel(si.data.bin.a, sb.sum_id, need_rel) == true) {
                    try self.addRel(si.data.bin.a, sb.bound_id, .ult);
                }
                if (self.queryRel(si.data.bin.b, sb.sum_id, need_rel) == true) {
                    try self.addRel(si.data.bin.b, sb.bound_id, .ult);
                }
            }
        }

        // Alignment / zero-bit assumption: `icmp eq (bit_and(x, M_const)), 0` proves
        // all bits in `M_const` are 0 on `x` (and on `p` when `x = ptr_to_int(p)`).
        if (eff_cond == .eq) {
            const bitand_id: ?InstId = if (rb.u_lo == 0 and rb.u_hi == 0 and self.func.instConst(a_id).op == .bit_and)
                a_id
            else if (ra.u_lo == 0 and ra.u_hi == 0 and self.func.instConst(b_id).op == .bit_and)
                b_id
            else
                null;
            if (bitand_id) |ba_id| {
                const ba = self.func.instConst(ba_id);
                const ra_ba = self.getRange(ba.data.bin.a);
                const rb_ba = self.getRange(ba.data.bin.b);
                var target_x: InstId = .none;
                var mask_val: u64 = 0;
                if (rb_ba.isValid() and rb_ba.u_lo == rb_ba.u_hi) {
                    target_x = ba.data.bin.a;
                    mask_val = rb_ba.u_lo;
                } else if (ra_ba.isValid() and ra_ba.u_lo == ra_ba.u_hi) {
                    target_x = ba.data.bin.b;
                    mask_val = ra_ba.u_lo;
                }
                if (target_x != .none and mask_val != 0) {
                    try self.addZeroBits(target_x, mask_val);
                    const tx_inst = self.func.instConst(target_x);
                    if (tx_inst.op == .ptr_to_int) {
                        const p_id = tx_inst.data.un.a;
                        if (intOrPtrBits(self.func.instConst(p_id).ty, self.func.target) == bits) {
                            try self.addZeroBits(p_id, mask_val);
                        }
                    }
                }
            }
        }
    }

    fn evalICmpFromRanges(cond: ICmpCond, ra: IntRange, rb: IntRange) ?bool {
        if (!ra.isValid() or !rb.isValid()) return null;
        return switch (cond) {
            .eq => if (ra.u_lo == ra.u_hi and rb.u_lo == rb.u_hi and ra.u_lo == rb.u_lo)
                true
            else if (ra.u_hi < rb.u_lo or rb.u_hi < ra.u_lo)
                false
            else if (ra.s_hi < rb.s_lo or rb.s_hi < ra.s_lo)
                false
            else
                null,
            .ne => if (ra.u_lo == ra.u_hi and rb.u_lo == rb.u_hi and ra.u_lo == rb.u_lo)
                false
            else if (ra.u_hi < rb.u_lo or rb.u_hi < ra.u_lo)
                true
            else if (ra.s_hi < rb.s_lo or rb.s_hi < ra.s_lo)
                true
            else
                null,
            .ult => if (ra.u_hi < rb.u_lo) true else if (ra.u_lo >= rb.u_hi) false else null,
            .ule => if (ra.u_hi <= rb.u_lo) true else if (ra.u_lo > rb.u_hi) false else null,
            .ugt => if (ra.u_lo > rb.u_hi) true else if (ra.u_hi <= rb.u_lo) false else null,
            .uge => if (ra.u_lo >= rb.u_hi) true else if (ra.u_hi < rb.u_lo) false else null,
            .slt => if (ra.s_hi < rb.s_lo) true else if (ra.s_lo >= rb.s_hi) false else null,
            .sle => if (ra.s_hi <= rb.s_lo) true else if (ra.s_lo > rb.s_hi) false else null,
            .sgt => if (ra.s_lo > rb.s_hi) true else if (ra.s_hi <= rb.s_lo) false else null,
            .sge => if (ra.s_lo >= rb.s_hi) true else if (ra.s_hi < rb.s_lo) false else null,
        };
    }

    fn evalICmp(self: *const Ctx, cond: ICmpCond, a_id: InstId, b_id: InstId, is_ovf_out: *bool) ?bool {
        is_ovf_out.* = false;

        // 1. Direct pairwise relational fact.
        if (self.queryRel(a_id, b_id, cond)) |v| return v;

        // 2. Unsigned & signed interval comparison.
        const ra = self.getRange(a_id);
        const rb = self.getRange(b_id);
        if (evalICmpFromRanges(cond, ra, rb)) |v| return v;

        // 2b. Zero-bits alignment check: `icmp eq/ne (bit_and(x, M_const)), 0`
        //     where all bits in `M_const` are already proven 0 on `x`.
        if (cond == .eq or cond == .ne) {
            const ba_id: ?InstId = if (rb.isValid() and rb.u_lo == 0 and rb.u_hi == 0 and self.func.instConst(a_id).op == .bit_and)
                a_id
            else if (ra.isValid() and ra.u_lo == 0 and ra.u_hi == 0 and self.func.instConst(b_id).op == .bit_and)
                b_id
            else
                null;
            if (ba_id) |bid| {
                const ba = self.func.instConst(bid);
                const r_ba_a = self.getRange(ba.data.bin.a);
                const r_ba_b = self.getRange(ba.data.bin.b);
                if (r_ba_b.isValid() and r_ba_b.u_lo == r_ba_b.u_hi) {
                    const m = r_ba_b.u_lo;
                    if ((self.getZeroBits(ba.data.bin.a) & m) == m) return cond == .eq;
                } else if (r_ba_a.isValid() and r_ba_a.u_lo == r_ba_a.u_hi) {
                    const m = r_ba_a.u_lo;
                    if ((self.getZeroBits(ba.data.bin.b) & m) == m) return cond == .eq;
                }
            }
        }

        const a_ty = self.func.instConst(a_id).ty;
        const bits = intOrPtrBits(a_ty, self.func.target);
        if (bits == 0 or bits > 64) return null;
        const max_u: u128 = fullUnsignedMax(bits);
        const min_s: i128 = fullSignedMin(bits);
        const max_s: i128 = fullSignedMax(bits);

        const a_inst = self.func.instConst(a_id);
        const b_inst = self.func.instConst(b_id);

        // 3. Unsigned add overflow: `s = add(x, y); ult(s, x)` or `ugt(x, s)` (and symmetric `uge`/`ule`).
        if (a_inst.op == .add and (a_inst.data.bin.a == b_id or a_inst.data.bin.b == b_id)) {
            const rx = self.getRange(a_inst.data.bin.a);
            const ry = self.getRange(a_inst.data.bin.b);
            if (rx.isValid() and ry.isValid() and @as(u128, rx.u_hi) + @as(u128, ry.u_hi) <= max_u) {
                switch (cond) {
                    .ult => {
                        is_ovf_out.* = true;
                        return false;
                    },
                    .uge => {
                        is_ovf_out.* = true;
                        return true;
                    },
                    else => {},
                }
            }
        }
        if (b_inst.op == .add and (b_inst.data.bin.a == a_id or b_inst.data.bin.b == a_id)) {
            const rx = self.getRange(b_inst.data.bin.a);
            const ry = self.getRange(b_inst.data.bin.b);
            if (rx.isValid() and ry.isValid() and @as(u128, rx.u_hi) + @as(u128, ry.u_hi) <= max_u) {
                switch (cond) {
                    .ugt => {
                        is_ovf_out.* = true;
                        return false;
                    },
                    .ule => {
                        is_ovf_out.* = true;
                        return true;
                    },
                    else => {},
                }
            }
        }

        // 4. Unsigned sub overflow: `d = sub(x, y); ugt(d, x)` or `ult(x, d)`.
        if (a_inst.op == .sub and a_inst.data.bin.a == b_id) {
            const rx = self.getRange(a_inst.data.bin.a);
            const ry = self.getRange(a_inst.data.bin.b);
            if (rx.isValid() and ry.isValid() and rx.u_lo >= ry.u_hi) {
                if (cond == .ugt) {
                    is_ovf_out.* = true;
                    return false;
                } else if (cond == .ule) {
                    is_ovf_out.* = true;
                    return true;
                }
            }
        }
        if (b_inst.op == .sub and b_inst.data.bin.a == a_id) {
            const rx = self.getRange(b_inst.data.bin.a);
            const ry = self.getRange(b_inst.data.bin.b);
            if (rx.isValid() and ry.isValid() and rx.u_lo >= ry.u_hi) {
                if (cond == .ult) {
                    is_ovf_out.* = true;
                    return false;
                } else if (cond == .uge) {
                    is_ovf_out.* = true;
                    return true;
                }
            }
        }

        // 5. Signed add/sub overflow patterns emitted by `lower_air.lowerWithOverflow`:
        //    add: `slt(bit_and(bit_xor(s, x), bit_xor(s, y)), 0)` where `s = add(x, y)`
        //    sub: `slt(bit_and(bit_xor(x, y), bit_xor(x, d)), 0)` where `d = sub(x, y)`
        if (cond == .slt and b_inst.op == .iconst and (b_inst.data.imm64 & fullUnsignedMax(bits)) == 0 and a_inst.op == .bit_and) {
            const lx = self.func.instConst(a_inst.data.bin.a);
            const rx_i = self.func.instConst(a_inst.data.bin.b);
            if (lx.op == .bit_xor and rx_i.op == .bit_xor) {
                // Check signed add: lx = s ^ x, rx = s ^ y where s = add(x, y)
                if (self.matchSignedAddOvf(lx.data.bin.a, lx.data.bin.b, rx_i.data.bin.a, rx_i.data.bin.b, min_s, max_s)) {
                    is_ovf_out.* = true;
                    return false;
                }
                // Check signed sub: lx = x ^ y, rx = x ^ d where d = sub(x, y)
                if (self.matchSignedSubOvf(lx.data.bin.a, lx.data.bin.b, rx_i.data.bin.a, rx_i.data.bin.b, min_s, max_s) or
                    self.matchSignedSubOvf(rx_i.data.bin.a, rx_i.data.bin.b, lx.data.bin.a, lx.data.bin.b, min_s, max_s))
                {
                    is_ovf_out.* = true;
                    return false;
                }
            }
        }

        // 6. Unsigned 64-bit mul overflow: `ne(mul_hi_u(x, y), 0)` / `eq(mul_hi_u(x, y), 0)`.
        if (bits == 64 and (cond == .ne or cond == .eq)) {
            const mh_inst: ?*const Inst = if (a_inst.op == .mul_hi_u and b_inst.op == .iconst and b_inst.data.imm64 == 0)
                a_inst
            else if (b_inst.op == .mul_hi_u and a_inst.op == .iconst and a_inst.data.imm64 == 0)
                b_inst
            else
                null;
            if (mh_inst) |mh| {
                const rx = self.getRange(mh.data.bin.a);
                const ry = self.getRange(mh.data.bin.b);
                if (rx.isValid() and ry.isValid()) {
                    const prod = @mulWithOverflow(@as(u128, rx.u_hi), @as(u128, ry.u_hi));
                    if (prod[1] == 0 and prod[0] <= max_u) {
                        is_ovf_out.* = true;
                        return cond == .eq;
                    }
                }
            }
        }

        // 7. Offset-K relational checks:
        //    (a) `a <u b => a + 1 <=u b`, `a <s b => a + 1 <=s b`.
        //    (b) Stride-K bounds: if `add(base, k)` cannot wrap (`base.u_hi <= max_u - k`) and
        //        there is a dominating non-overflowing sum `s = add(base, K)` (`base <u s`, `K > k`)
        //        with `s <=u bound`, then `base + k <u s <=u bound`!
        if (a_inst.op == .add) {
            const rhs_c = self.func.instConst(a_inst.data.bin.b);
            if (rhs_c.op == .iconst) {
                const full_max = fullUnsignedMax(bits);
                const k = rhs_c.data.imm64 & full_max;
                const base = a_inst.data.bin.a;
                if (k == 1) {
                    if (cond == .ule and self.queryRel(base, b_id, .ult) == true) return true;
                    if (cond == .ugt and self.queryRel(base, b_id, .ult) == true) return false;
                    if (cond == .sle and self.queryRel(base, b_id, .slt) == true) return true;
                    if (cond == .sgt and self.queryRel(base, b_id, .slt) == true) return false;
                }
                if (k >= 1 and self.proveAddConstUlt(base, k, b_id, bits, full_max)) {
                    switch (cond) {
                        .ult, .ule, .ne => return true,
                        .uge, .ugt, .eq => return false,
                        else => {},
                    }
                }
            }
        }
        if (b_inst.op == .add) {
            const rhs_c = self.func.instConst(b_inst.data.bin.b);
            if (rhs_c.op == .iconst) {
                const full_max = fullUnsignedMax(bits);
                const k = rhs_c.data.imm64 & full_max;
                const base = b_inst.data.bin.a;
                if (k == 1) {
                    if (cond == .uge and self.queryRel(base, a_id, .ult) == true) return true;
                    if (cond == .ult and self.queryRel(base, a_id, .ult) == true) return false;
                    if (cond == .sge and self.queryRel(base, a_id, .slt) == true) return true;
                    if (cond == .slt and self.queryRel(base, a_id, .slt) == true) return false;
                }
                if (k >= 1 and self.proveAddConstUlt(base, k, a_id, bits, full_max)) {
                    switch (cond) {
                        .ugt, .uge, .ne => return true,
                        .ule, .ult, .eq => return false,
                        else => {},
                    }
                }
            }
        }

        return null;
    }

    /// Proves `base + k <u bound` (without overflow) when `base.u_hi <= max_u - k` and an active
    /// relational fact shows `base <u s` for some `s = add(base, K)` (`K > k`) with `s <=u bound`.
    fn proveAddConstUlt(self: *const Ctx, base: InstId, k: u64, bound: InstId, bits: u16, max_u: u64) bool {
        const rb = self.getRange(base);
        if (!rb.isValid() or rb.u_hi > max_u - k) return false;
        const base_idx = base.index();
        const undo_items = self.rel_undo.items;
        const scan_start = if (undo_items.len > 64) undo_items.len - 64 else 0;
        for (undo_items[scan_start..]) |u| {
            const s_idx: u32 = if (u.key.a == base_idx)
                u.key.b
            else if (u.key.b == base_idx)
                u.key.a
            else
                continue;
            const s_id = InstId.fromIndex(s_idx);
            if ((self.directRelMask(base_idx, s_idx) & condBit(.ult)) == 0) continue;
            const s_inst = self.func.instConst(s_id);
            if (s_inst.op != .add) continue;
            const other_id: InstId = if (s_inst.data.bin.a == base)
                s_inst.data.bin.b
            else if (s_inst.data.bin.b == base)
                s_inst.data.bin.a
            else
                continue;
            const other_inst = self.func.instConst(other_id);
            if (other_inst.op != .iconst) continue;
            const big_k = other_inst.data.imm64 & fullUnsignedMax(bits);
            if (big_k <= k) continue;
            if (self.queryRel(s_id, bound, .ule) == true) return true;
        }
        return false;
    }

    fn matchSignedAddOvf(self: *const Ctx, l0: InstId, l1: InstId, r0: InstId, r1: InstId, min_s: i128, max_s: i128) bool {
        // Look for common sum `s` across `(l0, l1)` and `(r0, r1)` where `s = add(x, y)`.
        const pairs = [4][3]InstId{
            .{ l0, l1, r1 },
            .{ l0, l1, r0 },
            .{ l1, l0, r1 },
            .{ l1, l0, r0 },
        };
        const matches = [4]bool{ l0 == r0, l0 == r1, l1 == r0, l1 == r1 };
        for (pairs, matches) |p, ok| {
            if (!ok) continue;
            const s_inst = self.func.instConst(p[0]);
            if (s_inst.op != .add) continue;
            const x = p[1];
            const y = p[2];
            if ((s_inst.data.bin.a == x and s_inst.data.bin.b == y) or
                (s_inst.data.bin.a == y and s_inst.data.bin.b == x))
            {
                const rx = self.getRange(x);
                const ry = self.getRange(y);
                if (!rx.isValid() or !ry.isValid()) continue;
                const sum_lo: i128 = @as(i128, rx.s_lo) + @as(i128, ry.s_lo);
                const sum_hi: i128 = @as(i128, rx.s_hi) + @as(i128, ry.s_hi);
                if (sum_lo >= min_s and sum_hi <= max_s) return true;
            }
        }
        return false;
    }

    fn matchSignedSubOvf(self: *const Ctx, l0: InstId, l1: InstId, r0: InstId, r1: InstId, min_s: i128, max_s: i128) bool {
        // Expect `lx = x ^ y` and `rx = x ^ d` (in any operand order) where `d = sub(x, y)`.
        const cands = [4][3]InstId{
            .{ l0, l1, r1 }, // x=l0==r0, y=l1, d=r1
            .{ l0, l1, r0 }, // x=l0==r1, y=l1, d=r0
            .{ l1, l0, r1 }, // x=l1==r0, y=l0, d=r1
            .{ l1, l0, r0 }, // x=l1==r1, y=l0, d=r0
        };
        const matches = [4]bool{ l0 == r0, l0 == r1, l1 == r0, l1 == r1 };
        for (cands, matches) |p, ok| {
            if (!ok) continue;
            const x = p[0];
            const y = p[1];
            const d_inst = self.func.instConst(p[2]);
            if (d_inst.op != .sub) continue;
            if (d_inst.data.bin.a == x and d_inst.data.bin.b == y) {
                const rx = self.getRange(x);
                const ry = self.getRange(y);
                if (!rx.isValid() or !ry.isValid()) continue;
                const diff_lo: i128 = @as(i128, rx.s_lo) - @as(i128, ry.s_hi);
                const diff_hi: i128 = @as(i128, rx.s_hi) - @as(i128, ry.s_lo);
                if (diff_lo >= min_s and diff_hi <= max_s) return true;
            }
        }
        return false;
    }

    fn computeInstZeroBits(self: *const Ctx, inst: *const Inst) u64 {
        const bits = intOrPtrBits(inst.ty, self.func.target);
        if (bits == 0 or bits > 64) return 0;
        const full_mask = fullUnsignedMax(bits);
        return switch (inst.op) {
            .iconst => (~inst.data.imm64) & full_mask,
            .stack_addr => blk: {
                const slot = self.func.slots.items[inst.data.slot_off.slot.index()];
                if (slot.alignment <= 1 or !std.math.isPowerOfTwo(slot.alignment)) break :blk 0;
                const align_low: u64 = @as(u64, slot.alignment) - 1;
                const off_low = lowZeroMask(~@as(u64, inst.data.slot_off.off));
                break :blk (align_low & off_low) & full_mask;
            },
            .ptr_to_int, .int_to_ptr => blk: {
                const src = inst.data.un.a;
                if (intOrPtrBits(self.func.instConst(src).ty, self.func.target) != bits) break :blk 0;
                break :blk self.getZeroBits(src) & full_mask;
            },
            .zext => blk: {
                const src = inst.data.un.a;
                const sbits = intOrPtrBits(self.func.instConst(src).ty, self.func.target);
                if (sbits == 0 or sbits > 64) break :blk 0;
                const upper = full_mask ^ fullUnsignedMax(sbits);
                break :blk (self.getZeroBits(src) | upper) & full_mask;
            },
            .trunc => self.getZeroBits(inst.data.un.a) & full_mask,
            .bit_and => (self.getZeroBits(inst.data.bin.a) | self.getZeroBits(inst.data.bin.b)) & full_mask,
            .bit_or => (self.getZeroBits(inst.data.bin.a) & self.getZeroBits(inst.data.bin.b)) & full_mask,
            .shl => blk: {
                const rb = self.func.instConst(inst.data.bin.b);
                if (rb.op != .iconst or rb.data.imm64 >= bits) break :blk 0;
                const sh: u6 = @intCast(rb.data.imm64);
                const low_z: u64 = if (sh == 0) 0 else (@as(u64, 1) << sh) - 1;
                break :blk ((self.getZeroBits(inst.data.bin.a) << sh) | low_z) & full_mask;
            },
            .add, .sub, .ptr_add => blk: {
                const za = lowZeroMask(self.getZeroBits(inst.data.bin.a));
                const zb = lowZeroMask(self.getZeroBits(inst.data.bin.b));
                break :blk (za & zb) & full_mask;
            },
            else => 0,
        };
    }

    fn recordMinSelectRels(self: *Ctx, dst_id: InstId, cur_id: InstId, is_signed: bool, depth: u32) Allocator.Error!void {
        if (depth >= 8) return;
        const ci = self.func.instConst(cur_id);
        if (ci.op != .select) return;
        const cond = self.func.instConst(ci.data.select.cond);
        if (cond.op != .icmp) return;
        const t = ci.data.select.t;
        const f = ci.data.select.f;
        const ic = cond.data.icmp;
        const matched = if (is_signed) switch (ic.cond) {
            .slt, .sle => ic.a == t and ic.b == f,
            .sgt, .sge => ic.b == t and ic.a == f,
            else => false,
        } else switch (ic.cond) {
            .ult, .ule => ic.a == t and ic.b == f,
            .ugt, .uge => ic.b == t and ic.a == f,
            else => false,
        };
        if (!matched) return;
        const rel: ICmpCond = if (is_signed) .sle else .ule;
        try self.addRel(dst_id, t, rel);
        try self.addRel(dst_id, f, rel);
        try self.recordMinSelectRels(dst_id, t, is_signed, depth + 1);
        try self.recordMinSelectRels(dst_id, f, is_signed, depth + 1);
    }

    fn recordMinMaxSelectRels(self: *Ctx, dst_id: InstId) Allocator.Error!void {
        const ci = self.func.instConst(dst_id);
        if (ci.op != .select) return;
        const cond = self.func.instConst(ci.data.select.cond);
        if (cond.op != .icmp) return;
        const t = ci.data.select.t;
        const f = ci.data.select.f;
        const ic = cond.data.icmp;
        const is_umin = switch (ic.cond) {
            .ult, .ule => ic.a == t and ic.b == f,
            .ugt, .uge => ic.b == t and ic.a == f,
            else => false,
        };
        if (is_umin) {
            try self.recordMinSelectRels(dst_id, dst_id, false, 0);
            return;
        }
        const is_smin = switch (ic.cond) {
            .slt, .sle => ic.a == t and ic.b == f,
            .sgt, .sge => ic.b == t and ic.a == f,
            else => false,
        };
        if (is_smin) {
            try self.recordMinSelectRels(dst_id, dst_id, true, 0);
            return;
        }
        const is_umax = switch (ic.cond) {
            .ugt, .uge => ic.a == t and ic.b == f,
            .ult, .ule => ic.b == t and ic.a == f,
            else => false,
        };
        if (is_umax) {
            try self.addRel(dst_id, t, .uge);
            try self.addRel(dst_id, f, .uge);
            return;
        }
        const is_smax = switch (ic.cond) {
            .sgt, .sge => ic.a == t and ic.b == f,
            .slt, .sle => ic.b == t and ic.a == f,
            else => false,
        };
        if (is_smax) {
            try self.addRel(dst_id, t, .sge);
            try self.addRel(dst_id, f, .sge);
        }
    }

    fn computeInstRange(self: *const Ctx, inst: *const Inst) IntRange {
        const bits = intOrPtrBits(inst.ty, self.func.target);
        if (bits == 0 or bits > 64) return .{};
        const max_u = fullUnsignedMax(bits);
        const min_s = fullSignedMin(bits);
        const max_s = fullSignedMax(bits);

        switch (inst.op) {
            .iconst => return IntRange.singleton(bits, inst.data.imm64),
            .zext => {
                const src = self.getRange(inst.data.un.a);
                if (!src.isValid()) return IntRange.full(bits);
                var r = IntRange.full(bits);
                r = r.tightenUnsigned(src.u_lo, @min(src.u_hi, fullUnsignedMax(src.bits)));
                return r;
            },
            .sext => {
                const src = self.getRange(inst.data.un.a);
                if (!src.isValid()) return IntRange.full(bits);
                var r = IntRange.full(bits);
                r = r.tightenSigned(src.s_lo, src.s_hi);
                return r;
            },
            .trunc => {
                const src = self.getRange(inst.data.un.a);
                if (!src.isValid()) return IntRange.full(bits);
                var r = IntRange.full(bits);
                if (src.u_hi <= max_u) {
                    r = r.tightenUnsigned(src.u_lo, src.u_hi);
                }
                return r;
            },
            .bit_and => {
                const ra = self.getRange(inst.data.bin.a);
                const rb = self.getRange(inst.data.bin.b);
                var r = IntRange.full(bits);
                if (ra.isValid() and rb.isValid()) {
                    r = r.tightenUnsigned(0, @min(ra.u_hi, rb.u_hi));
                }
                return r;
            },
            .shr_s => {
                const ra = self.getRange(inst.data.bin.a);
                const rb = self.func.instConst(inst.data.bin.b);
                if (ra.isValid() and ra.s_lo >= 0 and rb.op == .iconst and rb.data.imm64 < bits) {
                    const sh: u6 = @intCast(rb.data.imm64);
                    var r = IntRange.full(bits);
                    r = r.tightenUnsigned(ra.u_lo >> sh, ra.u_hi >> sh);
                    return r;
                }
                return IntRange.full(bits);
            },
            .shr_u => {
                const ra = self.getRange(inst.data.bin.a);
                const rb = self.func.instConst(inst.data.bin.b);
                if (ra.isValid() and rb.op == .iconst and rb.data.imm64 < bits) {
                    const sh: u6 = @intCast(rb.data.imm64);
                    var r = IntRange.full(bits);
                    r = r.tightenUnsigned(ra.u_lo >> sh, ra.u_hi >> sh);
                    return r;
                }
                return IntRange.full(bits);
            },
            .rem_u => {
                const rb = self.getRange(inst.data.bin.b);
                if (rb.isValid() and rb.u_hi > 0) {
                    var r = IntRange.full(bits);
                    r = r.tightenUnsigned(0, rb.u_hi - 1);
                    return r;
                }
                return IntRange.full(bits);
            },
            .div_u => {
                const ra = self.getRange(inst.data.bin.a);
                const rb = self.getRange(inst.data.bin.b);
                if (ra.isValid() and rb.isValid() and rb.u_lo > 0) {
                    var r = IntRange.full(bits);
                    r = r.tightenUnsigned(ra.u_lo / rb.u_hi, ra.u_hi / rb.u_lo);
                    return r;
                }
                return IntRange.full(bits);
            },
            .clz => {
                const ra = self.getRange(inst.data.un.a);
                var r = IntRange.full(bits);
                const hi: u64 = if (ra.isValid() and ra.u_lo > 0) bits - 1 else bits;
                r = r.tightenUnsigned(0, hi);
                return r;
            },
            .mul => {
                const ra = self.getRange(inst.data.bin.a);
                const rb = self.getRange(inst.data.bin.b);
                var r = IntRange.full(bits);
                if (ra.isValid() and rb.isValid()) {
                    const hi_ovf = @mulWithOverflow(@as(u128, ra.u_hi), @as(u128, rb.u_hi));
                    if (hi_ovf[1] == 0 and hi_ovf[0] <= @as(u128, max_u)) {
                        r = r.tightenUnsigned(@intCast(@as(u128, ra.u_lo) * @as(u128, rb.u_lo)), @intCast(hi_ovf[0]));
                    }
                }
                return r;
            },
            .add => {
                const ra = self.getRange(inst.data.bin.a);
                const rb = self.getRange(inst.data.bin.b);
                var r = IntRange.full(bits);
                if (ra.isValid() and rb.isValid()) {
                    if (@as(u128, ra.u_hi) + @as(u128, rb.u_hi) <= max_u) {
                        r = r.tightenUnsigned(ra.u_lo + rb.u_lo, ra.u_hi + rb.u_hi);
                    }
                    const s_lo: i128 = @as(i128, ra.s_lo) + @as(i128, rb.s_lo);
                    const s_hi: i128 = @as(i128, ra.s_hi) + @as(i128, rb.s_hi);
                    if (s_lo >= min_s and s_hi <= max_s) {
                        r = r.tightenSigned(@intCast(s_lo), @intCast(s_hi));
                    }
                }
                return r;
            },
            .sub => {
                const ra = self.getRange(inst.data.bin.a);
                const rb = self.getRange(inst.data.bin.b);
                var r = IntRange.full(bits);
                if (ra.isValid() and rb.isValid()) {
                    if (ra.u_lo >= rb.u_hi) {
                        r = r.tightenUnsigned(ra.u_lo - rb.u_hi, ra.u_hi - rb.u_lo);
                    }
                    const s_lo: i128 = @as(i128, ra.s_lo) - @as(i128, rb.s_hi);
                    const s_hi: i128 = @as(i128, ra.s_hi) - @as(i128, rb.s_lo);
                    if (s_lo >= min_s and s_hi <= max_s) {
                        r = r.tightenSigned(@intCast(s_lo), @intCast(s_hi));
                    }
                }
                return r;
            },
            else => return IntRange.full(bits),
        }
    }

    fn processBlock(self: *Ctx, bb: BlockId) Allocator.Error!void {
        const insts = self.func.blockConst(bb).insts.items;
        for (insts) |iid| {
            const inst = self.func.instConst(iid);
            switch (inst.op) {
                .icmp => {
                    var is_ovf = false;
                    const known: ?bool = if (self.known_bool[iid.index()] != 0)
                        self.known_bool[iid.index()] > 0
                    else
                        self.evalICmp(inst.data.icmp.cond, inst.data.icmp.a, inst.data.icmp.b, &is_ovf);
                    if (known) |val| {
                        // Safe to fold `iid` in place: `iid` is defined in `bb`, so every
                        // use of `iid` is dominated by `bb` where current facts hold!
                        const p = self.func.instPtr(iid);
                        p.op = .iconst;
                        p.data = .{ .imm64 = if (val) 1 else 0 };
                        try self.setRange(iid, IntRange.singleton(1, if (val) 1 else 0));
                        try self.setBool(iid, val);
                        self.stats.icmps_folded += 1;
                        if (is_ovf) self.stats.overflows_eliminated += 1;
                    }
                },
                .br_if => {
                    const cond_id = inst.data.br_if.cond;
                    const known: ?bool = blk: {
                        if (self.known_bool[cond_id.index()] != 0) {
                            break :blk self.known_bool[cond_id.index()] > 0;
                        }
                        const ci = self.func.instConst(cond_id);
                        if (ci.op == .iconst) break :blk ci.data.imm64 != 0;
                        if (ci.op == .icmp) {
                            var is_ovf = false;
                            break :blk self.evalICmp(ci.data.icmp.cond, ci.data.icmp.a, ci.data.icmp.b, &is_ovf);
                        }
                        break :blk null;
                    };
                    if (known) |val| {
                        // Fold only THIS block's `br_if` into `jmp` (never mutating `cond_id`
                        // if `cond_id` was defined in a dominating block!).
                        const br = self.func.getBrIf(inst.data.br_if.payload);
                        const p = self.func.instPtr(iid);
                        p.op = .jmp;
                        p.data = .{ .jmp = if (val)
                            .{ .target = br.then_bb, .args = br.then_args }
                        else
                            .{ .target = br.else_bb, .args = br.else_args } };
                        self.stats.branches_folded += 1;
                    }
                },
                .br_table => {
                    // Fold `br_table(val)` when `val` has a proven singleton range (e.g.
                    // dominated by `br_if(icmp(.eq, val, K))` in `consumeCrlf`).
                    const vr = self.getRange(inst.data.br_table.val);
                    if (vr.isValid() and vr.u_lo == vr.u_hi) {
                        const v = vr.u_lo;
                        const view = self.func.getBrTable(inst.data.br_table.payload);
                        var dst_bb = view.default_bb;
                        var dst_args = view.default_args;
                        for (0..view.case_count) |ci| {
                            const c = view.caseAt(self.func, @intCast(ci));
                            if (v >= c.lo and v <= c.hi) {
                                dst_bb = c.target;
                                dst_args = c.args;
                                break;
                            }
                        }
                        const p = self.func.instPtr(iid);
                        p.op = .jmp;
                        p.data = .{ .jmp = .{ .target = dst_bb, .args = dst_args } };
                        self.stats.branches_folded += 1;
                    }
                },
                .int_to_float_u => {
                    const src_id = inst.data.un.a;
                    const src_r = self.getRange(src_id);
                    const src_bits = intOrPtrBits(self.func.instConst(src_id).ty, self.func.target);
                    if (src_r.isValid() and src_bits >= 8 and src_bits <= 64 and
                        src_r.u_hi <= @as(u64, @intCast(fullSignedMax(src_bits))))
                    {
                        self.func.instPtr(iid).op = .int_to_float_s;
                        self.stats.u2f_narrowed += 1;
                    }
                },
                .div_s => {
                    // When `range` proves the dividend is non-negative (`s_lo >= 0`), signed
                    // division by `2^k` (`1 <= k < bits`) is exact unsigned right-shift `x >>u k`.
                    const a_id = inst.data.bin.a;
                    const b_i = self.func.instConst(inst.data.bin.b);
                    const bits = intOrPtrBits(inst.ty, self.func.target);
                    if (bits > 1 and bits <= 64 and b_i.op == .iconst) {
                        const sb = signExtend(b_i.data.imm64, bits);
                        const ra = self.getRange(a_id);
                        if (ra.isValid() and ra.s_lo >= 0 and sb > 1 and std.math.isPowerOfTwo(@as(u64, @intCast(sb)))) {
                            const k: u64 = @ctz(@as(u64, @intCast(sb)));
                            if (k >= 1 and k < bits) {
                                const k_id = InstId.fromIndex(@intCast(self.func.insts.items.len));
                                try self.func.insts.append(self.gpa, .{
                                    .op = .iconst,
                                    .ty = inst.ty,
                                    .block = BlockId.fromIndex(0),
                                    .data = .{ .imm64 = k },
                                });
                                try self.hoisted_consts.append(self.gpa, k_id);
                                const p = self.func.instPtr(iid);
                                p.op = .shr_u;
                                p.data = .{ .bin = .{ .a = a_id, .b = k_id } };
                                var r = IntRange.full(bits);
                                r = r.tightenUnsigned(ra.u_lo >> @intCast(k), ra.u_hi >> @intCast(k));
                                try self.setRange(iid, r);
                                self.stats.icmps_folded += 1;
                                continue;
                            }
                        }
                    }
                    const r = self.computeInstRange(inst);
                    if (r.isValid()) try self.setRange(iid, r);
                },
                .shr_s, .shr_u => {
                    // When `x >= 0` (`s_lo >= 0`), both `shr_s(x, W-1)` and `shr_u(x, W-1)`
                    // (the sign-bias terms emitted by GVN for `div_s(x, 2^k)`) are identically 0.
                    const a_id = inst.data.bin.a;
                    const b_i = self.func.instConst(inst.data.bin.b);
                    const bits = intOrPtrBits(inst.ty, self.func.target);
                    if (bits > 1 and bits <= 64 and b_i.op == .iconst and b_i.data.imm64 == bits - 1) {
                        const ra = self.getRange(a_id);
                        if (ra.isValid() and ra.s_lo >= 0) {
                            const p = self.func.instPtr(iid);
                            p.op = .iconst;
                            p.data = .{ .imm64 = 0 };
                            try self.setRange(iid, IntRange.singleton(bits, 0));
                            self.stats.icmps_folded += 1;
                            continue;
                        }
                    }
                    const r = self.computeInstRange(inst);
                    if (r.isValid()) try self.setRange(iid, r);
                },
                else => {
                    const r = self.computeInstRange(inst);
                    if (r.isValid()) {
                        try self.setRange(iid, r);
                    }
                    const zb = self.computeInstZeroBits(inst);
                    if (zb != 0) {
                        try self.addZeroBits(iid, zb);
                    }
                    if (inst.op == .select and inst.ty.isInt()) {
                        try self.recordMinMaxSelectRels(iid);
                    }
                },
            }
        }
    }
};

fn intOrPtrBits(ty: ScalarType, target: ir.TargetConfig) u16 {
    return if (ty.isInt() or ty == .ptr) ty.bitSize(target) else 0;
}

/// Runs DomTree-scoped value-range propagation and guard/overflow elimination on `func`.
/// Leaves `func` verifier-clean; caller should run `simplify_cfg` if `stats.changedAny()`.
pub fn run(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!Stats {
    var stats: Stats = .{};
    const num_insts = func.insts.items.len;
    if (func.blocks.items.len == 0 or num_insts == 0 or cfg.rpo.len == 0) return stats;

    const ranges = try gpa.alloc(IntRange, num_insts);
    defer gpa.free(ranges);
    @memset(ranges, .{});

    const known_bool = try gpa.alloc(i8, num_insts);
    defer gpa.free(known_bool);
    @memset(known_bool, 0);

    const zero_bits = try gpa.alloc(u64, num_insts);
    defer gpa.free(zero_bits);
    @memset(zero_bits, 0);

    var ctx: Ctx = .{
        .gpa = gpa,
        .func = func,
        .cfg = cfg,
        .ranges = ranges,
        .known_bool = known_bool,
        .zero_bits = zero_bits,
        .stats = &stats,
    };
    defer ctx.deinit();

    const Frame = struct {
        bb: BlockId,
        next_child: usize,
        mark: ScopeMark,
    };
    var stack: std.ArrayListUnmanaged(Frame) = .empty;
    defer stack.deinit(gpa);

    const root = BlockId.fromIndex(0);
    const root_mark = ctx.mark();
    try ctx.processBlock(root);
    try stack.append(gpa, .{ .bb = root, .next_child = 0, .mark = root_mark });

    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        const children = cfg.domChildren(top.bb);
        if (top.next_child < children.len) {
            const parent_bb = top.bb;
            const child = children[top.next_child];
            top.next_child += 1;

            const child_mark = ctx.mark();

            // Push edge facts ONLY when `child` has `parent_bb` as its sole predecessor!
            const child_preds = cfg.preds(child);
            if (child_preds.len == 1 and child_preds[0] == parent_bb) {
                if (func.blockConst(parent_bb).terminator()) |tid| {
                    const term = func.instConst(tid);
                    if (term.op == .br_if) {
                        const br = func.getBrIf(term.data.br_if.payload);
                        if (br.then_bb != br.else_bb) {
                            if (child == br.then_bb) {
                                try ctx.assumeCond(term.data.br_if.cond, true);
                            } else if (child == br.else_bb) {
                                try ctx.assumeCond(term.data.br_if.cond, false);
                            }
                        }
                    } else if (term.op == .br_table) {
                        const view = func.getBrTable(term.data.br_table.payload);
                        if (view.default_bb != child) {
                            var match_count: u32 = 0;
                            var lo: u64 = 0;
                            var hi: u64 = 0;
                            for (0..view.case_count) |ci| {
                                const c = view.caseAt(func, @intCast(ci));
                                if (c.target == child) {
                                    match_count += 1;
                                    lo = c.lo;
                                    hi = c.hi;
                                    if (match_count > 1) break;
                                }
                            }
                            if (match_count == 1 and lo <= hi) {
                                const v_id = term.data.br_table.val;
                                const vr = ctx.getRange(v_id);
                                if (vr.isValid()) {
                                    try ctx.setRange(v_id, vr.tightenUnsigned(lo, hi));
                                }
                            }
                        }
                    }
                }
            }

            try ctx.processBlock(child);
            try stack.append(gpa, .{ .bb = child, .next_child = 0, .mark = child_mark });
        } else {
            const done = stack.pop().?;
            ctx.rollback(done.mark);
        }
    }

    if (ctx.hoisted_consts.items.len > 0) {
        try func.blockPtr(root).insts.insertSlice(gpa, 0, ctx.hoisted_consts.items);
    }

    return stats;
}
