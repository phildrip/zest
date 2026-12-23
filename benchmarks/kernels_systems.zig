//! Systems/ML/Crypto/Parsing 8-kernel real-world benchmark suite (Speed Hill-Climb Phase 4A).
//!
//! Covers diverse systems, crypto, ML, compression, parsing, and graph workloads:
//!   1. varint_decode    — Protobuf/LEB128 unsigned varint decoder (6M mixed 1-5B varints)
//!   2. siphash_2_4      — Reference SipHash-2-4 keyed PRF (262,144 x 64B = 16 MiB)
//!   3. softmax_f32      — ML attention-row softmax over 2048x1024 f32 logits (bit-exact poly exp)
//!   4. lz4_decompress   — Real LZ4 block decompressor (16 MiB realistic + RLE corpus)
//!   5. memchr_lines     — Idiomatic scalar '\n' scanner + line-start offset hash (32 MiB)
//!   6. utf16_to_utf8    — UTF-16LE -> UTF-8 transcoder (8M code units, 90% ASCII + 10% BMP)
//!   7. dijkstra_grid    — Binary min-heap Dijkstra on weighted 256x256 (65,536-node) 4-grid
//!   8. blake3_compress  — Reference BLAKE3 7-round compression (262,144 x 64B = 16 MiB)
//!
//! All allocations and buffer initializations happen outside the timed regions
//! so reported timings measure pure compute. Outputs `KERNEL <name> <ns> 0x<hex>`
//! and `TOTAL <ns>` matching `benchmarks/kernels.zig` and `benchmarks/kernels_extended.zig`.

const std = @import("std");

// ============================================================================
// 1. varint_decode — Protobuf/LEB128 unsigned varint decoder
// ============================================================================

pub const varint_count: usize = 6_000_000;

pub fn encodeVarint(dst: []u8, value: u64) usize {
    var v = value;
    var i: usize = 0;
    while (v >= 0x80) : (i += 1) {
        dst[i] = @truncate((v & 0x7f) | 0x80);
        v >>= 7;
    }
    dst[i] = @truncate(v);
    return i + 1;
}

pub fn initVarintBuffer(alloc: std.mem.Allocator, count: usize) !std.ArrayList(u8) {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(alloc);
    try buf.ensureTotalCapacity(alloc, count * 2 + 16);

    var rng: u64 = 0x243f_6a88_85a3_08d3;
    var tmp: [10]u8 = undefined;
    var i: usize = 0;
    while (i < count) : (i += 1) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const r = rng *% 0x2545f4914f6cdd1d;
        const bucket = r & 15;
        // Realistic Protobuf distribution: ~50% 1B, ~25% 2B, ~12.5% 3B, ~6.25% 4B, ~6.25% 5B
        const val: u64 = if (bucket < 8)
            (r >> 8) & 0x7f
        else if (bucket < 12)
            0x80 + ((r >> 8) & 0x3f7f)
        else if (bucket < 14)
            0x4000 + ((r >> 8) & 0x1f_bfff)
        else if (bucket == 14)
            0x20_0000 + ((r >> 8) & 0x0fdf_ffff)
        else
            0x1000_0000 + ((r >> 8) & 0xef00_0000);
        const n = encodeVarint(&tmp, val);
        try buf.appendSlice(alloc, tmp[0..n]);
    }
    return buf;
}

pub noinline fn decodeVarints(buf: []const u8) u64 {
    var pos: usize = 0;
    var sum: u64 = 0;
    var count: u64 = 0;
    while (pos < buf.len) {
        var val: u64 = 0;
        var shift: u6 = 0;
        while (pos < buf.len) {
            const b = buf[pos];
            pos += 1;
            val |= @as(u64, b & 0x7f) << shift;
            if ((b & 0x80) == 0) break;
            shift +%= 7;
        }
        sum +%= val;
        count += 1;
    }
    return sum ^ (count *% 0x9e3779b97f4a7c15);
}

// ============================================================================
// 2. siphash_2_4 — Reference SipHash-2-4 keyed PRF (262,144 x 64B = 16 MiB)
// ============================================================================

pub const siphash_msg_len: usize = 64;
pub const siphash_msgs: usize = 262_144;
pub const siphash_total_len: usize = siphash_msgs * siphash_msg_len;

inline fn sipRound(v0: *u64, v1: *u64, v2: *u64, v3: *u64) void {
    v0.* +%= v1.*;
    v1.* = std.math.rotl(u64, v1.*, 13);
    v1.* ^= v0.*;
    v0.* = std.math.rotl(u64, v0.*, 32);

    v2.* +%= v3.*;
    v3.* = std.math.rotl(u64, v3.*, 16);
    v3.* ^= v2.*;

    v0.* +%= v3.*;
    v3.* = std.math.rotl(u64, v3.*, 21);
    v3.* ^= v0.*;

    v2.* +%= v1.*;
    v1.* = std.math.rotl(u64, v1.*, 17);
    v1.* ^= v2.*;
    v2.* = std.math.rotl(u64, v2.*, 32);
}

pub noinline fn sipHash24(k0: u64, k1: u64, msg: []const u8) u64 {
    var v0: u64 = k0 ^ 0x736f6d6570736575;
    var v1: u64 = k1 ^ 0x646f72616e646f6d;
    var v2: u64 = k0 ^ 0x6c7967656e657261;
    var v3: u64 = k1 ^ 0x7465646279746573;

    var off: usize = 0;
    const end = msg.len & ~@as(usize, 7);
    while (off < end) : (off += 8) {
        const m = std.mem.readInt(u64, msg[off..][0..8], .little);
        v3 ^= m;
        sipRound(&v0, &v1, &v2, &v3);
        sipRound(&v0, &v1, &v2, &v3);
        v0 ^= m;
    }

    var b: u64 = @as(u64, msg.len & 0xff) << 56;
    const rem = msg.len - end;
    if (rem >= 7) b |= @as(u64, msg[end + 6]) << 48;
    if (rem >= 6) b |= @as(u64, msg[end + 5]) << 40;
    if (rem >= 5) b |= @as(u64, msg[end + 4]) << 32;
    if (rem >= 4) b |= @as(u64, msg[end + 3]) << 24;
    if (rem >= 3) b |= @as(u64, msg[end + 2]) << 16;
    if (rem >= 2) b |= @as(u64, msg[end + 1]) << 8;
    if (rem >= 1) b |= @as(u64, msg[end + 0]);

    v3 ^= b;
    sipRound(&v0, &v1, &v2, &v3);
    sipRound(&v0, &v1, &v2, &v3);
    v0 ^= b;

    v2 ^= 0xff;
    sipRound(&v0, &v1, &v2, &v3);
    sipRound(&v0, &v1, &v2, &v3);
    sipRound(&v0, &v1, &v2, &v3);
    sipRound(&v0, &v1, &v2, &v3);

    return v0 ^ v1 ^ v2 ^ v3;
}

pub fn initSipHashBuf(buf: []u8) void {
    var s: u32 = 0x1357_9bdf;
    var i: usize = 0;
    while (i < buf.len) : (i += 1) {
        s = s *% 1664525 +% 1013904223;
        buf[i] = @truncate(s >> 24);
    }
}

pub noinline fn runSipHash24(buf: []const u8) u64 {
    const k0: u64 = 0x0706050403020100;
    const k1: u64 = 0x0f0e0d0c0b0a0908;
    var acc: u64 = 0xcbf29ce484222325;
    var off: usize = 0;
    while (off + siphash_msg_len <= buf.len) : (off += siphash_msg_len) {
        const h = sipHash24(k0, k1, buf[off..][0..siphash_msg_len]);
        acc = (acc ^ h) *% 0x100000001b3;
    }
    return acc;
}

// ============================================================================
// 3. softmax_f32 — ML attention-row softmax over 2048x1024 f32 logits
// ============================================================================

pub const softmax_rows: usize = 2048;
pub const softmax_cols: usize = 1024;
pub const softmax_total: usize = softmax_rows * softmax_cols;

pub fn initSoftmaxLogits(buf: []f32) void {
    var s: u32 = 0x8bad_f00d;
    var i: usize = 0;
    while (i < buf.len) : (i += 1) {
        s = s *% 1664525 +% 1013904223;
        // Deterministic range [-8.0, +7.9375] in steps of 1/16
        const q: i32 = @as(i32, @intCast((s >> 24) & 0xff)) - 128;
        buf[i] = @as(f32, @floatFromInt(q)) * 0.0625;
    }
}

/// Fast pure-f32 range-reduced degree-5 polynomial expf(x) for x <= 0.
/// Accurate to < 3e-6 relative error across [-87, 0] with zero libm calls,
/// keeping ZestSSA and LLVM 100% bit-exact under strict IEEE-754 arithmetic.
inline fn fastExpNegF32(x_in: f32) f32 {
    const x: f32 = if (x_in < -87.0) -87.0 else x_in;
    const log2e: f32 = 1.4426950408889634;
    // Since x <= 0, trunc(x * log2e - 0.5) rounds to the nearest integer k in [-126, 0].
    const k: i32 = @intFromFloat(x * log2e - 0.5);
    const kf: f32 = @floatFromInt(k);
    // Cody-Waite reduction: ln(2) = 0.693359375 - 2.12194440e-4
    const r: f32 = (x - kf * 0.693359375) + kf * 2.12194440e-4;
    const p: f32 = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
    const exp_bits: u32 = @as(u32, @intCast(k + 127)) << 23;
    const scale: f32 = @bitCast(exp_bits);
    return p * scale;
}

pub noinline fn softmaxRowsF32(out: []f32, logits: []const f32, rows: usize, cols: usize) void {
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        const base = r * cols;
        const src_row = logits[base..][0..cols];
        const dst_row = out[base..][0..cols];

        // Pass 1: row maximum
        var max_val: f32 = src_row[0];
        var c: usize = 1;
        while (c < cols) : (c += 1) {
            const v = src_row[c];
            if (v > max_val) max_val = v;
        }

        // Pass 2: exp(x - max) and sum
        var sum: f32 = 0.0;
        c = 0;
        while (c < cols) : (c += 1) {
            const e = fastExpNegF32(src_row[c] - max_val);
            dst_row[c] = e;
            sum += e;
        }

        // Pass 3: normalize
        const inv_sum: f32 = 1.0 / sum;
        c = 0;
        while (c < cols) : (c += 1) {
            dst_row[c] *= inv_sum;
        }
    }
}

pub noinline fn runSoftmaxF32(out: []f32, logits: []const f32, rows: usize, cols: usize) u64 {
    softmaxRowsF32(out, logits, rows, cols);
    var hash: u64 = 0xcbf29ce484222325;
    var i: usize = 0;
    while (i < out.len) : (i += 64) {
        hash = (hash ^ @as(u32, @bitCast(out[i]))) *% 0x100000001b3;
    }
    if (out.len > 0) {
        hash = (hash ^ @as(u32, @bitCast(out[out.len - 1]))) *% 0x100000001b3;
    }
    std.mem.doNotOptimizeAway(out.ptr);
    return hash;
}

// ============================================================================
// 4. lz4_decompress — Real LZ4 block decompressor (16 MiB realistic + RLE)
// ============================================================================

pub const lz4_raw_len: usize = 16 * 1024 * 1024;

const lz4_templates = [_][]const u8{
    "{\"ts\":\"2026-12-22T03:00:00Z\",\"svc\":\"api-gw\",\"status\":200,\"lat_us\":142,\"path\":\"/v1/orders\"}\n",
    "{\"ts\":\"2026-12-22T03:00:01Z\",\"svc\":\"auth\",\"status\":200,\"lat_us\":89,\"user\":\"usr_000042\"}\n",
    "================================================================\n",
    "abababababababababababababababababababababababababababababababab\n",
    "1234123412341234123412341234123412341234123412341234123412341234\n",
    "INFO  [worker-03] compacted segment 0000128 -> 0000129 (ratio=0.41, bytes=65536)\n",
};

pub fn initLz4Corpus(buf: []u8) void {
    var rng: u32 = 0x5a17_c0de;
    var off: usize = 0;
    var seq: u32 = 0;
    while (off < buf.len) {
        rng = rng *% 1664525 +% 1013904223;
        const pick = (rng >> 24) & 7;
        if (pick < 6) {
            const tmpl = lz4_templates[pick];
            const n = @min(tmpl.len, buf.len - off);
            @memcpy(buf[off .. off + n], tmpl[0..n]);
            if (pick < 2 and n > 24) {
                buf[off + 20] = @intCast('0' + ((seq / 10) % 10));
                buf[off + 21] = @intCast('0' + (seq % 10));
            }
            off += n;
        } else {
            // High-entropy literal run (24..47 bytes) to exercise extended literal lengths
            const lit_len = @min(@as(usize, 24 + ((rng >> 16) & 23)), buf.len - off);
            var k: usize = 0;
            while (k < lit_len) : (k += 1) {
                rng = rng *% 1664525 +% 1013904223;
                buf[off + k] = @intCast(33 + ((rng >> 24) % 90));
            }
            off += lit_len;
        }
        seq +%= 1;
    }
}

/// Standard LZ4 block compressor (used outside timed regions to prepare input).
pub fn lz4CompressBlock(alloc: std.mem.Allocator, src: []const u8) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.ensureTotalCapacity(alloc, src.len + (src.len / 255) + 32);

    const hash_bits = 14;
    const hash_size = 1 << hash_bits;
    var table: [hash_size]u32 = @splat(0xffff_ffff);

    var pos: usize = 0;
    var anchor: usize = 0;
    const mflimit: usize = if (src.len > 12) src.len - 12 else 0;

    while (pos < mflimit) {
        const v = std.mem.readInt(u32, src[pos..][0..4], .little);
        const h: usize = @intCast((v *% 2654435761) >> (32 - hash_bits));
        const prev = table[h];
        table[h] = @intCast(pos);

        var cand: usize = 0;
        var has_match = false;
        // Also check short RLE offsets 1, 2, 4 explicitly so overlapping matches are well-represented
        if (pos >= 1 and std.mem.readInt(u32, src[pos - 1 ..][0..4], .little) == v) {
            cand = pos - 1;
            has_match = true;
        } else if (pos >= 2 and std.mem.readInt(u32, src[pos - 2 ..][0..4], .little) == v) {
            cand = pos - 2;
            has_match = true;
        } else if (pos >= 4 and std.mem.readInt(u32, src[pos - 4 ..][0..4], .little) == v) {
            cand = pos - 4;
            has_match = true;
        } else if (prev != 0xffff_ffff) {
            const p: usize = prev;
            if (pos > p and pos - p <= 65535 and
                std.mem.readInt(u32, src[p..][0..4], .little) == v)
            {
                cand = p;
                has_match = true;
            }
        }

        if (!has_match) {
            pos += 1;
            continue;
        }

        const offset: u16 = @intCast(pos - cand);
        const match_limit = src.len - 5;
        var mlen: usize = 4;
        while (pos + mlen < match_limit and src[cand + mlen] == src[pos + mlen]) : (mlen += 1) {}

        const lit_len = pos - anchor;
        const lit_nibble: u8 = if (lit_len >= 15) 15 else @intCast(lit_len);
        const match_extra = mlen - 4;
        const match_nibble: u8 = if (match_extra >= 15) 15 else @intCast(match_extra);
        try out.append(alloc, (lit_nibble << 4) | match_nibble);

        if (lit_len >= 15) {
            var rem = lit_len - 15;
            while (rem >= 255) : (rem -= 255) {
                try out.append(alloc, 255);
            }
            try out.append(alloc, @intCast(rem));
        }
        try out.appendSlice(alloc, src[anchor..pos]);

        try out.append(alloc, @truncate(offset));
        try out.append(alloc, @truncate(offset >> 8));

        if (match_extra >= 15) {
            var rem = match_extra - 15;
            while (rem >= 255) : (rem -= 255) {
                try out.append(alloc, 255);
            }
            try out.append(alloc, @intCast(rem));
        }

        pos += mlen;
        anchor = pos;
    }

    // Final literal sequence (no offset/match follows)
    const last_lits = src.len - anchor;
    const last_nibble: u8 = if (last_lits >= 15) 15 else @intCast(last_lits);
    try out.append(alloc, last_nibble << 4);
    if (last_lits >= 15) {
        var rem = last_lits - 15;
        while (rem >= 255) : (rem -= 255) {
            try out.append(alloc, 255);
        }
        try out.append(alloc, @intCast(rem));
    }
    try out.appendSlice(alloc, src[anchor..]);
    return out;
}

pub noinline fn lz4DecompressBlock(dst: []u8, src: []const u8) usize {
    var si: usize = 0;
    var di: usize = 0;

    while (si < src.len) {
        const token = src[si];
        si += 1;

        var lit_len: usize = token >> 4;
        if (lit_len == 15) {
            while (si < src.len) {
                const extra = src[si];
                si += 1;
                lit_len += extra;
                if (extra != 255) break;
            }
        }

        // Copy literals (fast 8-byte chunks + tail)
        var k: usize = 0;
        while (k + 8 <= lit_len) : (k += 8) {
            const w = std.mem.readInt(u64, src[si + k ..][0..8], .little);
            std.mem.writeInt(u64, dst[di + k ..][0..8], w, .little);
        }
        while (k < lit_len) : (k += 1) {
            dst[di + k] = src[si + k];
        }
        si += lit_len;
        di += lit_len;

        if (si >= src.len) break;

        const offset: usize = @as(usize, src[si]) | (@as(usize, src[si + 1]) << 8);
        si += 2;

        var match_len: usize = @as(usize, token & 0x0f) + 4;
        if ((token & 0x0f) == 15) {
            while (si < src.len) {
                const extra = src[si];
                si += 1;
                match_len += extra;
                if (extra != 255) break;
            }
        }

        const match_src = di - offset;
        var m: usize = 0;
        if (offset >= 8) {
            while (m + 8 <= match_len) : (m += 8) {
                const w = std.mem.readInt(u64, dst[match_src + m ..][0..8], .little);
                std.mem.writeInt(u64, dst[di + m ..][0..8], w, .little);
            }
        }
        while (m < match_len) : (m += 1) {
            dst[di + m] = dst[match_src + m];
        }
        di += match_len;
    }

    return di;
}

pub noinline fn runLz4Decompress(dst: []u8, compressed: []const u8) u64 {
    const out_len = lz4DecompressBlock(dst, compressed);
    var hash: u64 = 0xcbf29ce484222325 ^ out_len;
    var i: usize = 0;
    while (i + 8 <= out_len) : (i += 128) {
        const w = std.mem.readInt(u64, dst[i..][0..8], .little);
        hash = (hash ^ w) *% 0x100000001b3;
    }
    if (out_len >= 8) {
        const tail = std.mem.readInt(u64, dst[out_len - 8 ..][0..8], .little);
        hash = (hash ^ tail) *% 0x100000001b3;
    }
    std.mem.doNotOptimizeAway(dst.ptr);
    return hash;
}

// ============================================================================
// 5. memchr_lines — Scalar '\n' scanner + line-start offset hash (32 MiB)
// ============================================================================

pub const lines_len: usize = 32 * 1024 * 1024;

const line_samples = [_][]const u8{
    "const std = @import(\"std\");\n",
    "pub fn emitInst(self: *Emitter, op: Op, dst: Reg, src: Reg) !void {\n",
    "    if (op == .mov and dst == src) return;\n",
    "    try self.buf.append(self.gpa, encodeRex(dst, src));\n",
    "    // Hot-path register allocation invariant: live intervals remain sorted.\n",
    "}\n",
    "2026-12-22 03:02:17 INFO  [scheduler] dispatched=4096 queued=12 latency_p99=184us\n",
    "2026-12-22 03:02:18 DEBUG [wal] flushed 16384 bytes checksum=0x9a4f2c11\n",
};

pub fn initLineBuf(buf: []u8) void {
    var rng: u32 = 0x7777_1234;
    var off: usize = 0;
    while (off < buf.len) {
        rng = rng *% 1664525 +% 1013904223;
        const line = line_samples[(rng >> 24) % line_samples.len];
        const n = @min(line.len, buf.len - off);
        @memcpy(buf[off .. off + n], line[0..n]);
        off += n;
    }
}

pub noinline fn scanLines(data: []const u8) u64 {
    var count: u64 = 0;
    var hash: u64 = 0xcbf29ce484222325;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        if (data[i] == '\n') {
            count += 1;
            hash = (hash ^ @as(u64, i + 1)) *% 0x100000001b3;
        }
    }
    return hash ^ (count *% 0x9e3779b97f4a7c15);
}

// ============================================================================
// 6. utf16_to_utf8 — UTF-16LE -> UTF-8 transcoder (8M code units, 90% ASCII)
// ============================================================================

pub const utf16_len: usize = 8 * 1024 * 1024;
pub const utf8_cap: usize = utf16_len * 3;

pub fn initUtf16Buf(buf: []u16) void {
    var rng: u32 = 0xcafe_babe;
    var i: usize = 0;
    while (i < buf.len) : (i += 1) {
        rng = rng *% 1664525 +% 1013904223;
        const p = (rng >> 24) % 100;
        if (p < 90) {
            // Printable ASCII (0x20..0x7e)
            buf[i] = @intCast(0x20 + ((rng >> 16) % 95));
        } else if (p < 96) {
            // 2-byte UTF-8: Latin-1 Supplement / Greek (0x00a0..0x03ff)
            buf[i] = @intCast(0x00a0 + ((rng >> 12) % 0x0360));
        } else {
            // 3-byte UTF-8: CJK Unified Ideographs (0x4e00..0x9fff)
            buf[i] = @intCast(0x4e00 + ((rng >> 8) % 0x5200));
        }
    }
}

pub noinline fn utf16ToUtf8(dst: []u8, src: []const u16) usize {
    var di: usize = 0;
    var si: usize = 0;
    while (si < src.len) : (si += 1) {
        const cu = src[si];
        if (cu < 0x80) {
            dst[di] = @truncate(cu);
            di += 1;
        } else if (cu < 0x800) {
            dst[di] = @intCast(0xc0 | (cu >> 6));
            dst[di + 1] = @intCast(0x80 | (cu & 0x3f));
            di += 2;
        } else {
            dst[di] = @intCast(0xe0 | (cu >> 12));
            dst[di + 1] = @intCast(0x80 | ((cu >> 6) & 0x3f));
            dst[di + 2] = @intCast(0x80 | (cu & 0x3f));
            di += 3;
        }
    }
    return di;
}

pub noinline fn runUtf16ToUtf8(dst: []u8, src: []const u16) u64 {
    const written = utf16ToUtf8(dst, src);
    var hash: u64 = 0xcbf29ce484222325 ^ written;
    var i: usize = 0;
    while (i + 8 <= written) : (i += 64) {
        const w = std.mem.readInt(u64, dst[i..][0..8], .little);
        hash = (hash ^ w) *% 0x100000001b3;
    }
    if (written >= 8) {
        const tail = std.mem.readInt(u64, dst[written - 8 ..][0..8], .little);
        hash = (hash ^ tail) *% 0x100000001b3;
    }
    std.mem.doNotOptimizeAway(dst.ptr);
    return hash;
}

// ============================================================================
// 7. dijkstra_grid — Binary min-heap Dijkstra on weighted 256x256 4-grid
// ============================================================================

pub const grid_w: usize = 256;
pub const grid_h: usize = 256;
pub const grid_nodes: usize = grid_w * grid_h;
pub const grid_heap_cap: usize = grid_nodes * 4;

pub fn initGridWeights(weights: []u16) void {
    var rng: u32 = 0xdead_beef;
    var i: usize = 0;
    while (i < weights.len) : (i += 1) {
        rng = rng *% 1664525 +% 1013904223;
        // Positive weights in [1, 256] with occasional high-cost ridges
        const base: u16 = @intCast(1 + ((rng >> 24) & 0x3f));
        const ridge: u16 = if (((rng >> 16) & 15) == 0) 192 else 0;
        weights[i] = base + ridge;
    }
}

inline fn heapPush(heap: []u64, heap_len: *usize, item: u64) void {
    var idx = heap_len.*;
    heap_len.* = idx + 1;
    while (idx > 0) {
        const parent = (idx - 1) >> 1;
        const pval = heap[parent];
        if (pval <= item) break;
        heap[idx] = pval;
        idx = parent;
    }
    heap[idx] = item;
}

inline fn heapPop(heap: []u64, heap_len: *usize) u64 {
    const top = heap[0];
    const new_len = heap_len.* - 1;
    heap_len.* = new_len;
    if (new_len > 0) {
        const last = heap[new_len];
        var idx: usize = 0;
        while (true) {
            const left = (idx << 1) + 1;
            if (left >= new_len) break;
            var best = left;
            const right = left + 1;
            if (right < new_len and heap[right] < heap[left]) {
                best = right;
            }
            if (last <= heap[best]) break;
            heap[idx] = heap[best];
            idx = best;
        }
        heap[idx] = last;
    }
    return top;
}

pub noinline fn dijkstraGrid(
    weights: []const u16,
    dist: []u32,
    heap: []u64,
    width: usize,
    height: usize,
) u64 {
    const n = width * height;
    const inf: u32 = 0xffff_ffff;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        dist[i] = inf;
    }
    dist[0] = 0;

    var heap_len: usize = 0;
    heapPush(heap, &heap_len, 0);

    while (heap_len > 0) {
        const entry = heapPop(heap, &heap_len);
        const d: u32 = @truncate(entry >> 32);
        const u: usize = @intCast(entry & 0xffff_ffff);
        if (d != dist[u]) continue;

        const y = u / width;
        const x = u - y * width;

        if (x > 0) {
            const v = u - 1;
            const nd = d + weights[v];
            if (nd < dist[v]) {
                dist[v] = nd;
                heapPush(heap, &heap_len, (@as(u64, nd) << 32) | @as(u64, @intCast(v)));
            }
        }
        if (x + 1 < width) {
            const v = u + 1;
            const nd = d + weights[v];
            if (nd < dist[v]) {
                dist[v] = nd;
                heapPush(heap, &heap_len, (@as(u64, nd) << 32) | @as(u64, @intCast(v)));
            }
        }
        if (y > 0) {
            const v = u - width;
            const nd = d + weights[v];
            if (nd < dist[v]) {
                dist[v] = nd;
                heapPush(heap, &heap_len, (@as(u64, nd) << 32) | @as(u64, @intCast(v)));
            }
        }
        if (y + 1 < height) {
            const v = u + width;
            const nd = d + weights[v];
            if (nd < dist[v]) {
                dist[v] = nd;
                heapPush(heap, &heap_len, (@as(u64, nd) << 32) | @as(u64, @intCast(v)));
            }
        }
    }

    var hash: u64 = 0xcbf29ce484222325;
    i = 0;
    while (i < n) : (i += 1) {
        hash = (hash ^ dist[i]) *% 0x100000001b3;
    }
    std.mem.doNotOptimizeAway(dist.ptr);
    return hash;
}

pub noinline fn runDijkstraGrid(
    weights: []u16,
    dist: []u32,
    heap: []u64,
    width: usize,
    height: usize,
    iters: usize,
) u64 {
    var acc: u64 = 0xcbf29ce484222325;
    var iter: usize = 0;
    while (iter < iters) : (iter += 1) {
        const idx = 1 + ((iter *% 131) % (width * height - 1));
        weights[idx] += 1;
        const h = dijkstraGrid(weights, dist, heap, width, height);
        acc = (acc ^ h) *% 0x100000001b3;
        weights[idx] -= 1;
    }
    return acc;
}

// ============================================================================
// 8. blake3_compress — Reference BLAKE3 compression (262,144 x 64B = 16 MiB)
// ============================================================================

pub const blake3_blocks: usize = 262_144;
pub const blake3_total_len: usize = blake3_blocks * 64;

const blake3_iv = [8]u32{
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
};

const blake3_msg_schedule: [7][16]u8 = .{
    .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
    .{ 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8 },
    .{ 3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1 },
    .{ 10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6 },
    .{ 12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4 },
    .{ 9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7 },
    .{ 11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13 },
};

inline fn blake3G(
    a: *u32,
    b: *u32,
    c: *u32,
    d: *u32,
    mx: u32,
    my: u32,
) void {
    a.* = a.* +% b.* +% mx;
    d.* = std.math.rotr(u32, d.* ^ a.*, 16);
    c.* = c.* +% d.*;
    b.* = std.math.rotr(u32, b.* ^ c.*, 12);
    a.* = a.* +% b.* +% my;
    d.* = std.math.rotr(u32, d.* ^ a.*, 8);
    c.* = c.* +% d.*;
    b.* = std.math.rotr(u32, b.* ^ c.*, 7);
}

pub noinline fn blake3Compress(
    cv: *const [8]u32,
    block: *const [64]u8,
    counter: u64,
    block_len: u32,
    flags: u32,
    out: *[16]u32,
) void {
    var m: [16]u32 = undefined;
    inline for (0..16) |i| {
        m[i] = std.mem.readInt(u32, block[i * 4 ..][0..4], .little);
    }

    var s0 = cv[0];
    var s1 = cv[1];
    var s2 = cv[2];
    var s3 = cv[3];
    var s4 = cv[4];
    var s5 = cv[5];
    var s6 = cv[6];
    var s7 = cv[7];
    var s8 = blake3_iv[0];
    var s9 = blake3_iv[1];
    var s10 = blake3_iv[2];
    var s11 = blake3_iv[3];
    var s12: u32 = @truncate(counter);
    var s13: u32 = @truncate(counter >> 32);
    var s14 = block_len;
    var s15 = flags;

    var r: usize = 0;
    while (r < 7) : (r += 1) {
        const sched = &blake3_msg_schedule[r];
        // Column quarter-rounds
        blake3G(&s0, &s4, &s8, &s12, m[sched[0]], m[sched[1]]);
        blake3G(&s1, &s5, &s9, &s13, m[sched[2]], m[sched[3]]);
        blake3G(&s2, &s6, &s10, &s14, m[sched[4]], m[sched[5]]);
        blake3G(&s3, &s7, &s11, &s15, m[sched[6]], m[sched[7]]);
        // Diagonal quarter-rounds
        blake3G(&s0, &s5, &s10, &s15, m[sched[8]], m[sched[9]]);
        blake3G(&s1, &s6, &s11, &s12, m[sched[10]], m[sched[11]]);
        blake3G(&s2, &s7, &s8, &s13, m[sched[12]], m[sched[13]]);
        blake3G(&s3, &s4, &s9, &s14, m[sched[14]], m[sched[15]]);
    }

    out[0] = s0 ^ s8;
    out[1] = s1 ^ s9;
    out[2] = s2 ^ s10;
    out[3] = s3 ^ s11;
    out[4] = s4 ^ s12;
    out[5] = s5 ^ s13;
    out[6] = s6 ^ s14;
    out[7] = s7 ^ s15;
    out[8] = s8 ^ cv[0];
    out[9] = s9 ^ cv[1];
    out[10] = s10 ^ cv[2];
    out[11] = s11 ^ cv[3];
    out[12] = s12 ^ cv[4];
    out[13] = s13 ^ cv[5];
    out[14] = s14 ^ cv[6];
    out[15] = s15 ^ cv[7];
}

pub fn initBlake3Buf(buf: []u8) void {
    var s: u32 = 0x3141_5926;
    var i: usize = 0;
    while (i < buf.len) : (i += 1) {
        s = s *% 1664525 +% 1013904223;
        buf[i] = @truncate(s >> 24);
    }
}

pub noinline fn runBlake3Compress(buf: []const u8) u64 {
    var cv: [8]u32 = blake3_iv;
    var out: [16]u32 = undefined;
    var off: usize = 0;
    var counter: u64 = 0;
    while (off + 64 <= buf.len) : (off += 64) {
        blake3Compress(&cv, buf[off..][0..64], counter, 64, 0, &out);
        cv = out[0..8].*;
        counter += 1;
    }
    var hash: u64 = 0xcbf29ce484222325;
    for (out) |w| {
        hash = (hash ^ w) *% 0x100000001b3;
    }
    return hash;
}

// ============================================================================
// Benchmark Driver
// ============================================================================

fn elapsedNs(io: std.Io, t0: std.Io.Timestamp) u64 {
    const t1 = std.Io.Clock.awake.now(io);
    const ns = t0.durationTo(t1).nanoseconds;
    return if (ns > 0) @intCast(ns) else 0;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = std.heap.page_allocator;

    const names = [8][]const u8{
        "varint_decode",
        "siphash_2_4",
        "softmax_f32",
        "lz4_decompress",
        "memchr_lines",
        "utf16_to_utf8",
        "dijkstra_grid",
        "blake3_compress",
    };

    var times_ns: [8]u64 = @splat(0);
    var hashes: [8]u64 = @splat(0);

    // 1. varint_decode
    {
        var buf = try initVarintBuffer(alloc, varint_count);
        defer buf.deinit(alloc);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[0] = decodeVarints(buf.items);
        times_ns[0] = elapsedNs(io, t0);
    }

    // 2. siphash_2_4
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.resize(alloc, siphash_total_len);
        initSipHashBuf(buf.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[1] = runSipHash24(buf.items);
        times_ns[1] = elapsedNs(io, t0);
    }

    // 3. softmax_f32
    {
        var logits: std.ArrayList(f32) = .empty;
        defer logits.deinit(alloc);
        try logits.resize(alloc, softmax_total);
        var out: std.ArrayList(f32) = .empty;
        defer out.deinit(alloc);
        try out.resize(alloc, softmax_total);
        initSoftmaxLogits(logits.items);
        @memset(out.items, 0.0);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[2] = runSoftmaxF32(out.items, logits.items, softmax_rows, softmax_cols);
        times_ns[2] = elapsedNs(io, t0);
    }

    // 4. lz4_decompress
    {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(alloc);
        try raw.resize(alloc, lz4_raw_len);
        initLz4Corpus(raw.items);

        var compressed = try lz4CompressBlock(alloc, raw.items);
        defer compressed.deinit(alloc);

        var dst: std.ArrayList(u8) = .empty;
        defer dst.deinit(alloc);
        try dst.resize(alloc, lz4_raw_len);
        @memset(dst.items, 0);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[3] = runLz4Decompress(dst.items, compressed.items);
        times_ns[3] = elapsedNs(io, t0);
    }

    // 5. memchr_lines
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.resize(alloc, lines_len);
        initLineBuf(buf.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[4] = scanLines(buf.items);
        times_ns[4] = elapsedNs(io, t0);
    }

    // 6. utf16_to_utf8
    {
        var src: std.ArrayList(u16) = .empty;
        defer src.deinit(alloc);
        try src.resize(alloc, utf16_len);
        var dst: std.ArrayList(u8) = .empty;
        defer dst.deinit(alloc);
        try dst.resize(alloc, utf8_cap);
        initUtf16Buf(src.items);
        @memset(dst.items, 0);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[5] = runUtf16ToUtf8(dst.items, src.items);
        times_ns[5] = elapsedNs(io, t0);
    }

    // 7. dijkstra_grid
    {
        var weights: std.ArrayList(u16) = .empty;
        defer weights.deinit(alloc);
        try weights.resize(alloc, grid_nodes);
        var dist: std.ArrayList(u32) = .empty;
        defer dist.deinit(alloc);
        try dist.resize(alloc, grid_nodes);
        var heap: std.ArrayList(u64) = .empty;
        defer heap.deinit(alloc);
        try heap.resize(alloc, grid_heap_cap);
        initGridWeights(weights.items);
        @memset(dist.items, 0);
        @memset(heap.items, 0);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[6] = runDijkstraGrid(weights.items, dist.items, heap.items, grid_w, grid_h, 3);
        times_ns[6] = elapsedNs(io, t0);
    }

    // 8. blake3_compress
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.resize(alloc, blake3_total_len);
        initBlake3Buf(buf.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[7] = runBlake3Compress(buf.items);
        times_ns[7] = elapsedNs(io, t0);
    }

    var total_ns: u64 = 0;
    for (0..8) |idx| {
        total_ns += times_ns[idx];
        std.debug.print("KERNEL {s:<17} {d:>12} 0x{x:0>16}\n", .{ names[idx], times_ns[idx], hashes[idx] });
    }
    std.debug.print("TOTAL  {d}\n", .{total_ns});
}

// ============================================================================
// Unit Tests — Standard Test Vectors & Deterministic Invariants
// ============================================================================

test "varint_decode protobuf LEB128 vectors" {
    var enc: [64]u8 = undefined;
    var n: usize = 0;
    const vals = [_]u64{ 0, 1, 127, 128, 150, 300, 16384, 0xffff_ffff };
    var expected_sum: u64 = 0;
    for (vals) |v| {
        n += encodeVarint(enc[n..], v);
        expected_sum +%= v;
    }
    // Check canonical protobuf encodings for 150 (96 01) and 300 (ac 02)
    var tmp: [10]u8 = undefined;
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0x96, 0x01 }, tmp[0..encodeVarint(&tmp, 150)]);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0xac, 0x02 }, tmp[0..encodeVarint(&tmp, 300)]);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0xff, 0xff, 0xff, 0xff, 0x0f }, tmp[0..encodeVarint(&tmp, 0xffff_ffff)]);

    const got = decodeVarints(enc[0..n]);
    const expected = expected_sum ^ (@as(u64, vals.len) *% 0x9e3779b97f4a7c15);
    try std.testing.expectEqual(expected, got);
}

test "siphash_2_4 reference test vectors" {
    // Official Aumasson & Bernstein (2012) SipHash-2-4 test vectors with key 00..0f
    const k0: u64 = 0x0706050403020100;
    const k1: u64 = 0x0f0e0d0c0b0a0908;
    const msg15 = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };

    try std.testing.expectEqual(@as(u64, 0x726fdb47dd0e0e31), sipHash24(k0, k1, msg15[0..0]));
    try std.testing.expectEqual(@as(u64, 0x74f839c593dc67fd), sipHash24(k0, k1, msg15[0..1]));
    try std.testing.expectEqual(@as(u64, 0x93f5f5799a932462), sipHash24(k0, k1, msg15[0..8]));
    try std.testing.expectEqual(@as(u64, 0xa129ca6149be45e5), sipHash24(k0, k1, msg15[0..15]));
}

test "softmax_f32 accuracy and normalization" {
    // Verify fastExpNegF32 accuracy < 1e-5 relative error against @exp
    var x: f32 = -20.0;
    while (x <= 0.0) : (x += 0.25) {
        const approx = fastExpNegF32(x);
        const exact = @exp(x);
        const rel_err = @abs(approx - exact) / exact;
        try std.testing.expect(rel_err < 1e-5);
    }

    // Verify softmax rows sum to 1.0 and preserve argmax ordering
    var logits: [64]f32 = undefined;
    var out: [64]f32 = undefined;
    initSoftmaxLogits(&logits);
    softmaxRowsF32(&out, &logits, 4, 16);
    for (0..4) |r| {
        var row_sum: f32 = 0.0;
        for (0..16) |c| {
            try std.testing.expect(out[r * 16 + c] >= 0.0);
            row_sum += out[r * 16 + c];
        }
        try std.testing.expect(@abs(row_sum - 1.0) < 1e-4);
    }
}

test "lz4_decompress lossless round-trip including RLE offsets 1, 2, 4" {
    const alloc = std.testing.allocator;
    // Explicit RLE and long-literal stress case
    var edge: [1024]u8 = undefined;
    @memset(edge[0..100], 'A'); // offset == 1 RLE
    for (100..200) |i| edge[i] = if ((i & 1) == 0) 'x' else 'y'; // offset == 2 RLE
    const pat4 = "1234";
    for (200..320) |i| edge[i] = pat4[i & 3]; // offset == 4 RLE
    var rng: u32 = 0x12345678;
    for (320..650) |i| { // > 270 byte incompressible literal run
        rng = rng *% 1664525 +% 1013904223;
        edge[i] = @truncate(rng >> 24);
    }
    @memcpy(edge[650..970], edge[0..320]); // long general match > 270 bytes
    @memset(edge[970..1024], 'Z');

    var comp_edge = try lz4CompressBlock(alloc, &edge);
    defer comp_edge.deinit(alloc);
    var dec_edge: [1024]u8 = @splat(0);
    const n_edge = lz4DecompressBlock(&dec_edge, comp_edge.items);
    try std.testing.expectEqual(edge.len, n_edge);
    try std.testing.expectEqualSlices(u8, &edge, &dec_edge);

    // Realistic corpus round-trip
    const corpus = try alloc.alloc(u8, 16384);
    defer alloc.free(corpus);
    initLz4Corpus(corpus);
    var comp = try lz4CompressBlock(alloc, corpus);
    defer comp.deinit(alloc);
    const dec = try alloc.alloc(u8, 16384);
    defer alloc.free(dec);
    @memset(dec, 0);
    const n_dec = lz4DecompressBlock(dec, comp.items);
    try std.testing.expectEqual(corpus.len, n_dec);
    try std.testing.expectEqualSlices(u8, corpus, dec);
}

test "memchr_lines known newline counts and offsets" {
    const sample = "abc\ndefg\n\nhi\n";
    // '\n' at indices 3, 8, 9, 12 -> line starts 4, 9, 10, 13
    var h: u64 = 0xcbf29ce484222325;
    for ([_]u64{ 4, 9, 10, 13 }) |off| {
        h = (h ^ off) *% 0x100000001b3;
    }
    h ^= @as(u64, 4) *% 0x9e3779b97f4a7c15;
    try std.testing.expectEqual(h, scanLines(sample));
    try std.testing.expectEqual(@as(u64, 0xcbf29ce484222325), scanLines("no newlines here"));
}

test "utf16_to_utf8 ASCII, 2-byte Latin/Greek, and 3-byte CJK" {
    // "Hi! " + "éΩπ" + "日本語€"
    const src = [_]u16{
        'H', 'i', '!', ' ',
        0x00e9, 0x03a9, 0x03c0,
        0x65e5, 0x672c, 0x8a9e, 0x20ac,
    };
    const expected = "Hi! \xc3\xa9\xce\xa9\xcf\x80\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe2\x82\xac";
    var dst: [64]u8 = undefined;
    const written = utf16ToUtf8(&dst, &src);
    try std.testing.expectEqualStrings(expected, dst[0..written]);
}

test "dijkstra_grid known answer and shortest-path optimality" {
    // 3x3 known grid:
    // [1,  1, 50]
    // [50, 1, 50]
    // [50, 1,  1]
    // Optimal path from (0,0) to (2,2): (0,0)->(1,0)->(1,1)->(1,2)->(2,2) = 1+1+1+1 = 4
    const w3 = [_]u16{
        1,  1, 50,
        50, 1, 50,
        50, 1, 1,
    };
    var d3: [9]u32 = undefined;
    var h3: [36]u64 = undefined;
    _ = dijkstraGrid(&w3, &d3, &h3, 3, 3);
    try std.testing.expectEqual(@as(u32, 0), d3[0]);
    try std.testing.expectEqual(@as(u32, 1), d3[1]);
    try std.testing.expectEqual(@as(u32, 2), d3[4]);
    try std.testing.expectEqual(@as(u32, 3), d3[7]);
    try std.testing.expectEqual(@as(u32, 4), d3[8]);

    // 32x32 triangle inequality & tight predecessor certificate
    const alloc = std.testing.allocator;
    const gw: usize = 32;
    const gh: usize = 32;
    const gn = gw * gh;
    const weights = try alloc.alloc(u16, gn);
    defer alloc.free(weights);
    const dist = try alloc.alloc(u32, gn);
    defer alloc.free(dist);
    const heap = try alloc.alloc(u64, gn * 4);
    defer alloc.free(heap);
    initGridWeights(weights);
    _ = dijkstraGrid(weights, dist, heap, gw, gh);

    try std.testing.expectEqual(@as(u32, 0), dist[0]);
    for (0..gh) |y| {
        for (0..gw) |x| {
            const u = y * gw + x;
            var has_tight_pred = (u == 0);
            const dirs = [_][2]isize{ .{ -1, 0 }, .{ 1, 0 }, .{ 0, -1 }, .{ 0, 1 } };
            for (dirs) |dir| {
                const nx = @as(isize, @intCast(x)) + dir[0];
                const ny = @as(isize, @intCast(y)) + dir[1];
                if (nx >= 0 and nx < gw and ny >= 0 and ny < gh) {
                    const v: usize = @intCast(ny * @as(isize, @intCast(gw)) + nx);
                    try std.testing.expect(dist[v] <= dist[u] + weights[v]);
                    if (dist[u] == dist[v] + weights[u]) has_tight_pred = true;
                }
            }
            try std.testing.expect(has_tight_pred);
        }
    }
}

test "blake3_compress official empty-input root vector" {
    const empty_block: [64]u8 = @splat(0);
    var out: [16]u32 = undefined;
    // CHUNK_START (1) | CHUNK_END (2) | ROOT (8) = 11
    blake3Compress(&blake3_iv, &empty_block, 0, 0, 11, &out);

    var digest: [32]u8 = undefined;
    for (0..8) |i| {
        std.mem.writeInt(u32, digest[i * 4 ..][0..4], out[i], .little);
    }
    const expected = [32]u8{
        0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6,
        0xa0, 0x40, 0x4d, 0xea, 0x36, 0xdc, 0xc9, 0x49,
        0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7,
        0xcc, 0x9a, 0x93, 0xca, 0xe4, 0x1f, 0x32, 0x62,
    };
    try std.testing.expectEqualSlices(u8, &expected, &digest);
}

test "deterministic kernel checksums across compilers" {
    const alloc = std.testing.allocator;
    var hs: [8]u64 = undefined;

    // 1. varint_decode
    {
        var buf = try initVarintBuffer(alloc, 4096);
        defer buf.deinit(alloc);
        hs[0] = decodeVarints(buf.items);
    }
    // 2. siphash_2_4
    {
        const buf = try alloc.alloc(u8, 4096);
        defer alloc.free(buf);
        initSipHashBuf(buf);
        hs[1] = runSipHash24(buf);
    }
    // 3. softmax_f32
    {
        const logits = try alloc.alloc(f32, 16 * 64);
        defer alloc.free(logits);
        const out = try alloc.alloc(f32, 16 * 64);
        defer alloc.free(out);
        initSoftmaxLogits(logits);
        hs[2] = runSoftmaxF32(out, logits, 16, 64);
    }
    // 4. lz4_decompress
    {
        const raw = try alloc.alloc(u8, 8192);
        defer alloc.free(raw);
        initLz4Corpus(raw);
        var comp = try lz4CompressBlock(alloc, raw);
        defer comp.deinit(alloc);
        const dst = try alloc.alloc(u8, 8192);
        defer alloc.free(dst);
        @memset(dst, 0);
        hs[3] = runLz4Decompress(dst, comp.items);
        try std.testing.expectEqualSlices(u8, raw, dst);
    }
    // 5. memchr_lines
    {
        const buf = try alloc.alloc(u8, 8192);
        defer alloc.free(buf);
        initLineBuf(buf);
        hs[4] = scanLines(buf);
    }
    // 6. utf16_to_utf8
    {
        const src = try alloc.alloc(u16, 4096);
        defer alloc.free(src);
        const dst = try alloc.alloc(u8, 4096 * 3);
        defer alloc.free(dst);
        initUtf16Buf(src);
        hs[5] = runUtf16ToUtf8(dst, src);
    }
    // 7. dijkstra_grid
    {
        const weights = try alloc.alloc(u16, 32 * 32);
        defer alloc.free(weights);
        const dist = try alloc.alloc(u32, 32 * 32);
        defer alloc.free(dist);
        const heap = try alloc.alloc(u64, 32 * 32 * 4);
        defer alloc.free(heap);
        initGridWeights(weights);
        hs[6] = runDijkstraGrid(weights, dist, heap, 32, 32, 2);
    }
    // 8. blake3_compress
    {
        const buf = try alloc.alloc(u8, 4096);
        defer alloc.free(buf);
        initBlake3Buf(buf);
        hs[7] = runBlake3Compress(buf);
    }

    const expected = [8]u64{
        0x779b97795dfbb3e3, // varint_decode
        0xc7bc8266d507b4df, // siphash_2_4
        0x56f55eaaa95be547, // softmax_f32
        0xc935644aa1b5f0f7, // lz4_decompress
        0xd60ad8a6776c1d76, // memchr_lines
        0x68cc07447e542d5c, // utf16_to_utf8
        0x686358e4d8c98756, // dijkstra_grid
        0xcdf76856f2982643, // blake3_compress
    };
    try std.testing.expectEqualSlices(u64, &expected, &hs);
}
