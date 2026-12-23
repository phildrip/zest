//! Extended 8-kernel real-world benchmark suite (Speed Hill-Climb Phase 3A).
//!
//! Covers diverse systems, crypto, ML, compression, and parsing workloads:
//!   1. chacha20_stream  — RFC 8439 20-round ChaCha20 keystream (16 MiB, 16-word ARX reg pressure)
//!   2. base64_encode    — Standard Base64 encoding (8 MiB -> 10.67 MiB, 64B LUT + bit packing)
//!   3. binary_search_u64 — 2M lower-bound binary searches over 1M sorted u64s (cmov / L3 latency)
//!   4. gemv_f32         — 2048x2048 f32 matrix-vector multiply x4 (AVX2 f32 dot & hsum)
//!   5. lz_match_scan    — LZ77-style 8B @ctz XOR match scanner + match copy over 4 MiB text
//!   6. radix_sort_u32   — 4-pass 8-bit LSB radix sort on 524,288 u32s (histogram + prefix + scatter)
//!   7. json_escape_scan — 16 MiB multi-predicate JSON escape byte scanner
//!   8. crc32c_slice8    — Slicing-by-8 Castagnoli CRC-32C (16 MiB, 8-way LUT ILP)
//!
//! All allocations and buffer initializations happen outside the timed regions
//! so reported timings measure pure compute. Outputs `KERNEL <name> <ns> 0x<hex>`
//! and `TOTAL <ns>` matching `benchmarks/kernels.zig`.

const std = @import("std");

// ============================================================================
// 1. chacha20_stream — RFC 8439 ChaCha20 20-round block generator (16 MiB)
// ============================================================================

pub const chacha_len: usize = 16 * 1024 * 1024;

inline fn quarterRound(a: *u32, b: *u32, c: *u32, d: *u32) void {
    a.* +%= b.*;
    d.* = std.math.rotl(u32, d.* ^ a.*, 16);
    c.* +%= d.*;
    b.* = std.math.rotl(u32, b.* ^ c.*, 12);
    a.* +%= b.*;
    d.* = std.math.rotl(u32, d.* ^ a.*, 8);
    c.* +%= d.*;
    b.* = std.math.rotl(u32, b.* ^ c.*, 7);
}

pub noinline fn chacha20Block(key: *const [8]u32, counter: u32, nonce: *const [3]u32, out: *[64]u8) void {
    const s0: u32 = 0x61707865;
    const s1: u32 = 0x3320646e;
    const s2: u32 = 0x79622d32;
    const s3: u32 = 0x6b206574;
    const s4: u32 = key[0];
    const s5: u32 = key[1];
    const s6: u32 = key[2];
    const s7: u32 = key[3];
    const s8: u32 = key[4];
    const s9: u32 = key[5];
    const s10: u32 = key[6];
    const s11: u32 = key[7];
    const s12: u32 = counter;
    const s13: u32 = nonce[0];
    const s14: u32 = nonce[1];
    const s15: u32 = nonce[2];

    var x0 = s0;
    var x1 = s1;
    var x2 = s2;
    var x3 = s3;
    var x4 = s4;
    var x5 = s5;
    var x6 = s6;
    var x7 = s7;
    var x8 = s8;
    var x9 = s9;
    var x10 = s10;
    var x11 = s11;
    var x12 = s12;
    var x13 = s13;
    var x14 = s14;
    var x15 = s15;

    var round: usize = 0;
    while (round < 10) : (round += 1) {
        // Column rounds
        quarterRound(&x0, &x4, &x8, &x12);
        quarterRound(&x1, &x5, &x9, &x13);
        quarterRound(&x2, &x6, &x10, &x14);
        quarterRound(&x3, &x7, &x11, &x15);
        // Diagonal rounds
        quarterRound(&x0, &x5, &x10, &x15);
        quarterRound(&x1, &x6, &x11, &x12);
        quarterRound(&x2, &x7, &x8, &x13);
        quarterRound(&x3, &x4, &x9, &x14);
    }

    std.mem.writeInt(u32, out[0..4], x0 +% s0, .little);
    std.mem.writeInt(u32, out[4..8], x1 +% s1, .little);
    std.mem.writeInt(u32, out[8..12], x2 +% s2, .little);
    std.mem.writeInt(u32, out[12..16], x3 +% s3, .little);
    std.mem.writeInt(u32, out[16..20], x4 +% s4, .little);
    std.mem.writeInt(u32, out[20..24], x5 +% s5, .little);
    std.mem.writeInt(u32, out[24..28], x6 +% s6, .little);
    std.mem.writeInt(u32, out[28..32], x7 +% s7, .little);
    std.mem.writeInt(u32, out[32..36], x8 +% s8, .little);
    std.mem.writeInt(u32, out[36..40], x9 +% s9, .little);
    std.mem.writeInt(u32, out[40..44], x10 +% s10, .little);
    std.mem.writeInt(u32, out[44..48], x11 +% s11, .little);
    std.mem.writeInt(u32, out[48..52], x12 +% s12, .little);
    std.mem.writeInt(u32, out[52..56], x13 +% s13, .little);
    std.mem.writeInt(u32, out[56..60], x14 +% s14, .little);
    std.mem.writeInt(u32, out[60..64], x15 +% s15, .little);
}

pub noinline fn runChacha20Stream(out: []u8) u64 {
    const key: [8]u32 = .{
        0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c,
        0x13121110, 0x17161514, 0x1b1a1918, 0x1f1e1d1c,
    };
    const nonce: [3]u32 = .{ 0x09000000, 0x4a000000, 0x00000000 };

    var counter: u32 = 1;
    var off: usize = 0;
    while (off + 64 <= out.len) : (off += 64) {
        chacha20Block(&key, counter, &nonce, out[off..][0..64]);
        counter +%= 1;
    }

    var hash: u64 = 0xcbf29ce484222325;
    var i: usize = 0;
    while (i + 8 <= out.len) : (i += 64) {
        const w = std.mem.readInt(u64, out[i..][0..8], .little);
        hash = (hash ^ w) *% 0x100000001b3;
    }
    if (out.len >= 8) {
        const tail = std.mem.readInt(u64, out[out.len - 8 ..][0..8], .little);
        hash = (hash ^ tail) *% 0x100000001b3;
    }
    std.mem.doNotOptimizeAway(out.ptr);
    return hash;
}

// ============================================================================
// 2. base64_encode — Standard Base64 encoding (8 MiB -> 10.67 MiB)
// ============================================================================

pub const b64_in_len: usize = 8 * 1024 * 1024;
pub const b64_out_len: usize = ((b64_in_len + 2) / 3) * 4;

const b64_alphabet: *const [64]u8 =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn initBase64Input(buf: []u8) void {
    var s: u32 = 0x51a7_beef;
    var i: usize = 0;
    while (i < buf.len) : (i += 1) {
        s = s *% 1664525 +% 1013904223;
        buf[i] = @truncate(s >> 24);
    }
}

pub noinline fn base64Encode(dst: []u8, src: []const u8) usize {
    var si: usize = 0;
    var di: usize = 0;
    while (si + 3 <= src.len) : (si += 3) {
        const b0: u32 = src[si];
        const b1: u32 = src[si + 1];
        const b2: u32 = src[si + 2];
        const triple: u32 = (b0 << 16) | (b1 << 8) | b2;
        dst[di] = b64_alphabet[(triple >> 18) & 0x3f];
        dst[di + 1] = b64_alphabet[(triple >> 12) & 0x3f];
        dst[di + 2] = b64_alphabet[(triple >> 6) & 0x3f];
        dst[di + 3] = b64_alphabet[triple & 0x3f];
        di += 4;
    }

    const rem = src.len - si;
    if (rem == 1) {
        const b0: u32 = src[si];
        dst[di] = b64_alphabet[(b0 >> 2) & 0x3f];
        dst[di + 1] = b64_alphabet[(b0 << 4) & 0x3f];
        dst[di + 2] = '=';
        dst[di + 3] = '=';
        di += 4;
    } else if (rem == 2) {
        const b0: u32 = src[si];
        const b1: u32 = src[si + 1];
        dst[di] = b64_alphabet[(b0 >> 2) & 0x3f];
        dst[di + 1] = b64_alphabet[((b0 << 4) | (b1 >> 4)) & 0x3f];
        dst[di + 2] = b64_alphabet[(b1 << 2) & 0x3f];
        dst[di + 3] = '=';
        di += 4;
    }
    return di;
}

pub noinline fn runBase64Encode(dst: []u8, src: []const u8) u64 {
    const written = base64Encode(dst, src);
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
// 3. binary_search_u64 — 2,000,000 lower-bound searches over 1,048,576 u64s
// ============================================================================

pub const bsearch_table_len: usize = 1_048_576;
pub const bsearch_queries: usize = 2_000_000;

pub fn initBinarySearchTable(table: []u64) void {
    var acc: u64 = 3;
    var rng: u64 = 0x1234_5678_9abc_def1;
    var i: usize = 0;
    while (i < table.len) : (i += 1) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const step = 1 + (rng & 7);
        acc += step;
        table[i] = acc;
    }
}

pub inline fn lowerBoundU64(table: []const u64, key: u64) usize {
    var lo: usize = 0;
    var len: usize = table.len;
    while (len > 1) {
        const half = len >> 1;
        const mid = lo + half;
        lo = if (table[mid] < key) mid else lo;
        len -= half;
    }
    if (lo < table.len and table[lo] < key) {
        lo += 1;
    }
    return lo;
}

pub noinline fn runBinarySearchU64(table: []const u64, queries: usize) u64 {
    const mask: u64 = (table.len << 3) - 1;
    var state: u64 = 0x9e3779b97f4a7c15;
    var checksum: u64 = 0;
    var hits: u64 = 0;

    var q: usize = 0;
    while (q < queries) : (q += 1) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const raw = state *% 0x2545f4914f6cdd1d;
        // Mix exact hits (even queries) and arbitrary hit/miss values (odd queries)
        const key: u64 = if ((q & 1) == 0)
            table[@as(usize, @intCast(raw & (table.len - 1)))]
        else
            raw & mask;
        const idx = lowerBoundU64(table, key);
        if (idx < table.len and table[idx] == key) {
            hits += 1;
        }
        checksum = (checksum *% 131) +% @as(u64, idx);
    }
    std.mem.doNotOptimizeAway(hits);
    return checksum ^ (hits *% 0x9e3779b97f4a7c15);
}

// ============================================================================
// 4. gemv_f32 — Row-major 2048x2048 f32 matrix-vector multiply (repeated 4x)
// ============================================================================

pub const gemv_n: usize = 2048;
pub const gemv_total: usize = gemv_n * gemv_n;

pub fn initGemvF32(a: []f32, x: []f32, y: []f32) void {
    // Exact dyadic values (multiples of 1/8 and 1/4) keep every intermediate
    // product and 2048-element sum 100% exact in IEEE-754 f32 regardless of
    // FMA or reduction order, ensuring bit-exact cross-compiler verification.
    var i: usize = 0;
    while (i < a.len) : (i += 1) {
        const ai: i32 = @as(i32, @intCast((i *% 13 +% 7) & 15)) - 8;
        a[i] = @as(f32, @floatFromInt(ai)) * 0.125;
    }
    var j: usize = 0;
    while (j < x.len) : (j += 1) {
        const xj: i32 = @as(i32, @intCast((j *% 5 +% 3) & 15)) - 8;
        x[j] = @as(f32, @floatFromInt(xj)) * 0.25;
        y[j] = 0.0;
    }
}

pub noinline fn gemvF32(y: []f32, a: []const f32, x: []const f32, n: usize) void {
    var r: usize = 0;
    while (r < n) : (r += 1) {
        const row = a[r * n ..][0..n];
        var s0: f32 = 0.0;
        var s1: f32 = 0.0;
        var s2: f32 = 0.0;
        var s3: f32 = 0.0;
        var s4: f32 = 0.0;
        var s5: f32 = 0.0;
        var s6: f32 = 0.0;
        var s7: f32 = 0.0;
        var c: usize = 0;
        while (c + 8 <= n) : (c += 8) {
            s0 += row[c] * x[c];
            s1 += row[c + 1] * x[c + 1];
            s2 += row[c + 2] * x[c + 2];
            s3 += row[c + 3] * x[c + 3];
            s4 += row[c + 4] * x[c + 4];
            s5 += row[c + 5] * x[c + 5];
            s6 += row[c + 6] * x[c + 6];
            s7 += row[c + 7] * x[c + 7];
        }
        var sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        while (c < n) : (c += 1) {
            sum += row[c] * x[c];
        }
        y[r] = sum;
    }
}

pub noinline fn runGemvF32(y: []f32, a: []const f32, x: []f32, n: usize, iters: usize) u64 {
    var acc: u64 = 0xcbf29ce484222325;
    var iter: usize = 0;
    while (iter < iters) : (iter += 1) {
        const idx = (iter *% 131) & (n - 1);
        x[idx] += 0.25;
        gemvF32(y, a, x, n);
        var r: usize = 0;
        while (r < n) : (r += 16) {
            acc = (acc ^ @as(u32, @bitCast(y[r]))) *% 0x100000001b3;
        }
        x[idx] -= 0.25;
    }
    std.mem.doNotOptimizeAway(y.ptr);
    return acc;
}

// ============================================================================
// 5. lz_match_scan — Fast LZ-style 8-byte @ctz XOR match scanner + copy (4 MiB)
// ============================================================================

pub const lz_len: usize = 4 * 1024 * 1024;

const lz_phrases = [_][]const u8{
    "2026-12-22T01:00:00Z INFO zest_ssa.vec_loop vectorized loop_id=42 lanes=8 unroll=4 speedup=3.8x\n",
    "2026-12-22T01:00:01Z INFO zest_ssa.regalloc spills=0 reloads=0 vregs=128 live_max=14\n",
    "2026-12-22T01:00:02Z WARN scheduler.queue depth=192 latency_us=412 worker=core0 status=ok\n",
    "2026-12-22T01:00:03Z INFO storage.wal segment=00001024 bytes=65536 crc32c=0x82f63b78 synced=true\n",
    "2026-12-22T01:00:04Z DEBUG net.http2 stream=17 window=1048576 frames=64 headers_compressed=true\n",
    "2026-12-22T01:00:05Z INFO runtime.arena alloc_bytes=16777216 peak_bytes=33554432 resets=12\n",
    "2026-12-22T01:00:06Z WARN compiler.bce bounds_check_elided=94 remaining=2 func=scanJsonFnv1a\n",
    "2026-12-22T01:00:07Z INFO metrics.summary p50_ms=1.12 p95_ms=2.40 p99_ms=4.85 errors=0\n",
};

pub fn initLzBuffer(buf: []u8) void {
    var rng: u32 = 0xfeed_face;
    var off: usize = 0;
    var line_no: u32 = 0;
    while (off < buf.len) {
        rng = rng *% 1664525 +% 1013904223;
        const phrase = lz_phrases[(rng >> 24) % lz_phrases.len];
        const copy_len = @min(phrase.len, buf.len - off);
        @memcpy(buf[off .. off + copy_len], phrase[0..copy_len]);
        // Mutate several positions per line so average match lengths span 8..40 bytes
        if (copy_len > 20) {
            buf[off + 17] = @intCast('0' + ((line_no / 10) % 10));
            buf[off + 18] = @intCast('0' + (line_no % 10));
        }
        if (copy_len > 36) {
            buf[off + 32] = @intCast('a' + ((rng >> 8) % 26));
        }
        if (copy_len > 54) {
            buf[off + 50] = @intCast('0' + ((rng >> 16) % 10));
        }
        if (copy_len > 72 and (rng & 1) == 0) {
            buf[off + 68] = @intCast('A' + ((rng >> 20) % 26));
        }
        off += copy_len;
        line_no +%= 1;
    }
}

pub noinline fn lzMatchScanAndCopy(dst: []u8, src: []const u8) u64 {
    const hash_bits = 12;
    const hash_size = 1 << hash_bits;
    var head: [hash_size]u32 = @splat(0xffff_ffff);

    var pos: usize = 0;
    var match_count: u64 = 0;
    var match_bytes: u64 = 0;
    var literal_bytes: u64 = 0;

    while (pos < src.len) {
        if (pos + 4 <= src.len) {
            const v = std.mem.readInt(u32, src[pos..][0..4], .little);
            const h: usize = @intCast((v *% 2654435761) >> (32 - hash_bits));
            const prev = head[h];
            head[h] = @intCast(pos);

            if (prev != 0xffff_ffff) {
                const cand: usize = prev;
                const dist = pos - cand;
                if (dist > 0 and dist <= 65535 and
                    std.mem.readInt(u32, src[cand..][0..4], .little) == v)
                {
                    // Fast 8-byte word match-length scan via XOR + @ctz
                    var mlen: usize = 4;
                    while (pos + mlen + 8 <= src.len) {
                        const a = std.mem.readInt(u64, src[cand + mlen ..][0..8], .little);
                        const b = std.mem.readInt(u64, src[pos + mlen ..][0..8], .little);
                        const diff = a ^ b;
                        if (diff != 0) {
                            mlen += @as(usize, @ctz(diff)) >> 3;
                            break;
                        }
                        mlen += 8;
                    }
                    while (pos + mlen < src.len and src[cand + mlen] == src[pos + mlen]) : (mlen += 1) {}

                    // Reconstruct match into dst (standard LZ match copy loop)
                    var k: usize = 0;
                    if (dist >= 8) {
                        while (k + 8 <= mlen) : (k += 8) {
                            const w = std.mem.readInt(u64, dst[pos - dist + k ..][0..8], .little);
                            std.mem.writeInt(u64, dst[pos + k ..][0..8], w, .little);
                        }
                    }
                    while (k < mlen) : (k += 1) {
                        dst[pos + k] = dst[pos - dist + k];
                    }

                    match_count += 1;
                    match_bytes += mlen;
                    pos += mlen;
                    continue;
                }
            }
        }

        dst[pos] = src[pos];
        literal_bytes += 1;
        pos += 1;
    }

    var hash: u64 = 0xcbf29ce484222325;
    hash = (hash ^ match_count) *% 0x100000001b3;
    hash = (hash ^ match_bytes) *% 0x100000001b3;
    hash = (hash ^ literal_bytes) *% 0x100000001b3;
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 256) {
        const w = std.mem.readInt(u64, dst[i..][0..8], .little);
        hash = (hash ^ w) *% 0x100000001b3;
    }
    std.mem.doNotOptimizeAway(dst.ptr);
    return hash;
}

// ============================================================================
// 6. radix_sort_u32 — 4-pass 8-bit LSB radix sort on 524,288 u32s
// ============================================================================

pub const radix_len: usize = 524_288;
pub const radix_iters: usize = 3;
pub const radix_total: usize = radix_len * radix_iters;

pub fn initRadixInput(buf: []u32) void {
    var s: u64 = 0xd1b54a32d192ed03;
    var i: usize = 0;
    while (i < buf.len) : (i += 1) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        buf[i] = @truncate((s *% 0x2545f4914f6cdd1d) >> 32);
    }
}

pub noinline fn radixSortU32(data: []u32, scratch: []u32) void {
    const n = data.len;
    var src = data;
    var dst = scratch[0..n];

    var pass: u5 = 0;
    while (pass < 4) : (pass += 1) {
        const shift: u5 = pass * 8;
        var counts: [256]u32 = @splat(0);

        // Histogram pass
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const bucket: usize = (src[i] >> shift) & 0xff;
            counts[bucket] += 1;
        }

        // Exclusive prefix sum
        var sum: u32 = 0;
        var b: usize = 0;
        while (b < 256) : (b += 1) {
            const c = counts[b];
            counts[b] = sum;
            sum += c;
        }

        // Scatter pass
        i = 0;
        while (i < n) : (i += 1) {
            const val = src[i];
            const bucket: usize = (val >> shift) & 0xff;
            const pos = counts[bucket];
            dst[pos] = val;
            counts[bucket] = pos + 1;
        }

        const tmp = src;
        src = dst;
        dst = tmp;
    }
    // After 4 passes (even), sorted result is back in `data`.
}

pub noinline fn runRadixSortU32(data: []u32, scratch: []u32) !u64 {
    radixSortU32(data, scratch);
    var hash: u64 = 0xcbf29ce484222325;
    if (data.len > 0) {
        hash = (hash ^ data[0]) *% 0x100000001b3;
        var i: usize = 1;
        while (i < data.len) : (i += 1) {
            if (data[i - 1] > data[i]) return error.NotSorted;
            if ((i & 63) == 0) {
                hash = (hash ^ data[i]) *% 0x100000001b3;
            }
        }
        hash = (hash ^ data[data.len - 1]) *% 0x100000001b3;
    }
    std.mem.doNotOptimizeAway(data.ptr);
    return hash;
}

// ============================================================================
// 7. json_escape_scan — 16 MiB multi-predicate JSON escape byte scanner
// ============================================================================

pub const json_esc_len: usize = 16 * 1024 * 1024;

const json_esc_chunk =
    "The quick brown fox jumps over the lazy dog. " ++
    "\"quoted_key\":\"value with \\\\ backslash and \\\"quote\\\"\" " ++
    "line1\nline2\tcol3\r\x0c\x08 regular text payload 0123456789 " ++
    "https://example.com/api/v2/items?limit=100&offset=2048 " ++
    "utf8: Caf\xc3\xa9 \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e ";

pub fn initJsonEscapeBuf(buf: []u8) void {
    var off: usize = 0;
    var r: u32 = 0;
    while (off < buf.len) {
        const copy_len = @min(json_esc_chunk.len, buf.len - off);
        @memcpy(buf[off .. off + copy_len], json_esc_chunk[0..copy_len]);
        if (copy_len > 10 and (r & 7) == 0) {
            buf[off + 5] = '"';
        }
        off += copy_len;
        r +%= 1;
    }
}

pub noinline fn countJsonEscapes(data: []const u8) u64 {
    var count: u64 = 0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        const b = data[i];
        if (b < 0x20 or b == '"' or b == '\\') {
            count += 1;
        }
    }
    return count;
}

pub noinline fn runJsonEscapeScan(buf: []u8) u64 {
    var acc: u64 = 0xcbf29ce484222325;
    const c = countJsonEscapes(buf);
    acc = (acc ^ c) *% 0x100000001b3;
    std.mem.doNotOptimizeAway(buf.ptr);
    return acc;
}

// ============================================================================
// 8. crc32c_slice8 — Slicing-by-8 Castagnoli CRC-32C (16 MiB, 8x256 LUT)
// ============================================================================

pub const crc32c_len: usize = 16 * 1024 * 1024;

const crc32c_tables: [8][256]u32 = blk: {
    @setEvalBranchQuota(20000);
    var tables: [8][256]u32 = undefined;
    for (0..256) |i| {
        var c: u32 = @intCast(i);
        for (0..8) |_| {
            c = if ((c & 1) != 0) (c >> 1) ^ 0x82F63B78 else c >> 1;
        }
        tables[0][i] = c;
    }
    for (1..8) |t| {
        for (0..256) |i| {
            const prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][prev & 0xff];
        }
    }
    break :blk tables;
};

pub fn initCrc32cBuf(buf: []u8) void {
    var s: u32 = 0x2468_ace1;
    var i: usize = 0;
    while (i < buf.len) : (i += 1) {
        s = s *% 1664525 +% 1013904223;
        buf[i] = @truncate(s >> 24);
    }
}

pub noinline fn crc32cSlice8(init_crc: u32, data: []const u8) u32 {
    var crc: u32 = ~init_crc;
    var i: usize = 0;
    while (i + 8 <= data.len) : (i += 8) {
        const lo = std.mem.readInt(u32, data[i..][0..4], .little) ^ crc;
        const hi = std.mem.readInt(u32, data[i + 4 ..][0..4], .little);
        crc = crc32c_tables[7][lo & 0xff] ^
            crc32c_tables[6][(lo >> 8) & 0xff] ^
            crc32c_tables[5][(lo >> 16) & 0xff] ^
            crc32c_tables[4][(lo >> 24) & 0xff] ^
            crc32c_tables[3][hi & 0xff] ^
            crc32c_tables[2][(hi >> 8) & 0xff] ^
            crc32c_tables[1][(hi >> 16) & 0xff] ^
            crc32c_tables[0][(hi >> 24) & 0xff];
    }
    while (i < data.len) : (i += 1) {
        crc = (crc >> 8) ^ crc32c_tables[0][(crc ^ data[i]) & 0xff];
    }
    return ~crc;
}

pub noinline fn runCrc32cSlice8(buf: []u8) u64 {
    const c = crc32cSlice8(0, buf);
    std.mem.doNotOptimizeAway(buf.ptr);
    return @as(u64, c) ^ (@as(u64, c) << 32);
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
        "chacha20_stream",
        "base64_encode",
        "binary_search_u64",
        "gemv_f32",
        "lz_match_scan",
        "radix_sort_u32",
        "json_escape_scan",
        "crc32c_slice8",
    };

    var times_ns: [8]u64 = @splat(0);
    var hashes: [8]u64 = @splat(0);

    // 1. chacha20_stream
    {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(alloc);
        try out.resize(alloc, chacha_len);
        @memset(out.items, 0);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[0] = runChacha20Stream(out.items);
        times_ns[0] = elapsedNs(io, t0);
    }

    // 2. base64_encode
    {
        var src: std.ArrayList(u8) = .empty;
        defer src.deinit(alloc);
        try src.resize(alloc, b64_in_len);
        var dst: std.ArrayList(u8) = .empty;
        defer dst.deinit(alloc);
        try dst.resize(alloc, b64_out_len);
        initBase64Input(src.items);
        @memset(dst.items, 0);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[1] = runBase64Encode(dst.items, src.items);
        times_ns[1] = elapsedNs(io, t0);
    }

    // 3. binary_search_u64
    {
        var table: std.ArrayList(u64) = .empty;
        defer table.deinit(alloc);
        try table.resize(alloc, bsearch_table_len);
        initBinarySearchTable(table.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[2] = runBinarySearchU64(table.items, bsearch_queries);
        times_ns[2] = elapsedNs(io, t0);
    }

    // 4. gemv_f32
    {
        var a: std.ArrayList(f32) = .empty;
        defer a.deinit(alloc);
        try a.resize(alloc, gemv_total);
        var x: std.ArrayList(f32) = .empty;
        defer x.deinit(alloc);
        try x.resize(alloc, gemv_n);
        var y: std.ArrayList(f32) = .empty;
        defer y.deinit(alloc);
        try y.resize(alloc, gemv_n);
        initGemvF32(a.items, x.items, y.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[3] = runGemvF32(y.items, a.items, x.items, gemv_n, 4);
        times_ns[3] = elapsedNs(io, t0);
    }

    // 5. lz_match_scan
    {
        var src: std.ArrayList(u8) = .empty;
        defer src.deinit(alloc);
        try src.resize(alloc, lz_len);
        var dst: std.ArrayList(u8) = .empty;
        defer dst.deinit(alloc);
        try dst.resize(alloc, lz_len);
        initLzBuffer(src.items);
        @memset(dst.items, 0);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[4] = lzMatchScanAndCopy(dst.items, src.items);
        times_ns[4] = elapsedNs(io, t0);
    }

    // 6. radix_sort_u32
    {
        var data: std.ArrayList(u32) = .empty;
        defer data.deinit(alloc);
        try data.resize(alloc, radix_total);
        var scratch: std.ArrayList(u32) = .empty;
        defer scratch.deinit(alloc);
        try scratch.resize(alloc, radix_len);
        initRadixInput(data.items);
        @memset(scratch.items, 0);

        const t0 = std.Io.Clock.awake.now(io);
        var acc: u64 = 0;
        var iter: usize = 0;
        while (iter < radix_iters) : (iter += 1) {
            acc ^= try runRadixSortU32(data.items[iter * radix_len ..][0..radix_len], scratch.items);
        }
        hashes[5] = acc;
        times_ns[5] = elapsedNs(io, t0);
    }

    // 7. json_escape_scan
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.resize(alloc, json_esc_len);
        initJsonEscapeBuf(buf.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[6] = runJsonEscapeScan(buf.items);
        times_ns[6] = elapsedNs(io, t0);
    }

    // 8. crc32c_slice8
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.resize(alloc, crc32c_len);
        initCrc32cBuf(buf.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[7] = runCrc32cSlice8(buf.items);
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
// Unit Tests — Standard Test Vectors & Deterministic Reference Checksums
// ============================================================================

test "chacha20 RFC 8439 section 2.3.2 test vector" {
    const key: [8]u32 = .{
        0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c,
        0x13121110, 0x17161514, 0x1b1a1918, 0x1f1e1d1c,
    };
    const nonce: [3]u32 = .{ 0x09000000, 0x4a000000, 0x00000000 };
    var out: [64]u8 = undefined;
    chacha20Block(&key, 1, &nonce, &out);

    const expected = [64]u8{
        0x10, 0xf1, 0xe7, 0xe4, 0xd1, 0x3b, 0x59, 0x15,
        0x50, 0x0f, 0xdd, 0x1f, 0xa3, 0x20, 0x71, 0xc4,
        0xc7, 0xd1, 0xf4, 0xc7, 0x33, 0xc0, 0x68, 0x03,
        0x04, 0x22, 0xaa, 0x9a, 0xc3, 0xd4, 0x6c, 0x4e,
        0xd2, 0x82, 0x64, 0x46, 0x07, 0x9f, 0xaa, 0x09,
        0x14, 0xc2, 0xd7, 0x05, 0xd9, 0x8b, 0x02, 0xa2,
        0xb5, 0x12, 0x9c, 0xd1, 0xde, 0x16, 0x4e, 0xb9,
        0xcb, 0xd0, 0x83, 0xe8, 0xa2, 0x50, 0x3c, 0x4e,
    };
    try std.testing.expectEqualSlices(u8, &expected, &out);
}

test "base64 RFC 4648 test vectors" {
    var out: [16]u8 = undefined;
    try std.testing.expectEqualStrings("Zg==", out[0..base64Encode(&out, "f")]);
    try std.testing.expectEqualStrings("Zm8=", out[0..base64Encode(&out, "fo")]);
    try std.testing.expectEqualStrings("Zm9v", out[0..base64Encode(&out, "foo")]);
    try std.testing.expectEqualStrings("Zm9vYmFy", out[0..base64Encode(&out, "foobar")]);
}

test "crc32c RFC 3720 check value" {
    try std.testing.expectEqual(@as(u32, 0xe3069283), crc32cSlice8(0, "123456789"));
    // Verify slicing-by-8 matches byte-by-byte across lengths 0..64
    var buf: [64]u8 = undefined;
    initCrc32cBuf(&buf);
    for (0..buf.len) |len| {
        const fast = crc32cSlice8(0x12345678, buf[0..len]);
        var slow: u32 = ~@as(u32, 0x12345678);
        for (buf[0..len]) |b| {
            slow = (slow >> 8) ^ crc32c_tables[0][(slow ^ b) & 0xff];
        }
        try std.testing.expectEqual(~slow, fast);
    }
}

test "deterministic kernel checksums and invariants" {
    const alloc = std.testing.allocator;
    var hs: [8]u64 = undefined;

    // 1. chacha20_stream (small)
    {
        const out = try alloc.alloc(u8, 4096);
        defer alloc.free(out);
        hs[0] = runChacha20Stream(out);
    }

    // 2. base64_encode (small)
    {
        const src = try alloc.alloc(u8, 1024);
        defer alloc.free(src);
        const dst = try alloc.alloc(u8, ((1024 + 2) / 3) * 4);
        defer alloc.free(dst);
        initBase64Input(src);
        hs[1] = runBase64Encode(dst, src);
    }

    // 3. binary_search_u64 (small)
    {
        const table = try alloc.alloc(u64, 1024);
        defer alloc.free(table);
        initBinarySearchTable(table);
        for (0..table.len) |i| {
            try std.testing.expectEqual(i, lowerBoundU64(table, table[i]));
            try std.testing.expectEqual(i + 1, lowerBoundU64(table, table[i] + 1));
        }
        try std.testing.expectEqual(@as(usize, 0), lowerBoundU64(table, 0));
        hs[2] = runBinarySearchU64(table, 2000);
    }

    // 4. gemv_f32 (small)
    {
        const n: usize = 64;
        const a = try alloc.alloc(f32, n * n);
        defer alloc.free(a);
        const x = try alloc.alloc(f32, n);
        defer alloc.free(x);
        const y = try alloc.alloc(f32, n);
        defer alloc.free(y);
        initGemvF32(a, x, y);
        hs[3] = runGemvF32(y, a, x, n, 2);
    }

    // 5. lz_match_scan (small) — verify lossless round-trip reconstruction
    {
        const src = try alloc.alloc(u8, 8192);
        defer alloc.free(src);
        const dst = try alloc.alloc(u8, 8192);
        defer alloc.free(dst);
        initLzBuffer(src);
        @memset(dst, 0);
        hs[4] = lzMatchScanAndCopy(dst, src);
        try std.testing.expectEqualSlices(u8, src, dst);
    }

    // 6. radix_sort_u32 (small) — verify sorted order & multiset preservation
    {
        const data = try alloc.alloc(u32, 4096);
        defer alloc.free(data);
        const scratch = try alloc.alloc(u32, 4096);
        defer alloc.free(scratch);
        initRadixInput(data);
        var xor_before: u32 = 0;
        for (data) |v| xor_before ^= v;
        hs[5] = try runRadixSortU32(data, scratch);
        var xor_after: u32 = 0;
        for (data) |v| xor_after ^= v;
        try std.testing.expectEqual(xor_before, xor_after);
    }

    // 7. json_escape_scan (small)
    {
        const buf = try alloc.alloc(u8, 8192);
        defer alloc.free(buf);
        initJsonEscapeBuf(buf);
        hs[6] = runJsonEscapeScan(buf);
    }

    // 8. crc32c_slice8 (small)
    {
        const buf = try alloc.alloc(u8, 8192);
        defer alloc.free(buf);
        initCrc32cBuf(buf);
        hs[7] = runCrc32cSlice8(buf);
    }

    const expected = [8]u64{
        0xdc05a0a962738d09, // chacha20_stream
        0x0f41df120f35b7b8, // base64_encode
        0x48d94fe4d22fa626, // binary_search_u64
        0xe92eb47664c439c5, // gemv_f32
        0x811202a8c5b4e6c2, // lz_match_scan
        0x416f7332438f3e10, // radix_sort_u32
        0xaf619c4c85fe19cc, // json_escape_scan
        0x58b584e658b584e6, // crc32c_slice8
    };
    try std.testing.expectEqualSlices(u64, &expected, &hs);
}
