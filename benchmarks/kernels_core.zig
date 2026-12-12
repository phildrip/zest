//! Pillar 1: 10-kernel systems & numerical benchmark implementations.
//!
//! 100% Core-Zest-clean AND 100% standard Zig 0.17.1 compatible.
//! Compiled identically under:
//!   - Upstream Zig 0.17.1 (`LLVM` and `-fno-llvm`)
//!   - Zest (`ZestSSA` `-fno-llvm`)
//!   - Zest Core (`-fzest` + `ZestSSA` `-fno-llvm`)
//!
//! Each kernel splits buffer initialization (`init*`) from pure compute (`run*`)
//! so `benchmarks/kernels.zig` measures pure compute without `mmap`, page-fault,
//! initialization, or `munmap` syscalls inside the timed region.

const std = @import("std");

// ============================================================================
// 1. dot_f64 — Double-precision dot product (FP throughput / auto-vec)
// ============================================================================

pub const dot_len: usize = 262_144;

pub fn initDotF64(a: []f64, b: []f64) void {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const ai: i32 = @as(i32, @intCast(i & 31)) - 16;
        const bi: i32 = @as(i32, @intCast((i *% 7 +% 3) & 31)) - 16;
        a[i] = @as(f64, @floatFromInt(ai)) * 0.0625;
        b[i] = @as(f64, @floatFromInt(bi)) * 0.0625;
    }
}

pub noinline fn dotF64(a: []const f64, b: []const f64) f64 {
    const n = @min(a.len, b.len);
    var s0: f64 = 0.0;
    var s1: f64 = 0.0;
    var s2: f64 = 0.0;
    var s3: f64 = 0.0;
    var i: usize = 0;
    while (i + 4 <= n) : (i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    var sum = (s0 + s1) + (s2 + s3);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

pub noinline fn runDotF64(a: []f64, b: []const f64) u64 {
    const n = @min(a.len, b.len);
    var acc: u64 = 0;
    var iter: usize = 0;
    while (iter < 120) : (iter += 1) {
        const idx = (iter *% 997) & (n - 1);
        a[idx] += 0.25;
        const d = dotF64(a, b);
        acc +%= @as(u64, @bitCast(d));
        a[idx] -= 0.25;
    }
    return acc;
}

// ============================================================================
// 2. saxpy_f32 — Single-precision y[i] = a * x[i] + y[i] (AVX2 + -fzest noalias)
// ============================================================================

pub const saxpy_len: usize = 262_144;

pub fn initSaxpyF32(x: []f32, y: []f32) void {
    const n = @min(x.len, y.len);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i & 15)) - 8)) * 0.125;
        y[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i *% 5 +% 1) & 15)) - 8)) * 0.25;
    }
}

pub noinline fn saxpyF32(y: []f32, x: []const f32, a: f32) void {
    const n = @min(y.len, x.len);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        y[i] = a * x[i] + y[i];
    }
}

pub noinline fn runSaxpyF32(y: []f32, x: []const f32) u64 {
    const n = @min(y.len, x.len);
    var iter: usize = 0;
    while (iter < 200) : (iter += 1) {
        const alpha: f32 = if ((iter & 1) == 0) 0.5 else -0.25;
        saxpyF32(y, x, alpha);
    }

    var acc: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 64) {
        acc = (acc *% 0x100000001b3) ^ @as(u32, @bitCast(y[i]));
    }
    return acc;
}

// ============================================================================
// 3. matmul_f64 — 128x128 dense double-precision matrix multiply (i-k-j order)
// ============================================================================

pub const matmul_n: usize = 128;
pub const matmul_total: usize = matmul_n * matmul_n;

pub fn initMatmulF64(a: []f64, b: []f64, c: []f64) void {
    const total = @min(a.len, @min(b.len, c.len));
    var i: usize = 0;
    while (i < total) : (i += 1) {
        a[i] = @as(f64, @floatFromInt(@as(i32, @intCast(i & 15)) - 8)) * 0.125;
        b[i] = @as(f64, @floatFromInt(@as(i32, @intCast((i *% 7 +% 3) & 15)) - 8)) * 0.125;
        c[i] = 0.0;
    }
}

pub noinline fn matmulF64(c: []f64, a: []const f64, b: []const f64, n: usize) void {
    @memset(c[0 .. n * n], 0.0);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const c_row = c[i * n ..][0..n];
        const a_row = a[i * n ..][0..n];
        var k: usize = 0;
        while (k < n) : (k += 1) {
            const aik = a_row[k];
            const b_row = b[k * n ..][0..n];
            var j: usize = 0;
            while (j < n) : (j += 1) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
}

pub noinline fn runMatmulF64(c: []f64, a: []f64, b: []const f64) u64 {
    const n = matmul_n;
    const total = matmul_total;
    var acc: u64 = 0;
    var iter: usize = 0;
    while (iter < 30) : (iter += 1) {
        const idx = (iter *% 131) & (total - 1);
        a[idx] += 0.5;
        matmulF64(c, a, b, n);
        acc +%= @as(u64, @bitCast(c[0]));
        acc +%= @as(u64, @bitCast(c[total / 2 + 13]));
        acc +%= @as(u64, @bitCast(c[total - 1]));
        a[idx] -= 0.5;
    }
    return acc;
}

// ============================================================================
// 4. mandelbrot — 512x512 escape-time fractal (FP branches & loop efficiency)
// ============================================================================

pub noinline fn runMandelbrot() u64 {
    const size: usize = 512;
    const max_iter: u32 = 256;
    const inv_size: f64 = 1.0 / @as(f64, @floatFromInt(size));
    var checksum: u64 = 0xcbf29ce484222325;

    var py: usize = 0;
    while (py < size) : (py += 1) {
        const ci: f64 = (@as(f64, @floatFromInt(py)) * inv_size) * 2.5 - 1.25;
        var row_sum: u64 = 0;
        var px: usize = 0;
        while (px < size) : (px += 1) {
            const cr: f64 = (@as(f64, @floatFromInt(px)) * inv_size) * 3.0 - 2.0;
            var zr: f64 = 0.0;
            var zi: f64 = 0.0;
            var it: u32 = 0;
            while (it < max_iter) : (it += 1) {
                const zr2 = zr * zr;
                const zi2 = zi * zi;
                if (zr2 + zi2 > 4.0) break;
                zi = 2.0 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
            }
            row_sum +%= @as(u64, it) *% (@as(u64, px) +% 1);
        }
        checksum = (checksum ^ row_sum) *% 0x100000001b3;
    }
    return checksum;
}

// ============================================================================
// 5. crc32_stream — Table-driven IEEE CRC-32 over 8 MiB buffer (ReleaseSafe BCE)
// ============================================================================

pub const crc32_len: usize = 8 * 1024 * 1024;

const crc32_table: [256]u32 = blk: {
    @setEvalBranchQuota(4000);
    var t: [256]u32 = undefined;
    for (0..256) |i| {
        var c: u32 = @intCast(i);
        for (0..8) |_| {
            c = if ((c & 1) != 0) (c >> 1) ^ 0xedb88320 else c >> 1;
        }
        t[i] = c;
    }
    break :blk t;
};

pub fn initCrc32Buf(buf: []u8) void {
    var s: u32 = 0x1234_5678;
    var i: usize = 0;
    while (i < buf.len) : (i += 1) {
        s = s *% 1664525 +% 1013904223;
        buf[i] = @truncate(s >> 24);
    }
}

pub noinline fn crc32Update(init_crc: u32, data: []const u8) u32 {
    var crc: u32 = ~init_crc;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        const idx: usize = (crc ^ data[i]) & 0xff;
        crc = (crc >> 8) ^ crc32_table[idx];
    }
    return ~crc;
}

pub noinline fn runCrc32Stream(buf: []u8) u64 {
    var acc: u64 = 0;
    var iter: usize = 0;
    while (iter < 2) : (iter += 1) {
        buf[iter * 4096] ^= @truncate(iter +% 1);
        const c = crc32Update(@truncate(acc), buf);
        acc = (acc << 32) ^ @as(u64, c);
    }
    return acc;
}

// ============================================================================
// 6. fnv1a_json_scan — Structural JSON token scanner + FNV-1a hash (branchy BCE)
// ============================================================================

const json_snippet =
    \\{"id":1048576,"service":"zest-ssa","ok":true,"err":null,"tags":["x86_64","avx2","bce","noalias"],"metrics":{"compile_ms":14.2,"rss_mb":64.5,"spills":0},"note":"escaped \"quote\" and \\slash\\"},
;
const json_repeats: usize = 12_000;
pub const json_total_len: usize = json_repeats * json_snippet.len + 2;

pub fn initJsonPayload(payload: []u8) void {
    payload[0] = '[';
    var off: usize = 1;
    var r: usize = 0;
    while (r < json_repeats) : (r += 1) {
        @memcpy(payload[off .. off + json_snippet.len], json_snippet);
        payload[off + 6] = @intCast('0' + (r % 10));
        off += json_snippet.len;
    }
    payload[json_total_len - 1] = ']';
}

pub noinline fn scanJsonFnv1a(src: []const u8) u64 {
    var hash: u64 = 0xcbf29ce484222325;
    var pos: usize = 0;
    var depth: u32 = 0;
    var tokens: u64 = 0;

    while (pos < src.len) {
        const c = src[pos];
        switch (c) {
            ' ', '\t', '\n', '\r' => {
                pos += 1;
            },
            '{', '[' => {
                depth +%= 1;
                tokens += 1;
                hash = (hash ^ c ^ depth) *% 0x100000001b3;
                pos += 1;
            },
            '}', ']' => {
                depth -%= 1;
                tokens += 1;
                hash = (hash ^ c ^ depth) *% 0x100000001b3;
                pos += 1;
            },
            ':', ',' => {
                tokens += 1;
                hash = (hash ^ c) *% 0x100000001b3;
                pos += 1;
            },
            '"' => {
                pos += 1;
                tokens += 1;
                while (pos < src.len) {
                    const ch = src[pos];
                    pos += 1;
                    if (ch == '"') break;
                    if (ch == '\\') {
                        if (pos < src.len) {
                            hash = (hash ^ src[pos]) *% 0x100000001b3;
                            pos += 1;
                        }
                    } else {
                        hash = (hash ^ ch) *% 0x100000001b3;
                    }
                }
            },
            '-', '0'...'9' => {
                tokens += 1;
                var val: u64 = 0;
                while (pos < src.len) {
                    const ch = src[pos];
                    if ((ch >= '0' and ch <= '9') or ch == '.' or ch == '-' or ch == '+' or ch == 'e' or ch == 'E') {
                        val = (val *% 31) +% ch;
                        pos += 1;
                    } else break;
                }
                hash = (hash ^ val) *% 0x100000001b3;
            },
            't', 'f', 'n' => {
                tokens += 1;
                while (pos < src.len and src[pos] >= 'a' and src[pos] <= 'z') {
                    hash = (hash ^ src[pos]) *% 0x100000001b3;
                    pos += 1;
                }
            },
            else => {
                pos += 1;
            },
        }
    }
    return hash ^ (tokens *% 0x9e3779b97f4a7c15);
}

pub noinline fn runFnv1aJsonScan(payload: []u8) u64 {
    var acc: u64 = 0;
    var iter: usize = 0;
    while (iter < 4) : (iter += 1) {
        payload[7 + iter * 16] = @intCast('0' + ((iter + 3) % 10));
        acc ^= scanJsonFnv1a(payload) +% @as(u64, iter);
    }
    return acc;
}

// ============================================================================
// 7. utf8_validate — RFC 3629 UTF-8 validator over mixed ASCII + multibyte corpus
// ============================================================================

const utf8_sample =
    "The quick brown fox jumps over the lazy dog. " ++
    "Caf\xc3\xa9 na\xc3\xafve r\xc3\xa9sum\xc3\xa9 " ++
    "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x83\x86\xe3\x82\xb9\xe3\x83\x88 " ++
    "\xf0\x9f\x9a\x80\xf0\x9f\x94\xa5\xf0\x9f\x8d\x8b\n";
const utf8_target_len: usize = 4 * 1024 * 1024;
const utf8_repeats: usize = utf8_target_len / utf8_sample.len;
pub const utf8_total_len: usize = utf8_repeats * utf8_sample.len;

pub fn initUtf8Buf(buf: []u8) void {
    var off: usize = 0;
    var r: usize = 0;
    while (r < utf8_repeats) : (r += 1) {
        @memcpy(buf[off .. off + utf8_sample.len], utf8_sample);
        off += utf8_sample.len;
    }
}

pub noinline fn validateUtf8Count(data: []const u8) u64 {
    var i: usize = 0;
    var cp_count: u64 = 0;
    while (i < data.len) {
        const b0 = data[i];
        if (b0 < 0x80) {
            i += 1;
            cp_count += 1;
        } else if (b0 >= 0xc2 and b0 <= 0xdf) {
            if (i + 1 >= data.len) return 0;
            const b1 = data[i + 1];
            if ((b1 & 0xc0) != 0x80) return 0;
            i += 2;
            cp_count += 1;
        } else if (b0 >= 0xe0 and b0 <= 0xef) {
            if (i + 2 >= data.len) return 0;
            const b1 = data[i + 1];
            const b2 = data[i + 2];
            if ((b1 & 0xc0) != 0x80 or (b2 & 0xc0) != 0x80) return 0;
            if (b0 == 0xe0 and b1 < 0xa0) return 0;
            if (b0 == 0xed and b1 >= 0xa0) return 0;
            i += 3;
            cp_count += 1;
        } else if (b0 >= 0xf0 and b0 <= 0xf4) {
            if (i + 3 >= data.len) return 0;
            const b1 = data[i + 1];
            const b2 = data[i + 2];
            const b3 = data[i + 3];
            if ((b1 & 0xc0) != 0x80 or (b2 & 0xc0) != 0x80 or (b3 & 0xc0) != 0x80) return 0;
            if (b0 == 0xf0 and b1 < 0x90) return 0;
            if (b0 == 0xf4 and b1 >= 0x90) return 0;
            i += 4;
            cp_count += 1;
        } else {
            return 0;
        }
    }
    return cp_count;
}

pub noinline fn runUtf8Validate(buf: []u8) !u64 {
    var acc: u64 = 0;
    var iter: usize = 0;
    while (iter < 8) : (iter += 1) {
        // Mutate a valid ASCII lead byte on every iteration so LICM/GVN cannot
        // hoist `validateUtf8Count` out of the loop while keeping valid UTF-8.
        buf[iter * utf8_sample.len] = @intCast('A' + (iter % 26));
        const count = validateUtf8Count(buf);
        if (count == 0) return error.InvalidUtf8;
        acc = (acc *% 31) +% count +% @as(u64, iter);
    }
    return acc;
}

// ============================================================================
// 8. quicksort_u64 — In-place iterative quicksort over 100k PRNG u64s (x3)
// ============================================================================

pub const qsort_n: usize = 100_000;
pub const qsort_iters: usize = 3;
pub const qsort_total: usize = qsort_n * qsort_iters;

pub fn initQuicksortBuf(buf: []u64) void {
    var iter: usize = 0;
    while (iter < qsort_iters) : (iter += 1) {
        var s: u64 = 0x9e3779b97f4a7c15 ^ (@as(u64, iter) *% 0xbf58476d1ce4e5b9);
        const base = iter * qsort_n;
        var i: usize = 0;
        while (i < qsort_n) : (i += 1) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            buf[base + i] = s *% 0x2545f4914f6cdd1d;
        }
    }
}

fn insertionSortU64(data: []u64, lo: usize, hi: usize) void {
    var i: usize = lo + 1;
    while (i <= hi) : (i += 1) {
        const key = data[i];
        var j = i;
        while (j > lo and data[j - 1] > key) : (j -= 1) {
            data[j] = data[j - 1];
        }
        data[j] = key;
    }
}

inline fn swapAt(data: []u64, a: usize, b: usize) void {
    const tmp = data[a];
    data[a] = data[b];
    data[b] = tmp;
}

pub noinline fn quicksortU64(data: []u64) void {
    if (data.len <= 1) return;
    var lo_stack: [64]usize = @splat(0);
    var hi_stack: [64]usize = @splat(0);
    var sp: usize = 0;
    lo_stack[0] = 0;
    hi_stack[0] = data.len - 1;
    sp = 1;

    while (sp > 0) {
        sp -= 1;
        var lo = lo_stack[sp];
        var hi = hi_stack[sp];

        while (hi > lo) {
            if (hi - lo < 24) {
                insertionSortU64(data, lo, hi);
                break;
            }
            const mid = lo + ((hi - lo) >> 1);
            if (data[mid] < data[lo]) swapAt(data, mid, lo);
            if (data[hi] < data[lo]) swapAt(data, hi, lo);
            if (data[hi] < data[mid]) swapAt(data, hi, mid);
            const pivot = data[mid];

            var i = lo;
            var j = hi;
            while (true) {
                while (data[i] < pivot) : (i += 1) {}
                while (data[j] > pivot) : (j -= 1) {}
                if (i >= j) break;
                swapAt(data, i, j);
                i += 1;
                j -= 1;
            }

            const left_len = j - lo;
            const right_len = hi - (j + 1);
            if (left_len > right_len) {
                if (lo < j) {
                    lo_stack[sp] = lo;
                    hi_stack[sp] = j;
                    sp += 1;
                }
                lo = j + 1;
            } else {
                if (j + 1 < hi) {
                    lo_stack[sp] = j + 1;
                    hi_stack[sp] = hi;
                    sp += 1;
                }
                hi = j;
            }
        }
    }
}

fn sortAndVerifyChunk(chunk: []u64) !u64 {
    quicksortU64(chunk);
    var i: usize = 1;
    while (i < chunk.len) : (i += 1) {
        if (chunk[i - 1] > chunk[i]) return error.NotSorted;
    }
    return chunk[0] +% chunk[chunk.len / 2] +% chunk[chunk.len - 1];
}

pub noinline fn runQuicksortU64(buf: []u64) !u64 {
    var acc: u64 = 0;
    var iter: usize = 0;
    while (iter < qsort_iters) : (iter += 1) {
        acc ^= try sortAndVerifyChunk(buf[iter * qsort_n ..][0..qsort_n]);
    }
    return acc;
}

// ============================================================================
// 9. hashmap_churn — std.AutoHashMap insert/lookup/delete churn (pre-sized)
// ============================================================================

pub const hashmap_capacity: u32 = 32_768;

pub noinline fn runHashmapChurn(map: *std.AutoHashMap(u64, u64)) !u64 {
    var acc: u64 = 0;
    var round: u64 = 0;
    while (round < 36) : (round += 1) {
        var i: u64 = 0;
        while (i < 16_384) : (i += 1) {
            const k = (i *% 2654435761) ^ (round *% 0x517cc1b727220a95);
            try map.put(k, i *% 13 +% round);
        }

        var j: u64 = 0;
        while (j < 24_576) : (j += 1) {
            const k = ((j & 20_479) *% 2654435761) ^ (round *% 0x517cc1b727220a95);
            if (map.get(k)) |v| {
                const updated = v +% 1;
                try map.put(k, updated);
                acc +%= updated;
            }
        }

        var d: u64 = 0;
        while (d < 8_192) : (d += 1) {
            const k = ((d *% 2) *% 2654435761) ^ (round *% 0x517cc1b727220a95);
            if (map.remove(k)) {
                acc +%= 1;
            }
        }
        map.clearRetainingCapacity();
    }
    return acc;
}

// ============================================================================
// 10. sha256_bench — Pure-Zig FIPS 180-4 SHA-256 block compression over 4 MiB
// ============================================================================

pub const sha256_len: usize = 4 * 1024 * 1024;

const sha256_k: [64]u32 = .{
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

pub fn initSha256Buf(buf: []u8) void {
    var s: u32 = 0xdead_beef;
    var i: usize = 0;
    while (i < buf.len) : (i += 1) {
        s = s *% 1103515245 +% 12345;
        buf[i] = @truncate(s >> 16);
    }
}

inline fn rotr32(x: u32, n: u5) u32 {
    return (x >> n) | (x << (@as(u5, 0) -% n));
}

pub noinline fn sha256CompressBlock(state: *[8]u32, block: []const u8) void {
    var w: [64]u32 = @splat(0);
    var i: usize = 0;
    while (i < 16) : (i += 1) {
        const off = i * 4;
        w[i] = (@as(u32, block[off]) << 24) |
            (@as(u32, block[off + 1]) << 16) |
            (@as(u32, block[off + 2]) << 8) |
            @as(u32, block[off + 3]);
    }
    i = 16;
    while (i < 64) : (i += 1) {
        const s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] +% s0 +% w[i - 7] +% s1;
    }

    var a = state[0];
    var b = state[1];
    var c = state[2];
    var d = state[3];
    var e = state[4];
    var f = state[5];
    var g = state[6];
    var h = state[7];

    var r: usize = 0;
    while (r < 64) : (r += 1) {
        const s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const ch = (e & f) ^ ((~e) & g);
        const temp1 = h +% s1 +% ch +% sha256_k[r] +% w[r];
        const s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const temp2 = s0 +% maj;

        h = g;
        g = f;
        f = e;
        e = d +% temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 +% temp2;
    }

    state[0] +%= a;
    state[1] +%= b;
    state[2] +%= c;
    state[3] +%= d;
    state[4] +%= e;
    state[5] +%= f;
    state[6] +%= g;
    state[7] +%= h;
}

pub noinline fn runSha256(buf: []const u8) u64 {
    var state: [8]u32 = .{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };

    var off: usize = 0;
    while (off + 64 <= buf.len) : (off += 64) {
        sha256CompressBlock(&state, buf[off .. off + 64]);
    }

    return (@as(u64, state[0]) << 32) | @as(u64, state[1]) ^
        ((@as(u64, state[2]) << 32) | @as(u64, state[3])) ^
        ((@as(u64, state[4]) << 32) | @as(u64, state[5])) ^
        ((@as(u64, state[6]) << 32) | @as(u64, state[7]));
}
