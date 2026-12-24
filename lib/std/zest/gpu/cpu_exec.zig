//! Multi-threaded portable SIMD CPU compute executor & heterogeneous CPU+GPU coordinator.
//!
//! Why: On unified-memory APUs (e.g. Ryzen 7 5700G) and discrete CPU+GPU workstations,
//! dense compute-bound GEMMs can run CPU AVX2/NEON FMA units and GPU ALUs in true
//! hardware parallelism for additive throughput, launch-bound micro-ops (`<= 1M` FLOPs)
//! execute faster inline on CPU than paying ~50 us GPU submit+fence latency, and
//! independent-domain MoE systems can stream cold Q4_0 experts on host RAM while the
//! GPU streams hot VRAM experts simultaneously.
//!
//! How:
//! - Zero heap allocations inside compute hot loops: each worker stack-packs `B` into
//!   L2-resident panels (`KC = 84 = 12 * 7`, `NC = 256`, 86 KiB stack — safe on 1 MiB
//!   Windows stacks) to eliminate power-of-2 L1d cache-set aliasing on large strides
//!   (`N = 1024 / 2048`).
//! - `gemmTileK7` unrolls `K` by 7 (`c_row[j]` + 7 packed `B` rows = 8 load bases,
//!   matching ZestSSA's `vec_loop` `MAX_LOAD_BASES = 8` exactly), letting ZestSSA's
//!   target-independent auto-vectorizer emit zero-spill 256-bit AVX2 `vfmadd132ps` on
//!   x86_64 and 128-bit NEON `fmla` on aarch64 (~29 GFLOP/s 1t, ~200–230 GFLOP/s 16t
//!   on Ryzen 7 5700G, zero LLVM required).
//! - `q4GemvRows` and `moeExpertsQ4` decode the exact 18-byte/32-weight Q4_0 format
//!   (`2B f16 scale + 16B packed nibbles`, zero-point `-8`) with factored `-8.0 * x_sum`
//!   and dual independent scalar FMA accumulators so ZestSSA compiles them with zero
//!   backend fallback.
//! - `runHeteroSplit` overlaps GPU work on the calling thread with a spawned CPU worker
//!   thread guarded by `defer thread.join()`, ensuring GPU errors propagate cleanly with
//!   zero leaked threads or dangling context references.

const std = @import("std");
const builtin = @import("builtin");
const schedule = @import("schedule.zest");

/// Cache-blocking geometry tuned for 32 KiB L1d / 512 KiB L2 per core and 7-way K unroll.
/// `gemm_kc = 84` (`12 * 7`) eliminates K-tail iterations inside full blocks while
/// keeping `pack_b` (`84 * 256 * 4 = 86,016 B`) comfortably inside L2 and OS thread stacks.
const gemm_kc: usize = 84;
const gemm_nc: usize = 256;
const max_worker_threads: usize = 64;

/// Exact Q4_0 block geometry matching Gemma-4 26B Q4_0 (`2B f16 scale + 16B packed nibbles`).
pub const q4_block_weights: u32 = 32;
pub const q4_block_bytes: u32 = 18;

/// Detects host CPU capabilities portably across Linux, macOS, and Windows.
///
/// Queries `std.Thread.getCpuCount()` for logical concurrency and inspects compile-time
/// target CPU features (`avx512f`, `avx2`, `neon`, `sse2`) to report the active SIMD
/// vector width, cache defaults, and `memory_domain_id = 0`.
pub fn detectHostCpuCaps() schedule.CpuDeviceCaps {
    const raw_threads = std.Thread.getCpuCount() catch 1;
    const clamped_threads: u32 = @intCast(@min(@max(raw_threads, 1), std.math.maxInt(u32)));

    // x86_64 desktop/server hosts typically expose 2-way SMT; ARM/Apple Silicon exposes 1 thread/core.
    const physical_cores: u32 = if (comptime (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .x86))
        (if (clamped_threads >= 2 and (clamped_threads & 1) == 0) clamped_threads / 2 else clamped_threads)
    else
        clamped_threads;

    const simd_width_bits: u32 = comptime blk: {
        if (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .x86) {
            if (std.Target.x86.featureSetHas(builtin.cpu.features, .avx512f)) break :blk 512;
            if (std.Target.x86.featureSetHas(builtin.cpu.features, .avx2)) break :blk 256;
            if (std.Target.x86.featureSetHas(builtin.cpu.features, .sse2)) break :blk 128;
            break :blk 128;
        } else if (builtin.cpu.arch == .aarch64 or builtin.cpu.arch == .aarch64_be) {
            if (std.Target.aarch64.featureSetHas(builtin.cpu.features, .sve)) break :blk 256;
            if (std.Target.aarch64.featureSetHas(builtin.cpu.features, .neon)) break :blk 128;
            break :blk 128;
        } else {
            break :blk 128;
        }
    };

    const topo: schedule.MemoryTopology = if (comptime (builtin.os.tag == .macos and builtin.cpu.arch == .aarch64))
        .unified_high_bw
    else
        .unified_shared_bus;

    return .{
        .physical_cores = physical_cores,
        .logical_threads = clamped_threads,
        .simd_width_bits = simd_width_bits,
        .l2_cache_bytes = 512 * 1024,
        .l3_cache_bytes = 16 * 1024 * 1024,
        .memory_topology = topo,
        .memory_domain_id = 0,
        .est_peak_gflops_f32 = 0,
        .est_mem_bw_gbps = 0,
    };
}

/// Core 7-way K-unrolled SIMD FMA micro-kernel accumulating `a_row[0..kc_len] * b_panel`
/// into `c_row[0..nc]`.
///
/// Why 7-way K unroll: `c_row` plus `b0..b6` uses exactly 8 distinct load base pointers,
/// fitting ZestSSA `vec_loop`'s `MAX_LOAD_BASES = 8` limit and holding all 7 broadcast `a`
/// scalars + 1 vector accumulator in 9 YMM registers (zero vector register spills on AVX2)
/// while amortizing `c_row` read/write traffic 7x. Marked `noinline` so register allocation
/// optimizes the inner vector loop cleanly in isolation from outer cache-blocking state.
noinline fn gemmTileK7(
    c_row: [*]f32,
    b_panel: [*]const f32,
    a_row: [*]const f32,
    nc: usize,
    b_stride: usize,
    kc_len: usize,
) void {
    var kk: usize = 0;
    while (kk + 7 <= kc_len) : (kk += 7) {
        const a0 = a_row[kk + 0];
        const a1 = a_row[kk + 1];
        const a2 = a_row[kk + 2];
        const a3 = a_row[kk + 3];
        const a4 = a_row[kk + 4];
        const a5 = a_row[kk + 5];
        const a6 = a_row[kk + 6];
        const b0 = b_panel + (kk + 0) * b_stride;
        const b1 = b_panel + (kk + 1) * b_stride;
        const b2 = b_panel + (kk + 2) * b_stride;
        const b3 = b_panel + (kk + 3) * b_stride;
        const b4 = b_panel + (kk + 4) * b_stride;
        const b5 = b_panel + (kk + 5) * b_stride;
        const b6 = b_panel + (kk + 6) * b_stride;
        var j: usize = 0;
        while (j < nc) : (j += 1) {
            var acc = c_row[j];
            acc = @mulAdd(f32, a0, b0[j], acc);
            acc = @mulAdd(f32, a1, b1[j], acc);
            acc = @mulAdd(f32, a2, b2[j], acc);
            acc = @mulAdd(f32, a3, b3[j], acc);
            acc = @mulAdd(f32, a4, b4[j], acc);
            acc = @mulAdd(f32, a5, b5[j], acc);
            acc = @mulAdd(f32, a6, b6[j], acc);
            c_row[j] = acc;
        }
    }
    while (kk < kc_len) : (kk += 1) {
        const a0 = a_row[kk];
        const b0 = b_panel + kk * b_stride;
        var j: usize = 0;
        while (j < nc) : (j += 1) {
            c_row[j] = @mulAdd(f32, a0, b0[j], c_row[j]);
        }
    }
}

/// Single-worker cache-blocked GEMM kernel computing rows `[row_begin .. row_end)` of `C`.
///
/// Zeroes only the worker's owned rows of `C`, packs `B` into a 16-byte-aligned stack
/// panel (`gemm_kc * gemm_nc` floats) to eliminate power-of-2 L1d cache-set aliasing,
/// and invokes `gemmTileK7` across all assigned rows.
fn gemmWorkerRange(
    a: [*]const f32,
    b: [*]const f32,
    c: [*]f32,
    row_begin: usize,
    row_end: usize,
    n: usize,
    k: usize,
) void {
    if (row_begin >= row_end or n == 0) return;

    var r = row_begin;
    while (r < row_end) : (r += 1) {
        @memset((c + r * n)[0..n], 0.0);
    }
    if (k == 0) return;

    var pack_b: [gemm_kc * gemm_nc]f32 align(16) = undefined;

    var jc: usize = 0;
    while (jc < n) : (jc += gemm_nc) {
        const nc = @min(gemm_nc, n - jc);
        var kc: usize = 0;
        while (kc < k) : (kc += gemm_kc) {
            const kc_len = @min(gemm_kc, k - kc);
            var kk: usize = 0;
            while (kk < kc_len) : (kk += 1) {
                @memcpy(pack_b[kk * nc ..][0..nc], (b + (kc + kk) * n + jc)[0..nc]);
            }

            var i = row_begin;
            while (i < row_end) : (i += 1) {
                gemmTileK7(c + i * n + jc, &pack_b, a + i * k + kc, nc, nc, kc_len);
            }
        }
    }
}

/// Computes rows `[m_start .. m_start + m_count)` of `C[M x N] = A[M x K] * B[K x N]`
/// using cache-blocked SIMD FMA micro-kernels across up to `num_threads`.
///
/// Runs inline on the calling thread when `num_threads <= 1` or `m_count <= 4` to avoid
/// thread-spawn overhead on launch-bound shapes, leaves all rows of `C` outside
/// `[m_start .. m_start + m_count)` untouched, and performs zero heap allocations.
pub fn gemmF32Rows(
    a: []const f32,
    b: []const f32,
    c: []f32,
    m_start: u32,
    m_count: u32,
    n: u32,
    k: u32,
    num_threads: u32,
) void {
    if (m_count == 0 or n == 0) return;

    const row_start: usize = m_start;
    const row_count: usize = m_count;
    const row_end: usize = row_start + row_count;
    const nu: usize = n;
    const ku: usize = k;

    std.debug.assert(a.len >= row_end * ku);
    std.debug.assert(b.len >= ku * nu);
    std.debug.assert(c.len >= row_end * nu);

    const requested: usize = if (num_threads == 0) 1 else @min(@as(usize, num_threads), max_worker_threads);
    const workers: usize = if (requested <= 1 or row_count <= 4)
        1
    else
        @min(requested, row_count);

    if (workers <= 1) {
        gemmWorkerRange(a.ptr, b.ptr, c.ptr, row_start, row_end, nu, ku);
        return;
    }

    var threads: [max_worker_threads - 1]std.Thread = undefined;
    var spawned: usize = 0;
    defer {
        for (threads[0..spawned]) |t| t.join();
    }

    const base_chunk = row_count / workers;
    const extra_rows = row_count % workers;
    var cursor: usize = row_start;
    const w0_end = cursor + base_chunk + @as(usize, if (0 < extra_rows) 1 else 0);
    cursor = w0_end;

    var w: usize = 1;
    while (w < workers) : (w += 1) {
        const w_len = base_chunk + @as(usize, if (w < extra_rows) 1 else 0);
        const w_begin = cursor;
        const w_end = w_begin + w_len;
        cursor = w_end;
        if (w_begin >= w_end) continue;

        threads[spawned] = std.Thread.spawn(.{}, gemmWorkerRange, .{
            a.ptr,
            b.ptr,
            c.ptr,
            w_begin,
            w_end,
            nu,
            ku,
        }) catch {
            // If OS refuses further threads, execute this slice and all remaining slices inline.
            gemmWorkerRange(a.ptr, b.ptr, c.ptr, w_begin, row_end, nu, ku);
            break;
        };
        spawned += 1;
    }

    // Calling thread computes worker 0 concurrently with all spawned workers.
    gemmWorkerRange(a.ptr, b.ptr, c.ptr, row_start, w0_end, nu, ku);
}

/// Decodes IEEE-754 binary16 scale bits (little-endian `u16`) into `f32` without
/// requiring host F16C instructions, keeping Q4_0 GEMV portable across x86_64/ARM64
/// and ZestSSA-compiled cleanly.
inline fn f16BitsToF32(h: u16) f32 {
    const bits: u32 = h;
    const sign: u32 = (bits & 0x8000) << 16;
    const exp: u32 = (bits >> 10) & 0x1f;
    const mant: u32 = bits & 0x03ff;
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        const sub_mag: f32 = @as(f32, @floatFromInt(mant)) * @as(f32, @bitCast(@as(u32, 0x3380_0000)));
        return @bitCast(sign | @as(u32, @bitCast(sub_mag)));
    }
    if (exp == 31) {
        return @bitCast(sign | 0x7f80_0000 | (mant << 13));
    }
    return @bitCast(sign | ((exp + 112) << 23) | (mant << 13));
}

/// Computes Q4_0 GEMV for a contiguous range of output rows `[row_begin .. row_end)`.
///
/// Each 32-weight block occupies 18 bytes: 2-byte little-endian IEEE `f16` scale followed
/// by 16 packed nibble bytes where low nibble (`byte & 0xf`) is element `2*i` and high
/// nibble (`byte >> 4`) is element `2*i + 1`, with zero-point `-8` factored once per block.
/// Uses dual independent FMA accumulators so ZestSSA compiles the hot loop with zero
/// register spills and zero backend fallback.
noinline fn q4GemvWorkerRange(
    weights_q4: [*]const u8,
    x: [*]const f32,
    y: [*]f32,
    row_begin: usize,
    row_end: usize,
    k: usize,
) void {
    if (row_begin >= row_end) return;
    if (k == 0) {
        @memset(y[row_begin..row_end], 0.0);
        return;
    }

    const blocks_per_row: usize = k / q4_block_weights;
    const row_bytes: usize = blocks_per_row * q4_block_bytes;

    var r = row_begin;
    while (r < row_end) : (r += 1) {
        const row_ptr = weights_q4 + r * row_bytes;
        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;

        var b: usize = 0;
        while (b < blocks_per_row) : (b += 1) {
            const blk = row_ptr + b * q4_block_bytes;
            const scale_bits: u16 = @as(u16, blk[0]) | (@as(u16, blk[1]) << 8);
            const scale: f32 = f16BitsToF32(scale_bits);
            const qs = blk + 2;
            const x_blk = x + b * q4_block_weights;

            var blk_dot0: f32 = 0.0;
            var blk_dot1: f32 = 0.0;
            var blk_x_sum: f32 = 0.0;

            var byte_i: usize = 0;
            while (byte_i < 16) : (byte_i += 4) {
                const xb = x_blk + byte_i * 2;
                const b0 = qs[byte_i + 0];
                const b1 = qs[byte_i + 1];
                const b2 = qs[byte_i + 2];
                const b3 = qs[byte_i + 3];

                const x0 = xb[0];
                const x1 = xb[1];
                const x2 = xb[2];
                const x3 = xb[3];
                const x4 = xb[4];
                const x5 = xb[5];
                const x6 = xb[6];
                const x7 = xb[7];
                blk_x_sum += ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));

                blk_dot0 = @mulAdd(f32, @floatFromInt(b0 & 0xf), x0, blk_dot0);
                blk_dot1 = @mulAdd(f32, @floatFromInt(b0 >> 4), x1, blk_dot1);
                blk_dot0 = @mulAdd(f32, @floatFromInt(b1 & 0xf), x2, blk_dot0);
                blk_dot1 = @mulAdd(f32, @floatFromInt(b1 >> 4), x3, blk_dot1);
                blk_dot0 = @mulAdd(f32, @floatFromInt(b2 & 0xf), x4, blk_dot0);
                blk_dot1 = @mulAdd(f32, @floatFromInt(b2 >> 4), x5, blk_dot1);
                blk_dot0 = @mulAdd(f32, @floatFromInt(b3 & 0xf), x6, blk_dot0);
                blk_dot1 = @mulAdd(f32, @floatFromInt(b3 >> 4), x7, blk_dot1);
            }

            acc0 = @mulAdd(f32, blk_dot0 - 8.0 * blk_x_sum, scale, acc0);
            acc1 = @mulAdd(f32, blk_dot1, scale, acc1);
        }
        y[r] = acc0 + acc1;
    }
}

/// Computes rows `[row_start .. row_start + row_count)` of Q4_0 matrix-vector multiply
/// `y = W_q4 * x` using 18-byte/32-weight blocks (`2B f16 scale + 16B packed nibbles`)
/// across up to `num_threads`.
///
/// Requires `k % 32 == 0`. Leaves elements of `y` outside `[row_start .. row_start + row_count)`
/// untouched and performs zero heap allocations.
pub fn q4GemvRows(
    weights_q4: []const u8,
    x: []const f32,
    y: []f32,
    row_start: u32,
    row_count: u32,
    k: u32,
    num_threads: u32,
) void {
    if (row_count == 0) return;
    std.debug.assert(k % q4_block_weights == 0);

    const r_start: usize = row_start;
    const r_count: usize = row_count;
    const r_end: usize = r_start + r_count;
    const ku: usize = k;
    const row_bytes: usize = (ku / q4_block_weights) * q4_block_bytes;

    std.debug.assert(weights_q4.len >= r_end * row_bytes);
    std.debug.assert(x.len >= ku);
    std.debug.assert(y.len >= r_end);

    const requested: usize = if (num_threads == 0) 1 else @min(@as(usize, num_threads), max_worker_threads);
    const workers: usize = if (requested <= 1 or r_count <= 4) 1 else @min(requested, r_count);

    if (workers <= 1) {
        q4GemvWorkerRange(weights_q4.ptr, x.ptr, y.ptr, r_start, r_end, ku);
        return;
    }

    var threads: [max_worker_threads - 1]std.Thread = undefined;
    var spawned: usize = 0;
    defer {
        for (threads[0..spawned]) |t| t.join();
    }

    const base_chunk = r_count / workers;
    const extra = r_count % workers;
    var cursor: usize = r_start;
    const w0_end = cursor + base_chunk + @as(usize, if (0 < extra) 1 else 0);
    cursor = w0_end;

    var w: usize = 1;
    while (w < workers) : (w += 1) {
        const w_len = base_chunk + @as(usize, if (w < extra) 1 else 0);
        const w_begin = cursor;
        const w_end = w_begin + w_len;
        cursor = w_end;
        if (w_begin >= w_end) continue;

        threads[spawned] = std.Thread.spawn(.{}, q4GemvWorkerRange, .{
            weights_q4.ptr,
            x.ptr,
            y.ptr,
            w_begin,
            w_end,
            ku,
        }) catch {
            q4GemvWorkerRange(weights_q4.ptr, x.ptr, y.ptr, w_begin, r_end, ku);
            break;
        };
        spawned += 1;
    }

    q4GemvWorkerRange(weights_q4.ptr, x.ptr, y.ptr, r_start, w0_end, ku);
}

/// Computes Q4_0 GEMV for a range of selected MoE experts `[expert_start .. expert_start + expert_count)`.
///
/// Expert `e` indexes weight matrix `expert_ids[e]` inside `experts_q4` (each expert
/// occupies `rows_per_expert * (k / 32) * 18` bytes) and writes `rows_per_expert` outputs
/// into `y[e * rows_per_expert .. (e + 1) * rows_per_expert]`. Designed to pair directly
/// with `runHeteroSplit(..., align_work = 1, ...)` for independent-domain cold-expert offload.
pub fn moeExpertsQ4(
    experts_q4: []const u8,
    expert_ids: []const u32,
    x: []const f32,
    y: []f32,
    expert_start: u32,
    expert_count: u32,
    rows_per_expert: u32,
    k: u32,
    num_threads: u32,
) void {
    if (expert_count == 0 or rows_per_expert == 0) return;
    std.debug.assert(k % q4_block_weights == 0);

    const e_start: usize = expert_start;
    const e_end: usize = e_start + @as(usize, expert_count);
    const rpe: usize = rows_per_expert;
    const expert_bytes: usize = rpe * (@as(usize, k) / q4_block_weights) * q4_block_bytes;

    std.debug.assert(expert_ids.len >= e_end);
    std.debug.assert(x.len >= k);
    std.debug.assert(y.len >= e_end * rpe);
    {
        var chk = e_start;
        while (chk < e_end) : (chk += 1) {
            const eid: usize = expert_ids[chk];
            std.debug.assert(experts_q4.len >= (eid + 1) * expert_bytes);
        }
    }

    const requested: usize = if (num_threads == 0) 1 else @min(@as(usize, num_threads), max_worker_threads);
    if (expert_count == 1 or requested <= 1) {
        var e = e_start;
        while (e < e_end) : (e += 1) {
            const eid: usize = expert_ids[e];
            const w_slice = experts_q4[eid * expert_bytes ..][0..expert_bytes];
            const y_slice = y[e * rpe ..][0..rpe];
            q4GemvRows(w_slice, x, y_slice, 0, rows_per_expert, k, num_threads);
        }
        return;
    }

    const expert_workers: usize = @min(requested, @as(usize, expert_count));
    const inner_threads: u32 = @intCast(@max(@as(usize, 1), requested / expert_workers));

    const ExpertWorker = struct {
        fn run(
            all_experts: []const u8,
            ids: []const u32,
            xv: []const f32,
            yv: []f32,
            eb: usize,
            ee: usize,
            rpe_u32: u32,
            ebytes: usize,
            ku32: u32,
            sub_thr: u32,
        ) void {
            const rpe_u: usize = rpe_u32;
            var idx = eb;
            while (idx < ee) : (idx += 1) {
                const eid: usize = ids[idx];
                const w_slice = all_experts[eid * ebytes ..][0..ebytes];
                const y_slice = yv[idx * rpe_u ..][0..rpe_u];
                q4GemvRows(w_slice, xv, y_slice, 0, rpe_u32, ku32, sub_thr);
            }
        }
    };

    var threads: [max_worker_threads - 1]std.Thread = undefined;
    var spawned: usize = 0;
    defer {
        for (threads[0..spawned]) |t| t.join();
    }

    const base_e = @as(usize, expert_count) / expert_workers;
    const extra_e = @as(usize, expert_count) % expert_workers;
    var cursor = e_start;
    const w0_end = cursor + base_e + @as(usize, if (0 < extra_e) 1 else 0);
    cursor = w0_end;

    var w: usize = 1;
    while (w < expert_workers) : (w += 1) {
        const w_len = base_e + @as(usize, if (w < extra_e) 1 else 0);
        const w_begin = cursor;
        const w_end = w_begin + w_len;
        cursor = w_end;
        if (w_begin >= w_end) continue;

        threads[spawned] = std.Thread.spawn(.{}, ExpertWorker.run, .{
            experts_q4,
            expert_ids,
            x,
            y,
            w_begin,
            w_end,
            rows_per_expert,
            expert_bytes,
            k,
            inner_threads,
        }) catch {
            ExpertWorker.run(experts_q4, expert_ids, x, y, w_begin, e_end, rows_per_expert, expert_bytes, k, inner_threads);
            break;
        };
        spawned += 1;
    }

    ExpertWorker.run(experts_q4, expert_ids, x, y, e_start, w0_end, rows_per_expert, expert_bytes, k, inner_threads);
}

/// Concurrent heterogeneous CPU+GPU work coordinator executing a `schedule.HeteroPlan`.
///
/// - When `plan.splitRows(total_work, align_work)` assigns `gpu_rows == 0` (`.cpu_only`),
///   invokes `cpu_fn(cpu_ctx, 0, cpu_rows)` directly on the calling thread (zero GPU
///   dispatch, zero thread-spawn overhead).
/// - When `cpu_rows == 0` (`.gpu_only`), invokes `try gpu_fn(gpu_ctx, 0, gpu_rows)` directly.
/// - When both halves are non-empty (`.hetero_split`), spawns a CPU coordinator thread to
///   run `cpu_fn(cpu_ctx, gpu_rows, cpu_rows)` in true hardware parallelism while the calling
///   thread runs `gpu_fn(gpu_ctx, 0, gpu_rows)`. `defer cpu_thread.join()` guarantees the
///   CPU worker always finishes and joins before returning even if `gpu_fn` fails.
///
/// Accepts `cpu_fn` returning either `void` or an error union (`!void`).
pub fn runHeteroSplit(
    comptime GpuCtx: type,
    plan: schedule.HeteroPlan,
    total_work: u32,
    align_work: u32,
    gpu_ctx: GpuCtx,
    comptime gpu_fn: fn (GpuCtx, u32, u32) anyerror!void,
    cpu_ctx: anytype,
    comptime cpu_fn: anytype,
) anyerror!void {
    if (total_work == 0) return;

    const CpuCtx = @TypeOf(cpu_ctx);
    const cpu_ret_is_error_union = comptime blk: {
        const fn_info = @typeInfo(@TypeOf(cpu_fn)).@"fn";
        const ret_t = fn_info.return_type orelse void;
        break :blk @typeInfo(ret_t) == .error_union;
    };

    const split = plan.splitRows(total_work, align_work);
    if (split.gpu_rows == 0) {
        if (comptime cpu_ret_is_error_union) {
            try cpu_fn(cpu_ctx, 0, split.cpu_rows);
        } else {
            cpu_fn(cpu_ctx, 0, split.cpu_rows);
        }
        return;
    }
    if (split.cpu_rows == 0) {
        try gpu_fn(gpu_ctx, 0, split.gpu_rows);
        return;
    }

    var cpu_err: ?anyerror = null;
    const Runner = struct {
        fn run(ctx: CpuCtx, start: u32, count: u32, err_out: *?anyerror) void {
            if (comptime cpu_ret_is_error_union) {
                cpu_fn(ctx, start, count) catch |e| {
                    err_out.* = e;
                };
            } else {
                cpu_fn(ctx, start, count);
            }
        }
    };

    if (std.Thread.spawn(.{}, Runner.run, .{ cpu_ctx, split.gpu_rows, split.cpu_rows, &cpu_err })) |cpu_thread| {
        // Guarantee CPU thread finishes before returning even if GPU fails, preventing UAF/leaks.
        defer cpu_thread.join();
        try gpu_fn(gpu_ctx, 0, split.gpu_rows);
    } else |_| {
        // Fallback when OS thread creation fails: execute sequentially without losing work.
        try gpu_fn(gpu_ctx, 0, split.gpu_rows);
        Runner.run(cpu_ctx, split.gpu_rows, split.cpu_rows, &cpu_err);
    }

    if (cpu_err) |e| return e;
}
