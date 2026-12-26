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
/// L2-resident tile blocking for per-tile work-stealing microkernels (`gemmF16PkTile`,
/// `gemmF32Tile`): `84 * 128 * 4 = 43,008 B` plus `a_buf` (`84 * 4 = 336 B`) fits comfortably
/// inside 512 KiB Zen 3 L2 and matches the `64 x 128` GPU tile width in a single `jc` pass
/// (halving `a_buf` FP16->FP32 decode work vs `tile_gemm_nc = 64` and doubling `gemmTileK7`
/// inner loop trip count to 16 AVX2 vectors per `a0..a6` broadcast). `84 = 12 * 7` eliminates
/// scalar K-tail iterations on every full K-panel.
const tile_gemm_kc: usize = 84;
const tile_gemm_nc: usize = 128;
const max_worker_threads: usize = 64;

/// Exact Q4_0 block geometry matching Gemma-4 26B Q4_0 (`2B f16 scale + 16B packed nibbles`).
pub const q4_block_weights: u32 = 32;
pub const q4_block_bytes: u32 = 18;

/// Accumulation mode for SIMD GEMM output writeback (composable enum replacing booleans).
///
/// - `.overwrite`: zeroes target `C` tile on the first K-block before accumulating.
/// - `.add_residual`: accumulates directly onto pre-existing `C` values across all K-blocks,
///   fusing transformer residual additions (`o_proj`, `down_proj`) with zero extra memory pass.
pub const AccumMode = enum(u8) {
    overwrite,
    add_residual,
};

// --- Persistent Zero-munmap Worker Pool & Hetero Coordinator ---
//
// Why: Spawning/joining OS threads per GEMM calls `mmap`/`munmap` for each thread stack on
// Linux, which fires `mmu_notifier_invalidate_range_start` + CWSR wave preemption on AMD
// `/dev/kfd` GPUs and burns ~1 ms/call in kernel overhead. A persistent futex+short-spin
// pool cuts dispatch overhead to <2 us and performs ZERO `munmap()` while a KFD PASID is live.

const PoolTaskFn = *const fn (worker_id: usize, total_workers: usize, ctx: *const anyopaque) void;
const CoordTaskFn = *const fn (ctx: *const anyopaque) void;

/// Blocks the calling thread in the OS kernel while `val.raw == expected` (0% idle CPU).
///
/// Uses OS-native futex primitives with zero heap allocations:
/// - Linux: `FUTEX_WAIT_PRIVATE` (`linux.futex_4arg`).
/// - Darwin (macOS/iOS): `__ulock_wait2` (macOS 11+) / `__ulock_wait` (`UL_COMPARE_AND_WAIT`).
/// - Windows: `ntdll.RtlWaitOnAddress`.
/// - FreeBSD / OpenBSD: `_umtx_op(WAIT_UINT_PRIVATE)` / `futex(WAIT | PRIVATE)`.
/// Spurious wakeups and signal interrupts are safe because callers always re-check
/// `val.load(.acquire)` in a loop (wrapping `u32` generation comparisons use `!=`).
inline fn futexWait(val: *const std.atomic.Value(u32), expected: u32) void {
    switch (comptime builtin.os.tag) {
        .linux => {
            _ = std.os.linux.futex_4arg(
                &val.raw,
                .{ .cmd = .WAIT, .private = true },
                expected,
                null,
            );
        },
        .driverkit, .ios, .maccatalyst, .macos, .tvos, .visionos, .watchos => {
            const c = std.c;
            const flags: c.UL = .{
                .op = .COMPARE_AND_WAIT,
                .NO_ERRNO = true,
            };
            const supports_wait2 = comptime builtin.os.version_range.semver.min.major >= 11;
            if (comptime supports_wait2) {
                _ = c.__ulock_wait2(flags, &val.raw, expected, 0, 0);
            } else {
                _ = c.__ulock_wait(flags, &val.raw, expected, 0);
            }
        },
        .windows => {
            var cmp: u32 = expected;
            _ = std.os.windows.ntdll.RtlWaitOnAddress(&val.raw, &cmp, @sizeOf(u32), null);
        },
        .freebsd => {
            const flags = @backingInt(std.c.UMTX_OP.WAIT_UINT_PRIVATE);
            _ = std.c._umtx_op(@intFromPtr(&val.raw), flags, @as(c_ulong, expected), 0, 0);
        },
        .openbsd => {
            _ = std.c.futex(
                @constCast(&val.raw),
                std.c.FUTEX.WAIT | std.c.FUTEX.PRIVATE_FLAG,
                @as(c_int, @bitCast(expected)),
                null,
                null,
            );
        },
        else => {
            std.Thread.yield() catch {};
        },
    }
}

/// Wakes up to `count` threads sleeping in `futexWait(val, ...)`.
///
/// Mirrors `futexWait`'s OS-native futex backend with zero heap allocations. On Darwin,
/// retries `__ulock_wake` on `.INTR`/`.CANCELED` per libSystem convention so wakes are
/// never dropped by asynchronous signals.
inline fn futexWake(val: *const std.atomic.Value(u32), count: u32) void {
    switch (comptime builtin.os.tag) {
        .linux => {
            _ = std.os.linux.futex_3arg(
                &val.raw,
                .{ .cmd = .WAKE, .private = true },
                @min(count, std.math.maxInt(i32)),
            );
        },
        .driverkit, .ios, .maccatalyst, .macos, .tvos, .visionos, .watchos => {
            const c = std.c;
            const flags: c.UL = .{
                .op = .COMPARE_AND_WAIT,
                .NO_ERRNO = true,
                .WAKE_ALL = count > 1,
            };
            while (true) {
                const status = c.__ulock_wake(flags, &val.raw, 0);
                if (status >= 0) return;
                switch (@as(c.E, @fromBackingInt(@intCast(-status)))) {
                    .INTR, .CANCELED => continue,
                    else => return,
                }
            }
        },
        .windows => {
            if (count > 1) {
                std.os.windows.ntdll.RtlWakeAddressAll(&val.raw);
            } else {
                std.os.windows.ntdll.RtlWakeAddressSingle(&val.raw);
            }
        },
        .freebsd => {
            _ = std.c._umtx_op(
                @intFromPtr(&val.raw),
                @backingInt(std.c.UMTX_OP.WAKE_PRIVATE),
                @as(c_ulong, @min(count, std.math.maxInt(c_int))),
                0,
                0,
            );
        },
        .openbsd => {
            _ = std.c.futex(
                @constCast(&val.raw),
                std.c.FUTEX.WAKE | std.c.FUTEX.PRIVATE_FLAG,
                @min(count, std.math.maxInt(c_int)),
                null,
                null,
            );
        },
        else => {},
    }
}

/// Cache-line-padded per-worker wakeup counter eliminating false sharing across workers
/// and ensuring idle workers beyond `active_workers` remain asleep (zero spurious wakeups
/// or wasted APU PPT power). Each worker checks `slot.go != local_go` (wrapping `u32`
/// safe across 2^32 dispatches).
const WorkerSlot = struct {
    go: std.atomic.Value(u32) align(64) = .init(0),
};

/// Persistent zero-`munmap` CPU worker pool for cache-blocked SIMD GEMM and Q4_0 GEMV.
///
/// Concurrency & memory-ordering invariants:
/// - Lock ordering: whenever both locks are held (`warmThreadPool`, `shutdownThreadPool`),
///   always acquire `g_coord.lock` strictly BEFORE `g_pool.lock` to prevent AB-BA deadlocks.
/// - Publication: `dispatch` holds `lock`, writes read-mostly task fields (`active_workers`,
///   `task_fn`, `task_ctx`) and resets `done_count = 0`, then releases `slots[i].go` with
///   `.release` ordering for ONLY the `helpers = actual_workers - 1` participating workers.
/// - Completion: each woken worker acquires `slots[i].go` (`.acquire`), runs `task_fn`, and
///   atomically increments `done_count` (`.acq_rel`), isolated on its own 64-byte cache line
///   so completion increments never false-share with `task_fn`/`task_ctx` reads. `dispatch`
///   waits until `done_count.load(.acquire) >= helpers` before releasing `lock`, guaranteeing
///   every worker has finished reading stack-allocated task contexts before return.
const PersistentPool = struct {
    lock: std.atomic.Value(u32) = .init(0),
    shutdown: std.atomic.Value(u32) = .init(0),
    spawned: usize = 0,
    active_workers: u32 = 0,
    task_fn: ?PoolTaskFn = null,
    task_ctx: ?*const anyopaque = null,
    /// Isolated on its own cache line so worker `fetchAdd(1)` completions never bounce
    /// the cache line holding read-mostly `task_fn`/`task_ctx`/`active_workers`.
    done_count: std.atomic.Value(u32) align(64) = .init(0),
    slots: [max_worker_threads - 1]WorkerSlot = @splat(.{}),
    threads: [max_worker_threads - 1]std.Thread = undefined,

    /// Worker thread entry point for helper `wid` (`1 .. max_worker_threads - 1`).
    /// Spins briefly (~4000 pause iterations) to hide kernel futex latency between
    /// back-to-back transformer projections, then sleeps cleanly via `futexWait`.
    fn workerMain(self: *PersistentPool, wid: usize) void {
        const slot = &self.slots[wid - 1];
        var local_go: u32 = 0;
        while (true) {
            var cur_go = slot.go.load(.acquire);
            if (cur_go == local_go) {
                var spins: u32 = 0;
                while (spins < 4000) : (spins += 1) {
                    std.atomic.spinLoopHint();
                    cur_go = slot.go.load(.acquire);
                    if (cur_go != local_go) break;
                }
                while (cur_go == local_go) {
                    futexWait(&slot.go, local_go);
                    cur_go = slot.go.load(.acquire);
                }
            }
            local_go = cur_go;
            if (self.shutdown.load(.acquire) != 0) return;

            const w_total = self.active_workers;
            self.task_fn.?(wid, w_total, self.task_ctx.?);
            const prev = self.done_count.fetchAdd(1, .acq_rel);
            if (prev + 1 == w_total - 1) {
                futexWake(&self.done_count, 1);
            }
        }
    }

    /// Spawns helper threads up to `needed_helpers` (`<= max_worker_threads - 1`).
    /// Caller MUST hold `self.lock` with no task currently in flight.
    fn ensureSpawnedLocked(self: *PersistentPool, needed_helpers: usize) void {
        const target = @min(needed_helpers, max_worker_threads - 1);
        while (self.spawned < target) {
            const idx = self.spawned;
            self.slots[idx].go.store(0, .monotonic);
            self.threads[idx] = std.Thread.spawn(.{}, workerMain, .{ self, idx + 1 }) catch break;
            self.spawned += 1;
        }
    }

    /// Runs `task_fn(wid, actual_workers, ctx)` across `workers` threads (calling thread is
    /// `wid = 0`, persistent helpers are `1 .. actual_workers - 1`). If `self.lock` is already
    /// held (re-entrant/concurrent caller), executes all slices deterministically inline with
    /// zero OS thread spawns or deadlocks.
    fn dispatch(self: *PersistentPool, workers: usize, task_fn: PoolTaskFn, ctx: *const anyopaque) void {
        if (workers <= 1) {
            task_fn(0, 1, ctx);
            return;
        }
        if (self.lock.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) {
            // Re-entrant/concurrent caller: execute deterministically inline without blocking.
            var w: usize = 0;
            while (w < workers) : (w += 1) {
                task_fn(w, workers, ctx);
            }
            return;
        }
        defer self.lock.store(0, .release);

        self.ensureSpawnedLocked(workers - 1);
        const actual_workers = @min(workers, self.spawned + 1);
        if (actual_workers <= 1) {
            task_fn(0, 1, ctx);
            return;
        }

        const helpers = actual_workers - 1;
        self.active_workers = @intCast(actual_workers);
        self.task_fn = task_fn;
        self.task_ctx = ctx;
        self.done_count.store(0, .monotonic);

        // Wake ONLY the `helpers` participating workers; higher-indexed workers stay asleep.
        for (0..helpers) |i| {
            _ = self.slots[i].go.fetchAdd(1, .release);
            futexWake(&self.slots[i].go, 1);
        }

        task_fn(0, actual_workers, ctx);

        const expected: u32 = @intCast(helpers);
        while (true) {
            const done = self.done_count.load(.acquire);
            if (done >= expected) break;
            var spins: u32 = 0;
            while (spins < 4000) : (spins += 1) {
                std.atomic.spinLoopHint();
                if (self.done_count.load(.acquire) >= expected) break;
            }
            const cur_done = self.done_count.load(.acquire);
            if (cur_done >= expected) break;
            futexWait(&self.done_count, cur_done);
        }
    }

    /// Signals shutdown to all spawned worker threads, joins them, and resets pool state
    /// so subsequent `dispatch`/`warmThreadPool` calls can cleanly restart workers.
    fn shutdownAll(self: *PersistentPool) void {
        while (self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
        defer self.lock.store(0, .release);
        if (self.spawned == 0) return;
        self.shutdown.store(1, .release);
        for (0..self.spawned) |i| {
            _ = self.slots[i].go.fetchAdd(1, .release);
            futexWake(&self.slots[i].go, 1);
        }
        for (self.threads[0..self.spawned]) |t| t.join();
        self.spawned = 0;
        self.shutdown.store(0, .release);
    }
};

/// Dedicated persistent single-thread coordinator for `runHeteroSplit` so the CPU half
/// overlaps hardware GPU dispatch with <2 us wakeup and ZERO per-call `mmap`/`munmap`.
///
/// Kept strictly separate from `PersistentPool` so the CPU callback invoked on `coordMain`
/// can safely fan out onto `g_pool` without lock recursion. Publication uses `gen`
/// (wrapping `u32` inequality `!=`) with `.release`/`.acquire`, and completion uses
/// `done` (0 -> 1 `.release`/`.acquire`) waited via `defer waitDone()` even on GPU errors.
const HeteroCoordinator = struct {
    lock: std.atomic.Value(u32) = .init(0),
    gen: std.atomic.Value(u32) align(64) = .init(0),
    shutdown: std.atomic.Value(u32) = .init(0),
    done: std.atomic.Value(u32) align(64) = .init(1),
    spawned: bool = false,
    task_fn: ?CoordTaskFn = null,
    task_ctx: ?*const anyopaque = null,
    thread: std.Thread = undefined,

    /// Coordinator thread entry point waiting on `gen != local_gen` via short spin + `futexWait`.
    fn coordMain(self: *HeteroCoordinator, init_gen: u32) void {
        var local_gen: u32 = init_gen;
        while (true) {
            var cur_gen = self.gen.load(.acquire);
            if (cur_gen == local_gen) {
                var spins: u32 = 0;
                while (spins < 4000) : (spins += 1) {
                    std.atomic.spinLoopHint();
                    cur_gen = self.gen.load(.acquire);
                    if (cur_gen != local_gen) break;
                }
                while (cur_gen == local_gen) {
                    futexWait(&self.gen, local_gen);
                    cur_gen = self.gen.load(.acquire);
                }
            }
            local_gen = cur_gen;
            if (self.shutdown.load(.acquire) != 0) return;

            self.task_fn.?(self.task_ctx.?);
            self.done.store(1, .release);
            futexWake(&self.done, 1);
        }
    }

    /// Lazily spawns the persistent coordinator thread. Caller MUST hold `self.lock`.
    fn ensureSpawnedLocked(self: *HeteroCoordinator) bool {
        if (self.spawned) return true;
        const cur_gen = self.gen.load(.monotonic);
        self.thread = std.Thread.spawn(.{}, coordMain, .{ self, cur_gen }) catch return false;
        self.spawned = true;
        return true;
    }

    /// Blocks until the active coordinator task sets `done = 1` (`.acquire`), ensuring
    /// caller-owned stack contexts outlive the coordinator even when `gpu_fn` fails.
    fn waitDone(self: *HeteroCoordinator) void {
        while (self.done.load(.acquire) == 0) {
            var spins: u32 = 0;
            while (spins < 4000) : (spins += 1) {
                std.atomic.spinLoopHint();
                if (self.done.load(.acquire) != 0) return;
            }
            if (self.done.load(.acquire) != 0) return;
            futexWait(&self.done, 0);
        }
    }

    /// Signals shutdown to the coordinator thread, joins it, and resets state for clean reuse.
    fn shutdownCoord(self: *HeteroCoordinator) void {
        while (self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
        defer self.lock.store(0, .release);
        if (!self.spawned) return;
        self.shutdown.store(1, .release);
        _ = self.gen.fetchAdd(1, .release);
        futexWake(&self.gen, 1);
        self.thread.join();
        self.spawned = false;
        self.shutdown.store(0, .release);
    }
};

var g_pool: PersistentPool = .{};
var g_coord: HeteroCoordinator = .{};

/// Pre-spawns the persistent CPU worker pool and hetero coordinator thread up to
/// `num_threads` so subsequent GPU-concurrent calls perform ZERO `clone`/`mmap`/`munmap`
/// syscalls while an AMD `/dev/kfd` PASID compute queue is live.
///
/// Spin-acquires `g_coord.lock` then `g_pool.lock` (matching `shutdownThreadPool` lock
/// ordering) so concurrent callers never silently skip warming.
pub fn warmThreadPool(num_threads: u32) void {
    const requested: usize = if (num_threads == 0) 1 else @min(@as(usize, num_threads), max_worker_threads);
    while (g_coord.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
    defer g_coord.lock.store(0, .release);
    _ = g_coord.ensureSpawnedLocked();

    if (requested > 1) {
        while (g_pool.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
        defer g_pool.lock.store(0, .release);
        g_pool.ensureSpawnedLocked(requested - 1);
    }
}

/// Cleanly joins all persistent CPU worker threads in canonical `g_coord -> g_pool` order.
/// Call strictly AFTER `KfdDevice.deinit()` so thread-stack `munmap()` never races with
/// an active `/dev/kfd` PASID.
pub fn shutdownThreadPool() void {
    g_coord.shutdownCoord();
    g_pool.shutdownAll();
}

/// Dispatches `[row_start .. row_start + row_count)` across up to `num_threads` workers
/// on the persistent zero-`munmap` `PersistentPool` (calling thread + helpers).
///
/// Why: Arbitrary custom heterogeneous CPU+GPU pipelines (image filters, cosine similarity,
/// 2D stencils, audio mel spectrograms) can reuse the exact same pre-warmed futex worker
/// pool as `gemmF32Rows`, guaranteeing zero OS thread spawn/`munmap` syscalls while a
/// `/dev/kfd` PASID is active. Re-entrant or contended calls fall back deterministically
/// to inline execution on the caller without deadlocking or spawning ephemeral threads.
pub fn parallelForRows(
    row_start: u32,
    row_count: u32,
    num_threads: u32,
    ctx: anytype,
    comptime body: fn (@TypeOf(ctx), u32, u32) void,
) void {
    if (row_count == 0) return;
    std.debug.assert(@as(u64, row_start) + @as(u64, row_count) <= std.math.maxInt(u32));
    const requested: usize = if (num_threads == 0) 1 else @min(@as(usize, num_threads), max_worker_threads);
    const workers: usize = @min(requested, @as(usize, row_count));
    if (workers <= 1) {
        body(ctx, row_start, row_count);
        return;
    }

    const Ctx = @TypeOf(ctx);
    const RowTask = struct {
        ctx: Ctx,
        row_start: u32,
        row_count: u32,

        fn run(wid: usize, total_w: usize, raw: *const anyopaque) void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const total: usize = self.row_count;
            const base = total / total_w;
            const extra = total % total_w;
            const local_off = wid * base + @min(wid, extra);
            const local_len = base + @as(usize, if (wid < extra) 1 else 0);
            if (local_len == 0) return;
            body(self.ctx, self.row_start + @as(u32, @intCast(local_off)), @as(u32, @intCast(local_len)));
        }
    };
    const task: RowTask = .{
        .ctx = ctx,
        .row_start = row_start,
        .row_count = row_count,
    };
    g_pool.dispatch(workers, RowTask.run, &task);
}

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

    const F32Task = struct {
        a: [*]const f32,
        b: [*]const f32,
        c: [*]f32,
        row_start: usize,
        row_count: usize,
        n: usize,
        k: usize,

        fn run(wid: usize, total_w: usize, raw: *const anyopaque) void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const base = self.row_count / total_w;
            const extra = self.row_count % total_w;
            const w_begin = self.row_start + wid * base + @min(wid, extra);
            const w_len = base + @as(usize, if (wid < extra) 1 else 0);
            gemmWorkerRange(self.a, self.b, self.c, w_begin, w_begin + w_len, self.n, self.k);
        }
    };
    const task: F32Task = .{
        .a = a.ptr,
        .b = b.ptr,
        .c = c.ptr,
        .row_start = row_start,
        .row_count = row_count,
        .n = nu,
        .k = ku,
    };
    g_pool.dispatch(workers, F32Task.run, &task);
}

/// Decodes IEEE-754 binary16 bits (little-endian `u16`) into `f32` without requiring
/// host F16C instructions, keeping FP16-weight GEMM and Q4_0 GEMV portable across
/// x86_64/ARM64 and ZestSSA-compiled with zero backend fallback.
///
/// Fast-paths normal exponents (`1..30`, >99.9% of neural weights) with a single
/// predicted check before handling zero, subnormals, and Inf/NaN bit-accurately.
inline fn f16BitsToF32(h: u16) f32 {
    const bits: u32 = h;
    const sign: u32 = (bits & 0x8000) << 16;
    const exp: u32 = (bits >> 10) & 0x1f;
    const mant: u32 = bits & 0x03ff;
    if (exp != 0 and exp != 31) {
        return @bitCast(sign | ((exp + 112) << 23) | (mant << 13));
    }
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        const sub_mag: f32 = @as(f32, @floatFromInt(mant)) * @as(f32, @bitCast(@as(u32, 0x3380_0000)));
        return @bitCast(sign | @as(u32, @bitCast(sub_mag)));
    }
    return @bitCast(sign | 0x7f80_0000 | (mant << 13));
}

/// Packs and transposes a `[nc x kc_len]` tile starting at `w_base = w_f16 + jc * k + kc`
/// into a contiguous L2-resident FP32 panel `pack_b[kc_len][nc]`.
///
/// Why: Converting FP16->FP32 once per `KC x NC` panel amortizes decode work across all
/// `M` rows and eliminates power-of-2 L1d aliasing, letting `gemmTileK7` execute the inner
/// FMA loop at full AVX2 `vfmadd132ps` / NEON `fmla` throughput with zero ZestSSA fallback.
/// Taking 5 register parameters avoids stack spills on x86_64 SysV ABI.
noinline fn packPanelF16Nt(
    pack_b: [*]f32,
    w_base: [*]const u16,
    nc: usize,
    kc_len: usize,
    k: usize,
) void {
    var j: usize = 0;
    while (j < nc) : (j += 1) {
        const w_row = w_base + j * k;
        var kk: usize = 0;
        while (kk + 4 <= kc_len) : (kk += 4) {
            pack_b[(kk + 0) * nc + j] = f16BitsToF32(w_row[kk + 0]);
            pack_b[(kk + 1) * nc + j] = f16BitsToF32(w_row[kk + 1]);
            pack_b[(kk + 2) * nc + j] = f16BitsToF32(w_row[kk + 2]);
            pack_b[(kk + 3) * nc + j] = f16BitsToF32(w_row[kk + 3]);
        }
        while (kk < kc_len) : (kk += 1) {
            pack_b[kk * nc + j] = f16BitsToF32(w_row[kk]);
        }
    }
}

/// Immutable job descriptor shared by reference across `gemmF16NtWorkerRect` threads.
/// Lifetime is strictly bounded by the enclosing synchronous dispatch call (`defer join`).
const F16NtJob = struct {
    a: [*]const f32,
    w_f16: [*]const u16,
    c: [*]f32,
    n_total: usize,
    k: usize,
    accum_mode: u8,
};

/// Single-worker cache-blocked transposed-FP16-weight GEMM computing output rectangle
/// `[row_begin .. row_end) x [col_begin .. col_end)` of `C[M x N]`.
///
/// Zeroes each output micro-strip immediately before `kc == 0` when `accum == .overwrite`
/// (keeping `c_row` L1d-hot) and leaves pre-existing `C` intact when `accum == .add_residual`.
fn gemmF16NtWorkerRect(
    job: *const F16NtJob,
    row_begin: usize,
    row_end: usize,
    col_begin: usize,
    col_end: usize,
) void {
    if (row_begin >= row_end or col_begin >= col_end) return;
    const a = job.a;
    const w_f16 = job.w_f16;
    const c = job.c;
    const n = job.n_total;
    const k = job.k;
    const accum: AccumMode = @fromBackingInt(job.accum_mode);

    const col_len = col_end - col_begin;
    if (k == 0) {
        if (accum == .overwrite) {
            var r = row_begin;
            while (r < row_end) : (r += 1) {
                @memset((c + r * n + col_begin)[0..col_len], 0.0);
            }
        }
        return;
    }

    var pack_b: [gemm_kc * gemm_nc]f32 align(16) = undefined;

    var jc: usize = col_begin;
    while (jc < col_end) : (jc += gemm_nc) {
        const nc = @min(gemm_nc, col_end - jc);
        var kc: usize = 0;
        while (kc < k) : (kc += gemm_kc) {
            const kc_len = @min(gemm_kc, k - kc);
            packPanelF16Nt(&pack_b, w_f16 + jc * k + kc, nc, kc_len, k);

            if (kc == 0 and accum == .overwrite) {
                var i = row_begin;
                while (i < row_end) : (i += 1) {
                    const c_tile = c + i * n + jc;
                    @memset(c_tile[0..nc], 0.0);
                    gemmTileK7(c_tile, &pack_b, a + i * k + kc, nc, nc, kc_len);
                }
            } else {
                var i = row_begin;
                while (i < row_end) : (i += 1) {
                    gemmTileK7(c + i * n + jc, &pack_b, a + i * k + kc, nc, nc, kc_len);
                }
            }
        }
    }
}

/// Dispatches `[row_start .. row_start + row_count) x [col_start .. col_start + col_count)`
/// across up to `num_threads` with zero heap allocations.
///
/// Chooses cache-line-aligned (16-float / 64-byte) N-column partitioning whenever `col_count`
/// is wide enough (`col_count >= requested * 64` or `row_count < requested * 4 and col_count >= 64`)
/// so every FP16 weight is read & decoded only once across all threads and small-batch LLM
/// prefill (`m_count = 16..64`) still achieves 100% 8/16-thread saturation with zero false
/// sharing; falls back to M-row partitioning on narrow-N shapes.
fn gemmF16WeightNtRectDispatch(
    job: *const F16NtJob,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    num_threads: u32,
) void {
    const row_end = row_start + row_count;
    const col_end = col_start + col_count;
    const requested: usize = if (num_threads == 0) 1 else @min(@as(usize, num_threads), max_worker_threads);
    if (requested <= 1 or (row_count <= 4 and col_count < 64)) {
        gemmF16NtWorkerRect(job, row_start, row_end, col_start, col_end);
        return;
    }

    const use_col_parallel = (col_count >= 64) and ((row_count < requested * 4) or (col_count >= requested * 64));

    if (use_col_parallel) {
        const cl_blocks: usize = (col_count + 15) / 16;
        const workers: usize = @min(requested, cl_blocks);
        if (workers <= 1) {
            gemmF16NtWorkerRect(job, row_start, row_end, col_start, col_end);
            return;
        }
        const ColTask = struct {
            job: *const F16NtJob,
            row_start: usize,
            row_end: usize,
            col_start: usize,
            col_end: usize,
            cl_blocks: usize,

            fn run(wid: usize, total_w: usize, raw: *const anyopaque) void {
                const self: *const @This() = @ptrCast(@alignCast(raw));
                const base = self.cl_blocks / total_w;
                const extra = self.cl_blocks % total_w;
                const blk_begin = wid * base + @min(wid, extra);
                const blk_len = base + @as(usize, if (wid < extra) 1 else 0);
                const c0 = @min(self.col_end, self.col_start + blk_begin * 16);
                const c1 = @min(self.col_end, self.col_start + (blk_begin + blk_len) * 16);
                gemmF16NtWorkerRect(self.job, self.row_start, self.row_end, c0, c1);
            }
        };
        const task: ColTask = .{
            .job = job,
            .row_start = row_start,
            .row_end = row_end,
            .col_start = col_start,
            .col_end = col_end,
            .cl_blocks = cl_blocks,
        };
        g_pool.dispatch(workers, ColTask.run, &task);
        return;
    }

    const workers: usize = if (row_count <= 4) 1 else @min(requested, row_count);
    if (workers <= 1) {
        gemmF16NtWorkerRect(job, row_start, row_end, col_start, col_end);
        return;
    }

    const RowTask = struct {
        job: *const F16NtJob,
        row_start: usize,
        row_count: usize,
        col_start: usize,
        col_end: usize,

        fn run(wid: usize, total_w: usize, raw: *const anyopaque) void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const base = self.row_count / total_w;
            const extra = self.row_count % total_w;
            const r0 = self.row_start + wid * base + @min(wid, extra);
            const r_len = base + @as(usize, if (wid < extra) 1 else 0);
            gemmF16NtWorkerRect(self.job, r0, r0 + r_len, self.col_start, self.col_end);
        }
    };
    const task: RowTask = .{
        .job = job,
        .row_start = row_start,
        .row_count = row_count,
        .col_start = col_start,
        .col_end = col_end,
    };
    g_pool.dispatch(workers, RowTask.run, &task);
}

/// Computes rows `[m_start .. m_start + m_count)` of transposed-FP16-weight GEMM
/// `C[M x N] = A_f32[M x K] * W_f16[N x K]^T` (`overwrite`) or `+=` (`add_residual`)
/// using L2-panel-amortized FP16->FP32 decode + 7-way K-unrolled SIMD FMA (`gemmTileK7`).
///
/// Leaves all rows of `C` outside `[m_start .. m_start + m_count)` untouched, parallelizes
/// across cache-line-aligned `N`-tiles when `m_count < num_threads * 4` or `n` is wide
/// (keeping all 8–16 threads saturated even on small prefill batches), and performs zero
/// heap allocations.
pub fn gemmF16WeightNtRows(
    a: []const f32,
    w_f16: []const u16,
    c: []f32,
    m_start: u32,
    m_count: u32,
    n: u32,
    k: u32,
    num_threads: u32,
    accum: AccumMode,
) void {
    if (m_count == 0 or n == 0) return;

    const row_start: usize = m_start;
    const row_count: usize = m_count;
    const row_end: usize = row_start + row_count;
    const nu: usize = n;
    const ku: usize = k;

    std.debug.assert(a.len >= row_end * ku);
    std.debug.assert(w_f16.len >= nu * ku);
    std.debug.assert(c.len >= row_end * nu);

    const job: F16NtJob = .{
        .a = a.ptr,
        .w_f16 = w_f16.ptr,
        .c = c.ptr,
        .n_total = nu,
        .k = ku,
        .accum_mode = @backingInt(accum),
    };
    gemmF16WeightNtRectDispatch(&job, row_start, row_count, 0, nu, num_threads);
}

/// Computes columns `[n_start .. n_start + n_count)` of transposed-FP16-weight GEMM
/// `C[M x N_total] = A_f32[M x K] * W_f16[N_total x K]^T` (`overwrite`) or `+=` (`add_residual`).
///
/// Leaves all columns outside `[n_start .. n_start + n_count)` untouched, letting GPU and CPU
/// split wide output projections along `N` while both engines reuse all `M` activation rows.
pub fn gemmF16WeightNtCols(
    a: []const f32,
    w_f16: []const u16,
    c: []f32,
    m: u32,
    n_start: u32,
    n_count: u32,
    n_total: u32,
    k: u32,
    num_threads: u32,
    accum: AccumMode,
) void {
    if (m == 0 or n_count == 0) return;

    const mu: usize = m;
    const col_start: usize = n_start;
    const col_count: usize = n_count;
    const col_end: usize = col_start + col_count;
    const nu: usize = n_total;
    const ku: usize = k;

    std.debug.assert(col_end <= nu);
    std.debug.assert(a.len >= mu * ku);
    std.debug.assert(w_f16.len >= col_end * ku);
    std.debug.assert(c.len >= mu * nu);

    const job: F16NtJob = .{
        .a = a.ptr,
        .w_f16 = w_f16.ptr,
        .c = c.ptr,
        .n_total = nu,
        .k = ku,
        .accum_mode = @backingInt(accum),
    };
    gemmF16WeightNtRectDispatch(&job, 0, mu, col_start, col_count, num_threads);
}

/// Converts a normal IEEE-754 binary16 value (`exp` in `1..30`, pre-verified by caller)
/// directly to `f32` with zero branches.
inline fn f16NormalFast(h: u32) f32 {
    return @bitCast(((h & 0x8000) << 16) | (((h & 0x7fff) << 13) +% (112 << 23)));
}

/// SWAR zero-branch check returning `true` iff both 16-bit halves of a packed 2xFP16
/// `u32` word are normal IEEE-754 binary16 values (`exp` in `1..30`).
///
/// Proof: for `e = p & 0x7c00_7c00`, each half's bit 15 is 0 before arithmetic.
/// - `e == 0` sets bit 15 via underflow in `e -% 0x0400_0400` (if in the low half, the
///   borrow into bit 16 still leaves bit 15 = 1 so the pair safely takes the exact path).
/// - `e == 0x7c00` sets bit 15 via `e +% 0x0400_0400 = 0x8000` (no carry into bit 16).
/// - `1 <= exp <= 30` keeps both `sub` in `0x0000..0x7400` and `add` in `0x0800..0x7c00`
///   with bit 15 = 0.
inline fn packedIsNormalPair(p: u32) bool {
    const e = p & 0x7c00_7c00;
    const sub = e -% 0x0400_0400;
    const add = e +% 0x0400_0400;
    return ((sub | add) & 0x8000_8000) == 0;
}

/// Unpacks a `[kc_len x nc]` panel from row-major packed-2xFP16 matrix `b_row_base`
/// (`(col, col + 1)` stored as `lo | (hi << 16)`) into contiguous L2-resident FP32 panel
/// `pack_b[kc_len][nc]`.
///
/// Why: Decoding packed `u32` pairs once per `(jc, kc)` panel amortizes FP16->FP32 conversion
/// across all `tile_m` rows of the tile and removes power-of-2 L1d cache-set aliasing so
/// `gemmTileK7` executes at full AVX2 `vfmadd132ps` / NEON `fmla` throughput with zero
/// ZestSSA fallback. Passing `b_row_base = b_pk + kc * n_pairs` keeps the parameter count
/// at exactly 6 integer/pointer arguments (all in registers on x86_64 SysV ABI).
/// The 2-pair SWAR fast path cuts panel-decode time ~33% vs per-element branching while
/// remaining bit-exact for all `2^32` packed inputs (falling back to `f16BitsToF32` on any
/// zero, subnormal, Inf, or NaN lane).
noinline fn packPanelF16PkNn(
    pack_b: [*]f32,
    b_row_base: [*]const u32,
    n_pairs: usize,
    jc: usize,
    nc: usize,
    kc_len: usize,
) void {
    if ((jc & 1) == 0 and (nc & 1) == 0) {
        const pair_start: usize = jc >> 1;
        const pair_count: usize = nc >> 1;
        var kk: usize = 0;
        while (kk < kc_len) : (kk += 1) {
            const src = b_row_base + kk * n_pairs + pair_start;
            const dst = pack_b + kk * nc;
            var jp: usize = 0;
            while (jp + 2 <= pair_count) : (jp += 2) {
                const p0 = src[jp + 0];
                const p1 = src[jp + 1];
                const lo0 = p0 & 0xffff;
                const hi0 = p0 >> 16;
                const lo1 = p1 & 0xffff;
                const hi1 = p1 >> 16;
                if (packedIsNormalPair(p0) and packedIsNormalPair(p1)) {
                    dst[jp * 2 + 0] = f16NormalFast(lo0);
                    dst[jp * 2 + 1] = f16NormalFast(hi0);
                    dst[jp * 2 + 2] = f16NormalFast(lo1);
                    dst[jp * 2 + 3] = f16NormalFast(hi1);
                } else {
                    dst[jp * 2 + 0] = f16BitsToF32(@truncate(lo0));
                    dst[jp * 2 + 1] = f16BitsToF32(@truncate(hi0));
                    dst[jp * 2 + 2] = f16BitsToF32(@truncate(lo1));
                    dst[jp * 2 + 3] = f16BitsToF32(@truncate(hi1));
                }
            }
            if (jp < pair_count) {
                const p = src[jp];
                const lo = p & 0xffff;
                const hi = p >> 16;
                if (packedIsNormalPair(p)) {
                    dst[jp * 2 + 0] = f16NormalFast(lo);
                    dst[jp * 2 + 1] = f16NormalFast(hi);
                } else {
                    dst[jp * 2 + 0] = f16BitsToF32(@truncate(lo));
                    dst[jp * 2 + 1] = f16BitsToF32(@truncate(hi));
                }
            }
        }
        return;
    }

    // Scalar-edge path for odd `jc` or odd `nc`: handles leading high half, interior pairs,
    // and trailing low half without out-of-bounds packed-word reads.
    var kk: usize = 0;
    while (kk < kc_len) : (kk += 1) {
        const src_row = b_row_base + kk * n_pairs;
        const dst = pack_b + kk * nc;
        var col: usize = jc;
        var j: usize = 0;
        if ((col & 1) != 0 and j < nc) {
            const p = src_row[col >> 1];
            dst[j] = f16BitsToF32(@truncate(p >> 16));
            col += 1;
            j += 1;
        }
        while (j + 2 <= nc) : (j += 2) {
            const p = src_row[col >> 1];
            dst[j] = f16BitsToF32(@truncate(p));
            dst[j + 1] = f16BitsToF32(@truncate(p >> 16));
            col += 2;
        }
        if (j < nc) {
            const p = src_row[col >> 1];
            dst[j] = f16BitsToF32(@truncate(p));
        }
    }
}

/// Computes clamped output tile `[tile_row .. min(tile_row + tile_m, m)) x`
/// `[tile_col .. min(tile_col + tile_n, n))` of `C_f32[m, n] = A_f16[m, k] * B_f16_pk[k, n]`
/// where each `u32` of `b_pk[k, n/2]` packs `(col, col + 1)` as `lo | (hi << 16)`.
///
/// Designed for coherent UMA CPU+GPU work-stealing: zero heap allocations, L2-resident
/// `pack_b[84 * 128]` + `a_buf[84]` stack buffers (`43,344 B`), SWAR 4-wide row decode,
/// and `gemmTileK7` inner FMA loop compiled with zero ZestSSA backend fallback. Leaves all
/// elements outside the clamped tile untouched; zeroes the tile when `k == 0`.
pub fn gemmF16PkTile(
    a_f16: []const u16,
    b_pk: []const u32,
    c: []f32,
    m: u32,
    n: u32,
    k: u32,
    tile_row: u32,
    tile_col: u32,
    tile_m: u32,
    tile_n: u32,
) void {
    std.debug.assert((n & 1) == 0);
    const nu: usize = n;
    const ku: usize = k;
    const n_pairs: usize = nu >> 1;
    std.debug.assert(@as(u64, a_f16.len) >= @as(u64, m) * @as(u64, k));
    std.debug.assert(@as(u64, b_pk.len) >= @as(u64, k) * @as(u64, n_pairs));
    std.debug.assert(@as(u64, c.len) >= @as(u64, m) * @as(u64, n));

    if (tile_row >= m or tile_col >= n or tile_m == 0 or tile_n == 0) return;

    const r_begin: usize = tile_row;
    const c_begin: usize = tile_col;
    const r_end: usize = r_begin + @as(usize, @min(tile_m, m - tile_row));
    const c_end: usize = c_begin + @as(usize, @min(tile_n, n - tile_col));

    if (ku == 0) {
        const c_len = c_end - c_begin;
        var r = r_begin;
        while (r < r_end) : (r += 1) {
            @memset(c[r * nu + c_begin ..][0..c_len], 0.0);
        }
        return;
    }

    var pack_b: [tile_gemm_kc * tile_gemm_nc]f32 align(16) = undefined;
    var a_buf: [tile_gemm_kc]f32 align(16) = undefined;

    var jc: usize = c_begin;
    while (jc < c_end) : (jc += tile_gemm_nc) {
        const nc = @min(tile_gemm_nc, c_end - jc);
        var kc: usize = 0;
        while (kc < ku) : (kc += tile_gemm_kc) {
            const kc_len = @min(tile_gemm_kc, ku - kc);
            packPanelF16PkNn(&pack_b, b_pk.ptr + kc * n_pairs, n_pairs, jc, nc, kc_len);

            var i = r_begin;
            while (i < r_end) : (i += 1) {
                const a_src = a_f16.ptr + i * ku + kc;
                var kk: usize = 0;
                while (kk + 4 <= kc_len) : (kk += 4) {
                    const h0: u32 = a_src[kk + 0];
                    const h1: u32 = a_src[kk + 1];
                    const h2: u32 = a_src[kk + 2];
                    const h3: u32 = a_src[kk + 3];
                    const pair0 = h0 | (h1 << 16);
                    const pair1 = h2 | (h3 << 16);
                    if (packedIsNormalPair(pair0) and packedIsNormalPair(pair1)) {
                        a_buf[kk + 0] = f16NormalFast(h0);
                        a_buf[kk + 1] = f16NormalFast(h1);
                        a_buf[kk + 2] = f16NormalFast(h2);
                        a_buf[kk + 3] = f16NormalFast(h3);
                    } else {
                        a_buf[kk + 0] = f16BitsToF32(@truncate(h0));
                        a_buf[kk + 1] = f16BitsToF32(@truncate(h1));
                        a_buf[kk + 2] = f16BitsToF32(@truncate(h2));
                        a_buf[kk + 3] = f16BitsToF32(@truncate(h3));
                    }
                }
                while (kk < kc_len) : (kk += 1) {
                    a_buf[kk] = f16BitsToF32(a_src[kk]);
                }

                const c_tile = c.ptr + i * nu + jc;
                if (kc == 0) {
                    @memset(c_tile[0..nc], 0.0);
                }
                gemmTileK7(c_tile, &pack_b, &a_buf, nc, nc, kc_len);
            }
        }
    }
}

/// Multi-threaded packed-2xFP16 GEMM computing rows `[m_start .. m_start + m_count)` of
/// `C_f32[m, n] = A_f16[m, k] * B_f16_pk[k, n]` via `g_pool.dispatch` and `gemmF16PkTile`.
///
/// Serves as the apples-to-apples CPU-solo baseline against Vega 8 `v_pk_fma_f16` and
/// coherent UMA work-stealing. Partitions across rows when `row_count >= workers`, or
/// across cache-line-aligned 64-column panels on very shallow-`M` shapes. Leaves all rows
/// outside `[m_start .. m_start + m_count)` untouched and performs zero heap allocations.
pub fn gemmF16PkRows(
    a_f16: []const u16,
    b_pk: []const u32,
    c: []f32,
    m_start: u32,
    m_count: u32,
    n: u32,
    k: u32,
    num_threads: u32,
) void {
    if (m_count == 0 or n == 0) return;
    std.debug.assert((n & 1) == 0);

    const row_start: usize = m_start;
    const row_count: usize = m_count;
    const row_end_u64: u64 = @as(u64, m_start) + @as(u64, m_count);
    const nu: usize = n;
    const n_pairs: usize = nu >> 1;

    std.debug.assert(row_end_u64 <= std.math.maxInt(u32));
    std.debug.assert(@as(u64, a_f16.len) >= row_end_u64 * @as(u64, k));
    std.debug.assert(@as(u64, b_pk.len) >= @as(u64, k) * @as(u64, n_pairs));
    std.debug.assert(@as(u64, c.len) >= row_end_u64 * @as(u64, n));

    const m_total: u32 = @intCast(row_end_u64);
    const requested: usize = if (num_threads == 0) 1 else @min(@as(usize, num_threads), max_worker_threads);
    if (requested <= 1 or (row_count <= 4 and nu < 64)) {
        gemmF16PkTile(a_f16, b_pk, c, m_total, n, k, m_start, 0, m_count, n);
        return;
    }

    const use_row_split = row_count >= requested;
    if (use_row_split) {
        const RowTask = struct {
            a_f16: []const u16,
            b_pk: []const u32,
            c: []f32,
            m_total: u32,
            n: u32,
            k: u32,
            row_start: usize,
            row_count: usize,

            fn run(wid: usize, total_w: usize, raw: *const anyopaque) void {
                const self: *const @This() = @ptrCast(@alignCast(raw));
                const base = self.row_count / total_w;
                const extra = self.row_count % total_w;
                const r0 = self.row_start + wid * base + @min(wid, extra);
                const r_len = base + @as(usize, if (wid < extra) 1 else 0);
                if (r_len == 0) return;
                gemmF16PkTile(
                    self.a_f16,
                    self.b_pk,
                    self.c,
                    self.m_total,
                    self.n,
                    self.k,
                    @intCast(r0),
                    0,
                    @intCast(r_len),
                    self.n,
                );
            }
        };
        const task: RowTask = .{
            .a_f16 = a_f16,
            .b_pk = b_pk,
            .c = c,
            .m_total = m_total,
            .n = n,
            .k = k,
            .row_start = row_start,
            .row_count = row_count,
        };
        g_pool.dispatch(requested, RowTask.run, &task);
        return;
    }

    const col_blocks: usize = (nu - 1) / 64 + 1;
    const workers: usize = @min(requested, col_blocks);
    if (workers <= 1) {
        gemmF16PkTile(a_f16, b_pk, c, m_total, n, k, m_start, 0, m_count, n);
        return;
    }
    const ColTask = struct {
        a_f16: []const u16,
        b_pk: []const u32,
        c: []f32,
        m_total: u32,
        n: u32,
        k: u32,
        row_start: u32,
        row_count: u32,
        col_blocks: usize,

        fn run(wid: usize, total_w: usize, raw: *const anyopaque) void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const base = self.col_blocks / total_w;
            const extra = self.col_blocks % total_w;
            const blk0 = wid * base + @min(wid, extra);
            const blk_len = base + @as(usize, if (wid < extra) 1 else 0);
            if (blk_len == 0) return;
            const c0_usize: usize = blk0 * 64;
            const c_end_usize: usize = @min(@as(usize, self.n), (blk0 + blk_len) * 64);
            if (c0_usize >= c_end_usize) return;
            const c0: u32 = @intCast(c0_usize);
            const c_end: u32 = @intCast(c_end_usize);
            gemmF16PkTile(
                self.a_f16,
                self.b_pk,
                self.c,
                self.m_total,
                self.n,
                self.k,
                self.row_start,
                c0,
                self.row_count,
                c_end - c0,
            );
        }
    };
    const task: ColTask = .{
        .a_f16 = a_f16,
        .b_pk = b_pk,
        .c = c,
        .m_total = m_total,
        .n = n,
        .k = k,
        .row_start = m_start,
        .row_count = m_count,
        .col_blocks = col_blocks,
    };
    g_pool.dispatch(workers, ColTask.run, &task);
}

/// Computes clamped output tile `[tile_row .. min(tile_row + tile_m, m)) x`
/// `[tile_col .. min(tile_col + tile_n, n))` of FP32 `C[m, n] = A[m, k] * B[k, n]`.
///
/// Why: Replaces unpacked power-of-2-aliasing loops in FP32 work-stealing benchmarks with
/// the exact same L2-resident `pack_b[84 * 128]` + `gemmTileK7` AVX2/NEON microkernel used
/// by `gemmF32Rows` and `gemmF16PkTile` (zero heap allocations, zero ZestSSA fallback).
/// Leaves all elements outside the clamped tile untouched; zeroes the tile when `k == 0`.
pub fn gemmF32Tile(
    a: []const f32,
    b: []const f32,
    c: []f32,
    m: u32,
    n: u32,
    k: u32,
    tile_row: u32,
    tile_col: u32,
    tile_m: u32,
    tile_n: u32,
) void {
    const nu: usize = n;
    const ku: usize = k;
    std.debug.assert(@as(u64, a.len) >= @as(u64, m) * @as(u64, k));
    std.debug.assert(@as(u64, b.len) >= @as(u64, k) * @as(u64, n));
    std.debug.assert(@as(u64, c.len) >= @as(u64, m) * @as(u64, n));

    if (tile_row >= m or tile_col >= n or tile_m == 0 or tile_n == 0) return;

    const r_begin: usize = tile_row;
    const c_begin: usize = tile_col;
    const r_end: usize = r_begin + @as(usize, @min(tile_m, m - tile_row));
    const c_end: usize = c_begin + @as(usize, @min(tile_n, n - tile_col));

    if (ku == 0) {
        const c_len = c_end - c_begin;
        var r = r_begin;
        while (r < r_end) : (r += 1) {
            @memset(c[r * nu + c_begin ..][0..c_len], 0.0);
        }
        return;
    }

    var pack_b: [tile_gemm_kc * tile_gemm_nc]f32 align(16) = undefined;

    var jc: usize = c_begin;
    while (jc < c_end) : (jc += tile_gemm_nc) {
        const nc = @min(tile_gemm_nc, c_end - jc);
        var kc: usize = 0;
        while (kc < ku) : (kc += tile_gemm_kc) {
            const kc_len = @min(tile_gemm_kc, ku - kc);
            var kk: usize = 0;
            while (kk < kc_len) : (kk += 1) {
                @memcpy(pack_b[kk * nc ..][0..nc], (b.ptr + (kc + kk) * nu + jc)[0..nc]);
            }

            var i = r_begin;
            while (i < r_end) : (i += 1) {
                const c_tile = c.ptr + i * nu + jc;
                if (kc == 0) {
                    @memset(c_tile[0..nc], 0.0);
                }
                gemmTileK7(c_tile, &pack_b, a.ptr + i * ku + kc, nc, nc, kc_len);
            }
        }
    }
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

    const Q4Task = struct {
        w: [*]const u8,
        x: [*]const f32,
        y: [*]f32,
        r_start: usize,
        r_count: usize,
        k: usize,

        fn run(wid: usize, total_w: usize, raw: *const anyopaque) void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const base = self.r_count / total_w;
            const extra = self.r_count % total_w;
            const w_begin = self.r_start + wid * base + @min(wid, extra);
            const w_len = base + @as(usize, if (wid < extra) 1 else 0);
            q4GemvWorkerRange(self.w, self.x, self.y, w_begin, w_begin + w_len, self.k);
        }
    };
    const task: Q4Task = .{
        .w = weights_q4.ptr,
        .x = x.ptr,
        .y = y.ptr,
        .r_start = r_start,
        .r_count = r_count,
        .k = ku,
    };
    g_pool.dispatch(workers, Q4Task.run, &task);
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
    const CoordTask = struct {
        ctx: CpuCtx,
        start: u32,
        count: u32,
        err_out: *?anyerror,

        fn runErased(raw: *const anyopaque) void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            if (comptime cpu_ret_is_error_union) {
                cpu_fn(self.ctx, self.start, self.count) catch |e| {
                    self.err_out.* = e;
                };
            } else {
                cpu_fn(self.ctx, self.start, self.count);
            }
        }
    };
    const task: CoordTask = .{
        .ctx = cpu_ctx,
        .start = split.gpu_rows,
        .count = split.cpu_rows,
        .err_out = &cpu_err,
    };

    if (g_coord.lock.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        defer g_coord.lock.store(0, .release);
        if (g_coord.ensureSpawnedLocked()) {
            g_coord.task_fn = CoordTask.runErased;
            g_coord.task_ctx = &task;
            g_coord.done.store(0, .monotonic);
            _ = g_coord.gen.fetchAdd(1, .release);
            futexWake(&g_coord.gen, 1);

            // Guarantee CPU coordinator finishes before returning even if GPU fails, preventing UAF.
            defer g_coord.waitDone();
            try gpu_fn(gpu_ctx, 0, split.gpu_rows);
        } else {
            try gpu_fn(gpu_ctx, 0, split.gpu_rows);
            CoordTask.runErased(&task);
        }
    } else {
        // Contended or nested invocation: execute deterministically inline with ZERO ephemeral
        // OS thread spawn/join (preserving KFD PASID zero-munmap hygiene and preventing leaks).
        try gpu_fn(gpu_ctx, 0, split.gpu_rows);
        CoordTask.runErased(&task);
    }

    if (cpu_err) |e| return e;
}
