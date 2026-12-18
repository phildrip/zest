//! Audited Linux `io_uring` M:N micro-kernel for `std.zest.Uring`.
//!
//! Why: Isolates ONLY the irreducible unsafe primitives required for an M:N
//! fiber runtime on Linux — `contextSwitch` trampolines, page-backed `mmap`
//! fiber stack slabs, raw `io_uring` SQ/CQ ring operations, per-worker
//! `IORING_REGISTER_PBUF_RING` buffers, and lock-free work-stealing atomics —
//! while delegating all pure scheduler state machines, generational `FiberId`
//! handles, `IoReadyFifo` policy, `FutexBucketState`, `StackClass` selection,
//! and `ProvidedPacketHandle` accounting to the `-fzest`-verified Core `.zest`
//! module `uring_sched.zest`.
//!
//! Key safety & performance invariants:
//! - Out-of-band `FiberSlot` chunks: all fiber headers and freelist links live
//!   in stable 1024-slot chunks, NEVER inside fiber stack memory. Page 0 of
//!   every fiber stack stays untouched (0 RSS) unless real stack depth reaches it.
//! - Value-copied `SwitchAction`: stored directly on `Worker` and copied by
//!   value after `contextSwitch`, eliminating outgoing-stack UAFs by construction.
//! - Generational `FiberId` (`index: u20`, `gen: u12`) in work-stealing deques
//!   (4B vs 8B `*Fiber`) and `io_uring` `user_data` (rejecting stale cross-thread
//!   cancellations via generation check).
//! - Full `.seq_cst` Dekker parking protocol, `scheduleBatch(caller_busy)`,
//!   `threadEntry` `active_workers` happens-before gate, and `ring_enabled`
//!   shutdown synchronization.

const std = @import("../std.zig");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const Io = std.Io;
const linux = std.os.linux;
const posix = std.posix;
const IoUring = linux.IoUring;
const fd_t = linux.fd_t;

pub const sched = @import("uring_sched.zest");

comptime {
    if (builtin.os.tag == .linux) {
        assert(@sizeOf(usize) == 8);
    }
}

const idle_stack_size: usize = 256 * 1024;
const runq_len: u32 = 512;
const runq_mask: u32 = runq_len - 1;
const max_steal_batch: u32 = 32;
const poll_cadence_mask: u8 = 63;
const idle_spin_iters: u32 = 20;
const group_futex_shards: usize = 64;
const slots_per_chunk: u32 = 1024;
const chunk_shift: u5 = 10;
const chunk_mask: u32 = slots_per_chunk - 1;
const max_chunks: usize = 1024;
const pbuf_group_id: u16 = 0;

/// Non-yielding OS-level futex wait for short internal runtime critical sections
/// that may execute on `worker.idle_context` (where fiber yielding is illegal).
fn osFutexWait(ptr: *const u32, expected: u32) void {
    _ = linux.futex_4arg(ptr, .{ .cmd = .WAIT, .private = true }, expected, null);
}

fn osFutexWake(ptr: *const u32, max_waiters: u32) void {
    _ = linux.futex_3arg(ptr, .{ .cmd = .WAKE, .private = true }, max_waiters);
}

/// Compact adaptive-spin + Linux futex mutex safe to acquire from both fiber
/// contexts and `worker.idle_context`.
pub const OsMutex = struct {
    state: std.atomic.Value(u32) = .init(0),

    pub const init: OsMutex = .{ .state = .init(0) };

    pub fn lock(m: *OsMutex) void {
        if (m.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) {
            @branchHint(.likely);
            return;
        }
        for (0..64) |_| {
            std.atomic.spinLoopHint();
            if (m.state.load(.monotonic) == 0 and
                m.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null)
            {
                return;
            }
        }
        while (m.state.swap(2, .acquire) != 0) {
            osFutexWait(&m.state.raw, 2);
        }
    }

    pub fn unlock(m: *OsMutex) void {
        if (m.state.swap(0, .release) == 2) {
            osFutexWake(&m.state.raw, 1);
        }
    }
};

/// Cache-line-aligned generation counter shard for `Group` lock/unlock waits
/// (never waits on `Io.Group` memory directly, preventing UAF on group teardown).
const GroupFutexShard = struct {
    gen: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
};

/// Cache-line-aligned userspace futex wait shard pairing `OsMutex` with pure
/// Core `.zest` `sched.FutexBucketState` (`u32` `FiberId` links).
const FutexBucket = struct {
    mutex: OsMutex align(std.atomic.cache_line) = .init,
    state: sched.FutexBucketState = .{},
};

/// Out-of-band fiber slot stored in stable 1024-entry chunks (NEVER inside
/// fiber stack pages, keeping Page 0 of every stack completely untouched).
pub const FiberSlot = struct {
    context: Io.fiber.Context = undefined,
    stack_base: ?[*]align(std.heap.page_size_min) u8 = null,
    stack_size: usize = 0,
    has_guard_page: bool = false,
    cancel_status: std.atomic.Value(u32) = .init(sched.CancelStatusWord.unrequested),
    awaiter: std.atomic.Value(u32) = .init(sched.FiberId.invalid.toU32()),
    /// Atomic mirror of `meta.gen` updated with `.release` on alloc/free so
    /// cross-thread `.fiber_cancel` CQEs check generation without a data race.
    atomic_gen: std.atomic.Value(u32) = .init(1),
    /// Encoded `CqeUserdata.encodeMultishotRecv(rx_addr)` while this fiber is
    /// cancelably parked inside `RecvStream.nextRaw()` (`0` otherwise), so
    /// `requestCancel` / `.fiber_cancel` can cancel the armed multishot SQE
    /// purely by kernel `user_data` lookup without dereferencing stack memory.
    multishot_rx_ud: std.atomic.Value(u64) = .init(0),
    meta: sched.FiberSlotMeta = .{},

    /// Returns the exclusive upper byte address (`base + size`) of this fiber's
    /// usable stack.
    pub inline fn stackTop(self: *const FiberSlot) usize {
        return @intFromPtr(self.stack_base.?) + self.stack_size;
    }

    /// Computes the aligned result buffer pointer near `stackTop()` for future
    /// tasks so `await()` locates the result without extra per-slot pointers.
    pub inline fn resultPtr(self: *const FiberSlot, result_len: usize, result_align: Alignment) [*]u8 {
        const eff_align = result_align.max(.@"16");
        return @ptrFromInt(eff_align.backward(self.stackTop() - result_len));
    }
};

/// Two-level lock-free-readable `FiberSlot` table and page-backed `mmap` stack
/// slab pool partitioned by `sched.StackClass`.
///
/// Why: `chunks` pointers are written once with `.release` and never moved, so
/// any worker can resolve `slotPtr(idx)` in 2 loads with zero locks and zero
/// pointer invalidation while concurrent workers grow the slab.
pub const FiberSlab = struct {
    chunks: [max_chunks]std.atomic.Value(?*[slots_per_chunk]FiberSlot) = @splat(.init(null)),
    slab_mutex: OsMutex = .init,
    num_chunks: u32 = 0,
    /// Slot 0 is permanently reserved for the main fiber (`FiberId.main_id`).
    next_slot_idx: u32 = 1,
    /// Shared per-class out-of-band freelist heads (guarded by `slab_mutex`).
    shared_free: [sched.stack_class_count]u32 = @splat(sched.none_index),
    shared_free_count: [sched.stack_class_count]u32 = @splat(0),
    /// All anonymous `mmap` stack regions to `munmap` cleanly in `deinit()`.
    mmap_regions: std.ArrayListUnmanaged([]align(std.heap.page_size_min) u8) = .empty,
    guard_pages: bool = false,
    /// Diagnostics: total slots minted per `StackClass`.
    minted_per_class: [sched.stack_class_count]std.atomic.Value(u64) = @splat(.init(0)),

    pub fn init(self: *FiberSlab, alloc: Allocator, guard_pages: bool) !void {
        self.* = .{ .guard_pages = guard_pages };
        const chunk0 = try alloc.create([slots_per_chunk]FiberSlot);
        chunk0.* = @splat(.{});
        // Initialize slot 0 as the main fiber.
        chunk0[0].meta.gen = 1;
        chunk0[0].meta.state = .running;
        self.chunks[0].store(chunk0, .release);
        self.num_chunks = 1;
        self.next_slot_idx = 1;
    }

    pub fn deinit(self: *FiberSlab, alloc: Allocator) void {
        for (self.mmap_regions.items) |region| {
            posix.munmap(region);
        }
        self.mmap_regions.deinit(alloc);
        var i: u32 = 0;
        while (i < self.num_chunks) : (i += 1) {
            if (self.chunks[i].load(.acquire)) |chunk| {
                alloc.destroy(chunk);
                self.chunks[i].store(null, .release);
            }
        }
        self.* = undefined;
    }

    pub inline fn slotPtr(self: *const FiberSlab, idx: u32) *FiberSlot {
        const chunk_idx = idx >> chunk_shift;
        const sub_idx = idx & chunk_mask;
        const chunk = self.chunks[chunk_idx].load(.acquire).?;
        return &chunk[sub_idx];
    }

    /// Ensures `FiberSlot` chunks exist through `end_idx - 1` (caller holds `slab_mutex`).
    fn ensureChunksLocked(self: *FiberSlab, alloc: Allocator, end_idx: u32) !void {
        if (end_idx > sched.max_fiber_slots) return error.OutOfMemory;
        const need_chunks = (end_idx + slots_per_chunk - 1) >> chunk_shift;
        while (self.num_chunks < need_chunks) {
            const chunk = try alloc.create([slots_per_chunk]FiberSlot);
            chunk.* = @splat(.{});
            self.chunks[self.num_chunks].store(chunk, .release);
            self.num_chunks += 1;
        }
    }

    /// Cold path: refills `worker.local_free[class]` from `shared_free[class]`
    /// or mints a fresh page-backed `mmap` batch of stacks for `class`.
    /// NEVER writes to Page 0 of any stack!
    noinline fn allocSlotSlow(
        self: *FiberSlab,
        alloc: Allocator,
        local_fl: *sched.LocalFreelist,
        class: sched.StackClass,
    ) error{OutOfMemory}!u32 {
        @branchHint(.cold);
        const ci = class.asIndex();
        self.slab_mutex.lock();
        defer self.slab_mutex.unlock();

        // 1. Pop up to `local_free_spill_batch` slots from shared freelist first.
        if (self.shared_free[ci] != sched.none_index) {
            const first = self.shared_free[ci];
            const first_slot = self.slotPtr(first);
            var cur = first_slot.meta.free_next;
            first_slot.meta.free_next = sched.none_index;
            self.shared_free_count[ci] -= 1;

            var pulled: u16 = 0;
            while (cur != sched.none_index and pulled < sched.local_free_spill_batch - 1) : (pulled += 1) {
                const slot = self.slotPtr(cur);
                const next = slot.meta.free_next;
                _ = local_fl.push(cur, &slot.meta);
                self.shared_free_count[ci] -= 1;
                cur = next;
            }
            self.shared_free[ci] = cur;
            return first;
        }

        // 2. Mint a fresh page-backed mmap batch for `class`.
        const batch_n: u32 = class.batchCount();
        const start_idx = self.next_slot_idx;
        const end_idx = start_idx + batch_n;
        try self.ensureChunksLocked(alloc, end_idx);

        const page_size = std.heap.pageSize();
        // Debug builds omit frame optimization and stack-slot reuse, so unoptimized
        // runtime paths (`taskTrampoline` -> `afterSwitch` -> `trySpawnWorker` ->
        // `initRing` -> `io_uring_setup` / `Thread.spawn`) can exceed 8 KiB. Enforce
        // a 16 KiB floor in Debug only; Release modes preserve exact 4 / 8 / 16 / 64 KiB slabs.
        const debug_floor: usize = if (builtin.mode == .debug) 16 * 1024 else 0;
        const slab_bytes = std.mem.alignForward(usize, @max(class.slabBytes(), debug_floor), page_size);
        const stride = if (self.guard_pages) page_size + slab_bytes else slab_bytes;
        const total_bytes = @as(usize, batch_n) * stride;

        try self.mmap_regions.ensureUnusedCapacity(alloc, 1);
        const region = posix.mmap(
            null,
            total_bytes,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        ) catch return error.OutOfMemory;
        errdefer posix.munmap(region);

        if (self.guard_pages) {
            var i: u32 = 0;
            while (i < batch_n) : (i += 1) {
                const guard_ptr: [*]align(std.heap.page_size_min) u8 = @alignCast(region.ptr + @as(usize, i) * stride);
                if (linux.errno(linux.mprotect(guard_ptr, page_size, .{})) != .SUCCESS) {
                    return error.OutOfMemory;
                }
            }
        }

        self.mmap_regions.appendAssumeCapacity(region);
        self.next_slot_idx = end_idx;
        _ = self.minted_per_class[ci].fetchAdd(batch_n, .monotonic);

        // Assign stack slices out-of-band in `FiberSlot` without touching a single stack byte!
        var i: u32 = 0;
        while (i < batch_n) : (i += 1) {
            const idx = start_idx + i;
            const slot = self.slotPtr(idx);
            const raw_off = @as(usize, i) * stride + (if (self.guard_pages) page_size else 0);
            slot.stack_base = @alignCast(region.ptr + raw_off);
            slot.stack_size = slab_bytes;
            slot.has_guard_page = self.guard_pages;
            slot.meta.size_class = class;
            slot.meta.state = .free;
            slot.meta.gen = 1;
            slot.atomic_gen.store(1, .release);
            slot.meta.free_next = sched.none_index;
            slot.meta.queue_next = sched.none_index;
        }

        // Keep remaining `batch_n - 1` slots in the worker's local freelist (zero atomics later).
        var k: u32 = batch_n - 1;
        while (k >= 1) : (k -= 1) {
            const idx = start_idx + k;
            const slot = self.slotPtr(idx);
            if (local_fl.count < sched.max_local_free) {
                _ = local_fl.push(idx, &slot.meta);
            } else {
                slot.meta.free_next = self.shared_free[ci];
                self.shared_free[ci] = idx;
                self.shared_free_count[ci] += 1;
            }
        }
        return start_idx;
    }

    /// Cold path: spills `local_free_spill_batch` slots from `local_fl` into
    /// `shared_free[class]` in one lock acquisition.
    noinline fn spillLocalFree(
        self: *FiberSlab,
        local_fl: *sched.LocalFreelist,
        class: sched.StackClass,
    ) void {
        @branchHint(.cold);
        if (local_fl.head == sched.none_index) return;
        const head = local_fl.head;
        var tail = head;
        var count: u16 = 1;
        while (count < sched.local_free_spill_batch) : (count += 1) {
            const next = self.slotPtr(tail).meta.free_next;
            if (next == sched.none_index) break;
            tail = next;
        }
        const tail_slot = self.slotPtr(tail);
        local_fl.head = tail_slot.meta.free_next;
        local_fl.count -= count;

        const ci = class.asIndex();
        self.slab_mutex.lock();
        tail_slot.meta.free_next = self.shared_free[ci];
        self.shared_free[ci] = head;
        self.shared_free_count[ci] += count;
        self.slab_mutex.unlock();
    }
};

/// Per-worker `IORING_REGISTER_PBUF_RING` (`64 x 4096 B = 256 KiB`) supporting
/// Linux 6.12+ incremental consumption (`{ .inc = true }`), 5.19–6.11 whole-buffer
/// mode (`{ .inc = false }`), and pre-5.19 / disabled fallback (`fallback_recv`).
///
/// Cross-worker safety: `lease_state[bid]` atomically packs `{ leases: u16, sealed: u1 }`,
/// and cross-worker `release()` sets bit `bid` in `return_mask` (`u64`) locklessly so
/// only the owning worker ever touches `br.tail`.
pub const PbufRing = struct {
    mode: sched.PbufMode = .fallback_recv,
    br: ?*align(std.heap.page_size_min) linux.io_uring_buf_ring = null,
    backing: ?[]align(std.heap.page_size_min) u8 = null,
    heads: sched.PbufHeadTracker = .{},
    lease_state: [sched.pbuf_ring_entries]std.atomic.Value(u32) = @splat(.init(0)),
    return_mask: std.atomic.Value(u64) = .init(0),
    /// Owning-worker-local counters stored atomically (`.monotonic` load+store
    /// on x86_64 compiles to plain mov/add with zero `lock` prefix while keeping
    /// concurrent `stats()` reads 100% free of data-race UB).
    local_served: std.atomic.Value(u64) = .init(0),
    local_returned: std.atomic.Value(u64) = .init(0),
    /// Cross-worker return counter (only touched on the rare remote-worker release path).
    remote_returned: std.atomic.Value(u64) = .init(0),

    pub fn init(self: *PbufRing, ring_fd: fd_t, enable: bool, force_non_inc: bool) void {
        self.* = .{};
        if (!enable) return;

        const total_backing = @as(usize, sched.pbuf_ring_entries) * sched.pbuf_buf_size;
        const backing = posix.mmap(
            null,
            total_backing,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        ) catch return;

        const br_size = @as(usize, sched.pbuf_ring_entries) * @sizeOf(linux.io_uring_buf);
        const br_mmap = posix.mmap(
            null,
            br_size,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        ) catch {
            posix.munmap(backing);
            return;
        };

        const br: *align(std.heap.page_size_min) linux.io_uring_buf_ring = @ptrCast(br_mmap.ptr);
        var mode: sched.PbufMode = .fallback_recv;

        if (!force_non_inc) {
            var reg = std.mem.zeroInit(linux.io_uring_buf_reg, .{
                .ring_addr = @intFromPtr(br),
                .ring_entries = sched.pbuf_ring_entries,
                .bgid = pbuf_group_id,
                .flags = .{ .inc = true },
            });
            const r1 = linux.io_uring_register(ring_fd, .REGISTER_PBUF_RING, @as(*const anyopaque, @ptrCast(&reg)), 1);
            if (linux.errno(r1) == .SUCCESS) {
                mode = .incremental;
            } else if (linux.errno(r1) == .INVAL) {
                reg.flags.inc = false;
                const r2 = linux.io_uring_register(ring_fd, .REGISTER_PBUF_RING, @as(*const anyopaque, @ptrCast(&reg)), 1);
                if (linux.errno(r2) == .SUCCESS) {
                    mode = .non_incremental;
                }
            }
        } else {
            var reg = std.mem.zeroInit(linux.io_uring_buf_reg, .{
                .ring_addr = @intFromPtr(br),
                .ring_entries = sched.pbuf_ring_entries,
                .bgid = pbuf_group_id,
                .flags = .{ .inc = false },
            });
            const r2 = linux.io_uring_register(ring_fd, .REGISTER_PBUF_RING, @as(*const anyopaque, @ptrCast(&reg)), 1);
            if (linux.errno(r2) == .SUCCESS) {
                mode = .non_incremental;
            }
        }

        if (mode == .fallback_recv) {
            posix.munmap(br_mmap);
            posix.munmap(backing);
            return;
        }

        IoUring.buf_ring_init(br);
        const mask = IoUring.buf_ring_mask(sched.pbuf_ring_entries);
        var i: u16 = 0;
        while (i < sched.pbuf_ring_entries) : (i += 1) {
            const pos = @as(usize, i) * sched.pbuf_buf_size;
            IoUring.buf_ring_add(br, backing[pos .. pos + sched.pbuf_buf_size], i, mask, i);
        }
        IoUring.buf_ring_advance(br, sched.pbuf_ring_entries);

        self.mode = mode;
        self.br = br;
        self.backing = backing;
    }

    pub fn deinit(self: *PbufRing, ring_fd: fd_t) void {
        const returned = self.local_returned.load(.monotonic) + self.remote_returned.load(.acquire);
        assert(self.local_served.load(.monotonic) == returned);
        if (self.br) |br| {
            IoUring.free_buf_ring(ring_fd, br, sched.pbuf_ring_entries, pbuf_group_id);
            self.br = null;
        }
        if (self.backing) |backing| {
            posix.munmap(backing);
            self.backing = null;
        }
        self.mode = .fallback_recv;
    }

    pub inline fn sliceFor(self: *const PbufRing, bid: u16, offset: u16, len: u16) []const u8 {
        const backing = self.backing.?;
        const base = @as(usize, bid) * sched.pbuf_buf_size;
        return backing[base + offset .. base + offset + len];
    }

    /// Replenishes a single buffer `bid` back into this worker's `io_uring_buf_ring`.
    /// MUST ONLY be called on the worker thread that owns `self`.
    pub inline fn replenishLocal(self: *PbufRing, bid: u16) void {
        const br = self.br.?;
        const backing = self.backing.?;
        const pos = @as(usize, bid) * sched.pbuf_buf_size;
        const mask = IoUring.buf_ring_mask(sched.pbuf_ring_entries);
        IoUring.buf_ring_add(br, backing[pos .. pos + sched.pbuf_buf_size], bid, mask, 0);
        IoUring.buf_ring_advance(br, 1);
    }

    /// Drains any cross-worker returned buffers from `return_mask` back into `br`
    /// in a single batched `buf_ring_advance`. Zero atomics when `return_mask == 0`.
    pub inline fn drainReturns(self: *PbufRing) u16 {
        if (self.br == null) return 0;
        if (self.return_mask.load(.monotonic) == 0) return 0;
        return self.drainReturnsCold();
    }

    noinline fn drainReturnsCold(self: *PbufRing) u16 {
        @branchHint(.cold);
        const mask = self.return_mask.swap(0, .acquire);
        if (mask == 0) return 0;
        const br = self.br.?;
        const backing = self.backing.?;
        const ring_mask = IoUring.buf_ring_mask(sched.pbuf_ring_entries);
        var rem = mask;
        var count: u16 = 0;
        while (rem != 0) {
            const bid: u16 = @intCast(@ctz(rem));
            rem &= rem - 1;
            const pos = @as(usize, bid) * sched.pbuf_buf_size;
            IoUring.buf_ring_add(br, backing[pos .. pos + sched.pbuf_buf_size], bid, ring_mask, count);
            count += 1;
        }
        IoUring.buf_ring_advance(br, count);
        return count;
    }
};

/// Task entry header placed directly below the arguments/context at the top of
/// a fiber's usable stack (leaving Page 0 completely untouched).
pub const TaskHeader = struct {
    pub const Kind = enum(u8) {
        future,
        group,
        detached,
    };

    kernel: *Kernel,
    fiber_id: sched.FiberId,
    kind: Kind,
    group_token: usize,
    future_start: ?*const fn (context: *const anyopaque, result: *anyopaque) void,
    void_start: ?*const fn (context: *const anyopaque) void,
    result_ptr: [*]u8,
    ctx_ptr: [*]u8,
};

/// Per-OS-thread worker structure (cache-line-aligned to eliminate false sharing).
pub const Worker = struct {
    required_align: void align(std.atomic.cache_line) = {},
    index: u16 = 0,
    state: std.atomic.Value(u8) = .init(@backingInt(sched.WorkerState.uninitialized)),
    thread: std.Thread = undefined,
    idle_context: Io.fiber.Context = undefined,
    /// `FiberId.invalid` when executing on `idle_context`.
    current_fiber: sched.FiberId = .invalid,
    /// Value-copied post-switch action (eliminates outgoing-stack UAFs!).
    pending_action: sched.SwitchAction = .empty,

    /// Single-slot LIFO fast handoff storing a 32-bit `FiberId` (`0` = empty).
    runnext: std.atomic.Value(u32) = .init(0),
    /// Lock-free 512-slot FIFO work-stealing ring of 32-bit `FiberId`s (2 KiB vs 4 KiB).
    runq_head: std.atomic.Value(u32) = .init(0),
    runq_tail: std.atomic.Value(u32) = .init(0),
    runq: [runq_len]std.atomic.Value(u32) = @splat(.init(0)),

    /// Core-preferred zero-atomic bounded local I/O FIFO (`<= 32` CQEs).
    io_ready: sched.IoReadyFifo = .{},

    /// True only while entering / sleeping in `io_uring.submit_and_wait`.
    parked: std.atomic.Value(bool) = .init(false),
    /// True once `REGISTER_ENABLE_RINGS` + `PBUF_RING` init have completed.
    ring_enabled: std.atomic.Value(bool) = .init(false),
    needs_wakeup_submit: bool = false,
    /// Latched true when `.exit` CQE is observed (including inside `pollCqesSmall`)
    /// so `idle()` exits cleanly without dropping shutdown notifications.
    exit_requested: bool = false,
    local_ticks: u8 = 0,

    /// Per-`StackClass` thread-local out-of-band freelists (zero atomics on hot spawn/destroy).
    local_free: [sched.stack_class_count]sched.LocalFreelist = @splat(.{}),

    io_uring: IoUring = undefined,
    pbuf: PbufRing = .{},

    idle_search_index: u32 = 0,
    steal_ready_search_index: u32 = 0,

    pub threadlocal var tls_self: ?*Worker = null;

    /// `noinline` prevents the compiler from caching TLS across `contextSwitch`
    /// when a fiber migrates between OS worker threads!
    pub noinline fn current() *Worker {
        return tls_self.?;
    }

    pub fn pushLocal(self: *Worker, kernel: *Kernel, id: sched.FiberId) void {
        assert(id.isValid());
        const h = self.runq_head.load(.acquire);
        const t = self.runq_tail.load(.monotonic);
        if (t -% h < runq_len) {
            @branchHint(.likely);
            self.runq[t & runq_mask].store(id.toU32(), .unordered);
            // `.seq_cst` Dekker store pairing with `stealFrom` and `parked_threads.load(.seq_cst)`.
            self.runq_tail.store(t +% 1, .seq_cst);
            return;
        }
        self.pushLocalSlow(kernel, id);
    }

    noinline fn pushLocalSlow(self: *Worker, kernel: *Kernel, extra: sched.FiberId) void {
        @branchHint(.cold);
        var batch: [max_steal_batch]sched.FiberId = undefined;
        while (true) {
            const h = self.runq_head.load(.acquire);
            const t = self.runq_tail.load(.monotonic);
            const n = t -% h;
            if (n < runq_len) {
                self.runq[t & runq_mask].store(extra.toU32(), .unordered);
                self.runq_tail.store(t +% 1, .seq_cst);
                return;
            }
            const spill: u32 = @min(n / 2, max_steal_batch);
            for (0..spill) |i| {
                const raw = self.runq[(h +% @as(u32, @intCast(i))) & runq_mask].load(.unordered);
                batch[i] = sched.FiberId.fromU32(raw);
            }
            if (self.runq_head.cmpxchgStrong(h, h +% spill, .acq_rel, .monotonic) == null) {
                for (0..spill - 1) |i| {
                    kernel.slab.slotPtr(batch[i].index()).meta.queue_next = batch[i + 1].toU32();
                }
                kernel.slab.slotPtr(batch[spill - 1].index()).meta.queue_next = extra.toU32();
                kernel.slab.slotPtr(extra.index()).meta.queue_next = sched.none_index;
                kernel.pushGlobalBatch(batch[0], extra, spill + 1);
                return;
            }
        }
    }

    pub fn popLocal(self: *Worker) ?sched.FiberId {
        while (true) {
            const h = self.runq_head.load(.acquire);
            const t = self.runq_tail.load(.monotonic);
            if (h == t) return null;
            const raw = self.runq[h & runq_mask].load(.unordered);
            if (self.runq_head.cmpxchgWeak(h, h +% 1, .acq_rel, .monotonic) == null) {
                const id = sched.FiberId.fromU32(raw);
                assert(id.isValid());
                return id;
            }
        }
    }

    noinline fn stealFrom(dst: *Worker, kernel: *Kernel, victim: *Worker) ?sched.FiberId {
        var batch: [max_steal_batch]sched.FiberId = undefined;
        while (true) {
            const h = victim.runq_head.load(.acquire);
            const t = victim.runq_tail.load(.seq_cst);
            const n = t -% h;
            if (n == 0) return null;
            if (n > runq_len) continue;
            const steal_count: u32 = @min((n + 1) / 2, max_steal_batch);
            var valid = true;
            for (0..steal_count) |i| {
                const raw = victim.runq[(h +% @as(u32, @intCast(i))) & runq_mask].load(.unordered);
                const id = sched.FiberId.fromU32(raw);
                if (!id.isValid()) {
                    valid = false;
                    break;
                }
                batch[i] = id;
            }
            if (!valid) continue;
            if (victim.runq_head.cmpxchgStrong(h, h +% steal_count, .acq_rel, .monotonic) == null) {
                const first = batch[0];
                if (steal_count > 1) {
                    var dst_t = dst.runq_tail.load(.monotonic);
                    const dst_h = dst.runq_head.load(.acquire);
                    const avail = runq_len - (dst_t -% dst_h);
                    const keep = @min(steal_count - 1, avail);
                    for (0..keep) |i| {
                        dst.runq[(dst_t +% @as(u32, @intCast(i))) & runq_mask].store(batch[i + 1].toU32(), .unordered);
                    }
                    dst_t +%= keep;
                    dst.runq_tail.store(dst_t, .seq_cst);
                    for (batch[1 + keep .. steal_count]) |extra| {
                        dst.pushLocal(kernel, extra);
                    }
                    if (kernel.parked_threads.load(.seq_cst) > 0 and kernel.wakeParkedWorker(dst)) {
                        dst.needs_wakeup_submit = true;
                    }
                }
                return first;
            }
        }
    }

    pub fn enqueue(self: *Worker) *linux.io_uring_sqe {
        while (true) return self.io_uring.get_sqe() catch {
            self.submitCold();
            continue;
        };
    }

    pub fn enqueuePair(self: *Worker) [2]*linux.io_uring_sqe {
        assert(self.io_uring.sq.sqes.len >= 2);
        while (true) {
            if (self.io_uring.sq.sqes.len - self.io_uring.sq_ready() < 2) {
                self.submitCold();
                continue;
            }
            const first = self.io_uring.get_sqe() catch {
                self.submitCold();
                continue;
            };
            const second = self.io_uring.get_sqe() catch unreachable;
            return .{ first, second };
        }
    }

    pub inline fn hasPendingKernelWork(self: *Worker) bool {
        const flags = @atomicLoad(u32, self.io_uring.sq.flags, .acquire);
        return (flags & (linux.IORING_SQ_CQ_OVERFLOW | linux.IORING_SQ_TASKRUN)) != 0;
    }

    /// Kept `noinline` so `io_uring.submit()`'s error/syscall frame never bloats
    /// hot fiber frames (`yieldSwitch`, `netRecvProvided`, `netSend`) across the
    /// 4 KiB page boundary!
    pub noinline fn submitCold(self: *Worker) void {
        _ = self.io_uring.submit() catch |err| switch (err) {
            error.SignalInterrupt => {},
            else => |e| @panic(@errorName(e)),
        };
    }

    /// Single-syscall non-blocking flush for `COOP_TASKRUN` / `CQ_OVERFLOW`
    /// combining pending SQ submission with `IORING_ENTER_GETEVENTS`.
    pub noinline fn enterFlushEvents(self: *Worker, to_submit: u32) void {
        @branchHint(.cold);
        _ = self.io_uring.enter(to_submit, 0, linux.IORING_ENTER_GETEVENTS) catch |err| switch (err) {
            error.SignalInterrupt => 0,
            else => |e| @panic(@errorName(e)),
        };
    }
};

/// Configuration passed into `Kernel.init`.
pub const KernelOptions = struct {
    backing_allocator_needs_mutex: bool = true,
    thread_limit: ?usize = null,
    default_stack_class: sched.StackClass = .xl_64k,
    log2_ring_entries: u4 = 8,
    guard_pages: bool = (builtin.mode == .debug),
    enable_pbuf_ring: bool = true,
    force_non_incremental_pbuf: bool = false,
    eager_workers: bool = false,
};

/// Runtime observability snapshot.
pub const KernelStats = struct {
    active_workers: u32,
    max_workers: u32,
    active_fibers: u64,
    total_spawns: u64,
    pbuf_mode: sched.PbufMode,
    pbuf_packets_served: u64,
    pbuf_packets_returned: u64,
    minted_per_class: [sched.stack_class_count]u64,
};

/// Core M:N `io_uring` micro-kernel state.
pub const Kernel = struct {
    backing_allocator_needs_mutex: bool,
    backing_allocator_mutex: OsMutex,
    backing_allocator: Allocator,

    default_stack_class: sched.StackClass,
    log2_ring_entries: u4,
    enable_pbuf_ring: bool,
    force_non_incremental_pbuf: bool,

    slab: FiberSlab,

    workers: []Worker,
    idle_stack_alloc: []align(@alignOf(Worker)) u8,
    reserved_workers: std.atomic.Value(u32),
    active_workers: std.atomic.Value(u32),
    parked_threads: std.atomic.Value(u32),

    global_ready_mutex: OsMutex,
    global_ready_head: u32,
    global_ready_tail: u32,
    global_ready_count: std.atomic.Value(u32),

    group_futexes: [group_futex_shards]GroupFutexShard,
    futex_buckets: [sched.futex_bucket_count]FutexBucket,

    active_fibers: std.atomic.Value(u64),
    total_spawns: std.atomic.Value(u64),
    next_multishot_worker: std.atomic.Value(u32),
    prev_tls_self: ?*Worker,

    /// Fully defined, zero-initialized placeholder for Core `.zest` `Uring.uninit`.
    pub const uninit: Kernel = .{
        .backing_allocator_needs_mutex = true,
        .backing_allocator_mutex = .init,
        .backing_allocator = std.heap.page_allocator,
        .default_stack_class = .xl_64k,
        .log2_ring_entries = 8,
        .enable_pbuf_ring = true,
        .force_non_incremental_pbuf = false,
        .slab = .{},
        .workers = &.{},
        .idle_stack_alloc = &.{},
        .reserved_workers = .init(0),
        .active_workers = .init(0),
        .parked_threads = .init(0),
        .global_ready_mutex = .init,
        .global_ready_head = sched.none_index,
        .global_ready_tail = sched.none_index,
        .global_ready_count = .init(0),
        .group_futexes = @splat(.{}),
        .futex_buckets = @splat(.{}),
        .active_fibers = .init(0),
        .total_spawns = .init(0),
        .next_multishot_worker = .init(0),
        .prev_tls_self = null,
    };

    pub fn allocator(self: *Kernel) Allocator {
        return if (self.backing_allocator_needs_mutex) .{
            .ptr = self,
            .vtable = &.{
                .alloc = lockedAlloc,
                .resize = lockedResize,
                .remap = lockedRemap,
                .free = lockedFree,
            },
        } else self.backing_allocator;
    }

    fn lockedAlloc(userdata: *anyopaque, len: usize, alignment: Alignment, ret_addr: usize) ?[*]u8 {
        const self: *Kernel = @ptrCast(@alignCast(userdata));
        self.backing_allocator_mutex.lock();
        defer self.backing_allocator_mutex.unlock();
        return self.backing_allocator.rawAlloc(len, alignment, ret_addr);
    }

    fn lockedResize(userdata: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *Kernel = @ptrCast(@alignCast(userdata));
        self.backing_allocator_mutex.lock();
        defer self.backing_allocator_mutex.unlock();
        return self.backing_allocator.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn lockedRemap(userdata: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *Kernel = @ptrCast(@alignCast(userdata));
        self.backing_allocator_mutex.lock();
        defer self.backing_allocator_mutex.unlock();
        return self.backing_allocator.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn lockedFree(userdata: *anyopaque, memory: []u8, alignment: Alignment, ret_addr: usize) void {
        const self: *Kernel = @ptrCast(@alignCast(userdata));
        self.backing_allocator_mutex.lock();
        defer self.backing_allocator_mutex.unlock();
        self.backing_allocator.rawFree(memory, alignment, ret_addr);
    }

    /// Initializes an `io_uring` instance with graceful feature fallback while
    /// keeping a single stack-resident `io_uring_params` (avoiding `std.mem.zeroInit`
    /// recursion bloat on small fiber stacks in Debug builds).
    fn initRing(entries: u16, base_flags: u32, wq_fd: ?u32) !IoUring {
        var params: linux.io_uring_params = undefined;
        // Prefer Linux 6.1+ `DEFER_TASKRUN | SINGLE_ISSUER | TASKRUN_FLAG` (zero
        // IPIs / zero task_work on unrelated syscalls), falling back to
        // `COOP_TASKRUN` on Linux 5.19–6.0 and plain rings on older kernels.
        const defer_flags = (base_flags & ~@as(u32, linux.IORING_SETUP_COOP_TASKRUN)) |
            linux.IORING_SETUP_DEFER_TASKRUN |
            linux.IORING_SETUP_SINGLE_ISSUER |
            linux.IORING_SETUP_TASKRUN_FLAG;
        @memset(std.mem.asBytes(&params), 0);
        params.flags = defer_flags;
        params.wq_fd = wq_fd orelse 0;
        return IoUring.init_params(entries, &params) catch |err0| switch (err0) {
            error.SystemOutdated, error.ArgumentsInvalid => {
                @memset(std.mem.asBytes(&params), 0);
                params.flags = base_flags | linux.IORING_SETUP_TASKRUN_FLAG;
                params.wq_fd = wq_fd orelse 0;
                return IoUring.init_params(entries, &params) catch |err| switch (err) {
                    error.SystemOutdated, error.ArgumentsInvalid => {
                        @memset(std.mem.asBytes(&params), 0);
                        params.flags = base_flags;
                        params.wq_fd = wq_fd orelse 0;
                        return IoUring.init_params(entries, &params) catch |err2| switch (err2) {
                            error.SystemOutdated, error.ArgumentsInvalid => {
                                const stripped = base_flags & ~@as(u32, linux.IORING_SETUP_COOP_TASKRUN | linux.IORING_SETUP_SINGLE_ISSUER);
                                @memset(std.mem.asBytes(&params), 0);
                                params.flags = stripped;
                                params.wq_fd = wq_fd orelse 0;
                                return IoUring.init_params(entries, &params);
                            },
                            else => |e| return e,
                        };
                    },
                    else => |e| return e,
                };
            },
            else => |e| return e,
        };
    }

    pub fn init(self: *Kernel, backing_allocator: Allocator, options: KernelOptions) !void {
        const max_workers: usize = if (options.thread_limit) |limit|
            1 + limit
        else
            @max(std.Thread.getCpuCount() catch 1, 1);

        const workers_bytes = max_workers * @sizeOf(Worker);
        const total_alloc = std.mem.alignForward(usize, workers_bytes + idle_stack_size, std.heap.pageSize());
        const raw = try backing_allocator.alignedAlloc(u8, .of(Worker), total_alloc);
        errdefer backing_allocator.free(raw);

        const workers_slice: []Worker = @as([*]Worker, @ptrCast(raw.ptr))[0..max_workers];

        self.* = .{
            .backing_allocator_needs_mutex = options.backing_allocator_needs_mutex,
            .backing_allocator_mutex = .init,
            .backing_allocator = backing_allocator,
            .default_stack_class = options.default_stack_class,
            .log2_ring_entries = @max(options.log2_ring_entries, 1),
            .enable_pbuf_ring = options.enable_pbuf_ring,
            .force_non_incremental_pbuf = options.force_non_incremental_pbuf,
            .slab = undefined,
            .workers = workers_slice,
            .idle_stack_alloc = raw,
            .reserved_workers = .init(1),
            .active_workers = .init(1),
            .parked_threads = .init(0),
            .global_ready_mutex = .init,
            .global_ready_head = sched.none_index,
            .global_ready_tail = sched.none_index,
            .global_ready_count = .init(0),
            .group_futexes = @splat(.{}),
            .futex_buckets = @splat(.{}),
            .active_fibers = .init(0),
            .total_spawns = .init(0),
            .next_multishot_worker = .init(0),
            .prev_tls_self = Worker.tls_self,
        };

        try self.slab.init(backing_allocator, options.guard_pages);
        errdefer self.slab.deinit(backing_allocator);

        const w0 = &self.workers[0];
        initWorkerFields(w0, 0);
        w0.current_fiber = sched.FiberId.main_id;
        w0.idle_context = switch (builtin.cpu.arch) {
            .aarch64 => .{
                .sp = @intFromPtr(raw.ptr + total_alloc),
                .fp = @intFromPtr(self),
                .pc = @intFromPtr(&mainIdleEntry),
            },
            .riscv64 => .{
                .sp = @intFromPtr(raw.ptr + total_alloc),
                .fp = @intFromPtr(self),
                .pc = @intFromPtr(&mainIdleEntry),
            },
            .x86_64 => .{
                // SysV x86_64 ABI requires `rsp % 16 == 8` on function entry (`mainIdle`
                // is entered via `jmp` from `mainIdleEntry` with no `call` return address).
                .rsp = @intFromPtr(raw.ptr + total_alloc) - 8,
                .rbp = @intFromPtr(self),
                .rip = @intFromPtr(&mainIdleEntry),
            },
            else => @compileError("unsupported architecture"),
        };
        w0.io_uring = try initRing(
            @as(u16, 1) << self.log2_ring_entries,
            linux.IORING_SETUP_COOP_TASKRUN | linux.IORING_SETUP_SINGLE_ISSUER,
            null,
        );
        errdefer w0.io_uring.deinit();

        w0.pbuf.init(w0.io_uring.fd, self.enable_pbuf_ring, self.force_non_incremental_pbuf);
        w0.ring_enabled.store(true, .release);
        w0.state.store(@backingInt(sched.WorkerState.running), .release);
        w0.idle_search_index = 1;
        w0.steal_ready_search_index = 1;
        Worker.tls_self = w0;

        if (options.eager_workers and max_workers > 1) {
            var idx: u32 = 1;
            while (idx < max_workers) : (idx += 1) {
                if (!self.trySpawnWorker(.invalid)) break;
            }
            const spawned = self.active_workers.load(.acquire);
            var w_i: u32 = 1;
            while (w_i < spawned) : (w_i += 1) {
                while (!self.workers[w_i].ring_enabled.load(.acquire)) {
                    std.atomic.spinLoopHint();
                }
            }
        }
    }

    fn initWorkerFields(w: *Worker, idx: u16) void {
        w.required_align = {};
        w.index = idx;
        w.state = .init(@backingInt(sched.WorkerState.spawning));
        w.thread = undefined;
        w.idle_context = undefined;
        w.current_fiber = .invalid;
        w.pending_action = .empty;
        w.runnext = .init(0);
        w.runq_head = .init(0);
        w.runq_tail = .init(0);
        w.io_ready = .{};
        w.parked = .init(false);
        w.ring_enabled = .init(false);
        w.needs_wakeup_submit = false;
        w.exit_requested = false;
        w.local_ticks = 0;
        w.local_free = @splat(.{});
        w.pbuf = .{};
        w.idle_search_index = 0;
        w.steal_ready_search_index = 0;
    }

    pub fn deinit(self: *Kernel) void {
        assert(Worker.current().current_fiber.eql(sched.FiberId.main_id));

        const active = self.active_workers.load(.acquire);

        // Broadcast `.exit` to all active workers. Regardless of which OS worker
        // `main_fiber` was currently running on, `workers[0]`'s `mainIdle` reaps
        // `.exit` and switches `main_fiber` back onto the original OS main thread!
        self.yieldSwitch(null, .exit);
        assert(Worker.current() == &self.workers[0]);

        for (self.workers[1..active]) |*w| {
            w.thread.join();
            w.state.store(@backingInt(sched.WorkerState.joined), .release);
        }
        // Assert all queues, buckets, and active fibers are empty AFTER joining all
        // worker threads so no concurrent worker can race on non-atomic queue state.
        for (self.workers[0..active]) |*w| {
            assert(w.runnext.load(.monotonic) == 0);
            assert(w.runq_head.load(.monotonic) == w.runq_tail.load(.monotonic));
            assert(w.io_ready.isEmpty());
        }
        assert(self.global_ready_count.load(.monotonic) == 0);
        for (&self.futex_buckets) |*b| {
            assert(b.state.isEmpty());
        }
        assert(self.active_fibers.load(.acquire) == 0);
        // Workers 1..active-1 already deinitialized their `SINGLE_ISSUER` PBUF_RINGs
        // on their own threads in `threadEntry`; now clean up worker 0's PBUF_RING.
        self.workers[0].pbuf.deinit(self.workers[0].io_uring.fd);
        for (self.workers[0..active]) |*w| {
            w.io_uring.deinit();
        }
        assert(active == self.active_workers.load(.acquire));

        const prev_tls = self.prev_tls_self;
        self.slab.deinit(self.backing_allocator);
        self.backing_allocator.free(self.idle_stack_alloc);
        Worker.tls_self = prev_tls;
        self.* = undefined;
    }

    pub fn stats(self: *const Kernel) KernelStats {
        const active = self.active_workers.load(.acquire);
        var served: u64 = 0;
        var returned: u64 = 0;
        for (self.workers[0..active]) |*w| {
            served += w.pbuf.local_served.load(.monotonic);
            returned += w.pbuf.local_returned.load(.monotonic) + w.pbuf.remote_returned.load(.acquire);
        }
        var minted: [sched.stack_class_count]u64 = undefined;
        for (0..sched.stack_class_count) |i| {
            minted[i] = self.slab.minted_per_class[i].load(.monotonic);
        }
        return .{
            .active_workers = active,
            .max_workers = @intCast(self.workers.len),
            .active_fibers = self.active_fibers.load(.acquire),
            .total_spawns = self.total_spawns.load(.monotonic),
            .pbuf_mode = self.workers[0].pbuf.mode,
            .pbuf_packets_served = served,
            .pbuf_packets_returned = returned,
            .minted_per_class = minted,
        };
    }

    // =========================================================================
    // Fiber Allocation, Spawn, Destruction & Trampolines
    // =========================================================================

    fn allocFiber(self: *Kernel, worker: *Worker, class: sched.StackClass) error{OutOfMemory}!sched.FiberId {
        const ci = class.asIndex();
        const fl = &worker.local_free[ci];
        const idx: u32 = if (!fl.isEmpty()) blk: {
            @branchHint(.likely);
            const next = self.slab.slotPtr(fl.head).meta.free_next;
            break :blk fl.pop(next);
        } else try self.slab.allocSlotSlow(self.allocator(), fl, class);

        const slot = self.slab.slotPtr(idx);
        slot.cancel_status.store(sched.CancelStatusWord.unrequested, .monotonic);
        slot.awaiter.store(sched.FiberId.invalid.toU32(), .monotonic);
        slot.multishot_rx_ud.store(0, .monotonic);
        const id = slot.meta.markAllocated(@intCast(idx), class);
        slot.atomic_gen.store(slot.meta.gen, .release);
        _ = self.active_fibers.fetchAdd(1, .monotonic);
        _ = self.total_spawns.fetchAdd(1, .monotonic);
        return id;
    }

    pub fn destroyFiber(self: *Kernel, worker: *Worker, id: sched.FiberId) void {
        assert(id.isValid() and !id.eql(sched.FiberId.main_id));
        const slot = self.slab.slotPtr(id.index());
        assert(slot.meta.gen == id.gen());
        const class = slot.meta.size_class;
        slot.meta.markFreed();
        slot.atomic_gen.store(slot.meta.gen, .release);
        _ = self.active_fibers.fetchSub(1, .release);

        const fl = &worker.local_free[class.asIndex()];
        if (fl.push(id.index(), &slot.meta)) {
            self.slab.spillLocalFree(fl, class);
        }
    }

    fn initTaskContext(slot: *FiberSlot, hdr_addr: usize) void {
        slot.context = switch (builtin.cpu.arch) {
            .aarch64 => .{
                .sp = hdr_addr,
                .fp = 0,
                .pc = @intFromPtr(&taskEntry),
            },
            .riscv64 => .{
                .sp = hdr_addr,
                .fp = 0,
                .pc = @intFromPtr(&taskEntry),
            },
            .x86_64 => .{
                .rsp = hdr_addr - 8,
                .rbp = 0,
                .rip = @intFromPtr(&taskEntry),
            },
            else => @compileError("unsupported architecture"),
        };
    }

    /// Spawns a future task onto a fiber stack of `class` (automatically
    /// promoting `class` if `result_len + ctx_bytes.len` requires a larger class).
    pub fn spawnFuture(
        self: *Kernel,
        requested_class: sched.StackClass,
        result_len: usize,
        result_align: Alignment,
        ctx_bytes: []const u8,
        ctx_align: Alignment,
        start: *const fn (context: *const anyopaque, result: *anyopaque) void,
    ) error{OutOfMemory}!sched.FiberId {
        const copy_mult: usize = if (builtin.mode == .debug) 4 else 2;
        const res_pad = result_align.max(.@"16").toByteUnits();
        const ctx_pad = ctx_align.max(.@"16").toByteUnits();
        const min_needed = (result_len +| ctx_bytes.len) *| copy_mult +| res_pad +| ctx_pad +| @sizeOf(TaskHeader) +| 2048;
        const class: sched.StackClass = if (requested_class.slabBytes() >= min_needed)
            requested_class
        else
            sched.StackClass.forRecommendedStack(min_needed);
        if (class.slabBytes() < min_needed) return error.OutOfMemory;

        const worker = Worker.current();
        const id = try self.allocFiber(worker, class);
        const slot = self.slab.slotPtr(id.index());

        const res_ptr = slot.resultPtr(result_len, result_align);
        const eff_ctx_align = ctx_align.max(.@"16");
        const ctx_addr = eff_ctx_align.backward(@intFromPtr(res_ptr) - ctx_bytes.len);
        const hdr_addr = Alignment.@"16".backward(ctx_addr - @sizeOf(TaskHeader));
        if (hdr_addr < @intFromPtr(slot.stack_base.?) + 1024) {
            self.destroyFiber(worker, id);
            return error.OutOfMemory;
        }

        const hdr: *TaskHeader = @ptrFromInt(hdr_addr);
        const ctx_ptr: [*]u8 = @ptrFromInt(ctx_addr);
        if (ctx_bytes.len > 0) @memcpy(ctx_ptr[0..ctx_bytes.len], ctx_bytes);
        hdr.* = .{
            .kernel = self,
            .fiber_id = id,
            .kind = .future,
            .group_token = 0,
            .future_start = start,
            .void_start = null,
            .result_ptr = res_ptr,
            .ctx_ptr = ctx_ptr,
        };
        initTaskContext(slot, hdr_addr);

        if (self.schedule(worker, id, id)) worker.submitCold();
        return id;
    }

    /// Spawns a group or detached task onto a fiber stack of `class` (zero
    /// result-buffer reservation, maximizing free bytes on top Page 1!).
    pub fn spawnVoidTask(
        self: *Kernel,
        requested_class: sched.StackClass,
        kind: TaskHeader.Kind,
        group_ptr: ?*Io.Group,
        ctx_bytes: []const u8,
        ctx_align: Alignment,
        start: *const fn (context: *const anyopaque) void,
    ) error{OutOfMemory}!sched.FiberId {
        assert(kind != .future);
        const copy_mult: usize = if (builtin.mode == .debug) 4 else 2;
        const ctx_pad = ctx_align.max(.@"16").toByteUnits();
        const min_needed = ctx_bytes.len *| copy_mult +| ctx_pad +| @sizeOf(TaskHeader) +| 2048;
        const class: sched.StackClass = if (requested_class.slabBytes() >= min_needed)
            requested_class
        else
            sched.StackClass.forRecommendedStack(min_needed);
        if (class.slabBytes() < min_needed) return error.OutOfMemory;

        const worker = Worker.current();
        const id = try self.allocFiber(worker, class);
        const slot = self.slab.slotPtr(id.index());

        const eff_ctx_align = ctx_align.max(.@"16");
        const ctx_addr = eff_ctx_align.backward(slot.stackTop() - ctx_bytes.len);
        const hdr_addr = Alignment.@"16".backward(ctx_addr - @sizeOf(TaskHeader));
        if (hdr_addr < @intFromPtr(slot.stack_base.?) + 1024) {
            self.destroyFiber(worker, id);
            return error.OutOfMemory;
        }

        const hdr: *TaskHeader = @ptrFromInt(hdr_addr);
        const ctx_ptr: [*]u8 = @ptrFromInt(ctx_addr);
        if (ctx_bytes.len > 0) @memcpy(ctx_ptr[0..ctx_bytes.len], ctx_bytes);
        hdr.* = .{
            .kernel = self,
            .fiber_id = id,
            .kind = kind,
            .group_token = if (group_ptr) |g| @intFromPtr(g) else 0,
            .future_start = null,
            .void_start = start,
            .result_ptr = ctx_ptr,
            .ctx_ptr = ctx_ptr,
        };
        initTaskContext(slot, hdr_addr);

        if (group_ptr) |g| {
            self.groupAddMember(g, id);
        }
        if (self.schedule(worker, id, id)) worker.submitCold();
        return id;
    }

    pub fn awaitFuture(self: *Kernel, id: sched.FiberId, result_buf: []u8, result_align: Alignment) void {
        const slot = self.slab.slotPtr(id.index());
        assert(slot.meta.gen == id.gen());
        if (!sched.FiberId.fromU32(slot.awaiter.load(.acquire)).isFinishedSentinel()) {
            self.yieldSwitch(null, .{ .await_fiber = id });
        }
        if (result_buf.len > 0) {
            const src = slot.resultPtr(result_buf.len, result_align);
            @memcpy(result_buf, src[0..result_buf.len]);
        }
        self.destroyFiber(Worker.current(), id);
    }

    pub fn cancelFuture(self: *Kernel, id: sched.FiberId, result_buf: []u8, result_align: Alignment) void {
        self.requestCancel(id);
        self.awaitFuture(id, result_buf, result_align);
    }

    fn taskEntry() callconv(.naked) void {
        switch (builtin.cpu.arch) {
            .aarch64 => asm volatile (
                \\ mov x0, sp
                \\ b %[trampoline]
                :
                : [trampoline] "X" (&taskTrampoline),
            ),
            .riscv64 => asm volatile (
                \\ mv a0, sp
                \\ tail %[trampoline]@plt
                :
                : [trampoline] "X" (&taskTrampoline),
            ),
            .x86_64 => asm volatile (
                \\ leaq 8(%%rsp), %%rdi
                \\ jmp %[trampoline:P]
                :
                : [trampoline] "X" (&taskTrampoline),
            ),
            else => @compileError("unsupported architecture"),
        }
    }

    fn taskTrampoline(hdr: *TaskHeader) callconv(.withStackAlign(.c, 16)) noreturn {
        const self = hdr.kernel;
        self.afterSwitch();
        switch (hdr.kind) {
            .future => {
                hdr.future_start.?(hdr.ctx_ptr, hdr.result_ptr);
                self.yieldSwitch(null, .finish_future);
            },
            .detached => {
                hdr.void_start.?(hdr.ctx_ptr);
                self.yieldSwitch(null, .destroy);
            },
            .group => {
                hdr.void_start.?(hdr.ctx_ptr);
                const g: *Io.Group = @ptrFromInt(hdr.group_token);
                const woken = self.groupRemoveMember(g, hdr.fiber_id);
                self.yieldSwitch(woken, .destroy);
            },
        }
        unreachable;
    }

    fn mainIdleEntry() callconv(.naked) void {
        switch (builtin.cpu.arch) {
            .aarch64 => asm volatile (
                \\ mov x0, fp
                \\ mov fp, #0
                \\ b %[mainIdle]
                :
                : [mainIdle] "X" (&mainIdle),
            ),
            .riscv64 => asm volatile (
                \\ mv a0, fp
                \\ mv fp, zero
                \\ tail %[mainIdle]@plt
                :
                : [mainIdle] "X" (&mainIdle),
            ),
            .x86_64 => asm volatile (
                \\ movq %%rbp, %%rdi
                \\ xor %%ebp, %%ebp
                \\ jmp %[mainIdle:P]
                :
                : [mainIdle] "X" (&mainIdle),
            ),
            else => @compileError("unsupported architecture"),
        }
    }

    fn mainIdle(self: *Kernel) callconv(.withStackAlign(.c, 16)) noreturn {
        self.afterSwitch();
        self.idle(&self.workers[0]);
        self.yieldSwitch(sched.FiberId.main_id, .none);
        unreachable;
    }

    // =========================================================================
    // Context Switch & Value-Copied SwitchAction Handling
    // =========================================================================

    pub inline fn yieldSwitch(self: *Kernel, maybe_direct: ?sched.FiberId, kind: sched.SwitchAction.Kind) void {
        self.yieldSwitchFrom(Worker.current(), maybe_direct, kind);
    }

    pub fn yieldSwitchFrom(self: *Kernel, worker: *Worker, maybe_direct: ?sched.FiberId, kind: sched.SwitchAction.Kind) void {
        const old_id = worker.current_fiber;
        const old_ctx: *Io.fiber.Context = if (old_id.isValid())
            &self.slab.slotPtr(old_id.index()).context
        else
            &worker.idle_context;

        const new_id: sched.FiberId = if (kind == .exit)
            .invalid
        else blk: {
            worker.local_ticks +%= 1;
            if (maybe_direct) |direct| break :blk direct;
            const next_id = if ((worker.local_ticks & poll_cadence_mask) == 0)
                self.findReadyFiberFair(worker)
            else
                self.findReadyFiber(worker);
            break :blk next_id orelse .invalid;
        };

        const new_ctx: *Io.fiber.Context = if (new_id.isValid())
            &self.slab.slotPtr(new_id.index()).context
        else
            &worker.idle_context;

        worker.pending_action = .{
            .old_id = old_id,
            .new_id = new_id,
            .kind = kind,
        };
        const sw: Io.fiber.Switch = .{ .old = old_ctx, .new = new_ctx };
        _ = Io.fiber.contextSwitch(&sw);
        self.afterSwitch();
    }

    fn afterSwitch(self: *Kernel) void {
        const worker = Worker.current();
        const action = worker.pending_action;
        worker.pending_action = .empty;
        worker.current_fiber = action.new_id;
        if (action.new_id.isValid()) {
            self.slab.slotPtr(action.new_id.index()).meta.state = .running;
        }

        if (action.kind != .none) {
            if (action.kind == .multishot_wait) {
                self.handleMultishotWait(worker, action.old_id, action.kind.multishot_wait);
            } else {
                @branchHint(.unlikely);
                self.handlePendingAction(worker, action);
            }
        }
        if (worker.needs_wakeup_submit) {
            @branchHint(.unlikely);
            worker.needs_wakeup_submit = false;
            worker.submitCold();
        }
        if (action.kind != .exit and action.new_id.isValid()) {
            if ((worker.local_ticks & poll_cadence_mask) == 0) {
                self.pollAfterSwitch(worker);
            }
        }
    }

    noinline fn handlePendingAction(self: *Kernel, worker: *Worker, action: sched.SwitchAction) void {
        @branchHint(.cold);
        switch (action.kind) {
            .none => unreachable,
            .reschedule => if (action.old_id.isValid()) {
                const slot = self.slab.slotPtr(action.old_id.index());
                assert(slot.meta.queue_next == sched.none_index);
                slot.meta.state = .ready;
                if (self.schedule(worker, action.old_id, action.old_id)) worker.submitCold();
            },
            .await_fiber => |target_id| {
                const awaiter_id = action.old_id;
                const target_slot = self.slab.slotPtr(target_id.index());
                self.slab.slotPtr(awaiter_id.index()).meta.state = .parked_await;
                const prev = target_slot.awaiter.swap(awaiter_id.toU32(), .acq_rel);
                if (sched.FiberId.fromU32(prev).isFinishedSentinel()) {
                    self.slab.slotPtr(awaiter_id.index()).meta.state = .ready;
                    if (self.schedule(worker, awaiter_id, awaiter_id)) worker.submitCold();
                }
            },
            .finish_future => {
                const finished_id = action.old_id;
                const slot = self.slab.slotPtr(finished_id.index());
                slot.meta.state = .finished;
                const prev = slot.awaiter.swap(sched.FiberId.finished_sentinel.toU32(), .acq_rel);
                const awaiter_id = sched.FiberId.fromU32(prev);
                if (awaiter_id.isValid()) {
                    self.slab.slotPtr(awaiter_id.index()).meta.state = .ready;
                    if (self.schedule(worker, awaiter_id, awaiter_id)) worker.submitCold();
                }
            },
            .group_await => |g_addr| {
                const g: *Io.Group = @ptrFromInt(g_addr);
                if (self.groupAwait(g, action.old_id)) {
                    if (self.schedule(worker, action.old_id, action.old_id)) worker.submitCold();
                }
            },
            .group_cancel => |g_addr| {
                const g: *Io.Group = @ptrFromInt(g_addr);
                if (self.groupCancel(g, action.old_id)) {
                    if (self.schedule(worker, action.old_id, action.old_id)) worker.submitCold();
                }
            },
            .futex_wait => |wait| self.handleFutexWait(worker, action.old_id, wait),
            .multishot_wait => |wait| self.handleMultishotWait(worker, action.old_id, wait),
            .migrate_worker => |target_idx| {
                const id = action.old_id;
                const target = &self.workers[target_idx];
                self.slab.slotPtr(id.index()).meta.state = .ready;
                const prev_raw = target.runnext.swap(id.toU32(), .seq_cst);
                if (prev_raw != 0) {
                    worker.pushLocal(self, sched.FiberId.fromU32(prev_raw));
                }
                if (target.parked.load(.seq_cst) and
                    target.parked.cmpxchgStrong(true, false, .acq_rel, .monotonic) == null)
                {
                    _ = self.parked_threads.fetchSub(1, .seq_cst);
                    worker.enqueue().* = .{
                        .opcode = .MSG_RING,
                        .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                        .ioprio = 0,
                        .fd = target.io_uring.fd,
                        .off = sched.CqeUserdata.wakeup,
                        .addr = @backingInt(linux.IORING_MSG_RING_COMMAND.DATA),
                        .len = 0,
                        .rw_flags = 0,
                        .user_data = sched.CqeUserdata.wakeup,
                        .buf_index = 0,
                        .personality = 0,
                        .splice_fd_in = 0,
                        .addr3 = 0,
                        .resv = 0,
                    };
                    worker.submitCold();
                }
            },
            .destroy => self.destroyFiber(worker, action.old_id),
            .exit => self.handleExit(worker),
        }
    }

    noinline fn handleExit(self: *Kernel, worker: *Worker) void {
        @branchHint(.cold);
        const active = self.active_workers.load(.acquire);
        // Send `.exit` to peer workers `1..active-1` first, then worker 0 last,
        // so worker 0's `mainIdle` receives `.exit` after all peer exits are queued.
        var idx: u32 = active;
        while (idx > 0) {
            idx -= 1;
            const each = &self.workers[idx];
            while (!each.ring_enabled.load(.acquire)) {
                std.atomic.spinLoopHint();
            }
            each.state.store(@backingInt(sched.WorkerState.exiting), .release);
            worker.enqueue().* = .{
                .opcode = .MSG_RING,
                .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                .ioprio = 0,
                .fd = each.io_uring.fd,
                .off = sched.CqeUserdata.exit,
                .addr = @backingInt(linux.IORING_MSG_RING_COMMAND.DATA),
                .len = 0,
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.cleanup,
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
        }
    }

    // =========================================================================
    // Scheduling, Work Stealing & Worker Lifecycle
    // =========================================================================

    fn pushGlobalBatch(self: *Kernel, head: sched.FiberId, tail: sched.FiberId, count: u32) void {
        assert(self.slab.slotPtr(tail.index()).meta.queue_next == sched.none_index);
        self.global_ready_mutex.lock();
        if (self.global_ready_tail != sched.none_index) {
            const tail_id = sched.FiberId.fromU32(self.global_ready_tail);
            self.slab.slotPtr(tail_id.index()).meta.queue_next = head.toU32();
        } else {
            self.global_ready_head = head.toU32();
        }
        self.global_ready_tail = tail.toU32();
        _ = self.global_ready_count.fetchAdd(count, .seq_cst);
        self.global_ready_mutex.unlock();
    }

    noinline fn popGlobal(self: *Kernel, worker: *Worker) ?sched.FiberId {
        if (self.global_ready_count.load(.seq_cst) == 0) return null;
        self.global_ready_mutex.lock();
        if (self.global_ready_head == sched.none_index) {
            self.global_ready_mutex.unlock();
            return null;
        }
        const total = self.global_ready_count.load(.monotonic);
        const active = self.active_workers.load(.monotonic);
        const want: u32 = @min(@max(1, total / @max(active, 1)), max_steal_batch);
        var cur = self.global_ready_head;
        var taken: u32 = 0;
        var batch: [max_steal_batch]sched.FiberId = undefined;
        while (cur != sched.none_index) {
            const id = sched.FiberId.fromU32(cur);
            batch[taken] = id;
            taken += 1;
            const slot = self.slab.slotPtr(id.index());
            cur = slot.meta.queue_next;
            slot.meta.queue_next = sched.none_index;
            if (taken == want) break;
        }
        self.global_ready_head = cur;
        if (cur == sched.none_index) self.global_ready_tail = sched.none_index;
        _ = self.global_ready_count.fetchSub(taken, .release);
        self.global_ready_mutex.unlock();

        if (taken > 1) {
            for (batch[1..taken]) |f| worker.pushLocal(self, f);
        }
        return batch[0];
    }

    noinline fn stealReadyFiber(self: *Kernel, worker: *Worker) ?sched.FiberId {
        const active = self.active_workers.load(.acquire);
        if (active <= 1) return null;
        const start = worker.steal_ready_search_index % active;
        worker.steal_ready_search_index = start +% 1;

        for (0..active) |offset| {
            const idx = (start + @as(u32, @intCast(offset))) % active;
            const victim = &self.workers[idx];
            if (victim == worker) continue;
            if (worker.stealFrom(self, victim)) |id| return id;
        }
        for (0..active) |offset| {
            const idx = (start + @as(u32, @intCast(offset))) % active;
            const victim = &self.workers[idx];
            if (victim == worker) continue;
            if (victim.runnext.load(.seq_cst) != 0) {
                const raw = victim.runnext.swap(0, .acq_rel);
                if (raw != 0) return sched.FiberId.fromU32(raw);
            }
        }
        return null;
    }

    noinline fn findReadyFiberSlow(self: *Kernel, worker: *Worker) ?sched.FiberId {
        if (self.popGlobal(worker)) |id| return id;
        return self.stealReadyFiber(worker);
    }

    fn findReadyFiber(self: *Kernel, worker: *Worker) ?sched.FiberId {
        // Zero-atomic core-preferred local I/O FIFO checked first.
        if (worker.io_ready.popLocal()) |id| {
            @branchHint(.likely);
            return id;
        }
        if (worker.runnext.load(.monotonic) != 0) {
            const rn = worker.runnext.swap(0, .acq_rel);
            if (rn != 0) {
                @branchHint(.likely);
                return sched.FiberId.fromU32(rn);
            }
        }
        if (worker.popLocal()) |id| {
            @branchHint(.likely);
            return id;
        }
        return self.findReadyFiberSlow(worker);
    }

    noinline fn findReadyFiberFair(self: *Kernel, worker: *Worker) ?sched.FiberId {
        @branchHint(.cold);
        if (self.popGlobal(worker)) |id| return id;
        if (worker.io_ready.popLocal()) |id| return id;
        if (worker.popLocal()) |id| return id;
        if (worker.runnext.load(.monotonic) != 0) {
            const rn = worker.runnext.swap(0, .acq_rel);
            if (rn != 0) return sched.FiberId.fromU32(rn);
        }
        return self.stealReadyFiber(worker);
    }

    noinline fn wakeParkedWorker(self: *Kernel, worker: *Worker) bool {
        const active = self.active_workers.load(.acquire);
        const start = worker.idle_search_index % active;
        worker.idle_search_index = start +% 1;
        for (0..active) |offset| {
            const idx = (start + @as(u32, @intCast(offset))) % active;
            const other = &self.workers[idx];
            if (other == worker) continue;
            if (!other.parked.load(.seq_cst)) continue;
            if (other.parked.cmpxchgStrong(true, false, .acq_rel, .monotonic) == null) {
                _ = self.parked_threads.fetchSub(1, .seq_cst);
                worker.enqueue().* = .{
                    .opcode = .MSG_RING,
                    .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                    .ioprio = 0,
                    .fd = other.io_uring.fd,
                    .off = sched.CqeUserdata.wakeup,
                    .addr = @backingInt(linux.IORING_MSG_RING_COMMAND.DATA),
                    .len = 0,
                    .rw_flags = 0,
                    .user_data = sched.CqeUserdata.wakeup,
                    .buf_index = 0,
                    .personality = 0,
                    .splice_fd_in = 0,
                    .addr3 = 0,
                    .resv = 0,
                };
                return true;
            }
        }
        return false;
    }

    noinline fn trySpawnWorker(self: *Kernel, first: sched.FiberId) bool {
        @branchHint(.cold);
        const new_idx = self.active_workers.load(.acquire);
        if (new_idx >= self.workers.len) return false;
        if (self.reserved_workers.cmpxchgWeak(new_idx, new_idx + 1, .acquire, .monotonic) != null) {
            return false;
        }
        const nw = &self.workers[new_idx];
        initWorkerFields(nw, @intCast(new_idx));
        if (first.isValid()) {
            nw.runnext.store(first.toU32(), .monotonic);
        }
        nw.io_uring = initRing(
            @as(u16, 1) << self.log2_ring_entries,
            linux.IORING_SETUP_ATTACH_WQ |
                linux.IORING_SETUP_R_DISABLED |
                linux.IORING_SETUP_COOP_TASKRUN |
                linux.IORING_SETUP_SINGLE_ISSUER,
            @as(u32, @intCast(self.workers[0].io_uring.fd)),
        ) catch {
            self.reserved_workers.store(new_idx, .release);
            return false;
        };
        nw.thread = std.Thread.spawn(.{
            .stack_size = idle_stack_size,
            .allocator = self.allocator(),
        }, threadEntry, .{ self, new_idx }) catch {
            nw.io_uring.deinit();
            self.reserved_workers.store(new_idx, .release);
            return false;
        };
        // Happens-before gate: `threadEntry` spins on `active_workers > new_idx`
        // before running `first`, guaranteeing `nw.thread` is published before `deinit()`.
        self.active_workers.store(new_idx + 1, .release);
        return true;
    }

    fn threadEntry(self: *Kernel, index: u32) void {
        const worker = &self.workers[index];
        Worker.tls_self = worker;
        while (self.active_workers.load(.acquire) <= index) {
            std.atomic.spinLoopHint();
        }
        worker.state.store(@backingInt(sched.WorkerState.enabling_ring), .release);
        switch (linux.errno(linux.io_uring_register(worker.io_uring.fd, .REGISTER_ENABLE_RINGS, null, 0))) {
            .SUCCESS => {
                // Register and tear down this worker's PBUF_RING on its own thread
                // (required by Linux `IORING_SETUP_SINGLE_ISSUER`).
                worker.pbuf.init(worker.io_uring.fd, self.enable_pbuf_ring, self.force_non_incremental_pbuf);
                worker.ring_enabled.store(true, .release);
                worker.state.store(@backingInt(sched.WorkerState.running), .release);
                self.idle(worker);
                worker.pbuf.deinit(worker.io_uring.fd);
            },
            else => |err| @panic(@tagName(err)),
        }
    }

    pub fn schedule(self: *Kernel, worker: *Worker, head: sched.FiberId, tail: sched.FiberId) bool {
        return self.scheduleWithCallerBusy(worker, head, tail, worker.current_fiber.isValid());
    }

    fn wakeOrSpawnPeers(self: *Kernel, worker: *Worker, want_peers: u32) bool {
        if (want_peers == 0) return false;
        // Fast zero-RMW exit when all workers are already active and none are parked.
        if (self.parked_threads.load(.seq_cst) == 0 and
            self.active_workers.load(.acquire) >= self.workers.len)
        {
            @branchHint(.likely);
            return false;
        }
        return self.wakeOrSpawnPeersSlow(worker, want_peers);
    }

    noinline fn wakeOrSpawnPeersSlow(self: *Kernel, worker: *Worker, want_peers: u32) bool {
        @branchHint(.cold);
        var needs_submit = false;
        var i: u32 = 0;
        while (i < want_peers) : (i += 1) {
            if (self.parked_threads.load(.seq_cst) > 0) {
                if (self.wakeParkedWorker(worker)) {
                    needs_submit = true;
                    continue;
                }
            }
            if (self.active_workers.load(.acquire) < self.workers.len) {
                const handoff = worker.popLocal() orelse blk: {
                    const rn = worker.runnext.swap(0, .acq_rel);
                    break :blk if (rn != 0) sched.FiberId.fromU32(rn) else null;
                } orelse break;
                if (!self.trySpawnWorker(handoff)) {
                    worker.pushLocal(self, handoff);
                    break;
                }
                continue;
            }
            break;
        }
        return needs_submit;
    }

    fn scheduleWithCallerBusy(
        self: *Kernel,
        worker: *Worker,
        head: sched.FiberId,
        tail: sched.FiberId,
        caller_busy: bool,
    ) bool {
        _ = tail;
        const head_slot = self.slab.slotPtr(head.index());
        const rest_raw = head_slot.meta.queue_next;
        head_slot.meta.queue_next = sched.none_index;
        if (rest_raw != sched.none_index) {
            @branchHint(.unlikely);
            return self.scheduleBatch(worker, head, sched.FiberId.fromU32(rest_raw), caller_busy);
        }

        // Publish `head` (and displaced `prev_raw`, if any) with `.seq_cst` BEFORE
        // deciding whether to wake parked peers or lazily spawn cold workers,
        // eliminating TOCTOU missed-spawn races under `prev_raw != 0`.
        const prev_raw = worker.runnext.swap(head.toU32(), .seq_cst);
        if (prev_raw != 0) {
            worker.pushLocal(self, sched.FiberId.fromU32(prev_raw));
        }

        const want_peers = sched.SchedulePolicy.singlePeerWakeCount(caller_busy, prev_raw != 0);
        return self.wakeOrSpawnPeers(worker, want_peers);
    }

    noinline fn scheduleBatch(
        self: *Kernel,
        worker: *Worker,
        first: sched.FiberId,
        initial_rest: sched.FiberId,
        caller_busy: bool,
    ) bool {
        @branchHint(.cold);
        var count: u32 = 1;
        var cur_raw: u32 = initial_rest.toU32();
        while (cur_raw != sched.none_index) {
            const id = sched.FiberId.fromU32(cur_raw);
            const slot = self.slab.slotPtr(id.index());
            const next = slot.meta.queue_next;
            slot.meta.queue_next = sched.none_index;
            worker.pushLocal(self, id);
            count += 1;
            cur_raw = next;
        }
        const prev_raw = worker.runnext.swap(first.toU32(), .seq_cst);
        if (prev_raw != 0) {
            worker.pushLocal(self, sched.FiberId.fromU32(prev_raw));
            count += 1;
        }

        const want_peers = sched.SchedulePolicy.batchPeerWakeCount(count, caller_busy);
        return self.wakeOrSpawnPeers(worker, want_peers);
    }

    // =========================================================================
    // CQE Reaping, Idle Loop & PBUF_RING Release
    // =========================================================================

    const CqeDrainResult = struct {
        first_ready: ?sched.FiberId = null,
        spill_head: ?sched.FiberId = null,
        spill_tail: ?sched.FiberId = null,
        needs_submit: bool = false,
        exited: bool = false,
    };

    fn processCqeSlice(
        self: *Kernel,
        worker: *Worker,
        cqes: []const linux.io_uring_cqe,
        res: *CqeDrainResult,
        allow_direct_first: bool,
        allow_local_fifo: bool,
    ) void {
        const parked_snapshot = self.parked_threads.load(.monotonic);
        for (cqes) |cqe| {
            if (cqe.flags & linux.IORING_CQE_F_SKIP != 0) continue;
            switch (sched.CqeUserdata.decode(cqe.user_data)) {
                .unused => unreachable,
                .wakeup, .futex_wake, .close => {},
                .cleanup => @panic("std.zest.Uring: failed to deliver exit MSG_RING"),
                .exit => {
                    worker.exit_requested = true;
                    res.exited = true;
                    return;
                },
                .fiber_cancel => |target_id| {
                    const slot = self.slab.slotPtr(target_id.index());
                    // Generational ABA immunity: atomic acquire load avoids cross-thread
                    // data race with concurrent alloc/destroy on another worker.
                    if (slot.atomic_gen.load(.acquire) == target_id.gen()) {
                        const word = slot.cancel_status.load(.acquire);
                        if (sched.CancelStatusWord.isRequested(word) and
                            sched.CancelStatusWord.awaiting(word) == sched.CancelAwaiting.fromIoUringFd(worker.io_uring.fd))
                        {
                            // Cancel BOTH normal IO and PBUF_RING SQEs tagged with this FiberId.
                            const io_ud = sched.CqeUserdata.encodeFiberIo(target_id);
                            worker.enqueue().* = .{
                                .opcode = .ASYNC_CANCEL,
                                .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                                .ioprio = 0,
                                .fd = 0,
                                .off = 0,
                                .addr = io_ud,
                                .len = 0,
                                .rw_flags = 0,
                                .user_data = sched.CqeUserdata.wakeup,
                                .buf_index = 0,
                                .personality = 0,
                                .splice_fd_in = 0,
                                .addr3 = 0,
                                .resv = 0,
                            };
                            const pbuf_ud = sched.CqeUserdata.encodeFiberPbuf(target_id);
                            worker.enqueue().* = .{
                                .opcode = .ASYNC_CANCEL,
                                .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                                .ioprio = 0,
                                .fd = 0,
                                .off = 0,
                                .addr = pbuf_ud,
                                .len = 0,
                                .rw_flags = 0,
                                .user_data = sched.CqeUserdata.wakeup,
                                .buf_index = 0,
                                .personality = 0,
                                .splice_fd_in = 0,
                                .addr3 = 0,
                                .resv = 0,
                            };
                            const rx_ud = slot.multishot_rx_ud.load(.acquire);
                            if (rx_ud != 0) {
                                worker.enqueue().* = .{
                                    .opcode = .ASYNC_CANCEL,
                                    .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                                    .ioprio = 0,
                                    .fd = 0,
                                    .off = 0,
                                    .addr = rx_ud,
                                    .len = 0,
                                    .rw_flags = 0,
                                    .user_data = sched.CqeUserdata.wakeup,
                                    .buf_index = 0,
                                    .personality = 0,
                                    .splice_fd_in = 0,
                                    .addr3 = 0,
                                    .resv = 0,
                                };
                            }
                            res.needs_submit = true;
                        }
                    }
                },
                .fiber_io => |ready_id| {
                    const slot = self.slab.slotPtr(ready_id.index());
                    assert(slot.meta.gen == ready_id.gen());
                    assert(slot.meta.queue_next == sched.none_index);
                    slot.meta.recordIoCompletion(cqe.res, cqe.flags);
                    slot.meta.state = .ready;
                    self.recordReapedFiber(worker, ready_id, res, allow_direct_first, allow_local_fifo, parked_snapshot);
                },
                .fiber_pbuf => |ready_id| {
                    const slot = self.slab.slotPtr(ready_id.index());
                    assert(slot.meta.gen == ready_id.gen());
                    assert(slot.meta.queue_next == sched.none_index);
                    self.recordPbufCqe(worker, slot, cqe);
                    slot.meta.state = .ready;
                    self.recordReapedFiber(worker, ready_id, res, allow_direct_first, allow_local_fifo, parked_snapshot);
                },
                .multishot_recv => |rx_addr| {
                    self.handleMultishotRecvCqe(worker, rx_addr, cqe, res, allow_direct_first, allow_local_fifo, parked_snapshot);
                },
            }
        }
    }

    fn recordPbufCqe(self: *Kernel, worker: *Worker, slot: *FiberSlot, cqe: linux.io_uring_cqe) void {
        _ = self;
        const has_buf = (cqe.flags & linux.IORING_CQE_F_BUFFER) != 0;
        if (cqe.res > 0 and has_buf) {
            const bid: u16 = @intCast(cqe.flags >> 16);
            const bytes_len: u16 = @intCast(cqe.res);
            const has_more = (cqe.flags & linux.IORING_CQE_F_BUF_MORE) != 0;
            const offset = worker.pbuf.heads.consumeCqe(bid, bytes_len, has_more);
            _ = worker.pbuf.lease_state[bid].fetchAdd(sched.PbufLeaseWord.cqeRecvDelta(has_more), .acq_rel);
            worker.pbuf.local_served.store(worker.pbuf.local_served.load(.monotonic) + 1, .monotonic);
            slot.meta.recordPbufCompletion(
                cqe.res,
                cqe.flags,
                worker.index,
                bid,
                offset,
                bytes_len,
                worker.pbuf.mode,
                has_more,
            );
            return;
        }
        // Recycle `bid` on ANY `cqe.res <= 0` completion (EOF or error) that carried `IORING_CQE_F_BUFFER`.
        if (has_buf) {
            const bid: u16 = @intCast(cqe.flags >> 16);
            const has_more = (cqe.flags & linux.IORING_CQE_F_BUF_MORE) != 0;
            if (!has_more) {
                worker.pbuf.heads.resetBid(bid);
                const prev = worker.pbuf.lease_state[bid].fetchAdd(sched.PbufLeaseWord.sealed_bit, .acq_rel);
                if (sched.PbufLeaseWord.sealOnlyShouldReplenish(prev)) {
                    worker.pbuf.lease_state[bid].store(0, .release);
                    worker.pbuf.replenishLocal(bid);
                }
            }
        }
        slot.meta.recordIoCompletion(cqe.res, cqe.flags);
    }

    inline fn recordReapedFiber(
        self: *Kernel,
        worker: *Worker,
        ready_id: sched.FiberId,
        res: *CqeDrainResult,
        allow_direct_first: bool,
        allow_local_fifo: bool,
        parked_snapshot: u32,
    ) void {
        if (allow_direct_first and res.first_ready == null) {
            res.first_ready = ready_id;
            return;
        }
        if (allow_local_fifo and res.spill_head == null and
            worker.io_ready.tryPushLocal(ready_id, parked_snapshot) == .kept_local)
        {
            return;
        }
        if (res.spill_tail) |t| {
            self.slab.slotPtr(t.index()).meta.queue_next = ready_id.toU32();
            res.spill_tail = ready_id;
        } else {
            res.spill_head = ready_id;
            res.spill_tail = ready_id;
        }
    }

    /// Releases a `PBUF_RING` buffer lease; fast-paths local return with a single
    /// atomic RMW on `lease_state[bid]` and uses `return_mask` bitmask for
    /// cross-worker frees.
    pub fn releasePbufLease(self: *Kernel, owner_worker_idx: u16, bid: u16) void {
        const owner = &self.workers[owner_worker_idx];
        const cur_worker = Worker.current();
        const is_local = (cur_worker == owner);
        if (is_local) {
            @branchHint(.likely);
            owner.pbuf.local_returned.store(owner.pbuf.local_returned.load(.monotonic) + 1, .monotonic);
        } else {
            _ = owner.pbuf.remote_returned.fetchAdd(1, .release);
        }
        const prev = owner.pbuf.lease_state[bid].fetchSub(1, .acq_rel);
        if (sched.PbufLeaseWord.releaseShouldReplenish(prev)) {
            owner.pbuf.lease_state[bid].store(0, .release);
            if (is_local) {
                @branchHint(.likely);
                owner.pbuf.replenishLocal(bid);
            } else {
                _ = owner.pbuf.return_mask.fetchOr(@as(u64, 1) << @intCast(bid), .release);
            }
        }
    }

    noinline fn pollAfterSwitch(self: *Kernel, worker: *Worker) void {
        @branchHint(.cold);
        _ = worker.pbuf.drainReturns();
        const has_sq = worker.io_uring.sq_ready() > 0;
        if (worker.hasPendingKernelWork()) {
            worker.enterFlushEvents(if (has_sq) worker.io_uring.flush_sq() else 0);
        } else if (has_sq) {
            worker.submitCold();
        }
        if (worker.io_uring.cq_ready() > 0) {
            self.pollCqesSmall(worker);
        }
    }

    /// Small-stack CQE drain safe on tight 8 KiB fiber stacks (8 CQEs = 128 B).
    noinline fn pollCqesSmall(self: *Kernel, worker: *Worker) void {
        @branchHint(.cold);
        var res: CqeDrainResult = .{};
        while (true) {
            var cqes_buf: [8]linux.io_uring_cqe = undefined;
            const n = worker.io_uring.copy_cqes(&cqes_buf, 0) catch |err| switch (err) {
                error.SignalInterrupt => 0,
                else => |e| @panic(@errorName(e)),
            };
            if (n == 0) break;
            self.processCqeSlice(worker, cqes_buf[0..n], &res, false, false);
            if (res.exited) break;
        }
        if (res.spill_head) |h| {
            if (self.schedule(worker, h, res.spill_tail.?)) res.needs_submit = true;
        }
        if (res.needs_submit) worker.submitCold();
    }

    fn idle(self: *Kernel, worker: *Worker) void {
        var maybe_ready: ?sched.FiberId = null;
        while (true) {
            if (worker.exit_requested) return;
            while (maybe_ready orelse self.findReadyFiber(worker)) |ready_id| {
                self.yieldSwitchFrom(worker, ready_id, .none);
                maybe_ready = null;
                if (worker.exit_requested) return;
            }

            _ = worker.pbuf.drainReturns();

            if (worker.io_uring.sq_ready() == 0 and worker.io_uring.cq_ready() == 0 and
                !worker.hasPendingKernelWork() and self.active_workers.load(.monotonic) > 1)
            {
                var spins: u32 = 0;
                while (spins < idle_spin_iters) : (spins += 1) {
                    std.atomic.spinLoopHint();
                    if (worker.io_uring.cq_ready() > 0 or worker.hasPendingKernelWork()) break;
                    if (self.findReadyFiber(worker)) |ready_id| {
                        maybe_ready = ready_id;
                        break;
                    }
                }
                if (maybe_ready != null) continue;
            }

            if (worker.io_uring.cq_ready() == 0 and !worker.hasPendingKernelWork()) {
                _ = self.parked_threads.fetchAdd(1, .seq_cst);
                worker.parked.store(true, .seq_cst);

                if (worker.io_uring.cq_ready() > 0 or worker.hasPendingKernelWork()) {
                    if (worker.parked.swap(false, .acq_rel)) {
                        _ = self.parked_threads.fetchSub(1, .seq_cst);
                    }
                    if (worker.hasPendingKernelWork()) {
                        worker.enterFlushEvents(if (worker.io_uring.sq_ready() > 0) worker.io_uring.flush_sq() else 0);
                    } else if (worker.io_uring.sq_ready() > 0) {
                        worker.submitCold();
                    }
                } else if (self.findReadyFiber(worker)) |ready_id| {
                    if (worker.parked.swap(false, .acq_rel)) {
                        _ = self.parked_threads.fetchSub(1, .seq_cst);
                    }
                    worker.needs_wakeup_submit = false;
                    if (worker.io_uring.sq_ready() > 0) worker.submitCold();
                    maybe_ready = ready_id;
                    continue;
                } else {
                    _ = worker.io_uring.submit_and_wait(1) catch |err| switch (err) {
                        error.SignalInterrupt => {},
                        else => |e| @panic(@errorName(e)),
                    };
                    if (worker.parked.swap(false, .acq_rel)) {
                        _ = self.parked_threads.fetchSub(1, .seq_cst);
                    }
                }
            } else {
                if (worker.hasPendingKernelWork()) {
                    worker.enterFlushEvents(if (worker.io_uring.sq_ready() > 0) worker.io_uring.flush_sq() else 0);
                } else if (worker.io_uring.sq_ready() > 0) {
                    worker.submitCold();
                }
            }

            var res: CqeDrainResult = .{};
            // Only keep CQE-woken fibers in the unstealable local `io_ready` FIFO in
            // single-worker mode; multi-worker pools always publish beyond `first_ready`
            // into stealable `runq`/`runnext` to guarantee work conservation.
            const use_local_fifo = (self.workers.len == 1);
            while (true) {
                var cqes_buf: [256]linux.io_uring_cqe = undefined;
                const n = worker.io_uring.copy_cqes(&cqes_buf, 0) catch |err| switch (err) {
                    error.SignalInterrupt => 0,
                    else => |e| @panic(@errorName(e)),
                };
                if (n == 0) break;
                self.processCqeSlice(worker, cqes_buf[0..n], &res, true, use_local_fifo);
                if (res.exited) return;
            }
            maybe_ready = res.first_ready;
            if (res.spill_head) |h| {
                // `idle()` has already claimed `res.first_ready` into `maybe_ready` and will
                // switch directly into it, so pass `caller_busy = true` when waking peers!
                if (self.scheduleWithCallerBusy(worker, h, res.spill_tail.?, maybe_ready != null)) {
                    res.needs_submit = true;
                }
            }
            // Submit unconditionally when `res.needs_submit` is true so queued
            // `ASYNC_CANCEL` / `MSG_RING` SQEs never sit unsubmitted when `maybe_ready == null`.
            if (res.needs_submit) worker.submitCold();
        }
    }

    // =========================================================================
    // Cancellation & CancelRegion
    // =========================================================================

    pub fn changeCancelAwaiting(slot: *FiberSlot, old_aw: u31, new_aw: u31) bool {
        const delta = sched.CancelStatusWord.changeDelta(old_aw, new_aw);
        const old_word = slot.cancel_status.fetchAdd(delta, .acq_rel);
        assert(sched.CancelStatusWord.awaiting(old_word) == old_aw);
        return sched.CancelStatusWord.isRequested(old_word);
    }

    pub fn checkCancel(self: *Kernel) Io.Cancelable!void {
        const worker = Worker.current();
        const id = worker.current_fiber;
        const slot = self.slab.slotPtr(id.index());
        if (!slot.meta.cancel_protection.isBlocked()) {
            const word = slot.cancel_status.load(.monotonic);
            assert(sched.CancelStatusWord.awaiting(word) == sched.CancelAwaiting.nothing);
            if (sched.CancelStatusWord.isRequested(word)) {
                @branchHint(.unlikely);
                slot.meta.cancel_protection.acknowledge();
                return error.Canceled;
            }
        }
    }

    pub fn recancel(self: *Kernel) void {
        const slot = self.slab.slotPtr(Worker.current().current_fiber.index());
        slot.meta.cancel_protection.recancel();
    }

    pub fn swapCancelProtection(self: *Kernel, new: Io.CancelProtection) Io.CancelProtection {
        const slot = self.slab.slotPtr(Worker.current().current_fiber.index());
        const old: Io.CancelProtection = if (slot.meta.cancel_protection.user_blocked) .blocked else .unblocked;
        slot.meta.cancel_protection.user_blocked = (new == .blocked);
        return old;
    }

    pub fn requestCancel(self: *Kernel, target_id: sched.FiberId) void {
        const slot = self.slab.slotPtr(target_id.index());
        const old_word = slot.cancel_status.fetchOr(sched.CancelStatusWord.requested_bit, .acq_rel);
        if (sched.CancelStatusWord.isRequested(old_word)) return;
        const aw = sched.CancelStatusWord.awaiting(old_word);
        if (aw == sched.CancelAwaiting.nothing) return;
        if (aw == sched.CancelAwaiting.group) {
            const g: *Io.Group = @ptrFromInt(slot.meta.awaiting_group_token);
            if (self.groupCancel(g, null)) {
                slot.meta.awaiting_group_token = 0;
                slot.meta.queue_next = sched.none_index;
                slot.meta.state = .ready;
                const worker = Worker.current();
                if (self.schedule(worker, target_id, target_id)) worker.submitCold();
            }
            return;
        }
        if (sched.CancelAwaiting.toFutexBucket(aw)) |bucket_idx| {
            const bucket = &self.futex_buckets[bucket_idx];
            bucket.mutex.lock();
            const cur_word = slot.cancel_status.load(.acquire);
            if (sched.CancelStatusWord.awaiting(cur_word) == aw) {
                const prev_meta = if (slot.meta.futex_prev != sched.none_index) &self.slab.slotPtr(slot.meta.futex_prev).meta else null;
                const next_meta = if (slot.meta.futex_next != sched.none_index) &self.slab.slotPtr(slot.meta.futex_next).meta else null;
                bucket.state.unlink(target_id.index(), &slot.meta, prev_meta, next_meta);
                _ = changeCancelAwaiting(slot, aw, sched.CancelAwaiting.nothing);
                slot.meta.queue_next = sched.none_index;
                bucket.mutex.unlock();
                const worker = Worker.current();
                if (self.schedule(worker, target_id, target_id)) worker.submitCold();
            } else {
                bucket.mutex.unlock();
            }
            return;
        }
        const awaiting_fd = sched.CancelAwaiting.toIoUringFd(aw);
        const worker = Worker.current();
        if (worker.io_uring.fd == awaiting_fd) {
            worker.enqueue().* = .{
                .opcode = .ASYNC_CANCEL,
                .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                .ioprio = 0,
                .fd = 0,
                .off = 0,
                .addr = sched.CqeUserdata.encodeFiberIo(target_id),
                .len = 0,
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.wakeup,
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            worker.enqueue().* = .{
                .opcode = .ASYNC_CANCEL,
                .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                .ioprio = 0,
                .fd = 0,
                .off = 0,
                .addr = sched.CqeUserdata.encodeFiberPbuf(target_id),
                .len = 0,
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.wakeup,
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            const rx_ud = slot.multishot_rx_ud.load(.acquire);
            if (rx_ud != 0) {
                worker.enqueue().* = .{
                    .opcode = .ASYNC_CANCEL,
                    .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                    .ioprio = 0,
                    .fd = 0,
                    .off = 0,
                    .addr = rx_ud,
                    .len = 0,
                    .rw_flags = 0,
                    .user_data = sched.CqeUserdata.wakeup,
                    .buf_index = 0,
                    .personality = 0,
                    .splice_fd_in = 0,
                    .addr3 = 0,
                    .resv = 0,
                };
            }
        } else {
            worker.enqueue().* = .{
                .opcode = .MSG_RING,
                .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                .ioprio = 0,
                .fd = awaiting_fd,
                .off = sched.CqeUserdata.encodeFiberCancel(target_id),
                .addr = @backingInt(linux.IORING_MSG_RING_COMMAND.DATA),
                .len = 0,
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.wakeup,
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
        }
        worker.submitCold();
    }

    pub const CancelRegion = struct {
        kernel: *Kernel,
        fiber_id: sched.FiberId,
        slot: *FiberSlot,
        enabled: bool,
        awaiting: u31,

        pub fn init(kernel: *Kernel) CancelRegion {
            return initWithWorker(kernel, Worker.current());
        }

        pub inline fn initWithWorker(kernel: *Kernel, worker: *Worker) CancelRegion {
            const id = worker.current_fiber;
            const slot = kernel.slab.slotPtr(id.index());
            return .{
                .kernel = kernel,
                .fiber_id = id,
                .slot = slot,
                .enabled = !slot.meta.cancel_protection.isBlocked(),
                .awaiting = sched.CancelAwaiting.nothing,
            };
        }

        pub fn deinit(self: *CancelRegion) void {
            if (self.enabled) {
                @branchHint(.likely);
                _ = changeCancelAwaiting(self.slot, self.awaiting, sched.CancelAwaiting.nothing);
            }
            self.* = undefined;
        }

        pub fn awaitTarget(self: *CancelRegion, target: u31) Io.Cancelable!void {
            if (!self.enabled) {
                @branchHint(.unlikely);
                return;
            }
            if (changeCancelAwaiting(self.slot, self.awaiting, target)) {
                @branchHint(.unlikely);
                if (target != sched.CancelAwaiting.nothing) {
                    _ = changeCancelAwaiting(self.slot, target, sched.CancelAwaiting.nothing);
                }
                self.slot.meta.cancel_protection.acknowledge();
                self.enabled = false;
                self.awaiting = sched.CancelAwaiting.nothing;
                return error.Canceled;
            }
            self.awaiting = target;
        }

        pub fn awaitIoUring(self: *CancelRegion) Io.Cancelable!*Worker {
            const worker = Worker.current();
            try self.awaitTarget(sched.CancelAwaiting.fromIoUringFd(worker.io_uring.fd));
            return worker;
        }

        pub inline fn errno(self: *const CancelRegion) linux.E {
            return linux.errno(self.slot.meta.io_result);
        }
    };

    // =========================================================================
    // Userspace 128-Shard Futex + Timed Kernel Futex
    // =========================================================================

    fn handleFutexWait(
        self: *Kernel,
        worker: *Worker,
        waiter_id: sched.FiberId,
        wait: sched.SwitchAction.FutexWaitArgs,
    ) void {
        const slot = self.slab.slotPtr(waiter_id.index());
        assert(slot.meta.queue_next == sched.none_index);
        const bucket_idx = sched.futexBucketIndex(wait.addr);
        const bucket = &self.futex_buckets[bucket_idx];
        const cancelable = wait.cancelable and !slot.meta.cancel_protection.isBlocked();
        const word_ptr: *const u32 = @ptrFromInt(wait.addr);

        bucket.mutex.lock();
        if (@atomicLoad(u32, word_ptr, .acquire) != wait.expected) {
            bucket.mutex.unlock();
            slot.meta.state = .ready;
            if (self.schedule(worker, waiter_id, waiter_id)) worker.submitCold();
            return;
        }
        const tail_meta = if (bucket.state.tail != sched.none_index)
            &self.slab.slotPtr(bucket.state.tail).meta
        else
            null;
        bucket.state.pushBack(waiter_id.index(), &slot.meta, tail_meta, wait.addr, cancelable);
        if (cancelable) {
            const tag = sched.CancelAwaiting.fromFutexBucket(bucket_idx);
            if (changeCancelAwaiting(slot, sched.CancelAwaiting.nothing, tag)) {
                const prev_meta = if (slot.meta.futex_prev != sched.none_index) &self.slab.slotPtr(slot.meta.futex_prev).meta else null;
                const next_meta = if (slot.meta.futex_next != sched.none_index) &self.slab.slotPtr(slot.meta.futex_next).meta else null;
                bucket.state.unlink(waiter_id.index(), &slot.meta, prev_meta, next_meta);
                _ = changeCancelAwaiting(slot, tag, sched.CancelAwaiting.nothing);
                slot.meta.queue_next = sched.none_index;
                bucket.mutex.unlock();
                if (self.schedule(worker, waiter_id, waiter_id)) worker.submitCold();
                return;
            }
        }
        bucket.mutex.unlock();
    }

    pub fn futexWait(self: *Kernel, ptr: *const u32, expected: u32, timeout: Io.Timeout) Io.Cancelable!void {
        if (timeout != .none) {
            @branchHint(.unlikely);
            return self.futexWaitTimed(ptr, expected, timeout);
        }
        try self.checkCancel();
        if (@atomicLoad(u32, ptr, .acquire) != expected) return;
        self.yieldSwitch(null, .{ .futex_wait = .{
            .addr = @intFromPtr(ptr),
            .expected = expected,
            .cancelable = true,
        } });
        return self.checkCancel();
    }

    pub fn futexWaitUncancelable(self: *Kernel, ptr: *const u32, expected: u32) void {
        if (@atomicLoad(u32, ptr, .acquire) != expected) return;
        self.yieldSwitch(null, .{ .futex_wait = .{
            .addr = @intFromPtr(ptr),
            .expected = expected,
            .cancelable = false,
        } });
    }

    noinline fn futexWaitTimed(self: *Kernel, ptr: *const u32, expected: u32, timeout: Io.Timeout) Io.Cancelable!void {
        @branchHint(.cold);
        try self.checkCancel();
        const timespec: linux.kernel_timespec, const clock: Io.Clock, const timeout_flags: u32 = switch (timeout) {
            .none => unreachable,
            .duration => |d| blk: {
                const ns = @max(d.raw.toNanoseconds(), 0);
                break :blk .{
                    .{ .sec = @intCast(@divFloor(ns, std.time.ns_per_s)), .nsec = @intCast(@mod(ns, std.time.ns_per_s)) },
                    d.clock,
                    0,
                };
            },
            .deadline => |d| blk: {
                const ns = d.raw.toNanoseconds();
                break :blk .{
                    .{ .sec = @intCast(@divFloor(ns, std.time.ns_per_s)), .nsec = @intCast(@mod(ns, std.time.ns_per_s)) },
                    d.clock,
                    linux.IORING_TIMEOUT_ABS,
                };
            },
        };
        const bucket = &self.futex_buckets[sched.futexBucketIndex(@intFromPtr(ptr))];
        bucket.mutex.lock();
        if (@atomicLoad(u32, ptr, .acquire) != expected) {
            bucket.mutex.unlock();
            return;
        }
        bucket.state.kernel_waiters += 1;
        bucket.mutex.unlock();
        defer {
            bucket.mutex.lock();
            bucket.state.kernel_waiters -= 1;
            bucket.mutex.unlock();
        }

        var cr = CancelRegion.init(self);
        defer cr.deinit();
        const worker = try cr.awaitIoUring();
        const wait_sqe, const timeout_sqe = worker.enqueuePair();
        wait_sqe.* = .{
            .opcode = .FUTEX_WAIT,
            .flags = linux.IOSQE_IO_LINK,
            .ioprio = 0,
            .fd = @bitCast(linux.FUTEX2_FLAGS{ .size = .U32, .private = true }),
            .off = expected,
            .addr = @intFromPtr(ptr),
            .len = 0,
            .rw_flags = 0,
            .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
            .buf_index = 0,
            .personality = 0,
            .splice_fd_in = 0,
            .addr3 = std.math.maxInt(u32),
            .resv = 0,
        };
        timeout_sqe.* = .{
            .opcode = .LINK_TIMEOUT,
            .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
            .ioprio = 0,
            .fd = 0,
            .off = 0,
            .addr = @intFromPtr(&timespec),
            .len = 1,
            .rw_flags = timeout_flags | @as(u32, switch (clock) {
                .real => linux.IORING_TIMEOUT_REALTIME,
                .boot => linux.IORING_TIMEOUT_BOOTTIME,
                else => 0,
            }),
            .user_data = sched.CqeUserdata.wakeup,
            .buf_index = 0,
            .personality = 0,
            .splice_fd_in = 0,
            .addr3 = 0,
            .resv = 0,
        };
        self.yieldSwitch(null, .none);
        if (cr.errno() == .CANCELED) {
            try cr.awaitTarget(sched.CancelAwaiting.nothing);
        }
    }

    pub fn futexWake(self: *Kernel, ptr: *const u32, max_waiters: u32) void {
        if (max_waiters == 0) return;
        const addr = @intFromPtr(ptr);
        const bucket_idx = sched.futexBucketIndex(addr);
        const bucket = &self.futex_buckets[bucket_idx];

        var woken_head: ?sched.FiberId = null;
        var woken_tail: ?sched.FiberId = null;
        var woken_count: u32 = 0;

        bucket.mutex.lock();
        var cur = bucket.state.head;
        while (cur != sched.none_index) {
            const slot = self.slab.slotPtr(cur);
            const next = slot.meta.futex_next;
            if (slot.meta.futex_addr == addr) {
                const was_cancelable = slot.meta.futex_cancelable;
                const prev_meta = if (slot.meta.futex_prev != sched.none_index) &self.slab.slotPtr(slot.meta.futex_prev).meta else null;
                const next_meta = if (next != sched.none_index) &self.slab.slotPtr(next).meta else null;
                bucket.state.unlink(cur, &slot.meta, prev_meta, next_meta);
                slot.meta.queue_next = sched.none_index;
                if (was_cancelable) {
                    _ = changeCancelAwaiting(slot, sched.CancelAwaiting.fromFutexBucket(bucket_idx), sched.CancelAwaiting.nothing);
                }
                const wid = sched.FiberId.fromParts(@intCast(cur), slot.meta.gen);
                if (woken_tail) |t| {
                    self.slab.slotPtr(t.index()).meta.queue_next = wid.toU32();
                    woken_tail = wid;
                } else {
                    woken_head = wid;
                    woken_tail = wid;
                }
                woken_count += 1;
                if (woken_count == max_waiters) break;
            }
            cur = next;
        }
        const has_kernel_waiters = bucket.state.kernel_waiters > 0;
        bucket.mutex.unlock();

        const worker = Worker.current();
        var needs_submit = false;
        if (woken_head) |h| {
            if (self.schedule(worker, h, woken_tail.?)) needs_submit = true;
        }
        if (has_kernel_waiters and woken_count < max_waiters) {
            @branchHint(.unlikely);
            worker.enqueue().* = .{
                .opcode = .FUTEX_WAKE,
                .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                .ioprio = 0,
                .fd = @bitCast(linux.FUTEX2_FLAGS{ .size = .U32, .private = true }),
                .off = max_waiters - woken_count,
                .addr = addr,
                .len = 0,
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.futex_wake,
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = std.math.maxInt(u32),
                .resv = 0,
            };
            needs_submit = true;
        }
        if (needs_submit) worker.submitCold();
    }

    // =========================================================================
    // Structured Group Synchronization (u32 FiberId Links + Shard-Futex Mutex)
    // =========================================================================

    const group_token_cancel_bit: u64 = 1 << 0;
    const group_token_delayed_bit: u64 = 1 << 1;
    const group_token_has_head_bit: u64 = 1 << 2;
    const group_token_draining: u64 = std.math.maxInt(u64);
    const group_state_locked_bit: u64 = 1 << 0;
    const group_state_contended_bit: u64 = 1 << 1;

    inline fn groupTokenPtr(g: *Io.Group) *u64 {
        return @ptrCast(&g.token.raw);
    }

    inline fn groupStatePtr(g: *Io.Group) *u64 {
        return @ptrCast(&g.state);
    }

    fn groupFutexShard(self: *Kernel, g: *Io.Group) *std.atomic.Value(u32) {
        const shift: std.math.Log2Int(usize) = comptime @intCast(@as(usize, @bitSizeOf(usize)) - std.math.log2_int(usize, group_futex_shards));
        const h = (@intFromPtr(g) >> 4) *% 0x9e3779b97f4a7c15;
        return &self.group_futexes[h >> shift].gen;
    }

    fn groupLock(self: *Kernel, g: *Io.Group) void {
        const sp = groupStatePtr(g);
        const old = @atomicRmw(u64, sp, .Or, group_state_locked_bit, .acquire);
        if ((old & group_state_locked_bit) == 0) {
            @branchHint(.likely);
            return;
        }
        if ((old & group_state_contended_bit) == 0) {
            for (0..64) |_| {
                std.atomic.spinLoopHint();
                if ((@atomicLoad(u64, sp, .monotonic) & group_state_locked_bit) == 0) {
                    const retry = @atomicRmw(u64, sp, .Or, group_state_locked_bit, .acquire);
                    if ((retry & group_state_locked_bit) == 0) return;
                }
            }
        }
        const shard = self.groupFutexShard(g);
        while (true) {
            const gen = shard.load(.acquire);
            const cur = @atomicRmw(u64, sp, .Or, group_state_locked_bit | group_state_contended_bit, .acq_rel);
            if ((cur & group_state_locked_bit) == 0) return;
            osFutexWait(&shard.raw, gen);
        }
    }

    fn groupUnlock(self: *Kernel, g: *Io.Group) void {
        const shard = self.groupFutexShard(g);
        const sp = groupStatePtr(g);
        const old = @atomicRmw(u64, sp, .And, ~(group_state_locked_bit | group_state_contended_bit), .release);
        assert((old & group_state_locked_bit) != 0);
        if ((old & group_state_contended_bit) != 0) {
            _ = shard.fetchAdd(1, .release);
            osFutexWake(&shard.raw, std.math.maxInt(i32));
        }
    }

    inline fn makeGroupToken(cancel_req: bool, delayed: bool, head_idx: u32) u64 {
        var word: u64 = 0;
        if (cancel_req) word |= group_token_cancel_bit;
        if (delayed) word |= group_token_delayed_bit;
        if (head_idx != sched.none_index) {
            word |= group_token_has_head_bit | (@as(u64, head_idx) << 32);
        }
        return word;
    }

    inline fn groupTokenHead(word: u64) u32 {
        return if ((word & group_token_has_head_bit) != 0) @truncate(word >> 32) else sched.none_index;
    }

    fn groupAddMember(self: *Kernel, g: *Io.Group, id: sched.FiberId) void {
        const tp = groupTokenPtr(g);
        const slot = self.slab.slotPtr(id.index());
        while (true) {
            self.groupLock(g);
            const tok = @atomicLoad(u64, tp, .monotonic);
            if (tok == group_token_draining) {
                self.groupUnlock(g);
                while (@atomicLoad(u64, tp, .acquire) == group_token_draining) std.atomic.spinLoopHint();
                continue;
            }
            defer self.groupUnlock(g);
            if ((tok & group_token_cancel_bit) != 0) {
                slot.cancel_status.store(sched.CancelStatusWord.encode(true, sched.CancelAwaiting.nothing), .monotonic);
            }
            const old_head = groupTokenHead(tok);
            slot.meta.group_prev = sched.none_index;
            slot.meta.group_next = old_head;
            if (old_head != sched.none_index) {
                self.slab.slotPtr(old_head).meta.group_prev = id.index();
            }
            @atomicStore(u64, tp, makeGroupToken(
                (tok & group_token_cancel_bit) != 0,
                (tok & group_token_delayed_bit) != 0,
                id.index(),
            ), .monotonic);
            return;
        }
    }

    fn groupRemoveMember(self: *Kernel, g: *Io.Group, id: sched.FiberId) ?sched.FiberId {
        self.groupLock(g);
        const tp = groupTokenPtr(g);
        const sp = groupStatePtr(g);
        const tok = @atomicLoad(u64, tp, .monotonic);
        const slot = self.slab.slotPtr(id.index());

        if (slot.meta.group_next != sched.none_index) {
            self.slab.slotPtr(slot.meta.group_next).meta.group_prev = slot.meta.group_prev;
        }
        if (slot.meta.group_prev != sched.none_index) {
            self.slab.slotPtr(slot.meta.group_prev).meta.group_next = slot.meta.group_next;
            slot.meta.group_prev = sched.none_index;
            slot.meta.group_next = sched.none_index;
            self.groupUnlock(g);
            return null;
        } else if (slot.meta.group_next != sched.none_index) {
            const new_head = slot.meta.group_next;
            slot.meta.group_next = sched.none_index;
            @atomicStore(u64, tp, makeGroupToken(
                (tok & group_token_cancel_bit) != 0,
                (tok & group_token_delayed_bit) != 0,
                new_head,
            ), .monotonic);
            self.groupUnlock(g);
            return null;
        }

        // Last member exited!
        const awaiter_id = sched.FiberId.fromU32(@truncate(@atomicLoad(u64, sp, .monotonic) >> 32));
        if (awaiter_id.isValid()) {
            _ = @atomicRmw(u64, sp, .And, 0x0000_0000_FFFF_FFFF, .monotonic);
            const aw_slot = self.slab.slotPtr(awaiter_id.index());
            if (aw_slot.meta.awaiting_group_uncancelable) {
                @atomicStore(u64, tp, 0, .release);
                aw_slot.meta.awaiting_group_token = 0;
                aw_slot.meta.state = .ready;
                self.groupUnlock(g);
                return awaiter_id;
            }
            if (!changeCancelAwaiting(aw_slot, sched.CancelAwaiting.group, sched.CancelAwaiting.nothing) or
                (tok & group_token_cancel_bit) != 0)
            {
                @atomicStore(u64, tp, 0, .release);
                aw_slot.meta.awaiting_group_token = 0;
                aw_slot.meta.state = .ready;
                self.groupUnlock(g);
                return awaiter_id;
            }
            // Race with `requestCancel`: keep `aw_slot.meta.awaiting_group_token` alive.
            @atomicStore(u64, tp, group_token_delayed_bit, .monotonic);
            self.groupUnlock(g);
            return null;
        }

        // No awaiter: publish draining sentinel, release lock, then clear token to 0.
        @atomicStore(u64, tp, group_token_draining, .monotonic);
        self.groupUnlock(g);
        @atomicStore(u64, tp, 0, .release);
        return null;
    }

    fn groupRegisterAwaiter(self: *Kernel, g: *Io.Group, awaiter_id: sched.FiberId, cancelable: bool) bool {
        const aw_slot = self.slab.slotPtr(awaiter_id.index());
        assert(aw_slot.meta.queue_next == sched.none_index);
        aw_slot.meta.awaiting_group_token = @intFromPtr(g);
        aw_slot.meta.awaiting_group_uncancelable = !cancelable;
        aw_slot.meta.state = .parked_group;
        const old = @atomicRmw(u64, groupStatePtr(g), .Or, @as(u64, awaiter_id.toU32()) << 32, .monotonic);
        assert((old >> 32) == 0);
        if (!cancelable) return false;
        return changeCancelAwaiting(aw_slot, sched.CancelAwaiting.nothing, sched.CancelAwaiting.group);
    }

    fn groupAwait(self: *Kernel, g: *Io.Group, awaiter_id: sched.FiberId) bool {
        const tp = groupTokenPtr(g);
        self.groupLock(g);
        const tok = @atomicLoad(u64, tp, .monotonic);
        if (tok == group_token_draining) {
            self.groupUnlock(g);
            while (@atomicLoad(u64, tp, .acquire) == group_token_draining) std.atomic.spinLoopHint();
            return true;
        }
        defer self.groupUnlock(g);
        if (groupTokenHead(tok) != sched.none_index) {
            const aw_slot = self.slab.slotPtr(awaiter_id.index());
            if (aw_slot.meta.cancel_protection.isBlocked()) {
                _ = self.groupRegisterAwaiter(g, awaiter_id, false);
            } else if (self.groupRegisterAwaiter(g, awaiter_id, true)) {
                _ = changeCancelAwaiting(aw_slot, sched.CancelAwaiting.group, sched.CancelAwaiting.nothing);
                aw_slot.meta.awaiting_group_uncancelable = true;
                assert(!self.groupCancelLocked(g, null));
            }
            return false;
        }
        return true;
    }

    fn groupCancel(self: *Kernel, g: *Io.Group, maybe_awaiter: ?sched.FiberId) bool {
        const tp = groupTokenPtr(g);
        self.groupLock(g);
        if (@atomicLoad(u64, tp, .monotonic) == group_token_draining) {
            self.groupUnlock(g);
            while (@atomicLoad(u64, tp, .acquire) == group_token_draining) std.atomic.spinLoopHint();
            return true;
        }
        defer self.groupUnlock(g);
        return self.groupCancelLocked(g, maybe_awaiter);
    }

    fn groupCancelLocked(self: *Kernel, g: *Io.Group, maybe_awaiter: ?sched.FiberId) bool {
        const tp = groupTokenPtr(g);
        const tok = @atomicRmw(u64, tp, .Or, group_token_cancel_bit, .monotonic);
        if ((tok & group_token_cancel_bit) != 0) return false;
        var cur = groupTokenHead(tok);
        if (cur != sched.none_index) {
            while (cur != sched.none_index) {
                const slot = self.slab.slotPtr(cur);
                const next = slot.meta.group_next;
                const mid = sched.FiberId.fromParts(@intCast(cur), slot.meta.gen);
                self.requestCancel(mid);
                cur = next;
            }
            if (maybe_awaiter) |aw| _ = self.groupRegisterAwaiter(g, aw, false);
            return false;
        }
        @atomicStore(u64, tp, 0, .release);
        return if (maybe_awaiter != null) true else (tok & group_token_delayed_bit) != 0;
    }

    // =========================================================================
    // Direct Low-Level io_uring Operations (Zero-VTable)
    // =========================================================================

    pub fn closeAsync(self: *Kernel, fd: fd_t) void {
        _ = self;
        const worker = Worker.current();
        worker.enqueue().* = .{
            .opcode = .CLOSE,
            .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
            .ioprio = 0,
            .fd = fd,
            .off = 0,
            .addr = 0,
            .len = 0,
            .rw_flags = 0,
            .user_data = sched.CqeUserdata.close,
            .buf_index = 0,
            .personality = 0,
            .splice_fd_in = 0,
            .addr3 = 0,
            .resv = 0,
        };
    }

    pub fn closeSync(self: *Kernel, fd: fd_t) void {
        const worker = Worker.current();
        const id = worker.current_fiber;
        worker.enqueue().* = .{
            .opcode = .CLOSE,
            .flags = 0,
            .ioprio = 0,
            .fd = fd,
            .off = 0,
            .addr = 0,
            .len = 0,
            .rw_flags = 0,
            .user_data = sched.CqeUserdata.encodeFiberIo(id),
            .buf_index = 0,
            .personality = 0,
            .splice_fd_in = 0,
            .addr3 = 0,
            .resv = 0,
        };
        self.yieldSwitch(null, .none);
    }

    pub const RawProvidedRecv = struct {
        handle: sched.ProvidedPacketHandle,
        data: []const u8,
        fallback_buf: ?[]u8,
    };

    /// Compact 12-byte completion entry buffered inside `RecvStream` when a
    /// persistent `IORING_RECV_MULTISHOT` CQE arrives.
    pub const RecvStreamEntry = struct {
        res: i32 = 0,
        bid: u16 = 0,
        offset: u16 = 0,
        owner_worker: u16 = 0,
        /// Packed bits: bit 0 = `has_buffer`, bit 1 = `has_more_buf`, bits 2..3 = `PbufMode`.
        meta_flags: u8 = 0,
        _pad: u8 = 0,

        inline fn makeBuffer(
            len: u16,
            bid: u16,
            offset: u16,
            owner_worker: u16,
            mode: sched.PbufMode,
            has_more_buf: bool,
        ) RecvStreamEntry {
            const mf: u8 = 1 |
                (@as(u8, @intFromBool(has_more_buf)) << 1) |
                (@as(u8, @backingInt(mode)) << 2);
            return .{
                .res = len,
                .bid = bid,
                .offset = offset,
                .owner_worker = owner_worker,
                .meta_flags = mf,
            };
        }

        inline fn makeStatus(res: i32, owner_worker: u16, mode: sched.PbufMode) RecvStreamEntry {
            return .{
                .res = res,
                .owner_worker = owner_worker,
                .meta_flags = @as(u8, @backingInt(mode)) << 2,
            };
        }

        inline fn hasBuffer(self: RecvStreamEntry) bool {
            return (self.meta_flags & 1) != 0;
        }

        inline fn hasMoreBuf(self: RecvStreamEntry) bool {
            return (self.meta_flags & 2) != 0;
        }

        inline fn pbufMode(self: RecvStreamEntry) sched.PbufMode {
            return @enumFromInt(@as(u8, self.meta_flags >> 2));
        }
    };

    const RecvStreamOverflow = struct {
        mutex: OsMutex = .init,
        head: usize = 0,
        items: std.ArrayListUnmanaged(RecvStreamEntry) = .empty,
    };

    /// Persistent `IORING_RECV_MULTISHOT` receive stream backed by a worker's
    /// `IORING_REGISTER_PBUF_RING`.
    ///
    /// Why: Eliminates per-request `IORING_OP_RECV` SQE submission, `CancelRegion`
    /// atomic churn, and kernel poll re-arming by keeping a single multishot RECV
    /// armed across the lifetime of a socket connection until `!IORING_CQE_F_MORE`.
    /// Compact 64-byte layout fits in a single cache line and keeps 8 KiB
    /// connection fiber stacks strictly within 1 OS page (4 KiB RSS).
    ///
    /// Pinning invariant: Once `nextRaw()` arms the multishot SQE, `RecvStream`
    /// MUST stay at a stable memory address until `deinit()` returns (which
    /// cancels any armed SQE and waits for the terminal `!IORING_CQE_F_MORE` CQE).
    pub const RecvStream = struct {
        const ring_cap: u32 = 2;
        const ring_mask: u32 = ring_cap - 1;
        /// Two-phase parking bit in `waiter` (bit 32, strictly disjoint from all
        /// 32 bits of `FiberId`). While set, `handleMultishotRecvCqe` swaps
        /// `waiter` to `0` to signal arrival WITHOUT scheduling the fiber yet,
        /// preventing stack UAF on `RecvStream` and `cancel_status` races while
        /// `handleMultishotWait` finishes its Dekker check.
        const waiter_parking_bit: u64 = 1 << 32;

        kernel: *Kernel,
        overflow: std.atomic.Value(?*RecvStreamOverflow) = .init(null),
        /// Packed `{ waiter_parking_bit: bit 32, fiber_id: bits 0..31 }` (`0` = none).
        waiter: std.atomic.Value(u64) = .init(0),
        fd: fd_t,
        head: std.atomic.Value(u32) = .init(0),
        tail: std.atomic.Value(u32) = .init(0),
        owner_worker: u16 = 0,
        armed: std.atomic.Value(bool) = .init(false),
        has_overflow: std.atomic.Value(bool) = .init(false),
        terminal_oom: std.atomic.Value(bool) = .init(false),
        multishot_unsupported: bool = false,
        ring: [ring_cap]RecvStreamEntry = undefined,

        comptime {
            assert(@alignOf(RecvStream) >= 8);
        }

        pub fn init(kernel: *Kernel, fd: fd_t) RecvStream {
            return .{ .kernel = kernel, .fd = fd };
        }

        /// Full `.seq_cst` Dekker check (sound on x86_64, aarch64, and riscv64).
        inline fn hasQueued(self: *const RecvStream) bool {
            if (self.head.load(.seq_cst) != self.tail.load(.seq_cst)) return true;
            if (self.has_overflow.load(.seq_cst)) return true;
            return self.terminal_oom.load(.seq_cst);
        }

        fn pushEntryFromOwner(self: *RecvStream, entry: RecvStreamEntry) error{OutOfMemory}!void {
            if (!self.has_overflow.load(.monotonic)) {
                const t = self.tail.load(.monotonic);
                const h = self.head.load(.acquire);
                if (t -% h < ring_cap) {
                    @branchHint(.likely);
                    self.ring[t & ring_mask] = entry;
                    self.tail.store(t +% 1, .seq_cst);
                    return;
                }
            }
            return self.pushOverflowCold(entry);
        }

        noinline fn pushOverflowCold(self: *RecvStream, entry: RecvStreamEntry) error{OutOfMemory}!void {
            @branchHint(.cold);
            const ov = self.overflow.load(.acquire) orelse blk: {
                const fresh = self.kernel.allocator().create(RecvStreamOverflow) catch return error.OutOfMemory;
                fresh.* = .{};
                self.overflow.store(fresh, .release);
                break :blk fresh;
            };
            ov.mutex.lock();
            defer ov.mutex.unlock();
            ov.items.append(self.kernel.allocator(), entry) catch return error.OutOfMemory;
            self.has_overflow.store(true, .seq_cst);
        }

        inline fn popEntry(self: *RecvStream) ?RecvStreamEntry {
            const h = self.head.load(.monotonic);
            const t = self.tail.load(.acquire);
            if (h != t) {
                @branchHint(.likely);
                const entry = self.ring[h & ring_mask];
                self.head.store(h +% 1, .release);
                return entry;
            }
            if (self.has_overflow.load(.acquire)) {
                return self.popOverflowCold();
            }
            return null;
        }

        noinline fn popOverflowCold(self: *RecvStream) ?RecvStreamEntry {
            @branchHint(.cold);
            const ov = self.overflow.load(.acquire) orelse {
                self.has_overflow.store(false, .seq_cst);
                return null;
            };
            ov.mutex.lock();
            defer ov.mutex.unlock();
            if (ov.head >= ov.items.items.len) {
                self.has_overflow.store(false, .seq_cst);
                return null;
            }
            const entry = ov.items.items[ov.head];
            ov.head += 1;
            if (ov.head >= ov.items.items.len) {
                ov.items.clearRetainingCapacity();
                ov.head = 0;
                self.has_overflow.store(false, .seq_cst);
            }
            return entry;
        }

        noinline fn armCold(self: *RecvStream, initial_worker: *Worker) *Worker {
            @branchHint(.cold);
            var worker = initial_worker;
            const active = self.kernel.active_workers.load(.acquire);
            if (active > 1) {
                const target_idx: u16 = @intCast(self.kernel.next_multishot_worker.fetchAdd(1, .monotonic) % active);
                if (target_idx != worker.index and self.kernel.workers[target_idx].ring_enabled.load(.acquire)) {
                    self.kernel.yieldSwitchFrom(worker, null, .{ .migrate_worker = target_idx });
                    worker = Worker.current();
                }
            }
            _ = worker.pbuf.drainReturns();
            self.owner_worker = worker.index;
            self.armed.store(true, .seq_cst);
            worker.enqueue().* = .{
                .opcode = .RECV,
                .flags = linux.IOSQE_BUFFER_SELECT,
                .ioprio = linux.IORING_RECV_MULTISHOT,
                .fd = self.fd,
                .off = 0,
                .addr = 0,
                .len = 0,
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.encodeMultishotRecv(@intFromPtr(self)),
                .buf_index = pbuf_group_id,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            return worker;
        }

        noinline fn fallbackRecvCold(self: *RecvStream) !?RawProvidedRecv {
            @branchHint(.cold);
            const fb = try self.kernel.recvProvidedRaw(self.fd);
            return if (fb.data.len == 0) null else fb;
        }

        noinline fn disarmCancelCold(self: *RecvStream, slot: *FiberSlot) void {
            slot.multishot_rx_ud.store(0, .release);
            const owner_fd = self.kernel.workers[self.owner_worker].io_uring.fd;
            _ = changeCancelAwaiting(slot, sched.CancelAwaiting.fromIoUringFd(owner_fd), sched.CancelAwaiting.nothing);
        }

        /// Receives the next packet from the persistent multishot stream (zero
        /// SQE submission while armed!), returning `null` on clean peer EOF.
        /// Gracefully falls back to one-shot `recvProvidedRaw` if `PBUF_RING`
        /// or `IORING_RECV_MULTISHOT` is unavailable.
        pub fn nextRaw(self: *RecvStream) !?RawProvidedRecv {
            var nobufs_retries: u8 = 0;
            while (true) {
                if (self.popEntry()) |entry| {
                    if (entry.hasBuffer()) {
                        @branchHint(.likely);
                        const len: u16 = @intCast(entry.res);
                        const owner = &self.kernel.workers[entry.owner_worker];
                        const slice = owner.pbuf.sliceFor(entry.bid, entry.offset, len);
                        const handle = sched.ProvidedPacketHandle.initLive(
                            entry.owner_worker,
                            entry.bid,
                            entry.offset,
                            len,
                            entry.pbufMode(),
                            entry.hasMoreBuf(),
                        );
                        return .{ .handle = handle, .data = slice, .fallback_buf = null };
                    }
                    switch (linux.errno(entry.res)) {
                        .SUCCESS => {
                            assert(entry.res == 0);
                            return null;
                        },
                        .INTR, .CANCELED => {
                            if (self.terminal_oom.load(.seq_cst)) return error.SystemResources;
                            try self.kernel.checkCancel();
                            continue;
                        },
                        .OPNOTSUPP, .INVAL => {
                            self.multishot_unsupported = true;
                            return self.fallbackRecvCold();
                        },
                        .NOBUFS => {
                            _ = Worker.current().pbuf.drainReturns();
                            if (nobufs_retries < 1) {
                                nobufs_retries += 1;
                                continue;
                            }
                            return self.fallbackRecvCold();
                        },
                        .CONNRESET => return error.ConnectionResetByPeer,
                        .NOTCONN, .PIPE => return error.SocketUnconnected,
                        .TIMEDOUT => return error.ConnectionTimedOut,
                        .NETDOWN => return error.NetworkDown,
                        .NOMEM => return error.SystemResources,
                        .ACCES => return error.AccessDenied,
                        else => |e| return posix.unexpectedErrno(e),
                    }
                }

                if (self.terminal_oom.load(.seq_cst)) {
                    return error.SystemResources;
                }
                try self.kernel.checkCancel();
                if (self.multishot_unsupported) {
                    return self.fallbackRecvCold();
                }
                var worker = Worker.current();
                if (worker.pbuf.mode == .fallback_recv) {
                    return self.fallbackRecvCold();
                }
                if (!self.armed.load(.seq_cst)) {
                    worker = self.armCold(worker);
                }
                self.kernel.yieldSwitchFrom(worker, null, .{ .multishot_wait = @intFromPtr(self) | 1 });
                // Disarm cancellation registration if woken by CQE (self-reclaim in
                // `handleMultishotWait` already cleared `multishot_rx_ud` to 0).
                const resumed_worker = Worker.current();
                const slot = self.kernel.slab.slotPtr(resumed_worker.current_fiber.index());
                if (slot.multishot_rx_ud.load(.monotonic) != 0) {
                    self.disarmCancelCold(slot);
                }
            }
        }

        /// Cancels any still-armed multishot SQE, waits for the terminal
        /// `!IORING_CQE_F_MORE` CQE so `self` is never UAF'd, and releases any
        /// unread `PBUF_RING` leases.
        pub fn deinit(self: *RecvStream) void {
            if (self.armed.load(.seq_cst)) {
                self.cancelAndDrainCold();
            }
            while (self.popEntry()) |entry| {
                if (entry.hasBuffer()) {
                    self.kernel.releasePbufLease(entry.owner_worker, entry.bid);
                }
            }
            if (self.overflow.load(.acquire)) |ov| {
                ov.items.deinit(self.kernel.allocator());
                self.kernel.allocator().destroy(ov);
                self.overflow.store(null, .release);
            }
        }

        /// Migrates to `self.owner_worker` before issuing `ASYNC_CANCEL` directly
        /// on its `SINGLE_ISSUER` ring, eliminating cross-worker `MSG_RING` cancel
        /// ABA hazards on recycled stack addresses.
        noinline fn cancelAndDrainCold(self: *RecvStream) void {
            @branchHint(.cold);
            var worker = Worker.current();
            while (worker.index != self.owner_worker) {
                self.kernel.yieldSwitchFrom(worker, null, .{ .migrate_worker = self.owner_worker });
                worker = Worker.current();
            }
            if (self.armed.load(.seq_cst)) {
                worker.enqueue().* = .{
                    .opcode = .ASYNC_CANCEL,
                    .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                    .ioprio = 0,
                    .fd = 0,
                    .off = 0,
                    .addr = sched.CqeUserdata.encodeMultishotRecv(@intFromPtr(self)),
                    .len = 0,
                    .rw_flags = 0,
                    .user_data = sched.CqeUserdata.wakeup,
                    .buf_index = 0,
                    .personality = 0,
                    .splice_fd_in = 0,
                    .addr3 = 0,
                    .resv = 0,
                };
                worker.submitCold();
            }

            while (self.armed.load(.seq_cst)) {
                while (self.popEntry()) |entry| {
                    if (entry.hasBuffer()) {
                        self.kernel.releasePbufLease(entry.owner_worker, entry.bid);
                    }
                }
                if (!self.armed.load(.seq_cst)) break;
                self.kernel.yieldSwitch(null, .{ .multishot_wait = @intFromPtr(self) });
            }
        }
    };

    /// Two-phase `PARKING_BIT` Dekker parking for `RecvStream.waiter` AFTER
    /// `contextSwitch` has saved `waiter_id`'s registers.
    ///
    /// How:
    /// 1. Registers `CancelAwaiting` + `multishot_rx_ud` BEFORE touching `rx.waiter`
    ///    so an already-canceled fiber reschedules immediately with zero race.
    /// 2. Publishes `waiter_id | waiter_parking_bit` with `.seq_cst`. While
    ///    `waiter_parking_bit` is set, `handleMultishotRecvCqe` swaps `rx.waiter`
    ///    to `0` WITHOUT scheduling `waiter_id`, guaranteeing `rx` cannot be
    ///    destroyed or `cancel_status` touched by `waiter_id` while we finish
    ///    the Dekker check.
    /// 3. Commits parking via `cmpxchgStrong(parking_word, waiter_id, .seq_cst)`.
    ///    On success, this worker never touches `rx` or `slot` again; on failure
    ///    (CQE arrived mid-park), this worker disarms cancel and reschedules `waiter_id`.
    noinline fn handleMultishotWait(
        self: *Kernel,
        worker: *Worker,
        waiter_id: sched.FiberId,
        tagged_rx: usize,
    ) void {
        const rx_addr = tagged_rx & ~@as(usize, 1);
        const want_cancelable = (tagged_rx & 1) != 0;
        const rx: *RecvStream = @ptrFromInt(rx_addr);
        const slot = self.slab.slotPtr(waiter_id.index());
        slot.meta.state = .parked_io;
        const cancelable = want_cancelable and !slot.meta.cancel_protection.isBlocked();
        const owner_fd: fd_t = if (cancelable) self.workers[rx.owner_worker].io_uring.fd else 0;

        if (cancelable) {
            slot.multishot_rx_ud.store(sched.CqeUserdata.encodeMultishotRecv(rx_addr), .release);
            if (changeCancelAwaiting(slot, sched.CancelAwaiting.nothing, sched.CancelAwaiting.fromIoUringFd(owner_fd))) {
                _ = changeCancelAwaiting(slot, sched.CancelAwaiting.fromIoUringFd(owner_fd), sched.CancelAwaiting.nothing);
                slot.multishot_rx_ud.store(0, .release);
                slot.meta.state = .ready;
                if (self.schedule(worker, waiter_id, waiter_id)) worker.submitCold();
                return;
            }
        }

        const id_word: u64 = waiter_id.toU32();
        const parking_word: u64 = id_word | RecvStream.waiter_parking_bit;
        rx.waiter.store(parking_word, .seq_cst);

        if (rx.hasQueued() or !rx.armed.load(.seq_cst)) {
            _ = rx.waiter.swap(0, .seq_cst);
            if (cancelable) {
                _ = changeCancelAwaiting(slot, sched.CancelAwaiting.fromIoUringFd(owner_fd), sched.CancelAwaiting.nothing);
                slot.multishot_rx_ud.store(0, .release);
            }
            slot.meta.state = .ready;
            if (self.schedule(worker, waiter_id, waiter_id)) worker.submitCold();
            return;
        }

        if (rx.waiter.cmpxchgStrong(parking_word, id_word, .seq_cst, .seq_cst) != null) {
            // Producer swapped `rx.waiter` to `0` while `waiter_parking_bit` was set,
            // so producer did NOT schedule `waiter_id`; we uniquely own disarm + wake!
            if (cancelable) {
                _ = changeCancelAwaiting(slot, sched.CancelAwaiting.fromIoUringFd(owner_fd), sched.CancelAwaiting.nothing);
                slot.multishot_rx_ud.store(0, .release);
            }
            slot.meta.state = .ready;
            if (self.schedule(worker, waiter_id, waiter_id)) worker.submitCold();
        }
    }

    fn handleMultishotRecvCqe(
        self: *Kernel,
        worker: *Worker,
        rx_addr: usize,
        cqe: linux.io_uring_cqe,
        res: *CqeDrainResult,
        allow_direct_first: bool,
        allow_local_fifo: bool,
        parked_snapshot: u32,
    ) void {
        const rx: *RecvStream = @ptrFromInt(rx_addr);
        const still_armed = (cqe.flags & linux.IORING_CQE_F_MORE) != 0;
        const has_buf = (cqe.flags & linux.IORING_CQE_F_BUFFER) != 0;

        if (cqe.res > 0 and has_buf) {
            const bid: u16 = @intCast(cqe.flags >> 16);
            const bytes_len: u16 = @intCast(cqe.res);
            const has_more_buf = (cqe.flags & linux.IORING_CQE_F_BUF_MORE) != 0;
            const offset = worker.pbuf.heads.consumeCqe(bid, bytes_len, has_more_buf);
            _ = worker.pbuf.lease_state[bid].fetchAdd(sched.PbufLeaseWord.cqeRecvDelta(has_more_buf), .acq_rel);
            worker.pbuf.local_served.store(worker.pbuf.local_served.load(.monotonic) + 1, .monotonic);
            const entry = RecvStreamEntry.makeBuffer(
                bytes_len,
                bid,
                offset,
                worker.index,
                worker.pbuf.mode,
                has_more_buf,
            );
            rx.pushEntryFromOwner(entry) catch {
                // Graceful overflow OOM recovery: release the newly-leased buffer,
                // record terminal OOM, and cancel the armed multishot SQE so the
                // fiber surfaces `error.SystemResources` cleanly with zero leaks!
                self.releasePbufLease(worker.index, bid);
                rx.terminal_oom.store(true, .seq_cst);
                if (still_armed) {
                    worker.enqueue().* = .{
                        .opcode = .ASYNC_CANCEL,
                        .flags = linux.IOSQE_CQE_SKIP_SUCCESS,
                        .ioprio = 0,
                        .fd = 0,
                        .off = 0,
                        .addr = sched.CqeUserdata.encodeMultishotRecv(rx_addr),
                        .len = 0,
                        .rw_flags = 0,
                        .user_data = sched.CqeUserdata.wakeup,
                        .buf_index = 0,
                        .personality = 0,
                        .splice_fd_in = 0,
                        .addr3 = 0,
                        .resv = 0,
                    };
                    res.needs_submit = true;
                }
            };
        } else {
            if (has_buf) {
                const bid: u16 = @intCast(cqe.flags >> 16);
                const has_more_buf = (cqe.flags & linux.IORING_CQE_F_BUF_MORE) != 0;
                if (!has_more_buf) {
                    worker.pbuf.heads.resetBid(bid);
                    const prev = worker.pbuf.lease_state[bid].fetchAdd(sched.PbufLeaseWord.sealed_bit, .acq_rel);
                    if (sched.PbufLeaseWord.sealOnlyShouldReplenish(prev)) {
                        worker.pbuf.lease_state[bid].store(0, .release);
                        worker.pbuf.replenishLocal(bid);
                    }
                }
            }
            rx.pushEntryFromOwner(RecvStreamEntry.makeStatus(cqe.res, worker.index, worker.pbuf.mode)) catch {
                rx.terminal_oom.store(true, .seq_cst);
            };
        }

        if (!still_armed) {
            rx.armed.store(false, .seq_cst);
        }

        const w_raw = rx.waiter.swap(0, .seq_cst);
        if (w_raw != 0 and (w_raw & RecvStream.waiter_parking_bit) == 0) {
            const ready_id = sched.FiberId.fromU32(@truncate(w_raw));
            const slot = self.slab.slotPtr(ready_id.index());
            assert(slot.meta.gen == ready_id.gen());
            assert(slot.meta.queue_next == sched.none_index);
            slot.meta.state = .ready;
            self.recordReapedFiber(worker, ready_id, res, allow_direct_first, allow_local_fifo, parked_snapshot);
        }
    }

    /// Performs a zero-copy `PBUF_RING` `RECV` on `fd`. Returns a live
    /// `ProvidedPacketHandle` + slice (or `.empty` on EOF). Automatically falls
    /// back cleanly to a regular `RECV` when `PBUF_RING` is unavailable or
    /// momentarily exhausted (`ENOBUFS` after draining returns).
    pub fn recvProvidedRaw(self: *Kernel, fd: fd_t) !RawProvidedRecv {
        var worker = Worker.current();
        var cr = CancelRegion.initWithWorker(self, worker);
        defer cr.deinit();

        while (true) {
            try cr.awaitTarget(sched.CancelAwaiting.fromIoUringFd(worker.io_uring.fd));
            if (worker.pbuf.mode == .fallback_recv) {
                return self.recvProvidedFallback(&cr, fd);
            }
            _ = worker.pbuf.drainReturns();
            worker.enqueue().* = .{
                .opcode = .RECV,
                .flags = linux.IOSQE_BUFFER_SELECT,
                .ioprio = 0,
                .fd = fd,
                .off = 0,
                .addr = 0,
                .len = 0,
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.encodeFiberPbuf(cr.fiber_id),
                .buf_index = pbuf_group_id,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            self.yieldSwitchFrom(worker, null, .none);
            worker = Worker.current();

            const meta = &cr.slot.meta;
            if (meta.pbuf_has_buffer) {
                meta.pbuf_has_buffer = false;
                const owner = &self.workers[meta.pbuf_worker];
                const slice = owner.pbuf.sliceFor(meta.pbuf_bid, meta.pbuf_offset, meta.pbuf_len);
                const handle = sched.ProvidedPacketHandle.initLive(
                    meta.pbuf_worker,
                    meta.pbuf_bid,
                    meta.pbuf_offset,
                    meta.pbuf_len,
                    meta.pbuf_mode,
                    meta.pbuf_has_more,
                );
                return .{ .handle = handle, .data = slice, .fallback_buf = null };
            }

            switch (cr.errno()) {
                .SUCCESS => {
                    assert(meta.io_result == 0);
                    return .{
                        .handle = sched.ProvidedPacketHandle.initEmpty(Worker.current().pbuf.mode),
                        .data = &.{},
                        .fallback_buf = null,
                    };
                },
                .INTR, .CANCELED => {},
                .NOBUFS => {
                    // Drain cross-worker returns first; if any replenished, retry PBUF_RING!
                    if (Worker.current().pbuf.drainReturns() > 0) continue;
                    // All 64 buffers are pinned by active fibers: fall back cleanly for this read.
                    return self.recvProvidedFallback(&cr, fd);
                },
                .CONNRESET => return error.ConnectionResetByPeer,
                .NOTCONN, .PIPE => return error.SocketUnconnected,
                .TIMEDOUT => return error.ConnectionTimedOut,
                .NETDOWN => return error.NetworkDown,
                .NOMEM => return error.SystemResources,
                .ACCES => return error.AccessDenied,
                else => |e| return posix.unexpectedErrno(e),
            }
        }
    }

    noinline fn recvProvidedFallback(
        self: *Kernel,
        cr: *CancelRegion,
        fd: fd_t,
    ) !RawProvidedRecv {
        @branchHint(.cold);
        const alloc = self.allocator();
        const buf = try alloc.alloc(u8, sched.pbuf_buf_size);
        errdefer alloc.free(buf);

        while (true) {
            const worker = try cr.awaitIoUring();
            worker.enqueue().* = .{
                .opcode = .RECV,
                .flags = 0,
                .ioprio = 0,
                .fd = fd,
                .off = 0,
                .addr = @intFromPtr(buf.ptr),
                .len = @intCast(buf.len),
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            self.yieldSwitch(null, .none);
            switch (cr.errno()) {
                .SUCCESS => {
                    const n: usize = @intCast(cr.slot.meta.io_result);
                    if (n == 0) {
                        alloc.free(buf);
                        return .{
                            .handle = sched.ProvidedPacketHandle.initEmpty(.fallback_recv),
                            .data = &.{},
                            .fallback_buf = null,
                        };
                    }
                    const handle = sched.ProvidedPacketHandle.initLive(
                        0,
                        0,
                        0,
                        @intCast(n),
                        .fallback_recv,
                        false,
                    );
                    return .{ .handle = handle, .data = buf[0..n], .fallback_buf = buf };
                },
                .INTR, .CANCELED => {},
                .CONNRESET => return error.ConnectionResetByPeer,
                .NOTCONN, .PIPE => return error.SocketUnconnected,
                .TIMEDOUT => return error.ConnectionTimedOut,
                .NETDOWN => return error.NetworkDown,
                .NOBUFS, .NOMEM => return error.SystemResources,
                .ACCES => return error.AccessDenied,
                else => |e| return posix.unexpectedErrno(e),
            }
        }
    }

    pub fn sendSingle(self: *Kernel, fd: fd_t, bytes: []const u8) !usize {
        if (bytes.len == 0) return 0;
        const capped = @min(bytes.len, 0xfffff000);
        // Optimistic non-blocking send fast path: avoids SQE submission, CQE
        // reaping, CancelRegion atomics, and a full fiber context switch when
        // the kernel socket send buffer already has space (the common case for
        // small/medium writes), falling back to `IORING_OP_SEND` on `EAGAIN`.
        try self.checkCancel();
        while (true) {
            const rc = linux.sendto(fd, bytes.ptr, capped, linux.MSG.NOSIGNAL | linux.MSG.DONTWAIT, null, 0);
            switch (linux.errno(rc)) {
                .SUCCESS => return @intCast(rc),
                .INTR => continue,
                .AGAIN => break,
                .CONNRESET => return error.ConnectionResetByPeer,
                .NOBUFS, .NOMEM => return error.SystemResources,
                .PIPE, .NOTCONN => return error.SocketUnconnected,
                .AFNOSUPPORT => return error.AddressFamilyUnsupported,
                .HOSTUNREACH => return error.HostUnreachable,
                .NETUNREACH => return error.NetworkUnreachable,
                .TIMEDOUT => return error.ConnectionTimedOut,
                .NETDOWN => return error.NetworkDown,
                else => |e| return posix.unexpectedErrno(e),
            }
        }
        var worker = Worker.current();
        var cr = CancelRegion.initWithWorker(self, worker);
        defer cr.deinit();
        while (true) {
            try cr.awaitTarget(sched.CancelAwaiting.fromIoUringFd(worker.io_uring.fd));
            worker.enqueue().* = .{
                .opcode = .SEND,
                .flags = 0,
                .ioprio = 0,
                .fd = fd,
                .off = 0,
                .addr = @intFromPtr(bytes.ptr),
                .len = @intCast(capped),
                .rw_flags = linux.MSG.NOSIGNAL,
                .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            self.yieldSwitchFrom(worker, null, .none);
            worker = Worker.current();
            switch (cr.errno()) {
                .SUCCESS => return @intCast(cr.slot.meta.io_result),
                .INTR, .CANCELED => {},
                .CONNRESET => return error.ConnectionResetByPeer,
                .NOBUFS, .NOMEM => return error.SystemResources,
                .PIPE, .NOTCONN => return error.SocketUnconnected,
                .AFNOSUPPORT => return error.AddressFamilyUnsupported,
                .HOSTUNREACH => return error.HostUnreachable,
                .NETUNREACH => return error.NetworkUnreachable,
                .TIMEDOUT => return error.ConnectionTimedOut,
                .NETDOWN => return error.NetworkDown,
                else => |e| return posix.unexpectedErrno(e),
            }
        }
    }

    pub fn recvSingle(self: *Kernel, fd: fd_t, buf: []u8) !usize {
        if (buf.len == 0) return 0;
        var cr = CancelRegion.init(self);
        defer cr.deinit();
        const capped = @min(buf.len, 0xfffff000);
        while (true) {
            const worker = try cr.awaitIoUring();
            worker.enqueue().* = .{
                .opcode = .RECV,
                .flags = 0,
                .ioprio = 0,
                .fd = fd,
                .off = 0,
                .addr = @intFromPtr(buf.ptr),
                .len = @intCast(capped),
                .rw_flags = 0,
                .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            self.yieldSwitch(null, .none);
            switch (cr.errno()) {
                .SUCCESS => return @intCast(cr.slot.meta.io_result),
                .INTR, .CANCELED => {},
                .CONNRESET => return error.ConnectionResetByPeer,
                .NOTCONN, .PIPE => return error.SocketUnconnected,
                .TIMEDOUT => return error.ConnectionTimedOut,
                .NETDOWN => return error.NetworkDown,
                .NOBUFS, .NOMEM => return error.SystemResources,
                .ACCES => return error.AccessDenied,
                else => |e| return posix.unexpectedErrno(e),
            }
        }
    }

    pub fn sleep(self: *Kernel, timeout: Io.Timeout) Io.Cancelable!void {
        const timespec: linux.kernel_timespec, const clock: Io.Clock, const timeout_flags: u32 = switch (timeout) {
            .none => .{
                .{ .sec = std.math.maxInt(i64), .nsec = std.time.ns_per_s - 1 },
                .awake,
                linux.IORING_TIMEOUT_ABS,
            },
            .duration => |d| blk: {
                const deadline_ns = nowClock(d.clock).addDuration(d.raw).toNanoseconds();
                break :blk .{
                    .{ .sec = @intCast(@divFloor(deadline_ns, std.time.ns_per_s)), .nsec = @intCast(@mod(deadline_ns, std.time.ns_per_s)) },
                    d.clock,
                    linux.IORING_TIMEOUT_ABS,
                };
            },
            .deadline => |d| blk: {
                const ns = d.raw.toNanoseconds();
                break :blk .{
                    .{ .sec = @intCast(@divFloor(ns, std.time.ns_per_s)), .nsec = @intCast(@mod(ns, std.time.ns_per_s)) },
                    d.clock,
                    linux.IORING_TIMEOUT_ABS,
                };
            },
        };
        var cr = CancelRegion.init(self);
        defer cr.deinit();
        while (true) {
            const worker = try cr.awaitIoUring();
            worker.enqueue().* = .{
                .opcode = .TIMEOUT,
                .flags = 0,
                .ioprio = 0,
                .fd = 0,
                .off = 0,
                .addr = @intFromPtr(&timespec),
                .len = 1,
                .rw_flags = timeout_flags | @as(u32, switch (clock) {
                    .real => linux.IORING_TIMEOUT_REALTIME,
                    .boot => linux.IORING_TIMEOUT_BOOTTIME,
                    else => 0,
                }),
                .user_data = sched.CqeUserdata.encodeFiberIo(cr.fiber_id),
                .buf_index = 0,
                .personality = 0,
                .splice_fd_in = 0,
                .addr3 = 0,
                .resv = 0,
            };
            self.yieldSwitch(null, .none);
            switch (cr.errno()) {
                .INTR, .CANCELED => {
                    try cr.awaitTarget(sched.CancelAwaiting.nothing);
                    continue;
                },
                else => return,
            }
        }
    }

    pub fn nowClock(clock: Io.Clock) Io.Timestamp {
        var ts: linux.timespec = undefined;
        const clock_id: linux.clockid_t = switch (clock) {
            .real => .REALTIME,
            .awake => .MONOTONIC,
            .boot => .BOOTTIME,
            .cpu_process => .PROCESS_CPUTIME_ID,
            .cpu_thread => .THREAD_CPUTIME_ID,
        };
        _ = linux.clock_gettime(clock_id, &ts);
        return .{ .nanoseconds = @as(i96, ts.sec) * std.time.ns_per_s + ts.nsec };
    }
};
