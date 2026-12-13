# `std.zest.Uring` Runtime Architecture

`std.zest.Uring` is Zest's native M:N Linux `io_uring` fiber runtime (`lib/std/zest/uring.zig`). Its architecture splits cleanly along the `.zest` / `.zig` safety boundary:

- **`lib/std/zest/uring_sched.zest` (Core `.zest`):** All pure scheduler state machines — `StackClass`, 4-byte generational `FiberId`, `FiberSlotMeta`, `CancelStatusWord`, `CancelProtection`, `IoReadyFifo`, `FutexBucketState`, and linear `ProvidedPacketHandle` accounting.
- **`lib/std/zest/uring_kernel.zig` (Audited `.zig`):** Only the irreducible OS/hardware primitives — `contextSwitch` trampolines, page-backed `mmap` stack slabs, raw `io_uring` SQ/CQ rings, `IORING_REGISTER_PBUF_RING`, and `.seq_cst` Dekker worker parking.

---

## 1. Out-of-Band `FiberSlab` & Zero Page-0 RSS

A classic pitfall in stackful fiber runtimes is storing the `Fiber` header or freelist pointer at the bottom (Page 0) of the fiber's stack allocation. Touching Page 0 forces Linux to fault in a physical 4 KiB page for every fiber even when its stack only uses a few hundred bytes at the top!

`Uring` eliminates Page-0 faults by construction:

```mermaid
flowchart LR
    subgraph Slab["Out-of-Band FiberSlab (1024-slot chunks)"]
        S0["FiberSlot #0<br/>context, stack_base,<br/>cancel_status, meta"]
        S1["FiberSlot #1<br/>..."]
    end
    subgraph Stack["8 KiB mmap Stack Slot (.small_4k)"]
        P0["Page 0 (4 KiB): UNTOUCHED<br/>0 bytes physical RSS"]
        P1["Page 1 (4 KiB): Active Stack<br/>grows downward from stackTop()"]
    end
    S0 -->|"stack_base"| Stack
```

- **`FiberSlab`** stores `FiberSlot` structs in stable 1024-slot chunks (`chunks[1024]`, written once with `.release`, never moved). Any worker resolves `slotPtr(idx)` in 2 lock-free loads.
- **Stack memory is pure stack:** Stacks are batch-mapped via anonymous `mmap` (64 slots per `mmap` for `.small_4k`). Because stacks grow downward from `stackTop()`, a `.small_4k` (8 KiB virtual) fiber using < 4 KiB of frame depth touches **only 1 physical 4 KiB page (4 KiB RSS)** while keeping an untouched 4 KiB safety margin below it.
- **Value-copied `SwitchAction`:** Post-`contextSwitch` actions are copied by value on `Worker` instead of pointing into the outgoing fiber's stack, eliminating outgoing-stack UAFs by construction.

---

## 2. Four Stack Classes + Static Call-Graph Budgets

| `StackClass` | Virtual Slab | Budget Ceiling (+ 4 KiB margin) | Batch `mmap` |
|---|---:|---:|---:|
| `.small_4k` (`.small_8k`) | 8 KiB | 4 KiB | 64 |
| `.medium_8k` | 16 KiB | 12 KiB | 32 |
| `.large_16k` | 32 KiB | 28 KiB | 16 |
| `.xl_64k` | 64 KiB | Unbounded / recursion / indirect / extern | 8 |

`StackClass.forStackBudgetResult(bounded_bytes)` maps ZestSSA's compile-time call-graph stack budget (`src/zest_ssa/stack_budget.zig`) directly to the tightest class (adding a 4 KiB safety margin), replacing upstream Zig 0.17's 60 MiB fixed virtual fiber stacks.

---

## 3. Work-Stealing, Generational `FiberId`, & Sharded Futexes

- **4-byte `FiberId` (`index: u20, gen: u12`):** Halves deque memory footprint compared to 8-byte `*Fiber` pointers and is encoded directly into `io_uring` `user_data` so stale cross-thread cancellations or delayed CQEs are rejected by generation check.
- **Per-worker scheduling:** Each OS worker thread maintains a lock-free `runnext` slot, a 512-slot work-stealing `runq` (stealing up to 32 fibers per batch), a 32-entry `IoReadyFifo`, a 64-hop fair poller cadence, and a thread-local fiber freelist (`max_local_free = 64`).
- **128-shard userspace fiber futexes:** `futexWait` / `futexWake` park and wake fibers in userspace with zero syscalls when untimed, backed by cache-line-aligned `FutexBucket` shards (`sched.FutexBucketState`).

---

## 4. Linear Zero-Copy `PBUF_RING` (`ProvidedPacket`)

Traditional per-connection TCP servers allocate a 4 KiB `read_buf` on every connection's stack — wasting 8 MiB of RSS for 2,048 idle keep-alive connections.

`Uring` registers a per-worker `IORING_REGISTER_PBUF_RING` (64 × 4096B buffers per worker) and exposes `netRecvProvided(fd) !ProvidedPacket`:
- Idle connections hold **zero** receive buffer memory; the kernel selects a buffer from the ring only when packets actually arrive.
- Automatically negotiates **Linux 6.12+ incremental consumption** (`{ .inc = true }`, `IORING_CQE_F_BUF_MORE`), **Linux 5.19–6.11 whole-buffer mode**, or transparent fallback `RECV`.
- `pkt.release()` returns the buffer via a zero-lock local fast path on the owning worker, or a lock-free `u64` return bitmask when released on a different worker.
- `ProvidedPacketHandle` (`uring_sched.zest`) enforces strict linear release semantics so double-release and use-after-release are caught immediately.
