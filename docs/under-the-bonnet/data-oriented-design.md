# Data-Oriented Design & Core Zest

Core Zest's restrictions are not arbitrary hurdles — they align directly with **Data-Oriented Design (DoD)**. The patterns that are hardest to prove memory-safe in systems languages (cyclic raw-pointer graphs, intrusive linked lists, heterogeneous heap-allocated object webs, scattered reference counts) are the exact same patterns that destroy CPU cache locality and block compiler optimization.

---

## Why Safety Rules and Hardware Reality Agree

| Pointer-Graph OOP Pattern | Why Core Zest Rejects It | DoD Replacement in Zest | Hardware & Compiler Payoff |
|---|---|---|---|
| `prev: ?*Node, next: ?*Node` | Recursive pointer cycle (`zest.core.type_wall`) | `std.zest.SlotMap(Node)` + `Handle(Node)` | 4-byte handles (vs 8-byte pointers), 32 `SlotMeta` entries per 64B cache line, contiguous memory, ABA-proof retirement. |
| Heap-allocated `struct` storing borrowed `[]const u8` | Second-class borrow rule (`zest.core.stored_ref`) | Flat string pool + `(offset: u32, len: u32)` slice indices | Zero dangling references, zero lifetime annotations, trivially serializable/relocatable buffers. |
| Array of Structures (AoS) with cold fields mixed into hot loops | Encourages wide structs & poor prefetching | `std.MultiArrayList(T)` / SoA arrays (`SlotMap` separates `meta` from `values`) | Hardware prefetcher streams contiguous hot fields; AVX2 vectorization packs 4× `f64` or 8× `f32` per register. |
| Virtual dispatch / runtime function pointers (`*const fn(...)`) | `zest.core.indirect_call` | Tagged union `switch` + `comptime` generics | Predictable branches, inlining across call sites, exact static call-graph stack budgets (`stack_budget.zig`). |
| Unbounded dynamic heap churn per request | Encourages fragmentation & leaks | `BoundedArray`, `OutSlice`, `Pool`, `SlotMap.clearRetainingCapacity`, `PBUF_RING` | O(1) deterministic memory usage, zero per-packet allocations, predictable p99 latency. |

---

## Real-World DoD Inside Zest Itself

Zest applies DoD to its own standard library and runtime:

- **`std.zest.SlotMap(T)`** splits 2-byte `SlotMeta` (`gen: u12, occupied: bool`) into its own contiguous array separate from `values: ArrayListUnmanaged(?T)`. Scanning live slots with `nextHandle(&cursor)` touches 32 slots per 64-byte cache line without loading cold payloads.
- **`std.zest.Uring`** replaces 8-byte raw `*Fiber` pointers with 4-byte generational `FiberId` handles across work-stealing deques, `FutexBucketState`, and `io_uring` `user_data`, and keeps all `FiberSlot` metadata out-of-band so Page 0 of every fiber stack stays untouched (0 RSS).
- **`src/zest_ssa/stack_budget.zig`** stores call-graph nodes and outgoing callee edges in flat contiguous arrays (`nodes` + `callee_pool`) traversed via an explicit-stack iterative DFS — zero recursive pointer graphs inside the compiler itself.

---

## Curated Data-Oriented Design References

If you want to go deeper into the philosophy behind Core Zest's design, start with these five foundational resources:

1. **Mike Acton — *"Data-Oriented Design and C++"* (CppCon 2014)**
   The classic talk arguing that the purpose of all programs is to transform data from one form to another, and that ignoring memory layout and cache lines is ignoring the actual hardware.
2. **Richard Fabian — *"Data-Oriented Design: Software Engineering for Limited Resources and Short Schedules"***
   A comprehensive book covering relational/table modeling, existence-based processing, SoA transformations, and avoiding pointer-heavy object graphs.
3. **Catherine West — *"Using Rust for Game Development"* (RustConf 2018)**
   Explains why generational indices and flat entity-component storage beat fighting the borrow checker with cyclic references — the exact insight behind `std.zest.SlotMap(T)` and `Handle(T)`.
4. **Andrew Kelley — *"A Practical Guide to Applying Data-Oriented Design"* (DoD / Zig Compiler)**
   Demonstrates concrete wins in the Zig compiler itself: replacing tagged pointers and scattered heap nodes with `MultiArrayList`, dense 32-bit indices, and encoding data in the array layout.
5. **TigerBeetle — *TigerStyle* (`TIGER_STYLE.md`)**
   Production systems-engineering principles from TigerBeetle: explicit memory bounds, static allocation, pair assertions, bounded loops, and deterministic simulation testing (which directly inspired `std.zest.SimIo`).
