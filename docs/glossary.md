# Glossary

Plain-English definitions for every term used across the Zest documentation.

| Term | Plain-English Definition |
|---|---|
| **Affine type** | A resource that may be used **at most once** (move-only, never implicitly copied). In Core Zest, heap `Owner` types must also be explicitly consumed (`deinit`, `await`, `cancel`, `release`, or returned) on every control-flow path so they never leak. |
| **Linear type** | A resource that must be used **exactly once** (cannot be duplicated *and* cannot be silently dropped). `std.zest.Uring.ProvidedPacket` follows a strict linear release lifecycle (`release()` / `deinit()`). |
| **Value** | Universe 1 of the Type Wall: plain copyable data (`u32`, `f64`, POD structs, enums, `Handle(T)`, `BoundedArray(Value, N)`) with no heap ownership and no borrowed pointers. |
| **Owner** | Universe 2 of the Type Wall: an affine type owning heap memory or live async tasks (`Box(T)`, `OwnedSlice(T)`, `SlotMap(T)`, `ArrayList`, `HashMap`, `Future(T)`, `TaskGroup`, `Scope`, `SimIo`, `Uring`). Must be cleaned up or moved on every path. |
| **View (Ref)** | Universe 3 of the Type Wall: a second-class borrowed reference (`*T`, `*const T`, `[]T`, `[]const T`, `OutSlice(T)`, `Channel(T)`). Cannot be stored inside `Owner` structs, reassigned via `var`, or returned unless borrowed from parameter 0. |
| **Type Wall** | Core Zest's rule partitioning every type into strictly separated `Value`, `Owner`, and `View` universes — forbidding structs that mix `Owner` and `View` fields, `**T`, raw pointers (`[*]T`, `[*c]T`, `*anyopaque`), and recursive pointer cycles. |
| **Second-class borrow** | A reference (`View`) that exists only in lexical scopes and function parameters/returns — never stored in heap containers or owner structs. Eliminates lifetime annotations (`'a`). |
| **`SlotMap(T)`** | Data-oriented growable generational arena (`std.zest.SlotMap(T)`) separating hot 2-byte `SlotMeta` arrays from `T` payloads, enabling O(1) insert/remove/lookup, borrow-free iteration (`nextHandle`), and safe cyclic graphs. |
| **`Handle(T)`** | Typed 4-byte (`packed struct(u32)`) generational key (`index: u20`, `gen: u12`) minted by `SlotMap(T)`. `gen == 0` is `.invalid`; slots retire at `gen == 4095` to prevent ABA reuse bugs. |
| **`SimIo`** | Single-threaded deterministic cooperative-fiber `std.Io` runtime (`std.zest.SimIo`) with seeded scheduling, instant virtual time travel, `PROT_NONE` guard pages, `0xA5` stack watermarks, and rolling `traceHash()`. |
| **`ZestSSA`** | Zest's zero-LLVM native SSA optimizing backend (`src/zest_ssa/`), featuring Braun `mem2reg`, GVN, LICM, `ReleaseSafe` range/bounds-check elimination, AVX2 loop vectorization, greedy register allocation, and static call-graph stack budgets. |
| **`PBUF_RING`** | Linux `io_uring` kernel-managed provided buffer ring (`IORING_REGISTER_PBUF_RING`). Allows `std.zest.Uring.netRecvProvided` to receive network packets with zero per-connection idle stack/heap read buffers. |
| **`FiberSlab`** | Out-of-band two-level table of `FiberSlot` chunks paired with page-backed `mmap` stack slabs in `std.zest.Uring`. Keeps all fiber headers outside stack memory so Page 0 of every fiber stack stays untouched (0 RSS). |
| **Substrate (`.zig`)** | A plain Zig module compiled without `-fzest` that isolates irreducible unsafe operations (FFI, syscalls, inline assembly, raw `io_uring` rings) behind a small, audited API consumed by Core `.zest` modules. |
