# Zest Documentation

*Fast, safe code, fast.*

Zest is a fork of **Zig 0.17.1** (`v0.1.0+zig.0.17.1`) combining three tightly integrated capabilities:

1. **Core Zest static safety (`.zest` / `-fzest`)** — compile-time memory, aliasing, initialization, ownership, and data-race safety without lifetime annotations.
2. **ZestSSA native optimizing backend** — a zero-LLVM SSA backend with `ReleaseSafe` range/bounds-check elimination, AVX2 loop auto-vectorization, and static call-graph fiber stack budgets.
3. **Structured async & deterministic simulation (`std.zest`)** — native Linux M:N `io_uring` fibers (`std.zest.Uring` with linear `ProvidedPacket` / `PBUF_RING`) and seed-reproducible virtual-time simulation (`std.zest.SimIo`).

Plain `.zig` code continues to compile identically to stock Zig 0.17.1.

---

## Navigation (Diátaxis)

### Start Here (Tutorials)

- [Install & Build](start/install.md) — Building Zest from source on Linux `x86_64` and verifying your toolchain.
- [Your First Zest Project](start/first-project.md) — Write a Core `.zest` program, catch a real use-after-free at compile time, fix it, and build with `ZestSSA`.

### How-To Guides

- [Trees & Cyclic Graphs with `SlotMap(T)`](guides/graphs-with-slotmap.md) — Replace pointer graphs with 4-byte generational `Handle(T)` values and cache-friendly SoA arenas.
- [High-Concurrency Networking with `std.zest.Uring`](guides/async-uring.md) — M:N `io_uring` fibers, 8 KiB stack classes, and zero-copy `ProvidedPacket` (`PBUF_RING`).
- [Deterministic Simulation with `SimIo`](guides/deterministic-sim.md) — Simulate 24+ virtual hours of async chaos in milliseconds with `traceHash()` replay.
- [The `.zest` / `.zig` Safety Boundary](guides/zest-zig-boundary.md) — Structure safe Core `.zest` logic around small, audited `.zig` FFI/syscall substrates.
- [Migrating from Zig 0.17](guides/migrating-from-zig.md) — Adopt `-fzest` module-by-module in an existing Zig 0.17 codebase.

### Reference

- [Safety Rules & Diagnostic Catalog](reference/safety-rules.md) — The seven Core Zest rules and every `zest.core.*`, `zest.raw.*`, and `zest.uninit.*` diagnostic code.
- [`std.zest` Standard Library Reference](reference/std-zest.md) — `Box`, `OwnedSlice`, `SlotMap`, `Handle`, `Pool`, `OutSlice`, `BoundedArray`, `pod`, `splitAt`, `Mutex`, `Scope`, `Future`, `TaskGroup`, `Channel`, `AsyncMutex`, `selectFirst`, `SimIo`, `Uring`.
- [CLI Reference](reference/cli.md) — `build`, `test`, `check`, `fmt`, `translate-c -fidiomatic`, `translate-cpp`, ZLS editor integration, and `ZEST_STACK_BUDGET`.

### Under the Bonnet (Explanations)

- [Data-Oriented Design & Core Zest](under-the-bonnet/data-oriented-design.md) — Why Core Zest's restrictions steer you straight into cache-friendly DoD, with curated references.
- [Safety Without Lifetimes](under-the-bonnet/safety-without-lifetimes.md) — How the `Value` / `Owner` / `View` type wall and second-class borrows prove safety without `'a` syntax.
- [ZestSSA Native Backend](under-the-bonnet/zest-ssa.md) — Zero-LLVM SSA IR, LICM, range BCE, AVX2 vectorization, and how `-fzest` proofs feed codegen.
- [`std.zest.Uring` Runtime Architecture](under-the-bonnet/uring-runtime.md) — Out-of-band `FiberSlab` (0 Page-0 RSS), 8 KiB stack classes, and linear `PBUF_RING`.
- [Benchmarks & Methodology](under-the-bonnet/benchmarks.md) — Reproducible 4-pillar and 5-way async benchmarks with verified numbers.

### Quick Lookups

- [FAQ](faq.md) — Honest answers on Rust vs Zest, why fork Zig, escape hatches, licensing, and cross-platform roadmap.
- [Glossary](glossary.md) — Plain-English one-liners for every Zest term.
