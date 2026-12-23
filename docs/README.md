# Zest Documentation

*Fast, safe code, fast.*

Zest is a fork of **Zig 0.17.1** (`v0.2.0+zig.0.17.1`) that brings together four capabilities without an LLVM dependency:

1. **Core Zest static safety (`.zest` / `-fzest`)** — compile-time memory, aliasing, initialization, ownership, and data-race safety without lifetime annotations.
2. **`ZestSSA` native optimizing backend** — a zero-LLVM SSA backend targeting Linux `x86_64`/`aarch64`, Windows `x86_64`, and macOS `aarch64` (plus SPIR-V 1.6 and bare-metal AMD `gfx90c` `.hsaco`), backed by 50 Lean 4 formal proofs.
3. **Structured async, deterministic simulation & profiling (`std.zest`)** — native async I/O (`Uring`, `Kqueue`, `Iocp`), seed-reproducible `SimIo`, and zero-privilege `pprof` CPU/heap profiling.
4. **Safe GPU compute & zero-sync tracing (`std.zest.gpu`, `std.zest.gpu.trace`)** — `.zest` compute kernels running on `SimGpu`, Vulkan 1.2+, and bare-metal AMD `/dev/kfd` with hardware Wave64 tracing and Perfetto export.

Existing `.zig` files continue to compile identically to stock Zig `0.17.1`.

---

## Navigation (Diátaxis)

### Start Here (Tutorials)

- [Install & Build](start/install.md) — Download prebuilt archives (Linux, macOS, Windows), verify `SHA256SUMS-*.txt`, or build from source without LLVM.
- [Your First Zest Project](start/first-project.md) — Write a Core `.zest` program, catch a real use-after-free at compile time, fix it, and build with `ZestSSA`.
- [Your First Safe GPU Kernel](start/first-gpu-kernel.md) — Write a `.zest` SAXPY compute kernel, compile it without LLVM, and run it on `SimGpu` and live Vulkan/KFD.
- [Your First Zero-Sync GPU Trace](start/first-gpu-trace.md) — Capture CPU+GPU Wave64 timings with `std.zest.gpu.trace`, read the CLI bottleneck summary, and open Perfetto JSON.

### How-To Guides

- [Trees & Cyclic Graphs with `SlotMap(T)`](guides/graphs-with-slotmap.md) — Replace pointer graphs with 4-byte generational `Handle(T)` values and cache-friendly SoA arenas.
- [High-Concurrency Networking with `std.zest.Uring` (+ `Kqueue` / `Iocp`)](guides/async-uring.md) — M:N `io_uring` fibers, multishot receives, `PBUF_RING`, and cross-platform `kqueue`/`IOCP` reactors.
- [Deterministic Simulation with `SimIo`](guides/deterministic-sim.md) — Simulate 24+ virtual hours of async chaos in milliseconds with `traceHash()` replay.
- [Debugging GPU Kernels Deterministically with `SimGpu`](guides/debug-gpu-kernels.md) — Catch shared-memory RAW/WAR/WAW races, divergent barriers, OOB/UAF bugs, and missing dispatch barriers on CPU before touching GPU silicon.
- [Profiling CPU+GPU Workloads in Perfetto](guides/trace-cpu-gpu-perfetto.md) — Macro-first profiling workflow: host bubbles, roofline GB/s, CU/Wave64 occupancy, tail imbalance, and bounded capture windows.
- [Profiling CPU & Heap Memory with `std.zest.pprof`](guides/profile-with-pprof.md) — Zero-privilege Linux `SIGPROF` CPU profiling and allocator/heap profiling for `go tool pprof`.
- [The `.zest` / `.zig` Safety Boundary](guides/zest-zig-boundary.md) — Structure safe Core `.zest` logic around small, audited `.zig` FFI/syscall substrates.
- [Migrating from Zig 0.17](guides/migrating-from-zig.md) — Adopt `-fzest` module-by-module in an existing Zig 0.17 codebase.

### Reference

- [Safety Rules & Diagnostic Catalog](reference/safety-rules.md) — The seven Core Zest rules and every `zest.core.*`, `zest.raw.*`, and `zest.uninit.*` diagnostic code.
- [Interfaces & Polymorphism](interfaces.md) — Go-style structural `interface` types, `I.Const`, `Box(I)`, `Rc(I)`/`Weak(I)`, `Identity`, `Cell`/`RefCell`, and `*View` cursors.
- [`std.zest` Standard Library Reference](reference/std-zest.md) — `Arena`, `Box`, `OwnedSlice`, `SlotMap`, `Handle`, `Pool`, `OutSlice`, `BoundedArray`, `pod`, `splitAt`, `Mutex`, `Scope`, `Future`, `TaskGroup`, `Channel`, `AsyncMutex`, `selectFirst`, `SimIo`, `Uring`, `Kqueue`, `Iocp`, `pprof`, and links to GPU references.
- [GPU Kernel & Runtime API Reference](reference/gpu-kernel-api.md) — Exact contracts for `std.zest.gpu.kernel` (`GlobalSlice`, `ConstGlobalSlice`, `SharedBuf`, `PushRoot`, `Dispatch`) and `std.zest.gpu` (`Device`, `DevicePtr`, `GpuBuffer`, `GpuArena`, `SimGpu`, `kfd`, `layout`).
- [GPU Trace Reference (`std.zest.gpu.trace`)](reference/gpu-trace.md) — Exact ABI layouts (`WaveRecord`, `DispatchMeta`, `HostSpan`, `KernargTrailer`), `TraceSession`, `ClockCalib`, `PerfettoOptions`, env vars, and Perfetto `pid=1..4` schema.
- [CLI & Environment Variable Reference](reference/cli.md) — `zest init --zest`, `build`, `test`, `check`, `fmt`, `lsp`, `translate-c -fidiomatic`, `translate-cpp`, and every `ZEST_*` environment variable.

### Under the Bonnet (Explanations)

- [Data-Oriented Design & Core Zest](under-the-bonnet/data-oriented-design.md) — Why Core Zest's restrictions steer you straight into cache-friendly DoD, with curated references.
- [Safety Without Lifetimes](under-the-bonnet/safety-without-lifetimes.md) — How the `Value` / `Owner` / `View` type wall and second-class borrows prove safety without `'a` syntax.
- [ZestSSA Native Backend](under-the-bonnet/zest-ssa.md) — Zero-LLVM SSA IR across `x86_64` and `aarch64`, BLAKE3 incremental cache, 50 Lean 4 proofs, and how `-fzest` proofs feed codegen.
- [Zero-LLVM GPU Pipeline](under-the-bonnet/zero-llvm-gpu-pipeline.md) — `.zest` → AIR → `ZestSSA` → 4-point uniformity lattice → `gpu_cfg_norm` → SPIR-V 1.6 or AMDGCN `.hsaco`, and `/dev/kfd` vs Vulkan RADV trade-offs.
- [Zero-Sync Wave64 Tracing](under-the-bonnet/zero-sync-wave-tracing.md) — Direct-indexed UMA rings, compiler-injected `s_memrealtime` / `HW_REG_HW_ID`, zero persistent VGPR cost, and offline sweep-line analytics.
- [`std.zest.Uring` Runtime Architecture](under-the-bonnet/uring-runtime.md) — Out-of-band `FiberSlab` (0 Page-0 RSS), 8 KiB stack classes, and linear `PBUF_RING`.
- [Benchmarks & Methodology](under-the-bonnet/benchmarks.md) — Reproducible CPU, AArch64 NEON, async HTTP, `SimIo`, and bare-metal GPU benchmarks with verified numbers and honest gaps.

### Quick Lookups

- [FAQ](faq.md) — Plain answers on Rust vs Zest, why fork Zig, escape hatches, C compilation without LLVM, licensing, and platform roadmap.
- [Glossary](glossary.md) — Plain-English definitions for every Zest, async, profiling, and GPU term.
