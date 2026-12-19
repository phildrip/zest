# Glossary

Plain-English definitions for every term used across the Zest documentation.

| Term | Plain-English Definition |
|---|---|
| **Affine type** | A resource that may be used **at most once** (move-only, never implicitly copied). In Core Zest, heap `Owner` types must also be explicitly consumed (`deinit`, `await`, `cancel`, `release`, or returned) on every control-flow path so they never leak. |
| **AQL** | Architected Queuing Language — AMD/HSA's hardware packet format written directly into a userspace ring buffer so the GPU Command Processor fetches dispatches via a single MMIO doorbell write without kernel ioctls per dispatch. |
| **`Arena`** | First-class chunked bump allocator (`std.zest.Arena`) for plain `Value` types with O(1) `reset()` and compile-time scope-bound borrow checking in Core `.zest`. |
| **CU / SIMD** | **Compute Unit** and **SIMD** unit inside an AMD GPU. Each CU contains four SIMD vector units that schedule and execute concurrent Wave64 waves (`gfx90c` supports up to 10 waves per SIMD). |
| **`/dev/kfd`** | Linux's Kernel Fusion Driver character device for AMD GPUs. `std.zest.gpu.kfd` talks to `/dev/kfd` directly to map memory and submit AQL packets without ROCm, HIP, Mesa, or Vulkan. |
| **`FiberSlab`** | Out-of-band two-level table of `FiberSlot` chunks paired with page-backed `mmap` stack slabs in `std.zest.Uring`. Keeps all fiber headers outside stack memory so Page 0 of every fiber stack stays untouched (0 RSS). |
| **`Handle(T)`** | Typed 4-byte (`packed struct(u32)`) generational key (`index: u20`, `gen: u12`) minted by `SlotMap(T)`. `gen == 0` is `.invalid`; slots retire permanently at `gen == 4095` to prevent ABA reuse bugs. |
| **`IOCP`** | Windows I/O Completion Ports — native kernel async completion queue wrapped by `std.zest.Iocp` with zero libc dependency. |
| **`kqueue`** | macOS/BSD kernel event notification queue wrapped by `std.zest.Kqueue` for native Darwin async I/O, timers, and cross-thread wakeups. |
| **Linear type** | A resource that must be used **exactly once** (cannot be duplicated *and* cannot be silently dropped). `std.zest.Uring.ProvidedPacket` follows a strict linear release lifecycle (`release()` / `deinit()`). |
| **Owner** | Universe 2 of the Type Wall: an affine type owning heap memory, live async tasks, or a stack-allocated managed buffer (`Arena`, `Box(T)`, `OwnedSlice(T)`, `SlotMap(T)`, `BoundedArray(T, N)` [stack-allocated non-heap owner needing no `deinit`], `ArrayList`, `HashMap`, `Future(T)`, `TaskGroup`, `Scope`, `SimIo`, `Uring`, `TraceSession`). Heap owners must be cleaned up or moved on every path. |
| **`PBUF_RING`** | Linux `io_uring` kernel-managed provided buffer ring (`IORING_REGISTER_PBUF_RING`). Allows `std.zest.Uring.netRecvProvided` to receive network packets with zero per-connection idle stack/heap read buffers. |
| **`pprof`** | Standard profiling format (`perftools.profiles.Profile` `.pb.gz`) popularized by Go. `std.zest.pprof` produces `.pb.gz` CPU (`SIGPROF`) and heap (`AllocProfiler`) profiles without root privileges or `perf_event_open`. |
| **Roofline** | A performance ceiling model comparing a kernel's achieved memory bandwidth (`GB/s`) or compute throughput against the hardware's physical maximum to identify whether a kernel is memory-bound or compute/occupancy-bound. |
| **Second-class borrow** | A temporary reference (`View`) that exists only in lexical scopes and function parameters/returns — never stored in heap containers or owner structs. Eliminates lifetime annotations (`'a`). |
| **`SimGpu`** | Single-threaded deterministic CPU GPU simulator (`std.zest.gpu.sim_gpu`) that runs compute dispatches under seeded schedules and catches shared-memory RAW/WAR/WAW races, divergent barriers, OOB/UAF accesses, and missing cross-dispatch barriers with `traceHash()` replay. |
| **`SimIo`** | Single-threaded deterministic cooperative-fiber `std.Io` runtime (`std.zest.SimIo`) with seeded scheduling, instant virtual time travel, `PROT_NONE` guard pages, `0xA5` stack watermarks, and rolling `traceHash()`. |
| **`SlotMap(T)`** | Data-oriented growable generational arena (`std.zest.SlotMap(T)`) separating hot 2-byte `SlotMeta` arrays from `T` payloads, enabling O(1) insert/remove/lookup, borrow-free iteration (`nextHandle`), and safe cyclic graphs. |
| **SPIR-V** | Standard Portable Intermediate Representation — the binary shader format consumed by Vulkan 1.2+ compute drivers (`ZEST_SSA_SPIRV=1` emits SPIR-V 1.6 with `PhysicalStorageBuffer64` without LLVM). |
| **Substrate (`.zig`)** | A plain Zig module compiled without `-fzest` that isolates irreducible unsafe operations (FFI, syscalls, inline assembly, raw `io_uring` or GPU rings) behind a small, audited API consumed by Core `.zest` modules. |
| **Type Wall** | Core Zest's rule partitioning every type into strictly separated `Value`, `Owner`, and `View` universes — forbidding structs that mix `Owner` and `View` fields, `**T`, raw pointers (`[*]T`, `[*c]T`, `*anyopaque`), and recursive pointer cycles. |
| **UMA** | Unified Memory Architecture — hardware (such as AMD Ryzen APUs and Apple Silicon) where CPU and GPU share the same physical RAM, enabling zero-copy `USERPTR` buffers and direct host inspection of GPU `WaveRecord` rings. |
| **Value** | Universe 1 of the Type Wall: plain copyable data (`u32`, `f64`, POD structs, enums, `Handle(T)`) with no heap ownership and no borrowed pointers. |
| **View (Ref)** | Universe 3 of the Type Wall: a temporary borrowed reference (`*T`, `*const T`, `[]T`, `[]const T`, `OutSlice(T)`, `Channel(T)`). Cannot be stored inside `Owner` structs, reassigned via `var`, or returned unless borrowed from parameter 0. |
| **Wave64** | AMD GCN5/Vega's 64-lane SIMD execution unit (also called a subgroup of width 64). All 64 lanes execute the same instruction in lockstep under a 64-bit `EXEC` mask. |
| **`ZestSSA`** | Zest's zero-LLVM native SSA optimizing backend (`src/zest_ssa/`), targeting Linux `x86_64`/`aarch64`, Windows `x86_64`, macOS `aarch64`, SPIR-V 1.6, and AMD `gfx90c` `.hsaco`, backed by 50 Lean 4 proofs. |
