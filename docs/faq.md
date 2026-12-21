# Frequently Asked Questions

## Why not just use Rust?

Rust is an excellent language, and Zest borrows heavily from Rust's affine ownership and exclusivity ideas. Zest explores a different point in the design space:

- **No lifetime syntax (`'a`, `where T: 'a`, HRTB):** Core Zest uses a three-universe type wall (`Value`, `Owner`, `View`) plus temporary (second-class) borrows and generational handles (`SlotMap(T)` / `Handle(T)`). You never annotate lifetimes.
- **Fast zero-LLVM native builds:** `ZestSSA` compiles clean projects **11.9×–12.8× faster** than LLVM-backed Zig and **2.4× faster** than Rust with ThinLTO (see [Benchmarks](under-the-bonnet/benchmarks.md)).
- **Explicit allocators & comptime:** Zest keeps Zig's explicit `std.mem.Allocator` discipline, `comptime` generics, and zero hidden control flow.
- **Colorless structured async + built-in deterministic simulation:** Async functions are ordinary functions taking `io: std.Io`; the same code runs on Linux M:N `io_uring` fibers (`std.zest.Uring`) or deterministic virtual-time simulation (`std.zest.SimIo`).

If you want first-class references inside structs (`struct Foo<'a> { s: &'a str }`), a large cross-platform crate ecosystem, or trait-based polymorphism today, Rust is the better tool.

---

## Why fork Zig instead of contributing upstream?

Upstream Zig maintains a strict policy against AI-generated or AI-assisted contributions. Zest is developed heavily with AI assistance. Keeping Zest as a separate fork respects upstream's boundaries while letting us iterate freely on compile-time safety (`-fzest`), the zero-LLVM `ZestSSA` backend, native async runtimes, GPU compute, and C/C++20 translators.

Zest stays close to **Zig `0.17.1`** (`builtin.zig_version` stays `0.17.1`, `builtin.zig_version_string` stays `"0.17.1"`), so existing `.zig` files, `build.zig.zon` manifests, and ZLS continue to work.

---

## Why is the binary named `zest`?

The compiler binary is **`zest`** (`./zest-out/bin/zest` when built from source, `zest.exe` on Windows), and `zest build` writes outputs to `zest-out/` by default (instead of `zig-out/`). Release archives intentionally ship only `bin/zest` (`bin/zest.exe` on Windows) so Zest never shadows an existing upstream `zig` installation on `PATH`. If you want a `zig` alias for scripts or tools that expect that name, you can symlink or alias it yourself.

---

## Can a `-Duse-llvm=false` Zest build compile C code?

It depends on whether you are importing headers or compiling `.c` source files:

- **C headers (`@cImport`) and `zest translate-c`:** Work out of the box without LLVM (via Zig's built-in `aro` frontend).
- **Standalone `.c` source files (`addCSourceFile`):** Currently require an LLVM-enabled compiler or an external C compiler, because `aro` does not yet emit C object files.
- **C++20 translation (`zest translate-cpp`):** Needs an LLVM-enabled `zig` binary for `zig c++` Clang AST dumping (pass `--zig-exe` or set `ZEST_CLANG_ZIG`).

---

## Is there an `unsafe` escape hatch inside `.zest` files?

**No inline `unsafe {}` block.** That is intentional.

In Zest, the safety boundary is **file/module-level**, not expression-level:
- `.zest` files (and `.zig` modules with `-fzest` / `.zest = true`) are **100% Core Zest** — fail-closed against raw pointers, `@ptrCast`, `extern`, and inline assembly.
- Plain `.zig` modules without `-fzest` compile identically to stock Zig `0.17.1` and act as your audited FFI, syscall, or hardware substrate.

This keeps every unsafe operation visible in your module graph and `build.zig` rather than scattered across inline blocks. See [The `.zest` / `.zig` Safety Boundary](guides/zest-zig-boundary.md).

---

## What is the license? Is Zest open-core or proprietary?

Zest is **MIT-licensed** (forked from Zig `0.17.1`; see `LICENSE` in the repository root). Every compiler feature documented here — `-fzest` static checking, `ZestSSA`, `std.zest`, GPU compute & tracing, `pprof`, `translate-c -fidiomatic`, `translate-cpp`, and the Lean 4 proofs — is part of the MIT-licensed open-source repository.

---

## What platforms and GPUs are supported?

- **CPU & OS (`v0.1.0`):**
  - **Linux `x86_64` & `aarch64`:** Full `ZestSSA` (AVX2 on `x86_64`, NEON auto-vec on `aarch64`), native `io_uring` (`std.zest.Uring`), zero-privilege `pprof` CPU profiler, prebuilt `x86_64` archive.
  - **macOS `aarch64` (Apple Silicon):** Full `ZestSSA` (Mach-O, NEON auto-vec, `x18` reserved), native `kqueue` (`std.zest.Kqueue`), prebuilt archive.
  - **Windows `x86_64`:** Full `ZestSSA` (COFF / Win64), native `IOCP` (`std.zest.Iocp`), prebuilt archive.
  - **Other targets (e.g. `wasm32`):** Compile via Zig's built-in non-LLVM backends; `-fzest` static safety runs on every Zig target.
- **GPU Compute (`std.zest.gpu`, experimental preview):**
  - **Today:** `SimGpu` (deterministic CPU simulator on any machine), **Vulkan 1.2+** (`PhysicalStorageBuffer64`), and bare-metal Linux **AMD `/dev/kfd`** (`gfx90c`) with zero-sync Wave64 tracing (`std.zest.gpu.trace`).
  - **Planned:** **NVIDIA PTX** and **Apple Metal**.
- **Planned compiler work:** `aarch64` large struct returns (`sret`), code outlining to shrink `.text`, Go-style `interface` dynamic dispatch for `View`/`Box`, a parallel linker, and a pure-Zest static `libc`.

---

## Does Zest catch deadlocks, integer overflow, or logic bugs statically?

- **Deadlocks & logic bugs:** Not statically proven, though `std.zest.SimIo` detects async deadlocks deterministically at simulation time (the instant all fibers block with no pending timers) and `SimGpu` detects divergent GPU barriers and shared-memory races on CPU.
- **Integer overflow, slice bounds, null/optional unwraps, active union tags:** Checked at runtime in `Debug` and `ReleaseSafe` builds, with `ZestSSA`'s range analysis (`range.zig`) statically eliding checks it proves redundant. `ReleaseFast` disables those runtime checks.
- **Trusted `std` & unchecked `.zig` modules:** Outside the static proof; audit them as your trusted computing base.
