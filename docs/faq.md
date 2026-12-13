# Frequently Asked Questions

## Why not just use Rust?

Rust is an excellent language, and Zest borrows heavily from Rust's affine ownership and exclusivity ideas. Zest explores a different point in the design space:

- **No lifetime syntax (`'a`, `where T: 'a`, HRTB):** Core Zest uses a three-universe type wall (`Value`, `Owner`, `View`) plus second-class borrows and generational handles (`SlotMap(T)` / `Handle(T)`). You never annotate lifetimes.
- **Fast zero-LLVM native builds:** `ZestSSA` compiles clean projects **7.1×–12.0× faster** than LLVM-backed Zig and **2.3× faster** than Rust with ThinLTO (see [Benchmarks](under-the-bonnet/benchmarks.md)).
- **Explicit allocators & comptime:** Zest keeps Zig's explicit `std.mem.Allocator` discipline, `comptime` generics, and zero hidden control flow.
- **Colorless structured async + built-in DST:** Async functions are ordinary Zig functions taking `io: std.Io`; the same code runs on Linux M:N `io_uring` fibers (`std.zest.Uring`) or deterministic virtual-time simulation (`std.zest.SimIo`).

If you want first-class references inside structs (`struct Foo<'a> { s: &'a str }`), mature cross-platform ecosystem crates, or trait-based polymorphism, Rust is the better tool.

---

## Why fork Zig instead of contributing upstream?

Upstream Zig maintains a strict policy against AI-generated or AI-assisted contributions. Zest is developed heavily with AI assistance. Keeping Zest as a separate fork respects upstream's policy while letting us iterate rapidly on static safety checking (`-fzest`), the native `ZestSSA` backend, `std.zest.Uring`/`SimIo`, and C/C++20 translators.

Zest stays close to **Zig 0.17.1** (`builtin.zig_version == "0.17.1"`), so existing Zig packages, `build.zig.zon` manifests, and ZLS continue to work.

---

## Is there an `unsafe` escape hatch inside `.zest` files?

**No inline `unsafe {}` block.** That is intentional.

In Zest, the safety boundary is **module-level**, not expression-level:
- `.zest` files (and `.zig` modules with `-fzest` / `.zest = true`) are **100% Core Zest** — fail-closed against raw pointers, `@ptrCast`, `extern`, and inline assembly.
- Plain `.zig` modules without `-fzest` compile identically to stock Zig 0.17.1 and act as your audited FFI, syscall, or hardware substrate.

This keeps every unsafe operation visible in your module graph and build configuration rather than scattered across inline blocks. See [The `.zest` / `.zig` Safety Boundary](guides/zest-zig-boundary.md).

---

## What is the license? Is Zest open-core or proprietary?

Zest itself is **MIT-licensed** (forked from Zig 0.17.1; see `LICENSE` in the repository root). Every compiler feature documented here — `-fzest` static checking, `ZestSSA`, `std.zest` (`SlotMap`, `SimIo`, `Uring`), `translate-c -fidiomatic`, and `translate-cpp` — is part of the MIT-licensed open-source compiler and standard library.

---

## What platforms are supported? What is the cross-platform roadmap?

- **Today (`v0.1.0`):**
  - **Linux `x86_64`** is the primary tested platform for `ZestSSA` (default-on for `x86_64` Release builds) and `std.zest.Uring` (Linux `io_uring`).
  - Core Zest static analysis (`-fzest`) and `std.zest.SimIo` are platform-independent (`SimIo` uses Zig 0.17's `std.Io.fiber.contextSwitch` supporting `x86_64`, `aarch64`, and `riscv64`, with POSIX `PROT_NONE` guard pages on Linux and libc-linked BSD/macOS).
  - Plain `.zig` code retains stock Zig 0.17.1 cross-compilation capabilities.
- **Planned / in progress:**
  - Additional `ZestSSA` targets (`aarch64` Linux/macOS and RISC-V).
  - Pure-Zig libc primitives to shrink the C trust boundary.
  - Declarative substrate contracts so `.zig` libraries can declare ownership and write-only buffer invariants directly instead of relying on a compiler-side `std` allowlist.
  - Full-project C++20 translation (`compile_commands.json`).

---

## Does Zest catch deadlocks, integer overflow, or logic bugs statically?

- **Deadlocks & logic bugs:** Not statically proven, though `std.zest.SimIo` detects deadlocks deterministically at simulation time (the instant all fibers block with no pending timers) and explores hundreds of schedules in milliseconds.
- **Integer overflow, slice bounds, null/optional unwraps, active union tags:** Enforced at runtime in `Debug` and `ReleaseSafe` builds, with `ZestSSA`'s range analysis (`range.zig`) statically eliding checks it proves redundant.
- **Trusted `std` & unchecked `.zig` modules:** Outside the static proof; audit them as your TCB (trusted computing base).
