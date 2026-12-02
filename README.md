# Zest

**Static memory, initialization, aliasing, ownership, and data-race safety checks for Zig.**

Zest is an experimental fork of **Zig 0.17.1** (`zig-bootstrap` / self-hosted compiler) that runs four intra-procedural/inter-procedural safety passes over Zig AIR and ZIR — bringing Rust-style memory and thread safety guarantees to idiomatic Zig without lifetime annotations, while keeping plain `.zig` builds 100% compatible with stock Zig.

---

## Key Capabilities

Zest checks `.zest` files unconditionally, and checks plain `.zig` modules whenever opted in with **`-fzest`** (leaving FFI/syscall substrate modules isolated under `-fno-zest`):

1. **Pass 1 — Raw Unsafe & Definite Initialization** ([src/ZestCheck.zig](src/ZestCheck.zig))
   - Bans raw escape hatches (`@ptrCast`, `@ptrFromInt`, `@alignCast`, `@constCast`, `[*]T`, `[*:0]T`, `[*c]T`, inline asm, bare unions, and `extern fn` declarations) inside `-fzest` / `.zest` code.
   - Enforces definite initialization (`AbsVal` field/array/slice lattice) before reads across control flow, loops, and out-buffer helpers (`std.zest.OutSlice`, `std.zest.BoundedArray`).
2. **Pass 2 — Escape Lifetime & Mutable Aliasing** ([src/ZestEscapeAlias.zig](src/ZestEscapeAlias.zig), [src/ZestPlace.zig](src/ZestPlace.zig))
   - Tracks uniform projection paths (`[]Projection`) across nested structs, arrays, slices, and `std.MultiArrayList`.
   - Prevents returning or storing dangling stack pointers/slices or pointers outliving `ArenaAllocator` scopes.
   - Enforces XOR mutability (`zest.alias.mut_mut`, `zest.alias.mut_shared`, `zest.alias.slice_overlap`, `@memcpy` overlap, and per-argument `OpaquePlace` mutability).
3. **Pass 3 — Affine Ownership** ([src/ZestAffine.zig](src/ZestAffine.zig))
   - Tracks heap allocations (`alloc`/`create`/`free`/`destroy`) and `std.zest.Pool` handles across branches, loops, early returns, `try`/`errdefer`, and overwrites to catch use-after-free, double-free, and leaks at compile time.
4. **Pass 4 — Data Races & Lock-Guarded Structs** ([src/ZestRace.zig](src/ZestRace.zig), [src/ZestLockGuard.zig](src/ZestLockGuard.zig))
   - Rejects non-`Send` types/allocators, unsynchronized global state, overlapping mutable borrows, and unjoined local stack borrows (`errdefer thread.join()`) across `std.Thread.spawn`.
   - Flow-sensitively verifies pure-Zig lock-guarded structs (`std.atomic.Mutex`, `Thread.Mutex`, `Io.Mutex`, `Thread.RwLock`, `Io.RwLock`, and `std.atomic.Value` spinlock pairs) via ZIR lockset analysis (`ZestLockGuard`), rejecting unlocked accesses or external field bypasses.

---

## Standard Library Helpers (`std.zest`)

Defined in [lib/std/zest.zig](lib/std/zest.zig):

- `std.zest.OutSlice(T)` — safe uninitialized write-then-commit output slice wrapper
- `std.zest.BoundedArray(T, capacity)` — value-semantics stack-allocated growable array
- `std.zest.Pool(T, capacity)` / `PoolHandle(T, capacity)` / `Handle(T)` — affine checked object pool
- `std.zest.pod` — safe byte-reinterpretation helpers (`bytesOf`, `asBytes`, `sliceAsBytes`, `read`, `write`, etc.) without raw `@ptrCast`
- `std.zest.splitAt` / `splitAtConst` — disjoint mutable/const slice splitting verified by `ZestEscapeAlias`

---

## Quick Usage

```bash
# Type-check and safety-check a .zest file (no binary emission)
zig check path/to/file.zest

# Check plain .zig code with Zest enabled
zig test -fno-emit-bin -fzest src/my_module.zig

# Machine-readable JSON diagnostics (compatible with IDE / CI tooling)
zig check --error-format=json path/to/file.zest

# Multi-module FFI substrate isolation:
# Checked root + app library, unchecked raw OS syscall substrate module
zig test -fno-emit-bin \
  --dep os_raw -fzest -Mroot=src/app_test.zig \
  -fno-zest -Mos_raw=src/os_raw.zig
```

Modules compiled with `-fzest` are verified strictly; FFI / C-ABI / syscall substrates marked `-fno-zest` serve as the audited trust boundary (analogous to Rust's `unsafe` boundary).

---

## Building from Source

Requires Zig `0.17.1` in `PATH`.

```bash
# Fast compiler build for running Zest checks cleanly near stock Zig speed
zig build -Doptimize=ReleaseFast -Dversion-string=0.17.1-zest -Denable-llvm=false -Dno-langref

# Safety-checked compiler build
zig build -Doptimize=ReleaseSafe -Dversion-string=0.17.1-zest -Denable-llvm=false -Dno-langref

# Fast development rebuild during compiler work
zig build -Denable-llvm=false -Dno-langref -Dversion-string=0.17.1-zest
```

The resulting compiler binary is `./zig-out/bin/zig`.

---

## Running the Test Suite

See [zest-tests/README.md](zest-tests/README.md) for test directives and categories. Run suites sequentially (they share test scratch directories):

```bash
# Run all 369 compile-pass / compile-fail Zest safety tests
./zig-out/bin/zig run zest-tests/runner.zig

# Run CLI & multi-module isolation tests (13 tests)
./zig-out/bin/zig run zest-tests/runner.zig -- --infra

# Verify all 369 test cases compile cleanly as valid stock Zig 0.17.1
./zig-out/bin/zig run zest-tests/runner.zig -- --verify-baseline

# Fast inner-loop filtering
./zig-out/bin/zig run zest-tests/runner.zig -- --pass 2
./zig-out/bin/zig run zest-tests/runner.zig -- --filter spinlock
```

---

## Current Status & Performance

Verified with the `ReleaseFast` build (`-Doptimize=ReleaseFast -Denable-llvm=false`):

- **Safety test corpus (`zest-tests/`):** `369/369` passing in `15.49s` vs `15.04s` baseline Zig 0.17.1 (`+0.45s` / `+3.0%` total overhead across 369 tests), plus `13/13` CLI/infra tests in `2.50s`.
- **Real-world GUI & systems stress test (`huey`):** `31/31` pure Zig targets (`11.84s` total), unit tests, and the full Wayland bar application (`0.48s`) compile cleanly with `-fzest` while keeping syscalls isolated in `-fno-zest` (`os_raw.zig`) and remaining `100%` compatible with stock Zig 0.17.1.
- **Zest vs Rust (honest scope):** Inside `-fzest` modules, Zest enforces Rust-comparable rules against uninitialized reads, aliasing, stack/arena escapes, UAF/double-free/leaks, and data races without lifetime annotations; pair `-fzest` with `ReleaseSafe` runtime builds to retain slice-bounds and arithmetic-overflow safety. Rust remains stronger on modular higher-order lifetime polymorphism (`'a`), type-system visibility (`private` / `Send` / `Sync` traits), and automatic `Drop`.

---

## Codebase Layout

- [src/ZestCommon.zig](src/ZestCommon.zig) — Shared diagnostics, type/nav inspection, call classifiers, and range math
- [src/ZestCheck.zig](src/ZestCheck.zig) — Pass 1 (`AbsVal` initialization/raw checks) and multi-pass orchestration
- [src/ZestEscapeAlias.zig](src/ZestEscapeAlias.zig) & [src/ZestPlace.zig](src/ZestPlace.zig) — Pass 2 (escape lifetime, `InstVal`/`BlockJoin`, place algebra, aliasing)
- [src/ZestAffine.zig](src/ZestAffine.zig) — Pass 3 (affine ownership & leak/UAF/double-free tracking)
- [src/ZestRace.zig](src/ZestRace.zig) & [src/ZestLockGuard.zig](src/ZestLockGuard.zig) — Pass 4 (`std.Thread` data-race & ZIR lockset verification)
- [lib/std/zest.zig](lib/std/zest.zig) — Safe `std.zest` primitives
- [zest-tests/](zest-tests/) — Compile-pass/compile-fail safety and infrastructure test suite

---

## Upstream & License

Forked from **Zig 0.17.1** (`upstream`: `https://codeberg.org/ziglang/zig.git`). Licensed under the **MIT License** — see [LICENSE](LICENSE).
