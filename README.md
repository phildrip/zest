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

- `std.zest.OwnedSlice(T)` — affine owned heap slice (`Owner` universe) requiring `deinit` or move
- `std.zest.Mutex(T)` — lock-bound mutex container; data is only accessible inside `withLock`
- `std.zest.Scope` / `std.zest.scope` — fixed-capacity structured concurrency scope joining all spawned tasks on exit
- `std.zest.OutSlice(T)` — safe uninitialized write-then-commit output slice wrapper
- `std.zest.BoundedArray(T, capacity)` — value-semantics stack-allocated growable array
- `std.zest.Pool(T, capacity)` / `PoolHandle(T, capacity)` / `Handle(T)` — affine checked object pool
- `std.zest.pod` — safe byte-reinterpretation helpers (`bytesOf`, `asBytes`, `sliceAsBytes`, `read`, `write`, etc.) without raw `@ptrCast`
- `std.zest.splitAt` / `splitAtConst` — disjoint mutable/const slice splitting verified by Zest

---

## Core Zest (`-fzest-core`)

Core Zest is an opt-in, **fail-closed** statically memory-safe and data-race-free subset of Zig 0.17 (`-fzest-core` on the CLI, or `.zest_core = true` on a `std.Build.Module` in `build.zig`). The goal is Rust-class memory and concurrency guarantees for application/core logic without lifetime annotations, while thin unsafe/FFI shells stay in regular Zig outside the Core module boundary.

### What Core Zest Checks

1. **Statically enforced at compile time (`src/ZestCore.zig` + `UninitChecker`):**
   - **Use-after-free, double-free, and leaks:** Affine `Owner` state tracking (`OwnedSlice`, `ArrayList`, `MultiArrayList`, `HashMap`, `ArenaAllocator`, `Scope`, etc.) across branches, loops, `try`/error returns, and moves.
   - **Dangling stack pointers & escaping references:** Returned `Ref`/`View` values must provably originate from parameter 0 (or static literals/`null`/error); refs/views cannot escape into heap, globals, or owner structs.
   - **Mutable aliasing & iterator invalidation:** Local exclusivity (`alias_conflict`) banning overlapping mutable + mutable/shared borrows (allowing disjoint struct fields, constant indices/slice ranges, `splitAt`, and `copyForwards`).
   - **Data races:** Bans unsynchronized mutable globals (`var` is only allowed for `std.atomic.Value` or `std.zest.Mutex`) and raw `std.Thread`; `std.zest.Scope.spawn` enforces `Send`/sync-safe arguments; `std.zest.Mutex(T)` fields cannot be accessed outside `withLock`.
   - **Uninitialized memory reads:** `UninitChecker` rejects reads of `undefined` and uninitialized struct padding.
   - **Raw/unsafe UB & FFI escapes:** Closed AIR instruction allowlist rejects unsafe casts (`@ptrCast` changing pointee, runtime `@ptrFromInt`, `@fieldParentPtr`, non-`Value` `@bitCast`), `[*]T`/`[*c]T`/`*anyopaque`/`allowzero`, untagged unions, inline asm, `extern` FFI, `std.posix`/`std.os`/`std.c`, and calls to non-Core user modules.
2. **Handled by Zig's type system & runtime safety (Debug / ReleaseSafe):**
   - Non-null `*T` pointers (`allowzero` and runtime `@ptrFromInt(0)` are banned); unwrapping `?*T` (`.?`), slice bounds checks, integer overflow, and active union tag checks remain runtime-checked in Debug/`ReleaseSafe`.
3. **Outside scope (not prevented):**
   - Deadlocks, runtime panics/OOM, logic bugs, or unsafe code inside trusted `std` or non-Core FFI modules.

### Concessions vs Unrestricted Zig

To keep checking small, predictable, and fail-closed without lifetime annotations or whole-program points-to analysis, Core Zest enforces seven deliberate restrictions:

1. **3-Universe Type Wall (`Value` / `Owner` / `Ref`–`View`):** No `[*]T`, `[*c]T`, `*anyopaque`, `allowzero`, untagged unions, runtime function pointers/`**T`, or structs/unions mixing `Owner` + `Ref`.
2. **Second-class borrows:** Refs and views (`*T`, `[]T`, view structs) cannot be stored in heap/global/owner structs and cannot be reassigned via `var` bindings.
3. **Single-source return borrow rule:** Returning a `Ref`/`View` may only borrow from **parameter 0** (or a static literal/`null`/error).
4. **Structured concurrency & encapsulated locks only:** No raw `std.Thread` or free-floating mutexes — concurrency uses `std.zest.Scope` with `std.zest.Mutex(T).withLock` or `std.atomic.Value`.
5. **No arbitrary mutable globals:** Module-level `var` is restricted to `std.atomic.Value` or `std.zest.Mutex`.
6. **Strict module boundary:** Core modules cannot call `extern`, `std.posix`/`os`/`c`, or non-Core user modules directly.
7. **Fail-closed AIR allowlist:** Any AIR op not explicitly allowlisted is rejected by default.

---

## Quick Usage

```bash
# Type-check and safety-check a .zest file (no binary emission)
zig check path/to/file.zest

# Check plain .zig code with Core Zest fail-closed safety enabled
zig test -fno-emit-bin -fzest-core src/my_core_module.zig

# Check plain .zig code with standard Zest enabled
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

# Run corpus under Core Zest mode (-fzest-core), including 07_core_zest/
./zig-out/bin/zig run zest-tests/runner.zig -- --core
```

---

## Current Status & Performance

Verified with the `ReleaseFast` build (`-Doptimize=ReleaseFast -Denable-llvm=false`):

- **Safety test corpus (`zest-tests/`):** `369/369` passing in `15.49s` vs `15.04s` baseline Zig 0.17.1 (`+0.45s` / `+3.0%` total overhead across 369 tests), plus `13/13` CLI/infra tests in `2.50s`.
- **Real-world GUI & systems stress test (`huey`):** `31/31` pure Zig targets (`11.84s` total), unit tests, and the full Wayland bar application (`0.48s`) compile cleanly with `-fzest` while keeping syscalls isolated in `-fno-zest` (`os_raw.zig`) and remaining `100%` compatible with stock Zig 0.17.1.
- **Zest vs Rust (honest scope):** Inside `-fzest` modules, Zest enforces Rust-comparable rules against uninitialized reads, aliasing, stack/arena escapes, UAF/double-free/leaks, and data races without lifetime annotations; pair `-fzest` with `ReleaseSafe` runtime builds to retain slice-bounds and arithmetic-overflow safety. Rust remains stronger on modular higher-order lifetime polymorphism (`'a`), type-system visibility (`private` / `Send` / `Sync` traits), and automatic `Drop`.

---

## Codebase Layout

- [src/ZestCore.zig](src/ZestCore.zig) — Core Zest (`-fzest-core`) fail-closed checker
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
