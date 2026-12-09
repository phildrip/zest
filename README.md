# Zest

**Fail-closed static memory, initialization, aliasing, ownership, and data-race safety checks for Zig.**

Zest is an experimental fork of **Zig 0.17.1** (`zig-bootstrap` / self-hosted compiler) that checks `.zest` files unconditionally and plain `.zig` modules when opted in with **`-fzest`** (or `.zest = true` on a `std.Build.Module` in `build.zig`). The goal is Rust-class memory and concurrency guarantees for application and core logic without lifetime annotations, while keeping plain `.zig` builds 100% compatible with stock Zig.

---

## What Zest Checks

1. **Statically enforced at compile time (`src/zest_core.zig` + `src/zest_check.zig`):**
   - **Use-after-free, double-free, and leaks:** Affine `Owner` state tracking (`OwnedSlice`, `ArrayList`, `MultiArrayList`, `HashMap`, `ArenaAllocator`, `Scope`, etc.) across branches, loops, `try`/error returns, and moves.
   - **Dangling stack pointers & escaping references:** Returned `Ref`/`View` values must provably originate from parameter 0 (or static literals/`null`/error); refs/views cannot escape into heap, globals, or owner structs.
   - **Mutable aliasing & iterator invalidation:** Local exclusivity (`alias_conflict`) banning overlapping mutable + mutable/shared borrows (allowing disjoint struct fields, constant indices/slice ranges, `splitAt`, and `copyForwards`).
   - **Data races:** Bans unsynchronized mutable globals (`var` is only allowed for `std.atomic.Value` or `std.zest.Mutex`) and raw `std.Thread`; `std.zest.Scope.spawn` enforces `Send`/sync-safe arguments; `std.zest.Mutex(T)` fields cannot be accessed outside `withLock`.
   - **Uninitialized memory reads:** `UninitChecker` rejects reads of `undefined` and uninitialized struct padding across control flow, loops, and out-buffer helpers (`std.zest.OutSlice`, `std.zest.BoundedArray`).
   - **Raw/unsafe UB & FFI escapes:** Closed AIR instruction allowlist rejects unsafe casts (`@ptrCast` changing pointee, runtime `@ptrFromInt`, `@fieldParentPtr`, non-`Value` `@bitCast`), `[*]T`/`[*c]T`/`*anyopaque`/`allowzero`, untagged bare unions, inline asm, `extern` FFI, `std.posix`/`std.os`/`std.c`, and direct calls to non-Zest user modules.
2. **Handled by Zig's type system & runtime safety (Debug / ReleaseSafe):**
   - Non-null `*T` pointers (`allowzero` and runtime `@ptrFromInt(0)` are banned); unwrapping `?*T` (`.?`), slice bounds checks, integer overflow, and active union tag checks remain runtime-checked in Debug/`ReleaseSafe`.
3. **Outside scope (not prevented):**
   - Deadlocks, runtime panics/OOM, logic bugs, or unsafe code inside trusted `std` or non-Zest FFI modules.

### Concessions vs Unrestricted Zig

To keep checking small, predictable, and fail-closed without lifetime annotations or whole-program points-to analysis, Zest enforces seven deliberate restrictions:

1. **3-Universe Type Wall (`Value` / `Owner` / `Ref`–`View`):** No `[*]T`, `[*c]T`, `*anyopaque`, `allowzero`, untagged unions, runtime function pointers/`**T`, or structs/unions mixing `Owner` + `Ref`.
2. **Second-class borrows:** Refs and views (`*T`, `[]T`, view structs) cannot be stored in heap/global/owner structs and cannot be reassigned via `var` bindings.
3. **Single-source return borrow rule:** Returning a `Ref`/`View` may only borrow from **parameter 0** (or a static literal/`null`/error).
4. **Structured concurrency & encapsulated locks only:** No raw `std.Thread` or free-floating mutexes — concurrency uses `std.zest.Scope` with `std.zest.Mutex(T).withLock` or `std.atomic.Value`.
5. **No arbitrary mutable globals:** Module-level `var` is restricted to `std.atomic.Value` or `std.zest.Mutex`.
6. **Strict module boundary:** Zest modules cannot call `extern`, `std.posix`/`os`/`c`, or non-Zest user modules directly.
7. **Fail-closed AIR allowlist:** Any AIR op not explicitly allowlisted is rejected by default.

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

## Quick Usage

```bash
# Type-check and safety-check a .zest file (no binary emission)
zig check path/to/file.zest

# Check plain .zig code with Zest fail-closed safety enabled
zig test -fno-emit-bin -fzest src/my_core_module.zig

# Machine-readable JSON diagnostics (compatible with IDE / CI tooling)
zig check --error-format=json path/to/file.zest
```

In `build.zig`, enable Zest on a `std.Build.Module` with `.zest = true`. Modules without `.zest = true` (or passed `-fno-zest`) remain unchecked stock Zig, serving as the audited trust boundary for thin FFI / C-ABI / OS-syscall shells.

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
# Run all 32 compacted compile-pass / compile-fail Zest safety test files (472 checks, ~1.4s)
./zig-out/bin/zig run zest-tests/runner.zig -- --compiler ./zig-out/bin/zig

# Run CLI & module isolation tests (13 tests)
./zig-out/bin/zig run zest-tests/runner.zig -- --infra --compiler ./zig-out/bin/zig

# Verify baseline test cases compile cleanly as valid stock Zig 0.17.1
./zig-out/bin/zig run zest-tests/runner.zig -- --verify-baseline

# Fast inner-loop filtering
./zig-out/bin/zig run zest-tests/runner.zig -- --pass 2
./zig-out/bin/zig run zest-tests/runner.zig -- --filter mutex
```

---

## Codebase Layout

- [src/zest_core.zig](src/zest_core.zig) — Fail-closed Zest static safety checker (3-universe type wall, affine ownership, borrow/aliasing exclusivity, structured concurrency, closed AIR allowlist)
- [src/zest_check.zig](src/zest_check.zig) — Sema raw-unsafe checks, `UninitChecker` (`AbsVal` definite-initialization pass), JSON diagnostics, and pass orchestration
- [src/zest_common.zig](src/zest_common.zig) — Shared diagnostics, type/nav inspection, call classifiers, and range math
- [lib/std/zest.zig](lib/std/zest.zig) — Safe `std.zest` primitives
- [zest-tests/](zest-tests/) — Compile-pass/compile-fail safety corpus (32 thematic files, 472 checks) and CLI/infrastructure test suite (13 tests)

---

## Upstream & License

Forked from **Zig 0.17.1** (`upstream`: `https://codeberg.org/ziglang/zig.git`). Licensed under the **MIT License** — see [LICENSE](LICENSE).
