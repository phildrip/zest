# Zest Safety Test Suite (`zest-tests/`)

Compile-fail (negative) and compile-pass (positive) test corpus for Zest's static memory, lifetime, ownership, and concurrency safety checker (**32 thematic `.zest` files covering 472 logical checks**, running in **~1.4s**).

Every non-`CORE-ONLY` test file is **valid Zig 0.17.1** (and reachable from `pub fn main()` so Zig's lazy semantic analysis lowers every case into `AIR`).

## Categories

| Directory | Pass | Files | Checks | Focus | Upstream Inspiration |
|---|---|---|---|---|---|
| `01_raw_unsafe/` | Pass 1 | 7 | 102 | Raw casts, `[*]T`/`[*c]T`, inline asm, `extern "c"`, bare unions, `undefined` reads | Swift SE-0458 (`StrictMemorySafety`), Zig `test/cases/safety/` |
| `02_escape_lifetime/` | Pass 2 | 2 | 25 | Dangling stack pointers/slices, global/out-param/struct/arena escapes | Swift SE-0446 (`lifetime_dependence`), Rust `tests/ui/lifetimes/` |
| `03_aliasing/` | Pass 2 | 7 | 130 | Overlapping mutable borrows, container mutation while borrowed, `@memcpy` alias, union tag switch | Rust `tests/ui/borrowck/`, Miri `stacked_borrows`, Zig `memcpy_alias` |
| `04_affine_ownership/` | Pass 3 | 3 | 65 | Use-after-free, double-free (branches/loops), leaks (normal/early return/`try` error/overwrite) | Swift `moveonly`, Austral linear tests, Miri `dangling_pointers` |
| `05_data_races/` | Pass 4 | 4 | 44 | Unsynchronized shared mutable state & stack escapes across `std.Thread.spawn` / `Scope` / `Mutex` | Rust `tests/ui/threads-sendsync/`, Swift `sendable`, Miri `data_race` |
| `06_safe_positive/` | All | 4 | 47 | Idiomatic safe Zig/Zest patterns that must **always** compile cleanly | TigerStyle / safe Zig patterns |
| `07_core_zest/` | All | 5 | 59 | Core Zest type-wall, red-team, and `std.zest` primitive regression tests (`CORE-ONLY`) | Zest red-team & core invariants |
| **Total** | | **32** | **472** | | |

## Header Directives

Compacted negative test files use `// EXPECT-MULTI` with exact per-line `//~ ERROR` (or `//~^ ERROR` for the previous line) markers:

```zig
// EXPECT-MULTI
// PASS: 2
// DESC: Compacted 03_aliasing/alias_borrows_and_calls_1 (22 cases)

const std = @import("std");

const case_two_mut_refs = struct {
    pub fn zest_entry() void {
        var x: u32 = 1;
        const p1 = &x;
        const p2 = &x; //~ ERROR: zest.core.alias_conflict
        p1.* = 2;
        p2.* = 3;
    }
};
```

Standalone negative tests use `// EXPECT-ERROR:`:

```zig
// EXPECT-ERROR: zest.raw.extern_ffi
// PASS: 1
// DESC: Declaring and calling an extern "c" function.
```

Positive tests use `// EXPECT-OK` (with optional `// CHECKS: <N>` for compacted multi-case files):

```zig
// EXPECT-OK
// CHECKS: 18
// PASS: 0
// DESC: Compacted 06_safe_positive/pos_borrows_and_slices (18 cases)
```

## Running

```bash
# Run Zest safety verification (32 files / 472 checks, ~1.4s):
./zest-out/bin/zest run zest-tests/runner.zig -- --compiler ./zest-out/bin/zest

# Run CLI/infra tests (13 tests: check, .zest imports, JSON diagnostics, -fzest):
./zest-out/bin/zest run zest-tests/runner.zig -- --infra --compiler ./zest-out/bin/zest

# Verify every non-CORE-ONLY test compiles cleanly as plain Zig 0.17.1:
./zest-out/bin/zest run zest-tests/runner.zig -- --verify-baseline --compiler ./zest-out/bin/zest

# Filter by pass or substring for fast inner-loop iteration:
./zest-out/bin/zest run zest-tests/runner.zig -- --pass 1
./zest-out/bin/zest run zest-tests/runner.zig -- --filter mutex
```
