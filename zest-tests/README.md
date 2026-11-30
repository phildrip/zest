# Zest Safety Test Suite (`zest-tests/`)

Compile-fail (negative) and compile-pass (positive) test corpus for Zest's static memory, lifetime, ownership, and concurrency safety checker.

Every test case is a small, self-contained `.zest` program that is **valid Zig 0.17.1** (and reachable from `pub fn main()` so Zig's lazy semantic analysis actually lowers it into `AIR`).

## Categories

| Directory | Pass | Focus | Upstream Inspiration |
|---|---|---|---|
| `01_raw_unsafe/` | Pass 1 | Raw casts, `[*]T`/`[*c]T`, inline asm, `extern "c"`, bare unions, `undefined` reads | Swift SE-0458 (`StrictMemorySafety`), Zig `test/cases/safety/` |
| `02_escape_lifetime/` | Pass 2 | Dangling stack pointers/slices, global/out-param/struct/arena escapes | Swift SE-0446 (`lifetime_dependence`), Rust `tests/ui/lifetimes/` |
| `03_aliasing/` | Pass 2 | Overlapping mutable borrows, container mutation while borrowed, `@memcpy` alias, union tag switch | Rust `tests/ui/borrowck/`, Miri `stacked_borrows`, Zig `memcpy_alias` |
| `04_affine_ownership/` | Pass 3 | Use-after-free, double-free (branches/loops), leaks (normal/early return/`try` error/overwrite) | Swift `moveonly`, Austral linear tests, Miri `dangling_pointers` |
| `05_data_races/` | Pass 4 | Unsynchronized shared mutable state & stack escapes across `std.Thread.spawn` | Rust `tests/ui/threads-sendsync/`, Swift `sendable`, Miri `data_race` |
| `06_safe_positive/` | All | Idiomatic safe Zig/Zest patterns that must **always** compile cleanly | TigerStyle / safe Zig patterns |

## Header Directives

Each test file starts with simple comment directives:

```zig
// EXPECT-ERROR: zest.escape.local_ref
// PASS: 2
// REF: rust/tests/ui/lifetimes/return-local-ref.rs
// DESC: Returning a pointer to a stack-allocated local variable.
```

Or for positive tests:

```zig
// EXPECT-OK
// PASS: 0
// DESC: Safe disjoint struct field mutable borrows.
```

## Running

```bash
# Verify every test is valid Zig 0.17.1 (all 53 unsafe tests currently compile under stock Zig):
zig run zest-tests/runner.zig -- --verify-baseline --compiler zig

# Run CLI/infra tests (check, .zest imports, --error-format=json):
zig run zest-tests/runner.zig -- --infra

# Run Zest safety verification (expects EXPECT-ERROR cases to fail with matching error code):
zig run zest-tests/runner.zig

# Filter by pass or substring for fast inner-loop iteration:
zig run zest-tests/runner.zig -- --pass 1
zig run zest-tests/runner.zig -- --filter uaf
```
