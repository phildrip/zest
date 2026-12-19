# Zest

*Fast, safe code, fast.*

Zest is a fork of **Zig 0.17.1** exploring three connected ideas:

- **Static safety checks (`-fzest` / `.zest`)** for memory, initialization, aliasing, ownership, and data races, enforced without lifetime annotations (think rust-like safety).
- **A native SSA optimising backend (`ZestSSA`)** that compiles quickly and optimises both `ReleaseSafe` and `ReleaseFast` code, exploiting the extra guarantees proved by zest.
- **Idiomatic C and C++20 translators** (`zig translate-c -fidiomatic` and `zig translate-cpp`) to make migrating existing C and C++ codebases into readable Zig practical.

Plain `.zig` code continues to compile identically to stock Zig 0.17.1.

---

## Why a fork

Upstream Zig maintains a strict policy against AI-generated or AI-assisted contributions. Zest is developed heavily with AI assistance, and keeping it as a separate fork respects upstream's boundaries while giving us room to experiment freely with static analysis, compiler backends, and migration tooling.

Zest stays close to Zig 0.17.1 at the language and standard-library level (`builtin.zig_version` remains `0.17.1`), so existing Zig packages, `build.zig.zon` manifests, and editor tooling continue to work.

---

## Static safety (`-fzest` / `.zest`)

Zest checks `.zest` files unconditionally, and checks plain `.zig` modules when enabled via **`-fzest`** (or `.zest = true` on a `std.Build.Module` in `build.zig`). Unchecked `.zig` modules serve as the explicit boundary for FFI, syscalls, and low-level runtime code.

### What is checked statically?

- **Use-after-free, double-free, and leaks:** Affine ownership tracking for heap owners (`std.zest.OwnedSlice`, `std.ArrayList`, `std.MultiArrayList`, `std.HashMap`, `std.heap.ArenaAllocator`, `std.Io.Writer.Allocating`, `std.zest.Scope`) across branches, loops, error returns, and moves.
- **Dangling pointers and escaping borrows:** Returned references and views must provably borrow from parameter 0 (or static data/`null`/errors) and cannot be stored in globals, heap containers, or owner structs.
- **Aliasing and iterator invalidation:** Local exclusivity (`zest.core.alias_conflict`) forbids overlapping mutable borrows while permitting disjoint struct fields, constant indices and slice ranges, `splitAt`, `copyForwards`, `@memmove` on value slices, and read-only `std.Io.Reader.fixed` views. Diagnostics point to the conflict, where the borrow was created, and where it is later used.
- **Structured concurrency and async (`std.zest`):** Raw `std.Thread` is disallowed; concurrency goes through `std.zest.Scope` and cancellation-safe `std.zest.TaskGroup` / `Future` / `Channel` / `AsyncMutex` / `selectFirst` built on Zig 0.17's `std.Io`, with `Send`/sync checks, anti-clobber borrow proofs, and deterministic simulation via `std.zest.SimIo`. Shared mutable state goes through `std.zest.Mutex(T)` or `std.atomic.Value`.
- **Uninitialized memory:** `UninitChecker` tracks definite initialization across control flow, loops, struct padding, and write-only buffers (`std.zest.OutSlice`, `std.zest.BoundedArray`, `std.Io.Writer.fixed`, `std.Io.Reader.readSliceAll`/`readSliceEndian`/`readSliceShort`).
- **Unsafe escapes:** A fail-closed AIR allowlist rejects raw pointer casts, runtime `@ptrFromInt`, `@fieldParentPtr`, `[*]T`/`[*c]T`/`*anyopaque`/`allowzero`, untagged unions, inline assembly, `extern` declarations, `std.posix`/`std.os`/`std.c`, and unsafe `std.Io` methods that bypass bounds or constness.

### Runtime safety and scope

Non-null `*T` pointers, optional unwraps, slice bounds, integer overflow, and active union tags remain enforced by Zig's Debug and `ReleaseSafe` runtime checks (and are elided by `ZestSSA` where statically proven safe). Deadlocks, out-of-memory or panic aborts, application logic bugs, and code inside trusted `std` or non-Zest FFI modules are outside the static proof.

### Deliberate restrictions

To keep the checker small, predictable, and free of lifetime syntax, Core Zest imposes seven rules:

1. **Three-universe type wall (`Value`, `Owner`, `Ref`/`View`):** No `[*]T`, `[*c]T`, `*anyopaque`, `allowzero`, untagged unions, runtime function pointers, `**T`, recursive pointer cycles, or structs mixing `Owner` and `Ref` fields.
2. **Second-class borrows:** References and views cannot be stored in heap/owner structs or reassigned through `var` bindings.
3. **Single-source return borrow:** A returned reference or view may only borrow from parameter 0 (or static literals/`null`/errors).
4. **Structured concurrency:** Spawned tasks live in `std.zest.Scope`; shared mutable state uses `std.zest.Mutex(T)` or `std.atomic.Value`.
5. **Restricted mutable globals:** Only `std.atomic.Value` and `std.zest.Mutex`.
6. **Module boundary:** Core Zest modules cannot call `extern`, OS/C bindings, or non-Zest user modules directly.
7. **Fail-closed allowlist:** Operations not explicitly allowlisted are rejected by default.

---

## Native Backend (`ZestSSA`)

Zest includes a cross-platform SSA backend (`src/zest_ssa/`, default-on for `x86_64` Release builds) lowered from Zig's AIR:

- Byte-slice SROA and Braun `mem2reg`
- CFG simplification, jump threading, dominator-tree GVN, and instruction combining
- Alias analysis, `nocapture` analysis, LICM, and loop unswitching
- `ReleaseSafe` value-range analysis and bounds-check elimination (`range.zig`)
- Post-range AVX2 loop auto-vectorization (`vec_loop.zig`)
- VEX floating-point/FMA lowering, `cmov` if-conversion, and compact jump tables
- Segmented greedy register allocation with block-boundary splitting, spill-slot reuse, memory-operand folding, and affinity bundles (`regalloc.zig`)

When `-fzest` is active, the static exclusivity and immutability proofs feed directly into `ZestSSA` (enabling `noalias`, cross-call read-only LICM, `nocapture` guarded by `std.zest.Scope`, and overlap-check-free vectorization).

### Verified Performance (Wave P1–P4)

Measured on AMD Ryzen 7 5700G (Linux `x86_64`, `-mcpu=native`) with the pure-Zest harness [`benchmarks/run_all.zig`](benchmarks/run_all.zig) and [`benchmarks/winnow_vs_llvm.zig`](benchmarks/winnow_vs_llvm.zig):

- **10-kernel `ReleaseFast` compute suite (Wave P4, `benchmarks/run_all.zig`):** `ZestSSA` reaches **1.18× faster total runtime** and **1.28×–1.32× geomean speedup** vs Upstream Zig `0.17.1` LLVM (10/10 bit-exact checksum parity).
- **50k-LOC real-world compile speed (`winnow`, cold build, `-j6`):** **3.6× faster** than LLVM (`39.2 s` vs `141.7 s`) while matching or beating LLVM runtime (`hb-static.cc`: `0.98%` faster than LLVM, `1.761 s` vs `1.778 s`).
- **Zero safety tax:** Enabling `-fzest` on `kernels_core.zig` adds zero runtime penalty and accelerates `matmul_f64` and `dot_f64` via static `noalias` proofs.
- **Reproduce locally (zero Python required):** `./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig` (or `--quick` / `--only safety`). See [docs/under-the-bonnet/benchmarks.md](docs/under-the-bonnet/benchmarks.md) for full methodology and tables.

---

## C and C++20 Translation

### `zig translate-c -fidiomatic`

Extends Zig's Aro-based C translator with an opt-in `-fidiomatic` / `--idiomatic` mode (also exposed as `Build.Step.TranslateC.Options.idiomatic`):

- Preserves source comments (`Comments.zig`)
- Pairs pointer/length arguments into Zig slices (`[]T`, `[]const T`, `?[]T`)
- Lifts native enums, packed bitfield structs, C89/C99 `for`-ranges, `if`/`while` optional captures, typed `memset`/`memcpy`/`memmove`, and C stdlib calls
- Lowers forward `goto` to labeled blocks and unstructured backward/cross-case `goto` to Zig 0.17 labeled `switch`

### `zig translate-cpp`

A modular C++20-to-Zig translator wired into `zig translate-cpp` via `jitCmd`, driven by Clang 22's typed AST (`-fsyntax-only -Xclang -ast-dump=json`) through a streaming pipe filter that discards skipped system and libc++ headers incrementally in constant memory:

- Preserves source comments, merges reopened namespaces, and tree-shakes demanded external header declarations automatically
- Translates classes, concrete and virtual inheritance (VTables), constructors/destructors, RAII `defer`, `new[]`/`delete[]` (`Allocator`), lambdas, operator overloads, and common STL / Chromium-style types (`span`, `vector`, `array`, `map`, `set`, `list`, `unique_ptr`, `shared_ptr`, `optional`, `string_view`, `CheckedNumeric`, `CHECK`/`DCHECK`)
- Maps C++ class and function templates to Zig `comptime` generic functions and supports multi-file `--auto-imports`, `--out-dir`, and `--follow-headers`
- Includes `--gtest-shim` to translate GoogleTest and GMock suites (`TEST`, `TEST_F`, `TEST_P`, `EXPECT_*`, `EXPECT_THAT` via a small `comptime` matcher layer) into `zig test` blocks

---

## Standard Library Helpers (`std.zest`)

Defined in [lib/std/zest.zig](lib/std/zest.zig) and [lib/std/zest/sim_io.zig](lib/std/zest/sim_io.zig):

- `OwnedSlice(T)` — affine owned heap slice requiring `deinit` or move
- `Mutex(T)` — data-owning mutex accessed exclusively via `withLock`
- `Scope` / `scope` — structured concurrency scope joining all spawned tasks on exit
- `Future(T)`, `TaskGroup`, `Channel(T)`, `AsyncMutex(T)`, `selectFirst` — cancellation-safe, colorless structured async built on Zig 0.17's `std.Io`
- `SimIo` — deterministic cooperative-fiber `std.Io` simulator with virtual time, seed-reproducible scheduling, fault/jitter injection, stack guard pages, and rolling `traceHash()`
- `OutSlice(T)` — write-then-commit uninitialized output buffer
- `BoundedArray(T, capacity)` — stack-allocated growable array with value semantics
- `Pool(T, capacity)` / `PoolHandle(T, capacity)` / `Handle(T)` — generational handle pool for graph and list structures
- `SlotMap(T)` / `Handle(T)` — growable SoA generational arena (`lib/std/zest/slot_map.zest`) with zero-ABA slot retirement
- `pprof` — zero-privilege, libc-free Go-style `SIGPROF` CPU profiler (`CpuProfile`) and `AllocProfiler` emitting standard `go tool pprof` `.pb.gz` profiles (`lib/std/zest/pprof.zig`)
- `pod` — alignment-safe, bounds-checked byte views for plain-old-data types
- `splitAt` / `splitAtConst` — disjoint slice splitting verified by the borrow checker

### Replacing common unsafe patterns

**Raw heap allocation → `std.zest.OwnedSlice`** (affine ownership enforces `deinit` and prevents double-free or leaks):

```zig
// Instead of raw alloc.alloc / alloc.free:
// const buf = try alloc.alloc(u8, 5);
// defer alloc.free(buf);

var buf = try std.zest.OwnedSlice(u8).init(alloc, 5);
defer buf.deinit(alloc);
@memcpy(buf.slice(), "hello");
```

**Uninitialized scratch buffers → `std.zest.OutSlice` (or `std.Io.Writer.fixed`)** (tracks the initialized prefix without reading `undefined`):

```zig
// Instead of passing &raw_undef to an unchecked helper and slicing manually:
var raw: [64]u8 = undefined;
var out = std.zest.OutSlice(u8).init(&raw);
try out.appendSlice("ZEST");
const ready: []const u8 = out.written();
```

**Byte reinterpretation (`@ptrCast` / `@alignCast`) → `std.zest.pod`** (alignment-safe, bounds-checked, and comptime POD-verified):

```zig
// Instead of @as(*const Header, @ptrCast(@alignCast(bytes.ptr))).*:
const Header = extern struct { magic: u32, flags: u32 };
const hdr = try std.zest.pod.readStruct(Header, bytes, 0);
```

**Mutating two halves of one slice → `std.zest.splitAt`** (proves the two mutable sub-slices are disjoint):

```zig
// Instead of taking buf[0..mid] and buf[mid..] as separate mutable borrows:
const parts = try std.zest.splitAt(u8, buf, buf.len / 2);
parts.left[0] = parts.right[0];
```

**Intrusive linked lists and pointer graphs → `std.zest.Pool`** (generational handles avoid recursive pointer cycles and ABA bugs):

```zig
// Instead of `prev: ?*Node, next: ?*Node`:
const Node = struct {
    value: u32,
    next: std.zest.PoolHandle(Node, 64) = .invalid,
};

var pool = std.zest.Pool(Node, 64).init();
const h = try pool.insert(.{ .value = 42 });
const val = if (pool.get(h)) |n| n.value else 0;
```

**Raw threads and detached mutexes → `std.zest.Scope` + `std.zest.Mutex`** (tasks always join on scope exit and shared state is only reachable under the lock):

```zig
// Instead of std.Thread.spawn + an unprotected global/shared var:
fn addOne(counter: *std.zest.Mutex(u32)) void {
    const inc = struct {
        fn run(v: *u32) void { v.* += 1; }
    }.run;
    counter.withLock(inc, {});
}

var counter = std.zest.Mutex(u32).init(0);
var scope = std.zest.Scope.init();
defer scope.deinit();
try scope.spawn(addOne, .{&counter});
scope.waitAll();
```

---

## Versioning

Zest separates its own release version from its upstream Zig compatibility baseline ([src/zest_version.zig](src/zest_version.zig)):

- `zig version`, `builtin.zest_version`, and `builtin.zest_version_string` report Zest's version (`0.1.0+zig.0.17.1` on tagged `zest-*` releases, or `0.1.0-dev.<N>+zig.0.17.1.<sha>` on development commits).
- `builtin.zig_version` and `zig env`'s `.version` stay at `"0.17.1"` for compatibility with `lib/std`, `build.zig.zon`, and ZLS; `zig env` also prints `.zest_version`.

---

## Usage

```bash
# Version and environment
./zest-out/bin/zest version
./zest-out/bin/zest env

# Scaffold a new Core .zest project (build.zig with .zest = true, src/main.zest, src/root.zest)
zest init --zest
zest build test && zest build run

# Check a .zest file without emitting a binary
./zest-out/bin/zest check path/to/file.zest

# Check a plain .zig module with -fzest
./zest-out/bin/zest test -fno-emit-bin -fzest src/core.zig

# Machine-readable JSON diagnostics
./zest-out/bin/zest check --error-format=json path/to/file.zest

# Idiomatic C -> Zig translation
./zest-out/bin/zest translate-c -fidiomatic -lc path/to/file.c > out.zig

# Idiomatic C++20 -> Zig translation
# (If Zest was built without LLVM, pass --zig-exe /path/to/llvm-zig or set ZEST_CLANG_ZIG.)
./zest-out/bin/zest translate-cpp path/to/file.cpp -I path/to/include -o out.zig
```

In `build.zig`, set `.zest = true` on any `std.Build.Module` you want checked.

---

## Installing v0.1.0 (Linux `x86_64`)

Prebuilt self-contained release tarballs (`zest-<version>-x86_64-linux.tar.xz` + `SHA256SUMS.txt`) include `bin/zest` (with a `bin/zig -> zest` symlink), `lib/zig/`, `docs/`, `LICENSE`, and `README.md`:

```bash
sha256sum -c SHA256SUMS.txt
tar -xJf zest-0.1.0-x86_64-linux.tar.xz
export PATH="$PWD/zest-0.1.0-x86_64-linux/bin:$PATH"
zest version
```

To package a local release tarball yourself (pure Zig, zero Python):

```bash
./zest-out/bin/zest run -OReleaseFast scripts/package_release.zig -- --out-dir dist
```

## Building from Source

Requires Zig `0.17.1` (or an existing Zest binary) in `PATH`. When bootstrapping with upstream `zig 0.17.1`, pass `-p zest-out` (`zest build` defaults to `zest-out/` automatically).

```bash
# Self-hosted ReleaseFast build (uses the native backend; no -Dversion-string needed)
zig build -p zest-out -Doptimize=ReleaseFast -Duse-llvm=false -Dno-langref

# Safety-checked compiler build
zig build -p zest-out -Doptimize=ReleaseSafe -Duse-llvm=false -Dno-langref

# Fast development build during compiler work
zig build -p zest-out -Ddev=x86_64-linux -Duse-llvm=false -Dno-langref
```

The compiler binary is written to `./zest-out/bin/zest` (`.\zest-out\bin\zest.exe` on Windows).

---

## Running the Tests

See [zest-tests/README.md](zest-tests/README.md) for test directives and layout. Run suites sequentially:

```bash
# Compile-pass / compile-fail safety corpus (42 `.zest` files in zest-tests/cases/)
./zest-out/bin/zest run zest-tests/runner.zig -- --compiler ./zest-out/bin/zest

# CLI, cycle-safety, std.Io, structured async, and diagnostic tests (45 tests)
./zest-out/bin/zest run zest-tests/runner.zig -- --infra --compiler ./zest-out/bin/zest

# std.zest, SimIo & pprof unit and chaos tests
./zest-out/bin/zest test --zig-lib-dir lib lib/std/std.zig --test-filter "zest"

# Verify baseline cases compile under stock Zig 0.17.1
./zest-out/bin/zest run zest-tests/runner.zig -- --verify-baseline

# Filtered inner-loop runs
./zest-out/bin/zest run zest-tests/runner.zig -- --pass 2
./zest-out/bin/zest run zest-tests/runner.zig -- --infra --filter reader

# Translator and versioning suites
zig test lib/compiler/translate-cpp/cpp_test.zig
zig test --dep aro -Mroot=lib/compiler/translate-c/idiomatic_test.zig -Maro=lib/compiler/aro/aro.zig
./zest-out/bin/zest test src/zest_version.zig
```

---

## Codebase Layout

- [src/zest_core.zig](src/zest_core.zig) — Static safety checker (type wall, affine ownership, borrow exclusivity, concurrency, AIR allowlist)
- [src/zest_check.zig](src/zest_check.zig) — Sema raw-unsafe checks, `UninitChecker`, and pass orchestration
- [src/zest_common.zig](src/zest_common.zig) — Multi-note diagnostics, cycle-safe type walkers, and shared classifiers
- [src/zest_ssa/](src/zest_ssa/) & [src/zest_opt/](src/zest_opt/) — Native SSA optimizing backend (`ZestSSA`), call-graph fiber stack budgets (`stack_budget.zig`), and AIR pre-passes
- [src/zest_version.zig](src/zest_version.zig) — Dual-version SemVer resolution
- [lib/compiler/translate-c/](lib/compiler/translate-c/) — Idiomatic C → Zig translator (`-fidiomatic`)
- [lib/compiler/translate-cpp/](lib/compiler/translate-cpp/) — Modular streaming Clang AST C++20 → Zig translator (`zig translate-cpp`)
- [lib/std/zest.zig](lib/std/zest.zig) & [lib/std/zest/sim_io.zig](lib/std/zest/sim_io.zig) — `std.zest` safe containers, structured async primitives, and deterministic `SimIo` runtime
- [zest-tests/](zest-tests/) — Safety corpus and infrastructure test runner

---

## Coming Soon

Areas actively being explored or planned next:

- **Pure-Zig libc:** Moving libc primitives into native, safety-checked Zig to shrink the C trust boundary.
- **Additional `ZestSSA` targets (`aarch64` / RISC-V):** Extending the target-independent SSA pipeline beyond `x86_64` (an `aarch64` Linux + macOS backend is in progress pending hardware verification).
- **Full-project C++20 translation:** `compile_commands.json` project ingestion, multi-platform AST diff/merge, and an optional in-process Clang `ASTConsumer` to bypass JSON serialization when LLVM is linked.
- **Declarative substrate contracts:** Letting `.zig` substrate libraries declare ownership and write-only buffer contracts directly instead of maintaining a compiler-side `std` allowlist.

---

## Acknowledgements

Zest stands on the work of many people and projects:

- **Andrew Kelley, the Zig Software Foundation, and the Zig contributors** — for Zig itself, its standard library, its self-hosted compiler architecture, and the Aro C compiler frontend.
- **The LLVM and Clang contributors** — Clang's semantic frontend makes `zig translate-cpp` possible without reimplementing a C++20 compiler.
- **Rust, Cranelift (`regalloc2`), Go, and MoonBit** — whose work on affine ownership, second-class borrows, structured concurrency, and fast SSA register allocation heavily informed the design of `-fzest` and `ZestSSA`.
- **Ghostty, PDFium, LittleCMS, zlib, libwebp, and libtiff** — real-world codebases used to test and harden Zest's static checker and C/C++ translators.
- **Gemini Neon** -- awesome model from Google Deepmind.

---

## License

Forked from **Zig 0.17.1** (`https://codeberg.org/ziglang/zig.git`). Licensed under the **MIT License** — see [LICENSE](LICENSE).
