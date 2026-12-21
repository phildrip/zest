# Zest

*Fast, safe code, fast.*

Zest is a fork of **Zig 0.17.1** (`v0.1.0+zig.0.17.1`) that adds compile-time memory safety, a faster zero-LLVM compiler backend (`ZestSSA`), native async I/O, built-in CPU/heap profiling, and an experimental zero-LLVM GPU compute stack — while keeping existing `.zig` code working identically to upstream Zig `0.17.1`.

- **Compile-time safety (`.zest` / `-fzest`):** Catches use-after-free, double-free, memory leaks, dangling returns, aliasing bugs, uninitialized reads, and data races before your program runs — with no garbage collector and no lifetime annotations.
- **Zero-LLVM native backend (`ZestSSA`):** Compiles directly from Zig AIR to machine code across Linux `x86_64`/`aarch64`, Windows `x86_64`, and macOS `aarch64` (plus SPIR-V 1.6 and bare-metal AMD `gfx90c` `.hsaco` for GPU kernels), with a BLAKE3 incremental cache and 50 Lean 4 formal proofs (0 `sorry` placeholders).
- **Batteries-included `std.zest`:** `Arena`, `Box`, `OwnedSlice`, `SlotMap`/`Handle`, `OutSlice`, `BoundedArray`, `pod`, `splitAt`, structured concurrency (`Scope`, `TaskGroup`, `Future`, `Channel`, `AsyncMutex`, `selectFirst`), native async I/O (`Uring`, `Kqueue`, `Iocp`), deterministic simulation (`SimIo`), zero-privilege `pprof`, and experimental `std.zest.gpu` + `std.zest.gpu.trace`.
- **Idiomatic C and C++20 translators:** `zest translate-c -fidiomatic` and `zest translate-cpp` for migrating C and C++ codebases into readable Zig.

**Full documentation:** Start at [docs/README.md](docs/README.md) (tutorials, how-to guides, API references, and architecture notes).

---

## Why a Fork

Upstream Zig maintains a strict policy against AI-generated or AI-assisted contributions. Zest is developed heavily with AI assistance, and keeping it as a separate fork respects upstream's boundaries while leaving room to explore static safety analysis, zero-LLVM backends, GPU compute, and migration tooling.

Zest stays close to Zig `0.17.1` at the language and standard-library level (`builtin.zig_version` remains `0.17.1`, `builtin.zig_version_string` remains `"0.17.1"`), so existing `.zig` files, `build.zig.zon` manifests, and ZLS continue to work.

---

## Static Safety (`.zest` / `-fzest`)

Zest checks `.zest` files unconditionally, and checks plain `.zig` modules when enabled via **`-fzest`** (or `.zest = true` on a `std.Build.Module` in `build.zig`). Regular `.zig` files remain unchecked behind a strict per-file boundary for audited FFI, OS syscalls, and hardware substrates.

### What Is Checked Statically

- **Use-after-free, double-free, and leaks:** Affine ownership tracking for heap owners (`std.zest.OwnedSlice`, `std.zest.Box`, `std.zest.SlotMap`, `std.zest.Arena`, `std.ArrayList`, `std.MultiArrayList`, `std.HashMap`, `std.heap.ArenaAllocator`, `std.Io.Writer.Allocating`, `std.zest.Scope`) across branches, loops, error returns, and moves.
- **Dangling pointers and escaping borrows:** Returned references and views must borrow from parameter 0 (or static data/`null`/errors) and cannot be stored in globals, heap containers, or owner structs.
- **Aliasing and iterator invalidation:** Local exclusivity (`zest.core.alias_conflict`) forbids overlapping mutable borrows while permitting disjoint struct fields, constant indices/ranges, `splitAt`, `copyForwards`, `@memmove` on value slices, and read-only `std.Io.Reader.fixed` views.
- **Structured concurrency and async (`std.zest`):** Raw `std.Thread` is disallowed; concurrency goes through `std.zest.Scope` and cancellation-safe `std.zest.TaskGroup` / `Future` / `Channel` / `AsyncMutex` / `selectFirst` built on `std.Io`, with deterministic virtual-time testing via `std.zest.SimIo`. Shared mutable state goes through `std.zest.Mutex(T)` or `std.atomic.Value`.
- **Uninitialized memory:** `UninitChecker` tracks definite initialization across control flow, loops, struct padding, and write-only buffers (`std.zest.OutSlice`, `std.zest.BoundedArray`, `std.Io.Writer.fixed`, `std.Io.Reader.readSliceAll`/`readSliceEndian`/`readSliceShort`).
- **Unsafe escapes:** A fail-closed AIR allowlist rejects raw pointer casts, runtime `@ptrFromInt`, `@fieldParentPtr`, `[*]T`/`[*c]T`/`*anyopaque`/`allowzero`, untagged unions, inline assembly, `extern` declarations, and `std.posix`/`std.os`/`std.c`.

### Runtime Safety and Scope

Non-null `*T` pointers, optional unwraps, slice bounds, integer overflow, and active union tags remain checked at runtime in `Debug` and `ReleaseSafe` builds (and are elided by `ZestSSA` where statically proven safe). `ReleaseFast` disables those runtime checks. Deadlocks, out-of-memory aborts, logic bugs, and unchecked `.zig` FFI code are outside the compile-time proof.

### The Seven Rules

1. **Three-universe type wall (`Value`, `Owner`, `View`):** No `[*]T`, `[*c]T`, `*anyopaque`, `allowzero`, untagged unions, runtime function pointers, `**T`, recursive pointer cycles, or structs mixing `Owner` and `View` fields.
2. **Temporary (second-class) borrows:** Views cannot be stored in globals, heap containers, or `Owner` structs, or reassigned through `var` bindings.
3. **Single-source return borrow:** A returned view may only borrow from parameter 0 (or static literals/`null`/errors).
4. **Structured concurrency:** Tasks live in `std.zest.Scope`, `TaskGroup`, or `Future`; shared mutable state uses `std.zest.Mutex(T)` or `std.atomic.Value`.
5. **Synchronized mutable globals:** Only `std.atomic.Value` and `std.zest.Mutex(T)`.
6. **File boundary:** Checked `.zest` files cannot call `extern`, OS/C bindings, or unchecked `.zig` modules directly.
7. **Fail-closed allowlist:** Operations not explicitly proven safe are rejected by default.

---

## Native Backend (`ZestSSA`) & Verified Benchmarks

`ZestSSA` (`src/zest_ssa/` and `src/zest_opt/`) compiles Zig AIR directly to native machine code without LLVM across:

- **Linux `x86_64`** (ELF / SysV ABI, AVX2 loop auto-vectorization, BLAKE3 incremental cache)
- **Windows `x86_64`** (COFF / Win64 ABI)
- **Linux & macOS `aarch64`** (ELF & Mach-O / AAPCS64 with NEON `v128` auto-vectorization; `x18` reserved for macOS ABI)
- **GPU Compute (experimental preview):** SPIR-V 1.6 (`PhysicalStorageBuffer64`, `ZEST_SSA_SPIRV=1`) and bare-metal AMD GCN5/Vega `gfx90c` ELF64 `.hsaco` (`ZEST_SSA_AMDGCN=1`, optional zero-sync Wave64 tracing via `ZEST_SSA_AMDGCN_TRACE=1`)

When `-fzest` is active, static exclusivity and immutability proofs feed straight into `ZestSSA` (`noalias`, cross-call read-only LICM, `nocapture`, and overlap-check-free vectorization).

### Key Measured Results

Measured on AMD Ryzen 7 5700G (Linux `x86_64`, `-mcpu=native`, release builds, bit-exact verified outputs) unless noted otherwise:

- **10 compute kernels (`ReleaseFast`, `benchmarks/run_all.zig`):** `135.1 ms` vs `159.0 ms` under upstream Zig `0.17.1` LLVM (**1.18× faster**, 10/10 bit-exact; zero `-fzest` runtime tax).
- **AArch64 NEON kernels (Cortex-A76 Linux `aarch64`):** `338.6 ms` vs `354.3 ms` under LLVM (**1.05× faster**, bit-exact).
- **Build speed:** Clean HTTP server build in **`0.95 s`** vs `12.22 s` (Zig LLVM, **12.8× faster**) and `2.27 s` (Rust `tokio` ThinLTO); self-host compiler build in **`~35 s`** vs `13m 21s`; 1-function edit rebuild in `1.46 s` (`22 ms` with `--watch`).
- **Async HTTP/1.1 (`C = 2048`, 4 workers):** **`255.8k req/s`**, **`13.8 ms` p99**, **`12.3 MiB` RSS** with `std.zest.Uring` (`IORING_RECV_MULTISHOT` + `DEFER_TASKRUN` + `PBUF_RING`), vs `210.6k req/s` / `536.9 MiB` RSS (Zig `Threaded`) and `253.5k req/s` / `13.1 MiB` RSS (Rust `tokio`). Under mixed load (90% fast / 9% medium / 1% heavy), Zest achieves the lowest tail latency (**`14.6 ms` p99** vs Rust `32.5 ms`).
- **Bare-metal AMD `/dev/kfd` GPU compute (`gfx90c`):** 30-layer Gemma-4 26B-A4B MoE decode at **`14.19 tok/s`** (`42.66 GB/s` 262k-vocab LM head, `cos = 1.0`, zero LLVM/ROCm/Mesa/libc) vs `13.68 tok/s` under Mesa RADV + LLVM.
- **Formal proofs (`proofs/lean4/`):** **50 Lean 4 theorems** (0 `sorry` placeholders) and **233 / 233** differential backend tests.

Reproduce locally: `./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig` (or `--quick` / `--only safety`). See [docs/under-the-bonnet/benchmarks.md](docs/under-the-bonnet/benchmarks.md) for methodology, full tables, and honest gaps where LLVM still wins.

---

## Standard Library (`std.zest`)

Defined in [lib/std/zest.zig](lib/std/zest.zig) and [lib/std/zest/](lib/std/zest/):

- **Owners & arenas:** `Arena` (chunked bump allocator with scope-bound borrows), `Box(T)`, `OwnedSlice(T)`, `SlotMap(T)` / `Handle(T)` (growable SoA generational arena), `Pool(T, capacity)` / `PoolHandle(T, capacity)`
- **Buffers & safe byte views:** `OutSlice(T)`, `BoundedArray(T, capacity)`, `pod`, `splitAt` / `splitAtConst`
- **Structured concurrency & async:** `Mutex(T)`, `Scope` / `scope`, `Future(T)`, `TaskGroup`, `Channel(T)`, `AsyncMutex(T)`, `selectFirst`, `SimIo` (deterministic virtual-time simulator)
- **Native async I/O:** `std.zest.Uring` (Linux `io_uring`), `std.zest.Kqueue` (macOS `kqueue`), `std.zest.Iocp` (Windows `IOCP`)
- **Profiling:** `std.zest.pprof` (`CpuProfile` zero-privilege Linux `SIGPROF` sampler and `AllocProfiler` heap profiler emitting `.pb.gz` for `go tool pprof`)
- **GPU compute & tracing (preview):** `std.zest.gpu` (`Device`, `DevicePtr`, `GpuBuffer`, `GpuArena`, `SimGpu`, Vulkan 1.2+, bare-metal AMD `kfd`, `layout`, safe `.zest` `kernel` wrappers) and `std.zest.gpu.trace` (zero-sync Wave64 hardware tracer + Perfetto JSON exporter)

### Replacing Common Unsafe Patterns

```zig
// Owned heap slice (missing or duplicate deinit is a compile error)
var buf = try std.zest.OwnedSlice(u8).init(alloc, 5);
defer buf.deinit(alloc);
@memcpy(buf.slice(), "hello");

// Write-only uninitialized scratch buffer (no reading undefined bytes)
var raw: [64]u8 = undefined;
var out = std.zest.OutSlice(u8).init(&raw);
try out.appendSlice("ZEST");
const ready: []const u8 = out.written();

// Alignment-safe, bounds-checked byte reads (replaces @ptrCast/@alignCast)
const Header = extern struct { magic: u32, flags: u32 };
const hdr = try std.zest.pod.readStruct(Header, bytes, 0);

// Proven non-overlapping mutable sub-slices
const mid = buf.len() / 2;
const parts = try std.zest.splitAt(u8, buf.slice(), mid);
parts.left[0] = parts.right[0];
```

---

## C and C++20 Translation

- **`zest translate-c -fidiomatic`:** Extends Aro's C translator with comment preservation, pointer+length → slice lifting, native enums, packed bitfields, C89/C99 `for`-ranges, typed memory ops, and labeled-`switch` lowering for unstructured `goto`.
- **`zest translate-cpp`:** Streams Clang 22's typed AST (`-fsyntax-only -Xclang -ast-dump=json`) in constant memory to translate C++20 classes, virtual inheritance, RAII `defer`, templates (`comptime`), STL types, and GoogleTest/GMock suites (`--gtest-shim`). If Zest was built with `-Duse-llvm=false`, pass `--zig-exe /path/to/llvm-zig` or set `ZEST_CLANG_ZIG`.

> **C compilation note (`-Duse-llvm=false`):** Non-LLVM Zest builds compile `.zest`, `.zig`, and C headers (`@cImport`), while compiling standalone `.c` object files (`addCSourceFile`) requires an LLVM-enabled compiler or an external C compiler (`aro` does not yet emit C object files).

---

## Installing `v0.1.0`

Prebuilt self-contained archives (`bin/zest`, `bin/zig -> zest` compatibility symlink on Unix, `lib/zig/`, `docs/`, `LICENSE`, `README.md`) plus per-target checksum files (`SHA256SUMS-*.txt`) are packaged for three platforms:

- **Linux (`x86_64`):** `zest-0.1.0-x86_64-linux.tar.xz`
  ```bash
  sha256sum -c SHA256SUMS-x86_64-linux.txt
  tar -xf zest-0.1.0-x86_64-linux.tar.xz
  export PATH="$PWD/zest-0.1.0-x86_64-linux/bin:$PATH"
  zest version
  ```
- **macOS (`aarch64` / Apple Silicon):** `zest-0.1.0-aarch64-macos.tar.xz`
  ```bash
  shasum -a 256 -c SHA256SUMS-aarch64-macos.txt
  tar -xf zest-0.1.0-aarch64-macos.tar.xz
  export PATH="$PWD/zest-0.1.0-aarch64-macos/bin:$PATH"
  zest version
  ```
- **Windows (`x86_64`):** `zest-0.1.0-x86_64-windows.zip`
  ```powershell
  Get-FileHash .\zest-0.1.0-x86_64-windows.zip -Algorithm SHA256
  Get-Content .\SHA256SUMS-x86_64-windows.txt
  Expand-Archive .\zest-0.1.0-x86_64-windows.zip -DestinationPath .\zest
  $env:PATH = "$PWD\zest\zest-0.1.0-x86_64-windows\bin;$env:PATH"
  zest.exe version
  ```

### Quick Start

```bash
# Scaffold and run a new Core .zest project
mkdir hello-zest && cd hello-zest
zest init --zest
zest build test && zest build run

# Check a .zest file without emitting a binary (or with JSON diagnostics)
zest check path/to/file.zest
zest check --error-format=json path/to/file.zest

# Check a plain .zig module with -fzest
zest test -fno-emit-bin -fzest src/core.zig
```

### Building from Source

Requires upstream `zig 0.17.1` (or an existing `zest` binary) in `PATH`. When bootstrapping with upstream `zig 0.17.1`, pass `-p zest-out` (`zest build` writes to `zest-out/` automatically):

```bash
# Optimized ReleaseFast compiler (~35s, native ZestSSA backend)
zig build -p zest-out -Doptimize=ReleaseFast -Duse-llvm=false -Dno-langref

# Runtime-checked ReleaseSafe compiler (recommended for bug reports)
zig build -p zest-out -Doptimize=ReleaseSafe -Duse-llvm=false -Dno-langref

./zest-out/bin/zest version
```

To package a local release archive yourself (pure Zig, zero Python):

```bash
./zest-out/bin/zest run -OReleaseFast scripts/package_release.zig -- --out-dir dist
```

---

## Versioning & Compatibility

Zest separates its own release version from its upstream Zig baseline ([src/zest_version.zig](src/zest_version.zig)):

- `zest version`, `builtin.zest_version`, and `builtin.zest_version_string` report Zest's version (`0.1.0+zig.0.17.1` on tagged releases, or `0.1.0-dev.<N>+zig.0.17.1.<sha>` on dev commits).
- `builtin.zig_version` stays `0.17.1` (and `builtin.zig_version_string` / `zest env`'s `.version` stay `"0.17.1"`) for compatibility with `lib/std`, `build.zig.zon`, and ZLS (`zest env` also prints `.zest_version`).

---

## Running the Tests

See [zest-tests/README.md](zest-tests/README.md) for test directives and layout:

```bash
# Compile-pass / compile-fail safety corpus
./zest-out/bin/zest run zest-tests/runner.zig -- --compiler ./zest-out/bin/zest

# CLI, cycle-safety, std.Io, structured async, and diagnostics
./zest-out/bin/zest run zest-tests/runner.zig -- --infra --compiler ./zest-out/bin/zest

# std.zest, SimIo, GPU, and pprof unit/chaos tests
./zest-out/bin/zest test --zig-lib-dir lib lib/std/std.zig --test-filter "zest"

# Translator and versioning suites
./zest-out/bin/zest test lib/compiler/translate-cpp/cpp_test.zig
./zest-out/bin/zest test --dep aro -Mroot=lib/compiler/translate-c/idiomatic_test.zig -Maro=lib/compiler/aro/aro.zig
./zest-out/bin/zest test src/zest_version.zig

# Optional: verify Lean 4 formal proofs (50 theorems, 0 sorry)
cd proofs/lean4 && lake build
```

---

## Codebase Layout

- [src/zest_core.zig](src/zest_core.zig) — Static safety checker (type wall, affine ownership, borrow exclusivity, concurrency, AIR allowlist)
- [src/zest_check.zig](src/zest_check.zig) — Sema raw-unsafe checks, `UninitChecker`, and pass orchestration
- [src/zest_common.zig](src/zest_common.zig) — Multi-note diagnostics, cycle-safe type walkers, and shared classifiers
- [src/zest_ssa/](src/zest_ssa/) & [src/zest_opt/](src/zest_opt/) — Native SSA backend (`ZestSSA`: `x86_64`, `aarch64`, SPIR-V 1.6, AMDGCN `gfx90c`), BLAKE3 cache, and call-graph fiber stack budgets
- [src/zest_lsp.zig](src/zest_lsp.zig) — Built-in Zest Language Server (`zest lsp`)
- [src/zest_version.zig](src/zest_version.zig) — Dual-version SemVer resolution
- [lib/compiler/translate-c/](lib/compiler/translate-c/) & [lib/compiler/translate-cpp/](lib/compiler/translate-cpp/) — Idiomatic C and C++20 translators
- [lib/std/zest.zig](lib/std/zest.zig) & [lib/std/zest/](lib/std/zest/) — `std.zest` safe containers, `Arena`, `SlotMap`, `Uring`/`Kqueue`/`Iocp`, `SimIo`, `pprof`, `gpu`, and `gpu.trace`
- [proofs/lean4/](proofs/lean4/) — 50 Lean 4 formal proofs (`0 sorry`) and `zest_verify` receipts
- [docs/](docs/README.md) — Full Diátaxis documentation

---

## Roadmap

- **Codegen polish & `aarch64` `sret`:** Finish large by-value struct returns (`sret`) on `aarch64`, shrink `.text` code size via outlining, and close the `Tokenizer.next` gap.
- **Go-style interfaces:** Dynamic dispatch for `View` and `Box` in `.zest`.
- **Parallel linker:** Fast cold linking and incremental relinking.
- **GPU backends:** Expand `std.zest.gpu` beyond `SimGpu`, Vulkan 1.2+, and AMD `/dev/kfd` (`gfx90c`) to **NVIDIA PTX** and **Apple Metal**.
- **Pure-Zest static `libc`:** Standalone static `libm`, `string`, `stdlib`, and `stdio` verified against `libc-test`.

---

## Acknowledgements

Zest stands on the work of many people and projects:

- **Andrew Kelley, the Zig Software Foundation, and the Zig contributors** — for Zig itself, its standard library, its self-hosted compiler architecture, and the Aro C compiler frontend.
- **The LLVM and Clang contributors** — Clang's semantic frontend makes `zest translate-cpp` possible without reimplementing a C++20 compiler.
- **Rust, Cranelift (`regalloc2`), Go, and MoonBit** — whose work on affine ownership, second-class borrows, structured concurrency, and fast SSA register allocation heavily informed the design of `-fzest` and `ZestSSA`.
- **Ghostty, PDFium, LittleCMS, zlib, libwebp, and libtiff** — real-world codebases used to test and harden Zest's static checker and C/C++ translators.
- **Gemini Neon** — awesome model from Google DeepMind.

---

## License

Forked from **Zig 0.17.1** (`https://codeberg.org/ziglang/zig.git`). Licensed under the **MIT License** — see [LICENSE](LICENSE).
