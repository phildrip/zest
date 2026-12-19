# Install & Build Zest

Zest `v0.1.0` targets **Linux `x86_64`** as its primary verified platform (with `ZestSSA` default-on for `x86_64` Release builds and native `std.zest.Uring` requiring Linux `io_uring`).

## Prerequisites

- **Linux `x86_64`** (kernel 5.19+ recommended for `PBUF_RING`; 6.12+ for incremental `PBUF_RING` consumption; older kernels fall back cleanly).
- **Zig `0.17.1`** (or an existing Zest binary) in `PATH` to bootstrap from source.
- Optional: an LLVM-enabled Zig `0.17.1` binary if you want to run `zig translate-cpp` (which shells out to `zig c++` for Clang 22 AST dumping via `--zig-exe` or `ZEST_CLANG_ZIG`).

## Building from Source

Clone the repository and build the self-hosted compiler without LLVM (pass `-p zest-out` when bootstrapping with upstream `zig 0.17.1`; `zest build` defaults to `zest-out/` automatically):

```bash
# ReleaseFast compiler (fast compile times, native ZestSSA backend)
zig build -p zest-out -Doptimize=ReleaseFast -Duse-llvm=false -Dno-langref
```

Alternative build profiles:

```bash
# Safety-checked compiler build (helpful when reporting compiler bugs)
zig build -p zest-out -Doptimize=ReleaseSafe -Duse-llvm=false -Dno-langref

# Fast inner-loop development build during compiler work
zig build -p zest-out -Ddev=x86_64-linux -Duse-llvm=false -Dno-langref
```

The built compiler binary is written to `./zest-out/bin/zest` (`.\zest-out\bin\zest.exe` on Windows).

## Verifying Your Installation

```bash
./zest-out/bin/zest version
./zest-out/bin/zest env
```

Zest maintains dual versioning ([`src/zest_version.zig`](../../src/zest_version.zig)):

- `zest version`, `builtin.zest_version`, and `builtin.zest_version_string` report Zest's release version (`0.1.0+zig.0.17.1` on tagged releases, or `0.1.0-dev.<N>+zig.0.17.1.<sha>` on dev commits).
- `builtin.zig_version` and `zest env`'s `.version` stay at `"0.17.1"` so existing `lib/std`, `build.zig.zon` packages, and ZLS work seamlessly. `zest env` also prints `.zest_version`.

## Running the Test Suites

To verify your build end-to-end, run the Zest test suites sequentially:

```bash
# Static safety corpus (compile-pass and compile-fail checks)
./zest-out/bin/zest run zest-tests/runner.zig -- --compiler ./zest-out/bin/zest

# CLI, cycle-safety, std.Io, structured async, and diagnostics
./zest-out/bin/zest run zest-tests/runner.zig -- --infra --compiler ./zest-out/bin/zest

# std.zest, SimIo & pprof unit and chaos tests
./zest-out/bin/zest test --zig-lib-dir lib lib/std/std.zig --test-filter "zest"
```

## Next Step

Continue to [Your First Zest Project](first-project.md) to write a Core `.zest` program and see the static checker catch a real bug.
