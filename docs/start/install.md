# Install & Build Zest

Zest `v0.1.0` ships as a single compiler binary (`zest`, with a `bin/zig -> zest` compatibility symlink on Unix) bundled with the standard library, `std.zest`, and per-target checksum files (`SHA256SUMS-*.txt`). No LLVM or external linker is required.

---

## Prebuilt Downloads

Download the archive and matching `SHA256SUMS-*.txt` file for your platform, verify the checksum, and add `bin/` to your `PATH`.

### Linux (`x86_64`)

Archive: `zest-0.1.0-x86_64-linux.tar.xz` (native `io_uring` async I/O — Linux 5.19+ recommended — plus zero-privilege `pprof` CPU profiler).

```bash
sha256sum -c SHA256SUMS-x86_64-linux.txt
tar -xf zest-0.1.0-x86_64-linux.tar.xz
export PATH="$PWD/zest-0.1.0-x86_64-linux/bin:$PATH"
zest version
```

### macOS (`aarch64` / Apple Silicon)

Archive: `zest-0.1.0-aarch64-macos.tar.xz` (native Apple Silicon binary with native `kqueue` async I/O and NEON auto-vectorization).

```zsh
shasum -a 256 -c SHA256SUMS-aarch64-macos.txt
tar -xf zest-0.1.0-aarch64-macos.tar.xz
export PATH="$PWD/zest-0.1.0-aarch64-macos/bin:$PATH"
zest version
```

### Windows (`x86_64`)

Archive: `zest-0.1.0-x86_64-windows.zip` (native `bin\zest.exe` with native `IOCP` async I/O).

```powershell
Get-FileHash .\zest-0.1.0-x86_64-windows.zip -Algorithm SHA256
Get-Content .\SHA256SUMS-x86_64-windows.txt
Expand-Archive .\zest-0.1.0-x86_64-windows.zip -DestinationPath .\zest
$env:PATH = "$PWD\zest\zest-0.1.0-x86_64-windows\bin;$env:PATH"
zest.exe version
```

---

## Create a Starter Project

`zest init --zest` scaffolds a minimal project with `build.zig` (`.zest = true`) and memory-checked `.zest` source files:

```bash
mkdir hello-zest && cd hello-zest
zest init --zest
zest build test
zest build run
```

---

## Building from Source

### Prerequisites

- **Upstream Zig `0.17.1`** (or an existing `zest` binary) in `PATH` to bootstrap.
- **Optional:** An LLVM-enabled Zig `0.17.1` binary if you want to run `zest translate-cpp` (which invokes `zig c++` for Clang 22 AST dumping via `--zig-exe` or `ZEST_CLANG_ZIG`).

> **Note on compiling standalone `.c` files (`-Duse-llvm=false`):** A zero-LLVM Zest build compiles `.zest`, `.zig`, and C headers (`@cImport`) directly. Compiling standalone `.c` source files into object files (`addCSourceFile`) currently requires an LLVM-enabled compiler or an external C compiler, because Zig's built-in `aro` C frontend does not yet emit C object files.

### Build Commands (~35s on `x86_64`)

When bootstrapping with upstream `zig 0.17.1`, pass `-p zest-out` (`zest build` defaults to `zest-out/` automatically):

```bash
# Optimized ReleaseFast compiler (native ZestSSA backend; -Dno-langref skips HTML docs)
zig build -p zest-out -Doptimize=ReleaseFast -Duse-llvm=false -Dno-langref

# Runtime-checked ReleaseSafe compiler (recommended when filing bug reports)
zig build -p zest-out -Doptimize=ReleaseSafe -Duse-llvm=false -Dno-langref

# Fast inner-loop development build during compiler work
zig build -p zest-out -Ddev=x86_64-linux -Duse-llvm=false -Dno-langref
```

The built compiler binary is written to `./zest-out/bin/zest` (`.\zest-out\bin\zest.exe` on Windows).

---

## Verifying Your Installation

```bash
./zest-out/bin/zest version
./zest-out/bin/zest env
```

Zest maintains dual versioning ([`src/zest_version.zig`](../../src/zest_version.zig)):

- `zest version`, `builtin.zest_version`, and `builtin.zest_version_string` report Zest's release version (`0.1.0+zig.0.17.1` on tagged releases, or `0.1.0-dev.<N>+zig.0.17.1.<sha>` on dev commits).
- `builtin.zig_version` stays `0.17.1` (and `builtin.zig_version_string` / `zest env`'s `.version` stay `"0.17.1"`) so existing `lib/std`, `build.zig.zon` packages, and ZLS work unchanged. `zest env` also prints `.zest_version`.

## Running the Test Suites

Run the suites sequentially to verify your source build end-to-end:

```bash
# Static safety corpus (compile-pass and compile-fail checks)
./zest-out/bin/zest run zest-tests/runner.zig -- --compiler ./zest-out/bin/zest

# CLI, cycle-safety, std.Io, structured async, and diagnostics
./zest-out/bin/zest run zest-tests/runner.zig -- --infra --compiler ./zest-out/bin/zest

# std.zest, SimIo, GPU, and pprof unit and chaos tests
./zest-out/bin/zest test --zig-lib-dir lib lib/std/std.zig --test-filter "zest"

# Optional: verify Lean 4 formal proofs (50 theorems, 0 sorry)
cd proofs/lean4 && lake build
```

---

## Next Step

Continue to [Your First Zest Project](first-project.md) to write a Core `.zest` program and see the static checker catch a real memory bug before it runs.
