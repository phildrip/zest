# CLI & Environment Variable Reference

The compiler binary is **`zest`** (`./zest-out/bin/zest` when built from source). Zest preserves the standard Zig `0.17.1` command-line interface and adds Core Zest checking (`-fzest` / `zest check`), project scaffolding (`zest init --zest`), a built-in language server (`zest lsp`), cache management (`zest cache`), diagnostics (`zest doctor`, `zest explain`), self-updates (`zest update`), `ZestSSA` CPU and GPU backend controls, static stack-budget reporting, and C/C++20 translation commands.

---

## Core Commands

| Command | Purpose |
|---|---|
| `zest build [steps] [options]` | Run `build.zig` (defaults to `zest-out/`; accepts `-Doptimize=ReleaseSafe\|ReleaseFast`, `-Duse-llvm=false`). Set `.zest = true` on `std.Build.Module` to enable `-fzest` per module. |
| `zest init [--zest \| -z \| -m]` | Initialize a new project. Pass `-z` / `--zest` to emit a Core `.zest` starter (`src/main.zest`, `src/root.zest`, `.zest = true`); default emits the standard Zig `.zig` template. |
| `zest test [options] <file>` | Compile and run `test` blocks. `.zest` files are checked automatically; pass `-fzest` to check `.zig` files. |
| `zest check [options] <file>` | Run full Sema + Core Zest static safety analysis without emitting a binary (`-fno-emit-bin` mode). Fast feedback for editors and CI. |
| `zest build-exe / build-lib / build-obj` | Compile an executable, library, or object directly (`-OReleaseFast`, `-OReleaseSafe`, `-fno-llvm`, `-fzest`, `-target ...`). |
| `zest run <file> [-- args]` | Compile and execute a program immediately. |
| `zest fmt [--check] <paths...>` | Format `.zig` and `.zest` source files identically to Zig's canonical formatter. |
| `zest cache <status\|clean\|prune> [options]` | Inspect, clean, or LRU-prune `.zig-cache` and global caches (`status [--json]`, `clean [--global\|--all]`, `prune [--max-gb N] [--min-age-secs S] [--global] [--dry-run]`). Auto-pruning enforces `ZEST_CACHE_MAX_GB` (default `8` GiB, `0` disables) at most once per hour. |
| `zest doctor [--json]` | Run health checks on the Zest toolchain, host `uname` OS/kernel version, native async I/O backend, cache, workspace, and GPU availability. |
| `zest explain <code>` | Print an explanation and fix example for a Core Zest diagnostic code (e.g. `zest.core.double_free`). |
| `zest update` | Download, SHA-256 verify, and install the latest Zest release in place. |
| `zest lsp` | Start Zest's built-in Language Server (JSON-RPC 2.0 over stdio) for live Core Zest static safety diagnostics. |
| `zest version` / `zest env` | Print Zest's release version (`0.3.0+zig.0.17.1`) and environment (`.version` stays `"0.17.1"` for ZLS/package compatibility; `.zest_version` shows Zest's release string). |

---

## Zest-Specific Compiler Flags & Kernel Codegen Options

| Flag / Target Feature | Effect |
|---|---|
| `-fzest` (alias `-fzest-core`) | Enable Core Zest static safety checks on `.zig` files in this module (`.zest` files are always checked). |
| `-fno-zest` | Disable Core Zest checks for `.zig` files in this module. |
| `-fno-llvm` | Use the native `ZestSSA` backend (default-on for Release builds). |
| `-ffunction-sections` / `-fno-function-sections` | Place each function in its own section or emit all functions into a single `.text` section (required by Linux kernel object builds and `objtool`). |
| `-fdata-sections` / `-fno-data-sections` | Place each data symbol in its own section or emit all data into shared `.data`/`.rodata`/`.bss` sections. |
| `-mcpu=x86_64-sse2+soft_float` | GP-only freestanding x86_64 `ZestSSA` codegen with zero XMM/SSE register usage (for Linux kernel modules and interrupt-safe freestanding code). |
| `+retpoline` / `+retpoline_indirect_calls` / `+retpoline_indirect_branches` + `+retpoline_external_thunk` | Disables indirect jump tables and routes indirect calls/branches through Linux kernel `__x86_indirect_thunk_<reg>` thunks (`objtool` 0 warnings). |
| `--error-format=json` | Emit machine-readable JSON diagnostics (supported by `zest check`, `zest test`, `zest build-*`). |
| `--zig-lib-dir <dir>` | Override standard library path (useful when running an uninstalled source build). |

### Examples

```bash
# Scaffold and run a new Core .zest project
zest init --zest
zest build test && zest build run

# Inspect and LRU-prune build caches
zest cache status
zest cache prune --max-gb 4 --dry-run

# Fast static safety check with machine-readable JSON output
zest check --error-format=json src/engine.zest

# Compile a Linux kernel freestanding object (GP-only, retpoline thunks, single sections)
zest build-obj -target x86_64-freestanding-none \
  -mcpu=x86_64-sse2+soft_float+retpoline+retpoline_external_thunk \
  -fno-function-sections -fno-data-sections -OReleaseFast -fno-llvm -fzest \
  src/kmod.zest

# Compile one Core .zest GPU kernel zero-LLVM to all 4 GPU backends
ZEST_SSA_PTX=1    zest build-obj -target spirv64-vulkan-none -OReleaseFast -fzest -femit-bin=saxpy.ptx   saxpy.zest
ZEST_SSA_AMDGCN=1 zest build-obj -target spirv64-vulkan-none -OReleaseFast -fzest -femit-bin=saxpy.hsaco saxpy.zest
ZEST_SSA_MSL=1    zest build-obj -target spirv64-vulkan-none -OReleaseFast -fzest -femit-bin=saxpy.metal saxpy.zest
ZEST_SSA_SPIRV=1  zest build-obj -target spirv64-vulkan-none -OReleaseFast -fzest -femit-bin=saxpy.spv   saxpy.zest
```

---

## Environment Variables (`ZEST_*`)

Every environment variable inspected by the compiler (`src/`), runtime (`lib/std/zest/`), and translators (`lib/compiler/`):

| Variable | Values | Effect |
|---|---|---|
| `ZEST_SSA` | `0` / `1` | Enable or disable the `ZestSSA` native backend (`0` forces fallback to upstream Zig's backend). |
| `ZEST_SSA_NO_CACHE` | `1` | Disable the per-function BLAKE3 `ZestSSA` incremental compilation cache (enabled by default). |
| `ZEST_SSA_PTX` | `1` | Compile `spirv64-vulkan-none` compute kernels directly through `ZestSSA` to NVIDIA PTX 7.8 (`sm_75+`) UTF-8 text. Mutually exclusive with `ZEST_SSA_AMDGCN`, `ZEST_SSA_MSL`, and `ZEST_SSA_SPIRV`. |
| `ZEST_SSA_AMDGCN` | `1` | Compile `spirv64-vulkan-none` compute kernels directly through `ZestSSA` to bare-metal AMD `gfx90c` ELF64 `.hsaco`. Mutually exclusive with `ZEST_SSA_PTX`, `ZEST_SSA_MSL`, and `ZEST_SSA_SPIRV`. |
| `ZEST_SSA_MSL` | `1` | Compile `spirv64-vulkan-none` compute kernels directly through `ZestSSA` to structured Apple Metal Shading Language (MSL 2.4) UTF-8 text (`0` gotos). Mutually exclusive with `ZEST_SSA_PTX`, `ZEST_SSA_AMDGCN`, and `ZEST_SSA_SPIRV`. |
| `ZEST_SSA_SPIRV` | `1` | Compile `spirv64-vulkan-none` compute kernels directly through `ZestSSA` to SPIR-V 1.6 (`PhysicalStorageBuffer64`). Mutually exclusive with `ZEST_SSA_PTX`, `ZEST_SSA_AMDGCN`, and `ZEST_SSA_MSL`. |
| `ZEST_SSA_AMDGCN_TRACE` | `1` | Combined with `ZEST_SSA_AMDGCN=1`, injects zero-sync Wave64 hardware tracing (`s_memrealtime` + `HW_REG_HW_ID`) and appends the 24-byte `KernargTrailer` to `.kd` `kernarg_size`. |
| `ZEST_GPU_CACHE_DIR` | `<dir>` | Override the disk cache directory used by `std.zest.gpu.autotune.resolveDefaultCacheDir()`. |
| `ZEST_CACHE_MAX_GB` | `<GiB>` | Default soft cap in GiB for `zest cache` auto-pruning (default `8`, `0` disables). |
| `ZEST_SSA_STATS` | `1` | Log per-function compilation stats (blocks, insts, loops, spills, cache hits, or GPU `vgpr`/`sgpr`/`lds`/`words`) and fallback reasons to `stderr`. |
| `ZEST_SSA_VERIFY` | `1` | Force SSA IR verification passes even in `ReleaseFast` compiler builds (always on in `Debug`/`ReleaseSafe`). |
| `ZEST_SSA_ONLY_FN` | `<substring>` | Restrict `ZestSSA` to functions whose name contains `<substring>` (compiler debugging / bisecting). |
| `ZEST_SSA_TRACE_FN` | `<substring>` | Dump SSA IR and lowering stages for functions matching `<substring>` (disables cache for matched functions). |
| `ZEST_TRACE_FN` | `<substring>` | Dump Zig AIR pre-pass (`src/zest_opt/`) and AIR→MIR origin maps for functions matching `<substring>`. |
| `ZEST_TRACE_PRE` | *(any value)* | Used with `ZEST_TRACE_FN` to dump AIR *before* `src/zest_opt/` pre-passes. |
| `ZEST_STACK_BUDGET` | `summary` \| `1` | Compute exact transitive call-graph stack budgets via `ZestSSA`: `summary` prints sorted `ZEST_STACK_BUDGET_GRAPH:` lines at end of compile; `1` prints per-function lines plus the summary. Unset = zero overhead. |
| `ZEST_CLANG_ZIG` | `<path>` | Path to an LLVM-enabled `zig` binary used by `zest translate-cpp` for `zig c++` Clang AST dumping when Zest was built with `-Duse-llvm=false`. |
| `ZEST_LSP_CACHE_DIR` | `<dir>` | Override the scratch/cache directory used by `zest lsp` for compiler diagnostics. |

> **Benchmark helper variable:** `benchmarks/gemma4_moe_kfd_test.zig` also reads `ZEST_HSACO_DIR` to locate precompiled `.hsaco` kernels during live KFD tests.

### Static Stack Budget Example (`ZEST_STACK_BUDGET`)

```bash
ZEST_STACK_BUDGET=summary zest build-exe -OReleaseFast -fno-llvm app.zest
```

Outputs lines of the form:
```text
ZEST_STACK_BUDGET_GRAPH: app.worker local=128B total=192B depth=2 rec_stack=8192B
```

---

## C and C++20 Translators

### `zest translate-c -fidiomatic`

Translates C headers/sources into idiomatic Zig (slices, enums, packed bitfields, comments, labeled `switch` for unstructured `goto`):

```bash
zest translate-c -fidiomatic -lc path/to/file.c > out.zig
```

### `zest translate-cpp`

Translates C++20 sources into Zig using Clang 22's typed AST streamed in constant memory:

```bash
zest translate-cpp path/to/file.cpp -I path/to/include -o out.zig
```

Key options:
- `-o <file.zig>` / `--out-dir <dir>` — single output or mirrored multi-file directory output.
- `--project-root <dir>`, `--auto-imports`, `--follow-headers` — multi-file project translation.
- `--std=<ver>` — C++ standard passed to `zig c++` (default `c++20`).
- `--gtest-shim` — translate GoogleTest/GMock suites into `zest test` blocks.
- `--zig-exe <path>` / `--clang-zig <path>` (or env `ZEST_CLANG_ZIG`) — path to an LLVM-enabled `zig` binary when Zest was built with `-Duse-llvm=false`.

> **Note on compiling standalone `.c` files (`-Duse-llvm=false`):** Non-LLVM Zest builds compile `.zest`, `.zig`, and C headers (`@cImport`), while compiling standalone `.c` source files (`addCSourceFile`) requires an LLVM-enabled compiler or an external C compiler (`aro` does not yet emit C object files).

---

## Editor & LSP Support (`zest lsp` & ZLS)

Zest ships a built-in Language Server via **`zest lsp`** (JSON-RPC 2.0 over stdio) providing live Core Zest static safety diagnostics directly in editors. Because `builtin.zig_version` stays `0.17.1` and `builtin.zig_version_string` / `zest env`'s `.version` remain `"0.17.1"`, **ZLS** (the Zig Language Server) also works out of the box when pointed at the `zest` binary.
