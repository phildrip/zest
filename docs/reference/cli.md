# CLI Reference

Zest preserves the standard Zig 0.17.1 CLI (`zig ...`) and adds Core Zest checking (`-fzest` / `zig check`), native `ZestSSA` backend flags, static stack-budget reporting, and C/C++20 translation commands.

---

## Core Commands

| Command | Purpose |
|---|---|
| `zig build [steps] [options]` | Run `build.zig` (`-Doptimize=ReleaseSafe\|ReleaseFast`, `-Duse-llvm=false`). Set `.zest = true` on `std.Build.Module` to enable `-fzest` per module. |
| `zest init [--zest \| -m]` | Initialize a new project. Pass `-z` / `--zest` to emit a Core `.zest` starter (`src/main.zest`, `src/root.zest`, `.zest = true`); default emits the standard Zig `.zig` template. |
| `zig test [options] <file>` | Compile and run `test` blocks. `.zest` files are checked automatically; pass `-fzest` to check `.zig` files. |
| `zig check [options] <file>` | Run full Sema + Core Zest static safety analysis without emitting a binary (`-fno-emit-bin` mode). Ideal for fast editor/CI feedback. |
| `zig build-exe / build-lib / build-obj` | Compile an executable, library, or object directly (`-OReleaseFast`, `-OReleaseSafe`, `-fno-llvm`, `-fzest`). |
| `zig run <file> [-- args]` | Compile and execute a program immediately. |
| `zig fmt [--check] <paths...>` | Format `.zig` and `.zest` source files identically to Zig's canonical formatter. |
| `zig version` / `zig env` | Print Zest version (`0.1.0+zig.0.17.1`) and environment (`.version` stays `"0.17.1"` for ZLS/package compatibility; `.zest_version` shows Zest's release string). |

---

## Zest-Specific Compiler Flags

| Flag | Effect |
|---|---|
| `-fzest` (alias `-fzest-core`) | Enable Core Zest static safety checks on `.zig` files in this module (`.zest` files are always checked). |
| `-fno-zest` | Disable Core Zest checks for `.zig` files in this module. |
| `-fno-llvm` | Use the native `ZestSSA` backend (default-on for `x86_64` Release builds). |
| `--error-format=json` | Emit machine-readable JSON diagnostics (supported by `zig check`, `zig test`, `zig build-*`). |
| `--zig-lib-dir <dir>` | Override standard library path (useful when running an uninstalled build). |

### Examples

```bash
# Fast static safety check with machine-readable JSON output
zig check --error-format=json src/engine.zest

# Check a plain .zig module without emitting a binary
zig test -fno-emit-bin -fzest src/parser.zig

# Build an optimized binary with ZestSSA
zig build-exe -OReleaseFast -fno-llvm src/main.zest
```

---

## Static Call-Graph Fiber Stack Budgets (`ZEST_STACK_BUDGET`)

When compiling with `ZestSSA`, set the `ZEST_STACK_BUDGET` environment variable to compute exact transitive call-graph stack usage for every compiled function:

| Value | Output on `stderr` |
|---|---|
| `ZEST_STACK_BUDGET=summary` | Emits sorted `ZEST_STACK_BUDGET_GRAPH: <fn> local=<B> total=<B\|unbounded_*> depth=<N> rec_stack=<B>` lines at end of compilation. |
| `ZEST_STACK_BUDGET=1` | Emits per-function `ZEST_STACK_BUDGET:` lines during codegen *plus* the sorted transitive graph summary. |
| *(unset)* | Zero overhead (no locking or allocation). |

```bash
ZEST_STACK_BUDGET=summary zig build-exe -OReleaseFast -fno-llvm app.zest
```

---

## C and C++20 Translators

### `zig translate-c -fidiomatic`

Translates C headers/sources into idiomatic Zig (slices, enums, packed bitfields, comments, labeled `switch` for unstructured `goto`):

```bash
zig translate-c -fidiomatic -lc path/to/file.c > out.zig
```

### `zig translate-cpp`

Translates C++20 sources into Zig using Clang 22's typed AST streamed in constant memory:

```bash
zig translate-cpp path/to/file.cpp -I path/to/include -o out.zig
```

Key options:
- `-o <file.zig>` / `--out-dir <dir>` — single output or mirrored multi-file directory output.
- `--project-root <dir>`, `--auto-imports`, `--follow-headers` — multi-file project translation.
- `--std=<ver>` — C++ standard passed to `zig c++` (default `c++20`).
- `--gtest-shim` — translate GoogleTest/GMock suites into `zig test` blocks.
- `--zig-exe <path>` / `--clang-zig <path>` (or env `ZEST_CLANG_ZIG`) — path to an LLVM-enabled `zig` binary used for `zig c++` AST dumping when Zest itself was built with `-Duse-llvm=false`.

---

## Editor & LSP Support (`zest lsp` & ZLS)

Zest ships a built-in Language Server via **`zest lsp`** / **`zig lsp`** (`Start Zest Language Server (JSON-RPC 2.0 over stdio)`), providing live Core Zest static safety diagnostics directly to editors. In addition, Zest keeps `builtin.zig_version == "0.17.1"` and `zig env`'s `.version == "0.17.1"` so **ZLS** (the Zig Language Server) also continues to work out of the box when pointed at the Zest binary.

For Core Zest diagnostics in editors or CI, run:

```bash
zig check --error-format=json path/to/file.zest
```
