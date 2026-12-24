# `ZestSSA`: Zero-LLVM Native Optimizing Backend

A compiler backend turns intermediate code into CPU or GPU machine instructions. Most native languages, including Zig and Rust, rely on LLVM for this step: it generates fast code, but it is a massive dependency that slows down builds.

`ZestSSA` (`src/zest_ssa/` and `src/zest_opt/`) replaces LLVM with a smaller optimizing SSA backend written in Zig. It compiles directly from Zig's AIR across four CPU targets plus four GPU compute targets — achieving **13.6×–14.0× faster clean builds** than LLVM-backed Zig (`~35 s` self-host compiler build vs `13m 21s`) while delivering **1.26× faster** 10-kernel `x86_64` runtime, **1.05× faster** `aarch64` NEON kernel runtime, and **9×–164× smaller binaries** in `v0.3.0`.

---

## Supported Targets

| Target | Output Format & ABI | Vectorization & Highlights |
|---|---|---|
| **Linux `x86_64`** | ELF / SysV ABI | AVX2 loop auto-vectorization (4× `f64`, 8× `f32`, integer lanes), VEX FP/FMA, BLAKE3 incremental cache (`22 ms` `--watch` rebuilds). |
| **Windows `x86_64`** | COFF / Win64 ABI | 10/10 compute kernels bit-exact (`1,485` functions compiled in `kernels.exe`). |
| **Linux `aarch64`** | ELF / AAPCS64 | NEON `v128` auto-vectorization (`338.6 ms` vs LLVM `354.3 ms` on Cortex-A76). |
| **macOS `aarch64`** | Mach-O / AAPCS64 | NEON `v128` auto-vectorization; platform register `x18` reserved for macOS ABI. |
| **GPU Compute (`v0.3.0`)** | NVIDIA PTX 7.8, AMD `gfx90c` ELF64 `.hsaco`, Apple Metal MSL 2.4, & SPIR-V 1.6 | 4-point static uniformity lattice, shared structured CFG legalization, Tensor Core MMA / `cp.async` / `ldmatrix`, zero-sync Wave64 tracing. See [Zero-LLVM GPU Pipeline](zero-llvm-gpu-pipeline.md). |

WebAssembly (`wasm32`) and other architectures compile via Zig's built-in non-LLVM backends, while `-fzest` safety checks run on every Zig target.

---

## CPU Pipeline Overview

```text
  Zig AIR + -fzest Proofs
         │
         ▼  AIR Pre-Passes (src/zest_opt/)
            SROA, inlining, constant folding, dataflow, counted loop unroll
         │
         ▼  SSA Lowering (lower_air.zig) + BLAKE3 Function Cache (func_cache.zig)
         │
         ▼  Target-Independent SSA Passes (src/zest_ssa/)
            mem2reg (Braun) → simplify_cfg → GVN → range BCE → LICM → loop rotation
         │
         ▼  Post-Range Auto-Vectorization (vec_loop.zig)
            x86_64 AVX2 (256-bit)  |  aarch64 NEON (128-bit)
         │
         ▼  Target Lowering & Greedy RegAlloc (arch/{x86_64,aarch64}/ + regalloc.zig)
            segmented splitting, spill-slot reuse, memory-operand folding, affinity bundles
         │
         ├──► Static Call-Graph Stack Budgets (stack_budget.zig, ZEST_STACK_BUDGET)
         └──► Native Machine Code (ELF / COFF / Mach-O)
```

### Key Optimization Passes

| Pass | File | What It Does |
|---|---|---|
| **AIR Pre-Passes** | `src/zest_opt/` (`sroa.zig`, `inline.zig`, `fold.zig`, `dataflow.zig`, `unroll.zig`, `swap_widen.zig`, `unwrap_block.zig`) | Byte-slice SROA, inlining, constant folding, short-circuit simplification, and counted loop unrolling before SSA lowering. |
| **BLAKE3 Function Cache** | `src/zest_ssa/func_cache.zig` | Caches compiled MIR per function keyed by content hash (cuts incremental rebuild codegen by ~35%; disable with `ZEST_SSA_NO_CACHE=1`). |
| **SSA Construction** | `src/zest_ssa/mem2reg.zig` | Braun et al. SSA construction promoting stack slots to SSA registers. |
| **CFG & GVN** | `simplify_cfg.zig`, `gvn.zig` | CFG simplification, jump threading, dominator-tree Global Value Numbering, and instruction combining. |
| **Alias Analysis & LICM** | `licm.zig`, `mach_licm.zig` | Alias analysis, `nocapture` analysis, Loop-Invariant Code Motion, scalar promotion, and loop unswitching (at both SSA and machine-IR levels). |
| **Range Analysis & BCE** | `range.zig` | `ReleaseSafe` value-range propagation that statically proves slice accesses in-bounds and elides redundant bounds checks. |
| **SIMD Auto-Vectorization** | `vec_loop.zig` | Post-range loop vectorization targeting AVX2 on `x86_64` and NEON `v128` on `aarch64`, with VEX/FMA lowering on `x86_64`. |
| **Greedy Register Allocation** | `regalloc.zig` | Segmented greedy register allocator with block-boundary splitting, spill-slot reuse, memory-operand folding, and affinity bundles. |
| **Static Stack Budgets** | `stack_budget.zig` | Computes exact per-function frame sizes and propagates worst-case transitive call-graph stack depth via iterative 3-color DFS (`ZEST_STACK_BUDGET=summary`). |

---

## How `-fzest` Safety Proofs Feed `ZestSSA`

When a module is checked with `-fzest` (or `.zest`), Core Zest's static proofs flow directly into `ZestSSA`:

- **`noalias` guarantees:** Exclusivity proofs establish that mutable slice parameters do not alias each other or read-only slices, unlocking overlap-check-free vectorization and aggressive load hoisting.
- **Cross-call read-only LICM:** Proven read-only borrows let `licm.zig` hoist invariant loads across function calls.
- **`nocapture` guarded by `std.zest.Scope`:** Second-class borrow rules prove references do not escape into heap storage.

Enabling `-fzest` adds zero runtime penalty and actively speeds up `matmul_f64` and `dot_f64` via static `noalias` proofs.

---

## Formal Verification in Lean 4 (`proofs/lean4/`)

`ZestSSA`'s IR semantics, translation-validation checks, and algebraic/bit-level/control-flow rewrites are backed by formal proofs in `proofs/lean4/ZestProofs/` (`SsaIr.lean`, `SsaValidation.lean`, `ZestSSA.lean`, `Generated.lean`, `GeneratedProofs.lean`, alongside `CoreSafety.lean`, `SlotMap.lean`, `UringSched.lean`, `Http1Generated.lean`, and `Http1Proofs.lean`):

- **115 Lean 4 theorems** (including 65 theorems for Zest's Core `.zest` HTTP/1.1 parser auto-exported via `zest2lean`) with **0 `sorry`** (unfinished proof) placeholders
- **233 / 233 differential tests** comparing `ZestSSA` against a reference evaluator (`src/zest_ssa/diff_lean.zig`, `eval.zig`)
- **BLAKE3 proof receipts** emitted by `zest_verify`

---

## Honest Strengths & Current Gaps vs LLVM

- **Where `ZestSSA` beats upstream Zig `0.17.1` LLVM:**
  - **13.6×–14.0× faster clean builds** (`901.4 ms` vs `12.61 s` on the HTTP server; `~35 s` vs `13m 21s` self-host compiler build).
  - **1.26× faster** total runtime on the 10-kernel `x86_64` `ReleaseFast` compute suite (`129.3 ms` vs `163.3 ms`, 10/10 bit-exact).
  - **1.05× faster** on Cortex-A76 `aarch64` NEON kernels (`338.6 ms` vs `354.3 ms`, bit-exact).
  - **9×–164× smaller binaries (`v0.3.0`):** minimal executables drop from `4 MiB` to **`25 KiB`**, and benchmark kernels drop from `6.7 MiB` to **`728 KiB`**.
- **Where LLVM still beats `ZestSSA`:**
  - **Zig lexer (`std.zig.Tokenizer.next`):** `795 ms` vs `741 ms` under LLVM (`+7.4%` slower).
  - **`aarch64` large struct returns (`sret`):** NEON auto-vectorization has shipped; returning large structs by value (`sret`) on `aarch64` remains in progress.

---

## Further Reading

- [Zero-LLVM GPU Pipeline](zero-llvm-gpu-pipeline.md) — How `ZestSSA` lowers `.zest` GPU kernels to NVIDIA PTX 7.8, AMDGCN `.hsaco`, Apple Metal MSL 2.4, and SPIR-V 1.6.
- [Benchmarks & Methodology](benchmarks.md) — Full reproducible tables and commands.
