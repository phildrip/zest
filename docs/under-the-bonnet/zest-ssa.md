# ZestSSA: Zero-LLVM Native Optimizing Backend

`ZestSSA` (`src/zest_ssa/` and `src/zest_opt/`) is Zest's native SSA optimizing backend, default-on for `x86_64` Release builds (`ReleaseSafe` and `ReleaseFast`). It compiles directly from Zig's AIR without invoking LLVM — achieving **7.1×–12.0× faster clean builds** than LLVM-backed Zig while delivering **0.90×–0.94× LLVM geomean runtime** (and **5.1× faster** runtime than upstream Zig's `-fno-llvm` backend).

---

## Pipeline Overview

```mermaid
flowchart LR
    AIR["Zig AIR +<br/>-fzest Proofs"] --> PRE["AIR Pre-Passes<br/>(src/zest_opt/)<br/>SROA, Inline, Fold, Unroll"]
    PRE --> LOWER["SSA Lowering<br/>(lower_air.zig)"]
    LOWER --> OPT["SSA Optimizations<br/>mem2reg, CFG, GVN,<br/>LICM, range BCE"]
    OPT --> VEC["AVX2 Loop Vectorizer<br/>(vec_loop.zig)"]
    VEC --> MACH["x86_64 Lowering &<br/>RegAlloc (regalloc.zig)"]
    MACH --> BUDGET["Stack Budget<br/>(stack_budget.zig)"]
    MACH --> ELF["Native x86_64 ELF"]
```

### Key Optimization Passes

| Pass | File | What It Does |
|---|---|---|
| **AIR Pre-Passes** | `src/zest_opt/` (`sroa.zig`, `inline.zig`, `fold.zig`, `dataflow.zig`, `unroll.zig`, `swap_widen.zig`, `unwrap_block.zig`) | Byte-slice SROA, inlining, constant folding, short-circuit simplification, loop unrolling before SSA lowering. |
| **SSA Construction** | `src/zest_ssa/mem2reg.zig` | Braun et al. SSA construction promoting stack slots to SSA registers. |
| **CFG & GVN** | `simplify_cfg.zig`, `gvn.zig` | CFG simplification, jump threading, dominator-tree Global Value Numbering, and instruction combining. |
| **Alias Analysis & LICM** | `licm.zig`, `mach_licm.zig` | Alias analysis, `nocapture` analysis, Loop-Invariant Code Motion, and loop unswitching (at both SSA and machine-IR levels). |
| **Range Analysis & BCE** | `range.zig` | `ReleaseSafe` value-range propagation that statically proves slice accesses in-bounds and elides redundant bounds checks. |
| **AVX2 Auto-Vectorization** | `vec_loop.zig` | Post-range AVX2 loop vectorization (4× `f64`, 8× `f32`, integer lanes) with VEX FP/FMA lowering. |
| **Greedy Register Allocation** | `regalloc.zig` | Segmented greedy register allocator with block-boundary splitting, spill-slot reuse, memory-operand folding, and affinity bundles. |
| **Static Stack Budgets** | `stack_budget.zig` | Computes exact per-function frame sizes and propagates worst-case transitive call-graph stack depth via iterative 3-color DFS (`ZEST_STACK_BUDGET=summary`). |

---

## How `-fzest` Safety Proofs Feed `ZestSSA`

When a module is checked with `-fzest` (or `.zest`), Core Zest's static proofs are not thrown away after typechecking — they flow directly into `ZestSSA`:

- **`noalias` guarantees:** Core Zest's exclusivity check proves mutable slice parameters do not alias each other or read-only slices, unlocking overlap-check-free AVX2 vectorization and aggressive load hoisting.
- **Cross-call read-only LICM:** Proven read-only borrows let `licm.zig` hoist invariant loads across function calls.
- **`nocapture` guarded by `std.zest.Scope`:** Second-class borrow rules prove references do not escape into heap storage.

In Pillar 1 benchmarks (`benchmarks/README.md`), enabling `-fzest` on `kernels_core.zig` has **zero safety tax** and actively speeds up `matmul_f64` (`5.00 ms` → `4.80 ms`) and `dot_f64` (`8.60 ms` → `7.85 ms`) in `ReleaseFast`.

---

## Honest Strengths & Current Gaps vs LLVM

- **Where ZestSSA beats Upstream Zig 0.17.1 LLVM:**
  - **7.1×–12.0× faster clean project compiles.**
  - **3.4×–3.8× faster `saxpy_f32`** and **2.9×–3.2× faster `matmul_f64`** (aided by upstream Zig 0.17.1 shipping with LLVM `LoopVectorization = false`).
  - **1.04×–1.25× faster** on scalar branchy/byte-slice workloads (`fnv1a_json_scan`, `utf8_validate`).
- **Where LLVM still beats ZestSSA:**
  - Bitwise/table-lookup kernels (`crc32_stream` `0.11×`, `sha256_bench` `0.30×–0.31×`) and `ReleaseFast` `dot_f64` (`0.72×–0.78×`).
  - Stripped binary and `.text` size: Zest uses Zig's self-hosted ELF linker (`-fno-llvm`), which pads sections for incremental linking and does not run LLD `--gc-sections`.
