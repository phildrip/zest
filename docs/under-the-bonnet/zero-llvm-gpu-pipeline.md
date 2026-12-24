# Zero-LLVM GPU Pipeline

Most GPU compiler stacks depend on LLVM and vendor SDKs (CUDA Toolkit, ROCm/HIP, Metal command-line tools, or Mesa's shader compiler) to turn source code into GPU code. Zest compiles **one Core `.zest` kernel language** (`std.zest.gpu.kernel`, `-fzest`, zero raw pointers) directly from Zig's AIR inside `ZestSSA` to **four GPU backends**:

- **NVIDIA PTX 7.8** (`ZEST_SSA_PTX=1`) → pure-Zest `std.zest.gpu.cuda` (`dlopen("libcuda.so.1")`, zero CUDA SDK / `nvcc`)
- **AMD AMDGCN ELF64 `.hsaco`** (`ZEST_SSA_AMDGCN=1`) → bare-metal Linux `/dev/kfd` (zero ROCm / HIP / Mesa / Vulkan)
- **Apple Metal MSL 2.4** (`ZEST_SSA_MSL=1`) → structured zero-goto MSL with `metal::simdgroup_multiply_accumulate`
- **Vulkan SPIR-V 1.6** (`ZEST_SSA_SPIRV=1`) → portable `PhysicalStorageBuffer64` compute across Intel, AMD, NVIDIA, and mobile GPUs

All four backends share the same static safety checker, SSA optimizer, 4-point uniformity verifier, and structured CFG normalizer — zero LLVM anywhere in the build or runtime.

---

## End-to-End Compilation Pipeline

```text
  kernel.zest  (std.zest.gpu.kernel: GlobalSlice, SharedBuf, PushRoot, Dispatch)
       │
       ▼  -fzest static safety checker (no @ptrFromInt, [*]T, @extern, addrspace)
  Zig AIR
       │
       ▼  ZestSSA lowering & scalar SSA passes (src/zest_ssa/)
          lower_air → verify → mem2reg → simplify_cfg → gvn → range → licm
       │
       ▼  Static 4-Point Uniformity Analysis (src/zest_ssa/gpu_uniformity.zig)
          Lattice: grid_uniform(0) < group_uniform(1) < subgroup_uniform(2) < divergent(3)
          Rejects: DivergentWorkgroupBarrier, DivergentSubgroupOp
       │
       ▼  Shared Structured GPU CFG Legalization (src/zest_ssa/gpu_cfg_norm.zig)
          (zero-clone fast path for ReleaseFast; legalizes ReleaseSafe/Debug traps & multi-exit loops)
       │
       ├──────────────────┬──────────────────┬──────────────────┐
       ▼ ZEST_SSA_PTX=1   ▼ ZEST_SSA_AMDGCN=1 ▼ ZEST_SSA_MSL=1   ▼ ZEST_SSA_SPIRV=1
  emit_ptx.zig       emit_amdgcn.zig    emit_msl.zig       emit_spv.zig
  PTX 7.8 (sm_75+)   GCN5/Vega gfx90c   MSL 2.4 (0 gotos)  SPIR-V 1.6 words
  MMA/cp.async/ldm   SGPR/VGPR + DPP    simdgroup_mma      PhysicalStorageBuffer64
       │                  │                  │                  │
       ▼                  ▼                  ▼                  ▼
  std.zest.gpu.cuda  ELF64 .hsaco       Apple Metal        Vulkan 1.2+ Driver
  dlopen libcuda     Linux /dev/kfd     (MTLDevice)        Device.initVulkan
```

---

## Stage 1: Static 4-Point Uniformity Analysis (`gpu_uniformity.zig`)

On a GPU, a workgroup barrier (`barrierWorkgroup()`) stalls every thread in the workgroup until *all* threads arrive. If only half the threads enter a branch containing a barrier, the GPU deadlocks. Similarly, warp/subgroup collectives (`subgroupAdd`, `subgroupMax`, `quadAdd`, `quadMax`), async DMA barriers (`cpAsyncCommit`, `cpAsyncWaitGroup`), and warp-synchronous Tensor Core ops (`mmaM16N8K16F16*`) require uniform subgroup control flow.

`ZestSSA` proves barrier, collective, and MMA safety statically using a 4-point lattice over every SSA value (`val_uni`) and basic block (`ctrl_uni`):

```text
  grid_uniform (0)       identical across the entire dispatch (constants, push constants, workgroupSizeX/Y)
        │
  group_uniform (1)      identical within each workgroup (groupIdX, groupIdY, groupIdZ)
        │
  subgroup_uniform (2)   identical within each subgroup (subgroupId, subgroupAdd/Max results)
        │
  divergent (3)          may vary between lanes in one subgroup (localIdX/Y, globalIdX, laneId, loads)
```

- Control dependence propagates a branch condition's uniformity to every block strictly between the branch and its immediate post-dominator (`ipdom`).
- Blocks that can reach an infinite loop (`reaches_inf`) have no finite post-dominator, so uniformity propagates conservatively through the virtual exit `v_exit`.
- Verification (`UniformityResult.check`) rejects:
  - `barrierWorkgroup()` in any block with `ctrl_uni > group_uniform` (`error.DivergentWorkgroupBarrier`).
  - `barrierSubgroup()`, `subgroupAdd`/`subgroupMax`, `quadAdd`/`quadMax`, `cpAsyncCommit`/`cpAsyncWaitGroup`, or `mmaM16N8K16F16*` in any block with `ctrl_uni == divergent` (`error.DivergentSubgroupOp`).

---

## Stage 2: Shared Structured CFG Normalization (`gpu_cfg_norm.zig`)

SPIR-V 1.6 (`OpSelectionMerge` / `OpLoopMerge`), native AMDGCN structured `EXEC`-mask codegen, and zero-goto Metal MSL state machines all benefit from a canonical CFG with:
- a single function exit block,
- single-exit natural loops,
- non-colliding loop exits, and
- strictly-dominated selection merge blocks.

`ReleaseFast` kernels usually satisfy these invariants already, in which case `gpu_cfg_norm.normalize` performs **zero clones and zero allocations** of the IR. In `ReleaseSafe` and `Debug` builds, safety checks introduce early-exit traps and multi-exit loops; `gpu_cfg_norm` lazily clones and runs five bounded rewrites (`cloneWithSingleExit`, `lowerSameTargetBrIf`, `canonicalizeMultiExitLoops`, `splitSharedLoopExits`, `splitSharedMerges`) so all GPU backends share one legalization pass.

---

## Stage 3: The Four Zero-LLVM GPU Backends

### 1. NVIDIA PTX 7.8 (`src/zest_ssa/arch/ptx/emit_ptx.zig`)

- Emits PTX 7.8 (`sm_75+` / `sm_80+` / `sm_89`) UTF-8 text loaded directly by the NVIDIA display driver through `std.zest.gpu.cuda` (`dlopen("libcuda.so.1")`), with zero CUDA SDK, zero `nvcc`, and zero LLVM.
- Runs fixed-point `.shared` vs `.global` pointer provenance so memory ops emit direct `ld.shared`/`st.shared`/`atom.shared` (via `cvta.to.shared.u64`) or `ld.global`/`st.global`/`atom.global`.
- Assigns dense virtual registers across six PTX classes (`.pred`, `.b16`, `.b32`, `.b64`, `.f32`, `.f64`) and lowers block-parameter edges with cycle-safe parallel copies.
- Supports both static `.shared` (`<= 48 KiB`) and opt-in dynamic `.extern .shared` (`> 48 KiB`, up to `99 KiB` on Ampere/Ada via `Function.setMaxDynamicSharedBytes` + `launchWithShared`).
- Lowers Tensor Core and attention primitives directly to hardware PTX instructions:
  - `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`Dispatch.mmaM16N8K16F16InPlace`)
  - `cp.async.cg.shared.global.L2::128B`, `cp.async.commit_group`, `cp.async.wait_group` (`SharedBuf.cpAsync16FromGlobal`, `Dispatch.cpAsyncCommit`/`cpAsyncWaitGroup`)
  - `ldmatrix.sync.aligned.m8n8.{x4,x4.trans,x2,x2.trans}.shared.b16` (`SharedBuf.ldMatrixX4*`, `ldMatrixX2*`)
  - 4-lane warp butterfly collectives (`Dispatch.quadAdd`, `Dispatch.quadMax`) and packed FP16 conversion `cvt.rn.f16x2.f32` (`Dispatch.packF16x2`).

### 2. Native AMD AMDGCN `.hsaco` (`src/zest_ssa/arch/amdgcn/emit_amdgcn.zig`)

- Encodes native GCN5/Vega (`gfx90c`) 32-bit and 64-bit instructions directly in Zig (verified byte-for-byte against `llvm-mc` in unit tests).
- Runs CFG-exact backward liveness and Poletto-Sarkar linear-scan allocation across SGPRs (`s5..s101`) and VGPRs (`v1..v255`), reserving `s[0:1]` (`dispatch_ptr`), `s[2:3]` (`kernarg_segment_ptr`), `s4` (`workgroup_id_x`), optional `s5` (`workgroup_id_y`), and `v0` (`workitem_id_x`).
- Tracks per-register `s_waitcnt` hazards (`vmcnt`, `lgkmcnt`), enforces constant-bus limits, inserts `s_nop` wait states for GCN5 non-interlocked VALU→DPP and VALU→`v_readlane_b32` hazards, lowers `subgroupAdd`/`subgroupMax` to zero-LDS Wave64 DPP shuffles, and lowers `Dispatch.f16ToF32` / `f16ToF32U16` to hardware `v_cvt_f32_f16` (verified 65,536/65,536 bit-exact on `/dev/kfd`).
- Wraps the 64-byte `amdhsa` kernel descriptor (`vaddr = 0x100`) and `.text` (`vaddr = 0x200`) into a minimal ELF64 `ET_DYN` `EM_AMDGPU` `.hsaco` binary loadable directly by `KfdDevice.loadHsaco`, with optional zero-sync Wave64 hardware tracing (`ZEST_SSA_AMDGCN_TRACE=1`).

### 3. Apple Metal MSL 2.4 (`src/zest_ssa/arch/msl/emit_msl.zig`)

- Emits structured Apple Metal Shading Language 2.4 UTF-8 source with **zero `goto` statements** (MSL strictly forbids `goto`): single-block kernels emit straight-line code; multi-block CFGs run a canonical `while (true) { switch (__bb) { ... } }` state machine with temp-buffered parallel copies for cyclic block-parameter swaps.
- Tracks `.shared` vs `.global` pointer provenance cleanly: because MSL forbids casting `threadgroup*` pointers to integers, `.shared` SSA pointers stay `ulong` byte offsets into `__zest_smem`, while `.global` pointers cast at memory ops via `reinterpret_cast<device T*>(addr)`.
- Lowers `Dispatch.mmaM16N8K16F16*` to `metal::simdgroup_multiply_accumulate` (using `1,280 B/simdgroup` staging buffers accounted for in `MmaGemmSchedule.effectiveSharedBytes`) and `.f16_to_f32` to native Metal half conversion.
- Fail-closed rejects unsupported MSL 2.4 constructs (`f64`, float atomics, 64-bit atomics, 64-bit SIMD reductions).
- **Verification status:** `12/12` `msl_test` passing, compiled cleanly under `clang++-17 -std=c++20 -Wall -Wextra -Werror`, with 128-thread C++20 `std::barrier<>` `stages=2` numerical parity (awaiting local Apple Silicon hardware for on-device timing).

### 4. Vulkan SPIR-V 1.6 (`src/zest_ssa/arch/spirv/emit_spv.zig`)

- Emits descriptor-free SPIR-V 1.6 (`0x07230203`, `0x00010600`) using `PhysicalStorageBuffer64` and a single `PushConstant` root block.
- Lazily interns types, constants, `GLSL.std.450` imports, and optional capabilities (`Float64`, `Int8`, `Int16`, `StorageBuffer8BitAccess`, `StorageBuffer16BitAccess`, `GroupNonUniform*`) only when referenced.
- Runs on any Vulkan 1.2+ GPU (Intel, AMD, NVIDIA, mobile) via `std.zest.gpu.Device.initVulkan`.

---

## Tensor Core GEMM & FlashAttention-2 Lowering

Because `ZestSSA` lowers `SharedBuf.cpAsync16FromGlobal`, `SharedBuf.ldMatrixX4*`, `Dispatch.mmaM16N8K16F16InPlace`, `Dispatch.quadAdd`/`quadMax`, and `Dispatch.packF16x2` directly without an LLVM middle-end or register-spilling wrapper layer:

- **Tensor Core GEMM bank (`default_mma_gemm_schedules`):** `66/66` compiled PTX kernels assemble with `ptxas 12.9.86` at **0 register spills**. Multi-stage `.cp_async_ldmatrix` pipelines use `schedule.swizzleChunk16` XOR bank swizzling (0-way bank conflicts, zero padding) and hit **`168.65 TFLOP/s`** (`4096^3` FP16→FP32) on an NVIDIA RTX 4090 — **`+10.1%` faster than `cublasGemmEx`** and **`102.1%` of nominal 165.2 TF/s boost peak**.
- **Zero-LLVM Tensor Core FlashAttention-2 (`qwen3_flash_attn_mma.zest`):** Runs `Q * K^T` and `P * V` on `m16n8k16` Tensor Cores with online softmax using 4-lane `quadMax`/`quadAdd` reductions (matching the exact 4-lane per-row fragment geometry of `m16n8k16` without writing scores back to shared memory) and `packF16x2` (`cvt.rn.f16x2.f32`) to feed `P` straight into the second MMA. Compiles to **`178` registers, `48 KiB` SMEM, and `0` spills**, delivering **`16/16` exact multi-block greedy token parity** on Qwen3-0.6B and Qwen3-4B.

---

## Backend Trade-Offs (Same Core `.zest` Kernels)

| Dimension | NVIDIA PTX (`std.zest.gpu.cuda`) | AMD `/dev/kfd` (`std.zest.gpu.kfd`) | Apple Metal MSL (`ZEST_SSA_MSL=1`) | Vulkan SPIR-V (`Device.initVulkan`) |
|---|---|---|---|---|
| **Compiler stack** | `ZestSSA` → PTX 7.8 → `libcuda.so.1` JIT (zero CUDA SDK, zero LLVM) | `ZestSSA` → native `gfx90c` `.hsaco` (zero ROCm, zero Mesa, zero LLVM) | `ZestSSA` → structured MSL 2.4 (`0` gotos, zero LLVM) | `ZestSSA` → SPIR-V 1.6 → driver ICD |
| **Hardware matrix unit** | `mma.sync.aligned.m16n8k16` + `cp.async` + `ldmatrix` | Scalar / Wave64 DPP (`gfx90c`); WMMA/MFMA enum-ready | `metal::simdgroup_multiply_accumulate` (`8x8`) | Portable scalar / subgroup |
| **Dispatch overhead & bandwidth** | RTX 2000 Ada: `5.90 µs` dispatch+sync (`5.61×` < Vulkan), `207.9 GB/s` SwiGLU (`3.96×` > Vulkan) | Direct AQL ring + MMIO doorbell; zero-copy `MTYPE_NC` `USERPTR` | Native Metal compute command encoder | Universal Vulkan 1.2+ portability; AMD RADV `USERPTR` revalidates ~8.8 ms/GiB/submit |
| **Verified live result** | RTX 4090: `168.65 TF/s` GEMM (`+10.1%` > cuBLAS); Qwen3-0.6B `427.4 tok/s` decode / `64,476 tok/s` prefill | Ryzen 7 5700G: Gemma-4 26B `16.98 tok/s` (beats `llama.cpp` Vulkan `16.96`); Qwen3-0.6B `28.1 tok/s` | `12/12` `msl_test`, `clang++-17 -Werror`, 128-thread `std::barrier<>` parity (pending Apple Silicon run) | A40 FP32 GEMM `1.47 TF/s` vs `8.38 TF/s` PTX (`5.69×`) |

---

## Further Reading

- [Your First Safe GPU Kernel](../start/first-gpu-kernel.md)
- [Portable GPU Auto-Scheduling, Graph Fusion & Hetero CPU+GPU](../guides/portable-gpu-autosched.md)
- [GPU Kernel & Runtime API Reference](../reference/gpu-kernel-api.md)
- [Zero-Sync Wave64 Tracing](zero-sync-wave-tracing.md)
