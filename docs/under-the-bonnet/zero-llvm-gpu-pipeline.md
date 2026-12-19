# Zero-LLVM GPU Pipeline

Most GPU compiler stacks depend on LLVM (and often ROCm, CUDA, or Mesa's shader compiler) to turn source code into GPU machine code. Zest compiles safe `.zest` compute kernels directly from Zig's AIR to either **SPIR-V 1.6** (`PhysicalStorageBuffer64`) or native **AMD GCN5/Vega (`gfx90c`) ELF64 `.hsaco`** entirely inside `ZestSSA` — zero LLVM, zero ROCm, zero Mesa, and zero C headers.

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
       ▼  Static 4-point Uniformity Analysis (src/zest_ssa/gpu_uniformity.zig)
          Lattice: grid_uniform(0) < group_uniform(1) < subgroup_uniform(2) < divergent(3)
          Rejects: DivergentWorkgroupBarrier, DivergentSubgroupOp
       │
       ▼  Shared Structured GPU CFG Legalization (src/zest_ssa/gpu_cfg_norm.zig)
          (zero-clone fast path for ReleaseFast; legalizes ReleaseSafe/Debug traps & multi-exit loops)
       │
       ├─────────────────────────────┬─────────────────────────────┐
       ▼  ZEST_SSA_SPIRV=1           │                             ▼  ZEST_SSA_AMDGCN=1
  emit_spv.zig                       │                        emit_amdgcn.zig
  SPIR-V 1.6 binary words            │                        GCN5/Vega (gfx90c) machine words
  (PhysicalStorageBuffer64)          │                        + linear-scan SGPR/VGPR alloc
       │                             │                        + s_waitcnt / s_nop hazard sched
       ▼                             │                        + optional Wave64 trace epilogue
  Vulkan 1.2+ Driver                 │                             │
  (std.zest.gpu.Device.initVulkan)   │                             ▼
                                     │                        ELF64 .hsaco (.kd + .text)
                                     │                             │
                                     │                             ▼
                                     │                        Bare-metal Linux /dev/kfd
                                     │                        (std.zest.gpu.kfd.KfdDevice)
```

---

## Stage 1: Static 4-Point Uniformity Analysis (`gpu_uniformity.zig`)

On a GPU, a workgroup barrier (`barrierWorkgroup()`) stalls every thread in the workgroup until *all* threads arrive. If only half the threads enter a branch containing a barrier, the GPU deadlocks. Similarly, a subgroup collective (`subgroupAdd`, `subgroupMax`) executed inside lane-divergent control flow reads inactive lanes or produces undefined results.

`ZestSSA` proves barrier and collective safety statically using a 4-point lattice over every SSA value (`val_uni`) and basic block (`ctrl_uni`):

```text
  grid_uniform (0)       identical across the entire dispatch (constants, push constants, workgroupSizeX)
        │
  group_uniform (1)      identical within each workgroup (groupIdX, groupIdY)
        │
  subgroup_uniform (2)   identical within each subgroup (subgroupId, subgroupAdd/Max results)
        │
  divergent (3)          may vary between lanes in one subgroup (localIdX, globalIdX, laneId, loads)
```

- Control dependence propagates a branch condition's uniformity to every block strictly between the branch and its immediate post-dominator (`ipdom`).
- Blocks that can reach an infinite loop (`reaches_inf`) have no finite post-dominator, so uniformity propagates conservatively through the virtual exit `v_exit`.
- Verification (`UniformityResult.check`) rejects:
  - `barrierWorkgroup()` in any block with `ctrl_uni > group_uniform` (`error.DivergentWorkgroupBarrier`).
  - `barrierSubgroup()`, `subgroupAdd`, or `subgroupMax` in any block with `ctrl_uni == divergent` (`error.DivergentSubgroupOp`).

Because `subgroupAdd`/`subgroupMax` return `.subgroup_uniform`, checked-mode guards on reduction outputs remain legal inside subgroup-uniform control flow while still being forbidden from guarding a workgroup barrier.

---

## Stage 2: Shared Structured CFG Normalization (`gpu_cfg_norm.zig`)

Both SPIR-V 1.6 (`OpSelectionMerge` / `OpLoopMerge`) and native AMDGCN structured `EXEC`-mask codegen require:
- a single function exit block,
- single-exit natural loops,
- non-colliding loop exits, and
- strictly-dominated selection merge blocks.

`ReleaseFast` kernels usually satisfy these invariants already, in which case `gpu_cfg_norm.normalize` performs **zero clones and zero allocations** of the IR. In `ReleaseSafe` and `Debug` builds, safety checks introduce early-exit traps and multi-exit loops; `gpu_cfg_norm` lazily clones and runs five bounded rewrites (`cloneWithSingleExit`, `lowerSameTargetBrIf`, `canonicalizeMultiExitLoops`, `splitSharedLoopExits`, `splitSharedMerges`) so both GPU backends share one legalization pass.

---

## Stage 3: Backend Code Generation

### SPIR-V 1.6 (`src/zest_ssa/arch/spirv/emit_spv.zig`)

- Emits descriptor-free SPIR-V 1.6 (`0x07230203`, `0x00010600`) using `PhysicalStorageBuffer64` and a single `PushConstant` root block.
- Lazily interns types, constants, `GLSL.std.450` imports, and optional capabilities (`Float64`, `Int8`, `Int16`, `StorageBuffer8BitAccess`, `StorageBuffer16BitAccess`, `GroupNonUniform*`) only when actually referenced.
- Lowers global pointers to `u64` + `OpConvertUToPtr` with explicit `Aligned` operands, and workgroup-shared pointers to typed `Workgroup` `OpAccessChain`s with zero explicit-layout extensions.

### Native AMDGCN `gfx90c` (`src/zest_ssa/arch/amdgcn/emit_amdgcn.zig`)

- Encodes native GCN5/Vega (`gfx90c`) 32-bit and 64-bit instructions directly in Zig (verified byte-for-byte against `llvm-mc` in unit tests).
- Runs CFG-exact backward liveness and Poletto-Sarkar linear-scan allocation across SGPRs (`s5..s101`) and VGPRs (`v1..v255`), reserving `s[0:1]` (`dispatch_ptr`), `s[2:3]` (`kernarg_segment_ptr`), `s4` (`workgroup_id_x`), optional `s5` (`workgroup_id_y`), and `v0` (`workitem_id_x`).
- Tracks per-register `s_waitcnt` hazards (`vmcnt`, `lgkmcnt`), enforces constant-bus limits, inserts `s_nop` wait states for GCN5 non-interlocked VALU→DPP and VALU→`v_readlane_b32` hazards, and lowers `subgroupAdd` / `subgroupMax` to zero-LDS Wave64 DPP shuffles.
- Wraps the 64-byte `amdhsa` kernel descriptor (`vaddr = 0x100`) and `.text` (`vaddr = 0x200`) into a minimal ELF64 `ET_DYN` `EM_AMDGPU` `.hsaco` binary loadable directly by `KfdDevice.loadHsaco`.

---

## Bare-Metal `/dev/kfd` vs Vulkan RADV Trade-Offs

Both backends run the exact same `.zest` kernels, with different host-side trade-offs:

| Dimension | Bare-Metal AMD `/dev/kfd` (`std.zest.gpu.kfd`) | Vulkan 1.2+ (`std.zest.gpu.Device.initVulkan`) |
|---|---|---|
| **Compiler stack** | `ZestSSA` → `.hsaco` directly (zero LLVM, zero Mesa, zero ROCm, zero libc) | `ZestSSA` → SPIR-V 1.6 → driver compiler (e.g. Mesa RADV/ACO or vendor ICD) |
| **Portability** | AMD Linux GPUs (`gfx90c` verified today) | Any Vulkan 1.2+ GPU supporting `PhysicalStorageBuffer64` + timeline semaphores |
| **Multi-GiB cached host RAM (`USERPTR`)** | Zero-copy `registerUserPtr` + `registerUserPtrNonCoherent` (`MTYPE_NC`), zero per-submit revalidation overhead | `VK_EXT_external_memory_host` works, but AMD RADV re-validates every resident `USERPTR` buffer on each `vkQueueSubmit` (~8.8 ms/GiB measured on Renoir) |
| **Submission & fencing** | Direct userspace AQL ring + MMIO doorbell; per-packet `FenceScope` (`.none`, `.agent`, `.system`) keeps chained dispatches L2-resident | `vkQueueSubmit` + timeline semaphores via `libvulkan.so.1` |
| **Hardware Wave64 tracing** | Built-in zero-sync `ZEST_SSA_AMDGCN_TRACE=1` (`s_memrealtime` + `HW_REG_HW_ID`) | Host dispatch timing / vendor external tools |
| **Measured 30-layer Gemma-4 26B-A4B MoE decode (`gfx90c`)** | **14.19 tok/s**, `42.66 GB/s` LM head, `cos = 1.0` | `13.68 tok/s` (Mesa RADV + LLVM), `cos = 1.0` |

---

## Further Reading

- [Your First Safe GPU Kernel](../start/first-gpu-kernel.md)
- [GPU Kernel & Runtime API Reference](../reference/gpu-kernel-api.md)
- [Zero-Sync Wave64 Tracing](zero-sync-wave-tracing.md)
