//! ZestSSA: Cross-platform SSA-CFG middle-end and register-allocating backend.
//!
//! Enabled by default for Release modes (`ReleaseFast`/`ReleaseSafe`/`ReleaseSmall`)
//! on x86_64 (disable via `ZEST_SSA=0`), with clean per-function fallback to the
//! existing backend so Debug builds and Stage3 self-host stay 100% green.

const std = @import("std");
const Allocator = std.mem.Allocator;
const build_options = @import("build_options");

const Air = @import("Air.zig");
const Compilation = @import("Compilation.zig");
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Zcu = @import("Zcu.zig");
const link = @import("link.zig");
const x86_64_abi = @import("codegen/x86_64/abi.zig");

pub const ir = @import("zest_ssa/ir.zig");
pub const cfg = @import("zest_ssa/cfg.zig");
pub const verify = @import("zest_ssa/verify.zig");
pub const print = @import("zest_ssa/print.zig");
pub const lower_air = @import("zest_ssa/lower_air.zig");
pub const mem2reg = @import("zest_ssa/mem2reg.zig");
pub const simplify_cfg = @import("zest_ssa/simplify_cfg.zig");
pub const gvn = @import("zest_ssa/gvn.zig");
pub const range = @import("zest_ssa/range.zig");
pub const licm = @import("zest_ssa/licm.zig");
pub const vec_loop = @import("zest_ssa/vec_loop.zig");
pub const schedule = @import("zest_ssa/schedule.zig");
pub const mach = @import("zest_ssa/mach.zig");
pub const mach_licm = @import("zest_ssa/mach_licm.zig");
pub const regalloc = @import("zest_ssa/regalloc.zig");
pub const stack_budget = @import("zest_ssa/stack_budget.zig");
pub const func_cache = @import("zest_ssa/func_cache.zig");
pub const gpu_uniformity = @import("zest_ssa/gpu_uniformity.zig");
pub const x86_64 = struct {
    pub const target = @import("zest_ssa/arch/x86_64/target.zig");
    pub const isel = @import("zest_ssa/arch/x86_64/isel.zig");
    pub const frame_layout = @import("zest_ssa/arch/x86_64/frame_layout.zig");
    pub const emit_mir = @import("zest_ssa/arch/x86_64/emit_mir.zig");
};
pub const aarch64 = struct {
    pub const target = @import("zest_ssa/arch/aarch64/target.zig");
    pub const isel = @import("zest_ssa/arch/aarch64/isel.zig");
    pub const frame_layout = @import("zest_ssa/arch/aarch64/frame_layout.zig");
    pub const emit_mir = @import("zest_ssa/arch/aarch64/emit_mir.zig");
};
pub const spirv = struct {
    pub const emit_spv = @import("zest_ssa/arch/spirv/emit_spv.zig");
};
pub const amdgcn = struct {
    pub const emit_amdgcn = @import("zest_ssa/arch/amdgcn/emit_amdgcn.zig");
};
pub const msl = struct {
    pub const emit_msl = @import("zest_ssa/arch/msl/emit_msl.zig");
};
pub const ptx = struct {
    pub const emit_ptx = @import("zest_ssa/arch/ptx/emit_ptx.zig");
};

const X86Mir = @import("codegen/x86_64/Mir.zig");
const X86Bits = @import("codegen/x86_64/bits.zig");
const AArch64Mir = @import("codegen/aarch64/Mir.zig");
const AArch64Instruction = @import("codegen/aarch64/encoding.zig").Instruction;
const SpirvMir = @import("codegen/spirv/Mir.zig");

/// Returns true iff ZestSSA will be attempted for `nav_index` on x86_64 or aarch64.
/// Used by `codegen.legalizeFeatures` (on x86_64) and `tryGenerateX86_64`/`tryGenerateAarch64`.
pub fn isEnabledFor(zcu: *Zcu, nav_index: InternPool.Nav.Index) bool {
    const comp = zcu.comp;
    const enabled = if (comp.environ_map.get("ZEST_SSA")) |v|
        !std.mem.eql(u8, v, "0")
    else
        true;
    if (!enabled) return false;
    const mod = zcu.navFileScope(nav_index).mod orelse return false;
    const target_res = &mod.resolved_target.result;
    switch (target_res.cpu.arch) {
        .x86_64 => {
            if (mod.optimize_mode == .debug) return false;
            // Allow GP-only targets (`-sse2` / `+soft_float`, e.g. Linux kernel objects):
            // `isel` lowers copies/zero-inits with GP `movq` and falls back only on FP/vector IR.
            if (!target_res.cpu.has(.x86, .cmov)) return false;
            return true;
        },
        .aarch64 => {
            // Enable ZestSSA for all optimize modes including `.debug` on AArch64 so
            // `zest build` (`build_runner`), `zest test`, and Debug builds never fall
            // back to upstream `codegen/aarch64/Select.zig` on macOS/AArch64.
            if (!target_res.cpu.has(.aarch64, .fp_armv8) or
                !target_res.cpu.has(.aarch64, .neon))
            {
                return false;
            }
            // `codegen/aarch64/Mir.zig:emitReloc` supports ELF and Mach-O linkers.
            if (target_res.ofmt != .elf and target_res.ofmt != .macho) return false;
            return true;
        },
        else => return false,
    }
}

/// Selects target-independent auto-vectorizer capabilities matching each backend's
/// hardware ISA guarantees across `x86_64` and `aarch64`.
fn vecConfigForTarget(target: std.Target) vec_loop.VecConfig {
    return switch (target.cpu.arch) {
        .x86_64 => blk: {
            if (!target.cpu.has(.x86, .sse2) or target.cpu.has(.x86, .soft_float)) {
                break :blk .{};
            }
            const has_avx2 = target.cpu.has(.x86, .avx2);
            const has_sse4_1 = target.cpu.has(.x86, .sse4_1);
            break :blk .{
                .vec_bytes = if (has_avx2) 32 else 16,
                .unroll_factor = if (has_avx2) 4 else 2,
                .has_int_mul_i16 = true,
                .has_int_mul_i32 = has_avx2 or has_sse4_1,
                .has_float_vec = true,
                .has_int_minmax = has_avx2 or has_sse4_1,
                .has_load_ext = has_avx2 or has_sse4_1,
                .has_fma = target.cpu.has(.x86, .fma),
                .has_vselect = true,
            };
        },
        .aarch64 => if (target.cpu.has(.aarch64, .fp_armv8) and target.cpu.has(.aarch64, .neon)) .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .has_int_mul_i16 = true,
            .has_int_mul_i32 = true,
            .has_float_vec = true,
            .has_int_minmax = true,
            .has_load_ext = true,
            .has_fma = true,
            .has_vselect = true,
        } else .{},
        else => .{},
    };
}

pub fn tryGenerateX86_64(
    lf: *link.File,
    pt: Zcu.PerThread,
    func_index: InternPool.Index,
    air: *const Air,
) Allocator.Error!?X86Mir {
    _ = lf;
    const zcu = pt.zcu;
    const comp = zcu.comp;
    const func_info = zcu.funcInfo(func_index);
    if (!isEnabledFor(zcu, func_info.owner_nav)) return null;
    const mod = zcu.navFileScope(func_info.owner_nav).mod.?;
    const target_res = &mod.resolved_target.result;
    const ssa_target: ir.TargetConfig = .{
        .ptr_bits = @intCast(target_res.ptrBitWidth()),
        .endian = target_res.cpu.arch.endian(),
    };

    const gpa = zcu.gpa;
    const ip = &zcu.intern_pool;
    const fqn = ip.getNav(func_info.owner_nav).fqn.toSlice(ip);

    if (comp.environ_map.get("ZEST_SSA_ONLY_FN")) |only_pat| {
        if (only_pat.len > 0 and std.mem.indexOf(u8, fqn, only_pat) == null) return null;
    }

    const trace_matched = if (comp.environ_map.get("ZEST_SSA_TRACE_FN")) |pat|
        pat.len > 0 and std.mem.indexOf(u8, fqn, pat) != null
    else
        false;
    const print_stats = if (comp.environ_map.get("ZEST_SSA_STATS")) |v|
        std.mem.eql(u8, v, "1")
    else
        false;
    const budget_mode = stackBudgetMode(comp.environ_map);

    const has_sse2 = target_res.cpu.has(.x86, .sse2) and !target_res.cpu.has(.x86, .soft_float);
    const has_avx2 = has_sse2 and target_res.cpu.has(.x86, .avx2);
    const has_sse4_1 = has_sse2 and target_res.cpu.has(.x86, .sse4_1);

    var lower_why: ?[]const u8 = null;
    var ssa_func = lower_air.lowerAirToSsa(gpa, pt, func_index, air, ssa_target, .{
        .any_error_tracing = comp.config.any_error_tracing,
        .has_avx2 = has_avx2,
        .why_out = if (trace_matched or print_stats) &lower_why else null,
    }) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (lower_air: {s}): {s}\n", .{ lower_why orelse "unknown", fqn });
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer ssa_func.deinit(gpa);

    const run_verify = std.debug.runtime_safety or (if (comp.environ_map.get("ZEST_SSA_VERIFY")) |v|
        std.mem.eql(u8, v, "1")
    else
        false);

    if (run_verify) {
        verify.verify(gpa, &ssa_func) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                logVerifyFailure(zcu, fqn, &ssa_func, err);
                @panic("ZestSSA verify failed on lowered AIR");
            },
        };
    }

    const vec_cfg = vecConfigForTarget(target_res.*);
    const allow_abs_sym_sib = !mod.pic and target_res.ofmt == .elf and
        (mod.code_model == .default or mod.code_model == .small);
    const isel_opts: x86_64.isel.IselOptions = .{
        .any_error_tracing = comp.config.any_error_tracing,
        .has_lzcnt = target_res.cpu.has(.x86, .lzcnt),
        .has_bmi = target_res.cpu.has(.x86, .bmi),
        .has_bmi2 = target_res.cpu.has(.x86, .bmi2),
        .has_popcnt = target_res.cpu.has(.x86, .popcnt),
        .has_ssse3 = has_sse2 and target_res.cpu.has(.x86, .ssse3),
        .has_sse4_1 = has_sse4_1,
        .has_avx = has_sse2 and target_res.cpu.has(.x86, .avx),
        .has_avx2 = has_avx2,
        .has_fma = has_sse2 and target_res.cpu.has(.x86, .fma),
        .needs_stack_probe = target_res.os.tag == .windows,
        .allow_abs_sym_sib = allow_abs_sym_sib,
        .use_sysv_auto_regs = x86_64_abi.useKernelSysvAutoRegs(target_res),
        .has_sse2 = has_sse2,
        .c_abi_is_win64 = if (target_res.cCallingConvention()) |cc| cc == .x86_64_win else false,
        .omit_frame_pointer = mod.omit_frame_pointer,
        .has_movbe = target_res.cpu.has(.x86, .movbe),
        .has_fsrm = target_res.cpu.has(.x86, .fsrm),
    };
    // 4-byte PC-relative jump tables resolve intra-function with zero linker relocations,
    // so they are safe on ELF/elf2/MachO/COFF and both PIC and non-PIC builds.
    // Disable jump tables when retpoline or IBT is active:
    // - retpoline forbids indirect jumps (`MITIGATION_RETPOLINE`);
    // - IBT (`endbr64`) faults with `#CP` on indirect jumps to basic-block targets lacking `endbr64`.
    // When `retpoline_external_thunk` is also enabled, indirect calls (and any enabled
    // indirect branches) lower through Linux's `__x86_indirect_thunk_<reg>` symbols.
    const has_retpoline_calls = target_res.cpu.has(.x86, .retpoline) or
        target_res.cpu.has(.x86, .retpoline_indirect_calls);
    const has_retpoline_branches = target_res.cpu.has(.x86, .retpoline) or
        target_res.cpu.has(.x86, .retpoline_indirect_branches);
    const use_retpoline_extern_thunk = target_res.cpu.has(.x86, .retpoline_external_thunk);
    const use_retpoline_calls = has_retpoline_calls and use_retpoline_extern_thunk;
    const use_retpoline_branches = has_retpoline_branches and use_retpoline_extern_thunk;
    const use_rethunk = target_res.cpu.has(.x86, .return_thunk_extern);
    const use_ibt = target_res.cpu.has(.x86, .ibt);
    const allow_jump_table = !has_retpoline_branches and !use_ibt;

    // Content-addressed per-function BLAKE3 cache: skips all middle-end passes, isel,
    // regalloc, and emit_mir on warm hits while re-materializing current Nav/UAV IDs.
    // Bypassed for trivial loop-free functions (where syscalls cost more than compiling),
    // when tracing, or when collecting stack budgets (budget needs post-opt `ssa_func`).
    const cache_enabled = !trace_matched and budget_mode == .off and func_cache.shouldDiskCache(&ssa_func) and !(if (comp.environ_map.get("ZEST_SSA_NO_CACHE")) |v|
        std.mem.eql(u8, v, "1")
    else
        false);
    var cache_key: ?func_cache.KeyResult = null;
    defer if (cache_key) |*ck| ck.deinit(gpa);
    const uav_bytes = try extractConstUavBytes(gpa, zcu, &ssa_func);
    defer if (uav_bytes.len > 0) gpa.free(uav_bytes);

    if (cache_enabled) {
        comptime std.debug.assert(
            @typeInfo(x86_64.isel.IselOptions).@"struct".field_names.len ==
                @typeInfo(func_cache.IselFlags).@"struct".field_names.len,
        );
        const cache_cfg: func_cache.CacheConfig = .{
            .compiler_version = build_options.version ++ "\x00" ++ build_options.zest_version,
            .mir_schema_hash = x86_mir_schema_hash,
            .optimize_mode = mod.optimize_mode,
            .pic = mod.pic,
            .strip = mod.strip,
            .omit_frame_pointer = mod.omit_frame_pointer,
            .any_error_tracing = comp.config.any_error_tracing,
            .allow_jump_table = allow_jump_table,
            .use_rethunk = use_rethunk,
            .use_ibt = use_ibt,
            .use_retpoline_calls = use_retpoline_calls,
            .use_retpoline_branches = use_retpoline_branches,
            .needs_stack_probe = isel_opts.needs_stack_probe,
            .arch = target_res.cpu.arch,
            .os_tag = target_res.os.tag,
            .abi = target_res.abi,
            .ofmt = target_res.ofmt,
            .cpu_features = target_res.cpu.features,
            .vec_cfg = vec_cfg,
            .isel_opts = .{
                .any_error_tracing = isel_opts.any_error_tracing,
                .has_lzcnt = isel_opts.has_lzcnt,
                .has_bmi = isel_opts.has_bmi,
                .has_bmi2 = isel_opts.has_bmi2,
                .has_popcnt = isel_opts.has_popcnt,
                .has_ssse3 = isel_opts.has_ssse3,
                .has_sse4_1 = isel_opts.has_sse4_1,
                .has_avx = isel_opts.has_avx,
                .has_avx2 = isel_opts.has_avx2,
                .has_fma = isel_opts.has_fma,
                .needs_stack_probe = isel_opts.needs_stack_probe,
                .allow_abs_sym_sib = isel_opts.allow_abs_sym_sib,
                .use_sysv_auto_regs = isel_opts.use_sysv_auto_regs,
                .has_sse2 = isel_opts.has_sse2,
                .c_abi_is_win64 = isel_opts.c_abi_is_win64,
                .omit_frame_pointer = isel_opts.omit_frame_pointer,
                .has_movbe = isel_opts.has_movbe,
                .has_fsrm = isel_opts.has_fsrm,
            },
            .uav_bytes = uav_bytes,
        };
        cache_key = try func_cache.computeKey(gpa, &ssa_func, cache_cfg);
        const ck = &cache_key.?;
        if (try func_cache.loadFromDir(
            gpa,
            comp.io,
            comp.dirs.global_cache.handle,
            &ck.digest,
            ck.nav_table.raw_navs.items.len,
            ssa_func.uavs.items.len,
        )) |blob_val| {
            var blob = blob_val;
            defer blob.deinit(gpa);
            if (try blobToX86Mir(gpa, &blob, &ck.nav_table, ssa_func.uavs.items)) |cached_mir_val| {
                var cached_mir = cached_mir_val;
                errdefer cached_mir.deinit(gpa);
                if (print_stats) {
                    logLine(zcu, "ZEST_SSA cache hit: {s} (mir={d})\n", .{
                        fqn,
                        cached_mir.instructions.len,
                    });
                }
                return cached_mir;
            }
        }
    }

    var ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
    defer ssa_cfg.deinit(gpa);

    const m2r_stats = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
    const scfg1 = try simplify_cfg.run(gpa, &ssa_func);
    if (scfg1.changedAny()) {
        ssa_cfg.deinit(gpa);
        ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
    }
    const gvn_stats = try gvn.run(gpa, &ssa_func, &ssa_cfg);
    // If GVN DCE removed dead stack loads, re-run `mem2reg` so newly-unblocked slots promote to SSA regs.
    if (gvn_stats.dce_removed > 0 and ssa_func.slots.items.len > 0) {
        _ = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
    }
    const scfg2 = try simplify_cfg.run(gpa, &ssa_func);
    if (scfg2.changedAny()) {
        ssa_cfg.deinit(gpa);
        ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
        // If `simplify_cfg` if-converted branch diamonds into `select` instructions
        // (e.g. `pfree`/`repalloc_extended` optional-pointer unwrap chains), re-run GVN
        // so `select(icmp_ne(x, c), x, c) -> x` and chained-select folding fire even on
        // loop-free functions.
        if (scfg2.if_converted > 0) {
            _ = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        }
    }
    if (try simplify_cfg.lowerConstEqlBytesCalls(gpa, &ssa_func) > 0) {
        _ = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        const scfg_eq = try simplify_cfg.run(gpa, &ssa_func);
        if (scfg_eq.changedAny()) {
            ssa_cfg.deinit(gpa);
            ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
        }
    }
    const range1 = try range.run(gpa, &ssa_func, &ssa_cfg);
    if (range1.changedAny()) {
        const scfg_r1 = try simplify_cfg.run(gpa, &ssa_func);
        if (scfg_r1.changedAny()) {
            ssa_cfg.deinit(gpa);
            ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
        }
        if (scfg_r1.blocks_removed > 0) {
            const m2r_post = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
            if (m2r_post.slots_promoted > 0) {
                const scfg_m = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg_m.changedAny()) {
                    ssa_cfg.deinit(gpa);
                    ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
                }
            }
        }
        const gvn_r1 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        if (gvn_r1.changedAny()) {
            const scfg_g1 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg_g1.changedAny()) {
                ssa_cfg.deinit(gpa);
                ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
            }
        }
    }
    var licm_changed_any = false;
    var post_licm_changed = range1.changedAny();
    var licm_round: usize = 0;
    while (licm_round < 3) : (licm_round += 1) {
        const licm_stats = try licm.run(gpa, &ssa_func, &ssa_cfg);
        if (!licm_stats.changedAny()) break;
        licm_changed_any = true;
        const scfg3 = try simplify_cfg.run(gpa, &ssa_func);
        if (scfg3.changedAny()) {
            ssa_cfg.deinit(gpa);
            ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
            post_licm_changed = true;
        }
        const gvn2 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        if (gvn2.changedAny()) {
            post_licm_changed = true;
            const scfg4 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg4.changedAny()) {
                ssa_cfg.deinit(gpa);
                ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
            }
        }
        const range2 = try range.run(gpa, &ssa_func, &ssa_cfg);
        if (range2.changedAny()) {
            post_licm_changed = true;
            const scfg_r2 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg_r2.changedAny()) {
                ssa_cfg.deinit(gpa);
                ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
            }
            if (scfg_r2.blocks_removed > 0) {
                const m2r_post2 = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
                if (m2r_post2.slots_promoted > 0) {
                    const scfg_m2 = try simplify_cfg.run(gpa, &ssa_func);
                    if (scfg_m2.changedAny()) {
                        ssa_cfg.deinit(gpa);
                        ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
                    }
                }
            }
            const gvn_r2 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            if (gvn_r2.changedAny()) {
                const scfg_g2 = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg_g2.changedAny()) {
                    ssa_cfg.deinit(gpa);
                    ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
                }
            }
        }
        if (licm_stats.loops_unswitched == 0 and licm_stats.diamonds_hoisted == 0 and !range2.changedAny()) break;
    }
    const vec_stats = try vec_loop.run(gpa, &ssa_func, &ssa_cfg, vec_cfg);
    const coalesced_copies = try vec_loop.coalesceContiguousCopies(gpa, &ssa_func, vec_cfg.vec_bytes);
    if (vec_stats.changedAny() or coalesced_copies > 0) {
        post_licm_changed = true;
        _ = try simplify_cfg.run(gpa, &ssa_func);
        ssa_cfg.deinit(gpa);
        ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
        const gvn_v = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        if (gvn_v.changedAny()) {
            const scfg_v2 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg_v2.changedAny()) {
                ssa_cfg.deinit(gpa);
                ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
            }
        }
        if (vec_stats.fast_arms_vectorized > 0) {
            const licm_v = try licm.run(gpa, &ssa_func, &ssa_cfg);
            if (licm_v.changedAny()) {
                const scfg_v3 = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg_v3.changedAny()) {
                    ssa_cfg.deinit(gpa);
                    ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
                }
            }
        }
    }

    if (try licm.rotateLoops(gpa, &ssa_func, &ssa_cfg) > 0) {
        post_licm_changed = true;
        const gvn_rot = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        const scfg_rot = try simplify_cfg.run(gpa, &ssa_func);
        if (gvn_rot.changedAny() or scfg_rot.changedAny()) {
            try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
        }
        // Re-run LICM after rotation: loop-body loads that were previously guarded by the
        // header condition now execute unconditionally on every rotated iteration, so invariant
        // pointer/field loads (e.g. `owner->hash` in a probe loop) can hoist to the preheader.
        const licm_rot = try licm.run(gpa, &ssa_func, &ssa_cfg);
        if (licm_rot.changedAny()) {
            const gvn_rot2 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            const scfg_rot2 = try simplify_cfg.run(gpa, &ssa_func);
            if (gvn_rot2.changedAny() or scfg_rot2.changedAny()) {
                try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            }
        }
    }

    if (try licm.unrollCountedLoops(gpa, &ssa_func, &ssa_cfg) > 0) {
        post_licm_changed = true;
        try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
        const gvn_u = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        const uav_folded = gvn.foldConstUavLoads(&ssa_func, &ssa_cfg, uav_bytes);
        if (uav_folded > 0) {
            _ = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        }
        const scfg_u = try simplify_cfg.run(gpa, &ssa_func);
        if (gvn_u.changedAny() or uav_folded > 0 or scfg_u.changedAny()) {
            ssa_cfg.deinit(gpa);
            ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
        }
        const licm_u = try licm.run(gpa, &ssa_func, &ssa_cfg);
        if (licm_u.changedAny()) {
            const scfg_u2 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg_u2.changedAny()) {
                ssa_cfg.deinit(gpa);
                ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
            }
        }
    }

    if (try licm.strengthReduceScaledIvs(gpa, &ssa_func, &ssa_cfg) > 0) {
        post_licm_changed = true;
    }
    if (try licm.strengthReduceMulIvs(gpa, &ssa_func, &ssa_cfg) > 0) {
        post_licm_changed = true;
    }
    if (try licm.eliminateDeadSameLocLoads(gpa, &ssa_func, &ssa_cfg) > 0) {
        post_licm_changed = true;
    }

    const sunk_insts = try licm.sinkPureInsts(gpa, &ssa_func, &ssa_cfg);
    if (sunk_insts > 0) post_licm_changed = true;
    const sunk_cold_loads = try licm.sinkColdLoads(gpa, &ssa_func, &ssa_cfg);
    if (sunk_cold_loads > 0) post_licm_changed = true;
    const sunk_loads = try licm.sinkLocalLoads(gpa, &ssa_func);
    if (sunk_loads > 0) post_licm_changed = true;
    const sched_stats = try schedule.run(gpa, &ssa_func);
    if (sched_stats.blocks_scheduled > 0) post_licm_changed = true;
    if (run_verify and (m2r_stats.slots_promoted > 0 or scfg1.changedAny() or gvn_stats.changedAny() or scfg2.changedAny() or licm_changed_any or post_licm_changed)) {
        verify.verify(gpa, &ssa_func) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                logVerifyFailure(zcu, fqn, &ssa_func, err);
                @panic("ZestSSA verify failed after middle-end passes");
            },
        };
    }

    if (trace_matched) {
        dumpTraceSsa(zcu, fqn, &ssa_func, &ssa_cfg);
    }

    var isel_res = x86_64.isel.select(gpa, &ssa_func, &ssa_cfg, isel_opts) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (isel): {s}\n", .{fqn});
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer isel_res.deinit(gpa);

    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    _ = try mach_licm.run(gpa, &isel_res.vfunc);

    var alloc = regalloc.allocate(gpa, &isel_res.vfunc) catch |err| switch (err) {
        error.InsufficientRegisters => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (regalloc): {s}\n", .{fqn});
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            logLine(zcu, "!!! ZEST_SSA REGALLOC FAILED ({s}) on {s} !!!\n", .{ @errorName(err), fqn });
            @panic("ZestSSA regalloc failed on selected x86_64 VFunc");
        },
    };
    defer alloc.deinit(gpa);

    var emit_res = x86_64.emit_mir.emitMir(gpa, &ssa_func, &isel_res, &alloc, .{
        .has_avx = isel_opts.has_avx,
        .strip = mod.strip,
        .omit_frame_pointer = mod.omit_frame_pointer,
        .needs_stack_probe = isel_opts.needs_stack_probe,
        .allow_jump_table = allow_jump_table,
        .use_rethunk = use_rethunk,
        .use_ibt = use_ibt,
        .use_retpoline_calls = use_retpoline_calls,
        .use_retpoline_branches = use_retpoline_branches,
    }) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (emit_mir): {s}\n", .{fqn});
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    errdefer emit_res.mir.deinit(gpa);

    if (cache_key) |*ck| {
        if (try x86MirToBlob(gpa, &emit_res.mir, emit_res.total_stack_bytes, &ck.nav_table, ssa_func.uavs.items)) |blob_val| {
            var blob = blob_val;
            defer blob.deinit(gpa);
            try func_cache.saveToDir(gpa, comp.io, comp.dirs.global_cache.handle, &ck.digest, &blob);
        }
    }

    if (budget_mode != .off) {
        try recordStackBudget(gpa, zcu, comp, func_info.owner_nav, fqn, &ssa_func, emit_res.total_stack_bytes, budget_mode);
    }

    if (print_stats or trace_matched) {
        logLine(zcu, "ZEST_SSA compiled: {s} (blocks={d}, insts={d}, loops={d}, mir={d}, spills={d})\n", .{
            fqn,
            ssa_func.blocks.items.len,
            ssa_func.insts.items.len,
            ssa_cfg.loops.len,
            emit_res.mir.instructions.len,
            alloc.spill_slots.len,
        });
    }

    return emit_res.mir;
}

/// Recomputes `ssa_cfg` exception-safely: allocates the new CFG before freeing
/// the old one so an OOM can never leave a freed `ssa_cfg` to be double-freed by `defer`.
fn recomputeCfg(gpa: Allocator, ssa_func: *const ir.Func, ssa_cfg: *cfg.Cfg) Allocator.Error!void {
    const new_cfg = try cfg.Cfg.compute(gpa, ssa_func);
    ssa_cfg.deinit(gpa);
    ssa_cfg.* = new_cfg;
}

/// Extracts immutable byte-array slices for `ssa_func.uavs` from `InternPool` once per
/// function so both `func_cache.computeKey` and `gvn.foldConstUavLoads` share identical views.
fn extractConstUavBytes(
    gpa: Allocator,
    zcu: *const Zcu,
    ssa_func: *const ir.Func,
) Allocator.Error![]?[]const u8 {
    if (ssa_func.uavs.items.len == 0) return &.{};
    const ip = &zcu.intern_pool;
    const slices = try gpa.alloc(?[]const u8, ssa_func.uavs.items.len);
    for (ssa_func.uavs.items, 0..) |uav, idx| {
        slices[idx] = null;
        const orig_ty: Type = .fromInterned(@fromBackingInt(@intCast(uav.orig_ty)));
        if (!orig_ty.isConstPtr(zcu)) continue;
        const key = ip.indexToKey(@fromBackingInt(@intCast(uav.val)));
        if (key != .aggregate) continue;
        const agg = key.aggregate;
        if (agg.storage != .bytes) continue;
        const agg_ty: Type = .fromInterned(agg.ty);
        if (agg_ty.zigTypeTag(zcu) != .array) continue;
        if (agg_ty.childType(zcu).toIntern() != .u8_type) continue;
        const arr_len: usize = @intCast(agg_ty.arrayLenIncludingSentinel(zcu));
        slices[idx] = agg.storage.bytes.toSlice(arr_len, ip);
    }
    return slices;
}

/// Attempts to compile `func_index` on AArch64 through ZestSSA's target-independent
/// SSA middle-end, shared register allocator, and native `codegen/aarch64/Mir.zig`
/// emitter. Returns `null` on any unsupported AIR/IR/ABI pattern so `codegen.zig`
/// falls back cleanly to Zig's native `stage2_aarch64` `Select.zig`.
pub fn tryGenerateAarch64(
    lf: *link.File,
    pt: Zcu.PerThread,
    func_index: InternPool.Index,
    air: *const Air,
) Allocator.Error!?AArch64Mir {
    _ = lf;
    const zcu = pt.zcu;
    const comp = zcu.comp;
    const func_info = zcu.funcInfo(func_index);
    if (!isEnabledFor(zcu, func_info.owner_nav)) return null;
    const mod = zcu.navFileScope(func_info.owner_nav).mod.?;
    const target_res = &mod.resolved_target.result;
    if (target_res.cpu.arch != .aarch64) return null;

    const ssa_target: ir.TargetConfig = .{
        .ptr_bits = @intCast(target_res.ptrBitWidth()),
        .endian = target_res.cpu.arch.endian(),
    };

    const gpa = zcu.gpa;
    const ip = &zcu.intern_pool;
    const fqn = ip.getNav(func_info.owner_nav).fqn.toSlice(ip);

    if (comp.environ_map.get("ZEST_SSA_ONLY_FN")) |only_pat| {
        if (only_pat.len > 0 and std.mem.indexOf(u8, fqn, only_pat) == null) return null;
    }

    const trace_matched = if (comp.environ_map.get("ZEST_SSA_TRACE_FN")) |pat|
        pat.len > 0 and std.mem.indexOf(u8, fqn, pat) != null
    else
        false;
    const print_stats = if (comp.environ_map.get("ZEST_SSA_STATS")) |v|
        std.mem.eql(u8, v, "1")
    else
        false;
    const budget_mode = stackBudgetMode(comp.environ_map);

    var lower_why: ?[]const u8 = null;
    var ssa_func = lower_air.lowerAirToSsa(gpa, pt, func_index, air, ssa_target, .{
        .any_error_tracing = comp.config.any_error_tracing,
        .has_avx2 = false,
        .why_out = if (trace_matched or print_stats) &lower_why else null,
    }) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (lower_air: {s}): {s}\n", .{ lower_why orelse "unknown", fqn });
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer ssa_func.deinit(gpa);

    const run_verify = std.debug.runtime_safety or (if (comp.environ_map.get("ZEST_SSA_VERIFY")) |v|
        std.mem.eql(u8, v, "1")
    else
        false);

    if (run_verify) {
        verify.verify(gpa, &ssa_func) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                logVerifyFailure(zcu, fqn, &ssa_func, err);
                @panic("ZestSSA verify failed on lowered AIR (aarch64)");
            },
        };
    }

    // Target-independent SSA middle-end pipeline + content-addressed per-function BLAKE3 cache.
    //
    // Why `.debug` fast path: ZestSSA is enabled for `.debug` on AArch64 so `build_runner` and
    // `zest test` avoid legacy `Select.zig`, but running full Release passes (`gvn`, `range`,
    // 3x `licm`, `vec_loop`, loop rotation/unrolling, sinking, scheduling, `mach_licm`) wastes
    // significant compile time on unoptimized builds. On `.debug`, we run only cheap O(N)
    // `mem2reg` + unreachable-block compaction to keep stack traffic and CFG dense for ISel/regalloc.
    // `mod.optimize_mode` is hashed into the cache key so `.debug` and `.release_*` MIR never collide.
    const is_debug = mod.optimize_mode == .debug;
    const vec_cfg: vec_loop.VecConfig = if (is_debug) .{} else vecConfigForTarget(target_res.*);
    const a64_isel_opts: aarch64.isel.IselOptions = .{
        .any_error_tracing = comp.config.any_error_tracing,
    };

    const cache_enabled = !trace_matched and budget_mode == .off and func_cache.shouldDiskCache(&ssa_func) and !(if (comp.environ_map.get("ZEST_SSA_NO_CACHE")) |v|
        std.mem.eql(u8, v, "1")
    else
        false);
    var cache_key: ?func_cache.KeyResult = null;
    defer if (cache_key) |*ck| ck.deinit(gpa);
    const uav_bytes = try extractConstUavBytes(gpa, zcu, &ssa_func);
    defer if (uav_bytes.len > 0) gpa.free(uav_bytes);

    if (cache_enabled) {
        comptime std.debug.assert(
            @typeInfo(aarch64.isel.IselOptions).@"struct".field_names.len == 1,
        );
        const cache_cfg: func_cache.CacheConfig = .{
            .compiler_version = build_options.version ++ "\x00" ++ build_options.zest_version,
            .mir_schema_hash = a64_mir_schema_hash,
            .optimize_mode = mod.optimize_mode,
            .pic = mod.pic,
            .strip = mod.strip,
            .omit_frame_pointer = mod.omit_frame_pointer,
            .any_error_tracing = comp.config.any_error_tracing,
            .allow_jump_table = true,
            .needs_stack_probe = false,
            .arch = target_res.cpu.arch,
            .os_tag = target_res.os.tag,
            .abi = target_res.abi,
            .ofmt = target_res.ofmt,
            .cpu_features = target_res.cpu.features,
            .vec_cfg = vec_cfg,
            .isel_opts = .{
                .any_error_tracing = a64_isel_opts.any_error_tracing,
                .has_lzcnt = false,
                .has_bmi = false,
                .has_bmi2 = false,
                .has_popcnt = false,
                .has_ssse3 = false,
                .has_sse4_1 = false,
                .has_avx = false,
                .has_avx2 = false,
                .has_fma = false,
                .needs_stack_probe = false,
                .allow_abs_sym_sib = false,
            },
            .uav_bytes = uav_bytes,
        };
        cache_key = try func_cache.computeKey(gpa, &ssa_func, cache_cfg);
        const ck = &cache_key.?;
        if (try func_cache.loadA64FromDir(
            gpa,
            comp.io,
            comp.dirs.global_cache.handle,
            &ck.digest,
            ck.nav_table.raw_navs.items.len,
            ssa_func.uavs.items.len,
            ssa_func.lazy_syms.items.len,
            ssa_func.extern_syms.items.len,
        )) |blob_val| {
            var blob = blob_val;
            defer blob.deinit(gpa);
            if (try blobToA64Mir(
                gpa,
                &blob,
                &ck.nav_table,
                ssa_func.uavs.items,
                ssa_func.lazy_syms.items,
                ssa_func.extern_syms.items,
            )) |cached_mir_val| {
                var cached_mir = cached_mir_val;
                errdefer cached_mir.deinit(gpa);
                if (print_stats) {
                    const mir_insts = cached_mir.prologue.len + cached_mir.body.len + cached_mir.epilogue.len;
                    logLine(zcu, "ZEST_SSA cache hit (aarch64): {s} (mir={d})\n", .{
                        fqn,
                        mir_insts,
                    });
                }
                return cached_mir;
            }
        }
    }

    var ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
    defer ssa_cfg.deinit(gpa);

    var middle_end_changed = false;
    const m2r_stats = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
    if (m2r_stats.slots_promoted > 0 or m2r_stats.loads_eliminated > 0 or m2r_stats.stores_eliminated > 0) {
        middle_end_changed = true;
    }

    if (is_debug) {
        var scfg_dbg: simplify_cfg.Stats = .{};
        if (try simplify_cfg.compactUnreachableBlocks(gpa, &ssa_func, &scfg_dbg)) {
            middle_end_changed = true;
            try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
        }
    } else {
        const scfg1 = try simplify_cfg.run(gpa, &ssa_func);
        if (scfg1.changedAny()) {
            middle_end_changed = true;
            try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
        }
        const gvn_stats = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        if (gvn_stats.changedAny()) middle_end_changed = true;
        if (gvn_stats.dce_removed > 0 and ssa_func.slots.items.len > 0) {
            _ = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
        }
        const scfg2 = try simplify_cfg.run(gpa, &ssa_func);
        if (scfg2.changedAny()) {
            middle_end_changed = true;
            try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            // If `simplify_cfg` if-converted branch diamonds into `select` instructions
            // (e.g. `pfree`/`repalloc_extended` optional-pointer unwrap chains), re-run GVN
            // so `select(icmp_ne(x, c), x, c) -> x` and chained-select folding fire even on
            // loop-free functions.
            if (scfg2.if_converted > 0) {
                const gvn_ic = try gvn.run(gpa, &ssa_func, &ssa_cfg);
                if (gvn_ic.changedAny()) middle_end_changed = true;
            }
        }
        if (try simplify_cfg.lowerConstEqlBytesCalls(gpa, &ssa_func) > 0) {
            middle_end_changed = true;
            _ = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            const scfg_eq = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg_eq.changedAny()) {
                try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            }
        }
        const range1 = try range.run(gpa, &ssa_func, &ssa_cfg);
        if (range1.changedAny()) {
            middle_end_changed = true;
            const scfg_r1 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg_r1.changedAny()) {
                try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            }
            const gvn_r1 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            if (gvn_r1.changedAny()) {
                const scfg_g1 = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg_g1.changedAny()) {
                    try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
                }
            }
        }
        var licm_round: usize = 0;
        while (licm_round < 3) : (licm_round += 1) {
            const licm_stats = try licm.run(gpa, &ssa_func, &ssa_cfg);
            if (!licm_stats.changedAny()) break;
            middle_end_changed = true;
            const scfg3 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg3.changedAny()) {
                try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            }
            const gvn2 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            if (gvn2.changedAny()) {
                const scfg4 = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg4.changedAny()) {
                    try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
                }
            }
            const range2 = try range.run(gpa, &ssa_func, &ssa_cfg);
            if (range2.changedAny()) {
                const scfg_r2 = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg_r2.changedAny()) {
                    try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
                }
                if (scfg_r2.blocks_removed > 0) {
                    const m2r_post2 = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
                    if (m2r_post2.slots_promoted > 0) {
                        const scfg_m2 = try simplify_cfg.run(gpa, &ssa_func);
                        if (scfg_m2.changedAny()) {
                            try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
                        }
                    }
                }
                const gvn_r2 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
                if (gvn_r2.changedAny()) {
                    const scfg_g2 = try simplify_cfg.run(gpa, &ssa_func);
                    if (scfg_g2.changedAny()) {
                        try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
                    }
                }
            }
            if (licm_stats.loops_unswitched == 0 and licm_stats.diamonds_hoisted == 0 and !range2.changedAny()) break;
        }

        const vec_stats = try vec_loop.run(gpa, &ssa_func, &ssa_cfg, vec_cfg);
        const coalesced_copies = try vec_loop.coalesceContiguousCopies(gpa, &ssa_func, vec_cfg.vec_bytes);
        if (vec_stats.changedAny() or coalesced_copies > 0) {
            middle_end_changed = true;
            _ = try simplify_cfg.run(gpa, &ssa_func);
            try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            const gvn_v = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            if (gvn_v.changedAny()) {
                const scfg_v2 = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg_v2.changedAny()) {
                    try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
                }
            }
            if (vec_stats.fast_arms_vectorized > 0) {
                const licm_v = try licm.run(gpa, &ssa_func, &ssa_cfg);
                if (licm_v.changedAny()) {
                    const scfg_v3 = try simplify_cfg.run(gpa, &ssa_func);
                    if (scfg_v3.changedAny()) {
                        try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
                    }
                }
            }
        }

        if (try licm.rotateLoops(gpa, &ssa_func, &ssa_cfg) > 0) {
            middle_end_changed = true;
            const gvn_rot = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            const scfg_rot = try simplify_cfg.run(gpa, &ssa_func);
            if (gvn_rot.changedAny() or scfg_rot.changedAny()) {
                try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            }
        }

        if (try licm.unrollCountedLoops(gpa, &ssa_func, &ssa_cfg) > 0) {
            middle_end_changed = true;
            try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            const gvn_u = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            const uav_folded = gvn.foldConstUavLoads(&ssa_func, &ssa_cfg, uav_bytes);
            if (uav_folded > 0) {
                _ = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            }
            const scfg_u = try simplify_cfg.run(gpa, &ssa_func);
            if (gvn_u.changedAny() or uav_folded > 0 or scfg_u.changedAny()) {
                try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            }
            const licm_u = try licm.run(gpa, &ssa_func, &ssa_cfg);
            if (licm_u.changedAny()) {
                const scfg_u2 = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg_u2.changedAny()) {
                    try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
                }
            }
        }

        if (try licm.strengthReduceScaledIvs(gpa, &ssa_func, &ssa_cfg) > 0) {
            middle_end_changed = true;
        }
        if (try licm.strengthReduceMulIvs(gpa, &ssa_func, &ssa_cfg) > 0) {
            middle_end_changed = true;
        }
        if (try licm.eliminateDeadSameLocLoads(gpa, &ssa_func, &ssa_cfg) > 0) {
            middle_end_changed = true;
        }

        const sunk_insts = try licm.sinkPureInsts(gpa, &ssa_func, &ssa_cfg);
        if (sunk_insts > 0) middle_end_changed = true;
        const sunk_cold_loads = try licm.sinkColdLoads(gpa, &ssa_func, &ssa_cfg);
        if (sunk_cold_loads > 0) middle_end_changed = true;
        const sunk_loads = try licm.sinkLocalLoads(gpa, &ssa_func);
        if (sunk_loads > 0) middle_end_changed = true;
        const sched_stats = try schedule.run(gpa, &ssa_func);
        if (sched_stats.blocks_scheduled > 0) middle_end_changed = true;
    }

    if (run_verify and middle_end_changed) {
        verify.verify(gpa, &ssa_func) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                logVerifyFailure(zcu, fqn, &ssa_func, err);
                @panic("ZestSSA verify failed after middle-end passes (aarch64)");
            },
        };
    }

    if (trace_matched) {
        dumpTraceSsa(zcu, fqn, &ssa_func, &ssa_cfg);
    }

    var isel_res = aarch64.isel.select(gpa, &ssa_func, &ssa_cfg, a64_isel_opts) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (a64_isel): {s}\n", .{fqn});
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer isel_res.deinit(gpa);

    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    if (!is_debug) {
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
    }

    var alloc = regalloc.allocate(gpa, &isel_res.vfunc) catch |err| switch (err) {
        error.InsufficientRegisters => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (a64_regalloc): {s}\n", .{fqn});
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            logLine(zcu, "!!! ZEST_SSA A64 REGALLOC FAILED ({s}) on {s} !!!\n", .{ @errorName(err), fqn });
            @panic("ZestSSA regalloc failed on selected aarch64 VFunc");
        },
    };
    defer alloc.deinit(gpa);

    var emit_res = aarch64.emit_mir.emitMir(gpa, &ssa_func, &isel_res, &alloc) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (a64_emit_mir): {s}\n", .{fqn});
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    errdefer emit_res.mir.deinit(gpa);

    if (cache_key) |*ck| {
        if (try a64MirToBlob(
            gpa,
            &emit_res.mir,
            emit_res.total_stack_bytes,
            &ck.nav_table,
            ssa_func.uavs.items,
            ssa_func.lazy_syms.items,
            ssa_func.extern_syms.items,
        )) |blob_val| {
            var blob = blob_val;
            defer blob.deinit(gpa);
            try func_cache.saveA64ToDir(gpa, comp.io, comp.dirs.global_cache.handle, &ck.digest, &blob);
        }
    }

    if (budget_mode != .off) {
        try recordStackBudget(gpa, zcu, comp, func_info.owner_nav, fqn, &ssa_func, emit_res.total_stack_bytes, budget_mode);
    }

    if (print_stats or trace_matched) {
        const mir_insts = emit_res.mir.prologue.len + emit_res.mir.body.len + emit_res.mir.epilogue.len;
        logLine(zcu, "ZEST_SSA compiled (aarch64): {s} (blocks={d}, insts={d}, loops={d}, mir={d}, spills={d})\n", .{
            fqn,
            ssa_func.blocks.items.len,
            ssa_func.insts.items.len,
            ssa_cfg.loops.len,
            mir_insts,
            alloc.spill_slots.len,
        });
    }

    return emit_res.mir;
}

/// Attempts to compile a `spirv64-vulkan` `callconv(.spirv_kernel)` function directly
/// through `lower_air -> verify -> mem2reg -> simplify_cfg -> gvn -> range -> licm ->
/// gpu_uniformity.verify` into either:
/// - standalone native `gfx90c` ELF64 `.hsaco` bytes on `SpirvMir.raw_bytes` when
///   `ZEST_SSA_AMDGCN=1`,
/// - standalone Apple Metal Shading Language (MSL 2.4+) UTF-8 text on `SpirvMir.raw_bytes`
///   when `ZEST_SSA_MSL=1`,
/// - standalone NVIDIA PTX 7.8 (`sm_75`+) UTF-8 text on `SpirvMir.raw_bytes` when
///   `ZEST_SSA_PTX=1`, or
/// - standalone SPIR-V 1.6 words on `SpirvMir.raw_spv` when `ZEST_SSA_SPIRV=1`.
///
/// All four backends are opt-in so default `stage2_spirv` compilations stay untouched.
/// Returns `null` on unsupported constructs, invalid push-constant layout, register
/// exhaustion, or uniformity rejections so `codegen.zig` falls back cleanly.
pub fn tryGenerateSpirv(
    lf: *link.File,
    pt: Zcu.PerThread,
    func_index: InternPool.Index,
    air: *const Air,
) Allocator.Error!?SpirvMir {
    _ = lf;
    const zcu = pt.zcu;
    const comp = zcu.comp;
    const use_amdgcn = if (comp.environ_map.get("ZEST_SSA_AMDGCN")) |v|
        std.mem.eql(u8, v, "1")
    else
        false;
    const trace_amdgcn = if (comp.environ_map.get("ZEST_SSA_AMDGCN_TRACE")) |v|
        std.mem.eql(u8, v, "1")
    else
        false;
    const use_spirv = if (comp.environ_map.get("ZEST_SSA_SPIRV")) |v|
        std.mem.eql(u8, v, "1")
    else
        false;
    const use_msl = if (comp.environ_map.get("ZEST_SSA_MSL")) |v|
        std.mem.eql(u8, v, "1")
    else
        false;
    const use_ptx = if (comp.environ_map.get("ZEST_SSA_PTX")) |v|
        std.mem.eql(u8, v, "1")
    else
        false;
    const gpu_mode_count: u8 = @as(u8, @intFromBool(use_amdgcn)) +
        @as(u8, @intFromBool(use_spirv)) +
        @as(u8, @intFromBool(use_msl)) +
        @as(u8, @intFromBool(use_ptx));
    if (gpu_mode_count == 0) return null;
    if (gpu_mode_count > 1) return null; // Rejected loudly in `link/Spirv.zig:flush`.

    const func_info = zcu.funcInfo(func_index);
    const mod = zcu.navFileScope(func_info.owner_nav).mod orelse return null;
    const target_res = &mod.resolved_target.result;
    if (target_res.cpu.arch != .spirv64 or target_res.os.tag != .vulkan) return null;

    const fn_ty: @import("Type.zig") = .fromInterned(func_info.ty);
    const fn_info = zcu.typeToFunc(fn_ty) orelse return null;
    if (fn_info.is_var_args or fn_info.cc != .spirv_kernel) return null;
    const wg = fn_info.cc.spirv_kernel;

    const gpa = zcu.gpa;
    const ip = &zcu.intern_pool;
    const owner_nav = ip.getNav(func_info.owner_nav);
    const fqn = owner_nav.fqn.toSlice(ip);
    const entry_name = owner_nav.name.toSlice(ip);

    if (comp.environ_map.get("ZEST_SSA_ONLY_FN")) |only_pat| {
        if (only_pat.len > 0 and std.mem.indexOf(u8, fqn, only_pat) == null) return null;
    }

    const trace_matched = if (comp.environ_map.get("ZEST_SSA_TRACE_FN")) |pat|
        pat.len > 0 and std.mem.indexOf(u8, fqn, pat) != null
    else
        false;
    const print_stats = if (comp.environ_map.get("ZEST_SSA_STATS")) |v|
        std.mem.eql(u8, v, "1")
    else
        false;

    const ssa_target: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var lower_why: ?[]const u8 = null;
    var ssa_func = lower_air.lowerAirToSsa(gpa, pt, func_index, air, ssa_target, .{
        .any_error_tracing = comp.config.any_error_tracing,
        .has_avx2 = false,
        .is_spirv_kernel = true,
        .why_out = if (trace_matched or print_stats) &lower_why else null,
    }) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (spirv lower_air: {s}): {s}\n", .{ lower_why orelse "unknown", fqn });
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer ssa_func.deinit(gpa);

    verify.verify(gpa, &ssa_func) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            logVerifyFailure(zcu, fqn, &ssa_func, err);
            @panic("ZestSSA verify failed on lowered AIR (spirv)");
        },
    };

    var ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
    defer ssa_cfg.deinit(gpa);

    _ = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
    const scfg1 = try simplify_cfg.run(gpa, &ssa_func);
    if (scfg1.changedAny()) {
        try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
    }
    const gvn_stats = try gvn.run(gpa, &ssa_func, &ssa_cfg);
    if (gvn_stats.dce_removed > 0 and ssa_func.slots.items.len > 0) {
        _ = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
    }
    const scfg2 = try simplify_cfg.run(gpa, &ssa_func);
    if (scfg2.changedAny()) {
        try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
    }
    const range1 = try range.run(gpa, &ssa_func, &ssa_cfg);
    if (range1.changedAny()) {
        const scfg_r1 = try simplify_cfg.run(gpa, &ssa_func);
        if (scfg_r1.changedAny()) {
            try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
        }
        const gvn_r1 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        if (gvn_r1.changedAny()) {
            const scfg_g1 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg_g1.changedAny()) {
                try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            }
        }
    }
    var licm_round: usize = 0;
    while (licm_round < 3) : (licm_round += 1) {
        const licm_stats = try licm.run(gpa, &ssa_func, &ssa_cfg);
        if (!licm_stats.changedAny()) break;
        const scfg3 = try simplify_cfg.run(gpa, &ssa_func);
        if (scfg3.changedAny()) {
            try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
        }
        const gvn2 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        if (gvn2.changedAny()) {
            const scfg4 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg4.changedAny()) {
                try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            }
        }
        const range2 = try range.run(gpa, &ssa_func, &ssa_cfg);
        if (range2.changedAny()) {
            const scfg_r2 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg_r2.changedAny()) {
                try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
            }
            const gvn_r2 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            if (gvn_r2.changedAny()) {
                const scfg_g2 = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg_g2.changedAny()) {
                    try recomputeCfg(gpa, &ssa_func, &ssa_cfg);
                }
            }
        }
        if (licm_stats.loops_unswitched == 0 and licm_stats.diamonds_hoisted == 0 and !range2.changedAny()) break;
    }

    verify.verify(gpa, &ssa_func) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            logVerifyFailure(zcu, fqn, &ssa_func, err);
            @panic("ZestSSA verify failed after middle-end passes (spirv)");
        },
    };

    gpu_uniformity.verify(gpa, &ssa_func, &ssa_cfg) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.DivergentWorkgroupBarrier, error.DivergentSubgroupOp => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (spirv uniformity: {s}): {s}\n", .{ @errorName(err), fqn });
            }
            return null;
        },
    };

    if (trace_matched) {
        dumpTraceSsa(zcu, fqn, &ssa_func, &ssa_cfg);
    }

    // Compute the tightest push-constant root block span across reachable blocks in `u64`
    // so `alignForward` cannot overflow `u32` on near-max offsets.
    var push_const_end: u64 = 0;
    for (ssa_cfg.rpo) |bb| {
        for (ssa_func.blockConst(bb).insts.items) |iid| {
            const inst = ssa_func.instConst(iid);
            if (inst.op != .gpu_push_const) continue;
            const end = std.math.add(u64, inst.data.gpu_push_const, inst.ty.byteSize(ssa_target)) catch {
                if (trace_matched or print_stats) {
                    logLine(zcu, "ZEST_SSA fallback (spirv push_const overflow): {s}\n", .{fqn});
                }
                return null;
            };
            if (end > push_const_end) push_const_end = end;
        }
    }
    const push_const_aligned = std.mem.alignForward(u64, push_const_end, 4);
    if (push_const_aligned > std.math.maxInt(u32)) {
        if (trace_matched or print_stats) {
            logLine(zcu, "ZEST_SSA fallback (spirv push_const overflow): {s}\n", .{fqn});
        }
        return null;
    }
    const push_const_size: u32 = @intCast(push_const_aligned);

    // Uniformity was already verified directly above on the post-optimization CFG.
    var emit_why: ?[]const u8 = null;
    if (use_msl) {
        const res = msl.emit_msl.emitMslWithStats(gpa, &ssa_func, .{
            .workgroup_size = .{ wg.x, wg.y, wg.z },
            .push_const_size = push_const_size,
            .entry_name = entry_name,
            .check_uniformity = false,
            .why_out = if (trace_matched or print_stats) &emit_why else null,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Unsupported,
            error.InvalidPushConstantOffset,
            error.DivergentWorkgroupBarrier,
            error.DivergentSubgroupOp,
            => {
                if (trace_matched or print_stats) {
                    logLine(zcu, "ZEST_SSA fallback (emit_msl: {s} ({s})): {s}\n", .{ @errorName(err), emit_why orelse "other", fqn });
                }
                return null;
            },
        };
        defer gpa.free(res.sanitized_entry);

        if (print_stats or trace_matched) {
            logLine(zcu, "ZEST_SSA compiled (msl): {s} (blocks={d}, insts={d}, loops={d}, bytes={d}, vars={d}, smem={d}B, push={d}, wg={d}x{d}x{d})\n", .{
                fqn,
                res.blocks,
                ssa_func.insts.items.len,
                ssa_cfg.loops.len,
                res.msl.len,
                res.ssa_vars,
                res.shared_bytes,
                push_const_size,
                wg.x,
                wg.y,
                wg.z,
            });
        }

        return .{
            .id_bound = 1,
            .module = .empty,
            .nav_refs = &.{},
            .externs = &.{},
            .entry_points = &.{},
            .raw_spv = null,
            .raw_bytes = res.msl,
        };
    }

    if (use_ptx) {
        const res = ptx.emit_ptx.emitPtxWithStats(gpa, &ssa_func, .{
            .workgroup_size = .{ wg.x, wg.y, wg.z },
            .push_const_size = push_const_size,
            .entry_name = entry_name,
            .check_uniformity = false,
            .why_out = if (trace_matched or print_stats) &emit_why else null,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Unsupported,
            error.InvalidPushConstantOffset,
            error.DivergentWorkgroupBarrier,
            error.DivergentSubgroupOp,
            => {
                if (trace_matched or print_stats) {
                    logLine(zcu, "ZEST_SSA fallback (emit_ptx: {s} ({s})): {s}\n", .{ @errorName(err), emit_why orelse "other", fqn });
                }
                return null;
            },
        };

        if (print_stats or trace_matched) {
            logLine(zcu, "ZEST_SSA compiled (ptx): {s} (blocks={d}, insts={d}, loops={d}, bytes={d}, p={d}, r={d}, rd={d}, f={d}, fd={d}, smem={d}B({s}), push={d}, wg={d}x{d}x{d})\n", .{
                fqn,
                res.blocks,
                ssa_func.insts.items.len,
                ssa_cfg.loops.len,
                res.ptx.len,
                res.pred_regs,
                res.b32_regs,
                res.b64_regs,
                res.f32_regs,
                res.f64_regs,
                res.shared_bytes,
                @tagName(res.shared_mode),
                push_const_size,
                wg.x,
                wg.y,
                wg.z,
            });
        }

        return .{
            .id_bound = 1,
            .module = .empty,
            .nav_refs = &.{},
            .externs = &.{},
            .entry_points = &.{},
            .raw_spv = null,
            .raw_bytes = res.ptx,
        };
    }

    if (use_amdgcn) {
        const res = amdgcn.emit_amdgcn.emitHsacoWithStats(gpa, &ssa_func, .{
            .workgroup_size = .{ wg.x, wg.y, wg.z },
            .push_const_size = push_const_size,
            .entry_name = entry_name,
            .check_uniformity = false,
            .why_out = if (trace_matched or print_stats) &emit_why else null,
            .trace_waves = trace_amdgcn,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Unsupported,
            error.InvalidPushConstantOffset,
            error.OutOfRegisters,
            error.DivergentWorkgroupBarrier,
            error.DivergentSubgroupOp,
            => {
                if (trace_matched or print_stats) {
                    logLine(zcu, "ZEST_SSA fallback (emit_amdgcn: {s} ({s})): {s}\n", .{ @errorName(err), emit_why orelse "other", fqn });
                }
                return null;
            },
        };

        if (print_stats or trace_matched) {
            logLine(zcu, "ZEST_SSA compiled (amdgcn): {s} (blocks={d}, insts={d}, loops={d}, code={d}B, vgpr={d}, sgpr={d}, lds={d}B, push={d}, wg={d}x{d}x{d})\n", .{
                fqn,
                ssa_func.blocks.items.len,
                ssa_func.insts.items.len,
                ssa_cfg.loops.len,
                res.code_bytes,
                res.vgpr_count,
                res.sgpr_count,
                res.group_segment_size,
                push_const_size,
                wg.x,
                wg.y,
                wg.z,
            });
        }

        return .{
            .id_bound = 1,
            .module = .empty,
            .nav_refs = &.{},
            .externs = &.{},
            .entry_points = &.{},
            .raw_spv = null,
            .raw_bytes = res.hsaco,
        };
    }

    const spv_words = spirv.emit_spv.emit(gpa, &ssa_func, .{
        .workgroup_size = .{ wg.x, wg.y, wg.z },
        .push_const_size = push_const_size,
        .entry_name = entry_name,
        .check_uniformity = false,
        .why_out = if (trace_matched or print_stats) &emit_why else null,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported,
        error.InvalidPushConstantOffset,
        error.DivergentWorkgroupBarrier,
        error.DivergentSubgroupOp,
        => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (emit_spv: {s} ({s})): {s}\n", .{ @errorName(err), emit_why orelse "other", fqn });
            }
            return null;
        },
    };

    if (print_stats or trace_matched) {
        logLine(zcu, "ZEST_SSA compiled (spirv): {s} (blocks={d}, insts={d}, loops={d}, words={d}, push={d}, wg={d}x{d}x{d})\n", .{
            fqn,
            ssa_func.blocks.items.len,
            ssa_func.insts.items.len,
            ssa_cfg.loops.len,
            spv_words.len,
            push_const_size,
            wg.x,
            wg.y,
            wg.z,
        });
    }

    return .{
        .id_bound = 1,
        .module = .empty,
        .nav_refs = &.{},
        .externs = &.{},
        .entry_points = &.{},
        .raw_spv = spv_words,
    };
}

const StackBudgetMode = enum {
    off,
    /// `ZEST_STACK_BUDGET=1`: emit per-function lines AND end-of-compilation transitive graph report.
    verbose,
    /// `ZEST_STACK_BUDGET=summary`: emit only the sorted end-of-compilation transitive graph report.
    summary,
};

/// Parses `ZEST_STACK_BUDGET` from `environ_map` (`"1"` -> `.verbose`, `"summary"` -> `.summary`).
/// Returns `.off` for any other value or when unset, keeping default builds zero-overhead.
inline fn stackBudgetMode(environ_map: *const std.process.Environ.Map) StackBudgetMode {
    const v = environ_map.get("ZEST_STACK_BUDGET") orelse return .off;
    if (std.mem.eql(u8, v, "1")) return .verbose;
    if (std.mem.eql(u8, v, "summary")) return .summary;
    return .off;
}

/// Process-wide thread-safe registry mapping active `Compilation` pointers to lazily-allocated
/// `StackBudgetCollector` instances when `ZEST_STACK_BUDGET` is enabled.
///
/// Why: A single compiler process can run concurrent sub-compilations (`compiler_rt`, `zigc`,
/// `ubsan_rt`) with separate `InternPool.Nav.Index` namespaces. Keying entries by
/// `@intFromPtr(comp)` prevents cross-compilation `FnId` collisions and ensures flushing a
/// sub-compilation never wipes the parent's graph. Allocating each `Entry` from its own
/// `comp.gpa` and freeing it on flush/discard guarantees zero allocator leaks.
const BudgetRegistry = struct {
    const Entry = struct {
        comp_key: usize,
        gpa: Allocator,
        collector: stack_budget.StackBudgetCollector = .empty,
        next: ?*Entry = null,
    };

    mutex: std.Io.Mutex = .init,
    head: ?*Entry = null,

    fn record(
        self: *BudgetRegistry,
        comp: *const Compilation,
        fn_id: stack_budget.FnId,
        name: []const u8,
        summary: stack_budget.FnStackSummary,
    ) Allocator.Error!void {
        const key = @intFromPtr(comp);
        const gpa = comp.gpa;
        const io = comp.io;

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        var cur = self.head;
        while (cur) |e| : (cur = e.next) {
            if (e.comp_key == key) {
                try e.collector.recordSummary(io, e.gpa, fn_id, name, summary);
                return;
            }
        }

        const created = try gpa.create(Entry);
        created.* = .{
            .comp_key = key,
            .gpa = gpa,
            .collector = .empty,
            .next = self.head,
        };
        self.head = created;
        try created.collector.recordSummary(io, gpa, fn_id, name, summary);
    }

    fn take(self: *BudgetRegistry, comp: *const Compilation) ?*Entry {
        const key = @intFromPtr(comp);
        const io = comp.io;

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        var prev: ?*Entry = null;
        var cur = self.head;
        while (cur) |e| : (cur = e.next) {
            if (e.comp_key == key) {
                if (prev) |p| {
                    p.next = e.next;
                } else {
                    self.head = e.next;
                }
                e.next = null;
                return e;
            }
            prev = e;
        }
        return null;
    }
};

var budget_registry: BudgetRegistry = .{};

/// Resolves transitive call-graph stack budgets for all ZestSSA-compiled functions in `comp`,
/// emits sorted `ZEST_STACK_BUDGET_GRAPH:` summary lines to stderr, and frees the collector.
///
/// No-op with zero locking or allocation when `ZEST_STACK_BUDGET` is unset.
pub fn flushStackBudgetReport(comp: *const Compilation) void {
    if (stackBudgetMode(comp.environ_map) == .off) return;
    const entry = budget_registry.take(comp) orelse return;
    defer {
        entry.collector.deinit(entry.gpa);
        entry.gpa.destroy(entry);
    }
    if (entry.collector.count() == 0) return;

    var buf = std.Io.Writer.Allocating.init(entry.gpa);
    defer buf.deinit();
    entry.collector.writeReport(entry.gpa, &buf.writer, 4096, 4096) catch return;

    const io = comp.io;
    const stderr = io.lockStderr(&.{}, null) catch |err| switch (err) {
        error.Canceled => {
            io.recancel();
            return;
        },
    };
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    w.writeAll(buf.written()) catch return;
    w.flush() catch {};
}

/// Discards and frees any unflushed stack-budget entries recorded for `comp` (e.g. when
/// `Compilation.update` returns early due to errors or cache hit).
///
/// No-op with zero locking or allocation when `ZEST_STACK_BUDGET` is unset.
pub fn discardStackBudget(comp: *const Compilation) void {
    if (stackBudgetMode(comp.environ_map) == .off) return;
    const entry = budget_registry.take(comp) orelse return;
    entry.collector.deinit(entry.gpa);
    entry.gpa.destroy(entry);
}

fn logLine(zcu: *Zcu, comptime fmt: []const u8, args: anytype) void {
    const io = zcu.comp.io;
    const stderr = io.lockStderr(&.{}, null) catch |err| switch (err) {
        error.Canceled => {
            io.recancel();
            return;
        },
    };
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    w.print(fmt, args) catch return;
    w.flush() catch {};
}

fn dumpTraceSsa(zcu: *Zcu, fqn: []const u8, ssa_func: *const ir.Func, ssa_cfg: *const cfg.Cfg) void {
    const io = zcu.comp.io;
    const stderr = io.lockStderr(&.{}, null) catch |err| switch (err) {
        error.Canceled => {
            io.recancel();
            return;
        },
    };
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    w.print("=== ZEST_SSA {s} ===\n", .{fqn}) catch return;
    print.writeFunc(w, ssa_func, ssa_cfg) catch return;
    w.print("=== ZEST_SSA_END {s} ===\n", .{fqn}) catch return;
    w.flush() catch {};
}

fn logVerifyFailure(zcu: *Zcu, fqn: []const u8, ssa_func: *const ir.Func, err: anyerror) void {
    const io = zcu.comp.io;
    const stderr = io.lockStderr(&.{}, null) catch |err_lock| switch (err_lock) {
        error.Canceled => {
            io.recancel();
            return;
        },
    };
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    w.print("!!! ZEST_SSA VERIFY FAILED ({s}) on {s} !!!\n", .{ @errorName(err), fqn }) catch return;
    print.writeFunc(w, ssa_func, null) catch return;
    w.flush() catch {};
}

fn recordStackBudget(
    gpa: Allocator,
    zcu: *Zcu,
    comp: *Compilation,
    owner_nav: InternPool.Nav.Index,
    fqn: []const u8,
    ssa_func: *const ir.Func,
    total_stack_bytes: u32,
    budget_mode: StackBudgetMode,
) Allocator.Error!void {
    var summary = try stack_budget.summarizeFunc(gpa, ssa_func, total_stack_bytes);
    defer summary.deinit(gpa);
    if (budget_mode == .verbose) {
        logLine(zcu, "ZEST_STACK_BUDGET: {s} local_frame={d}B callees={d} indirect={}\n", .{
            fqn,
            summary.local_frame_bytes,
            summary.direct_callees.len,
            summary.has_indirect_call,
        });
    }
    const fn_id = stack_budget.FnId.fromIndex(@backingInt(owner_nav));
    try budget_registry.record(comp, fn_id, fqn, summary.asSummary());
}

/// Converts an `X86Mir` emitted by `ZestSSA` into a position-independent `CachedMirBlob`
/// with zeroed padding bytes and symbolic `SymPatch` entries for all Nav/UAV references.
/// Returns `null` if the MIR contains an unexpected non-ZestSSA payload so caching skips
/// cleanly without failing compilation.
fn x86MirToBlob(
    gpa: Allocator,
    mir: *const X86Mir,
    total_stack_bytes: u32,
    nav_table: *const func_cache.NavTable,
    uavs: []const ir.UavEntry,
) Allocator.Error!?func_cache.CachedMirBlob {
    if (mir.string_bytes.len != 0 or mir.locals.len != 0 or mir.frame_locs.len != 0 or mir.trace_origins.len != 0) {
        return null;
    }

    const inst_count = mir.instructions.len;
    const tags = try gpa.alloc(u8, inst_count);
    errdefer gpa.free(tags);
    const ops = try gpa.alloc(u8, inst_count);
    errdefer gpa.free(ops);
    const data = try gpa.alloc([func_cache.INST_DATA_WIRE_SIZE]u8, inst_count);
    errdefer gpa.free(data);
    const extra = try gpa.dupe(u32, mir.extra);
    errdefer gpa.free(extra);
    const table = try gpa.dupe(u32, mir.table);
    errdefer gpa.free(table);

    var patches: std.ArrayListUnmanaged(func_cache.SymPatch) = .empty;
    errdefer patches.deinit(gpa);

    const mir_tags = mir.instructions.items(.tag);
    const mir_ops = mir.instructions.items(.ops);
    const mir_data = mir.instructions.items(.data);

    // Each `asm*` helper in `emit_mir` appends a fresh `Mir.Memory` slice to `extra`, so
    // each instruction's `mem_extra_idx` is distinct and yields at most one `SymPatch`.
    for (0..inst_count) |i| {
        const tag = mir_tags[i];
        const op = mir_ops[i];
        const d = mir_data[i];
        tags[i] = @backingInt(tag);
        ops[i] = @backingInt(op);

        var wire: [func_cache.INST_DATA_WIRE_SIZE]u8 = @splat(0);
        var mem_extra_idx: ?u32 = null;

        switch (op) {
            .none, .pseudo_dbg_end_none, .pseudo_cfi_remember_state_none, .pseudo_cfi_restore_state_none => {
                wire[0] = @backingInt(d.none.fixes);
            },
            .inst, .pseudo_j_z_and_np_inst, .pseudo_j_nz_or_p_inst => {
                wire[0] = @backingInt(d.inst.fixes);
                std.mem.writeInt(u32, wire[4..8], d.inst.inst, .little);
            },
            .r, .pseudo_cfi_def_cfa_register_r, .pseudo_cfi_restore_r => {
                wire[0] = @backingInt(d.r.fixes);
                wire[1] = @backingInt(d.r.r1);
            },
            .rr, .pseudo_set_z_and_np_r, .pseudo_set_nz_or_p_r, .pseudo_probe_adjust_loop_rr => {
                wire[0] = @backingInt(d.rr.fixes);
                wire[1] = @backingInt(d.rr.r1);
                wire[2] = @backingInt(d.rr.r2);
            },
            .rrr => {
                wire[0] = @backingInt(d.rrr.fixes);
                wire[1] = @backingInt(d.rrr.r1);
                wire[2] = @backingInt(d.rrr.r2);
                wire[3] = @backingInt(d.rrr.r3);
            },
            .rrrr => {
                wire[0] = @backingInt(d.rrrr.fixes);
                wire[1] = @backingInt(d.rrrr.r1);
                wire[2] = @backingInt(d.rrrr.r2);
                wire[3] = @backingInt(d.rrrr.r3);
                wire[4] = @backingInt(d.rrrr.r4);
            },
            .rrri => {
                wire[0] = @backingInt(d.rrri.fixes);
                wire[1] = @backingInt(d.rrri.r1);
                wire[2] = @backingInt(d.rrri.r2);
                wire[3] = @backingInt(d.rrri.r3);
                wire[4] = d.rrri.i;
            },
            .rri_u, .rri_s, .pseudo_probe_adjust_setup_rri_s => {
                wire[0] = @backingInt(d.rri.fixes);
                wire[1] = @backingInt(d.rri.r1);
                wire[2] = @backingInt(d.rri.r2);
                std.mem.writeInt(u32, wire[4..8], d.rri.i, .little);
            },
            .ri_s, .ri_u, .pseudo_cfi_rel_offset_ri_s, .pseudo_probe_adjust_unrolled_ri_s => {
                wire[0] = @backingInt(d.ri.fixes);
                wire[1] = @backingInt(d.ri.r1);
                std.mem.writeInt(u32, wire[4..8], d.ri.i, .little);
            },
            .pseudo_cfi_adjust_cfa_offset_i_s => {
                wire[0] = @backingInt(d.i.fixes);
                std.mem.writeInt(u32, wire[4..8], d.i.i, .little);
            },
            .ri_64 => {
                // `.ri_64` uses the `.ri` union payload (`d.ri.i` indexes `Mir.Imm64` in `extra`),
                // matching `Mir.Inst.Ops.ri_64` and `src/codegen/x86_64/Lower.zig`.
                wire[0] = @backingInt(d.ri.fixes);
                wire[1] = @backingInt(d.ri.r1);
                std.mem.writeInt(u32, wire[4..8], d.ri.i, .little);
            },
            .rm, .mr => {
                wire[0] = @backingInt(d.rx.fixes);
                wire[1] = @backingInt(d.rx.r1);
                std.mem.writeInt(u32, wire[4..8], d.rx.payload, .little);
                mem_extra_idx = d.rx.payload;
            },
            .rmi_s, .rmi_u => {
                wire[0] = @backingInt(d.rx.fixes);
                wire[1] = @backingInt(d.rx.r1);
                std.mem.writeInt(u32, wire[4..8], d.rx.payload, .little);
                mem_extra_idx = d.rx.payload + 1;
            },
            .rrm => {
                wire[0] = @backingInt(d.rrx.fixes);
                wire[1] = @backingInt(d.rrx.r1);
                wire[2] = @backingInt(d.rrx.r2);
                std.mem.writeInt(u32, wire[4..8], d.rrx.payload, .little);
                mem_extra_idx = d.rrx.payload;
            },
            .m => {
                wire[0] = @backingInt(d.x.fixes);
                std.mem.writeInt(u32, wire[4..8], d.x.payload, .little);
                mem_extra_idx = d.x.payload;
            },
            .mi_s, .mi_u => {
                wire[0] = @backingInt(d.x.fixes);
                std.mem.writeInt(u32, wire[4..8], d.x.payload, .little);
                mem_extra_idx = d.x.payload + 1;
            },
            .nav => {
                const raw_nav_id: u32 = @backingInt(d.nav.index);
                const local_idx = nav_table.lookupLocal(raw_nav_id) orelse {
                    patches.deinit(gpa);
                    freeTempMirBlob(gpa, tags, ops, data, extra, table);
                    return null;
                };
                try patches.append(gpa, .{
                    .kind = .inst_nav,
                    .site_index = @intCast(i),
                    .sym_index = local_idx,
                });
                // wire[0..4] stays 0; wire[4..8] carries signed offset.
                std.mem.writeInt(u32, wire[4..8], @bitCast(d.nav.off), .little);
            },
            else => {
                patches.deinit(gpa);
                freeTempMirBlob(gpa, tags, ops, data, extra, table);
                return null;
            },
        }
        data[i] = wire;

        if (mem_extra_idx) |mx| {
            if (@as(u64, mx) + 3 >= extra.len) {
                patches.deinit(gpa);
                freeTempMirBlob(gpa, tags, ops, data, extra, table);
                return null;
            }
            var info: X86Mir.Memory.Info = @bitCast(extra[mx]);
            // Clear the 13-bit undefined padding field for deterministic wire bytes.
            info._ = 0;
            extra[mx] = @bitCast(info);
            switch (info.base) {
                .none, .table, .rip_table => {
                    extra[mx + 1] = 0;
                    if (info.mod == .rm) extra[mx + 3] = 0;
                },
                .reg, .frame, .rip_inst => {
                    if (info.mod == .rm) extra[mx + 3] = 0;
                },
                .nav => {
                    const raw_nav_id = extra[mx + 1];
                    const local_idx = nav_table.lookupLocal(raw_nav_id) orelse {
                        patches.deinit(gpa);
                        freeTempMirBlob(gpa, tags, ops, data, extra, table);
                        return null;
                    };
                    try patches.append(gpa, .{
                        .kind = .extra_mem_nav,
                        .site_index = mx,
                        .sym_index = local_idx,
                    });
                    extra[mx + 1] = 0;
                    if (info.mod == .rm) extra[mx + 3] = 0;
                },
                .uav => {
                    const uav_val = extra[mx + 1];
                    const uav_orig_ty = extra[mx + 3];
                    const uav_idx: u32 = find_uav: {
                        for (uavs, 0..) |u, idx| {
                            if (u.val == uav_val and u.orig_ty == uav_orig_ty) break :find_uav @intCast(idx);
                        }
                        patches.deinit(gpa);
                        freeTempMirBlob(gpa, tags, ops, data, extra, table);
                        return null;
                    };
                    try patches.append(gpa, .{
                        .kind = .extra_mem_uav,
                        .site_index = mx,
                        .sym_index = uav_idx,
                    });
                    extra[mx + 1] = 0;
                    extra[mx + 3] = 0;
                },
                .lazy_sym, .extern_func => {
                    patches.deinit(gpa);
                    freeTempMirBlob(gpa, tags, ops, data, extra, table);
                    return null;
                },
            }
        }
    }

    const patches_owned = try patches.toOwnedSlice(gpa);
    return .{
        .total_stack_bytes = total_stack_bytes,
        .tags = tags,
        .ops = ops,
        .data = data,
        .extra = extra,
        .table = table,
        .patches = patches_owned,
    };
}

/// Reconstructs an owned `X86Mir` from a validated `CachedMirBlob`, re-materializing all
/// symbolic Nav and UAV references using the current compilation's `nav_table` and `uavs`.
/// Validates every enum value, jump target, `extra` payload bound, and patch target/coverage;
/// returns `null` (with zero leaks) on any violation.
fn blobToX86Mir(
    gpa: Allocator,
    blob: *const func_cache.CachedMirBlob,
    nav_table: *const func_cache.NavTable,
    uavs: []const ir.UavEntry,
) Allocator.Error!?X86Mir {
    const inst_count = blob.tags.len;
    const max_tag = @typeInfo(X86Mir.Inst.Tag).@"enum".field_names.len;
    const max_ops = @typeInfo(X86Mir.Inst.Ops).@"enum".field_names.len;

    var insts: std.MultiArrayList(X86Mir.Inst) = .empty;
    errdefer insts.deinit(gpa);
    try insts.ensureTotalCapacity(gpa, inst_count);

    var expected_nav_insts: usize = 0;
    var expected_mem_navs: usize = 0;
    var expected_mem_uavs: usize = 0;

    for (0..inst_count) |i| {
        const raw_tag = blob.tags[i];
        const raw_op = blob.ops[i];
        if (raw_tag >= max_tag or raw_op >= max_ops) {
            insts.deinit(gpa);
            return null;
        }
        const tag: X86Mir.Inst.Tag = @fromBackingInt(@intCast(raw_tag));
        const op: X86Mir.Inst.Ops = @fromBackingInt(@intCast(raw_op));
        const d = decodeInstData(op, &blob.data[i]) orelse {
            insts.deinit(gpa);
            return null;
        };

        // Validate intra-function jump targets and `extra` payload bounds so corrupt
        // blobs can never trigger OOB accesses in `Emit.zig`.
        var mem_extra_idx: ?u32 = null;
        switch (op) {
            .inst, .pseudo_j_z_and_np_inst, .pseudo_j_nz_or_p_inst => {
                if (d.inst.inst >= inst_count) {
                    insts.deinit(gpa);
                    return null;
                }
            },
            .ri_64 => {
                // `Mir.Imm64` spans two `u32` words (`d.ri.i` and `d.ri.i + 1`) in `extra`.
                if (@as(u64, d.ri.i) + 1 >= blob.extra.len) {
                    insts.deinit(gpa);
                    return null;
                }
            },
            .rm, .mr => {
                if (@as(u64, d.rx.payload) + 3 >= blob.extra.len) {
                    insts.deinit(gpa);
                    return null;
                }
                mem_extra_idx = d.rx.payload;
            },
            .rrm => {
                if (@as(u64, d.rrx.payload) + 3 >= blob.extra.len) {
                    insts.deinit(gpa);
                    return null;
                }
                mem_extra_idx = d.rrx.payload;
            },
            .m => {
                if (@as(u64, d.x.payload) + 3 >= blob.extra.len) {
                    insts.deinit(gpa);
                    return null;
                }
                mem_extra_idx = d.x.payload;
            },
            .rmi_s, .rmi_u => {
                if (@as(u64, d.rx.payload) + 4 >= blob.extra.len) {
                    insts.deinit(gpa);
                    return null;
                }
                mem_extra_idx = d.rx.payload + 1;
            },
            .mi_s, .mi_u => {
                if (@as(u64, d.x.payload) + 4 >= blob.extra.len) {
                    insts.deinit(gpa);
                    return null;
                }
                mem_extra_idx = d.x.payload + 1;
            },
            .nav => {
                expected_nav_insts += 1;
            },
            else => {},
        }

        if (mem_extra_idx) |mx| {
            const info: X86Mir.Memory.Info = @bitCast(blob.extra[mx]);
            switch (info.base) {
                .nav => expected_mem_navs += 1,
                .uav => expected_mem_uavs += 1,
                .none, .table, .rip_table, .reg, .frame, .rip_inst => {},
                .lazy_sym, .extern_func => {
                    insts.deinit(gpa);
                    return null;
                },
            }
        }

        insts.appendAssumeCapacity(.{
            .tag = tag,
            .ops = op,
            .data = d,
        });
    }

    const extra = try gpa.dupe(u32, blob.extra);
    errdefer gpa.free(extra);
    const table = try gpa.dupe(X86Mir.Inst.Index, blob.table);
    errdefer gpa.free(table);

    // Track patched sites so every `.nav` inst and `.nav`/`.uav` memory operand is
    // patched exactly once, and no patch can corrupt an unrelated untagged union arm.
    var patched_insts = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer patched_insts.deinit(gpa);
    var patched_extra = try std.DynamicBitSetUnmanaged.initEmpty(gpa, extra.len);
    defer patched_extra.deinit(gpa);

    var patched_nav_insts: usize = 0;
    var patched_mem_navs: usize = 0;
    var patched_mem_uavs: usize = 0;

    const inst_ops = insts.items(.ops);
    const inst_data = insts.items(.data);
    for (blob.patches) |p| {
        switch (p.kind) {
            .inst_nav => {
                if (p.site_index >= inst_count or
                    p.sym_index >= nav_table.raw_navs.items.len or
                    inst_ops[p.site_index] != .nav or
                    patched_insts.isSet(p.site_index))
                {
                    gpa.free(table);
                    gpa.free(extra);
                    insts.deinit(gpa);
                    return null;
                }
                patched_insts.set(p.site_index);
                inst_data[p.site_index].nav.index = @fromBackingInt(nav_table.raw_navs.items[p.sym_index]);
                patched_nav_insts += 1;
            },
            .extra_mem_nav => {
                if (@as(u64, p.site_index) + 3 >= extra.len or
                    p.sym_index >= nav_table.raw_navs.items.len or
                    patched_extra.isSet(p.site_index))
                {
                    gpa.free(table);
                    gpa.free(extra);
                    insts.deinit(gpa);
                    return null;
                }
                const info: X86Mir.Memory.Info = @bitCast(extra[p.site_index]);
                if (info.base != .nav) {
                    gpa.free(table);
                    gpa.free(extra);
                    insts.deinit(gpa);
                    return null;
                }
                patched_extra.set(p.site_index);
                extra[p.site_index + 1] = nav_table.raw_navs.items[p.sym_index];
                patched_mem_navs += 1;
            },
            .extra_mem_uav => {
                if (@as(u64, p.site_index) + 3 >= extra.len or
                    p.sym_index >= uavs.len or
                    patched_extra.isSet(p.site_index))
                {
                    gpa.free(table);
                    gpa.free(extra);
                    insts.deinit(gpa);
                    return null;
                }
                const info: X86Mir.Memory.Info = @bitCast(extra[p.site_index]);
                if (info.base != .uav) {
                    gpa.free(table);
                    gpa.free(extra);
                    insts.deinit(gpa);
                    return null;
                }
                patched_extra.set(p.site_index);
                const u = uavs[p.sym_index];
                extra[p.site_index + 1] = u.val;
                extra[p.site_index + 3] = u.orig_ty;
                patched_mem_uavs += 1;
            },
        }
    }

    if (patched_nav_insts != expected_nav_insts or
        patched_mem_navs != expected_mem_navs or
        patched_mem_uavs != expected_mem_uavs)
    {
        gpa.free(table);
        gpa.free(extra);
        insts.deinit(gpa);
        return null;
    }

    return .{
        .instructions = insts.toOwnedSlice(),
        .extra = extra,
        .string_bytes = &.{},
        .locals = &.{},
        .table = table,
        .table_rel32 = table.len > 0,
        .frame_locs = .empty,
    };
}

/// Comptime BLAKE3 digest over `AArch64Mir` struct/reloc schemas and instruction word
/// size, distinct from `x86_mir_schema_hash` so x86_64 and AArch64 cache keys can never collide.
const a64_mir_schema_hash: [32]u8 = computeA64MirSchemaHash();

fn computeA64MirSchemaHash() [32]u8 {
    @setEvalBranchQuota(1_000_000);
    var h = std.crypto.hash.Blake3.init(.{});
    h.update("ZESTSA64_MIR_SCHEMA_V1");
    var inst_sz_b: [4]u8 = undefined;
    std.mem.writeInt(u32, &inst_sz_b, @intCast(AArch64Instruction.size), .little);
    h.update(&inst_sz_b);
    inline for (.{
        AArch64Mir,
        AArch64Mir.Reloc,
        AArch64Mir.Reloc.Nav,
        AArch64Mir.Reloc.Uav,
        AArch64Mir.Reloc.Lazy,
        AArch64Mir.Reloc.Global,
        AArch64Mir.Reloc.Literal,
    }) |S| {
        const si = @typeInfo(S).@"struct";
        var flen_b: [4]u8 = undefined;
        std.mem.writeInt(u32, &flen_b, @intCast(si.field_names.len), .little);
        h.update(&flen_b);
        inline for (si.field_names, si.field_types) |fname, FType| {
            var nlen_b: [4]u8 = undefined;
            std.mem.writeInt(u32, &nlen_b, @intCast(fname.len), .little);
            h.update(&nlen_b);
            h.update(fname);
            var sz_b: [4]u8 = undefined;
            std.mem.writeInt(u32, &sz_b, @intCast(@sizeOf(FType)), .little);
            h.update(&sz_b);
        }
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Converts an `AArch64Mir` emitted by `ZestSSA` into a position-independent
/// `CachedA64MirBlob` with dense local symbol indices (never raw `InternPool` IDs or
/// host pointers). Returns `null` cleanly (with zero leaks) if any relocation references
/// an unmapped symbol or exceeds `u32` wire bounds.
fn a64MirToBlob(
    gpa: Allocator,
    mir: *const AArch64Mir,
    total_stack_bytes: u32,
    nav_table: *const func_cache.NavTable,
    uavs: []const ir.UavEntry,
    lazy_syms: []const ir.LazySymEntry,
    extern_syms: []const [:0]const u8,
) Allocator.Error!?func_cache.CachedA64MirBlob {
    const body_len = mir.body.len;
    const pro_len = mir.prologue.len;
    const epi_len = mir.epilogue.len;
    if (body_len > std.math.maxInt(u32) or pro_len > std.math.maxInt(u32) or epi_len > std.math.maxInt(u32)) {
        return null;
    }
    const total_words = std.math.add(usize, body_len, std.math.add(usize, pro_len, epi_len) catch return null) catch return null;

    var ok = false;
    const words = try gpa.alloc(u32, total_words);
    defer if (!ok) gpa.free(words);
    for (mir.body, 0..) |inst, i| {
        words[i] = @bitCast(inst);
    }
    for (mir.prologue, 0..) |inst, i| {
        words[body_len + i] = @bitCast(inst);
    }
    for (mir.epilogue, 0..) |inst, i| {
        words[body_len + pro_len + i] = @bitCast(inst);
    }

    const literals = try gpa.dupe(u32, mir.literals);
    defer if (!ok) gpa.free(literals);

    const literal_relocs = try gpa.alloc(u32, mir.literal_relocs.len);
    defer if (!ok) gpa.free(literal_relocs);
    for (mir.literal_relocs, 0..) |lr, i| {
        if (lr.label >= body_len) return null;
        literal_relocs[i] = lr.label;
    }

    const nav_relocs = try gpa.alloc(func_cache.A64Reloc, mir.nav_relocs.len);
    defer if (!ok) gpa.free(nav_relocs);
    for (mir.nav_relocs, 0..) |nr, i| {
        if (nr.reloc.label >= body_len) return null;
        const local_idx = nav_table.lookupLocal(@backingInt(nr.nav)) orelse return null;
        nav_relocs[i] = .{
            .label = nr.reloc.label,
            .sym_index = local_idx,
            .addend = nr.reloc.addend,
        };
    }

    const uav_relocs = try gpa.alloc(func_cache.A64Reloc, mir.uav_relocs.len);
    defer if (!ok) gpa.free(uav_relocs);
    for (mir.uav_relocs, 0..) |ur, i| {
        if (ur.reloc.label >= body_len) return null;
        const uav_val: u32 = @backingInt(ur.uav.val);
        const uav_ty: u32 = @backingInt(ur.uav.orig_ty);
        const uav_idx: u32 = find_uav: {
            for (uavs, 0..) |u, idx| {
                if (u.val == uav_val and u.orig_ty == uav_ty) break :find_uav @intCast(idx);
            }
            return null;
        };
        uav_relocs[i] = .{
            .label = ur.reloc.label,
            .sym_index = uav_idx,
            .addend = ur.reloc.addend,
        };
    }

    const lazy_relocs = try gpa.alloc(func_cache.A64Reloc, mir.lazy_relocs.len);
    defer if (!ok) gpa.free(lazy_relocs);
    for (mir.lazy_relocs, 0..) |lr, i| {
        if (lr.reloc.label >= body_len) return null;
        const lr_kind: u8 = switch (lr.symbol.kind) {
            .code => 0,
            .const_data => 1,
        };
        const lr_ty: u32 = @backingInt(lr.symbol.ty);
        const lazy_idx: u32 = find_lazy: {
            for (lazy_syms, 0..) |ls, idx| {
                if (ls.kind == lr_kind and ls.ty == lr_ty) break :find_lazy @intCast(idx);
            }
            return null;
        };
        lazy_relocs[i] = .{
            .label = lr.reloc.label,
            .sym_index = lazy_idx,
            .addend = lr.reloc.addend,
        };
    }

    const global_relocs = try gpa.alloc(func_cache.A64Reloc, mir.global_relocs.len);
    defer if (!ok) gpa.free(global_relocs);
    for (mir.global_relocs, 0..) |gr, i| {
        if (gr.reloc.label >= body_len) return null;
        const gr_name = std.mem.span(gr.name);
        const ext_idx: u32 = find_ext: {
            for (extern_syms, 0..) |es, idx| {
                if (es.ptr == gr.name or std.mem.eql(u8, es, gr_name)) break :find_ext @intCast(idx);
            }
            return null;
        };
        global_relocs[i] = .{
            .label = gr.reloc.label,
            .sym_index = ext_idx,
            .addend = gr.reloc.addend,
        };
    }

    ok = true;
    return .{
        .total_stack_bytes = total_stack_bytes,
        .body_len = @intCast(body_len),
        .pro_len = @intCast(pro_len),
        .epi_len = @intCast(epi_len),
        .words = words,
        .literals = literals,
        .literal_relocs = literal_relocs,
        .nav_relocs = nav_relocs,
        .uav_relocs = uav_relocs,
        .lazy_relocs = lazy_relocs,
        .global_relocs = global_relocs,
    };
}

/// Reconstructs an owned `AArch64Mir` from a validated `CachedA64MirBlob`, re-materializing
/// all symbolic Nav, UAV, LazySymbol, and extern-symbol references from the current
/// compilation's tables. Validates every slice and index bound upfront before allocating
/// so malformed inputs return `null` with zero leaks.
fn blobToA64Mir(
    gpa: Allocator,
    blob: *const func_cache.CachedA64MirBlob,
    nav_table: *const func_cache.NavTable,
    uavs: []const ir.UavEntry,
    lazy_syms: []const ir.LazySymEntry,
    extern_syms: []const [:0]const u8,
) Allocator.Error!?AArch64Mir {
    const body_len: usize = blob.body_len;
    const pro_len: usize = blob.pro_len;
    const epi_len: usize = blob.epi_len;
    const total = std.math.add(usize, body_len, std.math.add(usize, pro_len, epi_len) catch return null) catch return null;
    if (total != blob.words.len) return null;

    // Validate every relocation index and symbol bound before allocating any output memory.
    for (blob.literal_relocs) |lbl| {
        if (lbl >= body_len) return null;
    }
    for (blob.nav_relocs) |r| {
        if (r.label >= body_len or r.sym_index >= nav_table.raw_navs.items.len) return null;
    }
    for (blob.uav_relocs) |r| {
        if (r.label >= body_len or r.sym_index >= uavs.len) return null;
    }
    for (blob.lazy_relocs) |r| {
        if (r.label >= body_len or r.sym_index >= lazy_syms.len) return null;
        if (lazy_syms[r.sym_index].kind > 1) return null;
    }
    for (blob.global_relocs) |r| {
        if (r.label >= body_len or r.sym_index >= extern_syms.len) return null;
    }

    const buf = try gpa.alloc(AArch64Instruction, total);
    errdefer gpa.free(buf);
    for (blob.words, 0..) |w, i| {
        buf[i] = @bitCast(w);
    }

    const literals = try gpa.dupe(u32, blob.literals);
    errdefer gpa.free(literals);

    const literal_relocs = try gpa.alloc(AArch64Mir.Reloc.Literal, blob.literal_relocs.len);
    errdefer gpa.free(literal_relocs);
    for (blob.literal_relocs, 0..) |lbl, i| {
        literal_relocs[i] = .{ .label = lbl };
    }

    const nav_relocs = try gpa.alloc(AArch64Mir.Reloc.Nav, blob.nav_relocs.len);
    errdefer gpa.free(nav_relocs);
    for (blob.nav_relocs, 0..) |r, i| {
        nav_relocs[i] = .{
            .nav = @fromBackingInt(nav_table.raw_navs.items[r.sym_index]),
            .reloc = .{ .label = r.label, .addend = r.addend },
        };
    }

    const uav_relocs = try gpa.alloc(AArch64Mir.Reloc.Uav, blob.uav_relocs.len);
    errdefer gpa.free(uav_relocs);
    for (blob.uav_relocs, 0..) |r, i| {
        const u = uavs[r.sym_index];
        uav_relocs[i] = .{
            .uav = .{
                .val = @fromBackingInt(u.val),
                .orig_ty = @fromBackingInt(u.orig_ty),
            },
            .reloc = .{ .label = r.label, .addend = r.addend },
        };
    }

    const lazy_relocs = try gpa.alloc(AArch64Mir.Reloc.Lazy, blob.lazy_relocs.len);
    errdefer gpa.free(lazy_relocs);
    for (blob.lazy_relocs, 0..) |r, i| {
        const entry = lazy_syms[r.sym_index];
        lazy_relocs[i] = .{
            .symbol = .{
                .kind = if (entry.kind == 0) .code else .const_data,
                .ty = @fromBackingInt(entry.ty),
            },
            .reloc = .{ .label = r.label, .addend = r.addend },
        };
    }

    const global_relocs = try gpa.alloc(AArch64Mir.Reloc.Global, blob.global_relocs.len);
    errdefer gpa.free(global_relocs);
    for (blob.global_relocs, 0..) |r, i| {
        global_relocs[i] = .{
            .name = extern_syms[r.sym_index].ptr,
            .reloc = .{ .label = r.label, .addend = r.addend },
        };
    }

    return .{
        .body = buf[0..body_len],
        .prologue = buf[body_len .. body_len + pro_len],
        .epilogue = buf[body_len + pro_len .. total],
        .literals = literals,
        .nav_relocs = nav_relocs,
        .uav_relocs = uav_relocs,
        .lazy_relocs = lazy_relocs,
        .global_relocs = global_relocs,
        .literal_relocs = literal_relocs,
    };
}

/// Comptime BLAKE3 digest over `X86Mir` enum/struct schemas (`Tag`, `Ops`, `Fixes`,
/// `Register`, and `Memory.Info`). Included in every cache key so any enum renumbering
/// or layout change automatically invalidates stale disk entries.
const x86_mir_schema_hash: [32]u8 = computeX86MirSchemaHash();

fn computeX86MirSchemaHash() [32]u8 {
    @setEvalBranchQuota(1_000_000);
    var h = std.crypto.hash.Blake3.init(.{});
    inline for (.{ X86Mir.Inst.Tag, X86Mir.Inst.Ops, X86Mir.Inst.Fixes, X86Bits.Register }) |E| {
        const ei = @typeInfo(E).@"enum";
        var len_b: [4]u8 = undefined;
        std.mem.writeInt(u32, &len_b, @intCast(ei.field_names.len), .little);
        h.update(&len_b);
        for (ei.field_names, ei.field_values) |name, val| {
            var nlen_b: [4]u8 = undefined;
            std.mem.writeInt(u32, &nlen_b, @intCast(name.len), .little);
            h.update(&nlen_b);
            h.update(name);
            var val_b: [8]u8 = undefined;
            std.mem.writeInt(i64, &val_b, @intCast(val), .little);
            h.update(&val_b);
        }
    }
    const mi = @typeInfo(X86Mir.Memory.Info).@"struct";
    var mlen_b: [4]u8 = undefined;
    std.mem.writeInt(u32, &mlen_b, @intCast(mi.field_names.len), .little);
    h.update(&mlen_b);
    inline for (mi.field_names, mi.field_types) |fname, FType| {
        var flen_b: [4]u8 = undefined;
        std.mem.writeInt(u32, &flen_b, @intCast(fname.len), .little);
        h.update(&flen_b);
        h.update(fname);
        var bit_off_b: [4]u8 = undefined;
        std.mem.writeInt(u32, &bit_off_b, @intCast(@bitOffsetOf(X86Mir.Memory.Info, fname)), .little);
        h.update(&bit_off_b);
        var bit_sz_b: [4]u8 = undefined;
        std.mem.writeInt(u32, &bit_sz_b, @intCast(@bitSizeOf(FType)), .little);
        h.update(&bit_sz_b);
        if (@typeInfo(FType) == .@"enum") {
            const fei = @typeInfo(FType).@"enum";
            for (fei.field_names, fei.field_values) |ename, eval| {
                h.update(ename);
                var ev_b: [8]u8 = undefined;
                std.mem.writeInt(i64, &ev_b, @intCast(eval), .little);
                h.update(&ev_b);
            }
        }
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn decodeFixes(b: u8) ?X86Mir.Inst.Fixes {
    if (b >= @typeInfo(X86Mir.Inst.Fixes).@"enum".field_names.len) return null;
    return @fromBackingInt(@intCast(b));
}

fn decodeReg(b: u8) ?X86Bits.Register {
    if (b >= @typeInfo(X86Bits.Register).@"enum".field_names.len) return null;
    return @fromBackingInt(@intCast(b));
}

fn decodeInstData(op: X86Mir.Inst.Ops, wire: *const [func_cache.INST_DATA_WIRE_SIZE]u8) ?X86Mir.Inst.Data {
    return switch (op) {
        .none, .pseudo_dbg_end_none, .pseudo_cfi_remember_state_none, .pseudo_cfi_restore_state_none => .{ .none = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
        } },
        .inst, .pseudo_j_z_and_np_inst, .pseudo_j_nz_or_p_inst => .{ .inst = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .inst = std.mem.readInt(u32, wire[4..8], .little),
        } },
        .r, .pseudo_cfi_def_cfa_register_r, .pseudo_cfi_restore_r => .{ .r = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .r1 = decodeReg(wire[1]) orelse return null,
        } },
        .rr, .pseudo_set_z_and_np_r, .pseudo_set_nz_or_p_r, .pseudo_probe_adjust_loop_rr => .{ .rr = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .r1 = decodeReg(wire[1]) orelse return null,
            .r2 = decodeReg(wire[2]) orelse return null,
        } },
        .rrr => .{ .rrr = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .r1 = decodeReg(wire[1]) orelse return null,
            .r2 = decodeReg(wire[2]) orelse return null,
            .r3 = decodeReg(wire[3]) orelse return null,
        } },
        .rrrr => .{ .rrrr = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .r1 = decodeReg(wire[1]) orelse return null,
            .r2 = decodeReg(wire[2]) orelse return null,
            .r3 = decodeReg(wire[3]) orelse return null,
            .r4 = decodeReg(wire[4]) orelse return null,
        } },
        .rrri => .{ .rrri = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .r1 = decodeReg(wire[1]) orelse return null,
            .r2 = decodeReg(wire[2]) orelse return null,
            .r3 = decodeReg(wire[3]) orelse return null,
            .i = wire[4],
        } },
        .rri_u, .rri_s, .pseudo_probe_adjust_setup_rri_s => .{ .rri = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .r1 = decodeReg(wire[1]) orelse return null,
            .r2 = decodeReg(wire[2]) orelse return null,
            .i = std.mem.readInt(u32, wire[4..8], .little),
        } },
        .ri_s, .ri_u, .ri_64, .pseudo_cfi_rel_offset_ri_s, .pseudo_probe_adjust_unrolled_ri_s => .{ .ri = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .r1 = decodeReg(wire[1]) orelse return null,
            .i = std.mem.readInt(u32, wire[4..8], .little),
        } },
        .pseudo_cfi_adjust_cfa_offset_i_s => .{ .i = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .i = std.mem.readInt(u32, wire[4..8], .little),
        } },
        .rm, .mr, .rmi_s, .rmi_u => .{ .rx = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .r1 = decodeReg(wire[1]) orelse return null,
            .payload = std.mem.readInt(u32, wire[4..8], .little),
        } },
        .rrm => .{ .rrx = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .r1 = decodeReg(wire[1]) orelse return null,
            .r2 = decodeReg(wire[2]) orelse return null,
            .payload = std.mem.readInt(u32, wire[4..8], .little),
        } },
        .m, .mi_s, .mi_u => .{ .x = .{
            .fixes = decodeFixes(wire[0]) orelse return null,
            .payload = std.mem.readInt(u32, wire[4..8], .little),
        } },
        .nav => .{ .nav = .{
            .index = @fromBackingInt(0),
            .off = @bitCast(std.mem.readInt(u32, wire[4..8], .little)),
        } },
        else => null,
    };
}

fn freeTempMirBlob(
    gpa: Allocator,
    tags: []u8,
    ops: []u8,
    data: [][func_cache.INST_DATA_WIRE_SIZE]u8,
    extra: []u32,
    table: []u32,
) void {
    gpa.free(tags);
    gpa.free(ops);
    gpa.free(data);
    gpa.free(extra);
    gpa.free(table);
}

test "func_cache: x86MirToBlob -> serialize -> deserialize -> blobToX86Mir round-trip & malformed rejection" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // Build a synthetic X86Mir containing a `.nav` call, a `.rm` nav memory operand,
    // a `.rm` uav memory operand, a `.j` intra-function jump, and a `.ret`.
    var insts: std.MultiArrayList(X86Mir.Inst) = .empty;
    defer insts.deinit(gpa);
    var extra_list: std.ArrayListUnmanaged(u32) = .empty;
    defer extra_list.deinit(gpa);

    const nav_mem_idx: u32 = @intCast(extra_list.items.len);
    const nav_mem = X86Mir.Memory.encode(.{
        .base = .{ .nav = @fromBackingInt(100) },
        .mod = .{ .rm = .{ .size = .qword } },
    });
    try extra_list.appendSlice(gpa, &.{ @bitCast(nav_mem.info), nav_mem.base, nav_mem.off, nav_mem.extra });

    const uav_mem_idx: u32 = @intCast(extra_list.items.len);
    const uav_mem = X86Mir.Memory.encode(.{
        .base = .{ .uav = .{ .val = @fromBackingInt(500), .orig_ty = @fromBackingInt(600) } },
        .mod = .{ .rm = .{ .size = .qword } },
    });
    try extra_list.appendSlice(gpa, &.{ @bitCast(uav_mem.info), uav_mem.base, uav_mem.off, uav_mem.extra });

    try insts.append(gpa, .{ .tag = .lea, .ops = .rm, .data = .{ .rx = .{ .r1 = .rax, .payload = nav_mem_idx } } });
    try insts.append(gpa, .{ .tag = .lea, .ops = .rm, .data = .{ .rx = .{ .r1 = .rcx, .payload = uav_mem_idx } } });
    try insts.append(gpa, .{ .tag = .call, .ops = .nav, .data = .{ .nav = .{ .index = @fromBackingInt(200), .off = 0 } } });
    try insts.append(gpa, .{ .tag = .j, .ops = .inst, .data = .{ .inst = .{ .fixes = ._mp, .inst = 4 } } });
    try insts.append(gpa, .{ .tag = .ret, .ops = .none, .data = .{ .none = .{} } });

    const orig_mir: X86Mir = .{
        .instructions = insts.slice(),
        .extra = extra_list.items,
        .string_bytes = &.{},
        .locals = &.{},
        .table = &.{ 0, 4 },
        .frame_locs = .empty,
    };

    var nav_table1: func_cache.NavTable = .{};
    defer nav_table1.deinit(gpa);
    _ = try nav_table1.intern(gpa, 100);
    _ = try nav_table1.intern(gpa, 200);
    const uavs1 = [_]ir.UavEntry{.{ .val = 500, .orig_ty = 600 }};

    var blob = (try x86MirToBlob(gpa, &orig_mir, 48, &nav_table1, &uavs1)) orelse
        return error.TestExpectedBlob;
    defer blob.deinit(gpa);

    const wire = try func_cache.serialize(gpa, &blob);
    defer gpa.free(wire);

    var dec_blob = (try func_cache.deserialize(gpa, wire, 2, 1)) orelse
        return error.TestExpectedDeserialize;
    defer dec_blob.deinit(gpa);

    // Re-materialize into Compilation #2 with completely shifted Nav & UAV IDs!
    var nav_table2: func_cache.NavTable = .{};
    defer nav_table2.deinit(gpa);
    _ = try nav_table2.intern(gpa, 9100);
    _ = try nav_table2.intern(gpa, 9200);
    const uavs2 = [_]ir.UavEntry{.{ .val = 7500, .orig_ty = 7600 }};

    var remat_mir = (try blobToX86Mir(gpa, &dec_blob, &nav_table2, &uavs2)) orelse
        return error.TestExpectedRematMir;
    defer remat_mir.deinit(gpa);

    try testing.expectEqual(@as(usize, 5), remat_mir.instructions.len);
    try testing.expectEqual(@as(u32, 9200), @backingInt(remat_mir.instructions.items(.data)[2].nav.index));
    try testing.expectEqual(@as(u32, 9100), remat_mir.extra[nav_mem_idx + 1]);
    try testing.expectEqual(@as(u32, 7500), remat_mir.extra[uav_mem_idx + 1]);
    try testing.expectEqual(@as(u32, 7600), remat_mir.extra[uav_mem_idx + 3]);

    // Malformed #1: `.inst_nav` patch pointing to a non-`.nav` instruction (index 0 is `.rm`) -> null, 0 leaks.
    var bad_patch_blob = dec_blob;
    const saved_patches = dec_blob.patches;
    const bad_patches_1 = try gpa.dupe(func_cache.SymPatch, saved_patches);
    defer gpa.free(bad_patches_1);
    for (bad_patches_1) |*p| {
        if (p.kind == .inst_nav) p.site_index = 0;
    }
    bad_patch_blob.patches = bad_patches_1;
    try testing.expect((try blobToX86Mir(gpa, &bad_patch_blob, &nav_table2, &uavs2)) == null);

    // Malformed #2: Missing `.inst_nav` patch (leaves `.nav` instruction unpatched at Nav 0) -> null, 0 leaks.
    var bad_patches_2: std.ArrayListUnmanaged(func_cache.SymPatch) = .empty;
    defer bad_patches_2.deinit(gpa);
    for (saved_patches) |p| {
        if (p.kind != .inst_nav) try bad_patches_2.append(gpa, p);
    }
    bad_patch_blob.patches = bad_patches_2.items;
    try testing.expect((try blobToX86Mir(gpa, &bad_patch_blob, &nav_table2, &uavs2)) == null);

    // Malformed #3: Out-of-bounds `d.inst.inst` jump target -> null, 0 leaks.
    var bad_jmp_data = try gpa.dupe([func_cache.INST_DATA_WIRE_SIZE]u8, dec_blob.data);
    defer gpa.free(bad_jmp_data);
    std.mem.writeInt(u32, bad_jmp_data[3][4..8], 999, .little);
    var bad_jmp_blob = dec_blob;
    bad_jmp_blob.data = bad_jmp_data;
    try testing.expect((try blobToX86Mir(gpa, &bad_jmp_blob, &nav_table2, &uavs2)) == null);

    // Malformed #4: Out-of-bounds `extra` payload offset in `.rm` -> null, 0 leaks.
    var bad_rm_data = try gpa.dupe([func_cache.INST_DATA_WIRE_SIZE]u8, dec_blob.data);
    defer gpa.free(bad_rm_data);
    std.mem.writeInt(u32, bad_rm_data[0][4..8], 999, .little);
    var bad_rm_blob = dec_blob;
    bad_rm_blob.data = bad_rm_data;
    try testing.expect((try blobToX86Mir(gpa, &bad_rm_blob, &nav_table2, &uavs2)) == null);
}

test "func_cache: ri_64 uses .ri union payload on round-trip & bounds check" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var insts: std.MultiArrayList(X86Mir.Inst) = .empty;
    defer insts.deinit(gpa);
    var extra_list: std.ArrayListUnmanaged(u32) = .empty;
    defer extra_list.deinit(gpa);

    // `.ri_64` stores a 64-bit immediate in `extra[d.ri.i .. d.ri.i + 2]` using the `.ri` union payload
    // (matching `src/codegen/x86_64/Lower.zig:467` and `Mir.Inst.Ops.ri_64`).
    const imm64_idx: u32 = @intCast(extra_list.items.len);
    const imm64: u64 = 0xdead_beef_cafe_babe;
    try extra_list.appendSlice(gpa, &.{ @truncate(imm64), @truncate(imm64 >> 32) });

    try insts.append(gpa, .{
        .tag = .mov,
        .ops = .ri_64,
        .data = .{ .ri = .{ .r1 = .rax, .i = imm64_idx } },
    });
    try insts.append(gpa, .{ .tag = .ret, .ops = .none, .data = .{ .none = .{} } });

    const orig_mir: X86Mir = .{
        .instructions = insts.slice(),
        .extra = extra_list.items,
        .string_bytes = &.{},
        .locals = &.{},
        .table = &.{},
        .frame_locs = .empty,
    };

    var nav_table: func_cache.NavTable = .{};
    defer nav_table.deinit(gpa);

    var blob = (try x86MirToBlob(gpa, &orig_mir, 16, &nav_table, &.{})) orelse
        return error.TestExpectedBlob;
    defer blob.deinit(gpa);

    const wire = try func_cache.serialize(gpa, &blob);
    defer gpa.free(wire);

    var dec_blob = (try func_cache.deserialize(gpa, wire, 0, 0)) orelse
        return error.TestExpectedDeserialize;
    defer dec_blob.deinit(gpa);

    var remat_mir = (try blobToX86Mir(gpa, &dec_blob, &nav_table, &.{})) orelse
        return error.TestExpectedRematMir;
    defer remat_mir.deinit(gpa);

    try testing.expectEqual(@as(usize, 2), remat_mir.instructions.len);
    try testing.expectEqual(X86Mir.Inst.Ops.ri_64, remat_mir.instructions.items(.ops)[0]);
    const ri = remat_mir.instructions.items(.data)[0].ri;
    try testing.expectEqual(@as(@TypeOf(ri.r1), .rax), ri.r1);
    try testing.expectEqual(imm64_idx, ri.i);

    // Out-of-bounds `extra` offset for `.ri_64` (needs 2 u32 words: `i` and `i + 1`) must return null.
    var bad_data = try gpa.dupe([func_cache.INST_DATA_WIRE_SIZE]u8, dec_blob.data);
    defer gpa.free(bad_data);
    std.mem.writeInt(u32, bad_data[0][4..8], 1, .little);
    var bad_blob = dec_blob;
    bad_blob.data = bad_data;
    try testing.expect((try blobToX86Mir(gpa, &bad_blob, &nav_table, &.{})) == null);
}

test "func_cache: a64MirToBlob -> serializeA64 -> deserializeA64 -> blobToA64Mir round-trip & malformed rejection" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // Build a synthetic AArch64Mir with body(4) + prologue(1) + epilogue(1), literals,
    // literal_relocs, nav_relocs, uav_relocs, lazy_relocs, and global_relocs.
    const total = 4 + 1 + 1;
    const buf = try gpa.alloc(AArch64Instruction, total);
    buf[0] = .bl(0);
    buf[1] = .ldr(.x0, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } });
    buf[2] = .add(.x0, .x0, .{ .immediate = 0 });
    buf[3] = .adrp(.x0, 0);
    buf[4] = .nop();
    buf[5] = .ret(null);

    const literals = try gpa.dupe(u32, &.{ 0xdeadbeef, 0xcafebabe });
    const nav_relocs = try gpa.dupe(AArch64Mir.Reloc.Nav, &.{
        .{ .nav = @fromBackingInt(100), .reloc = .{ .label = 3, .addend = 0 } },
        .{ .nav = @fromBackingInt(200), .reloc = .{ .label = 2, .addend = 8 } },
    });
    const uav_relocs = try gpa.dupe(AArch64Mir.Reloc.Uav, &.{
        .{ .uav = .{ .val = @fromBackingInt(500), .orig_ty = @fromBackingInt(600) }, .reloc = .{ .label = 1, .addend = 4 } },
    });
    const lazy_relocs = try gpa.dupe(AArch64Mir.Reloc.Lazy, &.{
        .{ .symbol = .{ .kind = .const_data, .ty = @fromBackingInt(700) }, .reloc = .{ .label = 2, .addend = 0 } },
    });
    const global_relocs = try gpa.dupe(AArch64Mir.Reloc.Global, &.{
        .{ .name = "__addtf3", .reloc = .{ .label = 0, .addend = 0 } },
    });
    const literal_relocs = try gpa.dupe(AArch64Mir.Reloc.Literal, &.{
        .{ .label = 1 },
    });

    var orig_mir: AArch64Mir = .{
        .body = buf[0..4],
        .prologue = buf[4..5],
        .epilogue = buf[5..6],
        .literals = literals,
        .nav_relocs = nav_relocs,
        .uav_relocs = uav_relocs,
        .lazy_relocs = lazy_relocs,
        .global_relocs = global_relocs,
        .literal_relocs = literal_relocs,
    };
    defer orig_mir.deinit(gpa);

    var nav_table1: func_cache.NavTable = .{};
    defer nav_table1.deinit(gpa);
    _ = try nav_table1.intern(gpa, 100);
    _ = try nav_table1.intern(gpa, 200);
    const uavs1 = [_]ir.UavEntry{.{ .val = 500, .orig_ty = 600 }};
    const lazy1 = [_]ir.LazySymEntry{.{ .kind = 1, .ty = 700 }};
    const exts1 = [_][:0]const u8{"__addtf3"};

    var blob = (try a64MirToBlob(gpa, &orig_mir, 32, &nav_table1, &uavs1, &lazy1, &exts1)) orelse
        return error.TestExpectedBlob;
    defer blob.deinit(gpa);

    const wire = try func_cache.serializeA64(gpa, &blob);
    defer gpa.free(wire);
    try testing.expectEqualStrings("ZESTSA64", wire[0..8]);
    // Distinct comptime schema hash from x86_64.
    try testing.expect(!std.mem.eql(u8, &a64_mir_schema_hash, &x86_mir_schema_hash));

    var dec_blob = (try func_cache.deserializeA64(gpa, wire, 2, 1, 1, 1)) orelse
        return error.TestExpectedDeserialize;
    defer dec_blob.deinit(gpa);

    // Re-materialize into Compilation #2 with completely shifted Nav, UAV, LazySym, and ExternSym!
    var nav_table2: func_cache.NavTable = .{};
    defer nav_table2.deinit(gpa);
    _ = try nav_table2.intern(gpa, 9100);
    _ = try nav_table2.intern(gpa, 9200);
    const uavs2 = [_]ir.UavEntry{.{ .val = 7500, .orig_ty = 7600 }};
    const lazy2 = [_]ir.LazySymEntry{.{ .kind = 1, .ty = 8700 }};
    const exts2 = [_][:0]const u8{"__addtf3"};

    var remat_mir = (try blobToA64Mir(gpa, &dec_blob, &nav_table2, &uavs2, &lazy2, &exts2)) orelse
        return error.TestExpectedRematMir;
    defer remat_mir.deinit(gpa);

    try testing.expectEqual(@as(usize, 4), remat_mir.body.len);
    try testing.expectEqual(@as(usize, 1), remat_mir.prologue.len);
    try testing.expectEqual(@as(usize, 1), remat_mir.epilogue.len);
    try testing.expectEqualSlices(u32, literals, remat_mir.literals);
    try testing.expectEqual(@as(u32, 1), remat_mir.literal_relocs[0].label);
    try testing.expectEqual(@as(u32, 9100), @backingInt(remat_mir.nav_relocs[0].nav));
    try testing.expectEqual(@as(u32, 9200), @backingInt(remat_mir.nav_relocs[1].nav));
    try testing.expectEqual(@as(u64, 8), remat_mir.nav_relocs[1].reloc.addend);
    try testing.expectEqual(@as(u32, 7500), @backingInt(remat_mir.uav_relocs[0].uav.val));
    try testing.expectEqual(@as(u32, 7600), @backingInt(remat_mir.uav_relocs[0].uav.orig_ty));
    try testing.expectEqual(@as(u64, 4), remat_mir.uav_relocs[0].reloc.addend);
    try testing.expectEqual(link.File.LazySymbol.Kind.const_data, remat_mir.lazy_relocs[0].symbol.kind);
    try testing.expectEqual(@as(u32, 8700), @backingInt(remat_mir.lazy_relocs[0].symbol.ty));
    try testing.expectEqualStrings("__addtf3", std.mem.span(remat_mir.global_relocs[0].name));

    // Malformed #1: body_len + pro_len + epi_len != words.len -> null, 0 leaks.
    var bad_len_blob = dec_blob;
    bad_len_blob.body_len += 1;
    try testing.expect((try blobToA64Mir(gpa, &bad_len_blob, &nav_table2, &uavs2, &lazy2, &exts2)) == null);

    // Malformed #2: Invalid lazy_sym kind (> 1) -> null, 0 leaks.
    const bad_lazy = [_]ir.LazySymEntry{.{ .kind = 99, .ty = 8700 }};
    try testing.expect((try blobToA64Mir(gpa, &dec_blob, &nav_table2, &uavs2, &bad_lazy, &exts2)) == null);

    // Malformed #3: Missing extern_sym -> null, 0 leaks.
    try testing.expect((try blobToA64Mir(gpa, &dec_blob, &nav_table2, &uavs2, &lazy2, &.{})) == null);
}

test "Wave H2 Neon R1: x86_64 func_cache round-trips pseudo_cfi_restore_r from cold-rejoining shrink-wrap" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    var f = ir.Func.init("h2_cache_cfi_restore_r", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    const bb0 = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_hot = try f.addBlock(gpa);
    const owner = try f.addBlockParam(gpa, bb0, .ptr);
    const val = try f.addBlockParam(gpa, bb0, .i64);
    const kind = try f.addBlockParam(gpa, bb0, .ptr);

    const narr = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = owner, .off = 0x23, .flags = ir.MemFlags.fromAlign(1) } });
    const c32 = try f.addIconst(gpa, bb0, .i8, 32);
    const full = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = narr, .b = c32 } });
    _ = try f.addBrIf(gpa, bb0, full, bb_cold, &.{}, bb_hot, &.{});
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 42, sysv_cc, &.{});
    _ = try f.addJmp(gpa, bb_cold, bb_hot, &.{});
    const narr2 = try f.appendInst(gpa, bb_hot, .load, .i8, .{ .load = .{ .ptr = owner, .off = 0x23, .flags = ir.MemFlags.fromAlign(1) } });
    const idx = try f.appendInst(gpa, bb_hot, .zext, .i64, .{ .un = .{ .a = narr2 } });
    const c4 = try f.addIconst(gpa, bb_hot, .i64, 4);
    const off = try f.appendInst(gpa, bb_hot, .shl, .i64, .{ .bin = .{ .a = idx, .b = c4 } });
    const base = try f.appendInst(gpa, bb_hot, .ptr_add, .ptr, .{ .bin = .{ .a = owner, .b = off } });
    _ = try f.appendInst(gpa, bb_hot, .store, .void, .{ .store = .{ .ptr = base, .val = val, .off = 0x28, .flags = ir.MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb_hot, .store, .void, .{ .store = .{ .ptr = base, .val = kind, .off = 0x30, .flags = ir.MemFlags.fromAlign(8) } });
    const c1 = try f.addIconst(gpa, bb_hot, .i8, 1);
    const narr_next = try f.appendInst(gpa, bb_hot, .add, .i8, .{ .bin = .{ .a = narr2, .b = c1 } });
    _ = try f.appendInst(gpa, bb_hot, .store, .void, .{ .store = .{ .ptr = owner, .off = 0x23, .val = narr_next, .flags = ir.MemFlags.fromAlign(1) } });
    _ = try f.addRet(gpa, bb_hot, &.{});

    var c = try cfg.Cfg.compute(gpa, &f);
    defer c.deinit(gpa);
    var isel_res = try x86_64.isel.select(gpa, &f, &c, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try x86_64.emit_mir.emitMir(gpa, &f, &isel_res, &alloc, .{
        .strip = true,
        .omit_frame_pointer = true,
    });
    defer emit_res.mir.deinit(gpa);
    try testing.expect(emit_res.shrink_wrapped);

    // Ensure `.pseudo_cfi_restore_r` actually appeared in the cold-exit stub!
    var saw_restore_r = false;
    for (emit_res.mir.instructions.items(.ops)) |op| {
        if (op == .pseudo_cfi_restore_r) saw_restore_r = true;
    }
    try testing.expect(saw_restore_r);

    var nav_tbl: func_cache.NavTable = .{};
    defer nav_tbl.deinit(gpa);
    _ = try nav_tbl.intern(gpa, 42);

    var blob = (try x86MirToBlob(gpa, &emit_res.mir, 0, &nav_tbl, &.{})) orelse
        return error.TestExpectedSerialize;
    defer {
        freeTempMirBlob(gpa, blob.tags, blob.ops, blob.data, blob.extra, blob.table);
        gpa.free(blob.patches);
    }

    var round_trip = (try blobToX86Mir(gpa, &blob, &nav_tbl, &.{})) orelse
        return error.TestExpectedDeserialize;
    defer round_trip.deinit(gpa);

    try testing.expectEqual(emit_res.mir.instructions.len, round_trip.instructions.len);
    for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), round_trip.instructions.items(.tag), round_trip.instructions.items(.ops)) |t1, o1, t2, o2| {
        try testing.expectEqual(t1, t2);
        try testing.expectEqual(o1, o2);
    }
}

test {
    _ = stack_budget;
    _ = func_cache;
    _ = x86_64.isel;
    _ = x86_64.emit_mir;
    _ = aarch64.target;
    _ = aarch64.frame_layout;
    _ = aarch64.isel;
    _ = aarch64.emit_mir;
    _ = @import("codegen/x86_64/encoder.zig");
}
