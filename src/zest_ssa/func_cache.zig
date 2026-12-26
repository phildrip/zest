//! Per-function content-addressed BLAKE3 cache for ZestSSA x86_64 and AArch64 codegen.
//!
//! ## Why this exists
//! Zig 0.17's `-fincremental` keeps `Zcu`/`InternPool` in memory across `--listen`
//! (`--watch`) updates, giving ~20-40 ms incremental rebuilds within a watch session,
//! but separate CLI invocations (`zig build`, `zig build-exe`, CI, or clean local-cache
//! rebuilds) start from a fresh `Zcu` and re-run ZestSSA's full optimization and
//! register-allocation pipeline (`cfg` -> `mem2reg` -> `gvn` -> `range` -> `licm` ->
//! `vec_loop` -> `schedule` -> `isel` -> `mach_licm` -> `regalloc` -> `emit_mir`) for
//! every unchanged function.
//!
//! ## Soundness invariant
//! None of ZestSSA's passes after `lower_air` touch `Zcu` or `InternPool`. Therefore
//! the emitted target MIR (modulo remapping `InternPool.Nav.Index`, UAV `(val, orig_ty)`,
//! `LazySymbol`, and `extern_syms` pointers) is a pure mathematical function of:
//!   `(canonical_ssa_func, CacheConfig)`.
//!
//! To make the BLAKE3 key stable across compilations (where `InternPool.Nav.Index` and
//! `InternPool.Index` arena numbers shift), `computeKey` normalizes every `.nav` symbol
//! ID in `ir.Func` to a dense local index `0..N` in first-encounter order (`NavTable`),
//! while `.uav`, `.lazy_sym`, and `.extern_sym` IDs are already dense local indices into
//! `ir.Func.{uavs,lazy_syms,extern_syms}` (without hashing raw `InternPool.Index` values).
//! On a cache hit, symbolic patch/reloc records re-materialize the current compilation's
//! exact symbol references back into the deserialized MIR.
//!
//! ## Wire formats (little-endian, ABI-independent across Debug/Release compiler builds)
//! - x86_64 (`CACHE_MAGIC = "ZESTSSA1"`, 64-byte header):
//!   ```
//!   Header (64 bytes):
//!     [0..8]   magic:             [8]u8 = "ZESTSSA1"
//!     [8..12]  format_version:    u32   = CACHE_FORMAT_VERSION
//!     [12..16] total_stack_bytes: u32
//!     [16..20] inst_count:        u32
//!     [20..24] extra_count:       u32
//!     [24..28] table_count:       u32
//!     [28..32] patch_count:       u32
//!     [32..64] payload_blake3:    [32]u8  (BLAKE3 over header[0..32] ++ payload)
//!   ```
//! - AArch64 (`CACHE_A64_MAGIC = "ZESTSA64"`, 84-byte header):
//!   ```
//!   Header (84 bytes):
//!     [0..8]   magic:              [8]u8 = "ZESTSA64"
//!     [8..12]  format_version:     u32   = CACHE_FORMAT_VERSION
//!     [12..16] total_stack_bytes:  u32
//!     [16..20] body_len:           u32
//!     [20..24] pro_len:            u32
//!     [24..28] epi_len:            u32
//!     [28..32] literals_len:       u32
//!     [32..36] literal_relocs_len: u32
//!     [36..40] nav_relocs_len:     u32
//!     [40..44] uav_relocs_len:     u32
//!     [44..48] lazy_relocs_len:    u32
//!     [48..52] global_relocs_len:  u32
//!     [52..84] integrity_blake3:   [32]u8 (BLAKE3 over header[0..52] ++ payload)
//!
//!   Payload (immediately after Header):
//!     words:          [body_len + pro_len + epi_len]u32 (packed [body | prologue | epilogue])
//!     literals:       [literals_len]u32
//!     literal_relocs: [literal_relocs_len]u32
//!     nav_relocs:     [nav_relocs_len]A64Reloc    (16B each: label u32, sym_index u32, addend u64)
//!     uav_relocs:     [uav_relocs_len]A64Reloc    (16B each)
//!     lazy_relocs:    [lazy_relocs_len]A64Reloc   (16B each)
//!     global_relocs:  [global_relocs_len]A64Reloc (16B each)
//!   ```
//!
//! ## Concurrency & corruption resilience
//! Writes go to a random-suffixed temp file in `<cache_dir>/zest_ssa_v1/<xx>/` and are
//! published via atomic `rename`. Readers bound file size (`MAX_CACHE_FILE_BYTES`),
//! verify magic, version, checked payload length, BLAKE3 checksum, and every index bound;
//! any mismatch or I/O error is treated as a clean cache miss.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Blake3 = std.crypto.hash.Blake3;

const ir = @import("ir.zig");
const vec_loop = @import("vec_loop.zig");

pub const CACHE_SUBDIR = "zest_ssa_v1";
pub const CACHE_MAGIC: [8]u8 = "ZESTSSA1".*;
/// Distinct magic for AArch64 MIR blobs so x86_64 and AArch64 entries can never be misread.
pub const CACHE_A64_MAGIC: [8]u8 = "ZESTSA64".*;
/// Bump whenever ZestSSA optimization passes, isel, regalloc, emit_mir, or the wire
/// format changes in a way that alters emitted MIR for the same lowered `ir.Func`.
pub const CACHE_FORMAT_VERSION: u32 = 41;
pub const HEADER_SIZE: usize = 64;
pub const A64_HEADER_SIZE: usize = 84;
pub const INST_DATA_WIRE_SIZE: usize = 8;
pub const SYM_PATCH_WIRE_SIZE: usize = 12;
pub const A64_RELOC_WIRE_SIZE: usize = 16;
/// Hard ceiling on cache file size read from disk to guard against corrupt/hostile files.
pub const MAX_CACHE_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Minimum lowered SSA instruction count for loop-free functions to be worth disk caching.
///
/// Why: Tiny straight-line/acyclic functions compile through ZestSSA in ~10-20 us, which is
/// faster than computing the BLAKE3 key plus issuing 4-7 filesystem syscalls for cache probe/save.
/// Functions with any loop backedge always qualify because loop optimization passes are expensive.
pub const MIN_DISK_CACHE_INSTS: usize = 24;

/// Returns `true` iff `func` is complex enough that disk caching saves net compile time.
///
/// How: Evaluated deterministically on the lowered `ir.Func` right before `computeKey` so
/// trivial loop-free functions skip key hashing, disk probe, and disk write alike. Any
/// CFG edge `u -> v` with `v <= u` is conservatively treated as a potential loop backedge
/// (every directed cycle in indexed blocks must contain at least one non-increasing edge).
pub fn shouldDiskCache(func: *const ir.Func) bool {
    if (func.insts.items.len >= MIN_DISK_CACHE_INSTS) return true;
    for (func.blocks.items, 0..) |*blk, bi| {
        const term_id = blk.terminator() orelse continue;
        const term = func.instConst(term_id);
        switch (term.op) {
            .jmp => {
                if (term.data.jmp.target.index() <= bi) return true;
            },
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                if (br.then_bb.index() <= bi or br.else_bb.index() <= bi) return true;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                if (view.default_bb.index() <= bi) return true;
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    if (c.target.index() <= bi) return true;
                }
            },
            else => {},
        }
    }
    return false;
}

/// Target-specific instruction-selection feature flags hashed into the BLAKE3 key.
/// Kept decoupled from `arch/x86_64/isel.zig` so `func_cache.zig` has zero imports
/// outside `src/zest_ssa/` and runs in standalone unit tests in milliseconds.
pub const IselFlags = struct {
    any_error_tracing: bool,
    has_lzcnt: bool,
    has_bmi: bool,
    has_bmi2: bool,
    has_popcnt: bool,
    has_ssse3: bool,
    has_sse4_1: bool,
    has_avx: bool,
    has_avx2: bool,
    has_fma: bool,
    needs_stack_probe: bool,
    allow_abs_sym_sib: bool = false,
    use_sysv_auto_regs: bool = false,
    has_sse2: bool = true,
    c_abi_is_win64: bool = false,
    omit_frame_pointer: bool = false,
    has_movbe: bool = false,
    has_fsrm: bool = false,
};

/// All compilation and target parameters that influence ZestSSA passes after `lower_air`.
/// Every field is hashed into the BLAKE3 cache key.
pub const CacheConfig = struct {
    /// Compiler & Zest version string so upgrading/rebuilding the compiler invalidates cached MIR.
    compiler_version: []const u8,
    /// Comptime BLAKE3 hash over `X86Mir` enum/struct schemas so renumbering MIR enums invalidates the cache.
    mir_schema_hash: [32]u8,
    optimize_mode: std.builtin.OptimizeMode,
    pic: bool,
    strip: bool,
    omit_frame_pointer: bool = false,
    any_error_tracing: bool,
    allow_jump_table: bool,
    use_rethunk: bool = false,
    use_ibt: bool = false,
    /// True when indirect calls lower to `call __x86_indirect_thunk_<reg>`.
    use_retpoline_calls: bool = false,
    /// True when indirect branches (e.g. jump tables) lower to `jmp __x86_indirect_thunk_<reg>`.
    use_retpoline_branches: bool = false,
    needs_stack_probe: bool,
    arch: std.Target.Cpu.Arch,
    os_tag: std.Target.Os.Tag,
    abi: std.Target.Abi,
    ofmt: std.Target.ObjectFormat,
    /// Full CPU feature bitset so any `-mcpu` or feature-flag change invalidates the key.
    cpu_features: std.Target.Cpu.Feature.Set,
    vec_cfg: vec_loop.VecConfig,
    isel_opts: IselFlags,
    /// Optional per-UAV immutable byte-array contents (parallel to `func.uavs`) so
    /// constant-index UAV folding cannot collide two functions with differing literals.
    uav_bytes: []const ?[]const u8 = &.{},
};

comptime {
    // Guard against silently omitting newly added VecConfig or IselFlags fields from computeKey.
    assert(@typeInfo(vec_loop.VecConfig).@"struct".field_names.len == 9);
    assert(@typeInfo(IselFlags).@"struct".field_names.len == 18);
}

/// Bidirectional mapping between the current compilation's raw `Nav.Index` integers and
/// dense local indices `0..N` assigned in deterministic first-encounter order while
/// hashing `ir.Func`.
pub const NavTable = struct {
    /// `raw_navs.items[local_idx]` is the current compilation's raw `Nav.Index` backing int.
    raw_navs: std.ArrayListUnmanaged(u32) = .empty,
    /// Reverse lookup `raw_nav_id -> local_idx`.
    raw_to_local: std.AutoHashMapUnmanaged(u32, u32) = .empty,

    pub fn deinit(self: *NavTable, gpa: Allocator) void {
        self.raw_navs.deinit(gpa);
        self.raw_to_local.deinit(gpa);
    }

    /// Returns the dense local index for `raw_nav_id`, inserting it on first encounter.
    pub fn intern(self: *NavTable, gpa: Allocator, raw_nav_id: u32) Allocator.Error!u32 {
        const gop = try self.raw_to_local.getOrPut(gpa, raw_nav_id);
        if (!gop.found_existing) {
            const local_idx: u32 = @intCast(self.raw_navs.items.len);
            errdefer _ = self.raw_to_local.remove(raw_nav_id);
            try self.raw_navs.append(gpa, raw_nav_id);
            gop.value_ptr.* = local_idx;
        }
        return gop.value_ptr.*;
    }

    pub fn lookupLocal(self: *const NavTable, raw_nav_id: u32) ?u32 {
        return self.raw_to_local.get(raw_nav_id);
    }
};

/// Kind of symbolic relocation patch recorded in a cached MIR blob.
pub const SymPatchKind = enum(u8) {
    /// Patch `insts[site_index].data.nav.index` with `nav_table.raw_navs[sym_index]`.
    inst_nav = 0,
    /// Patch `extra[site_index + 1]` (`Mir.Memory.base`) with `nav_table.raw_navs[sym_index]`.
    extra_mem_nav = 1,
    /// Patch `extra[site_index + 1]` (`uav.val`) and `extra[site_index + 3]` (`uav.orig_ty`)
    /// from `ssa_func.uavs[sym_index]`.
    extra_mem_uav = 2,
};

/// Single symbolic patch site in a serialized MIR blob.
pub const SymPatch = struct {
    kind: SymPatchKind,
    site_index: u32,
    sym_index: u32,
};

/// Flat, owned representation of a cached x86_64 MIR function, decoupled from `Mir.zig`
/// and `InternPool` so it can be unit-tested standalone and serialized with zero undefined
/// padding bytes.
pub const CachedMirBlob = struct {
    total_stack_bytes: u32,
    tags: []u8,
    ops: []u8,
    /// Fixed 8-byte little-endian normalized `Mir.Inst.Data` per instruction.
    data: [][INST_DATA_WIRE_SIZE]u8,
    extra: []u32,
    table: []u32,
    patches: []SymPatch,

    pub fn deinit(self: *CachedMirBlob, gpa: Allocator) void {
        gpa.free(self.tags);
        gpa.free(self.ops);
        gpa.free(self.data);
        gpa.free(self.extra);
        gpa.free(self.table);
        gpa.free(self.patches);
        self.* = undefined;
    }
};

/// Single symbolic relocation entry in a cached AArch64 MIR blob.
///
/// `label` indexes `mir.body` (reversed body order, `< body_len`), and `sym_index` is a
/// dense local index into `NavTable.raw_navs`, `ir.Func.uavs`, `ir.Func.lazy_syms`, or
/// `ir.Func.extern_syms` depending on which relocation array owns the entry.
pub const A64Reloc = struct {
    label: u32,
    sym_index: u32,
    addend: u64 = 0,
};

/// Flat, owned representation of a cached AArch64 MIR function, decoupled from
/// `codegen/aarch64/Mir.zig` and `InternPool` so it can be unit-tested standalone and
/// serialized with zero undefined padding bytes.
///
/// `words` packs `[body | prologue | epilogue]` contiguously in the exact layout required
/// by `codegen/aarch64/Mir.zig:deinit`, where `words.len == body_len + pro_len + epi_len`.
pub const CachedA64MirBlob = struct {
    total_stack_bytes: u32,
    body_len: u32,
    pro_len: u32,
    epi_len: u32,
    words: []u32,
    literals: []u32,
    literal_relocs: []u32,
    nav_relocs: []A64Reloc,
    uav_relocs: []A64Reloc,
    lazy_relocs: []A64Reloc,
    global_relocs: []A64Reloc,

    pub fn deinit(self: *CachedA64MirBlob, gpa: Allocator) void {
        gpa.free(self.words);
        gpa.free(self.literals);
        gpa.free(self.literal_relocs);
        gpa.free(self.nav_relocs);
        gpa.free(self.uav_relocs);
        gpa.free(self.lazy_relocs);
        gpa.free(self.global_relocs);
        self.* = undefined;
    }
};

pub const KeyResult = struct {
    digest: [32]u8,
    nav_table: NavTable,

    pub fn deinit(self: *KeyResult, gpa: Allocator) void {
        self.nav_table.deinit(gpa);
    }
};

/// Strips leading module prefixes (`foo.bar.`) and trailing compiler specialization suffixes
/// (`__anon_...`, `__func_...`) to match `compiler_rt`'s `memcpy`/`memset` implementations so
/// ISel never emits a recursive self-call and `computeKey` keys the guard accurately.
fn matchSelfHelper(name: []const u8, targets: []const []const u8) bool {
    const after_dot = if (std.mem.lastIndexOfScalar(u8, name, '.')) |dot| name[dot + 1 ..] else name;
    const base = if (std.mem.indexOf(u8, after_dot, "__anon_")) |du|
        after_dot[0..du]
    else if (std.mem.indexOf(u8, after_dot, "__func_")) |du|
        after_dot[0..du]
    else
        after_dot;
    for (targets) |t| {
        if (std.mem.eql(u8, base, t)) return true;
    }
    return false;
}

/// Returns true when `name` identifies `compiler_rt`'s own `memcpy` implementation.
pub fn isMemcpySelfName(name: []const u8) bool {
    return matchSelfHelper(name, &.{ "memcpy", "__memcpy", "memcpySmall", "memcpyFast" });
}

/// Returns true when `name` identifies `compiler_rt`'s own `memset` implementation.
pub fn isMemsetSelfName(name: []const u8) bool {
    return matchSelfHelper(name, &.{
        "memset",
        "__memset",
        "fastMemset",
        "smallMemset",
        "shortMemset",
        "memsetSmallPowerOf2",
    });
}

/// Computes the deterministic BLAKE3 cache key for `(func, config)` and populates a
/// `NavTable` mapping the current compilation's raw `Nav.Index` IDs to dense local IDs.
///
/// Exhaustively switches on `ir.Opcode` so adding a new SSA opcode without hashing its
/// payload is a compile error rather than a silent stale-cache bug.
pub fn computeKey(
    gpa: Allocator,
    func: *const ir.Func,
    config: CacheConfig,
) Allocator.Error!KeyResult {
    var h = Blake3.init(.{});
    var nav_table: NavTable = .{};
    errdefer nav_table.deinit(gpa);

    // 1. Format identity, compiler version, & X86Mir schema hash.
    h.update(&CACHE_MAGIC);
    hashU32(&h, CACHE_FORMAT_VERSION);
    hashU32(&h, @intCast(config.compiler_version.len));
    h.update(config.compiler_version);
    h.update(&config.mir_schema_hash);

    // 2. Compilation & target configuration.
    hashU8(&h, @backingInt(config.optimize_mode));
    hashBool(&h, config.pic);
    hashBool(&h, config.strip);
    hashBool(&h, config.omit_frame_pointer);
    hashBool(&h, config.any_error_tracing);
    hashBool(&h, config.allow_jump_table);
    hashBool(&h, config.use_rethunk);
    hashBool(&h, config.use_ibt);
    hashBool(&h, config.use_retpoline_calls);
    hashBool(&h, config.use_retpoline_branches);
    hashBool(&h, config.needs_stack_probe);
    hashU32(&h, @backingInt(config.arch));
    hashU32(&h, @backingInt(config.os_tag));
    hashU32(&h, @backingInt(config.abi));
    hashU32(&h, @backingInt(config.ofmt));
    for (config.cpu_features.ints) |word| {
        hashU64(&h, @as(u64, word));
    }
    hashU32(&h, config.vec_cfg.vec_bytes);
    hashU32(&h, config.vec_cfg.unroll_factor);
    hashBool(&h, config.vec_cfg.has_int_mul_i16);
    hashBool(&h, config.vec_cfg.has_int_mul_i32);
    hashBool(&h, config.vec_cfg.has_float_vec);
    hashBool(&h, config.vec_cfg.has_int_minmax);
    hashBool(&h, config.vec_cfg.has_load_ext);
    hashBool(&h, config.vec_cfg.has_fma);
    hashBool(&h, config.vec_cfg.has_vselect);
    hashBool(&h, config.isel_opts.any_error_tracing);
    hashBool(&h, config.isel_opts.has_lzcnt);
    hashBool(&h, config.isel_opts.has_bmi);
    hashBool(&h, config.isel_opts.has_bmi2);
    hashBool(&h, config.isel_opts.has_popcnt);
    hashBool(&h, config.isel_opts.has_ssse3);
    hashBool(&h, config.isel_opts.has_sse4_1);
    hashBool(&h, config.isel_opts.has_avx);
    hashBool(&h, config.isel_opts.has_avx2);
    hashBool(&h, config.isel_opts.has_fma);
    hashBool(&h, config.isel_opts.needs_stack_probe);
    hashBool(&h, config.isel_opts.allow_abs_sym_sib);
    hashBool(&h, config.isel_opts.use_sysv_auto_regs);
    hashBool(&h, config.isel_opts.has_sse2);
    hashBool(&h, config.isel_opts.c_abi_is_win64);
    hashBool(&h, config.isel_opts.omit_frame_pointer);
    hashBool(&h, config.isel_opts.has_movbe);
    hashBool(&h, config.isel_opts.has_fsrm);

    // 3. Function-level metadata (note: `func.name` is intentionally NOT hashed in general
    //    so structurally identical monomorphized generics can share a cache entry; only the
    //    `compiler_rt` self-recursion guard bits are hashed so `memcpy`/`fastMemset` never
    //    collide with ordinary user functions).
    hashBool(&h, isMemcpySelfName(func.name));
    hashBool(&h, isMemsetSelfName(func.name));
    hashU8(&h, func.target.ptr_bits);
    hashU8(&h, @backingInt(func.target.endian));
    hashU8(&h, @backingInt(func.abi_cc));
    hashBool(&h, func.zest_verified);
    hashBool(&h, func.a64_sret);
    hashU64(&h, func.param_const_ro_mask);
    hashU64(&h, func.param_mut_noalias_mask);
    for (func.param_deref) |pd| {
        hashU32(&h, @bitCast(pd));
    }
    h.update(&func.param_slice_len);

    hashU32(&h, @intCast(func.ret_types.items.len));
    for (func.ret_types.items) |rt| {
        hashU8(&h, @backingInt(rt));
    }

    hashU32(&h, @intCast(func.slots.items.len));
    for (func.slots.items) |slot| {
        hashU32(&h, slot.size);
        hashU16(&h, slot.alignment);
        hashBool(&h, slot.is_arg_area);
        hashBool(&h, slot.escaped);
    }
    hashU32(&h, @intCast(func.gpu_shared_slots.items.len));
    for (func.gpu_shared_slots.items) |slot| {
        hashU8(&h, @backingInt(slot.elem_ty));
        hashU32(&h, slot.len);
        hashU16(&h, slot.alignment);
    }

    // UAVs and lazy_syms are already deduplicated into dense local indices 0..len.
    // Raw InternPool indices (`uav.val`, `uav.orig_ty`, `lazy_sym.ty`) are intentionally
    // NOT hashed because they shift across compilations; only counts and `lazy_sym.kind`
    // affect emitted MIR, and cache hits re-materialize the current compilation's exact IDs.
    hashU32(&h, @intCast(func.uavs.items.len));
    hashU32(&h, @intCast(config.uav_bytes.len));
    for (config.uav_bytes) |opt_b| {
        if (opt_b) |bytes| {
            hashBool(&h, true);
            hashU32(&h, @intCast(bytes.len));
            h.update(bytes);
        } else {
            hashBool(&h, false);
        }
    }
    hashU32(&h, @intCast(func.lazy_syms.items.len));
    for (func.lazy_syms.items) |ls| {
        hashU8(&h, ls.kind);
    }
    hashU32(&h, @intCast(func.extern_syms.items.len));
    for (func.extern_syms.items) |sym_name| {
        hashU32(&h, @intCast(sym_name.len));
        h.update(sym_name);
    }
    hashU32(&h, func.call_stack_bytes);
    hashU16(&h, func.call_stack_align);

    // 4. Blocks (params + instruction order).
    hashU32(&h, @intCast(func.blocks.items.len));
    for (func.blocks.items) |blk| {
        hashU32(&h, @intCast(blk.params.items.len));
        for (blk.params.items) |pid| hashU32(&h, @backingInt(pid));
        hashU32(&h, @intCast(blk.insts.items.len));
        for (blk.insts.items) |iid| hashU32(&h, @backingInt(iid));
    }

    // 5. Extra pool (jump/call/ret InstId slices, BrIfPayload, br_table tables).
    hashU32(&h, @intCast(func.extra.items.len));
    for (func.extra.items) |word| {
        hashU32(&h, word);
    }

    // 6. Instructions (exhaustive switch over ir.Opcode; normalize `.nav` IDs).
    hashU32(&h, @intCast(func.insts.items.len));
    for (func.insts.items) |inst| {
        hashU8(&h, @backingInt(inst.op));
        hashU8(&h, @backingInt(inst.ty));
        hashU32(&h, @backingInt(inst.block));

        switch (inst.op) {
            .undef, .vzero, .trap, .unreach, .ret_addr, .a64_isb => {},
            .iconst, .fconst => hashU64(&h, inst.data.imm64),
            .block_param, .arg_addr, .call_arg_addr => hashU32(&h, inst.data.param_index),
            .stack_addr => {
                hashU32(&h, @backingInt(inst.data.slot_off.slot));
                hashU32(&h, inst.data.slot_off.off);
            },
            .sym_addr, .tls_addr => {
                hashU8(&h, @backingInt(inst.data.sym.kind));
                hashBool(&h, inst.data.sym.is_extern);
                const normalized_id: u32 = switch (inst.data.sym.kind) {
                    .nav => try nav_table.intern(gpa, inst.data.sym.id),
                    .uav, .extern_sym, .lazy_sym => inst.data.sym.id,
                };
                hashU32(&h, normalized_id);
            },
            .load => {
                hashU32(&h, @backingInt(inst.data.load.ptr));
                hashI32(&h, inst.data.load.off);
                hashU16(&h, @bitCast(inst.data.load.flags));
            },
            .store => {
                hashU32(&h, @backingInt(inst.data.store.ptr));
                hashU32(&h, @backingInt(inst.data.store.val));
                hashI32(&h, inst.data.store.off);
                hashU16(&h, @bitCast(inst.data.store.flags));
            },
            .memcpy, .memmove, .memset => {
                hashU32(&h, @backingInt(inst.data.mem_op.dst));
                hashU32(&h, @backingInt(inst.data.mem_op.src_or_byte));
                hashU32(&h, @backingInt(inst.data.mem_op.len));
                hashU16(&h, @bitCast(inst.data.mem_op.flags));
            },
            .a64_sha256su0,
            .a64_aese,
            .a64_aesd,
            .a64_pmull,
            .a64_pmull2,
            .a64_tbl,
            .a64_ext12,
            .add,
            .sub,
            .mul,
            .mul_hi_u,
            .mul_hi_s,
            .div_u,
            .div_s,
            .rem_u,
            .rem_s,
            .bit_and,
            .bit_or,
            .bit_xor,
            .shl,
            .shr_u,
            .shr_s,
            .rotl,
            .rotr,
            .ptr_add,
            .fadd,
            .fsub,
            .fmul,
            .fdiv,
            .fmin,
            .fmax,
            .gpu_pack_f16x2,
            => {
                hashU32(&h, @backingInt(inst.data.bin.a));
                hashU32(&h, @backingInt(inst.data.bin.b));
            },
            .clz,
            .ctz,
            .popcnt,
            .bswap,
            .bit_reverse,
            .neg,
            .bit_not,
            .asm_barrier,
            .a64_xpaclri,
            .a64_capture_context,
            .a64_aesmc,
            .a64_aesimc,
            .fneg,
            .fabs,
            .fsqrt,
            .ffloor,
            .fceil,
            .ftrunc,
            .fround,
            .fround_even,
            .fexp,
            .zext,
            .sext,
            .trunc,
            .bitcast,
            .int_to_float_s,
            .int_to_float_u,
            .float_to_int_s,
            .float_to_int_u,
            .float_cast,
            .f16_to_f32,
            .ptr_to_int,
            .int_to_ptr,
            .call_ret2,
            => {
                hashU32(&h, @backingInt(inst.data.un.a));
            },
            .fma, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
                hashU32(&h, @backingInt(inst.data.fma.a));
                hashU32(&h, @backingInt(inst.data.fma.b));
                hashU32(&h, @backingInt(inst.data.fma.c));
            },
            .vsplat => {
                hashU8(&h, @backingInt(inst.data.vsplat.elem));
                hashU32(&h, @backingInt(inst.data.vsplat.a));
            },
            .vbin => {
                hashU8(&h, @backingInt(inst.data.vbin.op));
                hashU8(&h, @backingInt(inst.data.vbin.elem));
                hashU32(&h, @backingInt(inst.data.vbin.a));
                hashU32(&h, @backingInt(inst.data.vbin.b));
            },
            .vreduce => {
                hashU8(&h, @backingInt(inst.data.vred.op));
                hashU8(&h, @backingInt(inst.data.vred.elem));
                hashU32(&h, @backingInt(inst.data.vred.a));
            },
            .vextract => {
                hashU8(&h, @backingInt(inst.data.vextract.elem));
                hashU8(&h, inst.data.vextract.lane);
                hashU32(&h, @backingInt(inst.data.vextract.a));
            },
            .vinsert => {
                hashU8(&h, @backingInt(inst.data.vinsert.elem));
                hashU8(&h, inst.data.vinsert.lane);
                hashU32(&h, @backingInt(inst.data.vinsert.vec));
                hashU32(&h, @backingInt(inst.data.vinsert.val));
            },
            .vload_ext => {
                hashU8(&h, @backingInt(inst.data.vload_ext.src_elem));
                hashU8(&h, @backingInt(inst.data.vload_ext.dst_elem));
                hashBool(&h, inst.data.vload_ext.signed);
                hashU16(&h, @bitCast(inst.data.vload_ext.flags));
                hashU32(&h, @backingInt(inst.data.vload_ext.ptr));
                hashI32(&h, inst.data.vload_ext.off);
            },
            .vfma => {
                hashU8(&h, @backingInt(inst.data.vfma.elem));
                hashU32(&h, @backingInt(inst.data.vfma.a));
                hashU32(&h, @backingInt(inst.data.vfma.b));
                hashU32(&h, @backingInt(inst.data.vfma.c));
            },
            .vcmp => {
                hashU8(&h, @backingInt(inst.data.vcmp.elem));
                hashBool(&h, inst.data.vcmp.is_float);
                hashU8(&h, inst.data.vcmp.cond);
                hashU32(&h, @backingInt(inst.data.vcmp.a));
                hashU32(&h, @backingInt(inst.data.vcmp.b));
            },
            .vselect => {
                hashU8(&h, @backingInt(inst.data.vselect.elem));
                hashU32(&h, @backingInt(inst.data.vselect.mask));
                hashU32(&h, @backingInt(inst.data.vselect.t));
                hashU32(&h, @backingInt(inst.data.vselect.f));
            },
            .vmovemask => {
                hashU32(&h, @backingInt(inst.data.un.a));
            },
            .vshufb => {
                hashU32(&h, @backingInt(inst.data.bin.a));
                hashU32(&h, @backingInt(inst.data.bin.b));
            },
            .vshift_imm => {
                const vs = inst.data.vshift_imm;
                hashU8(&h, @backingInt(vs.op));
                hashU8(&h, @backingInt(vs.elem));
                hashU8(&h, vs.amt);
                hashU32(&h, @backingInt(vs.a));
            },
            .icmp => {
                hashU8(&h, @backingInt(inst.data.icmp.cond));
                hashU32(&h, @backingInt(inst.data.icmp.a));
                hashU32(&h, @backingInt(inst.data.icmp.b));
            },
            .fcmp => {
                hashU8(&h, @backingInt(inst.data.fcmp.cond));
                hashU32(&h, @backingInt(inst.data.fcmp.a));
                hashU32(&h, @backingInt(inst.data.fcmp.b));
            },
            .select => {
                hashU32(&h, @backingInt(inst.data.select.cond));
                hashU32(&h, @backingInt(inst.data.select.t));
                hashU32(&h, @backingInt(inst.data.select.f));
            },
            .gpu_builtin => hashU8(&h, @backingInt(inst.data.gpu_builtin)),
            .gpu_push_const => hashU32(&h, inst.data.gpu_push_const),
            .gpu_shared_ptr => {
                hashU32(&h, @backingInt(inst.data.slot_off.slot));
                hashU32(&h, inst.data.slot_off.off);
            },
            .gpu_barrier => hashU8(&h, @backingInt(inst.data.gpu_barrier)),
            .gpu_subgroup => {
                hashU8(&h, @backingInt(inst.data.gpu_subgroup.op));
                hashU32(&h, @backingInt(inst.data.gpu_subgroup.a));
            },
            .gpu_mma => {
                hashU8(&h, @backingInt(inst.data.gpu_mma.kind));
                const args = func.extraInsts(inst.data.gpu_mma.args);
                hashU32(&h, @intCast(args.len));
                for (args) |aid| hashU32(&h, @backingInt(aid));
            },
            .gpu_mma_extract => {
                hashU32(&h, @backingInt(inst.data.gpu_mma_extract.mma));
                hashU8(&h, inst.data.gpu_mma_extract.lane);
            },
            .gpu_cp_async => {
                hashU8(&h, @backingInt(inst.data.gpu_cp_async.mode));
                hashU32(&h, @backingInt(inst.data.gpu_cp_async.dst_shared));
                hashU32(&h, @backingInt(inst.data.gpu_cp_async.src_global));
            },
            .gpu_cp_async_ctl => {
                hashU8(&h, @backingInt(inst.data.gpu_cp_async_ctl.op));
                hashU8(&h, inst.data.gpu_cp_async_ctl.count);
            },
            .gpu_ldmatrix => {
                hashU8(&h, @backingInt(inst.data.gpu_ldmatrix.kind));
                hashU32(&h, @backingInt(inst.data.gpu_ldmatrix.ptr));
            },
            .gpu_ldmatrix_extract => {
                hashU32(&h, @backingInt(inst.data.gpu_ldmatrix_extract.tok));
                hashU8(&h, inst.data.gpu_ldmatrix_extract.lane);
            },
            .gpu_atomic => {
                hashU8(&h, @backingInt(inst.data.gpu_atomic.op));
                hashU16(&h, @bitCast(inst.data.gpu_atomic.flags));
                hashU32(&h, @backingInt(inst.data.gpu_atomic.ptr));
                hashU32(&h, @backingInt(inst.data.gpu_atomic.val));
            },
            .atomic_rmw => {
                hashU8(&h, @backingInt(inst.data.atomic_rmw.op));
                hashU16(&h, @bitCast(inst.data.atomic_rmw.flags));
                hashU32(&h, @backingInt(inst.data.atomic_rmw.ptr));
                hashU32(&h, @backingInt(inst.data.atomic_rmw.val));
            },
            .atomic_cmpxchg => {
                hashU8(&h, @intFromBool(inst.data.atomic_cmpxchg.is_weak));
                hashU16(&h, @bitCast(inst.data.atomic_cmpxchg.flags));
                hashU32(&h, @backingInt(inst.data.atomic_cmpxchg.ptr));
                hashU32(&h, @backingInt(inst.data.atomic_cmpxchg.expected));
                hashU32(&h, @backingInt(inst.data.atomic_cmpxchg.new_val));
            },
            .call => {
                hashU8(&h, @backingInt(inst.data.call.sym_kind));
                const normalized_id: u32 = switch (inst.data.call.sym_kind) {
                    .nav => try nav_table.intern(gpa, inst.data.call.sym_id),
                    .uav, .extern_sym, .lazy_sym => inst.data.call.sym_id,
                };
                hashU32(&h, normalized_id);
                hashU32(&h, inst.data.call.args.start);
                hashU32(&h, inst.data.call.args.len);
                hashU8(&h, inst.data.call.cc);
                hashU32(&h, inst.data.call.nocapture_mask);
                hashU8(&h, @bitCast(inst.data.call.flags));
                hashU8(&h, @backingInt(inst.data.call.sysv_varargs_fp_count));
            },
            .call_indirect => {
                hashU8(&h, @backingInt(inst.data.call.sym_kind));
                hashU32(&h, inst.data.call.sym_id);
                hashU32(&h, inst.data.call.args.start);
                hashU32(&h, inst.data.call.args.len);
                hashU8(&h, inst.data.call.cc);
                hashU32(&h, inst.data.call.nocapture_mask);
                hashU8(&h, @bitCast(inst.data.call.flags));
                hashU8(&h, @backingInt(inst.data.call.sysv_varargs_fp_count));
            },
            .jmp => {
                hashU32(&h, @backingInt(inst.data.jmp.target));
                hashU32(&h, inst.data.jmp.args.start);
                hashU32(&h, inst.data.jmp.args.len);
            },
            .br_if => {
                hashU32(&h, @backingInt(inst.data.br_if.cond));
                hashU32(&h, inst.data.br_if.payload);
            },
            .br_table => {
                hashU32(&h, @backingInt(inst.data.br_table.val));
                hashU32(&h, inst.data.br_table.payload);
            },
            .ret => {
                hashU32(&h, inst.data.ret.vals.start);
                hashU32(&h, inst.data.ret.vals.len);
            },
        }
    }

    var digest: [32]u8 = undefined;
    h.final(&digest);
    return .{
        .digest = digest,
        .nav_table = nav_table,
    };
}

/// Serializes `blob` into a single contiguous little-endian byte buffer with a 64-byte
/// header and a BLAKE3 integrity checksum over the payload.
pub fn serialize(gpa: Allocator, blob: *const CachedMirBlob) Allocator.Error![]u8 {
    assert(blob.tags.len == blob.ops.len);
    assert(blob.tags.len == blob.data.len);

    const inst_count: usize = blob.tags.len;
    const extra_count: usize = blob.extra.len;
    const table_count: usize = blob.table.len;
    const patch_count: usize = blob.patches.len;

    const payload_len = checkedPayloadLen(inst_count, extra_count, table_count, patch_count) orelse
        return error.OutOfMemory;
    const total_len = std.math.add(usize, HEADER_SIZE, payload_len) catch return error.OutOfMemory;

    const buf = try gpa.alloc(u8, total_len);
    errdefer gpa.free(buf);

    // Fill payload first so we can hash it into the header.
    var off: usize = HEADER_SIZE;
    @memcpy(buf[off..][0..inst_count], blob.tags);
    off += inst_count;

    @memcpy(buf[off..][0..inst_count], blob.ops);
    off += inst_count;

    for (blob.data) |d| {
        @memcpy(buf[off..][0..INST_DATA_WIRE_SIZE], &d);
        off += INST_DATA_WIRE_SIZE;
    }

    for (blob.extra) |w| {
        std.mem.writeInt(u32, buf[off..][0..4], w, .little);
        off += 4;
    }

    for (blob.table) |t| {
        std.mem.writeInt(u32, buf[off..][0..4], t, .little);
        off += 4;
    }

    for (blob.patches) |p| {
        buf[off] = @backingInt(p.kind);
        buf[off + 1] = 0;
        buf[off + 2] = 0;
        buf[off + 3] = 0;
        std.mem.writeInt(u32, buf[off + 4 ..][0..4], p.site_index, .little);
        std.mem.writeInt(u32, buf[off + 8 ..][0..4], p.sym_index, .little);
        off += SYM_PATCH_WIRE_SIZE;
    }
    assert(off == total_len);

    // Write header fields [0..32] first so the BLAKE3 checksum covers BOTH header metadata
    // (total_stack_bytes and all counts) and payload bytes, preventing header tampering or
    // length-preserving count swaps.
    @memcpy(buf[0..8], &CACHE_MAGIC);
    std.mem.writeInt(u32, buf[8..12], CACHE_FORMAT_VERSION, .little);
    std.mem.writeInt(u32, buf[12..16], blob.total_stack_bytes, .little);
    std.mem.writeInt(u32, buf[16..20], @intCast(inst_count), .little);
    std.mem.writeInt(u32, buf[20..24], @intCast(extra_count), .little);
    std.mem.writeInt(u32, buf[24..28], @intCast(table_count), .little);
    std.mem.writeInt(u32, buf[28..32], @intCast(patch_count), .little);

    var integrity_hash: [32]u8 = undefined;
    var bh = Blake3.init(.{});
    bh.update(buf[0..32]);
    bh.update(buf[HEADER_SIZE..]);
    bh.final(&integrity_hash);
    @memcpy(buf[32..64], &integrity_hash);

    return buf;
}

/// Validates and deserializes a cached MIR byte buffer.
/// Returns `null` (without leaking) on any corruption: bad magic/version, truncated or
/// oversized buffer, checksum mismatch, unknown patch kind, or out-of-bounds indices.
pub fn deserialize(
    gpa: Allocator,
    bytes: []const u8,
    max_nav_count: usize,
    max_uav_count: usize,
) Allocator.Error!?CachedMirBlob {
    if (bytes.len < HEADER_SIZE or bytes.len > MAX_CACHE_FILE_BYTES) return null;
    if (!std.mem.eql(u8, bytes[0..8], &CACHE_MAGIC)) return null;

    const version = std.mem.readInt(u32, bytes[8..12], .little);
    if (version != CACHE_FORMAT_VERSION) return null;

    const total_stack_bytes = std.mem.readInt(u32, bytes[12..16], .little);
    const inst_count: usize = std.mem.readInt(u32, bytes[16..20], .little);
    const extra_count: usize = std.mem.readInt(u32, bytes[20..24], .little);
    const table_count: usize = std.mem.readInt(u32, bytes[24..28], .little);
    const patch_count: usize = std.mem.readInt(u32, bytes[28..32], .little);

    const expected_payload = checkedPayloadLen(inst_count, extra_count, table_count, patch_count) orelse return null;
    if (bytes.len - HEADER_SIZE != expected_payload) return null;

    var actual_hash: [32]u8 = undefined;
    var bh = Blake3.init(.{});
    bh.update(bytes[0..32]);
    bh.update(bytes[HEADER_SIZE..]);
    bh.final(&actual_hash);
    if (!std.mem.eql(u8, &actual_hash, bytes[32..64])) return null;

    const tags = try gpa.alloc(u8, inst_count);
    errdefer gpa.free(tags);
    const ops = try gpa.alloc(u8, inst_count);
    errdefer gpa.free(ops);
    const data = try gpa.alloc([INST_DATA_WIRE_SIZE]u8, inst_count);
    errdefer gpa.free(data);
    const extra = try gpa.alloc(u32, extra_count);
    errdefer gpa.free(extra);
    const table = try gpa.alloc(u32, table_count);
    errdefer gpa.free(table);
    const patches = try gpa.alloc(SymPatch, patch_count);
    errdefer gpa.free(patches);

    var off: usize = HEADER_SIZE;
    @memcpy(tags, bytes[off..][0..inst_count]);
    off += inst_count;

    @memcpy(ops, bytes[off..][0..inst_count]);
    off += inst_count;

    for (data) |*d| {
        @memcpy(d, bytes[off..][0..INST_DATA_WIRE_SIZE]);
        off += INST_DATA_WIRE_SIZE;
    }

    for (extra) |*w| {
        w.* = std.mem.readInt(u32, bytes[off..][0..4], .little);
        off += 4;
    }

    for (table) |*t| {
        const idx = std.mem.readInt(u32, bytes[off..][0..4], .little);
        if (idx >= inst_count) {
            freeBlobSlices(gpa, tags, ops, data, extra, table, patches);
            return null;
        }
        t.* = idx;
        off += 4;
    }

    for (patches) |*p| {
        const raw_kind = bytes[off];
        if (raw_kind > @backingInt(SymPatchKind.extra_mem_uav)) {
            freeBlobSlices(gpa, tags, ops, data, extra, table, patches);
            return null;
        }
        const kind: SymPatchKind = @fromBackingInt(@intCast(raw_kind));
        const site_index = std.mem.readInt(u32, bytes[off + 4 ..][0..4], .little);
        const sym_index = std.mem.readInt(u32, bytes[off + 8 ..][0..4], .little);
        off += SYM_PATCH_WIRE_SIZE;

        const valid = switch (kind) {
            .inst_nav => site_index < inst_count and sym_index < max_nav_count,
            .extra_mem_nav => (@as(u64, site_index) + 3 < extra_count) and sym_index < max_nav_count,
            .extra_mem_uav => (@as(u64, site_index) + 3 < extra_count) and sym_index < max_uav_count,
        };
        if (!valid) {
            freeBlobSlices(gpa, tags, ops, data, extra, table, patches);
            return null;
        }

        p.* = .{
            .kind = kind,
            .site_index = site_index,
            .sym_index = sym_index,
        };
    }
    assert(off == bytes.len);

    return .{
        .total_stack_bytes = total_stack_bytes,
        .tags = tags,
        .ops = ops,
        .data = data,
        .extra = extra,
        .table = table,
        .patches = patches,
    };
}

/// Serializes an AArch64 MIR blob into a single contiguous little-endian byte buffer
/// with an 84-byte `"ZESTSA64"` header and a BLAKE3 integrity checksum covering both
/// header metadata and payload bytes.
pub fn serializeA64(gpa: Allocator, blob: *const CachedA64MirBlob) Allocator.Error![]u8 {
    const total_words = std.math.add(usize, blob.body_len, std.math.add(usize, blob.pro_len, blob.epi_len) catch return error.OutOfMemory) catch
        return error.OutOfMemory;
    assert(total_words == blob.words.len);

    const payload_len = checkedA64PayloadLen(
        total_words,
        blob.literals.len,
        blob.literal_relocs.len,
        blob.nav_relocs.len,
        blob.uav_relocs.len,
        blob.lazy_relocs.len,
        blob.global_relocs.len,
    ) orelse return error.OutOfMemory;
    const total_len = std.math.add(usize, A64_HEADER_SIZE, payload_len) catch return error.OutOfMemory;

    const buf = try gpa.alloc(u8, total_len);
    errdefer gpa.free(buf);

    var off: usize = A64_HEADER_SIZE;
    for (blob.words) |w| {
        std.mem.writeInt(u32, buf[off..][0..4], w, .little);
        off += 4;
    }
    for (blob.literals) |lit| {
        std.mem.writeInt(u32, buf[off..][0..4], lit, .little);
        off += 4;
    }
    for (blob.literal_relocs) |lbl| {
        std.mem.writeInt(u32, buf[off..][0..4], lbl, .little);
        off += 4;
    }
    inline for (.{ blob.nav_relocs, blob.uav_relocs, blob.lazy_relocs, blob.global_relocs }) |relocs| {
        for (relocs) |r| {
            std.mem.writeInt(u32, buf[off..][0..4], r.label, .little);
            std.mem.writeInt(u32, buf[off + 4 ..][0..4], r.sym_index, .little);
            std.mem.writeInt(u64, buf[off + 8 ..][0..8], r.addend, .little);
            off += A64_RELOC_WIRE_SIZE;
        }
    }
    assert(off == total_len);

    @memcpy(buf[0..8], &CACHE_A64_MAGIC);
    std.mem.writeInt(u32, buf[8..12], CACHE_FORMAT_VERSION, .little);
    std.mem.writeInt(u32, buf[12..16], blob.total_stack_bytes, .little);
    std.mem.writeInt(u32, buf[16..20], blob.body_len, .little);
    std.mem.writeInt(u32, buf[20..24], blob.pro_len, .little);
    std.mem.writeInt(u32, buf[24..28], blob.epi_len, .little);
    std.mem.writeInt(u32, buf[28..32], @intCast(blob.literals.len), .little);
    std.mem.writeInt(u32, buf[32..36], @intCast(blob.literal_relocs.len), .little);
    std.mem.writeInt(u32, buf[36..40], @intCast(blob.nav_relocs.len), .little);
    std.mem.writeInt(u32, buf[40..44], @intCast(blob.uav_relocs.len), .little);
    std.mem.writeInt(u32, buf[44..48], @intCast(blob.lazy_relocs.len), .little);
    std.mem.writeInt(u32, buf[48..52], @intCast(blob.global_relocs.len), .little);

    var integrity_hash: [32]u8 = undefined;
    var bh = Blake3.init(.{});
    bh.update(buf[0..52]);
    bh.update(buf[A64_HEADER_SIZE..]);
    bh.final(&integrity_hash);
    @memcpy(buf[52..84], &integrity_hash);

    return buf;
}

/// Validates and deserializes a cached AArch64 MIR byte buffer.
/// Returns `null` (with zero leaks) on any corruption: bad/x86_64 magic, wrong version,
/// truncated or oversized buffer, BLAKE3 checksum mismatch, or out-of-bounds label/symbol index.
pub fn deserializeA64(
    gpa: Allocator,
    bytes: []const u8,
    max_nav_count: usize,
    max_uav_count: usize,
    max_lazy_count: usize,
    max_extern_count: usize,
) Allocator.Error!?CachedA64MirBlob {
    if (bytes.len < A64_HEADER_SIZE or bytes.len > MAX_CACHE_FILE_BYTES) return null;
    if (!std.mem.eql(u8, bytes[0..8], &CACHE_A64_MAGIC)) return null;

    const version = std.mem.readInt(u32, bytes[8..12], .little);
    if (version != CACHE_FORMAT_VERSION) return null;

    const total_stack_bytes = std.mem.readInt(u32, bytes[12..16], .little);
    const body_len = std.mem.readInt(u32, bytes[16..20], .little);
    const pro_len = std.mem.readInt(u32, bytes[20..24], .little);
    const epi_len = std.mem.readInt(u32, bytes[24..28], .little);
    const literals_len: usize = std.mem.readInt(u32, bytes[28..32], .little);
    const literal_relocs_len: usize = std.mem.readInt(u32, bytes[32..36], .little);
    const nav_relocs_len: usize = std.mem.readInt(u32, bytes[36..40], .little);
    const uav_relocs_len: usize = std.mem.readInt(u32, bytes[40..44], .little);
    const lazy_relocs_len: usize = std.mem.readInt(u32, bytes[44..48], .little);
    const global_relocs_len: usize = std.mem.readInt(u32, bytes[48..52], .little);

    const total_words = std.math.add(usize, body_len, std.math.add(usize, pro_len, epi_len) catch return null) catch return null;
    const expected_payload = checkedA64PayloadLen(
        total_words,
        literals_len,
        literal_relocs_len,
        nav_relocs_len,
        uav_relocs_len,
        lazy_relocs_len,
        global_relocs_len,
    ) orelse return null;
    if (bytes.len - A64_HEADER_SIZE != expected_payload) return null;

    var actual_hash: [32]u8 = undefined;
    var bh = Blake3.init(.{});
    bh.update(bytes[0..52]);
    bh.update(bytes[A64_HEADER_SIZE..]);
    bh.final(&actual_hash);
    if (!std.mem.eql(u8, &actual_hash, bytes[52..84])) return null;

    var ok = false;
    const words = try gpa.alloc(u32, total_words);
    defer if (!ok) gpa.free(words);
    const literals = try gpa.alloc(u32, literals_len);
    defer if (!ok) gpa.free(literals);
    const literal_relocs = try gpa.alloc(u32, literal_relocs_len);
    defer if (!ok) gpa.free(literal_relocs);
    const nav_relocs = try gpa.alloc(A64Reloc, nav_relocs_len);
    defer if (!ok) gpa.free(nav_relocs);
    const uav_relocs = try gpa.alloc(A64Reloc, uav_relocs_len);
    defer if (!ok) gpa.free(uav_relocs);
    const lazy_relocs = try gpa.alloc(A64Reloc, lazy_relocs_len);
    defer if (!ok) gpa.free(lazy_relocs);
    const global_relocs = try gpa.alloc(A64Reloc, global_relocs_len);
    defer if (!ok) gpa.free(global_relocs);

    var off: usize = A64_HEADER_SIZE;
    for (words) |*w| {
        w.* = std.mem.readInt(u32, bytes[off..][0..4], .little);
        off += 4;
    }
    for (literals) |*lit| {
        lit.* = std.mem.readInt(u32, bytes[off..][0..4], .little);
        off += 4;
    }
    for (literal_relocs) |*lbl| {
        const label = std.mem.readInt(u32, bytes[off..][0..4], .little);
        if (label >= body_len) return null;
        lbl.* = label;
        off += 4;
    }

    const reloc_slices = .{
        .{ nav_relocs, max_nav_count },
        .{ uav_relocs, max_uav_count },
        .{ lazy_relocs, max_lazy_count },
        .{ global_relocs, max_extern_count },
    };
    inline for (reloc_slices) |pair| {
        const dst = pair[0];
        const max_sym = pair[1];
        for (dst) |*r| {
            const label = std.mem.readInt(u32, bytes[off..][0..4], .little);
            const sym_index = std.mem.readInt(u32, bytes[off + 4 ..][0..4], .little);
            const addend = std.mem.readInt(u64, bytes[off + 8 ..][0..8], .little);
            off += A64_RELOC_WIRE_SIZE;
            if (label >= body_len or sym_index >= max_sym) return null;
            r.* = .{ .label = label, .sym_index = sym_index, .addend = addend };
        }
    }
    assert(off == bytes.len);

    ok = true;
    return .{
        .total_stack_bytes = total_stack_bytes,
        .body_len = body_len,
        .pro_len = pro_len,
        .epi_len = epi_len,
        .words = words,
        .literals = literals,
        .literal_relocs = literal_relocs,
        .nav_relocs = nav_relocs,
        .uav_relocs = uav_relocs,
        .lazy_relocs = lazy_relocs,
        .global_relocs = global_relocs,
    };
}

/// Formats the relative cache path `zest_ssa_v1/<xx>/<64-hex>.bin` into `out_buf`.
pub fn formatCacheRelPath(digest: *const [32]u8, out_buf: *[96]u8) []const u8 {
    const hex = std.fmt.bytesToHex(digest.*, .lower);
    return std.fmt.bufPrint(out_buf, "{s}/{s}/{s}.bin", .{
        CACHE_SUBDIR,
        hex[0..2],
        hex[0..64],
    }) catch unreachable;
}

/// Shared single-`pread` bounded file reader for cache hits.
///
/// Why/How: Opens the file, checks `stat()` for regular file and bounded size
/// (`min_size ..= MAX_CACHE_FILE_BYTES`) before allocating exact `size` bytes,
/// and reads via positional `readPositional` until `size` bytes are filled. That
/// completes a warm cache hit in a single `pread` syscall without `readFileAlloc`'s
/// extra EOF `read` syscall. Returns `null` on cache miss, corrupt/oversized/non-file
/// entry, or any non-OOM I/O error.
fn readCacheFile(
    gpa: Allocator,
    io: std.Io,
    cache_root_dir: std.Io.Dir,
    digest: *const [32]u8,
    min_size: usize,
) Allocator.Error!?[]u8 {
    var path_buf: [96]u8 = undefined;
    const rel_path = formatCacheRelPath(digest, &path_buf);

    var file = cache_root_dir.openFile(io, rel_path, .{}) catch return null;
    defer file.close(io);

    const st = file.stat(io) catch return null;
    if (st.kind != .file) return null;
    if (st.size < min_size or st.size > MAX_CACHE_FILE_BYTES) return null;
    const file_size: usize = @intCast(st.size);

    const file_bytes = try gpa.alloc(u8, file_size);
    errdefer gpa.free(file_bytes);

    var off: usize = 0;
    while (off < file_size) {
        const n = file.readPositional(io, &.{file_bytes[off..]}, off) catch {
            gpa.free(file_bytes);
            return null;
        };
        if (n == 0) {
            gpa.free(file_bytes);
            return null;
        }
        off += n;
    }

    return file_bytes;
}

/// Shared atomic temp-file-then-rename writer for cache entries.
///
/// Why/How: Tries `writeFile` directly first and only calls `createDirPath` when
/// `writeFile` returns `error.FileNotFound`. This is 100% stateless — safe across
/// arbitrary `cache_root_dir` handles, test `tmpDir`s, and deleted directories — while
/// eliminating redundant `mkdirat`/`fstatat` syscalls on ~99.9% of saves once the 256
/// bucket directories exist. Non-OOM I/O errors are ignored so a read-only cache
/// directory or concurrent race never breaks compilation.
fn writeCacheFile(
    io: std.Io,
    cache_root_dir: std.Io.Dir,
    digest: *const [32]u8,
    encoded: []const u8,
) void {
    const hex = std.fmt.bytesToHex(digest.*, .lower);

    var rand_bytes: [8]u8 = undefined;
    io.random(&rand_bytes);
    const rand_hex = std.fmt.bytesToHex(rand_bytes, .lower);

    var tmp_buf: [128]u8 = undefined;
    const tmp_path = std.fmt.bufPrint(&tmp_buf, "{s}/{s}/{s}.tmp.{s}", .{
        CACHE_SUBDIR,
        hex[0..2],
        hex[0..64],
        rand_hex[0..16],
    }) catch unreachable;

    var final_buf: [96]u8 = undefined;
    const final_path = formatCacheRelPath(digest, &final_buf);

    cache_root_dir.writeFile(io, .{ .sub_path = tmp_path, .data = encoded }) catch |err| switch (err) {
        error.FileNotFound => {
            var dir_buf: [32]u8 = undefined;
            const bucket_dir = std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{
                CACHE_SUBDIR,
                hex[0..2],
            }) catch unreachable;
            cache_root_dir.createDirPath(io, bucket_dir) catch return;
            cache_root_dir.writeFile(io, .{ .sub_path = tmp_path, .data = encoded }) catch {
                cache_root_dir.deleteFile(io, tmp_path) catch {};
                return;
            };
        },
        else => {
            cache_root_dir.deleteFile(io, tmp_path) catch {};
            return;
        },
    };

    std.Io.Dir.rename(cache_root_dir, tmp_path, cache_root_dir, final_path, io) catch {
        cache_root_dir.deleteFile(io, tmp_path) catch {};
        return;
    };
}

/// Loads and validates a cached x86_64 MIR blob from `cache_root_dir`.
pub fn loadFromDir(
    gpa: Allocator,
    io: std.Io,
    cache_root_dir: std.Io.Dir,
    digest: *const [32]u8,
    max_nav_count: usize,
    max_uav_count: usize,
) Allocator.Error!?CachedMirBlob {
    const file_bytes = (try readCacheFile(gpa, io, cache_root_dir, digest, HEADER_SIZE)) orelse return null;
    defer gpa.free(file_bytes);
    return deserialize(gpa, file_bytes, max_nav_count, max_uav_count);
}

/// Atomically writes an x86_64 MIR blob into `cache_root_dir`.
pub fn saveToDir(
    gpa: Allocator,
    io: std.Io,
    cache_root_dir: std.Io.Dir,
    digest: *const [32]u8,
    blob: *const CachedMirBlob,
) Allocator.Error!void {
    const encoded = try serialize(gpa, blob);
    defer gpa.free(encoded);
    writeCacheFile(io, cache_root_dir, digest, encoded);
}

/// Loads and validates a cached AArch64 MIR blob from `cache_root_dir`.
pub fn loadA64FromDir(
    gpa: Allocator,
    io: std.Io,
    cache_root_dir: std.Io.Dir,
    digest: *const [32]u8,
    max_nav_count: usize,
    max_uav_count: usize,
    max_lazy_count: usize,
    max_extern_count: usize,
) Allocator.Error!?CachedA64MirBlob {
    const file_bytes = (try readCacheFile(gpa, io, cache_root_dir, digest, A64_HEADER_SIZE)) orelse return null;
    defer gpa.free(file_bytes);
    return deserializeA64(gpa, file_bytes, max_nav_count, max_uav_count, max_lazy_count, max_extern_count);
}

/// Atomically writes an AArch64 MIR blob into `cache_root_dir`.
pub fn saveA64ToDir(
    gpa: Allocator,
    io: std.Io,
    cache_root_dir: std.Io.Dir,
    digest: *const [32]u8,
    blob: *const CachedA64MirBlob,
) Allocator.Error!void {
    const encoded = try serializeA64(gpa, blob);
    defer gpa.free(encoded);
    writeCacheFile(io, cache_root_dir, digest, encoded);
}

fn checkedA64PayloadLen(
    total_words: usize,
    literals_len: usize,
    literal_relocs_len: usize,
    nav_relocs_len: usize,
    uav_relocs_len: usize,
    lazy_relocs_len: usize,
    global_relocs_len: usize,
) ?usize {
    const u32_count = std.math.add(
        usize,
        total_words,
        std.math.add(usize, literals_len, literal_relocs_len) catch return null,
    ) catch return null;
    const reloc_count = std.math.add(
        usize,
        std.math.add(usize, nav_relocs_len, uav_relocs_len) catch return null,
        std.math.add(usize, lazy_relocs_len, global_relocs_len) catch return null,
    ) catch return null;
    const u32_bytes = std.math.mul(usize, u32_count, 4) catch return null;
    const reloc_bytes = std.math.mul(usize, reloc_count, A64_RELOC_WIRE_SIZE) catch return null;
    return std.math.add(usize, u32_bytes, reloc_bytes) catch return null;
}

fn checkedPayloadLen(
    inst_count: usize,
    extra_count: usize,
    table_count: usize,
    patch_count: usize,
) ?usize {
    const inst_bytes = std.math.mul(usize, inst_count, 2 + INST_DATA_WIRE_SIZE) catch return null;
    const extra_bytes = std.math.mul(usize, extra_count, 4) catch return null;
    const table_bytes = std.math.mul(usize, table_count, 4) catch return null;
    const patch_bytes = std.math.mul(usize, patch_count, SYM_PATCH_WIRE_SIZE) catch return null;
    const s1 = std.math.add(usize, inst_bytes, extra_bytes) catch return null;
    const s2 = std.math.add(usize, s1, table_bytes) catch return null;
    return std.math.add(usize, s2, patch_bytes) catch return null;
}

fn freeBlobSlices(
    gpa: Allocator,
    tags: []u8,
    ops: []u8,
    data: [][INST_DATA_WIRE_SIZE]u8,
    extra: []u32,
    table: []u32,
    patches: []SymPatch,
) void {
    gpa.free(tags);
    gpa.free(ops);
    gpa.free(data);
    gpa.free(extra);
    gpa.free(table);
    gpa.free(patches);
}

inline fn hashBool(h: *Blake3, v: bool) void {
    const b: [1]u8 = .{@intFromBool(v)};
    h.update(&b);
}

inline fn hashU8(h: *Blake3, v: u8) void {
    const b: [1]u8 = .{v};
    h.update(&b);
}

inline fn hashU16(h: *Blake3, v: u16) void {
    var b: [2]u8 = undefined;
    std.mem.writeInt(u16, &b, v, .little);
    h.update(&b);
}

inline fn hashU32(h: *Blake3, v: u32) void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    h.update(&b);
}

inline fn hashI32(h: *Blake3, v: i32) void {
    hashU32(h, @bitCast(v));
}

inline fn hashU64(h: *Blake3, v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    h.update(&b);
}
