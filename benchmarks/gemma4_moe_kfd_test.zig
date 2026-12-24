//! Live AMD `gfx90c` `/dev/kfd` numerical parity & performance test for Gemma-4 26B-A4B MoE
//! Layer 0 (sliding attention) and Layer 5 (global attention) using ALL 9 pure Core Zest
//! (`-fzest`-verified, `.zest`) zero-LLVM `ZestSSA -> AMDGCN (.hsaco)` compute kernels.
//!
//! Why: Verifies end-to-end that all 9 `benchmarks/gpu_kernels_src/gemma4/*.zest` kernels
//! compiled via `-fzest` + `ZEST_SSA_AMDGCN=1` execute real 485 MiB quantized Gemma-4 MoE
//! weights directly out of zero-copy `KFD USERPTR` cached host RAM via the hardware AQL
//! ring + MMIO doorbell with `cos_sim = 1.00000000`, `max_err < 1e-4`, and exact Top-8
//! expert IDs — with zero Vulkan, zero ROCm, zero LLVM, and zero libc.
//!
//! Run:
//!   timeout -k 2s 120s ./zest-out/bin/zest test -OReleaseFast --zig-lib-dir lib benchmarks/gemma4_moe_kfd_test.zig

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const testing = std.testing;
const kfd = std.zest.gpu.kfd;
const gk = std.zest.gpu.kernel;

const default_weights_path = "/home/phil/scratch/zest-work/gemma4_moe_weights_q4_f16.bin";
const default_embed_path = "/home/phil/scratch/zest-work/gemma4_moe_embed_q4_f16.bin";
const default_hsaco_dir = "/home/phil/scratch/zest-work/gemma4_kfd_zest_f16";

const MoEConfig = struct {
    pub const embed_dim: u32 = 2816;
    pub const standard_mlp_dim: u32 = 2112;
    pub const expert_mlp_dim: u32 = 704;
    pub const num_experts: u32 = 128;
    pub const top_k_experts: u32 = 8;
    pub const vocab_size: u32 = 262144;
    pub const max_seq_len: u32 = 16;
    pub const rms_norm_eps: f32 = 1e-6;
    pub const attn_scale: f32 = 1.0;
    pub const softmax_eps: f32 = 1e-10;
    pub const router_prune_thresh: f32 = 0.05;
};

/// Parameterized byte offsets for one Gemma-4 MoE decoder layer (sliding or global),
/// matching `convert_gemma4_moe.py` and `benchmarks/gemma4_moe_run.zig`.
const LayerLayout = struct {
    is_global: bool,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    q_dim: u32,
    kv_dim: u32,
    rotary_pairs: u32,
    rope_theta: f32,

    wq_packed: usize,
    wk_packed: usize,
    wv_packed: usize,
    wo_packed: usize,
    w_gate_packed: usize,
    w_up_packed: usize,
    w_down_packed: usize,
    w_router_packed: usize,
    experts_gate_up_packed: usize,
    experts_down_packed: usize,

    wq_scales: usize,
    wk_scales: usize,
    wv_scales: usize,
    wo_scales: usize,
    w_gate_scales: usize,
    w_up_scales: usize,
    w_down_scales: usize,
    w_router_scales: usize,
    experts_gate_up_scales: usize,
    experts_down_scales: usize,

    input_layernorm: usize,
    post_attention_layernorm: usize,
    pre_feedforward_layernorm: usize,
    pre_feedforward_layernorm_2: usize,
    post_feedforward_layernorm: usize,
    post_feedforward_layernorm_1: usize,
    post_feedforward_layernorm_2: usize,
    q_norm: usize,
    k_norm: usize,
    router_scale: usize,
    router_per_expert_scale: usize,
    layer_scalar: usize,

    raw_size: usize,
    aligned_size: usize,

    pub fn make(comptime is_global: bool) LayerLayout {
        const heads: u32 = 16;
        const head_dim: u32 = if (is_global) 512 else 256;
        const kv_heads: u32 = if (is_global) 2 else 8;
        const q_dim: u32 = heads * head_dim;
        const kv_dim: u32 = kv_heads * head_dim;
        const rotary_pairs: u32 = if (is_global) 64 else head_dim / 2;
        const rope_theta: f32 = if (is_global) 1_000_000.0 else 10_000.0;

        const emb: usize = MoEConfig.embed_dim;
        const s_mlp: usize = MoEConfig.standard_mlp_dim;
        const e_mlp: usize = MoEConfig.expert_mlp_dim;
        const n_exp: usize = MoEConfig.num_experts;

        const wq_n: usize = @as(usize, q_dim) * emb;
        const wk_n: usize = @as(usize, kv_dim) * emb;
        const wv_n: usize = if (is_global) 0 else wk_n;
        const wo_n: usize = emb * q_dim;
        const wg_n: usize = s_mlp * emb;
        const wu_n: usize = s_mlp * emb;
        const wd_n: usize = emb * s_mlp;
        const wr_n: usize = n_exp * emb;
        const egu_n: usize = n_exp * (e_mlp * 2) * emb;
        const ed_n: usize = n_exp * emb * e_mlp;

        const wq_p: usize = 0;
        const wk_p: usize = wq_p + wq_n / 2;
        const wv_p: usize = wk_p + wk_n / 2;
        const wo_p: usize = wv_p + wv_n / 2;
        const wg_p: usize = wo_p + wo_n / 2;
        const wu_p: usize = wg_p + wg_n / 2;
        const wd_p: usize = wu_p + wu_n / 2;
        const wr_p: usize = wd_p + wd_n / 2;
        const egu_p: usize = wr_p + wr_n / 2;
        const ed_p: usize = egu_p + egu_n / 2;
        const scales_base: usize = ed_p + ed_n / 2;

        const wq_s: usize = scales_base;
        const wk_s: usize = wq_s + (wq_n / 32) * 2;
        const wv_s: usize = wk_s + (wk_n / 32) * 2;
        const wo_s: usize = wv_s + (wv_n / 32) * 2;
        const wg_s: usize = wo_s + (wo_n / 32) * 2;
        const wu_s: usize = wg_s + (wg_n / 32) * 2;
        const wd_s: usize = wu_s + (wu_n / 32) * 2;
        const wr_s: usize = wd_s + (wd_n / 32) * 2;
        const egu_s: usize = wr_s + (wr_n / 32) * 2;
        const ed_s: usize = egu_s + (egu_n / 32) * 2;
        const unchanged: usize = ed_s + (ed_n / 32) * 2;

        const in_ln = unchanged;
        const pa_ln = in_ln + emb * 4;
        const pre_ln = pa_ln + emb * 4;
        const pre_ln2 = pre_ln + emb * 4;
        const post_ln = pre_ln2 + emb * 4;
        const post_ln1 = post_ln + emb * 4;
        const post_ln2 = post_ln1 + emb * 4;
        const qn = post_ln2 + emb * 4;
        const kn = qn + @as(usize, head_dim) * 4;
        const rs = kn + @as(usize, head_dim) * 4;
        const rpe = rs + emb * 4;
        const ls = rpe + n_exp * 4;
        const raw = ls + 4;
        const aligned = std.mem.alignForward(usize, raw, 4096);

        return .{
            .is_global = is_global,
            .heads = heads,
            .kv_heads = kv_heads,
            .head_dim = head_dim,
            .q_dim = q_dim,
            .kv_dim = kv_dim,
            .rotary_pairs = rotary_pairs,
            .rope_theta = rope_theta,
            .wq_packed = wq_p,
            .wk_packed = wk_p,
            .wv_packed = wv_p,
            .wo_packed = wo_p,
            .w_gate_packed = wg_p,
            .w_up_packed = wu_p,
            .w_down_packed = wd_p,
            .w_router_packed = wr_p,
            .experts_gate_up_packed = egu_p,
            .experts_down_packed = ed_p,
            .wq_scales = wq_s,
            .wk_scales = wk_s,
            .wv_scales = wv_s,
            .wo_scales = wo_s,
            .w_gate_scales = wg_s,
            .w_up_scales = wu_s,
            .w_down_scales = wd_s,
            .w_router_scales = wr_s,
            .experts_gate_up_scales = egu_s,
            .experts_down_scales = ed_s,
            .input_layernorm = in_ln,
            .post_attention_layernorm = pa_ln,
            .pre_feedforward_layernorm = pre_ln,
            .pre_feedforward_layernorm_2 = pre_ln2,
            .post_feedforward_layernorm = post_ln,
            .post_feedforward_layernorm_1 = post_ln1,
            .post_feedforward_layernorm_2 = post_ln2,
            .q_norm = qn,
            .k_norm = kn,
            .router_scale = rs,
            .router_per_expert_scale = rpe,
            .layer_scalar = ls,
            .raw_size = raw,
            .aligned_size = aligned,
        };
    }

    pub const sliding: LayerLayout = make(false);
    pub const global: LayerLayout = make(true);

    pub fn fileOffset(layer_idx: usize) u64 {
        var off: u64 = 0;
        for (0..layer_idx) |i| {
            off += if (i % 6 == 5) global.aligned_size else sliding.aligned_size;
        }
        return off;
    }
};

// --- Exact push-constant / kernarg structs matching `benchmarks/gpu_kernels_src/gemma4/*.zest` ---

const Gemma4Q4GemvPush = extern struct {
    packed_w: gk.ConstGlobalSlice(u32),
    scales: gk.ConstGlobalSlice(u16),
    x: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    rows: u32,
    cols: u32,
};

const MoeGateUpPush = extern struct {
    packed_w: gk.ConstGlobalSlice(u32),
    scales: gk.ConstGlobalSlice(u16),
    x: gk.ConstGlobalSlice(f32),
    top_idx: gk.ConstGlobalSlice(u32),
    top_weights: gk.ConstGlobalSlice(f32),
    act_out: gk.GlobalSlice(f32),
    expert_mlp_dim: u32,
    embed_dim: u32,
    top_k: u32,
    num_experts: u32,
};

const MoeDownSumPush = extern struct {
    packed_w: gk.ConstGlobalSlice(u32),
    scales: gk.ConstGlobalSlice(u16),
    act: gk.ConstGlobalSlice(f32),
    top_idx: gk.ConstGlobalSlice(u32),
    top_weights: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    embed_dim: u32,
    expert_mlp_dim: u32,
    top_k: u32,
    num_experts: u32,
};

const Gemma4RmsNormPush = extern struct {
    x: gk.ConstGlobalSlice(f32),
    w: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    n: u32,
    eps: f32,
    has_weight: u32,
    extra_scale: f32,
};

const Gemma4RopeQkNormPush = extern struct {
    q: gk.GlobalSlice(f32),
    k: gk.ConstGlobalSlice(f32),
    v: gk.ConstGlobalSlice(f32),
    q_norm: gk.ConstGlobalSlice(f32),
    k_norm: gk.ConstGlobalSlice(f32),
    k_cache: gk.GlobalSlice(f32),
    v_cache: gk.GlobalSlice(f32),
    dims_packed: u32,
    pos: u32,
    eps: f32,
    inv_theta_log: f32,
};

const Gemma4AttnDecodePush = extern struct {
    q: gk.ConstGlobalSlice(f32),
    k_cache: gk.ConstGlobalSlice(f32),
    v_cache: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    scale: f32,
    softmax_eps: f32,
};

const Gemma4GeGluPush = extern struct {
    gate: gk.ConstGlobalSlice(f32),
    up: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    n: u32,
    pad: u32 = 0,
};

const Gemma4RouterPush = extern struct {
    logits: gk.ConstGlobalSlice(f32),
    per_expert_scale: gk.ConstGlobalSlice(f32),
    top_idx: gk.GlobalSlice(u32),
    top_weights: gk.GlobalSlice(f32),
    num_experts: u32,
    top_k: u32,
    prune_thresh: f32,
    softmax_eps: f32,
};

const Gemma4ResidualScalePush = extern struct {
    a: gk.ConstGlobalSlice(f32),
    b: gk.ConstGlobalSlice(f32),
    scalar: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    n: u32,
    use_scalar: u32,
};

const Gemma4ArgmaxPush = extern struct {
    in_vals: gk.ConstGlobalSlice(f32),
    in_idx: gk.ConstGlobalSlice(u32),
    out_vals: gk.GlobalSlice(f32),
    out_idx: gk.GlobalSlice(u32),
    n: u32,
    num_wgs: u32,
    stage: u32,
    _pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Gemma4GeGluPush) == 56);
    std.debug.assert(@sizeOf(Gemma4RmsNormPush) == 64);
    std.debug.assert(@sizeOf(Gemma4ResidualScalePush) == 72);
    std.debug.assert(@sizeOf(Gemma4Q4GemvPush) == 72);
    std.debug.assert(@sizeOf(Gemma4RouterPush) == 80);
    std.debug.assert(@sizeOf(Gemma4ArgmaxPush) == 80);
    std.debug.assert(@sizeOf(Gemma4AttnDecodePush) == 88);
    std.debug.assert(@sizeOf(MoeGateUpPush) == 112);
    std.debug.assert(@sizeOf(MoeDownSumPush) == 112);
    std.debug.assert(@sizeOf(Gemma4RopeQkNormPush) == 128);
}

/// Packs `(n_q_heads, n_kv_heads, head_dim, rotary_pairs)` into 32 bits matching
/// `gemma4_rope_qknorm.zest`: `[0..6]=n_q_heads`, `[6..12]=n_kv_heads`,
/// `[12..23]=head_dim`, `[23..32]=rotary_pairs`.
fn packRopeDims(n_q_heads: u32, n_kv_heads: u32, head_dim: u32, rotary_pairs: u32) !u32 {
    if (n_q_heads > 0x3f or n_kv_heads > 0x3f or head_dim > 0x7ff or rotary_pairs > 0x1ff) {
        return error.RopeDimsOverflow;
    }
    return n_q_heads | (n_kv_heads << 6) | (head_dim << 12) | (rotary_pairs << 23);
}

const KfdKernels = struct {
    mods: [10]kfd.HsacoModule,
    q4_gemv: kfd.HsacoKernel,
    moe_gate_up: kfd.HsacoKernel,
    moe_down_sum: kfd.HsacoKernel,
    rmsnorm: kfd.HsacoKernel,
    rope_qknorm: kfd.HsacoKernel,
    attn_decode: kfd.HsacoKernel,
    geglu: kfd.HsacoKernel,
    router_top8: kfd.HsacoKernel,
    residual_scale: kfd.HsacoKernel,
    argmax: kfd.HsacoKernel,

    const names = [10][]const u8{
        "gemma4_q4_gemv",
        "gemma4_moe_gate_up_geglu",
        "gemma4_moe_down_sum",
        "gemma4_rmsnorm",
        "gemma4_rope_qknorm",
        "gemma4_attn_decode",
        "gemma4_geglu",
        "gemma4_router_top8",
        "gemma4_residual_scale",
        "gemma4_argmax",
    };

    fn loadAll(gpa: std.mem.Allocator, dev: *kfd.KfdDevice, dir: []const u8) !KfdKernels {
        var mods: [10]kfd.HsacoModule = undefined;
        var loaded: usize = 0;
        errdefer for (0..loaded) |i| mods[i].deinit(dev);

        var path_buf: [512]u8 = undefined;
        for (names, 0..) |name, i| {
            const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}.hsaco", .{ dir, name }, 0);
            const bytes = try readEntireFileAlloc(gpa, path);
            defer gpa.free(bytes);
            mods[i] = try dev.loadHsaco(bytes);
            loaded += 1;
        }
        return .{
            .mods = mods,
            .q4_gemv = try mods[0].getKernel("main"),
            .moe_gate_up = try mods[1].getKernel("main"),
            .moe_down_sum = try mods[2].getKernel("main"),
            .rmsnorm = try mods[3].getKernel("main"),
            .rope_qknorm = try mods[4].getKernel("main"),
            .attn_decode = try mods[5].getKernel("main"),
            .geglu = try mods[6].getKernel("main"),
            .router_top8 = try mods[7].getKernel("main"),
            .residual_scale = try mods[8].getKernel("main"),
            .argmax = try mods[9].getKernel("main"),
        };
    }

    fn deinit(self: *KfdKernels, dev: *kfd.KfdDevice) void {
        for (&self.mods) |*m| m.deinit(dev);
    }
};

/// Single page-aligned cached host slab registered via `KFD USERPTR` holding all activations
/// and KV cache for one layer, giving CPU and GPU identical virtual addresses with zero copies.
const KfdActivations = struct {
    pages: []align(4096) u8,
    gpu_buf: kfd.KfdBuffer,

    x_in: []f32,
    norm_x: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    k_cache: []f32,
    v_cache: []f32,
    attn_out: []f32,
    proj_attn_out: []f32,
    local_x: []f32,
    shared_in: []f32,
    shared_h1: []f32,
    shared_h2: []f32,
    shared_act: []f32,
    shared_mlp_out: []f32,
    shared_h1_norm: []f32,
    router_in: []f32,
    router_logits: []f32,
    top_idx: []u32,
    top_weights: []f32,
    moe_in: []f32,
    exp_act: []f32,
    moe_out: []f32,
    moe_out_norm: []f32,
    combined_ffn: []f32,
    ffn_out: []f32,
    out: []f32,

    fn init(dev: *kfd.KfdDevice) !KfdActivations {
        const slab_bytes: usize = 2 * 1024 * 1024;
        const pages = try mmapHostPages(slab_bytes);
        errdefer munmapHostPages(pages);
        @memset(pages, 0);

        var gpu_buf = try dev.registerUserPtrNonCoherent(pages);
        errdefer dev.freeBuffer(&gpu_buf);

        var cursor: usize = 0;
        const allocF32 = struct {
            fn f(base: []align(4096) u8, cur: *usize, len: usize) []f32 {
                cur.* = std.mem.alignForward(usize, cur.*, 64);
                const ptr: [*]f32 = @ptrCast(@alignCast(base.ptr + cur.*));
                cur.* += len * @sizeOf(f32);
                return ptr[0..len];
            }
        }.f;
        const allocU32 = struct {
            fn f(base: []align(4096) u8, cur: *usize, len: usize) []u32 {
                cur.* = std.mem.alignForward(usize, cur.*, 64);
                const ptr: [*]u32 = @ptrCast(@alignCast(base.ptr + cur.*));
                cur.* += len * @sizeOf(u32);
                return ptr[0..len];
            }
        }.f;

        const max_q_dim: usize = LayerLayout.global.q_dim; // 8192
        const max_kv_dim: usize = LayerLayout.sliding.kv_dim; // 2048

        return .{
            .pages = pages,
            .gpu_buf = gpu_buf,
            .x_in = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .norm_x = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .q = allocF32(pages, &cursor, max_q_dim),
            .k = allocF32(pages, &cursor, max_kv_dim),
            .v = allocF32(pages, &cursor, max_kv_dim),
            .k_cache = allocF32(pages, &cursor, @as(usize, MoEConfig.max_seq_len) * max_kv_dim),
            .v_cache = allocF32(pages, &cursor, @as(usize, MoEConfig.max_seq_len) * max_kv_dim),
            .attn_out = allocF32(pages, &cursor, max_q_dim),
            .proj_attn_out = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .local_x = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .shared_in = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .shared_h1 = allocF32(pages, &cursor, MoEConfig.standard_mlp_dim),
            .shared_h2 = allocF32(pages, &cursor, MoEConfig.standard_mlp_dim),
            .shared_act = allocF32(pages, &cursor, MoEConfig.standard_mlp_dim),
            .shared_mlp_out = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .shared_h1_norm = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .router_in = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .router_logits = allocF32(pages, &cursor, MoEConfig.num_experts),
            .top_idx = allocU32(pages, &cursor, MoEConfig.top_k_experts),
            .top_weights = allocF32(pages, &cursor, MoEConfig.top_k_experts),
            .moe_in = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .exp_act = allocF32(pages, &cursor, @as(usize, MoEConfig.top_k_experts) * MoEConfig.expert_mlp_dim),
            .moe_out = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .moe_out_norm = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .combined_ffn = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .ffn_out = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .out = allocF32(pages, &cursor, MoEConfig.embed_dim),
        };
    }

    fn deinit(self: *KfdActivations, dev: *kfd.KfdDevice) void {
        dev.freeBuffer(&self.gpu_buf);
        munmapHostPages(self.pages);
    }

    fn zeroKv(self: *KfdActivations) void {
        @memset(self.k_cache, 0.0);
        @memset(self.v_cache, 0.0);
    }

    inline fn gSlice(comptime T: type, slice: []T) gk.GlobalSlice(T) {
        return gk.GlobalSlice(T).init(@intFromPtr(slice.ptr), @intCast(slice.len));
    }

    inline fn cgSlice(comptime T: type, slice: []const T) gk.ConstGlobalSlice(T) {
        return gk.ConstGlobalSlice(T).init(@intFromPtr(slice.ptr), @intCast(slice.len));
    }

    inline fn cgWeight(comptime T: type, base_va: u64, byte_off: usize, elem_len: usize) gk.ConstGlobalSlice(T) {
        return gk.ConstGlobalSlice(T).init(base_va + byte_off, @intCast(elem_len));
    }
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    const rc = linux.clock_gettime(.MONOTONIC, &ts);
    if (linux.errno(rc) != .SUCCESS) return 0;
    return @as(u64, @intCast(@max(ts.sec, 0))) * 1_000_000_000 + @as(u64, @intCast(@max(ts.nsec, 0)));
}

fn mmapHostPages(byte_len: usize) ![]align(4096) u8 {
    const rc = linux.mmap(
        null,
        byte_len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (linux.errno(rc) != .SUCCESS) return error.OutOfMemory;
    const ptr: [*]align(4096) u8 = @ptrFromInt(rc);
    return ptr[0..byte_len];
}

fn munmapHostPages(slice: []align(4096) u8) void {
    _ = linux.munmap(slice.ptr, slice.len);
}

fn readEntireFileAlloc(gpa: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
    const fd_rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return error.FileNotFound;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    const end_rc = linux.lseek(fd, 0, linux.SEEK.END);
    if (linux.errno(end_rc) != .SUCCESS) return error.IoError;
    const size: usize = @intCast(end_rc);
    const buf = try gpa.alloc(u8, size);
    errdefer gpa.free(buf);
    try preadExact(fd, buf, 0);
    return buf;
}

fn preadExact(fd: linux.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(dst.len - done, 64 * 1024 * 1024);
        const rc = linux.pread(fd, dst.ptr + done, want, @intCast(offset + done));
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS or rc == 0) return error.UnexpectedEof;
        done += rc;
    }
}

fn loadTokenEmbedding(embed_path: [*:0]const u8, token_id: u32, out: []f32) !void {
    const fd_rc = linux.open(embed_path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return error.FileNotFound;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    const row_packed_bytes = MoEConfig.embed_dim / 2;
    const row_blocks = MoEConfig.embed_dim / 32;
    const scales_table_off: u64 = @as(u64, MoEConfig.vocab_size) * row_packed_bytes;

    var packed_row: [row_packed_bytes]u8 = undefined;
    var scale_bytes: [row_blocks * 2]u8 = undefined;
    try preadExact(fd, &packed_row, @as(u64, token_id) * row_packed_bytes);
    try preadExact(fd, &scale_bytes, scales_table_off + @as(u64, token_id) * row_blocks * 2);

    const prompt_scale: f32 = @sqrt(@as(f32, @floatFromInt(MoEConfig.embed_dim)));
    for (0..row_blocks) |b| {
        const s_bits = std.mem.readInt(u16, scale_bytes[b * 2 ..][0..2], .little);
        const scale: f32 = @as(f32, @floatCast(@as(f16, @bitCast(s_bits)))) * prompt_scale;
        const p_base = b * 16;
        const o_base = b * 32;
        for (0..16) |byte_i| {
            const byte = packed_row[p_base + byte_i];
            const lo: f32 = @floatFromInt(@as(i32, byte & 0xf) - 8);
            const hi: f32 = @floatFromInt(@as(i32, byte >> 4) - 8);
            out[o_base + byte_i * 2] = lo * scale;
            out[o_base + byte_i * 2 + 1] = hi * scale;
        }
    }
}

/// Enqueues ALL dispatches for one Gemma-4 MoE layer (sliding or global) into the KFD AQL
/// ring, commits with ONE MMIO doorbell write, and waits on ONE completion `AmdSignal`.
fn runKfdLayer(
    dev: *kfd.KfdDevice,
    k: *const KfdKernels,
    weights_va: u64,
    layout: *const LayerLayout,
    a: *const KfdActivations,
    pos: u32,
) !void {
    const wg: [3]u32 = .{ 64, 1, 1 };
    const wg_norm: [3]u32 = .{ 256, 1, 1 };
    const emb: usize = MoEConfig.embed_dim;
    const s_mlp: usize = MoEConfig.standard_mlp_dim;
    const e_mlp: usize = MoEConfig.expert_mlp_dim;
    const n_exp: usize = MoEConfig.num_experts;
    const inv_theta_log: f32 = -@log(layout.rope_theta) / @as(f32, @floatFromInt(layout.head_dim / 2));
    const r_scale_factor: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(MoEConfig.embed_dim)));
    const dims_packed = try packRopeDims(layout.heads, layout.kv_heads, layout.head_dim, layout.rotary_pairs);

    // 1. Attention input RMSNorm.
    const pc_in_norm: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, a.x_in),
        .w = KfdActivations.cgWeight(f32, weights_va, layout.input_layernorm, emb),
        .out = KfdActivations.gSlice(f32, a.norm_x),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    };
    try dev.enqueueScoped(k.rmsnorm, wg_norm, wg_norm, std.mem.asBytes(&pc_in_norm), false, .system, .agent, null);

    // 2. Q / K / (V) projections (parallel after barrier on first).
    const pc_q: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.wq_packed, (@as(usize, layout.q_dim) * emb) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.wq_scales, (@as(usize, layout.q_dim) * emb) / 32),
        .x = KfdActivations.cgSlice(f32, a.norm_x),
        .out = KfdActivations.gSlice(f32, a.q),
        .rows = layout.q_dim,
        .cols = MoEConfig.embed_dim,
    };
    try dev.enqueueScoped(k.q4_gemv, .{ ceilDiv(layout.q_dim, 8) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_q), true, .agent, .agent, null);

    const pc_k: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.wk_packed, (@as(usize, layout.kv_dim) * emb) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.wk_scales, (@as(usize, layout.kv_dim) * emb) / 32),
        .x = KfdActivations.cgSlice(f32, a.norm_x),
        .out = KfdActivations.gSlice(f32, a.k),
        .rows = layout.kv_dim,
        .cols = MoEConfig.embed_dim,
    };
    try dev.enqueueScoped(k.q4_gemv, .{ ceilDiv(layout.kv_dim, 8) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_k), false, .agent, .agent, null);

    if (!layout.is_global) {
        const pc_v: Gemma4Q4GemvPush = .{
            .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.wv_packed, (@as(usize, layout.kv_dim) * emb) / 8),
            .scales = KfdActivations.cgWeight(u16, weights_va, layout.wv_scales, (@as(usize, layout.kv_dim) * emb) / 32),
            .x = KfdActivations.cgSlice(f32, a.norm_x),
            .out = KfdActivations.gSlice(f32, a.v),
            .rows = layout.kv_dim,
            .cols = MoEConfig.embed_dim,
        };
        try dev.enqueueScoped(k.q4_gemv, .{ ceilDiv(layout.kv_dim, 8) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_v), false, .agent, .agent, null);
    }

    // 3. Per-head Q/K/V RMSNorm + RoPE + KV cache store.
    const pc_rope: Gemma4RopeQkNormPush = .{
        .q = KfdActivations.gSlice(f32, a.q),
        .k = KfdActivations.cgSlice(f32, a.k),
        .v = if (layout.is_global) KfdActivations.cgSlice(f32, a.k) else KfdActivations.cgSlice(f32, a.v),
        .q_norm = KfdActivations.cgWeight(f32, weights_va, layout.q_norm, layout.head_dim),
        .k_norm = KfdActivations.cgWeight(f32, weights_va, layout.k_norm, layout.head_dim),
        .k_cache = KfdActivations.gSlice(f32, a.k_cache),
        .v_cache = KfdActivations.gSlice(f32, a.v_cache),
        .dims_packed = dims_packed,
        .pos = pos,
        .eps = MoEConfig.rms_norm_eps,
        .inv_theta_log = inv_theta_log,
    };
    try dev.enqueueScoped(k.rope_qknorm, .{ (layout.heads + layout.kv_heads * 2) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_rope), true, .agent, .agent, null);

    // 4. GQA decode attention.
    const pc_attn: Gemma4AttnDecodePush = .{
        .q = KfdActivations.cgSlice(f32, a.q),
        .k_cache = KfdActivations.cgSlice(f32, a.k_cache),
        .v_cache = KfdActivations.cgSlice(f32, a.v_cache),
        .out = KfdActivations.gSlice(f32, a.attn_out),
        .n_heads = layout.heads,
        .n_kv_heads = layout.kv_heads,
        .head_dim = layout.head_dim,
        .seq_len = pos + 1,
        .scale = MoEConfig.attn_scale,
        .softmax_eps = MoEConfig.softmax_eps,
    };
    try dev.enqueueScoped(k.attn_decode, .{ layout.heads * 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&pc_attn), true, .agent, .agent, null);

    // 5. O projection -> post-attn RMSNorm -> residual add -> `local_x`.
    const pc_wo: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.wo_packed, (emb * @as(usize, layout.q_dim)) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.wo_scales, (emb * @as(usize, layout.q_dim)) / 32),
        .x = KfdActivations.cgSlice(f32, a.attn_out),
        .out = KfdActivations.gSlice(f32, a.proj_attn_out),
        .rows = MoEConfig.embed_dim,
        .cols = layout.q_dim,
    };
    try dev.enqueueScoped(k.q4_gemv, .{ ceilDiv(MoEConfig.embed_dim, 8) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_wo), true, .agent, .agent, null);

    const pc_pa_norm: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, a.proj_attn_out),
        .w = KfdActivations.cgWeight(f32, weights_va, layout.post_attention_layernorm, emb),
        .out = KfdActivations.gSlice(f32, a.proj_attn_out),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    };
    try dev.enqueueScoped(k.rmsnorm, wg_norm, wg_norm, std.mem.asBytes(&pc_pa_norm), true, .agent, .agent, null);

    const pc_res1: Gemma4ResidualScalePush = .{
        .a = KfdActivations.cgSlice(f32, a.x_in),
        .b = KfdActivations.cgSlice(f32, a.proj_attn_out),
        .scalar = KfdActivations.cgWeight(f32, weights_va, layout.layer_scalar, 1),
        .out = KfdActivations.gSlice(f32, a.local_x),
        .n = MoEConfig.embed_dim,
        .use_scalar = 0,
    };
    try dev.enqueueScoped(k.residual_scale, .{ ceilDiv(MoEConfig.embed_dim, 64) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_res1), true, .agent, .agent, null);

    // 6. Parallel FFN input norms (shared MLP, router, MoE).
    const pc_s_norm: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, a.local_x),
        .w = KfdActivations.cgWeight(f32, weights_va, layout.pre_feedforward_layernorm, emb),
        .out = KfdActivations.gSlice(f32, a.shared_in),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    };
    try dev.enqueueScoped(k.rmsnorm, wg_norm, wg_norm, std.mem.asBytes(&pc_s_norm), true, .agent, .agent, null);

    const pc_r_norm: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, a.local_x),
        .w = KfdActivations.cgWeight(f32, weights_va, layout.router_scale, emb),
        .out = KfdActivations.gSlice(f32, a.router_in),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = r_scale_factor,
    };
    try dev.enqueueScoped(k.rmsnorm, wg_norm, wg_norm, std.mem.asBytes(&pc_r_norm), false, .agent, .agent, null);

    const pc_m_norm: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, a.local_x),
        .w = KfdActivations.cgWeight(f32, weights_va, layout.pre_feedforward_layernorm_2, emb),
        .out = KfdActivations.gSlice(f32, a.moe_in),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    };
    try dev.enqueueScoped(k.rmsnorm, wg_norm, wg_norm, std.mem.asBytes(&pc_m_norm), false, .agent, .agent, null);

    // 7. Parallel Shared Gate/Up + Router logits.
    const pc_sgate: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.w_gate_packed, (s_mlp * emb) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.w_gate_scales, (s_mlp * emb) / 32),
        .x = KfdActivations.cgSlice(f32, a.shared_in),
        .out = KfdActivations.gSlice(f32, a.shared_h1),
        .rows = MoEConfig.standard_mlp_dim,
        .cols = MoEConfig.embed_dim,
    };
    try dev.enqueueScoped(k.q4_gemv, .{ ceilDiv(MoEConfig.standard_mlp_dim, 8) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_sgate), true, .agent, .agent, null);

    const pc_sup: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.w_up_packed, (s_mlp * emb) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.w_up_scales, (s_mlp * emb) / 32),
        .x = KfdActivations.cgSlice(f32, a.shared_in),
        .out = KfdActivations.gSlice(f32, a.shared_h2),
        .rows = MoEConfig.standard_mlp_dim,
        .cols = MoEConfig.embed_dim,
    };
    try dev.enqueueScoped(k.q4_gemv, .{ ceilDiv(MoEConfig.standard_mlp_dim, 8) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_sup), false, .agent, .agent, null);

    const pc_rlog: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.w_router_packed, (n_exp * emb) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.w_router_scales, (n_exp * emb) / 32),
        .x = KfdActivations.cgSlice(f32, a.router_in),
        .out = KfdActivations.gSlice(f32, a.router_logits),
        .rows = MoEConfig.num_experts,
        .cols = MoEConfig.embed_dim,
    };
    try dev.enqueueScoped(k.q4_gemv, .{ ceilDiv(MoEConfig.num_experts, 8) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_rlog), false, .agent, .agent, null);

    // 8. Shared GeGLU + Router Top-8.
    const pc_geglu: Gemma4GeGluPush = .{
        .gate = KfdActivations.cgSlice(f32, a.shared_h1),
        .up = KfdActivations.cgSlice(f32, a.shared_h2),
        .out = KfdActivations.gSlice(f32, a.shared_act),
        .n = MoEConfig.standard_mlp_dim,
    };
    try dev.enqueueScoped(k.geglu, .{ ceilDiv(MoEConfig.standard_mlp_dim, 64) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_geglu), true, .agent, .agent, null);

    const pc_router: Gemma4RouterPush = .{
        .logits = KfdActivations.cgSlice(f32, a.router_logits),
        .per_expert_scale = KfdActivations.cgWeight(f32, weights_va, layout.router_per_expert_scale, n_exp),
        .top_idx = KfdActivations.gSlice(u32, a.top_idx),
        .top_weights = KfdActivations.gSlice(f32, a.top_weights),
        .num_experts = MoEConfig.num_experts,
        .top_k = MoEConfig.top_k_experts,
        .prune_thresh = MoEConfig.router_prune_thresh,
        .softmax_eps = MoEConfig.softmax_eps,
    };
    try dev.enqueueScoped(k.router_top8, .{ 64, 1, 1 }, wg, std.mem.asBytes(&pc_router), false, .agent, .agent, null);

    // 9. Shared Down + Top-8 Expert Gate+Up+GeGLU (2D grid: Y = top_k = 8!).
    const pc_sdown: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.w_down_packed, (emb * s_mlp) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.w_down_scales, (emb * s_mlp) / 32),
        .x = KfdActivations.cgSlice(f32, a.shared_act),
        .out = KfdActivations.gSlice(f32, a.shared_mlp_out),
        .rows = MoEConfig.embed_dim,
        .cols = MoEConfig.standard_mlp_dim,
    };
    try dev.enqueueScoped(k.q4_gemv, .{ ceilDiv(MoEConfig.embed_dim, 8) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_sdown), true, .agent, .agent, null);

    const pc_mgu: MoeGateUpPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.experts_gate_up_packed, (n_exp * (e_mlp * 2) * emb) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.experts_gate_up_scales, (n_exp * (e_mlp * 2) * emb) / 32),
        .x = KfdActivations.cgSlice(f32, a.moe_in),
        .top_idx = KfdActivations.cgSlice(u32, a.top_idx),
        .top_weights = KfdActivations.cgSlice(f32, a.top_weights),
        .act_out = KfdActivations.gSlice(f32, a.exp_act),
        .expert_mlp_dim = MoEConfig.expert_mlp_dim,
        .embed_dim = MoEConfig.embed_dim,
        .top_k = MoEConfig.top_k_experts,
        .num_experts = MoEConfig.num_experts,
    };
    try dev.enqueueScoped(k.moe_gate_up, .{ ceilDiv(MoEConfig.expert_mlp_dim, 4) * 64, MoEConfig.top_k_experts, 1 }, wg, std.mem.asBytes(&pc_mgu), false, .agent, .agent, null);

    // 10. Shared post-FFN norm 1 + Top-8 Expert Down + weighted sum.
    const pc_sn1: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, a.shared_mlp_out),
        .w = KfdActivations.cgWeight(f32, weights_va, layout.post_feedforward_layernorm_1, emb),
        .out = KfdActivations.gSlice(f32, a.shared_h1_norm),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    };
    try dev.enqueueScoped(k.rmsnorm, wg_norm, wg_norm, std.mem.asBytes(&pc_sn1), true, .agent, .agent, null);

    const pc_mdown: MoeDownSumPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.experts_down_packed, (n_exp * emb * e_mlp) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.experts_down_scales, (n_exp * emb * e_mlp) / 32),
        .act = KfdActivations.cgSlice(f32, a.exp_act),
        .top_idx = KfdActivations.cgSlice(u32, a.top_idx),
        .top_weights = KfdActivations.cgSlice(f32, a.top_weights),
        .out = KfdActivations.gSlice(f32, a.moe_out),
        .embed_dim = MoEConfig.embed_dim,
        .expert_mlp_dim = MoEConfig.expert_mlp_dim,
        .top_k = MoEConfig.top_k_experts,
        .num_experts = MoEConfig.num_experts,
    };
    try dev.enqueueScoped(k.moe_down_sum, .{ ceilDiv(MoEConfig.embed_dim, 8) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_mdown), false, .agent, .agent, null);

    // 11. MoE post-FFN norm 2 -> combine -> post-FFN norm -> residual + layer_scalar.
    const pc_mn2: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, a.moe_out),
        .w = KfdActivations.cgWeight(f32, weights_va, layout.post_feedforward_layernorm_2, emb),
        .out = KfdActivations.gSlice(f32, a.moe_out_norm),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    };
    try dev.enqueueScoped(k.rmsnorm, wg_norm, wg_norm, std.mem.asBytes(&pc_mn2), true, .agent, .agent, null);

    const pc_comb: Gemma4ResidualScalePush = .{
        .a = KfdActivations.cgSlice(f32, a.shared_h1_norm),
        .b = KfdActivations.cgSlice(f32, a.moe_out_norm),
        .scalar = KfdActivations.cgWeight(f32, weights_va, layout.layer_scalar, 1),
        .out = KfdActivations.gSlice(f32, a.combined_ffn),
        .n = MoEConfig.embed_dim,
        .use_scalar = 0,
    };
    try dev.enqueueScoped(k.residual_scale, .{ ceilDiv(MoEConfig.embed_dim, 64) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_comb), true, .agent, .agent, null);

    const pc_pffn: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, a.combined_ffn),
        .w = KfdActivations.cgWeight(f32, weights_va, layout.post_feedforward_layernorm, emb),
        .out = KfdActivations.gSlice(f32, a.ffn_out),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    };
    try dev.enqueueScoped(k.rmsnorm, wg_norm, wg_norm, std.mem.asBytes(&pc_pffn), true, .agent, .agent, null);

    const pc_out: Gemma4ResidualScalePush = .{
        .a = KfdActivations.cgSlice(f32, a.local_x),
        .b = KfdActivations.cgSlice(f32, a.ffn_out),
        .scalar = KfdActivations.cgWeight(f32, weights_va, layout.layer_scalar, 1),
        .out = KfdActivations.gSlice(f32, a.out),
        .n = MoEConfig.embed_dim,
        .use_scalar = 1,
    };
    const sig = try dev.allocSignal();
    try dev.enqueueScoped(k.residual_scale, .{ ceilDiv(MoEConfig.embed_dim, 64) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_out), true, .agent, .system, sig);
    try dev.submitAndWait(sig);
}

// --- Pure-Zig CPU reference supporting BOTH sliding (Layer 0) and global (Layer 5) ---

fn sliceU32(bytes: []const u8, off: usize, count: usize) []const u32 {
    const p: [*]const u32 = @ptrCast(@alignCast(bytes.ptr + off));
    return p[0..count];
}

fn sliceU16(bytes: []const u8, off: usize, count: usize) []const u16 {
    const p: [*]const u16 = @ptrCast(@alignCast(bytes.ptr + off));
    return p[0..count];
}

fn sliceF32(bytes: []const u8, off: usize, count: usize) []const f32 {
    const p: [*]const f32 = @ptrCast(@alignCast(bytes.ptr + off));
    return p[0..count];
}

fn cpuRmsNorm(x: []const f32, w: ?[]const f32, out: []f32, eps: f32, extra_scale: f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const factor: f32 = (1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps)) * extra_scale;
    if (w) |weights| {
        for (x, weights, out) |xv, wv, *ov| ov.* = xv * factor * wv;
    } else {
        for (x, out) |xv, *ov| ov.* = xv * factor;
    }
}

fn cpuQuickGeGlu(gate: []const f32, up: []const f32, out: []f32) void {
    for (gate, up, out) |g, u, *o| {
        const sig: f32 = 1.0 / (1.0 + @exp(-1.702 * g));
        o.* = (g * sig) * u;
    }
}

fn cpuApplyRope(vec: []f32, num_heads: u32, head_dim: u32, rotary_pairs: u32, pos: u32, base: f32) void {
    const half_dim = head_dim / 2;
    const inv_theta_log: f32 = -@log(base) / @as(f32, @floatFromInt(half_dim));
    const pos_f: f32 = @floatFromInt(pos);
    for (0..num_heads) |h| {
        const base_off = h * head_dim;
        for (0..rotary_pairs) |i| {
            const angle = pos_f * @exp(@as(f32, @floatFromInt(i)) * inv_theta_log);
            const c = @cos(angle);
            const s = @sin(angle);
            const v0 = vec[base_off + i];
            const v1 = vec[base_off + half_dim + i];
            vec[base_off + i] = v0 * c - v1 * s;
            vec[base_off + half_dim + i] = v1 * c + v0 * s;
        }
    }
}

fn cpuQ4Gemv(packed_words: [*]const u32, scales: [*]const u16, x: []const f32, out: []f32, rows: usize, cols: usize) void {
    const row_words = cols >> 3;
    const n_blocks = cols >> 5;
    for (0..rows) |r| {
        const r_words = packed_words + r * row_words;
        const r_scales = scales + r * n_blocks;
        var acc: f32 = 0.0;
        for (0..n_blocks) |b| {
            const scale: f32 = @floatCast(@as(f16, @bitCast(r_scales[b])));
            const w_base = b << 2;
            const x_base = b << 5;
            var blk_dot: f32 = 0.0;
            var blk_x_sum: f32 = 0.0;
            for (0..4) |w| {
                const pw = r_words[w_base + w];
                const xb = x_base + (w << 3);
                inline for (0..8) |j| {
                    const xv = x[xb + j];
                    blk_x_sum += xv;
                    blk_dot += @as(f32, @floatFromInt((pw >> @as(u5, j * 4)) & 0xf)) * xv;
                }
            }
            acc += (blk_dot - 8.0 * blk_x_sum) * scale;
        }
        out[r] = acc;
    }
}

fn cpuSoftmax(scores: []f32, eps: f32) void {
    var max_val = scores[0];
    for (scores[1..]) |v| {
        if (v > max_val) max_val = v;
    }
    var sum_exp: f32 = 0.0;
    for (scores) |*v| {
        v.* = @exp(v.* - max_val);
        sum_exp += v.*;
    }
    const inv_sum = 1.0 / (sum_exp + eps);
    for (scores) |*v| v.* *= inv_sum;
}

fn cpuRouterTopK(
    logits: []const f32,
    per_expert_scale: []const f32,
    top_idx_out: []u32,
    top_weights_out: []f32,
) void {
    var probs: [MoEConfig.num_experts]f32 = undefined;
    @memcpy(&probs, logits);
    cpuSoftmax(&probs, MoEConfig.softmax_eps);

    var top_val: [MoEConfig.top_k_experts]f32 = @splat(-1.0);
    @memset(top_idx_out, 0);
    for (probs, 0..) |p, e| {
        var curr_val = p;
        var curr_idx: u32 = @intCast(e);
        for (0..MoEConfig.top_k_experts) |j| {
            if (curr_val > top_val[j]) {
                const tv = top_val[j];
                const ti = top_idx_out[j];
                top_val[j] = curr_val;
                top_idx_out[j] = curr_idx;
                curr_val = tv;
                curr_idx = ti;
            }
        }
    }
    var sum_top: f32 = 0.0;
    for (top_val) |tv| {
        if (tv > 0.0) sum_top += tv;
    }
    const inv_top: f32 = if (sum_top > 0.0) 1.0 / (sum_top + MoEConfig.softmax_eps) else 0.0;
    for (0..MoEConfig.top_k_experts) |i| {
        const idx = top_idx_out[i];
        const norm_p = if (sum_top > 0.0 and top_val[i] > 0.0) top_val[i] * inv_top else 0.0;
        top_weights_out[i] = if (norm_p < MoEConfig.router_prune_thresh) 0.0 else norm_p * per_expert_scale[idx];
    }
}

const CpuLayerState = struct {
    k_cache: []f32,
    v_cache: []f32,
    top_idx: [MoEConfig.top_k_experts]u32 = @splat(0),
    top_weights: [MoEConfig.top_k_experts]f32 = @splat(0.0),

    fn init(gpa: std.mem.Allocator) !CpuLayerState {
        const elems = @as(usize, MoEConfig.max_seq_len) * LayerLayout.sliding.kv_dim;
        const kc = try gpa.alloc(f32, elems);
        errdefer gpa.free(kc);
        const vc = try gpa.alloc(f32, elems);
        @memset(kc, 0.0);
        @memset(vc, 0.0);
        return .{ .k_cache = kc, .v_cache = vc };
    }

    fn deinit(self: *CpuLayerState, gpa: std.mem.Allocator) void {
        gpa.free(self.k_cache);
        gpa.free(self.v_cache);
    }

    fn zeroKv(self: *CpuLayerState) void {
        @memset(self.k_cache, 0.0);
        @memset(self.v_cache, 0.0);
    }
};

fn runCpuLayer(
    gpa: std.mem.Allocator,
    layout: *const LayerLayout,
    w: []const u8,
    st: *CpuLayerState,
    x_in: []const f32,
    pos: u32,
    out: []f32,
) !void {
    const emb = MoEConfig.embed_dim;
    const s_mlp = MoEConfig.standard_mlp_dim;
    const e_mlp = MoEConfig.expert_mlp_dim;

    const norm_x = try gpa.alloc(f32, emb);
    defer gpa.free(norm_x);
    const q = try gpa.alloc(f32, layout.q_dim);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, layout.kv_dim);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, layout.kv_dim);
    defer gpa.free(v);
    const attn_out = try gpa.alloc(f32, layout.q_dim);
    defer gpa.free(attn_out);
    const proj_attn = try gpa.alloc(f32, emb);
    defer gpa.free(proj_attn);
    const local_x = try gpa.alloc(f32, emb);
    defer gpa.free(local_x);

    cpuRmsNorm(x_in, sliceF32(w, layout.input_layernorm, emb), norm_x, MoEConfig.rms_norm_eps, 1.0);
    cpuQ4Gemv(sliceU32(w, layout.wq_packed, @as(usize, layout.q_dim) * (emb / 8)).ptr, sliceU16(w, layout.wq_scales, @as(usize, layout.q_dim) * (emb / 32)).ptr, norm_x, q, layout.q_dim, emb);
    cpuQ4Gemv(sliceU32(w, layout.wk_packed, @as(usize, layout.kv_dim) * (emb / 8)).ptr, sliceU16(w, layout.wk_scales, @as(usize, layout.kv_dim) * (emb / 32)).ptr, norm_x, k, layout.kv_dim, emb);
    if (layout.is_global) {
        @memcpy(v, k);
    } else {
        cpuQ4Gemv(sliceU32(w, layout.wv_packed, @as(usize, layout.kv_dim) * (emb / 8)).ptr, sliceU16(w, layout.wv_scales, @as(usize, layout.kv_dim) * (emb / 32)).ptr, norm_x, v, layout.kv_dim, emb);
    }

    const q_nw = sliceF32(w, layout.q_norm, layout.head_dim);
    const k_nw = sliceF32(w, layout.k_norm, layout.head_dim);
    for (0..layout.heads) |h| {
        const s = q[h * layout.head_dim ..][0..layout.head_dim];
        cpuRmsNorm(s, q_nw, s, MoEConfig.rms_norm_eps, 1.0);
    }
    for (0..layout.kv_heads) |h| {
        const ks = k[h * layout.head_dim ..][0..layout.head_dim];
        cpuRmsNorm(ks, k_nw, ks, MoEConfig.rms_norm_eps, 1.0);
        const vs = v[h * layout.head_dim ..][0..layout.head_dim];
        cpuRmsNorm(vs, null, vs, MoEConfig.rms_norm_eps, 1.0);
    }
    cpuApplyRope(q, layout.heads, layout.head_dim, layout.rotary_pairs, pos, layout.rope_theta);
    cpuApplyRope(k, layout.kv_heads, layout.head_dim, layout.rotary_pairs, pos, layout.rope_theta);

    const cache_off = @as(usize, pos) * layout.kv_dim;
    @memcpy(st.k_cache[cache_off .. cache_off + layout.kv_dim], k);
    @memcpy(st.v_cache[cache_off .. cache_off + layout.kv_dim], v);

    // GQA decode attention.
    const seq_len = pos + 1;
    const group_ratio = layout.heads / layout.kv_heads;
    var scores: [MoEConfig.max_seq_len]f32 = undefined;
    for (0..layout.heads) |qh| {
        const kvh = qh / group_ratio;
        const q_sl = q[qh * layout.head_dim ..][0..layout.head_dim];
        for (0..seq_len) |t| {
            const k_sl = st.k_cache[t * layout.kv_dim + kvh * layout.head_dim ..][0..layout.head_dim];
            var dot: f32 = 0.0;
            for (q_sl, k_sl) |qv, kv| dot += qv * kv;
            scores[t] = dot * MoEConfig.attn_scale;
        }
        cpuSoftmax(scores[0..seq_len], MoEConfig.softmax_eps);
        const o_sl = attn_out[qh * layout.head_dim ..][0..layout.head_dim];
        @memset(o_sl, 0.0);
        for (0..seq_len) |t| {
            const p = scores[t];
            const v_sl = st.v_cache[t * layout.kv_dim + kvh * layout.head_dim ..][0..layout.head_dim];
            for (o_sl, v_sl) |*ov, vv| ov.* += p * vv;
        }
    }

    cpuQ4Gemv(sliceU32(w, layout.wo_packed, @as(usize, emb) * (layout.q_dim / 8)).ptr, sliceU16(w, layout.wo_scales, @as(usize, emb) * (layout.q_dim / 32)).ptr, attn_out, proj_attn, emb, layout.q_dim);
    cpuRmsNorm(proj_attn, sliceF32(w, layout.post_attention_layernorm, emb), proj_attn, MoEConfig.rms_norm_eps, 1.0);
    for (0..emb) |i| local_x[i] = x_in[i] + proj_attn[i];

    // Shared Dense MLP.
    const sh1 = try gpa.alloc(f32, s_mlp);
    defer gpa.free(sh1);
    const sh2 = try gpa.alloc(f32, s_mlp);
    defer gpa.free(sh2);
    const sact = try gpa.alloc(f32, s_mlp);
    defer gpa.free(sact);
    const s_mlp_out = try gpa.alloc(f32, emb);
    defer gpa.free(s_mlp_out);
    const s_norm_out = try gpa.alloc(f32, emb);
    defer gpa.free(s_norm_out);

    cpuRmsNorm(local_x, sliceF32(w, layout.pre_feedforward_layernorm, emb), norm_x, MoEConfig.rms_norm_eps, 1.0);
    cpuQ4Gemv(sliceU32(w, layout.w_gate_packed, @as(usize, s_mlp) * (emb / 8)).ptr, sliceU16(w, layout.w_gate_scales, @as(usize, s_mlp) * (emb / 32)).ptr, norm_x, sh1, s_mlp, emb);
    cpuQ4Gemv(sliceU32(w, layout.w_up_packed, @as(usize, s_mlp) * (emb / 8)).ptr, sliceU16(w, layout.w_up_scales, @as(usize, s_mlp) * (emb / 32)).ptr, norm_x, sh2, s_mlp, emb);
    cpuQuickGeGlu(sh1, sh2, sact);
    cpuQ4Gemv(sliceU32(w, layout.w_down_packed, @as(usize, emb) * (s_mlp / 8)).ptr, sliceU16(w, layout.w_down_scales, @as(usize, emb) * (s_mlp / 32)).ptr, sact, s_mlp_out, emb, s_mlp);
    cpuRmsNorm(s_mlp_out, sliceF32(w, layout.post_feedforward_layernorm_1, emb), s_norm_out, MoEConfig.rms_norm_eps, 1.0);

    // Sparse Top-8 MoE.
    const r_scale_factor: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(emb)));
    cpuRmsNorm(local_x, sliceF32(w, layout.router_scale, emb), norm_x, MoEConfig.rms_norm_eps, r_scale_factor);
    var r_logits: [MoEConfig.num_experts]f32 = undefined;
    cpuQ4Gemv(sliceU32(w, layout.w_router_packed, @as(usize, MoEConfig.num_experts) * (emb / 8)).ptr, sliceU16(w, layout.w_router_scales, @as(usize, MoEConfig.num_experts) * (emb / 32)).ptr, norm_x, &r_logits, MoEConfig.num_experts, emb);
    cpuRouterTopK(&r_logits, sliceF32(w, layout.router_per_expert_scale, MoEConfig.num_experts), &st.top_idx, &st.top_weights);

    const moe_in = try gpa.alloc(f32, emb);
    defer gpa.free(moe_in);
    const gu_buf = try gpa.alloc(f32, e_mlp * 2);
    defer gpa.free(gu_buf);
    const act_buf = try gpa.alloc(f32, e_mlp);
    defer gpa.free(act_buf);
    const down_buf = try gpa.alloc(f32, emb);
    defer gpa.free(down_buf);
    const moe_out = try gpa.alloc(f32, emb);
    defer gpa.free(moe_out);
    const moe_norm = try gpa.alloc(f32, emb);
    defer gpa.free(moe_norm);

    cpuRmsNorm(local_x, sliceF32(w, layout.pre_feedforward_layernorm_2, emb), moe_in, MoEConfig.rms_norm_eps, 1.0);
    @memset(moe_out, 0.0);

    const gu_w_per_exp = @as(usize, e_mlp * 2) * (emb / 8);
    const gu_s_per_exp = @as(usize, e_mlp * 2) * (emb / 32);
    const d_w_per_exp = @as(usize, emb) * (e_mlp / 8);
    const d_s_per_exp = @as(usize, emb) * (e_mlp / 32);
    const all_gu_w = sliceU32(w, layout.experts_gate_up_packed, @as(usize, MoEConfig.num_experts) * gu_w_per_exp);
    const all_gu_s = sliceU16(w, layout.experts_gate_up_scales, @as(usize, MoEConfig.num_experts) * gu_s_per_exp);
    const all_d_w = sliceU32(w, layout.experts_down_packed, @as(usize, MoEConfig.num_experts) * d_w_per_exp);
    const all_d_s = sliceU16(w, layout.experts_down_scales, @as(usize, MoEConfig.num_experts) * d_s_per_exp);

    for (0..MoEConfig.top_k_experts) |slot| {
        const w_e = st.top_weights[slot];
        if (w_e == 0.0) continue;
        const e: usize = st.top_idx[slot];
        cpuQ4Gemv(all_gu_w.ptr + e * gu_w_per_exp, all_gu_s.ptr + e * gu_s_per_exp, moe_in, gu_buf, e_mlp * 2, emb);
        cpuQuickGeGlu(gu_buf[0..e_mlp], gu_buf[e_mlp..], act_buf);
        cpuQ4Gemv(all_d_w.ptr + e * d_w_per_exp, all_d_s.ptr + e * d_s_per_exp, act_buf, down_buf, emb, e_mlp);
        for (0..emb) |j| moe_out[j] += down_buf[j] * w_e;
    }
    cpuRmsNorm(moe_out, sliceF32(w, layout.post_feedforward_layernorm_2, emb), moe_norm, MoEConfig.rms_norm_eps, 1.0);

    // Combine + post-FFN norm + residual + layer_scalar.
    const comb = try gpa.alloc(f32, emb);
    defer gpa.free(comb);
    const ffn_out = try gpa.alloc(f32, emb);
    defer gpa.free(ffn_out);
    for (0..emb) |i| comb[i] = s_norm_out[i] + moe_norm[i];
    cpuRmsNorm(comb, sliceF32(w, layout.post_feedforward_layernorm, emb), ffn_out, MoEConfig.rms_norm_eps, 1.0);
    const layer_scalar = sliceF32(w, layout.layer_scalar, 1)[0];
    for (0..emb) |i| out[i] = (local_x[i] + ffn_out[i]) * layer_scalar;
}

const ParityStats = struct {
    max_abs_err: f32,
    cos_sim: f64,
};

fn computeParity(got: []const f32, ref: []const f32) ParityStats {
    var max_err: f32 = 0.0;
    var dot: f64 = 0.0;
    var ng: f64 = 0.0;
    var nr: f64 = 0.0;
    for (got, ref) |gv, rv| {
        const err = @abs(gv - rv);
        if (err > max_err) max_err = err;
        dot += @as(f64, gv) * @as(f64, rv);
        ng += @as(f64, gv) * @as(f64, gv);
        nr += @as(f64, rv) * @as(f64, rv);
    }
    const denom = @sqrt(ng * nr);
    return .{
        .max_abs_err = max_err,
        .cos_sim = if (denom > 0.0) dot / denom else 0.0,
    };
}

fn activeDramBytes(layout: *const LayerLayout, active_experts: usize, seq_len: u32) usize {
    const kv_mats: usize = if (layout.is_global) 1 else 2;
    const attn_elems: usize =
        @as(usize, layout.q_dim) * MoEConfig.embed_dim +
        @as(usize, layout.kv_dim) * MoEConfig.embed_dim * kv_mats +
        @as(usize, MoEConfig.embed_dim) * layout.q_dim;
    const shared_elems: usize = @as(usize, MoEConfig.standard_mlp_dim) * MoEConfig.embed_dim * 3;
    const router_elems: usize = @as(usize, MoEConfig.num_experts) * MoEConfig.embed_dim;
    const expert_elems: usize = active_experts * @as(usize, MoEConfig.expert_mlp_dim) * MoEConfig.embed_dim * 3;
    const q4_bytes = ((attn_elems + shared_elems + router_elems + expert_elems) / 32) * 18;
    const kv_bytes = 2 * @as(usize, seq_len) * layout.kv_dim * @sizeOf(f32);
    return q4_bytes + kv_bytes;
}

fn verifyAndBenchLayer(
    gpa: std.mem.Allocator,
    dev: *kfd.KfdDevice,
    kernels: *const KfdKernels,
    act: *KfdActivations,
    cpu_st: *CpuLayerState,
    embeds: []const [MoEConfig.embed_dim]f32,
    tokens: []const u32,
    layer_idx: usize,
    layout: *const LayerLayout,
    label: []const u8,
) !void {
    const fd_rc = linux.open(default_weights_path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return error.SkipZigTest;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    const t_load0 = nowNs();
    const w_pages = try mmapHostPages(layout.aligned_size);
    defer munmapHostPages(w_pages);
    try preadExact(fd, w_pages, LayerLayout.fileOffset(layer_idx));
    const t_read = nowNs();
    var w_gpu = try dev.registerUserPtrNonCoherent(w_pages);
    defer dev.freeBuffer(&w_gpu);
    const t_reg = nowNs();

    const read_ms = @as(f64, @floatFromInt(t_read - t_load0)) / 1_000_000.0;
    const reg_ms = @as(f64, @floatFromInt(t_reg - t_read)) / 1_000_000.0;
    const total_load_ms = read_ms + reg_ms;
    const size_mib = @as(f64, @floatFromInt(layout.aligned_size)) / (1024.0 * 1024.0);
    std.debug.print("\n=== {s} (Layer {d}, {d:.2} MiB) ===\n", .{ label, layer_idx, size_mib });
    std.debug.print("[KFD USERPTR Cached UMA Load] read={d:.1} ms + userptr_map={d:.1} ms = {d:.1} ms ({d:.2} GB/s)\n", .{
        read_ms,
        reg_ms,
        total_load_ms,
        @as(f64, @floatFromInt(layout.aligned_size)) / (total_load_ms * 1e6),
    });

    act.zeroKv();
    cpu_st.zeroKv();
    var cpu_out: [MoEConfig.embed_dim]f32 = undefined;

    for (tokens, 0..) |tok, pos_usize| {
        const pos: u32 = @intCast(pos_usize);
        @memcpy(act.x_in, &embeds[pos_usize]);
        try runCpuLayer(gpa, layout, w_pages, cpu_st, &embeds[pos_usize], pos, &cpu_out);
        try runKfdLayer(dev, kernels, w_gpu.va_addr, layout, act, pos);

        const stats = computeParity(act.out, &cpu_out);
        const kv_off = pos_usize * layout.kv_dim;
        const k_stats = computeParity(act.k_cache[kv_off .. kv_off + layout.kv_dim], cpu_st.k_cache[kv_off .. kv_off + layout.kv_dim]);
        const v_stats = computeParity(act.v_cache[kv_off .. kv_off + layout.kv_dim], cpu_st.v_cache[kv_off .. kv_off + layout.kv_dim]);
        try testing.expectEqualSlices(u32, &cpu_st.top_idx, act.top_idx);
        try testing.expect(stats.cos_sim >= 0.999999);
        try testing.expect(stats.max_abs_err < 1e-4);
        try testing.expect(k_stats.max_abs_err < 1e-4);
        try testing.expect(v_stats.max_abs_err < 1e-4);

        if (pos == 0 or pos == tokens.len - 1) {
            var active_exp: usize = 0;
            for (act.top_weights) |wt| {
                if (wt != 0.0) active_exp += 1;
            }
            std.debug.print("  pos={d} tok={d:3} | KFD vs CPU: cos={d:.8} max_err={e:.2} | K_err={e:.2} V_err={e:.2} | top8={any} ({d}/8 active) EXACT\n", .{
                pos,
                tok,
                stats.cos_sim,
                stats.max_abs_err,
                k_stats.max_abs_err,
                v_stats.max_abs_err,
                act.top_idx[0..MoEConfig.top_k_experts],
                active_exp,
            });
        }
    }

    // Timing benchmark at `pos = 3` (`seq_len = 4`): 5 warmup + 40 timed iterations.
    const bench_pos: u32 = @intCast(tokens.len - 1);
    @memcpy(act.x_in, &embeds[bench_pos]);
    for (0..5) |_| try runKfdLayer(dev, kernels, w_gpu.va_addr, layout, act, bench_pos);

    var active_exp: usize = 0;
    for (act.top_weights) |wt| {
        if (wt != 0.0) active_exp += 1;
    }
    const dram_bytes: f64 = @floatFromInt(activeDramBytes(layout, active_exp, bench_pos + 1));

    const iters: usize = 40;
    const t0 = nowNs();
    for (0..iters) |_| {
        try runKfdLayer(dev, kernels, w_gpu.va_addr, layout, act, bench_pos);
    }
    const elapsed_ns = nowNs() - t0;
    const avg_ms = (@as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(iters))) / 1_000_000.0;
    const bw_gbs = dram_bytes / (avg_ms * 1e6);
    const proj_tok_s = 1000.0 / (avg_ms * 30.0);
    std.debug.print("[KFD Bench: pos=3, seq=4, active={d}/8, dram={d:.2} MiB, iters={d}] {d:.3} ms/layer | {d:.2} GB/s | proj 30L = {d:.2} tok/s (vs RADV 2.023 ms/L)\n", .{
        active_exp,
        dram_bytes / (1024.0 * 1024.0),
        iters,
        avg_ms,
        bw_gbs,
        proj_tok_s,
    });
}

// Verifies `loadTokenEmbedding` propagates `error.UnexpectedEof` for truncated files
// instead of letting callers mistake corruption for a missing optional asset.
test "gemma4: loadTokenEmbedding returns UnexpectedEof on truncated file" {
    if (builtin.target.os.tag != .linux) return error.SkipZigTest;

    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const sub_path = "truncated_embed.bin";
    // Shorter than one Q4 embedding row (`embed_dim / 2 = 1408` bytes), so `preadExact` hits EOF.
    const short_bytes: [16]u8 = @splat(0x55);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = sub_path, .data = &short_bytes });

    const embed_path = try tmp.dir.realPathFileAlloc(testing.io, sub_path, gpa);
    defer gpa.free(embed_path);

    var out: [MoEConfig.embed_dim]f32 = undefined;
    try testing.expectError(error.UnexpectedEof, loadTokenEmbedding(embed_path.ptr, 0, &out));
}

/// Verifies `gemma4_q4_gemv.zest` FP16 scale unpacking (`18 B/32w`, `global_load_ushort` +
/// hardware `v_cvt_f32_f16`) live on `/dev/kfd` against `cpuQ4Gemv` across normal,
/// subnormal (min `2^-24` and max `0x03ff`), positive/negative zero, negative scales,
/// extreme exponents (`65504.0`, `2^-14`), and non-multiple-of-8 tail rows (`rows = 11`).
fn verifyQ4GemvF16EdgeCases(dev: *kfd.KfdDevice, kernels: *const KfdKernels) !void {
    const rows: usize = 11; // non-multiple of rows_per_wg (= 8) exercises tail row clamping
    const cols: usize = 96; // 3 blocks/row (odd block count exercises unaligned u16 rows too!)
    const n_blocks: usize = cols / 32;
    const row_words: usize = cols / 8;

    const slab_bytes: usize = 4096;
    const pages = try mmapHostPages(slab_bytes);
    defer munmapHostPages(pages);
    @memset(pages, 0);
    var gpu_buf = try dev.registerUserPtr(pages);
    defer dev.freeBuffer(&gpu_buf);

    const w_off: usize = 0; // 11 * 12 * 4 = 528 bytes
    const s_off: usize = 1024; // 11 * 3 * 2 = 66 bytes
    const x_off: usize = 2048; // 96 * 4 = 384 bytes
    const out_off: usize = 3072; // 11 * 4 = 44 bytes

    const packed_w: []u32 = @as([*]u32, @ptrCast(@alignCast(pages.ptr + w_off)))[0 .. rows * row_words];
    const scales: []u16 = @as([*]u16, @ptrCast(@alignCast(pages.ptr + s_off)))[0 .. rows * n_blocks];
    const x: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + x_off)))[0..cols];
    const out_gpu: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + out_off)))[0..rows];

    // IEEE-754 binary16 edge cases across rows:
    // - row 0: strictly positive subnormals only (verifies GPU produces non-zero subnormal output!)
    // - row 1: +0.0 and -0.0 only (verifies exact 0.0 output!)
    // - remaining rows: cycle through +/-0, min/max subnormal, min normal, negative normal,
    //   typical Gemma-4 scale, +/-1.0, and +/-65504.0.
    const edge_scales = [_]u16{
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // smallest positive subnormal (~5.96e-8)
        0x8001, // smallest negative subnormal (~-5.96e-8)
        0x03ff, // largest subnormal (~6.097e-5)
        0x0400, // smallest positive normal (2^-14)
        0x1d3f, // ~0.0025 (typical Gemma-4 scale)
        0x3c00, // +1.0
        0xb800, // -0.5
        0x7bff, // +65504.0 (max finite f16)
        0xfbff, // -65504.0 (min finite f16)
    };

    for (0..cols) |c| {
        const ci: i32 = @intCast(c);
        x[c] = @as(f32, @floatFromInt(@rem(ci, 13) - 6)) * 0.25;
    }
    for (0..rows) |r| {
        for (0..n_blocks) |b| {
            scales[r * n_blocks + b] = if (r == 0)
                if (b == 0) 0x0001 else 0x03ff
            else if (r == 1)
                if (b == 0) 0x0000 else 0x8000
            else
                edge_scales[(r + b) % edge_scales.len];
            for (0..4) |w| {
                const seed: u32 = @intCast((r * 17 + b * 5 + w * 3) & 0xf);
                packed_w[r * row_words + b * 4 + w] =
                    (seed) |
                    (((seed +% 1) & 0xf) << 4) |
                    (((seed +% 3) & 0xf) << 8) |
                    (((seed +% 5) & 0xf) << 12) |
                    (((seed +% 7) & 0xf) << 16) |
                    (((seed +% 9) & 0xf) << 20) |
                    (((seed +% 11) & 0xf) << 24) |
                    (((seed +% 13) & 0xf) << 28);
            }
        }
    }

    var out_cpu: [rows]f32 = undefined;
    cpuQ4Gemv(packed_w.ptr, scales.ptr, x, &out_cpu, rows, cols);

    if (builtin.cpu.arch == .x86_64) asm volatile ("sfence" ::: .{ .memory = true });
    const pc: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgSlice(u32, packed_w),
        .scales = KfdActivations.cgSlice(u16, scales),
        .x = KfdActivations.cgSlice(f32, x),
        .out = KfdActivations.gSlice(f32, out_gpu),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
    };
    const sig = try dev.allocSignal();
    try dev.enqueueScoped(
        kernels.q4_gemv,
        .{ ceilDiv(@intCast(rows), 8) * 64, 1, 1 },
        .{ 64, 1, 1 },
        std.mem.asBytes(&pc),
        true,
        .system,
        .system,
        sig,
    );
    try dev.submitAndWait(sig);

    // Explicitly verify subnormal row is non-zero and all-zero row is exact 0.0.
    try testing.expect(out_cpu[0] != 0.0 and out_gpu[0] != 0.0);
    try testing.expectEqual(@as(f32, 0.0), out_cpu[1]);
    try testing.expectEqual(@as(f32, 0.0), out_gpu[1]);

    // Scale-aware per-row tolerance derived from the sum of absolute per-block contributions
    // so tiny subnormal rows cannot hide behind a coarse 1e-4 absolute floor.
    for (0..rows) |r| {
        const ref = out_cpu[r];
        const got = out_gpu[r];
        var row_abs_block_sum: f32 = 0.0;
        for (0..n_blocks) |b| {
            const sc: f32 = @floatCast(@as(f16, @bitCast(scales[r * n_blocks + b])));
            var blk_dot: f32 = 0.0;
            var blk_x_sum: f32 = 0.0;
            for (0..4) |w| {
                const pw = packed_w[r * row_words + b * 4 + w];
                const xb = b * 32 + w * 8;
                inline for (0..8) |j| {
                    const xv = x[xb + j];
                    blk_x_sum += xv;
                    blk_dot += @as(f32, @floatFromInt((pw >> @as(u5, j * 4)) & 0xf)) * xv;
                }
            }
            row_abs_block_sum += @abs((blk_dot - 8.0 * blk_x_sum) * sc);
        }
        const tol = @max(@as(f32, 1e-11), row_abs_block_sum * 1e-5);
        try testing.expectApproxEqAbs(ref, got, tol);
    }
    std.debug.print("[KFD Q4_0 FP16 Edge Cases] 11 rows x 96 cols (subnormals, +/-0, +/-65504, odd blocks): OK\n", .{});
}

/// Verifies `gemma4_argmax.zest` live on `/dev/kfd` against CPU `argmax` semantics across
/// NaN, all-NaN, all-negative, `-Inf`/`+Inf`, cross-workgroup lowest-index tie-breaking,
/// and full 262,144-element Gemma-4 vocabulary size.
fn verifyGpuArgmax(dev: *kfd.KfdDevice, kernels: *const KfdKernels) !void {
    const vocab: usize = MoEConfig.vocab_size; // 262,144
    const num_wgs: u32 = 256;

    const slab_bytes = std.mem.alignForward(usize, vocab * @sizeOf(f32) + 8192, 4096);
    const pages = try mmapHostPages(slab_bytes);
    defer munmapHostPages(pages);
    @memset(pages, 0);
    var gpu_buf = try dev.registerUserPtr(pages);
    defer dev.freeBuffer(&gpu_buf);

    const logits: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr)))[0..vocab];
    const p_base = vocab * @sizeOf(f32);
    const partial_vals: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + p_base)))[0..num_wgs];
    const partial_idx: []u32 = @as([*]u32, @ptrCast(@alignCast(pages.ptr + p_base + 2048)))[0..num_wgs];
    const best_val: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + p_base + 4096)))[0..1];
    const best_tok: []u32 = @as([*]u32, @ptrCast(@alignCast(pages.ptr + p_base + 4160)))[0..1];

    const runCase = struct {
        fn run(
            d: *kfd.KfdDevice,
            kern: kfd.HsacoKernel,
            vals: []const f32,
            pv: []f32,
            pi: []u32,
            bv: []f32,
            bt: []u32,
            wgs: u32,
        ) !struct { token: u32, val: f32 } {
            const wg: [3]u32 = .{ 256, 1, 1 };
            if (builtin.cpu.arch == .x86_64) asm volatile ("sfence" ::: .{ .memory = true });
            const pc0: Gemma4ArgmaxPush = .{
                .in_vals = KfdActivations.cgSlice(f32, vals),
                .in_idx = KfdActivations.cgSlice(u32, pi),
                .out_vals = KfdActivations.gSlice(f32, pv),
                .out_idx = KfdActivations.gSlice(u32, pi),
                .n = @intCast(vals.len),
                .num_wgs = wgs,
                .stage = 0,
            };
            const pc1: Gemma4ArgmaxPush = .{
                .in_vals = KfdActivations.cgSlice(f32, pv[0..wgs]),
                .in_idx = KfdActivations.cgSlice(u32, pi[0..wgs]),
                .out_vals = KfdActivations.gSlice(f32, bv),
                .out_idx = KfdActivations.gSlice(u32, bt),
                .n = wgs,
                .num_wgs = 1,
                .stage = 1,
            };
            const sig = try d.allocSignal();
            try d.enqueueScoped(kern, .{ wgs * 256, 1, 1 }, wg, std.mem.asBytes(&pc0), false, .system, .agent, null);
            try d.enqueueScoped(kern, wg, wg, std.mem.asBytes(&pc1), true, .agent, .system, sig);
            try d.submitAndWait(sig);
            return .{ .token = bt[0], .val = bv[0] };
        }
    }.run;

    // 1. Small mixed + NaN + tie-break (`n = 6`, `wgs = 1`).
    @memcpy(logits[0..6], &[_]f32{ -10.5, -2.0, std.math.nan(f32), 3.25, 3.25, -0.1 });
    const r1 = try runCase(dev, kernels.argmax, logits[0..6], partial_vals, partial_idx, best_val, best_tok, 1);
    try testing.expectEqual(@as(u32, 3), r1.token);
    try testing.expectEqual(@as(f32, 3.25), r1.val);

    // 2. All-negative values (`n = 1024`, `wgs = 4`).
    for (0..1024) |i| logits[i] = -1000.0 - @as(f32, @floatFromInt(i % 97));
    logits[777] = -12.5;
    logits[999] = -12.5; // higher-index tie in later WG must lose!
    const r2 = try runCase(dev, kernels.argmax, logits[0..1024], partial_vals, partial_idx, best_val, best_tok, 4);
    try testing.expectEqual(@as(u32, 777), r2.token);
    try testing.expectEqual(@as(f32, -12.5), r2.val);

    // 3. All-NaN (`n = 512`, `wgs = 2`) -> `(0, -Inf)`.
    for (0..512) |i| logits[i] = std.math.nan(f32);
    const r3 = try runCase(dev, kernels.argmax, logits[0..512], partial_vals, partial_idx, best_val, best_tok, 2);
    try testing.expectEqual(@as(u32, 0), r3.token);
    try testing.expectEqual(-std.math.inf(f32), r3.val);

    // 4. Full 262,144 vocab with injected NaNs + cross-WG ties (`wgs = 256`).
    for (0..vocab) |i| {
        const x: i32 = @intCast((@as(u32, @intCast(i)) *% 2654435761) >> 20);
        logits[i] = @as(f32, @floatFromInt(x - 2048)) * 0.01;
    }
    logits[0] = std.math.nan(f32);
    logits[65535] = std.math.nan(f32);
    logits[131072 + 42] = 99.75;
    logits[196608 + 7] = 99.75; // later-WG tie (lower lane, higher global idx!) must lose to 131114!
    var cpu_best_val: f32 = -std.math.inf(f32);
    var cpu_best_idx: u32 = 0;
    for (logits, 0..) |v, i| {
        if (v > cpu_best_val) {
            cpu_best_val = v;
            cpu_best_idx = @intCast(i);
        }
    }
    const r4 = try runCase(dev, kernels.argmax, logits, partial_vals, partial_idx, best_val, best_tok, num_wgs);
    try testing.expectEqual(cpu_best_idx, r4.token);
    try testing.expectEqual(@as(u32, 131072 + 42), r4.token);
    try testing.expectEqual(cpu_best_val, r4.val);
    std.debug.print("\n[KFD GPU Argmax Parity] 4/4 cases (NaN, all-neg, all-NaN, 262k cross-WG tie): bit-exact OK\n", .{});
}

/// Resolves the `.hsaco` directory from `ZEST_HSACO_DIR`, falling back to `default_hsaco_dir`
/// whenever the environment variable is unset or empty.
fn resolveHsacoDir(env_val: ?[]const u8) []const u8 {
    if (env_val) |v| {
        if (v.len > 0) return v;
    }
    return default_hsaco_dir;
}

test "resolveHsacoDir falls back on null or empty env value" {
    try testing.expectEqualStrings(default_hsaco_dir, resolveHsacoDir(null));
    try testing.expectEqualStrings(default_hsaco_dir, resolveHsacoDir(""));
    try testing.expectEqualStrings("/custom/hsaco", resolveHsacoDir("/custom/hsaco"));
}

test "gemma4: live gfx90c /dev/kfd Layer 0 (sliding) & Layer 5 (global) parity + timing" {
    if (builtin.target.os.tag != .linux) return error.SkipZigTest;
    const kfd_rc = linux.open("/dev/kfd", .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
    if (linux.errno(kfd_rc) != .SUCCESS) return error.SkipZigTest;
    _ = linux.close(@intCast(kfd_rc));

    const gpa = testing.allocator;
    var dev = try kfd.KfdDevice.init(gpa);
    defer dev.deinit();

    var gfx_buf: [16]u8 = undefined;
    const target_name = dev.topology.gfxTargetName(&gfx_buf);
    if (!std.mem.eql(u8, target_name, "gfx90c")) return error.SkipZigTest;

    const hsaco_dir = resolveHsacoDir(testing.environ.getPosix("ZEST_HSACO_DIR"));
    var kernels = try KfdKernels.loadAll(gpa, &dev, hsaco_dir);
    defer kernels.deinit(&dev);

    var act = try KfdActivations.init(&dev);
    defer act.deinit(&dev);

    var cpu_st = try CpuLayerState.init(gpa);
    defer cpu_st.deinit(gpa);

    const tokens = [_]u32{ 2, 100, 105, 200 };
    var embeds: [tokens.len][MoEConfig.embed_dim]f32 = undefined;
    for (tokens, 0..) |tok, i| {
        loadTokenEmbedding(default_embed_path, tok, &embeds[i]) catch |err| switch (err) {
            error.FileNotFound => return error.SkipZigTest,
            else => return err,
        };
    }

    try verifyQ4GemvF16EdgeCases(&dev, &kernels);
    try verifyGpuArgmax(&dev, &kernels);
    try verifyAndBenchLayer(gpa, &dev, &kernels, &act, &cpu_st, &embeds, &tokens, 0, &LayerLayout.sliding, "Layer 0 (Sliding Attention)");
    try verifyAndBenchLayer(gpa, &dev, &kernels, &act, &cpu_st, &embeds, &tokens, 5, &LayerLayout.global, "Layer 5 (Global Attention)");
}
