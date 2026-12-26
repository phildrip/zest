//! Cross-backend, zero-LLVM, Core Zest (`.zest`, `-fzest`-verified) Qwen3
//! (`Qwen3ForCausalLM`) LLM inference engine targeting BOTH:
//! - NVIDIA CUDA (`sm_80+` / RTX 4090 `sm_89`) via `std.zest.gpu.cuda` + PTX 7.8
//!   (with `cp.async + ldmatrix` Tensor Core prefill and 30-reg FP16 decode GEMV)
//! - AMD `/dev/kfd` (`gfx90c` / Ryzen 7 5700G) via `std.zest.gpu.kfd` + AMDGCN `.hsaco`
//!   (single-AQL-batch-per-token execution over zero-copy cached `USERPTR` UMA)
//!
//! Why: One config-driven engine runs Qwen3-0.6B, Qwen3-4B, and arbitrary Qwen3
//! architectures with zero hardcoded layer dimensions, using `std.zest.gpu.graph.Graph`
//! to statically alias and formally verify (`verifyArenaPlan`) per-layer scratch buffers,
//! and `std.zest.gpu.trace.TraceSession` to export Perfetto execution traces.
//!
//! KFD PASID rule: All host `mmap` slabs and host arenas are declared strictly BEFORE
//! `KfdDevice` inside a dedicated execution scope that calls `dev.deinit()` before any
//! host `munmap`, allocator teardown, or Perfetto JSON file export.

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const gpu = std.zest.gpu;
const cuda = gpu.cuda;
const kfd = gpu.kfd;
const gk = gpu.kernel;
const graph = gpu.graph;
const trace = gpu.trace;
const schedule = gpu.schedule;
const cpu_exec = gpu.cpu_exec;

pub const zqw3_magic: [4]u8 = .{ 'Z', 'Q', 'W', '3' };
pub const zqw3_version: u32 = 1;
pub const tensor_align: u64 = 256;
pub const argmax_stage0_wgs: u32 = 256;

/// User-selected runtime backend policy (avoids boolean backend flags).
pub const RuntimeBackend = enum(u8) {
    auto,
    cuda,
    kfd,
};

/// Concrete active GPU backend after `auto` probing.
pub const ActiveBackend = enum(u8) {
    cuda,
    kfd,
};

/// Execution mode for a single `Qwen3Engine.forward` call.
pub const ForwardMode = enum(u8) {
    /// Prefills KV cache for `T` tokens without running final norm / LM head / argmax.
    prefill_only,
    /// Prefills `T` tokens and computes logits + greedy next token for the final token.
    prefill_and_logits,
    /// Single-token (`T = 1`) decode using fused GEMV + fused Gate+Up+SwiGLU + GPU argmax.
    decode_step,
};

/// Projection accumulation mode matching Core `.zest` kernel comptime specialization.
pub const GemmAccumMode = enum(u8) {
    overwrite,
    add_residual,
};

/// Embedding / LM-head weight tying policy parsed from `Zqw3Header.tie_word_embeddings`.
pub const TieMode = enum(u8) {
    untied,
    tied,
};

/// KFD `USERPTR` cache-coherence class for host-backed UMA allocations.
pub const KfdCoherence = enum(u8) {
    /// GPU L1/L2 cached (`MTYPE_NC`) for read-only weights or fence-synchronized GPU slabs.
    non_coherent,
    /// System-coherent (`KFD_IOC_ALLOC_MEM_FLAGS_COHERENT`) for frequent host/GPU handoffs.
    coherent,
};

/// Attention kernel selection policy (avoids boolean feature toggles).
pub const AttnBackend = enum(u8) {
    /// Uses Tensor Core FlashAttention-2 on CUDA (`head_dim == 128 and seq_len >= 64`), else scalar GQA.
    auto,
    /// Forces single-subgroup online-softmax scalar GQA (`qwen3_gqa_attn`) for all lengths.
    scalar,
    /// Forces Tensor Core FlashAttention-2 (`qwen3_flash_attn_mma`, CUDA `head_dim == 128` only).
    flash_mma,
};

/// Prefill linear-projection execution policy (composable enum replacing booleans).
///
/// - `.gpu_only`: executes all prefill projections on the active GPU backend.
/// - `.hetero_auto`: on zero-copy KFD UMA when `T >= 128` (where GPU has >= 2 `BM=64`
///   tiles), automatically runs concurrent CPU AVX2 + GPU `/dev/kfd` prefill projections.
/// - `.hetero_split`: runs concurrent CPU AVX2 + GPU `/dev/kfd` execution via
///   `cpu_exec.runHeteroSplit` on every prefill linear projection when `T >= 64` and
///   `hetero_gpu_pct < 100`.
pub const PrefillExecMode = enum(u8) {
    gpu_only,
    hetero_auto,
    hetero_split,
};

/// Resolves the canonical bounded CPU worker thread count used by BOTH pre-KFD
/// `cpu_exec.warmThreadPool(...)` and `Qwen3Engine.resolveHeteroPlan(...)`.
///
/// Why shared: Using one single source of truth guarantees `warmThreadPool` pre-spawns at
/// least as many persistent workers as `resolveHeteroPlan` will ever dispatch (including on
/// >16-thread hosts), preventing mid-inference `clone`/`mmap` while a `/dev/kfd` PASID is live.
pub fn resolveHeteroCpuThreads(mode: PrefillExecMode, requested: u32) u32 {
    if (mode == .gpu_only) return 0;
    if (requested > 0) return @min(requested, 64);
    const cpu_caps = cpu_exec.detectHostCpuCaps();
    const default_thr = @max(cpu_caps.physical_cores, cpu_caps.logical_threads -| 4);
    return @min(@max(default_thr, 1), 64);
}

/// Explicit AQL cache-coherence fence profile for batched KFD submissions.
pub const DispatchFence = enum(u8) {
    /// First dispatch of a batch reading host-written token IDs (`.system` acquire, `.agent` release).
    batch_begin,
    /// Intermediate GPU-to-GPU dispatch (`.agent` acquire/release, barrier = true).
    gpu_chain,
    /// Final dispatch producing host-read outputs (`.agent` acquire, `.system` release, signal attached).
    batch_end,
    /// Standalone host-synchronized dispatch (`.system` acquire, `.system` release, signal attached).
    single_sync,
};

/// Identifier for every compiled Core `.zest` Qwen3 kernel in `qwen3_manifest`.
pub const KernelId = enum(u8) {
    embed_rmsnorm,
    rmsnorm,
    f16_gemv_overwrite,
    f16_gemv_add,
    f16_gate_up_swiglu,
    qknorm_rope_kv,
    gqa_attn,
    flash_attn_mma,
    silu_mul,
    f32_to_f16,
    argmax,
    gemm_nt_mma_small_overwrite,
    gemm_nt_mma_small_add,
    gemm_nt_mma_large_overwrite,
    gemm_nt_mma_large_add,
    gemm_nt_portable_overwrite,
    gemm_nt_portable_add,
};

pub const kernel_count: usize = @typeInfo(KernelId).@"enum".field_names.len;

/// Exact 128-byte little-endian `ZQW3` v1 binary header written by `benchmarks/qwen3_convert.py`.
pub const Zqw3Header = extern struct {
    magic: [4]u8,
    version: u32,
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    tie_word_embeddings: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    max_position_embeddings: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    reserved_u32: u32,
    embed_off: u64,
    layers_off: u64,
    layer_stride: u64,
    final_norm_off: u64,
    lm_head_off: u64,
    total_bytes: u64,
    reserved_u64: [2]u64,

    comptime {
        if (@sizeOf(Zqw3Header) != 128) @compileError("Zqw3Header must be exactly 128 bytes");
    }

    /// Parses a `Zqw3Header` from the leading 128 bytes of a model image.
    pub fn parseFromBytes(bytes: []const u8) !Zqw3Header {
        if (bytes.len < @sizeOf(Zqw3Header)) return error.InvalidHeader;
        return std.mem.bytesToValue(Zqw3Header, bytes[0..@sizeOf(Zqw3Header)]);
    }

    /// Returns `n_heads * head_dim` (NOTE: differs from `hidden_size` in Qwen3!).
    pub inline fn qDim(self: Zqw3Header) u32 {
        return self.num_attention_heads * self.head_dim;
    }

    /// Returns `n_kv_heads * head_dim`.
    pub inline fn kvDim(self: Zqw3Header) u32 {
        return self.num_key_value_heads * self.head_dim;
    }

    /// Returns `q_dim + 2 * kv_dim`.
    pub inline fn qkvDim(self: Zqw3Header) u32 {
        return self.qDim() + 2 * self.kvDim();
    }

    /// Returns whether embedding and LM-head weights share the same tensor.
    pub inline fn tieMode(self: Zqw3Header) TieMode {
        return if (self.tie_word_embeddings != 0) .tied else .untied;
    }

    /// Validates all header invariants, checked byte-size arithmetic, alignments, and bounds against `file_size`.
    pub fn validate(self: Zqw3Header, file_size: u64) !void {
        if (!std.mem.eql(u8, &self.magic, &zqw3_magic)) return error.InvalidMagic;
        if (self.version != zqw3_version) return error.UnsupportedVersion;
        if (self.vocab_size == 0 or self.hidden_size == 0 or self.intermediate_size == 0) return error.InvalidConfig;
        if (self.num_hidden_layers == 0 or self.num_attention_heads == 0 or self.num_key_value_heads == 0) return error.InvalidConfig;
        if (self.num_attention_heads > 255 or self.num_key_value_heads > 255) return error.InvalidConfig;
        if (self.head_dim == 0 or (self.head_dim & 1) != 0 or self.head_dim > 256) return error.InvalidConfig;
        if ((self.hidden_size & 1) != 0 or (self.intermediate_size & 1) != 0) return error.InvalidConfig;
        if (self.num_attention_heads < self.num_key_value_heads) return error.InvalidConfig;
        if ((self.num_attention_heads % self.num_key_value_heads) != 0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps < 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) return error.InvalidConfig;
        if (self.tie_word_embeddings > 1) return error.InvalidConfig;
        if (self.total_bytes < @sizeOf(Zqw3Header) or self.total_bytes > file_size) return error.TruncatedModel;

        const rel = try LayerRelOffsets.computeChecked(self);
        if (self.layer_stride != rel.stride) return error.LayoutMismatch;
        if ((self.embed_off & (tensor_align - 1)) != 0 or
            (self.layers_off & (tensor_align - 1)) != 0 or
            (self.layer_stride & (tensor_align - 1)) != 0 or
            (self.final_norm_off & (tensor_align - 1)) != 0 or
            (self.lm_head_off & (tensor_align - 1)) != 0)
        {
            return error.UnalignedOffset;
        }

        const embed_elems = std.math.mul(u64, self.vocab_size, self.hidden_size) catch return error.Overflow;
        const embed_bytes = std.math.mul(u64, embed_elems, 2) catch return error.Overflow;
        const layers_bytes = std.math.mul(u64, self.num_hidden_layers, self.layer_stride) catch return error.Overflow;
        const final_norm_bytes = std.math.mul(u64, self.hidden_size, 4) catch return error.Overflow;
        const embed_end = std.math.add(u64, self.embed_off, embed_bytes) catch return error.Overflow;
        const layers_end = std.math.add(u64, self.layers_off, layers_bytes) catch return error.Overflow;
        const final_norm_end = std.math.add(u64, self.final_norm_off, final_norm_bytes) catch return error.Overflow;
        const lm_head_end = std.math.add(u64, self.lm_head_off, embed_bytes) catch return error.Overflow;
        if (embed_end > self.total_bytes) return error.TruncatedModel;
        if (layers_end > self.total_bytes) return error.TruncatedModel;
        if (final_norm_end > self.total_bytes) return error.TruncatedModel;
        if (lm_head_end > self.total_bytes) return error.TruncatedModel;
    }

    /// Computes total active weight bytes read during one autoregressive decode step (`T = 1`).
    pub fn decodeWeightBytes(self: Zqw3Header) u64 {
        const h: u64 = self.hidden_size;
        const inter: u64 = self.intermediate_size;
        const qd: u64 = self.qDim();
        const kvd: u64 = self.kvDim();
        const qkvd: u64 = qd + 2 * kvd;
        const per_layer: u64 = (qkvd * h + h * qd + 2 * inter * h + h * inter) * 2 +
            (2 * h + 2 * @as(u64, self.head_dim)) * 4;
        const lm_head: u64 = @as(u64, self.vocab_size) * h * 2;
        return @as(u64, self.num_hidden_layers) * per_layer + lm_head + h * 4;
    }

    /// Computes total GEMM FLOPs (`2 * M * N * K` across all 4 projections x all layers)
    /// for a prompt prefill of `seq_len` tokens.
    pub fn prefillGemmFlops(self: Zqw3Header, seq_len: u32) f64 {
        const t: f64 = @floatFromInt(seq_len);
        const h: f64 = @floatFromInt(self.hidden_size);
        const inter: f64 = @floatFromInt(self.intermediate_size);
        const qd: f64 = @floatFromInt(self.qDim());
        const qkvd: f64 = @floatFromInt(self.qkvDim());
        const layers: f64 = @floatFromInt(self.num_hidden_layers);
        const per_layer = 2.0 * t * (qkvd * h + h * qd + 2.0 * inter * h + h * inter);
        return layers * per_layer;
    }
};

/// Deterministic 256-byte-aligned relative byte offsets of every tensor inside one layer.
pub const LayerRelOffsets = struct {
    input_layernorm: u64,
    qkv_weight: u64,
    q_norm: u64,
    k_norm: u64,
    o_proj: u64,
    post_attention_layernorm: u64,
    gate_up_weight: u64,
    down_proj: u64,
    stride: u64,

    /// Computes 256-byte-aligned relative tensor byte offsets within one layer using
    /// overflow-checked arithmetic so adversarial header dimensions fail cleanly.
    pub fn computeChecked(hdr: Zqw3Header) !LayerRelOffsets {
        const h: u64 = hdr.hidden_size;
        const inter: u64 = hdr.intermediate_size;
        const hd: u64 = hdr.head_dim;
        const qd = std.math.mul(u64, hdr.num_attention_heads, hd) catch return error.Overflow;
        const kvd = std.math.mul(u64, hdr.num_key_value_heads, hd) catch return error.Overflow;
        const two_kvd = std.math.mul(u64, kvd, 2) catch return error.Overflow;
        const qkvd = std.math.add(u64, qd, two_kvd) catch return error.Overflow;

        var off: u64 = 0;
        const input_ln = try alignUpU64Checked(off, tensor_align);
        off = std.math.add(u64, input_ln, std.math.mul(u64, h, 4) catch return error.Overflow) catch return error.Overflow;

        const qkv_w = try alignUpU64Checked(off, tensor_align);
        const qkv_bytes = std.math.mul(u64, std.math.mul(u64, qkvd, h) catch return error.Overflow, 2) catch return error.Overflow;
        off = std.math.add(u64, qkv_w, qkv_bytes) catch return error.Overflow;

        const q_n = try alignUpU64Checked(off, tensor_align);
        const hd_bytes = std.math.mul(u64, hd, 4) catch return error.Overflow;
        off = std.math.add(u64, q_n, hd_bytes) catch return error.Overflow;

        const k_n = try alignUpU64Checked(off, tensor_align);
        off = std.math.add(u64, k_n, hd_bytes) catch return error.Overflow;

        const o_w = try alignUpU64Checked(off, tensor_align);
        const o_bytes = std.math.mul(u64, std.math.mul(u64, h, qd) catch return error.Overflow, 2) catch return error.Overflow;
        off = std.math.add(u64, o_w, o_bytes) catch return error.Overflow;

        const post_ln = try alignUpU64Checked(off, tensor_align);
        off = std.math.add(u64, post_ln, std.math.mul(u64, h, 4) catch return error.Overflow) catch return error.Overflow;

        const gu_w = try alignUpU64Checked(off, tensor_align);
        const gu_bytes = std.math.mul(u64, std.math.mul(u64, std.math.mul(u64, inter, 2) catch return error.Overflow, h) catch return error.Overflow, 2) catch return error.Overflow;
        off = std.math.add(u64, gu_w, gu_bytes) catch return error.Overflow;

        const down_w = try alignUpU64Checked(off, tensor_align);
        const down_bytes = std.math.mul(u64, std.math.mul(u64, h, inter) catch return error.Overflow, 2) catch return error.Overflow;
        off = std.math.add(u64, down_w, down_bytes) catch return error.Overflow;

        return .{
            .input_layernorm = input_ln,
            .qkv_weight = qkv_w,
            .q_norm = q_n,
            .k_norm = k_n,
            .o_proj = o_w,
            .post_attention_layernorm = post_ln,
            .gate_up_weight = gu_w,
            .down_proj = down_w,
            .stride = try alignUpU64Checked(off, tensor_align),
        };
    }

    /// Computes 256-byte-aligned relative tensor byte offsets for a pre-validated `Zqw3Header`.
    pub fn compute(hdr: Zqw3Header) LayerRelOffsets {
        return computeChecked(hdr) catch unreachable;
    }
};

/// Static 256-byte-aligned per-layer scratch arena layout planned and proven non-overlapping
/// by `std.zest.gpu.graph.Graph.planMemory()` + `Graph.verifyArenaPlan()`.
pub const LayerArenaPlan = struct {
    h1_off: u64,
    a16_qkv_off: u64,
    qkv_off: u64,
    attn_out_off: u64,
    a16_o_off: u64,
    h2_off: u64,
    a16_gu_off: u64,
    gate_up_off: u64,
    ffn_mid_off: u64,
    a16_down_off: u64,
    arena_plan: graph.ArenaPlan,
};

/// Builds a `std.zest.gpu.graph.Graph` for one Qwen3 transformer layer at batch size
/// `max_batch`, plans static 256-byte-aligned lifetime-aliased scratch offsets, and runs
/// `verifyArenaPlan()` to prove zero aliasing collisions.
pub fn planLayerArena(hdr: Zqw3Header, max_batch: u32) !LayerArenaPlan {
    const b: u64 = @max(max_batch, 1);
    const h: u64 = hdr.hidden_size;
    const qd: u64 = hdr.qDim();
    const qkvd: u64 = hdr.qkvDim();
    const inter: u64 = hdr.intermediate_size;

    var g = graph.Graph.init();
    const x_in = try g.addBuf(b * h * 4, .input);
    const w_sentinel = try g.addBuf(tensor_align, .weight);
    const x_mid = try g.addBuf(b * h * 4, .output);
    const x_out = try g.addBuf(b * h * 4, .output);

    const h1 = try g.addBuf(b * h * 4, .scratch);
    const a16_qkv = try g.addBuf(b * h * 2, .scratch);
    const qkv = try g.addBuf(b * qkvd * 4, .scratch);
    const attn_out = try g.addBuf(b * qd * 4, .scratch);
    const a16_o = try g.addBuf(b * qd * 2, .scratch);
    const h2 = try g.addBuf(b * h * 4, .scratch);
    const a16_gu = try g.addBuf(b * h * 2, .scratch);
    const gate_up = try g.addBuf(b * 2 * inter * 4, .scratch);
    const ffn_mid = try g.addBuf(b * inter * 4, .scratch);
    const a16_down = try g.addBuf(b * inter * 2, .scratch);

    _ = try g.addOp(.rmsnorm, &.{ x_in, w_sentinel }, &.{h1}, max_batch, hdr.hidden_size, 1);
    _ = try g.addOp(.copy, &.{h1}, &.{a16_qkv}, max_batch, hdr.hidden_size, 1);
    _ = try g.addOp(.matmul, &.{ a16_qkv, h1, w_sentinel }, &.{qkv}, max_batch, hdr.qkvDim(), hdr.hidden_size);
    _ = try g.addOp(.attention, &.{ qkv, w_sentinel }, &.{attn_out}, max_batch, hdr.qDim(), hdr.head_dim);
    _ = try g.addOp(.copy, &.{attn_out}, &.{a16_o}, max_batch, hdr.qDim(), 1);
    _ = try g.addOp(.matmul, &.{ a16_o, attn_out, x_in, w_sentinel }, &.{x_mid}, max_batch, hdr.hidden_size, hdr.qDim());
    _ = try g.addOp(.rmsnorm, &.{ x_mid, w_sentinel }, &.{h2}, max_batch, hdr.hidden_size, 1);
    _ = try g.addOp(.copy, &.{h2}, &.{a16_gu}, max_batch, hdr.hidden_size, 1);
    _ = try g.addOp(.matmul, &.{ a16_gu, h2, w_sentinel }, &.{gate_up}, max_batch, 2 * hdr.intermediate_size, hdr.hidden_size);
    // Include `h2` alongside `gate_up` so fused decode `f16_gate_up_swiglu(h2 -> ffn_mid)`
    // is formally guaranteed disjoint `h2` and `ffn_mid` offsets in `scratch_slab`.
    _ = try g.addOp(.silu, &.{ gate_up, h2 }, &.{ffn_mid}, max_batch, hdr.intermediate_size, 1);
    _ = try g.addOp(.copy, &.{ffn_mid}, &.{a16_down}, max_batch, hdr.intermediate_size, 1);
    _ = try g.addOp(.matmul, &.{ a16_down, ffn_mid, x_mid, w_sentinel }, &.{x_out}, max_batch, hdr.hidden_size, hdr.intermediate_size);

    const plan = try g.planMemory();
    try g.verifyArenaPlan();

    return .{
        .h1_off = g.bufs[h1].arena_offset,
        .a16_qkv_off = g.bufs[a16_qkv].arena_offset,
        .qkv_off = g.bufs[qkv].arena_offset,
        .attn_out_off = g.bufs[attn_out].arena_offset,
        .a16_o_off = g.bufs[a16_o].arena_offset,
        .h2_off = g.bufs[h2].arena_offset,
        .a16_gu_off = g.bufs[a16_gu].arena_offset,
        .gate_up_off = g.bufs[gate_up].arena_offset,
        .ffn_mid_off = g.bufs[ffn_mid].arena_offset,
        .a16_down_off = g.bufs[a16_down].arena_offset,
        .arena_plan = plan,
    };
}

/// Precomputes NeoX half-split RoPE `cos` and `sin` tables `[max_seq, head_dim / 2]` in
/// `f64` and narrows to `f32`, matching HuggingFace `Qwen3RotaryEmbedding` bit-accurately.
pub fn fillRopeTables(
    cos_out: []f32,
    sin_out: []f32,
    max_seq: u32,
    head_dim: u32,
    rope_theta: f64,
) void {
    const half: usize = head_dim / 2;
    std.debug.assert(cos_out.len >= @as(usize, max_seq) * half);
    std.debug.assert(sin_out.len >= @as(usize, max_seq) * half);
    const hd_f: f64 = @floatFromInt(head_dim);
    for (0..half) |i| {
        const exp_val: f64 = (@as(f64, @floatFromInt(i)) * 2.0) / hd_f;
        const inv_freq: f64 = 1.0 / std.math.pow(f64, rope_theta, exp_val);
        for (0..max_seq) |pos| {
            const angle: f64 = @as(f64, @floatFromInt(pos)) * inv_freq;
            const idx = pos * half + i;
            cos_out[idx] = @floatCast(@cos(angle));
            sin_out[idx] = @floatCast(@sin(angle));
        }
    }
}

/// Host-side IEEE-754 binary32 -> binary16 bit conversion matching `qwen3_f32_to_f16.zest`.
pub fn f32ToF16BitsHost(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    const sign: u32 = (bits >> 16) & 0x8000;
    const abs_bits: u32 = bits & 0x7fff_ffff;
    if (abs_bits > 0x7f80_0000) return @intCast(sign | 0x7e00);
    if (abs_bits >= 0x477f_e000) return @intCast(sign | 0x7bff);
    if (abs_bits < 0x3880_0000) {
        if (abs_bits < 0x3300_0000) return @intCast(sign);
        const exp_u: u32 = abs_bits >> 23;
        const shift: u5 = @intCast(113 -% exp_u);
        const mant: u32 = (abs_bits & 0x007f_ffff) | 0x0080_0000;
        const half_bit: u32 = @as(u32, 1) << (shift +% 12);
        const rem_mask: u32 = (half_bit << 1) -% 1;
        const rem: u32 = mant & rem_mask;
        const trunc: u32 = mant >> (shift +% 13);
        const round_up: u32 = @intFromBool(rem > half_bit or (rem == half_bit and (trunc & 1) != 0));
        return @intCast(sign | (trunc +% round_up));
    }
    const exp_h: u32 = ((abs_bits >> 23) -% 112) << 10;
    const mant_h: u32 = (abs_bits >> 13) & 0x03ff;
    const rem: u32 = abs_bits & 0x1fff;
    const round_up: u32 = @intFromBool(rem > 0x1000 or (rem == 0x1000 and (mant_h & 1) != 0));
    return @intCast(sign | ((exp_h | mant_h) +% round_up));
}

/// Host-side IEEE-754 binary16 -> binary32 conversion helper for tests and reference parity.
pub fn f16BitsToF32Host(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

// --- Push-constant structs matching Core `.zest` kernel ABIs byte-for-byte ---

const EmbedRmsNormPush = extern struct {
    embed: gk.ConstGlobalSlice(u16),
    tokens: gk.ConstGlobalSlice(u32),
    norm_w: gk.ConstGlobalSlice(f32),
    out_x: gk.GlobalSlice(f32),
    out_norm: gk.GlobalSlice(f32),
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
    seq_len: u32,
};

const RmsNormPush = extern struct {
    x: gk.ConstGlobalSlice(f32),
    w: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    n: u32,
    eps: f32,
    rows: u32,
    _pad: u32 = 0,
};

const F16GemvPush = extern struct {
    w: gk.ConstGlobalSlice(u32),
    x: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    rows: u32,
    cols: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const GateUpSwiGluPush = extern struct {
    w_gate_up: gk.ConstGlobalSlice(u32),
    x: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    inter: u32,
    cols: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const QkNormRopeKvPush = extern struct {
    qkv: gk.GlobalSlice(f32),
    q_norm: gk.ConstGlobalSlice(f32),
    k_norm: gk.ConstGlobalSlice(f32),
    cos_table: gk.ConstGlobalSlice(f32),
    sin_table: gk.ConstGlobalSlice(f32),
    k_cache: gk.GlobalSlice(f32),
    v_cache: gk.GlobalSlice(f32),
    dims_packed: u32,
    pos_start: u32,
    seq_len: u32,
    eps: f32,
};

const GqaAttnPush = extern struct {
    qkv: gk.ConstGlobalSlice(f32),
    k_cache: gk.ConstGlobalSlice(f32),
    v_cache: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_start: u32,
    seq_len: u32,
    qkv_stride: u32,
    scale: f32,
    _pad: u32 = 0,
};

const SiluMulPush = extern struct {
    gate_up: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    seq_len: u32,
    inter: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const F32ToF16Push = extern struct {
    src: gk.ConstGlobalSlice(f32),
    dst: gk.GlobalSlice(u16),
    n: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const GemmNtMmaPush = extern struct {
    a: gk.ConstGlobalSlice(u16),
    w: gk.ConstGlobalSlice(u16),
    c: gk.GlobalSlice(f32),
    m: u32,
    n: u32,
    k: u32,
    _pad: u32 = 0,
};

const GemmNtPortablePush = extern struct {
    a: gk.ConstGlobalSlice(f32),
    w: gk.ConstGlobalSlice(u16),
    c: gk.GlobalSlice(f32),
    m: u32,
    n: u32,
    k: u32,
    _pad: u32 = 0,
};

const ArgmaxPush = extern struct {
    in_vals: gk.ConstGlobalSlice(f32),
    in_idx: gk.ConstGlobalSlice(u32),
    out_vals: gk.GlobalSlice(f32),
    out_idx: gk.GlobalSlice(u32),
    n: u32,
    num_wgs: u32,
    stage: u32,
    _pad: u32 = 0,
};

// --- Utility helpers ---

/// Rounds `n` up to the next power-of-two `a` multiple with overflow checking.
pub fn alignUpU64Checked(n: u64, a: u64) !u64 {
    std.debug.assert(a > 0 and std.math.isPowerOfTwo(a));
    const sum = std.math.add(u64, n, a - 1) catch return error.Overflow;
    return sum & ~(a - 1);
}

/// Rounds `n` up to the next power-of-two `a` multiple (caller guarantees no overflow).
pub inline fn alignUpU64(n: u64, a: u64) u64 {
    return (n + (a - 1)) & ~(a - 1);
}

/// Overflow-free ceiling division `ceil(num / den)` for `u32`, returning `0` when `num == 0`.
pub inline fn ceilDivU32(num: u32, den: u32) u32 {
    if (num == 0) return 0;
    return (num - 1) / den + 1;
}

fn nowNs(io: std.Io) u64 {
    const ns = std.Io.Clock.awake.now(io).nanoseconds;
    return if (ns > 0) @intCast(ns) else 0;
}

/// Allocates 4096-byte page-aligned zeroed anonymous host RAM for KFD USERPTR registration.
/// Caller must unmap strictly AFTER `KfdDevice.deinit()` (AMD KFD PASID rule).
pub fn mmapHostPages(byte_len: usize) ![]align(4096) u8 {
    const aligned = try kfd.alignUp4096(@max(byte_len, 4096));
    const rc = linux.mmap(
        null,
        aligned,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (linux.errno(rc) != .SUCCESS or rc == 0) return error.OutOfMemory;
    const ptr: [*]align(4096) u8 = @ptrFromInt(rc);
    return ptr[0..aligned];
}

/// Unmaps an anonymous host page allocation created by `mmapHostPages`.
/// Must be called strictly AFTER `KfdDevice.deinit()` while no PASID compute queue is live.
pub fn munmapHostPages(slice: []align(4096) u8) void {
    _ = linux.munmap(slice.ptr, slice.len);
}

fn preadExact(fd: linux.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const chunk = dst[done..];
        const rc = linux.pread(fd, chunk.ptr, chunk.len, @intCast(offset + done));
        if (linux.errno(rc) != .SUCCESS) return error.IoError;
        if (rc == 0) return error.UnexpectedEof;
        done += rc;
    }
}

/// Owning container of anonymous host `mmap` slabs kept alive for the entire KFD PASID
/// lifetime and unmapped strictly AFTER `KfdDevice.deinit()`.
pub const KfdHostSlabs = struct {
    weights: ?[]align(4096) u8 = null,
    kv_cache: ?[]align(4096) u8 = null,
    scratch: ?[]align(4096) u8 = null,
    persist: ?[]align(4096) u8 = null,

    /// Unmaps all owned anonymous host slabs in reverse registration order.
    pub fn deinit(self: *KfdHostSlabs) void {
        if (self.persist) |s| munmapHostPages(s);
        if (self.scratch) |s| munmapHostPages(s);
        if (self.kv_cache) |s| munmapHostPages(s);
        if (self.weights) |s| munmapHostPages(s);
        self.* = .{};
    }
};

/// Unified device buffer view (64-bit GPU VA + optional host pointer for zero-copy UMA).
pub const DeviceSlab = struct {
    va: u64 = 0,
    bytes: usize = 0,
    host_ptr: ?[*]u8 = null,
    cuda_buf: cuda.Buffer(u64) = .{},
    kfd_buf: kfd.KfdBuffer = .{},
};

/// Cross-backend GPU runtime hosting compiled PTX 7.8 (`cuda`) or AMDGCN `.hsaco` (`kfd`)
/// kernels behind a flat, zero-virtual-dispatch interface.
pub const GpuRuntime = struct {
    backend: ActiveBackend = .kfd,
    cuda_dev: ?cuda.Device = null,
    cuda_mods: [kernel_count]?cuda.Module = @splat(null),
    cuda_fns: [kernel_count]?cuda.Function = @splat(null),
    cuda_ev_start: ?cuda.Event = null,
    cuda_ev_stop: ?cuda.Event = null,

    kfd_dev: ?kfd.KfdDevice = null,
    kfd_dev_borrowed: ?*kfd.KfdDevice = null,
    kfd_mods: [kernel_count]?kfd.HsacoModule = @splat(null),
    kfd_fns: [kernel_count]?kfd.HsacoKernel = @splat(null),
    kfd_pending_sig: ?kfd.KfdSignal = null,

    /// Returns the active KFD device handle (either owned or borrowed from an outer host session).
    pub inline fn activeKfdDevice(self: *GpuRuntime) ?*kfd.KfdDevice {
        if (self.kfd_dev) |*d| return d;
        return self.kfd_dev_borrowed;
    }

    /// Initializes KFD runtime by borrowing an already-open `*kfd.KfdDevice` and loading
    /// AMDGCN `.hsaco` binaries from a caller-provided table (no compile-time manifest needed).
    ///
    /// Why: Linux `/dev/kfd` allows only one active PASID per process; borrowing lets
    /// multi-workload heterogeneous suites share one long-lived KFD session across Qwen3 and
    /// other compute pipelines without duplicating kernel loading or closing the PASID.
    pub fn initKfdBorrowedFromTableInPlace(
        self: *GpuRuntime,
        dev: *kfd.KfdDevice,
        hsaco_table: [kernel_count]?[]const u8,
    ) !void {
        self.* = .{
            .backend = .kfd,
            .kfd_dev_borrowed = dev,
        };
        errdefer self.deinit();

        for (hsaco_table, 0..) |opt_elf, i| {
            const elf = opt_elf orelse continue;
            var mod = try dev.loadHsaco(elf);
            errdefer mod.deinit(dev);
            const kern = try mod.getKernel("main");
            self.kfd_mods[i] = mod;
            self.kfd_fns[i] = kern;
        }
    }

    /// Initializes the requested backend in-place so child CUDA `Module`/`Function`/`Event`
    /// handles store stable `*cuda.Device` pointers into the caller's live `GpuRuntime`.
    /// For `.kfd`, `kfd_allocator` should be a host `ArenaAllocator` declared BEFORE this
    /// struct so `KfdDevice` metadata allocations never invoke `munmap()` while PASID is live.
    pub fn initInPlace(self: *GpuRuntime, req: RuntimeBackend, kfd_allocator: std.mem.Allocator) !void {
        self.* = .{};
        switch (req) {
            .cuda => try self.initCudaInPlace(),
            .kfd => try self.initKfdInPlace(kfd_allocator),
            .auto => {
                self.initCudaInPlace() catch {
                    self.deinit();
                    try self.initKfdInPlace(kfd_allocator);
                };
            },
        }
    }

    fn initCudaInPlace(self: *GpuRuntime) !void {
        const manifest = @import("qwen3_manifest");
        self.* = .{ .backend = .cuda };
        self.cuda_dev = try cuda.Device.init(0);
        errdefer self.deinit();

        const dev_ptr = &self.cuda_dev.?;
        self.cuda_ev_start = try cuda.Event.init(dev_ptr);
        self.cuda_ev_stop = try cuda.Event.init(dev_ptr);

        const ptx_table = [kernel_count][:0]const u8{
            manifest.ptx.embed_rmsnorm,
            manifest.ptx.rmsnorm,
            manifest.ptx.f16_gemv_overwrite,
            manifest.ptx.f16_gemv_add,
            manifest.ptx.f16_gate_up_swiglu,
            manifest.ptx.qknorm_rope_kv,
            manifest.ptx.gqa_attn,
            manifest.ptx.flash_attn_mma,
            manifest.ptx.silu_mul,
            manifest.ptx.f32_to_f16,
            manifest.ptx.argmax,
            manifest.ptx.gemm_nt_mma_small_overwrite,
            manifest.ptx.gemm_nt_mma_small_add,
            manifest.ptx.gemm_nt_mma_large_overwrite,
            manifest.ptx.gemm_nt_mma_large_add,
            manifest.ptx.gemm_nt_portable_overwrite,
            manifest.ptx.gemm_nt_portable_add,
        };

        for (ptx_table, 0..) |ptx_src, i| {
            var mod = cuda.Module.loadPtx(dev_ptr, ptx_src) catch |err| {
                std.debug.print("CUDA PTX load failed for kernel {d}: {s}\n", .{ i, dev_ptr.jitErrorLog() });
                return err;
            };
            errdefer mod.deinit();
            const func = try mod.getFunction("main");
            self.cuda_mods[i] = mod;
            self.cuda_fns[i] = func;
        }
    }

    fn initKfdInPlace(self: *GpuRuntime, allocator: std.mem.Allocator) !void {
        const manifest = @import("qwen3_manifest");
        self.* = .{ .backend = .kfd };
        self.kfd_dev = try kfd.KfdDevice.init(allocator);
        errdefer self.deinit();

        const dev_ptr = &self.kfd_dev.?;
        const hsaco_table = [kernel_count]?[]const u8{
            manifest.hsaco.embed_rmsnorm,
            manifest.hsaco.rmsnorm,
            manifest.hsaco.f16_gemv_overwrite,
            manifest.hsaco.f16_gemv_add,
            manifest.hsaco.f16_gate_up_swiglu,
            manifest.hsaco.qknorm_rope_kv,
            manifest.hsaco.gqa_attn,
            null, // PTX Tensor Core FlashAttention-2 only
            manifest.hsaco.silu_mul,
            manifest.hsaco.f32_to_f16,
            manifest.hsaco.argmax,
            null, // PTX Tensor Core GEMM only
            null,
            null,
            null,
            manifest.hsaco.gemm_nt_portable_overwrite,
            manifest.hsaco.gemm_nt_portable_add,
        };

        for (hsaco_table, 0..) |opt_elf, i| {
            const elf = opt_elf orelse continue;
            var mod = try dev_ptr.loadHsaco(elf);
            errdefer mod.deinit(dev_ptr);
            const kern = try mod.getKernel("main");
            self.kfd_mods[i] = mod;
            self.kfd_fns[i] = kern;
        }
    }

    /// Destroys all loaded modules, events, pending signals, and any owned GPU device handle.
    /// When borrowing an outer `*kfd.KfdDevice`, releases only Qwen3 modules/signals without
    /// closing the borrowed PASID. Idempotent across repeated calls.
    pub fn deinit(self: *GpuRuntime) void {
        if (self.cuda_ev_stop) |*e| {
            e.deinit();
            self.cuda_ev_stop = null;
        }
        if (self.cuda_ev_start) |*e| {
            e.deinit();
            self.cuda_ev_start = null;
        }
        for (&self.cuda_mods) |*m| {
            if (m.*) |*mod| mod.deinit();
            m.* = null;
        }
        self.cuda_fns = @splat(null);
        if (self.cuda_dev) |*d| {
            d.deinit();
            self.cuda_dev = null;
        }
        if (self.activeKfdDevice()) |d| {
            if (self.kfd_pending_sig) |sig| {
                d.releaseSignal(sig);
                self.kfd_pending_sig = null;
            }
            for (&self.kfd_mods) |*m| {
                if (m.*) |*mod| mod.deinit(d);
                m.* = null;
            }
            self.kfd_fns = @splat(null);
            if (self.kfd_dev) |*owned| {
                owned.deinit();
                self.kfd_dev = null;
            }
            self.kfd_dev_borrowed = null;
        }
    }

    /// Returns the hardware subgroup width (`32` on CUDA Warp32, `64` on AMD `gfx90c` Wave64).
    pub fn subgroupSize(self: *const GpuRuntime) u32 {
        return switch (self.backend) {
            .cuda => 32,
            .kfd => 64,
        };
    }

    /// Returns `true` when the active GPU exposes `sm_80+` FP16->FP32 Tensor Cores (`m16n8k16`).
    pub fn hasTensorCores(self: *const GpuRuntime) bool {
        return switch (self.backend) {
            .cuda => self.cuda_dev.?.deviceCaps().matrix_unit == .nvidia_mma_m16n8k16_f16,
            .kfd => false,
        };
    }

    /// Allocates a 256-byte-aligned device slab (up to 32 GiB on CUDA via `Buffer(u64)`,
    /// or zero-copy `USERPTR` on KFD backed by an unoccupied caller-owned `kfd_host_slot`).
    pub fn allocSlab(
        self: *GpuRuntime,
        byte_size: usize,
        kfd_host_slot: *?[]align(4096) u8,
        coherence: KfdCoherence,
    ) !DeviceSlab {
        const aligned_u64 = try alignUpU64Checked(@max(@as(u64, byte_size), 256), 256);
        const aligned: usize = @intCast(aligned_u64);
        switch (self.backend) {
            .cuda => {
                const n_u64 = aligned / 8;
                const buf = try cuda.Buffer(u64).alloc(&self.cuda_dev.?, n_u64);
                return .{
                    .va = buf.devicePtr(),
                    .bytes = aligned,
                    .cuda_buf = buf,
                };
            },
            .kfd => {
                if (kfd_host_slot.* != null) return error.SlabSlotOccupied;
                const pages = try mmapHostPages(aligned);
                kfd_host_slot.* = pages;
                @memset(pages, 0);
                const dev = self.activeKfdDevice().?;
                const kbuf = switch (coherence) {
                    .coherent => try dev.registerUserPtr(pages),
                    .non_coherent => try dev.registerUserPtrNonCoherent(pages),
                };
                return .{
                    .va = kbuf.va_addr,
                    .bytes = pages.len,
                    .host_ptr = pages.ptr,
                    .kfd_buf = kbuf,
                };
            },
        }
    }

    /// Frees a device slab (for KFD, unregisters USERPTR without unmapping host pages).
    pub fn freeSlab(self: *GpuRuntime, slab: *DeviceSlab) void {
        switch (self.backend) {
            .cuda => slab.cuda_buf.deinit(),
            .kfd => {
                if (self.activeKfdDevice()) |d| {
                    if (slab.kfd_buf.handle != 0) d.freeBuffer(&slab.kfd_buf);
                }
            },
        }
        slab.* = .{};
    }

    /// Uploads `data` to `slab[byte_off .. byte_off + data.len]` with strict bounds checking.
    pub fn uploadBytes(self: *GpuRuntime, slab: *DeviceSlab, byte_off: usize, data: []const u8) !void {
        const end = std.math.add(usize, byte_off, data.len) catch return error.Overflow;
        if (end > slab.bytes) return error.OutOfBounds;
        if (data.len == 0) return;
        switch (self.backend) {
            .cuda => {
                const dev = &self.cuda_dev.?;
                const dst = slab.va + @as(u64, byte_off);
                if (dev.api.cuMemcpyHtoD_v2(dst, data.ptr, data.len) != 0) return error.CudaCallFailed;
            },
            .kfd => {
                const dst = slab.host_ptr.?[byte_off..end];
                @memcpy(dst, data);
                kfd.flushCacheRange(@intFromPtr(dst.ptr), data.len);
            },
        }
    }

    /// Downloads `out.len` bytes from `slab[byte_off .. byte_off + out.len]` with strict bounds checking.
    pub fn downloadBytes(self: *GpuRuntime, slab: *const DeviceSlab, byte_off: usize, out: []u8) !void {
        const end = std.math.add(usize, byte_off, out.len) catch return error.Overflow;
        if (end > slab.bytes) return error.OutOfBounds;
        if (out.len == 0) return;
        switch (self.backend) {
            .cuda => {
                const dev = &self.cuda_dev.?;
                const src = slab.va + @as(u64, byte_off);
                if (dev.api.cuMemcpyDtoH_v2(out.ptr, src, out.len) != 0) return error.CudaCallFailed;
            },
            .kfd => {
                const src = slab.host_ptr.?[byte_off..end];
                kfd.flushCacheRange(@intFromPtr(src.ptr), out.len);
                @memcpy(out, src);
            },
        }
    }

    /// Dispatches one kernel (`grid_wg` is in WORKGROUPS on BOTH backends; checked and
    /// converted to work-items automatically for KFD HSA AQL).
    pub fn dispatch(
        self: *GpuRuntime,
        id: KernelId,
        grid_wg: [3]u32,
        wg: [3]u32,
        push_bytes: []const u8,
        fence: DispatchFence,
    ) !void {
        const idx: usize = @backingInt(id);
        switch (self.backend) {
            .cuda => {
                const func = self.cuda_fns[idx] orelse return error.UnsupportedKernel;
                try func.launch(grid_wg, wg, push_bytes);
            },
            .kfd => {
                const dev = self.activeKfdDevice().?;
                const kern = self.kfd_fns[idx] orelse return error.UnsupportedKernel;
                const grid_items = [3]u32{
                    std.math.mul(u32, grid_wg[0], wg[0]) catch return error.Overflow,
                    std.math.mul(u32, grid_wg[1], wg[1]) catch return error.Overflow,
                    std.math.mul(u32, grid_wg[2], wg[2]) catch return error.Overflow,
                };
                var acq: kfd.FenceScope = .agent;
                var rel: kfd.FenceScope = .agent;
                var sig: ?kfd.KfdSignal = null;
                switch (fence) {
                    .batch_begin => {
                        acq = .system;
                        rel = .agent;
                    },
                    .gpu_chain => {
                        acq = .agent;
                        rel = .agent;
                    },
                    .batch_end => {
                        acq = .agent;
                        rel = .system;
                        sig = try dev.allocSignal();
                    },
                    .single_sync => {
                        acq = .system;
                        rel = .system;
                        sig = try dev.allocSignal();
                    },
                }
                errdefer if (sig) |s| dev.releaseSignal(s);
                try dev.enqueueScoped(kern, grid_items, wg, push_bytes, true, acq, rel, sig);
                if (sig) |s| self.kfd_pending_sig = s;
            },
        }
    }

    /// Commits any pending KFD AQL batch (single doorbell write) and synchronizes the device.
    pub fn syncBatch(self: *GpuRuntime) !void {
        switch (self.backend) {
            .cuda => try self.cuda_dev.?.sync(),
            .kfd => {
                const dev = self.activeKfdDevice().?;
                if (self.kfd_pending_sig) |sig| {
                    self.kfd_pending_sig = null;
                    try dev.submitAndWaitTimeout(sig, 30_000_000_000);
                } else {
                    dev.ringDoorbell();
                }
            },
        }
    }

    /// Records the CUDA start event (no-op on KFD, which uses steady monotonic clock).
    pub fn recordStartEvent(self: *GpuRuntime) !void {
        if (self.backend == .cuda) {
            try self.cuda_ev_start.?.record();
        }
    }

    /// Records the CUDA stop event, syncs, and returns elapsed milliseconds (null on KFD).
    pub fn stopEventElapsedMs(self: *GpuRuntime) !?f64 {
        if (self.backend == .cuda) {
            try self.cuda_ev_stop.?.record();
            try self.cuda_ev_stop.?.sync();
            const ms = try cuda.Event.elapsedMs(&self.cuda_ev_start.?, &self.cuda_ev_stop.?);
            return @as(f64, ms);
        }
        return null;
    }

    /// Loads a ZQW3 model file from disk into `weights_slab` (streamed in 32 MiB chunks
    /// on CUDA to support >4 GiB models like Qwen3-4B; direct `pread` into KFD USERPTR).
    pub fn loadModelFile(
        self: *GpuRuntime,
        path_z: [*:0]const u8,
        kfd_weight_slot: *?[]align(4096) u8,
    ) !struct { header: Zqw3Header, slab: DeviceSlab } {
        const fd_rc = linux.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(fd_rc) != .SUCCESS) return error.FileNotFound;
        const fd: linux.fd_t = @intCast(fd_rc);
        defer _ = linux.close(fd);

        const end_rc = linux.lseek(fd, 0, linux.SEEK.END);
        if (linux.errno(end_rc) != .SUCCESS) return error.IoError;
        const file_size: u64 = @intCast(end_rc);

        var hdr_bytes: [128]u8 = undefined;
        try preadExact(fd, &hdr_bytes, 0);
        const hdr = try Zqw3Header.parseFromBytes(&hdr_bytes);
        try hdr.validate(file_size);

        const total: usize = @intCast(hdr.total_bytes);
        switch (self.backend) {
            .kfd => {
                if (kfd_weight_slot.* != null) return error.SlabSlotOccupied;
                const pages = try mmapHostPages(total);
                kfd_weight_slot.* = pages;
                try preadExact(fd, pages[0..total], 0);
                kfd.flushCacheRange(@intFromPtr(pages.ptr), total);
                const kbuf = try self.activeKfdDevice().?.registerUserPtrNonCoherent(pages);
                return .{
                    .header = hdr,
                    .slab = .{
                        .va = kbuf.va_addr,
                        .bytes = pages.len,
                        .host_ptr = pages.ptr,
                        .kfd_buf = kbuf,
                    },
                };
            },
            .cuda => {
                var slab = try self.allocSlab(total, kfd_weight_slot, .non_coherent);
                errdefer self.freeSlab(&slab);

                const chunk_size: usize = 32 * 1024 * 1024;
                const stage = try mmapHostPages(@min(total, chunk_size));
                defer munmapHostPages(stage);

                var off: usize = 0;
                while (off < total) {
                    const n = @min(chunk_size, total - off);
                    try preadExact(fd, stage[0..n], off);
                    try self.uploadBytes(&slab, off, stage[0..n]);
                    off += n;
                }
                return .{ .header = hdr, .slab = slab };
            },
        }
    }
};

/// Persistent non-scratch buffer layout packed into one contiguous 256B-aligned device slab.
const PersistLayout = struct {
    x_off: u64,
    final_norm_off: u64,
    logits_off: u64,
    argmax_vals_off: u64,
    argmax_idx_off: u64,
    out_val_off: u64,
    out_tok_off: u64,
    tokens_off: u64,
    cos_off: u64,
    sin_off: u64,
    total_bytes: u64,

    fn compute(hdr: Zqw3Header, max_batch: u32, max_seq: u32) PersistLayout {
        var off: u64 = 0;
        const x_off = alignUpU64(off, tensor_align);
        off = x_off + @as(u64, max_batch) * hdr.hidden_size * 4;
        const fn_off = alignUpU64(off, tensor_align);
        off = fn_off + @as(u64, hdr.hidden_size) * 4;
        const logits_off = alignUpU64(off, tensor_align);
        off = logits_off + @as(u64, hdr.vocab_size) * 4;
        const av_off = alignUpU64(off, tensor_align);
        off = av_off + @as(u64, argmax_stage0_wgs) * 4;
        const ai_off = alignUpU64(off, tensor_align);
        off = ai_off + @as(u64, argmax_stage0_wgs) * 4;
        const ov_off = alignUpU64(off, tensor_align);
        off = ov_off + 4;
        const ot_off = alignUpU64(off, tensor_align);
        off = ot_off + 4;
        const tok_off = alignUpU64(off, tensor_align);
        off = tok_off + @as(u64, max_batch) * 4;
        const half: u64 = hdr.head_dim / 2;
        const cos_off = alignUpU64(off, tensor_align);
        off = cos_off + @as(u64, max_seq) * half * 4;
        const sin_off = alignUpU64(off, tensor_align);
        off = sin_off + @as(u64, max_seq) * half * 4;
        return .{
            .x_off = x_off,
            .final_norm_off = fn_off,
            .logits_off = logits_off,
            .argmax_vals_off = av_off,
            .argmax_idx_off = ai_off,
            .out_val_off = ov_off,
            .out_tok_off = ot_off,
            .tokens_off = tok_off,
            .cos_off = cos_off,
            .sin_off = sin_off,
            .total_bytes = alignUpU64(off, tensor_align),
        };
    }
};

/// Config-driven cross-GPU Qwen3 inference engine (supports Qwen3-0.6B, Qwen3-4B, and
/// arbitrary `Qwen3ForCausalLM` dimensions with zero hardcoded layer sizes).
pub const Qwen3Engine = struct {
    rt: *GpuRuntime,
    hdr: Zqw3Header,
    rel: LayerRelOffsets,
    arena: LayerArenaPlan,
    persist_layout: PersistLayout,
    max_batch: u32,
    max_seq: u32,
    kv_layer_bytes: u64,
    attn_backend: AttnBackend = .auto,
    prefill_mode: PrefillExecMode = .gpu_only,
    hetero_gpu_pct: u8 = 60,
    hetero_cpu_threads: u32 = 12,
    scratch_coherence: KfdCoherence = .non_coherent,

    weights_slab: DeviceSlab,
    kv_slab: DeviceSlab,
    scratch_slab: DeviceSlab,
    persist_slab: DeviceSlab,

    /// Initializes the engine with default `.non_coherent` GPU-cached scratch slab.
    pub fn init(
        rt: *GpuRuntime,
        hdr: Zqw3Header,
        weights_slab: DeviceSlab,
        max_batch: u32,
        max_seq: u32,
        kfd_slabs: *KfdHostSlabs,
        scratch_alloc: std.mem.Allocator,
    ) !Qwen3Engine {
        return initWithCoherence(rt, hdr, weights_slab, max_batch, max_seq, kfd_slabs, scratch_alloc, .non_coherent);
    }

    /// Validates runtime hardware/kernel-index limits against `(hdr, max_batch, max_seq)`,
    /// plans & verifies the static per-layer scratch arena via `std.zest.gpu.graph.Graph`,
    /// allocates KV/scratch/persistent device slabs, and uploads f64-precomputed RoPE tables.
    ///
    /// `scratch_coherence` controls KFD `USERPTR` caching for `scratch_slab`: `.non_coherent`
    /// keeps `A` activations GPU L1/L2 cached across all N-tiles (synchronized across CPU/GPU
    /// hetero splits via HSA `.system` fences + targeted `kfd.flushCacheRange`), while
    /// `.coherent` enables hardware-snooped pages without explicit CPU cache flushes.
    /// Takes ownership of `weights_slab` on success.
    pub fn initWithCoherence(
        rt: *GpuRuntime,
        hdr: Zqw3Header,
        weights_slab: DeviceSlab,
        max_batch: u32,
        max_seq: u32,
        kfd_slabs: *KfdHostSlabs,
        scratch_alloc: std.mem.Allocator,
        scratch_coherence: KfdCoherence,
    ) !Qwen3Engine {
        if (max_batch == 0 or max_seq == 0) return error.InvalidConfig;
        if (hdr.head_dim > rt.subgroupSize() * 4) return error.UnsupportedHeadDim;

        // Verify all kernel buffer element counts fit within the 32-bit masked GPU index caps.
        const max_u16_elems: u64 = 0x7fff_ffff;
        const max_u32_elems: u64 = 0x3fff_ffff;
        const embed_elems = std.math.mul(u64, hdr.vocab_size, hdr.hidden_size) catch return error.Overflow;
        const lm_u32_elems = embed_elems / 2;
        const qkv_elems = std.math.mul(u64, max_batch, hdr.qkvDim()) catch return error.Overflow;
        const gu_elems = std.math.mul(u64, max_batch, std.math.mul(u64, 2, hdr.intermediate_size) catch return error.Overflow) catch return error.Overflow;
        const kv_layer_elems = std.math.mul(u64, max_seq, hdr.kvDim()) catch return error.Overflow;
        const rope_elems_u64 = std.math.mul(u64, max_seq, hdr.head_dim / 2) catch return error.Overflow;
        if (embed_elems > max_u16_elems or
            lm_u32_elems > max_u32_elems or
            qkv_elems > max_u32_elems or
            gu_elems > max_u32_elems or
            kv_layer_elems > max_u32_elems or
            rope_elems_u64 > max_u32_elems)
        {
            return error.KernelIndexCapExceeded;
        }

        const rel = try LayerRelOffsets.computeChecked(hdr);
        const arena = try planLayerArena(hdr, max_batch);
        const persist_layout = PersistLayout.compute(hdr, max_batch, max_seq);

        const kv_layer_bytes: u64 = try alignUpU64Checked(std.math.mul(u64, kv_layer_elems, 4) catch return error.Overflow, tensor_align);
        const kv_total_u64 = std.math.mul(u64, std.math.mul(u64, hdr.num_hidden_layers, 2) catch return error.Overflow, kv_layer_bytes) catch return error.Overflow;
        const kv_total_bytes: usize = std.math.cast(usize, kv_total_u64) orelse return error.Overflow;

        var kv_slab = try rt.allocSlab(kv_total_bytes, &kfd_slabs.kv_cache, .non_coherent);
        errdefer rt.freeSlab(&kv_slab);

        const scratch_bytes: usize = std.math.cast(usize, @max(arena.arena_plan.planned_arena_bytes, tensor_align)) orelse return error.Overflow;
        var scratch_slab = try rt.allocSlab(scratch_bytes, &kfd_slabs.scratch, scratch_coherence);
        errdefer rt.freeSlab(&scratch_slab);

        const persist_bytes: usize = std.math.cast(usize, persist_layout.total_bytes) orelse return error.Overflow;
        var persist_slab = try rt.allocSlab(persist_bytes, &kfd_slabs.persist, .coherent);
        errdefer rt.freeSlab(&persist_slab);

        // Precompute RoPE tables in f64 on host and upload once.
        const rope_elems: usize = @intCast(rope_elems_u64);
        const cos_h = try scratch_alloc.alloc(f32, rope_elems);
        const sin_h = try scratch_alloc.alloc(f32, rope_elems);
        fillRopeTables(cos_h, sin_h, max_seq, hdr.head_dim, @as(f64, hdr.rope_theta));
        try rt.uploadBytes(&persist_slab, @intCast(persist_layout.cos_off), std.mem.sliceAsBytes(cos_h));
        try rt.uploadBytes(&persist_slab, @intCast(persist_layout.sin_off), std.mem.sliceAsBytes(sin_h));

        return .{
            .rt = rt,
            .hdr = hdr,
            .rel = rel,
            .arena = arena,
            .persist_layout = persist_layout,
            .max_batch = max_batch,
            .max_seq = max_seq,
            .kv_layer_bytes = kv_layer_bytes,
            .scratch_coherence = scratch_coherence,
            .weights_slab = weights_slab,
            .kv_slab = kv_slab,
            .scratch_slab = scratch_slab,
            .persist_slab = persist_slab,
        };
    }

    /// Releases all GPU device slabs owned by this engine (`persist`, `scratch`, `kv`, `weights`).
    pub fn deinit(self: *Qwen3Engine) void {
        self.rt.freeSlab(&self.persist_slab);
        self.rt.freeSlab(&self.scratch_slab);
        self.rt.freeSlab(&self.kv_slab);
        self.rt.freeSlab(&self.weights_slab);
    }

    inline fn layerVa(self: *const Qwen3Engine, layer: u32, rel_off: u64) u64 {
        return self.weights_slab.va + self.hdr.layers_off + @as(u64, layer) * self.hdr.layer_stride + rel_off;
    }

    inline fn kCacheVa(self: *const Qwen3Engine, layer: u32) u64 {
        return self.kv_slab.va + (@as(u64, layer) * 2) * self.kv_layer_bytes;
    }

    inline fn vCacheVa(self: *const Qwen3Engine, layer: u32) u64 {
        return self.kv_slab.va + (@as(u64, layer) * 2 + 1) * self.kv_layer_bytes;
    }

    inline fn scratchVa(self: *const Qwen3Engine, off: u64) u64 {
        return self.scratch_slab.va + off;
    }

    inline fn persistVa(self: *const Qwen3Engine, off: u64) u64 {
        return self.persist_slab.va + off;
    }

    /// Dispatches a prefill linear projection `C[T, N] = A[T, K] * W[N, K]^T` (+ optional residual).
    fn dispatchPrefillLinear(
        self: *Qwen3Engine,
        a_f32_va: u64,
        a_f16_va: u64,
        w_f16_va: u64,
        c_f32_va: u64,
        t_len: u32,
        n_out: u32,
        k_in: u32,
        accum: GemmAccumMode,
        fence: DispatchFence,
    ) !void {
        if (self.rt.hasTensorCores()) {
            const total_a = t_len * k_in;
            const cvt_push: F32ToF16Push = .{
                .src = gk.ConstGlobalSlice(f32).init(a_f32_va, total_a),
                .dst = gk.GlobalSlice(u16).init(a_f16_va, total_a),
                .n = total_a,
            };
            try self.rt.dispatch(.f32_to_f16, .{ ceilDivU32(total_a, 256), 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cvt_push), .gpu_chain);

            const use_large = t_len >= 256;
            const bm: u32 = if (use_large) 128 else 64;
            const bn: u32 = if (use_large) 128 else 64;
            const wg_x: u32 = if (use_large) 256 else 128;
            const kid: KernelId = if (use_large)
                (if (accum == .overwrite) .gemm_nt_mma_large_overwrite else .gemm_nt_mma_large_add)
            else
                (if (accum == .overwrite) .gemm_nt_mma_small_overwrite else .gemm_nt_mma_small_add);

            const gemm_push: GemmNtMmaPush = .{
                .a = gk.ConstGlobalSlice(u16).init(a_f16_va, total_a),
                .w = gk.ConstGlobalSlice(u16).init(w_f16_va, n_out * k_in),
                .c = gk.GlobalSlice(f32).init(c_f32_va, t_len * n_out),
                .m = t_len,
                .n = n_out,
                .k = k_in,
            };
            try self.rt.dispatch(
                kid,
                .{ ceilDivU32(n_out, bn), ceilDivU32(t_len, bm), 1 },
                .{ wg_x, 1, 1 },
                std.mem.asBytes(&gemm_push),
                fence,
            );
        } else {
            const kid: KernelId = if (accum == .overwrite) .gemm_nt_portable_overwrite else .gemm_nt_portable_add;
            const gemm_push: GemmNtPortablePush = .{
                .a = gk.ConstGlobalSlice(f32).init(a_f32_va, t_len * k_in),
                .w = gk.ConstGlobalSlice(u16).init(w_f16_va, n_out * k_in),
                .c = gk.GlobalSlice(f32).init(c_f32_va, t_len * n_out),
                .m = t_len,
                .n = n_out,
                .k = k_in,
            };
            try self.rt.dispatch(
                kid,
                .{ ceilDivU32(n_out, 64), ceilDivU32(t_len, 64), 1 },
                .{ 256, 1, 1 },
                std.mem.asBytes(&gemm_push),
                fence,
            );
        }
    }

    /// Resolves whether a prefill forward pass of `t_len` tokens should execute linear
    /// projections heterogeneously across CPU AVX2 + GPU `/dev/kfd` over zero-copy UMA.
    ///
    /// Returns `null` when GPU-only single-batch execution should be used (including when
    /// `prefill_mode == .hetero_split` with `hetero_gpu_pct >= 100`, avoiding unnecessary
    /// per-op host sync barriers).
    pub fn resolveHeteroPlan(self: *const Qwen3Engine, t_len: u32, n_out: u32, k_in: u32) ?schedule.HeteroPlan {
        if (self.rt.backend != .kfd or t_len < 64 or self.prefill_mode == .gpu_only) return null;
        if (self.weights_slab.host_ptr == null or self.scratch_slab.host_ptr == null or self.persist_slab.host_ptr == null) {
            return null;
        }
        const resolved_thr = resolveHeteroCpuThreads(self.prefill_mode, self.hetero_cpu_threads);
        switch (self.prefill_mode) {
            .gpu_only => return null,
            .hetero_auto => {
                // Single BM=64 GPU tile (T < 128) cannot shrink GPU workgroups via row splitting.
                if (t_len < 128) return null;
                const cpu_caps = cpu_exec.detectHostCpuCaps();
                const gpu_caps = self.rt.activeKfdDevice().?.deviceCaps();
                var plans: [4]schedule.HeteroPlan = undefined;
                const count = schedule.rankHeteroPlans(cpu_caps, gpu_caps, .gemm_f16, t_len, n_out, k_in, .auto, &plans);
                if (count == 0 or plans[0].target != .hetero_split) return null;
                return .{
                    .target = .hetero_split,
                    .gpu_share_pct = if (self.hetero_gpu_pct > 0 and self.hetero_gpu_pct < 100) self.hetero_gpu_pct else 60,
                    .domain_relation = plans[0].domain_relation,
                    .workload_class = plans[0].workload_class,
                    .cpu_threads = @intCast(resolved_thr),
                };
            },
            .hetero_split => {
                // 100% GPU share needs zero CPU work — return null so `forward()` uses the
                // fast single-AQL-batch GPU-only path without per-layer host sync stalls.
                if (self.hetero_gpu_pct >= 100) return null;
                const pct: u8 = self.hetero_gpu_pct;
                const target: schedule.ExecTarget = if (pct == 0) .cpu_only else .hetero_split;
                return .{
                    .target = target,
                    .gpu_share_pct = pct,
                    .domain_relation = .same_memory_domain,
                    .workload_class = .compute_bound,
                    .cpu_threads = @intCast(resolved_thr),
                };
            },
        }
    }

    /// Executes a zero-copy UMA heterogeneous prefill linear projection concurrently across
    /// GPU `/dev/kfd` (`rows [0..gpu_rows)`) and CPU AVX2 (`rows [gpu_rows..t_len)`).
    fn dispatchPrefillLinearHetero(
        self: *Qwen3Engine,
        plan: schedule.HeteroPlan,
        a_slab: *const DeviceSlab,
        a_off: u64,
        a_coherence: KfdCoherence,
        w_off: u64,
        c_slab: *DeviceSlab,
        c_off: u64,
        c_coherence: KfdCoherence,
        t_len: u32,
        n_out: u32,
        k_in: u32,
        accum: GemmAccumMode,
    ) !void {
        const align_rows: u32 = if (t_len >= 256) 64 else if (t_len >= 128) 32 else 16;
        const kid: KernelId = if (accum == .overwrite) .gemm_nt_portable_overwrite else .gemm_nt_portable_add;
        const cpu_accum: cpu_exec.AccumMode = switch (accum) {
            .overwrite => .overwrite,
            .add_residual => .add_residual,
        };

        const a_host_bytes = a_slab.host_ptr.?[@intCast(a_off)..][0 .. @as(usize, t_len) * k_in * 4];
        const w_host_bytes = self.weights_slab.host_ptr.?[@intCast(w_off)..][0 .. @as(usize, n_out) * k_in * 2];
        const c_host_bytes = c_slab.host_ptr.?[@intCast(c_off)..][0 .. @as(usize, t_len) * n_out * 4];

        const a_slice: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(a_host_bytes)));
        const w_slice: []const u16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(w_host_bytes)));
        const c_slice: []f32 = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(c_host_bytes)));

        const GpuCtx = struct {
            rt: *GpuRuntime,
            kid: KernelId,
            a_va: u64,
            w_va: u64,
            c_va: u64,
            n: u32,
            k: u32,

            fn run(ctx: *@This(), row_start: u32, row_count: u32) anyerror!void {
                if (row_count == 0) return;
                const a_row_off: u64 = @as(u64, row_start) * @as(u64, ctx.k) * 4;
                const c_row_off: u64 = @as(u64, row_start) * @as(u64, ctx.n) * 4;
                const push: GemmNtPortablePush = .{
                    .a = gk.ConstGlobalSlice(f32).init(ctx.a_va + a_row_off, row_count * ctx.k),
                    .w = gk.ConstGlobalSlice(u16).init(ctx.w_va, ctx.n * ctx.k),
                    .c = gk.GlobalSlice(f32).init(ctx.c_va + c_row_off, row_count * ctx.n),
                    .m = row_count,
                    .n = ctx.n,
                    .k = ctx.k,
                };
                try ctx.rt.dispatch(
                    ctx.kid,
                    .{ ceilDivU32(ctx.n, 64), ceilDivU32(row_count, 64), 1 },
                    .{ 256, 1, 1 },
                    std.mem.asBytes(&push),
                    .single_sync,
                );
                try ctx.rt.syncBatch();
            }
        };

        const CpuCtx = struct {
            a: []const f32,
            w: []const u16,
            c: []f32,
            n: u32,
            k: u32,
            threads: u32,
            accum: cpu_exec.AccumMode,
            a_coh: KfdCoherence,
            c_coh: KfdCoherence,

            fn run(ctx: *@This(), row_start: u32, row_count: u32) void {
                if (row_count == 0) return;
                if (ctx.a_coh == .non_coherent) {
                    const a_off_el: usize = @as(usize, row_start) * @as(usize, ctx.k);
                    kfd.flushCacheRange(@intFromPtr(ctx.a.ptr + a_off_el), @as(usize, row_count) * @as(usize, ctx.k) * 4);
                }
                if (ctx.c_coh == .non_coherent and ctx.accum == .add_residual) {
                    const c_off_el: usize = @as(usize, row_start) * @as(usize, ctx.n);
                    kfd.flushCacheRange(@intFromPtr(ctx.c.ptr + c_off_el), @as(usize, row_count) * @as(usize, ctx.n) * 4);
                }
                cpu_exec.gemmF16WeightNtRows(ctx.a, ctx.w, ctx.c, row_start, row_count, ctx.n, ctx.k, ctx.threads, ctx.accum);
                if (ctx.c_coh == .non_coherent) {
                    const c_off_el: usize = @as(usize, row_start) * @as(usize, ctx.n);
                    kfd.flushCacheRange(@intFromPtr(ctx.c.ptr + c_off_el), @as(usize, row_count) * @as(usize, ctx.n) * 4);
                }
            }
        };

        var gctx: GpuCtx = .{
            .rt = self.rt,
            .kid = kid,
            .a_va = a_slab.va + a_off,
            .w_va = self.weights_slab.va + w_off,
            .c_va = c_slab.va + c_off,
            .n = n_out,
            .k = k_in,
        };
        var cctx: CpuCtx = .{
            .a = a_slice,
            .w = w_slice,
            .c = c_slice,
            .n = n_out,
            .k = k_in,
            .threads = plan.cpu_threads,
            .accum = cpu_accum,
            .a_coh = a_coherence,
            .c_coh = c_coherence,
        };
        try cpu_exec.runHeteroSplit(*GpuCtx, plan, t_len, align_rows, &gctx, GpuCtx.run, &cctx, CpuCtx.run);
    }

    /// Executes one full forward pass (`T` tokens starting at `pos_start`) on the active GPU
    /// backend (or concurrently across CPU AVX2 + GPU `/dev/kfd` during hetero UMA prefill),
    /// returning the greedy next token ID (or `0` when `mode == .prefill_only`).
    pub fn forward(
        self: *Qwen3Engine,
        tokens: []const u32,
        pos_start: u32,
        mode: ForwardMode,
    ) !u32 {
        if (tokens.len == 0 or tokens.len > self.max_batch) return error.InvalidBatchSize;
        if (mode == .decode_step and tokens.len != 1) return error.InvalidBatchSize;
        if (self.attn_backend == .flash_mma and (!self.rt.hasTensorCores() or self.hdr.head_dim != 128)) {
            return error.UnsupportedAttnBackend;
        }
        const t_len: u32 = @intCast(tokens.len);
        const end_pos = std.math.add(u32, pos_start, t_len) catch return error.ContextOverflow;
        if (end_pos > self.max_seq) return error.ContextOverflow;

        try self.rt.uploadBytes(
            &self.persist_slab,
            @intCast(self.persist_layout.tokens_off),
            std.mem.sliceAsBytes(tokens),
        );

        const hdr = self.hdr;
        const h = hdr.hidden_size;
        const inter = hdr.intermediate_size;
        const qd = hdr.qDim();
        const kvd = hdr.kvDim();
        const qkvd = hdr.qkvDim();
        const hd = hdr.head_dim;
        const half = hd / 2;
        const rows_per_wg: u32 = 256 / self.rt.subgroupSize();
        const attn_wg: u32 = self.rt.subgroupSize();
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const dims_packed: u32 = hdr.num_attention_heads | (hdr.num_key_value_heads << 8) | (hd << 16);
        const kv_elems: u32 = self.max_seq * kvd;
        const rope_elems: u32 = self.max_seq * half;

        const x_va = self.persistVa(self.persist_layout.x_off);
        const h1_va = self.scratchVa(self.arena.h1_off);
        const a16_qkv_va = self.scratchVa(self.arena.a16_qkv_off);
        const qkv_va = self.scratchVa(self.arena.qkv_off);
        const attn_va = self.scratchVa(self.arena.attn_out_off);
        const a16_o_va = self.scratchVa(self.arena.a16_o_off);
        const h2_va = self.scratchVa(self.arena.h2_off);
        const a16_gu_va = self.scratchVa(self.arena.a16_gu_off);
        const gu_va = self.scratchVa(self.arena.gate_up_off);
        const mid_va = self.scratchVa(self.arena.ffn_mid_off);
        const a16_down_va = self.scratchVa(self.arena.a16_down_off);
        const cos_va = self.persistVa(self.persist_layout.cos_off);
        const sin_va = self.persistVa(self.persist_layout.sin_off);
        const tok_va = self.persistVa(self.persist_layout.tokens_off);

        const hetero_plan_opt = self.resolveHeteroPlan(t_len, 2 * inter, h);
        const use_hetero = hetero_plan_opt != null;

        // 0. Fused FP16 Embedding Lookup + Layer-0 Input RMSNorm
        const emb_push: EmbedRmsNormPush = .{
            .embed = gk.ConstGlobalSlice(u16).init(self.weights_slab.va + hdr.embed_off, hdr.vocab_size * h),
            .tokens = gk.ConstGlobalSlice(u32).init(tok_va, t_len),
            .norm_w = gk.ConstGlobalSlice(f32).init(self.layerVa(0, self.rel.input_layernorm), h),
            .out_x = gk.GlobalSlice(f32).init(x_va, t_len * h),
            .out_norm = gk.GlobalSlice(f32).init(h1_va, t_len * h),
            .hidden_size = h,
            .vocab_size = hdr.vocab_size,
            .eps = hdr.rms_norm_eps,
            .seq_len = t_len,
        };
        try self.rt.dispatch(
            .embed_rmsnorm,
            .{ t_len, 1, 1 },
            .{ 256, 1, 1 },
            std.mem.asBytes(&emb_push),
            if (use_hetero) .single_sync else .batch_begin,
        );
        if (use_hetero) try self.rt.syncBatch();

        const is_decode = (t_len == 1);

        // 1..L Transformer Layers
        for (0..hdr.num_hidden_layers) |li| {
            const l: u32 = @intCast(li);
            const is_last_layer = (li + 1 == hdr.num_hidden_layers);
            const layer_base_off: u64 = hdr.layers_off + @as(u64, l) * hdr.layer_stride;

            if (li > 0) {
                const ln1_push: RmsNormPush = .{
                    .x = gk.ConstGlobalSlice(f32).init(x_va, t_len * h),
                    .w = gk.ConstGlobalSlice(f32).init(self.layerVa(l, self.rel.input_layernorm), h),
                    .out = gk.GlobalSlice(f32).init(h1_va, t_len * h),
                    .n = h,
                    .eps = hdr.rms_norm_eps,
                    .rows = t_len,
                };
                try self.rt.dispatch(
                    .rmsnorm,
                    .{ t_len, 1, 1 },
                    .{ 256, 1, 1 },
                    std.mem.asBytes(&ln1_push),
                    if (use_hetero) .single_sync else .gpu_chain,
                );
                if (use_hetero) try self.rt.syncBatch();
            }

            // QKV projection
            const w_qkv_va = self.layerVa(l, self.rel.qkv_weight);
            if (is_decode) {
                const qkv_push: F16GemvPush = .{
                    .w = gk.ConstGlobalSlice(u32).init(w_qkv_va, qkvd * (h / 2)),
                    .x = gk.ConstGlobalSlice(f32).init(h1_va, h),
                    .out = gk.GlobalSlice(f32).init(qkv_va, qkvd),
                    .rows = qkvd,
                    .cols = h,
                };
                try self.rt.dispatch(
                    .f16_gemv_overwrite,
                    .{ ceilDivU32(qkvd, rows_per_wg), 1, 1 },
                    .{ 256, 1, 1 },
                    std.mem.asBytes(&qkv_push),
                    .gpu_chain,
                );
            } else if (hetero_plan_opt) |hplan| {
                try self.dispatchPrefillLinearHetero(
                    hplan,
                    &self.scratch_slab,
                    self.arena.h1_off,
                    self.scratch_coherence,
                    layer_base_off + self.rel.qkv_weight,
                    &self.scratch_slab,
                    self.arena.qkv_off,
                    self.scratch_coherence,
                    t_len,
                    qkvd,
                    h,
                    .overwrite,
                );
            } else {
                try self.dispatchPrefillLinear(h1_va, a16_qkv_va, w_qkv_va, qkv_va, t_len, qkvd, h, .overwrite, .gpu_chain);
            }

            // Fused QK-Norm + RoPE + KV Cache store
            const kc_va = self.kCacheVa(l);
            const vc_va = self.vCacheVa(l);
            const rope_push: QkNormRopeKvPush = .{
                .qkv = gk.GlobalSlice(f32).init(qkv_va, t_len * qkvd),
                .q_norm = gk.ConstGlobalSlice(f32).init(self.layerVa(l, self.rel.q_norm), hd),
                .k_norm = gk.ConstGlobalSlice(f32).init(self.layerVa(l, self.rel.k_norm), hd),
                .cos_table = gk.ConstGlobalSlice(f32).init(cos_va, rope_elems),
                .sin_table = gk.ConstGlobalSlice(f32).init(sin_va, rope_elems),
                .k_cache = gk.GlobalSlice(f32).init(kc_va, kv_elems),
                .v_cache = gk.GlobalSlice(f32).init(vc_va, kv_elems),
                .dims_packed = dims_packed,
                .pos_start = pos_start,
                .seq_len = t_len,
                .eps = hdr.rms_norm_eps,
            };
            try self.rt.dispatch(
                .qknorm_rope_kv,
                .{ hdr.num_attention_heads + hdr.num_key_value_heads, t_len, 1 },
                .{ 64, 1, 1 },
                std.mem.asBytes(&rope_push),
                if (use_hetero) .batch_begin else .gpu_chain,
            );

            // Causal GQA Attention: Tensor Core FlashAttention-2 on CUDA prefill (`D=128`),
            // or single-subgroup zero-barrier online-softmax scalar GQA otherwise.
            const attn_push: GqaAttnPush = .{
                .qkv = gk.ConstGlobalSlice(f32).init(qkv_va, t_len * qkvd),
                .k_cache = gk.ConstGlobalSlice(f32).init(kc_va, kv_elems),
                .v_cache = gk.ConstGlobalSlice(f32).init(vc_va, kv_elems),
                .out = gk.GlobalSlice(f32).init(attn_va, t_len * qd),
                .n_heads = hdr.num_attention_heads,
                .n_kv_heads = hdr.num_key_value_heads,
                .head_dim = hd,
                .pos_start = pos_start,
                .seq_len = t_len,
                .qkv_stride = qkvd,
                .scale = scale,
            };
            const use_flash = switch (self.attn_backend) {
                .auto => self.rt.hasTensorCores() and hd == 128 and t_len >= 64,
                .scalar => false,
                .flash_mma => true,
            };
            if (use_flash) {
                if (!self.rt.hasTensorCores() or hd != 128) return error.UnsupportedAttnBackend;
                try self.rt.dispatch(
                    .flash_attn_mma,
                    .{ ceilDivU32(t_len, 64), hdr.num_attention_heads, 1 },
                    .{ 128, 1, 1 },
                    std.mem.asBytes(&attn_push),
                    .gpu_chain,
                );
            } else {
                try self.rt.dispatch(
                    .gqa_attn,
                    .{ hdr.num_attention_heads, t_len, 1 },
                    .{ attn_wg, 1, 1 },
                    std.mem.asBytes(&attn_push),
                    if (use_hetero) .batch_end else .gpu_chain,
                );
                if (use_hetero) try self.rt.syncBatch();
            }

            // O projection + fused residual add into x
            const w_o_va = self.layerVa(l, self.rel.o_proj);
            if (is_decode) {
                const o_push: F16GemvPush = .{
                    .w = gk.ConstGlobalSlice(u32).init(w_o_va, h * (qd / 2)),
                    .x = gk.ConstGlobalSlice(f32).init(attn_va, qd),
                    .out = gk.GlobalSlice(f32).init(x_va, h),
                    .rows = h,
                    .cols = qd,
                };
                try self.rt.dispatch(
                    .f16_gemv_add,
                    .{ ceilDivU32(h, rows_per_wg), 1, 1 },
                    .{ 256, 1, 1 },
                    std.mem.asBytes(&o_push),
                    .gpu_chain,
                );
            } else if (hetero_plan_opt) |hplan| {
                try self.dispatchPrefillLinearHetero(
                    hplan,
                    &self.scratch_slab,
                    self.arena.attn_out_off,
                    self.scratch_coherence,
                    layer_base_off + self.rel.o_proj,
                    &self.persist_slab,
                    self.persist_layout.x_off,
                    .coherent,
                    t_len,
                    h,
                    qd,
                    .add_residual,
                );
            } else {
                try self.dispatchPrefillLinear(attn_va, a16_o_va, w_o_va, x_va, t_len, h, qd, .add_residual, .gpu_chain);
            }

            // Post-attention RMSNorm
            const ln2_push: RmsNormPush = .{
                .x = gk.ConstGlobalSlice(f32).init(x_va, t_len * h),
                .w = gk.ConstGlobalSlice(f32).init(self.layerVa(l, self.rel.post_attention_layernorm), h),
                .out = gk.GlobalSlice(f32).init(h2_va, t_len * h),
                .n = h,
                .eps = hdr.rms_norm_eps,
                .rows = t_len,
            };
            try self.rt.dispatch(
                .rmsnorm,
                .{ t_len, 1, 1 },
                .{ 256, 1, 1 },
                std.mem.asBytes(&ln2_push),
                if (use_hetero) .single_sync else .gpu_chain,
            );
            if (use_hetero) try self.rt.syncBatch();

            // FFN Gate + Up + SwiGLU
            const w_gu_va = self.layerVa(l, self.rel.gate_up_weight);
            if (is_decode) {
                const gu_push: GateUpSwiGluPush = .{
                    .w_gate_up = gk.ConstGlobalSlice(u32).init(w_gu_va, 2 * inter * (h / 2)),
                    .x = gk.ConstGlobalSlice(f32).init(h2_va, h),
                    .out = gk.GlobalSlice(f32).init(mid_va, inter),
                    .inter = inter,
                    .cols = h,
                };
                try self.rt.dispatch(
                    .f16_gate_up_swiglu,
                    .{ ceilDivU32(inter, rows_per_wg), 1, 1 },
                    .{ 256, 1, 1 },
                    std.mem.asBytes(&gu_push),
                    .gpu_chain,
                );
            } else if (hetero_plan_opt) |hplan| {
                try self.dispatchPrefillLinearHetero(
                    hplan,
                    &self.scratch_slab,
                    self.arena.h2_off,
                    self.scratch_coherence,
                    layer_base_off + self.rel.gate_up_weight,
                    &self.scratch_slab,
                    self.arena.gate_up_off,
                    self.scratch_coherence,
                    t_len,
                    2 * inter,
                    h,
                    .overwrite,
                );
                const sm_push: SiluMulPush = .{
                    .gate_up = gk.ConstGlobalSlice(f32).init(gu_va, t_len * 2 * inter),
                    .out = gk.GlobalSlice(f32).init(mid_va, t_len * inter),
                    .seq_len = t_len,
                    .inter = inter,
                };
                try self.rt.dispatch(
                    .silu_mul,
                    .{ ceilDivU32(t_len * inter, 256), 1, 1 },
                    .{ 256, 1, 1 },
                    std.mem.asBytes(&sm_push),
                    .single_sync,
                );
                try self.rt.syncBatch();
            } else {
                try self.dispatchPrefillLinear(h2_va, a16_gu_va, w_gu_va, gu_va, t_len, 2 * inter, h, .overwrite, .gpu_chain);
                const sm_push: SiluMulPush = .{
                    .gate_up = gk.ConstGlobalSlice(f32).init(gu_va, t_len * 2 * inter),
                    .out = gk.GlobalSlice(f32).init(mid_va, t_len * inter),
                    .seq_len = t_len,
                    .inter = inter,
                };
                try self.rt.dispatch(
                    .silu_mul,
                    .{ ceilDivU32(t_len * inter, 256), 1, 1 },
                    .{ 256, 1, 1 },
                    std.mem.asBytes(&sm_push),
                    .gpu_chain,
                );
            }

            // Down projection + fused residual add into x
            const w_down_va = self.layerVa(l, self.rel.down_proj);
            const down_fence: DispatchFence = if (is_last_layer and mode == .prefill_only) .batch_end else .gpu_chain;
            if (is_decode) {
                const down_push: F16GemvPush = .{
                    .w = gk.ConstGlobalSlice(u32).init(w_down_va, h * (inter / 2)),
                    .x = gk.ConstGlobalSlice(f32).init(mid_va, inter),
                    .out = gk.GlobalSlice(f32).init(x_va, h),
                    .rows = h,
                    .cols = inter,
                };
                try self.rt.dispatch(
                    .f16_gemv_add,
                    .{ ceilDivU32(h, rows_per_wg), 1, 1 },
                    .{ 256, 1, 1 },
                    std.mem.asBytes(&down_push),
                    down_fence,
                );
            } else if (hetero_plan_opt) |hplan| {
                try self.dispatchPrefillLinearHetero(
                    hplan,
                    &self.scratch_slab,
                    self.arena.ffn_mid_off,
                    self.scratch_coherence,
                    layer_base_off + self.rel.down_proj,
                    &self.persist_slab,
                    self.persist_layout.x_off,
                    .coherent,
                    t_len,
                    h,
                    inter,
                    .add_residual,
                );
            } else {
                try self.dispatchPrefillLinear(mid_va, a16_down_va, w_down_va, x_va, t_len, h, inter, .add_residual, down_fence);
            }
        }

        if (mode == .prefill_only) {
            if (!use_hetero) try self.rt.syncBatch();
            return 0;
        }

        // Final RMSNorm on last token -> LM Head GEMV -> 2-stage GPU Argmax
        const last_x_va = x_va + @as(u64, t_len - 1) * @as(u64, h) * 4;
        const fn_out_va = self.persistVa(self.persist_layout.final_norm_off);
        const logits_va = self.persistVa(self.persist_layout.logits_off);
        const av_va = self.persistVa(self.persist_layout.argmax_vals_off);
        const ai_va = self.persistVa(self.persist_layout.argmax_idx_off);
        const ov_va = self.persistVa(self.persist_layout.out_val_off);
        const ot_va = self.persistVa(self.persist_layout.out_tok_off);

        const fn_push: RmsNormPush = .{
            .x = gk.ConstGlobalSlice(f32).init(last_x_va, h),
            .w = gk.ConstGlobalSlice(f32).init(self.weights_slab.va + hdr.final_norm_off, h),
            .out = gk.GlobalSlice(f32).init(fn_out_va, h),
            .n = h,
            .eps = hdr.rms_norm_eps,
            .rows = 1,
        };
        try self.rt.dispatch(
            .rmsnorm,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            std.mem.asBytes(&fn_push),
            if (use_hetero) .batch_begin else .gpu_chain,
        );

        const lm_push: F16GemvPush = .{
            .w = gk.ConstGlobalSlice(u32).init(self.weights_slab.va + hdr.lm_head_off, hdr.vocab_size * (h / 2)),
            .x = gk.ConstGlobalSlice(f32).init(fn_out_va, h),
            .out = gk.GlobalSlice(f32).init(logits_va, hdr.vocab_size),
            .rows = hdr.vocab_size,
            .cols = h,
        };
        try self.rt.dispatch(
            .f16_gemv_overwrite,
            .{ ceilDivU32(hdr.vocab_size, rows_per_wg), 1, 1 },
            .{ 256, 1, 1 },
            std.mem.asBytes(&lm_push),
            .gpu_chain,
        );

        const am0_push: ArgmaxPush = .{
            .in_vals = gk.ConstGlobalSlice(f32).init(logits_va, hdr.vocab_size),
            .in_idx = gk.ConstGlobalSlice(u32).init(ai_va, argmax_stage0_wgs),
            .out_vals = gk.GlobalSlice(f32).init(av_va, argmax_stage0_wgs),
            .out_idx = gk.GlobalSlice(u32).init(ai_va, argmax_stage0_wgs),
            .n = hdr.vocab_size,
            .num_wgs = argmax_stage0_wgs,
            .stage = 0,
        };
        try self.rt.dispatch(.argmax, .{ argmax_stage0_wgs, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am0_push), .gpu_chain);

        const am1_push: ArgmaxPush = .{
            .in_vals = gk.ConstGlobalSlice(f32).init(av_va, argmax_stage0_wgs),
            .in_idx = gk.ConstGlobalSlice(u32).init(ai_va, argmax_stage0_wgs),
            .out_vals = gk.GlobalSlice(f32).init(ov_va, 1),
            .out_idx = gk.GlobalSlice(u32).init(ot_va, 1),
            .n = argmax_stage0_wgs,
            .num_wgs = 1,
            .stage = 1,
        };
        try self.rt.dispatch(.argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am1_push), .batch_end);

        try self.rt.syncBatch();

        var win_tok: [1]u32 = .{0};
        try self.rt.downloadBytes(&self.persist_slab, @intCast(self.persist_layout.out_tok_off), std.mem.sliceAsBytes(&win_tok));
        return win_tok[0];
    }

    /// Downloads the most recently computed `logits[0..vocab_size]` (for parity testing).
    pub fn downloadLogits(self: *const Qwen3Engine, out: []f32) !void {
        if (out.len != self.hdr.vocab_size) return error.LengthMismatch;
        try self.rt.downloadBytes(&self.persist_slab, @intCast(self.persist_layout.logits_off), std.mem.sliceAsBytes(out));
    }
};

/// Exact scalar CPU reference forward pass on an in-memory `ZQW3` image (used by `qwen3_test.zig`
/// to verify live GPU prefill + decode parity to <1e-3 across all kernels).
pub fn cpuReferenceForward(
    allocator: std.mem.Allocator,
    model_bytes: []const u8,
    prompt_tokens: []const u32,
    gen_steps: u32,
    out_tokens: []u32,
    out_first_logits: ?[]f32,
) !void {
    const hdr = try Zqw3Header.parseFromBytes(model_bytes);
    try hdr.validate(model_bytes.len);
    const rel = LayerRelOffsets.compute(hdr);

    const h: usize = hdr.hidden_size;
    const inter: usize = hdr.intermediate_size;
    const qd: usize = hdr.qDim();
    const kvd: usize = hdr.kvDim();
    const qkvd: usize = hdr.qkvDim();
    const hd: usize = hdr.head_dim;
    const half: usize = hd / 2;
    const gqa: usize = hdr.num_attention_heads / hdr.num_key_value_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const max_seq: usize = prompt_tokens.len + gen_steps + 2;

    const cos_tab = try allocator.alloc(f32, max_seq * half);
    defer allocator.free(cos_tab);
    const sin_tab = try allocator.alloc(f32, max_seq * half);
    defer allocator.free(sin_tab);
    fillRopeTables(cos_tab, sin_tab, @intCast(max_seq), hdr.head_dim, @as(f64, hdr.rope_theta));

    const k_cache = try allocator.alloc(f32, hdr.num_hidden_layers * max_seq * kvd);
    defer allocator.free(k_cache);
    const v_cache = try allocator.alloc(f32, hdr.num_hidden_layers * max_seq * kvd);
    defer allocator.free(v_cache);
    @memset(k_cache, 0.0);
    @memset(v_cache, 0.0);

    const max_t: usize = @max(prompt_tokens.len, 1);
    const x = try allocator.alloc(f32, max_t * h);
    defer allocator.free(x);
    const hbuf = try allocator.alloc(f32, max_t * h);
    defer allocator.free(hbuf);
    const qkv = try allocator.alloc(f32, max_t * qkvd);
    defer allocator.free(qkv);
    const attn = try allocator.alloc(f32, max_t * qd);
    defer allocator.free(attn);
    const gu = try allocator.alloc(f32, max_t * 2 * inter);
    defer allocator.free(gu);
    const mid = try allocator.alloc(f32, max_t * inter);
    defer allocator.free(mid);
    const logits = try allocator.alloc(f32, hdr.vocab_size);
    defer allocator.free(logits);

    const asConstSlice = struct {
        fn run(comptime T: type, raw: []const u8) []const T {
            const aligned: []align(@alignOf(T)) const u8 = @alignCast(raw);
            return std.mem.bytesAsSlice(T, aligned);
        }
    }.run;

    const embed_u16 = asConstSlice(u16, model_bytes[@intCast(hdr.embed_off)..][0 .. hdr.vocab_size * h * 2]);
    const lm_u16 = asConstSlice(u16, model_bytes[@intCast(hdr.lm_head_off)..][0 .. hdr.vocab_size * h * 2]);
    const final_ln = asConstSlice(f32, model_bytes[@intCast(hdr.final_norm_off)..][0 .. h * 4]);

    const rmsnormCpu = struct {
        fn run(src: []const f32, w: []const f32, dst: []f32, eps: f32) void {
            var ss: f32 = 0.0;
            for (src) |v| ss += v * v;
            const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(src.len)) + eps);
            for (src, w, dst) |v, wi, *o| o.* = v * inv * wi;
        }
    }.run;

    const matmulCpu = struct {
        fn run(a: []const f32, w_u16: []const u16, c: []f32, m: usize, n: usize, k: usize, accum: GemmAccumMode) void {
            for (0..m) |mi| {
                for (0..n) |ni| {
                    var acc: f32 = 0.0;
                    const a_row = a[mi * k ..][0..k];
                    const w_row = w_u16[ni * k ..][0..k];
                    for (0..k) |ki| acc += a_row[ki] * f16BitsToF32Host(w_row[ki]);
                    switch (accum) {
                        .overwrite => c[mi * n + ni] = acc,
                        .add_residual => c[mi * n + ni] += acc,
                    }
                }
            }
        }
    }.run;

    var cur_toks_storage: [1]u32 = .{0};
    var pos: usize = 0;

    for (0..gen_steps) |step| {
        const toks: []const u32 = if (step == 0) prompt_tokens else &cur_toks_storage;
        const t_len = toks.len;

        for (0..t_len) |ti| {
            const tok = toks[ti];
            for (0..h) |j| x[ti * h + j] = f16BitsToF32Host(embed_u16[tok * h + j]);
        }

        for (0..hdr.num_hidden_layers) |l| {
            const lb: usize = @intCast(hdr.layers_off + @as(u64, l) * hdr.layer_stride);
            const in_ln = asConstSlice(f32, model_bytes[lb + @as(usize, @intCast(rel.input_layernorm)) ..][0 .. h * 4]);
            const w_qkv = asConstSlice(u16, model_bytes[lb + @as(usize, @intCast(rel.qkv_weight)) ..][0 .. qkvd * h * 2]);
            const q_nw = asConstSlice(f32, model_bytes[lb + @as(usize, @intCast(rel.q_norm)) ..][0 .. hd * 4]);
            const k_nw = asConstSlice(f32, model_bytes[lb + @as(usize, @intCast(rel.k_norm)) ..][0 .. hd * 4]);
            const w_o = asConstSlice(u16, model_bytes[lb + @as(usize, @intCast(rel.o_proj)) ..][0 .. h * qd * 2]);
            const post_ln = asConstSlice(f32, model_bytes[lb + @as(usize, @intCast(rel.post_attention_layernorm)) ..][0 .. h * 4]);
            const w_gu = asConstSlice(u16, model_bytes[lb + @as(usize, @intCast(rel.gate_up_weight)) ..][0 .. 2 * inter * h * 2]);
            const w_down = asConstSlice(u16, model_bytes[lb + @as(usize, @intCast(rel.down_proj)) ..][0 .. h * inter * 2]);

            for (0..t_len) |ti| rmsnormCpu(x[ti * h ..][0..h], in_ln, hbuf[ti * h ..][0..h], hdr.rms_norm_eps);
            matmulCpu(hbuf, w_qkv, qkv, t_len, qkvd, h, .overwrite);

            const l_kc = k_cache[l * max_seq * kvd ..][0 .. max_seq * kvd];
            const l_vc = v_cache[l * max_seq * kvd ..][0 .. max_seq * kvd];

            for (0..t_len) |ti| {
                const p = pos + ti;
                const c_row = cos_tab[p * half ..][0..half];
                const s_row = sin_tab[p * half ..][0..half];
                for (0..hdr.num_attention_heads) |qh| {
                    const qs = qkv[ti * qkvd + qh * hd ..][0..hd];
                    rmsnormCpu(qs, q_nw, qs, hdr.rms_norm_eps);
                    for (0..half) |d| {
                        const x0 = qs[d];
                        const x1 = qs[d + half];
                        qs[d] = x0 * c_row[d] - x1 * s_row[d];
                        qs[d + half] = x1 * c_row[d] + x0 * s_row[d];
                    }
                }
                for (0..hdr.num_key_value_heads) |kvh| {
                    const ks = qkv[ti * qkvd + qd + kvh * hd ..][0..hd];
                    const vs = qkv[ti * qkvd + qd + kvd + kvh * hd ..][0..hd];
                    rmsnormCpu(ks, k_nw, ks, hdr.rms_norm_eps);
                    const kd = l_kc[p * kvd + kvh * hd ..][0..hd];
                    for (0..half) |d| {
                        const x0 = ks[d];
                        const x1 = ks[d + half];
                        kd[d] = x0 * c_row[d] - x1 * s_row[d];
                        kd[d + half] = x1 * c_row[d] + x0 * s_row[d];
                    }
                    @memcpy(l_vc[p * kvd + kvh * hd ..][0..hd], vs);
                }
            }

            for (0..t_len) |ti| {
                const kv_len = pos + ti + 1;
                for (0..hdr.num_attention_heads) |qh| {
                    const kvh = qh / gqa;
                    const qs = qkv[ti * qkvd + qh * hd ..][0..hd];
                    const dst = attn[ti * qd + qh * hd ..][0..hd];
                    @memset(dst, 0.0);
                    var m_val: f32 = -3.402823466e+38;
                    var l_val: f32 = 0.0;
                    for (0..kv_len) |t| {
                        const ks = l_kc[t * kvd + kvh * hd ..][0..hd];
                        const vs = l_vc[t * kvd + kvh * hd ..][0..hd];
                        var dot: f32 = 0.0;
                        for (0..hd) |d| dot += qs[d] * ks[d];
                        const sc = dot * scale;
                        const new_m = if (t == 0) sc else @max(m_val, sc);
                        const alpha: f32 = if (t == 0) 0.0 else @exp(m_val - new_m);
                        const beta: f32 = @exp(sc - new_m);
                        l_val = l_val * alpha + beta;
                        m_val = new_m;
                        for (0..hd) |d| dst[d] = dst[d] * alpha + beta * vs[d];
                    }
                    const inv_l = 1.0 / l_val;
                    for (dst) |*v| v.* *= inv_l;
                }
            }

            matmulCpu(attn, w_o, x, t_len, h, qd, .add_residual);
            for (0..t_len) |ti| rmsnormCpu(x[ti * h ..][0..h], post_ln, hbuf[ti * h ..][0..h], hdr.rms_norm_eps);
            matmulCpu(hbuf, w_gu, gu, t_len, 2 * inter, h, .overwrite);
            for (0..t_len) |ti| {
                for (0..inter) |c| {
                    const g_val = gu[ti * 2 * inter + c];
                    const u_val = gu[ti * 2 * inter + inter + c];
                    const sg: f32 = if (g_val > -80.0) g_val / (1.0 + @exp(-g_val)) else 0.0;
                    mid[ti * inter + c] = sg * u_val;
                }
            }
            matmulCpu(mid, w_down, x, t_len, h, inter, .add_residual);
        }

        rmsnormCpu(x[(t_len - 1) * h ..][0..h], final_ln, hbuf[0..h], hdr.rms_norm_eps);
        matmulCpu(hbuf[0..h], lm_u16, logits, 1, hdr.vocab_size, h, .overwrite);
        if (step == 0) {
            if (out_first_logits) |ol| @memcpy(ol, logits);
        }

        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (logits, 0..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = @intCast(i);
            }
        }
        out_tokens[step] = best_i;
        cur_toks_storage[0] = best_i;
        pos += t_len;
    }
}

// --- CLI Driver ---

const default_prompt_csv = "151644,872,198,3838,374,279,6722,315,9625,30,151645,198,151644,77091,198,151667,271,151668,271";

const CliOpts = struct {
    model_path: ?[]const u8 = null,
    backend: RuntimeBackend = .auto,
    attn_backend: AttnBackend = .auto,
    prefill_mode: PrefillExecMode = .gpu_only,
    hetero_gpu_pct: u8 = 60,
    hetero_cpu_threads: u32 = 12,
    prompt_csv: []const u8 = default_prompt_csv,
    check_csv: ?[]const u8 = null,
    gen_steps: u32 = 32,
    prefill_bench: u32 = 0,
    max_seq: u32 = 2048,
    trace_path: ?[]const u8 = null,
};

fn parseBackend(s: []const u8) !RuntimeBackend {
    if (std.mem.eql(u8, s, "auto")) return .auto;
    if (std.mem.eql(u8, s, "cuda")) return .cuda;
    if (std.mem.eql(u8, s, "kfd")) return .kfd;
    return error.InvalidBackend;
}

fn parseAttnBackend(s: []const u8) !AttnBackend {
    if (std.mem.eql(u8, s, "auto")) return .auto;
    if (std.mem.eql(u8, s, "scalar")) return .scalar;
    if (std.mem.eql(u8, s, "flash_mma")) return .flash_mma;
    return error.InvalidAttnBackend;
}

fn parsePrefillMode(s: []const u8) !PrefillExecMode {
    if (std.mem.eql(u8, s, "gpu_only")) return .gpu_only;
    if (std.mem.eql(u8, s, "hetero_auto")) return .hetero_auto;
    if (std.mem.eql(u8, s, "hetero_split")) return .hetero_split;
    return error.InvalidPrefillMode;
}

fn parseArgs(args: std.process.Args) !CliOpts {
    var opts: CliOpts = .{};
    var it = args.iterate();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--model")) {
            opts.model_path = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--backend")) {
            opts.backend = try parseBackend(it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--attn")) {
            opts.attn_backend = try parseAttnBackend(it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--prefill-mode")) {
            opts.prefill_mode = try parsePrefillMode(it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--hetero-gpu-pct")) {
            const pct = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArg, 10);
            if (pct > 100) return error.InvalidArgument;
            opts.hetero_gpu_pct = @intCast(pct);
        } else if (std.mem.eql(u8, arg, "--hetero-cpu-threads")) {
            opts.hetero_cpu_threads = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--prompt-tokens")) {
            opts.prompt_csv = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--check-tokens")) {
            opts.check_csv = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--gen")) {
            opts.gen_steps = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--prefill-bench")) {
            opts.prefill_bench = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--max-seq")) {
            opts.max_seq = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--trace")) {
            opts.trace_path = it.next() orelse return error.MissingArg;
        } else {
            std.debug.print("unknown flag: {s}\n", .{arg});
            return error.InvalidArgument;
        }
    }
    return opts;
}

fn parseCsvU32(allocator: std.mem.Allocator, csv: []const u8) ![]u32 {
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(allocator);
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t\r\n");
        if (trimmed.len == 0) continue;
        try list.append(allocator, try std.fmt.parseInt(u32, trimmed, 10));
    }
    return list.toOwnedSlice(allocator);
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.page_allocator;
    const io = init.io;
    const cli = try parseArgs(init.minimal.args);
    const model_path = cli.model_path orelse {
        std.debug.print("usage: qwen3_run --model <qwen3_f16.bin> [--backend auto|cuda|kfd] [--attn auto|scalar|flash_mma] [--prefill-mode gpu_only|hetero_auto|hetero_split] [--hetero-gpu-pct 0..100] [--hetero-cpu-threads N] [--prompt-tokens <csv>] [--gen N] [--prefill-bench T] [--check-tokens <csv>] [--max-seq N] [--trace <path>]\n", .{});
        return error.MissingModel;
    };

    const prompt_tokens = try parseCsvU32(gpa, cli.prompt_csv);
    defer gpa.free(prompt_tokens);
    if (prompt_tokens.len == 0) return error.EmptyPrompt;

    const check_tokens: ?[]u32 = if (cli.check_csv) |csv| try parseCsvU32(gpa, csv) else null;
    defer if (check_tokens) |ct| gpa.free(ct);
    if (check_tokens) |expected| {
        if (expected.len == 0 or cli.gen_steps == 0) return error.InvalidCheckTokens;
    }

    const model_path_buf = try gpa.alloc(u8, model_path.len + 1);
    defer gpa.free(model_path_buf);
    @memcpy(model_path_buf[0..model_path.len], model_path);
    model_path_buf[model_path.len] = 0;
    const model_path_z: [:0]const u8 = model_path_buf[0..model_path.len :0];

    // Trace session is allocated outside the KFD PASID scope and exported strictly AFTER
    // `KfdDevice.deinit()` so Perfetto JSON formatting never triggers `munmap()` during GPU work.
    var trace_session = trace.TraceSession.initWithOptions(gpa, .{}, .{ .dispatch_only = true });
    defer trace_session.deinit();
    if (cli.trace_path != null) {
        const span_cap: usize = @max(@as(usize, cli.gen_steps) + 4, 256);
        try trace_session.reserve(256, span_cap, 0);
    }
    const prefill_span_id = try trace_session.internName("qwen3_prefill");
    const decode_span_id = try trace_session.internName("qwen3_decode_token");

    var generated = try gpa.alloc(u32, @max(cli.gen_steps, 1));
    defer gpa.free(generated);

    // Pre-warm persistent CPU worker pool BEFORE KFD PASID creation when hetero prefill is
    // enabled using the exact same `resolveHeteroCpuThreads` helper as `resolveHeteroPlan`
    // so ZERO thread clone/mmap/munmap syscalls occur while /dev/kfd is active.
    const warm_threads = resolveHeteroCpuThreads(cli.prefill_mode, cli.hetero_cpu_threads);
    if (warm_threads > 0) {
        cpu_exec.warmThreadPool(warm_threads);
    }
    defer if (warm_threads > 0) cpu_exec.shutdownThreadPool();

    // KFD PASID hygiene: host arena + anonymous host slabs MUST outlive `GpuRuntime` (`KfdDevice`).
    {
        var kfd_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer kfd_arena.deinit();
        var kfd_slabs: KfdHostSlabs = .{};
        defer kfd_slabs.deinit();

        var rt: GpuRuntime = .{};
        try rt.initInPlace(cli.backend, kfd_arena.allocator());
        defer rt.deinit();

        var loaded = try rt.loadModelFile(model_path_z.ptr, &kfd_slabs.weights);
        errdefer rt.freeSlab(&loaded.slab);
        const hdr = loaded.header;

        const prompt_len_u32: u32 = std.math.cast(u32, prompt_tokens.len) orelse return error.Overflow;
        const max_batch: u32 = @max(prompt_len_u32, @max(cli.prefill_bench, 1));
        const req_seq = std.math.add(u32, std.math.add(u32, max_batch, cli.gen_steps) catch return error.Overflow, 16) catch return error.Overflow;
        const max_seq: u32 = @max(cli.max_seq, req_seq);

        // Keep scratch_slab GPU L1/L2 cached (.non_coherent) even in hetero mode:
        // `qwen3_f16_gemm_nt_portable` re-reads `A` across up to 96 N-tiles (`gate_up`),
        // so L2-caching `scratch_slab` + explicit HSA `.system` fences + targeted CPU
        // `flushCacheRange` on CPU-owned rows avoids L2 bypass stalls on Vega 8.
        const scratch_coh: KfdCoherence = .non_coherent;
        var engine = try Qwen3Engine.initWithCoherence(&rt, hdr, loaded.slab, max_batch, max_seq, &kfd_slabs, kfd_arena.allocator(), scratch_coh);
        loaded.slab = .{}; // ownership moved to `engine`
        defer engine.deinit();
        engine.attn_backend = cli.attn_backend;
        engine.prefill_mode = cli.prefill_mode;
        engine.hetero_gpu_pct = cli.hetero_gpu_pct;
        engine.hetero_cpu_threads = cli.hetero_cpu_threads;

        const ap = engine.arena.arena_plan;
        std.debug.print(
            "qwen3_run: backend={s} tensor_cores={} attn={s} prefill={s}(gpu={d}%,cpu={d}t,scratch={s}) layers={d} hidden={d} q_dim={d} kv_dim={d} inter={d} vocab={d} tie={s}\n",
            .{
                @tagName(rt.backend),
                rt.hasTensorCores(),
                @tagName(engine.attn_backend),
                @tagName(engine.prefill_mode),
                engine.hetero_gpu_pct,
                engine.hetero_cpu_threads,
                @tagName(engine.scratch_coherence),
                hdr.num_hidden_layers,
                hdr.hidden_size,
                hdr.qDim(),
                hdr.kvDim(),
                hdr.intermediate_size,
                hdr.vocab_size,
                @tagName(hdr.tieMode()),
            },
        );
        std.debug.print(
            "qwen3_run: graph arena planned={d} B (naive={d} B, saved={d}.{d}%, reused={d}/{d} scratch bufs, verified=OK)\n",
            .{
                ap.planned_arena_bytes,
                ap.naive_scratch_bytes,
                ap.savings_pct_x10 / 10,
                ap.savings_pct_x10 % 10,
                ap.reused_buf_count,
                ap.scratch_buf_count,
            },
        );

        if (cli.prefill_bench > 0) {
            const bench_t = cli.prefill_bench;
            const bench_toks = try kfd_arena.allocator().alloc(u32, bench_t);
            for (bench_toks, 0..) |*dst, i| dst.* = prompt_tokens[i % prompt_tokens.len];

            // Warmup
            _ = try engine.forward(bench_toks, 0, .prefill_only);

            const iters: usize = if (rt.backend == .cuda) 5 else 2;
            const host_t0 = nowNs(io);
            try rt.recordStartEvent();
            for (0..iters) |_| {
                _ = try engine.forward(bench_toks, 0, .prefill_only);
            }
            const ev_ms = try rt.stopEventElapsedMs();
            const host_t1 = nowNs(io);
            const total_ms: f64 = ev_ms orelse (@as(f64, @floatFromInt(host_t1 - host_t0)) / 1e6);
            const mean_ms: f64 = total_ms / @as(f64, @floatFromInt(iters));
            const tok_s: f64 = @as(f64, @floatFromInt(bench_t)) / (mean_ms * 1e-3);
            const tflops: f64 = (hdr.prefillGemmFlops(bench_t) / (mean_ms * 1e-3)) / 1e12;
            std.debug.print(
                "PREFILL_BENCH T={d}: {d:.2} ms | {d:.1} tok/s | {d:.2} TFLOP/s (iters={d})\n",
                .{ bench_t, mean_ms, tok_s, tflops, iters },
            );
            if (cli.trace_path != null) {
                try trace_session.recordHostSpan(.{
                    .name_id = prefill_span_id,
                    .lane_id = 0,
                    .t_start_ns = host_t0,
                    .t_end_ns = host_t1,
                });
            }
        }

        if (cli.gen_steps > 0) {
            // Prefill prompt -> first generated token
            const p0 = nowNs(io);
            try rt.recordStartEvent();
            var next_tok = try engine.forward(prompt_tokens, 0, .prefill_and_logits);
            const p_ev_ms = try rt.stopEventElapsedMs();
            const p1 = nowNs(io);
            const prefill_ms: f64 = p_ev_ms orelse (@as(f64, @floatFromInt(p1 - p0)) / 1e6);
            const prefill_tok_s: f64 = @as(f64, @floatFromInt(prompt_tokens.len)) / (prefill_ms * 1e-3);
            generated[0] = next_tok;

            if (cli.trace_path != null) {
                try trace_session.recordHostSpan(.{
                    .name_id = prefill_span_id,
                    .lane_id = 0,
                    .t_start_ns = p0,
                    .t_end_ns = p1,
                });
            }

            // Autoregressive decode loop
            var pos: u32 = @intCast(prompt_tokens.len);
            var decode_total_ms: f64 = 0.0;
            const decode_steps: u32 = if (cli.gen_steps > 1) cli.gen_steps - 1 else 0;
            for (1..cli.gen_steps) |step| {
                const d0 = nowNs(io);
                try rt.recordStartEvent();
                const in_tok = [1]u32{next_tok};
                next_tok = try engine.forward(&in_tok, pos, .decode_step);
                const d_ev_ms = try rt.stopEventElapsedMs();
                const d1 = nowNs(io);
                const step_ms: f64 = d_ev_ms orelse (@as(f64, @floatFromInt(d1 - d0)) / 1e6);
                decode_total_ms += step_ms;
                generated[step] = next_tok;
                pos += 1;
                if (cli.trace_path != null) {
                    try trace_session.recordHostSpan(.{
                        .name_id = decode_span_id,
                        .lane_id = 0,
                        .t_start_ns = d0,
                        .t_end_ns = d1,
                    });
                }
            }

            std.debug.print("GEN_TOKENS=", .{});
            for (0..cli.gen_steps) |i| {
                if (i > 0) std.debug.print(",", .{});
                std.debug.print("{d}", .{generated[i]});
            }
            std.debug.print("\n", .{});

            std.debug.print(
                "PREFILL ({d} toks): {d:.2} ms ({d:.1} tok/s)\n",
                .{ prompt_tokens.len, prefill_ms, prefill_tok_s },
            );
            if (decode_steps > 0) {
                const ms_per_tok = decode_total_ms / @as(f64, @floatFromInt(decode_steps));
                const tok_s = 1000.0 / ms_per_tok;
                const eff_gb_s = (@as(f64, @floatFromInt(hdr.decodeWeightBytes())) / (ms_per_tok * 1e-3)) / 1e9;
                std.debug.print(
                    "DECODE ({d} toks): {d:.2} ms/tok | {d:.2} tok/s | {d:.1} GB/s effective\n",
                    .{ decode_steps, ms_per_tok, tok_s, eff_gb_s },
                );
            }

            if (check_tokens) |expected| {
                const n_cmp = @min(expected.len, cli.gen_steps);
                for (0..n_cmp) |i| {
                    if (generated[i] != expected[i]) {
                        std.debug.print(
                            "PARITY FAIL at step {d}: got {d}, expected {d}\n",
                            .{ i, generated[i], expected[i] },
                        );
                        return error.ParityMismatch;
                    }
                }
                std.debug.print("PARITY PASS: {d}/{d} tokens match exact reference!\n", .{ n_cmp, n_cmp });
            }
        }
    }

    // Export Perfetto trace strictly AFTER `KfdDevice.deinit()` + KFD slab teardown.
    if (cli.trace_path) |trace_path| {
        var json_out: std.Io.Writer.Allocating = .init(gpa);
        defer json_out.deinit();
        try trace_session.writePerfettoJson(gpa, &json_out.writer, .{
            .emit_waves = false,
            .emit_counters = false,
            .emit_flows = false,
        });
        try std.Io.Dir.cwd().writeFile(io, .{
            .sub_path = trace_path,
            .data = json_out.written(),
        });
        std.debug.print("qwen3_run: wrote Perfetto trace ({d} bytes) to '{s}'\n", .{ json_out.written().len, trace_path });
    }
}
