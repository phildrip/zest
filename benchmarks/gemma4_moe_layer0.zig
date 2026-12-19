//! Gemma-4 26B-A4B MoE Layer 0 zero-copy UMA reference, GPU pipeline, and
//! concurrent hybrid CPU+GPU engine.
//!
//! Why: Validates that ZestSSA-compiled SPIR-V 1.6 kernels execute real quantized
//! Gemma-4 MoE Layer 0 weights identically to `/home/phil/git/llm-mojo/model_speculative_moe.mojo`
//! with ZERO repacking and ZERO second weight copy, while exploiting unified RAM
//! to overlap the independent Shared Dense MLP (CPU) and Sparse Top-8 MoE (GPU) branches.
//!
//! How: Allocates a single `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` `GpuBuffer(u8)`
//! of `508,891,136` bytes (`4096`-byte aligned), streams Layer 0 straight from
//! `gemma4_moe_weights_q4.bin` into `mappedSlice()`, and exposes:
//!   1. `runCpuLayer0`    — pure Zig SIMD + 6-thread pool reference
//!   2. `runGpuLayer0`    — pure AMD RADV Vulkan 1.4 single-`CmdBuf` pipeline
//!   3. `runHybridLayer0` — GPU Sparse Top-8 MoE overlapped with CPU Shared Dense MLP

const std = @import("std");
const builtin = @import("builtin");

const gpu = std.zest.gpu;
const Device = gpu.Device;
const DevicePtr = gpu.DevicePtr;
const DispatchDims = gpu.DispatchDims;
const GpuArena = gpu.GpuArena;
const GpuBuffer = gpu.GpuBuffer;
const Pipeline = gpu.Pipeline;
const CmdBuf = gpu.CmdBuf;

pub const default_weights_path = "/home/phil/git/llm-mojo/gemma4_moe_weights_q4.bin";
pub const default_embed_path = "/home/phil/git/llm-mojo/gemma4_moe_embed_q4.bin";
pub const default_kernel_dir = "benchmarks/gpu_kernels_src/gemma4";
pub const default_spv_out_dir = "/home/phil/scratch/zest-work/gemma4_moe";

/// Exact architectural constants matching `/home/phil/git/llm-mojo/model_speculative_moe.mojo`.
pub const MoEConfig = struct {
    pub const embed_dim: u32 = 2816;
    pub const standard_mlp_dim: u32 = 2112;
    pub const expert_mlp_dim: u32 = 704;
    pub const num_experts: u32 = 128;
    pub const top_k_experts: u32 = 8;
    pub const num_layers: u32 = 30;
    pub const vocab_size: u32 = 262144;
    pub const max_seq_len: u32 = 1024;

    // Layer 0 is a sliding-attention layer (`layer_idx % 6 != 5`).
    pub const heads: u32 = 16;
    pub const kv_heads: u32 = 8;
    pub const head_dim: u32 = 256;
    pub const q_dim: u32 = heads * head_dim; // 4096
    pub const kv_dim: u32 = kv_heads * head_dim; // 2048
    pub const rotary_pairs: u32 = head_dim / 2; // 128
    pub const rope_theta: f32 = 10000.0;
    pub const rms_norm_eps: f32 = 1e-6;
    // Gemma-4 applies Q/K RMSNorm and uses unit attention logit scaling (`1.0`).
    pub const attn_scale: f32 = 1.0;
    pub const softmax_eps: f32 = 1e-10;
    pub const router_prune_thresh: f32 = 0.05;
    // Cap CPU threads at 6 to respect the repository's 6-core execution budget.
    pub const max_cpu_threads: usize = 6;
};

/// Exact byte offsets inside Layer 0's `508,891,136`-byte slab matching `convert_gemma4_moe.py`.
pub const LayerOffsets = struct {
    // Packed Q4_0 nibble planes (2 weights/byte, 16B per 32-weight block).
    pub const wq_packed: usize = 0;
    pub const wk_packed: usize = wq_packed + (MoEConfig.q_dim * MoEConfig.embed_dim) / 2;
    pub const wv_packed: usize = wk_packed + (MoEConfig.kv_dim * MoEConfig.embed_dim) / 2;
    pub const wo_packed: usize = wv_packed + (MoEConfig.kv_dim * MoEConfig.embed_dim) / 2;
    pub const w_gate_packed: usize = wo_packed + (MoEConfig.embed_dim * MoEConfig.q_dim) / 2;
    pub const w_up_packed: usize = w_gate_packed + (MoEConfig.standard_mlp_dim * MoEConfig.embed_dim) / 2;
    pub const w_down_packed: usize = w_up_packed + (MoEConfig.standard_mlp_dim * MoEConfig.embed_dim) / 2;
    pub const w_router_packed: usize = w_down_packed + (MoEConfig.embed_dim * MoEConfig.standard_mlp_dim) / 2;
    pub const experts_gate_up_packed: usize = w_router_packed + (MoEConfig.num_experts * MoEConfig.embed_dim) / 2;
    pub const experts_down_packed: usize = experts_gate_up_packed +
        (@as(usize, MoEConfig.num_experts) * (MoEConfig.expert_mlp_dim * 2) * MoEConfig.embed_dim) / 2;
    pub const scales_base: usize = experts_down_packed +
        (@as(usize, MoEConfig.num_experts) * MoEConfig.embed_dim * MoEConfig.expert_mlp_dim) / 2;

    // `f32` per-32-weight block scales.
    pub const wq_scales: usize = scales_base;
    pub const wk_scales: usize = wq_scales + ((MoEConfig.q_dim * MoEConfig.embed_dim) / 32) * 4;
    pub const wv_scales: usize = wk_scales + ((MoEConfig.kv_dim * MoEConfig.embed_dim) / 32) * 4;
    pub const wo_scales: usize = wv_scales + ((MoEConfig.kv_dim * MoEConfig.embed_dim) / 32) * 4;
    pub const w_gate_scales: usize = wo_scales + ((MoEConfig.embed_dim * MoEConfig.q_dim) / 32) * 4;
    pub const w_up_scales: usize = w_gate_scales + ((MoEConfig.standard_mlp_dim * MoEConfig.embed_dim) / 32) * 4;
    pub const w_down_scales: usize = w_up_scales + ((MoEConfig.standard_mlp_dim * MoEConfig.embed_dim) / 32) * 4;
    pub const w_router_scales: usize = w_down_scales + ((MoEConfig.embed_dim * MoEConfig.standard_mlp_dim) / 32) * 4;
    pub const experts_gate_up_scales: usize = w_router_scales + ((MoEConfig.num_experts * MoEConfig.embed_dim) / 32) * 4;
    pub const experts_down_scales: usize = experts_gate_up_scales +
        ((@as(usize, MoEConfig.num_experts) * (MoEConfig.expert_mlp_dim * 2) * MoEConfig.embed_dim) / 32) * 4;
    pub const unchanged_base: usize = experts_down_scales +
        ((@as(usize, MoEConfig.num_experts) * MoEConfig.embed_dim * MoEConfig.expert_mlp_dim) / 32) * 4;

    // Unquantized `f32` layer norms, router scales, and layer scalar.
    pub const input_layernorm: usize = unchanged_base;
    pub const post_attention_layernorm: usize = input_layernorm + MoEConfig.embed_dim * 4;
    pub const pre_feedforward_layernorm: usize = post_attention_layernorm + MoEConfig.embed_dim * 4;
    pub const pre_feedforward_layernorm_2: usize = pre_feedforward_layernorm + MoEConfig.embed_dim * 4;
    pub const post_feedforward_layernorm: usize = pre_feedforward_layernorm_2 + MoEConfig.embed_dim * 4;
    pub const post_feedforward_layernorm_1: usize = post_feedforward_layernorm + MoEConfig.embed_dim * 4;
    pub const post_feedforward_layernorm_2: usize = post_feedforward_layernorm_1 + MoEConfig.embed_dim * 4;
    pub const q_norm: usize = post_feedforward_layernorm_2 + MoEConfig.embed_dim * 4;
    pub const k_norm: usize = q_norm + MoEConfig.head_dim * 4;
    pub const router_scale: usize = k_norm + MoEConfig.head_dim * 4;
    pub const router_per_expert_scale: usize = router_scale + MoEConfig.embed_dim * 4;
    pub const layer_scalar: usize = router_per_expert_scale + MoEConfig.num_experts * 4;
    pub const raw_size: usize = layer_scalar + 4;
    pub const aligned_size: usize = std.mem.alignForward(usize, raw_size, 4096);

    comptime {
        std.debug.assert(raw_size == 508_887_556);
        std.debug.assert(aligned_size == 508_891_136);
        // Every packed matrix and scale table is >= 256-byte aligned, enabling safe `u32` GPU loads.
        std.debug.assert(wq_packed % 256 == 0 and wk_packed % 256 == 0 and wv_packed % 256 == 0);
        std.debug.assert(wo_packed % 256 == 0 and w_gate_packed % 256 == 0 and w_up_packed % 256 == 0);
        std.debug.assert(w_down_packed % 256 == 0 and w_router_packed % 256 == 0);
        std.debug.assert(experts_gate_up_packed % 256 == 0 and experts_down_packed % 256 == 0);
        std.debug.assert(wq_scales % 256 == 0 and experts_gate_up_scales % 256 == 0 and experts_down_scales % 256 == 0);
        std.debug.assert(input_layernorm % 4 == 0 and layer_scalar % 4 == 0);
    }
};

/// Dual host/device view over the single zero-copy UMA Layer 0 weight allocation.
///
/// Storing both host pointers (`[]const T` into `mappedSlice()`) and 64-bit BDA
/// device pointers (`DevicePtr(T)`) prevents duplicate allocations and guarantees
/// CPU and GPU always read the exact same physical DDR4 pages.
pub const LayerWeights = struct {
    buf: GpuBuffer(u8),

    pub inline fn hostU32(self: *const LayerWeights, byte_off: usize, count: usize) []const u32 {
        const bytes = self.buf.mappedSlice()[byte_off .. byte_off + count * @sizeOf(u32)];
        const ptr: [*]const u32 = @ptrCast(@alignCast(bytes.ptr));
        return ptr[0..count];
    }

    pub inline fn hostF32(self: *const LayerWeights, byte_off: usize, count: usize) []const f32 {
        const bytes = self.buf.mappedSlice()[byte_off .. byte_off + count * @sizeOf(f32)];
        const ptr: [*]const f32 = @ptrCast(@alignCast(bytes.ptr));
        return ptr[0..count];
    }

    pub inline fn devU32(self: *const LayerWeights, byte_off: usize) DevicePtr(u32) {
        return self.buf.ptr.offset(byte_off).cast(u32);
    }

    pub inline fn devF32(self: *const LayerWeights, byte_off: usize) DevicePtr(f32) {
        return self.buf.ptr.offset(byte_off).cast(f32);
    }

    pub fn deinit(self: *LayerWeights, dev: *Device) void {
        self.buf.deinit(dev);
    }
};

// --- Push-constant structs (all POD, 8-byte aligned, <= 128 bytes) ---

pub const Gemma4Q4GemvPush = extern struct {
    packed_ptr: DevicePtr(u32),
    scales_ptr: DevicePtr(f32),
    x_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    rows: u32,
    cols: u32,
};

pub const MoeGateUpPush = extern struct {
    packed_ptr: DevicePtr(u32),
    scales_ptr: DevicePtr(f32),
    x_ptr: DevicePtr(f32),
    top_idx_ptr: DevicePtr(u32),
    top_weights_ptr: DevicePtr(f32),
    act_out_ptr: DevicePtr(f32),
    expert_mlp_dim: u32,
    embed_dim: u32,
    top_k: u32,
    num_experts: u32,
};

pub const MoeDownSumPush = extern struct {
    packed_ptr: DevicePtr(u32),
    scales_ptr: DevicePtr(f32),
    act_ptr: DevicePtr(f32),
    top_idx_ptr: DevicePtr(u32),
    top_weights_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    embed_dim: u32,
    expert_mlp_dim: u32,
    top_k: u32,
    num_experts: u32,
};

pub const Gemma4RmsNormPush = extern struct {
    x_ptr: DevicePtr(f32),
    w_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n: u32,
    eps: f32,
    has_weight: u32,
    extra_scale: f32,
};

pub const Gemma4RopeQkNormPush = extern struct {
    q_ptr: DevicePtr(f32),
    k_ptr: DevicePtr(f32),
    v_ptr: DevicePtr(f32),
    q_norm_ptr: DevicePtr(f32),
    k_norm_ptr: DevicePtr(f32),
    k_cache_ptr: DevicePtr(f32),
    v_cache_ptr: DevicePtr(f32),
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_pairs: u32,
    pos: u32,
    eps: f32,
    inv_theta_log: f32,
    pad: u32 = 0,
};

pub const Gemma4AttnDecodePush = extern struct {
    q_ptr: DevicePtr(f32),
    k_cache_ptr: DevicePtr(f32),
    v_cache_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    scale: f32,
    softmax_eps: f32,
};

pub const Gemma4GeGluPush = extern struct {
    gate_ptr: DevicePtr(f32),
    up_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n: u32,
    pad: u32 = 0,
};

pub const Gemma4RouterPush = extern struct {
    logits_ptr: DevicePtr(f32),
    per_expert_scale_ptr: DevicePtr(f32),
    top_idx_ptr: DevicePtr(u32),
    top_weights_ptr: DevicePtr(f32),
    num_experts: u32,
    top_k: u32,
    prune_thresh: f32,
    softmax_eps: f32,
};

pub const Gemma4ResidualScalePush = extern struct {
    a_ptr: DevicePtr(f32),
    b_ptr: DevicePtr(f32),
    scalar_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n: u32,
    use_scalar: u32,
};

comptime {
    std.debug.assert(@sizeOf(Gemma4Q4GemvPush) == 40);
    std.debug.assert(@sizeOf(MoeGateUpPush) == 64);
    std.debug.assert(@sizeOf(MoeDownSumPush) == 64);
    std.debug.assert(@sizeOf(Gemma4RmsNormPush) == 40);
    std.debug.assert(@sizeOf(Gemma4RopeQkNormPush) == 88);
    std.debug.assert(@sizeOf(Gemma4AttnDecodePush) == 56);
    std.debug.assert(@sizeOf(Gemma4GeGluPush) == 32);
    std.debug.assert(@sizeOf(Gemma4RouterPush) == 48);
    std.debug.assert(@sizeOf(Gemma4ResidualScalePush) == 40);
}

pub inline fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub inline fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Metadata recorded when compiling one `.zig` kernel zero-LLVM to SPIR-V 1.6.
pub const KernelCompileInfo = struct {
    name: []const u8,
    words: []u32,
    compile_ms: f64,
    stderr: []u8,

    pub fn deinit(self: *KernelCompileInfo, gpa: std.mem.Allocator) void {
        gpa.free(self.words);
        gpa.free(self.stderr);
        self.* = undefined;
    }
};

pub const kernel_names = [_][]const u8{
    "gemma4_q4_gemv",
    "gemma4_moe_gate_up_geglu",
    "gemma4_moe_down_sum",
    "gemma4_rmsnorm",
    "gemma4_rope_qknorm",
    "gemma4_attn_decode",
    "gemma4_geglu",
    "gemma4_router_top8",
    "gemma4_residual_scale",
};

/// Compiles a `.zig` kernel source file via `ZEST_SSA_SPIRV=1 ./zest-out/bin/zest build-obj`
/// (zero LLVM) and validates that `ZEST_SSA_STATS=1` reports ZestSSA SPIR-V emission.
pub fn compileKernelSpv(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    spv_path: []const u8,
    cache_dir: []const u8,
    name: []const u8,
) !KernelCompileInfo {
    var env_map: std.process.Environ.Map = .init(gpa);
    defer env_map.deinit();
    try env_map.put("ZEST_SSA_SPIRV", "1");
    try env_map.put("ZEST_SSA_STATS", "1");

    const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{spv_path});
    defer gpa.free(emit_arg);

    const t0 = nowNs();
    const res = try std.process.run(gpa, io, .{
        .argv = &.{
            "./zest-out/bin/zest",
            "build-obj",
            "-target",
            "spirv64-vulkan-none",
            "-O",
            "ReleaseFast",
            "--zig-lib-dir",
            "lib",
            "--cache-dir",
            cache_dir,
            "--global-cache-dir",
            cache_dir,
            emit_arg,
            src_path,
        },
        .environ_map = &env_map,
    });
    const compile_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
    defer gpa.free(res.stdout);
    errdefer gpa.free(res.stderr);

    const ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!ok or std.mem.indexOf(u8, res.stderr, "ZEST_SSA compiled (spirv)") == null) {
        std.debug.print("ZestSSA SPIR-V compile failed for {s}:\n{s}\n", .{ src_path, res.stderr });
        return error.SpirvCompileFailed;
    }

    const raw_bytes = try std.Io.Dir.cwd().readFileAlloc(io, spv_path, gpa, .limited(4 * 1024 * 1024));
    defer gpa.free(raw_bytes);
    if (raw_bytes.len < 20 or (raw_bytes.len % 4) != 0) return error.InvalidSpirvSize;

    const words = try gpa.alloc(u32, raw_bytes.len / 4);
    errdefer gpa.free(words);
    for (words, 0..) |*w, i| {
        w.* = std.mem.readInt(u32, raw_bytes[i * 4 ..][0..4], .little);
    }

    return .{
        .name = name,
        .words = words,
        .compile_ms = compile_ms,
        .stderr = res.stderr,
    };
}

/// Set of compiled Vulkan compute pipelines for Gemma-4 MoE Layer 0.
pub const GpuPipelines = struct {
    q4_gemv: Pipeline,
    moe_gate_up: Pipeline,
    moe_down_sum: Pipeline,
    rmsnorm: Pipeline,
    rope_qknorm: Pipeline,
    attn_decode: Pipeline,
    geglu: Pipeline,
    router_top8: Pipeline,
    residual_scale: Pipeline,

    pub fn compileAndCreate(
        gpa: std.mem.Allocator,
        io: std.Io,
        dev: *Device,
        kernel_dir: []const u8,
        out_dir: []const u8,
        infos_out: ?*[kernel_names.len]KernelCompileInfo,
    ) !GpuPipelines {
        const cache_dir = try std.fmt.allocPrint(gpa, "{s}/zig-cache", .{out_dir});
        defer gpa.free(cache_dir);
        try std.Io.Dir.cwd().createDirPath(io, cache_dir);

        var compiled: [kernel_names.len]KernelCompileInfo = undefined;
        var built_count: usize = 0;
        errdefer for (0..built_count) |i| compiled[i].deinit(gpa);

        for (kernel_names, 0..) |name, i| {
            const src_path = try std.fmt.allocPrint(gpa, "{s}/{s}.zig", .{ kernel_dir, name });
            defer gpa.free(src_path);
            const spv_path = try std.fmt.allocPrint(gpa, "{s}/{s}.spv", .{ out_dir, name });
            defer gpa.free(spv_path);
            compiled[i] = try compileKernelSpv(gpa, io, src_path, spv_path, cache_dir, name);
            built_count += 1;
        }

        const push_sizes = [kernel_names.len]u32{
            @sizeOf(Gemma4Q4GemvPush),
            @sizeOf(MoeGateUpPush),
            @sizeOf(MoeDownSumPush),
            @sizeOf(Gemma4RmsNormPush),
            @sizeOf(Gemma4RopeQkNormPush),
            @sizeOf(Gemma4AttnDecodePush),
            @sizeOf(Gemma4GeGluPush),
            @sizeOf(Gemma4RouterPush),
            @sizeOf(Gemma4ResidualScalePush),
        };

        var pipes: [kernel_names.len]Pipeline = undefined;
        var pipe_count: usize = 0;
        errdefer for (0..pipe_count) |i| dev.destroyPipeline(&pipes[i]);

        for (0..kernel_names.len) |i| {
            pipes[i] = try dev.createComputePipeline(.{ .spirv = .{
                .words = compiled[i].words,
                .entry_point = "main",
                .push_const_size = push_sizes[i],
            } });
            pipe_count += 1;
        }

        if (infos_out) |dst| {
            dst.* = compiled;
        } else {
            for (&compiled) |*c| c.deinit(gpa);
        }

        return .{
            .q4_gemv = pipes[0],
            .moe_gate_up = pipes[1],
            .moe_down_sum = pipes[2],
            .rmsnorm = pipes[3],
            .rope_qknorm = pipes[4],
            .attn_decode = pipes[5],
            .geglu = pipes[6],
            .router_top8 = pipes[7],
            .residual_scale = pipes[8],
        };
    }

    pub fn deinit(self: *GpuPipelines, dev: *Device) void {
        dev.destroyPipeline(&self.q4_gemv);
        dev.destroyPipeline(&self.moe_gate_up);
        dev.destroyPipeline(&self.moe_down_sum);
        dev.destroyPipeline(&self.rmsnorm);
        dev.destroyPipeline(&self.rope_qknorm);
        dev.destroyPipeline(&self.attn_decode);
        dev.destroyPipeline(&self.geglu);
        dev.destroyPipeline(&self.router_top8);
        dev.destroyPipeline(&self.residual_scale);
    }
};

/// Allocates a single coherent UMA buffer (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`
/// by default, or `HOST_CACHED` GTT when `host_cached` is set for fast bidirectional
/// CPU+GPU reads on APUs) and streams Layer 0 straight from disk with zero second copy.
pub fn loadLayer0ZeroCopyOpts(
    dev: *Device,
    io: std.Io,
    weights_path: []const u8,
    host_cached: bool,
) !LayerWeights {
    var buf = try dev.allocBufferAligned(u8, LayerOffsets.aligned_size, 4096, .{
        .storage = true,
        .transfer_src = true,
        .transfer_dst = true,
        .host_visible = true,
        .host_coherent = true,
        .device_local = true,
        .host_cached = host_cached,
    });
    errdefer buf.deinit(dev);

    const file = try std.Io.Dir.openFileAbsolute(io, weights_path, .{});
    defer file.close(io);

    const dst = buf.mappedSlice();
    const chunk_size: usize = 64 * 1024 * 1024;
    var read_total: usize = 0;
    while (read_total < LayerOffsets.aligned_size) {
        const want = @min(chunk_size, LayerOffsets.aligned_size - read_total);
        const got = try file.readPositionalAll(io, dst[read_total .. read_total + want], read_total);
        if (got == 0) return error.UnexpectedEof;
        read_total += got;
    }

    return .{ .buf = buf };
}

/// Allocates a single `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` UMA buffer
/// and streams Layer 0 directly from disk into `mappedSlice()` with zero second copy.
pub fn loadLayer0ZeroCopy(
    dev: *Device,
    io: std.Io,
    weights_path: []const u8,
) !LayerWeights {
    return loadLayer0ZeroCopyOpts(dev, io, weights_path, false);
}

/// Loads one token embedding row from the flat Q4_0 table in `gemma4_moe_embed_q4.bin`
/// and applies Gemma-4's `sqrt(embed_dim)` input scaling.
pub fn loadTokenEmbedding(
    io: std.Io,
    embed_path: []const u8,
    token_id: u32,
    out: []f32,
) !void {
    if (token_id >= MoEConfig.vocab_size) return error.InvalidTokenId;
    if (out.len != MoEConfig.embed_dim) return error.InvalidBufferLength;

    const file = try std.Io.Dir.openFileAbsolute(io, embed_path, .{});
    defer file.close(io);

    const row_packed_bytes = MoEConfig.embed_dim / 2;
    const row_blocks = MoEConfig.embed_dim / 32;
    const scales_table_off: u64 = @as(u64, MoEConfig.vocab_size) * row_packed_bytes;

    var packed_row: [row_packed_bytes]u8 = undefined;
    var scale_bytes: [row_blocks * 4]u8 = undefined;
    const got_p = try file.readPositionalAll(io, &packed_row, @as(u64, token_id) * row_packed_bytes);
    const got_s = try file.readPositionalAll(io, &scale_bytes, scales_table_off + @as(u64, token_id) * row_blocks * 4);
    if (got_p != row_packed_bytes or got_s != row_blocks * 4) return error.UnexpectedEof;

    const prompt_scale: f32 = @sqrt(@as(f32, @floatFromInt(MoEConfig.embed_dim)));
    for (0..row_blocks) |b| {
        const s_bits = std.mem.readInt(u32, scale_bytes[b * 4 ..][0..4], .little);
        const scale: f32 = @as(f32, @bitCast(s_bits)) * prompt_scale;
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

/// Persistent lock-free futex worker pool capped at `max_cpu_threads` (calling thread + workers).
///
/// Why: Eliminates `pthread_create` overhead across GEMVs inside a layer while keeping
/// idle workers parked at 0% CPU on Linux `FUTEX_WAIT_PRIVATE`.
pub const CpuPool = struct {
    pub const JobFn = *const fn (ctx: *anyopaque, worker_id: usize, num_workers: usize) void;

    const futex_wait: std.os.linux.FUTEX_OP = .{ .cmd = .WAIT, .private = true };
    const futex_wake: std.os.linux.FUTEX_OP = .{ .cmd = .WAKE, .private = true };

    threads: [MoEConfig.max_cpu_threads - 1]std.Thread = undefined,
    num_spawned: usize = 0,
    total_workers: usize = 1,
    epoch: std.atomic.Value(u32) = .init(0),
    remaining: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    job_fn: ?JobFn = null,
    job_ctx: *anyopaque = undefined,

    pub fn init(self: *CpuPool, requested_threads: usize) !void {
        const clamped = @max(@as(usize, 1), @min(requested_threads, MoEConfig.max_cpu_threads));
        self.* = .{
            .total_workers = clamped,
            .num_spawned = 0,
        };
        errdefer self.deinit();

        for (0..clamped - 1) |i| {
            self.threads[i] = try std.Thread.spawn(.{}, workerMain, .{ self, i + 1 });
            self.num_spawned += 1;
        }
    }

    pub fn deinit(self: *CpuPool) void {
        if (self.num_spawned == 0) return;
        self.stop.store(true, .release);
        _ = self.epoch.fetchAdd(1, .release);
        // Linux futex(FUTEX_WAKE) expects a signed `int` count; maxInt(u32) is -1 (EINVAL).
        _ = std.os.linux.futex_3arg(&self.epoch.raw, futex_wake, std.math.maxInt(i32));
        for (0..self.num_spawned) |i| {
            self.threads[i].join();
        }
        self.num_spawned = 0;
        self.total_workers = 1;
    }

    /// Dispatches `job_fn` across the calling thread (`worker_id = 0`) and all spawned
    /// workers, blocking until every worker completes. Non-reentrant and single-caller:
    /// `job_fn` must not call `parallelRun` recursively.
    pub fn parallelRun(self: *CpuPool, ctx: *anyopaque, job_fn: JobFn) void {
        if (self.num_spawned == 0) {
            job_fn(ctx, 0, 1);
            return;
        }
        self.job_ctx = ctx;
        self.job_fn = job_fn;
        self.remaining.store(@intCast(self.num_spawned), .release);
        _ = self.epoch.fetchAdd(1, .release);
        _ = std.os.linux.futex_3arg(&self.epoch.raw, futex_wake, @intCast(self.num_spawned));

        job_fn(ctx, 0, self.total_workers);
        while (self.remaining.load(.acquire) != 0) {
            std.atomic.spinLoopHint();
        }
    }

    fn workerMain(self: *CpuPool, worker_id: usize) void {
        var seen_epoch: u32 = 0;
        while (true) {
            const cur = self.epoch.load(.acquire);
            if (self.stop.load(.acquire)) return;
            if (cur == seen_epoch) {
                _ = std.os.linux.futex_4arg(&self.epoch.raw, futex_wait, cur, null);
                continue;
            }
            seen_epoch = cur;
            self.job_fn.?(self.job_ctx, worker_id, self.total_workers);
            // `.acq_rel` chains all prior workers' RMWs so `parallelRun`'s `.acquire` load
            // observing 0 establishes happens-before with every worker's writes, even off x86_64.
            _ = self.remaining.fetchSub(1, .acq_rel);
        }
    }
};

// --- Pure CPU kernels matching `model_speculative_moe.mojo` verbatim ---

pub fn cpuRmsNorm(x: []const f32, w: ?[]const f32, out: []f32, eps: f32, extra_scale: f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const factor: f32 = (1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps)) * extra_scale;
    if (w) |weights| {
        for (x, weights, out) |xv, wv, *ov| {
            ov.* = xv * factor * wv;
        }
    } else {
        for (x, out) |xv, *ov| {
            ov.* = xv * factor;
        }
    }
}

pub fn cpuQuickGeGlu(gate: []const f32, up: []const f32, out: []f32) void {
    for (gate, up, out) |g, u, *o| {
        const sig: f32 = 1.0 / (1.0 + @exp(-1.702 * g));
        o.* = (g * sig) * u;
    }
}

pub fn cpuApplyRope(vec: []f32, num_heads: u32, head_dim: u32, rotary_pairs: u32, pos: u32, base: f32) void {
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

pub fn cpuSoftmax(scores: []f32, eps: f32) void {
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
    for (scores) |*v| {
        v.* *= inv_sum;
    }
}

pub fn cpuRouterTopK(
    logits: []const f32,
    per_expert_scale: []const f32,
    probs_scratch: []f32,
    top_idx_out: []u32,
    top_weights_out: []f32,
    prune_thresh: f32,
    softmax_eps: f32,
) void {
    @memcpy(probs_scratch[0..logits.len], logits);
    cpuSoftmax(probs_scratch[0..logits.len], softmax_eps);

    var top_val: [MoEConfig.top_k_experts]f32 = @splat(-1.0);
    const k = top_idx_out.len;
    @memset(top_idx_out, 0);

    for (probs_scratch[0..logits.len], 0..) |p, e| {
        var curr_val = p;
        var curr_idx: u32 = @intCast(e);
        for (0..k) |j| {
            if (curr_val > top_val[j]) {
                const tmp_val = top_val[j];
                const tmp_idx = top_idx_out[j];
                top_val[j] = curr_val;
                top_idx_out[j] = curr_idx;
                curr_val = tmp_val;
                curr_idx = tmp_idx;
            }
        }
    }

    var sum_top: f32 = 0.0;
    for (0..k) |i| {
        if (top_val[i] > 0.0) sum_top += top_val[i];
    }
    const valid_sum = sum_top > 0.0;
    const inv_top: f32 = if (valid_sum) 1.0 / (sum_top + softmax_eps) else 0.0;
    for (0..k) |i| {
        const idx = top_idx_out[i];
        const norm_prob = if (valid_sum and top_val[i] > 0.0) top_val[i] * inv_top else 0.0;
        top_weights_out[i] = if (norm_prob < prune_thresh) 0.0 else norm_prob * per_expert_scale[idx];
    }
}

/// Register-friendly Q4_0 row dot product over row-major `[rows][cols/32][4]u32`
/// + `f32` scales. Written in scalar `f32` with 4-way independent accumulators and
/// factored `-8.0 * x_sum` so ZestSSA's x86_64 backend compiles it cleanly without
/// falling back to the unoptimized self-hosted stack-spilling codegen.
pub fn cpuQ4GemvRange(
    packed_words: [*]const u32,
    scales: [*]const f32,
    x: []const f32,
    out: []f32,
    cols: usize,
    row_start: usize,
    row_end: usize,
) void {
    const row_words = cols >> 3;
    const n_blocks = cols >> 5;
    const xp = x.ptr;

    var r = row_start;
    while (r < row_end) : (r += 1) {
        const r_words = packed_words + r * row_words;
        const r_scales = scales + r * n_blocks;
        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;

        var b: usize = 0;
        while (b < n_blocks) : (b += 1) {
            const scale: f32 = r_scales[b];
            const w_base = b << 2;
            const x_base = b << 5;
            var blk_dot0: f32 = 0.0;
            var blk_dot1: f32 = 0.0;
            var blk_x_sum: f32 = 0.0;

            var w: usize = 0;
            while (w < 4) : (w += 1) {
                const pw = r_words[w_base + w];
                const xb = x_base + (w << 3);
                const x0 = xp[xb + 0];
                const x1 = xp[xb + 1];
                const x2 = xp[xb + 2];
                const x3 = xp[xb + 3];
                const x4 = xp[xb + 4];
                const x5 = xp[xb + 5];
                const x6 = xp[xb + 6];
                const x7 = xp[xb + 7];
                blk_x_sum += (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);

                blk_dot0 += @as(f32, @floatFromInt(pw & 0xf)) * x0;
                blk_dot1 += @as(f32, @floatFromInt((pw >> 4) & 0xf)) * x1;
                blk_dot0 += @as(f32, @floatFromInt((pw >> 8) & 0xf)) * x2;
                blk_dot1 += @as(f32, @floatFromInt((pw >> 12) & 0xf)) * x3;
                blk_dot0 += @as(f32, @floatFromInt((pw >> 16) & 0xf)) * x4;
                blk_dot1 += @as(f32, @floatFromInt((pw >> 20) & 0xf)) * x5;
                blk_dot0 += @as(f32, @floatFromInt((pw >> 24) & 0xf)) * x6;
                blk_dot1 += @as(f32, @floatFromInt((pw >> 28) & 0xf)) * x7;
            }
            acc0 += (blk_dot0 - 8.0 * blk_x_sum) * scale;
            acc1 += blk_dot1 * scale;
        }
        out[r] = acc0 + acc1;
    }
}

const GemvJobCtx = struct {
    packed_words: [*]const u32,
    scales: [*]const f32,
    x: []const f32,
    out: []f32,
    rows: usize,
    cols: usize,
};

fn gemvWorker(raw_ctx: *anyopaque, worker_id: usize, num_workers: usize) void {
    const ctx: *GemvJobCtx = @ptrCast(@alignCast(raw_ctx));
    const chunk = (ctx.rows + num_workers - 1) / num_workers;
    const start = worker_id * chunk;
    if (start >= ctx.rows) return;
    const end = @min(start + chunk, ctx.rows);
    cpuQ4GemvRange(ctx.packed_words, ctx.scales, ctx.x, ctx.out, ctx.cols, start, end);
}

pub fn cpuQ4GemvParallel(
    pool: *CpuPool,
    packed_words: [*]const u32,
    scales: [*]const f32,
    x: []const f32,
    out: []f32,
    rows: usize,
    cols: usize,
) void {
    if (rows < 64 or pool.num_spawned == 0) {
        cpuQ4GemvRange(packed_words, scales, x, out, cols, 0, rows);
        return;
    }
    var ctx: GemvJobCtx = .{
        .packed_words = packed_words,
        .scales = scales,
        .x = x,
        .out = out,
        .rows = rows,
        .cols = cols,
    };
    pool.parallelRun(&ctx, gemvWorker);
}

pub fn cpuAttnDecode(
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    out: []f32,
    scores_scratch: []f32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    scale: f32,
    softmax_eps: f32,
) void {
    std.debug.assert(seq_len > 0);
    std.debug.assert(n_kv_heads > 0 and n_kv_heads <= n_heads and (n_heads % n_kv_heads) == 0);
    std.debug.assert(scores_scratch.len >= seq_len);
    const ratio = n_heads / n_kv_heads;
    const kv_dim = n_kv_heads * head_dim;
    for (0..n_heads) |h| {
        const q_off = h * head_dim;
        const g = h / ratio;
        const g_off = g * head_dim;
        for (0..seq_len) |t| {
            const k_off = t * kv_dim + g_off;
            var dot: f32 = 0.0;
            for (0..head_dim) |d| {
                dot += q[q_off + d] * k_cache[k_off + d];
            }
            scores_scratch[t] = dot * scale;
        }
        cpuSoftmax(scores_scratch[0..seq_len], softmax_eps);
        for (0..head_dim) |d| {
            var acc: f32 = 0.0;
            for (0..seq_len) |t| {
                acc += scores_scratch[t] * v_cache[t * kv_dim + g_off + d];
            }
            out[q_off + d] = acc;
        }
    }
}

/// Reusable scratch buffers for CPU execution (and CPU Shared Dense MLP in Hybrid mode).
pub const CpuState = struct {
    allocator: std.mem.Allocator,
    max_seq_len: u32,
    norm_x: []f32,
    scaled_norm_x: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    k_cache: []f32,
    v_cache: []f32,
    attn_scores: []f32,
    attn_out: []f32,
    proj_attn_out: []f32,
    local_x: []f32,
    shared_h1: []f32,
    shared_h2: []f32,
    shared_act: []f32,
    shared_mlp_out: []f32,
    shared_h1_norm: []f32,
    router_logits: []f32,
    router_probs: []f32,
    top_idx: [MoEConfig.top_k_experts]u32 = @splat(0),
    top_weights: [MoEConfig.top_k_experts]f32 = @splat(0.0),
    moe_in: []f32,
    exp_gate_up: []f32,
    exp_act: []f32,
    exp_down: []f32,
    moe_out: []f32,
    moe_out_norm: []f32,
    combined_ffn: []f32,
    ffn_out: []f32,

    pub fn init(gpa: std.mem.Allocator, max_seq_len: u32) !CpuState {
        if (max_seq_len == 0) return error.InvalidMaxSeqLen;
        var self: CpuState = .{
            .allocator = gpa,
            .max_seq_len = max_seq_len,
            .norm_x = &.{},
            .scaled_norm_x = &.{},
            .q = &.{},
            .k = &.{},
            .v = &.{},
            .k_cache = &.{},
            .v_cache = &.{},
            .attn_scores = &.{},
            .attn_out = &.{},
            .proj_attn_out = &.{},
            .local_x = &.{},
            .shared_h1 = &.{},
            .shared_h2 = &.{},
            .shared_act = &.{},
            .shared_mlp_out = &.{},
            .shared_h1_norm = &.{},
            .router_logits = &.{},
            .router_probs = &.{},
            .moe_in = &.{},
            .exp_gate_up = &.{},
            .exp_act = &.{},
            .exp_down = &.{},
            .moe_out = &.{},
            .moe_out_norm = &.{},
            .combined_ffn = &.{},
            .ffn_out = &.{},
        };
        errdefer self.deinit();

        self.norm_x = try gpa.alloc(f32, MoEConfig.embed_dim);
        self.scaled_norm_x = try gpa.alloc(f32, MoEConfig.embed_dim);
        self.q = try gpa.alloc(f32, MoEConfig.q_dim);
        self.k = try gpa.alloc(f32, MoEConfig.kv_dim);
        self.v = try gpa.alloc(f32, MoEConfig.kv_dim);
        self.k_cache = try gpa.alloc(f32, @as(usize, max_seq_len) * MoEConfig.kv_dim);
        self.v_cache = try gpa.alloc(f32, @as(usize, max_seq_len) * MoEConfig.kv_dim);
        @memset(self.k_cache, 0.0);
        @memset(self.v_cache, 0.0);
        self.attn_scores = try gpa.alloc(f32, max_seq_len);
        self.attn_out = try gpa.alloc(f32, MoEConfig.q_dim);
        self.proj_attn_out = try gpa.alloc(f32, MoEConfig.embed_dim);
        self.local_x = try gpa.alloc(f32, MoEConfig.embed_dim);
        self.shared_h1 = try gpa.alloc(f32, MoEConfig.standard_mlp_dim);
        self.shared_h2 = try gpa.alloc(f32, MoEConfig.standard_mlp_dim);
        self.shared_act = try gpa.alloc(f32, MoEConfig.standard_mlp_dim);
        self.shared_mlp_out = try gpa.alloc(f32, MoEConfig.embed_dim);
        self.shared_h1_norm = try gpa.alloc(f32, MoEConfig.embed_dim);
        self.router_logits = try gpa.alloc(f32, MoEConfig.num_experts);
        self.router_probs = try gpa.alloc(f32, MoEConfig.num_experts);
        self.moe_in = try gpa.alloc(f32, MoEConfig.embed_dim);
        self.exp_gate_up = try gpa.alloc(f32, @as(usize, MoEConfig.top_k_experts) * MoEConfig.expert_mlp_dim * 2);
        self.exp_act = try gpa.alloc(f32, @as(usize, MoEConfig.top_k_experts) * MoEConfig.expert_mlp_dim);
        self.exp_down = try gpa.alloc(f32, @as(usize, MoEConfig.top_k_experts) * MoEConfig.embed_dim);
        self.moe_out = try gpa.alloc(f32, MoEConfig.embed_dim);
        self.moe_out_norm = try gpa.alloc(f32, MoEConfig.embed_dim);
        self.combined_ffn = try gpa.alloc(f32, MoEConfig.embed_dim);
        self.ffn_out = try gpa.alloc(f32, MoEConfig.embed_dim);
        return self;
    }

    pub fn deinit(self: *CpuState) void {
        const gpa = self.allocator;
        inline for (.{
            "norm_x",         "scaled_norm_x", "q",              "k",
            "v",              "k_cache",       "v_cache",        "attn_scores",
            "attn_out",       "proj_attn_out", "local_x",        "shared_h1",
            "shared_h2",      "shared_act",    "shared_mlp_out", "shared_h1_norm",
            "router_logits",  "router_probs",  "moe_in",         "exp_gate_up",
            "exp_act",        "exp_down",      "moe_out",        "moe_out_norm",
            "combined_ffn",   "ffn_out",
        }) |field| {
            const slice = @field(self, field);
            if (slice.len > 0) gpa.free(slice);
            @field(self, field) = &.{};
        }
    }
};

const MoeExpertJobCtx = struct {
    weights: *const LayerWeights,
    st: *CpuState,
};

fn moeExpertWorker(raw_ctx: *anyopaque, worker_id: usize, num_workers: usize) void {
    const ctx: *MoeExpertJobCtx = @ptrCast(@alignCast(raw_ctx));
    const w = ctx.weights;
    const st = ctx.st;

    const gu_words_per_exp = @as(usize, MoEConfig.expert_mlp_dim * 2) * (MoEConfig.embed_dim / 8);
    const gu_scales_per_exp = @as(usize, MoEConfig.expert_mlp_dim * 2) * (MoEConfig.embed_dim / 32);
    const d_words_per_exp = @as(usize, MoEConfig.embed_dim) * (MoEConfig.expert_mlp_dim / 8);
    const d_scales_per_exp = @as(usize, MoEConfig.embed_dim) * (MoEConfig.expert_mlp_dim / 32);

    const all_gu_w = w.hostU32(LayerOffsets.experts_gate_up_packed, @as(usize, MoEConfig.num_experts) * gu_words_per_exp);
    const all_gu_s = w.hostF32(LayerOffsets.experts_gate_up_scales, @as(usize, MoEConfig.num_experts) * gu_scales_per_exp);
    const all_d_w = w.hostU32(LayerOffsets.experts_down_packed, @as(usize, MoEConfig.num_experts) * d_words_per_exp);
    const all_d_s = w.hostF32(LayerOffsets.experts_down_scales, @as(usize, MoEConfig.num_experts) * d_scales_per_exp);

    var slot = worker_id;
    while (slot < MoEConfig.top_k_experts) : (slot += num_workers) {
        if (st.top_weights[slot] == 0.0) continue;
        const e: usize = st.top_idx[slot];
        const gu_out = st.exp_gate_up[slot * MoEConfig.expert_mlp_dim * 2 ..][0 .. MoEConfig.expert_mlp_dim * 2];
        const act_out = st.exp_act[slot * MoEConfig.expert_mlp_dim ..][0..MoEConfig.expert_mlp_dim];
        const down_out = st.exp_down[slot * MoEConfig.embed_dim ..][0..MoEConfig.embed_dim];

        cpuQ4GemvRange(
            all_gu_w.ptr + e * gu_words_per_exp,
            all_gu_s.ptr + e * gu_scales_per_exp,
            st.moe_in,
            gu_out,
            MoEConfig.embed_dim,
            0,
            MoEConfig.expert_mlp_dim * 2,
        );
        cpuQuickGeGlu(gu_out[0..MoEConfig.expert_mlp_dim], gu_out[MoEConfig.expert_mlp_dim..], act_out);
        cpuQ4GemvRange(
            all_d_w.ptr + e * d_words_per_exp,
            all_d_s.ptr + e * d_scales_per_exp,
            act_out,
            down_out,
            MoEConfig.expert_mlp_dim,
            0,
            MoEConfig.embed_dim,
        );
    }
}

/// Executes Gemma-4's Shared Dense MLP branch on the CPU pool reading directly
/// from the zero-copy UMA weight buffer (`mappedSlice()`).
pub fn runCpuSharedMlpBranch(
    pool: *CpuPool,
    w: *const LayerWeights,
    local_x: []const f32,
    st: *CpuState,
) void {
    const pre_ln = w.hostF32(LayerOffsets.pre_feedforward_layernorm, MoEConfig.embed_dim);
    const post_ln1 = w.hostF32(LayerOffsets.post_feedforward_layernorm_1, MoEConfig.embed_dim);
    const wg_w = w.hostU32(LayerOffsets.w_gate_packed, @as(usize, MoEConfig.standard_mlp_dim) * (MoEConfig.embed_dim / 8));
    const wg_s = w.hostF32(LayerOffsets.w_gate_scales, @as(usize, MoEConfig.standard_mlp_dim) * (MoEConfig.embed_dim / 32));
    const wu_w = w.hostU32(LayerOffsets.w_up_packed, @as(usize, MoEConfig.standard_mlp_dim) * (MoEConfig.embed_dim / 8));
    const wu_s = w.hostF32(LayerOffsets.w_up_scales, @as(usize, MoEConfig.standard_mlp_dim) * (MoEConfig.embed_dim / 32));
    const wd_w = w.hostU32(LayerOffsets.w_down_packed, @as(usize, MoEConfig.embed_dim) * (MoEConfig.standard_mlp_dim / 8));
    const wd_s = w.hostF32(LayerOffsets.w_down_scales, @as(usize, MoEConfig.embed_dim) * (MoEConfig.standard_mlp_dim / 32));

    cpuRmsNorm(local_x, pre_ln, st.norm_x, MoEConfig.rms_norm_eps, 1.0);
    cpuQ4GemvParallel(pool, wg_w.ptr, wg_s.ptr, st.norm_x, st.shared_h1, MoEConfig.standard_mlp_dim, MoEConfig.embed_dim);
    cpuQ4GemvParallel(pool, wu_w.ptr, wu_s.ptr, st.norm_x, st.shared_h2, MoEConfig.standard_mlp_dim, MoEConfig.embed_dim);
    cpuQuickGeGlu(st.shared_h1, st.shared_h2, st.shared_act);
    cpuQ4GemvParallel(pool, wd_w.ptr, wd_s.ptr, st.shared_act, st.shared_mlp_out, MoEConfig.embed_dim, MoEConfig.standard_mlp_dim);
    cpuRmsNorm(st.shared_mlp_out, post_ln1, st.shared_h1_norm, MoEConfig.rms_norm_eps, 1.0);
}

/// Pure CPU reference forward pass for Gemma-4 26B-A4B MoE Layer 0.
pub fn runCpuLayer0(
    pool: *CpuPool,
    w: *const LayerWeights,
    st: *CpuState,
    x_in: []const f32,
    pos: u32,
    out: []f32,
) void {
    std.debug.assert(pos < st.max_seq_len);
    const input_ln = w.hostF32(LayerOffsets.input_layernorm, MoEConfig.embed_dim);
    const post_attn_ln = w.hostF32(LayerOffsets.post_attention_layernorm, MoEConfig.embed_dim);
    const pre_ffn_ln2 = w.hostF32(LayerOffsets.pre_feedforward_layernorm_2, MoEConfig.embed_dim);
    const post_ffn_ln = w.hostF32(LayerOffsets.post_feedforward_layernorm, MoEConfig.embed_dim);
    const post_ffn_ln2 = w.hostF32(LayerOffsets.post_feedforward_layernorm_2, MoEConfig.embed_dim);
    const q_norm_w = w.hostF32(LayerOffsets.q_norm, MoEConfig.head_dim);
    const k_norm_w = w.hostF32(LayerOffsets.k_norm, MoEConfig.head_dim);
    const router_scale = w.hostF32(LayerOffsets.router_scale, MoEConfig.embed_dim);
    const per_exp_scale = w.hostF32(LayerOffsets.router_per_expert_scale, MoEConfig.num_experts);
    const layer_scalar = w.hostF32(LayerOffsets.layer_scalar, 1)[0];

    // 1. Attention input RMSNorm + Q/K/V projections.
    cpuRmsNorm(x_in, input_ln, st.norm_x, MoEConfig.rms_norm_eps, 1.0);
    cpuQ4GemvParallel(pool, w.hostU32(LayerOffsets.wq_packed, @as(usize, MoEConfig.q_dim) * (MoEConfig.embed_dim / 8)).ptr, w.hostF32(LayerOffsets.wq_scales, @as(usize, MoEConfig.q_dim) * (MoEConfig.embed_dim / 32)).ptr, st.norm_x, st.q, MoEConfig.q_dim, MoEConfig.embed_dim);
    cpuQ4GemvParallel(pool, w.hostU32(LayerOffsets.wk_packed, @as(usize, MoEConfig.kv_dim) * (MoEConfig.embed_dim / 8)).ptr, w.hostF32(LayerOffsets.wk_scales, @as(usize, MoEConfig.kv_dim) * (MoEConfig.embed_dim / 32)).ptr, st.norm_x, st.k, MoEConfig.kv_dim, MoEConfig.embed_dim);
    cpuQ4GemvParallel(pool, w.hostU32(LayerOffsets.wv_packed, @as(usize, MoEConfig.kv_dim) * (MoEConfig.embed_dim / 8)).ptr, w.hostF32(LayerOffsets.wv_scales, @as(usize, MoEConfig.kv_dim) * (MoEConfig.embed_dim / 32)).ptr, st.norm_x, st.v, MoEConfig.kv_dim, MoEConfig.embed_dim);

    // 2. Per-head RMSNorm (V has no weight), RoPE, and KV cache store.
    for (0..MoEConfig.heads) |h| {
        const slice = st.q[h * MoEConfig.head_dim ..][0..MoEConfig.head_dim];
        cpuRmsNorm(slice, q_norm_w, slice, MoEConfig.rms_norm_eps, 1.0);
    }
    for (0..MoEConfig.kv_heads) |h| {
        const k_slice = st.k[h * MoEConfig.head_dim ..][0..MoEConfig.head_dim];
        cpuRmsNorm(k_slice, k_norm_w, k_slice, MoEConfig.rms_norm_eps, 1.0);
        const v_slice = st.v[h * MoEConfig.head_dim ..][0..MoEConfig.head_dim];
        cpuRmsNorm(v_slice, null, v_slice, MoEConfig.rms_norm_eps, 1.0);
    }
    cpuApplyRope(st.q, MoEConfig.heads, MoEConfig.head_dim, MoEConfig.rotary_pairs, pos, MoEConfig.rope_theta);
    cpuApplyRope(st.k, MoEConfig.kv_heads, MoEConfig.head_dim, MoEConfig.rotary_pairs, pos, MoEConfig.rope_theta);

    const cache_off = @as(usize, pos) * MoEConfig.kv_dim;
    @memcpy(st.k_cache[cache_off .. cache_off + MoEConfig.kv_dim], st.k);
    @memcpy(st.v_cache[cache_off .. cache_off + MoEConfig.kv_dim], st.v);

    // 3. GQA decode attention (`scale = 1.0`, `softmax_eps = 1e-10`).
    cpuAttnDecode(
        st.q,
        st.k_cache,
        st.v_cache,
        st.attn_out,
        st.attn_scores,
        MoEConfig.heads,
        MoEConfig.kv_heads,
        MoEConfig.head_dim,
        pos + 1,
        MoEConfig.attn_scale,
        MoEConfig.softmax_eps,
    );

    // 4. Output projection + post-attention RMSNorm + residual add.
    cpuQ4GemvParallel(pool, w.hostU32(LayerOffsets.wo_packed, @as(usize, MoEConfig.embed_dim) * (MoEConfig.q_dim / 8)).ptr, w.hostF32(LayerOffsets.wo_scales, @as(usize, MoEConfig.embed_dim) * (MoEConfig.q_dim / 32)).ptr, st.attn_out, st.proj_attn_out, MoEConfig.embed_dim, MoEConfig.q_dim);
    cpuRmsNorm(st.proj_attn_out, post_attn_ln, st.proj_attn_out, MoEConfig.rms_norm_eps, 1.0);
    for (0..MoEConfig.embed_dim) |i| {
        st.local_x[i] = x_in[i] + st.proj_attn_out[i];
    }

    // 5a. Shared Dense MLP branch.
    runCpuSharedMlpBranch(pool, w, st.local_x, st);

    // 5b. Sparse Top-8 MoE branch.
    const r_scale_factor: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(MoEConfig.embed_dim)));
    cpuRmsNorm(st.local_x, null, st.norm_x, MoEConfig.rms_norm_eps, r_scale_factor);
    for (0..MoEConfig.embed_dim) |j| {
        st.scaled_norm_x[j] = st.norm_x[j] * router_scale[j];
    }
    cpuQ4GemvParallel(pool, w.hostU32(LayerOffsets.w_router_packed, @as(usize, MoEConfig.num_experts) * (MoEConfig.embed_dim / 8)).ptr, w.hostF32(LayerOffsets.w_router_scales, @as(usize, MoEConfig.num_experts) * (MoEConfig.embed_dim / 32)).ptr, st.scaled_norm_x, st.router_logits, MoEConfig.num_experts, MoEConfig.embed_dim);
    cpuRouterTopK(st.router_logits, per_exp_scale, st.router_probs, &st.top_idx, &st.top_weights, MoEConfig.router_prune_thresh, MoEConfig.softmax_eps);

    cpuRmsNorm(st.local_x, pre_ffn_ln2, st.moe_in, MoEConfig.rms_norm_eps, 1.0);
    var exp_ctx: MoeExpertJobCtx = .{ .weights = w, .st = st };
    pool.parallelRun(&exp_ctx, moeExpertWorker);

    @memset(st.moe_out, 0.0);
    for (0..MoEConfig.top_k_experts) |slot| {
        const w_e = st.top_weights[slot];
        if (w_e == 0.0) continue;
        const down_out = st.exp_down[slot * MoEConfig.embed_dim ..][0..MoEConfig.embed_dim];
        for (0..MoEConfig.embed_dim) |j| {
            st.moe_out[j] += down_out[j] * w_e;
        }
    }
    cpuRmsNorm(st.moe_out, post_ffn_ln2, st.moe_out_norm, MoEConfig.rms_norm_eps, 1.0);

    // 6. Combine branches + post-FFN norm + residual add + `layer_scalar`.
    for (0..MoEConfig.embed_dim) |i| {
        st.combined_ffn[i] = st.shared_h1_norm[i] + st.moe_out_norm[i];
    }
    cpuRmsNorm(st.combined_ffn, post_ffn_ln, st.ffn_out, MoEConfig.rms_norm_eps, 1.0);
    for (0..MoEConfig.embed_dim) |i| {
        out[i] = (st.local_x[i] + st.ffn_out[i]) * layer_scalar;
    }
}

/// Coherent UMA activation slab for GPU & Hybrid execution.
pub const GpuActivations = struct {
    arena: GpuArena,
    max_seq_len: u32,
    x_in: gpu.ArenaSlice(f32),
    norm_x: gpu.ArenaSlice(f32),
    q: gpu.ArenaSlice(f32),
    k: gpu.ArenaSlice(f32),
    v: gpu.ArenaSlice(f32),
    k_cache: gpu.ArenaSlice(f32),
    v_cache: gpu.ArenaSlice(f32),
    attn_out: gpu.ArenaSlice(f32),
    proj_attn_out: gpu.ArenaSlice(f32),
    local_x: gpu.ArenaSlice(f32),
    shared_in: gpu.ArenaSlice(f32),
    shared_h1: gpu.ArenaSlice(f32),
    shared_h2: gpu.ArenaSlice(f32),
    shared_act: gpu.ArenaSlice(f32),
    shared_mlp_out: gpu.ArenaSlice(f32),
    shared_h1_norm: gpu.ArenaSlice(f32),
    router_in: gpu.ArenaSlice(f32),
    router_logits: gpu.ArenaSlice(f32),
    top_idx: gpu.ArenaSlice(u32),
    top_weights: gpu.ArenaSlice(f32),
    moe_in: gpu.ArenaSlice(f32),
    exp_act: gpu.ArenaSlice(f32),
    moe_out: gpu.ArenaSlice(f32),
    moe_out_norm: gpu.ArenaSlice(f32),
    combined_ffn: gpu.ArenaSlice(f32),
    ffn_out: gpu.ArenaSlice(f32),
    out: gpu.ArenaSlice(f32),

    pub fn init(dev: *Device, max_seq_len: u32) !GpuActivations {
        return initOpts(dev, max_seq_len, false);
    }

    pub fn initOpts(dev: *Device, max_seq_len: u32, host_cached: bool) !GpuActivations {
        // Match `gemma4_attn_decode.zig`'s shared-memory score table cap (1024).
        if (max_seq_len == 0 or max_seq_len > MoEConfig.max_seq_len) return error.InvalidMaxSeqLen;
        const kv_elems: usize = @as(usize, max_seq_len) * MoEConfig.kv_dim;
        // Generous single coherent slab; zero per-tensor Vulkan allocations.
        const slab_bytes: usize = kv_elems * 2 * @sizeOf(f32) + 2 * 1024 * 1024;
        var arena = try GpuArena.initAlloc(dev, slab_bytes, 64, .{
            .storage = true,
            .transfer_src = true,
            .transfer_dst = true,
            .host_visible = true,
            .host_coherent = true,
            .device_local = true,
            .host_cached = host_cached,
        });
        errdefer arena.deinit(dev);

        const k_cache = try arena.allocAligned(f32, kv_elems, 16);
        const v_cache = try arena.allocAligned(f32, kv_elems, 16);
        @memset(k_cache.host, 0.0);
        @memset(v_cache.host, 0.0);

        return .{
            .arena = arena,
            .max_seq_len = max_seq_len,
            .x_in = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .norm_x = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .q = try arena.allocAligned(f32, MoEConfig.q_dim, 16),
            .k = try arena.allocAligned(f32, MoEConfig.kv_dim, 16),
            .v = try arena.allocAligned(f32, MoEConfig.kv_dim, 16),
            .k_cache = k_cache,
            .v_cache = v_cache,
            .attn_out = try arena.allocAligned(f32, MoEConfig.q_dim, 16),
            .proj_attn_out = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .local_x = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .shared_in = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .shared_h1 = try arena.allocAligned(f32, MoEConfig.standard_mlp_dim, 16),
            .shared_h2 = try arena.allocAligned(f32, MoEConfig.standard_mlp_dim, 16),
            .shared_act = try arena.allocAligned(f32, MoEConfig.standard_mlp_dim, 16),
            .shared_mlp_out = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .shared_h1_norm = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .router_in = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .router_logits = try arena.allocAligned(f32, MoEConfig.num_experts, 16),
            .top_idx = try arena.allocAligned(u32, MoEConfig.top_k_experts, 16),
            .top_weights = try arena.allocAligned(f32, MoEConfig.top_k_experts, 16),
            .moe_in = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .exp_act = try arena.allocAligned(f32, @as(usize, MoEConfig.top_k_experts) * MoEConfig.expert_mlp_dim, 16),
            .moe_out = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .moe_out_norm = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .combined_ffn = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .ffn_out = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .out = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
        };
    }

    pub fn deinit(self: *GpuActivations, dev: *Device) void {
        self.arena.deinit(dev);
    }
};

fn recordAttentionBlock(
    cmd: *CmdBuf,
    p: *const GpuPipelines,
    w: *const LayerWeights,
    a: *const GpuActivations,
    pos: u32,
) !void {
    const inv_theta_log: f32 = -@log(MoEConfig.rope_theta) / @as(f32, @floatFromInt(MoEConfig.rotary_pairs));

    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), Gemma4RmsNormPush{
        .x_ptr = a.x_in.ptr,
        .w_ptr = w.devF32(LayerOffsets.input_layernorm),
        .out_ptr = a.norm_x.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(ceilDiv(MoEConfig.q_dim, 8)), Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(LayerOffsets.wq_packed),
        .scales_ptr = w.devF32(LayerOffsets.wq_scales),
        .x_ptr = a.norm_x.ptr,
        .out_ptr = a.q.ptr,
        .rows = MoEConfig.q_dim,
        .cols = MoEConfig.embed_dim,
    });
    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(ceilDiv(MoEConfig.kv_dim, 8)), Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(LayerOffsets.wk_packed),
        .scales_ptr = w.devF32(LayerOffsets.wk_scales),
        .x_ptr = a.norm_x.ptr,
        .out_ptr = a.k.ptr,
        .rows = MoEConfig.kv_dim,
        .cols = MoEConfig.embed_dim,
    });
    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(ceilDiv(MoEConfig.kv_dim, 8)), Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(LayerOffsets.wv_packed),
        .scales_ptr = w.devF32(LayerOffsets.wv_scales),
        .x_ptr = a.norm_x.ptr,
        .out_ptr = a.v.ptr,
        .rows = MoEConfig.kv_dim,
        .cols = MoEConfig.embed_dim,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.rope_qknorm, DispatchDims.linear(MoEConfig.heads + MoEConfig.kv_heads * 2), Gemma4RopeQkNormPush{
        .q_ptr = a.q.ptr,
        .k_ptr = a.k.ptr,
        .v_ptr = a.v.ptr,
        .q_norm_ptr = w.devF32(LayerOffsets.q_norm),
        .k_norm_ptr = w.devF32(LayerOffsets.k_norm),
        .k_cache_ptr = a.k_cache.ptr,
        .v_cache_ptr = a.v_cache.ptr,
        .n_q_heads = MoEConfig.heads,
        .n_kv_heads = MoEConfig.kv_heads,
        .head_dim = MoEConfig.head_dim,
        .rotary_pairs = MoEConfig.rotary_pairs,
        .pos = pos,
        .eps = MoEConfig.rms_norm_eps,
        .inv_theta_log = inv_theta_log,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.attn_decode, DispatchDims.linear(MoEConfig.heads), Gemma4AttnDecodePush{
        .q_ptr = a.q.ptr,
        .k_cache_ptr = a.k_cache.ptr,
        .v_cache_ptr = a.v_cache.ptr,
        .out_ptr = a.attn_out.ptr,
        .n_heads = MoEConfig.heads,
        .n_kv_heads = MoEConfig.kv_heads,
        .head_dim = MoEConfig.head_dim,
        .seq_len = pos + 1,
        .scale = MoEConfig.attn_scale,
        .softmax_eps = MoEConfig.softmax_eps,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(ceilDiv(MoEConfig.embed_dim, 8)), Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(LayerOffsets.wo_packed),
        .scales_ptr = w.devF32(LayerOffsets.wo_scales),
        .x_ptr = a.attn_out.ptr,
        .out_ptr = a.proj_attn_out.ptr,
        .rows = MoEConfig.embed_dim,
        .cols = MoEConfig.q_dim,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), Gemma4RmsNormPush{
        .x_ptr = a.proj_attn_out.ptr,
        .w_ptr = w.devF32(LayerOffsets.post_attention_layernorm),
        .out_ptr = a.proj_attn_out.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.residual_scale, DispatchDims.linear(ceilDiv(MoEConfig.embed_dim, 64)), Gemma4ResidualScalePush{
        .a_ptr = a.x_in.ptr,
        .b_ptr = a.proj_attn_out.ptr,
        .scalar_ptr = w.devF32(LayerOffsets.layer_scalar),
        .out_ptr = a.local_x.ptr,
        .n = MoEConfig.embed_dim,
        .use_scalar = 0,
    });
}

fn recordMoeBranch(
    cmd: *CmdBuf,
    p: *const GpuPipelines,
    w: *const LayerWeights,
    a: *const GpuActivations,
) !void {
    const r_scale_factor: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(MoEConfig.embed_dim)));

    // Fuses `rms_norm_noscale(local_x) * router_scale * (1 / sqrt(2816))` into one dispatch.
    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), Gemma4RmsNormPush{
        .x_ptr = a.local_x.ptr,
        .w_ptr = w.devF32(LayerOffsets.router_scale),
        .out_ptr = a.router_in.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = r_scale_factor,
    });
    // Independent pre-MoE input norm runs concurrently with router prep.
    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), Gemma4RmsNormPush{
        .x_ptr = a.local_x.ptr,
        .w_ptr = w.devF32(LayerOffsets.pre_feedforward_layernorm_2),
        .out_ptr = a.moe_in.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(ceilDiv(MoEConfig.num_experts, 8)), Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(LayerOffsets.w_router_packed),
        .scales_ptr = w.devF32(LayerOffsets.w_router_scales),
        .x_ptr = a.router_in.ptr,
        .out_ptr = a.router_logits.ptr,
        .rows = MoEConfig.num_experts,
        .cols = MoEConfig.embed_dim,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.router_top8, DispatchDims.linear(1), Gemma4RouterPush{
        .logits_ptr = a.router_logits.ptr,
        .per_expert_scale_ptr = w.devF32(LayerOffsets.router_per_expert_scale),
        .top_idx_ptr = a.top_idx.ptr,
        .top_weights_ptr = a.top_weights.ptr,
        .num_experts = MoEConfig.num_experts,
        .top_k = MoEConfig.top_k_experts,
        .prune_thresh = MoEConfig.router_prune_thresh,
        .softmax_eps = MoEConfig.softmax_eps,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(
        p.moe_gate_up,
        DispatchDims.init(ceilDiv(MoEConfig.expert_mlp_dim, 4), MoEConfig.top_k_experts, 1),
        MoeGateUpPush{
            .packed_ptr = w.devU32(LayerOffsets.experts_gate_up_packed),
            .scales_ptr = w.devF32(LayerOffsets.experts_gate_up_scales),
            .x_ptr = a.moe_in.ptr,
            .top_idx_ptr = a.top_idx.ptr,
            .top_weights_ptr = a.top_weights.ptr,
            .act_out_ptr = a.exp_act.ptr,
            .expert_mlp_dim = MoEConfig.expert_mlp_dim,
            .embed_dim = MoEConfig.embed_dim,
            .top_k = MoEConfig.top_k_experts,
            .num_experts = MoEConfig.num_experts,
        },
    );
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.moe_down_sum, DispatchDims.linear(ceilDiv(MoEConfig.embed_dim, 8)), MoeDownSumPush{
        .packed_ptr = w.devU32(LayerOffsets.experts_down_packed),
        .scales_ptr = w.devF32(LayerOffsets.experts_down_scales),
        .act_ptr = a.exp_act.ptr,
        .top_idx_ptr = a.top_idx.ptr,
        .top_weights_ptr = a.top_weights.ptr,
        .out_ptr = a.moe_out.ptr,
        .embed_dim = MoEConfig.embed_dim,
        .expert_mlp_dim = MoEConfig.expert_mlp_dim,
        .top_k = MoEConfig.top_k_experts,
        .num_experts = MoEConfig.num_experts,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), Gemma4RmsNormPush{
        .x_ptr = a.moe_out.ptr,
        .w_ptr = w.devF32(LayerOffsets.post_feedforward_layernorm_2),
        .out_ptr = a.moe_out_norm.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
}

fn recordSharedMlpBranch(
    cmd: *CmdBuf,
    p: *const GpuPipelines,
    w: *const LayerWeights,
    a: *const GpuActivations,
) !void {
    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), Gemma4RmsNormPush{
        .x_ptr = a.local_x.ptr,
        .w_ptr = w.devF32(LayerOffsets.pre_feedforward_layernorm),
        .out_ptr = a.shared_in.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(ceilDiv(MoEConfig.standard_mlp_dim, 8)), Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(LayerOffsets.w_gate_packed),
        .scales_ptr = w.devF32(LayerOffsets.w_gate_scales),
        .x_ptr = a.shared_in.ptr,
        .out_ptr = a.shared_h1.ptr,
        .rows = MoEConfig.standard_mlp_dim,
        .cols = MoEConfig.embed_dim,
    });
    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(ceilDiv(MoEConfig.standard_mlp_dim, 8)), Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(LayerOffsets.w_up_packed),
        .scales_ptr = w.devF32(LayerOffsets.w_up_scales),
        .x_ptr = a.shared_in.ptr,
        .out_ptr = a.shared_h2.ptr,
        .rows = MoEConfig.standard_mlp_dim,
        .cols = MoEConfig.embed_dim,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.geglu, DispatchDims.linear(ceilDiv(MoEConfig.standard_mlp_dim, 64)), Gemma4GeGluPush{
        .gate_ptr = a.shared_h1.ptr,
        .up_ptr = a.shared_h2.ptr,
        .out_ptr = a.shared_act.ptr,
        .n = MoEConfig.standard_mlp_dim,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(ceilDiv(MoEConfig.embed_dim, 8)), Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(LayerOffsets.w_down_packed),
        .scales_ptr = w.devF32(LayerOffsets.w_down_scales),
        .x_ptr = a.shared_act.ptr,
        .out_ptr = a.shared_mlp_out.ptr,
        .rows = MoEConfig.embed_dim,
        .cols = MoEConfig.standard_mlp_dim,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), Gemma4RmsNormPush{
        .x_ptr = a.shared_mlp_out.ptr,
        .w_ptr = w.devF32(LayerOffsets.post_feedforward_layernorm_1),
        .out_ptr = a.shared_h1_norm.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
}

/// Pure GPU forward pass recorded into ONE chained `CmdBuf` (zero mid-layer CPU sync).
pub fn runGpuLayer0(
    dev: *Device,
    p: *const GpuPipelines,
    w: *const LayerWeights,
    a: *const GpuActivations,
    pos: u32,
) !void {
    if (pos >= a.max_seq_len or pos >= MoEConfig.max_seq_len) return error.PosOutOfBounds;
    var cmd = try dev.beginCmd();
    errdefer cmd.deinit(dev);

    // Ensure prior host `x_in` writes and prior-submission KV-cache writes are visible.
    try cmd.barrier(.all);
    try recordAttentionBlock(&cmd, p, w, a, pos);
    try cmd.barrier(.compute_to_compute);

    // Record both independent feedforward branches into one submission.
    try recordSharedMlpBranch(&cmd, p, w, a);
    try recordMoeBranch(&cmd, p, w, a);
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.residual_scale, DispatchDims.linear(ceilDiv(MoEConfig.embed_dim, 64)), Gemma4ResidualScalePush{
        .a_ptr = a.shared_h1_norm.ptr,
        .b_ptr = a.moe_out_norm.ptr,
        .scalar_ptr = w.devF32(LayerOffsets.layer_scalar),
        .out_ptr = a.combined_ffn.ptr,
        .n = MoEConfig.embed_dim,
        .use_scalar = 0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), Gemma4RmsNormPush{
        .x_ptr = a.combined_ffn.ptr,
        .w_ptr = w.devF32(LayerOffsets.post_feedforward_layernorm),
        .out_ptr = a.ffn_out.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.residual_scale, DispatchDims.linear(ceilDiv(MoEConfig.embed_dim, 64)), Gemma4ResidualScalePush{
        .a_ptr = a.local_x.ptr,
        .b_ptr = a.ffn_out.ptr,
        .scalar_ptr = w.devF32(LayerOffsets.layer_scalar),
        .out_ptr = a.out.ptr,
        .n = MoEConfig.embed_dim,
        .use_scalar = 1,
    });
    try dev.endCmd(&cmd);
    const ticket = try dev.submit(&cmd);
    try dev.awaitTimeline(ticket);
}

pub const HybridTiming = struct {
    attn_ms: f64,
    cpu_shared_mlp_ms: f64,
    overlap_wall_ms: f64,
    combine_ms: f64,
    total_ms: f64,
};

/// Concurrent Hybrid CPU+GPU forward pass over the SAME zero-copy UMA buffers:
/// GPU executes attention first, then submits Sparse Top-8 MoE non-blocking while
/// the CPU pool concurrently computes the Shared Dense MLP from `local_x` and `w.buf`.
pub fn runHybridLayer0(
    dev: *Device,
    pool: *CpuPool,
    p: *const GpuPipelines,
    w: *const LayerWeights,
    a: *const GpuActivations,
    cpu_st: *CpuState,
    pos: u32,
) !HybridTiming {
    if (pos >= a.max_seq_len or pos >= MoEConfig.max_seq_len) return error.PosOutOfBounds;
    const t_start = nowNs();

    var attn_cmd = try dev.beginCmd();
    errdefer attn_cmd.deinit(dev);
    try attn_cmd.barrier(.all);
    try recordAttentionBlock(&attn_cmd, p, w, a, pos);
    try attn_cmd.barrier(.compute_to_host);
    try dev.endCmd(&attn_cmd);
    try dev.awaitTimeline(try dev.submit(&attn_cmd));
    const t_attn = nowNs();

    // Submit the heavy Sparse Top-8 MoE branch asynchronously (non-blocking!).
    // `.compute_to_compute` makes `attn_cmd`'s `local_x` writes visible to GPU shader
    // reads in `moe_cmd` per Vulkan submission order (`.compute_to_host` covers CPU only).
    var moe_cmd = try dev.beginCmd();
    errdefer moe_cmd.deinit(dev);
    try moe_cmd.barrier(.compute_to_compute);
    try recordMoeBranch(&moe_cmd, p, w, a);
    try moe_cmd.barrier(.compute_to_host);
    try dev.endCmd(&moe_cmd);
    const moe_ticket = try dev.submit(&moe_cmd);

    // Concurrently execute Shared Dense MLP on CPU straight over coherent UMA `local_x` & weights.
    const t_mlp0 = nowNs();
    runCpuSharedMlpBranch(pool, w, a.local_x.host, cpu_st);
    const t_mlp1 = nowNs();

    // Join the GPU MoE branch and combine on CPU (~5 us for 2816 floats).
    try dev.awaitTimeline(moe_ticket);
    const t_join = nowNs();

    const post_ffn_ln = w.hostF32(LayerOffsets.post_feedforward_layernorm, MoEConfig.embed_dim);
    const layer_scalar = w.hostF32(LayerOffsets.layer_scalar, 1)[0];
    for (0..MoEConfig.embed_dim) |i| {
        cpu_st.combined_ffn[i] = cpu_st.shared_h1_norm[i] + a.moe_out_norm.host[i];
    }
    cpuRmsNorm(cpu_st.combined_ffn, post_ffn_ln, cpu_st.ffn_out, MoEConfig.rms_norm_eps, 1.0);
    for (0..MoEConfig.embed_dim) |i| {
        a.out.host[i] = (a.local_x.host[i] + cpu_st.ffn_out[i]) * layer_scalar;
    }
    const t_end = nowNs();

    return .{
        .attn_ms = @as(f64, @floatFromInt(t_attn - t_start)) / 1_000_000.0,
        .cpu_shared_mlp_ms = @as(f64, @floatFromInt(t_mlp1 - t_mlp0)) / 1_000_000.0,
        .overlap_wall_ms = @as(f64, @floatFromInt(t_join - t_mlp0)) / 1_000_000.0,
        .combine_ms = @as(f64, @floatFromInt(t_end - t_join)) / 1_000_000.0,
        .total_ms = @as(f64, @floatFromInt(t_end - t_start)) / 1_000_000.0,
    };
}

pub const ParityStats = struct {
    max_abs_err: f32,
    cos_sim: f64,
};

pub fn computeParity(got: []const f32, ref: []const f32) ParityStats {
    var max_err: f32 = 0.0;
    var dot: f64 = 0.0;
    var norm_g: f64 = 0.0;
    var norm_r: f64 = 0.0;
    for (got, ref) |gv, rv| {
        const err = @abs(gv - rv);
        if (err > max_err) max_err = err;
        const gf: f64 = gv;
        const rf: f64 = rv;
        dot += gf * rf;
        norm_g += gf * gf;
        norm_r += rf * rf;
    }
    const denom = @sqrt(norm_g * norm_r);
    return .{
        .max_abs_err = max_err,
        .cos_sim = if (denom > 0.0) dot / denom else 0.0,
    };
}

/// Computes exact Q4_0 DRAM bytes read for one sliding Layer 0 pass given `active_experts`.
pub fn activeDramBytes(active_experts: usize, seq_len: u32) usize {
    const attn_elems: usize =
        @as(usize, MoEConfig.q_dim) * MoEConfig.embed_dim +
        @as(usize, MoEConfig.kv_dim) * MoEConfig.embed_dim * 2 +
        @as(usize, MoEConfig.embed_dim) * MoEConfig.q_dim;
    const shared_elems: usize =
        @as(usize, MoEConfig.standard_mlp_dim) * MoEConfig.embed_dim * 3;
    const router_elems: usize = @as(usize, MoEConfig.num_experts) * MoEConfig.embed_dim;
    const expert_elems: usize = active_experts * @as(usize, MoEConfig.expert_mlp_dim) * MoEConfig.embed_dim * 3;
    const total_elems = attn_elems + shared_elems + router_elems + expert_elems;
    // Layer 0 uses 16B packed + 4B f32 scale per 32 weights = 20B / 32 weights (5.0 bpw).
    const q4_bytes = (total_elems / 32) * 20;
    const kv_bytes = 2 * @as(usize, seq_len) * MoEConfig.kv_dim * @sizeOf(f32);
    return q4_bytes + kv_bytes;
}

pub fn countActiveExperts(weights: []const f32) usize {
    var active: usize = 0;
    for (weights) |v| {
        if (v != 0.0) active += 1;
    }
    return active;
}

fn runSuiteForMemoryMode(
    gpa: std.mem.Allocator,
    io: std.Io,
    dev: *Device,
    pipes: *const GpuPipelines,
    pool: *CpuPool,
    embeds: []const []f32,
    tokens: []const u32,
    label: []const u8,
    host_cached: bool,
) !void {
    const t_load0 = nowNs();
    var weights = try loadLayer0ZeroCopyOpts(dev, io, default_weights_path, host_cached);
    defer weights.deinit(dev);
    const load_ms = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1_000_000.0;
    std.debug.print("\n=== {s} ===\n", .{label});
    std.debug.print("[Zero-Copy UMA Load] {d:.2} MiB @ bda=0x{x} host=0x{x} in {d:.1} ms (0 extra copies)\n", .{
        @as(f64, @floatFromInt(weights.buf.byteSize())) / (1024.0 * 1024.0),
        weights.buf.devicePtr().addr,
        @intFromPtr(weights.buf.mappedSlice().ptr),
        load_ms,
    });

    var cpu_st = try CpuState.init(gpa, 16);
    defer cpu_st.deinit();
    var gpu_act = try GpuActivations.initOpts(dev, 16, host_cached);
    defer gpu_act.deinit(dev);
    var hyb_act = try GpuActivations.initOpts(dev, 16, host_cached);
    defer hyb_act.deinit(dev);

    const cpu_out = try gpa.alloc(f32, MoEConfig.embed_dim);
    defer gpa.free(cpu_out);

    std.debug.print("[Numerical Parity: pos=0..3 (tokens 2, 100, 105, 200)]\n", .{});
    for (tokens, 0..) |tok, pos_usize| {
        const pos: u32 = @intCast(pos_usize);
        @memcpy(gpu_act.x_in.host, embeds[pos_usize]);
        @memcpy(hyb_act.x_in.host, embeds[pos_usize]);

        runCpuLayer0(pool, &weights, &cpu_st, embeds[pos_usize], pos, cpu_out);
        var cpu_top_idx: [MoEConfig.top_k_experts]u32 = undefined;
        @memcpy(&cpu_top_idx, &cpu_st.top_idx);
        try runGpuLayer0(dev, pipes, &weights, &gpu_act, pos);
        _ = try runHybridLayer0(dev, pool, pipes, &weights, &hyb_act, &cpu_st, pos);

        if (pos == 0 or pos == 3) {
            const gpu_stats = computeParity(gpu_act.out.host, cpu_out);
            const hyb_stats = computeParity(hyb_act.out.host, cpu_out);
            const gpu_vs_hyb = computeParity(hyb_act.out.host, gpu_act.out.host);
            const kv_off = pos_usize * MoEConfig.kv_dim;
            const k_stats = computeParity(gpu_act.k_cache.host[kv_off .. kv_off + MoEConfig.kv_dim], cpu_st.k_cache[kv_off .. kv_off + MoEConfig.kv_dim]);
            const v_stats = computeParity(gpu_act.v_cache.host[kv_off .. kv_off + MoEConfig.kv_dim], cpu_st.v_cache[kv_off .. kv_off + MoEConfig.kv_dim]);
            const top_match = std.mem.eql(u32, &cpu_top_idx, gpu_act.top_idx.host) and std.mem.eql(u32, &cpu_top_idx, hyb_act.top_idx.host);
            std.debug.print("  pos={d} tok={d:3} | GPU vs CPU: max_err={e:.2} cos={d:.8} | Hybrid vs CPU: max_err={e:.2} cos={d:.8} | Hyb vs GPU: cos={d:.8} | K_err={e:.2} V_err={e:.2} | top8_match={}\n", .{
                pos,
                tok,
                gpu_stats.max_abs_err,
                gpu_stats.cos_sim,
                hyb_stats.max_abs_err,
                hyb_stats.cos_sim,
                gpu_vs_hyb.cos_sim,
                k_stats.max_abs_err,
                v_stats.max_abs_err,
                top_match,
            });
            std.debug.print("    top-8 IDs={any} weights_nonzero={d}/8\n", .{
                gpu_act.top_idx.host[0..MoEConfig.top_k_experts],
                countActiveExperts(gpu_act.top_weights.host),
            });
        }
    }

    const bench_pos: u32 = 3;
    const iters: usize = if (host_cached) 40 else 15;
    @memcpy(gpu_act.x_in.host, embeds[bench_pos]);
    @memcpy(hyb_act.x_in.host, embeds[bench_pos]);

    // Warmup
    runCpuLayer0(pool, &weights, &cpu_st, embeds[bench_pos], bench_pos, cpu_out);
    try runGpuLayer0(dev, pipes, &weights, &gpu_act, bench_pos);
    _ = try runHybridLayer0(dev, pool, pipes, &weights, &hyb_act, &cpu_st, bench_pos);

    const active_exp = countActiveExperts(gpu_act.top_weights.host);
    const dram_bytes: f64 = @floatFromInt(activeDramBytes(active_exp, bench_pos + 1));

    const t_cpu0 = nowNs();
    for (0..iters) |_| {
        runCpuLayer0(pool, &weights, &cpu_st, embeds[bench_pos], bench_pos, cpu_out);
    }
    const cpu_ms = (@as(f64, @floatFromInt(nowNs() - t_cpu0)) / @as(f64, @floatFromInt(iters))) / 1_000_000.0;

    const t_gpu0 = nowNs();
    for (0..iters) |_| {
        try runGpuLayer0(dev, pipes, &weights, &gpu_act, bench_pos);
    }
    const gpu_ms = (@as(f64, @floatFromInt(nowNs() - t_gpu0)) / @as(f64, @floatFromInt(iters))) / 1_000_000.0;

    var hyb_sum: HybridTiming = .{ .attn_ms = 0, .cpu_shared_mlp_ms = 0, .overlap_wall_ms = 0, .combine_ms = 0, .total_ms = 0 };
    for (0..iters) |_| {
        const ht = try runHybridLayer0(dev, pool, pipes, &weights, &hyb_act, &cpu_st, bench_pos);
        hyb_sum.attn_ms += ht.attn_ms;
        hyb_sum.cpu_shared_mlp_ms += ht.cpu_shared_mlp_ms;
        hyb_sum.overlap_wall_ms += ht.overlap_wall_ms;
        hyb_sum.combine_ms += ht.combine_ms;
        hyb_sum.total_ms += ht.total_ms;
    }
    const inv_iters = 1.0 / @as(f64, @floatFromInt(iters));
    const hyb_ms = hyb_sum.total_ms * inv_iters;

    const t_attn0 = nowNs();
    for (0..iters) |_| {
        var cmd = try dev.beginCmd();
        errdefer cmd.deinit(dev);
        try recordAttentionBlock(&cmd, pipes, &weights, &gpu_act, bench_pos);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
    }
    const gpu_attn_ms = (@as(f64, @floatFromInt(nowNs() - t_attn0)) / @as(f64, @floatFromInt(iters))) / 1_000_000.0;

    const t_moe0 = nowNs();
    for (0..iters) |_| {
        var cmd = try dev.beginCmd();
        errdefer cmd.deinit(dev);
        try recordMoeBranch(&cmd, pipes, &weights, &gpu_act);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
    }
    const gpu_moe_ms = (@as(f64, @floatFromInt(nowNs() - t_moe0)) / @as(f64, @floatFromInt(iters))) / 1_000_000.0;

    const t_smlp0 = nowNs();
    for (0..iters) |_| {
        var cmd = try dev.beginCmd();
        errdefer cmd.deinit(dev);
        try recordSharedMlpBranch(&cmd, pipes, &weights, &gpu_act);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
    }
    const gpu_smlp_ms = (@as(f64, @floatFromInt(nowNs() - t_smlp0)) / @as(f64, @floatFromInt(iters))) / 1_000_000.0;

    std.debug.print("[Benchmark: pos=3, seq_len=4, active_experts={d}/8, active_dram={d:.2} MiB, iters={d}, cpu_threads={d}]\n", .{
        active_exp,
        dram_bytes / (1024.0 * 1024.0),
        iters,
        pool.total_workers,
    });
    std.debug.print("  Pure CPU (UMA mapped)  : {d:7.3} ms/layer | {d:6.2} GB/s | proj 30L = {d:5.2} tok/s\n", .{
        cpu_ms,
        dram_bytes / (cpu_ms * 1e6),
        1000.0 / (cpu_ms * 30.0),
    });
    std.debug.print("  Pure GPU (AMD RADV)    : {d:7.3} ms/layer | {d:6.2} GB/s | proj 30L = {d:5.2} tok/s\n", .{
        gpu_ms,
        dram_bytes / (gpu_ms * 1e6),
        1000.0 / (gpu_ms * 30.0),
    });
    std.debug.print("  Hybrid CPU+GPU (UMA)   : {d:7.3} ms/layer | {d:6.2} GB/s | proj 30L = {d:5.2} tok/s\n", .{
        hyb_ms,
        dram_bytes / (hyb_ms * 1e6),
        1000.0 / (hyb_ms * 30.0),
    });
    std.debug.print("    Breakdown: attn={d:.3}ms (solo={d:.3}ms) | overlap_wall={d:.3}ms (cpu_smlp={d:.3}ms vs gpu_moe={d:.3}ms, gpu_smlp={d:.3}ms) | combine={d:.3}ms\n", .{
        hyb_sum.attn_ms * inv_iters,
        gpu_attn_ms,
        hyb_sum.overlap_wall_ms * inv_iters,
        hyb_sum.cpu_shared_mlp_ms * inv_iters,
        gpu_moe_ms,
        gpu_smlp_ms,
        hyb_sum.combine_ms * inv_iters,
    });
}

pub fn main(init: std.process.Init) !void {
    if (builtin.os.tag != .linux) return error.UnsupportedOs;
    const gpa = init.gpa;
    const io = init.io;

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();
    const info = dev.deviceInfo();

    std.debug.print("=================================================================\n", .{});
    std.debug.print("  Gemma-4 26B-A4B MoE Layer 0 — Zero-Copy UMA 3-Mode Benchmark\n", .{});
    std.debug.print("  Device: {s} (Vulkan {d}.{d}.{d})\n", .{
        info.name(),
        info.api_version >> 22,
        (info.api_version >> 12) & 0x3ff,
        info.api_version & 0xfff,
    });
    std.debug.print("=================================================================\n", .{});

    var compile_infos: [kernel_names.len]KernelCompileInfo = undefined;
    var pipes = try GpuPipelines.compileAndCreate(gpa, io, &dev, default_kernel_dir, default_spv_out_dir, &compile_infos);
    defer {
        for (&compile_infos) |*c| c.deinit(gpa);
        pipes.deinit(&dev);
    }

    std.debug.print("\n[ZestSSA -> SPIR-V 1.6 Zero-LLVM Kernels]\n", .{});
    for (&compile_infos) |*c| {
        std.debug.print("  {s:26} | {d:5} words ({d:5} B) | {d:6.1} ms\n", .{
            c.name,
            c.words.len,
            c.words.len * 4,
            c.compile_ms,
        });
    }

    var pool: CpuPool = undefined;
    try pool.init(MoEConfig.max_cpu_threads);
    defer pool.deinit();

    const tokens = [_]u32{ 2, 100, 105, 200 };
    var embeds: [tokens.len][]f32 = undefined;
    var embed_count: usize = 0;
    defer for (0..embed_count) |i| gpa.free(embeds[i]);
    for (tokens, 0..) |tok, i| {
        embeds[i] = try gpa.alloc(f32, MoEConfig.embed_dim);
        embed_count += 1;
        try loadTokenEmbedding(io, default_embed_path, tok, embeds[i]);
    }

    try runSuiteForMemoryMode(
        gpa,
        io,
        &dev,
        &pipes,
        &pool,
        &embeds,
        &tokens,
        "Mode A: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (RADV memoryTypes[3], WC CPU reads)",
        false,
    );
    try runSuiteForMemoryMode(
        gpa,
        io,
        &dev,
        &pipes,
        &pool,
        &embeds,
        &tokens,
        "Mode B: HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (RADV memoryTypes[5], cached GTT UMA)",
        true,
    );
}
