//! TDD unit & live-GPU parity test suite for Zest's cross-backend Qwen3 inference engine.
//!
//! Covers:
//! 1. `ZQW3` v1 header parsing, validation, and adversarial rejection (magic, version,
//!    alignment, truncation, `q_dim != hidden_size` config invariants for 0.6B and 4B).
//! 2. IEEE-754 FP32 -> FP16 bit conversion exactness matching `qwen3_f32_to_f16.zest`.
//! 3. NeoX half-split RoPE table math vs exact `f64` scalar formula (`theta = 1e6`).
//! 4. `std.zest.gpu.graph.Graph` static scratch arena planning + `verifyArenaPlan()`
//!    for both Qwen3-0.6B and Qwen3-4B at `T=1` and `T=512`.
//! 5. End-to-end synthetic 2-layer Qwen3 (`q_dim = 256 != hidden = 128`) CPU reference
//!    vs live GPU (`/dev/kfd` on AMD Vega 8 or CUDA on NVIDIA) prefill + decode + logits parity.

const std = @import("std");
const testing = std.testing;
const qwen3 = @import("qwen3_run");

fn makeValidHeader(
    vocab: u32,
    hidden: u32,
    inter: u32,
    layers: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    tie: u32,
) qwen3.Zqw3Header {
    var hdr: qwen3.Zqw3Header = .{
        .magic = qwen3.zqw3_magic,
        .version = qwen3.zqw3_version,
        .vocab_size = vocab,
        .hidden_size = hidden,
        .intermediate_size = inter,
        .num_hidden_layers = layers,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .tie_word_embeddings = tie,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 40960,
        .bos_token_id = 151643,
        .eos_token_id = 151645,
        .reserved_u32 = 0,
        .embed_off = 0,
        .layers_off = 0,
        .layer_stride = 0,
        .final_norm_off = 0,
        .lm_head_off = 0,
        .total_bytes = 0,
        .reserved_u64 = .{ 0, 0 },
    };
    const rel = qwen3.LayerRelOffsets.compute(hdr);
    const embed_bytes = @as(u64, vocab) * @as(u64, hidden) * 2;
    hdr.embed_off = qwen3.alignUpU64(@sizeOf(qwen3.Zqw3Header), qwen3.tensor_align);
    hdr.layers_off = qwen3.alignUpU64(hdr.embed_off + embed_bytes, qwen3.tensor_align);
    hdr.layer_stride = rel.stride;
    hdr.final_norm_off = qwen3.alignUpU64(hdr.layers_off + @as(u64, layers) * rel.stride, qwen3.tensor_align);
    if (tie != 0) {
        hdr.lm_head_off = hdr.embed_off;
        hdr.total_bytes = qwen3.alignUpU64(hdr.final_norm_off + @as(u64, hidden) * 4, qwen3.tensor_align);
    } else {
        hdr.lm_head_off = qwen3.alignUpU64(hdr.final_norm_off + @as(u64, hidden) * 4, qwen3.tensor_align);
        hdr.total_bytes = qwen3.alignUpU64(hdr.lm_head_off + embed_bytes, qwen3.tensor_align);
    }
    return hdr;
}

test "ZQW3 header validation for Qwen3-0.6B, Qwen3-4B, and adversarial inputs" {
    // Qwen3-0.6B: hidden=1024, q_dim=2048 != hidden_size
    const h06 = makeValidHeader(151936, 1024, 3072, 28, 16, 8, 128, 1);
    try testing.expectEqual(@as(u32, 2048), h06.qDim());
    try testing.expectEqual(@as(u32, 1024), h06.kvDim());
    try testing.expectEqual(@as(u32, 4096), h06.qkvDim());
    try testing.expectEqual(qwen3.TieMode.tied, h06.tieMode());
    try h06.validate(h06.total_bytes);

    // Qwen3-4B: hidden=2560, q_dim=4096 != hidden_size, total > 4 GiB
    const h4b = makeValidHeader(151936, 2560, 9728, 36, 32, 8, 128, 1);
    try testing.expectEqual(@as(u32, 4096), h4b.qDim());
    try testing.expectEqual(@as(u32, 1024), h4b.kvDim());
    try testing.expect(h4b.total_bytes > 4_000_000_000);
    try h4b.validate(h4b.total_bytes);

    // Roundtrip parseFromBytes
    const parsed = try qwen3.Zqw3Header.parseFromBytes(std.mem.asBytes(&h06));
    try testing.expectEqual(h06.total_bytes, parsed.total_bytes);
    try testing.expectEqual(h06.layer_stride, parsed.layer_stride);

    // Adversarial checks
    var bad = h06;
    bad.magic = .{ 'B', 'A', 'D', '!' };
    try testing.expectError(error.InvalidMagic, bad.validate(h06.total_bytes));

    bad = h06;
    bad.version = 99;
    try testing.expectError(error.UnsupportedVersion, bad.validate(h06.total_bytes));

    bad = h06;
    bad.embed_off += 16;
    try testing.expectError(error.UnalignedOffset, bad.validate(h06.total_bytes + 256));

    try testing.expectError(error.TruncatedModel, h06.validate(h06.total_bytes - 1));

    // Neon Round 1 regressions: dims_packed > 255, non-finite floats, and u64 overflow
    bad = h06;
    bad.num_attention_heads = 256;
    try testing.expectError(error.InvalidConfig, bad.validate(h06.total_bytes));

    bad = h06;
    bad.num_key_value_heads = 256;
    try testing.expectError(error.InvalidConfig, bad.validate(h06.total_bytes));

    bad = h06;
    bad.rms_norm_eps = std.math.nan(f32);
    try testing.expectError(error.InvalidConfig, bad.validate(h06.total_bytes));

    bad = h06;
    bad.rms_norm_eps = std.math.inf(f32);
    try testing.expectError(error.InvalidConfig, bad.validate(h06.total_bytes));

    bad = h06;
    bad.rope_theta = std.math.inf(f32);
    try testing.expectError(error.InvalidConfig, bad.validate(h06.total_bytes));

    bad = h06;
    bad.hidden_size = 0xffff_fffe;
    bad.intermediate_size = 0xffff_fffe;
    try testing.expectError(error.Overflow, bad.validate(std.math.maxInt(u64)));
}

test "IEEE-754 f32ToF16BitsHost exactness across normals, subnormals, clamps, and NaN" {
    const samples = [_]f32{
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -2.25,
        3.1415927,
        65504.0,
        -65504.0,
        1e-4,
        5.9604645e-8, // smallest positive FP16 subnormal (2^-24)
        -5.9604645e-8,
        3.0517578e-5, // 2^-15 subnormal
        1e-9, // underflows to 0
    };
    for (samples) |x| {
        const expected: u16 = @bitCast(@as(f16, @floatCast(x)));
        const got = qwen3.f32ToF16BitsHost(x);
        try testing.expectEqual(expected, got);
    }
    // Clamps finite overflow to +/-65504.0 (0x7bff / 0xfbff) rather than Inf
    try testing.expectEqual(@as(u16, 0x7bff), qwen3.f32ToF16BitsHost(100000.0));
    try testing.expectEqual(@as(u16, 0xfbff), qwen3.f32ToF16BitsHost(-100000.0));
    // Preserves NaN
    const nan_bits = qwen3.f32ToF16BitsHost(std.math.nan(f32));
    try testing.expect((nan_bits & 0x7c00) == 0x7c00 and (nan_bits & 0x03ff) != 0);
}

test "resolveHeteroCpuThreads is consistent and bounded across modes and host core counts" {
    const auto_t = qwen3.resolveHeteroCpuThreads(.hetero_auto, 0);
    try testing.expect(auto_t >= 1 and auto_t <= 64);
    try testing.expectEqual(auto_t, qwen3.resolveHeteroCpuThreads(.hetero_split, 0));
    try testing.expectEqual(@as(u32, 8), qwen3.resolveHeteroCpuThreads(.hetero_split, 8));
    try testing.expectEqual(@as(u32, 8), qwen3.resolveHeteroCpuThreads(.hetero_auto, 8));
    try testing.expectEqual(@as(u32, 64), qwen3.resolveHeteroCpuThreads(.hetero_split, 999));
    try testing.expectEqual(@as(u32, 0), qwen3.resolveHeteroCpuThreads(.gpu_only, 12));
}

test "RoPE cos/sin table matches exact f64 scalar formula" {
    const max_seq: u32 = 16;
    const head_dim: u32 = 128;
    const half: usize = head_dim / 2;
    const theta: f64 = 1_000_000.0;

    var cos_tab: [max_seq * half]f32 = undefined;
    var sin_tab: [max_seq * half]f32 = undefined;
    qwen3.fillRopeTables(&cos_tab, &sin_tab, max_seq, head_dim, theta);

    // Pos 0 must be (1.0, 0.0) across all frequencies
    for (0..half) |i| {
        try testing.expectApproxEqAbs(@as(f32, 1.0), cos_tab[i], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.0), sin_tab[i], 1e-6);
    }
    // Spot-check pos=11 across multiple frequency bands
    for ([_]usize{ 0, 1, 7, 31, 63 }) |i| {
        const inv = 1.0 / std.math.pow(f64, theta, (@as(f64, @floatFromInt(i)) * 2.0) / 128.0);
        const ang = 11.0 * inv;
        const ec: f32 = @floatCast(@cos(ang));
        const es: f32 = @floatCast(@sin(ang));
        try testing.expectApproxEqAbs(ec, cos_tab[11 * half + i], 1e-6);
        try testing.expectApproxEqAbs(es, sin_tab[11 * half + i], 1e-6);
    }
}

test "Graph static scratch arena planning & verification for Qwen3-0.6B and Qwen3-4B" {
    const h06 = makeValidHeader(151936, 1024, 3072, 28, 16, 8, 128, 1);
    const h4b = makeValidHeader(151936, 2560, 9728, 36, 32, 8, 128, 1);

    for ([_]qwen3.Zqw3Header{ h06, h4b }) |hdr| {
        for ([_]u32{ 1, 512 }) |batch| {
            const p = try qwen3.planLayerArena(hdr, batch);
            try testing.expect(p.arena_plan.planned_arena_bytes > 0);
            try testing.expect(p.arena_plan.planned_arena_bytes < p.arena_plan.naive_scratch_bytes);
            try testing.expect(p.arena_plan.savings_pct_x10 >= 250); // >= 25% savings
            try testing.expect(p.arena_plan.reused_buf_count >= 4);
            // Simultaneous producer/consumer buffers must be strictly disjoint!
            try testing.expect(p.qkv_off != p.attn_out_off);
            try testing.expect(p.gate_up_off != p.ffn_mid_off);
            const h2_bytes = @as(u64, batch) * hdr.hidden_size * 4;
            const mid_bytes = @as(u64, batch) * hdr.intermediate_size * 4;
            try testing.expect(p.h2_off + h2_bytes <= p.ffn_mid_off or p.ffn_mid_off + mid_bytes <= p.h2_off);
        }
    }
}

/// Deterministic PRNG helper for synthetic test model weights.
fn detWeight(state: *u64, scale: f32) f32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    const u: u32 = @truncate(state.* >> 40);
    const f: f32 = (@as(f32, @floatFromInt(u)) / 16777216.0) * 2.0 - 1.0;
    return f * scale;
}

/// Builds a valid synthetic 2-layer `ZQW3` model image in memory with `q_dim = 256 != hidden = 128`.
fn buildSyntheticModel(allocator: std.mem.Allocator) ![]align(4096) u8 {
    const hdr = makeValidHeader(256, 128, 256, 2, 4, 2, 64, 1);
    const rel = qwen3.LayerRelOffsets.compute(hdr);
    const total: usize = @intCast(hdr.total_bytes);
    const buf = try allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(4096), total);
    @memset(buf, 0);
    @memcpy(buf[0..@sizeOf(qwen3.Zqw3Header)], std.mem.asBytes(&hdr));

    var rng: u64 = 0x9e37_79b9_7f4a_7c15;
    const fillF16 = struct {
        fn run(dst_bytes: []u8, st: *u64, sc: f32) void {
            const aligned: []align(2) u8 = @alignCast(dst_bytes);
            const dst = std.mem.bytesAsSlice(u16, aligned);
            for (dst) |*e| e.* = qwen3.f32ToF16BitsHost(detWeight(st, sc));
        }
    }.run;
    const fillNorm = struct {
        fn run(dst_bytes: []u8, st: *u64) void {
            const aligned: []align(4) u8 = @alignCast(dst_bytes);
            const dst = std.mem.bytesAsSlice(f32, aligned);
            for (dst) |*e| e.* = 1.0 + detWeight(st, 0.15);
        }
    }.run;

    const h: usize = hdr.hidden_size;
    const inter: usize = hdr.intermediate_size;
    const qd: usize = hdr.qDim();
    const qkvd: usize = hdr.qkvDim();
    const hd: usize = hdr.head_dim;

    fillF16(buf[@intCast(hdr.embed_off)..][0 .. hdr.vocab_size * h * 2], &rng, 0.25);

    for (0..hdr.num_hidden_layers) |l| {
        const lb: usize = @intCast(hdr.layers_off + @as(u64, l) * hdr.layer_stride);
        fillNorm(buf[lb + @as(usize, @intCast(rel.input_layernorm)) ..][0 .. h * 4], &rng);
        fillF16(buf[lb + @as(usize, @intCast(rel.qkv_weight)) ..][0 .. qkvd * h * 2], &rng, 0.12);
        fillNorm(buf[lb + @as(usize, @intCast(rel.q_norm)) ..][0 .. hd * 4], &rng);
        fillNorm(buf[lb + @as(usize, @intCast(rel.k_norm)) ..][0 .. hd * 4], &rng);
        fillF16(buf[lb + @as(usize, @intCast(rel.o_proj)) ..][0 .. h * qd * 2], &rng, 0.10);
        fillNorm(buf[lb + @as(usize, @intCast(rel.post_attention_layernorm)) ..][0 .. h * 4], &rng);
        fillF16(buf[lb + @as(usize, @intCast(rel.gate_up_weight)) ..][0 .. 2 * inter * h * 2], &rng, 0.12);
        fillF16(buf[lb + @as(usize, @intCast(rel.down_proj)) ..][0 .. h * inter * 2], &rng, 0.10);
    }
    fillNorm(buf[@intCast(hdr.final_norm_off)..][0 .. h * 4], &rng);

    try hdr.validate(buf.len);
    return buf;
}

test "Live GPU (KFD/CUDA) vs CPU reference parity on 2-layer synthetic Qwen3 (prefill + decode)" {
    const gpa = testing.allocator;
    const model_bytes = try buildSyntheticModel(gpa);
    defer gpa.free(model_bytes);

    const hdr = try qwen3.Zqw3Header.parseFromBytes(model_bytes);
    const prompt = [_]u32{ 3, 17, 42, 99, 5 };
    const gen_steps: u32 = 4;

    var cpu_tokens: [gen_steps]u32 = undefined;
    var cpu_logits: [256]f32 = undefined;
    try qwen3.cpuReferenceForward(gpa, model_bytes, &prompt, gen_steps, &cpu_tokens, &cpu_logits);

    // KFD PASID hygiene: persistent CPU pool, host arena, and slabs strictly outlive `GpuRuntime`.
    std.zest.gpu.cpu_exec.warmThreadPool(4);
    defer std.zest.gpu.cpu_exec.shutdownThreadPool();

    var kfd_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer kfd_arena.deinit();
    var kfd_slabs: qwen3.KfdHostSlabs = .{};
    defer kfd_slabs.deinit();
    var kfd_slabs2: qwen3.KfdHostSlabs = .{};
    defer kfd_slabs2.deinit();

    var rt: qwen3.GpuRuntime = .{};
    rt.initInPlace(.auto, kfd_arena.allocator()) catch |err| {
        std.debug.print("qwen3_test: no live GPU available ({s}), skipping live parity test\n", .{@errorName(err)});
        return;
    };
    defer rt.deinit();

    var w_slab = try rt.allocSlab(model_bytes.len, &kfd_slabs.weights, .non_coherent);
    errdefer rt.freeSlab(&w_slab);
    try rt.uploadBytes(&w_slab, 0, model_bytes);

    // Neon Round 1 regressions: bounds checks, occupied KFD slot, decode_step batch guard,
    // downloadLogits length guard, and kernel index cap / head_dim checks.
    var dummy_byte: [1]u8 = .{0};
    try testing.expectError(error.OutOfBounds, rt.uploadBytes(&w_slab, w_slab.bytes, &dummy_byte));
    try testing.expectError(error.Overflow, rt.downloadBytes(&w_slab, std.math.maxInt(usize), &dummy_byte));
    if (rt.backend == .kfd) {
        try testing.expectError(error.SlabSlotOccupied, rt.allocSlab(256, &kfd_slabs.weights, .non_coherent));
    }

    var engine = try qwen3.Qwen3Engine.init(&rt, hdr, w_slab, 16, 64, &kfd_slabs, kfd_arena.allocator());
    w_slab = .{}; // ownership moved to `engine`
    defer engine.deinit();

    var bad_logits: [16]f32 = undefined;
    try testing.expectError(error.LengthMismatch, engine.downloadLogits(&bad_logits));
    try testing.expectError(error.InvalidBatchSize, engine.forward(&prompt, 0, .decode_step));
    try testing.expectError(error.ContextOverflow, engine.forward(&prompt, 61, .prefill_only));
    // Neon Round 2: `--attn flash_mma` must fail cleanly before enqueuing any GPU packets
    // when `!hasTensorCores()` (KFD) or `head_dim != 128` (`engine` has `head_dim = 64`).
    engine.attn_backend = .flash_mma;
    try testing.expectError(error.UnsupportedAttnBackend, engine.forward(&prompt, 0, .prefill_only));
    engine.attn_backend = .auto;
    try testing.expectError(
        error.KernelIndexCapExceeded,
        qwen3.Qwen3Engine.init(&rt, hdr, .{}, 16, 0x3fff_ffff, &kfd_slabs2, kfd_arena.allocator()),
    );
    if (rt.backend == .cuda) {
        const big_hd = makeValidHeader(256, 256, 256, 1, 2, 2, 256, 1);
        try testing.expectError(
            error.UnsupportedHeadDim,
            qwen3.Qwen3Engine.init(&rt, big_hd, .{}, 4, 16, &kfd_slabs2, kfd_arena.allocator()),
        );
    }

    var gpu_tokens: [gen_steps]u32 = undefined;
    var gpu_logits: [256]f32 = undefined;

    gpu_tokens[0] = try engine.forward(&prompt, 0, .prefill_and_logits);
    try engine.downloadLogits(&gpu_logits);

    var max_abs: f32 = 0.0;
    for (cpu_logits, gpu_logits) |c, g| {
        const d = @abs(c - g);
        if (d > max_abs) max_abs = d;
    }
    try testing.expect(max_abs < 5e-3);

    var pos: u32 = @intCast(prompt.len);
    for (1..gen_steps) |step| {
        const t = [1]u32{gpu_tokens[step - 1]};
        gpu_tokens[step] = try engine.forward(&t, pos, .decode_step);
        pos += 1;
    }

    try testing.expectEqualSlices(u32, &cpu_tokens, &gpu_tokens);
    std.debug.print(
        "qwen3_test: LIVE {s} 2-layer small (hidden=128, q_dim=256) PASS! max_abs_logit={e:.2} tokens={any}\n",
        .{ @tagName(rt.backend), max_abs, gpu_tokens },
    );

    // Second model on the SAME GpuRuntime (avoids re-opening /dev/kfd in the same process):
    // wide dims (hidden=512, q_dim=1024, inter=1024, head_dim=128) exercising all 4-wide/2-wide
    // burst loops AND proving h2/ffn_mid non-overlap on fused decode Gate+Up+SwiGLU.
    const hdr_w = makeValidHeader(256, 512, 1024, 2, 8, 4, 128, 1);
    const rel_w = qwen3.LayerRelOffsets.compute(hdr_w);
    const total_w: usize = @intCast(hdr_w.total_bytes);
    const model_w = try gpa.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(4096), total_w);
    defer gpa.free(model_w);
    @memset(model_w, 0);
    @memcpy(model_w[0..@sizeOf(qwen3.Zqw3Header)], std.mem.asBytes(&hdr_w));

    var rng_w: u64 = 0x1234_5678_9abc_def1;
    const fillF16 = struct {
        fn run(dst_bytes: []u8, st: *u64, sc: f32) void {
            const aligned: []align(2) u8 = @alignCast(dst_bytes);
            const dst = std.mem.bytesAsSlice(u16, aligned);
            for (dst) |*e| e.* = qwen3.f32ToF16BitsHost(detWeight(st, sc));
        }
    }.run;
    const fillNorm = struct {
        fn run(dst_bytes: []u8, st: *u64) void {
            const aligned: []align(4) u8 = @alignCast(dst_bytes);
            const dst = std.mem.bytesAsSlice(f32, aligned);
            for (dst) |*e| e.* = 1.0 + detWeight(st, 0.15);
        }
    }.run;

    const hw: usize = hdr_w.hidden_size;
    const iw: usize = hdr_w.intermediate_size;
    const qdw: usize = hdr_w.qDim();
    const qkvw: usize = hdr_w.qkvDim();
    const hdw: usize = hdr_w.head_dim;

    fillF16(model_w[@intCast(hdr_w.embed_off)..][0 .. hdr_w.vocab_size * hw * 2], &rng_w, 0.20);
    for (0..hdr_w.num_hidden_layers) |l| {
        const lb: usize = @intCast(hdr_w.layers_off + @as(u64, l) * hdr_w.layer_stride);
        fillNorm(model_w[lb + @as(usize, @intCast(rel_w.input_layernorm)) ..][0 .. hw * 4], &rng_w);
        fillF16(model_w[lb + @as(usize, @intCast(rel_w.qkv_weight)) ..][0 .. qkvw * hw * 2], &rng_w, 0.08);
        fillNorm(model_w[lb + @as(usize, @intCast(rel_w.q_norm)) ..][0 .. hdw * 4], &rng_w);
        fillNorm(model_w[lb + @as(usize, @intCast(rel_w.k_norm)) ..][0 .. hdw * 4], &rng_w);
        fillF16(model_w[lb + @as(usize, @intCast(rel_w.o_proj)) ..][0 .. hw * qdw * 2], &rng_w, 0.08);
        fillNorm(model_w[lb + @as(usize, @intCast(rel_w.post_attention_layernorm)) ..][0 .. hw * 4], &rng_w);
        fillF16(model_w[lb + @as(usize, @intCast(rel_w.gate_up_weight)) ..][0 .. 2 * iw * hw * 2], &rng_w, 0.08);
        fillF16(model_w[lb + @as(usize, @intCast(rel_w.down_proj)) ..][0 .. hw * iw * 2], &rng_w, 0.08);
    }
    fillNorm(model_w[@intCast(hdr_w.final_norm_off)..][0 .. hw * 4], &rng_w);

    var cpu_tok_w: [3]u32 = undefined;
    var cpu_log0_w: [256]f32 = undefined;
    try qwen3.cpuReferenceForward(gpa, model_w, &prompt, 3, &cpu_tok_w, &cpu_log0_w);

    var prompt1_w: [6]u32 = undefined;
    @memcpy(prompt1_w[0..5], &prompt);
    prompt1_w[5] = cpu_tok_w[0];
    var cpu_tok1_w: [1]u32 = undefined;
    var cpu_log1_w: [256]f32 = undefined;
    try qwen3.cpuReferenceForward(gpa, model_w, &prompt1_w, 1, &cpu_tok1_w, &cpu_log1_w);

    var w_slab_w = try rt.allocSlab(model_w.len, &kfd_slabs2.weights, .non_coherent);
    errdefer rt.freeSlab(&w_slab_w);
    try rt.uploadBytes(&w_slab_w, 0, model_w);

    var engine_w = try qwen3.Qwen3Engine.init(&rt, hdr_w, w_slab_w, 80, 128, &kfd_slabs2, kfd_arena.allocator());
    w_slab_w = .{}; // ownership moved to `engine_w`
    defer engine_w.deinit();

    var gpu_log0_w: [256]f32 = undefined;
    var gpu_log1_w: [256]f32 = undefined;
    const g0_w = try engine_w.forward(&prompt, 0, .prefill_and_logits);
    try engine_w.downloadLogits(&gpu_log0_w);
    const t1_w = [1]u32{g0_w};
    const g1_w = try engine_w.forward(&t1_w, 5, .decode_step);
    try engine_w.downloadLogits(&gpu_log1_w);

    var max0_w: f32 = 0.0;
    var max1_w: f32 = 0.0;
    for (0..256) |i| {
        max0_w = @max(max0_w, @abs(cpu_log0_w[i] - gpu_log0_w[i]));
        max1_w = @max(max1_w, @abs(cpu_log1_w[i] - gpu_log1_w[i]));
    }
    try testing.expect(max0_w < 5e-3);
    try testing.expect(max1_w < 5e-3);
    try testing.expectEqual(cpu_tok_w[0], g0_w);
    try testing.expectEqual(cpu_tok_w[1], g1_w);
    std.debug.print(
        "qwen3_test: LIVE {s} 2-layer wide (hidden=512, q_dim=1024, inter=1024) PASS! max0={e:.2} max1={e:.2}\n",
        .{ @tagName(rt.backend), max0_w, max1_w },
    );

    // Neon Round 1 #10 regression: live GPU 2-stage argmax with NaN + genuine -Inf at index 42
    // (must return 42, NOT 0 from an all-NaN WG!), and all-NaN array (must return 0).
    {
        const gk = std.zest.gpu.kernel;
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
        const n_test: u32 = 256;
        const nan_f = std.math.nan(f32);
        const ninf_f = -std.math.inf(f32);
        var host_vals: [n_test]f32 = @splat(nan_f);
        host_vals[42] = ninf_f;
        host_vals[200] = ninf_f;

        const logits_off: usize = @intCast(engine.persist_layout.logits_off);
        const av_off: usize = @intCast(engine.persist_layout.argmax_vals_off);
        const ai_off: usize = @intCast(engine.persist_layout.argmax_idx_off);
        const ov_off: usize = @intCast(engine.persist_layout.out_val_off);
        const ot_off: usize = @intCast(engine.persist_layout.out_tok_off);

        const runArgmax = struct {
            fn exec(r: *qwen3.GpuRuntime, e: *qwen3.Qwen3Engine, vals: []const f32) !u32 {
                try r.uploadBytes(&e.persist_slab, @intCast(e.persist_layout.logits_off), std.mem.sliceAsBytes(vals));
                const p0: ArgmaxPush = .{
                    .in_vals = gk.ConstGlobalSlice(f32).init(e.persist_slab.va + e.persist_layout.logits_off, @intCast(vals.len)),
                    .in_idx = gk.ConstGlobalSlice(u32).init(e.persist_slab.va + e.persist_layout.argmax_idx_off, 256),
                    .out_vals = gk.GlobalSlice(f32).init(e.persist_slab.va + e.persist_layout.argmax_vals_off, 256),
                    .out_idx = gk.GlobalSlice(u32).init(e.persist_slab.va + e.persist_layout.argmax_idx_off, 256),
                    .n = @intCast(vals.len),
                    .num_wgs = 256,
                    .stage = 0,
                };
                try r.dispatch(.argmax, .{ 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&p0), .batch_begin);
                const p1: ArgmaxPush = .{
                    .in_vals = gk.ConstGlobalSlice(f32).init(e.persist_slab.va + e.persist_layout.argmax_vals_off, 256),
                    .in_idx = gk.ConstGlobalSlice(u32).init(e.persist_slab.va + e.persist_layout.argmax_idx_off, 256),
                    .out_vals = gk.GlobalSlice(f32).init(e.persist_slab.va + e.persist_layout.out_val_off, 1),
                    .out_idx = gk.GlobalSlice(u32).init(e.persist_slab.va + e.persist_layout.out_tok_off, 1),
                    .n = 256,
                    .num_wgs = 1,
                    .stage = 1,
                };
                try r.dispatch(.argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&p1), .batch_end);
                try r.syncBatch();
                var res: [1]u32 = .{999};
                try r.downloadBytes(&e.persist_slab, @intCast(e.persist_layout.out_tok_off), std.mem.sliceAsBytes(&res));
                return res[0];
            }
        }.exec;
        _ = .{ logits_off, av_off, ai_off, ov_off, ot_off };

        // Case 1: NaN everywhere except -Inf at indices 42 and 200 -> lowest valid index 42 wins!
        // (WGs 1..255 see 0 elements and emit (-Inf, sentinel), which MUST NOT beat index 42!)
        try testing.expectEqual(@as(u32, 42), try runArgmax(&rt, &engine_w, &host_vals));
        // Case 2: All NaN -> clamps sentinel to 0 cleanly!
        @memset(&host_vals, nan_f);
        try testing.expectEqual(@as(u32, 0), try runArgmax(&rt, &engine_w, &host_vals));
    }

    // FlashAttention-2 Tensor Core vs scalar GQA parity on live CUDA (auto-runs on RTX 4090),
    // exercising both short T=5 and multi-block T=70 (2 Q-blocks x 2 KV-blocks + causal tail).
    if (rt.hasTensorCores()) {
        var flash_log: [256]f32 = undefined;
        engine_w.attn_backend = .flash_mma;
        const gf0 = try engine_w.forward(&prompt, 0, .prefill_and_logits);
        try engine_w.downloadLogits(&flash_log);
        var max_f: f32 = 0.0;
        for (0..256) |i| max_f = @max(max_f, @abs(cpu_log0_w[i] - flash_log[i]));
        try testing.expect(max_f < 5e-3);
        try testing.expectEqual(cpu_tok_w[0], gf0);

        // Multi-block T=70 parity: FlashAttention-2 vs scalar GQA on live CUDA
        var prompt70: [70]u32 = undefined;
        for (&prompt70, 0..) |*dst, idx| dst.* = @intCast((idx * 37 + 11) % 256);
        var scalar_log70: [256]f32 = undefined;
        var flash_log70: [256]f32 = undefined;
        engine_w.attn_backend = .scalar;
        const gs70 = try engine_w.forward(&prompt70, 0, .prefill_and_logits);
        try engine_w.downloadLogits(&scalar_log70);
        engine_w.attn_backend = .flash_mma;
        const gf70 = try engine_w.forward(&prompt70, 0, .prefill_and_logits);
        try engine_w.downloadLogits(&flash_log70);
        var max_f70: f32 = 0.0;
        for (0..256) |i| max_f70 = @max(max_f70, @abs(scalar_log70[i] - flash_log70[i]));
        try testing.expect(max_f70 < 5e-3);
        try testing.expectEqual(gs70, gf70);
        std.debug.print(
            "qwen3_test: LIVE CUDA FlashAttention-2 MMA PASS! max_t5={e:.2} max_t70={e:.2}\n",
            .{ max_f, max_f70 },
        );
    }

    // Live KFD zero-copy UMA heterogeneous CPU+GPU prefill parity (T=72, gpu_only vs hetero_split,
    // followed by autoregressive decode step to verify KV cache written after hetero QKV matches!).
    if (rt.backend == .kfd) {
        var prompt72: [72]u32 = undefined;
        for (&prompt72, 0..) |*dst, idx| dst.* = @intCast((idx * 29 + 7) % 256);

        var gpu_only_log72: [256]f32 = undefined;
        var hetero_log72: [256]f32 = undefined;
        var gpu_only_dec_log: [256]f32 = undefined;
        var hetero_dec_log: [256]f32 = undefined;

        engine_w.prefill_mode = .gpu_only;
        try testing.expectEqual(@as(?std.zest.gpu.schedule.HeteroPlan, null), engine_w.resolveHeteroPlan(128, 1024, 512));

        // Neon Round 1 #6: hetero_split with gpu_pct >= 100 must return null so forward()
        // stays on the single-AQL-batch GPU-only path (zero unnecessary host sync stalls).
        engine_w.prefill_mode = .hetero_split;
        engine_w.hetero_gpu_pct = 100;
        try testing.expectEqual(@as(?std.zest.gpu.schedule.HeteroPlan, null), engine_w.resolveHeteroPlan(128, 1024, 512));
        engine_w.hetero_gpu_pct = 60;
        try testing.expect(engine_w.resolveHeteroPlan(128, 1024, 512) != null);

        engine_w.prefill_mode = .gpu_only;
        const tok_gpu0 = try engine_w.forward(&prompt72, 0, .prefill_and_logits);
        try engine_w.downloadLogits(&gpu_only_log72);
        const tok_gpu1 = try engine_w.forward(&.{tok_gpu0}, 72, .decode_step);
        try engine_w.downloadLogits(&gpu_only_dec_log);

        engine_w.prefill_mode = .hetero_split;
        engine_w.hetero_gpu_pct = 50;
        engine_w.hetero_cpu_threads = 4;
        const tok_het0 = try engine_w.forward(&prompt72, 0, .prefill_and_logits);
        try engine_w.downloadLogits(&hetero_log72);
        const tok_het1 = try engine_w.forward(&.{tok_het0}, 72, .decode_step);
        try engine_w.downloadLogits(&hetero_dec_log);

        var max_p72: f32 = 0.0;
        var max_d72: f32 = 0.0;
        for (0..256) |i| {
            max_p72 = @max(max_p72, @abs(gpu_only_log72[i] - hetero_log72[i]));
            max_d72 = @max(max_d72, @abs(gpu_only_dec_log[i] - hetero_dec_log[i]));
        }
        try testing.expect(max_p72 < 5e-3);
        try testing.expect(max_d72 < 5e-3);
        try testing.expectEqual(tok_gpu0, tok_het0);
        try testing.expectEqual(tok_gpu1, tok_het1);
        std.debug.print(
            "qwen3_test: LIVE KFD Hetero CPU+GPU Prefill (T=72, 50% GPU + 4t CPU) PASS! max_prefill={e:.2} max_decode={e:.2} tok0={d} tok1={d}\n",
            .{ max_p72, max_d72, tok_het0, tok_het1 },
        );
    }
}
