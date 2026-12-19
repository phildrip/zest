//! Unit and live AMD RADV integration tests for Gemma-4 26B-A4B MoE Layer 0.
//!
//! Run with:
//!   timeout -k 2s 180s ./zest-out/bin/zest test -O ReleaseFast --zig-lib-dir lib \
//!     --dep gemma4_moe_layer0 \
//!     -Mroot=src/zest_ssa/arch/spirv/gemma4_moe_layer0_test.zig \
//!     -Mgemma4_moe_layer0=benchmarks/gemma4_moe_layer0.zig
//!
//! Verifies:
//! 1. All 9 `.zig` kernels compile zero-LLVM via `ZEST_SSA_SPIRV=1` with valid SPIR-V 1.6 headers.
//! 2. Unit tests for `gemma4_q4_gemv` tail rows, `gemma4_router_top8` tie-breaking & `< 0.05` pruning,
//!    `gemma4_moe_gate_up_geglu` / `gemma4_moe_down_sum` pruned-slot skipping & out-of-range guards,
//!    and `gemma4_rope_qknorm` partial RoPE (`rotary_pairs < head_dim / 2`, non-zero `pos`).
//! 3. Real-weight Layer 0 zero-copy UMA load (`508,891,136` bytes, 0 second copy) and exact numerical
//!    parity (`cos_sim > 0.99999` + exact Top-8 expert IDs & pruned weights) across Pure CPU, Pure GPU,
//!    and Concurrent Hybrid CPU+GPU at both `pos = 0` and `pos = 3` with populated KV cache.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

const gpu = std.zest.gpu;
const Device = gpu.Device;
const DispatchDims = gpu.DispatchDims;
const GpuArena = gpu.GpuArena;

const m = @import("gemma4_moe_layer0");
const MoEConfig = m.MoEConfig;
const LayerOffsets = m.LayerOffsets;

fn spirvHasCapability(words: []const u32, want_cap: u32) bool {
    var i: usize = 5;
    while (i < words.len) {
        const header = words[i];
        const wc: usize = header >> 16;
        const op: u16 = @truncate(header);
        if (wc == 0 or i + wc > words.len) break;
        if (op == 17 and wc == 2 and words[i + 1] == want_cap) return true;
        i += wc;
    }
    return false;
}

test "gemma4-moe: LayerOffsets match convert_gemma4_moe.py and align for u32 BDA loads" {
    try testing.expectEqual(@as(usize, 508_887_556), LayerOffsets.raw_size);
    try testing.expectEqual(@as(usize, 508_891_136), LayerOffsets.aligned_size);
    try testing.expectEqual(@as(usize, 0), LayerOffsets.experts_gate_up_packed % 256);
    try testing.expectEqual(@as(usize, 0), LayerOffsets.experts_down_packed % 256);
    try testing.expectEqual(@as(usize, 0), LayerOffsets.experts_gate_up_scales % 256);
    try testing.expectEqual(@as(usize, 0), LayerOffsets.experts_down_scales % 256);
}

test "gemma4-moe: compile all 9 kernels zero-LLVM and verify edge cases live on RADV" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    var infos: [m.kernel_names.len]m.KernelCompileInfo = undefined;
    var pipes = try m.GpuPipelines.compileAndCreate(gpa, io, &dev, m.default_kernel_dir, m.default_spv_out_dir, &infos);
    defer {
        for (&infos) |*c| c.deinit(gpa);
        pipes.deinit(&dev);
    }

    for (&infos) |*c| {
        // SPIR-V magic number 0x07230203 and PhysicalStorageBuffer64 capability (5347).
        try testing.expectEqual(@as(u32, 0x07230203), c.words[0]);
        try testing.expect(spirvHasCapability(c.words, 5347));
        // Zero Int8 (39) or Float64 (10) capabilities needed.
        try testing.expect(!spirvHasCapability(c.words, 39));
        try testing.expect(!spirvHasCapability(c.words, 10));
    }

    var arena = try GpuArena.initAlloc(&dev, 512 * 1024, 64, .{
        .storage = true,
        .transfer_src = true,
        .transfer_dst = true,
        .host_visible = true,
        .host_coherent = true,
        .device_local = true,
    });
    defer arena.deinit(&dev);

    // 1. `gemma4_q4_gemv` tail rows (`rows = 5`, non-multiple of 8, `cols = 64`).
    const q_rows: u32 = 5;
    const q_cols: u32 = 64;
    const q_words = try arena.allocAligned(u32, q_rows * (q_cols / 8), 16);
    const q_scales = try arena.allocAligned(f32, q_rows * (q_cols / 32), 16);
    const q_x = try arena.allocAligned(f32, q_cols, 16);
    const q_out = try arena.allocAligned(f32, q_rows + 3, 16);
    @memset(q_out.host, -777.0);

    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rand = prng.random();
    for (q_words.host) |*v| v.* = rand.int(u32);
    for (q_scales.host) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
    for (q_x.host) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;

    var cmd = try dev.beginCmd();
    errdefer cmd.deinit(&dev);
    try cmd.dispatch(pipes.q4_gemv, DispatchDims.linear(1), m.Gemma4Q4GemvPush{
        .packed_ptr = q_words.ptr,
        .scales_ptr = q_scales.ptr,
        .x_ptr = q_x.ptr,
        .out_ptr = q_out.ptr,
        .rows = q_rows,
        .cols = q_cols,
    });
    try dev.endCmd(&cmd);
    try dev.awaitTimeline(try dev.submit(&cmd));

    var q_ref: [q_rows]f32 = undefined;
    m.cpuQ4GemvRange(q_words.host.ptr, q_scales.host.ptr, q_x.host, &q_ref, q_cols, 0, q_rows);
    for (0..q_rows) |r| {
        try testing.expect(@abs(q_out.host[r] - q_ref[r]) < 1e-4);
    }
    // Tail sentinel slots beyond `rows` must remain untouched.
    for (q_rows..q_rows + 3) |r| {
        try testing.expectEqual(@as(f32, -777.0), q_out.host[r]);
    }

    // 2. `gemma4_router_top8` tie-breaking (strict `>` favors lower index) + `< 0.05` pruning.
    const r_logits = try arena.allocAligned(f32, 16, 16);
    const r_scale = try arena.allocAligned(f32, 16, 16);
    const r_idx = try arena.allocAligned(u32, 4, 16);
    const r_weights = try arena.allocAligned(f32, 4, 16);
    @memset(r_logits.host, -10.0);
    // Experts 3 and 7 tie at 5.0 (3 must come first); expert 11 is small enough to be pruned (< 0.05).
    r_logits.host[3] = 5.0;
    r_logits.host[7] = 5.0;
    r_logits.host[9] = 4.0;
    r_logits.host[11] = 0.0;
    for (r_scale.host, 0..) |*v, i| v.* = 1.0 + @as(f32, @floatFromInt(i)) * 0.01;

    var r_cmd = try dev.beginCmd();
    errdefer r_cmd.deinit(&dev);
    try r_cmd.dispatch(pipes.router_top8, DispatchDims.linear(1), m.Gemma4RouterPush{
        .logits_ptr = r_logits.ptr,
        .per_expert_scale_ptr = r_scale.ptr,
        .top_idx_ptr = r_idx.ptr,
        .top_weights_ptr = r_weights.ptr,
        .num_experts = 16,
        .top_k = 4,
        .prune_thresh = 0.05,
        .softmax_eps = 1e-10,
    });
    try dev.endCmd(&r_cmd);
    try dev.awaitTimeline(try dev.submit(&r_cmd));

    var r_probs_scratch: [16]f32 = undefined;
    var r_idx_ref: [4]u32 = undefined;
    var r_w_ref: [4]f32 = undefined;
    m.cpuRouterTopK(r_logits.host, r_scale.host, &r_probs_scratch, &r_idx_ref, &r_w_ref, 0.05, 1e-10);
    try testing.expectEqualSlices(u32, &r_idx_ref, r_idx.host);
    try testing.expectEqual(@as(u32, 3), r_idx.host[0]);
    try testing.expectEqual(@as(u32, 7), r_idx.host[1]);
    try testing.expectEqual(@as(f32, 0.0), r_weights.host[3]);
    for (0..4) |k| {
        try testing.expect(@abs(r_weights.host[k] - r_w_ref[k]) < 1e-6);
    }

    // 2b. `gemma4_router_top8` all-NaN logits must emit zero weights (never bogus `1/top_k`).
    @memset(r_logits.host, std.math.nan(f32));
    @memset(r_weights.host, -1.0);
    var rn_cmd = try dev.beginCmd();
    errdefer rn_cmd.deinit(&dev);
    try rn_cmd.dispatch(pipes.router_top8, DispatchDims.linear(1), m.Gemma4RouterPush{
        .logits_ptr = r_logits.ptr,
        .per_expert_scale_ptr = r_scale.ptr,
        .top_idx_ptr = r_idx.ptr,
        .top_weights_ptr = r_weights.ptr,
        .num_experts = 16,
        .top_k = 4,
        .prune_thresh = 0.05,
        .softmax_eps = 1e-10,
    });
    try dev.endCmd(&rn_cmd);
    try dev.awaitTimeline(try dev.submit(&rn_cmd));
    for (r_weights.host) |wv| try testing.expectEqual(@as(f32, 0.0), wv);

    // 3. `gemma4_moe_gate_up_geglu` + `gemma4_moe_down_sum` skip pruned (`w_e == 0.0`) & out-of-range IDs.
    const e_mlp: u32 = 32;
    const e_emb: u32 = 32;
    const e_num: u32 = 4;
    const e_gu_w = try arena.allocAligned(u32, e_num * (e_mlp * 2) * (e_emb / 8), 16);
    const e_gu_s = try arena.allocAligned(f32, e_num * (e_mlp * 2) * (e_emb / 32), 16);
    const e_d_w = try arena.allocAligned(u32, e_num * e_emb * (e_mlp / 8), 16);
    const e_d_s = try arena.allocAligned(f32, e_num * e_emb * (e_mlp / 32), 16);
    // Deliberately fill expert 0 scales with NaN while marking its weight 0.0; must NOT poison output.
    // Expert 2 uses 0x9999_9999 (all nibbles = 9 -> weight = +1 * scale) for a non-zero check.
    @memset(e_gu_w.host, 0x9999_9999);
    @memset(e_gu_s.host, 0.25);
    @memset(e_d_w.host, 0x9999_9999);
    @memset(e_d_s.host, 0.125);
    e_gu_s.host[0] = std.math.nan(f32);
    e_d_s.host[0] = std.math.nan(f32);

    const e_in = try arena.allocAligned(f32, e_emb, 16);
    for (e_in.host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1)) * 0.05;
    const e_idx = try arena.allocAligned(u32, 3, 16);
    const e_w = try arena.allocAligned(f32, 3, 16);
    e_idx.host[0] = 0;
    e_w.host[0] = 0.0; // pruned NaN expert
    e_idx.host[1] = 999; // out-of-range expert ID
    e_w.host[1] = 0.5;
    e_idx.host[2] = 2; // active valid expert
    e_w.host[2] = 0.75;

    const e_act = try arena.allocAligned(f32, 3 * e_mlp, 16);
    const e_out = try arena.allocAligned(f32, e_emb, 16);
    @memset(e_act.host, -99.0);
    @memset(e_out.host, -99.0);

    var m_cmd = try dev.beginCmd();
    errdefer m_cmd.deinit(&dev);
    try m_cmd.dispatch(pipes.moe_gate_up, DispatchDims.init(e_mlp / 4, 3, 1), m.MoeGateUpPush{
        .packed_ptr = e_gu_w.ptr,
        .scales_ptr = e_gu_s.ptr,
        .x_ptr = e_in.ptr,
        .top_idx_ptr = e_idx.ptr,
        .top_weights_ptr = e_w.ptr,
        .act_out_ptr = e_act.ptr,
        .expert_mlp_dim = e_mlp,
        .embed_dim = e_emb,
        .top_k = 3,
        .num_experts = e_num,
    });
    try m_cmd.barrier(.compute_to_compute);
    try m_cmd.dispatch(pipes.moe_down_sum, DispatchDims.linear(e_emb / 8), m.MoeDownSumPush{
        .packed_ptr = e_d_w.ptr,
        .scales_ptr = e_d_s.ptr,
        .act_ptr = e_act.ptr,
        .top_idx_ptr = e_idx.ptr,
        .top_weights_ptr = e_w.ptr,
        .out_ptr = e_out.ptr,
        .embed_dim = e_emb,
        .expert_mlp_dim = e_mlp,
        .top_k = 3,
        .num_experts = e_num,
    });
    try dev.endCmd(&m_cmd);
    try dev.awaitTimeline(try dev.submit(&m_cmd));

    for (0..e_mlp * 2) |i| try testing.expectEqual(@as(f32, 0.0), e_act.host[i]);
    // Compute exact expected output for active expert 2: all weights = +0.25 (gate/up) and +0.125 (down).
    var x_sum: f32 = 0.0;
    for (e_in.host) |v| x_sum += v;
    const g_val = x_sum * 0.25;
    const exp_act_val = (g_val / (1.0 + @exp(-1.702 * g_val))) * g_val;
    const exp_out_val = exp_act_val * @as(f32, @floatFromInt(e_mlp)) * 0.125 * 0.75;
    try testing.expect(@abs(exp_out_val) > 1.0);
    for (e_out.host) |v| {
        try testing.expect(!std.math.isNan(v));
        const tol = 1e-5 * @max(@as(f32, 1.0), @abs(exp_out_val));
        if (@abs(v - exp_out_val) >= tol) {
            std.debug.print("moe out mismatch: got={d} expected={d} diff={e:.2}\n", .{ v, exp_out_val, @abs(v - exp_out_val) });
            return error.MoeOutMismatch;
        }
    }

    // 4. `gemma4_rope_qknorm` partial RoPE (`head_dim = 16, rotary_pairs = 4, pos = 5`) leaves pairs [4..8) unrotated.
    const hd: u32 = 16;
    const rp_q = try arena.allocAligned(f32, hd, 16);
    const rp_k = try arena.allocAligned(f32, hd, 16);
    const rp_v = try arena.allocAligned(f32, hd, 16);
    const rp_qw = try arena.allocAligned(f32, hd, 16);
    const rp_kw = try arena.allocAligned(f32, hd, 16);
    const rp_kc = try arena.allocAligned(f32, 6 * hd, 16);
    const rp_vc = try arena.allocAligned(f32, 6 * hd, 16);
    for (0..hd) |i| {
        rp_q.host[i] = @as(f32, @floatFromInt(i + 1)) * 0.1;
        rp_k.host[i] = @as(f32, @floatFromInt(i + 3)) * 0.1;
        rp_v.host[i] = @as(f32, @floatFromInt(i + 5)) * 0.1;
        rp_qw.host[i] = 1.0 + @as(f32, @floatFromInt(i)) * 0.02;
        rp_kw.host[i] = 0.8 + @as(f32, @floatFromInt(i)) * 0.01;
    }
    var ref_q: [hd]f32 = undefined;
    var ref_k: [hd]f32 = undefined;
    var ref_v: [hd]f32 = undefined;
    m.cpuRmsNorm(rp_q.host, rp_qw.host, &ref_q, 1e-6, 1.0);
    m.cpuRmsNorm(rp_k.host, rp_kw.host, &ref_k, 1e-6, 1.0);
    m.cpuRmsNorm(rp_v.host, null, &ref_v, 1e-6, 1.0);
    m.cpuApplyRope(&ref_q, 1, hd, 4, 5, 10000.0);
    m.cpuApplyRope(&ref_k, 1, hd, 4, 5, 10000.0);

    var p_cmd = try dev.beginCmd();
    errdefer p_cmd.deinit(&dev);
    try p_cmd.dispatch(pipes.rope_qknorm, DispatchDims.linear(3), m.Gemma4RopeQkNormPush{
        .q_ptr = rp_q.ptr,
        .k_ptr = rp_k.ptr,
        .v_ptr = rp_v.ptr,
        .q_norm_ptr = rp_qw.ptr,
        .k_norm_ptr = rp_kw.ptr,
        .k_cache_ptr = rp_kc.ptr,
        .v_cache_ptr = rp_vc.ptr,
        .n_q_heads = 1,
        .n_kv_heads = 1,
        .head_dim = hd,
        .rotary_pairs = 4,
        .pos = 5,
        .eps = 1e-6,
        .inv_theta_log = -@log(@as(f32, 10000.0)) / @as(f32, @floatFromInt(hd / 2)),
    });
    try dev.endCmd(&p_cmd);
    try dev.awaitTimeline(try dev.submit(&p_cmd));

    for (0..hd) |i| {
        try testing.expect(@abs(rp_q.host[i] - ref_q[i]) < 1e-5);
        try testing.expect(@abs(rp_kc.host[5 * hd + i] - ref_k[i]) < 1e-5);
        try testing.expect(@abs(rp_vc.host[5 * hd + i] - ref_v[i]) < 1e-5);
    }

    // 5. `gemma4_rope_qknorm` GQA tight-buffer regression guard (`n_q_heads=4 > n_kv_heads=1`):
    //    Q heads 1..3 must never read past the end of standalone 1-head `v_buf`.
    const tight_usage: gpu.BufferUsage = .{
        .storage = true,
        .transfer_src = true,
        .transfer_dst = true,
        .host_visible = true,
        .host_coherent = true,
        .device_local = true,
    };
    var t_q = try dev.allocBufferAligned(f32, 4 * hd, 16, tight_usage);
    defer t_q.deinit(&dev);
    var t_k = try dev.allocBufferAligned(f32, hd, 16, tight_usage);
    defer t_k.deinit(&dev);
    var t_v = try dev.allocBufferAligned(f32, hd, 16, tight_usage);
    defer t_v.deinit(&dev);
    for (t_q.mappedSlice(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1)) * 0.05;
    for (t_k.mappedSlice(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 2)) * 0.05;
    for (t_v.mappedSlice(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 3)) * 0.05;
    var t_q_ref: [4 * hd]f32 = undefined;
    for (0..4) |h| {
        m.cpuRmsNorm(t_q.mappedSlice()[h * hd ..][0..hd], rp_qw.host, t_q_ref[h * hd ..][0..hd], 1e-6, 1.0);
    }
    m.cpuApplyRope(&t_q_ref, 4, hd, 4, 2, 10000.0);

    var t_cmd = try dev.beginCmd();
    errdefer t_cmd.deinit(&dev);
    try t_cmd.dispatch(pipes.rope_qknorm, DispatchDims.linear(6), m.Gemma4RopeQkNormPush{
        .q_ptr = t_q.devicePtr(),
        .k_ptr = t_k.devicePtr(),
        .v_ptr = t_v.devicePtr(),
        .q_norm_ptr = rp_qw.ptr,
        .k_norm_ptr = rp_kw.ptr,
        .k_cache_ptr = rp_kc.ptr,
        .v_cache_ptr = rp_vc.ptr,
        .n_q_heads = 4,
        .n_kv_heads = 1,
        .head_dim = hd,
        .rotary_pairs = 4,
        .pos = 2,
        .eps = 1e-6,
        .inv_theta_log = -@log(@as(f32, 10000.0)) / @as(f32, @floatFromInt(hd / 2)),
    });
    try dev.endCmd(&t_cmd);
    try dev.awaitTimeline(try dev.submit(&t_cmd));
    for (0..4 * hd) |i| {
        try testing.expect(@abs(t_q.mappedSlice()[i] - t_q_ref[i]) < 1e-5);
    }

    // 6. Bounds guards: `max_seq_len == 0`, `max_seq_len > 1024`, and `pos >= max_seq_len`.
    try testing.expectError(error.InvalidMaxSeqLen, m.CpuState.init(gpa, 0));
    try testing.expectError(error.InvalidMaxSeqLen, m.GpuActivations.init(&dev, 0));
    try testing.expectError(error.InvalidMaxSeqLen, m.GpuActivations.init(&dev, 1025));
    var tiny_act = try m.GpuActivations.init(&dev, 2);
    defer tiny_act.deinit(&dev);
    var dummy_w: m.LayerWeights = .{ .buf = .{} };
    var dummy_cpu = try m.CpuState.init(gpa, 2);
    defer dummy_cpu.deinit();
    var dummy_pool: m.CpuPool = undefined;
    try dummy_pool.init(1);
    defer dummy_pool.deinit();
    try testing.expectError(error.PosOutOfBounds, m.runGpuLayer0(&dev, &pipes, &dummy_w, &tiny_act, 2));
    try testing.expectError(error.PosOutOfBounds, m.runHybridLayer0(&dev, &dummy_pool, &pipes, &dummy_w, &tiny_act, &dummy_cpu, 2));
}

test "gemma4-moe: real weights zero-copy UMA 3-mode parity at pos=0 and pos=3" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    var pipes = try m.GpuPipelines.compileAndCreate(gpa, io, &dev, m.default_kernel_dir, m.default_spv_out_dir, null);
    defer pipes.deinit(&dev);

    var weights = try m.loadLayer0ZeroCopy(&dev, io, m.default_weights_path);
    defer weights.deinit(&dev);
    try testing.expectEqual(LayerOffsets.aligned_size, weights.buf.byteSize());

    var pool: m.CpuPool = undefined;
    try pool.init(MoEConfig.max_cpu_threads);
    defer pool.deinit();

    var cpu_st = try m.CpuState.init(gpa, 8);
    defer cpu_st.deinit();
    var gpu_act = try m.GpuActivations.init(&dev, 8);
    defer gpu_act.deinit(&dev);
    var hyb_act = try m.GpuActivations.init(&dev, 8);
    defer hyb_act.deinit(&dev);

    const cpu_out = try gpa.alloc(f32, MoEConfig.embed_dim);
    defer gpa.free(cpu_out);
    const embed = try gpa.alloc(f32, MoEConfig.embed_dim);
    defer gpa.free(embed);

    // Quick regression guard for `CpuPool.deinit()` (Linux futex wake requires signed i32 max).
    var pool_sum: [MoEConfig.max_cpu_threads]usize = @splat(0);
    const SumCtx = struct {
        out: []usize,
        fn run(raw: *anyopaque, wid: usize, _: usize) void {
            const c: *@This() = @ptrCast(@alignCast(raw));
            c.out[wid] = wid + 1;
        }
    };
    var sum_ctx: SumCtx = .{ .out = &pool_sum };
    pool.parallelRun(&sum_ctx, SumCtx.run);
    for (0..pool.total_workers) |wid| {
        try testing.expectEqual(wid + 1, pool_sum[wid]);
    }

    const tokens = [_]u32{ 2, 100, 105, 200 };
    for (tokens, 0..) |tok, pos_usize| {
        const pos: u32 = @intCast(pos_usize);
        try m.loadTokenEmbedding(io, m.default_embed_path, tok, embed);
        @memcpy(gpu_act.x_in.host, embed);
        @memcpy(hyb_act.x_in.host, embed);

        m.runCpuLayer0(&pool, &weights, &cpu_st, embed, pos, cpu_out);
        var cpu_top_idx: [MoEConfig.top_k_experts]u32 = undefined;
        var cpu_top_w: [MoEConfig.top_k_experts]f32 = undefined;
        @memcpy(&cpu_top_idx, &cpu_st.top_idx);
        @memcpy(&cpu_top_w, &cpu_st.top_weights);

        try m.runGpuLayer0(&dev, &pipes, &weights, &gpu_act, pos);
        _ = try m.runHybridLayer0(&dev, &pool, &pipes, &weights, &hyb_act, &cpu_st, pos);

        // Exact Top-8 expert IDs and pruned weights match between CPU, Pure GPU, and Hybrid.
        try testing.expectEqualSlices(u32, &cpu_top_idx, gpu_act.top_idx.host);
        try testing.expectEqualSlices(u32, &cpu_top_idx, hyb_act.top_idx.host);
        for (0..MoEConfig.top_k_experts) |k| {
            try testing.expect(@abs(cpu_top_w[k] - gpu_act.top_weights.host[k]) < 1e-5);
            try testing.expect(@abs(cpu_top_w[k] - hyb_act.top_weights.host[k]) < 1e-5);
        }

        const gpu_parity = m.computeParity(gpu_act.out.host, cpu_out);
        const hyb_parity = m.computeParity(hyb_act.out.host, cpu_out);
        try testing.expect(gpu_parity.cos_sim > 0.99999);
        try testing.expect(hyb_parity.cos_sim > 0.99999);
        try testing.expect(gpu_parity.max_abs_err < 1e-4);
        try testing.expect(hyb_parity.max_abs_err < 1e-4);

        const kv_off = pos_usize * MoEConfig.kv_dim;
        const k_parity = m.computeParity(
            gpu_act.k_cache.host[kv_off .. kv_off + MoEConfig.kv_dim],
            cpu_st.k_cache[kv_off .. kv_off + MoEConfig.kv_dim],
        );
        const v_parity = m.computeParity(
            gpu_act.v_cache.host[kv_off .. kv_off + MoEConfig.kv_dim],
            cpu_st.v_cache[kv_off .. kv_off + MoEConfig.kv_dim],
        );
        try testing.expect(k_parity.cos_sim > 0.999999);
        try testing.expect(v_parity.cos_sim > 0.999999);
    }
}
