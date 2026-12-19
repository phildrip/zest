//! End-to-end Transformer Decode Layer compiled from real `.zig` source kernels
//! via `./zest-out/bin/zest` (AIR -> ZestSSA -> SPIR-V 1.6, zero LLVM) and executed
//! live on AMD Radeon Graphics (RADV RENOIR) in a single chained `std.zest.gpu` `CmdBuf`.
//!
//! Pipeline recorded into one command buffer (12 dispatches, 8 compute barriers):
//!   RMSNorm -> Q/K/V Q4_0 GEMV -> RoPE(Q, K) -> Decode Attention ->
//!   O Q4_0 GEMV + Residual -> RMSNorm -> Gate/Up Q4_0 GEMV -> SwiGLU ->
//!   Down Q4_0 GEMV + Residual

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

const gpu = std.zest.gpu;
const Device = gpu.Device;
const DevicePtr = gpu.DevicePtr;
const DispatchDims = gpu.DispatchDims;
const GpuArena = gpu.GpuArena;

const out_dir = "/home/phil/scratch/zest-work/gpu_transformer";

const RmsNormPush = extern struct {
    x_ptr: DevicePtr(f32),
    w_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n: u32,
    eps: f32,
};

const Q4GemvPush = extern struct {
    qs_ptr: DevicePtr(u32),
    scales_ptr: DevicePtr(u32),
    x_ptr: DevicePtr(f32),
    residual_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n_in: u32,
    n_out: u32,
    add_residual: u32,
    pad: u32 = 0,
};

const RopePush = extern struct {
    q_ptr: DevicePtr(f32),
    k_ptr: DevicePtr(f32),
    n_q_heads: u32,
    n_k_heads: u32,
    head_dim: u32,
    pos: u32,
    inv_theta_log: f32,
    pad: u32 = 0,
};

const AttnDecodePush = extern struct {
    q_ptr: DevicePtr(f32),
    k_cache_ptr: DevicePtr(f32),
    v_cache_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    scale: f32,
    pad: u32 = 0,
};

const SwiGluPush = extern struct {
    gate_ptr: DevicePtr(f32),
    up_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n: u32,
    pad: u32 = 0,
};

const SharedEdgePush = extern struct {
    out_ptr: DevicePtr(f32),
    bias: f32,
    pad: u32 = 0,
};

const SubgroupSmokePush = extern struct {
    out_ptr: DevicePtr(u32),
    pad0: u32 = 0,
    pad1: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(RmsNormPush) == 32);
    std.debug.assert(@sizeOf(Q4GemvPush) == 56);
    std.debug.assert(@sizeOf(RopePush) == 40);
    std.debug.assert(@sizeOf(AttnDecodePush) == 56);
    std.debug.assert(@sizeOf(SwiGluPush) == 32);
    std.debug.assert(@sizeOf(SharedEdgePush) == 16);
    std.debug.assert(@sizeOf(SubgroupSmokePush) == 16);
}

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const CompileResult = struct {
    words: []u32,
    compile_ms: f64,
    stderr: []u8,

    fn deinit(self: *CompileResult, gpa: std.mem.Allocator) void {
        gpa.free(self.words);
        gpa.free(self.stderr);
        self.* = undefined;
    }
};

fn compileKernelSpv(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    spv_path: []const u8,
    env_flag: []const u8,
) !CompileResult {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var env_map: std.process.Environ.Map = .init(gpa);
    defer env_map.deinit();
    try env_map.put("ZEST_SSA_SPIRV", env_flag);
    try env_map.put("ZEST_SSA_STATS", "1");

    const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{spv_path});
    defer gpa.free(emit_arg);
    const cache_dir = out_dir ++ "/zig-cache";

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
    if (!ok) {
        std.debug.print("compile failed for {s} (ZEST_SSA_SPIRV={s}):\n{s}\n", .{ src_path, env_flag, res.stderr });
        return error.CompileFailed;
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
        .words = words,
        .compile_ms = compile_ms,
        .stderr = res.stderr,
    };
}

fn runCompileStats(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    spv_path: []const u8,
    env_flag: []const u8,
) ![]u8 {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var env_map: std.process.Environ.Map = .init(gpa);
    defer env_map.deinit();
    try env_map.put("ZEST_SSA_SPIRV", env_flag);
    try env_map.put("ZEST_SSA_STATS", "1");

    const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{spv_path});
    defer gpa.free(emit_arg);
    const cache_dir = out_dir ++ "/zig-cache";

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
    defer gpa.free(res.stdout);
    return res.stderr;
}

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

fn spirvLocalSize(words: []const u32) ?[3]u32 {
    var i: usize = 5;
    while (i < words.len) {
        const header = words[i];
        const wc: usize = header >> 16;
        const op: u16 = @truncate(header);
        if (wc == 0 or i + wc > words.len) break;
        if (op == 16 and wc == 6 and words[i + 2] == 17) {
            return .{ words[i + 3], words[i + 4], words[i + 5] };
        }
        i += wc;
    }
    return null;
}

fn spirvCountWorkgroupVars(words: []const u32) usize {
    var count: usize = 0;
    var i: usize = 5;
    while (i < words.len) {
        const header = words[i];
        const wc: usize = header >> 16;
        const op: u16 = @truncate(header);
        if (wc == 0 or i + wc > words.len) break;
        // OpVariable (59): [hdr, result_ty, result_id, storage_class, ...] where Workgroup == 4
        if (op == 59 and wc >= 4 and words[i + 3] == 4) {
            count += 1;
        }
        i += wc;
    }
    return count;
}

const Q4Matrix = struct {
    qs: gpu.ArenaSlice(u32),
    scales: gpu.ArenaSlice(u32),
    n_in: u32,
    n_out: u32,
};

fn q4MatrixBytes(n_in: usize, n_out: usize) usize {
    const n_blocks = n_in / 32;
    const total_blocks = n_out * n_blocks;
    const qs_bytes = total_blocks * 4 * @sizeOf(u32);
    const scale_words = (total_blocks + 1) / 2;
    const scale_bytes = scale_words * @sizeOf(u32);
    return std.mem.alignForward(usize, qs_bytes, 16) + std.mem.alignForward(usize, scale_bytes, 16);
}

fn allocAndFillQ4Matrix(
    arena: *GpuArena,
    rand: std.Random,
    n_in: u32,
    n_out: u32,
) !Q4Matrix {
    const n_blocks: usize = n_in / 32;
    const total_blocks: usize = @as(usize, n_out) * n_blocks;
    const qs = try arena.allocAligned(u32, total_blocks * 4, 16);
    const scales = try arena.allocAligned(u32, (total_blocks + 1) / 2, 16);
    @memset(scales.host, 0);

    // Scale weights by 1/sqrt(n_in) so full-layer outputs stay ~O(1) without saturation.
    const base_scale: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt(n_in)));
    for (0..n_out) |row| {
        const row_blk_base = row * n_blocks;
        const row_qs_base = row_blk_base * 4;
        for (0..n_blocks) |blk| {
            const global_blk = row_blk_base + blk;
            const mag = @as(f32, @floatFromInt(rand.intRangeAtMost(u32, 1, 8))) * 0.25;
            const sign: f32 = if (rand.boolean()) 1.0 else -1.0;
            const d_f16: f16 = @floatCast(sign * mag * base_scale);
            const d_bits: u16 = @bitCast(d_f16);
            scales.host[global_blk >> 1] |= @as(u32, d_bits) << @as(u5, @intCast((global_blk & 1) << 4));

            for (0..4) |w| {
                var packed_w: u32 = 0;
                for (0..8) |j| {
                    const q: u32 = rand.intRangeAtMost(u32, 0, 15);
                    packed_w |= q << @as(u5, @intCast(j * 4));
                }
                qs.host[row_qs_base + w * n_blocks + blk] = packed_w;
            }
        }
    }

    return .{
        .qs = qs,
        .scales = scales,
        .n_in = n_in,
        .n_out = n_out,
    };
}

fn cpuRmsNorm(x: []const f32, w: []const f32, out: []f32, eps: f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const inv_rms = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, w, out) |xv, wv, *ov| {
        ov.* = xv * inv_rms * wv;
    }
}

fn cpuQ4Gemv(mat: Q4Matrix, x: []const f32, residual: ?[]const f32, out: []f32) void {
    const n_blocks: usize = mat.n_in / 32;
    for (0..mat.n_out) |row| {
        const row_blk_base = row * n_blocks;
        const row_qs_base = row_blk_base * 4;
        var acc: f32 = 0.0;
        for (0..n_blocks) |blk| {
            const global_blk = row_blk_base + blk;
            const scale_word = mat.scales.host[global_blk >> 1];
            const h: u16 = @truncate(scale_word >> @as(u5, @intCast((global_blk & 1) << 4)));
            const d: f32 = @floatCast(@as(f16, @bitCast(h)));

            var q_dot: f32 = 0.0;
            var x_sum: f32 = 0.0;
            const blk_x_base = blk * 32;
            for (0..4) |w| {
                const packed_q = mat.qs.host[row_qs_base + w * n_blocks + blk];
                const x_base = blk_x_base + w * 8;
                for (0..8) |j| {
                    const q: f32 = @floatFromInt((packed_q >> @as(u5, @intCast(j * 4))) & 0xf);
                    const xv = x[x_base + j];
                    q_dot += q * xv;
                    x_sum += xv;
                }
            }
            acc += (q_dot - 8.0 * x_sum) * d;
        }
        out[row] = if (residual) |res| acc + res[row] else acc;
    }
}

fn cpuRope(vec: []f32, n_heads: u32, head_dim: u32, pos: u32, theta_base: f32) void {
    const half_dim = head_dim / 2;
    const inv_theta_log = -2.0 * @log(theta_base) / @as(f32, @floatFromInt(head_dim));
    for (0..n_heads) |h| {
        const base = h * head_dim;
        for (0..half_dim) |i| {
            const freq = @exp(@as(f32, @floatFromInt(i)) * inv_theta_log);
            const angle = @as(f32, @floatFromInt(pos)) * freq;
            const c = @cos(angle);
            const s = @sin(angle);
            const x0 = vec[base + i];
            const x1 = vec[base + i + half_dim];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + i + half_dim] = x0 * s + x1 * c;
        }
    }
}

fn cpuAttnDecode(
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    out: []f32,
    scores: []f32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    scale: f32,
) void {
    const kv_dim: usize = n_kv_heads * head_dim;
    const group_ratio = n_heads / n_kv_heads;
    for (0..n_heads) |qh| {
        const kvh = qh / group_ratio;
        const q_base = qh * head_dim;
        const kv_head_off = kvh * head_dim;
        var max_s: f32 = -std.math.floatMax(f32);
        for (0..seq_len) |t| {
            const k_base = t * kv_dim + kv_head_off;
            var dot: f32 = 0.0;
            for (0..head_dim) |d| dot += q[q_base + d] * k_cache[k_base + d];
            const s = dot * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }
        var sum: f32 = 0.0;
        for (0..seq_len) |t| {
            const e = @exp(scores[t] - max_s);
            scores[t] = e;
            sum += e;
        }
        const inv_sum = 1.0 / sum;
        for (0..head_dim) |d| {
            var acc: f32 = 0.0;
            for (0..seq_len) |t| {
                acc += scores[t] * v_cache[t * kv_dim + kv_head_off + d];
            }
            out[q_base + d] = acc * inv_sum;
        }
    }
}

fn cpuSwiGlu(gate: []const f32, up: []const f32, out: []f32) void {
    for (gate, up, out) |g, u, *o| {
        o.* = (g / (1.0 + @exp(-g))) * u;
    }
}

fn cosineSim(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const af: f64 = av;
        const bf: f64 = bv;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    return dot / (@sqrt(na) * @sqrt(nb));
}

const LayerPipes = struct {
    rmsnorm: gpu.Pipeline,
    q4_gemv: gpu.Pipeline,
    rope: gpu.Pipeline,
    attn: gpu.Pipeline,
    swiglu: gpu.Pipeline,
};

const LayerDims = struct {
    hidden: u32,
    ffn: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    eps: f32,
    inv_theta_log: f32,
    attn_scale: f32,
};

fn recordTransformerLayer(
    cmd: *gpu.CmdBuf,
    pipes: LayerPipes,
    d: LayerDims,
    w_q: Q4Matrix,
    w_k: Q4Matrix,
    w_v: Q4Matrix,
    w_o: Q4Matrix,
    w_gate: Q4Matrix,
    w_up: Q4Matrix,
    w_down: Q4Matrix,
    rms_attn_w: DevicePtr(f32),
    rms_ffn_w: DevicePtr(f32),
    x_in: DevicePtr(f32),
    x_norm: DevicePtr(f32),
    q_buf: DevicePtr(f32),
    k_cache: DevicePtr(f32),
    v_cache: DevicePtr(f32),
    attn_out: DevicePtr(f32),
    h1_buf: DevicePtr(f32),
    h1_norm: DevicePtr(f32),
    gate_buf: DevicePtr(f32),
    up_buf: DevicePtr(f32),
    ffn_mid: DevicePtr(f32),
    out_buf: DevicePtr(f32),
) !void {
    const kv_dim: u32 = d.n_kv_heads * d.head_dim;
    const pos: u32 = d.seq_len - 1;
    const k_pos_ptr = k_cache.offset(@as(usize, pos) * kv_dim);
    const v_pos_ptr = v_cache.offset(@as(usize, pos) * kv_dim);

    // 1. Pre-attention RMSNorm
    try cmd.dispatch(pipes.rmsnorm, DispatchDims.linear(1), RmsNormPush{
        .x_ptr = x_in,
        .w_ptr = rms_attn_w,
        .out_ptr = x_norm,
        .n = d.hidden,
        .eps = d.eps,
    });
    try cmd.barrier(.compute_to_compute);

    // 2. Q / K / V Q4_0 projections (K, V write directly into KV cache slot `pos`; 4 rows/workgroup).
    try cmd.dispatch(pipes.q4_gemv, DispatchDims.linear(@divCeil(d.hidden, 8)), Q4GemvPush{
        .qs_ptr = w_q.qs.ptr,
        .scales_ptr = w_q.scales.ptr,
        .x_ptr = x_norm,
        .residual_ptr = .null_ptr,
        .out_ptr = q_buf,
        .n_in = d.hidden,
        .n_out = d.hidden,
        .add_residual = 0,
    });
    try cmd.dispatch(pipes.q4_gemv, DispatchDims.linear(@divCeil(kv_dim, 8)), Q4GemvPush{
        .qs_ptr = w_k.qs.ptr,
        .scales_ptr = w_k.scales.ptr,
        .x_ptr = x_norm,
        .residual_ptr = .null_ptr,
        .out_ptr = k_pos_ptr,
        .n_in = d.hidden,
        .n_out = kv_dim,
        .add_residual = 0,
    });
    try cmd.dispatch(pipes.q4_gemv, DispatchDims.linear(@divCeil(kv_dim, 8)), Q4GemvPush{
        .qs_ptr = w_v.qs.ptr,
        .scales_ptr = w_v.scales.ptr,
        .x_ptr = x_norm,
        .residual_ptr = .null_ptr,
        .out_ptr = v_pos_ptr,
        .n_in = d.hidden,
        .n_out = kv_dim,
        .add_residual = 0,
    });
    try cmd.barrier(.compute_to_compute);

    // 3. In-place RoPE on Q and the newly appended K slot.
    const total_rope_pairs = (d.n_heads + d.n_kv_heads) * (d.head_dim / 2);
    try cmd.dispatch(pipes.rope, DispatchDims.linear(@divCeil(total_rope_pairs, 64)), RopePush{
        .q_ptr = q_buf,
        .k_ptr = k_pos_ptr,
        .n_q_heads = d.n_heads,
        .n_k_heads = d.n_kv_heads,
        .head_dim = d.head_dim,
        .pos = pos,
        .inv_theta_log = d.inv_theta_log,
    });
    try cmd.barrier(.compute_to_compute);

    // 4. Single-token decode attention over KV cache [0..seq_len).
    try cmd.dispatch(pipes.attn, DispatchDims.linear(d.n_heads), AttnDecodePush{
        .q_ptr = q_buf,
        .k_cache_ptr = k_cache,
        .v_cache_ptr = v_cache,
        .out_ptr = attn_out,
        .n_heads = d.n_heads,
        .n_kv_heads = d.n_kv_heads,
        .head_dim = d.head_dim,
        .seq_len = d.seq_len,
        .scale = d.attn_scale,
    });
    try cmd.barrier(.compute_to_compute);

    // 5. Output projection + residual add into h1.
    try cmd.dispatch(pipes.q4_gemv, DispatchDims.linear(@divCeil(d.hidden, 8)), Q4GemvPush{
        .qs_ptr = w_o.qs.ptr,
        .scales_ptr = w_o.scales.ptr,
        .x_ptr = attn_out,
        .residual_ptr = x_in,
        .out_ptr = h1_buf,
        .n_in = d.hidden,
        .n_out = d.hidden,
        .add_residual = 1,
    });
    try cmd.barrier(.compute_to_compute);

    // 6. Pre-FFN RMSNorm.
    try cmd.dispatch(pipes.rmsnorm, DispatchDims.linear(1), RmsNormPush{
        .x_ptr = h1_buf,
        .w_ptr = rms_ffn_w,
        .out_ptr = h1_norm,
        .n = d.hidden,
        .eps = d.eps,
    });
    try cmd.barrier(.compute_to_compute);

    // 7. FFN Gate + Up Q4_0 projections.
    try cmd.dispatch(pipes.q4_gemv, DispatchDims.linear(@divCeil(d.ffn, 8)), Q4GemvPush{
        .qs_ptr = w_gate.qs.ptr,
        .scales_ptr = w_gate.scales.ptr,
        .x_ptr = h1_norm,
        .residual_ptr = .null_ptr,
        .out_ptr = gate_buf,
        .n_in = d.hidden,
        .n_out = d.ffn,
        .add_residual = 0,
    });
    try cmd.dispatch(pipes.q4_gemv, DispatchDims.linear(@divCeil(d.ffn, 8)), Q4GemvPush{
        .qs_ptr = w_up.qs.ptr,
        .scales_ptr = w_up.scales.ptr,
        .x_ptr = h1_norm,
        .residual_ptr = .null_ptr,
        .out_ptr = up_buf,
        .n_in = d.hidden,
        .n_out = d.ffn,
        .add_residual = 0,
    });
    try cmd.barrier(.compute_to_compute);

    // 8. SwiGLU activation.
    try cmd.dispatch(pipes.swiglu, DispatchDims.linear(@divCeil(d.ffn, 64)), SwiGluPush{
        .gate_ptr = gate_buf,
        .up_ptr = up_buf,
        .out_ptr = ffn_mid,
        .n = d.ffn,
    });
    try cmd.barrier(.compute_to_compute);

    // 9. FFN Down projection + residual add into out.
    try cmd.dispatch(pipes.q4_gemv, DispatchDims.linear(@divCeil(d.hidden, 8)), Q4GemvPush{
        .qs_ptr = w_down.qs.ptr,
        .scales_ptr = w_down.scales.ptr,
        .x_ptr = ffn_mid,
        .residual_ptr = h1_buf,
        .out_ptr = out_buf,
        .n_in = d.ffn,
        .n_out = d.hidden,
        .add_residual = 1,
    });
}

test "gpu-transformer: 5 real .zig kernels -> SPIR-V 1.6 -> live AMD RADV full decode layer" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;

    const specs = [_]struct {
        name: []const u8,
        src: []const u8,
        spv: []const u8,
        want_gnu: bool,
        want_wg_vars: usize,
    }{
        .{ .name = "rmsnorm.zig", .src = "benchmarks/gpu_kernels_src/rmsnorm.zig", .spv = out_dir ++ "/rmsnorm.spv", .want_gnu = true, .want_wg_vars = 1 },
        .{ .name = "q4_0_gemv.zig", .src = "benchmarks/gpu_kernels_src/q4_0_gemv.zig", .spv = out_dir ++ "/q4_0_gemv.spv", .want_gnu = true, .want_wg_vars = 1 },
        .{ .name = "rope.zig", .src = "benchmarks/gpu_kernels_src/rope.zig", .spv = out_dir ++ "/rope.spv", .want_gnu = false, .want_wg_vars = 0 },
        .{ .name = "attention_decode.zig", .src = "benchmarks/gpu_kernels_src/attention_decode.zig", .spv = out_dir ++ "/attention_decode.spv", .want_gnu = true, .want_wg_vars = 2 },
        .{ .name = "swiglu.zig", .src = "benchmarks/gpu_kernels_src/swiglu.zig", .spv = out_dir ++ "/swiglu.spv", .want_gnu = false, .want_wg_vars = 0 },
    };

    var compiled: [specs.len]CompileResult = undefined;
    var compiled_n: usize = 0;
    defer for (0..compiled_n) |i| compiled[i].deinit(gpa);

    std.debug.print("\n[GPU TRANSFORMER] Compiling 5 real .zig kernels (zero LLVM, ZEST_SSA_SPIRV=1):\n", .{});
    for (specs, 0..) |spec, i| {
        compiled[i] = try compileKernelSpv(gpa, io, spec.src, spec.spv, "1");
        compiled_n += 1;
        const w = compiled[i].words;

        try testing.expect(std.mem.indexOf(u8, compiled[i].stderr, "ZEST_SSA compiled (spirv)") != null);
        try testing.expectEqual(@as(u32, 0x07230203), w[0]);
        try testing.expectEqual(@as(u32, 0x00010600), w[1]);
        try testing.expectEqual(@as(?[3]u32, .{ 64, 1, 1 }), spirvLocalSize(w));
        try testing.expect(spirvHasCapability(w, 1)); // Shader
        try testing.expect(spirvHasCapability(w, 11)); // Int64
        try testing.expect(spirvHasCapability(w, 5347)); // PhysicalStorageBufferAddresses
        try testing.expect(!spirvHasCapability(w, 10)); // Float64
        try testing.expect(!spirvHasCapability(w, 39)); // Int8
        try testing.expect(!spirvHasCapability(w, 22)); // Int16
        try testing.expectEqual(spec.want_gnu, spirvHasCapability(w, 61)); // GroupNonUniform
        try testing.expectEqual(spec.want_wg_vars, spirvCountWorkgroupVars(w));

        std.debug.print("  {s:<22} words={d:<5} wg_vars={d} compile={d:.1} ms\n", .{
            spec.name,
            w.len,
            spec.want_wg_vars,
            compiled[i].compile_ms,
        });
    }

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();
    const info = dev.deviceInfo();
    try testing.expect(std.mem.indexOf(u8, info.name(), "llvmpipe") == null);

    const dims: LayerDims = .{
        .hidden = 2048,
        .ffn = 5632,
        .n_heads = 16,
        .n_kv_heads = 16,
        .head_dim = 128,
        .seq_len = 128,
        .eps = 1e-5,
        .inv_theta_log = -2.0 * @log(@as(f32, 10000.0)) / 128.0,
        .attn_scale = 1.0 / @sqrt(@as(f32, 128.0)),
    };
    const kv_dim: usize = dims.n_kv_heads * dims.head_dim;

    // Exact capacity calculation with generous alignment headroom for one GpuArena slab.
    const weight_bytes =
        q4MatrixBytes(dims.hidden, dims.hidden) * 4 +
        q4MatrixBytes(dims.hidden, dims.ffn) * 2 +
        q4MatrixBytes(dims.ffn, dims.hidden);
    const kv_bytes = std.mem.alignForward(usize, dims.seq_len * kv_dim * @sizeOf(f32), 16) * 2;
    const act_bytes = 2 * 1024 * 1024;
    var arena = try GpuArena.initAlloc(&dev, weight_bytes + kv_bytes + act_bytes, 16, .{});
    defer arena.deinit(&dev);

    var rng = std.Random.DefaultPrng.init(0xD0DE1A11);
    const rand = rng.random();

    const w_q = try allocAndFillQ4Matrix(&arena, rand, dims.hidden, dims.hidden);
    const w_k = try allocAndFillQ4Matrix(&arena, rand, dims.hidden, dims.n_kv_heads * dims.head_dim);
    const w_v = try allocAndFillQ4Matrix(&arena, rand, dims.hidden, dims.n_kv_heads * dims.head_dim);
    const w_o = try allocAndFillQ4Matrix(&arena, rand, dims.hidden, dims.hidden);
    const w_gate = try allocAndFillQ4Matrix(&arena, rand, dims.hidden, dims.ffn);
    const w_up = try allocAndFillQ4Matrix(&arena, rand, dims.hidden, dims.ffn);
    const w_down = try allocAndFillQ4Matrix(&arena, rand, dims.ffn, dims.hidden);

    const rms_attn_w = try arena.allocAligned(f32, dims.hidden, 16);
    const rms_ffn_w = try arena.allocAligned(f32, dims.hidden, 16);
    const x_in = try arena.allocAligned(f32, dims.hidden, 16);
    const k_cache = try arena.allocAligned(f32, dims.seq_len * kv_dim, 16);
    const v_cache = try arena.allocAligned(f32, dims.seq_len * kv_dim, 16);

    const x_norm = try arena.allocAligned(f32, dims.hidden, 16);
    const q_buf = try arena.allocAligned(f32, dims.hidden, 16);
    const attn_out = try arena.allocAligned(f32, dims.hidden, 16);
    const h1_buf = try arena.allocAligned(f32, dims.hidden, 16);
    const h1_norm = try arena.allocAligned(f32, dims.hidden, 16);
    const gate_buf = try arena.allocAligned(f32, dims.ffn, 16);
    const up_buf = try arena.allocAligned(f32, dims.ffn, 16);
    const ffn_mid = try arena.allocAligned(f32, dims.ffn, 16);
    const out_buf = try arena.allocAligned(f32, dims.hidden, 16);

    for (rms_attn_w.host) |*v| v.* = 0.75 + @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -25, 25))) * 0.01;
    for (rms_ffn_w.host) |*v| v.* = 0.85 + @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -25, 25))) * 0.01;
    for (x_in.host) |*v| v.* = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -150, 150))) * 0.01;
    for (k_cache.host) |*v| v.* = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -100, 100))) * 0.01;
    for (v_cache.host) |*v| v.* = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -100, 100))) * 0.01;
    @memset(out_buf.host, -777.0);

    // Snapshot KV cache for CPU reference before GPU updates slot `pos = seq_len - 1`.
    const k_cpu = try gpa.dupe(f32, k_cache.host);
    defer gpa.free(k_cpu);
    const v_cpu = try gpa.dupe(f32, v_cache.host);
    defer gpa.free(v_cpu);

    var p_rms = try dev.createComputePipeline(.{ .spirv = .{ .words = compiled[0].words, .entry_point = "main", .push_const_size = @sizeOf(RmsNormPush) } });
    defer dev.destroyPipeline(&p_rms);
    var p_q4 = try dev.createComputePipeline(.{ .spirv = .{ .words = compiled[1].words, .entry_point = "main", .push_const_size = @sizeOf(Q4GemvPush) } });
    defer dev.destroyPipeline(&p_q4);
    var p_rope = try dev.createComputePipeline(.{ .spirv = .{ .words = compiled[2].words, .entry_point = "main", .push_const_size = @sizeOf(RopePush) } });
    defer dev.destroyPipeline(&p_rope);
    var p_attn = try dev.createComputePipeline(.{ .spirv = .{ .words = compiled[3].words, .entry_point = "main", .push_const_size = @sizeOf(AttnDecodePush) } });
    defer dev.destroyPipeline(&p_attn);
    var p_swi = try dev.createComputePipeline(.{ .spirv = .{ .words = compiled[4].words, .entry_point = "main", .push_const_size = @sizeOf(SwiGluPush) } });
    defer dev.destroyPipeline(&p_swi);

    const pipes: LayerPipes = .{
        .rmsnorm = p_rms,
        .q4_gemv = p_q4,
        .rope = p_rope,
        .attn = p_attn,
        .swiglu = p_swi,
    };

    // Correctness pass: single CmdBuf, single submit, single awaitTimeline.
    {
        var cmd = try dev.beginCmd();
        try recordTransformerLayer(
            &cmd,
            pipes,
            dims,
            w_q,
            w_k,
            w_v,
            w_o,
            w_gate,
            w_up,
            w_down,
            rms_attn_w.ptr,
            rms_ffn_w.ptr,
            x_in.ptr,
            x_norm.ptr,
            q_buf.ptr,
            k_cache.ptr,
            v_cache.ptr,
            attn_out.ptr,
            h1_buf.ptr,
            h1_norm.ptr,
            gate_buf.ptr,
            up_buf.ptr,
            ffn_mid.ptr,
            out_buf.ptr,
        );
        try dev.endCmd(&cmd);
        const ticket = try dev.submit(&cmd);
        try dev.awaitTimeline(ticket);
    }

    // Pure-Zig CPU reference.
    const ref_x_norm = try gpa.alloc(f32, dims.hidden);
    defer gpa.free(ref_x_norm);
    const ref_q = try gpa.alloc(f32, dims.hidden);
    defer gpa.free(ref_q);
    const ref_attn = try gpa.alloc(f32, dims.hidden);
    defer gpa.free(ref_attn);
    const ref_scores = try gpa.alloc(f32, dims.seq_len);
    defer gpa.free(ref_scores);
    const ref_h1 = try gpa.alloc(f32, dims.hidden);
    defer gpa.free(ref_h1);
    const ref_h1_norm = try gpa.alloc(f32, dims.hidden);
    defer gpa.free(ref_h1_norm);
    const ref_gate = try gpa.alloc(f32, dims.ffn);
    defer gpa.free(ref_gate);
    const ref_up = try gpa.alloc(f32, dims.ffn);
    defer gpa.free(ref_up);
    const ref_mid = try gpa.alloc(f32, dims.ffn);
    defer gpa.free(ref_mid);
    const ref_out = try gpa.alloc(f32, dims.hidden);
    defer gpa.free(ref_out);

    const pos: usize = dims.seq_len - 1;
    const k_pos_cpu = k_cpu[pos * kv_dim ..][0..kv_dim];
    const v_pos_cpu = v_cpu[pos * kv_dim ..][0..kv_dim];

    cpuRmsNorm(x_in.host, rms_attn_w.host, ref_x_norm, dims.eps);
    cpuQ4Gemv(w_q, ref_x_norm, null, ref_q);
    cpuQ4Gemv(w_k, ref_x_norm, null, k_pos_cpu);
    cpuQ4Gemv(w_v, ref_x_norm, null, v_pos_cpu);
    cpuRope(ref_q, dims.n_heads, dims.head_dim, @intCast(pos), 10000.0);
    cpuRope(k_pos_cpu, dims.n_kv_heads, dims.head_dim, @intCast(pos), 10000.0);
    cpuAttnDecode(ref_q, k_cpu, v_cpu, ref_attn, ref_scores, dims.n_heads, dims.n_kv_heads, dims.head_dim, dims.seq_len, dims.attn_scale);
    cpuQ4Gemv(w_o, ref_attn, x_in.host, ref_h1);
    cpuRmsNorm(ref_h1, rms_ffn_w.host, ref_h1_norm, dims.eps);
    cpuQ4Gemv(w_gate, ref_h1_norm, null, ref_gate);
    cpuQ4Gemv(w_up, ref_h1_norm, null, ref_up);
    cpuSwiGlu(ref_gate, ref_up, ref_mid);
    cpuQ4Gemv(w_down, ref_mid, ref_h1, ref_out);

    var max_abs_err: f32 = 0.0;
    for (out_buf.host, ref_out) |gv, rv| {
        try testing.expect(std.math.isFinite(gv));
        const err = @abs(gv - rv);
        if (err > max_abs_err) max_abs_err = err;
    }
    const cos_sim = cosineSim(out_buf.host, ref_out);
    try testing.expect(cos_sim > 0.99999);
    try testing.expect(max_abs_err < 1e-4);

    // Also verify freshly appended K (post-RoPE) and V slots match CPU reference.
    var kv_max_err: f32 = 0.0;
    for (k_cache.host[pos * kv_dim ..][0..kv_dim], k_pos_cpu) |gv, rv| {
        kv_max_err = @max(kv_max_err, @abs(gv - rv));
    }
    for (v_cache.host[pos * kv_dim ..][0..kv_dim], v_pos_cpu) |gv, rv| {
        kv_max_err = @max(kv_max_err, @abs(gv - rv));
    }
    try testing.expect(kv_max_err < 1e-4);

    // Benchmark 30 warmed-up iterations (5 warmup + 30 timed) of the chained layer.
    const warmup: usize = 5;
    const iters: usize = 30;
    for (0..warmup) |_| {
        var cmd = try dev.beginCmd();
        try recordTransformerLayer(
            &cmd,
            pipes,
            dims,
            w_q,
            w_k,
            w_v,
            w_o,
            w_gate,
            w_up,
            w_down,
            rms_attn_w.ptr,
            rms_ffn_w.ptr,
            x_in.ptr,
            x_norm.ptr,
            q_buf.ptr,
            k_cache.ptr,
            v_cache.ptr,
            attn_out.ptr,
            h1_buf.ptr,
            h1_norm.ptr,
            gate_buf.ptr,
            up_buf.ptr,
            ffn_mid.ptr,
            out_buf.ptr,
        );
        try dev.endCmd(&cmd);
        const ticket = try dev.submit(&cmd);
        try dev.awaitTimeline(ticket);
    }

    const t0 = nowNs();
    for (0..iters) |_| {
        var cmd = try dev.beginCmd();
        try recordTransformerLayer(
            &cmd,
            pipes,
            dims,
            w_q,
            w_k,
            w_v,
            w_o,
            w_gate,
            w_up,
            w_down,
            rms_attn_w.ptr,
            rms_ffn_w.ptr,
            x_in.ptr,
            x_norm.ptr,
            q_buf.ptr,
            k_cache.ptr,
            v_cache.ptr,
            attn_out.ptr,
            h1_buf.ptr,
            h1_norm.ptr,
            gate_buf.ptr,
            up_buf.ptr,
            ffn_mid.ptr,
            out_buf.ptr,
        );
        try dev.endCmd(&cmd);
        const ticket = try dev.submit(&cmd);
        try dev.awaitTimeline(ticket);
    }
    const avg_ns: f64 = @as(f64, @floatFromInt(nowNs() - t0)) / @as(f64, @floatFromInt(iters));
    const avg_ms: f64 = avg_ns / 1_000_000.0;

    // Exact Q4_0 DRAM weight payload (18B per 32 weights) + KV cache read in attention.
    const total_weights: usize =
        @as(usize, dims.hidden) * dims.hidden * 4 +
        @as(usize, dims.hidden) * dims.ffn * 3;
    const q4_bytes_exact: usize = (total_weights / 32) * 18;
    const kv_read_bytes: usize = 2 * @as(usize, dims.seq_len) * kv_dim * @sizeOf(f32);
    const rms_bytes: usize = 2 * @as(usize, dims.hidden) * @sizeOf(f32);
    const eff_dram_bytes: f64 = @floatFromInt(q4_bytes_exact + kv_read_bytes + rms_bytes);
    const eff_gbps: f64 = eff_dram_bytes / avg_ns;
    const proj_tok_s_22l: f64 = 1000.0 / (avg_ms * 22.0);

    std.debug.print(
        "[GPU TRANSFORMER] {s}: hidden={d} ffn={d} heads={d} hd={d} seq={d} | " ++
            "ms/layer={d:.3} | q4+kv+rms={d:.2} MiB | eff_bw={d:.2} GB/s | proj_22L={d:.1} tok/s | " ++
            "max_err={e:.2} kv_err={e:.2} cos_sim={d:.8}\n",
        .{
            info.name(),
            dims.hidden,
            dims.ffn,
            dims.n_heads,
            dims.head_dim,
            dims.seq_len,
            avg_ms,
            eff_dram_bytes / (1024.0 * 1024.0),
            eff_gbps,
            proj_tok_s_22l,
            max_abs_err,
            kv_max_err,
            cos_sim,
        },
    );
}

test "gpu-transformer: uniformity rejection, intrinsic signature guards, shared offsets, subgroup smoke" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    // 1. Divergent workgroup barrier must be statically rejected by gpu_uniformity.verify.
    const div_stderr = try runCompileStats(
        gpa,
        io,
        "benchmarks/gpu_kernels_src/divergent_barrier.zig",
        out_dir ++ "/divergent_barrier.spv",
        "1",
    );
    defer gpa.free(div_stderr);
    try testing.expect(std.mem.indexOf(u8, div_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, div_stderr, "DivergentWorkgroupBarrier") != null);

    // 2. Wrong signature on `__zest_gpu_subgroup_fadd(f64) f64` must fall back with `gpu_intrinsic_sig`.
    const bad_fadd_src = out_dir ++ "/bad_fadd.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = bad_fadd_src,
        .data =
        \\extern fn __zest_gpu_subgroup_fadd(x: f64) f64;
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    _ = __zest_gpu_subgroup_fadd(1.0);
        \\}
        ,
    });
    const bad_fadd_stderr = try runCompileStats(gpa, io, bad_fadd_src, out_dir ++ "/bad_fadd.spv", "1");
    defer gpa.free(bad_fadd_stderr);
    try testing.expect(std.mem.indexOf(u8, bad_fadd_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, bad_fadd_stderr, "gpu_intrinsic_sig") != null);

    // 3. Wrong return signedness on `__zest_gpu_subgroup_lane_id() i32` must fall back.
    const bad_lane_src = out_dir ++ "/bad_lane.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = bad_lane_src,
        .data =
        \\extern fn __zest_gpu_subgroup_lane_id() i32;
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    _ = __zest_gpu_subgroup_lane_id();
        \\}
        ,
    });
    const bad_lane_stderr = try runCompileStats(gpa, io, bad_lane_src, out_dir ++ "/bad_lane.spv", "1");
    defer gpa.free(bad_lane_stderr);
    try testing.expect(std.mem.indexOf(u8, bad_lane_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, bad_lane_stderr, "gpu_intrinsic_sig") != null);

    // 4. Non-array `addrspace(.shared)` extern must fall back with `shared_non_array`.
    const bad_shared_src = out_dir ++ "/bad_shared.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = bad_shared_src,
        .data =
        \\const s = @extern(*addrspace(.shared) f32, .{ .name = "s" });
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    s.* = 1.0;
        \\}
        ,
    });
    const bad_shared_stderr = try runCompileStats(gpa, io, bad_shared_src, out_dir ++ "/bad_shared.spv", "1");
    defer gpa.free(bad_shared_stderr);
    try testing.expect(std.mem.indexOf(u8, bad_shared_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, bad_shared_stderr, "shared_non_array") != null);

    // 4b. Library-qualified extern (`extern "other"`) and wrong calling convention on `__zest_gpu_*` must fail.
    const bad_lib_src = out_dir ++ "/bad_lib_intrinsic.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = bad_lib_src,
        .data =
        \\extern "other" fn __zest_gpu_barrier_wg() void;
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    __zest_gpu_barrier_wg();
        \\}
        ,
    });
    const bad_lib_stderr = try runCompileStats(gpa, io, bad_lib_src, out_dir ++ "/bad_lib_intrinsic.spv", "1");
    defer gpa.free(bad_lib_stderr);
    try testing.expect(std.mem.indexOf(u8, bad_lib_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, bad_lib_stderr, "cannot be satisfied") != null);

    const bad_cc_src = out_dir ++ "/bad_cc_intrinsic.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = bad_cc_src,
        .data =
        \\extern fn __zest_gpu_barrier_wg() callconv(.auto) void;
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    __zest_gpu_barrier_wg();
        \\}
        ,
    });
    const bad_cc_stderr = try runCompileStats(gpa, io, bad_cc_src, out_dir ++ "/bad_cc_intrinsic.spv", "1");
    defer gpa.free(bad_cc_stderr);
    try testing.expect(std.mem.indexOf(u8, bad_cc_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, bad_cc_stderr, "gpu_intrinsic_sig") != null);

    // 4c. Cross-width `addrspace(.shared)` `ptr_cast` (e.g. `[16]f32` -> `*u8` load/store) must fall back.
    const bad_shared_cast_src = out_dir ++ "/bad_shared_cast.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = bad_shared_cast_src,
        .data =
        \\const smem = @extern(*addrspace(.shared) [16]f32, .{ .name = "smem" });
        \\const OutPc = extern struct { out_ptr: [*]addrspace(.physical_storage_buffer) u32, pad0: u32 = 0, pad1: u32 = 0 };
        \\const pc = @extern(*addrspace(.push_constant) const OutPc, .{ .name = "pc" });
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    const bytes: *addrspace(.shared) u8 = @ptrCast(smem);
        \\    pc.out_ptr[0] = bytes.*;
        \\}
        ,
    });
    const bad_cast_stderr = try runCompileStats(gpa, io, bad_shared_cast_src, out_dir ++ "/bad_shared_cast.spv", "1");
    defer gpa.free(bad_cast_stderr);
    try testing.expect(std.mem.indexOf(u8, bad_cast_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, bad_cast_stderr, "shared_load_ty") != null or
        std.mem.indexOf(u8, bad_cast_stderr, "shared_cast_ty") != null);

    // 4d. `attention_decode.zig` GQA guards: invalid `n_kv_heads` (non-divisible / > n_heads) no-op safely,
    // and valid GQA (`n_heads=16, n_kv_heads=4`) matches CPU reference.
    var attn_compiled = try compileKernelSpv(
        gpa,
        io,
        "benchmarks/gpu_kernels_src/attention_decode.zig",
        out_dir ++ "/attention_decode_gqa.spv",
        "1",
    );
    defer attn_compiled.deinit(gpa);
    try testing.expect(std.mem.indexOf(u8, attn_compiled.stderr, "ZEST_SSA compiled (spirv)") != null);

    // 5. Multiple `.shared` arrays + constant non-zero offset + dynamic indexing + live run.
    const shared_edge_src = out_dir ++ "/shared_edge.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = shared_edge_src,
        .data =
        \\const gi = @import("std").zest.gpu.intrinsics;
        \\const SharedEdgePush = extern struct {
        \\    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
        \\    bias: f32,
        \\    pad: u32 = 0,
        \\};
        \\const pc = @extern(*addrspace(.push_constant) const SharedEdgePush, .{ .name = "pc" });
        \\const smem_a = @extern(*addrspace(.shared) [68]f32, .{ .name = "smem_a" });
        \\const smem_b = @extern(*addrspace(.shared) [64]f32, .{ .name = "smem_b" });
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    const tid = @workItemId(0);
        \\    smem_a[tid + 4] = @as(f32, @floatFromInt(tid)) + pc.bias;
        \\    if (tid == 0) smem_a[3] = 10.0;
        \\    smem_b[tid] = @as(f32, @floatFromInt(63 - tid));
        \\    gi.barrierWorkgroup();
        \\    pc.out_ptr[tid] = smem_a[tid + 4] + smem_a[3] + smem_b[63 - tid];
        \\}
        ,
    });
    var shared_compiled = try compileKernelSpv(gpa, io, shared_edge_src, out_dir ++ "/shared_edge.spv", "1");
    defer shared_compiled.deinit(gpa);
    try testing.expect(std.mem.indexOf(u8, shared_compiled.stderr, "ZEST_SSA compiled (spirv)") != null);
    try testing.expectEqual(@as(usize, 2), spirvCountWorkgroupVars(shared_compiled.words));

    // 6. All subgroup built-ins + `barrierSubgroup()` live verification on AMD RADV.
    const sg_smoke_src = out_dir ++ "/sg_smoke.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = sg_smoke_src,
        .data =
        \\const gi = @import("std").zest.gpu.intrinsics;
        \\const SubgroupSmokePush = extern struct {
        \\    out_ptr: [*]addrspace(.physical_storage_buffer) u32,
        \\    pad0: u32 = 0,
        \\    pad1: u32 = 0,
        \\};
        \\const pc = @extern(*addrspace(.push_constant) const SubgroupSmokePush, .{ .name = "pc" });
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    const tid = @workItemId(0);
        \\    const lane = gi.laneId();
        \\    const sg_id = gi.subgroupId();
        \\    const n_sg = gi.numSubgroups();
        \\    const sg_sz = gi.subgroupSize();
        \\    gi.barrierSubgroup();
        \\    const base = tid * 4;
        \\    pc.out_ptr[base + 0] = lane;
        \\    pc.out_ptr[base + 1] = sg_id;
        \\    pc.out_ptr[base + 2] = n_sg;
        \\    pc.out_ptr[base + 3] = sg_sz;
        \\}
        ,
    });
    var sg_compiled = try compileKernelSpv(gpa, io, sg_smoke_src, out_dir ++ "/sg_smoke.spv", "1");
    defer sg_compiled.deinit(gpa);
    try testing.expect(std.mem.indexOf(u8, sg_compiled.stderr, "ZEST_SSA compiled (spirv)") != null);
    try testing.expect(spirvHasCapability(sg_compiled.words, 61)); // GroupNonUniform

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();
    var arena = try GpuArena.initAlloc(&dev, 4096, 16, .{});
    defer arena.deinit(&dev);
    const shared_out = try arena.allocAligned(f32, 64, 16);
    const sg_out = try arena.allocAligned(u32, 64 * 4, 16);

    var p_shared = try dev.createComputePipeline(.{ .spirv = .{
        .words = shared_compiled.words,
        .entry_point = "main",
        .push_const_size = @sizeOf(SharedEdgePush),
    } });
    defer dev.destroyPipeline(&p_shared);
    var p_sg = try dev.createComputePipeline(.{ .spirv = .{
        .words = sg_compiled.words,
        .entry_point = "main",
        .push_const_size = @sizeOf(SubgroupSmokePush),
    } });
    defer dev.destroyPipeline(&p_sg);
    var p_attn_gqa = try dev.createComputePipeline(.{ .spirv = .{
        .words = attn_compiled.words,
        .entry_point = "main",
        .push_const_size = @sizeOf(AttnDecodePush),
    } });
    defer dev.destroyPipeline(&p_attn_gqa);

    var gqa_arena = try GpuArena.initAlloc(&dev, 256 * 1024, 16, .{});
    defer gqa_arena.deinit(&dev);
    const gqa_q = try gqa_arena.allocAligned(f32, 16 * 16, 16);
    const gqa_k = try gqa_arena.allocAligned(f32, 8 * 4 * 16, 16);
    const gqa_v = try gqa_arena.allocAligned(f32, 8 * 4 * 16, 16);
    const gqa_out = try gqa_arena.allocAligned(f32, 16 * 16, 16);
    for (gqa_q.host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.1;
    for (gqa_k.host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.1;
    for (gqa_v.host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.1;
    @memset(gqa_out.host, -123.0);

    var cmd = try dev.beginCmd();
    try cmd.dispatch(p_shared, DispatchDims.linear(1), SharedEdgePush{ .out_ptr = shared_out.ptr, .bias = 2.5 });
    try cmd.dispatch(p_sg, DispatchDims.linear(1), SubgroupSmokePush{ .out_ptr = sg_out.ptr });
    // Invalid GQA configs must exit early without writing or dividing by zero.
    try cmd.dispatch(p_attn_gqa, DispatchDims.linear(16), AttnDecodePush{
        .q_ptr = gqa_q.ptr,
        .k_cache_ptr = gqa_k.ptr,
        .v_cache_ptr = gqa_v.ptr,
        .out_ptr = gqa_out.ptr,
        .n_heads = 16,
        .n_kv_heads = 3,
        .head_dim = 16,
        .seq_len = 8,
        .scale = 0.25,
    });
    try cmd.dispatch(p_attn_gqa, DispatchDims.linear(16), AttnDecodePush{
        .q_ptr = gqa_q.ptr,
        .k_cache_ptr = gqa_k.ptr,
        .v_cache_ptr = gqa_v.ptr,
        .out_ptr = gqa_out.ptr,
        .n_heads = 16,
        .n_kv_heads = 32,
        .head_dim = 16,
        .seq_len = 8,
        .scale = 0.25,
    });
    try dev.endCmd(&cmd);
    const ticket = try dev.submit(&cmd);
    try dev.awaitTimeline(ticket);

    for (gqa_out.host) |v| try testing.expectEqual(@as(f32, -123.0), v);

    // Valid GQA (`n_heads=16, n_kv_heads=4`, ratio=4) must match CPU reference.
    var gqa_cmd = try dev.beginCmd();
    try gqa_cmd.dispatch(p_attn_gqa, DispatchDims.linear(16), AttnDecodePush{
        .q_ptr = gqa_q.ptr,
        .k_cache_ptr = gqa_k.ptr,
        .v_cache_ptr = gqa_v.ptr,
        .out_ptr = gqa_out.ptr,
        .n_heads = 16,
        .n_kv_heads = 4,
        .head_dim = 16,
        .seq_len = 8,
        .scale = 0.25,
    });
    try dev.endCmd(&gqa_cmd);
    try dev.awaitTimeline(try dev.submit(&gqa_cmd));
    var gqa_ref: [16 * 16]f32 = undefined;
    var gqa_scores: [8]f32 = undefined;
    cpuAttnDecode(gqa_q.host, gqa_k.host, gqa_v.host, &gqa_ref, &gqa_scores, 16, 4, 16, 8, 0.25);
    for (gqa_out.host, gqa_ref) |gv, rv| {
        try testing.expect(@abs(gv - rv) < 1e-5);
    }

    for (0..64) |tid| {
        const expected: f32 = (@as(f32, @floatFromInt(tid)) + 2.5) + 10.0 + @as(f32, @floatFromInt(tid));
        try testing.expectEqual(expected, shared_out.host[tid]);

        const lane = sg_out.host[tid * 4 + 0];
        const sg_id = sg_out.host[tid * 4 + 1];
        const n_sg = sg_out.host[tid * 4 + 2];
        const sg_sz = sg_out.host[tid * 4 + 3];
        try testing.expect(sg_sz >= 4 and sg_sz <= 128);
        try testing.expect(n_sg >= 1 and sg_id < n_sg and lane < sg_sz);
        try testing.expectEqual(@as(u32, @intCast(tid)), sg_id * sg_sz + lane);
    }
}
