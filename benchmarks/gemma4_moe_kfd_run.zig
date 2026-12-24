//! Standalone full 30-layer Gemma-4 26B-A4B MoE inference runner over bare-metal
//! Linux `/dev/kfd` using zero-LLVM Core Zest (`-fzest` -> `ZestSSA` -> AMDGCN `gfx90c`)
//! ELF64 `.hsaco` compute kernels.
//!
//! Why: Executes the entire 15.31 GiB quantized Gemma-4 MoE model + 440 MiB tied
//! Q4_0 embedding/LM-head directly out of zero-copy cached host RAM (`KFD USERPTR`)
//! with zero LLVM, zero Mesa, zero ROCm, zero Vulkan, and zero libc for GPU work.
//! All 30 layers + `final_norm` + 262k LM head (747 AQL packets total, fitting
//! inside the 1024-slot ring) submit in ONE AQL batch with ONE MMIO doorbell write
//! and ONE completion `AmdSignal` wait per token.
//!
//! AMD KFD PASID rule: all host slabs (`mmapHostPages`) are allocated and
//! registered once at startup, kept live for the entire run, and unmapped strictly
//! AFTER `dev.deinit()` destroys the hardware AQL queue and closes `/dev/kfd`.
//!
//! Test (fast unit tests, no 15 GiB load):
//!   timeout -k 2s 120s ./zest-out/bin/zest test -OReleaseFast --zig-lib-dir lib benchmarks/gemma4_moe_kfd_run.zig
//!
//! Build:
//!   timeout -k 2s 120s ./zest-out/bin/zest build-exe -OReleaseFast --zig-lib-dir lib benchmarks/gemma4_moe_kfd_run.zig -femit-bin=/home/phil/scratch/zest-work/gemma4_kfd_zest/gemma4_moe_kfd_run

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const testing = std.testing;
const kfd = std.zest.gpu.kfd;
const gk = std.zest.gpu.kernel;
const schedule = std.zest.gpu.schedule;
const autotune = std.zest.gpu.autotune;
const trace = std.zest.gpu.trace;

pub const default_trace_out_path = "/home/phil/scratch/zest-work/gemma4_kfd_zest_trace/gemma4_30l_trace.perfetto.json";
pub const default_trace_json_path = "/home/phil/scratch/zest-work/gemma4_kfd_zest_trace/gemma4_30l_summary.json";
const trace_ring_bytes: usize = 16 * 1024 * 1024; // 16 MiB = 524,288 WaveRecord slots (>= 3 full tokens)
const trace_ring_slots: u32 = trace_ring_bytes / @sizeOf(trace.WaveRecord);

/// Holds the pre-registered UMA `WaveRecord` ring and host `TraceSession` for zero-sync
/// Wave64 profiling. `ring_pages` is unmapped strictly AFTER `dev.deinit()`.
const TraceCtx = struct {
    ring_va: u64 = 0,
    records: []trace.WaveRecord = &.{},
    session: trace.TraceSession,
    capture_meta: bool = false,
    next_slot: u32 = 0,
    /// High-water mark of wave slots handed out in the previous capture so `beginToken(true)`
    /// only zeroes the prefix that may contain stale GPU writes.
    max_written_slots: u32 = 0,
    next_dispatch_id: u32 = 0,
    token_first_dispatch: usize = 0,
    name_ids: [12]u16 = @splat(0),
    host_embed_id: u16 = 0,
    host_enqueue_id: u16 = 0,
    host_submit_id: u16 = 0,
    host_argmax_id: u16 = 0,

    const PreparedTrace = struct {
        trailer: trace.KernargTrailer,
        grid_x_wg: u32,
        grid_y_wg: u32,
        wave_count: u32,
        record_meta: bool,
    };

    /// Initializes the host `TraceSession` and interns all kernel/host span names.
    /// Reserves `wave_capacity` wave slots upfront (`trace_ring_slots` in production)
    /// so `drainCapturedToken` never reallocates or `munmap()`s while KFD PASID is open.
    fn initWithRing(
        gpa: std.mem.Allocator,
        ring_va: u64,
        records: []trace.WaveRecord,
        wave_capacity: usize,
    ) !TraceCtx {
        var session = trace.TraceSession.init(gpa, trace.ClockCalib.measureOrDefault(null));
        errdefer session.deinit();
        try session.reserve(1024, 64, wave_capacity);

        const k_names = [12][]const u8{
            "q4_gemv",
            "moe_gate_up_geglu",
            "moe_down_sum",
            "rmsnorm",
            "rope_qknorm",
            "attn_decode",
            "geglu",
            "router_top8",
            "residual_scale",
            "argmax",
            "res_triple_rmsnorm",
            "ffn_post_fuse",
        };
        var ids: [12]u16 = undefined;
        for (k_names, 0..) |nm, i| ids[i] = try session.internName(nm);
        // Intern all host span names BEFORE copying `session` into the return value,
        // otherwise mutating local `session` reallocates `names` and leaves the returned
        // struct holding a dangling slice and stale `names.len`.
        const host_embed_id = try session.internName("embed_reconstruct");
        const host_enqueue_id = try session.internName("aql_enqueue_all");
        const host_submit_id = try session.internName("submit_and_wait");
        const host_argmax_id = try session.internName("argmax_logits");

        return .{
            .ring_va = ring_va,
            .records = records,
            .session = session,
            .name_ids = ids,
            .host_embed_id = host_embed_id,
            .host_enqueue_id = host_enqueue_id,
            .host_submit_id = host_submit_id,
            .host_argmax_id = host_argmax_id,
        };
    }

    /// Maps and registers the 16 MiB UMA `WaveRecord` ring with KFD USERPTR.
    /// `ring_host` is kept live for the entire PASID lifetime and unmapped after `dev.deinit()`.
    fn attachRing(self: *TraceCtx, dev: *kfd.KfdDevice, ring_host: *?[]align(4096) u8) !void {
        const pages = try mmapHostPages(trace_ring_bytes);
        ring_host.* = pages;
        @memset(pages, 0);
        const gpu_buf = try dev.registerUserPtr(pages);
        const rec_ptr: [*]trace.WaveRecord = @ptrCast(@alignCast(pages.ptr));
        self.ring_va = gpu_buf.va_addr;
        self.records = rec_ptr[0..trace_ring_slots];
    }

    fn deinit(self: *TraceCtx) void {
        self.session.deinit();
    }

    /// Resets per-token tracing state. Must be called by the token driver strictly BEFORE
    /// recording the first host span (`embed_reconstruct`) for that token.
    ///
    /// When `capture == true`, zeroes any previously written prefix of the UMA ring so
    /// stale GPU records from an earlier capture cannot leak into this token, and clears
    /// retained session arrays without freeing their pre-reserved buffers.
    fn beginToken(self: *TraceCtx, capture: bool) void {
        self.next_slot = 0;
        self.capture_meta = capture;
        if (capture) {
            const prev_used = @min(@as(usize, self.max_written_slots), self.records.len);
            if (prev_used > 0) {
                @memset(self.records[0..prev_used], std.mem.zeroes(trace.WaveRecord));
            }
            self.max_written_slots = 0;
            self.session.dispatches.clearRetainingCapacity();
            self.session.host_spans.clearRetainingCapacity();
            self.session.waves.clearRetainingCapacity();
            self.next_dispatch_id = 0;
            self.token_first_dispatch = 0;
        }
    }

    /// Computes the 24-byte `KernargTrailer` for one dispatch and reserves wave slots when
    /// capturing. Non-captured tokens and ring-overflowing dispatches receive `trace_ptr = 0`
    /// without advancing `next_slot` so the GPU skips trace stores cleanly with zero OOB
    /// writes and without aborting inference.
    fn prepareDispatchTrailer(self: *TraceCtx, grid_xyz: [3]u32, wg_xyz: [3]u32) PreparedTrace {
        const wg_x = @max(wg_xyz[0], 1);
        const wg_y = @max(wg_xyz[1], 1);
        const grid_x_wg = ceilDiv(grid_xyz[0], wg_x);
        const grid_y_wg = ceilDiv(grid_xyz[1], wg_y);
        const waves_per_wg = ceilDiv(wg_x, 64);

        if (!self.capture_meta) {
            return .{
                .trailer = .{
                    .trace_ptr = 0,
                    .base_slot = 0,
                    .dispatch_id = 0,
                    .grid_x = grid_x_wg,
                    .waves_per_wg = waves_per_wg,
                },
                .grid_x_wg = grid_x_wg,
                .grid_y_wg = grid_y_wg,
                .wave_count = 0,
                .record_meta = false,
            };
        }

        // Overflow-safe u64 wave count and ring capacity guard.
        const wg_total_u64: u64 = @as(u64, grid_x_wg) * @as(u64, grid_y_wg);
        const wave_count_u64: u64 = wg_total_u64 *| @as(u64, waves_per_wg);
        const end_slot_u64: u64 = @as(u64, self.next_slot) +| wave_count_u64;
        if (wave_count_u64 > std.math.maxInt(u32) or end_slot_u64 > self.records.len) {
            return .{
                .trailer = .{
                    .trace_ptr = 0,
                    .base_slot = 0,
                    .dispatch_id = 0,
                    .grid_x = grid_x_wg,
                    .waves_per_wg = waves_per_wg,
                },
                .grid_x_wg = grid_x_wg,
                .grid_y_wg = grid_y_wg,
                .wave_count = 0,
                .record_meta = false,
            };
        }

        const wave_count: u32 = @intCast(wave_count_u64);
        const base_slot = self.next_slot;
        const new_next: u32 = @intCast(end_slot_u64);
        self.next_slot = new_next;
        if (new_next > self.max_written_slots) self.max_written_slots = new_next;

        const disp_id = self.next_dispatch_id;
        self.next_dispatch_id += 1;

        return .{
            .trailer = .{
                .trace_ptr = self.ring_va,
                .base_slot = base_slot,
                .dispatch_id = disp_id,
                .grid_x = grid_x_wg,
                .waves_per_wg = waves_per_wg,
            },
            .grid_x_wg = grid_x_wg,
            .grid_y_wg = grid_y_wg,
            .wave_count = wave_count,
            .record_meta = true,
        };
    }

    fn markSubmitted(self: *TraceCtx, t_submit_ns: u64) void {
        if (!self.capture_meta) return;
        for (self.session.dispatches.items[self.token_first_dispatch..]) |*dm| {
            dm.t_submit_ns = t_submit_ns;
        }
    }

    fn drainCapturedToken(self: *TraceCtx, t_submit_ns: u64) !void {
        if (!self.capture_meta) return;
        const used = @min(@as(usize, self.next_slot), self.records.len);
        _ = try self.session.drainWaves(self.records[0..used]);
        // Anchor earliest valid GPU tick to host submit time so host->GPU flow arrows align cleanly.
        var min_tick: u64 = std.math.maxInt(u64);
        for (self.session.waves.items) |w| {
            if (w.t_start != 0 and w.t_end >= w.t_start and w.t_start < min_tick) min_tick = w.t_start;
        }
        if (min_tick != std.math.maxInt(u64)) {
            self.session.calib.anchor(min_tick, t_submit_ns);
        }
    }
};

const KernelId = enum(u8) {
    q4_gemv = 0,
    moe_gate_up = 1,
    moe_down_sum = 2,
    rmsnorm = 3,
    rope_qknorm = 4,
    attn_decode = 5,
    geglu = 6,
    router_top8 = 7,
    residual_scale = 8,
    argmax = 9,
    res_triple_rmsnorm = 10,
    ffn_post_fuse = 11,
};

/// Enqueues either a raw untraced dispatch or appends the 24-byte `KernargTrailer`
/// for zero-sync hardware Wave64 tracing (verifying the loaded `.hsaco` includes it),
/// using explicit HSA acquire/release `FenceScope` bits so intra-GPU chains stay in L2.
fn enqueueKernel(
    dev: *kfd.KfdDevice,
    tracer: ?*TraceCtx,
    kid: KernelId,
    kernel: kfd.HsacoKernel,
    layer_idx: i16,
    grid_xyz: [3]u32,
    wg_xyz: [3]u32,
    pc_bytes: []const u8,
    bytes_moved: u64,
    barrier: bool,
    acquire_scope: kfd.FenceScope,
    release_scope: kfd.FenceScope,
    sig: ?kfd.KfdSignal,
) !void {
    const tr = tracer orelse {
        return dev.enqueueScoped(kernel, grid_xyz, wg_xyz, pc_bytes, barrier, acquire_scope, release_scope, sig);
    };
    const trace_off = std.mem.alignForward(usize, pc_bytes.len, 8);
    const total_len = trace_off + trace.kernarg_trailer_bytes;
    if (kernel.kernarg_size < total_len) return error.UntracedHsaco;
    if (total_len > 256) return error.KernargTooLarge;

    const prep = tr.prepareDispatchTrailer(grid_xyz, wg_xyz);

    var buf: [256]u8 = undefined;
    @memcpy(buf[0..pc_bytes.len], pc_bytes);
    if (trace_off > pc_bytes.len) @memset(buf[pc_bytes.len..trace_off], 0);
    @memcpy(buf[trace_off..total_len], std.mem.asBytes(&prep.trailer));

    if (prep.record_meta) {
        const t_enq = nowNs();
        _ = try tr.session.recordDispatch(.{
            .name_id = tr.name_ids[@backingInt(kid)],
            .flags = @intFromBool(barrier),
            .layer_idx = layer_idx,
            .grid_y = @intCast(@min(prep.grid_y_wg, std.math.maxInt(u16))),
            .grid_x = prep.grid_x_wg,
            .wg_size_x = wg_xyz[0],
            .base_slot = prep.trailer.base_slot,
            .wave_count = prep.wave_count,
            .bytes_moved = bytes_moved,
            .t_enqueue_ns = t_enq,
            .t_submit_ns = 0,
        });
    }

    try dev.enqueueScoped(kernel, grid_xyz, wg_xyz, buf[0..total_len], barrier, acquire_scope, release_scope, sig);
}

/// Computes nominal DRAM bytes moved for one Q4_0 GEMV dispatch (`rows × cols`),
/// counting `18 B / 32w` for FP16 block scales or `20 B / 32w` for legacy FP32 scales
/// plus the FP32 input and output vectors.
inline fn q4GemvBytes(rows: u32, cols: u32, f16_scales: bool) u64 {
    const elems = @as(u64, rows) * @as(u64, cols);
    const weight_bytes = if (f16_scales) (elems * 9) / 16 else (elems * 5) / 8;
    return weight_bytes + (@as(u64, rows) + @as(u64, cols)) * 4;
}

pub const default_weights_path_f32 = "/home/phil/git/llm-mojo/gemma4_moe_weights_q4.bin";
pub const default_embed_path_f32 = "/home/phil/git/llm-mojo/gemma4_moe_embed_q4.bin";
pub const default_hsaco_dir_f32 = "/home/phil/scratch/zest-work/gemma4_kfd_zest";

pub const default_weights_path = "/home/phil/scratch/zest-work/gemma4_moe_weights_q4_f16.bin";
pub const default_embed_path = "/home/phil/scratch/zest-work/gemma4_moe_embed_q4_f16.bin";
pub const default_final_norm_path = "/home/phil/git/llm-mojo/gemma4_moe_final_norm.bin";
pub const default_tokenizer_path =
    "/home/phil/git/llm-mojo/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant/tokenizer.json";
pub const default_hsaco_dir = "/home/phil/scratch/zest-work/gemma4_kfd_zest_f16";

pub const default_max_seq_len: u32 = 256;
pub const default_gen_tokens: usize = 32;
pub const eos_token_id: u32 = 1; // <eos>
pub const turn_end_token_id: u32 = 106; // <turn|>

// Tokenization of:
//   "<bos><|turn>user\nExplain what a GPU warp is in two sentences.<turn|>\n<|turn>model\n"
// Verified verbatim against `tokenizer.json` and identical to `benchmarks/gemma4_moe_run.zig`.
pub const default_prompt_text = "Explain what a GPU warp is in two sentences.";
pub const default_prompt_ids = [_]u32{
    2,     105,  2364, 107,  155122, 1144,   496, 39937,
    89914, 563,  528,  1156, 23974,  236761, 106, 107,
    105,   4368, 107,
};

// Measured Vulkan RADV `wc-alloc` reference numbers from `benchmarks/gemma4_moe_run.zig`
// for side-by-side reporting.
const radv_warm_load_s: f64 = 18.13;
const radv_decode_tps: f64 = 13.68;
const radv_lm_head_gbs: f64 = 41.9;

pub const MoEConfig = struct {
    pub const num_layers: usize = 30;
    pub const embed_dim: u32 = 2816;
    pub const standard_mlp_dim: u32 = 2112;
    pub const expert_mlp_dim: u32 = 704;
    pub const num_experts: u32 = 128;
    pub const top_k_experts: u32 = 8;
    pub const vocab_size: u32 = 262144;
    pub const max_seq_len: u32 = 256;
    pub const rms_norm_eps: f32 = 1e-6;
    pub const attn_scale: f32 = 1.0;
    pub const softmax_eps: f32 = 1e-10;
    pub const router_prune_thresh: f32 = 0.05;
};

/// Parameterized byte offsets for one Gemma-4 MoE decoder layer (sliding or global),
/// matching `convert_gemma4_moe.py` and `benchmarks/gemma4_moe_run.zig`.
pub const LayerLayout = struct {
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
        return makeFmt(is_global, false);
    }

    /// Builds byte offsets for either a sliding or global layer using IEEE-754 binary16
    /// scales (`f16_scales = true`, `18 B / 32w`) or legacy FP32 scales (`20 B / 32w`).
    /// Packed nibble offsets stay identical; only the scale plane width and trailing
    /// norm/scalar offsets shift by the saved 2 bytes per 32-weight block.
    pub fn makeFmt(comptime is_global: bool, comptime f16_scales: bool) LayerLayout {
        const heads: u32 = 16;
        const head_dim: u32 = if (is_global) 512 else 256;
        const kv_heads: u32 = if (is_global) 2 else 8;
        const q_dim: u32 = heads * head_dim;
        const kv_dim: u32 = kv_heads * head_dim;
        const rotary_pairs: u32 = if (is_global) 64 else head_dim / 2;
        const rope_theta: f32 = if (is_global) 1_000_000.0 else 10_000.0;
        const scale_sz: usize = if (f16_scales) 2 else 4;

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
        const wk_s: usize = wq_s + (wq_n / 32) * scale_sz;
        const wv_s: usize = wk_s + (wk_n / 32) * scale_sz;
        const wo_s: usize = wv_s + (wv_n / 32) * scale_sz;
        const wg_s: usize = wo_s + (wo_n / 32) * scale_sz;
        const wu_s: usize = wg_s + (wg_n / 32) * scale_sz;
        const wd_s: usize = wu_s + (wu_n / 32) * scale_sz;
        const wr_s: usize = wd_s + (wd_n / 32) * scale_sz;
        const egu_s: usize = wr_s + (wr_n / 32) * scale_sz;
        const ed_s: usize = egu_s + (egu_n / 32) * scale_sz;
        const unchanged: usize = ed_s + (ed_n / 32) * scale_sz;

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

    pub const sliding: LayerLayout = makeFmt(false, false);
    pub const global: LayerLayout = makeFmt(true, false);
    pub const sliding_f16: LayerLayout = makeFmt(false, true);
    pub const global_f16: LayerLayout = makeFmt(true, true);

    pub inline fn isGlobalLayer(layer_idx: usize) bool {
        return layer_idx % 6 == 5;
    }

    pub inline fn forLayer(layer_idx: usize) *const LayerLayout {
        return if (isGlobalLayer(layer_idx)) &global else &sliding;
    }

    /// Returns the precomputed layer layout matching `layer_idx` (global every 6th layer
    /// starting at 5) and the active scale format (`f16_scales = true` for `18 B / 32w`).
    pub inline fn forLayerFmt(layer_idx: usize, f16_scales: bool) *const LayerLayout {
        if (f16_scales) return if (isGlobalLayer(layer_idx)) &global_f16 else &sliding_f16;
        return forLayer(layer_idx);
    }
};

/// Byte sizes inside the flat `gemma4_moe_embed_q4*.bin` table.
pub const EmbedLayout = struct {
    pub const packed_bytes: usize = @as(usize, MoEConfig.vocab_size) * (MoEConfig.embed_dim / 2);
    pub const scales_bytes: usize = @as(usize, MoEConfig.vocab_size) * (MoEConfig.embed_dim / 32) * 4;
    pub const scales_bytes_f16: usize = @as(usize, MoEConfig.vocab_size) * (MoEConfig.embed_dim / 32) * 2;
    pub const total_bytes: usize = packed_bytes + scales_bytes;
    pub const total_bytes_f16: usize = packed_bytes + scales_bytes_f16;

    /// Returns the exact byte length of the tied Q4_0 embedding / LM head table for the
    /// active scale format (`415,236,096 B` for FP16 scales, `461,373,440 B` for FP32).
    pub inline fn totalBytes(f16_scales: bool) usize {
        return if (f16_scales) total_bytes_f16 else total_bytes;
    }

    pub const final_norm_raw_bytes: usize = @as(usize, MoEConfig.embed_dim) * @sizeOf(f32);
    pub const final_norm_aligned_bytes: usize = std.mem.alignForward(usize, final_norm_raw_bytes, 4096);
};

// Total packets queued for one full 30-layer token pass + final_norm + LM head + 2-stage GPU argmax:
// 25 sliding * 25 + 5 global * 24 + 4 = 749 packets (must fit inside `kfd.ring_capacity`).
const total_packets_per_token: usize = 30 * 17 + 4;

comptime {
    std.debug.assert(LayerLayout.global.aligned_size * 5 + LayerLayout.sliding.aligned_size * 25 == 15_311_790_080);
    std.debug.assert(LayerLayout.global_f16.aligned_size * 5 + LayerLayout.sliding_f16.aligned_size * 25 == 13_780_869_120);
    std.debug.assert(LayerLayout.sliding_f16.input_layernorm % 4 == 0);
    std.debug.assert(LayerLayout.global_f16.input_layernorm % 4 == 0);
    std.debug.assert(EmbedLayout.packed_bytes % 4 == 0);
    std.debug.assert(EmbedLayout.packed_bytes == 369_098_752);
    std.debug.assert(EmbedLayout.scales_bytes == 92_274_688);
    std.debug.assert(EmbedLayout.scales_bytes_f16 == 46_137_344);
    std.debug.assert(EmbedLayout.total_bytes == 461_373_440);
    std.debug.assert(EmbedLayout.total_bytes_f16 == 415_236_096);
    std.debug.assert(EmbedLayout.total_bytes % 4096 == 0);
    std.debug.assert(EmbedLayout.total_bytes_f16 % 4096 == 0);
    std.debug.assert(total_packets_per_token <= kfd.ring_capacity);
}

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

const ResTripleRmsNormPush = extern struct {
    x_in: gk.ConstGlobalSlice(f32),
    attn_norm: gk.ConstGlobalSlice(f32),
    w_s: gk.ConstGlobalSlice(f32),
    w_r: gk.ConstGlobalSlice(f32),
    w_m: gk.ConstGlobalSlice(f32),
    h_out: gk.GlobalSlice(f32),
    out_srm: gk.GlobalSlice(f32),
    n: u32,
    eps: f32,
    r_extra_scale: f32,
    pad: u32 = 0,
};

const FfnPostFusePush = extern struct {
    sn1: gk.ConstGlobalSlice(f32),
    mn2: gk.ConstGlobalSlice(f32),
    w_pffn: gk.ConstGlobalSlice(f32),
    h_in: gk.ConstGlobalSlice(f32),
    scalar: gk.ConstGlobalSlice(f32),
    x_out: gk.GlobalSlice(f32),
    n: u32,
    eps: f32,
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
    std.debug.assert(@sizeOf(FfnPostFusePush) == 104);
    std.debug.assert(@sizeOf(ResTripleRmsNormPush) == 128);
    std.debug.assert(@sizeOf(Gemma4RopeQkNormPush) == 128);
}

/// Packs `(n_q_heads, n_kv_heads, head_dim, rotary_pairs)` into 32 bits matching
/// `gemma4_rope_qknorm.zest`: `[0..6]=n_q_heads`, `[6..12]=n_kv_heads`,
/// `[12..23]=head_dim`, `[23..32]=rotary_pairs`.
pub fn packRopeDims(n_q_heads: u32, n_kv_heads: u32, head_dim: u32, rotary_pairs: u32) !u32 {
    if (n_q_heads > 0x3f or n_kv_heads > 0x3f or head_dim > 0x7ff or rotary_pairs > 0x1ff) {
        return error.RopeDimsOverflow;
    }
    return n_q_heads | (n_kv_heads << 6) | (head_dim << 12) | (rotary_pairs << 23);
}

/// Pre-read `.hsaco` ELF images kept in an arena so reading and freeing never
/// trigger `munmap()` while the `/dev/kfd` PASID is active.
const HsacoBytes = struct {
    arena: std.heap.ArenaAllocator,
    blobs: [KfdKernels.names.len][]u8,
    q4_variants: [schedule.default_q4_gemv_schedules.len]?[]u8,
    mgu_variants: [schedule.default_moe_gate_up_schedules.len]?[]u8,
    mdown_variants: [schedule.default_moe_down_schedules.len]?[]u8,

    fn readOptional(aa: std.mem.Allocator, path: [:0]const u8) ?[]u8 {
        return readEntireFileAlloc(aa, path) catch null;
    }

    fn readAll(gpa: std.mem.Allocator, dir: []const u8, load_variants: bool) !HsacoBytes {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();

        var blobs: [KfdKernels.names.len][]u8 = undefined;
        var path_buf: [512]u8 = undefined;
        for (KfdKernels.names, 0..) |name, i| {
            const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}.hsaco", .{ dir, name }, 0);
            blobs[i] = try readEntireFileAlloc(aa, path);
        }

        var q4_v: [schedule.default_q4_gemv_schedules.len]?[]u8 = @splat(null);
        var mgu_v: [schedule.default_moe_gate_up_schedules.len]?[]u8 = @splat(null);
        var mdown_v: [schedule.default_moe_down_schedules.len]?[]u8 = @splat(null);

        if (load_variants) {
            for (0..q4_v.len) |i| {
                const p = std.fmt.bufPrintSentinel(&path_buf, "{s}/gemma4_q4_gemv_s{d}.hsaco", .{ dir, i }, 0) catch continue;
                q4_v[i] = readOptional(aa, p);
            }
            for (0..mgu_v.len) |i| {
                const p = std.fmt.bufPrintSentinel(&path_buf, "{s}/gemma4_moe_gate_up_geglu_s{d}.hsaco", .{ dir, i }, 0) catch continue;
                mgu_v[i] = readOptional(aa, p);
            }
            for (0..mdown_v.len) |i| {
                const p = std.fmt.bufPrintSentinel(&path_buf, "{s}/gemma4_moe_down_sum_s{d}.hsaco", .{ dir, i }, 0) catch continue;
                mdown_v[i] = readOptional(aa, p);
            }
        }
        return .{
            .arena = arena,
            .blobs = blobs,
            .q4_variants = q4_v,
            .mgu_variants = mgu_v,
            .mdown_variants = mdown_v,
        };
    }

    fn deinit(self: *HsacoBytes) void {
        self.arena.deinit();
    }
};

/// Selected kernel descriptor paired with its exact `(rows_per_wg, wg_x)` geometry
/// so launch grids always match the compiled `.hsaco` variant.
const KernelChoice = struct {
    kernel: kfd.HsacoKernel,
    rows_per_wg: u32,
    wg_x: u32,

    inline fn gridX(self: KernelChoice, rows: u32) u32 {
        return ceilDiv(rows, self.rows_per_wg) * self.wg_x;
    }

    inline fn wg(self: KernelChoice) [3]u32 {
        return .{ self.wg_x, 1, 1 };
    }
};

const KfdKernels = struct {
    mods: [12]kfd.HsacoModule,
    q4_mods: [schedule.default_q4_gemv_schedules.len]?kfd.HsacoModule,
    mgu_mods: [schedule.default_moe_gate_up_schedules.len]?kfd.HsacoModule,
    mdown_mods: [schedule.default_moe_down_schedules.len]?kfd.HsacoModule,
    q4_kerns: [schedule.default_q4_gemv_schedules.len]?kfd.HsacoKernel,
    mgu_kerns: [schedule.default_moe_gate_up_schedules.len]?kfd.HsacoKernel,
    mdown_kerns: [schedule.default_moe_down_schedules.len]?kfd.HsacoKernel,

    q4_gemv: kfd.HsacoKernel,
    moe_gate_up: kfd.HsacoKernel,
    moe_down_sum: kfd.HsacoKernel,
    // Per-shape auto-selected choices (default to hand-tuned baseline when --autotune is off).
    q4_router: KernelChoice,
    q4_attn_mlp: KernelChoice,
    q4_lm_head: KernelChoice,
    moe_gate_up_choice: KernelChoice,
    moe_down_choice: KernelChoice,

    rmsnorm: kfd.HsacoKernel,
    rope_qknorm: kfd.HsacoKernel,
    attn_decode: kfd.HsacoKernel,
    geglu: kfd.HsacoKernel,
    router_top8: kfd.HsacoKernel,
    residual_scale: kfd.HsacoKernel,
    argmax: kfd.HsacoKernel,
    res_triple_rmsnorm: kfd.HsacoKernel,
    ffn_post_fuse: kfd.HsacoKernel,

    const names = [12][]const u8{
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
        "gemma4_res_triple_rmsnorm",
        "gemma4_ffn_post_fuse",
    };

    fn loadFromBytes(dev: *kfd.KfdDevice, hsaco: *const HsacoBytes, require_traced: bool) !KfdKernels {
        var mods: [12]kfd.HsacoModule = undefined;
        var loaded: usize = 0;
        errdefer for (0..loaded) |i| mods[i].deinit(dev);

        for (hsaco.blobs, 0..) |bytes, i| {
            mods[i] = try dev.loadHsaco(bytes);
            loaded += 1;
        }
        // Resolve ALL 12 base kernels strictly before loading optional variant modules
        // so an error in any base descriptor never leaks variant BOs.
        const q4_base = try mods[0].getKernel("main");
        const mgu_base = try mods[1].getKernel("main");
        const mdown_base = try mods[2].getKernel("main");
        const rmsnorm_k = try mods[3].getKernel("main");
        const rope_k = try mods[4].getKernel("main");
        const attn_k = try mods[5].getKernel("main");
        const geglu_k = try mods[6].getKernel("main");
        const router_k = try mods[7].getKernel("main");
        const res_k = try mods[8].getKernel("main");
        const argmax_k = try mods[9].getKernel("main");
        const res_triple_k = try mods[10].getKernel("main");
        const ffn_post_k = try mods[11].getKernel("main");

        var q4_mods: [schedule.default_q4_gemv_schedules.len]?kfd.HsacoModule = @splat(null);
        var q4_kerns: [schedule.default_q4_gemv_schedules.len]?kfd.HsacoKernel = @splat(null);
        errdefer for (&q4_mods) |*om| {
            if (om.*) |*m| m.deinit(dev);
        };
        for (hsaco.q4_variants, 0..) |mb, i| {
            if (mb) |bytes| {
                var m = dev.loadHsaco(bytes) catch continue;
                const kk = m.getKernel("main") catch {
                    m.deinit(dev);
                    continue;
                };
                if (require_traced and !needsTraceTrailer(kk.kernarg_size, @sizeOf(Gemma4Q4GemvPush))) {
                    m.deinit(dev);
                    continue;
                }
                q4_mods[i] = m;
                q4_kerns[i] = kk;
            }
        }
        if (q4_kerns[0] == null) q4_kerns[0] = q4_base;

        var mgu_mods: [schedule.default_moe_gate_up_schedules.len]?kfd.HsacoModule = @splat(null);
        var mgu_kerns: [schedule.default_moe_gate_up_schedules.len]?kfd.HsacoKernel = @splat(null);
        errdefer for (&mgu_mods) |*om| {
            if (om.*) |*m| m.deinit(dev);
        };
        for (hsaco.mgu_variants, 0..) |mb, i| {
            if (mb) |bytes| {
                var m = dev.loadHsaco(bytes) catch continue;
                const kk = m.getKernel("main") catch {
                    m.deinit(dev);
                    continue;
                };
                if (require_traced and !needsTraceTrailer(kk.kernarg_size, @sizeOf(MoeGateUpPush))) {
                    m.deinit(dev);
                    continue;
                }
                mgu_mods[i] = m;
                mgu_kerns[i] = kk;
            }
        }
        if (mgu_kerns[0] == null) mgu_kerns[0] = mgu_base;

        var mdown_mods: [schedule.default_moe_down_schedules.len]?kfd.HsacoModule = @splat(null);
        var mdown_kerns: [schedule.default_moe_down_schedules.len]?kfd.HsacoKernel = @splat(null);
        errdefer for (&mdown_mods) |*om| {
            if (om.*) |*m| m.deinit(dev);
        };
        for (hsaco.mdown_variants, 0..) |mb, i| {
            if (mb) |bytes| {
                var m = dev.loadHsaco(bytes) catch continue;
                const kk = m.getKernel("main") catch {
                    m.deinit(dev);
                    continue;
                };
                if (require_traced and !needsTraceTrailer(kk.kernarg_size, @sizeOf(MoeDownSumPush))) {
                    m.deinit(dev);
                    continue;
                }
                mdown_mods[i] = m;
                mdown_kerns[i] = kk;
            }
        }
        if (mdown_kerns[0] == null) mdown_kerns[0] = mdown_base;

        const q4_def: KernelChoice = .{ .kernel = q4_base, .rows_per_wg = 8, .wg_x = 64 };
        const mgu_def: KernelChoice = .{ .kernel = mgu_base, .rows_per_wg = 4, .wg_x = 64 };
        const mdown_def: KernelChoice = .{ .kernel = mdown_base, .rows_per_wg = 8, .wg_x = 64 };

        return .{
            .mods = mods,
            .q4_mods = q4_mods,
            .mgu_mods = mgu_mods,
            .mdown_mods = mdown_mods,
            .q4_kerns = q4_kerns,
            .mgu_kerns = mgu_kerns,
            .mdown_kerns = mdown_kerns,
            .q4_gemv = q4_base,
            .moe_gate_up = mgu_base,
            .moe_down_sum = mdown_base,
            .q4_router = q4_def,
            .q4_attn_mlp = q4_def,
            .q4_lm_head = q4_def,
            .moe_gate_up_choice = mgu_def,
            .moe_down_choice = mdown_def,
            .rmsnorm = rmsnorm_k,
            .rope_qknorm = rope_k,
            .attn_decode = attn_k,
            .geglu = geglu_k,
            .router_top8 = router_k,
            .residual_scale = res_k,
            .argmax = argmax_k,
            .res_triple_rmsnorm = res_triple_k,
            .ffn_post_fuse = ffn_post_k,
        };
    }

    /// Releases host kernel-descriptor metadata. Must be called AFTER `dev.deinit()`
    /// if the device allocator may invoke `munmap()`.
    fn deinitMetadataOnly(self: *KfdKernels) void {
        for (&self.q4_mods) |*opt_m| {
            if (opt_m.*) |*m| {
                m.gpu_buf = .{};
                if (m.has_metadata) {
                    m.allocator.free(m.kernels);
                    m.allocator.free(m.name_slab);
                    m.has_metadata = false;
                }
            }
        }
        for (&self.mgu_mods) |*opt_m| {
            if (opt_m.*) |*m| {
                m.gpu_buf = .{};
                if (m.has_metadata) {
                    m.allocator.free(m.kernels);
                    m.allocator.free(m.name_slab);
                    m.has_metadata = false;
                }
            }
        }
        for (&self.mdown_mods) |*opt_m| {
            if (opt_m.*) |*m| {
                m.gpu_buf = .{};
                if (m.has_metadata) {
                    m.allocator.free(m.kernels);
                    m.allocator.free(m.name_slab);
                    m.has_metadata = false;
                }
            }
        }
        for (&self.mods) |*m| {
            m.gpu_buf = .{};
            if (m.has_metadata) {
                m.allocator.free(m.kernels);
                m.allocator.free(m.name_slab);
                m.kernels = &.{};
                m.name_slab = &.{};
                m.has_metadata = false;
            }
        }
    }
};

/// Timing breakdown returned by `KfdModel.load`.
pub const LoadStats = struct {
    disk_read_ns: u64 = 0,
    userptr_map_ns: u64 = 0,
    total_bytes: u64 = 0,
};

/// Caller-owned anonymous `mmap` backing pages for all 30 Gemma-4 layers, the tied
/// Q4_0 embedding/LM-head table, and `final_norm`. Kept strictly separate from KFD
/// handles so `munmapHostPages` runs only AFTER `dev.deinit()` destroys the PASID.
pub const ModelHostPages = struct {
    layers: [MoEConfig.num_layers]?[]align(4096) u8 = @splat(null),
    embed: ?[]align(4096) u8 = null,
    final_norm: ?[]align(4096) u8 = null,

    pub fn deinit(self: *ModelHostPages) void {
        if (self.final_norm) |s| {
            munmapHostPages(s);
            self.final_norm = null;
        }
        if (self.embed) |s| {
            munmapHostPages(s);
            self.embed = null;
        }
        for (&self.layers) |*slot| {
            if (slot.*) |s| {
                munmapHostPages(s);
                slot.* = null;
            }
        }
    }
};

/// Registered `KFD USERPTR` views over `ModelHostPages`.
/// All 32 BOs (30 layers + embed + final_norm) stay live until `dev.deinit()`
/// tears down the queue and unmaps them in PASID-safe order.
pub const KfdModel = struct {
    layers: [MoEConfig.num_layers]kfd.KfdBuffer = @splat(.{}),
    embed_buf: kfd.KfdBuffer = .{},
    final_norm_buf: kfd.KfdBuffer = .{},
    stats: LoadStats = .{},

    pub fn load(
        dev: *kfd.KfdDevice,
        host: *ModelHostPages,
        weights_path: [*:0]const u8,
        embed_path: [*:0]const u8,
        final_norm_path: [*:0]const u8,
        f16_scales: bool,
        print_progress: bool,
    ) !KfdModel {
        var model: KfdModel = .{};

        const w_fd_rc = linux.open(weights_path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(w_fd_rc) != .SUCCESS) return error.FileNotFound;
        const w_fd: linux.fd_t = @intCast(w_fd_rc);
        defer _ = linux.close(w_fd);

        const e_fd_rc = linux.open(embed_path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(e_fd_rc) != .SUCCESS) return error.FileNotFound;
        const e_fd: linux.fd_t = @intCast(e_fd_rc);
        defer _ = linux.close(e_fd);

        const fn_fd_rc = linux.open(final_norm_path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(fn_fd_rc) != .SUCCESS) return error.FileNotFound;
        const fn_fd: linux.fd_t = @intCast(fn_fd_rc);
        defer _ = linux.close(fn_fd);

        var file_off: u64 = 0;
        for (0..MoEConfig.num_layers) |li| {
            const layout = LayerLayout.forLayerFmt(li, f16_scales);
            const pages = try mmapHostPages(layout.aligned_size);
            host.layers[li] = pages;

            const t0 = nowNs();
            try preadExact(w_fd, pages, file_off);
            const t1 = nowNs();
            model.layers[li] = try dev.registerUserPtrNonCoherent(pages);
            const t2 = nowNs();

            const read_ns = elapsedNs(t0, t1);
            const map_ns = elapsedNs(t1, t2);
            model.stats.disk_read_ns += read_ns;
            model.stats.userptr_map_ns += map_ns;
            model.stats.total_bytes += layout.aligned_size;
            file_off += layout.aligned_size;

            if (print_progress and ((li + 1) % 5 == 0 or li == 0 or li == MoEConfig.num_layers - 1)) {
                std.debug.print("  loaded layer {d:2}/30 ({s}, {d:.2} GiB total, read={d:.1} ms, map={d:.1} ms)\n", .{
                    li + 1,
                    if (layout.is_global) "global " else "sliding",
                    @as(f64, @floatFromInt(file_off)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(read_ns)) / 1_000_000.0,
                    @as(f64, @floatFromInt(map_ns)) / 1_000_000.0,
                });
            }
        }

        // Tied Q4_0 embedding / LM head (396 MiB FP16 or 440 MiB FP32, exact 4096-byte multiple).
        const embed_bytes = EmbedLayout.totalBytes(f16_scales);
        const embed_pages = try mmapHostPages(embed_bytes);
        host.embed = embed_pages;
        {
            const t0 = nowNs();
            try preadExact(e_fd, embed_pages, 0);
            const t1 = nowNs();
            model.embed_buf = try dev.registerUserPtrNonCoherent(embed_pages);
            const t2 = nowNs();
            model.stats.disk_read_ns += elapsedNs(t0, t1);
            model.stats.userptr_map_ns += elapsedNs(t1, t2);
            model.stats.total_bytes += embed_bytes;
        }

        // Final RMSNorm weights (11,264 B padded to 12,288 B for USERPTR page alignment).
        const fn_pages = try mmapHostPages(EmbedLayout.final_norm_aligned_bytes);
        host.final_norm = fn_pages;
        @memset(fn_pages, 0);
        {
            const t0 = nowNs();
            try preadExact(fn_fd, fn_pages[0..EmbedLayout.final_norm_raw_bytes], 0);
            const t1 = nowNs();
            model.final_norm_buf = try dev.registerUserPtrNonCoherent(fn_pages);
            const t2 = nowNs();
            model.stats.disk_read_ns += elapsedNs(t0, t1);
            model.stats.userptr_map_ns += elapsedNs(t1, t2);
            model.stats.total_bytes += EmbedLayout.final_norm_raw_bytes;
        }

        return model;
    }

    /// Reconstructs token `token_id`'s Q4_0 embedding directly from the cached UMA
    /// table and scales by `sqrt(embed_dim)`, matching `gemma4_moe_run.zig`.
    pub fn reconstructEmbedding(self: *const KfdModel, host: *const ModelHostPages, token_id: u32, f16_scales: bool, out: []f32) !void {
        if (token_id >= MoEConfig.vocab_size) return error.InvalidTokenId;
        if (out.len != MoEConfig.embed_dim) return error.InvalidBufferLength;
        _ = self;
        const raw = host.embed orelse return error.ModelNotLoaded;
        if (raw.len < EmbedLayout.totalBytes(f16_scales)) return error.InvalidBufferLength;

        const row_packed_bytes = MoEConfig.embed_dim / 2;
        const row_blocks = MoEConfig.embed_dim / 32;
        const packed_row = raw[@as(usize, token_id) * row_packed_bytes ..][0..row_packed_bytes];
        const scale_off = EmbedLayout.packed_bytes;
        const prompt_scale: f32 = @sqrt(@as(f32, @floatFromInt(MoEConfig.embed_dim)));

        // Compute only the active typed scale pointer so FP16 buffers never form an OOB
        // `[*]const f32` view past the end of the smaller 396 MiB embedding slab.
        if (f16_scales) {
            const scales_f16_base: [*]const u16 = @ptrCast(@alignCast(raw[scale_off..].ptr));
            const row_scales_f16 = scales_f16_base + @as(usize, token_id) * row_blocks;
            for (0..row_blocks) |b| {
                const scale: f32 = @as(f32, @floatCast(@as(f16, @bitCast(row_scales_f16[b])))) * prompt_scale;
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
        } else {
            const scales_f32_base: [*]const f32 = @ptrCast(@alignCast(raw[scale_off..].ptr));
            const row_scales_f32 = scales_f32_base + @as(usize, token_id) * row_blocks;
            for (0..row_blocks) |b| {
                const scale: f32 = row_scales_f32[b] * prompt_scale;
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
    }
};

/// Single page-aligned cached host slab registered via `KFD USERPTR` holding
/// ping-pong hidden states, scratch buffers, 30-layer KV caches, `final_norm_out`,
/// and the 262,144-float logit vector.
pub const KfdActivations = struct {
    max_seq_len: u32,
    gpu_buf: kfd.KfdBuffer = .{},

    state_a: []f32,
    state_b: []f32,
    norm_x: []f32,
    qkv: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn_out: []f32,
    proj_attn_out: []f32,
    local_x: []f32,
    out_srm: []f32,
    shared_in: []f32,
    shared_h12: []f32,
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
    final_norm_out: []f32,
    logits: []f32,
    argmax_partial_vals: []f32,
    argmax_partial_idx: []u32,
    argmax_best_val: []f32,
    argmax_best_tok: []u32,
    k_caches: [MoEConfig.num_layers][]f32,
    v_caches: [MoEConfig.num_layers][]f32,

    /// Allocates host backing pages into `host_slot` (so the caller unmaps them
    /// strictly after `dev.deinit()`), registers the slab via `USERPTR`, and slices
    /// all 30 KV caches and scratch arrays with 64-byte cache-line alignment.
    pub fn init(dev: *kfd.KfdDevice, host_slot: *?[]align(4096) u8, max_seq_len: u32) !KfdActivations {
        if (max_seq_len == 0 or max_seq_len > MoEConfig.max_seq_len) return error.InvalidMaxSeqLen;

        var kv_total_elems: usize = 0;
        for (0..MoEConfig.num_layers) |li| {
            kv_total_elems += @as(usize, max_seq_len) * LayerLayout.forLayer(li).kv_dim;
        }
        const raw_bytes: usize =
            kv_total_elems * 2 * @sizeOf(f32) +
            @as(usize, MoEConfig.vocab_size) * @sizeOf(f32) +
            2 * 1024 * 1024;
        const slab_bytes = std.mem.alignForward(usize, raw_bytes, 4096);
        const pages = try mmapHostPages(slab_bytes);
        host_slot.* = pages;
        @memset(pages, 0);

        const gpu_buf = try dev.registerUserPtrNonCoherent(pages);

        var cursor: usize = 0;
        const allocF32 = struct {
            fn f(base: []align(4096) u8, cur: *usize, len: usize) []f32 {
                cur.* = std.mem.alignForward(usize, cur.*, 64);
                const ptr: [*]f32 = @ptrCast(@alignCast(base.ptr + cur.*));
                cur.* += len * @sizeOf(f32);
                std.debug.assert(cur.* <= base.len);
                return ptr[0..len];
            }
        }.f;
        const allocU32 = struct {
            fn f(base: []align(4096) u8, cur: *usize, len: usize) []u32 {
                cur.* = std.mem.alignForward(usize, cur.*, 64);
                const ptr: [*]u32 = @ptrCast(@alignCast(base.ptr + cur.*));
                cur.* += len * @sizeOf(u32);
                std.debug.assert(cur.* <= base.len);
                return ptr[0..len];
            }
        }.f;

        var k_caches: [MoEConfig.num_layers][]f32 = undefined;
        var v_caches: [MoEConfig.num_layers][]f32 = undefined;
        for (0..MoEConfig.num_layers) |li| {
            const elems = @as(usize, max_seq_len) * LayerLayout.forLayer(li).kv_dim;
            k_caches[li] = allocF32(pages, &cursor, elems);
            v_caches[li] = allocF32(pages, &cursor, elems);
        }

        const max_q_dim: usize = LayerLayout.global.q_dim; // 8192
        const max_kv_dim: usize = LayerLayout.sliding.kv_dim; // 2048
        const s_mlp: usize = MoEConfig.standard_mlp_dim;
        // Contiguous packed Q/K/(V) and Shared Gate/Up buffers allow fusing
        // Q+K+V (55 fewer dispatches/tok) and SG+SU (30 fewer dispatches/tok)
        // with the existing Q4_0 GEMV kernel and zero extra push constants.
        const qkv_buf = allocF32(pages, &cursor, max_q_dim + max_kv_dim * 2);
        const shared_h12_buf = allocF32(pages, &cursor, s_mlp * 2);
        // Contiguous `[shared_in | router_in | moe_in]` buffer allows fusing `res1` + all 3
        // parallel FFN input RMSNorms into ONE 128-byte push-root dispatch.
        const out_srm_buf = allocF32(pages, &cursor, @as(usize, MoEConfig.embed_dim) * 3);
        const emb_len: usize = MoEConfig.embed_dim;

        return .{
            .max_seq_len = max_seq_len,
            .gpu_buf = gpu_buf,
            .state_a = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .state_b = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .norm_x = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .qkv = qkv_buf,
            .q = qkv_buf[0..max_q_dim],
            .k = qkv_buf[max_q_dim .. max_q_dim + max_kv_dim],
            .v = qkv_buf[max_q_dim + max_kv_dim .. max_q_dim + max_kv_dim * 2],
            .attn_out = allocF32(pages, &cursor, max_q_dim),
            .proj_attn_out = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .local_x = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .out_srm = out_srm_buf,
            .shared_in = out_srm_buf[0..emb_len],
            .shared_h12 = shared_h12_buf,
            .shared_h1 = shared_h12_buf[0..s_mlp],
            .shared_h2 = shared_h12_buf[s_mlp .. s_mlp * 2],
            .shared_act = allocF32(pages, &cursor, MoEConfig.standard_mlp_dim),
            .shared_mlp_out = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .shared_h1_norm = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .router_in = out_srm_buf[emb_len .. emb_len * 2],
            .router_logits = allocF32(pages, &cursor, MoEConfig.num_experts),
            .top_idx = allocU32(pages, &cursor, MoEConfig.top_k_experts),
            .top_weights = allocF32(pages, &cursor, MoEConfig.top_k_experts),
            .moe_in = out_srm_buf[emb_len * 2 .. emb_len * 3],
            .exp_act = allocF32(pages, &cursor, @as(usize, MoEConfig.top_k_experts) * MoEConfig.expert_mlp_dim),
            .moe_out = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .moe_out_norm = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .final_norm_out = allocF32(pages, &cursor, MoEConfig.embed_dim),
            .logits = allocF32(pages, &cursor, MoEConfig.vocab_size),
            .argmax_partial_vals = allocF32(pages, &cursor, 256),
            .argmax_partial_idx = allocU32(pages, &cursor, 256),
            .argmax_best_val = allocF32(pages, &cursor, 1),
            .argmax_best_tok = allocU32(pages, &cursor, 1),
            .k_caches = k_caches,
            .v_caches = v_caches,
        };
    }

    pub fn zeroKvCaches(self: *KfdActivations) void {
        for (0..MoEConfig.num_layers) |li| {
            @memset(self.k_caches[li], 0.0);
            @memset(self.v_caches[li], 0.0);
        }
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

/// Overflow-safe ceiling integer division (`b > 0`).
fn ceilDiv(a: u32, b: u32) u32 {
    if (a == 0) return 0;
    return 1 + (a - 1) / b;
}

inline fn hostStoreFence() void {
    if (builtin.cpu.arch == .x86_64) {
        asm volatile ("sfence" ::: .{ .memory = true });
    } else {
        var dummy: u8 = 0;
        @atomicStore(u8, &dummy, 1, .seq_cst);
    }
}

fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    const rc = linux.clock_gettime(.MONOTONIC, &ts);
    if (linux.errno(rc) != .SUCCESS) return 0;
    return @as(u64, @intCast(@max(ts.sec, 0))) * 1_000_000_000 + @as(u64, @intCast(@max(ts.nsec, 0)));
}

/// Saturating elapsed duration so clock failures or non-monotonic readings never panic.
pub inline fn elapsedNs(start: u64, end: u64) u64 {
    return end -| start;
}

/// Decimal GB/s (`bytes / ns`, since `1 B/ns = 1e9 B/s`); returns `0.0` when `ns == 0`.
pub inline fn bytesPerSecGb(bytes: u64, ns: u64) f64 {
    if (ns == 0) return 0.0;
    return @as(f64, @floatFromInt(bytes)) / @as(f64, @floatFromInt(ns));
}

/// Throughput in tokens/s; returns `0.0` when `tokens == 0` or `ms <= 0.0`.
pub inline fn tokensPerSec(tokens: usize, ms: f64) f64 {
    if (tokens == 0 or ms <= 0.0) return 0.0;
    return (@as(f64, @floatFromInt(tokens)) * 1000.0) / ms;
}

fn mmapHostPages(byte_len: usize) ![]align(4096) u8 {
    if (byte_len == 0) return error.InvalidSize;
    const rc = linux.mmap(
        null,
        byte_len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (linux.errno(rc) != .SUCCESS or rc == 0) return error.OutOfMemory;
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

/// Enqueues all 17 AQL dispatches for one Gemma-4 MoE layer (after Q+K+V, SG+SU,
/// post-attn residual+triple RMSNorm, and FFN combine+post-norm+residual+scalar fusions)
/// without ringing the doorbell or waiting. Sets `barrier = true` on the first dispatch
/// so chained multi-layer execution strictly observes `x_in`.
fn enqueueKfdLayer(
    dev: *kfd.KfdDevice,
    tracer: ?*TraceCtx,
    k: *const KfdKernels,
    weights_va: u64,
    layout: *const LayerLayout,
    a: *const KfdActivations,
    layer_idx: usize,
    x_in: []const f32,
    x_out: []f32,
    pos: u32,
    f16_scales: bool,
    final_sig: ?kfd.KfdSignal,
) !void {
    const wg: [3]u32 = .{ 64, 1, 1 };
    const wg_norm: [3]u32 = .{ 256, 1, 1 };
    const li: i16 = @intCast(layer_idx);
    const emb: usize = MoEConfig.embed_dim;
    const s_mlp: usize = MoEConfig.standard_mlp_dim;
    const e_mlp: usize = MoEConfig.expert_mlp_dim;
    const n_exp: usize = MoEConfig.num_experts;
    const inv_theta_log: f32 = -@log(layout.rope_theta) / @as(f32, @floatFromInt(layout.head_dim / 2));
    const r_scale_factor: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(MoEConfig.embed_dim)));
    const dims_packed = try packRopeDims(layout.heads, layout.kv_heads, layout.head_dim, layout.rotary_pairs);
    const norm_bytes: u64 = @as(u64, MoEConfig.embed_dim) * 12;

    // 1. Attention input RMSNorm (Layer 0 acquires `.system` to observe host-written embed;
    // subsequent layers stay GPU-L2 resident via `.agent`).
    const first_acq: kfd.FenceScope = if (layer_idx == 0) .system else .agent;
    const pc_in_norm: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, x_in),
        .w = KfdActivations.cgWeight(f32, weights_va, layout.input_layernorm, emb),
        .out = KfdActivations.gSlice(f32, a.norm_x),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    };
    try enqueueKernel(dev, tracer, .rmsnorm, k.rmsnorm, li, wg_norm, wg_norm, std.mem.asBytes(&pc_in_norm), norm_bytes, true, first_acq, .agent, null);

    // 2. Fused Q+K+(V) projection in ONE dispatch (wq/wk/wv + scales are contiguous in
    // LayerLayout; q/k/v slices share contiguous `a.qkv`, eliminating 55 dispatches and
    // 55 `norm_x` sweeps per token while doubling/tripling grid saturation).
    const qkv_rows: u32 = if (layout.is_global) layout.q_dim + layout.kv_dim else layout.q_dim + layout.kv_dim * 2;
    const scale_sz: usize = if (f16_scales) 2 else 4;
    std.debug.assert(layout.wk_packed == layout.wq_packed + (@as(usize, layout.q_dim) * emb) / 2);
    std.debug.assert(layout.wk_scales == layout.wq_scales + ((@as(usize, layout.q_dim) * emb) / 32) * scale_sz);
    if (!layout.is_global) {
        std.debug.assert(layout.wv_packed == layout.wk_packed + (@as(usize, layout.kv_dim) * emb) / 2);
        std.debug.assert(layout.wv_scales == layout.wk_scales + ((@as(usize, layout.kv_dim) * emb) / 32) * scale_sz);
    }
    const q_out = a.qkv[0..layout.q_dim];
    const k_out = a.qkv[layout.q_dim .. layout.q_dim + layout.kv_dim];
    const v_out = if (layout.is_global) k_out else a.qkv[layout.q_dim + layout.kv_dim .. qkv_rows];

    const pc_qkv: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.wq_packed, (@as(usize, qkv_rows) * emb) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.wq_scales, (@as(usize, qkv_rows) * emb) / 32),
        .x = KfdActivations.cgSlice(f32, a.norm_x),
        .out = KfdActivations.gSlice(f32, a.qkv[0..qkv_rows]),
        .rows = qkv_rows,
        .cols = MoEConfig.embed_dim,
    };
    try enqueueKernel(dev, tracer, .q4_gemv, k.q4_attn_mlp.kernel, li, .{ k.q4_attn_mlp.gridX(qkv_rows), 1, 1 }, k.q4_attn_mlp.wg(), std.mem.asBytes(&pc_qkv), q4GemvBytes(qkv_rows, MoEConfig.embed_dim, f16_scales), true, .agent, .agent, null);

    // 3. Per-head Q/K/V RMSNorm + RoPE + KV cache store.
    const pc_rope: Gemma4RopeQkNormPush = .{
        .q = KfdActivations.gSlice(f32, q_out),
        .k = KfdActivations.cgSlice(f32, k_out),
        .v = KfdActivations.cgSlice(f32, v_out),
        .q_norm = KfdActivations.cgWeight(f32, weights_va, layout.q_norm, layout.head_dim),
        .k_norm = KfdActivations.cgWeight(f32, weights_va, layout.k_norm, layout.head_dim),
        .k_cache = KfdActivations.gSlice(f32, a.k_caches[layer_idx]),
        .v_cache = KfdActivations.gSlice(f32, a.v_caches[layer_idx]),
        .dims_packed = dims_packed,
        .pos = pos,
        .eps = MoEConfig.rms_norm_eps,
        .inv_theta_log = inv_theta_log,
    };
    const rope_bytes: u64 = (@as(u64, layout.q_dim) * 2 + @as(u64, layout.kv_dim) * (if (layout.is_global) @as(u64, 3) else @as(u64, 4)) + @as(u64, layout.head_dim) * 2) * 4;
    try enqueueKernel(dev, tracer, .rope_qknorm, k.rope_qknorm, li, .{ (layout.heads + layout.kv_heads * 2) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_rope), rope_bytes, true, .agent, .agent, null);

    // 4. GQA decode attention.
    const pc_attn: Gemma4AttnDecodePush = .{
        .q = KfdActivations.cgSlice(f32, q_out),
        .k_cache = KfdActivations.cgSlice(f32, a.k_caches[layer_idx]),
        .v_cache = KfdActivations.cgSlice(f32, a.v_caches[layer_idx]),
        .out = KfdActivations.gSlice(f32, a.attn_out),
        .n_heads = layout.heads,
        .n_kv_heads = layout.kv_heads,
        .head_dim = layout.head_dim,
        .seq_len = pos + 1,
        .scale = MoEConfig.attn_scale,
        .softmax_eps = MoEConfig.softmax_eps,
    };
    const attn_bytes: u64 = (@as(u64, layout.q_dim) * 2 + @as(u64, pos + 1) * @as(u64, layout.kv_dim) * 2) * 4;
    try enqueueKernel(dev, tracer, .attn_decode, k.attn_decode, li, .{ layout.heads * 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&pc_attn), attn_bytes, true, .agent, .agent, null);

    // 5. O projection -> post-attn RMSNorm -> residual add -> `local_x`.
    const pc_wo: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.wo_packed, (emb * @as(usize, layout.q_dim)) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.wo_scales, (emb * @as(usize, layout.q_dim)) / 32),
        .x = KfdActivations.cgSlice(f32, a.attn_out),
        .out = KfdActivations.gSlice(f32, a.proj_attn_out),
        .rows = MoEConfig.embed_dim,
        .cols = layout.q_dim,
    };
    try enqueueKernel(dev, tracer, .q4_gemv, k.q4_attn_mlp.kernel, li, .{ k.q4_attn_mlp.gridX(MoEConfig.embed_dim), 1, 1 }, k.q4_attn_mlp.wg(), std.mem.asBytes(&pc_wo), q4GemvBytes(MoEConfig.embed_dim, layout.q_dim, f16_scales), true, .agent, .agent, null);

    const pc_pa_norm: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, a.proj_attn_out),
        .w = KfdActivations.cgWeight(f32, weights_va, layout.post_attention_layernorm, emb),
        .out = KfdActivations.gSlice(f32, a.proj_attn_out),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    };
    try enqueueKernel(dev, tracer, .rmsnorm, k.rmsnorm, li, wg_norm, wg_norm, std.mem.asBytes(&pc_pa_norm), norm_bytes, true, .agent, .agent, null);

    // 6. Fused post-attn residual add + triple FFN input RMSNorm (shared, router, MoE)
    // in ONE dispatch (eliminates 90 dispatches + 60 full-GPU barriers per token).
    const pc_res_triple: ResTripleRmsNormPush = .{
        .x_in = KfdActivations.cgSlice(f32, x_in),
        .attn_norm = KfdActivations.cgSlice(f32, a.proj_attn_out),
        .w_s = KfdActivations.cgWeight(f32, weights_va, layout.pre_feedforward_layernorm, emb),
        .w_r = KfdActivations.cgWeight(f32, weights_va, layout.router_scale, emb),
        .w_m = KfdActivations.cgWeight(f32, weights_va, layout.pre_feedforward_layernorm_2, emb),
        .h_out = KfdActivations.gSlice(f32, a.local_x),
        .out_srm = KfdActivations.gSlice(f32, a.out_srm),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .r_extra_scale = r_scale_factor,
    };
    const res_triple_bytes: u64 = @as(u64, MoEConfig.embed_dim) * 9 * 4;
    try enqueueKernel(dev, tracer, .res_triple_rmsnorm, k.res_triple_rmsnorm, li, wg_norm, wg_norm, std.mem.asBytes(&pc_res_triple), res_triple_bytes, true, .agent, .agent, null);

    // 7. Fused Shared Gate+Up in ONE dispatch (wg/wu + scales are contiguous in LayerLayout;
    // `shared_h1`/`shared_h2` alias `shared_h12`, eliminating 30 dispatches & 30 `shared_in`
    // sweeps per token). Router logits still run in parallel with `barrier = false`.
    std.debug.assert(layout.w_up_packed == layout.w_gate_packed + (s_mlp * emb) / 2);
    std.debug.assert(layout.w_up_scales == layout.w_gate_scales + ((s_mlp * emb) / 32) * scale_sz);
    const sgu_rows: u32 = MoEConfig.standard_mlp_dim * 2;
    const pc_sgu: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.w_gate_packed, (@as(usize, sgu_rows) * emb) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.w_gate_scales, (@as(usize, sgu_rows) * emb) / 32),
        .x = KfdActivations.cgSlice(f32, a.shared_in),
        .out = KfdActivations.gSlice(f32, a.shared_h12),
        .rows = sgu_rows,
        .cols = MoEConfig.embed_dim,
    };
    try enqueueKernel(dev, tracer, .q4_gemv, k.q4_attn_mlp.kernel, li, .{ k.q4_attn_mlp.gridX(sgu_rows), 1, 1 }, k.q4_attn_mlp.wg(), std.mem.asBytes(&pc_sgu), q4GemvBytes(sgu_rows, MoEConfig.embed_dim, f16_scales), true, .agent, .agent, null);

    const pc_rlog: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.w_router_packed, (n_exp * emb) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.w_router_scales, (n_exp * emb) / 32),
        .x = KfdActivations.cgSlice(f32, a.router_in),
        .out = KfdActivations.gSlice(f32, a.router_logits),
        .rows = MoEConfig.num_experts,
        .cols = MoEConfig.embed_dim,
    };
    try enqueueKernel(dev, tracer, .q4_gemv, k.q4_router.kernel, li, .{ k.q4_router.gridX(MoEConfig.num_experts), 1, 1 }, k.q4_router.wg(), std.mem.asBytes(&pc_rlog), q4GemvBytes(MoEConfig.num_experts, MoEConfig.embed_dim, f16_scales), false, .agent, .agent, null);

    // 8. Shared GeGLU + Router Top-8.
    const pc_geglu: Gemma4GeGluPush = .{
        .gate = KfdActivations.cgSlice(f32, a.shared_h1),
        .up = KfdActivations.cgSlice(f32, a.shared_h2),
        .out = KfdActivations.gSlice(f32, a.shared_act),
        .n = MoEConfig.standard_mlp_dim,
    };
    try enqueueKernel(dev, tracer, .geglu, k.geglu, li, .{ ceilDiv(MoEConfig.standard_mlp_dim, 64) * 64, 1, 1 }, wg, std.mem.asBytes(&pc_geglu), @as(u64, MoEConfig.standard_mlp_dim) * 12, true, .agent, .agent, null);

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
    const router_bytes: u64 = (@as(u64, MoEConfig.num_experts) * 2 + @as(u64, MoEConfig.top_k_experts) * 2) * 4;
    try enqueueKernel(dev, tracer, .router_top8, k.router_top8, li, .{ 64, 1, 1 }, wg, std.mem.asBytes(&pc_router), router_bytes, false, .agent, .agent, null);

    // 9. Shared Down + Top-8 Expert Gate+Up+GeGLU (2D grid: Y = top_k = 8).
    const pc_sdown: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, weights_va, layout.w_down_packed, (emb * s_mlp) / 8),
        .scales = KfdActivations.cgWeight(u16, weights_va, layout.w_down_scales, (emb * s_mlp) / 32),
        .x = KfdActivations.cgSlice(f32, a.shared_act),
        .out = KfdActivations.gSlice(f32, a.shared_mlp_out),
        .rows = MoEConfig.embed_dim,
        .cols = MoEConfig.standard_mlp_dim,
    };
    try enqueueKernel(dev, tracer, .q4_gemv, k.q4_attn_mlp.kernel, li, .{ k.q4_attn_mlp.gridX(MoEConfig.embed_dim), 1, 1 }, k.q4_attn_mlp.wg(), std.mem.asBytes(&pc_sdown), q4GemvBytes(MoEConfig.embed_dim, MoEConfig.standard_mlp_dim, f16_scales), true, .agent, .agent, null);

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
    // Nominal unpruned top-8 traffic (actual DRAM reads drop slightly when router prunes < 0.05).
    const mgu_elems: u64 = @as(u64, MoEConfig.top_k_experts) * @as(u64, MoEConfig.expert_mlp_dim * 2) * @as(u64, MoEConfig.embed_dim);
    const mgu_bytes: u64 = (if (f16_scales) (mgu_elems * 9) / 16 else (mgu_elems * 5) / 8) +
        (@as(u64, MoEConfig.embed_dim) + @as(u64, MoEConfig.top_k_experts) * @as(u64, MoEConfig.expert_mlp_dim)) * 4;
    try enqueueKernel(dev, tracer, .moe_gate_up, k.moe_gate_up_choice.kernel, li, .{ k.moe_gate_up_choice.gridX(MoEConfig.expert_mlp_dim), MoEConfig.top_k_experts, 1 }, k.moe_gate_up_choice.wg(), std.mem.asBytes(&pc_mgu), mgu_bytes, false, .agent, .agent, null);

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
    try enqueueKernel(dev, tracer, .rmsnorm, k.rmsnorm, li, wg_norm, wg_norm, std.mem.asBytes(&pc_sn1), norm_bytes, true, .agent, .agent, null);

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
    const mdown_elems: u64 = @as(u64, MoEConfig.top_k_experts) * @as(u64, MoEConfig.embed_dim) * @as(u64, MoEConfig.expert_mlp_dim);
    const mdown_bytes: u64 = (if (f16_scales) (mdown_elems * 9) / 16 else (mdown_elems * 5) / 8) +
        (@as(u64, MoEConfig.embed_dim) + @as(u64, MoEConfig.top_k_experts) * @as(u64, MoEConfig.expert_mlp_dim)) * 4;
    try enqueueKernel(dev, tracer, .moe_down_sum, k.moe_down_choice.kernel, li, .{ k.moe_down_choice.gridX(MoEConfig.embed_dim), 1, 1 }, k.moe_down_choice.wg(), std.mem.asBytes(&pc_mdown), mdown_bytes, false, .agent, .agent, null);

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
    try enqueueKernel(dev, tracer, .rmsnorm, k.rmsnorm, li, wg_norm, wg_norm, std.mem.asBytes(&pc_mn2), norm_bytes, true, .agent, .agent, null);

    // 11b. Fused FFN combine + post-FFN RMSNorm + residual add + `layer_scalar` multiply
    // in ONE dispatch (eliminates 60 dispatches + 60 full-GPU barriers per token).
    const pc_ffn_post: FfnPostFusePush = .{
        .sn1 = KfdActivations.cgSlice(f32, a.shared_h1_norm),
        .mn2 = KfdActivations.cgSlice(f32, a.moe_out_norm),
        .w_pffn = KfdActivations.cgWeight(f32, weights_va, layout.post_feedforward_layernorm, emb),
        .h_in = KfdActivations.cgSlice(f32, a.local_x),
        .scalar = KfdActivations.cgWeight(f32, weights_va, layout.layer_scalar, 1),
        .x_out = KfdActivations.gSlice(f32, x_out),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
    };
    const ffn_post_bytes: u64 = @as(u64, MoEConfig.embed_dim) * 5 * 4;
    const last_rel: kfd.FenceScope = if (final_sig != null) .system else .agent;
    try enqueueKernel(dev, tracer, .ffn_post_fuse, k.ffn_post_fuse, li, wg_norm, wg_norm, std.mem.asBytes(&pc_ffn_post), ffn_post_bytes, true, .agent, last_rel, final_sig);
}

/// Runs all 30 Gemma-4 layers (plus optional `final_norm` + tied 262k Q4_0 LM head)
/// in ONE AQL ring batch, committing with ONE MMIO doorbell write and ONE signal wait.
fn runForwardAllLayers(
    dev: *kfd.KfdDevice,
    tracer: ?*TraceCtx,
    k: *const KfdKernels,
    model: *const KfdModel,
    a: *const KfdActivations,
    pos: u32,
    f16_scales: bool,
    compute_logits: bool,
    capture_trace: bool,
) !void {
    if (pos >= a.max_seq_len or pos >= MoEConfig.max_seq_len) return error.PosOutOfBounds;
    hostStoreFence();

    // Caller owns `tr.beginToken(capture_trace)` strictly BEFORE `reconstructEmbedding`
    // so the `embed_reconstruct` host span is preserved across the full token lifecycle.
    if (tracer) |tr| std.debug.assert(tr.capture_meta == capture_trace);
    const t_enq0 = if (tracer != null and capture_trace) nowNs() else 0;

    const saved_pkt = dev.packet_idx;
    const saved_db = dev.doorbell_count;
    const saved_pending = dev.pending_doorbell;
    const sig = try dev.allocSignal();
    // Roll back unpublished packets and release `sig` only if no doorbell was rung,
    // so a mid-batch enqueue error never leaks a signal slot or leaves stale AQL
    // packets pending, while a post-doorbell timeout never reuses an in-flight signal.
    errdefer if (dev.doorbell_count == saved_db) {
        _ = dev.discardPendingBatch(saved_pkt, saved_db, saved_pending);
        dev.releaseSignal(sig);
    };

    for (0..MoEConfig.num_layers) |li| {
        const x_in = if ((li & 1) == 0) a.state_a else a.state_b;
        const x_out = if ((li & 1) == 0) a.state_b else a.state_a;
        const layer_sig: ?kfd.KfdSignal = if (!compute_logits and li + 1 == MoEConfig.num_layers) sig else null;
        try enqueueKfdLayer(dev, tracer, k, model.layers[li].va_addr, LayerLayout.forLayerFmt(li, f16_scales), a, li, x_in, x_out, pos, f16_scales, layer_sig);
    }

    if (compute_logits) {
        const final_hidden = if ((MoEConfig.num_layers & 1) == 0) a.state_a else a.state_b;
        try enqueueLmHead(dev, tracer, k, model, a, final_hidden, f16_scales, sig);
    }

    const t_submit = if (tracer != null and capture_trace) nowNs() else 0;
    if (tracer) |tr| {
        if (capture_trace) {
            try tr.session.recordHostSpan(.{
                .name_id = tr.host_enqueue_id,
                .kind = 1,
                .lane_id = 0,
                .t_start_ns = t_enq0,
                .t_end_ns = t_submit,
            });
            tr.markSubmitted(t_submit);
        }
    }

    try dev.submitAndWait(sig);

    if (tracer) |tr| {
        if (capture_trace) {
            const t_done = nowNs();
            try tr.session.recordHostSpan(.{
                .name_id = tr.host_submit_id,
                .kind = 2,
                .lane_id = 0,
                .t_start_ns = t_submit,
                .t_end_ns = t_done,
            });
            try tr.drainCapturedToken(t_submit);
        }
    }
}

fn enqueueLmHead(
    dev: *kfd.KfdDevice,
    tracer: ?*TraceCtx,
    k: *const KfdKernels,
    model: *const KfdModel,
    a: *const KfdActivations,
    hidden_in: []const f32,
    f16_scales: bool,
    sig: ?kfd.KfdSignal,
) !void {
    const wg_256: [3]u32 = .{ 256, 1, 1 };
    const pc_fn: Gemma4RmsNormPush = .{
        .x = KfdActivations.cgSlice(f32, hidden_in),
        .w = KfdActivations.cgWeight(f32, model.final_norm_buf.va_addr, 0, MoEConfig.embed_dim),
        .out = KfdActivations.gSlice(f32, a.final_norm_out),
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    };
    try enqueueKernel(dev, tracer, .rmsnorm, k.rmsnorm, -1, wg_256, wg_256, std.mem.asBytes(&pc_fn), @as(u64, MoEConfig.embed_dim) * 12, true, .agent, .agent, null);

    const pc_lm: Gemma4Q4GemvPush = .{
        .packed_w = KfdActivations.cgWeight(u32, model.embed_buf.va_addr, 0, EmbedLayout.packed_bytes / @sizeOf(u32)),
        .scales = KfdActivations.cgWeight(u16, model.embed_buf.va_addr, EmbedLayout.packed_bytes, @as(usize, MoEConfig.vocab_size) * (MoEConfig.embed_dim / 32)),
        .x = KfdActivations.cgSlice(f32, a.final_norm_out),
        .out = KfdActivations.gSlice(f32, a.logits),
        .rows = MoEConfig.vocab_size,
        .cols = MoEConfig.embed_dim,
    };
    try enqueueKernel(dev, tracer, .q4_gemv, k.q4_lm_head.kernel, -1, .{ k.q4_lm_head.gridX(MoEConfig.vocab_size), 1, 1 }, k.q4_lm_head.wg(), std.mem.asBytes(&pc_lm), q4GemvBytes(MoEConfig.vocab_size, MoEConfig.embed_dim, f16_scales), true, .agent, .agent, null);

    // 2-stage GPU greedy argmax over 262,144 logits inside the same AQL batch:
    // Stage 0 (256 WGs × 256 threads) -> Stage 1 (1 WG × 256 threads, `release = .system`).
    const argmax_wgs: u32 = 256;
    const pc_am0: Gemma4ArgmaxPush = .{
        .in_vals = KfdActivations.cgSlice(f32, a.logits),
        .in_idx = KfdActivations.cgSlice(u32, a.argmax_partial_idx),
        .out_vals = KfdActivations.gSlice(f32, a.argmax_partial_vals),
        .out_idx = KfdActivations.gSlice(u32, a.argmax_partial_idx),
        .n = MoEConfig.vocab_size,
        .num_wgs = argmax_wgs,
        .stage = 0,
    };
    const am0_bytes: u64 = @as(u64, MoEConfig.vocab_size) * 4 + @as(u64, argmax_wgs) * 8;
    try enqueueKernel(dev, tracer, .argmax, k.argmax, -1, .{ argmax_wgs * 256, 1, 1 }, wg_256, std.mem.asBytes(&pc_am0), am0_bytes, true, .agent, .agent, null);

    const pc_am1: Gemma4ArgmaxPush = .{
        .in_vals = KfdActivations.cgSlice(f32, a.argmax_partial_vals),
        .in_idx = KfdActivations.cgSlice(u32, a.argmax_partial_idx),
        .out_vals = KfdActivations.gSlice(f32, a.argmax_best_val),
        .out_idx = KfdActivations.gSlice(u32, a.argmax_best_tok),
        .n = argmax_wgs,
        .num_wgs = 1,
        .stage = 1,
    };
    const final_rel: kfd.FenceScope = if (sig != null) .system else .agent;
    try enqueueKernel(dev, tracer, .argmax, k.argmax, -1, wg_256, wg_256, std.mem.asBytes(&pc_am1), @as(u64, argmax_wgs) * 8 + 8, true, .agent, final_rel, sig);
}

/// Pure-Zig vocab decoder loaded straight from `tokenizer.json` (zero Python at runtime).
pub const VocabDecoder = struct {
    arena: std.heap.ArenaAllocator,
    pieces: [][]const u8,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !VocabDecoder {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const data = try std.Io.Dir.readFileAlloc(std.Io.Dir.cwd(), io, path, aa, .limited(64 * 1024 * 1024));
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, aa, data, .{});
        const root = switch (parsed) {
            .object => |o| o,
            else => return error.InvalidTokenizerJson,
        };

        const pieces = try aa.alloc([]const u8, MoEConfig.vocab_size);
        @memset(pieces, "");

        if (root.get("model")) |model_val| {
            if (model_val == .object) {
                if (model_val.object.get("vocab")) |vocab_val| {
                    if (vocab_val == .object) {
                        var it = vocab_val.object.iterator();
                        while (it.next()) |entry| {
                            if (entry.value_ptr.* == .integer) {
                                const id = entry.value_ptr.integer;
                                if (id >= 0 and id < MoEConfig.vocab_size) {
                                    pieces[@intCast(id)] = entry.key_ptr.*;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (root.get("added_tokens")) |added_val| {
            if (added_val == .array) {
                for (added_val.array.items) |item| {
                    if (item != .object) continue;
                    const id_v = item.object.get("id") orelse continue;
                    const content_v = item.object.get("content") orelse continue;
                    if (id_v == .integer and content_v == .string) {
                        if (id_v.integer >= 0 and id_v.integer < MoEConfig.vocab_size) {
                            pieces[@intCast(id_v.integer)] = content_v.string;
                        }
                    }
                }
            }
        }

        return .{ .arena = arena, .pieces = pieces };
    }

    /// Decodes one SentencePiece-BPE token (`▁` -> `' '`, `<0xHH>` -> raw byte) into `out`.
    pub fn decodeInto(self: *const VocabDecoder, token_id: u32, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        if (token_id >= self.pieces.len) return;
        const p = self.pieces[token_id];
        if (p.len == 6 and p[0] == '<' and p[1] == '0' and p[2] == 'x' and p[5] == '>') {
            if (std.fmt.parseInt(u8, p[3..5], 16)) |byte| {
                try out.append(gpa, byte);
                return;
            } else |_| {}
        }
        var i: usize = 0;
        while (i < p.len) {
            if (i + 3 <= p.len and p[i] == 0xe2 and p[i + 1] == 0x96 and p[i + 2] == 0x81) {
                try out.append(gpa, ' ');
                i += 3;
            } else {
                try out.append(gpa, p[i]);
                i += 1;
            }
        }
    }

    pub fn deinit(self: *VocabDecoder) void {
        self.arena.deinit();
    }
};

/// Returns the index and value of the maximum element in `logits` (greedy argmax).
/// Softcap is strictly monotone, so raw logits preserve argmax exactly.
pub fn argmaxLogits(logits: []const f32) struct { token: u32, val: f32 } {
    var best_val: f32 = -std.math.inf(f32);
    var best_idx: u32 = 0;
    for (logits, 0..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = @intCast(i);
        }
    }
    return .{ .token = best_idx, .val = best_val };
}

pub const CliOptions = struct {
    prompt_text: []const u8 = default_prompt_text,
    custom_prompt_ids: ?[]u32 = null,
    max_tokens: usize = default_gen_tokens,
    max_seq: u32 = default_max_seq_len,
    hsaco_dir: []const u8 = default_hsaco_dir,
    weights_path: []const u8 = default_weights_path,
    embed_path: []const u8 = default_embed_path,
    final_norm_path: []const u8 = default_final_norm_path,
    tokenizer_path: []const u8 = default_tokenizer_path,
    trace_waves: bool = false,
    trace_summary: bool = false,
    trace_out: []const u8 = default_trace_out_path,
    trace_json_out: []const u8 = default_trace_json_path,
    f16_scales: bool = true,
    explicit_weights: bool = false,
    explicit_embed: bool = false,
    explicit_hsaco: bool = false,
    autotune_enabled: bool = false,
    autotune_cache_dir: ?[]const u8 = null,
    force_retune: bool = false,

    pub fn deinit(self: *CliOptions, gpa: std.mem.Allocator) void {
        if (self.custom_prompt_ids) |ids| {
            gpa.free(ids);
            self.custom_prompt_ids = null;
        }
    }

    pub fn promptIds(self: *const CliOptions) []const u32 {
        return self.custom_prompt_ids orelse &default_prompt_ids;
    }
};

/// Parses a comma-separated list of token IDs (e.g. `"2,105,2364,107"`).
pub fn parsePromptIds(gpa: std.mem.Allocator, raw: []const u8) ![]u32 {
    if (raw.len == 0) return error.InvalidPromptIds;
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(gpa);

    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |tok_str| {
        const trimmed = std.mem.trim(u8, tok_str, " \t");
        if (trimmed.len == 0) return error.InvalidPromptIds;
        const id = std.fmt.parseInt(u32, trimmed, 10) catch return error.InvalidPromptIds;
        if (id >= MoEConfig.vocab_size) return error.InvalidTokenId;
        try list.append(gpa, id);
    }
    if (list.items.len == 0) return error.InvalidPromptIds;
    return try list.toOwnedSlice(gpa);
}

pub fn parseCliArgs(gpa: std.mem.Allocator, args: []const []const u8) !CliOptions {
    var opts: CliOptions = .{};
    errdefer opts.deinit(gpa);

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--prompt")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (!std.mem.eql(u8, args[i], default_prompt_text)) {
                return error.UnsupportedCustomPrompt;
            }
            opts.prompt_text = args[i];
        } else if (std.mem.eql(u8, arg, "--prompt-ids")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            // Parse before freeing `old` so a failing second flag never triggers a
            // double-free during `errdefer opts.deinit(gpa)`.
            const new_ids = try parsePromptIds(gpa, args[i]);
            if (opts.custom_prompt_ids) |old| gpa.free(old);
            opts.custom_prompt_ids = new_ids;
            opts.prompt_text = "<custom token ids>";
        } else if (std.mem.eql(u8, arg, "--max-tokens")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            opts.max_tokens = std.fmt.parseInt(usize, args[i], 10) catch return error.InvalidArgument;
        } else if (std.mem.eql(u8, arg, "--max-seq")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            const v = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidArgument;
            if (v == 0 or v > MoEConfig.max_seq_len) return error.InvalidMaxSeqLen;
            opts.max_seq = v;
        } else if (std.mem.eql(u8, arg, "--hsaco-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            opts.hsaco_dir = args[i];
            opts.explicit_hsaco = true;
        } else if (std.mem.eql(u8, arg, "--weights")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            opts.weights_path = args[i];
            opts.explicit_weights = true;
        } else if (std.mem.eql(u8, arg, "--embed")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            opts.embed_path = args[i];
            opts.explicit_embed = true;
        } else if (std.mem.eql(u8, arg, "--f32-scales")) {
            opts.f16_scales = false;
            if (!opts.explicit_weights) opts.weights_path = default_weights_path_f32;
            if (!opts.explicit_embed) opts.embed_path = default_embed_path_f32;
            if (!opts.explicit_hsaco) opts.hsaco_dir = default_hsaco_dir_f32;
        } else if (std.mem.eql(u8, arg, "--final-norm")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            opts.final_norm_path = args[i];
        } else if (std.mem.eql(u8, arg, "--tokenizer")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            opts.tokenizer_path = args[i];
        } else if (std.mem.eql(u8, arg, "--trace-waves")) {
            opts.trace_waves = true;
            opts.trace_summary = true;
        } else if (std.mem.eql(u8, arg, "--trace-summary")) {
            opts.trace_summary = true;
        } else if (std.mem.eql(u8, arg, "--trace-out")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            opts.trace_out = args[i];
        } else if (std.mem.eql(u8, arg, "--trace-json-out")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            opts.trace_json_out = args[i];
        } else if (std.mem.eql(u8, arg, "--autotune")) {
            opts.autotune_enabled = true;
        } else if (std.mem.eql(u8, arg, "--autotune-cache-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            opts.autotune_cache_dir = if (args[i].len == 0) null else args[i];
        } else if (std.mem.eql(u8, arg, "--force-retune")) {
            opts.force_retune = true;
        } else {
            return error.InvalidArgument;
        }
    }

    if (opts.promptIds().len >= opts.max_seq) return error.PromptExceedsMaxSeq;
    return opts;
}

/// Returns the median of `samples[0..samples.len]` sorted in-place.
fn medianF64(samples: []f64) f64 {
    var i: usize = 1;
    while (i < samples.len) : (i += 1) {
        const key = samples[i];
        var j: usize = i;
        while (j > 0 and samples[j - 1] > key) : (j -= 1) {
            samples[j] = samples[j - 1];
        }
        samples[j] = key;
    }
    return samples[samples.len / 2];
}

/// Computes `max(|a[i] - b[i]|)` across two equal-length output slices.
fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    var max_err: f64 = 0.0;
    const n = @min(a.len, b.len);
    for (0..n) |i| {
        const d = @abs(@as(f64, a[i]) - @as(f64, b[i]));
        if (std.math.isNan(d)) return std.math.inf(f64);
        if (d > max_err) max_err = d;
    }
    return max_err;
}

/// Returns `true` when `kernarg_size` includes space for the 8-byte-aligned
/// 24-byte `trace.KernargTrailer` after `pc_len` push-constant bytes.
pub fn needsTraceTrailer(kernarg_size: u32, pc_len: usize) bool {
    const trace_off = std.mem.alignForward(usize, pc_len, 8);
    return kernarg_size >= trace_off + trace.kernarg_trailer_bytes;
}

/// Filters `ranked` down to only candidate indices whose `.hsaco` kernel is loaded,
/// preventing stale disk-cache entries from binding a missing kernel or mismatched geometry.
pub fn filterLoadedCandidates(
    ranked: []const usize,
    kerns: []const ?kfd.HsacoKernel,
    out: []usize,
) usize {
    var written: usize = 0;
    for (ranked) |idx| {
        if (idx >= kerns.len or kerns[idx] == null) continue;
        if (written >= out.len) break;
        out[written] = idx;
        written += 1;
    }
    return written;
}

/// Dispatches one synchronous kernel launch during auto-tuning, appending a zeroed
/// 24-byte `trace.KernargTrailer` (`trace_ptr = 0`) when the compiled kernel expects it.
fn dispatchTuneSync(
    dev: *kfd.KfdDevice,
    kern: kfd.HsacoKernel,
    grid: [3]u32,
    wg: [3]u32,
    pc_bytes: []const u8,
) !void {
    if (!needsTraceTrailer(kern.kernarg_size, pc_bytes.len)) {
        try dev.dispatchSync(kern, grid, wg, pc_bytes, true);
        return;
    }
    var buf: [256]u8 = @splat(0);
    const trace_off = std.mem.alignForward(usize, pc_bytes.len, 8);
    const total_len = trace_off + trace.kernarg_trailer_bytes;
    if (total_len > buf.len) return error.KernargTooLarge;
    @memcpy(buf[0..pc_bytes.len], pc_bytes);
    try dev.dispatchSync(kern, grid, wg, buf[0..total_len], true);
}

/// Generic KFD benchmark context for tuning one `gemma4_q4_gemv` shape bucket.
///
/// Computes the baseline `#0` reference output lazily on the first `bench()` call
/// so warm disk-cache hits perform zero GPU dispatches.
const Q4TuneCtx = struct {
    dev: *kfd.KfdDevice,
    kerns: *const [schedule.default_q4_gemv_schedules.len]?kfd.HsacoKernel,
    push: Gemma4Q4GemvPush,
    out_slice: []f32,
    ref_out: []f32,
    iters: usize,
    ref_ready: bool = false,
    base_us: f64 = 0.0,
    cache_us: [schedule.default_q4_gemv_schedules.len]?f64 = @splat(null),

    fn ensureRef(self: *Q4TuneCtx) !void {
        if (self.ref_ready) return;
        const base_kern = self.kerns[0] orelse return error.Unsupported;
        const bs = schedule.default_q4_gemv_schedules[0];
        @memset(self.out_slice, 0.0);
        hostStoreFence();
        try dispatchTuneSync(self.dev, base_kern, .{ bs.gridX(self.push.rows) * bs.wg_x, 1, 1 }, .{ bs.wg_x, 1, 1 }, std.mem.asBytes(&self.push));
        kfd.flushCacheRange(@intFromPtr(self.out_slice.ptr), self.out_slice.len * @sizeOf(f32));
        @memcpy(self.ref_out, self.out_slice);
        self.ref_ready = true;
    }

    fn bench(self: *Q4TuneCtx, idx: usize) anyerror!f64 {
        if (self.cache_us[idx]) |c| return c;
        try self.ensureRef();
        const kern = self.kerns[idx] orelse return error.Unsupported;
        const s = schedule.default_q4_gemv_schedules[idx];
        const wg = [3]u32{ s.wg_x, 1, 1 };
        const grid = [3]u32{ s.gridX(self.push.rows) * s.wg_x, 1, 1 };

        @memset(self.out_slice, 0.0);
        hostStoreFence();
        try dispatchTuneSync(self.dev, kern, grid, wg, std.mem.asBytes(&self.push));
        kfd.flushCacheRange(@intFromPtr(self.out_slice.ptr), self.out_slice.len * @sizeOf(f32));
        if (maxAbsDiff(self.out_slice, self.ref_out) >= 1e-4) return error.ParityMismatch;

        var samples: [7]f64 = undefined;
        const count = @min(self.iters, samples.len);
        for (0..count) |it| {
            const t0 = nowNs();
            try dispatchTuneSync(self.dev, kern, grid, wg, std.mem.asBytes(&self.push));
            const t1 = nowNs();
            samples[it] = @as(f64, @floatFromInt(elapsedNs(t0, t1))) / 1000.0;
        }
        const med = medianF64(samples[0..count]);
        if (idx == 0) self.base_us = med;
        self.cache_us[idx] = med;
        return med;
    }
};

/// KFD benchmark context for tuning `gemma4_moe_gate_up_geglu`.
const MguTuneCtx = struct {
    dev: *kfd.KfdDevice,
    kerns: *const [schedule.default_moe_gate_up_schedules.len]?kfd.HsacoKernel,
    push: MoeGateUpPush,
    out_slice: []f32,
    ref_out: []f32,
    iters: usize,
    ref_ready: bool = false,
    base_us: f64 = 0.0,
    cache_us: [schedule.default_moe_gate_up_schedules.len]?f64 = @splat(null),

    fn ensureRef(self: *MguTuneCtx) !void {
        if (self.ref_ready) return;
        const base_kern = self.kerns[0] orelse return error.Unsupported;
        const bs = schedule.default_moe_gate_up_schedules[0];
        @memset(self.out_slice, 0.0);
        hostStoreFence();
        try dispatchTuneSync(self.dev, base_kern, .{ bs.gridX(self.push.expert_mlp_dim) * bs.wg_x, self.push.top_k, 1 }, .{ bs.wg_x, 1, 1 }, std.mem.asBytes(&self.push));
        kfd.flushCacheRange(@intFromPtr(self.out_slice.ptr), self.out_slice.len * @sizeOf(f32));
        @memcpy(self.ref_out, self.out_slice);
        self.ref_ready = true;
    }

    fn bench(self: *MguTuneCtx, idx: usize) anyerror!f64 {
        if (self.cache_us[idx]) |c| return c;
        try self.ensureRef();
        const kern = self.kerns[idx] orelse return error.Unsupported;
        const s = schedule.default_moe_gate_up_schedules[idx];
        const wg = [3]u32{ s.wg_x, 1, 1 };
        const grid = [3]u32{ s.gridX(self.push.expert_mlp_dim) * s.wg_x, self.push.top_k, 1 };

        @memset(self.out_slice, 0.0);
        hostStoreFence();
        try dispatchTuneSync(self.dev, kern, grid, wg, std.mem.asBytes(&self.push));
        kfd.flushCacheRange(@intFromPtr(self.out_slice.ptr), self.out_slice.len * @sizeOf(f32));
        if (maxAbsDiff(self.out_slice, self.ref_out) >= 1e-4) return error.ParityMismatch;

        var samples: [7]f64 = undefined;
        const count = @min(self.iters, samples.len);
        for (0..count) |it| {
            const t0 = nowNs();
            try dispatchTuneSync(self.dev, kern, grid, wg, std.mem.asBytes(&self.push));
            const t1 = nowNs();
            samples[it] = @as(f64, @floatFromInt(elapsedNs(t0, t1))) / 1000.0;
        }
        const med = medianF64(samples[0..count]);
        if (idx == 0) self.base_us = med;
        self.cache_us[idx] = med;
        return med;
    }
};

/// KFD benchmark context for tuning `gemma4_moe_down_sum`.
const MdownTuneCtx = struct {
    dev: *kfd.KfdDevice,
    kerns: *const [schedule.default_moe_down_schedules.len]?kfd.HsacoKernel,
    push: MoeDownSumPush,
    out_slice: []f32,
    ref_out: []f32,
    iters: usize,
    ref_ready: bool = false,
    base_us: f64 = 0.0,
    cache_us: [schedule.default_moe_down_schedules.len]?f64 = @splat(null),

    fn ensureRef(self: *MdownTuneCtx) !void {
        if (self.ref_ready) return;
        const base_kern = self.kerns[0] orelse return error.Unsupported;
        const bs = schedule.default_moe_down_schedules[0];
        @memset(self.out_slice, 0.0);
        hostStoreFence();
        try dispatchTuneSync(self.dev, base_kern, .{ bs.gridX(self.push.embed_dim) * bs.wg_x, 1, 1 }, .{ bs.wg_x, 1, 1 }, std.mem.asBytes(&self.push));
        kfd.flushCacheRange(@intFromPtr(self.out_slice.ptr), self.out_slice.len * @sizeOf(f32));
        @memcpy(self.ref_out, self.out_slice);
        self.ref_ready = true;
    }

    fn bench(self: *MdownTuneCtx, idx: usize) anyerror!f64 {
        if (self.cache_us[idx]) |c| return c;
        try self.ensureRef();
        const kern = self.kerns[idx] orelse return error.Unsupported;
        const s = schedule.default_moe_down_schedules[idx];
        const wg = [3]u32{ s.wg_x, 1, 1 };
        const grid = [3]u32{ s.gridX(self.push.embed_dim) * s.wg_x, 1, 1 };

        @memset(self.out_slice, 0.0);
        hostStoreFence();
        try dispatchTuneSync(self.dev, kern, grid, wg, std.mem.asBytes(&self.push));
        kfd.flushCacheRange(@intFromPtr(self.out_slice.ptr), self.out_slice.len * @sizeOf(f32));
        if (maxAbsDiff(self.out_slice, self.ref_out) >= 1e-4) return error.ParityMismatch;

        var samples: [7]f64 = undefined;
        const count = @min(self.iters, samples.len);
        for (0..count) |it| {
            const t0 = nowNs();
            try dispatchTuneSync(self.dev, kern, grid, wg, std.mem.asBytes(&self.push));
            const t1 = nowNs();
            samples[it] = @as(f64, @floatFromInt(elapsedNs(t0, t1))) / 1000.0;
        }
        const med = medianF64(samples[0..count]);
        if (idx == 0) self.base_us = med;
        self.cache_us[idx] = med;
        return med;
    }
};

/// Tunes all 6 hot Gemma-4 Q4_0 GEMV/MoE shape buckets on the live mapped model
/// weights and verifies `max_abs_err < 1e-4` against baseline `#0` on every candidate.
///
/// Uses caller-owned pre-allocated `ref_buf` (allocated strictly BEFORE `KfdDevice.init`
/// so no `munmap()` fires while the `/dev/kfd` PASID is active). Warm disk-cache hits
/// perform zero GPU dispatches.
fn autotuneGemma4Kernels(
    io: std.Io,
    dev: *kfd.KfdDevice,
    k: *KfdKernels,
    model: *const KfdModel,
    act: *KfdActivations,
    ref_buf: []f32,
    f16_scales: bool,
    cache_dir: ?[]const u8,
    force_retune: bool,
) !void {
    const caps = dev.deviceCaps();
    const l0 = LayerLayout.forLayerFmt(0, f16_scales);
    const wva = model.layers[0].va_addr;
    const emb: usize = MoEConfig.embed_dim;
    const e_mlp: usize = MoEConfig.expert_mlp_dim;
    const n_exp: usize = MoEConfig.num_experts;
    const fmt_tag: []const u8 = if (f16_scales) "f16" else "f32";

    // Seed deterministic non-zero activations and routing tables so all 8 experts execute
    // if any bucket misses cache (restored to zeros before returning).
    for (act.norm_x, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 29)) - 14.0) * 0.01;
    for (act.exp_act, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 31)) - 15.0) * 0.01;
    for (0..MoEConfig.top_k_experts) |s| {
        act.top_idx[s] = @intCast(s);
        act.top_weights[s] = 0.125;
    }
    hostStoreFence();

    std.debug.print("\n[Auto-Tuning 5 Gemma-4 Q4_0 Shape Buckets (fmt={s}, cache_dir={s}, force_retune={any})...]\n", .{
        fmt_tag,
        cache_dir orelse "<disabled>",
        force_retune,
    });

    const qkv_rows: u32 = if (l0.is_global) l0.q_dim + l0.kv_dim else l0.q_dim + l0.kv_dim * 2;
    var router_lbl_buf: [64]u8 = undefined;
    var attn_lbl_buf: [64]u8 = undefined;
    var lm_lbl_buf: [64]u8 = undefined;
    var mgu_lbl_buf: [64]u8 = undefined;
    var md_lbl_buf: [64]u8 = undefined;
    const router_lbl = try std.fmt.bufPrint(&router_lbl_buf, "q4_{s}_router_{d}x{d}", .{ fmt_tag, MoEConfig.num_experts, MoEConfig.embed_dim });
    const attn_lbl = try std.fmt.bufPrint(&attn_lbl_buf, "q4_{s}_attn_mlp_{d}x{d}", .{ fmt_tag, qkv_rows, MoEConfig.embed_dim });
    const lm_lbl = try std.fmt.bufPrint(&lm_lbl_buf, "q4_{s}_lm_head_{d}x{d}", .{ fmt_tag, MoEConfig.vocab_size, MoEConfig.embed_dim });
    const mgu_lbl = try std.fmt.bufPrint(&mgu_lbl_buf, "moe_{s}_gate_up_{d}x{d}", .{ fmt_tag, MoEConfig.expert_mlp_dim, MoEConfig.embed_dim });
    const md_lbl = try std.fmt.bufPrint(&md_lbl_buf, "moe_{s}_down_sum_{d}x{d}", .{ fmt_tag, MoEConfig.embed_dim, MoEConfig.expert_mlp_dim });

    const Q4Bucket = struct {
        label: []const u8,
        push: Gemma4Q4GemvPush,
        out_slice: []f32,
        target: *KernelChoice,
        iters: usize,
    };
    const q4_buckets = [_]Q4Bucket{
        .{
            .label = router_lbl,
            .push = .{
                .packed_w = KfdActivations.cgWeight(u32, wva, l0.w_router_packed, (n_exp * emb) / 8),
                .scales = KfdActivations.cgWeight(u16, wva, l0.w_router_scales, (n_exp * emb) / 32),
                .x = KfdActivations.cgSlice(f32, act.norm_x),
                .out = KfdActivations.gSlice(f32, act.router_logits),
                .rows = MoEConfig.num_experts,
                .cols = MoEConfig.embed_dim,
            },
            .out_slice = act.router_logits,
            .target = &k.q4_router,
            .iters = 7,
        },
        .{
            .label = attn_lbl,
            .push = .{
                .packed_w = KfdActivations.cgWeight(u32, wva, l0.wq_packed, (@as(usize, qkv_rows) * emb) / 8),
                .scales = KfdActivations.cgWeight(u16, wva, l0.wq_scales, (@as(usize, qkv_rows) * emb) / 32),
                .x = KfdActivations.cgSlice(f32, act.norm_x),
                .out = KfdActivations.gSlice(f32, act.qkv[0..qkv_rows]),
                .rows = qkv_rows,
                .cols = MoEConfig.embed_dim,
            },
            .out_slice = act.qkv[0..qkv_rows],
            .target = &k.q4_attn_mlp,
            .iters = 7,
        },
        .{
            .label = lm_lbl,
            .push = .{
                .packed_w = KfdActivations.cgWeight(u32, model.embed_buf.va_addr, 0, EmbedLayout.packed_bytes / @sizeOf(u32)),
                .scales = KfdActivations.cgWeight(u16, model.embed_buf.va_addr, EmbedLayout.packed_bytes, @as(usize, MoEConfig.vocab_size) * (emb / 32)),
                .x = KfdActivations.cgSlice(f32, act.norm_x),
                .out = KfdActivations.gSlice(f32, act.logits),
                .rows = MoEConfig.vocab_size,
                .cols = MoEConfig.embed_dim,
            },
            .out_slice = act.logits,
            .target = &k.q4_lm_head,
            .iters = 5,
        },
    };

    for (q4_buckets) |b| {
        var ranked: [schedule.default_q4_gemv_schedules.len]usize = @splat(0);
        const n_r = schedule.rankGemvSchedules(&schedule.default_q4_gemv_schedules, caps, b.push.rows, b.push.cols, .single, &ranked);
        var loaded_cands: [schedule.default_q4_gemv_schedules.len]usize = @splat(0);
        const n_loaded = filterLoadedCandidates(ranked[0..n_r], &k.q4_kerns, &loaded_cands);
        if (n_loaded == 0) continue;

        var ctx: Q4TuneCtx = .{
            .dev = dev,
            .kerns = &k.q4_kerns,
            .push = b.push,
            .out_slice = b.out_slice,
            .ref_out = ref_buf[0..b.out_slice.len],
            .iters = b.iters,
        };
        const res = try autotune.tune(*Q4TuneCtx, .{
            .cache_dir = cache_dir,
            .io = io,
            .key = .{
                .caps = caps,
                .kernel_name = b.label,
                .m = b.push.rows,
                .n = 1,
                .k = b.push.cols,
            },
            .max_trials = n_loaded,
            .policy = if (force_retune) .force_retune else .cached,
        }, loaded_cands[0..n_loaded], &ctx, Q4TuneCtx.bench);

        const ws = schedule.default_q4_gemv_schedules[res.best_idx];
        const wk = k.q4_kerns[res.best_idx].?;
        b.target.* = .{ .kernel = wk, .rows_per_wg = ws.rows_per_wg, .wg_x = ws.wg_x };
        if (res.source == .cache_hit) {
            std.debug.print("  {s:<28} -> s{d} ({d}r,{d}t) {d:8.1} us | cache_hit=true (trials=0, 0 GPU dispatches)\n", .{
                b.label, res.best_idx, ws.rows_per_wg, ws.wg_x, res.best_us,
            });
        } else {
            const sp = if (ctx.base_us > 0.0 and res.best_us > 0.0) ctx.base_us / res.best_us else 1.0;
            std.debug.print("  {s:<28} base={d:8.1} us -> s{d} ({d}r,{d}t) {d:8.1} us | {d:.2}x (trials={d}, cache_hit=false)\n", .{
                b.label, ctx.base_us, res.best_idx, ws.rows_per_wg, ws.wg_x, res.best_us, sp, res.trials_run,
            });
        }
    }

    // 5. Fused MoE Gate+Up+GeGLU
    {
        const pc_mgu: MoeGateUpPush = .{
            .packed_w = KfdActivations.cgWeight(u32, wva, l0.experts_gate_up_packed, (n_exp * (e_mlp * 2) * emb) / 8),
            .scales = KfdActivations.cgWeight(u16, wva, l0.experts_gate_up_scales, (n_exp * (e_mlp * 2) * emb) / 32),
            .x = KfdActivations.cgSlice(f32, act.norm_x),
            .top_idx = KfdActivations.cgSlice(u32, act.top_idx),
            .top_weights = KfdActivations.cgSlice(f32, act.top_weights),
            .act_out = KfdActivations.gSlice(f32, act.exp_act),
            .expert_mlp_dim = MoEConfig.expert_mlp_dim,
            .embed_dim = MoEConfig.embed_dim,
            .top_k = MoEConfig.top_k_experts,
            .num_experts = MoEConfig.num_experts,
        };
        var ranked: [schedule.default_moe_gate_up_schedules.len]usize = @splat(0);
        const n_r = schedule.rankGemvSchedules(&schedule.default_moe_gate_up_schedules, caps, MoEConfig.expert_mlp_dim, MoEConfig.embed_dim, .dual_gate_up, &ranked);
        var loaded_cands: [schedule.default_moe_gate_up_schedules.len]usize = @splat(0);
        const n_loaded = filterLoadedCandidates(ranked[0..n_r], &k.mgu_kerns, &loaded_cands);
        if (n_loaded > 0) {
            var ctx: MguTuneCtx = .{
                .dev = dev,
                .kerns = &k.mgu_kerns,
                .push = pc_mgu,
                .out_slice = act.exp_act,
                .ref_out = ref_buf[0..act.exp_act.len],
                .iters = 7,
            };
            const res = try autotune.tune(*MguTuneCtx, .{
                .cache_dir = cache_dir,
                .io = io,
                .key = .{
                    .caps = caps,
                    .kernel_name = mgu_lbl,
                    .m = MoEConfig.expert_mlp_dim,
                    .n = MoEConfig.top_k_experts,
                    .k = MoEConfig.embed_dim,
                },
                .max_trials = n_loaded,
                .policy = if (force_retune) .force_retune else .cached,
            }, loaded_cands[0..n_loaded], &ctx, MguTuneCtx.bench);

            const ws = schedule.default_moe_gate_up_schedules[res.best_idx];
            const wk = k.mgu_kerns[res.best_idx].?;
            k.moe_gate_up_choice = .{ .kernel = wk, .rows_per_wg = ws.rows_per_wg, .wg_x = ws.wg_x };
            if (res.source == .cache_hit) {
                std.debug.print("  {s:<28} -> s{d} ({d}r,{d}t) {d:8.1} us | cache_hit=true (trials=0, 0 GPU dispatches)\n", .{
                    mgu_lbl, res.best_idx, ws.rows_per_wg, ws.wg_x, res.best_us,
                });
            } else {
                const sp = if (ctx.base_us > 0.0 and res.best_us > 0.0) ctx.base_us / res.best_us else 1.0;
                std.debug.print("  {s:<28} base={d:8.1} us -> s{d} ({d}r,{d}t) {d:8.1} us | {d:.2}x (trials={d}, cache_hit=false)\n", .{
                    mgu_lbl, ctx.base_us, res.best_idx, ws.rows_per_wg, ws.wg_x, res.best_us, sp, res.trials_run,
                });
            }
        }
    }

    // 6. Fused MoE Down + weighted sum
    {
        for (act.exp_act, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 31)) - 15.0) * 0.01;
        hostStoreFence();
        const pc_md: MoeDownSumPush = .{
            .packed_w = KfdActivations.cgWeight(u32, wva, l0.experts_down_packed, (n_exp * emb * e_mlp) / 8),
            .scales = KfdActivations.cgWeight(u16, wva, l0.experts_down_scales, (n_exp * emb * e_mlp) / 32),
            .act = KfdActivations.cgSlice(f32, act.exp_act),
            .top_idx = KfdActivations.cgSlice(u32, act.top_idx),
            .top_weights = KfdActivations.cgSlice(f32, act.top_weights),
            .out = KfdActivations.gSlice(f32, act.moe_out),
            .embed_dim = MoEConfig.embed_dim,
            .expert_mlp_dim = MoEConfig.expert_mlp_dim,
            .top_k = MoEConfig.top_k_experts,
            .num_experts = MoEConfig.num_experts,
        };
        var ranked: [schedule.default_moe_down_schedules.len]usize = @splat(0);
        const n_r = schedule.rankGemvSchedules(&schedule.default_moe_down_schedules, caps, MoEConfig.embed_dim, MoEConfig.expert_mlp_dim, .single, &ranked);
        var loaded_cands: [schedule.default_moe_down_schedules.len]usize = @splat(0);
        const n_loaded = filterLoadedCandidates(ranked[0..n_r], &k.mdown_kerns, &loaded_cands);
        if (n_loaded > 0) {
            var ctx: MdownTuneCtx = .{
                .dev = dev,
                .kerns = &k.mdown_kerns,
                .push = pc_md,
                .out_slice = act.moe_out,
                .ref_out = ref_buf[0..act.moe_out.len],
                .iters = 7,
            };
            const res = try autotune.tune(*MdownTuneCtx, .{
                .cache_dir = cache_dir,
                .io = io,
                .key = .{
                    .caps = caps,
                    .kernel_name = md_lbl,
                    .m = MoEConfig.embed_dim,
                    .n = MoEConfig.top_k_experts,
                    .k = MoEConfig.expert_mlp_dim,
                },
                .max_trials = n_loaded,
                .policy = if (force_retune) .force_retune else .cached,
            }, loaded_cands[0..n_loaded], &ctx, MdownTuneCtx.bench);

            const ws = schedule.default_moe_down_schedules[res.best_idx];
            const wk = k.mdown_kerns[res.best_idx].?;
            k.moe_down_choice = .{ .kernel = wk, .rows_per_wg = ws.rows_per_wg, .wg_x = ws.wg_x };
            if (res.source == .cache_hit) {
                std.debug.print("  {s:<28} -> s{d} ({d}r,{d}t) {d:8.1} us | cache_hit=true (trials=0, 0 GPU dispatches)\n", .{
                    md_lbl, res.best_idx, ws.rows_per_wg, ws.wg_x, res.best_us,
                });
            } else {
                const sp = if (ctx.base_us > 0.0 and res.best_us > 0.0) ctx.base_us / res.best_us else 1.0;
                std.debug.print("  {s:<28} base={d:8.1} us -> s{d} ({d}r,{d}t) {d:8.1} us | {d:.2}x (trials={d}, cache_hit=false)\n", .{
                    md_lbl, ctx.base_us, res.best_idx, ws.rows_per_wg, ws.wg_x, res.best_us, sp, res.trials_run,
                });
            }
        }
    }

    // Clear all mutated scratch slices cleanly before real inference starts.
    @memset(act.norm_x, 0.0);
    @memset(act.router_logits, 0.0);
    @memset(act.k, 0.0);
    @memset(act.q, 0.0);
    @memset(act.logits, 0.0);
    @memset(act.exp_act, 0.0);
    @memset(act.moe_out, 0.0);
    @memset(act.top_idx, 0);
    @memset(act.top_weights, 0.0);
    hostStoreFence();
}

pub fn main(init: std.process.Init) !void {
    if (builtin.os.tag != .linux) return error.UnsupportedOs;
    const gpa = init.gpa;
    const io = init.io;

    var raw_args: std.ArrayList([]const u8) = .empty;
    defer raw_args.deinit(gpa);
    var arg_it = init.minimal.args.iterate();
    _ = arg_it.next();
    while (arg_it.next()) |a| try raw_args.append(gpa, a);

    var opts = parseCliArgs(gpa, raw_args.items) catch |err| {
        std.debug.print("CLI error: {s}\n", .{@errorName(err)});
        std.debug.print(
            "Usage: gemma4_moe_kfd_run [--prompt \"{s}\"] [--prompt-ids 2,105,...] [--max-tokens N] [--max-seq N] [--hsaco-dir PATH] [--f32-scales] [--autotune] [--autotune-cache-dir PATH] [--force-retune]\n",
            .{default_prompt_text},
        );
        return err;
    };
    defer opts.deinit(gpa);

    // Load tokenizer.json and all .hsaco ELF images BEFORE opening /dev/kfd so no
    // large host allocation is unmapped while the GPU PASID is active.
    std.debug.print("[Loading tokenizer.json vocab decoder...]\n", .{});
    var vocab = try VocabDecoder.load(gpa, io, opts.tokenizer_path);
    defer vocab.deinit();

    var hsaco_bytes = try HsacoBytes.readAll(gpa, opts.hsaco_dir, opts.autotune_enabled);
    defer hsaco_bytes.deinit();

    // Separate ALL host allocations from KfdDevice so LIFO defers run `dev.deinit()`
    // strictly BEFORE any host `free()` / `munmap()`. Backing KfdDevice with an arena
    // also ensures temporary `loadHsaco()` segment scratch never invokes `munmap()`
    // while the /dev/kfd PASID is active.
    var kfd_arena = std.heap.ArenaAllocator.init(gpa);
    defer kfd_arena.deinit();
    var model_host: ModelHostPages = .{};
    defer model_host.deinit();
    var act_host: ?[]align(4096) u8 = null;
    defer if (act_host) |s| munmapHostPages(s);
    var trace_ring_host: ?[]align(4096) u8 = null;
    defer if (trace_ring_host) |s| munmapHostPages(s);
    var kernels: ?KfdKernels = null;
    defer if (kernels) |*kk| kk.deinitMetadataOnly();
    var generated_text: std.ArrayList(u8) = .empty;
    defer generated_text.deinit(gpa);
    var step_piece: std.ArrayList(u8) = .empty;
    defer step_piece.deinit(gpa);
    // Pre-allocate auto-tune parity reference buffer strictly BEFORE opening /dev/kfd
    // so freeing it runs strictly AFTER `dev.deinit()` (AMD KFD PASID rule).
    const autotune_ref_buf: ?[]f32 = if (opts.autotune_enabled)
        try gpa.alloc(f32, MoEConfig.vocab_size)
    else
        null;
    defer if (autotune_ref_buf) |rb| gpa.free(rb);

    // Initialize `tracer_storage` host session (16 MiB wave reservation + name interning)
    // strictly BEFORE opening `/dev/kfd` so neither `reserve`/`internName` growth nor
    // LIFO `defer` teardown ever allocates or `munmap()`s while the KFD PASID is active.
    var tracer_storage: ?TraceCtx = if (opts.trace_waves)
        try TraceCtx.initWithRing(gpa, 0, &.{}, trace_ring_slots)
    else
        null;
    defer if (tracer_storage) |*t| t.deinit();

    var dev = try kfd.KfdDevice.init(kfd_arena.allocator());
    var dev_open = true;
    defer if (dev_open) {
        dev.deinit();
        dev_open = false;
    };
    if (tracer_storage) |*t| {
        try t.attachRing(&dev, &trace_ring_host);
    }
    const tracer: ?*TraceCtx = if (tracer_storage) |*t| t else null;

    var gfx_buf: [16]u8 = undefined;
    const target_name = dev.topology.gfxTargetName(&gfx_buf);
    std.debug.print("=========================================================================\n", .{});
    std.debug.print("  Gemma-4 26B-A4B MoE — Full 30-Layer Bare-Metal /dev/kfd (Zero-LLVM)\n", .{});
    std.debug.print("  Target: {s} ({d} CUs, gpu_id={d}, hsaco={s})\n", .{
        target_name,
        dev.topology.cuCount(),
        dev.topology.gpu_id,
        opts.hsaco_dir,
    });
    std.debug.print("  Stack : ZestSSA -> AMDGCN (.hsaco) | USERPTR Cached UMA | No Vulkan/ROCm/LLVM\n", .{});
    std.debug.print("=========================================================================\n", .{});

    kernels = try KfdKernels.loadFromBytes(&dev, &hsaco_bytes, opts.trace_waves);
    const loaded_kernels = &kernels.?;

    var weights_buf: [1024]u8 = undefined;
    var embed_buf_path: [1024]u8 = undefined;
    var final_norm_buf_path: [1024]u8 = undefined;
    const weights_z = try std.fmt.bufPrintSentinel(&weights_buf, "{s}", .{opts.weights_path}, 0);
    const embed_z = try std.fmt.bufPrintSentinel(&embed_buf_path, "{s}", .{opts.embed_path}, 0);
    const final_norm_z = try std.fmt.bufPrintSentinel(&final_norm_buf_path, "{s}", .{opts.final_norm_path}, 0);

    std.debug.print("\n[Loading full 30-layer weights + {d} MiB tied LM head + final norm into KFD USERPTR ({s})...]\n", .{
        EmbedLayout.totalBytes(opts.f16_scales) / (1024 * 1024),
        if (opts.f16_scales) "FP16 scales 18 B/32w" else "FP32 scales 20 B/32w",
    });
    const t_load0 = nowNs();
    const model = try KfdModel.load(&dev, &model_host, weights_z.ptr, embed_z.ptr, final_norm_z.ptr, opts.f16_scales, true);
    const load_total_ns = elapsedNs(t_load0, nowNs());

    const disk_read_s = @as(f64, @floatFromInt(model.stats.disk_read_ns)) / 1e9;
    const map_s = @as(f64, @floatFromInt(model.stats.userptr_map_ns)) / 1e9;
    const load_total_s = @as(f64, @floatFromInt(load_total_ns)) / 1e9;
    const total_gib = @as(f64, @floatFromInt(model.stats.total_bytes)) / (1024.0 * 1024.0 * 1024.0);
    const load_gbs = bytesPerSecGb(model.stats.total_bytes, load_total_ns);
    std.debug.print("[Loaded {d:.2} GiB: disk_read={d:.2} s + userptr_map={d:.2} s = {d:.2} s ({d:.2} GB/s) vs RADV {d:.2} s]\n", .{
        total_gib,
        disk_read_s,
        map_s,
        load_total_s,
        load_gbs,
        radv_warm_load_s,
    });

    var act = try KfdActivations.init(&dev, &act_host, opts.max_seq);
    act.zeroKvCaches();

    // Auto-tune the 6 hot Q4_0 GEMV/MoE shape buckets on real mapped weights before inference.
    if (opts.autotune_enabled) {
        var default_cache_buf: [512]u8 = undefined;
        const cache_dir = opts.autotune_cache_dir orelse autotune.resolveDefaultCacheDir(&default_cache_buf);
        try autotuneGemma4Kernels(io, &dev, &kernels.?, &model, &act, autotune_ref_buf.?, opts.f16_scales, cache_dir, opts.force_retune);
        act.zeroKvCaches();
    }

    const prompt_ids = opts.promptIds();
    std.debug.print("\n[Prompt] \"{s}\" ({d} tokens, max_seq={d})\n", .{ opts.prompt_text, prompt_ids.len, opts.max_seq });

    const doorbells_before_prefill = dev.doorbell_count;
    const t_prefill0 = nowNs();
    for (prompt_ids, 0..) |tok, pos_u| {
        const pos: u32 = @intCast(pos_u);
        const is_last = (pos_u + 1 == prompt_ids.len);
        if (tracer) |tr| tr.beginToken(false);
        try model.reconstructEmbedding(&model_host, tok, opts.f16_scales, act.state_a);
        try runForwardAllLayers(&dev, tracer, loaded_kernels, &model, &act, pos, opts.f16_scales, is_last, false);
    }
    const prefill_ns = elapsedNs(t_prefill0, nowNs());
    const prefill_ms = @as(f64, @floatFromInt(prefill_ns)) / 1_000_000.0;
    const prefill_ms_tok = if (prompt_ids.len > 0) prefill_ms / @as(f64, @floatFromInt(prompt_ids.len)) else 0.0;
    const prefill_tps = tokensPerSec(prompt_ids.len, prefill_ms);
    const prefill_doorbells = dev.doorbell_count -% doorbells_before_prefill;

    var next_tok = act.argmax_best_tok[0];
    var last_tok: u32 = prompt_ids[prompt_ids.len - 1];
    var decode_count: usize = 0;
    var decode_ns: u64 = 0;
    var pos: u32 = @intCast(prompt_ids.len);
    const doorbells_before_decode = dev.doorbell_count;

    std.debug.print("[Generating up to {d} greedy tokens...]\n", .{opts.max_tokens});
    std.debug.print("Assistant > ", .{});

    while (decode_count < opts.max_tokens and pos < opts.max_seq) {
        if (next_tok == eos_token_id or next_tok == turn_end_token_id) {
            std.debug.print(" [STOP id={d}]", .{next_tok});
            break;
        }
        step_piece.clearRetainingCapacity();
        try vocab.decodeInto(next_tok, gpa, &step_piece);
        try generated_text.appendSlice(gpa, step_piece.items);
        std.debug.print("{s}", .{step_piece.items});

        const capture_this = opts.trace_waves and (decode_count == 0);
        if (tracer) |tr| tr.beginToken(capture_this);
        const t0 = nowNs();
        last_tok = next_tok;
        try model.reconstructEmbedding(&model_host, last_tok, opts.f16_scales, act.state_a);
        const t_emb_done = nowNs();
        if (tracer) |tr| {
            if (capture_this) {
                try tr.session.recordHostSpan(.{
                    .name_id = tr.host_embed_id,
                    .kind = 0,
                    .lane_id = 0,
                    .bytes = @as(u64, MoEConfig.embed_dim) * 4,
                    .t_start_ns = t0,
                    .t_end_ns = t_emb_done,
                });
            }
        }
        try runForwardAllLayers(&dev, tracer, loaded_kernels, &model, &act, pos, opts.f16_scales, true, capture_this);
        const t_arg0 = nowNs();
        next_tok = act.argmax_best_tok[0];
        const t_end = nowNs();
        if (tracer) |tr| {
            if (capture_this) {
                try tr.session.recordHostSpan(.{
                    .name_id = tr.host_argmax_id,
                    .kind = 3,
                    .lane_id = 0,
                    .bytes = @sizeOf(u32),
                    .t_start_ns = t_arg0,
                    .t_end_ns = t_end,
                });
            }
        }
        decode_ns += elapsedNs(t0, t_end);

        decode_count += 1;
        pos += 1;
    }
    std.debug.print("\n", .{});
    const decode_doorbells = dev.doorbell_count -% doorbells_before_decode;

    // Separate timing breakdown at the final position: 30-layer trunk vs final_norm + 262k LM head.
    var trunk_ms: f64 = 0.0;
    var lm_head_ms: f64 = 0.0;
    var lm_head_gbs: f64 = 0.0;
    if (pos > 0 and pos <= opts.max_seq) {
        const bd_pos = pos - 1;
        if (tracer) |tr| tr.beginToken(false);
        try model.reconstructEmbedding(&model_host, last_tok, opts.f16_scales, act.state_a);
        const tl0 = nowNs();
        try runForwardAllLayers(&dev, tracer, loaded_kernels, &model, &act, bd_pos, opts.f16_scales, false, false);
        trunk_ms = @as(f64, @floatFromInt(elapsedNs(tl0, nowNs()))) / 1_000_000.0;

        const th0 = nowNs();
        hostStoreFence();
        const saved_pkt = dev.packet_idx;
        const saved_db = dev.doorbell_count;
        const saved_pending = dev.pending_doorbell;
        const sig = try dev.allocSignal();
        errdefer if (dev.doorbell_count == saved_db) {
            _ = dev.discardPendingBatch(saved_pkt, saved_db, saved_pending);
            dev.releaseSignal(sig);
        };
        if (tracer) |tr| tr.beginToken(false);
        try enqueueLmHead(&dev, tracer, loaded_kernels, &model, &act, act.state_a, opts.f16_scales, sig);
        try dev.submitAndWait(sig);
        const lm_head_ns = elapsedNs(th0, nowNs());
        lm_head_ms = @as(f64, @floatFromInt(lm_head_ns)) / 1_000_000.0;
        lm_head_gbs = bytesPerSecGb(EmbedLayout.totalBytes(opts.f16_scales), lm_head_ns);
    }

    const avg_decode_ms = if (decode_count > 0)
        (@as(f64, @floatFromInt(decode_ns)) / @as(f64, @floatFromInt(decode_count))) / 1_000_000.0
    else
        0.0;
    const decode_tps = tokensPerSec(1, avg_decode_ms);

    std.debug.print("\n=========================================================================\n", .{});
    std.debug.print("  Load      : disk_read={d:.2} s | userptr_map={d:.2} s | total={d:.2} s ({d:.2} GB/s)\n", .{
        disk_read_s,
        map_s,
        load_total_s,
        load_gbs,
    });
    std.debug.print("              vs Vulkan RADV warm wc-alloc: {d:.2} s\n", .{radv_warm_load_s});
    std.debug.print("  Prefill   : {d:.1} ms for {d} toks | {d:.2} ms/tok | {d:.2} tok/s ({d} doorbells)\n", .{
        prefill_ms,
        prompt_ids.len,
        prefill_ms_tok,
        prefill_tps,
        prefill_doorbells,
    });
    std.debug.print("  Decode    : {d} toks | {d:.2} ms/tok | {d:.2} tok/s ({d} doorbells, vs RADV {d:.2} tok/s)\n", .{
        decode_count,
        avg_decode_ms,
        decode_tps,
        decode_doorbells,
        radv_decode_tps,
    });
    std.debug.print("  Breakdown : 30-layer trunk={d:.2} ms | 262k LM head={d:.2} ms ({d:.2} GB/s vs RADV {d:.1} GB/s)\n", .{
        trunk_ms,
        lm_head_ms,
        lm_head_gbs,
        radv_lm_head_gbs,
    });
    std.debug.print("  Output    : {s}\n", .{generated_text.items});
    std.debug.print("=========================================================================\n", .{});

    // Close `/dev/kfd` PASID strictly BEFORE post-run trace summarization and JSON
    // export so temporary sorting and formatting buffers may freely allocate and `munmap()`.
    if (dev_open) {
        dev.deinit();
        dev_open = false;
    }

    if (tracer) |tr| {
        if (tr.session.waves.items.len > 0) {
            var summary = try tr.session.summarize(gpa);
            defer summary.deinit(gpa);

            if (opts.trace_summary) {
                var tbl_buf = std.Io.Writer.Allocating.init(gpa);
                defer tbl_buf.deinit();
                try tr.session.writeSummaryTable(&tbl_buf.writer, &summary);
                std.debug.print("\n[Zero-Sync Wave64 Trace — 1 Full Decode Token (30L + 262k LM Head)]\n{s}", .{tbl_buf.written()});
            }

            // Write summary JSON.
            var sum_json = std.Io.Writer.Allocating.init(gpa);
            defer sum_json.deinit();
            try tr.session.writeSummaryJson(&sum_json.writer, &summary);
            try std.Io.Dir.writeFile(std.Io.Dir.cwd(), io, .{ .sub_path = opts.trace_json_out, .data = sum_json.written() });
            std.debug.print("[Trace summary JSON written: {s} ({d} bytes)]\n", .{ opts.trace_json_out, sum_json.written().len });

            // Write Perfetto JSON.
            var pf_json = std.Io.Writer.Allocating.init(gpa);
            defer pf_json.deinit();
            try tr.session.writePerfettoJson(gpa, &pf_json.writer, .{ .max_wave_events = 50_000 });
            try std.Io.Dir.writeFile(std.Io.Dir.cwd(), io, .{ .sub_path = opts.trace_out, .data = pf_json.written() });
            std.debug.print("[Perfetto trace JSON written: {s} ({d:.2} MiB)]\n", .{
                opts.trace_out,
                @as(f64, @floatFromInt(pf_json.written().len)) / (1024.0 * 1024.0),
            });
        }
    }
}

// --- Fast self-contained unit tests (no 15 GiB model load, 0 leaks) ---

test "gemma4 kfd: argmaxLogits selects max finite element and ignores NaN" {
    const logits = [_]f32{ -10.5, -2.0, std.math.nan(f32), 3.25, 3.25, -0.1 };
    const best = argmaxLogits(&logits);
    try testing.expectEqual(@as(u32, 3), best.token);
    try testing.expectEqual(@as(f32, 3.25), best.val);

    const all_neg = [_]f32{ -100.0, -50.0, -12.5, -99.0 };
    const best_neg = argmaxLogits(&all_neg);
    try testing.expectEqual(@as(u32, 2), best_neg.token);
    try testing.expectEqual(@as(f32, -12.5), best_neg.val);
}

test "gemma4 kfd: parseCliArgs defaults, valid flags, and error propagation" {
    const gpa = testing.allocator;

    var defaults = try parseCliArgs(gpa, &.{});
    defer defaults.deinit(gpa);
    try testing.expectEqual(@as(usize, default_gen_tokens), defaults.max_tokens);
    try testing.expectEqual(@as(u32, default_max_seq_len), defaults.max_seq);
    try testing.expect(defaults.f16_scales);
    try testing.expectEqualStrings(default_weights_path, defaults.weights_path);
    try testing.expectEqualStrings(default_embed_path, defaults.embed_path);
    try testing.expectEqualStrings(default_hsaco_dir, defaults.hsaco_dir);
    try testing.expectEqualSlices(u32, &default_prompt_ids, defaults.promptIds());

    var f32_defaults = try parseCliArgs(gpa, &.{"--f32-scales"});
    defer f32_defaults.deinit(gpa);
    try testing.expect(!f32_defaults.f16_scales);
    try testing.expectEqualStrings(default_weights_path_f32, f32_defaults.weights_path);
    try testing.expectEqualStrings(default_embed_path_f32, f32_defaults.embed_path);
    try testing.expectEqualStrings(default_hsaco_dir_f32, f32_defaults.hsaco_dir);

    var override_before = try parseCliArgs(gpa, &.{
        "--weights",    "/custom/w.bin",
        "--embed",      "/custom/e.bin",
        "--hsaco-dir",  "/custom/h",
        "--f32-scales",
    });
    defer override_before.deinit(gpa);
    try testing.expect(!override_before.f16_scales);
    try testing.expectEqualStrings("/custom/w.bin", override_before.weights_path);
    try testing.expectEqualStrings("/custom/e.bin", override_before.embed_path);
    try testing.expectEqualStrings("/custom/h", override_before.hsaco_dir);

    var override_after = try parseCliArgs(gpa, &.{
        "--f32-scales",
        "--weights",
        "/after/w.bin",
        "--embed",
        "/after/e.bin",
        "--hsaco-dir",
        "/after/h",
    });
    defer override_after.deinit(gpa);
    try testing.expect(!override_after.f16_scales);
    try testing.expectEqualStrings("/after/w.bin", override_after.weights_path);
    try testing.expectEqualStrings("/after/e.bin", override_after.embed_path);
    try testing.expectEqualStrings("/after/h", override_after.hsaco_dir);

    var custom = try parseCliArgs(gpa, &.{
        "--prompt-ids", "2, 105, 2364",
        "--max-tokens", "16",
        "--max-seq",    "64",
        "--hsaco-dir",  "/tmp/hsaco",
    });
    defer custom.deinit(gpa);
    try testing.expectEqualSlices(u32, &[_]u32{ 2, 105, 2364 }, custom.promptIds());
    try testing.expectEqual(@as(usize, 16), custom.max_tokens);
    try testing.expectEqual(@as(u32, 64), custom.max_seq);
    try testing.expectEqualStrings("/tmp/hsaco", custom.hsaco_dir);
    try testing.expect(!custom.trace_waves);

    var traced = try parseCliArgs(gpa, &.{
        "--trace-waves",
        "--trace-out",
        "/tmp/trace.json",
        "--trace-json-out",
        "/tmp/sum.json",
    });
    defer traced.deinit(gpa);
    try testing.expect(traced.trace_waves);
    try testing.expect(traced.trace_summary);
    try testing.expectEqualStrings("/tmp/trace.json", traced.trace_out);
    try testing.expectEqualStrings("/tmp/sum.json", traced.trace_json_out);

    try testing.expectError(error.MissingFlagValue, parseCliArgs(gpa, &.{"--max-tokens"}));
    try testing.expectError(error.InvalidArgument, parseCliArgs(gpa, &.{"--unknown"}));
    try testing.expectError(error.InvalidMaxSeqLen, parseCliArgs(gpa, &.{ "--max-seq", "0" }));
    try testing.expectError(error.InvalidMaxSeqLen, parseCliArgs(gpa, &.{ "--max-seq", "999" }));
    try testing.expectError(error.UnsupportedCustomPrompt, parseCliArgs(gpa, &.{ "--prompt", "unsupported text" }));
    try testing.expectError(error.InvalidPromptIds, parseCliArgs(gpa, &.{ "--prompt-ids", "" }));
    try testing.expectError(error.InvalidTokenId, parseCliArgs(gpa, &.{ "--prompt-ids", "262144" }));
    try testing.expectError(error.InvalidPromptIds, parseCliArgs(gpa, &.{ "--prompt-ids", "2,105", "--prompt-ids", "" }));
    try testing.expectError(error.PromptExceedsMaxSeq, parseCliArgs(gpa, &.{ "--max-seq", "5" }));
}

test "gemma4 kfd: timing and rate helpers saturate and avoid div-by-zero" {
    try testing.expectEqual(@as(u64, 0), elapsedNs(500, 100));
    try testing.expectEqual(@as(u64, 0), elapsedNs(100, 100));
    try testing.expectEqual(@as(u64, 250), elapsedNs(100, 350));

    try testing.expectEqual(@as(f64, 0.0), bytesPerSecGb(1_000_000_000, 0));
    try testing.expectEqual(@as(f64, 2.0), bytesPerSecGb(2_000_000_000, 1_000_000_000));

    try testing.expectEqual(@as(f64, 0.0), tokensPerSec(19, 0.0));
    try testing.expectEqual(@as(f64, 0.0), tokensPerSec(19, -5.0));
    try testing.expectEqual(@as(f64, 0.0), tokensPerSec(0, 100.0));
    try testing.expectEqual(@as(f64, 10.0), tokensPerSec(10, 1000.0));
}

test "gemma4 kfd: readEntireFileAlloc and preadExact fail cleanly on missing or truncated files" {
    if (builtin.target.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    try testing.expectError(error.FileNotFound, readEntireFileAlloc(gpa, "/nonexistent/gemma4_missing_file.hsaco"));

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const short_bytes = [_]u8{ 1, 2, 3, 4 };
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "short.bin", .data = &short_bytes });
    const path = try tmp.dir.realPathFileAlloc(testing.io, "short.bin", gpa);
    defer gpa.free(path);

    const fd_rc = linux.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    try testing.expectEqual(linux.E.SUCCESS, linux.errno(fd_rc));
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var dst: [64]u8 = undefined;
    try testing.expectError(error.UnexpectedEof, preadExact(fd, &dst, 0));
}

test "gemma4 kfd: VocabDecoder decodes SentencePiece space marker and byte fallback" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();

    var pieces = [_][]const u8{ "\xe2\x96\x81warp", "<0x21>", "!" };
    const vocab: VocabDecoder = .{ .arena = arena, .pieces = &pieces };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    try vocab.decodeInto(0, gpa, &out);
    try vocab.decodeInto(1, gpa, &out);
    try vocab.decodeInto(99, gpa, &out); // out-of-range id is a safe no-op
    try testing.expectEqualStrings(" warp!", out.items);
}

test "gemma4 kfd: LayerLayout and AQL batch fit invariants" {
    try testing.expectEqual(@as(usize, 508_891_136), LayerLayout.sliding.aligned_size);
    try testing.expectEqual(@as(usize, 517_902_336), LayerLayout.global.aligned_size);
    try testing.expectEqual(@as(usize, 458_010_624), LayerLayout.sliding_f16.aligned_size);
    try testing.expectEqual(@as(usize, 466_120_704), LayerLayout.global_f16.aligned_size);
    try testing.expect(LayerLayout.forLayer(0).is_global == false);
    try testing.expect(LayerLayout.forLayer(5).is_global == true);
    try testing.expect(LayerLayout.forLayer(29).is_global == true);
    try testing.expect(LayerLayout.forLayerFmt(0, true).aligned_size == LayerLayout.sliding_f16.aligned_size);
    try testing.expect(LayerLayout.forLayerFmt(5, true).aligned_size == LayerLayout.global_f16.aligned_size);
    try testing.expectEqual(@as(u64, 512 * 32 * 9 / 16 + (512 + 32) * 4), q4GemvBytes(512, 32, true));
    try testing.expectEqual(@as(u64, 512 * 32 * 5 / 8 + (512 + 32) * 4), q4GemvBytes(512, 32, false));
    try testing.expect(total_packets_per_token == 514);
    try testing.expect(total_packets_per_token <= kfd.ring_capacity);
}

test "gemma4 kfd: packRopeDims round-trips sliding/global/max and rejects overflows" {
    const sliding = try packRopeDims(16, 8, 256, 128);
    try testing.expectEqual(@as(u32, 16), sliding & 0x3f);
    try testing.expectEqual(@as(u32, 8), (sliding >> 6) & 0x3f);
    try testing.expectEqual(@as(u32, 256), (sliding >> 12) & 0x7ff);
    try testing.expectEqual(@as(u32, 128), (sliding >> 23) & 0x1ff);

    const global = try packRopeDims(16, 2, 512, 64);
    try testing.expectEqual(@as(u32, 16), global & 0x3f);
    try testing.expectEqual(@as(u32, 2), (global >> 6) & 0x3f);
    try testing.expectEqual(@as(u32, 512), (global >> 12) & 0x7ff);
    try testing.expectEqual(@as(u32, 64), (global >> 23) & 0x1ff);

    const max_p = try packRopeDims(63, 63, 2047, 511);
    try testing.expectEqual(@as(u32, 0xffff_ffff), max_p);

    try testing.expectError(error.RopeDimsOverflow, packRopeDims(64, 8, 256, 128));
    try testing.expectError(error.RopeDimsOverflow, packRopeDims(16, 64, 256, 128));
    try testing.expectError(error.RopeDimsOverflow, packRopeDims(16, 8, 2048, 128));
    try testing.expectError(error.RopeDimsOverflow, packRopeDims(16, 8, 256, 512));
}

test "gemma4 kfd: all 12 Core Zest push-constant structs are POD and <= 128 bytes" {
    const sizes = [_]struct { name: []const u8, size: usize, expected: usize, pod: bool }{
        .{ .name = "geglu", .size = @sizeOf(Gemma4GeGluPush), .expected = 56, .pod = std.zest.pod.isPod(Gemma4GeGluPush) },
        .{ .name = "rmsnorm", .size = @sizeOf(Gemma4RmsNormPush), .expected = 64, .pod = std.zest.pod.isPod(Gemma4RmsNormPush) },
        .{ .name = "residual_scale", .size = @sizeOf(Gemma4ResidualScalePush), .expected = 72, .pod = std.zest.pod.isPod(Gemma4ResidualScalePush) },
        .{ .name = "q4_gemv", .size = @sizeOf(Gemma4Q4GemvPush), .expected = 72, .pod = std.zest.pod.isPod(Gemma4Q4GemvPush) },
        .{ .name = "router_top8", .size = @sizeOf(Gemma4RouterPush), .expected = 80, .pod = std.zest.pod.isPod(Gemma4RouterPush) },
        .{ .name = "argmax", .size = @sizeOf(Gemma4ArgmaxPush), .expected = 80, .pod = std.zest.pod.isPod(Gemma4ArgmaxPush) },
        .{ .name = "attn_decode", .size = @sizeOf(Gemma4AttnDecodePush), .expected = 88, .pod = std.zest.pod.isPod(Gemma4AttnDecodePush) },
        .{ .name = "ffn_post_fuse", .size = @sizeOf(FfnPostFusePush), .expected = 104, .pod = std.zest.pod.isPod(FfnPostFusePush) },
        .{ .name = "moe_gate_up_geglu", .size = @sizeOf(MoeGateUpPush), .expected = 112, .pod = std.zest.pod.isPod(MoeGateUpPush) },
        .{ .name = "moe_down_sum", .size = @sizeOf(MoeDownSumPush), .expected = 112, .pod = std.zest.pod.isPod(MoeDownSumPush) },
        .{ .name = "rope_qknorm", .size = @sizeOf(Gemma4RopeQkNormPush), .expected = 128, .pod = std.zest.pod.isPod(Gemma4RopeQkNormPush) },
        .{ .name = "res_triple_rmsnorm", .size = @sizeOf(ResTripleRmsNormPush), .expected = 128, .pod = std.zest.pod.isPod(ResTripleRmsNormPush) },
    };
    for (sizes) |s| {
        try testing.expectEqual(s.expected, s.size);
        try testing.expect(s.size <= 128);
        try testing.expect(s.pod);
    }
}

test "gemma4 kfd: Q+K+(V) and SG+SU weights and scales are contiguous for all layer/format combinations" {
    const emb: usize = MoEConfig.embed_dim;
    const s_mlp: usize = MoEConfig.standard_mlp_dim;
    const cases = [_]struct { layer: usize, f16_scales: bool }{
        .{ .layer = 0, .f16_scales = true },
        .{ .layer = 0, .f16_scales = false },
        .{ .layer = 5, .f16_scales = true },
        .{ .layer = 5, .f16_scales = false },
    };
    for (cases) |c| {
        const lay = LayerLayout.forLayerFmt(c.layer, c.f16_scales);
        const scale_sz: usize = if (c.f16_scales) 2 else 4;
        try testing.expectEqual(lay.wq_packed + (@as(usize, lay.q_dim) * emb) / 2, lay.wk_packed);
        try testing.expectEqual(lay.wq_scales + ((@as(usize, lay.q_dim) * emb) / 32) * scale_sz, lay.wk_scales);
        if (!lay.is_global) {
            try testing.expectEqual(lay.wk_packed + (@as(usize, lay.kv_dim) * emb) / 2, lay.wv_packed);
            try testing.expectEqual(lay.wk_scales + ((@as(usize, lay.kv_dim) * emb) / 32) * scale_sz, lay.wv_scales);
        }
        try testing.expectEqual(lay.w_gate_packed + (s_mlp * emb) / 2, lay.w_up_packed);
        try testing.expectEqual(lay.w_gate_scales + ((s_mlp * emb) / 32) * scale_sz, lay.w_up_scales);
    }
}

test "gemma4 kfd: token-capture lifecycle preserves all 4 host spans (embed, enqueue, submit, argmax)" {
    const gpa = testing.allocator;
    var ring: [16]trace.WaveRecord = @splat(std.mem.zeroes(trace.WaveRecord));
    var tr = try TraceCtx.initWithRing(gpa, 0x1000_0000, &ring, 64);
    defer tr.deinit();

    // Capture token 0: beginToken(true) runs strictly BEFORE embed_reconstruct.
    tr.beginToken(true);
    try tr.session.recordHostSpan(.{ .name_id = tr.host_embed_id, .kind = 0, .lane_id = 0, .t_start_ns = 100, .t_end_ns = 150 });
    _ = tr.prepareDispatchTrailer(.{ 64, 1, 1 }, .{ 64, 1, 1 });
    try tr.session.recordHostSpan(.{ .name_id = tr.host_enqueue_id, .kind = 1, .lane_id = 0, .t_start_ns = 150, .t_end_ns = 250 });
    try tr.session.recordHostSpan(.{ .name_id = tr.host_submit_id, .kind = 2, .lane_id = 0, .t_start_ns = 250, .t_end_ns = 900 });
    try tr.session.recordHostSpan(.{ .name_id = tr.host_argmax_id, .kind = 3, .lane_id = 0, .t_start_ns = 900, .t_end_ns = 980 });

    // Non-captured token 1 must NOT erase the captured host spans from token 0.
    tr.beginToken(false);

    try testing.expectEqual(@as(usize, 4), tr.session.host_spans.items.len);
    try testing.expectEqualStrings("embed_reconstruct", tr.session.nameOf(tr.session.host_spans.items[0].name_id));
    try testing.expectEqualStrings("aql_enqueue_all", tr.session.nameOf(tr.session.host_spans.items[1].name_id));
    try testing.expectEqualStrings("submit_and_wait", tr.session.nameOf(tr.session.host_spans.items[2].name_id));
    try testing.expectEqualStrings("argmax_logits", tr.session.nameOf(tr.session.host_spans.items[3].name_id));
}

test "gemma4 kfd: prepareDispatchTrailer skips non-captured tokens, clamps ring overflow, rounds up ceilDiv, and zeroes stale slots" {
    const gpa = testing.allocator;
    var ring: [10]trace.WaveRecord = @splat(std.mem.zeroes(trace.WaveRecord));
    var tr = try TraceCtx.initWithRing(gpa, 0x2000_0000, &ring, 64);
    defer tr.deinit();

    // (a) Non-captured token (`!capture_meta`): trace_ptr == 0, next_slot stays 0.
    tr.beginToken(false);
    const non_cap = tr.prepareDispatchTrailer(.{ 256, 1, 1 }, .{ 64, 1, 1 });
    try testing.expectEqual(@as(u64, 0), non_cap.trailer.trace_ptr);
    try testing.expectEqual(@as(u32, 0), non_cap.trailer.base_slot);
    try testing.expectEqual(@as(u32, 0), non_cap.trailer.dispatch_id);
    try testing.expectEqual(@as(u32, 0), tr.next_slot);
    try testing.expect(!non_cap.record_meta);

    // (c) Non-multiple grid sizes round up via ceilDiv: grid=(100, 3, 1), wg=(64, 2, 1) -> 2x2 = 4 WGs, 1 wave/WG -> 4 slots.
    tr.beginToken(true);
    const p0 = tr.prepareDispatchTrailer(.{ 100, 3, 1 }, .{ 64, 2, 1 });
    try testing.expect(p0.record_meta);
    try testing.expectEqual(@as(u64, 0x2000_0000), p0.trailer.trace_ptr);
    try testing.expectEqual(@as(u32, 0), p0.trailer.base_slot);
    try testing.expectEqual(@as(u32, 0), p0.trailer.dispatch_id);
    try testing.expectEqual(@as(u32, 2), p0.grid_x_wg);
    try testing.expectEqual(@as(u32, 2), p0.grid_y_wg);
    try testing.expectEqual(@as(u32, 4), p0.wave_count);
    try testing.expectEqual(@as(u32, 4), tr.next_slot);
    try testing.expectEqual(@as(u32, 4), tr.max_written_slots);

    // Simulate GPU writing slot 0..3.
    ring[0] = .{ .dispatch_id = 0, .wg_id = 0, .hw_id = 1, .wave_in_wg = 0, .t_start = 10, .t_end = 20 };
    ring[3] = .{ .dispatch_id = 0, .wg_id = 3, .hw_id = 1, .wave_in_wg = 0, .t_start = 10, .t_end = 20 };

    // (b) Ring overflow (`next_slot=4 + wave_count=8 > len=10`): trace_ptr == 0 without OOB or advancing next_slot.
    const ov = tr.prepareDispatchTrailer(.{ 512, 1, 1 }, .{ 64, 1, 1 });
    try testing.expectEqual(@as(u64, 0), ov.trailer.trace_ptr);
    try testing.expectEqual(@as(u32, 0), ov.trailer.base_slot);
    try testing.expect(!ov.record_meta);
    try testing.expectEqual(@as(u32, 4), tr.next_slot);

    // Extreme u32 overflow grid must also clamp cleanly to trace_ptr == 0 without panicking.
    const huge = tr.prepareDispatchTrailer(.{ std.math.maxInt(u32), std.math.maxInt(u32), 1 }, .{ 64, 1, 1 });
    try testing.expectEqual(@as(u64, 0), huge.trailer.trace_ptr);
    try testing.expect(!huge.record_meta);
    try testing.expectEqual(@as(u32, 4), tr.next_slot);

    // Subsequent beginToken(true) must zero previously written ring prefix `[0..4]` so stale records never leak.
    tr.beginToken(true);
    try testing.expect(ring[0].isEmpty());
    try testing.expect(ring[3].isEmpty());
    try testing.expectEqual(@as(u32, 0), tr.max_written_slots);
}

test "gemma4 kfd: TraceCtx reserves full trace_ring_slots capacity and KfdDevice.deinit is idempotent" {
    const gpa = testing.allocator;
    var ring: [4]trace.WaveRecord = @splat(std.mem.zeroes(trace.WaveRecord));
    var tr = try TraceCtx.initWithRing(gpa, 0x3000_0000, &ring, trace_ring_slots);
    defer tr.deinit();

    // Production wave reservation matches the entire 16 MiB ring so draining never reallocates/unmaps under KFD.
    try testing.expect(tr.session.waves.capacity >= trace_ring_slots);
    try testing.expectEqual(@as(u32, 524_288), trace_ring_slots);

    // Calling KfdDevice.deinit() twice on an uninitialized/closed device must remain a safe no-op.
    var dummy_dev: kfd.KfdDevice = .{ .allocator = gpa };
    dummy_dev.deinit();
    dummy_dev.deinit();
}

test "gemma4 kfd: autotune CLI flags, KernelChoice.gridX, filterLoadedCandidates, and needsTraceTrailer" {
    const gpa = testing.allocator;

    var opts = try parseCliArgs(gpa, &.{
        "--autotune",
        "--autotune-cache-dir",
        "/tmp/zest-test-cache",
        "--force-retune",
    });
    defer opts.deinit(gpa);
    try testing.expect(opts.autotune_enabled);
    try testing.expect(opts.force_retune);
    try testing.expectEqualStrings("/tmp/zest-test-cache", opts.autotune_cache_dir.?);

    var empty_dir = try parseCliArgs(gpa, &.{ "--autotune", "--autotune-cache-dir", "" });
    defer empty_dir.deinit(gpa);
    try testing.expect(empty_dir.autotune_enabled);
    try testing.expect(empty_dir.autotune_cache_dir == null);

    const dummy_kern: kfd.HsacoKernel = .{
        .kd_va_addr = 0x1000,
        .kd_offset = 0,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .kernarg_size = 72,
        .entry_byte_offset = 0,
    };
    const choice: KernelChoice = .{ .kernel = dummy_kern, .rows_per_wg = 4, .wg_x = 128 };
    try testing.expectEqual(@as(u32, 32 * 128), choice.gridX(128));
    try testing.expectEqual(@as(u32, 33 * 128), choice.gridX(129));
    try testing.expectEqual(@as(u32, 0), choice.gridX(0));

    // filterLoadedCandidates drops null slots so stale caches for missing variants miss cleanly.
    const kerns = [_]?kfd.HsacoKernel{ dummy_kern, null, dummy_kern, null };
    const ranked = [_]usize{ 3, 2, 1, 0 };
    var filtered: [4]usize = @splat(99);
    const n_filt = filterLoadedCandidates(&ranked, &kerns, &filtered);
    try testing.expectEqual(@as(usize, 2), n_filt);
    try testing.expectEqual(@as(usize, 2), filtered[0]);
    try testing.expectEqual(@as(usize, 0), filtered[1]);

    // needsTraceTrailer matches alignForward(pc_len, 8) + 24.
    try testing.expect(!needsTraceTrailer(72, 72));
    try testing.expect(!needsTraceTrailer(95, 72));
    try testing.expect(needsTraceTrailer(96, 72));
    try testing.expect(!needsTraceTrailer(95, 68)); // alignForward(68, 8) + 24 = 96
    try testing.expect(needsTraceTrailer(96, 68));
}
