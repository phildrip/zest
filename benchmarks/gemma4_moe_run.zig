//! Full 30-layer Gemma-4 26B-A4B MoE inference runner (prompt prefill -> live
//! greedy decode -> readable English text + real `tok/s`) on AMD Radeon Graphics
//! (RADV RENOIR) using zero-LLVM `ZestSSA -> SPIR-V 1.6` compute kernels.
//!
//! Why: Proves the entire 15.3 GB quantized Gemma-4 MoE model executes end-to-end
//! directly out of zero-copy unified memory in ONE chained Vulkan `CmdBuf` per
//! token (`30` layers + `final_norm` + `262,144 x 2816` tied Q4_0 LM head),
//! with no descriptor sets, no staging copies, and no LLVM in any GPU kernel.
//!
//! Memory placement (tuned for RADV Renoir APU heaps):
//!   - Default: 30 per-layer weight slabs (~14.26 GiB total) live in
//!     `memoryTypes[3]` (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`,
//!     `host_cached = false`) inside the 18.14 GiB `heapIndex = 1` budget
//!     (measured: 18.13 s warm-cache load / 48.99 s cold-cache load,
//!     13.61-13.68 tok/s decode, 0.053 ms noop submit).
//!   - Optional `--host-import`: reads all 30 layers into page-aligned anonymous
//!     cached host RAM (`mmap(MAP_PRIVATE | MAP_ANONYMOUS)`) and imports them via
//!     `VK_EXT_external_memory_host` (`memoryTypes[5]`). Measured: 20.32 s
//!     warm-cache load (20.16 s prior run — slower than warm `wc-alloc` because
//!     sequential WC stores are not the bottleneck), and on Linux `amdgpu` RADV
//!     puts all live BDA `USERPTR` BOs on the CS `bo_list`, adding ~8.8 ms/GiB
//!     (~124.7 ms/submit even for a noop `barrier(.all)`), dropping decode to
//!     4.88-4.93 tok/s. Kept opt-in so default runs preserve full decode speed.
//!   - Embeddings (440 MiB), `final_norm` (11 KiB), per-layer KV caches
//!     (120 MiB at `max_seq_len = 256`), activations, and logits live in
//!     `memoryTypes[5]` (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`,
//!     `host_cached = true`) inside the 9.07 GiB `heapIndex = 0` budget for
//!     ~1 us CPU embedding lookup and ~0.1 ms argmax.

const std = @import("std");
const builtin = @import("builtin");

const gpu = std.zest.gpu;
const Device = gpu.Device;
const DevicePtr = gpu.DevicePtr;
const DispatchDims = gpu.DispatchDims;
const GpuArena = gpu.GpuArena;
const GpuBuffer = gpu.GpuBuffer;
const CmdBuf = gpu.CmdBuf;

const l0 = @import("gemma4_moe_layer0");
const MoEConfig = l0.MoEConfig;
const GpuPipelines = l0.GpuPipelines;
const CpuPool = l0.CpuPool;

pub const default_weights_path = l0.default_weights_path;
pub const default_embed_path = l0.default_embed_path;
pub const default_final_norm_path = "/home/phil/git/llm-mojo/gemma4_moe_final_norm.bin";
pub const default_tokenizer_path =
    "/home/phil/git/llm-mojo/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant/tokenizer.json";

pub const default_max_seq_len: u32 = 256;
pub const default_gen_tokens: usize = 32;
pub const eos_token_id: u32 = 1; // <eos>
pub const turn_end_token_id: u32 = 106; // <turn|>

// Tokenization of:
//   "<bos><|turn>user\nExplain what a GPU warp is in two sentences.<turn|>\n<|turn>model\n"
// Verified verbatim against `tokenizer.json` using `tokenizers.Tokenizer`.
pub const default_prompt_text = "Explain what a GPU warp is in two sentences.";
pub const default_prompt_ids = [_]u32{
    2,      105,    2364,   107,   155122, 1144,  496,   39937,
    89914,  563,    528,    1156,  23974,  236761, 106,  107,
    105,    4368,   107,
};

/// Parameterized byte offsets for one Gemma-4 MoE decoder layer (sliding or global),
/// matching `MoEConfig.get_layer_weights` in `/home/phil/git/llm-mojo/model_speculative_moe.mojo`.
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
        const wk_s: usize = wq_s + (wq_n / 32) * 4;
        const wv_s: usize = wk_s + (wk_n / 32) * 4;
        const wo_s: usize = wv_s + (wv_n / 32) * 4;
        const wg_s: usize = wo_s + (wo_n / 32) * 4;
        const wu_s: usize = wg_s + (wg_n / 32) * 4;
        const wd_s: usize = wu_s + (wu_n / 32) * 4;
        const wr_s: usize = wd_s + (wd_n / 32) * 4;
        const egu_s: usize = wr_s + (wr_n / 32) * 4;
        const ed_s: usize = egu_s + (egu_n / 32) * 4;
        const unchanged: usize = ed_s + (ed_n / 32) * 4;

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

    pub inline fn isGlobalLayer(layer_idx: usize) bool {
        return layer_idx % 6 == 5;
    }

    pub inline fn forLayer(layer_idx: usize) *const LayerLayout {
        return if (isGlobalLayer(layer_idx)) &global else &sliding;
    }

    pub fn fileOffset(layer_idx: usize) u64 {
        var off: u64 = 0;
        for (0..layer_idx) |i| {
            off += forLayer(i).aligned_size;
        }
        return off;
    }
};

comptime {
    std.debug.assert(LayerLayout.sliding.raw_size == l0.LayerOffsets.raw_size);
    std.debug.assert(LayerLayout.sliding.aligned_size == l0.LayerOffsets.aligned_size);
    std.debug.assert(LayerLayout.sliding.layer_scalar == l0.LayerOffsets.layer_scalar);
    std.debug.assert(LayerLayout.global.raw_size == 517_900_804);
    std.debug.assert(LayerLayout.global.aligned_size == 517_902_336);
    std.debug.assert(LayerLayout.global.aligned_size * 5 + LayerLayout.sliding.aligned_size * 25 == 15_311_790_080);
    // Every packed matrix and scale table in global layers is also >= 256-byte aligned.
    std.debug.assert(LayerLayout.global.wq_packed % 256 == 0 and LayerLayout.global.wk_packed % 256 == 0);
    std.debug.assert(LayerLayout.global.wo_packed % 256 == 0 and LayerLayout.global.w_gate_packed % 256 == 0);
    std.debug.assert(LayerLayout.global.experts_gate_up_packed % 256 == 0 and LayerLayout.global.experts_down_packed % 256 == 0);
    std.debug.assert(LayerLayout.global.wq_scales % 256 == 0 and LayerLayout.global.experts_gate_up_scales % 256 == 0);
    std.debug.assert(LayerLayout.global.experts_down_scales % 256 == 0);
}

/// Byte sizes inside the flat `gemma4_moe_embed_q4.bin` table.
pub const EmbedLayout = struct {
    pub const packed_bytes: usize = @as(usize, MoEConfig.vocab_size) * (MoEConfig.embed_dim / 2);
    pub const scales_bytes: usize = @as(usize, MoEConfig.vocab_size) * (MoEConfig.embed_dim / 32) * 4;
    pub const total_bytes: usize = packed_bytes + scales_bytes;

    comptime {
        std.debug.assert(packed_bytes == 369_098_752);
        std.debug.assert(scales_bytes == 92_274_688);
        std.debug.assert(total_bytes == 461_373_440);
        std.debug.assert(packed_bytes % 4096 == 0);
    }
};

/// Dual host/device owner for the full 30-layer Gemma-4 MoE model, tied
/// embedding/LM-head table, and final RMSNorm weights in zero-copy UMA buffers.
///
/// Layers imported via `VK_EXT_external_memory_host` store their caller-owned
/// `mmap` region in `layer_host_maps`; `deinit` strictly releases each Vulkan
/// handle before calling `munmap` on the backing pages.
pub const FullModel = struct {
    layers: [MoEConfig.num_layers]l0.LayerWeights,
    layer_host_maps: [MoEConfig.num_layers]?[]align(std.heap.page_size_min) u8 = @splat(null),
    loaded_layers: usize = 0,
    imported_layers: usize = 0,
    fallback_layers: usize = 0,
    embed_buf: GpuBuffer(u8),
    final_norm_buf: GpuBuffer(f32),

    /// Loads all 30 weight layers, tied embeddings/LM head, and final RMSNorm weights.
    ///
    /// When `use_host_import` is `true` and the device satisfies
    /// `VK_EXT_external_memory_host` alignment constraints for both sliding and
    /// global layer sizes, layers are read into page-aligned cached `mmap` RAM and
    /// imported directly into Vulkan. On any import failure, `use_host_import` is
    /// disabled for remaining layers and the failing layer falls back to
    /// `allocBufferAligned(..., .host_cached = false)` (unmapping *before* fallback
    /// allocation on OOM errors to avoid doubling peak RAM in unified APU memory,
    /// otherwise copying from `mmap` to skip a second disk read). `errdefer` and
    /// `deinit` release every loaded Vulkan handle strictly before `munmap`.
    pub fn load(
        dev: *Device,
        io: std.Io,
        weights_path: []const u8,
        embed_path: []const u8,
        final_norm_path: []const u8,
        use_host_import: bool,
        print_progress: bool,
    ) !FullModel {
        var model: FullModel = .{
            .layers = undefined,
            .layer_host_maps = @splat(null),
            .loaded_layers = 0,
            .imported_layers = 0,
            .fallback_layers = 0,
            .embed_buf = .{},
            .final_norm_buf = .{},
        };
        errdefer model.deinit(dev);

        const w_file = try std.Io.Dir.openFileAbsolute(io, weights_path, .{});
        defer w_file.close(io);

        const chunk_size: usize = 64 * 1024 * 1024;
        const fallback_usage: gpu.BufferUsage = .{
            .storage = true,
            .transfer_src = true,
            .transfer_dst = true,
            .host_visible = true,
            .host_coherent = true,
            .device_local = true,
            .host_cached = false,
        };
        const dev_info = dev.deviceInfo();
        const min_align = dev_info.min_host_import_align;
        var try_host_import = use_host_import and
            builtin.os.tag == .linux and
            dev_info.has_external_memory_host and
            min_align > 0 and
            std.math.isPowerOfTwo(min_align) and
            min_align <= std.heap.page_size_min and
            LayerLayout.sliding.aligned_size % min_align == 0 and
            LayerLayout.global.aligned_size % min_align == 0;
        var file_off: u64 = 0;
        for (0..MoEConfig.num_layers) |li| {
            const layout = LayerLayout.forLayer(li);
            var mode_label: []const u8 = "wc-alloc";

            var host_map: ?[]align(std.heap.page_size_min) u8 = null;
            errdefer if (host_map) |m| std.posix.munmap(m);

            if (try_host_import) {
                host_map = std.posix.mmap(
                    null,
                    layout.aligned_size,
                    .{ .READ = true, .WRITE = true },
                    .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                    -1,
                    0,
                ) catch null;
            }

            if (host_map) |mapping| {
                try readLayerFromFile(io, w_file, mapping, file_off, layout.aligned_size, chunk_size);
                if (dev.importHostBuffer(u8, mapping, .{})) |imported_buf| {
                    model.layers[li] = .{ .buf = imported_buf };
                    model.layer_host_maps[li] = mapping;
                    host_map = null;
                    model.loaded_layers += 1;
                    model.imported_layers += 1;
                    mode_label = "host-import";
                } else |err| {
                    if (print_progress) {
                        std.debug.print("  [host-import fallback] layer {d}: {s}\n", .{ li, @errorName(err) });
                    }
                    // On OOM, release the cached mapping before allocating the fallback slab
                    // so unified APU RAM never holds two copies of the layer at once.
                    const is_oom = err == error.VulkanOutOfDeviceMemory or err == error.OutOfMemory;
                    if (is_oom) {
                        std.posix.munmap(mapping);
                        host_map = null;
                        const fb_buf = try dev.allocBufferAligned(u8, layout.aligned_size, 4096, fallback_usage);
                        model.layers[li] = .{ .buf = fb_buf };
                        model.loaded_layers += 1;
                        try readLayerFromFile(io, w_file, model.layers[li].buf.mappedSlice(), file_off, layout.aligned_size, chunk_size);
                    } else {
                        const fb_buf = try dev.allocBufferAligned(u8, layout.aligned_size, 4096, fallback_usage);
                        @memcpy(fb_buf.mappedSlice(), mapping);
                        std.posix.munmap(mapping);
                        host_map = null;
                        model.layers[li] = .{ .buf = fb_buf };
                        model.loaded_layers += 1;
                    }
                    model.fallback_layers += 1;
                    mode_label = "wc-fallback";
                    // Any failure across identically shaped page-aligned slabs is systematic;
                    // stop retrying so remaining layers stream straight into fallback buffers.
                    try_host_import = false;
                }
            } else {
                model.layers[li] = .{ .buf = try dev.allocBufferAligned(u8, layout.aligned_size, 4096, fallback_usage) };
                model.loaded_layers += 1;
                model.fallback_layers += 1;
                try readLayerFromFile(io, w_file, model.layers[li].buf.mappedSlice(), file_off, layout.aligned_size, chunk_size);
            }
            file_off += layout.aligned_size;

            if (print_progress and ((li + 1) % 5 == 0 or li == 0 or li == MoEConfig.num_layers - 1)) {
                std.debug.print("  loaded layer {d:2}/30 ({s}, {s}, {d:.2} GiB total)\n", .{
                    li + 1,
                    if (layout.is_global) "global " else "sliding",
                    mode_label,
                    @as(f64, @floatFromInt(file_off)) / (1024.0 * 1024.0 * 1024.0),
                });
            }
        }

        // 2. Load tied embeddings/LM head (440 MiB) into HOST_CACHED GTT (`memoryTypes[5]`)
        //    so CPU embedding lookup is ~1 us AND GPU LM-head GEMV hits cached UMA bandwidth.
        //    Assign directly into `model` so `errdefer model.deinit(dev)` is the single owner.
        model.embed_buf = try dev.allocBufferAligned(u8, EmbedLayout.total_bytes, 4096, .{
            .storage = true,
            .transfer_src = true,
            .transfer_dst = true,
            .host_visible = true,
            .host_coherent = true,
            .device_local = true,
            .host_cached = true,
        });
        {
            const e_file = try std.Io.Dir.openFileAbsolute(io, embed_path, .{});
            defer e_file.close(io);
            const dst = model.embed_buf.mappedSlice();
            var read_total: usize = 0;
            while (read_total < EmbedLayout.total_bytes) {
                const want = @min(chunk_size, EmbedLayout.total_bytes - read_total);
                const got = try e_file.readPositionalAll(io, dst[read_total .. read_total + want], read_total);
                if (got == 0) return error.UnexpectedEof;
                read_total += got;
            }
        }

        // 3. Load final RMSNorm weights (11 KiB) into HOST_CACHED GTT.
        model.final_norm_buf = try dev.allocBufferAligned(f32, MoEConfig.embed_dim, 64, .{
            .storage = true,
            .transfer_src = true,
            .transfer_dst = true,
            .host_visible = true,
            .host_coherent = true,
            .device_local = true,
            .host_cached = true,
        });
        {
            const fn_file = try std.Io.Dir.openFileAbsolute(io, final_norm_path, .{});
            defer fn_file.close(io);
            const dst_bytes = std.mem.sliceAsBytes(model.final_norm_buf.mappedSlice());
            const got = try fn_file.readPositionalAll(io, dst_bytes, 0);
            if (got != dst_bytes.len) return error.UnexpectedEof;
        }

        return model;
    }

    /// Reconstructs token `token_id`'s embedding directly from the cached UMA table
    /// and scales by `sqrt(embed_dim)` (matching `q4_embed.mojo` + `model_speculative_moe.mojo`).
    pub fn reconstructEmbedding(self: *const FullModel, token_id: u32, out: []f32) !void {
        if (token_id >= MoEConfig.vocab_size) return error.InvalidTokenId;
        if (out.len != MoEConfig.embed_dim) return error.InvalidBufferLength;

        const row_packed_bytes = MoEConfig.embed_dim / 2;
        const row_blocks = MoEConfig.embed_dim / 32;
        const raw = self.embed_buf.mappedSlice();
        const packed_row = raw[@as(usize, token_id) * row_packed_bytes ..][0..row_packed_bytes];
        const scales_base: [*]const f32 = @ptrCast(@alignCast(raw[EmbedLayout.packed_bytes..].ptr));
        const row_scales = scales_base + @as(usize, token_id) * row_blocks;

        const prompt_scale: f32 = @sqrt(@as(f32, @floatFromInt(MoEConfig.embed_dim)));
        for (0..row_blocks) |b| {
            const scale: f32 = row_scales[b] * prompt_scale;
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

    pub fn deinit(self: *FullModel, dev: *Device) void {
        self.final_norm_buf.deinit(dev);
        self.embed_buf.deinit(dev);
        for (0..self.loaded_layers) |i| {
            // Destroy the Vulkan buffer and imported VkDeviceMemory handle BEFORE
            // unmapping caller-owned host pages so the GPU never references unmapped RAM.
            self.layers[i].deinit(dev);
            if (self.layer_host_maps[i]) |m| {
                std.posix.munmap(m);
                self.layer_host_maps[i] = null;
            }
        }
        self.loaded_layers = 0;
        self.imported_layers = 0;
        self.fallback_layers = 0;
    }
};

/// Reads exactly `total_bytes` from `file` starting at `file_off` into `dst`
/// in bounded `chunk_size` positional reads, failing with `error.UnexpectedEof`
/// on short reads.
fn readLayerFromFile(
    io: std.Io,
    file: std.Io.File,
    dst: []u8,
    file_off: u64,
    total_bytes: usize,
    chunk_size: usize,
) !void {
    var read_total: usize = 0;
    while (read_total < total_bytes) {
        const want = @min(chunk_size, total_bytes - read_total);
        const got = try file.readPositionalAll(io, dst[read_total .. read_total + want], file_off + read_total);
        if (got == 0) return error.UnexpectedEof;
        read_total += got;
    }
}

/// Single `HOST_CACHED` GTT arena holding ping-pong hidden states, scratch buffers,
/// 30-layer KV caches, final RMSNorm output, and the `262,144`-float logit buffer.
pub const FullActivations = struct {
    arena: GpuArena,
    max_seq_len: u32,
    state_a: gpu.ArenaSlice(f32),
    state_b: gpu.ArenaSlice(f32),
    norm_x: gpu.ArenaSlice(f32),
    q: gpu.ArenaSlice(f32),
    k: gpu.ArenaSlice(f32),
    v: gpu.ArenaSlice(f32),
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
    final_norm_out: gpu.ArenaSlice(f32),
    logits: gpu.ArenaSlice(f32),
    k_caches: [MoEConfig.num_layers]gpu.ArenaSlice(f32),
    v_caches: [MoEConfig.num_layers]gpu.ArenaSlice(f32),

    pub fn init(dev: *Device, max_seq_len: u32) !FullActivations {
        if (max_seq_len == 0 or max_seq_len > MoEConfig.max_seq_len) return error.InvalidMaxSeqLen;

        var kv_total_elems: usize = 0;
        for (0..MoEConfig.num_layers) |li| {
            kv_total_elems += @as(usize, max_seq_len) * LayerLayout.forLayer(li).kv_dim;
        }
        // KV caches (K+V) + logits (1 MiB) + ~2 MiB scratch/alignment headroom.
        const slab_bytes: usize =
            kv_total_elems * 2 * @sizeOf(f32) +
            @as(usize, MoEConfig.vocab_size) * @sizeOf(f32) +
            2 * 1024 * 1024;
        var arena = try GpuArena.initAlloc(dev, slab_bytes, 64, .{
            .storage = true,
            .transfer_src = true,
            .transfer_dst = true,
            .host_visible = true,
            .host_coherent = true,
            .device_local = true,
            .host_cached = true,
        });
        errdefer arena.deinit(dev);

        var k_caches: [MoEConfig.num_layers]gpu.ArenaSlice(f32) = undefined;
        var v_caches: [MoEConfig.num_layers]gpu.ArenaSlice(f32) = undefined;
        for (0..MoEConfig.num_layers) |li| {
            const elems = @as(usize, max_seq_len) * LayerLayout.forLayer(li).kv_dim;
            k_caches[li] = try arena.allocAligned(f32, elems, 16);
            v_caches[li] = try arena.allocAligned(f32, elems, 16);
            @memset(k_caches[li].host, 0.0);
            @memset(v_caches[li].host, 0.0);
        }

        // Max across sliding (4096 / 2048) and global (8192 / 1024) layers.
        const max_q_dim: usize = LayerLayout.global.q_dim; // 8192
        const max_kv_dim: usize = LayerLayout.sliding.kv_dim; // 2048

        return .{
            .arena = arena,
            .max_seq_len = max_seq_len,
            .state_a = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .state_b = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .norm_x = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .q = try arena.allocAligned(f32, max_q_dim, 16),
            .k = try arena.allocAligned(f32, max_kv_dim, 16),
            .v = try arena.allocAligned(f32, max_kv_dim, 16),
            .attn_out = try arena.allocAligned(f32, max_q_dim, 16),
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
            .final_norm_out = try arena.allocAligned(f32, MoEConfig.embed_dim, 16),
            .logits = try arena.allocAligned(f32, MoEConfig.vocab_size, 16),
            .k_caches = k_caches,
            .v_caches = v_caches,
        };
    }

    pub fn zeroKvCaches(self: *FullActivations) void {
        for (0..MoEConfig.num_layers) |li| {
            @memset(self.k_caches[li].host, 0.0);
            @memset(self.v_caches[li].host, 0.0);
        }
    }

    pub fn deinit(self: *FullActivations, dev: *Device) void {
        self.arena.deinit(dev);
    }
};

/// Records one full Gemma-4 MoE decoder layer (sliding or global) into `cmd`.
/// For global layers (`wv_size == 0`), `rope_qknorm` reads `k.ptr` for both K and V
/// (unit-RMSNormed V without RoPE) with zero extra copy dispatch.
pub fn recordLayer(
    cmd: *CmdBuf,
    p: *const GpuPipelines,
    w: *const l0.LayerWeights,
    layout: *const LayerLayout,
    a: *const FullActivations,
    layer_idx: usize,
    x_in_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    pos: u32,
) !void {
    if (pos >= a.max_seq_len or pos >= MoEConfig.max_seq_len) return error.PosOutOfBounds;
    const inv_theta_log: f32 = -@log(layout.rope_theta) / @as(f32, @floatFromInt(layout.head_dim / 2));
    const r_scale_factor: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(MoEConfig.embed_dim)));

    // 1. Attention input norm + Q/K/(V) projections.
    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), l0.Gemma4RmsNormPush{
        .x_ptr = x_in_ptr,
        .w_ptr = w.devF32(layout.input_layernorm),
        .out_ptr = a.norm_x.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(l0.ceilDiv(layout.q_dim, 8)), l0.Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(layout.wq_packed),
        .scales_ptr = w.devF32(layout.wq_scales),
        .x_ptr = a.norm_x.ptr,
        .out_ptr = a.q.ptr,
        .rows = layout.q_dim,
        .cols = MoEConfig.embed_dim,
    });
    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(l0.ceilDiv(layout.kv_dim, 8)), l0.Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(layout.wk_packed),
        .scales_ptr = w.devF32(layout.wk_scales),
        .x_ptr = a.norm_x.ptr,
        .out_ptr = a.k.ptr,
        .rows = layout.kv_dim,
        .cols = MoEConfig.embed_dim,
    });
    if (!layout.is_global) {
        try cmd.dispatch(p.q4_gemv, DispatchDims.linear(l0.ceilDiv(layout.kv_dim, 8)), l0.Gemma4Q4GemvPush{
            .packed_ptr = w.devU32(layout.wv_packed),
            .scales_ptr = w.devF32(layout.wv_scales),
            .x_ptr = a.norm_x.ptr,
            .out_ptr = a.v.ptr,
            .rows = layout.kv_dim,
            .cols = MoEConfig.embed_dim,
        });
    }
    try cmd.barrier(.compute_to_compute);

    // 2. Per-head RMSNorm (Q, K, unit-V) + RoPE (partial on global) + KV cache store.
    //    On global layers K and V share `k_raw`; `rope_qknorm` only reads `k_ptr`/`v_ptr`.
    const v_src_ptr = if (layout.is_global) a.k.ptr else a.v.ptr;
    try cmd.dispatch(p.rope_qknorm, DispatchDims.linear(layout.heads + layout.kv_heads * 2), l0.Gemma4RopeQkNormPush{
        .q_ptr = a.q.ptr,
        .k_ptr = a.k.ptr,
        .v_ptr = v_src_ptr,
        .q_norm_ptr = w.devF32(layout.q_norm),
        .k_norm_ptr = w.devF32(layout.k_norm),
        .k_cache_ptr = a.k_caches[layer_idx].ptr,
        .v_cache_ptr = a.v_caches[layer_idx].ptr,
        .n_q_heads = layout.heads,
        .n_kv_heads = layout.kv_heads,
        .head_dim = layout.head_dim,
        .rotary_pairs = layout.rotary_pairs,
        .pos = pos,
        .eps = MoEConfig.rms_norm_eps,
        .inv_theta_log = inv_theta_log,
    });
    try cmd.barrier(.compute_to_compute);

    // 3. GQA decode attention (`scale = 1.0`, `softmax_eps = 1e-10`).
    try cmd.dispatch(p.attn_decode, DispatchDims.linear(layout.heads), l0.Gemma4AttnDecodePush{
        .q_ptr = a.q.ptr,
        .k_cache_ptr = a.k_caches[layer_idx].ptr,
        .v_cache_ptr = a.v_caches[layer_idx].ptr,
        .out_ptr = a.attn_out.ptr,
        .n_heads = layout.heads,
        .n_kv_heads = layout.kv_heads,
        .head_dim = layout.head_dim,
        .seq_len = pos + 1,
        .scale = MoEConfig.attn_scale,
        .softmax_eps = MoEConfig.softmax_eps,
    });
    try cmd.barrier(.compute_to_compute);

    // 4. O projection + post-attention RMSNorm + residual add -> `local_x`.
    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(l0.ceilDiv(MoEConfig.embed_dim, 8)), l0.Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(layout.wo_packed),
        .scales_ptr = w.devF32(layout.wo_scales),
        .x_ptr = a.attn_out.ptr,
        .out_ptr = a.proj_attn_out.ptr,
        .rows = MoEConfig.embed_dim,
        .cols = layout.q_dim,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), l0.Gemma4RmsNormPush{
        .x_ptr = a.proj_attn_out.ptr,
        .w_ptr = w.devF32(layout.post_attention_layernorm),
        .out_ptr = a.proj_attn_out.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.residual_scale, DispatchDims.linear(l0.ceilDiv(MoEConfig.embed_dim, 64)), l0.Gemma4ResidualScalePush{
        .a_ptr = x_in_ptr,
        .b_ptr = a.proj_attn_out.ptr,
        .scalar_ptr = w.devF32(layout.layer_scalar),
        .out_ptr = a.local_x.ptr,
        .n = MoEConfig.embed_dim,
        .use_scalar = 0,
    });
    try cmd.barrier(.compute_to_compute);

    // 5. Parallel Feedforward inputs: Shared MLP norm, Router norm+scale, MoE input norm.
    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), l0.Gemma4RmsNormPush{
        .x_ptr = a.local_x.ptr,
        .w_ptr = w.devF32(layout.pre_feedforward_layernorm),
        .out_ptr = a.shared_in.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), l0.Gemma4RmsNormPush{
        .x_ptr = a.local_x.ptr,
        .w_ptr = w.devF32(layout.router_scale),
        .out_ptr = a.router_in.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = r_scale_factor,
    });
    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), l0.Gemma4RmsNormPush{
        .x_ptr = a.local_x.ptr,
        .w_ptr = w.devF32(layout.pre_feedforward_layernorm_2),
        .out_ptr = a.moe_in.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.barrier(.compute_to_compute);

    // 6. Shared Gate/Up + Router logits.
    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(l0.ceilDiv(MoEConfig.standard_mlp_dim, 8)), l0.Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(layout.w_gate_packed),
        .scales_ptr = w.devF32(layout.w_gate_scales),
        .x_ptr = a.shared_in.ptr,
        .out_ptr = a.shared_h1.ptr,
        .rows = MoEConfig.standard_mlp_dim,
        .cols = MoEConfig.embed_dim,
    });
    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(l0.ceilDiv(MoEConfig.standard_mlp_dim, 8)), l0.Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(layout.w_up_packed),
        .scales_ptr = w.devF32(layout.w_up_scales),
        .x_ptr = a.shared_in.ptr,
        .out_ptr = a.shared_h2.ptr,
        .rows = MoEConfig.standard_mlp_dim,
        .cols = MoEConfig.embed_dim,
    });
    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(l0.ceilDiv(MoEConfig.num_experts, 8)), l0.Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(layout.w_router_packed),
        .scales_ptr = w.devF32(layout.w_router_scales),
        .x_ptr = a.router_in.ptr,
        .out_ptr = a.router_logits.ptr,
        .rows = MoEConfig.num_experts,
        .cols = MoEConfig.embed_dim,
    });
    try cmd.barrier(.compute_to_compute);

    // 7. Shared GeGLU + Router Top-8 selection.
    try cmd.dispatch(p.geglu, DispatchDims.linear(l0.ceilDiv(MoEConfig.standard_mlp_dim, 64)), l0.Gemma4GeGluPush{
        .gate_ptr = a.shared_h1.ptr,
        .up_ptr = a.shared_h2.ptr,
        .out_ptr = a.shared_act.ptr,
        .n = MoEConfig.standard_mlp_dim,
    });
    try cmd.dispatch(p.router_top8, DispatchDims.linear(1), l0.Gemma4RouterPush{
        .logits_ptr = a.router_logits.ptr,
        .per_expert_scale_ptr = w.devF32(layout.router_per_expert_scale),
        .top_idx_ptr = a.top_idx.ptr,
        .top_weights_ptr = a.top_weights.ptr,
        .num_experts = MoEConfig.num_experts,
        .top_k = MoEConfig.top_k_experts,
        .prune_thresh = MoEConfig.router_prune_thresh,
        .softmax_eps = MoEConfig.softmax_eps,
    });
    try cmd.barrier(.compute_to_compute);

    // 8. Shared Down + Top-8 Expert Gate+Up+GeGLU.
    try cmd.dispatch(p.q4_gemv, DispatchDims.linear(l0.ceilDiv(MoEConfig.embed_dim, 8)), l0.Gemma4Q4GemvPush{
        .packed_ptr = w.devU32(layout.w_down_packed),
        .scales_ptr = w.devF32(layout.w_down_scales),
        .x_ptr = a.shared_act.ptr,
        .out_ptr = a.shared_mlp_out.ptr,
        .rows = MoEConfig.embed_dim,
        .cols = MoEConfig.standard_mlp_dim,
    });
    try cmd.dispatch(
        p.moe_gate_up,
        DispatchDims.init(l0.ceilDiv(MoEConfig.expert_mlp_dim, 4), MoEConfig.top_k_experts, 1),
        l0.MoeGateUpPush{
            .packed_ptr = w.devU32(layout.experts_gate_up_packed),
            .scales_ptr = w.devF32(layout.experts_gate_up_scales),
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

    // 9. Shared post-FFN norm 1 + Top-8 Expert Down + weighted sum.
    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), l0.Gemma4RmsNormPush{
        .x_ptr = a.shared_mlp_out.ptr,
        .w_ptr = w.devF32(layout.post_feedforward_layernorm_1),
        .out_ptr = a.shared_h1_norm.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.dispatch(p.moe_down_sum, DispatchDims.linear(l0.ceilDiv(MoEConfig.embed_dim, 8)), l0.MoeDownSumPush{
        .packed_ptr = w.devU32(layout.experts_down_packed),
        .scales_ptr = w.devF32(layout.experts_down_scales),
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

    // 10. MoE post-FFN norm 2 -> combine -> post-FFN norm -> residual + layer_scalar.
    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), l0.Gemma4RmsNormPush{
        .x_ptr = a.moe_out.ptr,
        .w_ptr = w.devF32(layout.post_feedforward_layernorm_2),
        .out_ptr = a.moe_out_norm.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.residual_scale, DispatchDims.linear(l0.ceilDiv(MoEConfig.embed_dim, 64)), l0.Gemma4ResidualScalePush{
        .a_ptr = a.shared_h1_norm.ptr,
        .b_ptr = a.moe_out_norm.ptr,
        .scalar_ptr = w.devF32(layout.layer_scalar),
        .out_ptr = a.combined_ffn.ptr,
        .n = MoEConfig.embed_dim,
        .use_scalar = 0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), l0.Gemma4RmsNormPush{
        .x_ptr = a.combined_ffn.ptr,
        .w_ptr = w.devF32(layout.post_feedforward_layernorm),
        .out_ptr = a.ffn_out.ptr,
        .n = MoEConfig.embed_dim,
        .eps = MoEConfig.rms_norm_eps,
        .has_weight = 1,
        .extra_scale = 1.0,
    });
    try cmd.barrier(.compute_to_compute);

    try cmd.dispatch(p.residual_scale, DispatchDims.linear(l0.ceilDiv(MoEConfig.embed_dim, 64)), l0.Gemma4ResidualScalePush{
        .a_ptr = a.local_x.ptr,
        .b_ptr = a.ffn_out.ptr,
        .scalar_ptr = w.devF32(layout.layer_scalar),
        .out_ptr = out_ptr,
        .n = MoEConfig.embed_dim,
        .use_scalar = 1,
    });
}

/// Executes ALL 30 layers (plus optional `final_norm` + tied `262,144 x 2816` LM head)
/// in ONE single Vulkan command buffer (`1 submit + 1 awaitTimeline` per token).
pub fn runForwardAllLayers(
    dev: *Device,
    p: *const GpuPipelines,
    model: *const FullModel,
    a: *const FullActivations,
    pos: u32,
    compute_logits: bool,
) !void {
    if (pos >= a.max_seq_len or pos >= MoEConfig.max_seq_len) return error.PosOutOfBounds;
    var cmd = try dev.beginCmd();
    errdefer cmd.deinit(dev);

    // Covers host embedding write to `state_a` and prior-token KV-cache writes.
    try cmd.barrier(.all);

    for (0..MoEConfig.num_layers) |li| {
        const in_ptr = if ((li & 1) == 0) a.state_a.ptr else a.state_b.ptr;
        const out_ptr = if ((li & 1) == 0) a.state_b.ptr else a.state_a.ptr;
        try recordLayer(&cmd, p, &model.layers[li], LayerLayout.forLayer(li), a, li, in_ptr, out_ptr, pos);
        try cmd.barrier(.compute_to_compute);
    }

    if (compute_logits) {
        // 30 layers (even) ping-pong back to `state_a`.
        const final_hidden_ptr = if ((MoEConfig.num_layers & 1) == 0) a.state_a.ptr else a.state_b.ptr;
        try cmd.dispatch(p.rmsnorm, DispatchDims.linear(1), l0.Gemma4RmsNormPush{
            .x_ptr = final_hidden_ptr,
            .w_ptr = model.final_norm_buf.devicePtr(),
            .out_ptr = a.final_norm_out.ptr,
            .n = MoEConfig.embed_dim,
            .eps = MoEConfig.rms_norm_eps,
            .has_weight = 1,
            .extra_scale = 1.0,
        });
        try cmd.barrier(.compute_to_compute);

        const embed_packed_ptr = model.embed_buf.devicePtr().cast(u32);
        const embed_scales_ptr = model.embed_buf.devicePtr().offset(EmbedLayout.packed_bytes).cast(f32);
        try cmd.dispatch(p.q4_gemv, DispatchDims.linear(l0.ceilDiv(MoEConfig.vocab_size, 8)), l0.Gemma4Q4GemvPush{
            .packed_ptr = embed_packed_ptr,
            .scales_ptr = embed_scales_ptr,
            .x_ptr = a.final_norm_out.ptr,
            .out_ptr = a.logits.ptr,
            .rows = MoEConfig.vocab_size,
            .cols = MoEConfig.embed_dim,
        });
        try cmd.barrier(.compute_to_host);
    }

    try dev.endCmd(&cmd);
    try dev.awaitTimeline(try dev.submit(&cmd));
}

/// Pure CPU reference forward pass for any sliding or global layer (used to verify
/// Layer 5 global attention parity before trusting full 30-layer generation).
pub fn runCpuLayer(
    pool: *CpuPool,
    w: *const l0.LayerWeights,
    layout: *const LayerLayout,
    x_in: []const f32,
    k_cache: []f32,
    v_cache: []f32,
    pos: u32,
    out: []f32,
    top_idx_out: *[MoEConfig.top_k_experts]u32,
    top_w_out: *[MoEConfig.top_k_experts]f32,
    gpa: std.mem.Allocator,
) !void {
    const emb = MoEConfig.embed_dim;
    const s_mlp = MoEConfig.standard_mlp_dim;
    const e_mlp = MoEConfig.expert_mlp_dim;
    if (x_in.len != emb or out.len != emb) return error.InvalidBufferLength;
    if (pos == std.math.maxInt(u32)) return error.PosOutOfBounds;
    const required_kv = (@as(usize, pos) + 1) * layout.kv_dim;
    if (k_cache.len < required_kv or v_cache.len < required_kv) return error.PosOutOfBounds;

    const norm_x = try gpa.alloc(f32, emb);
    defer gpa.free(norm_x);
    const scaled_norm_x = try gpa.alloc(f32, emb);
    defer gpa.free(scaled_norm_x);
    const q = try gpa.alloc(f32, layout.q_dim);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, layout.kv_dim);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, layout.kv_dim);
    defer gpa.free(v);
    const scores = try gpa.alloc(f32, pos + 1);
    defer gpa.free(scores);
    const attn_out = try gpa.alloc(f32, layout.q_dim);
    defer gpa.free(attn_out);
    const proj_out = try gpa.alloc(f32, emb);
    defer gpa.free(proj_out);
    const local_x = try gpa.alloc(f32, emb);
    defer gpa.free(local_x);
    const sh1 = try gpa.alloc(f32, s_mlp);
    defer gpa.free(sh1);
    const sh2 = try gpa.alloc(f32, s_mlp);
    defer gpa.free(sh2);
    const sact = try gpa.alloc(f32, s_mlp);
    defer gpa.free(sact);
    const smlp_out = try gpa.alloc(f32, emb);
    defer gpa.free(smlp_out);
    const sh1_norm = try gpa.alloc(f32, emb);
    defer gpa.free(sh1_norm);
    const r_logits = try gpa.alloc(f32, MoEConfig.num_experts);
    defer gpa.free(r_logits);
    const r_probs = try gpa.alloc(f32, MoEConfig.num_experts);
    defer gpa.free(r_probs);
    const moe_in = try gpa.alloc(f32, emb);
    defer gpa.free(moe_in);
    const exp_gu = try gpa.alloc(f32, e_mlp * 2);
    defer gpa.free(exp_gu);
    const exp_act = try gpa.alloc(f32, e_mlp);
    defer gpa.free(exp_act);
    const exp_down = try gpa.alloc(f32, emb);
    defer gpa.free(exp_down);
    const moe_out = try gpa.alloc(f32, emb);
    defer gpa.free(moe_out);
    const moe_out_norm = try gpa.alloc(f32, emb);
    defer gpa.free(moe_out_norm);
    const comb = try gpa.alloc(f32, emb);
    defer gpa.free(comb);
    const ffn_out = try gpa.alloc(f32, emb);
    defer gpa.free(ffn_out);

    l0.cpuRmsNorm(x_in, w.hostF32(layout.input_layernorm, emb), norm_x, MoEConfig.rms_norm_eps, 1.0);
    l0.cpuQ4GemvParallel(pool, w.hostU32(layout.wq_packed, @as(usize, layout.q_dim) * (emb / 8)).ptr, w.hostF32(layout.wq_scales, @as(usize, layout.q_dim) * (emb / 32)).ptr, norm_x, q, layout.q_dim, emb);
    l0.cpuQ4GemvParallel(pool, w.hostU32(layout.wk_packed, @as(usize, layout.kv_dim) * (emb / 8)).ptr, w.hostF32(layout.wk_scales, @as(usize, layout.kv_dim) * (emb / 32)).ptr, norm_x, k, layout.kv_dim, emb);
    if (layout.is_global) {
        @memcpy(v, k);
    } else {
        l0.cpuQ4GemvParallel(pool, w.hostU32(layout.wv_packed, @as(usize, layout.kv_dim) * (emb / 8)).ptr, w.hostF32(layout.wv_scales, @as(usize, layout.kv_dim) * (emb / 32)).ptr, norm_x, v, layout.kv_dim, emb);
    }

    const qn_w = w.hostF32(layout.q_norm, layout.head_dim);
    const kn_w = w.hostF32(layout.k_norm, layout.head_dim);
    for (0..layout.heads) |h| {
        const s = q[h * layout.head_dim ..][0..layout.head_dim];
        l0.cpuRmsNorm(s, qn_w, s, MoEConfig.rms_norm_eps, 1.0);
    }
    for (0..layout.kv_heads) |h| {
        const ks = k[h * layout.head_dim ..][0..layout.head_dim];
        l0.cpuRmsNorm(ks, kn_w, ks, MoEConfig.rms_norm_eps, 1.0);
        const vs = v[h * layout.head_dim ..][0..layout.head_dim];
        l0.cpuRmsNorm(vs, null, vs, MoEConfig.rms_norm_eps, 1.0);
    }
    l0.cpuApplyRope(q, layout.heads, layout.head_dim, layout.rotary_pairs, pos, layout.rope_theta);
    l0.cpuApplyRope(k, layout.kv_heads, layout.head_dim, layout.rotary_pairs, pos, layout.rope_theta);

    const cache_off = @as(usize, pos) * layout.kv_dim;
    @memcpy(k_cache[cache_off .. cache_off + layout.kv_dim], k);
    @memcpy(v_cache[cache_off .. cache_off + layout.kv_dim], v);

    l0.cpuAttnDecode(q, k_cache, v_cache, attn_out, scores, layout.heads, layout.kv_heads, layout.head_dim, pos + 1, MoEConfig.attn_scale, MoEConfig.softmax_eps);

    l0.cpuQ4GemvParallel(pool, w.hostU32(layout.wo_packed, @as(usize, emb) * (layout.q_dim / 8)).ptr, w.hostF32(layout.wo_scales, @as(usize, emb) * (layout.q_dim / 32)).ptr, attn_out, proj_out, emb, layout.q_dim);
    l0.cpuRmsNorm(proj_out, w.hostF32(layout.post_attention_layernorm, emb), proj_out, MoEConfig.rms_norm_eps, 1.0);
    for (0..emb) |i| local_x[i] = x_in[i] + proj_out[i];

    // Shared MLP
    l0.cpuRmsNorm(local_x, w.hostF32(layout.pre_feedforward_layernorm, emb), norm_x, MoEConfig.rms_norm_eps, 1.0);
    l0.cpuQ4GemvParallel(pool, w.hostU32(layout.w_gate_packed, @as(usize, s_mlp) * (emb / 8)).ptr, w.hostF32(layout.w_gate_scales, @as(usize, s_mlp) * (emb / 32)).ptr, norm_x, sh1, s_mlp, emb);
    l0.cpuQ4GemvParallel(pool, w.hostU32(layout.w_up_packed, @as(usize, s_mlp) * (emb / 8)).ptr, w.hostF32(layout.w_up_scales, @as(usize, s_mlp) * (emb / 32)).ptr, norm_x, sh2, s_mlp, emb);
    l0.cpuQuickGeGlu(sh1, sh2, sact);
    l0.cpuQ4GemvParallel(pool, w.hostU32(layout.w_down_packed, @as(usize, emb) * (s_mlp / 8)).ptr, w.hostF32(layout.w_down_scales, @as(usize, emb) * (s_mlp / 32)).ptr, sact, smlp_out, emb, s_mlp);
    l0.cpuRmsNorm(smlp_out, w.hostF32(layout.post_feedforward_layernorm_1, emb), sh1_norm, MoEConfig.rms_norm_eps, 1.0);

    // Router + Experts
    const r_scale_factor: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(emb)));
    l0.cpuRmsNorm(local_x, null, norm_x, MoEConfig.rms_norm_eps, r_scale_factor);
    const rs = w.hostF32(layout.router_scale, emb);
    for (0..emb) |j| scaled_norm_x[j] = norm_x[j] * rs[j];
    l0.cpuQ4GemvParallel(pool, w.hostU32(layout.w_router_packed, @as(usize, MoEConfig.num_experts) * (emb / 8)).ptr, w.hostF32(layout.w_router_scales, @as(usize, MoEConfig.num_experts) * (emb / 32)).ptr, scaled_norm_x, r_logits, MoEConfig.num_experts, emb);
    l0.cpuRouterTopK(r_logits, w.hostF32(layout.router_per_expert_scale, MoEConfig.num_experts), r_probs, top_idx_out, top_w_out, MoEConfig.router_prune_thresh, MoEConfig.softmax_eps);

    l0.cpuRmsNorm(local_x, w.hostF32(layout.pre_feedforward_layernorm_2, emb), moe_in, MoEConfig.rms_norm_eps, 1.0);
    const gu_w_per_exp = @as(usize, e_mlp * 2) * (emb / 8);
    const gu_s_per_exp = @as(usize, e_mlp * 2) * (emb / 32);
    const d_w_per_exp = @as(usize, emb) * (e_mlp / 8);
    const d_s_per_exp = @as(usize, emb) * (e_mlp / 32);
    const all_gu_w = w.hostU32(layout.experts_gate_up_packed, @as(usize, MoEConfig.num_experts) * gu_w_per_exp);
    const all_gu_s = w.hostF32(layout.experts_gate_up_scales, @as(usize, MoEConfig.num_experts) * gu_s_per_exp);
    const all_d_w = w.hostU32(layout.experts_down_packed, @as(usize, MoEConfig.num_experts) * d_w_per_exp);
    const all_d_s = w.hostF32(layout.experts_down_scales, @as(usize, MoEConfig.num_experts) * d_s_per_exp);

    @memset(moe_out, 0.0);
    for (0..MoEConfig.top_k_experts) |slot| {
        const w_e = top_w_out[slot];
        if (w_e == 0.0) continue;
        const e: usize = top_idx_out[slot];
        l0.cpuQ4GemvParallel(pool, all_gu_w.ptr + e * gu_w_per_exp, all_gu_s.ptr + e * gu_s_per_exp, moe_in, exp_gu, e_mlp * 2, emb);
        l0.cpuQuickGeGlu(exp_gu[0..e_mlp], exp_gu[e_mlp..], exp_act);
        l0.cpuQ4GemvParallel(pool, all_d_w.ptr + e * d_w_per_exp, all_d_s.ptr + e * d_s_per_exp, exp_act, exp_down, emb, e_mlp);
        for (0..emb) |j| moe_out[j] += exp_down[j] * w_e;
    }
    l0.cpuRmsNorm(moe_out, w.hostF32(layout.post_feedforward_layernorm_2, emb), moe_out_norm, MoEConfig.rms_norm_eps, 1.0);

    for (0..emb) |i| comb[i] = sh1_norm[i] + moe_out_norm[i];
    l0.cpuRmsNorm(comb, w.hostF32(layout.post_feedforward_layernorm, emb), ffn_out, MoEConfig.rms_norm_eps, 1.0);
    const layer_scalar = w.hostF32(layout.layer_scalar, 1)[0];
    for (0..emb) |i| out[i] = (local_x[i] + ffn_out[i]) * layer_scalar;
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
        // Replace UTF-8 LOWER ONE EIGHTH BLOCK `▁` (E2 96 81) with ASCII space.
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

/// Returns the index and value of the maximum finite element in `logits`.
/// Matches `model_speculative_moe.mojo` greedy decoding (softcap is strictly monotone).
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

fn verifyLayer5Parity(
    gpa: std.mem.Allocator,
    dev: *Device,
    pool: *CpuPool,
    pipes: *const GpuPipelines,
    model: *const FullModel,
    act: *FullActivations,
) !void {
    const l5 = LayerLayout.forLayer(5);
    std.debug.assert(l5.is_global and l5.head_dim == 512 and l5.kv_heads == 2 and l5.rotary_pairs == 64);

    const x_in = try gpa.alloc(f32, MoEConfig.embed_dim);
    defer gpa.free(x_in);
    const cpu_out = try gpa.alloc(f32, MoEConfig.embed_dim);
    defer gpa.free(cpu_out);
    const cpu_k = try gpa.alloc(f32, 4 * l5.kv_dim);
    defer gpa.free(cpu_k);
    const cpu_v = try gpa.alloc(f32, 4 * l5.kv_dim);
    defer gpa.free(cpu_v);
    @memset(cpu_k, 0.0);
    @memset(cpu_v, 0.0);
    act.zeroKvCaches();

    const check_toks = [_]u32{ 2, 105, 2364, 107 };
    var cpu_top_idx: [MoEConfig.top_k_experts]u32 = undefined;
    var cpu_top_w: [MoEConfig.top_k_experts]f32 = undefined;

    std.debug.print("\n[Layer 5 Global Parity Check: heads=16 kv_heads=2 head_dim=512 rotary_pairs=64 wv=shared_k]\n", .{});
    for (check_toks, 0..) |tok, pos_u| {
        const pos: u32 = @intCast(pos_u);
        try model.reconstructEmbedding(tok, x_in);
        @memcpy(act.state_a.host, x_in);

        try runCpuLayer(pool, &model.layers[5], l5, x_in, cpu_k, cpu_v, pos, cpu_out, &cpu_top_idx, &cpu_top_w, gpa);

        var cmd = try dev.beginCmd();
        errdefer cmd.deinit(dev);
        try cmd.barrier(.all);
        try recordLayer(&cmd, pipes, &model.layers[5], l5, act, 5, act.state_a.ptr, act.state_b.ptr, pos);
        try cmd.barrier(.compute_to_host);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));

        if (pos == 0 or pos == 3) {
            const p_stats = l0.computeParity(act.state_b.host, cpu_out);
            const kv_off = pos_u * l5.kv_dim;
            const k_stats = l0.computeParity(act.k_caches[5].host[kv_off .. kv_off + l5.kv_dim], cpu_k[kv_off .. kv_off + l5.kv_dim]);
            const v_stats = l0.computeParity(act.v_caches[5].host[kv_off .. kv_off + l5.kv_dim], cpu_v[kv_off .. kv_off + l5.kv_dim]);
            const top_match = std.mem.eql(u32, &cpu_top_idx, act.top_idx.host);
            std.debug.print("  L5 pos={d} tok={d:4} | max_err={e:.2} cos={d:.8} | K_err={e:.2} V_err={e:.2} | top8_match={} ({d}/8 active)\n", .{
                pos,
                tok,
                p_stats.max_abs_err,
                p_stats.cos_sim,
                k_stats.max_abs_err,
                v_stats.max_abs_err,
                top_match,
                l0.countActiveExperts(act.top_weights.host),
            });
            if (p_stats.cos_sim < 0.99999 or p_stats.max_abs_err >= 1e-4 or !top_match) {
                return error.Layer5ParityFailed;
            }
        }
    }
    act.zeroKvCaches();
}

pub fn main(init: std.process.Init) !void {
    if (builtin.os.tag != .linux) return error.UnsupportedOs;
    const gpa = init.gpa;
    const io = init.io;

    // `--host-import` is opt-in because on Linux amdgpu RADV every live BDA USERPTR
    // buffer adds ~8.8 ms/GiB of CS validation overhead per vkQueueSubmit.
    var use_host_import = false;
    var args = init.minimal.args.iterate();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--host-import")) {
            use_host_import = true;
        } else if (std.mem.eql(u8, arg, "--no-host-import")) {
            use_host_import = false;
        } else {
            std.debug.print("unknown flag: {s} (supported: --host-import, --no-host-import)\n", .{arg});
            return error.InvalidArgument;
        }
    }

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();
    const info = dev.deviceInfo();

    std.debug.print("=========================================================================\n", .{});
    std.debug.print("  Gemma-4 26B-A4B MoE — Full 30-Layer Live GPU Inference (Zero-LLVM)\n", .{});
    std.debug.print("  Device: {s} (Vulkan {d}.{d}.{d}, host_import={} align={d}, mode={s})\n", .{
        info.name(),
        info.api_version >> 22,
        (info.api_version >> 12) & 0x3ff,
        info.api_version & 0xfff,
        info.has_external_memory_host,
        info.min_host_import_align,
        if (use_host_import) "host-import" else "wc-alloc",
    });
    std.debug.print("=========================================================================\n", .{});

    var pipes = try GpuPipelines.compileAndCreate(gpa, io, &dev, l0.default_kernel_dir, l0.default_spv_out_dir, null);
    defer pipes.deinit(&dev);

    std.debug.print("\n[Loading tokenizer.json vocab decoder...]\n", .{});
    var vocab = try VocabDecoder.load(gpa, io, default_tokenizer_path);
    defer vocab.deinit();

    std.debug.print("[Loading full 30-layer weights + 440 MiB tied LM head + final norm...]\n", .{});
    const t_load0 = l0.nowNs();
    var model = try FullModel.load(&dev, io, default_weights_path, default_embed_path, default_final_norm_path, use_host_import, true);
    defer model.deinit(&dev);
    const load_s = @as(f64, @floatFromInt(l0.nowNs() - t_load0)) / 1_000_000_000.0;
    const total_model_gib: f64 =
        @as(f64, @floatFromInt(15_311_790_080 + EmbedLayout.total_bytes + MoEConfig.embed_dim * 4)) /
        (1024.0 * 1024.0 * 1024.0);
    std.debug.print("[Loaded {d:.2} GiB zero-copy UMA in {d:.2} s (host-import={d}/30, fallback={d}/30)]\n", .{
        total_model_gib,
        load_s,
        model.imported_layers,
        model.fallback_layers,
    });

    var act = try FullActivations.init(&dev, default_max_seq_len);
    defer act.deinit(&dev);

    var pool: CpuPool = undefined;
    try pool.init(MoEConfig.max_cpu_threads);
    defer pool.deinit();

    // 1. Verify global Layer 5 (head_dim=512, kv_heads=2, shared K/V, partial RoPE 64) before full run.
    try verifyLayer5Parity(gpa, &dev, &pool, &pipes, &model, &act);

    // 2. Prefill prompt -> greedy decode 32 tokens live on AMD RADV.
    std.debug.print("\n[Prompt] \"{s}\" ({d} tokens)\n", .{ default_prompt_text, default_prompt_ids.len });
    act.zeroKvCaches();

    const t_prefill0 = l0.nowNs();
    for (default_prompt_ids, 0..) |tok, pos_u| {
        const pos: u32 = @intCast(pos_u);
        const is_last_prompt = (pos_u + 1 == default_prompt_ids.len);
        try model.reconstructEmbedding(tok, act.state_a.host);
        try runForwardAllLayers(&dev, &pipes, &model, &act, pos, is_last_prompt);
    }
    const prefill_ms = @as(f64, @floatFromInt(l0.nowNs() - t_prefill0)) / 1_000_000.0;
    const prefill_tps = (@as(f64, @floatFromInt(default_prompt_ids.len)) * 1000.0) / prefill_ms;

    var generated_text: std.ArrayList(u8) = .empty;
    defer generated_text.deinit(gpa);

    var next_tok = argmaxLogits(act.logits.host).token;
    var last_tok: u32 = default_prompt_ids[default_prompt_ids.len - 1];
    var decode_count: usize = 0;
    var decode_ns: u64 = 0;
    var pos: u32 = @intCast(default_prompt_ids.len);

    std.debug.print("[Generating up to {d} greedy tokens...]\n", .{default_gen_tokens});
    std.debug.print("Assistant > ", .{});

    var step_piece: std.ArrayList(u8) = .empty;
    defer step_piece.deinit(gpa);

    while (decode_count < default_gen_tokens and pos < default_max_seq_len) {
        if (next_tok == eos_token_id or next_tok == turn_end_token_id) {
            std.debug.print(" [STOP id={d}]", .{next_tok});
            break;
        }
        step_piece.clearRetainingCapacity();
        try vocab.decodeInto(next_tok, gpa, &step_piece);
        try generated_text.appendSlice(gpa, step_piece.items);
        std.debug.print("{s}", .{step_piece.items});

        const t0 = l0.nowNs();
        last_tok = next_tok;
        try model.reconstructEmbedding(last_tok, act.state_a.host);
        try runForwardAllLayers(&dev, &pipes, &model, &act, pos, true);
        next_tok = argmaxLogits(act.logits.host).token;
        decode_ns += l0.nowNs() - t0;

        decode_count += 1;
        pos += 1;
    }
    std.debug.print("\n", .{});

    // Separate timing breakdown for the final position: re-embed `last_tok` so
    // `state_a` holds the true token embedding instead of layer-29's output.
    var layers_only_ms: f64 = 0.0;
    var lm_head_only_ms: f64 = 0.0;
    if (pos > 0 and pos <= default_max_seq_len) {
        const bd_pos = pos - 1;
        try model.reconstructEmbedding(last_tok, act.state_a.host);
        const tl0 = l0.nowNs();
        try runForwardAllLayers(&dev, &pipes, &model, &act, bd_pos, false);
        layers_only_ms = @as(f64, @floatFromInt(l0.nowNs() - tl0)) / 1_000_000.0;

        const th0 = l0.nowNs();
        var lm_cmd = try dev.beginCmd();
        errdefer lm_cmd.deinit(&dev);
        try lm_cmd.barrier(.compute_to_compute);
        try lm_cmd.dispatch(pipes.rmsnorm, DispatchDims.linear(1), l0.Gemma4RmsNormPush{
            .x_ptr = act.state_a.ptr,
            .w_ptr = model.final_norm_buf.devicePtr(),
            .out_ptr = act.final_norm_out.ptr,
            .n = MoEConfig.embed_dim,
            .eps = MoEConfig.rms_norm_eps,
            .has_weight = 1,
            .extra_scale = 1.0,
        });
        try lm_cmd.barrier(.compute_to_compute);
        try lm_cmd.dispatch(pipes.q4_gemv, DispatchDims.linear(l0.ceilDiv(MoEConfig.vocab_size, 8)), l0.Gemma4Q4GemvPush{
            .packed_ptr = model.embed_buf.devicePtr().cast(u32),
            .scales_ptr = model.embed_buf.devicePtr().offset(EmbedLayout.packed_bytes).cast(f32),
            .x_ptr = act.final_norm_out.ptr,
            .out_ptr = act.logits.ptr,
            .rows = MoEConfig.vocab_size,
            .cols = MoEConfig.embed_dim,
        });
        try lm_cmd.barrier(.compute_to_host);
        try dev.endCmd(&lm_cmd);
        try dev.awaitTimeline(try dev.submit(&lm_cmd));
        lm_head_only_ms = @as(f64, @floatFromInt(l0.nowNs() - th0)) / 1_000_000.0;
    }

    const avg_decode_ms = if (decode_count > 0)
        (@as(f64, @floatFromInt(decode_ns)) / @as(f64, @floatFromInt(decode_count))) / 1_000_000.0
    else
        0.0;
    const decode_tps = if (avg_decode_ms > 0.0) 1000.0 / avg_decode_ms else 0.0;

    std.debug.print("\n=========================================================================\n", .{});
    std.debug.print("  Load Time : {d:.2} s ({d:.2} GiB zero-copy UMA)\n", .{ load_s, total_model_gib });
    std.debug.print("  Prefill   : {d:.1} ms for {d} tokens ({d:.2} tok/s)\n", .{ prefill_ms, default_prompt_ids.len, prefill_tps });
    std.debug.print("  Decode    : {d} tokens | {d:.2} ms/token | {d:.2} tok/s\n", .{ decode_count, avg_decode_ms, decode_tps });
    std.debug.print("  Breakdown : 30-layer trunk={d:.2} ms | final_norm + 262k LM head={d:.2} ms\n", .{ layers_only_ms, lm_head_only_ms });
    std.debug.print("  Output    : {s}\n", .{generated_text.items});
    std.debug.print("=========================================================================\n", .{});
}
