//! Unit tests and live AMD Cezanne `gfx90c` hardware tests for Zest's bare-metal
//! `/dev/kfd` userspace compute runtime (`std.zest.gpu.kfd`).
//!
//! Runs with zero ROCm, zero HIP, zero C headers, and zero link-time libraries.
//! Hardware tests skip cleanly when `/dev/kfd` is unavailable (e.g. non-Linux
//! hosts or machines without AMD KFD permissions).

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const testing = std.testing;

const gpu = std.zest.gpu;
const kfd = gpu.kfd;

const hsaco_path: [:0]const u8 = "/home/phil/scratch/zest-work/kfd/saxpy.hsaco";
const weights_path: [:0]const u8 = "/home/phil/git/llm-mojo/gemma4_moe_weights_q4.bin";

/// Kernarg layout matching `saxpy` in `/home/phil/scratch/zest-work/kfd/saxpy.s`.
const SaxpyKernargs = extern struct {
    x_ptr: u64,
    y_ptr: u64,
    a: f32,
    n: u32,
};

comptime {
    std.debug.assert(@sizeOf(SaxpyKernargs) == 24);
    std.debug.assert(@offsetOf(SaxpyKernargs, "x_ptr") == 0);
    std.debug.assert(@offsetOf(SaxpyKernargs, "y_ptr") == 8);
    std.debug.assert(@offsetOf(SaxpyKernargs, "a") == 16);
    std.debug.assert(@offsetOf(SaxpyKernargs, "n") == 20);
}

/// Reads an entire small file into an allocator-owned slice using raw Linux syscalls
/// so tests run with zero libc dependency.
fn readFileAlloc(allocator: std.mem.Allocator, path: [:0]const u8, max_bytes: usize) ![]u8 {
    const fd_rc = linux.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return error.FileNotFound;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    var chunk: [16 * 1024]u8 = undefined;
    while (true) {
        const n_rc = linux.read(fd, &chunk, chunk.len);
        const err = linux.errno(n_rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return error.ReadFailed;
        if (n_rc == 0) break;
        if (buf.items.len + n_rc > max_bytes) return error.FileTooBig;
        try buf.appendSlice(allocator, chunk[0..n_rc]);
    }
    return buf.toOwnedSlice(allocator);
}

/// Returns monotonic wall time in nanoseconds via Linux `clock_gettime`.
fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    const rc = linux.clock_gettime(.MONOTONIC, &ts);
    if (linux.errno(rc) != .SUCCESS) return 0;
    const sec: u64 = @intCast(@max(ts.sec, 0));
    const nsec: u64 = @intCast(@max(ts.nsec, 0));
    return sec * 1_000_000_000 + nsec;
}

/// Allocates page-aligned anonymous cached system RAM directly via `mmap`
/// (avoiding libc malloc/free thresholds).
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

/// Releases anonymous pages allocated by `mmapHostPages`.
fn munmapHostPages(slice: []align(4096) u8) void {
    _ = linux.munmap(slice.ptr, slice.len);
}

/// Checks whether `/dev/kfd` is accessible on this host (topology discovery
/// selects the matching `/dev/dri/renderD<minor>` node dynamically).
fn kfdAvailable() bool {
    if (builtin.target.os.tag != .linux) return false;
    const rc = linux.open("/dev/kfd", .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return false;
    _ = linux.close(@intCast(rc));
    return true;
}

/// Builds a synthetic valid minimal ELF64 `.hsaco` (64-byte header + 2 `PT_LOAD`
/// segments + 4 section headers `[NULL, .rodata, .text, .strtab, .symtab]`) so
/// pure unit tests can mutate individual fields to test every parser guard.
///
/// Layout:
/// - `0x000..0x040`: ELF64 header
/// - `0x040..0x0B0`: 2 program headers (112 B)
///   - PH0: `PT_LOAD` R  `offset=0x100 vaddr=0x000 filesz=64  memsz=64` (`.kd`)
///   - PH1: `PT_LOAD` RX `offset=0x140 vaddr=0x100 filesz=16  memsz=16` (`.text`)
/// - `0x100..0x140`: 64-byte `.kd` descriptor (`entry_byte_offset = 0x100`)
/// - `0x140..0x150`: fake 16-byte `.text`
/// - `0x150..0x160`: `.strtab` = `"\x00foo.kd\x00"`
/// - `0x160..0x190`: `.symtab` = 2 entries (NULL + `foo.kd` `STT_OBJECT` shndx=1 value=0 size=64)
/// - `0x190..0x2D0`: 5 section headers (320 B):
///   - 0: SHT_NULL
///   - 1: .rodata (`SHT_PROGBITS = 1`)
///   - 2: .text   (`SHT_PROGBITS = 1`)
///   - 3: .strtab (`SHT_STRTAB = 3`)
///   - 4: .symtab (`SHT_SYMTAB = 2`, `sh_link = 3`)
fn buildSyntheticHsaco() [0x2D0]u8 {
    var img: [0x2D0]u8 = @splat(0);
    // ELF64 header
    img[0] = 0x7F;
    img[1] = 'E';
    img[2] = 'L';
    img[3] = 'F';
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB
    img[6] = 1; // EV_CURRENT
    std.mem.writeInt(u16, img[16..18], 3, .little); // ET_DYN
    std.mem.writeInt(u16, img[18..20], 224, .little); // EM_AMDGPU
    std.mem.writeInt(u64, img[32..40], 0x40, .little); // e_phoff
    std.mem.writeInt(u64, img[40..48], 0x190, .little); // e_shoff
    std.mem.writeInt(u16, img[54..56], 56, .little); // e_phentsize
    std.mem.writeInt(u16, img[56..58], 2, .little); // e_phnum
    std.mem.writeInt(u16, img[58..60], 64, .little); // e_shentsize
    std.mem.writeInt(u16, img[60..62], 5, .little); // e_shnum

    // PH0: PT_LOAD R (holds .kd at vaddr 0x000, file offset 0x100)
    std.mem.writeInt(u32, img[0x40..0x44], 1, .little); // PT_LOAD
    std.mem.writeInt(u32, img[0x44..0x48], 4, .little); // PF_R
    std.mem.writeInt(u64, img[0x48..0x50], 0x100, .little); // p_offset
    std.mem.writeInt(u64, img[0x50..0x58], 0x000, .little); // p_vaddr
    std.mem.writeInt(u64, img[0x60..0x68], 64, .little); // p_filesz
    std.mem.writeInt(u64, img[0x68..0x70], 64, .little); // p_memsz

    // PH1: PT_LOAD RX (holds code at vaddr 0x100, file offset 0x140)
    std.mem.writeInt(u32, img[0x78..0x7C], 1, .little); // PT_LOAD
    std.mem.writeInt(u32, img[0x7C..0x80], 5, .little); // PF_R | PF_X
    std.mem.writeInt(u64, img[0x80..0x88], 0x140, .little); // p_offset
    std.mem.writeInt(u64, img[0x88..0x90], 0x100, .little); // p_vaddr
    std.mem.writeInt(u64, img[0x98..0xA0], 16, .little); // p_filesz
    std.mem.writeInt(u64, img[0xA0..0xA8], 16, .little); // p_memsz

    // .kd descriptor at 0x100
    std.mem.writeInt(u32, img[0x100..0x104], 128, .little); // group_segment_size
    std.mem.writeInt(u32, img[0x104..0x108], 0, .little); // private_segment_size
    std.mem.writeInt(u32, img[0x108..0x10C], 24, .little); // kernarg_size
    std.mem.writeInt(i64, img[0x110..0x118], 0x100, .little); // entry_byte_offset -> vaddr 0x100

    // .strtab at 0x150: "\x00foo.kd\x00"
    @memcpy(img[0x151..0x158], "foo.kd\x00");

    // .symtab entry 1 at 0x160 + 24 = 0x178
    std.mem.writeInt(u32, img[0x178..0x17C], 1, .little); // st_name = "foo.kd"
    img[0x17C] = 0x11; // STB_GLOBAL | STT_OBJECT
    std.mem.writeInt(u16, img[0x17E..0x180], 1, .little); // st_shndx = 1 (.rodata)
    std.mem.writeInt(u64, img[0x180..0x188], 0, .little); // st_value = 0x000
    std.mem.writeInt(u64, img[0x188..0x190], 64, .little); // st_size = 64

    // SH1 (.rodata) at 0x190 + 64 = 0x1D0
    std.mem.writeInt(u32, img[0x1D4..0x1D8], 1, .little); // SHT_PROGBITS
    // SH2 (.text) at 0x210
    std.mem.writeInt(u32, img[0x214..0x218], 1, .little); // SHT_PROGBITS
    // SH3 (.strtab) at 0x250
    std.mem.writeInt(u32, img[0x254..0x258], 3, .little); // SHT_STRTAB
    std.mem.writeInt(u64, img[0x268..0x270], 0x150, .little); // sh_offset
    std.mem.writeInt(u64, img[0x270..0x278], 16, .little); // sh_size
    // SH4 (.symtab) at 0x290
    std.mem.writeInt(u32, img[0x294..0x298], 2, .little); // SHT_SYMTAB
    std.mem.writeInt(u64, img[0x2A8..0x2B0], 0x160, .little); // sh_offset
    std.mem.writeInt(u64, img[0x2B0..0x2B8], 48, .little); // sh_size (2 entries)
    std.mem.writeInt(u32, img[0x2B8..0x2BC], 3, .little); // sh_link = SH3 (.strtab)
    std.mem.writeInt(u64, img[0x2C8..0x2D0], 24, .little); // sh_entsize

    return img;
}

test "kfd: topology parser, gfxTargetName, and alignUp4096" {
    const sample_props =
        \\cpu_cores_count 0
        \\not_a_pair
        \\simd_count not_an_int
        \\device_id 99999999999999999999
        \\simd_count 32
        \\cu_per_simd_array 8
        \\simd_per_cu 4
        \\array_count 1
        \\simd_arrays_per_engine 1
        \\max_waves_per_simd 10
        \\lds_size_in_kb 64
        \\wave_front_size 64
        \\gfx_target_version 90012
        \\vendor_id 4098
        \\device_id 5688
        \\drm_render_minor 128
        \\cwsr_size 2789376
        \\ctl_stack_size 4096
        \\max_engine_clk_fcompute 2000
        \\
    ;
    var topo: kfd.TopologyInfo = .{ .gpu_id = 63405, .node_id = 1 };
    kfd.parseTopologyProperties(sample_props, &topo);
    try testing.expectEqual(@as(u32, 32), topo.simd_count);
    try testing.expectEqual(@as(u32, 8), topo.cuCount());
    try testing.expectEqual(@as(u32, 5688), topo.device_id);
    try testing.expectEqual(@as(u32, 90012), topo.gfx_target_version);
    try testing.expectEqual(@as(u32, 128), topo.drm_render_minor);
    try testing.expectEqual(@as(u32, 2789376), topo.cwsr_size);
    try testing.expectEqual(@as(u32, 4096), topo.ctl_stack_size);
    try testing.expectEqual(@as(u32, 64), topo.wave_front_size);
    try testing.expectEqual(@as(u32, 64), topo.lds_size_in_kb);

    // Fallback `cuCount()` when `simd_per_cu == 0`.
    const fallback_topo: kfd.TopologyInfo = .{ .simd_count = 64, .simd_per_cu = 0, .array_count = 2, .cu_per_simd_array = 10 };
    try testing.expectEqual(@as(u32, 20), fallback_topo.cuCount());

    // `gfxTargetName` across AMD GPU generations.
    var gfx_buf: [16]u8 = undefined;
    const cases = [_]struct { ver: u32, want: []const u8 }{
        .{ .ver = 90012, .want = "gfx90c" },
        .{ .ver = 90010, .want = "gfx90a" },
        .{ .ver = 90402, .want = "gfx942" },
        .{ .ver = 100300, .want = "gfx1030" },
        .{ .ver = 110000, .want = "gfx1100" },
    };
    for (cases) |c| {
        const t: kfd.TopologyInfo = .{ .gfx_target_version = c.ver };
        try testing.expectEqualStrings(c.want, t.gfxTargetName(&gfx_buf));
    }

    // `alignUp4096` normal rounding and overflow rejection.
    try testing.expectEqual(@as(usize, 0), try kfd.alignUp4096(0));
    try testing.expectEqual(@as(usize, 4096), try kfd.alignUp4096(1));
    try testing.expectEqual(@as(usize, 4096), try kfd.alignUp4096(4096));
    try testing.expectEqual(@as(usize, 8192), try kfd.alignUp4096(4097));
    try testing.expectError(error.OutOfMemory, kfd.alignUp4096(std.math.maxInt(usize)));
}

test "kfd: ELF64 header and parseHsaco adversarial bounds rejection" {
    const valid = buildSyntheticHsaco();
    {
        var parsed = try kfd.parseHsaco(testing.allocator, &valid);
        defer parsed.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 1), parsed.kernels.len);
        const k = parsed.kernels[0].kernel;
        try testing.expectEqual(@as(u32, 128), k.group_segment_size);
        try testing.expectEqual(@as(u32, 24), k.kernarg_size);
        try testing.expectEqual(@as(i64, 0x100), k.entry_byte_offset);
    }

    // Header validation guards.
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&.{}));
    var bad_hdr = valid;
    bad_hdr[0] = 0; // bad magic
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    bad_hdr = valid;
    bad_hdr[6] = 2; // EI_VERSION != 1
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    bad_hdr = valid;
    std.mem.writeInt(u16, bad_hdr[16..18], 2, .little); // ET_EXEC instead of ET_DYN
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    bad_hdr = valid;
    std.mem.writeInt(u16, bad_hdr[18..20], 62, .little); // x86_64 instead of EM_AMDGPU
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    bad_hdr = valid;
    std.mem.writeInt(u64, bad_hdr[32..40], 0, .little); // e_phoff == 0
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    bad_hdr = valid;
    std.mem.writeInt(u64, bad_hdr[32..40], 32, .little); // e_phoff < 64
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    bad_hdr = valid;
    std.mem.writeInt(u16, bad_hdr[56..58], 0, .little); // e_phnum == 0
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    bad_hdr = valid;
    std.mem.writeInt(u16, bad_hdr[54..56], 55, .little); // e_phentsize < 56
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    bad_hdr = valid;
    std.mem.writeInt(u64, bad_hdr[32..40], std.math.maxInt(u64) - 8, .little); // e_phoff overflow
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    bad_hdr = valid;
    std.mem.writeInt(u64, bad_hdr[40..48], 32, .little); // e_shoff < 64
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    bad_hdr = valid;
    std.mem.writeInt(u16, bad_hdr[58..60], 63, .little); // e_shentsize < 64
    try testing.expectError(error.InvalidHsaco, kfd.validateHsacoHeader(&bad_hdr));

    // Segment & symbol/descriptor guards inside parseHsaco.
    var bad = valid;
    std.mem.writeInt(u64, bad[0x88..0x90], 0x20, .little); // PH1 overlaps PH0 [0x00, 0x40)
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));

    bad = valid;
    std.mem.writeInt(u32, bad[0x254..0x258], 1, .little); // sh_link target is SHT_PROGBITS, not SHT_STRTAB
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));

    bad = valid;
    std.mem.writeInt(u16, bad[0x17E..0x180], 0xFFF1, .little); // SHN_ABS
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));

    bad = valid;
    std.mem.writeInt(u16, bad[0x17E..0x180], 99, .little); // out-of-range st_shndx
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));

    bad = valid;
    bad[0x17C] = 0x12; // STT_FUNC instead of STT_OBJECT
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));

    bad = valid;
    std.mem.writeInt(u64, bad[0x188..0x190], 32, .little); // st_size < 64
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));

    bad = valid;
    std.mem.writeInt(u64, bad[0x180..0x188], 0x20, .little); // unaligned .kd
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));

    bad = valid;
    std.mem.writeInt(u64, bad[0x180..0x188], 0x80, .little); // .kd inside inter-segment zero padding
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));

    bad = valid;
    std.mem.writeInt(u32, bad[0x7C..0x80], 4, .little); // code segment missing PF_X
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));

    bad = valid;
    std.mem.writeInt(i64, bad[0x110..0x118], 0x102, .little); // misaligned code entry offset
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));

    bad = valid;
    std.mem.writeInt(i64, bad[0x110..0x118], 0x200, .little); // code entry past initialized PT_LOAD
    try testing.expectError(error.InvalidHsaco, kfd.parseHsaco(testing.allocator, &bad));
}

test "kfd: live AMD KFD full suite (topology, hardening, USERPTR Layer 0, SAXPY, batch, wraparound)" {
    if (!kfdAvailable()) return error.SkipZigTest;

    // On Linux amdkfd, `kfd_process` persists per `mm_struct` until process exit,
    // so a second `AMDKFD_IOC_ACQUIRE_VM` in the same process fails. Run all live
    // hardware checks against one `KfdDevice` owned by `testing.allocator` so
    // leak detection validates the full init -> work -> deinit lifecycle.
    var dev = try kfd.KfdDevice.init(testing.allocator);
    var dev_deinited = false;
    defer if (!dev_deinited) dev.deinit();

    // --- 1. Topology discovery & input guards ---
    var gfx_buf: [16]u8 = undefined;
    const target_name = dev.topology.gfxTargetName(&gfx_buf);
    std.debug.print(
        "\n[LIVE KFD] node={d} gpu_id={d} target={s} ({d}) CUs={d} SIMDs={d} wave={d} LDS={d}KB renderD{d} clk={d}MHz queue_id={d}\n",
        .{
            dev.topology.node_id,
            dev.topology.gpu_id,
            target_name,
            dev.topology.gfx_target_version,
            dev.topology.cuCount(),
            dev.topology.simd_count,
            dev.topology.wave_front_size,
            dev.topology.lds_size_in_kb,
            dev.topology.drm_render_minor,
            dev.topology.max_engine_clk_fcompute,
            dev.queue_id,
        },
    );

    try testing.expect(dev.topology.gpu_id > 0);
    try testing.expect(dev.topology.simd_count > 0);
    try testing.expect(dev.topology.cuCount() > 0);
    try testing.expect(dev.topology.gfx_target_version > 0);
    try testing.expect(std.mem.startsWith(u8, target_name, "gfx"));
    try testing.expect(dev.has_queue);

    var unaligned_stack: [4096 + 8]u8 align(4096) = undefined;
    try testing.expectError(error.UnalignedBuffer, dev.registerUserPtr(unaligned_stack[1..4097]));
    try testing.expectError(error.UnalignedBuffer, dev.registerUserPtr(unaligned_stack[0..100]));
    try testing.expectError(error.InvalidSize, dev.registerUserPtr(&.{}));
    try testing.expectError(error.InvalidSize, dev.allocGtt(0));

    // Verify `allocGtt` rounds non-page-multiple sizes up to 4096 with matching CPU/GPU VA,
    // and double-`freeBuffer` on a copied handle is a safe no-op.
    var small_gtt = try dev.allocGtt(100);
    const small_gtt_copy = small_gtt;
    try testing.expectEqual(@as(usize, 4096), small_gtt.byte_size);
    try testing.expectEqual(small_gtt.va_addr, small_gtt.cpu_addr);
    dev.freeBuffer(&small_gtt);
    var copy_mut = small_gtt_copy;
    dev.freeBuffer(&copy_mut);

    // --- 2. Zero-copy USERPTR cached UMA Layer 0 load benchmark (485.32 MiB) ---
    {
        const fd_rc = linux.open(weights_path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(fd_rc) == .SUCCESS) {
            const fd: linux.fd_t = @intCast(fd_rc);
            defer _ = linux.close(fd);

            const layer0_bytes: usize = 508_895_232;
            const host_pages = try mmapHostPages(layer0_bytes);
            defer munmapHostPages(host_pages);

            const t_read_start = nowNs();
            var total_read: usize = 0;
            while (total_read < layer0_bytes) {
                const dst = host_pages[total_read..];
                const r = linux.read(fd, dst.ptr, @min(dst.len, 16 * 1024 * 1024));
                const err = linux.errno(r);
                if (err == .INTR) continue;
                if (err != .SUCCESS or r == 0) return error.ReadFailed;
                total_read += r;
            }
            const t_read_end = nowNs();

            const t_reg_start = nowNs();
            var gpu_buf = try dev.registerUserPtr(host_pages);
            const t_reg_end = nowNs();
            defer dev.freeBuffer(&gpu_buf);

            try testing.expectEqual(@intFromPtr(host_pages.ptr), @as(usize, @intCast(gpu_buf.va_addr)));
            try testing.expectEqual(layer0_bytes, gpu_buf.byte_size);
            try testing.expect(gpu_buf.is_userptr);

            const read_ms = @as(f64, @floatFromInt(t_read_end - t_read_start)) / 1.0e6;
            const reg_ms = @as(f64, @floatFromInt(t_reg_end - t_reg_start)) / 1.0e6;
            const total_ms = @as(f64, @floatFromInt(t_reg_end - t_read_start)) / 1.0e6;
            const mib = @as(f64, @floatFromInt(layer0_bytes)) / (1024.0 * 1024.0);
            const gb = @as(f64, @floatFromInt(layer0_bytes)) / 1.0e9;
            const read_gbs = gb / (read_ms / 1.0e3);
            const total_gbs = gb / (total_ms / 1.0e3);
            const est_14g_s = (14.69 / total_gbs);

            var sum: u64 = 0;
            var off: usize = 0;
            while (off < layer0_bytes) : (off += 4096) {
                sum +%= host_pages[off];
            }
            try testing.expect(sum != 0);

            std.debug.print(
                "[LIVE KFD USERPTR] Layer0 {d:.2} MiB: read={d:.2} ms ({d:.2} GB/s) + pin/map={d:.2} ms = {d:.2} ms total ({d:.2} GB/s, 14.69 GiB proj={d:.2} s vs Vulkan WC 51.68 s / 154-172 ms)\n",
                .{ mib, read_ms, read_gbs, reg_ms, total_ms, total_gbs, est_14g_s },
            );
        }
    }

    // --- 3. Load saxpy.hsaco + dispatch/signal hardening checks ---
    const hsaco_bytes = readFileAlloc(testing.allocator, hsaco_path, 4 * 1024 * 1024) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer testing.allocator.free(hsaco_bytes);

    var mod = try dev.loadHsaco(hsaco_bytes);
    var mod_deinited = false;
    defer if (!mod_deinited) mod.deinit(&dev);

    const noop_kern = try mod.getKernel("noop");
    const saxpy_kern = try mod.getKernel("saxpy");
    try testing.expectEqual(@as(u32, 0), saxpy_kern.group_segment_size);
    try testing.expectEqual(@as(u32, 0), saxpy_kern.private_segment_size);
    try testing.expectEqual(@as(u32, 24), saxpy_kern.kernarg_size);

    // Invalid dispatch requests must fail cleanly WITHOUT advancing `signal_cursor`.
    const cursor_before = dev.signal_cursor;
    const zero_kern: kfd.HsacoKernel = .{
        .kd_va_addr = 0,
        .kd_offset = 0,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .kernarg_size = 0,
        .entry_byte_offset = 0,
    };
    var priv_kern = noop_kern;
    priv_kern.private_segment_size = 16;
    var big_ka: [513]u8 = @splat(0);
    var short_ka: [16]u8 = @splat(0);

    try testing.expectError(error.InvalidKernel, dev.dispatch(zero_kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, &.{}, false));
    try testing.expectError(error.UnsupportedPrivateSegment, dev.dispatch(priv_kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, &.{}, false));
    try testing.expectError(error.InvalidDispatchDims, dev.dispatch(noop_kern, .{ 0, 1, 1 }, .{ 64, 1, 1 }, &.{}, false));
    try testing.expectError(error.InvalidDispatchDims, dev.dispatch(noop_kern, .{ 64, 1, 1 }, .{ 2048, 1, 1 }, &.{}, false));
    try testing.expectError(error.KernargTooLarge, dev.dispatch(noop_kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, &big_ka, false));
    try testing.expectError(error.InvalidKernargSize, dev.dispatch(saxpy_kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, &short_ka, false));
    try testing.expectEqual(cursor_before, dev.signal_cursor);

    // `submitAndWaitTimeout(..., 0)` succeeds on already-signaled and fails immediately on live signal.
    const test_sig = try dev.allocSignal();
    try testing.expectError(error.GpuTimeout, dev.submitAndWaitTimeout(test_sig, 0));
    test_sig.cpu_ptr.value = 0;
    try dev.submitAndWaitTimeout(test_sig, 0);

    // Verify `allocSignal()` refuses to overwrite live slots (`SignalPoolExhausted`).
    {
        var allocated: [kfd.ring_capacity]kfd.KfdSignal = undefined;
        for (0..kfd.ring_capacity) |i| {
            allocated[i] = try dev.allocSignal();
        }
        try testing.expectError(error.SignalPoolExhausted, dev.allocSignal());
        for (allocated) |s| {
            @atomicStore(i64, &s.cpu_ptr.value, 0, .release);
        }
    }

    // --- 4. Empty/tiny AQL doorbell round-trip + ring wraparound (>1024 dispatches) ---
    for (0..10) |_| {
        try dev.dispatchSync(noop_kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, &.{}, false);
    }
    const noop_iters: usize = 100;
    const t_noop_start = nowNs();
    for (0..noop_iters) |_| {
        try dev.dispatchSync(noop_kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, &.{}, false);
    }
    const t_noop_end = nowNs();
    const noop_us = @as(f64, @floatFromInt(t_noop_end - t_noop_start)) / (@as(f64, noop_iters) * 1.0e3);

    // Exercise full ring wraparound past `ring_capacity` (1024).
    for (0..kfd.ring_capacity + 64) |_| {
        try dev.dispatchSync(noop_kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, &.{}, false);
    }

    // --- 5. SAXPY N=1,048,576 over zero-copy USERPTR + GTT check ---
    const n: u32 = 1_048_576;
    const buf_bytes: usize = @as(usize, n) * @sizeOf(f32);
    const a_scalar: f32 = 2.75;
    const b_scalar: f32 = -1.5;

    const x_pages = try mmapHostPages(buf_bytes);
    defer munmapHostPages(x_pages);
    const y_pages = try mmapHostPages(buf_bytes);
    defer munmapHostPages(y_pages);
    const tmp_pages = try mmapHostPages(buf_bytes);
    defer munmapHostPages(tmp_pages);
    const z_pages = try mmapHostPages(buf_bytes);
    defer munmapHostPages(z_pages);

    const x_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(x_pages.ptr)))[0..n];
    const y_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(y_pages.ptr)))[0..n];
    const tmp_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(tmp_pages.ptr)))[0..n];
    const z_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(z_pages.ptr)))[0..n];
    const y_init = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(y_init);

    for (0..n) |i| {
        const fi: f32 = @floatFromInt(@as(i32, @intCast(i % 1024)) - 512);
        x_f32[i] = fi * 0.25 + 1.0;
        const yv: f32 = @as(f32, @floatFromInt(i % 251)) * 0.5;
        y_f32[i] = yv;
        y_init[i] = yv;
        tmp_f32[i] = 10.0;
        z_f32[i] = 2.0;
    }

    var x_gpu = try dev.registerUserPtr(x_pages);
    defer dev.freeBuffer(&x_gpu);
    var y_gpu = try dev.registerUserPtr(y_pages);
    defer dev.freeBuffer(&y_gpu);
    var tmp_gpu = try dev.registerUserPtr(tmp_pages);
    defer dev.freeBuffer(&tmp_gpu);
    var z_gpu = try dev.registerUserPtr(z_pages);
    defer dev.freeBuffer(&z_gpu);

    const args: SaxpyKernargs = .{
        .x_ptr = x_gpu.va_addr,
        .y_ptr = y_gpu.va_addr,
        .a = a_scalar,
        .n = n,
    };

    const t_saxpy_start = nowNs();
    try dev.dispatchSync(saxpy_kern, .{ n, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), false);
    const t_saxpy_end = nowNs();

    for (0..n) |i| {
        const exp: f32 = a_scalar * x_f32[i] + y_init[i];
        try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(y_f32[i])));
    }

    // Start from the result of the initial verification dispatch above (`1 + runs` total).
    var y_cpu_expected: f32 = a_scalar * x_f32[0] + y_init[0];
    const runs: usize = 10;
    const t_bench_start = nowNs();
    for (0..runs) |_| {
        try dev.dispatchSync(saxpy_kern, .{ n, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), false);
        y_cpu_expected = a_scalar * x_f32[0] + y_cpu_expected;
    }
    const t_bench_end = nowNs();
    try testing.expectEqual(@as(u32, @bitCast(y_cpu_expected)), @as(u32, @bitCast(y_f32[0])));

    const first_us = @as(f64, @floatFromInt(t_saxpy_end - t_saxpy_start)) / 1.0e3;
    const steady_us = @as(f64, @floatFromInt(t_bench_end - t_bench_start)) / (@as(f64, runs) * 1.0e3);
    const traffic_bytes = @as(f64, @floatFromInt(buf_bytes)) * 3.0;
    const gbs = (traffic_bytes / 1.0e9) / (steady_us / 1.0e6);

    std.debug.print(
        "[LIVE KFD SAXPY] N={d}: noop_aql_rt={d:.2} us | first={d:.2} us | steady={d:.2} us ({d:.2} GB/s effective) | wraparound=OK | bit-exact=OK\n",
        .{ n, noop_us, first_us, steady_us, gbs },
    );

    // GTT path check.
    var gtt_x = try dev.allocGtt(4096);
    defer dev.freeBuffer(&gtt_x);
    var gtt_y = try dev.allocGtt(4096);
    defer dev.freeBuffer(&gtt_y);
    const gx: []f32 = @as([*]f32, @ptrCast(@alignCast(gtt_x.hostSlice().ptr)))[0..1024];
    const gy: []f32 = @as([*]f32, @ptrCast(@alignCast(gtt_y.hostSlice().ptr)))[0..1024];
    for (0..1024) |i| {
        gx[i] = @floatFromInt(i);
        gy[i] = 10.0;
    }
    const gtt_args: SaxpyKernargs = .{
        .x_ptr = gtt_x.va_addr,
        .y_ptr = gtt_y.va_addr,
        .a = 3.0,
        .n = 1024,
    };
    try dev.dispatchSync(saxpy_kern, .{ 1024, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&gtt_args), false);
    for (0..1024) |i| {
        const exp: f32 = 3.0 * @as(f32, @floatFromInt(i)) + 10.0;
        try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(gy[i])));
    }

    // --- 6. Multi-packet AQL batching with AQL_HEADER_BARRIER in ONE doorbell ring ---
    const args1: SaxpyKernargs = .{
        .x_ptr = x_gpu.va_addr,
        .y_ptr = tmp_gpu.va_addr,
        .a = a_scalar,
        .n = n,
    };
    const args2: SaxpyKernargs = .{
        .x_ptr = tmp_gpu.va_addr,
        .y_ptr = z_gpu.va_addr,
        .a = b_scalar,
        .n = n,
    };

    const doorbells_before = dev.doorbell_count;
    try dev.enqueue(saxpy_kern, .{ n, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args1), false, null);
    const sig = try dev.allocSignal();
    try dev.enqueue(saxpy_kern, .{ n, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args2), true, sig);
    try testing.expectEqual(doorbells_before, dev.doorbell_count);

    const t0 = nowNs();
    try dev.submitAndWait(sig);
    const t1 = nowNs();

    try testing.expectEqual(doorbells_before + 1, dev.doorbell_count);
    for (0..n) |i| {
        const exp_tmp: f32 = a_scalar * x_f32[i] + 10.0;
        const exp_z: f32 = b_scalar * exp_tmp + 2.0;
        try testing.expectEqual(@as(u32, @bitCast(exp_tmp)), @as(u32, @bitCast(tmp_f32[i])));
        try testing.expectEqual(@as(u32, @bitCast(exp_z)), @as(u32, @bitCast(z_f32[i])));
    }

    const batch_us = @as(f64, @floatFromInt(t1 - t0)) / 1.0e3;
    std.debug.print(
        "[LIVE KFD BATCH] 2x chained SAXPY (N={d}, single doorbell, AQL_HEADER_BARRIER): {d:.2} us | bit-exact=OK\n",
        .{ n, batch_us },
    );

    // --- 6b. AGENT-scoped intra-GPU chain (SYSTEM acquire -> AGENT barrier -> SYSTEM release) ---
    for (0..n) |i| {
        tmp_f32[i] = 10.0;
        z_f32[i] = 2.0;
    }
    const sig_agent = try dev.allocSignal();
    try dev.enqueueScoped(saxpy_kern, .{ n, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args1), false, .system, .agent, null);
    try dev.enqueueScoped(saxpy_kern, .{ n, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args2), true, .agent, .system, sig_agent);
    try dev.submitAndWait(sig_agent);
    for (0..n) |i| {
        const exp_tmp: f32 = a_scalar * x_f32[i] + 10.0;
        const exp_z: f32 = b_scalar * exp_tmp + 2.0;
        try testing.expectEqual(@as(u32, @bitCast(exp_tmp)), @as(u32, @bitCast(tmp_f32[i])));
        try testing.expectEqual(@as(u32, @bitCast(exp_z)), @as(u32, @bitCast(z_f32[i])));
    }

    // --- 7. Post-`deinit()` safety check: `mod.deinit(&dev)` and `freeBuffer` must be no-ops ---
    var post_deinit_gtt = try dev.allocGtt(4096);
    var post_deinit_mod = try dev.loadHsaco(hsaco_bytes);
    dev.deinit();
    dev_deinited = true;
    dev.freeBuffer(&post_deinit_gtt);
    post_deinit_mod.deinit(&dev);
    mod.deinit(&dev);
    mod_deinited = true;
    // Double `dev.deinit()` must also be safe.
    dev.deinit();
}

test "kfd: releaseSignal and discardPendingBatch roll back unsubmitted batches safely" {
    // Use an in-memory mock ring and signal slab so this test runs everywhere with no GPU.
    const ring_mem = try testing.allocator.alignedAlloc(kfd.AqlDispatchPacket, .@"64", kfd.ring_capacity);
    defer testing.allocator.free(ring_mem);
    @memset(std.mem.sliceAsBytes(ring_mem), 0);

    var sig_mem: [4]kfd.AmdSignal align(64) = @splat(.{});
    var dev: kfd.KfdDevice = .{
        .allocator = testing.allocator,
        .ring_buf = .{
            .cpu_addr = @intFromPtr(ring_mem.ptr),
            .va_addr = @intFromPtr(ring_mem.ptr),
            .byte_size = ring_mem.len * @sizeOf(kfd.AqlDispatchPacket),
        },
        .signal_buf = .{
            .cpu_addr = @intFromPtr(&sig_mem),
            .va_addr = @intFromPtr(&sig_mem),
            .byte_size = @sizeOf(@TypeOf(sig_mem)),
        },
        .packet_idx = kfd.ring_capacity - 1, // exercise wraparound across slot 1023 -> 0
        .doorbell_count = 7,
        .pending_doorbell = false,
    };

    const sig = try dev.allocSignal();
    try testing.expectEqual(@as(i64, 1), sig.cpu_ptr.value);

    // Simulate two unpublished packets wrapping from slot 1023 -> slot 0.
    const saved_pkt = dev.packet_idx;
    const saved_db = dev.doorbell_count;
    const saved_pending = dev.pending_doorbell;
    ring_mem[kfd.ring_capacity - 1].header = kfd.aql_header_barrier;
    ring_mem[0].header = kfd.aql_header_no_barrier;
    dev.packet_idx +%= 2;
    dev.pending_doorbell = true;

    // Refuses rollback if a doorbell was rung mid-batch.
    dev.doorbell_count += 1;
    try testing.expect(!dev.discardPendingBatch(saved_pkt, saved_db, saved_pending));
    try testing.expectEqual(saved_pkt +% 2, dev.packet_idx);
    try testing.expectEqual(kfd.aql_header_barrier, ring_mem[kfd.ring_capacity - 1].header);

    // Succeeds when doorbell has not advanced, invalidating both headers and restoring state.
    dev.doorbell_count = saved_db;
    try testing.expect(dev.discardPendingBatch(saved_pkt, saved_db, saved_pending));
    try testing.expectEqual(saved_pkt, dev.packet_idx);
    try testing.expectEqual(saved_pending, dev.pending_doorbell);
    try testing.expectEqual(kfd.aql_header_invalid, ring_mem[kfd.ring_capacity - 1].header);
    try testing.expectEqual(kfd.aql_header_invalid, ring_mem[0].header);

    // Releasing an unsubmitted signal clears value back to 0 so the pool never exhausts.
    dev.releaseSignal(sig);
    try testing.expectEqual(@as(i64, 0), sig.cpu_ptr.value);
}

test "kfd: aqlKernelHeader encodes exact HSA 2.11 barrier and fence scope bits" {
    // type = 2 (KERNEL_DISPATCH), bit 8 = barrier, bits 10:9 = acquire, bits 12:11 = release.
    try testing.expectEqual(@as(u16, 0x1502), kfd.aqlKernelHeader(true, .system, .system));
    try testing.expectEqual(@as(u16, 0x1402), kfd.aqlKernelHeader(false, .system, .system));
    try testing.expectEqual(kfd.aql_header_barrier, kfd.aqlKernelHeader(true, .system, .system));
    try testing.expectEqual(kfd.aql_header_no_barrier, kfd.aqlKernelHeader(false, .system, .system));

    // AGENT-scoped headers stay in GPU L2 without system flush/invalidate.
    try testing.expectEqual(@as(u16, 0x0b02), kfd.aqlKernelHeader(true, .agent, .agent));
    try testing.expectEqual(@as(u16, 0x0a02), kfd.aqlKernelHeader(false, .agent, .agent));
    try testing.expectEqual(@as(u16, 0x0d02), kfd.aqlKernelHeader(true, .system, .agent));
    try testing.expectEqual(@as(u16, 0x1302), kfd.aqlKernelHeader(true, .agent, .system));
    try testing.expectEqual(@as(u16, 0x0002), kfd.aqlKernelHeader(false, .none, .none));
    try testing.expectEqual(@as(u16, 0x0102), kfd.aqlKernelHeader(true, .none, .none));

    // Non-coherent USERPTR omits COHERENT/UNCACHED so gfx90c enables full GPU L1/L2 caching.
    try testing.expect((kfd.MemFlags.noncoherent_userptr & kfd.MemFlags.userptr) != 0);
    try testing.expect((kfd.MemFlags.noncoherent_userptr & kfd.MemFlags.coherent) == 0);
    try testing.expect((kfd.MemFlags.noncoherent_userptr & kfd.MemFlags.uncached) == 0);
    try testing.expect((kfd.MemFlags.default_userptr & kfd.MemFlags.coherent) != 0);
}

test "kfd: TopologyInfo.deviceCaps models Vega Wave64 and RDNA Wave32 register files" {
    const vega: kfd.TopologyInfo = .{
        .gfx_target_version = 90012,
        .simd_count = 32,
        .simd_per_cu = 4,
        .lds_size_in_kb = 64,
        .wave_front_size = 64,
    };
    const vega_caps = vega.deviceCaps();
    try testing.expectEqual(@as(u32, 8), vega_caps.cu_count);
    try testing.expectEqual(@as(u32, 64), vega_caps.subgroup_size);
    try testing.expectEqual(@as(u32, 65536), vega_caps.max_shared_mem_per_wg);
    try testing.expectEqual(@as(u32, 65536), vega_caps.regs_per_cu); // 4 * 256 * 64

    const rdna_w32: kfd.TopologyInfo = .{
        .gfx_target_version = 110000,
        .simd_count = 96,
        .simd_per_cu = 2,
        .lds_size_in_kb = 64,
        .wave_front_size = 32,
    };
    const rdna_caps = rdna_w32.deviceCaps();
    try testing.expectEqual(@as(u32, 48), rdna_caps.cu_count);
    try testing.expectEqual(@as(u32, 32), rdna_caps.subgroup_size);
    try testing.expectEqual(@as(u32, 65536), rdna_caps.regs_per_cu); // 2 * 1024 * 32

    const rdna_4simd: kfd.TopologyInfo = .{
        .gfx_target_version = 110000,
        .simd_count = 192,
        .simd_per_cu = 4,
        .lds_size_in_kb = 64,
        .wave_front_size = 32,
    };
    try testing.expectEqual(@as(u32, 131072), rdna_4simd.deviceCaps().regs_per_cu); // 4 * 1024 * 32

    // Zero fields fall back safely without division by zero or tiny register budget.
    const empty_caps = (kfd.TopologyInfo{}).deviceCaps();
    try testing.expectEqual(@as(u32, 1), empty_caps.cu_count);
    try testing.expectEqual(@as(u32, 64), empty_caps.subgroup_size);
    try testing.expectEqual(@as(u32, 65536), empty_caps.max_shared_mem_per_wg);
    try testing.expectEqual(@as(u32, 65536), empty_caps.regs_per_cu);
}

test "TopologyInfo.deviceCaps classifies matrix_unit, memory_topology, and domain_id" {
    const vega_apu: kfd.TopologyInfo = .{
        .gfx_target_version = 90012, // gfx90c
        .simd_count = 32,
        .simd_per_cu = 4,
        .lds_size_in_kb = 64,
        .wave_front_size = 64,
    };
    const vega_caps = vega_apu.deviceCaps();
    try testing.expectEqual(gpu.schedule.MatrixUnitKind.none, vega_caps.matrix_unit);
    try testing.expectEqual(gpu.schedule.MemoryTopology.unified_shared_bus, vega_caps.memory_topology);
    try testing.expectEqual(@as(u16, 0), vega_caps.memory_domain_id);

    const mi250x: kfd.TopologyInfo = .{
        .gfx_target_version = 90010, // gfx90a
        .simd_count = 440,
        .simd_per_cu = 4,
        .lds_size_in_kb = 64,
        .wave_front_size = 64,
    };
    const mi250x_caps = mi250x.deviceCaps();
    try testing.expectEqual(gpu.schedule.MatrixUnitKind.amd_mfma_m16n16k16_f16, mi250x_caps.matrix_unit);
    try testing.expectEqual(gpu.schedule.MemoryTopology.discrete_pcie, mi250x_caps.memory_topology);
    try testing.expectEqual(@as(u16, 1), mi250x_caps.memory_domain_id);

    const mi300x: kfd.TopologyInfo = .{
        .gfx_target_version = 90402, // gfx942
        .simd_count = 1216,
        .simd_per_cu = 4,
        .lds_size_in_kb = 64,
        .wave_front_size = 64,
    };
    try testing.expectEqual(gpu.schedule.MatrixUnitKind.amd_mfma_m16n16k16_f16, mi300x.deviceCaps().matrix_unit);

    const rx7900: kfd.TopologyInfo = .{
        .gfx_target_version = 110000, // gfx1100
        .simd_count = 192,
        .simd_per_cu = 2,
        .lds_size_in_kb = 64,
        .wave_front_size = 32,
    };
    const rx7900_caps = rx7900.deviceCaps();
    try testing.expectEqual(gpu.schedule.MatrixUnitKind.amd_wmma_m16n16k16_f16, rx7900_caps.matrix_unit);
    try testing.expectEqual(gpu.schedule.MemoryTopology.discrete_pcie, rx7900_caps.memory_topology);
    try testing.expectEqual(@as(u16, 1), rx7900_caps.memory_domain_id);

    const rdna4: kfd.TopologyInfo = .{
        .gfx_target_version = 120001, // gfx1201
        .simd_count = 128,
        .simd_per_cu = 2,
        .lds_size_in_kb = 64,
        .wave_front_size = 32,
    };
    try testing.expectEqual(gpu.schedule.MatrixUnitKind.amd_wmma_m16n16k16_f16, rdna4.deviceCaps().matrix_unit);
}
