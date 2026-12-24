//! Unit tests for `std.zest.gpu.cuda` (zero-CUDA-SDK dynamic `libcuda.so.1` runtime).
//!
//! All tests degrade cleanly on CPU/AMD machines without NVIDIA drivers installed,
//! verifying error paths, overflow rejection, zero-length buffer semantics, and exact
//! push-constant ABI layouts matching `benchmarks/gpu_kernels_src/*.zest`.

const std = @import("std");
const testing = std.testing;
const cuda = std.zest.gpu.cuda;
const gk = std.zest.gpu.kernel;

/// Host mirror of `benchmarks/gpu_kernels_src/saxpy.zest`'s `SaxpyPush`.
const SaxpyPush = extern struct {
    x: gk.ConstGlobalSlice(f32),
    y: gk.GlobalSlice(f32),
    a: f32,
    n: u32,
};

/// Host mirror of `benchmarks/gpu_kernels_src/swiglu.zest`'s `SwiGluPush`.
/// Note: `@sizeOf(SwiGluPush)` is 56 B due to explicit `pad: u32 = 0`, while the
/// PTX kernel declares `.param .align 8 .b8 __zest_pc[52]` because `pad` is unread.
const SwiGluPush = extern struct {
    gate: gk.ConstGlobalSlice(f32),
    up: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    n: u32,
    pad: u32 = 0,
};

/// Host mirror of `benchmarks/gpu_kernels_src/rmsnorm.zest`'s `RmsNormPush`.
const RmsNormPush = extern struct {
    x: gk.ConstGlobalSlice(f32),
    w: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    n: u32,
    eps: f32,
};

test "push-constant ABI layouts match Zest PTX kernels" {
    try testing.expectEqual(@as(usize, 40), @sizeOf(SaxpyPush));
    try testing.expectEqual(@as(usize, 0), @offsetOf(SaxpyPush, "x"));
    try testing.expectEqual(@as(usize, 16), @offsetOf(SaxpyPush, "y"));
    try testing.expectEqual(@as(usize, 32), @offsetOf(SaxpyPush, "a"));
    try testing.expectEqual(@as(usize, 36), @offsetOf(SaxpyPush, "n"));

    try testing.expectEqual(@as(usize, 56), @sizeOf(SwiGluPush));
    try testing.expectEqual(@as(usize, 0), @offsetOf(SwiGluPush, "gate"));
    try testing.expectEqual(@as(usize, 16), @offsetOf(SwiGluPush, "up"));
    try testing.expectEqual(@as(usize, 32), @offsetOf(SwiGluPush, "out"));
    try testing.expectEqual(@as(usize, 48), @offsetOf(SwiGluPush, "n"));
    try testing.expectEqual(@as(usize, 52), @offsetOf(SwiGluPush, "pad"));

    try testing.expectEqual(@as(usize, 56), @sizeOf(RmsNormPush));
    try testing.expectEqual(@as(usize, 0), @offsetOf(RmsNormPush, "x"));
    try testing.expectEqual(@as(usize, 16), @offsetOf(RmsNormPush, "w"));
    try testing.expectEqual(@as(usize, 32), @offsetOf(RmsNormPush, "out"));
    try testing.expectEqual(@as(usize, 48), @offsetOf(RmsNormPush, "n"));
    try testing.expectEqual(@as(usize, 52), @offsetOf(RmsNormPush, "eps"));

    // Verify GlobalSlice/ConstGlobalSlice internal offsets match ld.param offsets in PTX.
    try testing.expectEqual(@as(usize, 0), @offsetOf(gk.ConstGlobalSlice(f32), "addr"));
    try testing.expectEqual(@as(usize, 8), @offsetOf(gk.ConstGlobalSlice(f32), "elem_count"));
    try testing.expectEqual(@as(usize, 0), @offsetOf(gk.GlobalSlice(f32), "addr"));
    try testing.expectEqual(@as(usize, 8), @offsetOf(gk.GlobalSlice(f32), "elem_count"));

    // Verify `len()` / `length()` and `isAligned` without exposing raw 64-bit GPU address bits.
    const c_aligned = gk.ConstGlobalSlice(u16).init(0x1000_0010, 64);
    const c_unaligned = gk.ConstGlobalSlice(u16).init(0x1000_0008, 64);
    try testing.expectEqual(@as(u32, 64), c_aligned.len());
    try testing.expectEqual(@as(u32, 64), c_aligned.length());
    try testing.expect(c_aligned.isAligned(16));
    try testing.expect(!c_unaligned.isAligned(16));
    try testing.expect(c_unaligned.isAligned(8));
    const m_aligned = gk.GlobalSlice(f32).init(0x2000_0020, 64);
    try testing.expectEqual(@as(u32, 64), m_aligned.len());
    try testing.expectEqual(@as(u32, 64), m_aligned.length());
    try testing.expect(m_aligned.isAligned(32));
    try testing.expect(!m_aligned.isAligned(64));
}

test "checkedByteSize rejects overflow and handles zero" {
    try testing.expectEqual(@as(usize, 0), try cuda.checkedByteSize(f32, 0));
    try testing.expectEqual(@as(usize, 16), try cuda.checkedByteSize(f32, 4));
    try testing.expectEqual(@as(usize, 0), try cuda.checkedByteSize(void, std.math.maxInt(usize)));
    try testing.expectError(error.Overflow, cuda.checkedByteSize(f32, std.math.maxInt(usize)));
    try testing.expectError(error.Overflow, cuda.checkedByteSize(u64, (std.math.maxInt(usize) / 8) + 1));
    // u32 max element count for f32 exceeds 32-bit GlobalSlice.len when bumped by 1.
    try testing.expectError(error.Overflow, cuda.checkedElementCount(std.math.maxInt(u32) + @as(usize, 1)));
    try testing.expectEqual(@as(u32, std.math.maxInt(u32)), try cuda.checkedElementCount(std.math.maxInt(u32)));
}

test "zero-length Buffer handles metadata, upload, download, and double deinit cleanly" {
    var buf: cuda.Buffer(f32) = .{};
    try testing.expectEqual(@as(u64, 0), buf.devicePtr());
    try testing.expectEqual(@as(u32, 0), buf.len());
    try testing.expectEqual(@as(usize, 0), buf.byteSize());

    var empty_out: [0]f32 = .{};
    try buf.upload(&.{});
    try buf.download(&empty_out);

    var one: [1]f32 = .{1.0};
    try testing.expectError(error.LengthMismatch, buf.upload(&one));
    try testing.expectError(error.LengthMismatch, buf.uploadAt(0, &one));
    try testing.expectError(error.Overflow, buf.uploadAt(std.math.maxInt(usize), &one));
    try testing.expectError(error.LengthMismatch, buf.download(&one));

    buf.deinit();
    buf.deinit();
}

test "cuda.Device.init degrades cleanly when no NVIDIA driver is installed" {
    const builtin = @import("builtin");
    // Verify compatibility aliases resolve identically to primary Device/Error types.
    comptime {
        std.debug.assert(cuda.CudaDevice == cuda.Device);
        std.debug.assert(cuda.CudaError == cuda.Error);
    }
    var dev = cuda.Device.init(0) catch |err| switch (err) {
        error.CudaDriverUnavailable, error.CudaInvalidDevice => {
            if (!cuda.cuda_dynlib_supported) {
                try testing.expectEqual(error.CudaDriverUnavailable, err);
            }
            return;
        },
        else => return err,
    };
    defer dev.deinit();

    // Dynamic loading must only ever succeed when glibc/dynamic libc dlopen is active.
    try testing.expect(builtin.os.tag == .linux and builtin.link_libc);
    try testing.expect(cuda.cuda_dynlib_supported);
    try testing.expect(dev.deviceName().len > 0);
    const cc = dev.computeCapability();
    try testing.expect(cc.major >= 1);

    try testing.expectError(error.Overflow, cuda.Buffer(f32).alloc(&dev, std.math.maxInt(usize)));

    var zero_buf = try cuda.Buffer(f32).alloc(&dev, 0);
    defer zero_buf.deinit();
    try testing.expectEqual(@as(u64, 0), zero_buf.devicePtr());
    try testing.expectEqual(@as(u32, 0), zero_buf.len());
    try zero_buf.upload(&.{});
}

test "cuda_dynlib_supported gates non-Linux, !link_libc, and static musl" {
    const builtin = @import("builtin");
    const expected = builtin.os.tag == .linux and
        builtin.link_libc and
        !(builtin.abi == .musl and builtin.link_mode == .static);
    try testing.expectEqual(expected, cuda.cuda_dynlib_supported);
    if (!expected) {
        try testing.expectError(error.CudaDriverUnavailable, cuda.Device.init(0));
    }
}

test "Function.launch and Module.loadPtx validate arguments before calling driver" {
    var dev: cuda.Device = .{
        .lib = if (cuda.cuda_dynlib_supported) undefined else {},
        .api = undefined,
        .ctx = null,
        .dev = 0,
    };

    try testing.expectError(error.InvalidArgument, cuda.Module.loadPtx(&dev, ""));
    try testing.expectError(error.CudaDriverUnavailable, cuda.Module.loadPtx(&dev, "// ptx"));

    const fake_fn: cuda.Function = .{
        .dev = &dev,
        .handle = @ptrFromInt(0x1000),
    };
    try testing.expectError(error.InvalidArgument, fake_fn.launch(.{ 0, 1, 1 }, .{ 64, 1, 1 }, &.{}));
    try testing.expectError(error.InvalidArgument, fake_fn.launch(.{ 1, 0, 1 }, .{ 64, 1, 1 }, &.{}));
    try testing.expectError(error.InvalidArgument, fake_fn.launch(.{ 1, 1, 1 }, .{ 0, 1, 1 }, &.{}));
    try testing.expectError(error.InvalidArgument, fake_fn.launch(.{ 1, 1, 1 }, .{ 64, 1, 0 }, &.{}));

    // Misaligned buffer larger than the 256-byte aligned stack staging buffer must fail cleanly.
    var raw_big: [265]u8 align(8) = @splat(0);
    try testing.expectError(error.InvalidArgument, fake_fn.launch(.{ 1, 1, 1 }, .{ 64, 1, 1 }, raw_big[1..]));
    try testing.expectError(error.InvalidArgument, fake_fn.launchWithShared(.{ 0, 1, 1 }, .{ 64, 1, 1 }, 65536, &.{}));
    try testing.expectError(error.CudaDriverUnavailable, fake_fn.launchWithShared(.{ 1, 1, 1 }, .{ 64, 1, 1 }, 65536, &.{}));
    try testing.expectError(error.InvalidArgument, fake_fn.setMaxDynamicSharedBytes(std.math.maxInt(u32)));
    try testing.expectError(error.CudaDriverUnavailable, fake_fn.setMaxDynamicSharedBytes(65536));

    // Event guards validate context and null handles cleanly without touching driver symbols.
    try testing.expectError(error.CudaDriverUnavailable, cuda.Event.init(&dev));
    var empty_ev: cuda.Event = .{ .dev = &dev, .handle = null };
    try testing.expectError(error.InvalidArgument, empty_ev.record());
    try testing.expectError(error.InvalidArgument, empty_ev.sync());
    try testing.expectError(error.InvalidArgument, cuda.Event.elapsedUs(&empty_ev, &empty_ev));
    empty_ev.deinit();
    empty_ev.deinit();

    // Valid arguments on a closed context must fail with CudaDriverUnavailable (never jump to api.*).
    try testing.expectError(error.CudaDriverUnavailable, fake_fn.launch(.{ 1, 1, 1 }, .{ 64, 1, 1 }, &.{}));
    try testing.expectError(error.CudaDriverUnavailable, fake_fn.sync());
}

test "post-deinit cuda.Device and child handles never call unloaded driver symbols" {
    var dev: cuda.Device = .{
        .lib = if (cuda.cuda_dynlib_supported) undefined else {},
        .api = undefined,
        .ctx = null,
        .dev = 0,
    };

    try testing.expectError(error.CudaDriverUnavailable, dev.sync());
    try testing.expectEqualStrings("CUDA_ERROR_UNKNOWN", dev.errorName(1));
    try testing.expectEqualStrings("unknown CUDA error", dev.errorString(1));
    dev.deinit();
    dev.deinit();

    // Buffer methods and deinit after CudaDevice.deinit() must not call cuMemFree_v2/cuMemcpy*.
    try testing.expectError(error.CudaDriverUnavailable, cuda.Buffer(f32).alloc(&dev, 4));
    var stale_buf: cuda.Buffer(f32) = .{ .dev = &dev, .dptr = 0xDEAD_0000, .count = 2 };
    var host: [2]f32 = .{ 1.0, 2.0 };
    try testing.expectError(error.CudaDriverUnavailable, stale_buf.upload(&host));
    try testing.expectError(error.CudaDriverUnavailable, stale_buf.download(&host));
    stale_buf.deinit();
    try testing.expectEqual(@as(u64, 0), stale_buf.devicePtr());
    try testing.expectEqual(@as(u32, 0), stale_buf.len());

    // Module methods and deinit after CudaDevice.deinit() must not call cuModule*.
    var stale_mod: cuda.Module = .{ .dev = &dev, .handle = @ptrFromInt(0x2000) };
    try testing.expectError(error.CudaDriverUnavailable, stale_mod.getFunction("main"));
    stale_mod.deinit();
    try testing.expect(stale_mod.handle == null);
    stale_mod.deinit();
}
