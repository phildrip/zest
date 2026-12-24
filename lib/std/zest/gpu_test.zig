//! Unit, deterministic simulation, hazard-detection, and live Vulkan 1.4 hardware tests
//! for Zest Layer 0 GPU runtime (`std.zest.gpu`).
//!
//! Runs against `SimGpu` on every host and against the real hardware Vulkan ICD
//! (`libvulkan.so.1`, preferring `integrated_gpu`/`discrete_gpu` such as AMD RADV)
//! with zero C headers, zero descriptor sets, and zero link-time Vulkan dependencies.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

const gpu = std.zest.gpu;
const Device = gpu.Device;
const DevicePtr = gpu.DevicePtr;
const BufferUsage = gpu.BufferUsage;
const Buffer = gpu.Buffer;
const Arena = gpu.Arena;

comptime {
    // Backwards-compatibility aliases for callers still using the stuttered v0.2 names.
    std.debug.assert(gpu.GpuBuffer == gpu.Buffer);
    std.debug.assert(gpu.GpuArena == gpu.Arena);
}
const DispatchDims = gpu.DispatchDims;
const BarrierScope = gpu.BarrierScope;
const sim_gpu = gpu.sim_gpu;
const SimDispatch = sim_gpu.SimDispatch;
const ScheduleStrategy = sim_gpu.ScheduleStrategy;

const SaxpyPush = extern struct {
    x_ptr: DevicePtr(f32),
    y_ptr: DevicePtr(f32),
    a: f32,
    n: u32,
};

comptime {
    std.debug.assert(@sizeOf(DevicePtr(f32)) == 8);
    std.debug.assert(@alignOf(DevicePtr(f32)) == 8);
    std.debug.assert(@sizeOf(SaxpyPush) == 24);
    std.debug.assert(@offsetOf(SaxpyPush, "x_ptr") == 0);
    std.debug.assert(@offsetOf(SaxpyPush, "y_ptr") == 8);
    std.debug.assert(@offsetOf(SaxpyPush, "a") == 16);
    std.debug.assert(@offsetOf(SaxpyPush, "n") == 20);
}

const ReducePush = extern struct {
    in_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n: u32,
    pad: u32 = 0,
};

/// Emits a minimal valid SPIR-V 1.6 compute shader for `y[i] = a * x[i] + y[i]`
/// using `PhysicalStorageBuffer64` 64-bit pointers delivered via push constants
/// (zero descriptor sets, zero buffer views, LocalSize = 64 x 1 x 1).
fn buildSaxpySpirv(allocator: std.mem.Allocator) ![]u32 {
    var words: std.ArrayList(u32) = .empty;
    errdefer words.deinit(allocator);

    const Emit = struct {
        fn inst(
            list: *std.ArrayList(u32),
            gpa: std.mem.Allocator,
            opcode: u16,
            operands: []const u32,
        ) !void {
            const word_count: u32 = @intCast(operands.len + 1);
            try list.append(gpa, (word_count << 16) | opcode);
            try list.appendSlice(gpa, operands);
        }
    };

    // ID assignments (bound = 52).
    const bound: u32 = 52;
    const id_void: u32 = 1;
    const id_bool: u32 = 2;
    const id_u32: u32 = 3;
    const id_u64: u32 = 4;
    const id_f32: u32 = 5;
    const id_v3_u32: u32 = 6;
    const id_fn_void: u32 = 7;
    const id_f32_block: u32 = 8;
    const id_push_block: u32 = 9;
    const id_ptr_input_v3u32: u32 = 10;
    const id_ptr_input_u32: u32 = 11;
    const id_ptr_push_block: u32 = 12;
    const id_ptr_push_u64: u32 = 13;
    const id_ptr_push_f32: u32 = 14;
    const id_ptr_push_u32: u32 = 15;
    const id_ptr_psb_block: u32 = 16;
    const id_ptr_psb_f32: u32 = 17;
    const id_gid_var: u32 = 18;
    const id_pc_var: u32 = 19;
    const id_c_u32_0: u32 = 20;
    const id_c_u32_1: u32 = 21;
    const id_c_u32_2: u32 = 22;
    const id_c_u32_3: u32 = 23;
    const id_c_u64_4: u32 = 24;
    const id_main: u32 = 25;
    const id_lbl_entry: u32 = 26;
    const id_lbl_body: u32 = 27;
    const id_lbl_merge: u32 = 28;
    const id_gid_x_ptr: u32 = 29;
    const id_gid_x: u32 = 30;
    const id_n_ptr: u32 = 31;
    const id_n: u32 = 32;
    const id_oob: u32 = 33;
    const id_x_base_ptr: u32 = 34;
    const id_x_base: u32 = 35;
    const id_y_base_ptr: u32 = 36;
    const id_y_base: u32 = 37;
    const id_a_ptr: u32 = 38;
    const id_a: u32 = 39;
    const id_idx_u64: u32 = 40;
    const id_byte_off: u32 = 41;
    const id_x_addr: u32 = 42;
    const id_y_addr: u32 = 43;
    const id_x_blk_ptr: u32 = 44;
    const id_y_blk_ptr: u32 = 45;
    const id_x_elem_ptr: u32 = 46;
    const id_y_elem_ptr: u32 = 47;
    const id_x_val: u32 = 48;
    const id_y_val: u32 = 49;
    const id_ax: u32 = 50;
    const id_res: u32 = 51;

    // SPIR-V 1.6 header.
    try words.appendSlice(allocator, &.{
        0x07230203, // Magic
        0x00010600, // Version 1.6
        0x00000000, // Generator
        bound,
        0x00000000, // Schema
    });

    // OpCapability: Shader (1), Int64 (11), PhysicalStorageBufferAddresses (5347).
    try Emit.inst(&words, allocator, 17, &.{1});
    try Emit.inst(&words, allocator, 17, &.{11});
    try Emit.inst(&words, allocator, 17, &.{5347});

    // OpMemoryModel: PhysicalStorageBuffer64 (5348), GLSL450 (1).
    try Emit.inst(&words, allocator, 14, &.{ 5348, 1 });

    // OpEntryPoint: GLCompute (5), %main, "main", %gl_GlobalInvocationID, %pc.
    // "main\0" packed little-endian into two u32 words: 0x6e69616d, 0x00000000.
    try Emit.inst(&words, allocator, 15, &.{
        5, id_main, 0x6e69616d, 0x00000000, id_gid_var, id_pc_var,
    });

    // OpExecutionMode: %main LocalSize (17) 64 1 1.
    try Emit.inst(&words, allocator, 16, &.{ id_main, 17, 64, 1, 1 });

    // OpDecorate / OpMemberDecorate.
    try Emit.inst(&words, allocator, 71, &.{ id_gid_var, 11, 28 }); // BuiltIn GlobalInvocationId
    try Emit.inst(&words, allocator, 71, &.{ id_f32_block, 2 }); // Block
    try Emit.inst(&words, allocator, 72, &.{ id_f32_block, 0, 35, 0 }); // Offset 0
    try Emit.inst(&words, allocator, 71, &.{ id_push_block, 2 }); // Block
    try Emit.inst(&words, allocator, 72, &.{ id_push_block, 0, 35, 0 }); // x_ptr: u64 @ 0
    try Emit.inst(&words, allocator, 72, &.{ id_push_block, 1, 35, 8 }); // y_ptr: u64 @ 8
    try Emit.inst(&words, allocator, 72, &.{ id_push_block, 2, 35, 16 }); // a: f32 @ 16
    try Emit.inst(&words, allocator, 72, &.{ id_push_block, 3, 35, 20 }); // n: u32 @ 20

    // Types.
    try Emit.inst(&words, allocator, 19, &.{id_void});
    try Emit.inst(&words, allocator, 20, &.{id_bool});
    try Emit.inst(&words, allocator, 21, &.{ id_u32, 32, 0 });
    try Emit.inst(&words, allocator, 21, &.{ id_u64, 64, 0 });
    try Emit.inst(&words, allocator, 22, &.{ id_f32, 32 });
    try Emit.inst(&words, allocator, 23, &.{ id_v3_u32, id_u32, 3 });
    try Emit.inst(&words, allocator, 33, &.{ id_fn_void, id_void });
    try Emit.inst(&words, allocator, 30, &.{ id_f32_block, id_f32 });
    try Emit.inst(&words, allocator, 30, &.{ id_push_block, id_u64, id_u64, id_f32, id_u32 });

    // Pointers: Input=1, PushConstant=9, PhysicalStorageBuffer=5349.
    try Emit.inst(&words, allocator, 32, &.{ id_ptr_input_v3u32, 1, id_v3_u32 });
    try Emit.inst(&words, allocator, 32, &.{ id_ptr_input_u32, 1, id_u32 });
    try Emit.inst(&words, allocator, 32, &.{ id_ptr_push_block, 9, id_push_block });
    try Emit.inst(&words, allocator, 32, &.{ id_ptr_push_u64, 9, id_u64 });
    try Emit.inst(&words, allocator, 32, &.{ id_ptr_push_f32, 9, id_f32 });
    try Emit.inst(&words, allocator, 32, &.{ id_ptr_push_u32, 9, id_u32 });
    try Emit.inst(&words, allocator, 32, &.{ id_ptr_psb_block, 5349, id_f32_block });
    try Emit.inst(&words, allocator, 32, &.{ id_ptr_psb_f32, 5349, id_f32 });

    // Constants.
    try Emit.inst(&words, allocator, 43, &.{ id_u32, id_c_u32_0, 0 });
    try Emit.inst(&words, allocator, 43, &.{ id_u32, id_c_u32_1, 1 });
    try Emit.inst(&words, allocator, 43, &.{ id_u32, id_c_u32_2, 2 });
    try Emit.inst(&words, allocator, 43, &.{ id_u32, id_c_u32_3, 3 });
    try Emit.inst(&words, allocator, 43, &.{ id_u64, id_c_u64_4, 4, 0 });

    // Interface variables.
    try Emit.inst(&words, allocator, 59, &.{ id_ptr_input_v3u32, id_gid_var, 1 });
    try Emit.inst(&words, allocator, 59, &.{ id_ptr_push_block, id_pc_var, 9 });

    // Function main().
    try Emit.inst(&words, allocator, 54, &.{ id_void, id_main, 0, id_fn_void });
    try Emit.inst(&words, allocator, 248, &.{id_lbl_entry});

    try Emit.inst(&words, allocator, 65, &.{ id_ptr_input_u32, id_gid_x_ptr, id_gid_var, id_c_u32_0 });
    try Emit.inst(&words, allocator, 61, &.{ id_u32, id_gid_x, id_gid_x_ptr });
    try Emit.inst(&words, allocator, 65, &.{ id_ptr_push_u32, id_n_ptr, id_pc_var, id_c_u32_3 });
    try Emit.inst(&words, allocator, 61, &.{ id_u32, id_n, id_n_ptr });

    // if (gid.x >= n) goto merge; else goto body;
    try Emit.inst(&words, allocator, 174, &.{ id_bool, id_oob, id_gid_x, id_n });
    try Emit.inst(&words, allocator, 247, &.{ id_lbl_merge, 0 }); // OpSelectionMerge None
    try Emit.inst(&words, allocator, 250, &.{ id_oob, id_lbl_merge, id_lbl_body });

    // body:
    try Emit.inst(&words, allocator, 248, &.{id_lbl_body});
    try Emit.inst(&words, allocator, 65, &.{ id_ptr_push_u64, id_x_base_ptr, id_pc_var, id_c_u32_0 });
    try Emit.inst(&words, allocator, 61, &.{ id_u64, id_x_base, id_x_base_ptr });
    try Emit.inst(&words, allocator, 65, &.{ id_ptr_push_u64, id_y_base_ptr, id_pc_var, id_c_u32_1 });
    try Emit.inst(&words, allocator, 61, &.{ id_u64, id_y_base, id_y_base_ptr });
    try Emit.inst(&words, allocator, 65, &.{ id_ptr_push_f32, id_a_ptr, id_pc_var, id_c_u32_2 });
    try Emit.inst(&words, allocator, 61, &.{ id_f32, id_a, id_a_ptr });

    try Emit.inst(&words, allocator, 113, &.{ id_u64, id_idx_u64, id_gid_x }); // OpUConvert
    try Emit.inst(&words, allocator, 132, &.{ id_u64, id_byte_off, id_idx_u64, id_c_u64_4 }); // OpIMul
    try Emit.inst(&words, allocator, 128, &.{ id_u64, id_x_addr, id_x_base, id_byte_off }); // OpIAdd
    try Emit.inst(&words, allocator, 128, &.{ id_u64, id_y_addr, id_y_base, id_byte_off }); // OpIAdd

    try Emit.inst(&words, allocator, 120, &.{ id_ptr_psb_block, id_x_blk_ptr, id_x_addr });
    try Emit.inst(&words, allocator, 120, &.{ id_ptr_psb_block, id_y_blk_ptr, id_y_addr });
    try Emit.inst(&words, allocator, 65, &.{ id_ptr_psb_f32, id_x_elem_ptr, id_x_blk_ptr, id_c_u32_0 });
    try Emit.inst(&words, allocator, 65, &.{ id_ptr_psb_f32, id_y_elem_ptr, id_y_blk_ptr, id_c_u32_0 });

    // MemoryAccess Aligned (0x2) with alignment 4 is required on PhysicalStorageBuffer accesses.
    try Emit.inst(&words, allocator, 61, &.{ id_f32, id_x_val, id_x_elem_ptr, 0x2, 4 });
    try Emit.inst(&words, allocator, 61, &.{ id_f32, id_y_val, id_y_elem_ptr, 0x2, 4 });
    try Emit.inst(&words, allocator, 133, &.{ id_f32, id_ax, id_a, id_x_val }); // OpFMul
    try Emit.inst(&words, allocator, 129, &.{ id_f32, id_res, id_ax, id_y_val }); // OpFAdd
    try Emit.inst(&words, allocator, 62, &.{ id_y_elem_ptr, id_res, 0x2, 4 });
    try Emit.inst(&words, allocator, 249, &.{id_lbl_merge});

    // merge:
    try Emit.inst(&words, allocator, 248, &.{id_lbl_merge});
    try Emit.inst(&words, allocator, 253, &.{});
    try Emit.inst(&words, allocator, 56, &.{});

    return words.toOwnedSlice(allocator);
}

fn simSaxpyKernel(d: *SimDispatch) anyerror!void {
    const pc = d.pushAs(SaxpyPush);
    const gid = d.globalId().x;
    if (gid >= pc.n) return;

    const x_val = try d.read(f32, pc.x_ptr.offset(gid));
    const y_val = try d.read(f32, pc.y_ptr.offset(gid));
    try d.write(f32, pc.y_ptr.offset(gid), pc.a * x_val + y_val);
}

fn simTreeReduceKernel(d: *SimDispatch) anyerror!void {
    const pc = d.pushAs(ReducePush);
    const tid = d.localId().x;
    const gid = d.globalId().x;
    const block_dim = d.groupDim().x;

    const val: f32 = if (gid < pc.n)
        try d.read(f32, pc.in_ptr.offset(gid))
    else
        0.0;

    try d.sharedWrite(f32, tid, val);
    try d.groupBarrier();

    var stride: u32 = block_dim / 2;
    while (stride > 0) : (stride >>= 1) {
        if (tid < stride) {
            const lhs = try d.sharedRead(f32, tid);
            const rhs = try d.sharedRead(f32, tid + stride);
            try d.sharedWrite(f32, tid, lhs + rhs);
        }
        try d.groupBarrier();
    }

    if (tid == 0) {
        const total = try d.sharedRead(f32, 0);
        try d.write(f32, pc.out_ptr.offset(d.groupId().x), total);
    }
}

fn simOobReadKernel(d: *SimDispatch) anyerror!void {
    const ptr = d.pushAs(DevicePtr(f32));
    _ = try d.read(f32, ptr);
}

fn simOobWriteKernel(d: *SimDispatch) anyerror!void {
    const ptr = d.pushAs(DevicePtr(f32));
    try d.write(f32, ptr, 123.0);
}

fn simSharedRawRaceKernel(d: *SimDispatch) anyerror!void {
    const tid = d.localId().x;
    if (tid == 0) {
        try d.sharedWrite(u32, 0, 42);
    } else if (tid == 1) {
        _ = try d.sharedRead(u32, 0);
    }
}

fn simSharedWarRaceKernel(d: *SimDispatch) anyerror!void {
    const tid = d.localId().x;
    if (tid == 0) {
        _ = try d.sharedRead(u32, 0);
    } else if (tid == 1) {
        try d.sharedWrite(u32, 0, 99);
    }
}

fn simSharedWawRaceKernel(d: *SimDispatch) anyerror!void {
    const tid = d.localId().x;
    if (tid == 0) {
        try d.sharedWrite(u32, 0, 1);
    } else if (tid == 1) {
        try d.sharedWrite(u32, 0, 2);
    }
}

fn simDivergentBarrierKernel(d: *SimDispatch) anyerror!void {
    if (d.localId().x < d.groupDim().x / 2) {
        try d.groupBarrier();
    }
}

fn simDivergentBarrierSiteKernel(d: *SimDispatch) anyerror!void {
    if (d.localId().x == 0) {
        try d.groupBarrier();
    } else {
        try d.groupBarrier();
    }
}

fn simWriteBufKernel(d: *SimDispatch) anyerror!void {
    const ptr = d.pushAs(DevicePtr(u32));
    try d.write(u32, ptr.offset(d.globalId().x), d.globalId().x + 1);
}

fn simReadAndAccumKernel(d: *SimDispatch) anyerror!void {
    const Pair = extern struct { src: DevicePtr(u32), dst: DevicePtr(u32) };
    const pc = d.pushAs(Pair);
    const gid = d.globalId().x;
    const v = try d.read(u32, pc.src.offset(gid));
    try d.write(u32, pc.dst.offset(gid), v * 10);
}

fn simSharedOobKernel(d: *SimDispatch) anyerror!void {
    _ = try d.sharedRead(u32, 64);
}

fn simSelfRmwAllowedKernel(d: *SimDispatch) anyerror!void {
    const tid = d.localId().x;
    try d.sharedWrite(u32, tid, tid);
    const v = try d.sharedRead(u32, tid);
    try d.sharedWrite(u32, tid, v + 1);
    try d.groupBarrier();
    if (tid == 0) {
        const ptr = d.pushAs(DevicePtr(u32));
        try d.write(u32, ptr, try d.sharedRead(u32, 1));
    }
}

test "gpu: DevicePtr invariants and Arena alignment, bump, overflow, and reset" {
    const gpa = testing.allocator;
    var dev = try Device.initSim(gpa, .{ .strategy = .fifo });
    defer dev.deinit();

    const null_p = DevicePtr(f32).null_ptr;
    try testing.expect(null_p.isNull());
    try testing.expectEqual(@as(u64, 0), null_p.addr);

    var arena = try Arena.initAlloc(&dev, 64, 16, .{});
    defer arena.deinit(&dev);
    const slab_buf: Buffer(u8) = arena.slab;
    const slab_ptr = slab_buf.devicePtr();

    try testing.expectEqual(@as(usize, 0), arena.bytesUsed());
    try testing.expectEqual(@as(usize, 64), arena.bytesRemaining());
    try testing.expectEqual(@as(usize, 64), arena.capacity());

    const a = try arena.alloc(u8, 3);
    try testing.expectEqual(@as(usize, 3), a.host.len);
    try testing.expectEqual(@as(usize, 3), arena.bytesUsed());
    try testing.expect(!a.ptr.isNull());
    a.host[0] = 0xAB;
    a.host[2] = 0xCD;

    // Aligns from 3 -> 4 for u32.
    const b = try arena.alloc(u32, 4);
    try testing.expectEqual(@as(u64, 0), b.ptr.addr % @alignOf(u32));
    try testing.expectEqual(@as(u64, slab_ptr.addr + 4), b.ptr.addr);
    try testing.expectEqual(@as(usize, 20), arena.bytesUsed());
    b.host[0] = 11;
    b.host[3] = 44;

    // Aligns from 20 -> 24 for u64.
    const c = try arena.alloc(u64, 2);
    try testing.expectEqual(@as(u64, 0), c.ptr.addr % @alignOf(u64));
    try testing.expectEqual(@as(u64, slab_ptr.addr + 24), c.ptr.addr);
    try testing.expectEqual(@as(usize, 40), arena.bytesUsed());

    // Zero-count allocation succeeds without moving offset out of bounds.
    const z = try arena.alloc(u64, 0);
    try testing.expectEqual(@as(usize, 0), z.host.len);

    // 16-byte aligned struct aligns from 40 -> 48, fits 16 bytes -> 64.
    const Vec4 = extern struct { x: f32 align(16), y: f32, z: f32, w: f32 };
    const v = try arena.alloc(Vec4, 1);
    try testing.expectEqual(@as(u64, slab_ptr.addr + 48), v.ptr.addr);
    try testing.expectEqual(@as(usize, 64), arena.bytesUsed());
    try testing.expectEqual(@as(usize, 0), arena.bytesRemaining());

    // Zero-count allocation succeeds even at exact capacity without padding or OOM.
    const z_full = try arena.allocAligned(u64, 0, 16);
    try testing.expectEqual(@as(usize, 0), z_full.host.len);
    try testing.expectEqual(@as(usize, 64), arena.bytesUsed());

    // Overflow returns error.OutOfMemory and does not corrupt cursor.
    try testing.expectError(error.OutOfMemory, arena.alloc(u8, 1));
    try testing.expectEqual(@as(usize, 64), arena.bytesUsed());

    // Reset allows reuse from byte 0.
    arena.reset();
    try testing.expectEqual(@as(usize, 0), arena.bytesUsed());
    const d = try arena.alloc(u64, 8);
    try testing.expectEqual(slab_ptr.addr, d.ptr.addr);
    try testing.expectEqual(@as(usize, 64), arena.bytesUsed());

    // Zero-capacity host-visible slab returns OutOfMemory instead of asserting alignment on &.{} .
    var empty_arena = try Arena.initAlloc(&dev, 0, 16, .{});
    defer empty_arena.deinit(&dev);
    try testing.expectError(error.OutOfMemory, empty_arena.alloc(u64, 1));
    try testing.expectError(error.OutOfMemory, empty_arena.allocAligned(u8, 1, 16));
}

test "gpu: SimGpu SAXPY and shared-memory tree reduction bit-exact across all schedules" {
    const gpa = testing.allocator;
    const strategies = [_]ScheduleStrategy{
        .fifo,
        .lifo,
        .{ .random = 42 },
        .{ .random = 1337 },
    };

    const n: usize = 256;
    const a_scalar: f32 = 2.75;
    var expected_saxpy: [n]f32 = undefined;
    var expected_groups: [4]f32 = @splat(0.0);

    for (0..n) |i| {
        const x: f32 = @floatFromInt(i * 3 + 1);
        const y: f32 = @floatFromInt(i);
        expected_saxpy[i] = a_scalar * x + y;
    }
    // Reference sequential tree reduction per 64-lane group.
    for (0..4) |g| {
        var stage: [64]f32 = undefined;
        for (0..64) |t| {
            stage[t] = expected_saxpy[g * 64 + t];
        }
        var s: usize = 32;
        while (s > 0) : (s >>= 1) {
            for (0..s) |t| {
                stage[t] = stage[t] + stage[t + s];
            }
        }
        expected_groups[g] = stage[0];
    }

    var hash_seed42_first: u64 = 0;

    for (strategies, 0..) |strategy, s_idx| {
        var dev = try Device.initSim(gpa, .{ .strategy = strategy });
        defer dev.deinit();

        const info = dev.deviceInfo();
        try testing.expectEqual(gpu.BackendKind.sim, info.backend);
        try testing.expect(info.supports_buffer_device_address);
        try testing.expect(info.supports_timeline_semaphore);

        var x_buf = try dev.allocBuffer(f32, n, .{});
        defer dev.freeBuffer(f32, &x_buf);
        var y_buf = try dev.allocBuffer(f32, n, .{});
        defer dev.freeBuffer(f32, &y_buf);
        var out_buf = try dev.allocBuffer(f32, 4, .{});
        defer dev.freeBuffer(f32, &out_buf);

        for (0..n) |i| {
            x_buf.mappedSlice()[i] = @floatFromInt(i * 3 + 1);
            y_buf.mappedSlice()[i] = @floatFromInt(i);
        }
        @memset(out_buf.mappedSlice(), -1.0);

        var saxpy_pipe = try dev.createComputePipeline(.{
            .sim = .{
                .kernel = simSaxpyKernel,
                .workgroup_dim = DispatchDims.linear(64),
                .shared_bytes = 0,
                .push_const_size = @sizeOf(SaxpyPush),
            },
        });
        defer dev.destroyPipeline(&saxpy_pipe);

        var reduce_pipe = try dev.createComputePipeline(.{
            .sim = .{
                .kernel = simTreeReduceKernel,
                .workgroup_dim = DispatchDims.linear(64),
                .shared_bytes = 64 * @sizeOf(f32),
                .push_const_size = @sizeOf(ReducePush),
            },
        });
        defer dev.destroyPipeline(&reduce_pipe);

        var cmd = try dev.beginCmd();
        try cmd.dispatch(saxpy_pipe, DispatchDims.linear(4), SaxpyPush{
            .x_ptr = x_buf.devicePtr(),
            .y_ptr = y_buf.devicePtr(),
            .a = a_scalar,
            .n = n,
        });
        try cmd.barrier(.compute_to_compute);
        try cmd.dispatch(reduce_pipe, DispatchDims.linear(4), ReducePush{
            .in_ptr = y_buf.devicePtr(),
            .out_ptr = out_buf.devicePtr(),
            .n = n,
        });
        try dev.endCmd(&cmd);

        const ticket = try dev.submit(&cmd);
        try testing.expect(try dev.pollTimeline(ticket));
        try dev.awaitTimeline(ticket);

        for (0..n) |i| {
            const got_bits: u32 = @bitCast(y_buf.mappedSlice()[i]);
            const exp_bits: u32 = @bitCast(expected_saxpy[i]);
            try testing.expectEqual(exp_bits, got_bits);
        }
        for (0..4) |g| {
            const got_bits: u32 = @bitCast(out_buf.mappedSlice()[g]);
            const exp_bits: u32 = @bitCast(expected_groups[g]);
            try testing.expectEqual(exp_bits, got_bits);
        }

        if (s_idx == 2) {
            hash_seed42_first = dev.sim.traceHash();
        }
    }

    // Re-running with seed 42 must reproduce the exact same rolling trace hash.
    var replay = try Device.initSim(gpa, .{ .strategy = .{ .random = 42 } });
    defer replay.deinit();
    var rx = try replay.allocBuffer(f32, n, .{});
    defer replay.freeBuffer(f32, &rx);
    var ry = try replay.allocBuffer(f32, n, .{});
    defer replay.freeBuffer(f32, &ry);
    var rout = try replay.allocBuffer(f32, 4, .{});
    defer replay.freeBuffer(f32, &rout);
    for (0..n) |i| {
        rx.mappedSlice()[i] = @floatFromInt(i * 3 + 1);
        ry.mappedSlice()[i] = @floatFromInt(i);
    }
    @memset(rout.mappedSlice(), -1.0);
    var sp = try replay.createComputePipeline(.{
        .sim = .{
            .kernel = simSaxpyKernel,
            .workgroup_dim = DispatchDims.linear(64),
            .shared_bytes = 0,
            .push_const_size = @sizeOf(SaxpyPush),
        },
    });
    defer replay.destroyPipeline(&sp);
    var rp = try replay.createComputePipeline(.{
        .sim = .{
            .kernel = simTreeReduceKernel,
            .workgroup_dim = DispatchDims.linear(64),
            .shared_bytes = 64 * @sizeOf(f32),
            .push_const_size = @sizeOf(ReducePush),
        },
    });
    defer replay.destroyPipeline(&rp);
    var rcmd = try replay.beginCmd();
    try rcmd.dispatch(sp, DispatchDims.linear(4), SaxpyPush{
        .x_ptr = rx.devicePtr(),
        .y_ptr = ry.devicePtr(),
        .a = a_scalar,
        .n = n,
    });
    try rcmd.barrier(.compute_to_compute);
    try rcmd.dispatch(rp, DispatchDims.linear(4), ReducePush{
        .in_ptr = ry.devicePtr(),
        .out_ptr = rout.devicePtr(),
        .n = n,
    });
    try replay.endCmd(&rcmd);
    _ = try replay.submit(&rcmd);
    try testing.expectEqual(hash_seed42_first, replay.sim.traceHash());
    try testing.expect(hash_seed42_first != 0);
}

test "gpu: SimGpu detects GpuOutOfBounds and GpuUseAfterFree" {
    const gpa = testing.allocator;
    var dev = try Device.initSim(gpa, .{ .strategy = .fifo });
    defer dev.deinit();

    var read_pipe = try dev.createComputePipeline(.{
        .sim = .{
            .kernel = simOobReadKernel,
            .workgroup_dim = DispatchDims.linear(1),
            .push_const_size = @sizeOf(DevicePtr(f32)),
        },
    });
    defer dev.destroyPipeline(&read_pipe);

    var write_pipe = try dev.createComputePipeline(.{
        .sim = .{
            .kernel = simOobWriteKernel,
            .workgroup_dim = DispatchDims.linear(1),
            .push_const_size = @sizeOf(DevicePtr(f32)),
        },
    });
    defer dev.destroyPipeline(&write_pipe);

    var buf = try dev.allocBuffer(f32, 4, .{});
    const base_ptr = buf.devicePtr();

    // 1. Null pointer -> GpuOutOfBounds.
    {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(read_pipe, DispatchDims.linear(1), DevicePtr(f32).null_ptr);
        try dev.endCmd(&cmd);
        try testing.expectError(error.GpuOutOfBounds, dev.submit(&cmd));
    }

    // 2. Past-end by 1 element -> GpuOutOfBounds.
    {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(read_pipe, DispatchDims.linear(1), base_ptr.offset(4));
        try dev.endCmd(&cmd);
        try testing.expectError(error.GpuOutOfBounds, dev.submit(&cmd));
    }

    // 3. Partial-tail overlap (last 2 bytes inside buffer, 2 bytes outside) -> GpuOutOfBounds.
    {
        var cmd = try dev.beginCmd();
        const misaligned_tail: DevicePtr(f32) = .{ .addr = base_ptr.addr + 14 };
        try cmd.dispatch(write_pipe, DispatchDims.linear(1), misaligned_tail);
        try dev.endCmd(&cmd);
        try testing.expectError(error.GpuOutOfBounds, dev.submit(&cmd));
    }

    // 4. Shared memory out-of-bounds -> GpuOutOfBounds.
    {
        var sh_pipe = try dev.createComputePipeline(.{
            .sim = .{
                .kernel = simSharedOobKernel,
                .workgroup_dim = DispatchDims.linear(1),
                .shared_bytes = 16,
                .push_const_size = 0,
            },
        });
        defer dev.destroyPipeline(&sh_pipe);
        var cmd = try dev.beginCmd();
        try cmd.dispatchBytes(sh_pipe, DispatchDims.linear(1), &.{});
        try dev.endCmd(&cmd);
        try testing.expectError(error.GpuOutOfBounds, dev.submit(&cmd));
    }

    // 5. Free buffer then read and write stale DevicePtr -> GpuUseAfterFree.
    dev.freeBuffer(f32, &buf);
    {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(read_pipe, DispatchDims.linear(1), base_ptr);
        try dev.endCmd(&cmd);
        try testing.expectError(error.GpuUseAfterFree, dev.submit(&cmd));
    }
    {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(write_pipe, DispatchDims.linear(1), base_ptr);
        try dev.endCmd(&cmd);
        try testing.expectError(error.GpuUseAfterFree, dev.submit(&cmd));
    }
}

test "gpu: SimGpu detects SharedMemoryDataRace (RAW/WAR/WAW) and DivergentBarrier" {
    const gpa = testing.allocator;
    const strategies = [_]ScheduleStrategy{ .fifo, .lifo, .{ .random = 7 } };

    for (strategies) |strategy| {
        var dev = try Device.initSim(gpa, .{ .strategy = strategy });
        defer dev.deinit();

        const race_kernels = [_]sim_gpu.KernelFn{
            simSharedRawRaceKernel,
            simSharedWarRaceKernel,
            simSharedWawRaceKernel,
        };
        for (race_kernels) |kern| {
            var pipe = try dev.createComputePipeline(.{
                .sim = .{
                    .kernel = kern,
                    .workgroup_dim = DispatchDims.linear(8),
                    .shared_bytes = 64,
                    .push_const_size = 0,
                },
            });
            defer dev.destroyPipeline(&pipe);

            var cmd = try dev.beginCmd();
            try cmd.dispatchBytes(pipe, DispatchDims.linear(1), &.{});
            try dev.endCmd(&cmd);
            try testing.expectError(error.SharedMemoryDataRace, dev.submit(&cmd));
        }

        // Divergent barrier (subset of threads).
        {
            var pipe = try dev.createComputePipeline(.{
                .sim = .{
                    .kernel = simDivergentBarrierKernel,
                    .workgroup_dim = DispatchDims.linear(8),
                    .shared_bytes = 64,
                    .push_const_size = 0,
                },
            });
            defer dev.destroyPipeline(&pipe);

            var cmd = try dev.beginCmd();
            try cmd.dispatchBytes(pipe, DispatchDims.linear(1), &.{});
            try dev.endCmd(&cmd);
            try testing.expectError(error.DivergentBarrier, dev.submit(&cmd));
        }

        // Divergent barrier site (all threads call groupBarrier, but from different branches).
        {
            var pipe = try dev.createComputePipeline(.{
                .sim = .{
                    .kernel = simDivergentBarrierSiteKernel,
                    .workgroup_dim = DispatchDims.linear(8),
                    .shared_bytes = 64,
                    .push_const_size = 0,
                },
            });
            defer dev.destroyPipeline(&pipe);

            var cmd = try dev.beginCmd();
            try cmd.dispatchBytes(pipe, DispatchDims.linear(1), &.{});
            try dev.endCmd(&cmd);
            try testing.expectError(error.DivergentBarrier, dev.submit(&cmd));
        }

        // Self-RMW on thread's own shared slot must NOT trigger a false race.
        {
            var out = try dev.allocBuffer(u32, 1, .{});
            defer dev.freeBuffer(u32, &out);

            var pipe = try dev.createComputePipeline(.{
                .sim = .{
                    .kernel = simSelfRmwAllowedKernel,
                    .workgroup_dim = DispatchDims.linear(4),
                    .shared_bytes = 64,
                    .push_const_size = @sizeOf(DevicePtr(u32)),
                },
            });
            defer dev.destroyPipeline(&pipe);

            var cmd = try dev.beginCmd();
            try cmd.dispatch(pipe, DispatchDims.linear(1), out.devicePtr());
            try dev.endCmd(&cmd);
            const t = try dev.submit(&cmd);
            try dev.awaitTimeline(t);
            try testing.expectEqual(@as(u32, 2), out.mappedSlice()[0]);
        }
    }
}

test "gpu: SimGpu detects MissingDispatchBarrier and enforces barrier scope" {
    const gpa = testing.allocator;
    var dev = try Device.initSim(gpa, .{ .strategy = .fifo });
    defer dev.deinit();

    var a = try dev.allocBuffer(u32, 16, .{});
    defer dev.freeBuffer(u32, &a);
    var b = try dev.allocBuffer(u32, 16, .{});
    defer dev.freeBuffer(u32, &b);

    var write_pipe = try dev.createComputePipeline(.{
        .sim = .{
            .kernel = simWriteBufKernel,
            .workgroup_dim = DispatchDims.linear(16),
            .push_const_size = @sizeOf(DevicePtr(u32)),
        },
    });
    defer dev.destroyPipeline(&write_pipe);

    const Pair = extern struct { src: DevicePtr(u32), dst: DevicePtr(u32) };
    var read_pipe = try dev.createComputePipeline(.{
        .sim = .{
            .kernel = simReadAndAccumKernel,
            .workgroup_dim = DispatchDims.linear(16),
            .push_const_size = @sizeOf(Pair),
        },
    });
    defer dev.destroyPipeline(&read_pipe);

    // 1. RAW across two dispatches without barrier -> MissingDispatchBarrier.
    {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(write_pipe, DispatchDims.linear(1), a.devicePtr());
        try cmd.dispatch(read_pipe, DispatchDims.linear(1), Pair{
            .src = a.devicePtr(),
            .dst = b.devicePtr(),
        });
        try dev.endCmd(&cmd);
        try testing.expectError(error.MissingDispatchBarrier, dev.submit(&cmd));
    }

    // 2. Wrong barrier scopes (.compute_to_host, .compute_to_transfer) do not clear
    //    compute->compute hazard.
    for ([_]BarrierScope{ .compute_to_host, .compute_to_transfer }) |wrong_scope| {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(write_pipe, DispatchDims.linear(1), a.devicePtr());
        try cmd.barrier(wrong_scope);
        try cmd.dispatch(read_pipe, DispatchDims.linear(1), Pair{
            .src = a.devicePtr(),
            .dst = b.devicePtr(),
        });
        try dev.endCmd(&cmd);
        try testing.expectError(error.MissingDispatchBarrier, dev.submit(&cmd));
    }

    // 3. Correct .compute_to_compute barrier succeeds and produces exact values.
    {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(write_pipe, DispatchDims.linear(1), a.devicePtr());
        try cmd.barrier(.compute_to_compute);
        try cmd.dispatch(read_pipe, DispatchDims.linear(1), Pair{
            .src = a.devicePtr(),
            .dst = b.devicePtr(),
        });
        try dev.endCmd(&cmd);
        const ticket = try dev.submit(&cmd);
        try dev.awaitTimeline(ticket);
        for (0..16) |i| {
            try testing.expectEqual(@as(u32, @intCast((i + 1) * 10)), b.mappedSlice()[i]);
        }
    }

    // 4. Copy followed by compute without .transfer_to_compute barrier -> MissingDispatchBarrier.
    var c = try dev.allocBuffer(u32, 16, .{});
    defer dev.freeBuffer(u32, &c);
    {
        var cmd = try dev.beginCmd();
        try cmd.copyBytes(c.devicePtr().cast(u8), a.devicePtr().cast(u8), 16 * @sizeOf(u32));
        try cmd.dispatch(read_pipe, DispatchDims.linear(1), Pair{
            .src = c.devicePtr(),
            .dst = b.devicePtr(),
        });
        try dev.endCmd(&cmd);
        try testing.expectError(error.MissingDispatchBarrier, dev.submit(&cmd));
    }

    // 5. Copy followed by .transfer_to_compute barrier succeeds.
    {
        @memset(b.mappedSlice(), 0);
        var cmd = try dev.beginCmd();
        try cmd.copyBytes(c.devicePtr().cast(u8), a.devicePtr().cast(u8), 16 * @sizeOf(u32));
        try cmd.barrier(.transfer_to_compute);
        try cmd.dispatch(read_pipe, DispatchDims.linear(1), Pair{
            .src = c.devicePtr(),
            .dst = b.devicePtr(),
        });
        try dev.endCmd(&cmd);
        const ticket = try dev.submit(&cmd);
        try dev.awaitTimeline(ticket);
        for (0..16) |i| {
            try testing.expectEqual(@as(u32, @intCast((i + 1) * 10)), b.mappedSlice()[i]);
        }
    }
}

test "gpu: live AMD RADV Vulkan 1.4 PhysicalStorageBuffer64 SAXPY, barrier chain, and copy" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    const gpa = testing.allocator;
    const n: u32 = 65536;
    const a_scalar: f32 = 3.25;
    const b_scalar: f32 = -1.5;

    const spirv_words = try buildSaxpySpirv(gpa);
    defer gpa.free(spirv_words);

    // 1. Live Vulkan hardware device initialization (zero C headers, zero -lvulkan).
    var vk_dev = try Device.initVulkan(gpa, .{});
    defer vk_dev.deinit();

    const info = vk_dev.deviceInfo();
    std.debug.print("\n[LIVE VULKAN] Device: {s} (type={s}, api={d}.{d}.{d}, maxPush={d})\n", .{
        info.name(),
        @tagName(info.device_type),
        (info.api_version >> 22) & 0x7f,
        (info.api_version >> 12) & 0x3ff,
        info.api_version & 0xfff,
        info.max_push_constant_size,
    });
    try testing.expectEqual(gpu.BackendKind.vulkan, info.backend);
    try testing.expect(info.supports_buffer_device_address);
    try testing.expect(info.supports_timeline_semaphore);
    try testing.expect(info.device_type == .integrated_gpu or info.device_type == .discrete_gpu);
    try testing.expect(std.mem.indexOf(u8, info.name(), "llvmpipe") == null);

    // Ticket 0 is always already signaled.
    try testing.expect(try vk_dev.pollTimeline(.{ .value = 0 }));
    try vk_dev.awaitTimeline(.{ .value = 0 });

    // 2. Allocate a single 16-byte aligned slab via Arena and suballocate x, y, z, tmp, dst.
    const slab_bytes: usize = 6 * @as(usize, n) * @sizeOf(f32);
    var arena = try Arena.initAlloc(&vk_dev, slab_bytes, 16, .{});
    defer arena.deinit(&vk_dev);

    const x_sl = try arena.alloc(f32, n);
    const y_sl = try arena.alloc(f32, n);
    const z_sl = try arena.alloc(f32, n);
    const tmp_sl = try arena.alloc(f32, n);
    const dst_sl = try arena.alloc(f32, n);

    for (0..n) |i| {
        const fi: f32 = @floatFromInt(@as(i32, @intCast(i % 1024)) - 512);
        x_sl.host[i] = fi * 0.25 + 1.0;
        y_sl.host[i] = @as(f32, @floatFromInt(i % 251)) * 0.5;
        z_sl.host[i] = 0.0;
        tmp_sl.host[i] = 10.0;
        dst_sl.host[i] = -999.0;
    }

    // 3. SimGpu parity reference (runs the exact same SAXPY math).
    var sim_dev = try Device.initSim(gpa, .{ .strategy = .fifo });
    defer sim_dev.deinit();
    var sim_x = try sim_dev.allocBuffer(f32, n, .{});
    defer sim_dev.freeBuffer(f32, &sim_x);
    var sim_y = try sim_dev.allocBuffer(f32, n, .{});
    defer sim_dev.freeBuffer(f32, &sim_y);
    @memcpy(sim_x.mappedSlice(), x_sl.host);
    @memcpy(sim_y.mappedSlice(), y_sl.host);

    var sim_pipe = try sim_dev.createComputePipeline(.{
        .sim = .{
            .kernel = simSaxpyKernel,
            .workgroup_dim = DispatchDims.linear(64),
            .push_const_size = @sizeOf(SaxpyPush),
        },
    });
    defer sim_dev.destroyPipeline(&sim_pipe);

    const groups: u32 = @divCeil(n, 64);
    {
        var sim_cmd = try sim_dev.beginCmd();
        try sim_cmd.dispatch(sim_pipe, DispatchDims.linear(groups), SaxpyPush{
            .x_ptr = sim_x.devicePtr(),
            .y_ptr = sim_y.devicePtr(),
            .a = a_scalar,
            .n = n,
        });
        try sim_dev.endCmd(&sim_cmd);
        const st = try sim_dev.submit(&sim_cmd);
        try sim_dev.awaitTimeline(st);
    }

    // 4. Create zero-descriptor push-constant compute pipeline on live Vulkan GPU.
    var vk_pipe = try vk_dev.createComputePipeline(.{
        .spirv = .{
            .words = spirv_words,
            .entry_point = "main",
            .push_const_size = @sizeOf(SaxpyPush),
        },
    });
    defer vk_dev.destroyPipeline(&vk_pipe);

    // 5. Single-dispatch SAXPY (N = 65536) verified 100% bit-exact vs CPU and SimGpu.
    var cmd1 = try vk_dev.beginCmd();
    try cmd1.dispatch(vk_pipe, DispatchDims.linear(groups), SaxpyPush{
        .x_ptr = x_sl.ptr,
        .y_ptr = y_sl.ptr,
        .a = a_scalar,
        .n = n,
    });
    try vk_dev.endCmd(&cmd1);
    const t1 = try vk_dev.submit(&cmd1);
    try vk_dev.awaitTimeline(t1);
    try testing.expect(try vk_dev.pollTimeline(t1));

    for (0..n) |i| {
        const cpu_exp: f32 = a_scalar * x_sl.host[i] + @as(f32, @floatFromInt(i % 251)) * 0.5;
        const got_bits: u32 = @bitCast(y_sl.host[i]);
        const cpu_bits: u32 = @bitCast(cpu_exp);
        const sim_bits: u32 = @bitCast(sim_y.mappedSlice()[i]);
        try testing.expectEqual(cpu_bits, got_bits);
        try testing.expectEqual(sim_bits, got_bits);
    }

    // 6. Two-dispatch chained CmdBuf with compute_to_compute barrier + cmdCopyBytes.
    //    Dispatch 1: tmp[i] = a * x[i] + tmp[i]
    //    Barrier:    compute_to_compute
    //    Dispatch 2: z[i]   = b * tmp[i] + z[i]
    //    Barrier:    compute_to_transfer
    //    Copy:       dst    <- z
    var cmd2 = try vk_dev.beginCmd();
    try cmd2.dispatch(vk_pipe, DispatchDims.linear(groups), SaxpyPush{
        .x_ptr = x_sl.ptr,
        .y_ptr = tmp_sl.ptr,
        .a = a_scalar,
        .n = n,
    });
    try cmd2.barrier(BarrierScope.compute_to_compute);
    try cmd2.dispatch(vk_pipe, DispatchDims.linear(groups), SaxpyPush{
        .x_ptr = tmp_sl.ptr,
        .y_ptr = z_sl.ptr,
        .a = b_scalar,
        .n = n,
    });
    try cmd2.barrier(BarrierScope.compute_to_transfer);
    try cmd2.copyBytes(dst_sl.ptr.cast(u8), z_sl.ptr.cast(u8), @as(usize, n) * @sizeOf(f32));
    try vk_dev.endCmd(&cmd2);

    const t2 = try vk_dev.submit(&cmd2);
    try testing.expect(t2.value > t1.value);
    try vk_dev.awaitTimeline(t2);
    try testing.expect(try vk_dev.pollTimeline(t2));

    // Double-submit and future-ticket guards on live Vulkan device.
    try testing.expectError(error.CommandBufferAlreadySubmitted, vk_dev.submit(&cmd2));
    try testing.expectError(error.InvalidTimelineTicket, vk_dev.awaitTimeline(.{
        .value = t2.value + 100,
    }));

    // Unended submit must preserve the recorded command buffer so ending and submitting succeeds.
    var cmd3 = try vk_dev.beginCmd();
    try cmd3.barrier(.all);
    try testing.expectError(error.CommandBufferNotEnded, vk_dev.submit(&cmd3));
    try vk_dev.endCmd(&cmd3);
    const t3 = try vk_dev.submit(&cmd3);
    try vk_dev.awaitTimeline(t3);

    // Copy without transfer_src / transfer_dst usage must fail cleanly.
    var no_src = try vk_dev.allocBuffer(u8, 64, .{ .transfer_src = false, .transfer_dst = true });
    defer vk_dev.freeBuffer(u8, &no_src);
    var no_dst = try vk_dev.allocBuffer(u8, 64, .{ .transfer_src = true, .transfer_dst = false });
    defer vk_dev.freeBuffer(u8, &no_dst);
    var bad_copy = try vk_dev.beginCmd();
    defer bad_copy.deinit(&vk_dev);
    try testing.expectError(
        error.MissingTransferUsage,
        bad_copy.copyBytes(no_dst.devicePtr(), no_src.devicePtr(), 16),
    );
    try testing.expectError(
        error.MissingTransferUsage,
        bad_copy.copyBytes(no_src.devicePtr(), no_src.devicePtr(), 16),
    );
    try testing.expectError(
        error.MissingTransferUsage,
        bad_copy.copyBytes(no_dst.devicePtr(), no_dst.devicePtr(), 16),
    );

    for (0..n) |i| {
        const exp_tmp: f32 = a_scalar * x_sl.host[i] + 10.0;
        const exp_z: f32 = b_scalar * exp_tmp + 0.0;
        try testing.expectEqual(@as(u32, @bitCast(exp_tmp)), @as(u32, @bitCast(tmp_sl.host[i])));
        try testing.expectEqual(@as(u32, @bitCast(exp_z)), @as(u32, @bitCast(z_sl.host[i])));
        try testing.expectEqual(@as(u32, @bitCast(exp_z)), @as(u32, @bitCast(dst_sl.host[i])));
    }
    std.debug.print(
        "[LIVE VULKAN] SAXPY N={d} + 2-dispatch barrier chain + copy: 100% bit-exact vs CPU & SimGpu!\n",
        .{n},
    );
}

test "gpu: Round 1 hardening guards (double-submit, owner, timeline, align, usage, push size)" {
    const gpa = testing.allocator;
    var dev_a = try Device.initSim(gpa, .{ .strategy = .fifo });
    defer dev_a.deinit();
    var dev_b = try Device.initSim(gpa, .{ .strategy = .fifo });
    defer dev_b.deinit();

    // 1. Non-multiple-of-4 push constant size rejected on SimGpu.
    try testing.expectError(
        error.InvalidPushConstantSize,
        dev_a.createComputePipeline(.{
            .sim = .{
                .kernel = simWriteBufKernel,
                .workgroup_dim = DispatchDims.linear(1),
                .push_const_size = 6,
            },
        }),
    );

    // 2. Non-coherent host-visible mapping rejected.
    try testing.expectError(
        error.UnsupportedNonCoherentMapping,
        dev_a.allocBuffer(u32, 4, .{ .host_visible = true, .host_coherent = false }),
    );

    // 3. Future timeline ticket rejected.
    try testing.expectError(error.InvalidTimelineTicket, dev_a.awaitTimeline(.{ .value = 1 }));

    var buf_a = try dev_a.allocBuffer(u32, 4, .{});
    defer dev_a.freeBuffer(u32, &buf_a);
    var write_pipe = try dev_a.createComputePipeline(.{
        .sim = .{
            .kernel = simWriteBufKernel,
            .workgroup_dim = DispatchDims.linear(4),
            .push_const_size = @sizeOf(DevicePtr(u32)),
        },
    });
    defer dev_a.destroyPipeline(&write_pipe);

    // 4. Unended submit preserves recorded commands; owner mismatch rejected; double-submit rejected.
    var cmd = try dev_a.beginCmd();
    try cmd.dispatch(write_pipe, DispatchDims.linear(1), buf_a.devicePtr());
    try testing.expectError(error.CommandBufferOwnerMismatch, dev_b.endCmd(&cmd));
    try testing.expectError(error.CommandBufferOwnerMismatch, dev_b.submit(&cmd));
    try testing.expectError(error.CommandBufferNotEnded, dev_a.submit(&cmd));
    try dev_a.endCmd(&cmd);
    const ticket = try dev_a.submit(&cmd);
    try dev_a.awaitTimeline(ticket);
    try testing.expectEqual(@as(u32, 1), buf_a.mappedSlice()[0]);
    try testing.expectEqual(@as(u32, 4), buf_a.mappedSlice()[3]);
    try testing.expectError(error.CommandBufferAlreadySubmitted, dev_a.submit(&cmd));
    try testing.expectError(error.CommandBufferAlreadySubmitted, dev_a.endCmd(&cmd));
    try testing.expectError(error.CommandBufferAlreadySubmitted, cmd.barrier(.all));

    // 5. Missing transfer_src / transfer_dst usage rejected individually by SimGpu copyBytes.
    var no_src = try dev_a.allocBuffer(u8, 16, .{ .transfer_src = false, .transfer_dst = true });
    defer dev_a.freeBuffer(u8, &no_src);
    var no_dst = try dev_a.allocBuffer(u8, 16, .{ .transfer_src = true, .transfer_dst = false });
    defer dev_a.freeBuffer(u8, &no_dst);
    {
        var copy_cmd = try dev_a.beginCmd();
        try copy_cmd.copyBytes(no_src.devicePtr(), no_src.devicePtr(), 8);
        try dev_a.endCmd(&copy_cmd);
        try testing.expectError(error.MissingTransferUsage, dev_a.submit(&copy_cmd));
    }
    {
        var copy_cmd = try dev_a.beginCmd();
        try copy_cmd.copyBytes(no_dst.devicePtr(), no_dst.devicePtr(), 8);
        try dev_a.endCmd(&copy_cmd);
        try testing.expectError(error.MissingTransferUsage, dev_a.submit(&copy_cmd));
    }

    // 6. SimGpu honors min_align even on a FixedBufferAllocator after an odd 1-byte allocation.
    var backing: [8192]u8 = @splat(0);
    var fba = std.heap.FixedBufferAllocator.init(&backing);
    const fba_alloc = fba.allocator();
    const odd_byte = try fba_alloc.alloc(u8, 1);
    defer fba_alloc.free(odd_byte);

    var aligned_dev = try Device.initSim(fba_alloc, .{ .strategy = .fifo });
    defer aligned_dev.deinit();
    var aligned_buf = try aligned_dev.allocBufferAligned(u8, 32, 32, .{});
    defer aligned_dev.freeBuffer(u8, &aligned_buf);
    try testing.expectEqual(@as(usize, 0), @intFromPtr(aligned_buf.mappedSlice().ptr) % 32);
    try testing.expectEqual(@as(u64, 0), aligned_buf.devicePtr().addr % 32);
}

test "gpu.layout: Swizzle, rowMajor/colMajor, size/cosize, bounds/overflow, divide, partition, and bank conflicts" {
    const Layout = gpu.layout.Layout;
    const Swizzle = gpu.layout.Swizzle;

    // 1. Identity and involution property of XOR swizzle.
    try testing.expectEqual(@as(u32, 0x123), Swizzle.none.apply(0x123));
    const swz_505 = comptime Swizzle.init(5, 0, 5);
    const swz_323 = comptime Swizzle.init(3, 2, 3);
    const swz_333 = comptime Swizzle.init(3, 3, 3);
    for (0..1024) |raw| {
        const x: u32 = @intCast(raw);
        try testing.expectEqual(x, swz_505.apply(swz_505.apply(x)));
        try testing.expectEqual(x, swz_323.apply(swz_323.apply(x)));
        try testing.expectEqual(x, swz_333.apply(swz_333.apply(x)));
    }

    // 2. rowMajor / colMajor strides, size, cosize, offset.
    const rm = comptime Layout(2).rowMajor(.{ 4, 8 });
    try testing.expectEqualSlices(u32, &.{ 8, 1 }, &rm.stride);
    try testing.expectEqual(@as(u32, 32), rm.size());
    try testing.expectEqual(@as(u32, 32), rm.cosize());
    try testing.expectEqual(@as(u32, 19), rm.offset(.{ 2, 3 }));

    const cm = comptime Layout(2).colMajor(.{ 4, 8 });
    try testing.expectEqualSlices(u32, &.{ 1, 4 }, &cm.stride);
    try testing.expectEqual(@as(u32, 32), cm.size());
    try testing.expectEqual(@as(u32, 32), cm.cosize());
    try testing.expectEqual(@as(u32, 14), cm.offset(.{ 2, 3 }));

    // Empty layout edge case.
    const empty = comptime Layout(2).rowMajor(.{ 0, 8 });
    try testing.expectEqual(@as(u32, 0), empty.size());
    try testing.expectEqual(@as(u32, 0), empty.cosize());

    // 3. Explicit checkedOffset bounds and overflow guards.
    try testing.expectEqual(@as(u32, 19), try rm.checkedOffset(.{ 2, 3 }));
    try testing.expectError(error.OutOfBounds, rm.checkedOffset(.{ 4, 0 }));
    try testing.expectError(error.OutOfBounds, rm.checkedOffset(.{ 0, 8 }));
    const huge: Layout(2) = .{ .shape = .{ 4, 4 }, .stride = .{ std.math.maxInt(u32), 1 } };
    try testing.expectError(error.Overflow, huge.checkedOffset(.{ 2, 0 }));

    // 4. logicalDivide2D splits (M, N) into (tile_m, tile_n, grid_m, grid_n) preserving offsets.
    const big = comptime Layout(2).rowMajor(.{ 32, 32 });
    const divided = comptime big.logicalDivide2D(.{ 8, 4 });
    try testing.expectEqualSlices(u32, &.{ 8, 4, 4, 8 }, &divided.shape);
    try testing.expectEqualSlices(u32, &.{ 32, 1, 256, 4 }, &divided.stride);
    try testing.expectEqual(@as(u32, 1024), divided.size());
    try testing.expectEqual(@as(u32, 1024), divided.cosize());
    for (0..4) |gm| {
        for (0..8) |gn| {
            for (0..8) |tm| {
                for (0..4) |tn| {
                    const got = divided.offset(.{ @intCast(tm), @intCast(tn), @intCast(gm), @intCast(gn) });
                    const exp = big.offset(.{ @intCast(gm * 8 + tm), @intCast(gn * 4 + tn) });
                    try testing.expectEqual(exp, got);
                }
            }
        }
    }

    // Swizzled logicalDivide2D preserves identical swizzled mapping.
    const big_swz = comptime big.withSwizzle(swz_505);
    const div_swz = comptime big_swz.logicalDivide2D(.{ 8, 4 });
    for (0..4) |gm| {
        for (0..8) |gn| {
            const got = div_swz.offset(.{ 3, 2, @intCast(gm), @intCast(gn) });
            const exp = big_swz.offset(.{ @intCast(gm * 8 + 3), @intCast(gn * 4 + 2) });
            try testing.expectEqual(exp, got);
        }
    }

    // 5. localPartition2D assigns every element of a 16x16 tile to exactly one thread.
    const tile16 = comptime Layout(2).rowMajor(.{ 16, 16 });
    var seen: [256]u32 = @splat(0);
    for (0..16) |tid_usize| {
        const tid: u32 = @intCast(tid_usize);
        const part = tile16.localPartition2D(.{ 4, 4 }, tid);
        try testing.expectEqual(@as(u32, tid / 4), part.base_coords[0]);
        try testing.expectEqual(@as(u32, tid % 4), part.base_coords[1]);
        try testing.expectEqualSlices(u32, &.{ 4, 4 }, &part.sub_layout.shape);
        try testing.expectEqualSlices(u32, &.{ 64, 4 }, &part.sub_layout.stride);
        for (0..4) |lm| {
            for (0..4) |ln| {
                const idx = part.base_offset + part.sub_layout.offset(.{ @intCast(lm), @intCast(ln) });
                try testing.expect(idx < 256);
                seen[idx] += 1;
            }
        }
    }
    for (seen) |cnt| try testing.expectEqual(@as(u32, 1), cnt);

    // 6. Compile-time shared-memory bank-conflict analyzer on 32x32 f32 tile (32 banks x 4B).
    const colAccess = struct {
        fn at(lane: u32) [2]u32 {
            return .{ lane, 0 };
        }
    }.at;
    const rowAccess = struct {
        fn at(lane: u32) [2]u32 {
            return .{ 0, lane };
        }
    }.at;
    const bcastAccess = struct {
        fn at(_: u32) [2]u32 {
            return .{ 0, 0 };
        }
    }.at;
    const colTile = comptime Layout(2).rowMajor(.{ 32, 32 });
    const cf_row = comptime colTile.bankConflictFactor(4, 32, 4, rowAccess);
    const cf_bcast = comptime colTile.bankConflictFactor(4, 32, 4, bcastAccess);
    const cf_col_raw = comptime colTile.bankConflictFactor(4, 32, 4, colAccess);
    const cf_col_8_raw = comptime colTile.bankConflictFactorForLanes(8, 4, 32, 4, colAccess);
    const cf_col_swz505 = comptime colTile.withSwizzle(swz_505).bankConflictFactor(4, 32, 4, colAccess);
    const cf_col_8_swz323 = comptime colTile.withSwizzle(swz_323).bankConflictFactorForLanes(8, 4, 32, 4, colAccess);
    const cf_col_32_swz333 = comptime colTile.withSwizzle(swz_333).bankConflictFactor(4, 32, 4, colAccess);
    const cf_col_8_swz333 = comptime colTile.withSwizzle(swz_333).bankConflictFactorForLanes(8, 4, 32, 4, colAccess);

    try testing.expectEqual(@as(u32, 1), cf_row);
    try testing.expectEqual(@as(u32, 1), cf_bcast);
    try testing.expectEqual(@as(u32, 32), cf_col_raw);
    try testing.expectEqual(@as(u32, 8), cf_col_8_raw);
    try testing.expectEqual(@as(u32, 1), cf_col_swz505);
    try testing.expectEqual(@as(u32, 1), cf_col_8_swz323);
    // Exact CuTe formula: Swizzle(3,3,3) leaves bit 5 untouched modulo 32 banks of 4B,
    // cutting 32-way -> 8-way (32 lanes) and 8-way -> 2-way (8 lanes).
    try testing.expectEqual(@as(u32, 8), cf_col_32_swz333);
    try testing.expectEqual(@as(u32, 2), cf_col_8_swz333);

    // On 8-bank 8-byte chunks with stride 64 (8x64 row-major), Swizzle(3,3,3) is 1-way conflict-free!
    const chunkTile = comptime Layout(2).rowMajor(.{ 8, 64 }).withSwizzle(swz_333);
    const cf_chunk_swz333 = comptime chunkTile.bankConflictFactorForLanes(8, 1, 8, 8, colAccess);
    const cf_chunk_raw = comptime Layout(2).rowMajor(.{ 8, 64 }).bankConflictFactorForLanes(8, 1, 8, 8, colAccess);
    try testing.expectEqual(@as(u32, 8), cf_chunk_raw);
    try testing.expectEqual(@as(u32, 1), cf_chunk_swz333);

    // Round 1 finding #4: swizzled non-power-of-two cosize must bound every valid swizzled offset.
    const swz_152 = comptime Swizzle.init(1, 5, 2);
    const non_pow2 = comptime Layout(2).rowMajor(.{ 5, 33 }).withSwizzle(swz_152);
    const got_np2 = non_pow2.offset(.{ 4, 27 });
    try testing.expectEqual(@as(u32, 191), got_np2);
    try testing.expect(got_np2 < non_pow2.cosize());

    // Round 1 finding #6: localPartition2D leaves sub_layout unswizzled so base_offset + sub_layout.offset is safe.
    const swz_tile16 = comptime tile16.withSwizzle(Swizzle.init(4, 0, 4));
    const swz_part = swz_tile16.localPartition2D(.{ 4, 4 }, 5);
    try testing.expectEqual(Swizzle.none, swz_part.sub_layout.swizzle);

    // Round 1 finding #8: multi-word bank conflicts (12B elements spanning 4B banks:
    // lane 0 at byte 0 hits banks {0,1,2}, lane 1 at byte 120 hits banks {30,31,0} —
    // distinct starting banks 0 vs 30, colliding on bank 0 in the last word!).
    const multiWordAccess = struct {
        fn at(lane: u32) [1]u32 {
            return if (lane == 0) .{0} else .{10};
        }
    }.at;
    const elemLine = comptime Layout(1).rowMajor(.{32});
    try testing.expectEqual(
        @as(u32, 2),
        comptime elemLine.bankConflictFactorForLanes(2, 12, 32, 4, multiWordAccess),
    );

    // Round 1 finding #8: Layout.size() checks zero dims before multiplying to avoid spurious overflow.
    const zero_after_big: Layout(3) = .{ .shape = .{ 65536, 65536, 0 }, .stride = .{ 0, 0, 1 } };
    try testing.expectEqual(@as(u32, 0), zero_after_big.size());
}

test "gpu: SimGpu importHostBuffer alignment guards, execution, and caller ownership" {
    const gpa = testing.allocator;
    var dev = try Device.initSim(gpa, .{ .strategy = .fifo });
    defer dev.deinit();

    const info = dev.deviceInfo();
    try testing.expect(info.has_external_memory_host);
    try testing.expectEqual(@as(u64, 4096), info.min_host_import_align);

    const align_bytes: usize = @intCast(info.min_host_import_align);
    const backing = try gpa.alignedAlloc(u8, .fromByteUnits(4096), align_bytes * 3);
    defer gpa.free(backing);
    @memset(backing, 0);

    // Misaligned pointer, misaligned length, and invalid host-import usage flags must fail cleanly.
    try testing.expectError(error.UnsupportedAlignment, dev.importHostBuffer(u8, backing[4 .. 4 + align_bytes], .{}));
    try testing.expectError(error.UnsupportedAlignment, dev.importHostBuffer(u8, backing[0 .. align_bytes - 1], .{}));
    try testing.expectError(
        error.UnsupportedNonCoherentMapping,
        dev.importHostBuffer(u8, backing[0..align_bytes], .{ .host_visible = true, .host_coherent = false }),
    );
    try testing.expectError(
        error.UnsupportedHostImportUsage,
        dev.importHostBuffer(u8, backing[0..align_bytes], .{ .host_visible = false, .host_coherent = false }),
    );

    // Zero-length import and zero-sized element type are safe empty handles that do not touch backing RAM.
    var empty = try dev.importHostBuffer(u8, backing[4..4], .{});
    try testing.expectEqual(@as(u64, 0), empty.backend_handle);
    try testing.expectEqual(@as(usize, 0), empty.byteSize());
    dev.freeBuffer(u8, &empty);

    const Zst = struct {};
    var zst_items: [8]Zst = @splat(.{});
    var zst_buf = try dev.importHostBuffer(Zst, &zst_items, .{});
    try testing.expectEqual(@as(u64, 0), zst_buf.backend_handle);
    try testing.expectEqual(@as(usize, 0), zst_buf.byteSize());
    try testing.expectEqual(@as(usize, 8), zst_buf.len);
    dev.freeBuffer(Zst, &zst_buf);

    // Over-aligned type (> min_host_import_align) must return a device address aligned to @alignOf(T).
    const Page8K = extern struct { data: [8192]u8 align(8192) };
    const over_backing = try gpa.alignedAlloc(Page8K, .fromByteUnits(8192), 1);
    defer gpa.free(over_backing);
    var over_buf = try dev.importHostBuffer(Page8K, over_backing, .{});
    try testing.expectEqual(@as(u64, 0), over_buf.devicePtr().addr % @alignOf(Page8K));
    dev.freeBuffer(Page8K, &over_buf);

    const n: u32 = @intCast(align_bytes / @sizeOf(f32));
    const a_scalar: f32 = 2.5;
    const x_host = std.mem.bytesAsSlice(f32, @as([]align(4096) u8, @alignCast(backing[0..align_bytes])));
    const y_host = std.mem.bytesAsSlice(f32, @as([]align(4096) u8, @alignCast(backing[align_bytes .. align_bytes * 2])));
    const keep_host = std.mem.bytesAsSlice(f32, @as([]align(4096) u8, @alignCast(backing[align_bytes * 2 .. align_bytes * 3])));
    for (0..n) |i| {
        x_host[i] = @as(f32, @floatFromInt(i % 127)) - 63.0;
        y_host[i] = @as(f32, @floatFromInt(i % 53)) * 0.5;
        keep_host[i] = 7.0;
    }

    var x_buf = try dev.importHostBuffer(f32, x_host, .{});
    defer dev.freeBuffer(f32, &x_buf);
    var y_buf = try dev.importHostBuffer(f32, y_host, .{});
    const stale_y_ptr = y_buf.devicePtr();
    // Intentionally leave `keep_buf` live until `dev.deinit()` to verify deinit does not free caller memory.
    const keep_buf = try dev.importHostBuffer(f32, keep_host, .{});
    try testing.expect(keep_buf.mappedSlice().ptr == keep_host.ptr);
    try testing.expect(x_buf.mappedSlice().ptr == x_host.ptr);
    try testing.expect(y_buf.mappedSlice().ptr == y_host.ptr);

    var saxpy_pipe = try dev.createComputePipeline(.{
        .sim = .{
            .kernel = simSaxpyKernel,
            .workgroup_dim = DispatchDims.linear(64),
            .push_const_size = @sizeOf(SaxpyPush),
        },
    });
    defer dev.destroyPipeline(&saxpy_pipe);

    var cmd = try dev.beginCmd();
    try cmd.dispatch(saxpy_pipe, DispatchDims.linear(@divCeil(n, 64)), SaxpyPush{
        .x_ptr = x_buf.devicePtr(),
        .y_ptr = y_buf.devicePtr(),
        .a = a_scalar,
        .n = n,
    });
    try dev.endCmd(&cmd);
    const ticket = try dev.submit(&cmd);
    try dev.awaitTimeline(ticket);

    for (0..n) |i| {
        const exp: f32 = a_scalar * x_host[i] + @as(f32, @floatFromInt(i % 53)) * 0.5;
        try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(y_host[i])));
        try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(y_buf.mappedSlice()[i])));
    }

    // Freeing the imported handle must leave caller memory valid and tombstone the device pointer.
    dev.freeBuffer(f32, &y_buf);
    try testing.expectEqual(@as(u64, 0), y_buf.backend_handle);
    y_host[0] = 42.0;
    try testing.expectEqual(@as(f32, 42.0), y_host[0]);

    // Re-allocating after freeing an imported buffer must cleanly clear `is_host_imported`
    // and let `SimGpu` own and free the new allocation without leaking.
    var owned_after_import = try dev.allocBuffer(f32, 64, .{});
    owned_after_import.mappedSlice()[0] = 9.0;
    dev.freeBuffer(f32, &owned_after_import);

    var read_pipe = try dev.createComputePipeline(.{
        .sim = .{
            .kernel = simOobReadKernel,
            .workgroup_dim = DispatchDims.linear(1),
            .push_const_size = @sizeOf(DevicePtr(f32)),
        },
    });
    defer dev.destroyPipeline(&read_pipe);
    var uaf_cmd = try dev.beginCmd();
    try uaf_cmd.dispatch(read_pipe, DispatchDims.linear(1), stale_y_ptr);
    try dev.endCmd(&uaf_cmd);
    try testing.expectError(error.GpuUseAfterFree, dev.submit(&uaf_cmd));
}

test "gpu: live AMD RADV Vulkan 1.4 VK_EXT_external_memory_host SAXPY and caller ownership" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    const gpa = testing.allocator;
    const n: u32 = 65536;
    const buf_bytes: usize = @as(usize, n) * @sizeOf(f32);
    const a_scalar: f32 = 3.25;

    // Declare host mapping before `vk_dev` so LIFO defers destroy Vulkan handles before `munmap`.
    const map_bytes: usize = buf_bytes * 3 + 4096;
    const host_map = try std.posix.mmap(
        null,
        map_bytes,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(host_map);

    var vk_dev = try Device.initVulkan(gpa, .{});
    defer vk_dev.deinit();

    const info = vk_dev.deviceInfo();
    std.debug.print(
        "\n[LIVE VULKAN HOST IMPORT] has_ext={} min_align={d}\n",
        .{ info.has_external_memory_host, info.min_host_import_align },
    );
    if (!info.has_external_memory_host) return error.SkipZigTest;
    try testing.expect(info.min_host_import_align > 0);
    try testing.expect(std.math.isPowerOfTwo(info.min_host_import_align));
    const min_align: usize = @intCast(info.min_host_import_align);
    try testing.expect(buf_bytes % min_align == 0);

    // Alignment, coherence, and host-visibility guards on live Vulkan backend.
    if (min_align > 1) {
        try testing.expectError(
            error.UnsupportedAlignment,
            vk_dev.importHostBuffer(u8, host_map[1 .. 1 + min_align], .{}),
        );
        try testing.expectError(
            error.UnsupportedAlignment,
            vk_dev.importHostBuffer(u8, host_map[0 .. min_align - 1], .{}),
        );
    }
    try testing.expectError(
        error.UnsupportedNonCoherentMapping,
        vk_dev.importHostBuffer(u8, host_map[0..min_align], .{ .host_visible = true, .host_coherent = false }),
    );
    try testing.expectError(
        error.UnsupportedHostImportUsage,
        vk_dev.importHostBuffer(u8, host_map[0..min_align], .{ .host_visible = false, .host_coherent = false }),
    );

    // Zero-length import and zero-sized element type are safe no-op handles on Vulkan.
    var empty_vk = try vk_dev.importHostBuffer(u8, host_map[4..4], .{});
    try testing.expectEqual(@as(u64, 0), empty_vk.backend_handle);
    vk_dev.freeBuffer(u8, &empty_vk);
    const Zst = struct {};
    var zst_items: [4]Zst = @splat(.{});
    var zst_vk = try vk_dev.importHostBuffer(Zst, &zst_items, .{});
    try testing.expectEqual(@as(u64, 0), zst_vk.backend_handle);
    try testing.expectEqual(@as(usize, 4), zst_vk.len);
    vk_dev.freeBuffer(Zst, &zst_vk);

    const x_host = std.mem.bytesAsSlice(f32, @as([]align(4096) u8, @alignCast(host_map[0..buf_bytes])));
    const y_host = std.mem.bytesAsSlice(f32, @as([]align(4096) u8, @alignCast(host_map[buf_bytes .. buf_bytes * 2])));
    const copy_host = std.mem.bytesAsSlice(f32, @as([]align(4096) u8, @alignCast(host_map[buf_bytes * 2 .. buf_bytes * 3])));
    for (0..n) |i| {
        const fi: f32 = @floatFromInt(@as(i32, @intCast(i % 1024)) - 512);
        x_host[i] = fi * 0.25 + 1.0;
        y_host[i] = @as(f32, @floatFromInt(i % 251)) * 0.5;
        copy_host[i] = -777.0;
    }

    var x_buf = try vk_dev.importHostBuffer(f32, x_host, .{});
    defer vk_dev.freeBuffer(f32, &x_buf);
    var y_buf = try vk_dev.importHostBuffer(f32, y_host, .{});
    // Intentionally leave `copy_buf` live until `vk_dev.deinit()` to verify deinit never unmaps/frees caller RAM.
    const copy_buf = try vk_dev.importHostBuffer(f32, copy_host, .{});
    try testing.expect(x_buf.mappedSlice().ptr == x_host.ptr);
    try testing.expect(y_buf.mappedSlice().ptr == y_host.ptr);
    try testing.expect(copy_buf.mappedSlice().ptr == copy_host.ptr);

    const spirv_words = try buildSaxpySpirv(gpa);
    defer gpa.free(spirv_words);
    var vk_pipe = try vk_dev.createComputePipeline(.{
        .spirv = .{
            .words = spirv_words,
            .entry_point = "main",
            .push_const_size = @sizeOf(SaxpyPush),
        },
    });
    defer vk_dev.destroyPipeline(&vk_pipe);

    var cmd = try vk_dev.beginCmd();
    try cmd.dispatch(vk_pipe, DispatchDims.linear(@divCeil(n, 64)), SaxpyPush{
        .x_ptr = x_buf.devicePtr(),
        .y_ptr = y_buf.devicePtr(),
        .a = a_scalar,
        .n = n,
    });
    try cmd.barrier(.compute_to_transfer);
    try cmd.copyBytes(copy_buf.devicePtr().cast(u8), y_buf.devicePtr().cast(u8), buf_bytes);
    try vk_dev.endCmd(&cmd);
    const ticket = try vk_dev.submit(&cmd);
    try vk_dev.awaitTimeline(ticket);

    for (0..n) |i| {
        const exp: f32 = a_scalar * x_host[i] + @as(f32, @floatFromInt(i % 251)) * 0.5;
        const exp_bits: u32 = @bitCast(exp);
        try testing.expectEqual(exp_bits, @as(u32, @bitCast(y_host[i])));
        try testing.expectEqual(exp_bits, @as(u32, @bitCast(copy_host[i])));
    }

    // Freeing `y_buf` destroys only the VkBuffer/VkDeviceMemory handle, leaving `y_host` intact.
    vk_dev.freeBuffer(f32, &y_buf);
    try testing.expectEqual(@as(u64, 0), y_buf.backend_handle);
    const sentinel_bits: u32 = @bitCast(@as(f32, 1234.5));
    y_host[0] = 1234.5;
    try testing.expectEqual(sentinel_bits, @as(u32, @bitCast(y_host[0])));
    try testing.expectEqual(@as(u32, @bitCast(copy_host[0])), @as(u32, @bitCast(a_scalar * x_host[0])));

    // Reusing a freed host-imported slot for a normal `allocBuffer` must clear `is_host_imported`
    // and unmap/free normally without touching `y_host`.
    var normal_buf = try vk_dev.allocBuffer(f32, 64, .{});
    normal_buf.mappedSlice()[0] = 55.0;
    try testing.expectEqual(@as(f32, 55.0), normal_buf.mappedSlice()[0]);
    vk_dev.freeBuffer(f32, &normal_buf);
    try testing.expectEqual(sentinel_bits, @as(u32, @bitCast(y_host[0])));

    std.debug.print(
        "[LIVE VULKAN HOST IMPORT] SAXPY N={d} + copy over mmap host RAM: 100% bit-exact!\n",
        .{n},
    );
}

test "gpu.vulkan: selectImportMemoryTypeFlags enforces HOST_VISIBLE|HOST_COHERENT and skips AMD uncached" {
    const dev_local: u32 = 0x0001;
    const host_vis: u32 = 0x0002;
    const host_coh: u32 = 0x0004;
    const host_cached: u32 = 0x0008;
    const amd_uncached: u32 = 0x0080;

    // Prefers cached coherent type over AMD uncached and over non-cached coherent.
    const mixed = [_]u32{
        dev_local, // 0: non-host-visible (must never be picked)
        host_vis, // 1: non-coherent (must never be picked)
        host_vis | host_coh | host_cached | amd_uncached, // 2: coherent cached but AMD uncached
        host_vis | host_coh | host_cached, // 3: preferred
    };
    try testing.expectEqual(@as(u32, 3), try gpu.vulkan.selectImportMemoryTypeFlags(&mixed, 0b1111));

    // Falls back to AMD uncached coherent type rather than picking non-host-visible or non-coherent!
    const only_uncached_coherent = [_]u32{
        dev_local, // 0: non-host-visible
        host_vis, // 1: non-coherent
        host_vis | host_coh | host_cached | amd_uncached, // 2: only coherent host-visible option
    };
    try testing.expectEqual(@as(u32, 2), try gpu.vulkan.selectImportMemoryTypeFlags(&only_uncached_coherent, 0b111));

    // Rejects when only non-host-visible or non-coherent types are compatible.
    const incompatible = [_]u32{
        dev_local,
        host_vis,
        dev_local | host_vis,
    };
    try testing.expectError(error.VulkanNoMemoryType, gpu.vulkan.selectImportMemoryTypeFlags(&incompatible, 0b111));
}
