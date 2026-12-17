//! Thin `wasm32-freestanding` ABI shim exporting linear-memory entry points to
//! browser JavaScript while delegating all logic to pure Core `.zest` (`zest_demo.zest`).
//!
//! Why: Core `.zest` forbids mutable globals and raw multi-item pointers (`[*]u8`).
//! Isolating the static linear-memory buffer and `export fn` shims in this plain `.zig`
//! file mirrors Zest's file-level `.zest` / `.zig` trust boundary.
//!
//! How: Every exported function validates/clamps buffer lengths against `buf_capacity`
//! and forwards bounded `[]const u8` slices or `*demo.SlotMap` borrows to `zest_demo.zest`.

const demo = @import("zest_demo.zest");

/// Size of the static linear-memory scratch buffer shared with JavaScript (64 KiB).
const buf_capacity: usize = 65536;

/// Module-level SlotMap instance backing the interactive ABA visualizer.
var slot_map: demo.SlotMap = demo.SlotMap.init();

/// Static 64 KiB scratch buffer written by JS (`Uint8Array` view over WASM memory)
/// and read by the Core `.zest` CRC32 / FNV-1a / UTF-8 kernels.
var scratch_buf: [buf_capacity]u8 = @splat(0);

fn boundedSlice(len: u32) []const u8 {
    const n: usize = @min(@as(usize, len), buf_capacity);
    return scratch_buf[0..n];
}

/// Resets the 16-slot `SlotMap` to its initial empty state (all slots `gen = 1`).
pub export fn slotmap_reset() void {
    slot_map.reset();
}

/// Allocates a slot storing `val` and returns its packed `Handle` `(gen << 20) | idx`,
/// or `0xFFFF_FFFF` if no reusable slot is available.
pub export fn slotmap_alloc(val: u32) u32 {
    return slot_map.alloc(val);
}

/// Frees `handle` if live and generation-matched. Returns `1` on success, `0` if stale.
pub export fn slotmap_free(handle: u32) u32 {
    return if (slot_map.free(handle)) 1 else 0;
}

/// Looks up `handle`. Returns stored `val >= 0` if live, or `-1` if stale/ABA-rejected.
pub export fn slotmap_get(handle: u32) i64 {
    return slot_map.get(handle);
}

/// Returns packed slot state `(occupied << 44) | (gen << 32) | val`, or `0` if OOB.
pub export fn slotmap_slot_state(idx: u32) u64 {
    return slot_map.slotState(idx);
}

/// Returns the linear-memory pointer to the 64 KiB scratch buffer.
pub export fn zest_buf_ptr() [*]u8 {
    return &scratch_buf;
}

/// Returns the scratch buffer capacity in bytes (`65536`).
pub export fn zest_buf_cap() u32 {
    return @intCast(buf_capacity);
}

/// Computes IEEE 802.3 CRC32 over `scratch_buf[0..min(len, 65536)]`.
pub export fn zest_crc32(len: u32) u32 {
    return demo.crc32(boundedSlice(len));
}

/// Computes 64-bit FNV-1a over `scratch_buf[0..min(len, 65536)]`.
pub export fn zest_fnv1a(len: u32) u64 {
    return demo.fnv1a64(boundedSlice(len));
}

/// Validates UTF-8 over `scratch_buf[0..min(len, 65536)]`. Returns `1` if valid, `0` otherwise.
pub export fn zest_utf8_valid(len: u32) u32 {
    return if (demo.utf8Valid(boundedSlice(len))) 1 else 0;
}

/// Runs `rounds` sequential IEEE CRC32 passes over `scratch_buf[0..min(len, 65536)]`.
pub export fn zest_bench_crc32(len: u32, rounds: u32) u32 {
    return demo.benchCrc32(boundedSlice(len), rounds);
}
