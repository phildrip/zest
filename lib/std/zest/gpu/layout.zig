//! Pure-Zig `comptime` CuTe/Mojo-style `Layout`, `Swizzle`, and `Tile` algebra.
//!
//! Why: Provides zero-overhead, compile-time layout transformations (`logicalDivide2D`,
//! `localPartition2D`), XOR bank-conflict swizzling (`Swizzle`), and static shared-memory
//! bank-conflict verification (`bankConflictFactor`) with no runtime metadata or allocations.
//!
//! How: All shape/stride/swizzle descriptors are plain flat value structs evaluated at
//! compile time when passed as `comptime`, so `offset` lowers directly to shift/xor/mad
//! arithmetic and `bankConflictFactor` statically proves bank conflicts before GPU launch.

const std = @import("../../std.zig");
const assert = std.debug.assert;

/// CuTe-style XOR swizzle descriptor mapping logical offsets to conflict-free slots.
///
/// Computes `offset ^ ((offset >> shift) & (((1 << bits) - 1) << base))`, which XORs
/// source bitfield `[base + shift, base + shift + bits)` into `[base, base + bits)`.
/// Requiring `shift >= bits` guarantees the two bitfields are disjoint, making `apply`
/// a bijective involution (`swz.apply(swz.apply(x)) == x`).
pub const Swizzle = struct {
    /// Number of bits XORed (`0` disables swizzling).
    bits: u5,
    /// Lowest destination bit index modified by the swizzle.
    base: u5,
    /// Distance between destination bits and the higher source bits XORed into them.
    shift: u5,

    /// Identity swizzle leaving all offsets unchanged.
    pub const none: Swizzle = .{ .bits = 0, .base = 0, .shift = 0 };

    /// Constructs a validated, bijective 32-bit XOR swizzle descriptor.
    pub fn init(bits: u5, base: u5, shift: u5) Swizzle {
        if (bits == 0) return .none;
        assert(shift >= bits);
        assert(@as(u32, base) + @as(u32, bits) <= 32);
        assert(@as(u32, base) + @as(u32, shift) + @as(u32, bits) <= 32);
        return .{ .bits = bits, .base = base, .shift = shift };
    }

    /// Applies the XOR swizzle transform to `offset`.
    pub inline fn apply(self: Swizzle, offset: u32) u32 {
        if (self.bits == 0) return offset;
        const mask_bits: u32 = (@as(u32, 1) << self.bits) - 1;
        const dst_mask: u32 = mask_bits << self.base;
        return offset ^ ((offset >> self.shift) & dst_mask);
    }
};

/// Result of cyclically partitioning a 2D tile across a 2D thread grid.
///
/// Adjacent threads receive adjacent columns for coalesced global/shared memory accesses,
/// and each element `(r, c)` of the parent tile maps uniquely to thread `(r % Tm, c % Tn)`.
pub const LocalPartition2D = struct {
    /// Starting `(row, col)` coordinates assigned to the thread.
    base_coords: [2]u32,
    /// Strided per-thread sub-tile layout spanning the entire parent tile disjointly.
    sub_layout: Layout(2),
    /// Linear unswizzled offset corresponding to `base_coords`.
    base_offset: u32,
};

/// Arbitrary-rank affine layout `(shape, stride)` with optional XOR `Swizzle`.
///
/// Stores flat fixed-size `[rank]u32` arrays to eliminate indirection and ensure
/// compile-time folding into immediate integer instructions inside compute kernels.
pub fn Layout(comptime rank: usize) type {
    return struct {
        const Self = @This();

        /// Logical extent along each axis.
        shape: [rank]u32,
        /// Linear element stride along each axis.
        stride: [rank]u32,
        /// Optional XOR permutation applied after affine coordinate dot-product.
        swizzle: Swizzle = .none,

        /// Constructs a row-major (last axis contiguous) layout for `shape`.
        pub fn rowMajor(comptime shape: [rank]u32) Self {
            comptime {
                var strides: [rank]u32 = @splat(0);
                var acc: u32 = 1;
                var i: usize = rank;
                while (i > 0) {
                    i -= 1;
                    strides[i] = acc;
                    acc = std.math.mul(u32, acc, shape[i]) catch
                        @compileError("Layout.rowMajor stride overflow");
                }
                return .{ .shape = shape, .stride = strides };
            }
        }

        /// Constructs a column-major (first axis contiguous) layout for `shape`.
        pub fn colMajor(comptime shape: [rank]u32) Self {
            comptime {
                var strides: [rank]u32 = @splat(0);
                var acc: u32 = 1;
                for (0..rank) |i| {
                    strides[i] = acc;
                    acc = std.math.mul(u32, acc, shape[i]) catch
                        @compileError("Layout.colMajor stride overflow");
                }
                return .{ .shape = shape, .stride = strides };
            }
        }

        /// Returns the total number of logical elements (`prod(shape)`).
        ///
        /// Scans for zero dimensions before multiplying so shapes like `.{ 65536, 65536, 0 }`
        /// return `0` without triggering spurious `u32` overflow panics.
        pub fn size(self: Self) u32 {
            if (rank == 0) return 1;
            for (0..rank) |i| {
                if (self.shape[i] == 0) return 0;
            }
            var prod: u32 = 1;
            for (0..rank) |i| {
                prod = std.math.mul(u32, prod, self.shape[i]) catch {
                    @panic("Layout.size u32 overflow");
                };
            }
            return prod;
        }

        /// Returns the codomain span (`max_reachable_offset + 1`, or `0` if empty).
        ///
        /// When a swizzle is attached, ORs `max_linear_offset` with `(1 << (msb(reachable_dst) + 1)) - 1`.
        /// Because bits strictly above `msb(reachable_dst)` are untouched by the XOR and cannot exceed
        /// `max_linear_offset`'s prefix while lower bits are bounded by all-1s, this tightly bounds
        /// every reachable swizzled offset (including non-power-of-two shapes) and stays exact for
        /// power-of-two tiles.
        pub fn cosize(self: Self) u32 {
            if (self.size() == 0) return 0;
            var max_lin: u32 = 0;
            for (0..rank) |i| {
                if (self.shape[i] <= 1) continue;
                const span = std.math.mul(u32, self.shape[i] - 1, self.stride[i]) catch {
                    @panic("Layout.cosize stride multiplication overflow");
                };
                max_lin = std.math.add(u32, max_lin, span) catch {
                    @panic("Layout.cosize offset addition overflow");
                };
            }
            var max_off: u32 = max_lin;
            if (self.swizzle.bits != 0 and max_lin != 0) {
                const bit_len: u6 = @intCast(32 - @clz(max_lin));
                const active_mask: u32 = if (bit_len == 32)
                    std.math.maxInt(u32)
                else
                    (@as(u32, 1) << @intCast(bit_len)) - 1;
                const mask_bits: u32 = (@as(u32, 1) << self.swizzle.bits) - 1;
                const dst_mask: u32 = mask_bits << self.swizzle.base;
                const reachable_dst: u32 = (active_mask >> self.swizzle.shift) & dst_mask;
                if (reachable_dst != 0) {
                    const msb_r: u5 = @intCast(31 - @clz(reachable_dst));
                    const suffix_mask: u32 = if (msb_r == 31)
                        std.math.maxInt(u32)
                    else
                        (@as(u32, 1) << (msb_r + 1)) - 1;
                    max_off = max_lin | suffix_mask;
                }
            }
            return std.math.add(u32, max_off, 1) catch {
                @panic("Layout.cosize span overflow");
            };
        }

        /// Returns a copy of this layout with `swizzle` attached.
        pub fn withSwizzle(comptime self: Self, comptime swizzle: Swizzle) Self {
            return .{
                .shape = self.shape,
                .stride = self.stride,
                .swizzle = swizzle,
            };
        }

        /// Maps in-bounds coordinates to a swizzled linear offset.
        ///
        /// Traps on out-of-bounds coordinates or arithmetic overflow in safe builds;
        /// when `self` is comptime-known, `inline` folds strides and swizzle masks to constants.
        pub inline fn offset(self: Self, coords: [rank]u32) u32 {
            var acc: u32 = 0;
            inline for (0..rank) |i| {
                assert(coords[i] < self.shape[i]);
                const term = std.math.mul(u32, coords[i], self.stride[i]) catch {
                    @panic("Layout.offset stride multiplication overflow");
                };
                acc = std.math.add(u32, acc, term) catch {
                    @panic("Layout.offset offset addition overflow");
                };
            }
            return self.swizzle.apply(acc);
        }

        /// Checked coordinate-to-offset mapping returning explicit bounds or overflow errors.
        pub fn checkedOffset(self: Self, coords: [rank]u32) error{ OutOfBounds, Overflow }!u32 {
            var acc: u32 = 0;
            for (0..rank) |i| {
                if (coords[i] >= self.shape[i]) return error.OutOfBounds;
                const term = std.math.mul(u32, coords[i], self.stride[i]) catch return error.Overflow;
                acc = std.math.add(u32, acc, term) catch return error.Overflow;
            }
            return self.swizzle.apply(acc);
        }

        /// Splits a 2D `(M, N)` layout into a 4D `(tile_m, tile_n, grid_m, grid_n)` tiled layout.
        ///
        /// Satisfies `divided.offset(.{ tm, tn, gm, gn }) == self.offset(.{ gm * tile_m + tm, gn * tile_n + tn })`
        /// identically, including when `self.swizzle` is active.
        pub fn logicalDivide2D(comptime self: Self, comptime tile_shape: [2]u32) Layout(4) {
            comptime {
                if (rank != 2) @compileError("logicalDivide2D requires a rank-2 Layout");
                if (tile_shape[0] == 0 or tile_shape[1] == 0) {
                    @compileError("logicalDivide2D tile_shape dimensions must be > 0");
                }
                if (self.shape[0] % tile_shape[0] != 0 or self.shape[1] % tile_shape[1] != 0) {
                    @compileError("logicalDivide2D tile_shape must evenly divide parent shape");
                }
                const grid_s0 = std.math.mul(u32, self.stride[0], tile_shape[0]) catch
                    @compileError("logicalDivide2D grid row stride overflow");
                const grid_s1 = std.math.mul(u32, self.stride[1], tile_shape[1]) catch
                    @compileError("logicalDivide2D grid col stride overflow");
                return .{
                    .shape = .{
                        tile_shape[0],
                        tile_shape[1],
                        self.shape[0] / tile_shape[0],
                        self.shape[1] / tile_shape[1],
                    },
                    .stride = .{
                        self.stride[0],
                        self.stride[1],
                        grid_s0,
                        grid_s1,
                    },
                    .swizzle = self.swizzle,
                };
            }
        }

        /// Cyclically partitions a 2D tile across `thread_shape` threads for thread index `tid`.
        ///
        /// Returns the thread's starting `(row, col)` coordinates, linear unswizzled `base_offset`,
        /// and strided `sub_layout`. When `self.swizzle` is active, callers must add
        /// `base_coords` to scaled sub-tile indices and evaluate via `self.offset(...)` because
        /// XOR swizzling does not distribute over addition.
        pub fn localPartition2D(comptime self: Self, comptime thread_shape: [2]u32, tid: u32) LocalPartition2D {
            comptime {
                if (rank != 2) @compileError("localPartition2D requires a rank-2 Layout");
                if (thread_shape[0] == 0 or thread_shape[1] == 0) {
                    @compileError("localPartition2D thread_shape dimensions must be > 0");
                }
                if (self.shape[0] % thread_shape[0] != 0 or self.shape[1] % thread_shape[1] != 0) {
                    @compileError("localPartition2D thread_shape must evenly divide tile shape");
                }
            }
            const total_threads = comptime std.math.mul(u32, thread_shape[0], thread_shape[1]) catch
                @compileError("localPartition2D thread count overflow");
            assert(tid < total_threads);
            const t_row = tid / thread_shape[1];
            const t_col = tid % thread_shape[1];
            const sub_s0 = comptime std.math.mul(u32, self.stride[0], thread_shape[0]) catch
                @compileError("localPartition2D sub-tile row stride overflow");
            const sub_s1 = comptime std.math.mul(u32, self.stride[1], thread_shape[1]) catch
                @compileError("localPartition2D sub-tile col stride overflow");
            comptime {
                const max_base_row = std.math.mul(u32, thread_shape[0] - 1, self.stride[0]) catch
                    @compileError("localPartition2D base row offset overflow");
                const max_base_col = std.math.mul(u32, thread_shape[1] - 1, self.stride[1]) catch
                    @compileError("localPartition2D base col offset overflow");
                _ = std.math.add(u32, max_base_row, max_base_col) catch
                    @compileError("localPartition2D base offset overflow");
            }
            const base_off = t_row * self.stride[0] + t_col * self.stride[1];
            return .{
                .base_coords = .{ t_row, t_col },
                // Keep `sub_layout` unswizzled so `base_offset + sub_layout.offset(...)` never
                // double-swizzles or drops the base-offset high bits; swizzled callers evaluate
                // `self.offset(.{ base_coords[0] + lm * Tm, base_coords[1] + ln * Tn })`.
                .sub_layout = .{
                    .shape = .{
                        self.shape[0] / thread_shape[0],
                        self.shape[1] / thread_shape[1],
                    },
                    .stride = .{ sub_s0, sub_s1 },
                    .swizzle = .none,
                },
                .base_offset = base_off,
            };
        }

        /// Computes the worst-case shared-memory bank-conflict factor over `num_banks` lanes.
        pub fn bankConflictFactor(
            comptime self: Self,
            comptime elem_bytes: u32,
            comptime num_banks: u32,
            comptime bank_width_bytes: u32,
            comptime access_fn: fn (lane: u32) [rank]u32,
        ) u32 {
            return self.bankConflictFactorForLanes(num_banks, elem_bytes, num_banks, bank_width_bytes, access_fn);
        }

        /// Computes the worst-case shared-memory bank-conflict factor across `lane_count` lanes.
        ///
        /// Covers every bank word touched by `[byte_off, byte_off + elem_bytes)` (catching
        /// multi-word and misaligned straddling conflicts) and models hardware broadcast
        /// accurately: identical `word_addr` values count once per bank across all lanes.
        /// Returns `1` when conflict-free, `k` for a `k`-way stall.
        pub fn bankConflictFactorForLanes(
            comptime self: Self,
            comptime lane_count: u32,
            comptime elem_bytes: u32,
            comptime num_banks: u32,
            comptime bank_width_bytes: u32,
            comptime access_fn: fn (lane: u32) [rank]u32,
        ) u32 {
            comptime {
                if (elem_bytes == 0 or num_banks == 0 or bank_width_bytes == 0) {
                    @compileError("bankConflictFactor parameters must be > 0");
                }
                if (lane_count == 0) return 0;

                const max_words_per_lane = (std.math.divCeil(u32, elem_bytes, bank_width_bytes) catch
                    @compileError("bankConflictFactor word-span overflow")) + 1;
                const max_seen = std.math.mul(u32, lane_count, max_words_per_lane) catch
                    @compileError("bankConflictFactor tracking capacity overflow");
                @setEvalBranchQuota(@max(10_000, max_seen * max_seen * 4));

                var seen_words: [max_seen]u32 = @splat(0);
                var seen_len: usize = 0;
                var bank_hits: [num_banks]u32 = @splat(0);

                for (0..lane_count) |lane_i| {
                    const lane: u32 = @intCast(lane_i);
                    const coords = access_fn(lane);
                    const elem_off = self.offset(coords);
                    const byte_off = std.math.mul(u32, elem_off, elem_bytes) catch
                        @compileError("bankConflictFactor byte offset overflow");
                    const end_byte = std.math.add(u32, byte_off, elem_bytes - 1) catch
                        @compileError("bankConflictFactor end byte overflow");
                    const first_word = byte_off / bank_width_bytes;
                    const last_word = end_byte / bank_width_bytes;

                    var word_addr: u32 = first_word;
                    while (true) {
                        var is_broadcast = false;
                        for (0..seen_len) |prev_i| {
                            if (seen_words[prev_i] == word_addr) {
                                is_broadcast = true;
                                break;
                            }
                        }
                        if (!is_broadcast) {
                            seen_words[seen_len] = word_addr;
                            seen_len += 1;
                            bank_hits[word_addr % num_banks] += 1;
                        }
                        if (word_addr == last_word) break;
                        word_addr += 1;
                    }
                }

                var max_way: u32 = 0;
                for (bank_hits) |hits| {
                    if (hits > max_way) max_way = hits;
                }
                return max_way;
            }
        }
    };
}
