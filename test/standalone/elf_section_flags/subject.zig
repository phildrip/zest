pub export var g_init: u64 = 0x1234_5678;
pub export var g_zero: [64]u8 = @splat(0);
pub export const g_ro: [4]u64 = .{ 1, 2, 3, 4 };

export fn alpha(x: u64) callconv(.c) u64 {
    return x + g_init;
}

export fn beta(x: u64) callconv(.c) u64 {
    return alpha(x) ^ g_ro[x & 3] ^ g_zero[x & 63];
}
