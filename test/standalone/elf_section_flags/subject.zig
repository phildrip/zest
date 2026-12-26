pub export var g_init: u64 = 0x1234_5678;
pub export var g_zero: [64]u8 = @splat(0);
pub export const g_ro: [4]u64 = .{ 1, 2, 3, 4 };
pub export const g_relro: *const u64 = &g_ro[0];
// Declared AFTER `g_ro` so `sectionByName(".rodata")` hits an existing read-only section;
// must NOT OR `SHF_WRITE` onto `.rodata`.
pub export const g_ro_linksec: [2]u32 linksection(".rodata") = .{ 0xdead_beef, 0xcafe_babe };

export fn alpha(x: u64) callconv(.c) u64 {
    return x + g_init;
}

export fn beta(x: u64) callconv(.c) u64 {
    // Anonymous reloc-free UAV (bytes) -> `.rodata`, and reloc-bearing UAV (fn ptr table) -> `.data.rel.ro`.
    const ro_uav = &[_]u8{ 'h', 'e', 'l', 'l', 'o', '_', 'r', 'o', 'd', 'a', 't', 'a' };
    const rel_uav = &[_]*const fn (u64) callconv(.c) u64{ &alpha, &beta };
    const fp = rel_uav[x & 1];
    return fp(x) ^ g_ro[x & 3] ^ g_relro.* ^ g_ro_linksec[x & 1] ^ ro_uav[x % ro_uav.len] ^ g_zero[x & 63];
}
