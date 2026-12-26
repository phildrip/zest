const std = @import("std");
const elf = std.elf;

const Counts = struct {
    text: usize = 0,
    text_split: usize = 0,
    data: usize = 0,
    data_split: usize = 0,
    rodata: usize = 0,
    rodata_split: usize = 0,
    rodata_writable: usize = 0,
    relro: usize = 0,
    relro_split: usize = 0,
    bss: usize = 0,
    bss_split: usize = 0,
    found_ro_uav_in_rodata: bool = false,
};

fn countSections(io: std.Io, arena: std.mem.Allocator, path: []const u8) !Counts {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(64 * 1024 * 1024));
    if (bytes.len < @sizeOf(elf.Elf64_Ehdr)) return error.InvalidElf;
    const ehdr = std.mem.bytesAsValue(elf.Elf64_Ehdr, bytes[0..@sizeOf(elf.Elf64_Ehdr)]);
    if (!std.mem.eql(u8, ehdr.e_ident[0..4], elf.MAGIC)) return error.InvalidElf;

    const shdrs_start: usize = @intCast(ehdr.e_shoff);
    const shdrs_len: usize = @as(usize, ehdr.e_shnum) * @sizeOf(elf.Elf64_Shdr);
    const shdrs = std.mem.bytesAsSlice(elf.Elf64_Shdr, bytes[shdrs_start..][0..shdrs_len]);
    const shstr_shdr = shdrs[ehdr.e_shstrndx];
    const shstrtab = bytes[@intCast(shstr_shdr.sh_offset)..][0..@intCast(shstr_shdr.sh_size)];

    var counts: Counts = .{};
    for (shdrs) |shdr| {
        const name = std.mem.sliceTo(shstrtab[shdr.sh_name..], 0);
        if (std.mem.eql(u8, name, ".text")) {
            counts.text += 1;
        } else if (std.mem.startsWith(u8, name, ".text.")) {
            counts.text_split += 1;
        } else if (std.mem.eql(u8, name, ".rodata")) {
            counts.rodata += 1;
            if ((shdr.sh_flags & elf.SHF_WRITE) != 0) counts.rodata_writable += 1;
            const sec_bytes = bytes[@intCast(shdr.sh_offset)..][0..@intCast(shdr.sh_size)];
            if (std.mem.indexOf(u8, sec_bytes, "hello_rodata") != null) {
                counts.found_ro_uav_in_rodata = true;
            }
        } else if (std.mem.startsWith(u8, name, ".rodata.")) {
            counts.rodata_split += 1;
            if ((shdr.sh_flags & elf.SHF_WRITE) != 0) counts.rodata_writable += 1;
        } else if (std.mem.eql(u8, name, ".data.rel.ro")) {
            counts.relro += 1;
        } else if (std.mem.startsWith(u8, name, ".data.rel.ro.")) {
            counts.relro_split += 1;
        } else if (std.mem.eql(u8, name, ".data")) {
            counts.data += 1;
        } else if (std.mem.startsWith(u8, name, ".data.")) {
            counts.data_split += 1;
        } else if (std.mem.eql(u8, name, ".bss")) {
            counts.bss += 1;
        } else if (std.mem.startsWith(u8, name, ".bss.")) {
            counts.bss_split += 1;
        }
    }
    return counts;
}

/// Asserts section-splitting behavior across all 4 combinations of
/// `-fno-function-sections` and `-fno-data-sections`.
pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 5) return error.BadUsage;

    const c_default = try countSections(io, arena, args[1]);
    const c_nofunc = try countSections(io, arena, args[2]);
    const c_nodata = try countSections(io, arena, args[3]);
    const c_neither = try countSections(io, arena, args[4]);

    // Default preserves PR #16 per-nav section splitting for GC sections, with
    // non-reloc `const` data and anonymous reloc-free UAVs in read-only `.rodata`
    // (never corrupted to `SHF_WRITE` by a subsequent `linksection(".rodata")` const!)
    // and reloc-bearing `const`/UAV in `.data.rel.ro`.
    if (c_default.text_split == 0 or c_default.data_split == 0 or c_default.rodata_split == 0 or
        c_default.rodata == 0 or !c_default.found_ro_uav_in_rodata or
        c_default.rodata_writable != 0 or c_default.relro == 0 or c_default.relro_split == 0 or c_default.bss_split == 0)
    {
        std.log.err("default build lost per-nav section splitting or rodata/uav placement: {any}", .{c_default});
        return error.DefaultSplittingBroken;
    }

    // `-fno-function-sections`: unified `.text`, data remains split.
    if (c_nofunc.text != 1 or c_nofunc.text_split != 0 or c_nofunc.data_split == 0 or
        c_nofunc.rodata_split == 0 or c_nofunc.rodata_writable != 0 or c_nofunc.relro_split == 0)
    {
        std.log.err("-fno-function-sections mismatch: {any}", .{c_nofunc});
        return error.NoFunctionSectionsBroken;
    }

    // `-fno-data-sections`: functions remain split, data/rodata/relro/bss unified.
    if (c_nodata.text_split == 0 or c_nodata.data != 1 or c_nodata.data_split != 0 or
        c_nodata.rodata != 1 or c_nodata.rodata_split != 0 or c_nodata.rodata_writable != 0 or
        c_nodata.relro != 1 or c_nodata.relro_split != 0 or c_nodata.bss != 1 or c_nodata.bss_split != 0)
    {
        std.log.err("-fno-data-sections mismatch: {any}", .{c_nodata});
        return error.NoDataSectionsBroken;
    }

    // Both flags: zero split sections across text, data, rodata, relro, and bss.
    if (c_neither.text != 1 or c_neither.text_split != 0 or
        c_neither.data != 1 or c_neither.data_split != 0 or
        c_neither.rodata != 1 or c_neither.rodata_split != 0 or c_neither.rodata_writable != 0 or
        c_neither.relro != 1 or c_neither.relro_split != 0 or
        c_neither.bss != 1 or c_neither.bss_split != 0)
    {
        std.log.err("-fno-function-sections -fno-data-sections mismatch: {any}", .{c_neither});
        return error.NoBothSectionsBroken;
    }
}
