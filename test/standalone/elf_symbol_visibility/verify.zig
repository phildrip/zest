const std = @import("std");
const elf = std.elf;

/// Verifies ELF64 `.symtab` and `.dynsym` symbol visibility for `@export`
/// symbols and `compiler_rt` memory/string primitives.
pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.BadUsage;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[1], arena, .limited(64 * 1024 * 1024));
    if (bytes.len < @sizeOf(elf.Elf64_Ehdr)) return error.InvalidElf;

    const ehdr = std.mem.bytesAsValue(elf.Elf64_Ehdr, bytes[0..@sizeOf(elf.Elf64_Ehdr)]);
    if (!std.mem.eql(u8, ehdr.e_ident[0..4], elf.MAGIC)) return error.InvalidElf;

    const shdrs_start: usize = @intCast(ehdr.e_shoff);
    const shdrs_len: usize = @as(usize, ehdr.e_shnum) * @sizeOf(elf.Elf64_Shdr);
    const shdrs = std.mem.bytesAsSlice(elf.Elf64_Shdr, bytes[shdrs_start..][0..shdrs_len]);

    var found_symtab = false;
    var found_dynsym = false;

    var symtab_hidden_vis: ?elf.STV = null;
    var symtab_protected_vis: ?elf.STV = null;
    var symtab_default_vis: ?elf.STV = null;

    var dynsym_hidden_present = false;
    var dynsym_protected_vis: ?elf.STV = null;
    var dynsym_default_vis: ?elf.STV = null;

    const forbidden_dynsym_defs = [_][]const u8{
        "memcpy",
        "memmove",
        "memset",
        "memcmp",
        "bcmp",
        "strlen",
    };

    for (shdrs) |shdr| {
        if (shdr.sh_type != elf.SHT_SYMTAB and shdr.sh_type != elf.SHT_DYNSYM) continue;
        const strtab_shdr = shdrs[shdr.sh_link];
        const strtab = bytes[@intCast(strtab_shdr.sh_offset)..][0..@intCast(strtab_shdr.sh_size)];
        const sym_bytes = bytes[@intCast(shdr.sh_offset)..][0..@intCast(shdr.sh_size)];
        const syms = std.mem.bytesAsSlice(elf.Elf64_Sym, sym_bytes);

        if (shdr.sh_type == elf.SHT_SYMTAB) {
            found_symtab = true;
            for (syms) |sym| {
                const name = std.mem.sliceTo(strtab[sym.st_name..], 0);
                const vis: elf.STV = @fromBackingInt(@intCast(@as(u3, @truncate(sym.st_other))));
                if (std.mem.eql(u8, name, "zest_test_hidden_sym")) {
                    symtab_hidden_vis = vis;
                } else if (std.mem.eql(u8, name, "zest_test_protected_sym")) {
                    symtab_protected_vis = vis;
                } else if (std.mem.eql(u8, name, "zest_test_default_sym")) {
                    symtab_default_vis = vis;
                }
            }
        } else if (shdr.sh_type == elf.SHT_DYNSYM) {
            found_dynsym = true;
            for (syms) |sym| {
                const name = std.mem.sliceTo(strtab[sym.st_name..], 0);
                const vis: elf.STV = @fromBackingInt(@intCast(@as(u3, @truncate(sym.st_other))));
                if (std.mem.eql(u8, name, "zest_test_hidden_sym")) {
                    dynsym_hidden_present = true;
                } else if (std.mem.eql(u8, name, "zest_test_protected_sym")) {
                    dynsym_protected_vis = vis;
                } else if (std.mem.eql(u8, name, "zest_test_default_sym")) {
                    dynsym_default_vis = vis;
                }
                if (sym.st_shndx != elf.SHN_UNDEF) {
                    for (forbidden_dynsym_defs) |forbidden| {
                        if (std.mem.eql(u8, name, forbidden)) {
                            std.log.err("compiler_rt symbol '{s}' leaked as defined in .dynsym (st_other={d}, st_shndx={d})", .{
                                name,
                                sym.st_other,
                                sym.st_shndx,
                            });
                            return error.CompilerRtLeakedToDynsym;
                        }
                    }
                }
            }
        }
    }

    if (!found_symtab) return error.MissingSymtab;
    if (!found_dynsym) return error.MissingDynsym;

    if (symtab_hidden_vis != .HIDDEN) {
        std.log.err("expected zest_test_hidden_sym in .symtab to have STV_HIDDEN, got {any}", .{symtab_hidden_vis});
        return error.WrongHiddenVisibilityInSymtab;
    }
    if (symtab_protected_vis != .PROTECTED) {
        std.log.err("expected zest_test_protected_sym in .symtab to have STV_PROTECTED, got {any}", .{symtab_protected_vis});
        return error.WrongProtectedVisibilityInSymtab;
    }
    if (symtab_default_vis != .DEFAULT) {
        std.log.err("expected zest_test_default_sym in .symtab to have STV_DEFAULT, got {any}", .{symtab_default_vis});
        return error.WrongDefaultVisibilityInSymtab;
    }

    if (dynsym_hidden_present) {
        std.log.err("zest_test_hidden_sym must NOT be emitted in .dynsym", .{});
        return error.HiddenSymbolLeakedToDynsym;
    }
    if (dynsym_protected_vis != .PROTECTED) {
        std.log.err("expected zest_test_protected_sym in .dynsym to have STV_PROTECTED, got {any}", .{dynsym_protected_vis});
        return error.WrongProtectedVisibilityInDynsym;
    }
    if (dynsym_default_vis != .DEFAULT) {
        std.log.err("expected zest_test_default_sym in .dynsym to have STV_DEFAULT, got {any}", .{dynsym_default_vis});
        return error.WrongDefaultVisibilityInDynsym;
    }
}
