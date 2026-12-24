const std = @import("std");
const elf = std.elf;

/// Verifies a freestanding kernel ELF64 object compiled with `+retpoline_external_thunk`:
/// - unified `.text` section (no `.text.*` splits),
/// - `.symtab` contains undefined `__x86_indirect_thunk_*` and `__x86_return_thunk`,
/// - `.rela.text` contains `R_X86_64_PLT32` relocations for all 4 indirect call sites,
/// - `objdump -d` (when available) shows zero bare indirect `call *` / `jmp *` and zero bare `ret`.
pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.BadUsage;

    const obj_path = args[1];
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, obj_path, arena, .limited(64 * 1024 * 1024));
    if (bytes.len < @sizeOf(elf.Elf64_Ehdr)) return error.InvalidElf;
    const ehdr = std.mem.bytesAsValue(elf.Elf64_Ehdr, bytes[0..@sizeOf(elf.Elf64_Ehdr)]);
    if (!std.mem.eql(u8, ehdr.e_ident[0..4], elf.MAGIC)) return error.InvalidElf;

    const shdrs_start: usize = @intCast(ehdr.e_shoff);
    const shdrs_len: usize = @as(usize, ehdr.e_shnum) * @sizeOf(elf.Elf64_Shdr);
    const shdrs = std.mem.bytesAsSlice(elf.Elf64_Shdr, bytes[shdrs_start..][0..shdrs_len]);
    const shstr_shdr = shdrs[ehdr.e_shstrndx];
    const shstrtab = bytes[@intCast(shstr_shdr.sh_offset)..][0..@intCast(shstr_shdr.sh_size)];

    var text_count: usize = 0;
    var text_split_count: usize = 0;
    var text_shndx: usize = 0;
    var symtab_shdr: ?elf.Elf64_Shdr = null;

    for (shdrs, 0..) |shdr, idx| {
        const name = std.mem.sliceTo(shstrtab[shdr.sh_name..], 0);
        if (std.mem.eql(u8, name, ".text")) {
            text_count += 1;
            text_shndx = idx;
        } else if (std.mem.startsWith(u8, name, ".text.")) {
            text_split_count += 1;
        } else if (shdr.sh_type == elf.SHT_SYMTAB) {
            symtab_shdr = shdr;
        }
    }
    if (text_count != 1 or text_split_count != 0) {
        std.log.err("expected single .text section, got text={d} split={d}", .{ text_count, text_split_count });
        return error.UnexpectedTextSections;
    }

    const sym_sec = symtab_shdr orelse return error.MissingSymtab;
    const str_sec = shdrs[sym_sec.sh_link];
    const strtab = bytes[@intCast(str_sec.sh_offset)..][0..@intCast(str_sec.sh_size)];
    const syms = std.mem.bytesAsSlice(elf.Elf64_Sym, bytes[@intCast(sym_sec.sh_offset)..][0..@intCast(sym_sec.sh_size)]);

    var undef_indirect_thunks: usize = 0;
    var has_return_thunk = false;
    for (syms) |sym| {
        if (sym.st_shndx != elf.SHN_UNDEF) continue;
        const name = std.mem.sliceTo(strtab[sym.st_name..], 0);
        if (std.mem.startsWith(u8, name, "__x86_indirect_thunk_")) {
            if (std.mem.eql(u8, name, "__x86_indirect_thunk_rsp")) return error.InvalidRspThunk;
            undef_indirect_thunks += 1;
        } else if (std.mem.eql(u8, name, "__x86_return_thunk")) {
            has_return_thunk = true;
        }
    }
    if (undef_indirect_thunks == 0) return error.MissingIndirectThunkSym;
    if (!has_return_thunk) return error.MissingReturnThunkSym;

    var indirect_relocs: usize = 0;
    const R_X86_64_PLT32: u32 = 4;
    for (shdrs) |shdr| {
        if (shdr.sh_type != elf.SHT_RELA or shdr.sh_info != text_shndx) continue;
        const relas = std.mem.bytesAsSlice(elf.Elf64_Rela, bytes[@intCast(shdr.sh_offset)..][0..@intCast(shdr.sh_size)]);
        for (relas) |rela| {
            const sym_idx = rela.r_sym();
            const r_type = rela.r_type();
            if (r_type != R_X86_64_PLT32 or sym_idx >= syms.len) continue;
            const sym_name = std.mem.sliceTo(strtab[syms[sym_idx].st_name..], 0);
            if (std.mem.startsWith(u8, sym_name, "__x86_indirect_thunk_")) {
                indirect_relocs += 1;
            }
        }
    }
    // 4 indirect calls in subject.zig (3 ZestSSA + 1 CodeGen fallback).
    if (indirect_relocs != 4) {
        std.log.err("expected 4 __x86_indirect_thunk_* PLT32 relocs, got {d}", .{indirect_relocs});
        return error.WrongIndirectThunkRelocCount;
    }

    // Disassemble with GNU objdump when present to confirm zero bare indirect calls/jumps/rets.
    const res = std.process.run(arena, io, .{
        .argv = &.{ "objdump", "-d", obj_path },
        .stdout_limit = .limited(4 * 1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
    }) catch return;
    if (res.term != .exited or res.term.exited != 0) return error.ObjdumpFailed;

    var lines = std.mem.splitScalar(u8, res.stdout, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, "\tcall   *") != null or
            std.mem.indexOf(u8, line, "\tjmp    *") != null or
            std.mem.endsWith(u8, line, "\tret") or
            std.mem.endsWith(u8, line, "\tretq"))
        {
            std.log.err("forbidden unmitigated instruction in disassembly: {s}", .{line});
            return error.UnmitigatedIndirectOrRet;
        }
    }
}
