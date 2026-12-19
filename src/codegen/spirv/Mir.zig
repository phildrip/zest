const std = @import("std");
const Allocator = std.mem.Allocator;
const spec = @import("spec.zig");
const Word = spec.Word;
const Id = spec.Id;
const Section = @import("Section.zig");
const InternPool = @import("../../InternPool.zig");
const Mir = @This();

id_bound: Word,
module: Section,
nav_refs: []const NavRef,
externs: []const Extern,
entry_points: []const EntryPoint,
/// Optional standalone SPIR-V 1.6 module words emitted directly by `ZestSSA`,
/// bypassing `link/Spirv/Flush.zig` when flushing a single-entry compute shader.
/// Ownership transfers into `link.Spirv.mirs` during `updateFunc`.
raw_spv: ?[]u32 = null,

pub const NavRef = struct {
    id: Id,
    nav: InternPool.Nav.Index,
};

pub const Extern = struct {
    id: Id,
    name: []const u8,
};

pub const EntryPoint = struct {
    id: Id,
    name: []const u8,
    cc: std.builtin.CallingConvention,
};

pub fn deinit(mir: *Mir, gpa: Allocator) void {
    mir.module.deinit(gpa);
    gpa.free(mir.nav_refs);
    gpa.free(mir.externs);
    for (mir.entry_points) |ep| gpa.free(ep.name);
    gpa.free(mir.entry_points);
    if (mir.raw_spv) |words| gpa.free(words);
    mir.* = undefined;
}
