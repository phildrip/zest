//! Thin `wasm32-freestanding` ABI shim exporting linear-memory entry points to
//! browser JavaScript while delegating all logic to pure Core `.zest` (`zest_demo.zest`).
//!
//! Why: Core `.zest` forbids mutable globals and raw multi-item pointers (`[*]u8`).
//! Isolating the static linear-memory buffer and `export fn` shims in this plain `.zig`
//! file mirrors Zest's file-level `.zest` / `.zig` trust boundary.
//!
//! How: Every exported function validates/clamps buffer lengths against `buf_capacity`
//! and forwards bounded `[]const u8` slices or `*demo.SlotMap` borrows to `zest_demo.zest`.

const std = @import("std");
const demo = @import("zest_demo.zest");

/// Size of the static linear-memory scratch buffer shared with JavaScript (64 KiB).
const buf_capacity: usize = 65536;

/// Maximum number of highlighted token spans emitted by `zest_lex_zig`.
const tok_capacity: usize = 2048;

/// Module-level SlotMap instance backing the interactive ABA visualizer.
var slot_map: demo.SlotMap = demo.SlotMap.init();

/// Static 64 KiB scratch buffer (+1 byte sentinel slot for `[:0]const u8` lexing)
/// written by JS (`Uint8Array` view over WASM memory) and read by Core `.zest`
/// kernels and `std.zig.Tokenizer`.
var scratch_buf: [buf_capacity + 1]u8 = @splat(0);

/// Flat static token output buffer storing `[start, end, kind]` u32 byte-offset triples
/// with zero heap allocations.
var tok_buf: [tok_capacity * 3]u32 = undefined;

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

/// Highlight token kind codes written into `tok_buf` as `[start, end, kind]` triples.
const TokKind = struct {
    const none: u32 = 0;
    const kw: u32 = 1;
    const bi: u32 = 2;
    const ty: u32 = 3;
    const str: u32 = 4;
    const num: u32 = 5;
    const cm: u32 = 6;
    const func: u32 = 7;
};

fn emitTok(count: *usize, start: usize, end: usize, kind: u32) void {
    if (count.* >= tok_capacity or end <= start) return;
    const base = count.* * 3;
    tok_buf[base] = @intCast(start);
    tok_buf[base + 1] = @intCast(end);
    tok_buf[base + 2] = kind;
    count.* += 1;
}

/// Scans the inter-token gap `[gap_start..gap_end]` for `//` line comments skipped by
/// `std.zig.Tokenizer` and emits each comment span (excluding trailing `\r`/`\n`).
fn scanGapComments(src: []const u8, gap_start: usize, gap_end: usize, count: *usize) void {
    var i = gap_start;
    while (i + 1 < gap_end) {
        if (src[i] == '/' and src[i + 1] == '/') {
            const cm_start = i;
            i += 2;
            while (i < gap_end and src[i] != '\n') : (i += 1) {}
            const cm_end = if (i > cm_start and src[i - 1] == '\r') i - 1 else i;
            emitTok(count, cm_start, cm_end, TokKind.cm);
        } else {
            i += 1;
        }
    }
}

fn isPrimitiveType(ident: []const u8) bool {
    const primitives = [_][]const u8{
        "u8",           "u16",            "u32",       "u64",       "u128",     "usize",
        "i8",           "i16",            "i32",       "i64",       "i128",     "isize",
        "f16",          "f32",            "f64",       "f80",       "f128",     "bool",
        "void",         "anyerror",       "noreturn",  "type",      "anyopaque",
        "comptime_int", "comptime_float",
    };
    for (primitives) |p| {
        if (std.mem.eql(u8, ident, p)) return true;
    }
    return false;
}

fn isValueKeyword(ident: []const u8) bool {
    return std.mem.eql(u8, ident, "true") or
        std.mem.eql(u8, ident, "false") or
        std.mem.eql(u8, ident, "null") or
        std.mem.eql(u8, ident, "undefined");
}

fn classifyToken(src: []const u8, tok: std.zig.Token, next_tag: std.zig.Token.Tag) u32 {
    return switch (tok.tag) {
        .keyword_addrspace,
        .keyword_align,
        .keyword_allowzero,
        .keyword_and,
        .keyword_anyframe,
        .keyword_anytype,
        .keyword_asm,
        .keyword_break,
        .keyword_callconv,
        .keyword_catch,
        .keyword_comptime,
        .keyword_const,
        .keyword_continue,
        .keyword_defer,
        .keyword_else,
        .keyword_enum,
        .keyword_errdefer,
        .keyword_error,
        .keyword_export,
        .keyword_extern,
        .keyword_fn,
        .keyword_for,
        .keyword_if,
        .keyword_inline,
        .keyword_noalias,
        .keyword_noinline,
        .keyword_nosuspend,
        .keyword_opaque,
        .keyword_or,
        .keyword_orelse,
        .keyword_packed,
        .keyword_pub,
        .keyword_resume,
        .keyword_return,
        .keyword_linksection,
        .keyword_struct,
        .keyword_suspend,
        .keyword_switch,
        .keyword_test,
        .keyword_threadlocal,
        .keyword_try,
        .keyword_union,
        .keyword_unreachable,
        .keyword_var,
        .keyword_volatile,
        .keyword_while,
        => TokKind.kw,

        .builtin => TokKind.bi,

        .string_literal,
        .multiline_string_literal_line,
        .char_literal,
        => TokKind.str,

        .number_literal => TokKind.num,

        .doc_comment,
        .container_doc_comment,
        => TokKind.cm,

        .identifier => blk: {
            const ident = src[tok.loc.start..tok.loc.end];
            if (isValueKeyword(ident)) break :blk TokKind.kw;
            if (isPrimitiveType(ident)) break :blk TokKind.ty;
            if (ident.len > 0 and ident[0] >= 'A' and ident[0] <= 'Z') break :blk TokKind.ty;
            if (next_tag == .l_paren) break :blk TokKind.func;
            break :blk TokKind.none;
        },

        else => TokKind.none,
    };
}

/// Returns the linear-memory pointer to the flat `[start, end, kind]` token output buffer.
pub export fn zest_tok_ptr() [*]const u32 {
    return &tok_buf;
}

/// Returns the maximum number of token spans `zest_lex_zig` can emit (`2048`).
pub export fn zest_tok_cap() u32 {
    return @intCast(tok_capacity);
}

/// Lexes UTF-8 `.zest`/`.zig` source in `scratch_buf[0..min(src_len, 65536)]` using
/// Zest's real `std.zig.Tokenizer`, writing `[start, end, kind]` byte-offset triples
/// into `tok_buf` and returning the number of highlighted spans written.
pub export fn zest_lex_zig(src_len: u32) u32 {
    const clamped_len: usize = @min(@as(usize, src_len), buf_capacity);
    scratch_buf[clamped_len] = 0;
    const src: [:0]const u8 = scratch_buf[0..clamped_len :0];

    var tokenizer = std.zig.Tokenizer.init(src);
    var cur = tokenizer.next();
    var prev_end: usize = 0;
    var count: usize = 0;

    while (true) {
        if (cur.loc.start > prev_end) {
            scanGapComments(src, prev_end, cur.loc.start, &count);
        }
        if (cur.tag == .eof) break;

        const next = tokenizer.next();
        const kind = classifyToken(src, cur, next.tag);
        if (kind != TokKind.none) {
            emitTok(&count, cur.loc.start, cur.loc.end, kind);
        }
        prev_end = cur.loc.end;
        cur = next;
    }

    return @intCast(count);
}
