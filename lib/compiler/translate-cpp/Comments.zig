//! C++ source comment extractor and Zig comment converter.
//!
//! Why this exists:
//! Clang's `-ast-dump=json` omits raw comment tokens from the JSON tree, but
//! gives exact byte offsets (`range.begin.offset` / `loc.offset`) and source
//! file paths for every declaration, field, enumerator, and statement. Reading
//! the user's original `.cpp`/`.h` source files directly lets us recover both
//! documentation comments (`///`, `/** ... */`, `/*! ... */`) and regular
//! leading comments (`// ...`, `/* ... */`) with zero AST overhead.
//!
//! Design invariants:
//! 1. Only non-system user source files are cached on demand (never `/usr/...`
//!    or libc++ headers).
//! 2. Each emitted comment's start byte offset is recorded per source file so
//!    no comment is EVER emitted twice — even when out-of-line C++ method
//!    definitions are reordered into their owning Zig `struct`.
//! 3. Comments attached to statements (or anywhere `allow_doc_comment == false`)
//!    are ALWAYS emitted as regular `//` comments, never `///` doc comments
//!    (which Zig syntax forbids on statements).
//! 4. Trailing inline comments on a preceding statement (`int a = 1; // note`)
//!    are never stolen as leading comments for the next line.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const ClangAst = @import("ClangAst.zig");

pub const SourceComments = struct {
    arena: Allocator,
    io: ?Io = null,
    /// Cached raw file contents keyed by absolute/source file path.
    /// Value is `null` if reading the file failed (negative cache to avoid retries).
    file_cache: std.StringHashMapUnmanaged(?[]const u8) = .empty,
    /// Per-file set of already-emitted comment start byte offsets.
    emitted_starts: std.StringHashMapUnmanaged(std.AutoHashMapUnmanaged(usize, void)) = .empty,

    /// Registers an in-memory source buffer for `path` (useful for unit tests
    /// or pre-loaded buffers without touching disk).
    pub fn putVirtualFile(self: *SourceComments, path: []const u8, content: []const u8) !void {
        try self.file_cache.put(self.arena, path, content);
    }

    /// Returns the raw source byte slice `[begin_offset..end_offset_exclusive]`
    /// from the cached file buffer for `file_path`, or `null` if unavailable or
    /// out of bounds. Used by `CppTranslator` to recover explicit non-type
    /// template arguments (e.g. `data.subspan<0, 4>()` or `FxAlignToBoundary<8>`)
    /// that Clang's JSON AST omits from `MemberExpr` / `DeclRefExpr` nodes.
    pub fn getSourceSlice(
        self: *SourceComments,
        file_path: []const u8,
        begin_offset: usize,
        end_offset_exclusive: usize,
    ) ?[]const u8 {
        if (file_path.len == 0 or ClangAst.isSystemHeader(file_path)) return null;
        const src = self.loadFile(file_path) orelse return null;
        if (begin_offset > end_offset_exclusive or end_offset_exclusive > src.len) return null;
        return src[begin_offset..end_offset_exclusive];
    }

    /// Emits any contiguous leading C++ comments immediately preceding
    /// `node_offset` in `file_path` directly into `out`, indented by `indent`
    /// levels (4 spaces per level).
    ///
    /// When `allow_doc_comment` is true (declarations, fields, enum variants),
    /// C++ doc comments (`///`, `/** ... */`, `/*! ... */`) become Zig `///`
    /// doc comments. When false (statements), ALL comments become regular `//`.
    pub fn emitLeadingComments(
        self: *SourceComments,
        out: *std.ArrayList(u8),
        file_path: []const u8,
        node_offset: usize,
        indent: usize,
        allow_doc_comment: bool,
    ) !void {
        if (file_path.len == 0 or ClangAst.isSystemHeader(file_path)) return;
        const src = self.loadFile(file_path) orelse return;
        if (node_offset == 0 or node_offset > src.len) return;

        // Find the start of the line containing `node_offset`. If there is any
        // non-whitespace code before `node_offset` on the same line (e.g. the
        // second variable in `int a = 1, b = 2;` or an inline statement), this
        // node cannot own preceding-line comments.
        const node_line_start = findLineStart(src, node_offset);
        if (!isAllHorizSpace(src[node_line_start..node_offset])) return;

        const emitted_set = try self.getOrCreateEmittedSet(file_path);

        // Walk backwards across contiguous comment lines/blocks immediately
        // above `node_line_start`, stopping at code, blank lines, or already
        // emitted comments.
        var blocks: std.ArrayList(CommentSpan) = .empty;
        var cursor = node_line_start;

        while (cursor > 0) {
            // Move before the preceding newline (\n or \r\n).
            var line_end = cursor;
            if (line_end > 0 and src[line_end - 1] == '\n') line_end -= 1;
            if (line_end > 0 and src[line_end - 1] == '\r') line_end -= 1;

            const line_start = findLineStart(src, line_end);
            const trimmed_line = std.mem.trim(u8, src[line_start..line_end], " \t");

            // A blank line terminates the attached leading comment block.
            if (trimmed_line.len == 0) break;

            // Case 1: Full-line `// ...` comment.
            if (std.mem.startsWith(u8, trimmed_line, "//")) {
                const start_off = line_start + countLeadingHorizSpace(src[line_start..line_end]);
                if (emitted_set.contains(start_off)) break;
                try blocks.append(self.arena, .{
                    .start = start_off,
                    .end = line_end,
                    .kind = .line,
                });
                cursor = line_start;
                continue;
            }

            // Case 2: Block comment ending with `*/` on this line.
            if (std.mem.endsWith(u8, trimmed_line, "*/")) {
                const block_end = line_start + (std.mem.trimEnd(u8, src[line_start..line_end], " \t").len);
                const open_pos = findMatchingBlockCommentStart(src, block_end) orelse break;
                const open_line_start = findLineStart(src, open_pos);
                // Reject trailing block comment after code on the opening line.
                if (!isAllHorizSpace(src[open_line_start..open_pos])) break;
                if (emitted_set.contains(open_pos)) break;
                try blocks.append(self.arena, .{
                    .start = open_pos,
                    .end = block_end,
                    .kind = .block,
                });
                cursor = open_line_start;
                continue;
            }

            // Anything else is code or a preprocessor directive -> stop.
            break;
        }

        if (blocks.items.len == 0) return;

        // Emit in original top-to-bottom source order and mark every start
        // offset as emitted so no comment can ever be duplicated.
        var idx = blocks.items.len;
        while (idx > 0) {
            idx -= 1;
            const span = blocks.items[idx];
            try emitted_set.put(self.arena, span.start, {});
            switch (span.kind) {
                .line => try emitLineComment(self.arena, out, src[span.start..span.end], indent, allow_doc_comment),
                .block => try emitBlockComment(self.arena, out, src[span.start..span.end], indent, allow_doc_comment),
            }
        }
    }

    fn loadFile(self: *SourceComments, path: []const u8) ?[]const u8 {
        if (self.file_cache.get(path)) |cached| return cached;
        const io = self.io orelse return null;

        const data = Io.Dir.cwd().readFileAlloc(io, path, self.arena, .limited(16 * 1024 * 1024)) catch {
            self.file_cache.put(self.arena, path, null) catch {};
            return null;
        };
        self.file_cache.put(self.arena, path, data) catch {};
        return data;
    }

    fn getOrCreateEmittedSet(
        self: *SourceComments,
        file_path: []const u8,
    ) !*std.AutoHashMapUnmanaged(usize, void) {
        const gop = try self.emitted_starts.getOrPut(self.arena, file_path);
        if (!gop.found_existing) {
            gop.value_ptr.* = .empty;
        }
        return gop.value_ptr;
    }
};

const CommentKind = enum { line, block };

const CommentSpan = struct {
    start: usize,
    end: usize,
    kind: CommentKind,
};

fn emitLineComment(
    arena: Allocator,
    out: *std.ArrayList(u8),
    raw: []const u8,
    indent: usize,
    allow_doc_comment: bool,
) !void {
    // Detect `/// ...` (but NOT `////` banner) or `//! ...` as doc comments.
    const is_triple_doc = raw.len >= 3 and
        raw[0] == '/' and raw[1] == '/' and
        ((raw[2] == '/' and (raw.len == 3 or raw[3] != '/')) or raw[2] == '!');

    const is_doc = allow_doc_comment and is_triple_doc;
    const body = if (is_triple_doc) raw[3..] else if (raw.len >= 2) raw[2..] else "";
    const cleaned = try sanitizeCommentText(arena, std.mem.trimEnd(u8, body, " \t\r"));

    try writeIndent(arena, out, indent);
    if (is_doc) {
        if (cleaned.len == 0) {
            try out.appendSlice(arena, "///\n");
        } else if (cleaned[0] == ' ') {
            try out.appendSlice(arena, "///");
            try out.appendSlice(arena, cleaned);
            try out.append(arena, '\n');
        } else {
            try out.appendSlice(arena, "/// ");
            try out.appendSlice(arena, cleaned);
            try out.append(arena, '\n');
        }
    } else {
        // Ensure regular comments NEVER accidentally start with `///` (e.g.
        // when converting a C++ `///` comment before a statement into `//`).
        if (cleaned.len == 0) {
            try out.appendSlice(arena, "//\n");
        } else if (cleaned[0] == ' ') {
            try out.appendSlice(arena, "//");
            try out.appendSlice(arena, cleaned);
            try out.append(arena, '\n');
        } else if (cleaned[0] == '/') {
            // `////` or `///...` when not allowed as doc: separate with space
            // so Zig's lexer parses it strictly as a regular comment.
            try out.appendSlice(arena, "// ");
            try out.appendSlice(arena, cleaned);
            try out.append(arena, '\n');
        } else {
            try out.appendSlice(arena, "// ");
            try out.appendSlice(arena, cleaned);
            try out.append(arena, '\n');
        }
    }
}

fn emitBlockComment(
    arena: Allocator,
    out: *std.ArrayList(u8),
    raw: []const u8,
    indent: usize,
    allow_doc_comment: bool,
) !void {
    if (raw.len < 4) return;
    // Detect `/** ... */` (not `/***/` or `/**/`) and `/*! ... */`.
    const is_doc_syntax = raw.len >= 5 and
        raw[0] == '/' and raw[1] == '*' and
        ((raw[2] == '*' and raw[3] != '*') or raw[2] == '!');
    const is_doc = allow_doc_comment and is_doc_syntax;

    const inner_start: usize = if (is_doc_syntax) 3 else 2;
    const inner_end: usize = raw.len - 2;
    if (inner_start > inner_end) return;

    const inner = raw[inner_start..inner_end];
    const prefix = if (is_doc) "///" else "//";

    // Collect lines so we can trim leading/trailing empty decoration lines
    // typical of `/**\n * Foo\n */`. Only strip leading `*` decoration on
    // interior lines (`line_idx > 0`) so single-line `/* *ptr = 5; */` keeps
    // its leading dereference `*`.
    var lines: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, inner, '\n');
    var line_idx: usize = 0;
    while (it.next()) |line| : (line_idx += 1) {
        var s = std.mem.trimEnd(u8, line, " \t\r");
        s = std.mem.trimStart(u8, s, " \t");
        if (line_idx > 0 and s.len > 0 and s[0] == '*') {
            s = s[1..];
            if (s.len > 0 and s[0] == ' ') s = s[1..];
        }
        try lines.append(arena, try sanitizeCommentText(arena, s));
    }

    var start_idx: usize = 0;
    var end_idx: usize = lines.items.len;
    while (start_idx < end_idx and lines.items[start_idx].len == 0) : (start_idx += 1) {}
    while (end_idx > start_idx and lines.items[end_idx - 1].len == 0) : (end_idx -= 1) {}

    for (lines.items[start_idx..end_idx]) |line| {
        try writeIndent(arena, out, indent);
        try out.appendSlice(arena, prefix);
        if (line.len > 0) {
            try out.append(arena, ' ');
            try out.appendSlice(arena, line);
        }
        try out.append(arena, '\n');
    }
}

/// Replaces control characters (notably ASCII tabs `\t`, which Zig's lexer
/// rejects inside comments) with spaces so emitted comments are guaranteed
/// valid Zig syntax.
fn sanitizeCommentText(arena: Allocator, text: []const u8) ![]const u8 {
    var needs_clean = false;
    for (text) |c| {
        if (c < 0x20 or c == 0x7f) {
            needs_clean = true;
            break;
        }
    }
    if (!needs_clean) return text;
    const copy = try arena.dupe(u8, text);
    for (copy) |*c| {
        if (c.* < 0x20 or c.* == 0x7f) c.* = ' ';
    }
    return copy;
}

fn findLineStart(src: []const u8, pos: usize) usize {
    var i = pos;
    while (i > 0) {
        if (src[i - 1] == '\n') return i;
        i -= 1;
    }
    return 0;
}

fn isAllHorizSpace(slice: []const u8) bool {
    for (slice) |c| {
        if (c != ' ' and c != '\t') return false;
    }
    return true;
}

fn countLeadingHorizSpace(slice: []const u8) usize {
    var i: usize = 0;
    while (i < slice.len and (slice[i] == ' ' or slice[i] == '\t')) : (i += 1) {}
    return i;
}

/// Scans backwards from `block_end` (immediately after `*/`) to find the
/// outermost `/*` opening delimiter after any earlier true `*/`.
///
/// Why outermost + `/*/` guard:
/// In C/C++, `/*` does not nest — `/* Note: /* inner */` starts at the first
/// `/*`, and `/*/\ncomment\n*/` starts with `/*` followed by `/` (not a
/// closing `*/`). Scanning past inner `/*` tokens until an earlier non-`/*/`
/// closing `*/` handles both cases accurately.
fn findMatchingBlockCommentStart(src: []const u8, block_end: usize) ?usize {
    if (block_end < 4) return null;
    var last_open: ?usize = null;
    var i = block_end - 2;
    while (i >= 2) {
        if (src[i - 2] == '/' and src[i - 1] == '*') {
            last_open = i - 2;
        } else if (src[i - 2] == '*' and src[i - 1] == '/') {
            // `/*/` is an opening `/*` followed by `/`, NOT a closing `*/`.
            const is_slash_star_slash = i >= 3 and src[i - 3] == '/';
            if (!is_slash_star_slash) break;
        }
        i -= 1;
    }
    return last_open;
}

fn writeIndent(arena: Allocator, out: *std.ArrayList(u8), indent: usize) !void {
    for (0..indent) |_| {
        try out.appendSlice(arena, "    ");
    }
}
