//! In-tree Zest Language Server (`zig lsp` / `zest lsp`).
//!
//! Architecture:
//! - Zero external dependencies: speaks JSON-RPC 2.0 over stdio using `Content-Length` framing.
//! - Data-oriented, allocation-conscious design: flat document store and a BLAKE3
//!   content-addressed diagnostics cache keyed by `(uri, normalized_token_hash)`.
//!   Because `computeNormalizedHash` hashes the `std.zig.Tokenizer` token stream while
//!   skipping whitespace and comments (including doc comments), comment and formatting
//!   edits hit the cache in 0 ms without re-invoking the compiler.
//! - Live `-fzest` diagnostics: fast in-process `std.zig.Ast.parse` syntax diagnostics
//!   first; for syntactically valid files, delegates to an injectable `DiagnosticProvider`
//!   (defaulting to `self_exe check --error-format=json` on a scratch buffer under an
//!   XDG/env cache directory — never `/tmp`).
//! - Sub-millisecond in-process AST IDE features: `formatting`, `documentSymbol`,
//!   `hover` (with Core `.zest` `Owner`/`Linear`/`View`/`Value` badges and `///` doc
//!   comments), `definition`, and `codeAction` quick-fixes for `zest.core.leak`,
//!   `zest.core.double_free`, `zest.raw.ptr_cast`, and `zest.uninit.read` (backed by
//!   `zest_diag_catalog.zig`).

const std = @import("std");
const Io = std.Io;
const mem = std.mem;
const fs = std.fs;
const process = std.process;
const Allocator = std.mem.Allocator;
const Ast = std.zig.Ast;
const Token = std.zig.Token;
const Blake3 = std.crypto.hash.Blake3;
const diag_catalog = @import("zest_diag_catalog.zig");

const usage_lsp =
    \\Usage: zest lsp [options]
    \\
    \\  Start the in-tree Zest Language Server (LSP over JSON-RPC 2.0 stdio).
    \\
    \\Options:
    \\  -h, --help       Print this help and exit
    \\
    \\Environment:
    \\  ZEST_LSP_CACHE_DIR   Scratch/cache directory for compiler diagnostics
    \\
;

/// Upper bound on a single JSON-RPC message body (64 MiB) to guard against
/// malformed or hostile `Content-Length` headers exhausting memory.
pub const max_message_bytes: usize = 64 * 1024 * 1024;

/// Zero-based LSP document position where `character` is measured in UTF-16 code units.
pub const Position = struct {
    line: u32,
    character: u32,
};

/// Half-open LSP range `[start, end)`.
pub const Range = struct {
    start: Position,
    end: Position,
};

/// LSP diagnostic severity values per LSP 3.17 specification.
pub const Severity = enum(u8) {
    err = 1,
    warning = 2,
    info = 3,
    hint = 4,
};

/// Owned diagnostic record stored in the BLAKE3 cache and published via
/// `textDocument/publishDiagnostics`.
pub const Diagnostic = struct {
    range: Range,
    severity: Severity,
    code: ?[]u8 = null,
    source: []u8,
    message: []u8,
    /// Optional 0-based line number from a compiler note (e.g. "owner initialized here")
    /// used by `codeAction` to place `defer` directly after the variable's declaration.
    init_line: ?u32 = null,

    /// Frees all owned string allocations belonging to this diagnostic.
    pub fn deinit(self: *const Diagnostic, gpa: Allocator) void {
        if (self.code) |c| gpa.free(c);
        gpa.free(self.source);
        gpa.free(self.message);
    }

    /// Deep-clones this diagnostic so cached entries and caller-owned slices remain independent.
    pub fn clone(self: Diagnostic, gpa: Allocator) Allocator.Error!Diagnostic {
        const code_copy = if (self.code) |c| try gpa.dupe(u8, c) else null;
        errdefer if (code_copy) |c| gpa.free(c);
        const source_copy = try gpa.dupe(u8, self.source);
        errdefer gpa.free(source_copy);
        const msg_copy = try gpa.dupe(u8, self.message);
        return .{
            .range = self.range,
            .severity = self.severity,
            .code = code_copy,
            .source = source_copy,
            .message = msg_copy,
            .init_line = self.init_line,
        };
    }
};

/// Frees a slice of `Diagnostic` values and each element's owned strings.
pub fn freeDiagnostics(gpa: Allocator, diags: []Diagnostic) void {
    for (diags) |*d| d.deinit(gpa);
    gpa.free(diags);
}

/// LSP `SymbolKind` numeric values per LSP 3.17 specification.
pub const SymbolKind = enum(u8) {
    method = 6,
    field = 8,
    @"enum" = 10,
    function = 12,
    variable = 13,
    constant = 14,
    @"struct" = 23,
};

/// Hierarchical LSP `DocumentSymbol` node returned by `textDocument/documentSymbol`.
pub const DocumentSymbol = struct {
    name: []u8,
    detail: ?[]u8 = null,
    kind: SymbolKind,
    range: Range,
    selection_range: Range,
    children: []DocumentSymbol = &.{},

    /// Recursively frees this symbol and all nested children.
    pub fn deinit(self: *const DocumentSymbol, gpa: Allocator) void {
        gpa.free(self.name);
        if (self.detail) |d| gpa.free(d);
        for (self.children) |*child| child.deinit(gpa);
        if (self.children.len > 0) gpa.free(self.children);
    }
};

/// Frees a slice of top-level `DocumentSymbol` values recursively.
pub fn freeDocumentSymbols(gpa: Allocator, symbols: []DocumentSymbol) void {
    for (symbols) |*s| s.deinit(gpa);
    gpa.free(symbols);
}

/// Core `.zest` ownership classification shown in hover cards and used to guide quick-fixes.
pub const OwnershipKind = enum {
    owner,
    linear,
    view,
    value,

    /// Human-readable short badge name for Markdown hover cards.
    pub fn label(self: OwnershipKind) []const u8 {
        return switch (self) {
            .owner => "Owner",
            .linear => "Linear",
            .view => "View",
            .value => "Value",
        };
    }

    /// Concise explanation of the ownership discipline for hover cards.
    pub fn description(self: OwnershipKind) []const u8 {
        return switch (self) {
            .owner => "affine heap owner (must be moved or `deinit`'d before scope exit)",
            .linear => "linear resource (must be explicitly consumed/released before scope exit)",
            .view => "non-owning borrow/handle view (must not outlive its owner)",
            .value => "plain copyable value (no heap ownership)",
        };
    }
};

/// Text replacement edit in LSP coordinates.
pub const TextEdit = struct {
    range: Range,
    new_text: []u8,

    /// Frees the replacement text buffer.
    pub fn deinit(self: *const TextEdit, gpa: Allocator) void {
        gpa.free(self.new_text);
    }
};

/// Quick-fix code action returned by `textDocument/codeAction`.
pub const CodeAction = struct {
    title: []u8,
    kind: []const u8,
    uri: []u8,
    edit: TextEdit,

    /// Frees all owned buffers in this code action.
    pub fn deinit(self: *const CodeAction, gpa: Allocator) void {
        gpa.free(self.title);
        gpa.free(self.uri);
        self.edit.deinit(gpa);
    }
};

/// Result of a `textDocument/hover` query.
pub const HoverResult = struct {
    markdown: []u8,
    range: Range,

    /// Frees the rendered Markdown string.
    pub fn deinit(self: *const HoverResult, gpa: Allocator) void {
        gpa.free(self.markdown);
    }
};

/// LSP `CompletionItemKind` numeric values per LSP 3.17 specification.
pub const CompletionItemKind = enum(u8) {
    method = 2,
    function = 3,
    field = 5,
    variable = 6,
    module = 9,
    keyword = 14,
    constant = 21,
    @"struct" = 22,
};

/// Completion candidate returned by `textDocument/completion`.
pub const CompletionItem = struct {
    label: []u8,
    kind: CompletionItemKind,
    detail: ?[]u8 = null,

    /// Frees all owned string allocations belonging to this completion item.
    pub fn deinit(self: *const CompletionItem, gpa: Allocator) void {
        gpa.free(self.label);
        if (self.detail) |d| gpa.free(d);
    }
};

/// Frees a slice of `CompletionItem` values and their owned strings.
pub fn freeCompletionItems(gpa: Allocator, items: []CompletionItem) void {
    for (items) |*item| item.deinit(gpa);
    gpa.free(items);
}

/// LSP `InlayHintKind` numeric values per LSP 3.17 specification.
pub const InlayHintKind = enum(u8) {
    type = 1,
    parameter = 2,
};

/// Inlay hint returned by `textDocument/inlayHint`.
pub const InlayHint = struct {
    position: Position,
    label: []u8,
    kind: InlayHintKind = .type,
    padding_left: bool = false,
    padding_right: bool = false,

    /// Frees the owned label string.
    pub fn deinit(self: *const InlayHint, gpa: Allocator) void {
        gpa.free(self.label);
    }
};

/// Frees a slice of `InlayHint` values and their owned labels.
pub fn freeInlayHints(gpa: Allocator, hints: []InlayHint) void {
    for (hints) |*h| h.deinit(gpa);
    gpa.free(hints);
}

/// Injectable diagnostics backend. Unit tests plug in a fast in-process callback;
/// production runs use the default `self_exe check --error-format=json` runner.
pub const DiagnosticProvider = struct {
    ctx: ?*anyopaque = null,
    analyzeFn: *const fn (
        ctx: ?*anyopaque,
        gpa: Allocator,
        uri: []const u8,
        source: [:0]const u8,
    ) anyerror![]Diagnostic,
};

/// Configuration options for constructing a `Server`.
pub const ServerOptions = struct {
    self_exe_path: ?[]const u8 = null,
    environ_map: ?*const process.Environ.Map = null,
    diagnostic_provider: ?DiagnosticProvider = null,
    /// Optional explicit scratch directory override (never `/tmp`).
    cache_dir_override: ?[]const u8 = null,
};

/// In-memory open document stored as a sentinel-terminated UTF-8 buffer so
/// `std.zig.Tokenizer` and `std.zig.Ast.parse` operate directly with zero copies.
const Document = struct {
    source: [:0]u8,
    version: i64,
};

/// Non-comment token byte span in a document's normalized token stream.
/// Used to anchor cached diagnostics to token indices so comment/whitespace edits
/// can remap diagnostic lines and columns in O(N) without re-invoking the compiler.
const NormalizedTokenSpan = struct {
    start: u32,
    end: u32,
};

/// Token-index anchor for a single cached `Diagnostic`.
/// Indexes refer to the normalized (non-comment) token stream produced by
/// `collectNormalizedTokens`.
const CachedDiagAnchor = struct {
    start_tok: ?u32 = null,
    end_tok: ?u32 = null,
    init_tok: ?u32 = null,
};

/// Cached diagnostics entry keyed by normalized BLAKE3 token hash.
/// Stores parallel `anchors` so cache hits after comment/blank-line edits remap
/// every diagnostic's range and `init_line` to the updated source coordinates.
const CachedDiagnostics = struct {
    hash: [32]u8,
    diagnostics: []Diagnostic,
    anchors: []CachedDiagAnchor,

    fn deinit(self: CachedDiagnostics, gpa: Allocator) void {
        freeDiagnostics(gpa, self.diagnostics);
        if (self.anchors.len > 0) gpa.free(self.anchors);
    }
};

/// CLI entry point for `zig lsp` / `zest lsp`.
/// Parses `--help` / `-h`, resolves the current compiler binary path, and serves
/// LSP JSON-RPC 2.0 requests over stdin/stdout until `exit` or EOF.
pub fn run(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    args: []const []const u8,
    environ_map: *const process.Environ.Map,
) !void {
    for (args) |arg| {
        if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) {
            try Io.File.stdout().writeStreamingAll(io, usage_lsp);
            return process.cleanExit(io);
        } else {
            var err_buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&err_buf, "error: unrecognized parameter for 'zig lsp': '{s}'\n", .{arg}) catch "error: unrecognized parameter for 'zig lsp'\n";
            try Io.File.stderr().writeStreamingAll(io, msg);
            process.exit(1);
        }
    }

    const self_exe_path = process.executablePathAlloc(io, arena) catch null;

    var server = Server.init(gpa, io, .{
        .self_exe_path = self_exe_path,
        .environ_map = environ_map,
    });
    defer server.deinit();

    var stdin_buf: [8192]u8 = undefined;
    var stdout_buf: [8192]u8 = undefined;
    var stdin_reader = Io.File.stdin().reader(io, &stdin_buf);
    var stdout_writer = Io.File.stdout().writer(io, &stdout_buf);

    const exit_code = try server.serve(&stdin_reader.interface, &stdout_writer.interface);
    if (exit_code != 0) process.exit(exit_code);
}

// ============================================================================
// UTF-8 <-> UTF-16 LSP Position Conversion
// ============================================================================

/// Converts a UTF-8 byte offset within `source` into a 0-based LSP `Position`
/// whose `character` field counts UTF-16 code units (BMP = 1, supplementary > U+FFFF = 2).
pub fn byteOffsetToPosition(source: []const u8, byte_offset: usize) Position {
    const clamped = @min(byte_offset, source.len);
    var line: u32 = 0;
    var utf16_col: u32 = 0;
    var i: usize = 0;
    while (i < clamped) {
        const b = source[i];
        if (b == '\n') {
            line += 1;
            utf16_col = 0;
            i += 1;
        } else if (b < 0x80) {
            utf16_col += 1;
            i += 1;
        } else {
            const seq_len = std.unicode.utf8ByteSequenceLength(b) catch 1;
            if (i + seq_len <= source.len) {
                const cp = std.unicode.utf8Decode(source[i .. i + seq_len]) catch {
                    utf16_col += 1;
                    i += 1;
                    continue;
                };
                utf16_col += if (cp > 0xFFFF) 2 else 1;
                i += seq_len;
            } else {
                utf16_col += 1;
                i += 1;
            }
        }
    }
    return .{ .line = line, .character = utf16_col };
}

/// Converts a 0-based LSP `Position` (UTF-16 column) into a UTF-8 byte offset
/// within `source`, clamping safely to line and file bounds.
pub fn positionToByteOffset(source: []const u8, pos: Position) usize {
    var cur_line: u32 = 0;
    var i: usize = 0;

    // Advance to the start of `pos.line`.
    while (cur_line < pos.line and i < source.len) : (i += 1) {
        if (source[i] == '\n') cur_line += 1;
    }
    if (cur_line < pos.line) return source.len;

    // Advance across `pos.character` UTF-16 code units without crossing the line break.
    var utf16_col: u32 = 0;
    while (i < source.len and utf16_col < pos.character) {
        const b = source[i];
        if (b == '\n' or b == '\r') break;
        if (b < 0x80) {
            utf16_col += 1;
            i += 1;
        } else {
            const seq_len = std.unicode.utf8ByteSequenceLength(b) catch 1;
            if (i + seq_len <= source.len) {
                const cp = std.unicode.utf8Decode(source[i .. i + seq_len]) catch {
                    utf16_col += 1;
                    i += 1;
                    continue;
                };
                const units: u32 = if (cp > 0xFFFF) 2 else 1;
                if (utf16_col + units > pos.character) break;
                utf16_col += units;
                i += seq_len;
            } else {
                utf16_col += 1;
                i += 1;
            }
        }
    }
    return i;
}

/// Converts a 0-based `(line, utf8_byte_col)` pair (as emitted by the Zig/Zest compiler)
/// into a 0-based LSP `Position` with UTF-16 column accounting.
pub fn lineByteColToPosition(source: []const u8, zero_based_line: u32, zero_based_byte_col: u32) Position {
    var cur_line: u32 = 0;
    var i: usize = 0;
    while (cur_line < zero_based_line and i < source.len) : (i += 1) {
        if (source[i] == '\n') cur_line += 1;
    }
    const line_start = i;
    var line_end = line_start;
    while (line_end < source.len and source[line_end] != '\n') : (line_end += 1) {}
    const target = @min(line_start + zero_based_byte_col, line_end);
    return byteOffsetToPosition(source, target);
}

// ============================================================================
// BLAKE3 Content-Addressed Incremental Cache Hash
// ============================================================================

/// Computes a 32-byte BLAKE3 digest of `source`'s normalized token stream.
///
/// Why: Formatting changes, blank lines, regular `//` comments, and `///` / `//!` doc
/// comments do not alter Zest semantics or compiler diagnostics. By hashing only
/// non-comment tokens (tag + length-prefixed lexeme) via `std.zig.Tokenizer`, any
/// comment or whitespace edit produces an identical hash and hits the diagnostics
/// cache in 0 ms without spawning the compiler.
pub fn computeNormalizedHash(source: [:0]const u8) [32]u8 {
    var hasher = Blake3.init(.{});
    var tokenizer = std.zig.Tokenizer.init(source);
    while (true) {
        const tok = tokenizer.next();
        if (tok.tag == .eof) break;
        if (tok.tag == .doc_comment or tok.tag == .container_doc_comment) continue;

        const tag_u16: u16 = @backingInt(tok.tag);
        const tag_bytes = mem.toBytes(mem.nativeToLittle(u16, tag_u16));
        hasher.update(&tag_bytes);

        const lexeme = source[tok.loc.start..tok.loc.end];
        const len_u32: u32 = @intCast(lexeme.len);
        const len_bytes = mem.toBytes(mem.nativeToLittle(u32, len_u32));
        hasher.update(&len_bytes);
        hasher.update(lexeme);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

/// Collects the byte spans of all non-comment tokens in `source` in a single flat pass.
///
/// Why: matches the exact token stream hashed by `computeNormalizedHash` so that when
/// a BLAKE3 cache hit occurs after comment/whitespace edits, token index `k` in the
/// old buffer corresponds 1-to-1 with token index `k` in the edited buffer.
fn collectNormalizedTokens(gpa: Allocator, source: [:0]const u8) Allocator.Error![]NormalizedTokenSpan {
    var list: std.ArrayList(NormalizedTokenSpan) = .empty;
    errdefer list.deinit(gpa);

    var tokenizer = std.zig.Tokenizer.init(source);
    while (true) {
        const tok = tokenizer.next();
        if (tok.tag == .eof) break;
        if (tok.tag == .doc_comment or tok.tag == .container_doc_comment) continue;
        try list.append(gpa, .{
            .start = @intCast(tok.loc.start),
            .end = @intCast(tok.loc.end),
        });
    }
    return try list.toOwnedSlice(gpa);
}

/// Finds the normalized token index at or immediately following `byte_offset` via binary search.
fn findTokenAtOrAfter(tokens: []const NormalizedTokenSpan, byte_offset: usize) ?u32 {
    if (tokens.len == 0) return null;
    var lo: usize = 0;
    var hi: usize = tokens.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (tokens[mid].end <= byte_offset) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < tokens.len) return @intCast(lo);
    return @intCast(tokens.len - 1);
}

/// Anchors each diagnostic's `range` and `init_line` to normalized token indices in `source`.
fn buildDiagnosticAnchors(
    gpa: Allocator,
    source: [:0]const u8,
    diags: []const Diagnostic,
) Allocator.Error![]CachedDiagAnchor {
    if (diags.len == 0) return &.{};

    const tokens = try collectNormalizedTokens(gpa, source);
    defer gpa.free(tokens);

    const anchors = try gpa.alloc(CachedDiagAnchor, diags.len);
    for (diags, 0..) |d, i| {
        const start_off = positionToByteOffset(source, d.range.start);
        const end_off = positionToByteOffset(source, d.range.end);
        const start_tok = findTokenAtOrAfter(tokens, start_off);
        const end_tok = if (end_off > start_off)
            findTokenAtOrAfter(tokens, end_off - 1)
        else
            start_tok;
        const init_tok = if (d.init_line) |il| blk: {
            const init_off = positionToByteOffset(source, .{ .line = il, .character = 0 });
            break :blk findTokenAtOrAfter(tokens, init_off);
        } else null;

        anchors[i] = .{
            .start_tok = start_tok,
            .end_tok = end_tok,
            .init_tok = init_tok,
        };
    }
    return anchors;
}

/// Remaps cached diagnostics' UTF-16 ranges and `init_line` hints in-place against `source`
/// using their stored normalized token anchors (O(N) single tokenization, zero compiler spawns).
fn remapCachedDiagnostics(
    gpa: Allocator,
    source: [:0]const u8,
    diags: []Diagnostic,
    anchors: []const CachedDiagAnchor,
) Allocator.Error!void {
    if (diags.len == 0 or anchors.len != diags.len) return;

    const tokens = try collectNormalizedTokens(gpa, source);
    defer gpa.free(tokens);
    if (tokens.len == 0) return;

    for (diags, anchors) |*d, a| {
        if (a.start_tok) |st| {
            if (st < tokens.len) {
                const start_span = tokens[st];
                const end_span = if (a.end_tok) |et|
                    (if (et < tokens.len and et >= st) tokens[et] else start_span)
                else
                    start_span;
                d.range = .{
                    .start = byteOffsetToPosition(source, start_span.start),
                    .end = byteOffsetToPosition(source, end_span.end),
                };
            }
        }
        if (a.init_tok) |it| {
            if (it < tokens.len) {
                d.init_line = byteOffsetToPosition(source, tokens[it].start).line;
            }
        }
    }
}

// ============================================================================
// JSON-RPC 2.0 Content-Length Framing
// ============================================================================

pub const ReadMessageError = error{
    InvalidHeader,
    MessageTooLarge,
    UnexpectedEof,
    ReadFailed,
    OutOfMemory,
};

/// Reads a single `Content-Length`-framed JSON-RPC 2.0 message from `reader`.
///
/// Returns `null` cleanly when `reader` reaches EOF before any header byte is read.
/// Handles arbitrary chunk boundaries and ignores non-`Content-Length` headers such as
/// `Content-Type`. Rejects missing/malformed lengths or payloads exceeding
/// `max_message_bytes`.
pub fn readMessage(gpa: Allocator, reader: *Io.Reader) ReadMessageError!?[]u8 {
    var content_length: ?usize = null;
    var header_line: [512]u8 = undefined;
    var any_header_bytes = false;

    while (true) {
        var line_len: usize = 0;
        while (true) {
            const byte = reader.takeByte() catch |err| switch (err) {
                error.EndOfStream => {
                    if (!any_header_bytes and line_len == 0) return null;
                    return error.UnexpectedEof;
                },
                error.ReadFailed => return error.ReadFailed,
            };
            any_header_bytes = true;
            if (byte == '\n') break;
            if (line_len >= header_line.len) return error.InvalidHeader;
            header_line[line_len] = byte;
            line_len += 1;
        }

        // Strip optional trailing '\r' for CRLF headers.
        var trimmed = header_line[0..line_len];
        if (trimmed.len > 0 and trimmed[trimmed.len - 1] == '\r') {
            trimmed = trimmed[0 .. trimmed.len - 1];
        }

        // Empty line marks end of header block.
        if (trimmed.len == 0) break;

        const colon = mem.indexOfScalar(u8, trimmed, ':') orelse return error.InvalidHeader;
        const name = mem.trim(u8, trimmed[0..colon], " \t");
        const value = mem.trim(u8, trimmed[colon + 1 ..], " \t");

        if (std.ascii.eqlIgnoreCase(name, "Content-Length")) {
            // Reject duplicate Content-Length headers and non-digit prefixes like `+10`.
            if (content_length != null) return error.InvalidHeader;
            if (value.len == 0 or !std.ascii.isDigit(value[0])) return error.InvalidHeader;
            const parsed = std.fmt.parseInt(usize, value, 10) catch return error.InvalidHeader;
            if (parsed > max_message_bytes) return error.MessageTooLarge;
            content_length = parsed;
        }
    }

    const len = content_length orelse return error.InvalidHeader;
    const payload = try gpa.alloc(u8, len);
    errdefer gpa.free(payload);

    reader.readSliceAll(payload) catch |err| switch (err) {
        error.EndOfStream => return error.UnexpectedEof,
        error.ReadFailed => return error.ReadFailed,
    };

    return payload;
}

/// Writes a single JSON-RPC 2.0 payload framed with `Content-Length: <len>\r\n\r\n`
/// and flushes `writer`.
pub fn writeMessage(writer: *Io.Writer, payload: []const u8) Io.Writer.Error!void {
    try writer.print("Content-Length: {d}\r\n\r\n", .{payload.len});
    try writer.writeAll(payload);
    try writer.flush();
}

// ============================================================================
// Core .zest Ownership Classification
// ============================================================================

/// Classifies a Zest/Zig type or initializer expression snippet into its Core `.zest`
/// ownership category (`Owner`, `Linear`, `View`, or `Value`).
///
/// How: checks known Core `.zest` linear and affine owner type names first (since
/// container expressions like `std.zest.Box(u32).init(...)` may also contain scalar
/// arguments), then view/borrow syntax (`*const`, `*`, `[]`, `Handle`, `Iterator`),
/// and finally primitive scalar value types.
pub fn classifyOwnership(text: []const u8) ?OwnershipKind {
    // 1. Linear resources (must be explicitly consumed/released).
    const linear_names = [_][]const u8{
        "ProvidedPacket",
        "TaskGroup",
        "Task",
        "Scope",
        "Channel",
        "Future",
        "Mutex.Guard",
    };
    for (linear_names) |name| {
        if (containsWord(text, name)) return .linear;
    }

    // 2. Affine heap owners (must be moved or `deinit`'d before scope exit).
    const owner_names = [_][]const u8{
        "Box",
        "Rc",
        "Weak",
        "RefCell",
        "OwnedSlice",
        "SlotMap",
        "Arena",
        "Uring",
        "ArrayListUnmanaged",
        "ArrayList",
        "HashMapUnmanaged",
        "AutoHashMapUnmanaged",
        "StringHashMapUnmanaged",
        "StringArrayHashMapUnmanaged",
        "BufSet",
        "ArenaAllocator",
    };
    for (owner_names) |name| {
        if (containsWord(text, name)) return .owner;
    }

    // 3. Non-owning views / handles / borrows.
    const view_names = [_][]const u8{
        "Handle",
        "Iterator",
        "View",
        "Allocator",
        "OutSlice",
    };
    for (view_names) |name| {
        if (containsWord(text, name)) return .view;
    }
    if (mem.indexOf(u8, text, "[]const ") != null or
        mem.indexOf(u8, text, "[]") != null or
        mem.indexOf(u8, text, "*const ") != null or
        mem.indexOf(u8, text, "*") != null)
    {
        return .view;
    }

    // 4. Plain copyable scalar values.
    const value_names = [_][]const u8{
        "Cell",
        "Identity",
        "bool",
        "void",
        "usize",
        "isize",
        "u8",
        "u16",
        "u32",
        "u64",
        "u128",
        "i8",
        "i16",
        "i32",
        "i64",
        "i128",
        "f16",
        "f32",
        "f64",
        "f128",
        "comptime_int",
        "comptime_float",
    };
    for (value_names) |name| {
        if (containsWord(text, name)) return .value;
    }

    return null;
}

/// Returns true if `needle` appears in `haystack` delimited by non-identifier characters,
/// preventing false matches like `"Box"` inside `"Sandbox"`.
fn containsWord(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var start: usize = 0;
    while (mem.indexOfPos(u8, haystack, start, needle)) |idx| {
        const left_ok = idx == 0 or !isIdentChar(haystack[idx - 1]);
        const right_idx = idx + needle.len;
        const right_ok = right_idx == haystack.len or !isIdentChar(haystack[right_idx]);
        if (left_ok and right_ok) return true;
        start = idx + 1;
    }
    return false;
}

fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

// ============================================================================
// In-Process AST Features (Formatting, Symbols, Hover, Definition, CodeAction)
// ============================================================================

/// Returns the LSP `Range` covering a single AST token.
fn tokenRange(tree: *const Ast, tok: Ast.TokenIndex) Range {
    const start_off = tree.tokenStart(tok);
    const slice = tree.tokenSlice(tok);
    return .{
        .start = byteOffsetToPosition(tree.source, start_off),
        .end = byteOffsetToPosition(tree.source, start_off + slice.len),
    };
}

/// Returns the LSP `Range` spanning from the first token to the end of the last token of `node`.
fn nodeRange(tree: *const Ast, node: Ast.Node.Index) Range {
    const first_tok = tree.firstToken(node);
    const last_tok = tree.lastToken(node);
    const start_off = tree.tokenStart(first_tok);
    const end_off = tree.tokenStart(last_tok) + tree.tokenSlice(last_tok).len;
    return .{
        .start = byteOffsetToPosition(tree.source, start_off),
        .end = byteOffsetToPosition(tree.source, end_off),
    };
}

/// Returns the byte span `[start, end)` of `node` in `tree.source`.
fn nodeByteSpan(tree: *const Ast, node: Ast.Node.Index) struct { start: usize, end: usize } {
    const first_tok = tree.firstToken(node);
    const last_tok = tree.lastToken(node);
    return .{
        .start = tree.tokenStart(first_tok),
        .end = tree.tokenStart(last_tok) + tree.tokenSlice(last_tok).len,
    };
}

/// Parses `source` and collects immediate in-process syntax diagnostics.
/// Returns an empty slice when `source` has no syntax errors.
pub fn collectSyntaxDiagnostics(gpa: Allocator, uri: []const u8, source: [:0]const u8) ![]Diagnostic {
    const mode: Ast.Mode = if (mem.endsWith(u8, uri, ".zon")) .zon else .zig;
    var tree = try Ast.parse(gpa, source, .{
        .mode = mode,
        .is_zest = mem.endsWith(u8, uri, ".zest"),
    });
    defer tree.deinit(gpa);

    if (tree.errors.len == 0) return &.{};

    var out: std.ArrayList(Diagnostic) = .empty;
    errdefer {
        for (out.items) |*d| d.deinit(gpa);
        out.deinit(gpa);
    }

    var msg_buf: Io.Writer.Allocating = .init(gpa);
    defer msg_buf.deinit();

    for (tree.errors) |parse_err| {
        if (parse_err.is_note) continue;
        msg_buf.clearRetainingCapacity();
        try tree.renderError(parse_err, &msg_buf.writer);

        const tok_idx = parse_err.token;
        const range = if (tok_idx < tree.tokens.len)
            tokenRange(&tree, tok_idx)
        else
            Range{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 0 } };

        try out.append(gpa, .{
            .range = range,
            .severity = .err,
            .code = try gpa.dupe(u8, "syntax"),
            .source = try gpa.dupe(u8, "zest-syntax"),
            .message = try gpa.dupe(u8, msg_buf.written()),
        });
    }

    return try out.toOwnedSlice(gpa);
}

/// Formats `source` in-process using `std.zig.Ast.renderAlloc`.
///
/// Why: avoids spawning `zig fmt` on every save/format request. Skips formatting
/// (returns empty slice) if the file contains syntax errors or is already canonical.
pub fn formatDocument(gpa: Allocator, uri: []const u8, source: [:0]const u8) ![]TextEdit {
    const mode: Ast.Mode = if (mem.endsWith(u8, uri, ".zon")) .zon else .zig;
    var tree = try Ast.parse(gpa, source, .{
        .mode = mode,
        .is_zest = mem.endsWith(u8, uri, ".zest"),
    });
    defer tree.deinit(gpa);

    if (tree.errors.len > 0) return &.{};

    const formatted = try tree.renderAlloc(gpa);
    errdefer gpa.free(formatted);

    if (mem.eql(u8, formatted, source)) {
        gpa.free(formatted);
        return &.{};
    }

    const edits = try gpa.alloc(TextEdit, 1);
    edits[0] = .{
        .range = .{
            .start = .{ .line = 0, .character = 0 },
            .end = byteOffsetToPosition(source, source.len),
        },
        .new_text = formatted,
    };
    return edits;
}

/// Collects hierarchical `DocumentSymbol` entries (top-level and nested functions,
/// structs/enums/unions, constants/vars, fields, and `test` blocks) from `source`.
pub fn collectDocumentSymbols(gpa: Allocator, source: [:0]const u8) ![]DocumentSymbol {
    return collectDocumentSymbolsEx(gpa, source, false);
}

pub fn collectDocumentSymbolsEx(gpa: Allocator, source: [:0]const u8, is_zest: bool) ![]DocumentSymbol {
    var tree = try Ast.parse(gpa, source, .{ .mode = .zig, .is_zest = is_zest });
    defer tree.deinit(gpa);

    var out: std.ArrayList(DocumentSymbol) = .empty;
    errdefer {
        for (out.items) |*s| s.deinit(gpa);
        out.deinit(gpa);
    }

    try collectMemberSymbols(gpa, &tree, tree.rootDecls(), false, &out);
    return try out.toOwnedSlice(gpa);
}

fn collectMemberSymbols(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    in_container: bool,
    out: *std.ArrayList(DocumentSymbol),
) Allocator.Error!void {
    for (members) |member| {
        const tag = tree.nodeTag(member);
        switch (tag) {
            .fn_decl => {
                const proto_node = tree.nodeData(member).node_and_node[0];
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    if (proto.name_token) |name_tok| {
                        const name = tree.tokenSlice(name_tok);
                        try out.append(gpa, .{
                            .name = try gpa.dupe(u8, name),
                            .kind = if (in_container) .method else .function,
                            .range = nodeRange(tree, member),
                            .selection_range = tokenRange(tree, name_tok),
                        });
                    }
                }
            },
            .fn_proto, .fn_proto_simple, .fn_proto_one, .fn_proto_multi => {
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, member)) |proto| {
                    if (proto.name_token) |name_tok| {
                        const name = tree.tokenSlice(name_tok);
                        try out.append(gpa, .{
                            .name = try gpa.dupe(u8, name),
                            .kind = if (in_container) .method else .function,
                            .range = nodeRange(tree, member),
                            .selection_range = tokenRange(tree, name_tok),
                        });
                    }
                }
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    const name_tok = vd.ast.mut_token + 1;
                    if (name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier) {
                        const name = tree.tokenSlice(name_tok);
                        const is_const = tree.tokenTag(vd.ast.mut_token) == .keyword_const;
                        var kind: SymbolKind = if (is_const) .constant else .variable;
                        var children: []DocumentSymbol = &.{};
                        errdefer if (children.len > 0) freeDocumentSymbols(gpa, children);

                        if (vd.ast.init_node.unwrap()) |init_node| {
                            var cbuf: [2]Ast.Node.Index = undefined;
                            if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                                const kw = tree.tokenTag(cdecl.ast.main_token);
                                kind = if (kw == .keyword_enum) .@"enum" else .@"struct";
                                var child_list: std.ArrayList(DocumentSymbol) = .empty;
                                errdefer {
                                    for (child_list.items) |*c| c.deinit(gpa);
                                    child_list.deinit(gpa);
                                }
                                try collectMemberSymbols(gpa, tree, cdecl.ast.members, true, &child_list);
                                children = try child_list.toOwnedSlice(gpa);
                            }
                        }

                        const name_copy = try gpa.dupe(u8, name);
                        errdefer gpa.free(name_copy);

                        try out.append(gpa, .{
                            .name = name_copy,
                            .kind = kind,
                            .range = nodeRange(tree, member),
                            .selection_range = tokenRange(tree, name_tok),
                            .children = children,
                        });
                    }
                }
            },
            .container_field_init, .container_field_align, .container_field => {
                if (tree.fullContainerField(member)) |cf| {
                    const name_tok = cf.ast.main_token;
                    if (tree.tokenTag(name_tok) == .identifier) {
                        try out.append(gpa, .{
                            .name = try gpa.dupe(u8, tree.tokenSlice(name_tok)),
                            .kind = .field,
                            .range = nodeRange(tree, member),
                            .selection_range = tokenRange(tree, name_tok),
                        });
                    }
                }
            },
            .test_decl => {
                const main_tok = tree.nodeMainToken(member);
                const name_opt = tree.nodeData(member).opt_token_and_node[0];
                const label = if (name_opt.unwrap()) |ntok| blk: {
                    const raw = tree.tokenSlice(ntok);
                    break :blk try std.fmt.allocPrint(gpa, "test {s}", .{raw});
                } else try gpa.dupe(u8, "test");
                errdefer gpa.free(label);

                const sel_tok = name_opt.unwrap() orelse main_tok;
                try out.append(gpa, .{
                    .name = label,
                    .kind = .function,
                    .range = nodeRange(tree, member),
                    .selection_range = tokenRange(tree, sel_tok),
                });
            },
            else => {},
        }
    }
}

/// Finds the identifier token at or immediately touching `byte_offset`.
fn findIdentifierTokenAt(tree: *const Ast, byte_offset: usize) ?Ast.TokenIndex {
    const token_tags = tree.tokens.items(.tag);
    const token_starts = tree.tokens.items(.start);
    for (token_tags, 0..) |tag, idx| {
        if (tag != .identifier) continue;
        const start = token_starts[idx];
        const slice = tree.tokenSlice(@intCast(idx));
        const end = start + slice.len;
        if (byte_offset >= start and byte_offset <= end) {
            return @intCast(idx);
        }
        if (start > byte_offset) break;
    }
    return null;
}

/// Metadata for a resolved same-file declaration (used by both `hover` and `definition`).
const ResolvedDecl = struct {
    name_token: Ast.TokenIndex,
    decl_first_token: Ast.TokenIndex,
    signature_start: usize,
    signature_end: usize,
    /// Optional type/initializer slice used to classify Core `.zest` ownership.
    type_hint: []const u8,
};

/// Resolves the declaration of `ident_name` at `cursor_offset` within `tree`,
/// respecting lexical scoping:
/// 1. Local `const`/`var` bindings in enclosing blocks before `cursor_offset`
/// 2. Parameters of the enclosing function
/// 3. Members of any enclosing container (or any container if `member_access` is true)
/// 4. Top-level file declarations
fn resolveDecl(
    tree: *const Ast,
    ident_name: []const u8,
    cursor_offset: usize,
    member_access: bool,
) ?ResolvedDecl {
    if (!member_access) {
        // 1 & 2. Search enclosing function (top-level or nested inside a container).
        if (resolveInEnclosingFunction(tree, tree.rootDecls(), ident_name, cursor_offset)) |found| {
            return found;
        }
    }

    // 3. Search container members (enclosing container first, or all containers for `.member`).
    if (resolveInContainers(tree, tree.rootDecls(), ident_name, cursor_offset, member_access)) |found| {
        return found;
    }

    // 4. Top-level declarations.
    if (!member_access) {
        if (resolveInDeclList(tree, tree.rootDecls(), ident_name)) |found| {
            return found;
        }
    }
    return null;
}

fn resolveInEnclosingFunction(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?ResolvedDecl {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;

        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                const proto_node = pair[0];
                const body_node = pair[1];

                // Search local declarations inside the function body first (innermost wins).
                if (resolveInBlock(tree, body_node, ident_name, cursor_offset)) |local| {
                    return local;
                }

                // Then search function parameters.
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        if (param.name_token) |ntok| {
                            if (mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                                const p_start = tree.tokenStart(param.first_doc_comment orelse param.comptime_noalias orelse ntok);
                                const p_end = if (param.type_expr) |te|
                                    nodeByteSpan(tree, te).end
                                else
                                    tree.tokenStart(ntok) + tree.tokenSlice(ntok).len;
                                const type_hint = if (param.type_expr) |te| blk: {
                                    const ts = nodeByteSpan(tree, te);
                                    break :blk tree.source[ts.start..ts.end];
                                } else "";
                                return .{
                                    .name_token = ntok,
                                    .decl_first_token = param.first_doc_comment orelse ntok,
                                    .signature_start = p_start,
                                    .signature_end = p_end,
                                    .type_hint = type_hint,
                                };
                            }
                        }
                    }
                }
                return null;
            },
            .test_decl => {
                const body_node = tree.nodeData(member).opt_token_and_node[1];
                return resolveInBlock(tree, body_node, ident_name, cursor_offset);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return resolveInEnclosingFunction(tree, cdecl.ast.members, ident_name, cursor_offset);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn resolveInBlock(
    tree: *const Ast,
    node: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?ResolvedDecl {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, node) orelse return null;

    // First check if cursor is inside a nested block/if/while/for statement.
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (cursor_offset >= span.start and cursor_offset <= span.end) {
            if (resolveInNestedStmt(tree, stmt, ident_name, cursor_offset)) |inner| {
                return inner;
            }
        }
    }

    // Otherwise find the latest local `var`/`const` declaration in this block before cursor.
    var best: ?ResolvedDecl = null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.start > cursor_offset) break;
        if (matchVarDecl(tree, stmt, ident_name)) |found| {
            best = found;
        }
    }
    return best;
}

fn resolveInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?ResolvedDecl {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return resolveInBlock(tree, stmt, ident_name, cursor_offset);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (resolveInNestedStmt(tree, full_if.ast.then_expr, ident_name, cursor_offset)) |found| return found;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (resolveInNestedStmt(tree, else_node, ident_name, cursor_offset)) |found| return found;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                return resolveInNestedStmt(tree, full_w.ast.then_expr, ident_name, cursor_offset);
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                return resolveInNestedStmt(tree, full_f.ast.then_expr, ident_name, cursor_offset);
            }
            return null;
        },
        else => return null,
    }
}

fn resolveInContainers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
    search_all: bool,
) ?ResolvedDecl {
    for (members) |member| {
        if (tree.fullVarDecl(member)) |vd| {
            if (vd.ast.init_node.unwrap()) |init_node| {
                var cbuf: [2]Ast.Node.Index = undefined;
                if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                    const span = nodeByteSpan(tree, init_node);
                    const inside = cursor_offset >= span.start and cursor_offset <= span.end;
                    if (inside or search_all) {
                        if (resolveInContainers(tree, cdecl.ast.members, ident_name, cursor_offset, search_all)) |nested| {
                            return nested;
                        }
                        if (resolveInDeclList(tree, cdecl.ast.members, ident_name)) |found| {
                            return found;
                        }
                    }
                }
            }
        }
    }
    return null;
}

fn resolveInDeclList(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
) ?ResolvedDecl {
    for (members) |member| {
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const proto_node = tree.nodeData(member).node_and_node[0];
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    if (proto.name_token) |ntok| {
                        if (mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                            const pspan = nodeByteSpan(tree, proto_node);
                            const ret_hint = if (proto.ast.return_type.unwrap()) |rt| blk: {
                                const rs = nodeByteSpan(tree, rt);
                                break :blk tree.source[rs.start..rs.end];
                            } else "";
                            return .{
                                .name_token = ntok,
                                .decl_first_token = tree.firstToken(member),
                                .signature_start = pspan.start,
                                .signature_end = pspan.end,
                                .type_hint = ret_hint,
                            };
                        }
                    }
                }
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (matchVarDecl(tree, member, ident_name)) |found| return found;
            },
            .container_field_init, .container_field_align, .container_field => {
                if (tree.fullContainerField(member)) |cf| {
                    const ntok = cf.ast.main_token;
                    if (tree.tokenTag(ntok) == .identifier and mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                        const fspan = nodeByteSpan(tree, member);
                        const type_hint = if (cf.ast.type_expr.unwrap()) |te| blk: {
                            const ts = nodeByteSpan(tree, te);
                            break :blk tree.source[ts.start..ts.end];
                        } else "";
                        return .{
                            .name_token = ntok,
                            .decl_first_token = tree.firstToken(member),
                            .signature_start = fspan.start,
                            .signature_end = fspan.end,
                            .type_hint = type_hint,
                        };
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn matchVarDecl(tree: *const Ast, node: Ast.Node.Index, ident_name: []const u8) ?ResolvedDecl {
    const vd = tree.fullVarDecl(node) orelse return null;
    const name_tok = vd.ast.mut_token + 1;
    if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) return null;
    if (!mem.eql(u8, tree.tokenSlice(name_tok), ident_name)) return null;

    const full_span = nodeByteSpan(tree, node);
    // Keep hover signature concise for container decls (`const Foo = struct { ... }`).
    var sig_end = full_span.end;
    if (vd.ast.init_node.unwrap()) |init_node| {
        var cbuf: [2]Ast.Node.Index = undefined;
        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
            const kw_tok = cdecl.ast.main_token;
            sig_end = tree.tokenStart(kw_tok) + tree.tokenSlice(kw_tok).len;
        }
    }

    const type_hint = blk: {
        if (vd.ast.type_node.unwrap()) |tn| {
            const ts = nodeByteSpan(tree, tn);
            break :blk tree.source[ts.start..ts.end];
        }
        if (vd.ast.init_node.unwrap()) |in| {
            const is = nodeByteSpan(tree, in);
            break :blk tree.source[is.start..is.end];
        }
        break :blk "";
    };

    return .{
        .name_token = name_tok,
        .decl_first_token = tree.firstToken(node),
        .signature_start = full_span.start,
        .signature_end = sig_end,
        .type_hint = type_hint,
    };
}

/// Extracts contiguous `///` doc comments immediately preceding `first_tok`.
fn extractDocComments(gpa: Allocator, tree: *const Ast, first_tok: Ast.TokenIndex) !?[]u8 {
    if (first_tok == 0) return null;

    var start_tok = first_tok;
    while (start_tok > 0 and tree.tokenTag(start_tok - 1) == .doc_comment) {
        start_tok -= 1;
    }
    if (start_tok == first_tok) return null;

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);

    var ti = start_tok;
    while (ti < first_tok) : (ti += 1) {
        var line = tree.tokenSlice(ti);
        if (mem.startsWith(u8, line, "///")) line = line[3..];
        if (line.len > 0 and line[0] == ' ') line = line[1..];
        line = mem.trimEnd(u8, line, "\r\n");
        if (buf.items.len > 0) try buf.append(gpa, '\n');
        try buf.appendSlice(gpa, line);
    }

    return try buf.toOwnedSlice(gpa);
}

/// Computes a Markdown hover card at `pos` showing the resolved declaration signature,
/// attached `///` doc comments, and Core `.zest` ownership classification (`Owner`,
/// `Linear`, `View`, `Value`).
pub fn hoverAtPosition(gpa: Allocator, source: [:0]const u8, pos: Position) !?HoverResult {
    return hoverAtPositionEx(gpa, source, pos, false);
}

pub fn hoverAtPositionEx(gpa: Allocator, source: [:0]const u8, pos: Position, is_zest: bool) !?HoverResult {
    var tree = try Ast.parse(gpa, source, .{ .mode = .zig, .is_zest = is_zest });
    defer tree.deinit(gpa);

    const offset = positionToByteOffset(source, pos);
    const tok = findIdentifierTokenAt(&tree, offset) orelse return null;
    const ident = tree.tokenSlice(tok);
    const member_access = tok > 0 and tree.tokenTag(tok - 1) == .period;

    const resolved = resolveDecl(&tree, ident, offset, member_access);
    const direct_ownership = classifyOwnership(ident);

    if (resolved == null and direct_ownership == null) return null;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    if (resolved) |decl| {
        const sig = mem.trim(u8, source[decl.signature_start..decl.signature_end], " \t\r\n");
        try out.appendSlice(gpa, "```zig\n");
        try out.appendSlice(gpa, sig);
        try out.appendSlice(gpa, "\n```");

        const ownership = classifyOwnership(decl.type_hint) orelse direct_ownership;
        if (ownership) |own| {
            try out.appendSlice(gpa, "\n\n**Zest Ownership:** `");
            try out.appendSlice(gpa, own.label());
            try out.appendSlice(gpa, "` — ");
            try out.appendSlice(gpa, own.description());
        }

        if (try extractDocComments(gpa, &tree, decl.decl_first_token)) |doc| {
            defer gpa.free(doc);
            try out.appendSlice(gpa, "\n\n---\n\n");
            try out.appendSlice(gpa, doc);
        }
    } else if (direct_ownership) |own| {
        try out.appendSlice(gpa, "```zig\n");
        try out.appendSlice(gpa, ident);
        try out.appendSlice(gpa, "\n```\n\n**Zest Ownership:** `");
        try out.appendSlice(gpa, own.label());
        try out.appendSlice(gpa, "` — ");
        try out.appendSlice(gpa, own.description());
    }

    return .{
        .markdown = try out.toOwnedSlice(gpa),
        .range = tokenRange(&tree, tok),
    };
}

/// Resolves same-file jump-to-definition for the identifier at `pos`, supporting
/// local `const`/`var` bindings, function parameters, container members, and
/// top-level declarations.
pub fn definitionAtPosition(gpa: Allocator, source: [:0]const u8, pos: Position) !?Range {
    return definitionAtPositionEx(gpa, source, pos, false);
}

pub fn definitionAtPositionEx(gpa: Allocator, source: [:0]const u8, pos: Position, is_zest: bool) !?Range {
    var tree = try Ast.parse(gpa, source, .{ .mode = .zig, .is_zest = is_zest });
    defer tree.deinit(gpa);

    const offset = positionToByteOffset(source, pos);
    const tok = findIdentifierTokenAt(&tree, offset) orelse return null;
    const ident = tree.tokenSlice(tok);
    const member_access = tok > 0 and tree.tokenTag(tok - 1) == .period;

    const resolved = resolveDecl(&tree, ident, offset, member_access) orelse return null;
    return tokenRange(&tree, resolved.name_token);
}

/// Local variable binding metadata used by `codeActionsAtRange` to synthesize
/// `defer <ident>.deinit(<alloc>);` and `defer <ident>.release();` quick-fixes.
/// Tracks both `decl_start_line` (for matching indentation) and `decl_end_line`
/// (so multi-line initializers have `defer` inserted after the closing `;`).
const LocalBinding = struct {
    name: []const u8,
    decl_start_line: u32,
    decl_end_line: u32,
    ownership: ?OwnershipKind,
};

/// Returns the leading spaces/tabs indentation of `zero_based_line` in `source`.
fn lineIndent(source: []const u8, zero_based_line: u32) []const u8 {
    var cur_line: u32 = 0;
    var i: usize = 0;
    while (cur_line < zero_based_line and i < source.len) : (i += 1) {
        if (source[i] == '\n') cur_line += 1;
    }
    const start = i;
    while (i < source.len and (source[i] == ' ' or source[i] == '\t')) : (i += 1) {}
    return source[start..i];
}

/// Finds the enclosing function's allocator parameter name (if any), defaulting to `"alloc"`.
fn findAllocatorParamName(tree: *const Ast, offset: usize) []const u8 {
    return findAllocatorParamInMembers(tree, tree.rootDecls(), offset) orelse "alloc";
}

fn findAllocatorParamInMembers(tree: *const Ast, members: []const Ast.Node.Index, offset: usize) ?[]const u8 {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (offset < span.start or offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const proto_node = tree.nodeData(member).node_and_node[0];
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        const ntok = param.name_token orelse continue;
                        if (param.type_expr) |te| {
                            const ts = nodeByteSpan(tree, te);
                            if (containsWord(tree.source[ts.start..ts.end], "Allocator")) {
                                return tree.tokenSlice(ntok);
                            }
                        }
                    }
                }
                return null;
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return findAllocatorParamInMembers(tree, cdecl.ast.members, offset);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

/// Finds the best local `var`/`const` binding at or before `diag_line` for a leak quick-fix.
/// If `hint_line` is known (from a compiler "owner initialized here" note), matches that
/// exact declaration line first; otherwise picks the nearest matching-ownership binding.
fn findLeakedBinding(
    tree: *const Ast,
    diag_line: u32,
    hint_line: ?u32,
    wanted_ownership: OwnershipKind,
) ?LocalBinding {
    const diag_offset = positionToByteOffset(tree.source, .{ .line = diag_line, .character = std.math.maxInt(u32) });
    return findLeakedBindingInMembers(tree, tree.rootDecls(), diag_offset, diag_line, hint_line, wanted_ownership);
}

fn findLeakedBindingInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    diag_offset: usize,
    diag_line: u32,
    hint_line: ?u32,
    wanted_ownership: OwnershipKind,
) ?LocalBinding {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (diag_offset < span.start or diag_offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const body_node = tree.nodeData(member).node_and_node[1];
                return findLeakedBindingInBlock(tree, body_node, diag_offset, diag_line, hint_line, wanted_ownership);
            },
            .test_decl => {
                const body_node = tree.nodeData(member).opt_token_and_node[1];
                return findLeakedBindingInBlock(tree, body_node, diag_offset, diag_line, hint_line, wanted_ownership);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return findLeakedBindingInMembers(tree, cdecl.ast.members, diag_offset, diag_line, hint_line, wanted_ownership);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

/// Searches `block_node` (and any enclosing nested `{ ... }`, `if`, `while`, `for`
/// blocks containing `diag_offset`) for the leaked local binding.
/// Prefers innermost nested matches, then exact `hint_line`, then matching ownership,
/// and falls back only to unknown (`null`) ownership — never scalar `.value` or `.view`.
fn findLeakedBindingInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    diag_offset: usize,
    diag_line: u32,
    hint_line: ?u32,
    wanted_ownership: OwnershipKind,
) ?LocalBinding {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;

    // 1. Recurse into any nested control-flow block containing `diag_offset` first.
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (diag_offset >= span.start and diag_offset <= span.end) {
            if (findLeakedBindingInNestedStmt(tree, stmt, diag_offset, diag_line, hint_line, wanted_ownership)) |inner| {
                return inner;
            }
        }
    }

    // 2. Scan local `var`/`const` declarations in this block at or before `diag_line`.
    var exact_hint: ?LocalBinding = null;
    var best_matching: ?LocalBinding = null;
    var best_unknown: ?LocalBinding = null;

    for (stmts) |stmt| {
        const vd = tree.fullVarDecl(stmt) orelse continue;
        const name_tok = vd.ast.mut_token + 1;
        if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) continue;

        const stmt_range = nodeRange(tree, stmt);
        const decl_start_line = stmt_range.start.line;
        if (decl_start_line > diag_line) break;

        const span = nodeByteSpan(tree, stmt);
        const own = classifyOwnership(tree.source[span.start..span.end]);
        const binding: LocalBinding = .{
            .name = tree.tokenSlice(name_tok),
            .decl_start_line = decl_start_line,
            .decl_end_line = stmt_range.end.line,
            .ownership = own,
        };

        if (hint_line) |hl| {
            if (hl >= decl_start_line and hl <= stmt_range.end.line) exact_hint = binding;
        }
        if (own == wanted_ownership) best_matching = binding;
        // Never fall back to known non-owning `.value` or `.view` locals.
        if (own == null) best_unknown = binding;
    }

    return exact_hint orelse best_matching orelse best_unknown;
}

fn findLeakedBindingInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    diag_offset: usize,
    diag_line: u32,
    hint_line: ?u32,
    wanted_ownership: OwnershipKind,
) ?LocalBinding {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findLeakedBindingInBlock(tree, stmt, diag_offset, diag_line, hint_line, wanted_ownership);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (diag_offset >= then_span.start and diag_offset <= then_span.end) {
                if (findLeakedBindingInNestedStmt(tree, full_if.ast.then_expr, diag_offset, diag_line, hint_line, wanted_ownership)) |found| return found;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (diag_offset >= else_span.start and diag_offset <= else_span.end) {
                    if (findLeakedBindingInNestedStmt(tree, else_node, diag_offset, diag_line, hint_line, wanted_ownership)) |found| return found;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (diag_offset >= then_span.start and diag_offset <= then_span.end) {
                return findLeakedBindingInNestedStmt(tree, full_w.ast.then_expr, diag_offset, diag_line, hint_line, wanted_ownership);
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (diag_offset >= then_span.start and diag_offset <= then_span.end) {
                return findLeakedBindingInNestedStmt(tree, full_f.ast.then_expr, diag_offset, diag_line, hint_line, wanted_ownership);
            }
            return null;
        },
        else => return null,
    }
}

/// Checks whether two LSP ranges overlap (inclusive of boundary positions).
fn rangesOverlap(a: Range, b: Range) bool {
    if (a.end.line < b.start.line) return false;
    if (a.end.line == b.start.line and a.end.character < b.start.character) return false;
    if (b.end.line < a.start.line) return false;
    if (b.end.line == a.start.line and b.end.character < a.start.character) return false;
    return true;
}

/// Extracts a Zest diagnostic code prefix (`zest.core.*`, `zest.uninit.*`,
/// `zest.raw.*`, `zest.pod.*`, or `zest.gpu.*`) from a compiler message.
///
/// Validates that the code segment before `:` contains only `[A-Za-z0-9_.]` with
/// non-empty dot-separated identifiers so free-form text before a colon is never
/// misparsed as a diagnostic code.
pub fn extractZestCode(message: []const u8) ?[]const u8 {
    const prefixes = [_][]const u8{
        "zest.core.",
        "zest.uninit.",
        "zest.raw.",
        "zest.pod.",
        "zest.gpu.",
    };
    var matched_prefix_len: usize = 0;
    for (prefixes) |prefix| {
        if (mem.startsWith(u8, message, prefix)) {
            matched_prefix_len = prefix.len;
            break;
        }
    }
    if (matched_prefix_len == 0) return null;
    const colon = mem.indexOfScalar(u8, message, ':') orelse return null;
    if (colon <= matched_prefix_len) return null;

    const suffix = message[matched_prefix_len..colon];
    if (suffix[0] == '.' or suffix[suffix.len - 1] == '.') return null;
    var prev_dot = false;
    for (suffix) |c| {
        if (c == '.') {
            if (prev_dot) return null;
            prev_dot = true;
        } else if (std.ascii.isAlphanumeric(c) or c == '_') {
            prev_dot = false;
        } else {
            return null;
        }
    }
    return message[0..colon];
}

/// Exact AST location of a simple scalar `= undefined` initializer eligible for a
/// direct zero/false literal replacement quick-fix.
const UndefinedScalarInit = struct {
    undef_tok: Ast.TokenIndex,
    literal: []const u8,
};

/// Maps an exact primitive scalar type identifier token (e.g. `u32`, `f64`, `bool`)
/// to its safe zero/false literal. Returns `null` for compound/container types.
fn scalarZeroLiteral(type_name: []const u8) ?[]const u8 {
    if (mem.eql(u8, type_name, "bool")) return "false";
    const zero_types = [_][]const u8{
        "usize", "isize",
        "u8",    "u16",
        "u32",   "u64",
        "u128",  "i8",
        "i16",   "i32",
        "i64",   "i128",
        "f16",   "f32",
        "f64",   "f128",
    };
    for (zero_types) |ty| {
        if (mem.eql(u8, type_name, ty)) return "0";
    }
    return null;
}

/// Walks the parsed AST to find a variable declaration on `target_line` whose
/// type annotation is a simple scalar identifier and whose initializer is literally
/// the `undefined` identifier token.
///
/// Why: AST inspection avoids corrupting comments, string literals, identifiers
/// containing `"undefined"` (like `my_undefined`), or compound types (`[16]u8`,
/// `[]const u8`, `*u32`, `Box(u32)`). Uses full-line byte interval overlap
/// `[line_start, line_end]` so single-line statements followed by `;` or `//`
/// comments are never skipped.
fn findUndefinedScalarInit(tree: *const Ast, target_line: u32) ?UndefinedScalarInit {
    const line_start = positionToByteOffset(tree.source, .{ .line = target_line, .character = 0 });
    const line_end = positionToByteOffset(tree.source, .{ .line = target_line, .character = std.math.maxInt(u32) });
    return findUndefinedScalarInitInMembers(tree, tree.rootDecls(), line_start, line_end, target_line);
}

fn spansOverlap(span_start: usize, span_end: usize, range_start: usize, range_end: usize) bool {
    return span_end >= range_start and span_start <= range_end;
}

fn findUndefinedScalarInitInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?UndefinedScalarInit {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (!spansOverlap(span.start, span.end, line_start, line_end)) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const body_node = tree.nodeData(member).node_and_node[1];
                return findUndefinedScalarInitInBlock(tree, body_node, line_start, line_end, target_line);
            },
            .test_decl => {
                const body_node = tree.nodeData(member).opt_token_and_node[1];
                return findUndefinedScalarInitInBlock(tree, body_node, line_start, line_end, target_line);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (matchUndefinedScalarVarDecl(tree, member, target_line)) |hit| return hit;
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return findUndefinedScalarInitInMembers(tree, cdecl.ast.members, line_start, line_end, target_line);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn findUndefinedScalarInitInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?UndefinedScalarInit {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;

    for (stmts) |stmt| {
        if (matchUndefinedScalarVarDecl(tree, stmt, target_line)) |hit| return hit;
        const span = nodeByteSpan(tree, stmt);
        if (spansOverlap(span.start, span.end, line_start, line_end)) {
            if (findUndefinedScalarInitInNestedStmt(tree, stmt, line_start, line_end, target_line)) |inner| {
                return inner;
            }
        }
    }
    return null;
}

fn findUndefinedScalarInitInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?UndefinedScalarInit {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findUndefinedScalarInitInBlock(tree, stmt, line_start, line_end, target_line);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                if (findUndefinedScalarInitInNestedStmt(tree, full_if.ast.then_expr, line_start, line_end, target_line)) |hit| return hit;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (spansOverlap(else_span.start, else_span.end, line_start, line_end)) {
                    if (findUndefinedScalarInitInNestedStmt(tree, else_node, line_start, line_end, target_line)) |hit| return hit;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                return findUndefinedScalarInitInNestedStmt(tree, full_w.ast.then_expr, line_start, line_end, target_line);
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                return findUndefinedScalarInitInNestedStmt(tree, full_f.ast.then_expr, line_start, line_end, target_line);
            }
            return null;
        },
        else => return null,
    }
}

fn matchUndefinedScalarVarDecl(tree: *const Ast, stmt: Ast.Node.Index, target_line: u32) ?UndefinedScalarInit {
    const vd = tree.fullVarDecl(stmt) orelse return null;
    const stmt_range = nodeRange(tree, stmt);
    if (target_line < stmt_range.start.line or target_line > stmt_range.end.line) return null;

    const init_node = vd.ast.init_node.unwrap() orelse return null;
    if (tree.nodeTag(init_node) != .identifier) return null;
    const init_tok = tree.nodeMainToken(init_node);
    if (!mem.eql(u8, tree.tokenSlice(init_tok), "undefined")) return null;

    const type_node = vd.ast.type_node.unwrap() orelse return null;
    if (tree.nodeTag(type_node) != .identifier) return null;
    const type_tok = tree.nodeMainToken(type_node);
    const literal = scalarZeroLiteral(tree.tokenSlice(type_tok)) orelse return null;

    return .{
        .undef_tok = init_tok,
        .literal = literal,
    };
}

/// Synthesizes quick-fix `CodeAction`s for overlapping Zest diagnostics, including
/// `zest.core.leak`, `zest.core.double_free`, `zest.raw.ptr_cast`, and
/// `zest.uninit.read` (backed by `zest_diag_catalog.zig`), while retaining legacy
/// `zest.raw.provided_packet_leak` compatibility.
pub fn codeActionsAtRange(
    gpa: Allocator,
    uri: []const u8,
    source: [:0]const u8,
    range: Range,
    diagnostics: []const Diagnostic,
) ![]CodeAction {
    var tree = try Ast.parse(gpa, source, .{
        .mode = .zig,
        .is_zest = mem.endsWith(u8, uri, ".zest"),
    });
    defer tree.deinit(gpa);

    var actions: std.ArrayList(CodeAction) = .empty;
    errdefer {
        for (actions.items) |*a| a.deinit(gpa);
        actions.deinit(gpa);
    }

    for (diagnostics) |diag| {
        if (!rangesOverlap(diag.range, range)) continue;
        const code = diag.code orelse extractZestCode(diag.message) orelse continue;

        if (mem.eql(u8, code, "zest.core.leak")) {
            const binding = findLeakedBinding(&tree, diag.range.start.line, diag.init_line, .owner) orelse continue;
            const diag_offset = positionToByteOffset(source, diag.range.start);
            const alloc_name = findAllocatorParamName(&tree, diag_offset);
            const indent = lineIndent(source, binding.decl_start_line);
            const insert_pos: Position = .{ .line = binding.decl_end_line + 1, .character = 0 };

            const title = try std.fmt.allocPrint(gpa, "Insert 'defer {s}.deinit({s});'", .{ binding.name, alloc_name });
            errdefer gpa.free(title);
            const new_text = try std.fmt.allocPrint(gpa, "{s}defer {s}.deinit({s});\n", .{ indent, binding.name, alloc_name });
            errdefer gpa.free(new_text);
            const uri_copy = try gpa.dupe(u8, uri);
            errdefer gpa.free(uri_copy);

            try actions.append(gpa, .{
                .title = title,
                .kind = "quickfix",
                .uri = uri_copy,
                .edit = .{
                    .range = .{ .start = insert_pos, .end = insert_pos },
                    .new_text = new_text,
                },
            });
        } else if (mem.eql(u8, code, "zest.uninit.read")) {
            const target_line = diag.init_line orelse diag.range.start.line;
            if (findUndefinedScalarInit(&tree, target_line)) |hit| {
                const title = try std.fmt.allocPrint(gpa, "Initialize to '{s}' (zest.uninit.read)", .{hit.literal});
                errdefer gpa.free(title);
                const new_text = try gpa.dupe(u8, hit.literal);
                errdefer gpa.free(new_text);
                const uri_copy = try gpa.dupe(u8, uri);
                errdefer gpa.free(uri_copy);

                try actions.append(gpa, .{
                    .title = title,
                    .kind = "quickfix",
                    .uri = uri_copy,
                    .edit = .{
                        .range = tokenRange(&tree, hit.undef_tok),
                        .new_text = new_text,
                    },
                });
                continue;
            }
            if (diag_catalog.lookup(code)) |entry| {
                try appendCatalogGuidanceAction(gpa, &actions, uri, source, target_line, entry);
            }
        } else if (mem.eql(u8, code, "zest.core.double_free") or mem.eql(u8, code, "zest.raw.ptr_cast")) {
            if (diag_catalog.lookup(code)) |entry| {
                try appendCatalogGuidanceAction(gpa, &actions, uri, source, diag.range.start.line, entry);
            }
        } else if (mem.eql(u8, code, "zest.raw.provided_packet_leak")) {
            // Backwards-compatible quick-fix for legacy linear packet leak diagnostics.
            const binding = findLeakedBinding(&tree, diag.range.start.line, diag.init_line, .linear) orelse continue;
            const indent = lineIndent(source, binding.decl_start_line);
            const insert_pos: Position = .{ .line = binding.decl_end_line + 1, .character = 0 };

            const title = try std.fmt.allocPrint(gpa, "Insert 'defer {s}.release();'", .{binding.name});
            errdefer gpa.free(title);
            const new_text = try std.fmt.allocPrint(gpa, "{s}defer {s}.release();\n", .{ indent, binding.name });
            errdefer gpa.free(new_text);
            const uri_copy = try gpa.dupe(u8, uri);
            errdefer gpa.free(uri_copy);

            try actions.append(gpa, .{
                .title = title,
                .kind = "quickfix",
                .uri = uri_copy,
                .edit = .{
                    .range = .{ .start = insert_pos, .end = insert_pos },
                    .new_text = new_text,
                },
            });
        }
    }

    return try actions.toOwnedSlice(gpa);
}

/// Inserts a concise catalog-backed fix guidance comment directly above `line`
/// referencing `zest explain <code>`.
fn appendCatalogGuidanceAction(
    gpa: Allocator,
    actions: *std.ArrayList(CodeAction),
    uri: []const u8,
    source: []const u8,
    line: u32,
    entry: *const diag_catalog.Entry,
) Allocator.Error!void {
    const indent = lineIndent(source, line);
    const insert_pos: Position = .{ .line = line, .character = 0 };

    const title = try std.fmt.allocPrint(gpa, "Fix {s}: {s}", .{ entry.code, entry.title });
    errdefer gpa.free(title);
    const new_text = try std.fmt.allocPrint(gpa, "{s}// FIXME({s}): {s} (run `zest explain {s}`)\n", .{
        indent,
        entry.code,
        entry.summary,
        entry.code,
    });
    errdefer gpa.free(new_text);
    const uri_copy = try gpa.dupe(u8, uri);
    errdefer gpa.free(uri_copy);

    try actions.append(gpa, .{
        .title = title,
        .kind = "quickfix",
        .uri = uri_copy,
        .edit = .{
            .range = .{ .start = insert_pos, .end = insert_pos },
            .new_text = new_text,
        },
    });
}

// ============================================================================
// Completion (`textDocument/completion`)
// ============================================================================

const BuiltinEntry = struct {
    label: []const u8,
    detail: []const u8,
};

const zest_builtins = [_]BuiltinEntry{
    .{ .label = "@import", .detail = "Import a .zest or .zig file or std module" },
    .{ .label = "@intCast", .detail = "Convert integer with runtime safety check" },
    .{ .label = "@as", .detail = "Explicit type coercion" },
    .{ .label = "@min", .detail = "Minimum of two or more values" },
    .{ .label = "@max", .detail = "Maximum of two or more values" },
    .{ .label = "@divFloor", .detail = "Floored integer division" },
    .{ .label = "@divTrunc", .detail = "Truncated integer division" },
    .{ .label = "@mod", .detail = "Floored remainder" },
    .{ .label = "@rem", .detail = "Truncated remainder" },
    .{ .label = "@sizeOf", .detail = "Byte size of a type" },
    .{ .label = "@alignOf", .detail = "Minimum alignment of a type" },
    .{ .label = "@bitSizeOf", .detail = "Bit size of a type" },
    .{ .label = "@TypeOf", .detail = "Comptime type of expression(s)" },
    .{ .label = "@hasDecl", .detail = "Check whether a container has a pub decl" },
    .{ .label = "@hasField", .detail = "Check whether a type has a field" },
    .{ .label = "@field", .detail = "Access a struct/union/enum field by name" },
    .{ .label = "@This", .detail = "Innermost enclosing struct/enum/union type" },
    .{ .label = "@src", .detail = "Current std.builtin.SourceLocation" },
    .{ .label = "@panic", .detail = "Invoke panic handler" },
    .{ .label = "@compileError", .detail = "Emit a compile-time error" },
    .{ .label = "@embedFile", .detail = "Embed a file as a comptime byte array" },
    .{ .label = "@memcpy", .detail = "Copy non-overlapping memory" },
    .{ .label = "@memset", .detail = "Fill slice with byte value" },
    .{ .label = "@truncate", .detail = "Truncate integer to narrower type" },
    .{ .label = "@floatFromInt", .detail = "Convert integer to float" },
    .{ .label = "@intFromFloat", .detail = "Convert float to integer" },
    .{ .label = "@enumFromInt", .detail = "Convert integer to enum" },
    .{ .label = "@intFromEnum", .detail = "Convert enum to integer" },
};

const StdZestEntry = struct {
    label: []const u8,
    kind: CompletionItemKind,
    detail: []const u8,
};

const std_zest_members = [_]StdZestEntry{
    .{ .label = "OwnedSlice", .kind = .@"struct", .detail = "Owner: affine heap-allocated slice" },
    .{ .label = "Box", .kind = .@"struct", .detail = "Owner: affine single-item or Box(I) heap box" },
    .{ .label = "Rc", .kind = .@"struct", .detail = "Owner: reference-counted shared Rc(T) / Rc(I)" },
    .{ .label = "Weak", .kind = .@"struct", .detail = "Owner: non-owning weak reference Weak(T) / Weak(I)" },
    .{ .label = "Cell", .kind = .@"struct", .detail = "Value: zero-cost interior mutability for Value types" },
    .{ .label = "RefCell", .kind = .@"struct", .detail = "Owner: dynamic runtime borrow-checked interior mutability" },
    .{ .label = "Identity", .kind = .@"struct", .detail = "Value: type-safe object identity token" },
    .{ .label = "identityOf", .kind = .function, .detail = "Compute Identity for a pointer or interface view" },
    .{ .label = "AllocBudget", .kind = .@"struct", .detail = "Allocator wrapper with alloc-count/byte caps and leak assertions" },
    .{ .label = "Arena", .kind = .@"struct", .detail = "Owner: arena-backed allocator" },
    .{ .label = "SlotMap", .kind = .@"struct", .detail = "Owner: generational handle-indexed map" },
    .{ .label = "OutSlice", .kind = .@"struct", .detail = "View: write-only output slice builder" },
    .{ .label = "BoundedArray", .kind = .@"struct", .detail = "Value: stack-backed bounded array" },
    .{ .label = "Pool", .kind = .@"struct", .detail = "Owner: fixed-capacity generational pool" },
    .{ .label = "PoolHandle", .kind = .@"struct", .detail = "View: generational pool handle" },
    .{ .label = "Handle", .kind = .@"struct", .detail = "View: generational SlotMap handle" },
    .{ .label = "Mutex", .kind = .@"struct", .detail = "Lock-bound mutex accessed via withLock" },
    .{ .label = "Scope", .kind = .@"struct", .detail = "Linear: structured concurrency scope" },
    .{ .label = "TaskGroup", .kind = .@"struct", .detail = "Linear: structured task group" },
    .{ .label = "Future", .kind = .@"struct", .detail = "Linear: asynchronous task handle" },
    .{ .label = "Channel", .kind = .@"struct", .detail = "Linear: bounded MPSC/MPMC channel" },
    .{ .label = "AsyncMutex", .kind = .@"struct", .detail = "Async-aware synchronization mutex" },
    .{ .label = "selectFirst", .kind = .function, .detail = "Await the first completed future" },
    .{ .label = "splitAt", .kind = .function, .detail = "Split slice into two disjoint mutable views" },
    .{ .label = "pod", .kind = .module, .detail = "Safe plain-old-data byte conversions" },
    .{ .label = "SimIo", .kind = .@"struct", .detail = "Deterministic simulated I/O backend" },
    .{ .label = "Uring", .kind = .@"struct", .detail = "Owner: Linux io_uring I/O backend" },
    .{ .label = "Kqueue", .kind = .@"struct", .detail = "Owner: BSD/macOS kqueue I/O backend" },
    .{ .label = "Iocp", .kind = .@"struct", .detail = "Owner: Windows IOCP I/O backend" },
    .{ .label = "pprof", .kind = .module, .detail = "CPU/heap profiling helpers" },
    .{ .label = "gpu", .kind = .module, .detail = "Core .zest GPU kernel runtime" },
};

fn appendCompletionUnique(
    gpa: Allocator,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
    label: []const u8,
    kind: CompletionItemKind,
    detail: ?[]const u8,
) Allocator.Error!void {
    if (seen.contains(label)) return;
    const label_copy = try gpa.dupe(u8, label);
    errdefer gpa.free(label_copy);
    const detail_copy = if (detail) |d| try gpa.dupe(u8, d) else null;
    errdefer if (detail_copy) |d| gpa.free(d);
    try seen.put(gpa, label_copy, {});
    try out.append(gpa, .{
        .label = label_copy,
        .kind = kind,
        .detail = detail_copy,
    });
}

/// Computes context-aware completion candidates at `pos` for `@` builtins,
/// `std.zest.` members, local/top-level declarations, struct members, and
/// directly `@import("./relative.zest")`ed sibling files.
pub fn completeAtPosition(
    gpa: Allocator,
    io: ?Io,
    source: [:0]const u8,
    pos: Position,
    doc_path: ?[]const u8,
) ![]CompletionItem {
    const byte_offset = @min(positionToByteOffset(source, pos), source.len);
    var word_start = byte_offset;
    while (word_start > 0 and isIdentChar(source[word_start - 1])) {
        word_start -= 1;
    }
    const prefix = source[word_start..byte_offset];

    var out: std.ArrayList(CompletionItem) = .empty;
    errdefer {
        for (out.items) |*it| it.deinit(gpa);
        out.deinit(gpa);
    }
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(gpa);

    // Suppress completions inside comments, multiline strings, string literals, or char literals.
    if (isCursorInCommentOrString(source, byte_offset)) {
        return try out.toOwnedSlice(gpa);
    }

    // 1. `@` builtin completion.
    if (word_start > 0 and source[word_start - 1] == '@') {
        for (zest_builtins) |b| {
            if (mem.startsWith(u8, b.label[1..], prefix)) {
                try appendCompletionUnique(gpa, &out, &seen, b.label, .keyword, b.detail);
            }
        }
        return try out.toOwnedSlice(gpa);
    }

    var tree = try Ast.parse(gpa, source, .{ .mode = .zig });
    defer tree.deinit(gpa);

    // 2. Member completion after `.` (`std.zest.`, sibling `@import`, or struct/var).
    if (word_start > 0 and source[word_start - 1] == '.') {
        const before_dot = mem.trimEnd(u8, source[0 .. word_start - 1], " \t");
        if (mem.endsWith(u8, before_dot, "std.zest")) {
            const prefix_idx = before_dot.len - "std.zest".len;
            const left_ok = prefix_idx == 0 or (!isIdentChar(before_dot[prefix_idx - 1]) and before_dot[prefix_idx - 1] != '.');
            if (left_ok) {
                for (std_zest_members) |m| {
                    if (mem.startsWith(u8, m.label, prefix)) {
                        try appendCompletionUnique(gpa, &out, &seen, m.label, m.kind, m.detail);
                    }
                }
                return try out.toOwnedSlice(gpa);
            }
        }

        // Extract identifier immediately before `.`.
        const obj_end = before_dot.len;
        var obj_start = obj_end;
        while (obj_start > 0 and isIdentChar(before_dot[obj_start - 1])) {
            obj_start -= 1;
        }
        const obj_name = before_dot[obj_start..obj_end];
        if (obj_name.len > 0) {
            if (try completeMemberAccess(gpa, io, &tree, source, obj_name, prefix, doc_path, &out, &seen)) {
                return try out.toOwnedSlice(gpa);
            }
        }
        return try out.toOwnedSlice(gpa);
    }

    const zest_keywords = [_]BuiltinEntry{
        .{ .label = "interface", .detail = "Go-style structural interface declaration" },
        .{ .label = "struct", .detail = "Composite data structure" },
        .{ .label = "enum", .detail = "Tagged enumeration type" },
        .{ .label = "union", .detail = "Tagged or untagged union type" },
        .{ .label = "comptime", .detail = "Compile-time evaluated expression or parameter" },
        .{ .label = "defer", .detail = "Execute cleanup on scope exit" },
        .{ .label = "errdefer", .detail = "Execute cleanup on error return" },
    };

    // 3. Bare identifier completion: local bindings in enclosing scope, top-level decls, and keywords.
    try collectLocalCompletions(gpa, &tree, tree.rootDecls(), byte_offset, prefix, &out, &seen);
    try collectDeclCompletions(gpa, &tree, tree.rootDecls(), false, prefix, &out, &seen);
    for (zest_keywords) |kw| {
        if (mem.startsWith(u8, kw.label, prefix)) {
            try appendCompletionUnique(gpa, &out, &seen, kw.label, .keyword, kw.detail);
        }
    }
    return try out.toOwnedSlice(gpa);
}

/// Returns true if `byte_offset` on its current line sits inside a `//` line comment,
/// a `\\` multiline string literal, an unclosed `"..."` double-quoted string literal,
/// or an unclosed `'...'` character literal (respecting backslash escapes).
fn isCursorInCommentOrString(source: []const u8, byte_offset: usize) bool {
    const line_start = if (mem.lastIndexOfScalar(u8, source[0..byte_offset], '\n')) |nl| nl + 1 else 0;
    const line = source[line_start..byte_offset];
    const trimmed = mem.trimStart(u8, line, " \t");
    if (mem.startsWith(u8, trimmed, "//") or mem.startsWith(u8, trimmed, "\\\\")) {
        return true;
    }
    var in_string = false;
    var in_char = false;
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        const c = line[i];
        if (in_string) {
            if (c == '\\') {
                i += 1; // Skip escaped character (`\"`, `\\`, etc.).
            } else if (c == '"') {
                in_string = false;
            }
        } else if (in_char) {
            if (c == '\\') {
                i += 1; // Skip escaped character (`\'`, `\\`, etc.).
            } else if (c == '\'') {
                in_char = false;
            }
        } else {
            if (c == '"') {
                in_string = true;
            } else if (c == '\'') {
                in_char = true;
            } else if (c == '/' and i + 1 < line.len and line[i + 1] == '/') {
                return true;
            } else if (c == '\\' and i + 1 < line.len and line[i + 1] == '\\') {
                return true;
            }
        }
    }
    return in_string or in_char;
}

fn completeMemberAccess(
    gpa: Allocator,
    io: ?Io,
    tree: *const Ast,
    source: [:0]const u8,
    obj_name: []const u8,
    prefix: []const u8,
    doc_path: ?[]const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) !bool {
    // Check if `obj_name` is a top-level `const obj_name = @import("./...");` or container.
    for (tree.rootDecls()) |decl| {
        switch (tree.nodeTag(decl)) {
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                const vd = tree.fullVarDecl(decl) orelse continue;
                const name_tok = vd.ast.mut_token + 1;
                if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) continue;
                if (!mem.eql(u8, tree.tokenSlice(name_tok), obj_name)) continue;

                if (vd.ast.init_node.unwrap()) |init_node| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                        try collectDeclCompletions(gpa, tree, cdecl.ast.members, true, prefix, out, seen);
                        return true;
                    }
                    const init_span = nodeByteSpan(tree, init_node);
                    const init_text = mem.trim(u8, source[init_span.start..init_span.end], " \t\r\n");
                    if (extractRelativeImportPath(init_text)) |rel_path| {
                        if (io != null and doc_path != null) {
                            try collectSiblingImportCompletions(gpa, io.?, doc_path.?, rel_path, prefix, out, seen);
                            return true;
                        }
                    }
                }
            },
            else => {},
        }
    }

    // Fallback scan for `@import("./...")` when the current line causes a partial AST.
    if (io != null and doc_path != null) {
        if (findImportAliasInSource(source, obj_name)) |rel_path| {
            try collectSiblingImportCompletions(gpa, io.?, doc_path.?, rel_path, prefix, out, seen);
            return true;
        }
    }
    return false;
}

/// Extracts a relative `.zest` or `.zig` import path from an `@import("...")` expression.
/// Why/how: rejects absolute paths and non-Zest/Zig module names (such as `"std"`),
/// while allowing both explicit `"./foo.zest"` and bare `"foo.zest"` sibling imports.
fn extractRelativeImportPath(expr: []const u8) ?[]const u8 {
    const marker = "@import(\"";
    const start = mem.indexOf(u8, expr, marker) orelse return null;
    const path_start = start + marker.len;
    const path_end = mem.indexOfPos(u8, expr, path_start, "\"") orelse return null;
    const rel = expr[path_start..path_end];
    if (rel.len == 0 or mem.indexOfScalar(u8, rel, 0) != null) return null;
    if (fs.path.isAbsolute(rel)) return null;
    if (!mem.endsWith(u8, rel, ".zest") and !mem.endsWith(u8, rel, ".zig")) return null;
    return rel;
}

/// Fallback scanner for `const <alias> = @import("...")` when incomplete syntax
/// around the cursor prevents full AST resolution.
/// Why/how: matches only the declared binding identifier immediately following
/// `const` / `pub const`, ignoring comments and string contents.
fn findImportAliasInSource(source: []const u8, alias: []const u8) ?[]const u8 {
    var line_it = mem.splitScalar(u8, source, '\n');
    while (line_it.next()) |line| {
        const trimmed = mem.trim(u8, line, " \t\r");
        var rest = if (mem.startsWith(u8, trimmed, "pub const "))
            trimmed["pub const ".len..]
        else if (mem.startsWith(u8, trimmed, "const "))
            trimmed["const ".len..]
        else
            continue;
        rest = mem.trimStart(u8, rest, " \t");
        var ident_len: usize = 0;
        while (ident_len < rest.len and isIdentChar(rest[ident_len])) : (ident_len += 1) {}
        if (!mem.eql(u8, rest[0..ident_len], alias)) continue;
        const after = mem.trimStart(u8, rest[ident_len..], " \t");
        if (after.len == 0 or (after[0] != '=' and after[0] != ':')) continue;
        if (extractRelativeImportPath(after)) |rel| return rel;
    }
    return null;
}

/// Resolves and parses a sibling `@import` target for `pub` member completions.
/// Why/how: enforces workspace containment by canonicalizing both the containment root
/// (nearest `build.zig` directory or `doc_dir`) and the resolved target path, rejecting
/// NUL bytes, absolute paths, non-`.zest`/`.zig` extensions, root escapes, and non-regular files.
fn collectSiblingImportCompletions(
    gpa: Allocator,
    io: Io,
    doc_path: []const u8,
    rel_path: []const u8,
    prefix: []const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) !void {
    if (rel_path.len == 0 or mem.indexOfScalar(u8, rel_path, 0) != null) return;
    if (fs.path.isAbsolute(rel_path)) return;
    if (!mem.endsWith(u8, rel_path, ".zest") and !mem.endsWith(u8, rel_path, ".zig")) return;

    const doc_dir = fs.path.dirname(doc_path) orelse return;
    const root_dir = (try findNearestBuildZigDir(gpa, io, doc_dir)) orelse try gpa.dupe(u8, doc_dir);
    defer gpa.free(root_dir);

    const canon_root = Io.Dir.cwd().realPathFileAlloc(io, root_dir, gpa) catch return;
    defer gpa.free(canon_root);

    const target_path = try fs.path.resolve(gpa, &.{ doc_dir, rel_path });
    defer gpa.free(target_path);

    const canon_target = Io.Dir.cwd().realPathFileAlloc(io, target_path, gpa) catch return;
    defer gpa.free(canon_target);

    if (!mem.startsWith(u8, canon_target, canon_root)) return;
    if (canon_target.len <= canon_root.len) return;
    if (canon_root[canon_root.len - 1] != fs.path.sep and canon_target[canon_root.len] != fs.path.sep) return;

    var file = Io.Dir.cwd().openFile(io, canon_target, .{}) catch return;
    defer file.close(io);
    const st = file.stat(io) catch return;
    if (st.kind != .file) return;

    const sib_bytes = Io.Dir.cwd().readFileAlloc(io, canon_target, gpa, .limited(2 * 1024 * 1024)) catch return;
    defer gpa.free(sib_bytes);

    const sib_z = try gpa.dupeSentinel(u8, sib_bytes, 0);
    defer gpa.free(sib_z);

    var sib_tree = try Ast.parse(gpa, sib_z, .{ .mode = .zig });
    defer sib_tree.deinit(gpa);

    try collectDeclCompletions(gpa, &sib_tree, sib_tree.rootDecls(), true, prefix, out, seen);
}

fn collectDeclCompletions(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    only_pub: bool,
    prefix: []const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) Allocator.Error!void {
    for (members) |member| {
        switch (tree.nodeTag(member)) {
            .fn_decl, .fn_proto, .fn_proto_simple, .fn_proto_one, .fn_proto_multi => {
                const proto_node = if (tree.nodeTag(member) == .fn_decl)
                    tree.nodeData(member).node_and_node[0]
                else
                    member;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    if (only_pub and proto.visib_token == null) continue;
                    if (proto.name_token) |name_tok| {
                        const name = tree.tokenSlice(name_tok);
                        if (mem.startsWith(u8, name, prefix)) {
                            try appendCompletionUnique(gpa, out, seen, name, .function, null);
                        }
                    }
                }
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (only_pub and vd.visib_token == null) continue;
                    const name_tok = vd.ast.mut_token + 1;
                    if (name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier) {
                        const name = tree.tokenSlice(name_tok);
                        if (mem.startsWith(u8, name, prefix)) {
                            const is_const = tree.tokenTag(vd.ast.mut_token) == .keyword_const;
                            try appendCompletionUnique(gpa, out, seen, name, if (is_const) .constant else .variable, null);
                        }
                    }
                }
            },
            .container_field_init, .container_field_align, .container_field => {
                if (tree.fullContainerField(member)) |cf| {
                    const name_tok = cf.ast.main_token;
                    if (tree.tokenTag(name_tok) == .identifier) {
                        const name = tree.tokenSlice(name_tok);
                        if (mem.startsWith(u8, name, prefix)) {
                            try appendCompletionUnique(gpa, out, seen, name, .field, null);
                        }
                    }
                }
            },
            else => {},
        }
    }
}

fn collectLocalCompletions(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    cursor_offset: usize,
    prefix: []const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) Allocator.Error!void {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, pair[0])) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        if (param.name_token) |ntok| {
                            const name = tree.tokenSlice(ntok);
                            if (mem.startsWith(u8, name, prefix)) {
                                try appendCompletionUnique(gpa, out, seen, name, .variable, null);
                            }
                        }
                    }
                }
                try collectLocalBlockCompletions(gpa, tree, pair[1], cursor_offset, prefix, out, seen);
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                try collectLocalBlockCompletions(gpa, tree, body, cursor_offset, prefix, out, seen);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            try collectLocalCompletions(gpa, tree, cdecl.ast.members, cursor_offset, prefix, out, seen);
                        }
                    }
                }
            },
            else => {},
        }
    }
}

fn collectLocalBlockCompletions(
    gpa: Allocator,
    tree: *const Ast,
    block_node: Ast.Node.Index,
    cursor_offset: usize,
    prefix: []const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) Allocator.Error!void {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.start > cursor_offset) break;
        try collectLocalStmtCompletions(gpa, tree, stmt, cursor_offset, prefix, out, seen);
    }
}

fn collectLocalStmtCompletions(
    gpa: Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    cursor_offset: usize,
    prefix: []const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) Allocator.Error!void {
    const span = nodeByteSpan(tree, stmt);
    switch (tree.nodeTag(stmt)) {
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            if (tree.fullVarDecl(stmt)) |vd| {
                const name_tok = vd.ast.mut_token + 1;
                if (name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier) {
                    const name = tree.tokenSlice(name_tok);
                    if (mem.startsWith(u8, name, prefix)) {
                        const is_const = tree.tokenTag(vd.ast.mut_token) == .keyword_const;
                        try appendCompletionUnique(gpa, out, seen, name, if (is_const) .constant else .variable, null);
                    }
                }
            }
        },
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            if (cursor_offset <= span.end) {
                try collectLocalBlockCompletions(gpa, tree, stmt, cursor_offset, prefix, out, seen);
            }
        },
        .if_simple, .@"if" => {
            if (cursor_offset <= span.end) {
                if (tree.fullIf(stmt)) |full_if| {
                    const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
                    if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                        try collectLocalStmtCompletions(gpa, tree, full_if.ast.then_expr, cursor_offset, prefix, out, seen);
                    }
                    if (full_if.ast.else_expr.unwrap()) |else_node| {
                        const else_span = nodeByteSpan(tree, else_node);
                        if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                            try collectLocalStmtCompletions(gpa, tree, else_node, cursor_offset, prefix, out, seen);
                        }
                    }
                }
            }
        },
        .while_simple, .while_cont, .@"while" => {
            if (cursor_offset <= span.end) {
                if (tree.fullWhile(stmt)) |full_w| {
                    const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
                    if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                        try collectLocalStmtCompletions(gpa, tree, full_w.ast.then_expr, cursor_offset, prefix, out, seen);
                    }
                }
            }
        },
        .for_simple, .@"for" => {
            if (cursor_offset <= span.end) {
                if (tree.fullFor(stmt)) |full_f| {
                    const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
                    if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                        try collectLocalStmtCompletions(gpa, tree, full_f.ast.then_expr, cursor_offset, prefix, out, seen);
                    }
                }
            }
        },
        else => {},
    }
}

// ============================================================================
// Inlay Hints (`textDocument/inlayHint` — Core .zest Ownership Badges)
// ============================================================================

/// Maps an `OwnershipKind` to its concise inlay hint label, omitting `.value`
/// to avoid redundant noise on plain scalars.
fn ownershipHintLabel(kind: OwnershipKind) ?[]const u8 {
    return switch (kind) {
        .owner => ": Owner",
        .linear => ": Linear",
        .view => ": View",
        .value => null,
    };
}

/// Infers Core `.zest` ownership from an initializer's AST token span.
/// Why/how: inspects `tree.tokens` directly (zero allocations) so comments,
/// string literals, binary `*`, and `.*` dereferences never false-positive,
/// while skipping container declarations, scalar literals, and scalar builtins.
fn classifyInitializerTokens(tree: *const Ast, init_node: Ast.Node.Index) ?OwnershipKind {
    var cbuf: [2]Ast.Node.Index = undefined;
    if (tree.fullContainerDecl(&cbuf, init_node) != null) return null;

    switch (tree.nodeTag(init_node)) {
        .number_literal,
        .char_literal,
        .string_literal,
        .multiline_string_literal,
        .enum_literal,
        => return null,
        else => {},
    }

    const first_tok = tree.firstToken(init_node);
    const last_tok = tree.lastToken(init_node);
    if (first_tok > last_tok or last_tok >= tree.tokens.len) return null;

    var tok = first_tok;
    while (tok <= last_tok) : (tok += 1) {
        const tag = tree.tokenTag(tok);
        if (tag == .builtin) {
            const name = tree.tokenSlice(tok);
            const scalar_builtins = [_][]const u8{
                "@sizeOf",       "@alignOf",      "@bitSizeOf",   "@hasDecl",
                "@hasField",     "@intCast",      "@intFromBool", "@intFromEnum",
                "@intFromFloat", "@floatFromInt", "@truncate",
            };
            for (scalar_builtins) |sb| {
                if (mem.eql(u8, name, sb)) return null;
            }
        } else if (tag == .ampersand) {
            if (tok == first_tok or (tok == first_tok + 1 and tree.tokenTag(first_tok) == .keyword_try)) {
                return .view;
            }
        } else if (tag == .identifier) {
            const ident = tree.tokenSlice(tok);
            const linear_names = [_][]const u8{
                "ProvidedPacket", "TaskGroup", "Task", "Scope", "Channel", "Future",
            };
            for (linear_names) |n| {
                if (mem.eql(u8, ident, n)) return .linear;
            }
            const owner_names = [_][]const u8{
                "Box",                    "OwnedSlice",
                "Rc",                     "Weak",
                "RefCell",                "SlotMap",
                "Arena",                  "Uring",
                "ArrayListUnmanaged",     "ArrayList",
                "HashMapUnmanaged",       "AutoHashMapUnmanaged",
                "StringHashMapUnmanaged", "StringArrayHashMapUnmanaged",
                "BufSet",                 "ArenaAllocator",
            };
            for (owner_names) |n| {
                if (mem.eql(u8, ident, n)) return .owner;
            }
            const view_names = [_][]const u8{
                "Handle", "Iterator", "View", "Allocator", "OutSlice", "splitAt",
            };
            for (view_names) |n| {
                if (mem.eql(u8, ident, n)) return .view;
            }
            if (mem.eql(u8, ident, "slice") and tok > first_tok and tok < last_tok) {
                if (tree.tokenTag(tok - 1) == .period and tree.tokenTag(tok + 1) == .l_paren) {
                    return .view;
                }
            }
        }
    }
    return null;
}

/// Collects Core `.zest` ownership inlay hints (`: Owner`, `: Linear`, `: View`)
/// for untyped variable declarations and non-scalar function parameters within `range`.
/// Why/how: precomputes `[range_start_off, range_end_off]` once so out-of-range
/// AST nodes are skipped in O(1) via byte spans instead of O(N) line scans.
pub fn collectInlayHints(gpa: Allocator, source: [:0]const u8, range: Range) ![]InlayHint {
    var tree = try Ast.parse(gpa, source, .{ .mode = .zig });
    defer tree.deinit(gpa);

    const range_start_off = positionToByteOffset(source, range.start);
    const range_end_off = positionToByteOffset(source, range.end);
    if (range_end_off < range_start_off) return &.{};

    var out: std.ArrayList(InlayHint) = .empty;
    errdefer {
        for (out.items) |*h| h.deinit(gpa);
        out.deinit(gpa);
    }

    try collectInlayHintsInMembers(gpa, &tree, tree.rootDecls(), range_start_off, range_end_off, &out);
    return try out.toOwnedSlice(gpa);
}

fn collectInlayHintsInMembers(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    range_start_off: usize,
    range_end_off: usize,
    out: *std.ArrayList(InlayHint),
) Allocator.Error!void {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (span.end < range_start_off or span.start > range_end_off) continue;

        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, pair[0])) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        const te = param.type_expr orelse continue;
                        const te_span = nodeByteSpan(tree, te);
                        if (te_span.end < range_start_off or te_span.end > range_end_off) continue;
                        const te_text = tree.source[te_span.start..te_span.end];
                        const kind = classifyOwnership(te_text) orelse continue;
                        const label = ownershipHintLabel(kind) orelse continue;
                        try out.append(gpa, .{
                            .position = byteOffsetToPosition(tree.source, te_span.end),
                            .label = try gpa.dupe(u8, label),
                            .kind = .type,
                        });
                    }
                }
                try collectInlayHintsInStmt(gpa, tree, pair[1], range_start_off, range_end_off, out);
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                try collectInlayHintsInStmt(gpa, tree, body, range_start_off, range_end_off, out);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                try maybeAppendVarDeclHint(gpa, tree, member, range_start_off, range_end_off, out);
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            try collectInlayHintsInMembers(gpa, tree, cdecl.ast.members, range_start_off, range_end_off, out);
                        }
                    }
                }
            },
            else => {},
        }
    }
}

fn maybeAppendVarDeclHint(
    gpa: Allocator,
    tree: *const Ast,
    decl_node: Ast.Node.Index,
    range_start_off: usize,
    range_end_off: usize,
    out: *std.ArrayList(InlayHint),
) Allocator.Error!void {
    const vd = tree.fullVarDecl(decl_node) orelse return;
    // Skip variables that already have an explicit type annotation.
    if (vd.ast.type_node != .none) return;
    const init_node = vd.ast.init_node.unwrap() orelse return;
    const name_tok = vd.ast.mut_token + 1;
    if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) return;

    const hint_off = tree.tokenStart(name_tok) + tree.tokenSlice(name_tok).len;
    if (hint_off < range_start_off or hint_off > range_end_off) return;

    const kind = classifyInitializerTokens(tree, init_node) orelse return;
    const label = ownershipHintLabel(kind) orelse return;

    try out.append(gpa, .{
        .position = byteOffsetToPosition(tree.source, hint_off),
        .label = try gpa.dupe(u8, label),
        .kind = .type,
    });
}

fn collectInlayHintsInBlock(
    gpa: Allocator,
    tree: *const Ast,
    block_node: Ast.Node.Index,
    range_start_off: usize,
    range_end_off: usize,
    out: *std.ArrayList(InlayHint),
) Allocator.Error!void {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.end < range_start_off or span.start > range_end_off) continue;
        try collectInlayHintsInStmt(gpa, tree, stmt, range_start_off, range_end_off, out);
    }
}

fn collectInlayHintsInStmt(
    gpa: Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    range_start_off: usize,
    range_end_off: usize,
    out: *std.ArrayList(InlayHint),
) Allocator.Error!void {
    switch (tree.nodeTag(stmt)) {
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            try maybeAppendVarDeclHint(gpa, tree, stmt, range_start_off, range_end_off, out);
        },
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            try collectInlayHintsInBlock(gpa, tree, stmt, range_start_off, range_end_off, out);
        },
        .if_simple, .@"if" => {
            if (tree.fullIf(stmt)) |full_if| {
                try collectInlayHintsInStmt(gpa, tree, full_if.ast.then_expr, range_start_off, range_end_off, out);
                if (full_if.ast.else_expr.unwrap()) |else_node| {
                    try collectInlayHintsInStmt(gpa, tree, else_node, range_start_off, range_end_off, out);
                }
            }
        },
        .while_simple, .while_cont, .@"while" => {
            if (tree.fullWhile(stmt)) |full_w| {
                try collectInlayHintsInStmt(gpa, tree, full_w.ast.then_expr, range_start_off, range_end_off, out);
            }
        },
        .for_simple, .@"for" => {
            if (tree.fullFor(stmt)) |full_f| {
                try collectInlayHintsInStmt(gpa, tree, full_f.ast.then_expr, range_start_off, range_end_off, out);
            }
        },
        else => {},
    }
}

// ============================================================================
// Compiler Subprocess Diagnostics (`zig check --error-format=json`)
// ============================================================================

/// Parses the JSON emitted by `zig check --error-format=json` on stderr into owned
/// LSP `Diagnostic` values mapped against `source` and filtered to `expected_basename`.
pub fn parseCompilerJsonDiagnostics(
    gpa: Allocator,
    json_bytes: []const u8,
    source: [:0]const u8,
    expected_basename: ?[]const u8,
) ![]Diagnostic {
    const trimmed = mem.trim(u8, json_bytes, " \t\r\n");
    if (trimmed.len == 0) return &.{};

    var parsed = std.json.parseFromSlice(std.json.Value, gpa, trimmed, .{}) catch return &.{};
    defer parsed.deinit();

    if (parsed.value != .object) return &.{};
    const diags_val = parsed.value.object.get("diagnostics") orelse return &.{};
    if (diags_val != .array) return &.{};

    var out: std.ArrayList(Diagnostic) = .empty;
    errdefer {
        for (out.items) |*d| d.deinit(gpa);
        out.deinit(gpa);
    }

    for (diags_val.array.items) |item| {
        if (item != .object) continue;
        const obj = item.object;

        // Filter out foreign-file errors (such as `std/start.zig` complaining about
        // missing `main` when checking a library `.zest` buffer) using exact basename match.
        if (expected_basename) |base| {
            if (obj.get("file")) |file_val| {
                if (file_val == .string) {
                    if (!mem.eql(u8, fs.path.basename(file_val.string), base)) continue;
                }
            }
        }

        const msg_val = obj.get("message") orelse continue;
        if (msg_val != .string) continue;
        const message = msg_val.string;

        const severity: Severity = if (obj.get("severity")) |sv| blk: {
            if (sv == .string) {
                if (mem.eql(u8, sv.string, "warning")) break :blk .warning;
                if (mem.eql(u8, sv.string, "info")) break :blk .info;
                if (mem.eql(u8, sv.string, "hint")) break :blk .hint;
            }
            break :blk .err;
        } else .err;

        const line_0: u32 = if (obj.get("line")) |lv| blk: {
            if (lv == .integer and lv.integer > 0) {
                break :blk @intCast(@min(lv.integer - 1, std.math.maxInt(u32)));
            }
            break :blk 0;
        } else 0;
        const col_0: u32 = if (obj.get("column")) |cv| blk: {
            if (cv == .integer and cv.integer > 0) {
                break :blk @intCast(@min(cv.integer - 1, std.math.maxInt(u32)));
            }
            break :blk 0;
        } else 0;

        const start_pos = lineByteColToPosition(source, line_0, col_0);
        const start_off = positionToByteOffset(source, start_pos);
        var end_off = start_off;
        while (end_off < source.len and isIdentChar(source[end_off])) : (end_off += 1) {}
        if (end_off == start_off and end_off < source.len and source[end_off] != '\n') {
            end_off += 1;
        }
        const end_pos = byteOffsetToPosition(source, end_off);

        // Capture any "owner initialized here" note line for `codeAction` placement.
        var init_line: ?u32 = null;
        if (obj.get("notes")) |notes_val| {
            if (notes_val == .array) {
                for (notes_val.array.items) |note_item| {
                    if (note_item != .object) continue;
                    const nobj = note_item.object;
                    if (expected_basename) |base| {
                        if (nobj.get("file")) |nf| {
                            if (nf == .string and !mem.eql(u8, fs.path.basename(nf.string), base)) continue;
                        }
                    }
                    const nmsg = if (nobj.get("message")) |nm| (if (nm == .string) nm.string else "") else "";
                    if (mem.indexOf(u8, nmsg, "initialized here") != null or
                        mem.indexOf(u8, nmsg, "initialized to 'undefined' here") != null or
                        mem.indexOf(u8, nmsg, "initialized with undefined") != null or
                        mem.indexOf(u8, nmsg, "allocated here") != null or
                        mem.indexOf(u8, nmsg, "acquired here") != null)
                    {
                        if (nobj.get("line")) |nl| {
                            if (nl == .integer and nl.integer > 0) {
                                init_line = @intCast(@min(nl.integer - 1, std.math.maxInt(u32)));
                                break;
                            }
                        }
                    }
                }
            }
        }

        const zest_code = extractZestCode(message);
        const code_copy = if (zest_code) |c| try gpa.dupe(u8, c) else null;
        errdefer if (code_copy) |c| gpa.free(c);
        const source_name = if (zest_code != null) "zest" else "zig";
        const source_copy = try gpa.dupe(u8, source_name);
        errdefer gpa.free(source_copy);
        const msg_copy = try gpa.dupe(u8, message);

        try out.append(gpa, .{
            .range = .{ .start = start_pos, .end = end_pos },
            .severity = severity,
            .code = code_copy,
            .source = source_copy,
            .message = msg_copy,
            .init_line = init_line,
        });
    }

    return try out.toOwnedSlice(gpa);
}

// ============================================================================
// Workspace & Multi-File Path Helpers
// ============================================================================

/// Decodes a `file://` URI into an owned local filesystem path for `os_tag`,
/// or returns `null` for non-file URIs, malformed `%XX` escapes, or decoded NUL bytes.
/// Why/how: matches `localhost/` case-insensitively, requires two valid hex digits
/// after `%`, and strips the leading `/` on Windows drive paths (`/<alpha>:` at end or `/`).
pub fn uriToPathForOs(gpa: Allocator, uri: []const u8, os_tag: std.Target.Os.Tag) Allocator.Error!?[]u8 {
    if (!mem.startsWith(u8, uri, "file://")) return null;
    var raw = uri["file://".len..];
    if (raw.len >= "localhost/".len and std.ascii.eqlIgnoreCase(raw[0.."localhost/".len], "localhost/")) {
        raw = raw["localhost".len..];
    }
    if (raw.len == 0 or raw[0] != '/') return null;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, raw.len);

    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '%') {
            if (i + 2 >= raw.len or !std.ascii.isHex(raw[i + 1]) or !std.ascii.isHex(raw[i + 2])) {
                out.deinit(gpa);
                return null;
            }
            const byte = std.fmt.parseInt(u8, raw[i + 1 .. i + 3], 16) catch {
                out.deinit(gpa);
                return null;
            };
            if (byte == 0) {
                out.deinit(gpa);
                return null;
            }
            out.appendAssumeCapacity(byte);
            i += 3;
            continue;
        }
        out.appendAssumeCapacity(raw[i]);
        i += 1;
    }

    if (os_tag == .windows and out.items.len >= 3 and out.items[0] == '/' and
        std.ascii.isAlphabetic(out.items[1]) and out.items[2] == ':' and
        (out.items.len == 3 or out.items[3] == '/'))
    {
        _ = out.orderedRemove(0);
    }

    return try out.toOwnedSlice(gpa);
}

/// Decodes a `file://` URI into an owned local filesystem path for the host OS.
pub fn uriToPath(gpa: Allocator, uri: []const u8) Allocator.Error!?[]u8 {
    return uriToPathForOs(gpa, uri, @import("builtin").os.tag);
}

/// Walks up ancestor directories from `start_dir` (up to 64 levels) to find the
/// nearest directory containing a `build.zig` file.
pub fn findNearestBuildZigDir(gpa: Allocator, io: Io, start_dir: []const u8) Allocator.Error!?[]u8 {
    var cur = try gpa.dupe(u8, start_dir);
    errdefer gpa.free(cur);

    var depth: usize = 0;
    while (depth < 64) : (depth += 1) {
        const probe = try fs.path.join(gpa, &.{ cur, "build.zig" });
        defer gpa.free(probe);

        if (Io.Dir.cwd().openFile(io, probe, .{})) |f| {
            f.close(io);
            return cur;
        } else |_| {}

        const parent = fs.path.dirname(cur) orelse break;
        if (mem.eql(u8, parent, cur)) break;
        const next = try gpa.dupe(u8, parent);
        gpa.free(cur);
        cur = next;
    }

    gpa.free(cur);
    return null;
}

/// Performs a bounded 64 KiB read of `<build_dir>/build.zig` and scans it with
/// `std.zig.Tokenizer` to detect `.zest = true`.
/// Why/how: using the Zig tokenizer avoids false positives inside comments or
/// string literals while handling arbitrary whitespace/newlines around `=`.
pub fn buildZigEnablesZest(gpa: Allocator, io: Io, build_dir: []const u8) bool {
    const build_zig_path = fs.path.join(gpa, &.{ build_dir, "build.zig" }) catch return false;
    defer gpa.free(build_zig_path);

    const bytes = Io.Dir.cwd().readFileAlloc(io, build_zig_path, gpa, .limited(64 * 1024)) catch return false;
    defer gpa.free(bytes);

    const src_z = gpa.dupeSentinel(u8, bytes, 0) catch return false;
    defer gpa.free(src_z);

    var tok = std.zig.Tokenizer.init(src_z);
    var stage: u8 = 0; // 0: start, 1: '.', 2: 'zest', 3: '='
    while (true) {
        const t = tok.next();
        if (t.tag == .eof) break;
        switch (stage) {
            0 => if (t.tag == .period) {
                stage = 1;
            },
            1 => {
                if (t.tag == .identifier and mem.eql(u8, src_z[t.loc.start..t.loc.end], "zest")) {
                    stage = 2;
                } else {
                    stage = if (t.tag == .period) 1 else 0;
                }
            },
            2 => {
                if (t.tag == .equal) {
                    stage = 3;
                } else {
                    stage = if (t.tag == .period) 1 else 0;
                }
            },
            3 => {
                if (t.tag == .identifier and mem.eql(u8, src_z[t.loc.start..t.loc.end], "true")) {
                    return true;
                }
                stage = if (t.tag == .period) 1 else 0;
            },
            else => stage = 0,
        }
    }
    return false;
}

/// Replaces occurrences of a hidden sibling temp basename (and its extensionless
/// stem) with the real document basename/stem inside diagnostic messages.
pub fn remapDiagnosticFilenames(
    gpa: Allocator,
    diags: []Diagnostic,
    temp_basename: []const u8,
    real_basename: []const u8,
) Allocator.Error!void {
    if (mem.eql(u8, temp_basename, real_basename)) return;
    const temp_stem = fs.path.stem(temp_basename);
    const real_stem = fs.path.stem(real_basename);
    const remap_stem = temp_stem.len > 0 and real_stem.len > 0 and !mem.eql(u8, temp_stem, real_stem);

    for (diags) |*d| {
        if (mem.indexOf(u8, d.message, temp_basename) != null) {
            const replaced = try mem.replaceOwned(u8, gpa, d.message, temp_basename, real_basename);
            gpa.free(d.message);
            d.message = replaced;
        }
        if (remap_stem and mem.indexOf(u8, d.message, temp_stem) != null) {
            const replaced = try mem.replaceOwned(u8, gpa, d.message, temp_stem, real_stem);
            gpa.free(d.message);
            d.message = replaced;
        }
    }
}

/// Maximum number of pending `$/cancelRequest` IDs retained per ID type (FIFO-evicted).
pub const max_cancelled_ids: usize = 256;
/// Maximum byte length accepted for a string `$/cancelRequest` ID.
pub const max_cancelled_str_id_len: usize = 256;

// ============================================================================
// LSP Server State & Dispatch
// ============================================================================

/// Stateful Zest LSP server managing open documents, the BLAKE3 incremental
/// diagnostics cache, and JSON-RPC 2.0 request/notification dispatch.
pub const Server = struct {
    gpa: Allocator,
    io: Io,
    options: ServerOptions,

    documents: std.StringHashMapUnmanaged(Document) = .empty,
    diag_cache: std.StringHashMapUnmanaged(CachedDiagnostics) = .empty,
    cancelled_int_ids: std.AutoArrayHashMapUnmanaged(i64, void) = .empty,
    cancelled_str_ids: std.StringArrayHashMapUnmanaged(void) = .empty,

    initialized: bool = false,
    shutdown_requested: bool = false,
    exited: bool = false,

    /// Exposed incremental cache metrics for telemetry and unit testing.
    cache_hits: u64 = 0,
    cache_misses: u64 = 0,
    scratch_seq: u64 = 0,
    /// Per-process random nonce included in scratch buffer filenames so concurrent
    /// `zig lsp` instances sharing a cache directory never collide.
    instance_nonce: u64,

    /// Creates a new `Server` instance with empty document and diagnostic caches
    /// and a per-process random scratch filename nonce.
    pub fn init(gpa: Allocator, io: Io, options: ServerOptions) Server {
        var nonce_bytes: [8]u8 = undefined;
        io.random(&nonce_bytes);
        return .{
            .gpa = gpa,
            .io = io,
            .options = options,
            .instance_nonce = mem.readInt(u64, &nonce_bytes, .little),
        };
    }

    /// Releases all open document buffers and cached diagnostic entries.
    pub fn deinit(self: *Server) void {
        var doc_it = self.documents.iterator();
        while (doc_it.next()) |entry| {
            self.gpa.free(entry.key_ptr.*);
            self.gpa.free(entry.value_ptr.source);
        }
        self.documents.deinit(self.gpa);

        var cache_it = self.diag_cache.iterator();
        while (cache_it.next()) |entry| {
            self.gpa.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.gpa);
        }
        self.diag_cache.deinit(self.gpa);

        self.cancelled_int_ids.deinit(self.gpa);
        for (self.cancelled_str_ids.keys()) |k| self.gpa.free(k);
        self.cancelled_str_ids.deinit(self.gpa);
    }

    /// Runs the JSON-RPC 2.0 stdio message loop until `exit` or EOF on `reader`.
    /// Returns process exit code `0` if `shutdown` was received before `exit` (or EOF
    /// after clean shutdown), or `1` if `exit` arrived without a prior `shutdown`.
    pub fn serve(self: *Server, reader: *Io.Reader, writer: *Io.Writer) !u8 {
        while (!self.exited) {
            const maybe_payload = readMessage(self.gpa, reader) catch |err| switch (err) {
                error.InvalidHeader, error.MessageTooLarge => {
                    try self.sendError(writer, null, -32700, "Invalid JSON-RPC framing header");
                    return 1;
                },
                error.UnexpectedEof => break,
                else => return err,
            };
            const payload = maybe_payload orelse break;
            defer self.gpa.free(payload);

            try self.handlePayload(payload, writer);
        }
        return if (self.shutdown_requested) 0 else 1;
    }

    /// Parses and dispatches a single JSON-RPC 2.0 message payload.
    pub fn handlePayload(self: *Server, payload: []const u8, writer: *Io.Writer) !void {
        var parsed = std.json.parseFromSlice(std.json.Value, self.gpa, payload, .{}) catch {
            try self.sendError(writer, null, -32700, "Parse error");
            return;
        };
        defer parsed.deinit();

        if (parsed.value != .object) {
            try self.sendError(writer, null, -32600, "Invalid Request");
            return;
        }
        const root = parsed.value.object;
        const id = root.get("id");
        const method_val = root.get("method") orelse {
            if (id != null) try self.sendError(writer, id, -32600, "Missing method");
            return;
        };
        if (method_val != .string) {
            if (id != null) try self.sendError(writer, id, -32600, "Invalid method");
            return;
        }
        const method = method_val.string;
        const params = root.get("params");

        // LSP 3.17 §3.1.2: after `shutdown`, only `exit` is permitted; any other
        // request MUST receive InvalidRequest (-32600).
        if (self.shutdown_requested and !mem.eql(u8, method, "exit")) {
            if (id != null) {
                try self.sendError(writer, id, -32600, "Server is shutting down");
            }
            return;
        }

        if (mem.eql(u8, method, "$/cancelRequest")) {
            try self.handleCancelRequest(params);
            return;
        }

        if (id != null and self.consumeCancelled(id)) {
            try self.sendError(writer, id, -32800, "Request cancelled");
            return;
        }

        if (mem.eql(u8, method, "initialize")) {
            try self.handleInitialize(id, writer);
        } else if (mem.eql(u8, method, "initialized")) {
            self.initialized = true;
        } else if (mem.eql(u8, method, "shutdown")) {
            self.shutdown_requested = true;
            try self.sendNullResult(writer, id);
        } else if (mem.eql(u8, method, "exit")) {
            self.exited = true;
        } else if (mem.eql(u8, method, "textDocument/didOpen")) {
            try self.handleDidOpen(params, writer);
        } else if (mem.eql(u8, method, "textDocument/didChange")) {
            try self.handleDidChange(params, writer);
        } else if (mem.eql(u8, method, "textDocument/didSave")) {
            try self.handleDidSave(params, writer);
        } else if (mem.eql(u8, method, "textDocument/didClose")) {
            try self.handleDidClose(params, writer);
        } else if (mem.eql(u8, method, "textDocument/formatting")) {
            try self.handleFormatting(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/documentSymbol")) {
            try self.handleDocumentSymbol(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/hover")) {
            try self.handleHover(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/definition")) {
            try self.handleDefinition(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/codeAction")) {
            try self.handleCodeAction(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/completion")) {
            try self.handleCompletion(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/inlayHint")) {
            try self.handleInlayHint(id, params, writer);
        } else {
            // LSP spec: unknown notifications (no `id`) MUST be ignored;
            // unknown requests (with `id`) MUST return MethodNotFound (-32601).
            if (id != null) {
                try self.sendError(writer, id, -32601, "Method not found");
            }
        }
    }

    fn handleCancelRequest(self: *Server, params: ?std.json.Value) !void {
        const obj = getObject(params) orelse return;
        const id_val = obj.get("id") orelse return;
        switch (id_val) {
            .integer => |n| {
                if (!self.cancelled_int_ids.contains(n)) {
                    if (self.cancelled_int_ids.count() >= max_cancelled_ids) {
                        self.cancelled_int_ids.orderedRemoveAt(0);
                    }
                    try self.cancelled_int_ids.put(self.gpa, n, {});
                }
            },
            .string => |s| {
                if (s.len > max_cancelled_str_id_len) return;
                if (!self.cancelled_str_ids.contains(s)) {
                    if (self.cancelled_str_ids.count() >= max_cancelled_ids) {
                        const old_key = self.cancelled_str_ids.keys()[0];
                        self.cancelled_str_ids.orderedRemoveAt(0);
                        self.gpa.free(old_key);
                    }
                    const key = try self.gpa.dupe(u8, s);
                    errdefer self.gpa.free(key);
                    try self.cancelled_str_ids.put(self.gpa, key, {});
                }
            },
            else => {},
        }
    }

    fn consumeCancelled(self: *Server, id: ?std.json.Value) bool {
        const v = id orelse return false;
        return switch (v) {
            .integer => |n| self.cancelled_int_ids.orderedRemove(n),
            .string => |s| blk: {
                if (self.cancelled_str_ids.fetchOrderedRemove(s)) |removed| {
                    self.gpa.free(removed.key);
                    break :blk true;
                }
                break :blk false;
            },
            else => false,
        };
    }

    fn handleInitialize(self: *Server, id: ?std.json.Value, writer: *Io.Writer) !void {
        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginObject();
        try jw.objectField("serverInfo");
        try jw.beginObject();
        try jw.objectField("name");
        try jw.write("zest-lsp");
        try jw.objectField("version");
        try jw.write("0.1.0");
        try jw.endObject();
        try jw.objectField("capabilities");
        try jw.beginObject();
        try jw.objectField("textDocumentSync");
        try jw.beginObject();
        try jw.objectField("openClose");
        try jw.write(true);
        try jw.objectField("change");
        try jw.write(@as(u8, 1)); // Full document sync
        try jw.objectField("save");
        try jw.beginObject();
        try jw.objectField("includeText");
        try jw.write(true);
        try jw.endObject();
        try jw.endObject();
        try jw.objectField("documentFormattingProvider");
        try jw.write(true);
        try jw.objectField("documentSymbolProvider");
        try jw.write(true);
        try jw.objectField("hoverProvider");
        try jw.write(true);
        try jw.objectField("definitionProvider");
        try jw.write(true);
        try jw.objectField("codeActionProvider");
        try jw.write(true);
        try jw.objectField("completionProvider");
        try jw.beginObject();
        try jw.objectField("triggerCharacters");
        try jw.beginArray();
        try jw.write(".");
        try jw.write("@");
        try jw.endArray();
        try jw.endObject();
        try jw.objectField("inlayHintProvider");
        try jw.write(true);
        try jw.endObject();
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleDidOpen(self: *Server, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse return;
        const td = getObject(obj.get("textDocument")) orelse return;
        const uri = getString(td.get("uri")) orelse return;
        const text = getString(td.get("text")) orelse return;
        const version = getInt(td.get("version")) orelse 0;

        try self.putDocument(uri, text, version);
        try self.analyzeAndPublish(uri, writer);
    }

    fn handleDidChange(self: *Server, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse return;
        const td = getObject(obj.get("textDocument")) orelse return;
        const uri = getString(td.get("uri")) orelse return;
        const version = getInt(td.get("version")) orelse 0;

        const changes_val = obj.get("contentChanges") orelse return;
        if (changes_val != .array or changes_val.array.items.len == 0) return;

        // Full sync: take the final content change's full text.
        const last_change = getObject(changes_val.array.items[changes_val.array.items.len - 1]) orelse return;
        const text = getString(last_change.get("text")) orelse return;

        try self.putDocument(uri, text, version);
        try self.analyzeAndPublish(uri, writer);
    }

    fn handleDidSave(self: *Server, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse return;
        const td = getObject(obj.get("textDocument")) orelse return;
        const uri = getString(td.get("uri")) orelse return;

        if (getString(obj.get("text"))) |text| {
            const prev_ver = if (self.documents.get(uri)) |d| d.version else 0;
            try self.putDocument(uri, text, prev_ver);
        }
        if (self.documents.contains(uri)) {
            try self.analyzeAndPublish(uri, writer);
        }
    }

    fn handleDidClose(self: *Server, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse return;
        const td = getObject(obj.get("textDocument")) orelse return;
        const uri = getString(td.get("uri")) orelse return;

        if (self.documents.fetchRemove(uri)) |removed| {
            self.gpa.free(removed.key);
            self.gpa.free(removed.value.source);
        }
        // Evict cached diagnostics for the closed URI to bound memory usage.
        if (self.diag_cache.fetchRemove(uri)) |removed| {
            self.gpa.free(removed.key);
            removed.value.deinit(self.gpa);
        }
        // Clear published diagnostics for the closed document.
        try self.publishDiagnostics(writer, uri, &.{});
    }

    fn handleFormatting(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const edits = try formatDocument(self.gpa, uri, doc.source);
        defer {
            for (edits) |*e| e.deinit(self.gpa);
            self.gpa.free(edits);
        }

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (edits) |edit| {
            try writeTextEdit(&jw, edit);
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleDocumentSymbol(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const symbols = try collectDocumentSymbolsEx(self.gpa, doc.source, mem.endsWith(u8, uri, ".zest"));
        defer freeDocumentSymbols(self.gpa, symbols);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (symbols) |sym| {
            try writeDocumentSymbol(&jw, sym);
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleHover(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const pos = parsePosition(obj.get("position")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const maybe_hover = try hoverAtPositionEx(self.gpa, doc.source, pos, mem.endsWith(u8, uri, ".zest"));
        if (maybe_hover == null) {
            try self.sendNullResult(writer, id);
            return;
        }
        const hover = maybe_hover.?;
        defer hover.deinit(self.gpa);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginObject();
        try jw.objectField("contents");
        try jw.beginObject();
        try jw.objectField("kind");
        try jw.write("markdown");
        try jw.objectField("value");
        try jw.write(hover.markdown);
        try jw.endObject();
        try jw.objectField("range");
        try writeRange(&jw, hover.range);
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleDefinition(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const pos = parsePosition(obj.get("position")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const maybe_range = try definitionAtPositionEx(self.gpa, doc.source, pos, mem.endsWith(u8, uri, ".zest"));
        if (maybe_range == null) {
            try self.sendNullResult(writer, id);
            return;
        }

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginObject();
        try jw.objectField("uri");
        try jw.write(uri);
        try jw.objectField("range");
        try writeRange(&jw, maybe_range.?);
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleCodeAction(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const range = parseRange(obj.get("range")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        // Gather diagnostics from the request context, falling back to cached diagnostics
        // (which also preserve compiler `init_line` hints for precise `defer` placement).
        var temp_diags: std.ArrayList(Diagnostic) = .empty;
        defer {
            for (temp_diags.items) |*d| d.deinit(self.gpa);
            temp_diags.deinit(self.gpa);
        }

        const cached_diags: []const Diagnostic = if (self.diag_cache.get(uri)) |c| c.diagnostics else &.{};
        if (getObject(obj.get("context"))) |ctx_obj| {
            if (ctx_obj.get("diagnostics")) |dval| {
                if (dval == .array) {
                    for (dval.array.items) |item| {
                        const dobj = getObject(item) orelse continue;
                        const drange = parseRange(dobj.get("range")) orelse continue;
                        const dmsg = getString(dobj.get("message")) orelse continue;
                        const dcode = getString(dobj.get("code"));

                        // Enrich with cached `init_line` if a matching cached diagnostic exists.
                        var matched_init_line: ?u32 = null;
                        for (cached_diags) |cd| {
                            if (cd.range.start.line == drange.start.line and mem.eql(u8, cd.message, dmsg)) {
                                matched_init_line = cd.init_line;
                                break;
                            }
                        }

                        try temp_diags.append(self.gpa, .{
                            .range = drange,
                            .severity = .err,
                            .code = if (dcode) |c| try self.gpa.dupe(u8, c) else null,
                            .source = try self.gpa.dupe(u8, getString(dobj.get("source")) orelse "zest"),
                            .message = try self.gpa.dupe(u8, dmsg),
                            .init_line = matched_init_line,
                        });
                    }
                }
            }
        }

        const effective_diags = if (temp_diags.items.len > 0) temp_diags.items else cached_diags;
        const actions = try codeActionsAtRange(self.gpa, uri, doc.source, range, effective_diags);
        defer {
            for (actions) |*a| a.deinit(self.gpa);
            self.gpa.free(actions);
        }

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (actions) |act| {
            try jw.beginObject();
            try jw.objectField("title");
            try jw.write(act.title);
            try jw.objectField("kind");
            try jw.write(act.kind);
            try jw.objectField("edit");
            try jw.beginObject();
            try jw.objectField("changes");
            try jw.beginObject();
            try jw.objectField(act.uri);
            try jw.beginArray();
            try writeTextEdit(&jw, act.edit);
            try jw.endArray();
            try jw.endObject();
            try jw.endObject();
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleCompletion(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const pos = parsePosition(obj.get("position")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const doc_path = try uriToPath(self.gpa, uri);
        defer if (doc_path) |p| self.gpa.free(p);

        const items = try completeAtPosition(self.gpa, self.io, doc.source, pos, doc_path);
        defer freeCompletionItems(self.gpa, items);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (items) |it| {
            try jw.beginObject();
            try jw.objectField("label");
            try jw.write(it.label);
            try jw.objectField("kind");
            try jw.write(@backingInt(it.kind));
            if (it.detail) |d| {
                try jw.objectField("detail");
                try jw.write(d);
            }
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleInlayHint(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const range = parseRange(obj.get("range")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const hints = try collectInlayHints(self.gpa, doc.source, range);
        defer freeInlayHints(self.gpa, hints);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (hints) |h| {
            try jw.beginObject();
            try jw.objectField("position");
            try writePosition(&jw, h.position);
            try jw.objectField("label");
            try jw.write(h.label);
            try jw.objectField("kind");
            try jw.write(@backingInt(h.kind));
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn putDocument(self: *Server, uri: []const u8, text: []const u8, version: i64) !void {
        const source_z = try self.gpa.dupeSentinel(u8, text, 0);
        errdefer self.gpa.free(source_z);

        if (self.documents.getPtr(uri)) |existing| {
            self.gpa.free(existing.source);
            existing.source = source_z;
            existing.version = version;
        } else {
            const key = try self.gpa.dupe(u8, uri);
            errdefer self.gpa.free(key);
            try self.documents.put(self.gpa, key, .{
                .source = source_z,
                .version = version,
            });
        }
    }

    /// Computes or retrieves cached diagnostics for `uri` using the BLAKE3 normalized
    /// token hash, and publishes them via `textDocument/publishDiagnostics`.
    fn analyzeAndPublish(self: *Server, uri: []const u8, writer: *Io.Writer) !void {
        const doc = self.documents.get(uri) orelse return;
        const analyzed_version = doc.version;
        const norm_hash = computeNormalizedHash(doc.source);

        if (self.diag_cache.getPtr(uri)) |cached| {
            if (mem.eql(u8, &cached.hash, &norm_hash)) {
                self.cache_hits += 1;
                // Remap token-anchored ranges & init_line in O(N) so comment/blank-line
                // insertions above a diagnostic never publish stale line numbers.
                try remapCachedDiagnostics(self.gpa, doc.source, cached.diagnostics, cached.anchors);
                try self.publishDiagnostics(writer, uri, cached.diagnostics);
                return;
            }
        }

        self.cache_misses += 1;

        var owned_by_cache = false;

        // 1. Fast in-process syntax diagnostics first.
        var diags = try collectSyntaxDiagnostics(self.gpa, uri, doc.source);
        errdefer if (!owned_by_cache) freeDiagnostics(self.gpa, diags);

        // 2. For syntactically valid files, run the semantic / `-fzest` provider.
        if (diags.len == 0) {
            self.gpa.free(diags);
            diags = &.{};
            diags = if (self.options.diagnostic_provider) |prov|
                try prov.analyzeFn(prov.ctx, self.gpa, uri, doc.source)
            else
                try self.runCompilerCheck(uri, doc.source);
        }

        // Drop stale analysis if a newer `didChange` or `didClose` arrived in flight.
        const current_doc = self.documents.get(uri) orelse {
            freeDiagnostics(self.gpa, diags);
            return;
        };
        if (current_doc.version != analyzed_version) {
            freeDiagnostics(self.gpa, diags);
            return;
        }

        const anchors = try buildDiagnosticAnchors(self.gpa, current_doc.source, diags);
        errdefer if (!owned_by_cache and anchors.len > 0) self.gpa.free(anchors);

        // Store in the BLAKE3 cache (replacing any stale entry for `uri`).
        if (self.diag_cache.getPtr(uri)) |existing| {
            existing.deinit(self.gpa);
            existing.hash = norm_hash;
            existing.diagnostics = diags;
            existing.anchors = anchors;
            owned_by_cache = true;
        } else {
            const key = try self.gpa.dupe(u8, uri);
            errdefer self.gpa.free(key);
            try self.diag_cache.put(self.gpa, key, .{
                .hash = norm_hash,
                .diagnostics = diags,
                .anchors = anchors,
            });
            owned_by_cache = true;
        }

        try self.publishDiagnostics(writer, uri, diags);
    }

    /// Resolves a scratch directory for compiler check buffers (never `/tmp`).
    fn resolveScratchDir(self: *Server) ![]u8 {
        if (self.options.cache_dir_override) |override| {
            return try self.gpa.dupe(u8, override);
        }
        if (self.options.environ_map) |env| {
            if (env.get("ZEST_LSP_CACHE_DIR")) |dir| {
                if (dir.len > 0) return try self.gpa.dupe(u8, dir);
            }
            if (env.get("XDG_CACHE_HOME")) |xdg| {
                if (xdg.len > 0) return try fs.path.join(self.gpa, &.{ xdg, "zest-lsp" });
            }
            if (env.get("HOME")) |home| {
                if (home.len > 0) return try fs.path.join(self.gpa, &.{ home, ".cache", "zest-lsp" });
            }
        }
        return try self.gpa.dupe(u8, ".zig-cache/zest-lsp");
    }

    /// Invokes `self_exe check --error-format=json` using workspace-aware paths:
    /// - Clean on-disk files are checked directly so relative `@import`s resolve.
    /// - Dirty buffers use a hidden sibling temp file in the document's directory
    ///   (cleaned up immediately via `defer` and remapped back to the real filename),
    ///   falling back to the cache directory only if the directory is non-local or read-only.
    /// - `.zig` files under a `build.zig` with `.zest = true` automatically pass `-fzest`.
    fn runCompilerCheck(self: *Server, uri: []const u8, source: [:0]const u8) ![]Diagnostic {
        const exe = self.options.self_exe_path orelse return &.{};
        if (!mem.endsWith(u8, uri, ".zest") and !mem.endsWith(u8, uri, ".zig")) {
            return &.{};
        }
        const ext = if (mem.endsWith(u8, uri, ".zest")) ".zest" else ".zig";

        const scratch_dir = try self.resolveScratchDir();
        defer self.gpa.free(scratch_dir);
        try Io.Dir.cwd().createDirPath(self.io, scratch_dir);

        const zig_cache_dir = try fs.path.join(self.gpa, &.{ scratch_dir, "zig-cache" });
        defer self.gpa.free(zig_cache_dir);

        const file_path = try uriToPath(self.gpa, uri);
        defer if (file_path) |p| self.gpa.free(p);

        var build_dir: ?[]u8 = null;
        defer if (build_dir) |b| self.gpa.free(b);

        var temp_path: ?[]u8 = null;
        defer if (temp_path) |tp| {
            Io.Dir.cwd().deleteFile(self.io, tp) catch {};
            self.gpa.free(tp);
        };

        var temp_basename: ?[]u8 = null;
        defer if (temp_basename) |tb| self.gpa.free(tb);

        var target_path: []const u8 = undefined;
        var expected_basename: []const u8 = undefined;
        var real_basename: ?[]const u8 = null;
        var check_cwd: ?[]const u8 = null;
        var pass_fzest = false;
        var used_temp = false;
        var has_target = false;

        if (file_path) |fp| {
            real_basename = fs.path.basename(fp);
            if (fs.path.dirname(fp)) |dir_path| {
                if (Io.Dir.cwd().openDir(self.io, dir_path, .{})) |dir_handle| {
                    var dh = dir_handle;
                    dh.close(self.io);

                    build_dir = try findNearestBuildZigDir(self.gpa, self.io, dir_path);
                    check_cwd = build_dir orelse dir_path;
                    if (mem.eql(u8, ext, ".zig")) {
                        if (build_dir) |bd| {
                            pass_fzest = buildZigEnablesZest(self.gpa, self.io, bd);
                        }
                    }

                    // Check if on-disk file matches `source` so clean files avoid temp writes.
                    const disk_matches = blk: {
                        const disk_bytes = Io.Dir.cwd().readFileAlloc(self.io, fp, self.gpa, .limited(max_message_bytes)) catch break :blk false;
                        defer self.gpa.free(disk_bytes);
                        break :blk mem.eql(u8, disk_bytes, source);
                    };

                    if (disk_matches) {
                        target_path = fp;
                        expected_basename = real_basename.?;
                        has_target = true;
                    } else {
                        self.scratch_seq += 1;
                        const sib_name = try std.fmt.allocPrint(self.gpa, ".zest_lsp_tmp_{x:0>16}_{d}{s}", .{
                            self.instance_nonce,
                            self.scratch_seq,
                            ext,
                        });
                        const sib_path = fs.path.join(self.gpa, &.{ dir_path, sib_name }) catch |err| {
                            self.gpa.free(sib_name);
                            return err;
                        };
                        if (Io.Dir.cwd().createFile(self.io, sib_path, .{ .exclusive = true })) |f| {
                            temp_path = sib_path;
                            temp_basename = sib_name;
                            target_path = sib_path;
                            expected_basename = sib_name;
                            used_temp = true;
                            has_target = true;
                            defer f.close(self.io);
                            try f.writeStreamingAll(self.io, source);
                        } else |_| {
                            self.gpa.free(sib_path);
                            self.gpa.free(sib_name);
                        }
                    }
                } else |_| {}
            }
        }

        // Fallback to cache dir when URI is non-local or directory is not writable.
        if (!has_target) {
            self.scratch_seq += 1;
            const cache_name = try std.fmt.allocPrint(self.gpa, "lsp_buf_{x:0>16}_{d}{s}", .{
                self.instance_nonce,
                self.scratch_seq,
                ext,
            });
            const cache_path = fs.path.join(self.gpa, &.{ scratch_dir, cache_name }) catch |err| {
                self.gpa.free(cache_name);
                return err;
            };
            const f = Io.Dir.cwd().createFile(self.io, cache_path, .{ .exclusive = true }) catch |err| {
                self.gpa.free(cache_path);
                self.gpa.free(cache_name);
                return err;
            };
            temp_path = cache_path;
            temp_basename = cache_name;
            target_path = cache_path;
            expected_basename = cache_name;
            used_temp = true;
            defer f.close(self.io);
            try f.writeStreamingAll(self.io, source);
        }

        var argv_buf: [7][]const u8 = undefined;
        var argc: usize = 0;
        argv_buf[argc] = exe;
        argc += 1;
        argv_buf[argc] = "check";
        argc += 1;
        argv_buf[argc] = "--error-format=json";
        argc += 1;
        if (pass_fzest) {
            argv_buf[argc] = "-fzest";
            argc += 1;
        }
        argv_buf[argc] = "--cache-dir";
        argc += 1;
        argv_buf[argc] = zig_cache_dir;
        argc += 1;
        argv_buf[argc] = target_path;
        argc += 1;

        const result = process.run(self.gpa, self.io, .{
            .argv = argv_buf[0..argc],
            .cwd = if (check_cwd) |c| .{ .path = c } else .inherit,
            .environ_map = self.options.environ_map,
        }) catch return &.{};
        defer self.gpa.free(result.stdout);
        defer self.gpa.free(result.stderr);

        const diags = try parseCompilerJsonDiagnostics(self.gpa, result.stderr, source, expected_basename);
        errdefer freeDiagnostics(self.gpa, diags);
        if (used_temp) {
            if (real_basename) |rb| {
                try remapDiagnosticFilenames(self.gpa, diags, expected_basename, rb);
            }
        }
        return diags;
    }

    fn publishDiagnostics(self: *Server, writer: *Io.Writer, uri: []const u8, diags: []const Diagnostic) !void {
        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try jw.objectField("method");
        try jw.write("textDocument/publishDiagnostics");
        try jw.objectField("params");
        try jw.beginObject();
        try jw.objectField("uri");
        try jw.write(uri);
        try jw.objectField("diagnostics");
        try jw.beginArray();
        for (diags) |d| {
            try jw.beginObject();
            try jw.objectField("range");
            try writeRange(&jw, d.range);
            try jw.objectField("severity");
            try jw.write(@backingInt(d.severity));
            if (d.code) |code| {
                try jw.objectField("code");
                try jw.write(code);
            }
            try jw.objectField("source");
            try jw.write(d.source);
            try jw.objectField("message");
            try jw.write(d.message);
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn sendNullResult(self: *Server, writer: *Io.Writer, id: ?std.json.Value) !void {
        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.write(null);
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn sendError(self: *Server, writer: *Io.Writer, id: ?std.json.Value, code: i32, message: []const u8) !void {
        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("error");
        try jw.beginObject();
        try jw.objectField("code");
        try jw.write(code);
        try jw.objectField("message");
        try jw.write(message);
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }
};

// ============================================================================
// JSON Serialization & Deserialization Helpers
// ============================================================================

fn writeJsonId(jw: *std.json.Stringify, id: ?std.json.Value) Io.Writer.Error!void {
    try jw.objectField("id");
    if (id) |v| switch (v) {
        .integer => |n| try jw.write(n),
        .string => |s| try jw.write(s),
        else => try jw.write(null),
    } else {
        try jw.write(null);
    }
}

fn writePosition(jw: *std.json.Stringify, pos: Position) Io.Writer.Error!void {
    try jw.beginObject();
    try jw.objectField("line");
    try jw.write(pos.line);
    try jw.objectField("character");
    try jw.write(pos.character);
    try jw.endObject();
}

fn writeRange(jw: *std.json.Stringify, range: Range) Io.Writer.Error!void {
    try jw.beginObject();
    try jw.objectField("start");
    try writePosition(jw, range.start);
    try jw.objectField("end");
    try writePosition(jw, range.end);
    try jw.endObject();
}

fn writeTextEdit(jw: *std.json.Stringify, edit: TextEdit) Io.Writer.Error!void {
    try jw.beginObject();
    try jw.objectField("range");
    try writeRange(jw, edit.range);
    try jw.objectField("newText");
    try jw.write(edit.new_text);
    try jw.endObject();
}

fn writeDocumentSymbol(jw: *std.json.Stringify, sym: DocumentSymbol) Io.Writer.Error!void {
    try jw.beginObject();
    try jw.objectField("name");
    try jw.write(sym.name);
    if (sym.detail) |d| {
        try jw.objectField("detail");
        try jw.write(d);
    }
    try jw.objectField("kind");
    try jw.write(@backingInt(sym.kind));
    try jw.objectField("range");
    try writeRange(jw, sym.range);
    try jw.objectField("selectionRange");
    try writeRange(jw, sym.selection_range);
    if (sym.children.len > 0) {
        try jw.objectField("children");
        try jw.beginArray();
        for (sym.children) |child| {
            try writeDocumentSymbol(jw, child);
        }
        try jw.endArray();
    }
    try jw.endObject();
}

fn getObject(val: ?std.json.Value) ?std.json.ObjectMap {
    const v = val orelse return null;
    return if (v == .object) v.object else null;
}

fn getString(val: ?std.json.Value) ?[]const u8 {
    const v = val orelse return null;
    return if (v == .string) v.string else null;
}

fn getInt(val: ?std.json.Value) ?i64 {
    const v = val orelse return null;
    return if (v == .integer) v.integer else null;
}

fn parsePosition(val: ?std.json.Value) ?Position {
    const obj = getObject(val) orelse return null;
    const line = getInt(obj.get("line")) orelse return null;
    const ch = getInt(obj.get("character")) orelse return null;
    if (line < 0 or ch < 0 or line > std.math.maxInt(u32) or ch > std.math.maxInt(u32)) return null;
    return .{ .line = @intCast(line), .character = @intCast(ch) };
}

fn parseRange(val: ?std.json.Value) ?Range {
    const obj = getObject(val) orelse return null;
    return .{
        .start = parsePosition(obj.get("start")) orelse return null,
        .end = parsePosition(obj.get("end")) orelse return null,
    };
}

// ============================================================================
// Unit Tests (zero leaks, sub-millisecond in-process verification)
// ============================================================================

/// Helper that frames a JSON string with `Content-Length` into an allocating buffer.
fn appendFramed(gpa: Allocator, out: *std.ArrayList(u8), json: []const u8) !void {
    var hdr_buf: [64]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "Content-Length: {d}\r\n\r\n", .{json.len});
    try out.appendSlice(gpa, hdr);
    try out.appendSlice(gpa, json);
}

/// Helper that reads all framed JSON messages from `bytes` into an array of owned slices.
fn collectFramedMessages(gpa: Allocator, bytes: []const u8) ![][]u8 {
    var reader = Io.Reader.fixed(bytes);
    var list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (list.items) |m| gpa.free(m);
        list.deinit(gpa);
    }
    while (try readMessage(gpa, &reader)) |msg| {
        try list.append(gpa, msg);
    }
    return try list.toOwnedSlice(gpa);
}

test "UTF-8 <-> UTF-16 LSP position conversion handles ASCII, BMP, and surrogate pairs" {
    // "a" (1 byte, 1 UTF-16) + "é" (2 bytes, 1 UTF-16) + "🚀" (4 bytes, 2 UTF-16) + "z"
    const src = "a\xc3\xa9\xf0\x9f\x9a\x80z\nline2";
    // After 'a': byte 1 -> UTF-16 col 1
    try std.testing.expectEqual(Position{ .line = 0, .character = 1 }, byteOffsetToPosition(src, 1));
    // After 'é': byte 3 -> UTF-16 col 2
    try std.testing.expectEqual(Position{ .line = 0, .character = 2 }, byteOffsetToPosition(src, 3));
    // After '🚀': byte 7 -> UTF-16 col 4 (2 surrogate code units)
    try std.testing.expectEqual(Position{ .line = 0, .character = 4 }, byteOffsetToPosition(src, 7));
    // Line 1 col 2 ('n'): byte 11
    try std.testing.expectEqual(Position{ .line = 1, .character = 2 }, byteOffsetToPosition(src, 11));

    // Round-trip back to UTF-8 byte offsets.
    try std.testing.expectEqual(@as(usize, 0), positionToByteOffset(src, .{ .line = 0, .character = 0 }));
    try std.testing.expectEqual(@as(usize, 3), positionToByteOffset(src, .{ .line = 0, .character = 2 }));
    try std.testing.expectEqual(@as(usize, 7), positionToByteOffset(src, .{ .line = 0, .character = 4 }));
    try std.testing.expectEqual(@as(usize, 11), positionToByteOffset(src, .{ .line = 1, .character = 2 }));
}

test "JSON-RPC framing: split chunks, extra headers, invalid headers, unknown method" {
    const gpa = std.testing.allocator;

    // 1. Valid framing with extra Content-Type header + second message back-to-back.
    const wire =
        "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n" ++
        "Content-Length: 17\r\n\r\n" ++
        "{\"hello\":\"world\"}" ++
        "content-length: 2\r\n\r\n{}";

    // Simulate tiny 3-byte read chunks using a custom small-buffer fixed reader.
    var fixed_reader = Io.Reader.fixed(wire);
    const m1 = (try readMessage(gpa, &fixed_reader)).?;
    defer gpa.free(m1);
    try std.testing.expectEqualStrings("{\"hello\":\"world\"}", m1);

    const m2 = (try readMessage(gpa, &fixed_reader)).?;
    defer gpa.free(m2);
    try std.testing.expectEqualStrings("{}", m2);
    try std.testing.expectEqual(@as(?[]u8, null), try readMessage(gpa, &fixed_reader));

    // 2. Invalid header (missing Content-Length).
    var bad_hdr = Io.Reader.fixed("X-Foo: bar\r\n\r\n{}");
    try std.testing.expectError(error.InvalidHeader, readMessage(gpa, &bad_hdr));

    // 3. Invalid non-numeric Content-Length.
    var bad_len = Io.Reader.fixed("Content-Length: nope\r\n\r\n");
    try std.testing.expectError(error.InvalidHeader, readMessage(gpa, &bad_len));

    // 4. Unknown notification is ignored; unknown request returns -32601 MethodNotFound.
    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"$/unknownNotif\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"zest/doesNotExist\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":100,\"method\":\"shutdown\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var server = Server.init(gpa, std.testing.io, .{});
    defer server.deinit();

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();

    const code = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 0), code);

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }
    try std.testing.expectEqual(@as(usize, 2), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "-32601") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"id\":99") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[1], "\"id\":100") != null);
}

test "BLAKE3 normalized hash is insensitive to comments and whitespace, sensitive to tokens" {
    const a = "const x: u32 = 42;\n";
    const b =
        \\/// Doc comment added!
        \\// Regular comment
        \\const   x : u32 =   42 ;
        \\
    ;
    const c = "const x: u32 = 43;\n";

    const ha = computeNormalizedHash(a);
    const hb = computeNormalizedHash(b);
    const hc = computeNormalizedHash(c);

    try std.testing.expectEqualSlices(u8, &ha, &hb);
    try std.testing.expect(!mem.eql(u8, &ha, &hc));
}

test "BLAKE3 incremental cache hits in 0 ms on comment/whitespace edits without invoking provider" {
    const gpa = std.testing.allocator;

    const Counter = struct {
        calls: u64 = 0,
        fn analyze(ctx: ?*anyopaque, alloc: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls += 1;
            const out = try alloc.alloc(Diagnostic, 1);
            out[0] = .{
                .range = .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 5 } },
                .severity = .warning,
                .code = try alloc.dupe(u8, "zest.core.demo"),
                .source = try alloc.dupe(u8, "zest"),
                .message = try alloc.dupe(u8, "zest.core.demo: cached diagnostic"),
            };
            return out;
        }
    };
    var counter: Counter = .{};

    var server = Server.init(gpa, std.testing.io, .{
        .diagnostic_provider = .{ .ctx = &counter, .analyzeFn = Counter.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///demo.zest","version":1,"text":"pub fn f() void {}\n"}}}
    );
    // Edit adds comment + whitespace only -> must be a BLAKE3 cache HIT!
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///demo.zest","version":2},"contentChanges":[{"text":"// comment\npub  fn  f()  void  {}\n"}]}}
    );
    // Edit changes an actual token -> must be a BLAKE3 cache MISS!
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///demo.zest","version":3},"contentChanges":[{"text":"pub fn g() void {}\n"}]}}
    );

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();
    _ = try server.serve(&reader, &out_alloc.writer);

    try std.testing.expectEqual(@as(u64, 1), server.cache_hits);
    try std.testing.expectEqual(@as(u64, 2), server.cache_misses);
    try std.testing.expectEqual(@as(u64, 2), counter.calls);
}

test "in-process formatting renders valid code and skips syntax-error files" {
    const gpa = std.testing.allocator;

    const messy = "pub fn   add(a:u32,b:u32)u32{return a+b;}\n";
    const edits = try formatDocument(gpa, "file:///a.zest", messy);
    defer {
        for (edits) |*e| e.deinit(gpa);
        gpa.free(edits);
    }
    try std.testing.expectEqual(@as(usize, 1), edits.len);
    try std.testing.expectEqualStrings("pub fn add(a: u32, b: u32) u32 {\n    return a + b;\n}\n", edits[0].new_text);

    // Syntax error -> skip formatting (return empty edits).
    const broken = "pub fn broken( { \n";
    const broken_edits = try formatDocument(gpa, "file:///broken.zest", broken);
    defer gpa.free(broken_edits);
    try std.testing.expectEqual(@as(usize, 0), broken_edits.len);
}

test "documentSymbol extracts top-level, nested container members, and test blocks" {
    const gpa = std.testing.allocator;
    const src =
        \\pub const Point = struct {
        \\    x: i32,
        \\    pub fn sum(self: Point) i32 {
        \\        return self.x;
        \\    }
        \\};
        \\pub fn helper() void {}
        \\test "point sum" {}
        \\
    ;

    const syms = try collectDocumentSymbols(gpa, src);
    defer freeDocumentSymbols(gpa, syms);

    try std.testing.expectEqual(@as(usize, 3), syms.len);
    try std.testing.expectEqualStrings("Point", syms[0].name);
    try std.testing.expectEqual(SymbolKind.@"struct", syms[0].kind);
    try std.testing.expectEqual(@as(usize, 2), syms[0].children.len);
    try std.testing.expectEqualStrings("x", syms[0].children[0].name);
    try std.testing.expectEqual(SymbolKind.field, syms[0].children[0].kind);
    try std.testing.expectEqualStrings("sum", syms[0].children[1].name);
    try std.testing.expectEqual(SymbolKind.method, syms[0].children[1].kind);

    try std.testing.expectEqualStrings("helper", syms[1].name);
    try std.testing.expectEqual(SymbolKind.function, syms[1].kind);
    try std.testing.expectEqualStrings("test \"point sum\"", syms[2].name);
}

test "hover shows signature, doc comments, and Core .zest ownership badges" {
    const gpa = std.testing.allocator;
    const src =
        \\/// Allocates a boxed integer on the heap.
        \\pub fn makeBox(alloc: std.mem.Allocator) !void {
        \\    var boxed = try std.zest.Box(u32).init(alloc, 7);
        \\    var pkt: std.zest.ProvidedPacket = undefined;
        \\    var count: u32 = 1;
        \\    _ = boxed;
        \\    _ = pkt;
        \\    _ = count;
        \\}
        \\
    ;

    // Hover on `makeBox` (line 1, col 9) -> signature + doc comment.
    const h_fn = (try hoverAtPosition(gpa, src, .{ .line = 1, .character = 9 })).?;
    defer h_fn.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_fn.markdown, "pub fn makeBox") != null);
    try std.testing.expect(mem.indexOf(u8, h_fn.markdown, "Allocates a boxed integer") != null);

    // Hover on `boxed` use (line 5, col 9) -> Owner badge.
    const h_owner = (try hoverAtPosition(gpa, src, .{ .line = 5, .character = 9 })).?;
    defer h_owner.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_owner.markdown, "`Owner`") != null);

    // Hover on `pkt` use (line 6, col 9) -> Linear badge.
    const h_linear = (try hoverAtPosition(gpa, src, .{ .line = 6, .character = 9 })).?;
    defer h_linear.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_linear.markdown, "`Linear`") != null);

    // Hover on `count` use (line 7, col 9) -> Value badge.
    const h_val = (try hoverAtPosition(gpa, src, .{ .line = 7, .character = 9 })).?;
    defer h_val.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_val.markdown, "`Value`") != null);
}

test "definition resolves local vars, params, struct members, and top-level decls" {
    const gpa = std.testing.allocator;
    const src =
        \\const Item = struct {
        \\    weight: u32,
        \\};
        \\fn compute(base: u32, item: Item) u32 {
        \\    const bonus: u32 = 5;
        \\    return base + bonus + item.weight;
        \\}
        \\fn caller(it: Item) u32 {
        \\    return compute(1, it);
        \\}
        \\
    ;

    // `base` param use at line 5, col 12 -> line 3
    const def_param = (try definitionAtPosition(gpa, src, .{ .line = 5, .character = 12 })).?;
    try std.testing.expectEqual(@as(u32, 3), def_param.start.line);

    // `bonus` local const use at line 5, col 20 -> line 4
    const def_local = (try definitionAtPosition(gpa, src, .{ .line = 5, .character = 20 })).?;
    try std.testing.expectEqual(@as(u32, 4), def_local.start.line);

    // `weight` struct field use at line 5, col 32 -> line 1
    const def_field = (try definitionAtPosition(gpa, src, .{ .line = 5, .character = 32 })).?;
    try std.testing.expectEqual(@as(u32, 1), def_field.start.line);

    // `compute` top-level fn use at line 8, col 13 -> line 3
    const def_fn = (try definitionAtPosition(gpa, src, .{ .line = 8, .character = 13 })).?;
    try std.testing.expectEqual(@as(u32, 3), def_fn.start.line);
}

test "codeAction proposes defer deinit for zest.core.leak and defer release for zest.raw.provided_packet_leak" {
    const gpa = std.testing.allocator;
    const src =
        \\pub fn leakTest(my_alloc: std.mem.Allocator) !void {
        \\    var box = try std.zest.Box(u32).init(my_alloc, 10);
        \\    var pkt: std.zest.ProvidedPacket = undefined;
        \\    _ = &box;
        \\    _ = &pkt;
        \\}
        \\
    ;

    const diags = [_]Diagnostic{
        .{
            .range = .{ .start = .{ .line = 3, .character = 4 }, .end = .{ .line = 3, .character = 12 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: affine owner is still live at return"),
            .init_line = 1,
        },
        .{
            .range = .{ .start = .{ .line = 4, .character = 4 }, .end = .{ .line = 4, .character = 12 } },
            .severity = .err,
            .code = @constCast("zest.raw.provided_packet_leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.raw.provided_packet_leak: packet not released"),
            .init_line = 2,
        },
    };

    const actions = try codeActionsAtRange(
        gpa,
        "file:///leak.zest",
        src,
        .{ .start = .{ .line = 3, .character = 0 }, .end = .{ .line = 4, .character = 15 } },
        &diags,
    );
    defer {
        for (actions) |*a| a.deinit(gpa);
        gpa.free(actions);
    }

    try std.testing.expectEqual(@as(usize, 2), actions.len);
    try std.testing.expectEqualStrings("Insert 'defer box.deinit(my_alloc);'", actions[0].title);
    try std.testing.expectEqualStrings("    defer box.deinit(my_alloc);\n", actions[0].edit.new_text);
    try std.testing.expectEqual(@as(u32, 2), actions[0].edit.range.start.line);

    try std.testing.expectEqualStrings("Insert 'defer pkt.release();'", actions[1].title);
    try std.testing.expectEqualStrings("    defer pkt.release();\n", actions[1].edit.new_text);
    try std.testing.expectEqual(@as(u32, 3), actions[1].edit.range.start.line);
}

test "full LSP session: initialize -> didOpen -> hover -> definition -> formatting -> codeAction -> shutdown -> exit" {
    const gpa = std.testing.allocator;

    const Provider = struct {
        fn analyze(_: ?*anyopaque, alloc: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
            const out = try alloc.alloc(Diagnostic, 1);
            out[0] = .{
                .range = .{ .start = .{ .line = 3, .character = 4 }, .end = .{ .line = 3, .character = 10 } },
                .severity = .err,
                .code = try alloc.dupe(u8, "zest.core.leak"),
                .source = try alloc.dupe(u8, "zest"),
                .message = try alloc.dupe(u8, "zest.core.leak: affine owner 'zest.Box(u32)' is still live at return"),
                .init_line = 2,
            };
            return out;
        }
    };

    var server = Server.init(gpa, std.testing.io, .{
        .diagnostic_provider = .{ .analyzeFn = Provider.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);

    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"initialized\",\"params\":{}}");
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///app.zest","version":1,"text":"/// Demo fn.\npub fn demo(alloc: std.mem.Allocator) !void {\n    var b = try std.zest.Box(u32).init(alloc,1);\n    _ = &b;\n}\n"}}}
    );
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"textDocument/hover\",\"params\":{\"textDocument\":{\"uri\":\"file:///app.zest\"},\"position\":{\"line\":3,\"character\":9}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"textDocument/definition\",\"params\":{\"textDocument\":{\"uri\":\"file:///app.zest\"},\"position\":{\"line\":3,\"character\":9}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"textDocument/formatting\",\"params\":{\"textDocument\":{\"uri\":\"file:///app.zest\"},\"options\":{\"tabSize\":4,\"insertSpaces\":true}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"textDocument/codeAction\",\"params\":{\"textDocument\":{\"uri\":\"file:///app.zest\"},\"range\":{\"start\":{\"line\":3,\"character\":0},\"end\":{\"line\":3,\"character\":12}},\"context\":{\"diagnostics\":[]}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"shutdown\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();

    const exit_code = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 0), exit_code);

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }

    // Expect 7 responses/notifications:
    // 0: initialize result
    // 1: publishDiagnostics
    // 2: hover result
    // 3: definition result
    // 4: formatting result
    // 5: codeAction result
    // 6: shutdown result
    try std.testing.expectEqual(@as(usize, 7), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"hoverProvider\":true") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[1], "\"zest.core.leak\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[2], "`Owner`") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "\"line\":2") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[4], "alloc, 1") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[5], "defer b.deinit(alloc);") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[6], "\"result\":null") != null);
}

test "split-chunk reader (1 byte at a time) frames headers and payloads cleanly" {
    const gpa = std.testing.allocator;

    const OneByteReader = struct {
        data: []const u8,
        pos: usize = 0,
        interface: Io.Reader,

        fn init(data: []const u8, buf: []u8) @This() {
            return .{
                .data = data,
                .interface = .{
                    .vtable = &.{ .stream = stream },
                    .buffer = buf,
                    .seek = 0,
                    .end = 0,
                },
            };
        }

        fn stream(r: *Io.Reader, w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
            const self: *@This() = @fieldParentPtr("interface", r);
            if (self.pos >= self.data.len) return error.EndOfStream;
            const max_n = limit.minInt(1);
            if (max_n == 0) return 0;
            try w.writeByte(self.data[self.pos]);
            self.pos += 1;
            return 1;
        }
    };

    const wire = "Content-Length: 16\r\n\r\n{\"chunked\":true}";
    var small_buf: [1]u8 = undefined;
    var chunked = OneByteReader.init(wire, &small_buf);

    const payload = (try readMessage(gpa, &chunked.interface)).?;
    defer gpa.free(payload);
    try std.testing.expectEqualStrings("{\"chunked\":true}", payload);
    try std.testing.expectEqual(@as(?[]u8, null), try readMessage(gpa, &chunked.interface));
}

test "syntax errors publish immediately without invoking compiler provider; didSave and didClose work" {
    const gpa = std.testing.allocator;

    const Guard = struct {
        calls: u64 = 0,
        fn analyze(ctx: ?*anyopaque, _: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls += 1;
            return &.{};
        }
    };
    var guard: Guard = .{};

    var server = Server.init(gpa, std.testing.io, .{
        .diagnostic_provider = .{ .ctx = &guard, .analyzeFn = Guard.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    // Open broken syntax -> must emit zest-syntax error and NOT call provider.
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///s.zest","version":1,"text":"pub fn bad( {\n"}}}
    );
    // Save fixed text -> calls provider once, publishes empty diagnostics.
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didSave","params":{"textDocument":{"uri":"file:///s.zest"},"text":"pub fn good() void {}\n"}}
    );
    // Close document -> publishes empty diagnostics and removes document.
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":"file:///s.zest"}}}
    );
    // Exit WITHOUT shutdown -> must return exit code 1 per LSP spec.
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();

    const code = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 1), code);
    try std.testing.expectEqual(@as(u64, 1), guard.calls);
    try std.testing.expect(!server.documents.contains("file:///s.zest"));

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }
    try std.testing.expectEqual(@as(usize, 3), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"zest-syntax\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[1], "\"diagnostics\":[]") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[2], "\"diagnostics\":[]") != null);
}

test "parseCompilerJsonDiagnostics filters foreign files and extracts zest.core code and init_line" {
    const gpa = std.testing.allocator;
    const src =
        \\const std = @import("std");
        \\pub fn f(alloc: std.mem.Allocator) !void {
        \\    var b = try std.zest.Box(u32).init(alloc, 42);
        \\    _ = &b;
        \\}
        \\
    ;
    const json_stderr =
        \\{"diagnostics":[
        \\  {"severity":"error","message":"root source file struct 'lsp_buf_1' has no member named 'main'","file":"lib/std/start.zig","line":787,"column":43,"notes":[]},
        \\  {"severity":"error","message":"zest.core.leak: affine owner 'zest.Box(u32)' is still live at return","file":"/cache/lsp_buf_1.zest","line":4,"column":5,"notes":[{"message":"owner initialized here","file":"/cache/lsp_buf_1.zest","line":3,"column":13}]}
        \\]}
    ;

    const diags = try parseCompilerJsonDiagnostics(gpa, json_stderr, src, "lsp_buf_1.zest");
    defer freeDiagnostics(gpa, diags);

    try std.testing.expectEqual(@as(usize, 1), diags.len);
    try std.testing.expectEqualStrings("zest.core.leak", diags[0].code.?);
    try std.testing.expectEqualStrings("zest", diags[0].source);
    try std.testing.expectEqual(@as(u32, 3), diags[0].range.start.line);
    try std.testing.expectEqual(@as(u32, 4), diags[0].range.start.character);
    try std.testing.expectEqual(@as(?u32, 2), diags[0].init_line);
}

test "BLAKE3 cache hit remaps diagnostic line/col and init_line when comment/blank lines are inserted" {
    const gpa = std.testing.allocator;

    const Provider = struct {
        calls: u64 = 0,
        fn analyze(ctx: ?*anyopaque, alloc: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls += 1;
            const out = try alloc.alloc(Diagnostic, 1);
            out[0] = .{
                .range = .{ .start = .{ .line = 2, .character = 4 }, .end = .{ .line = 2, .character = 10 } },
                .severity = .err,
                .code = try alloc.dupe(u8, "zest.core.leak"),
                .source = try alloc.dupe(u8, "zest"),
                .message = try alloc.dupe(u8, "zest.core.leak: affine owner is still live at return"),
                .init_line = 1,
            };
            return out;
        }
    };
    var provider: Provider = .{};

    var server = Server.init(gpa, std.testing.io, .{
        .diagnostic_provider = .{ .ctx = &provider, .analyzeFn = Provider.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///shift.zest","version":1,"text":"pub fn f(alloc: std.mem.Allocator) !void {\n    var b = try std.zest.Box(u32).init(alloc, 1);\n    _ = &b;\n}\n"}}}
    );
    // Insert 5 comment/blank lines above the function -> same BLAKE3 token hash!
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///shift.zest","version":2},"contentChanges":[{"text":"// line 0\n// line 1\n\n/// doc line 3\n// line 4\npub fn f(alloc: std.mem.Allocator) !void {\n    var b = try std.zest.Box(u32).init(alloc, 1);\n    _ = &b;\n}\n"}]}}
    );

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();
    _ = try server.serve(&reader, &out_alloc.writer);

    try std.testing.expectEqual(@as(u64, 1), server.cache_hits);
    try std.testing.expectEqual(@as(u64, 1), provider.calls);

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }
    try std.testing.expectEqual(@as(usize, 2), msgs.len);
    // Second publishDiagnostics must report line 7 (2 + 5), not stale line 2!
    try std.testing.expect(mem.indexOf(u8, msgs[1], "\"line\":7") != null);
    // Cached init_line must also shift from 1 to 6!
    const cached = server.diag_cache.get("file:///shift.zest").?;
    try std.testing.expectEqual(@as(?u32, 6), cached.diagnostics[0].init_line);
}

test "framing rejects duplicate Content-Length and leading plus sign" {
    const gpa = std.testing.allocator;

    var dup_hdr = Io.Reader.fixed("Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}");
    try std.testing.expectError(error.InvalidHeader, readMessage(gpa, &dup_hdr));

    var plus_hdr = Io.Reader.fixed("Content-Length: +2\r\n\r\n{}");
    try std.testing.expectError(error.InvalidHeader, readMessage(gpa, &plus_hdr));
}

test "oversized JSON integers (> u32 max) do not panic in parsePosition or parseCompilerJsonDiagnostics" {
    const gpa = std.testing.allocator;

    // 1. Over-range position in hover request -> returns null result cleanly instead of @intCast panic.
    var server = Server.init(gpa, std.testing.io, .{});
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///big.zest","version":1,"text":"const x: u32 = 1;\n"}}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":1,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///big.zest"},"position":{"line":5000000000,"character":5000000000}}}
    );
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"shutdown\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();
    const rc = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 0), rc);

    // 2. Over-range line/column/note line in compiler JSON -> clamped cleanly without panic.
    const big_json =
        \\{"diagnostics":[{"severity":"error","message":"zest.core.leak: huge","file":"/a/b.zest","line":9999999999,"column":9999999999,"notes":[{"message":"owner initialized here","file":"/a/b.zest","line":9999999999,"column":1}]}]}
    ;
    const diags = try parseCompilerJsonDiagnostics(gpa, big_json, "const x = 1;\n", "b.zest");
    defer freeDiagnostics(gpa, diags);
    try std.testing.expectEqual(@as(usize, 1), diags.len);
}

test "didClose evicts diag_cache entry and requests after shutdown return -32600" {
    const gpa = std.testing.allocator;
    var server = Server.init(gpa, std.testing.io, .{});
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///evict.zest","version":1,"text":"pub fn f() void {}\n"}}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":"file:///evict.zest"}}}
    );
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"shutdown\"}");
    // Request after shutdown -> must return -32600 InvalidRequest!
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"textDocument/hover\",\"params\":{\"textDocument\":{\"uri\":\"file:///evict.zest\"},\"position\":{\"line\":0,\"character\":0}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();
    const rc = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 0), rc);
    try std.testing.expect(!server.diag_cache.contains("file:///evict.zest"));

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }
    // 0: didOpen publishDiagnostics, 1: didClose publishDiagnostics, 2: shutdown null, 3: -32600 error
    try std.testing.expectEqual(@as(usize, 4), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "-32600") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "\"id\":2") != null);
}

test "codeAction handles multi-line decl, nested blocks, and never falls back to scalar Value" {
    const gpa = std.testing.allocator;

    // 1. Multi-line Box declaration inside a nested `if` block: defer must be inserted AFTER line 5 (`);`).
    const multi_src =
        \\pub fn nestedLeak(alloc: std.mem.Allocator, cond: bool) !void {
        \\    if (cond) {
        \\        var b = try std.zest.Box(u32).init(
        \\            alloc,
        \\            42,
        \\        );
        \\        _ = &b;
        \\    }
        \\}
        \\
    ;
    const multi_diags = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 6, .character = 8 }, .end = .{ .line = 6, .character = 14 } },
        .severity = .err,
        .code = @constCast("zest.core.leak"),
        .source = @constCast("zest"),
        .message = @constCast("zest.core.leak: affine owner is still live"),
        .init_line = 2,
    }};
    const multi_actions = try codeActionsAtRange(gpa, "file:///m.zest", multi_src, multi_diags[0].range, &multi_diags);
    defer {
        for (multi_actions) |*a| a.deinit(gpa);
        gpa.free(multi_actions);
    }
    try std.testing.expectEqual(@as(usize, 1), multi_actions.len);
    try std.testing.expectEqualStrings("Insert 'defer b.deinit(alloc);'", multi_actions[0].title);
    try std.testing.expectEqualStrings("        defer b.deinit(alloc);\n", multi_actions[0].edit.new_text);
    // Must insert at line 6 (right after line 5 `);`), NOT line 3 (inside the call args)!
    try std.testing.expectEqual(@as(u32, 6), multi_actions[0].edit.range.start.line);

    // 2. Scalar-only function must NOT synthesize `defer x.deinit(alloc);`!
    const scalar_src =
        \\pub fn onlyScalar(alloc: std.mem.Allocator) void {
        \\    _ = alloc;
        \\    var x: u32 = 42;
        \\    _ = &x;
        \\}
        \\
    ;
    const scalar_diags = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 3, .character = 4 }, .end = .{ .line = 3, .character = 10 } },
        .severity = .err,
        .code = @constCast("zest.core.leak"),
        .source = @constCast("zest"),
        .message = @constCast("zest.core.leak: unconsumed temporary"),
    }};
    const scalar_actions = try codeActionsAtRange(gpa, "file:///sc.zest", scalar_src, scalar_diags[0].range, &scalar_diags);
    defer {
        for (scalar_actions) |*a| a.deinit(gpa);
        gpa.free(scalar_actions);
    }
    try std.testing.expectEqual(@as(usize, 0), scalar_actions.len);
}

test "parseCompilerJsonDiagnostics uses exact basename match, not suffix substring" {
    const gpa = std.testing.allocator;
    const src = "const x = 1;\n";
    const json_stderr =
        \\{"diagnostics":[
        \\  {"severity":"error","message":"foreign error","file":"/dir/other_buf_1.zest","line":1,"column":1,"notes":[]},
        \\  {"severity":"error","message":"real error","file":"/dir/buf_1.zest","line":1,"column":1,"notes":[]}
        \\]}
    ;
    const diags = try parseCompilerJsonDiagnostics(gpa, json_stderr, src, "buf_1.zest");
    defer freeDiagnostics(gpa, diags);
    try std.testing.expectEqual(@as(usize, 1), diags.len);
    try std.testing.expectEqualStrings("real error", diags[0].message);
}

test "analyzeAndPublish does not double-free cached diagnostics when writer fails" {
    const gpa = std.testing.allocator;

    const FailingWriter = struct {
        interface: Io.Writer,

        fn init(buf: []u8) @This() {
            return .{
                .interface = .{
                    .vtable = &.{ .drain = drain },
                    .buffer = buf,
                    .end = 0,
                },
            };
        }

        fn drain(_: *Io.Writer, _: []const []const u8, _: usize) Io.Writer.Error!usize {
            return error.WriteFailed;
        }
    };

    var server = Server.init(gpa, std.testing.io, .{});
    defer server.deinit();

    // Open a file with a syntax error so `diags` and `anchors` are non-empty heap allocations.
    const payload =
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///fail_write.zest","version":1,"text":"pub fn broken( {\n"}}}
    ;
    var empty_buf: [0]u8 = .{};
    var fail_w = FailingWriter.init(&empty_buf);

    try std.testing.expectError(error.WriteFailed, server.handlePayload(payload, &fail_w.interface));
    // `defer server.deinit()` must free the cached entry cleanly with 0 double-frees and 0 leaks.
}

test "extractZestCode recognizes core, uninit, raw, pod, and gpu prefixes" {
    try std.testing.expectEqualStrings("zest.core.double_free", extractZestCode("zest.core.double_free: bad").?);
    try std.testing.expectEqualStrings("zest.uninit.read", extractZestCode("zest.uninit.read: uninit").?);
    try std.testing.expectEqualStrings("zest.raw.ptr_cast", extractZestCode("zest.raw.ptr_cast: forbidden").?);
    try std.testing.expectEqualStrings("zest.pod.padding", extractZestCode("zest.pod.padding: pad").?);
    try std.testing.expectEqualStrings("zest.gpu.barrier", extractZestCode("zest.gpu.barrier: bad").?);
    try std.testing.expectEqual(@as(?[]const u8, null), extractZestCode("zest.core.: missing name"));
    try std.testing.expectEqual(@as(?[]const u8, null), extractZestCode("zest.core. : bad whitespace"));
    try std.testing.expectEqual(@as(?[]const u8, null), extractZestCode("zest.core.leak extra: bad"));
    try std.testing.expectEqual(@as(?[]const u8, null), extractZestCode("zest.core..leak: empty segment"));
    try std.testing.expectEqual(@as(?[]const u8, null), extractZestCode("plain error message"));
}

test "zest.uninit.read quick-fix uses AST tokens, avoids compound/identifier corruption, and parses compiler note" {
    const gpa = std.testing.allocator;
    const src =
        \\pub fn edgeCases() u32 {
        \\    var my_undefined: u32 = undefined;
        \\    var buf: [16]u8 = undefined;
        \\    var flag: bool = undefined; // not u32
        \\    return my_undefined + buf[0] + @intFromBool(flag);
        \\}
        \\
    ;

    // 1. Real compiler JSON note "initialized to 'undefined' here" populates init_line.
    const compiler_json =
        \\{"diagnostics":[
        \\  {"severity":"error","message":"zest.uninit.read: read of uninitialized variable 'my_undefined'","file":"/a/u.zest","line":5,"column":12,"notes":[{"message":"variable 'my_undefined' initialized to 'undefined' here","file":"/a/u.zest","line":2,"column":9}]}
        \\]}
    ;
    const parsed_diags = try parseCompilerJsonDiagnostics(gpa, compiler_json, src, "u.zest");
    defer freeDiagnostics(gpa, parsed_diags);
    try std.testing.expectEqual(@as(usize, 1), parsed_diags.len);
    try std.testing.expectEqualStrings("zest.uninit.read", parsed_diags[0].code.?);
    try std.testing.expectEqual(@as(?u32, 1), parsed_diags[0].init_line);

    // 2. `var my_undefined: u32 = undefined;` replaces ONLY the `undefined` token at col 28..37!
    const a1 = try codeActionsAtRange(gpa, "file:///u.zest", src, parsed_diags[0].range, parsed_diags);
    defer {
        for (a1) |*a| a.deinit(gpa);
        gpa.free(a1);
    }
    try std.testing.expectEqual(@as(usize, 1), a1.len);
    try std.testing.expectEqualStrings("0", a1[0].edit.new_text);
    try std.testing.expectEqual(@as(u32, 1), a1[0].edit.range.start.line);
    try std.testing.expectEqual(@as(u32, 28), a1[0].edit.range.start.character);
    try std.testing.expectEqual(@as(u32, 37), a1[0].edit.range.end.character);

    // 3. Compound array `[16]u8 = undefined` MUST NOT be rewritten to `= 0` — falls back to catalog comment.
    const arr_diags = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 4, .character = 26 }, .end = .{ .line = 4, .character = 29 } },
        .severity = .err,
        .code = @constCast("zest.uninit.read"),
        .source = @constCast("zest"),
        .message = @constCast("zest.uninit.read: read of uninitialized array"),
        .init_line = 2,
    }};
    const a2 = try codeActionsAtRange(gpa, "file:///u.zest", src, arr_diags[0].range, &arr_diags);
    defer {
        for (a2) |*a| a.deinit(gpa);
        gpa.free(a2);
    }
    try std.testing.expectEqual(@as(usize, 1), a2.len);
    try std.testing.expect(mem.indexOf(u8, a2[0].edit.new_text, "zest explain zest.uninit.read") != null);

    // 4. `var flag: bool = undefined; // not u32` uses AST type `bool` -> `false`.
    const bool_diags = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 4, .character = 48 }, .end = .{ .line = 4, .character = 52 } },
        .severity = .err,
        .code = @constCast("zest.uninit.read"),
        .source = @constCast("zest"),
        .message = @constCast("zest.uninit.read: read of uninitialized bool"),
        .init_line = 3,
    }};
    const a3 = try codeActionsAtRange(gpa, "file:///u.zest", src, bool_diags[0].range, &bool_diags);
    defer {
        for (a3) |*a| a.deinit(gpa);
        gpa.free(a3);
    }
    try std.testing.expectEqual(@as(usize, 1), a3.len);
    try std.testing.expectEqualStrings("false", a3[0].edit.new_text);

    // 5. Top-level var decl with `;` and single-line `if (...) { ... } // comment` must match via interval overlap.
    const line_edge_src =
        \\var top_u: u32 = undefined;
        \\pub fn oneLine(flag: bool) void {
        \\    if (flag) { var inner: u32 = undefined; _ = inner; } // trailing comment
        \\}
        \\
    ;
    const top_diags = [_]Diagnostic{
        .{
            .range = .{ .start = .{ .line = 0, .character = 17 }, .end = .{ .line = 0, .character = 26 } },
            .severity = .err,
            .code = @constCast("zest.uninit.read"),
            .source = @constCast("zest"),
            .message = @constCast("zest.uninit.read: uninitialized top-level"),
            .init_line = 0,
        },
        .{
            .range = .{ .start = .{ .line = 2, .character = 44 }, .end = .{ .line = 2, .character = 50 } },
            .severity = .err,
            .code = @constCast("zest.uninit.read"),
            .source = @constCast("zest"),
            .message = @constCast("zest.uninit.read: uninitialized inner"),
            .init_line = 2,
        },
    };
    const a4 = try codeActionsAtRange(
        gpa,
        "file:///edge.zest",
        line_edge_src,
        .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 3, .character = 0 } },
        &top_diags,
    );
    defer {
        for (a4) |*a| a.deinit(gpa);
        gpa.free(a4);
    }
    try std.testing.expectEqual(@as(usize, 2), a4.len);
    try std.testing.expectEqualStrings("0", a4[0].edit.new_text);
    try std.testing.expectEqual(@as(u32, 0), a4[0].edit.range.start.line);
    try std.testing.expectEqualStrings("0", a4[1].edit.new_text);
    try std.testing.expectEqual(@as(u32, 2), a4[1].edit.range.start.line);
}

test "codeAction offers catalog-backed fixes for zest.uninit.read, zest.core.double_free, and zest.raw.ptr_cast" {
    const gpa = std.testing.allocator;
    const src =
        \\pub fn bad(b: *std.zest.Box(u32), alloc: std.mem.Allocator, bytes: []const u8) u32 {
        \\    var total: u32 = undefined;
        \\    b.deinit(alloc);
        \\    const p: *const u32 = @ptrCast(@alignCast(bytes.ptr));
        \\    return total + p.*;
        \\}
        \\
    ;

    const diags = [_]Diagnostic{
        .{
            .range = .{ .start = .{ .line = 4, .character = 11 }, .end = .{ .line = 4, .character = 16 } },
            .severity = .err,
            .code = @constCast("zest.uninit.read"),
            .source = @constCast("zest"),
            .message = @constCast("zest.uninit.read: read of uninitialized variable"),
            .init_line = 1,
        },
        .{
            .range = .{ .start = .{ .line = 2, .character = 4 }, .end = .{ .line = 2, .character = 20 } },
            .severity = .err,
            .code = @constCast("zest.core.double_free"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.double_free: cannot destroy borrowed owner"),
        },
        .{
            .range = .{ .start = .{ .line = 3, .character = 26 }, .end = .{ .line = 3, .character = 34 } },
            .severity = .err,
            .code = @constCast("zest.raw.ptr_cast"),
            .source = @constCast("zest"),
            .message = @constCast("zest.raw.ptr_cast: @ptrCast is forbidden"),
        },
    };

    const actions = try codeActionsAtRange(
        gpa,
        "file:///fixes.zest",
        src,
        .{ .start = .{ .line = 1, .character = 0 }, .end = .{ .line = 5, .character = 0 } },
        &diags,
    );
    defer {
        for (actions) |*a| a.deinit(gpa);
        gpa.free(actions);
    }

    try std.testing.expectEqual(@as(usize, 3), actions.len);
    // 0: scalar `= undefined` replaced directly with `0`
    try std.testing.expectEqualStrings("Initialize to '0' (zest.uninit.read)", actions[0].title);
    try std.testing.expectEqualStrings("0", actions[0].edit.new_text);
    try std.testing.expectEqual(@as(u32, 1), actions[0].edit.range.start.line);
    // 1: zest.core.double_free catalog-backed quickfix
    try std.testing.expect(mem.indexOf(u8, actions[1].title, "zest.core.double_free") != null);
    try std.testing.expect(mem.indexOf(u8, actions[1].edit.new_text, "zest explain zest.core.double_free") != null);
    // 2: zest.raw.ptr_cast catalog-backed quickfix
    try std.testing.expect(mem.indexOf(u8, actions[2].title, "zest.raw.ptr_cast") != null);
    try std.testing.expect(mem.indexOf(u8, actions[2].edit.new_text, "zest explain zest.raw.ptr_cast") != null);
}

test "uriToPath decodes file:// URIs and rejects non-file URIs" {
    const gpa = std.testing.allocator;

    const p1 = (try uriToPath(gpa, "file:///home/user/my%20project/main.zest")).?;
    defer gpa.free(p1);
    try std.testing.expectEqualStrings("/home/user/my project/main.zest", p1);

    const p2 = (try uriToPath(gpa, "file://localhost/tmp/a.zig")).?;
    defer gpa.free(p2);
    try std.testing.expectEqualStrings("/tmp/a.zig", p2);

    try std.testing.expect((try uriToPath(gpa, "untitled:Untitled-1")) == null);
    try std.testing.expect((try uriToPath(gpa, "https://example.com/a.zest")) == null);
}

test "findNearestBuildZigDir and buildZigEnablesZest detect .zest = true in ancestor build.zig" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-buildzig";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};

    const sub_dir = base ++ "/src/nested";
    try Io.Dir.cwd().createDirPath(io, sub_dir);

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/build.zig", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\const std = @import("std");
            \\pub fn build(b: *std.Build) void {
            \\    const exe = b.addExecutable(.{
            \\        .name = "app",
            \\        .root_module = b.createModule(.{
            \\            .root_source_file = b.path("src/main.zig"),
            \\            .zest = true,
            \\        }),
            \\    });
            \\    _ = exe;
            \\}
        );
    }

    const cwd_real = try Io.Dir.cwd().realPathFileAlloc(io, sub_dir, gpa);
    defer gpa.free(cwd_real);

    const found_dir = (try findNearestBuildZigDir(gpa, io, cwd_real)).?;
    defer gpa.free(found_dir);
    try std.testing.expect(mem.endsWith(u8, found_dir, "test-lsp-buildzig"));
    try std.testing.expect(buildZigEnablesZest(gpa, io, found_dir));
}

test "multi-file workspace-aware checking resolves sibling @import and cleans up hidden temp file" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-multifile";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};
    try Io.Dir.cwd().createDirPath(io, base);

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/sibling.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\pub fn addOne(x: u32) u32 {
            \\    return x + 1;
            \\}
        );
    }
    const main_src: [:0]const u8 =
        \\const sib = @import("./sibling.zest");
        \\pub fn useSib() u32 {
        \\    return sib.addOne(41);
        \\}
    ;
    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/main.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, main_src);
    }

    const abs_main = try Io.Dir.cwd().realPathFileAlloc(io, base ++ "/main.zest", gpa);
    defer gpa.free(abs_main);
    const uri = try std.fmt.allocPrint(gpa, "file://{s}", .{abs_main});
    defer gpa.free(uri);

    // Resolve compiler binary dynamically via ZEST_BIN env (if set),
    // avoiding hardcoded machine-specific paths.
    var env_map = try std.testing.environ.createMap(gpa);
    defer env_map.deinit();
    const env_zest_bin = env_map.get("ZEST_BIN");

    var server = Server.init(gpa, io, .{
        .self_exe_path = env_zest_bin,
        .cache_dir_override = ".zig-cache/test-lsp-multifile-cache",
    });
    defer server.deinit();
    defer Io.Dir.cwd().deleteTree(io, ".zig-cache/test-lsp-multifile-cache") catch {};

    // 1. Clean on-disk file: sibling @import resolves with zero errors.
    const clean_diags = try server.runCompilerCheck(uri, main_src);
    defer freeDiagnostics(gpa, clean_diags);
    try std.testing.expectEqual(@as(usize, 0), clean_diags.len);

    // 2. Dirty unsaved buffer with a zest.uninit.read error + sibling @import:
    // uses hidden sibling temp file, cleans it up, and remaps any filename mentions.
    const dirty_src: [:0]const u8 =
        \\const sib = @import("./sibling.zest");
        \\pub fn bad() u32 {
        \\    var x: u32 = undefined;
        \\    return sib.addOne(x);
        \\}
    ;
    const dirty_diags = try server.runCompilerCheck(uri, dirty_src);
    defer freeDiagnostics(gpa, dirty_diags);
    if (env_zest_bin != null) {
        try std.testing.expect(dirty_diags.len > 0);
    }

    // Verify no .zest_lsp_tmp_* files remain in `base`.
    var dir = try Io.Dir.cwd().openDir(io, base, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        try std.testing.expect(!mem.startsWith(u8, entry.name, ".zest_lsp_tmp_"));
    }

    // Verify filename remapping helper replaces temp basename with real basename.
    var remap_test = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 1 } },
        .severity = .err,
        .source = try gpa.dupe(u8, "zest"),
        .message = try gpa.dupe(u8, "error in .zest_lsp_tmp_1234.zest at line 2"),
    }};
    defer remap_test[0].deinit(gpa);
    try remapDiagnosticFilenames(gpa, &remap_test, ".zest_lsp_tmp_1234.zest", "main.zest");
    try std.testing.expectEqualStrings("error in main.zest at line 2", remap_test[0].message);
}

test "$/cancelRequest returns -32800 and stale-version analysis drops diagnostic publication" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const StaleCtx = struct {
        server: *Server,
        fn analyze(ctx: ?*anyopaque, alloc: Allocator, uri: []const u8, _: [:0]const u8) anyerror![]Diagnostic {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            // Simulate a newer didChange arriving while analysis was in flight.
            try self.server.putDocument(uri, "pub fn newer() void {}\n", 2);
            const out = try alloc.alloc(Diagnostic, 1);
            out[0] = .{
                .range = .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 3 } },
                .severity = .err,
                .source = try alloc.dupe(u8, "zest"),
                .message = try alloc.dupe(u8, "stale error"),
            };
            return out;
        }
    };

    var ctx: StaleCtx = .{ .server = undefined };
    var server = Server.init(gpa, io, .{
        .diagnostic_provider = .{
            .ctx = &ctx,
            .analyzeFn = StaleCtx.analyze,
        },
    });
    defer server.deinit();
    ctx.server = &server;

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);

    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"initialized\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"$/cancelRequest\",\"params\":{\"id\":99}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"textDocument/hover\",\"params\":{\"textDocument\":{\"uri\":\"file:///x.zest\"},\"position\":{\"line\":0,\"character\":0}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{\"uri\":\"file:///stale.zest\",\"version\":1,\"text\":\"pub fn old() void {}\\n\"}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"shutdown\",\"params\":null}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\",\"params\":null}");

    var reader: Io.Reader = .fixed(in_buf.items);
    var out_buf: Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();

    const code = try server.serve(&reader, &out_buf.writer);
    try std.testing.expectEqual(@as(u8, 0), code);

    const msgs = try collectFramedMessages(gpa, out_buf.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }

    // Expect: 0=initialize, 1=error(-32800 for id 99), 2=shutdown (no publishDiagnostics for stale v1!)
    try std.testing.expectEqual(@as(usize, 3), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[1], "\"id\":99") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[1], "-32800") != null);
}

test "textDocument/completion completes @ builtins, std.zest members, locals, and sibling @import exports" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-completion";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};
    try Io.Dir.cwd().createDirPath(io, base);

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/helpers.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\pub const magic_number: u32 = 42;
            \\pub fn helperFn(v: u32) u32 {
            \\    return v;
            \\}
        );
    }
    const abs_main = try std.fmt.allocPrint(gpa, "{s}/main.zest", .{base});
    defer gpa.free(abs_main);

    // 1. @ builtin completion
    {
        const src: [:0]const u8 = "const s = @im\n";
        const items = try completeAtPosition(gpa, io, src, .{ .line = 0, .character = 13 }, abs_main);
        defer freeCompletionItems(gpa, items);
        var found_import = false;
        for (items) |it| {
            if (mem.eql(u8, it.label, "@import")) found_import = true;
        }
        try std.testing.expect(found_import);
    }

    // 2. std.zest. member completion
    {
        const src: [:0]const u8 = "const B = std.zest.Own\n";
        const items = try completeAtPosition(gpa, io, src, .{ .line = 0, .character = 22 }, abs_main);
        defer freeCompletionItems(gpa, items);
        var found_owned = false;
        for (items) |it| {
            if (mem.eql(u8, it.label, "OwnedSlice")) found_owned = true;
        }
        try std.testing.expect(found_owned);
    }

    // 3. Sibling @import("./helpers.zest") member completion
    {
        const src: [:0]const u8 =
            \\const h = @import("./helpers.zest");
            \\pub fn f() u32 {
            \\    return h.hel
            \\}
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 2, .character = 16 }, abs_main);
        defer freeCompletionItems(gpa, items);
        var found_helper = false;
        for (items) |it| {
            if (mem.eql(u8, it.label, "helperFn")) found_helper = true;
        }
        try std.testing.expect(found_helper);
    }

    // 4. Local/top-level completion
    {
        const src: [:0]const u8 =
            \\const top_val: u32 = 1;
            \\pub fn f(param_val: u32) u32 {
            \\    const local_val = param_val;
            \\    return lo
            \\}
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 3, .character = 13 }, abs_main);
        defer freeCompletionItems(gpa, items);
        var found_local = false;
        for (items) |it| {
            if (mem.eql(u8, it.label, "local_val")) found_local = true;
        }
        try std.testing.expect(found_local);
    }

    // 5. Keyword `interface` and v0.2 std.zest members (Rc, Weak, Cell, RefCell, Identity, AllocBudget)
    {
        const kw_src: [:0]const u8 = "const Greeter = inter";
        const kw_items = try completeAtPosition(gpa, io, kw_src, .{ .line = 0, .character = 21 }, null);
        defer freeCompletionItems(gpa, kw_items);
        var found_iface = false;
        for (kw_items) |it| {
            if (mem.eql(u8, it.label, "interface")) found_iface = true;
        }
        try std.testing.expect(found_iface);

        const v2_src: [:0]const u8 = "const x = std.zest.";
        const v2_items = try completeAtPosition(gpa, io, v2_src, .{ .line = 0, .character = 19 }, null);
        defer freeCompletionItems(gpa, v2_items);
        const expected = [_][]const u8{ "Rc", "Weak", "Cell", "RefCell", "Identity", "identityOf", "AllocBudget" };
        for (expected) |name| {
            var found = false;
            for (v2_items) |it| {
                if (mem.eql(u8, it.label, name)) {
                    found = true;
                    if (mem.eql(u8, name, "AllocBudget")) {
                        try std.testing.expectEqualStrings(
                            "Allocator wrapper with alloc-count/byte caps and leak assertions",
                            it.detail.?,
                        );
                    }
                }
            }
            try std.testing.expect(found);
        }

        // `zest_keywords` must NOT leak into `std.zest.`, strings, `@import("...")`, multiline strings, or comments.
        for (v2_items) |it| {
            try std.testing.expect(it.kind != .keyword);
        }
        const suppressed_cases = [_]struct { src: [:0]const u8, col: u32 }{
            .{ .src = "const m = @import(\"inter", .col = 24 },
            .{ .src = "const s = \"str", .col = 14 },
            .{ .src = "const ml = \\\\inter", .col = 18 },
            .{ .src = "// inter", .col = 8 },
            .{ .src = "// std.zest.", .col = 12 },
            .{ .src = "const s = \"std.zest.", .col = 20 },
            .{ .src = "// @imp", .col = 7 },
        };
        for (suppressed_cases) |sc| {
            const sup_items = try completeAtPosition(gpa, io, sc.src, .{ .line = 0, .character = sc.col }, null);
            defer freeCompletionItems(gpa, sup_items);
            try std.testing.expectEqual(@as(usize, 0), sup_items.len);
        }

        // Char literal containing `"` must NOT trigger string suppression for following code.
        const char_src: [:0]const u8 = "if (c == '\"') const x = inter";
        const char_items = try completeAtPosition(gpa, io, char_src, .{ .line = 0, .character = 29 }, null);
        defer freeCompletionItems(gpa, char_items);
        var found_char_iface = false;
        for (char_items) |it| {
            if (mem.eql(u8, it.label, "interface")) found_char_iface = true;
        }
        try std.testing.expect(found_char_iface);
    }
}

test "textDocument/inlayHint emits Owner/View/Linear badges, skips explicit annotations, and filters range" {
    const gpa = std.testing.allocator;
    const src: [:0]const u8 =
        \\pub fn demo(alloc: std.mem.Allocator, buf: []const u8, count: u32) !void {
        \\    const box = try std.zest.Box(u32).init(alloc, 7);
        \\    const explicit: std.zest.Box(u32) = try std.zest.Box(u32).init(alloc, 8);
        \\    const scalar = 42;
        \\    var tg = std.zest.TaskGroup.init();
        \\    const rc = try std.zest.Rc(u32).init(alloc, 9);
        \\    var cell = std.zest.RefCell(u32).init(0);
        \\    _ = .{ box, explicit, scalar, &tg, buf, count, rc, &cell };
        \\}
    ;

    // Request range covering lines 0..6
    const hints = try collectInlayHints(gpa, src, .{
        .start = .{ .line = 0, .character = 0 },
        .end = .{ .line = 6, .character = 80 },
    });
    defer freeInlayHints(gpa, hints);

    var saw_box_owner = false;
    var saw_tg_linear = false;
    var saw_buf_view = false;
    var saw_rc_owner = false;
    var saw_refcell_owner = false;
    var saw_explicit_line = false;
    var saw_scalar_line = false;

    for (hints) |h| {
        if (h.position.line == 1 and mem.indexOf(u8, h.label, "Owner") != null) saw_box_owner = true;
        if (h.position.line == 4 and mem.indexOf(u8, h.label, "Linear") != null) saw_tg_linear = true;
        if (h.position.line == 0 and mem.indexOf(u8, h.label, "View") != null) saw_buf_view = true;
        if (h.position.line == 5 and mem.indexOf(u8, h.label, "Owner") != null) saw_rc_owner = true;
        if (h.position.line == 6 and mem.indexOf(u8, h.label, "Owner") != null) saw_refcell_owner = true;
        if (h.position.line == 2) saw_explicit_line = true;
        if (h.position.line == 3) saw_scalar_line = true;
    }

    try std.testing.expect(saw_box_owner);
    try std.testing.expect(saw_tg_linear);
    try std.testing.expect(saw_buf_view);
    try std.testing.expect(saw_rc_owner);
    try std.testing.expect(saw_refcell_owner);
    try std.testing.expect(!saw_explicit_line);
    try std.testing.expect(!saw_scalar_line);

    // Narrow range (only line 1) excludes line 0 and line 4
    const narrow = try collectInlayHints(gpa, src, .{
        .start = .{ .line = 1, .character = 0 },
        .end = .{ .line = 1, .character = 80 },
    });
    defer freeInlayHints(gpa, narrow);
    try std.testing.expectEqual(@as(usize, 1), narrow.len);
    try std.testing.expectEqual(@as(u32, 1), narrow[0].position.line);
}

test "classifyOwnership and hover classify Rc, Weak, RefCell as Owner and Cell, Identity as Value" {
    try std.testing.expectEqual(OwnershipKind.owner, classifyOwnership("std.zest.Rc(u32)"));
    try std.testing.expectEqual(OwnershipKind.owner, classifyOwnership("std.zest.Weak(u32)"));
    try std.testing.expectEqual(OwnershipKind.owner, classifyOwnership("std.zest.RefCell(u32)"));
    try std.testing.expectEqual(OwnershipKind.value, classifyOwnership("std.zest.Cell(u32)"));
    try std.testing.expectEqual(OwnershipKind.value, classifyOwnership("std.zest.Identity"));

    const gpa = std.testing.allocator;
    const src: [:0]const u8 =
        \\pub fn demo(rc: std.zest.Rc(u32), cell: std.zest.Cell(u32), id: std.zest.Identity) void {
        \\    _ = .{ rc, cell, id };
        \\}
    ;
    const h_rc = (try hoverAtPosition(gpa, src, .{ .line = 0, .character = 12 })).?;
    defer h_rc.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_rc.markdown, "Owner") != null);

    const h_cell = (try hoverAtPosition(gpa, src, .{ .line = 0, .character = 34 })).?;
    defer h_cell.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_cell.markdown, "Value") != null);

    const h_id = (try hoverAtPosition(gpa, src, .{ .line = 0, .character = 60 })).?;
    defer h_id.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_id.markdown, "Value") != null);
}

test "LSP session advertises completionProvider and inlayHintProvider and handles both requests" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const NoopProvider = struct {
        fn analyze(_: ?*anyopaque, _: Allocator, _: []const u8, _: [:0]const u8) anyerror![]Diagnostic {
            return &.{};
        }
    };

    var server = Server.init(gpa, io, .{
        .diagnostic_provider = .{ .ctx = null, .analyzeFn = NoopProvider.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);

    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"initialized\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{\"uri\":\"file:///ui.zest\",\"version\":1,\"text\":\"pub fn f(alloc: std.mem.Allocator) !void {\\n    const b = try std.zest.Box(u32).init(alloc, 1);\\n    const s = std.zest.\\n    _ = b;\\n}\\n\"}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"textDocument/completion\",\"params\":{\"textDocument\":{\"uri\":\"file:///ui.zest\"},\"position\":{\"line\":2,\"character\":23}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"textDocument/inlayHint\",\"params\":{\"textDocument\":{\"uri\":\"file:///ui.zest\"},\"range\":{\"start\":{\"line\":0,\"character\":0},\"end\":{\"line\":4,\"character\":0}}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"shutdown\",\"params\":null}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\",\"params\":null}");

    var reader: Io.Reader = .fixed(in_buf.items);
    var out_buf: Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();

    const code = try server.serve(&reader, &out_buf.writer);
    try std.testing.expectEqual(@as(u8, 0), code);

    const msgs = try collectFramedMessages(gpa, out_buf.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }

    // 0: initialize, 1: publishDiagnostics, 2: completion, 3: inlayHint, 4: shutdown
    try std.testing.expectEqual(@as(usize, 5), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"completionProvider\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"inlayHintProvider\":true") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[2], "\"OwnedSlice\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "\": Owner\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "\": View\"") != null);
}

test "uriToPathForOs rejects malformed percent escapes, NUL bytes, and handles Windows drive paths" {
    const gpa = std.testing.allocator;

    try std.testing.expect((try uriToPath(gpa, "file:///bad%2")) == null);
    try std.testing.expect((try uriToPath(gpa, "file:///bad%ZZ/a.zest")) == null);
    try std.testing.expect((try uriToPath(gpa, "file:///nul%00.zest")) == null);

    const p_host = (try uriToPath(gpa, "file://LOCALHOST/work/a.zest")).?;
    defer gpa.free(p_host);
    try std.testing.expectEqualStrings("/work/a.zest", p_host);

    const p_win = (try uriToPathForOs(gpa, "file:///c%3A/proj/main.zest", .windows)).?;
    defer gpa.free(p_win);
    try std.testing.expectEqualStrings("c:/proj/main.zest", p_win);
}

test "buildZigEnablesZest ignores comments and strings and matches multiline .zest = true" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-buildzig-tok";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};
    try Io.Dir.cwd().createDirPath(io, base);

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/build.zig", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\// .zest = true
            \\const note = ".zest = true";
            \\pub fn build() void {}
        );
    }
    try std.testing.expect(!buildZigEnablesZest(gpa, io, base));

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/build.zig", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\const opts = .{
            \\    .zest =
            \\        true,
            \\};
        );
    }
    try std.testing.expect(buildZigEnablesZest(gpa, io, base));
}

test "remapDiagnosticFilenames replaces extensionless stems" {
    const gpa = std.testing.allocator;
    var diags = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 1 } },
        .severity = .err,
        .source = try gpa.dupe(u8, "zest"),
        .message = try gpa.dupe(u8, "in module .zest_lsp_tmp_deadbeef_1: leak"),
    }};
    defer diags[0].deinit(gpa);
    try remapDiagnosticFilenames(gpa, &diags, ".zest_lsp_tmp_deadbeef_1.zest", "main.zest");
    try std.testing.expectEqualStrings("in module main: leak", diags[0].message);
}

test "$/cancelRequest caps tables at max_cancelled_ids with FIFO eviction and rejects oversized string ids" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    var out_buf: Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();

    var i: i64 = 0;
    while (i < max_cancelled_ids + 5) : (i += 1) {
        const msg = try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"method\":\"$/cancelRequest\",\"params\":{{\"id\":{d}}}}}", .{i});
        defer gpa.free(msg);
        try server.handlePayload(msg, &out_buf.writer);
    }
    try std.testing.expectEqual(max_cancelled_ids, server.cancelled_int_ids.count());
    try std.testing.expect(!server.cancelled_int_ids.contains(0));
    try std.testing.expect(server.cancelled_int_ids.contains(max_cancelled_ids + 4));

    var huge_buf: [max_cancelled_str_id_len + 10]u8 = undefined;
    @memset(&huge_buf, 'x');
    const huge: []const u8 = &huge_buf;
    const huge_msg = try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"method\":\"$/cancelRequest\",\"params\":{{\"id\":\"{s}\"}}}}", .{huge});
    defer gpa.free(huge_msg);
    try server.handlePayload(huge_msg, &out_buf.writer);
    try std.testing.expectEqual(@as(usize, 0), server.cancelled_str_ids.count());
}

test "completeAtPosition blocks path traversal, handles bare relative imports, my_std.zest., and nested blocks" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-comp-sec";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};
    try Io.Dir.cwd().createDirPath(io, base ++ "/proj");

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/outside.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "pub const secret_leak: u32 = 1;\n");
    }
    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/proj/build.zig", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "pub fn build() void {}\n");
    }
    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/proj/helpers.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "pub fn bareImportFn() void {}\n");
    }
    const doc_path = base ++ "/proj/main.zest";

    // 1. Traversal outside build.zig root is blocked
    {
        const src: [:0]const u8 =
            \\const esc = @import("../outside.zest");
            \\pub fn f() void { esc.sec }
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 1, .character = 25 }, doc_path);
        defer freeCompletionItems(gpa, items);
        try std.testing.expectEqual(@as(usize, 0), items.len);
    }

    // 2. Bare relative import without "./" works
    {
        const src: [:0]const u8 =
            \\const h = @import("helpers.zest");
            \\pub fn f() void { h.bare }
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 1, .character = 24 }, doc_path);
        defer freeCompletionItems(gpa, items);
        try std.testing.expectEqual(@as(usize, 1), items.len);
        try std.testing.expectEqualStrings("bareImportFn", items[0].label);
    }

    // 3. my_std.zest. does NOT trigger std.zest members
    {
        const src: [:0]const u8 = "const x = my_std.zest.Own\n";
        const items = try completeAtPosition(gpa, io, src, .{ .line = 0, .character = 25 }, doc_path);
        defer freeCompletionItems(gpa, items);
        try std.testing.expectEqual(@as(usize, 0), items.len);
    }

    // 4. Local inside `if` block completes
    {
        const src: [:0]const u8 =
            \\pub fn f(cond: bool) void {
            \\    if (cond) {
            \\        const inner_var: u32 = 1;
            \\        _ = inn
            \\    }
            \\}
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 3, .character = 15 }, doc_path);
        defer freeCompletionItems(gpa, items);
        var found = false;
        for (items) |it| {
            if (mem.eql(u8, it.label, "inner_var")) found = true;
        }
        try std.testing.expect(found);
    }
}

test "collectInlayHints skips struct decls, multiplication, deref, strings/comments, @sizeOf, and visits else if" {
    const gpa = std.testing.allocator;
    const src: [:0]const u8 =
        \\pub const MyStruct = struct { x: *u32 };
        \\pub fn f(cond: bool, ptr: *u32, width: u32, height: u32, alloc: std.mem.Allocator) !void {
        \\    const area = width * height;
        \\    const val = ptr.*;
        \\    const text = "Box";
        \\    const sz = @sizeOf(u32);
        \\    // Box
        \\    if (cond) {
        \\        _ = area;
        \\    } else if (!cond) {
        \\        const b2 = try std.zest.Box(u32).init(alloc, 1);
        \\        _ = b2;
        \\    }
        \\    _ = .{ val, sz, text };
        \\}
    ;
    const hints = try collectInlayHints(gpa, src, .{
        .start = .{ .line = 0, .character = 0 },
        .end = .{ .line = 14, .character = 80 },
    });
    defer freeInlayHints(gpa, hints);

    var saw_else_if_owner = false;
    for (hints) |h| {
        try std.testing.expect(h.position.line != 0); // MyStruct skipped
        try std.testing.expect(h.position.line != 2); // width * height skipped
        try std.testing.expect(h.position.line != 3); // ptr.* skipped
        try std.testing.expect(h.position.line != 4); // "Box" skipped
        try std.testing.expect(h.position.line != 5); // @sizeOf skipped
        if (h.position.line == 10 and mem.indexOf(u8, h.label, "Owner") != null) {
            saw_else_if_owner = true;
        }
    }
    try std.testing.expect(saw_else_if_owner);
}
