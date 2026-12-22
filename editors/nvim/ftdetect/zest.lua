-- Filetype detection for Zest (.zest) with instant Zig Tree-sitter highlighting.
vim.filetype.add({
  extension = {
    zest = "zest",
  },
})

-- Reuse the installed `zig` Tree-sitter grammar for `.zest` buffers when available.
if vim.treesitter and vim.treesitter.language and vim.treesitter.language.register then
  pcall(vim.treesitter.language.register, "zig", "zest")
end
