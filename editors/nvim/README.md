# Zest for Neovim

Zero-dependency Neovim plugin for `.zest` files:
- Automatic `filetype=zest` detection and instant Tree-sitter highlighting via the `zig` parser
- Native Neovim 0.11+ `vim.lsp.config("zest", ...)` + `vim.lsp.enable("zest")` (with `nvim-lspconfig` and `vim.lsp.start` fallbacks) for diagnostics, `interface` & `std.zest` completions, ownership inlay hints, hover, and formatting
- Commands: `:ZestCheck`, `:ZestExplain [code]`, `:ZestFmt`
- Optional format-on-save

## Installation

### `lazy.nvim`

```lua
{
  dir = "/path/to/zest/editors/nvim",
  name = "zest.nvim",
  ft = { "zest" },
  cmd = { "ZestCheck", "ZestExplain", "ZestFmt" },
  opts = {
    zest_path = "zest",
    format_on_save = true,
  },
}
```

### `vim.pack` (Neovim 0.12+)

Add `editors/nvim` to your runtimepath and call:

```lua
require("zest").setup({
  zest_path = "zest",
  format_on_save = true,
})
```

## Commands

- `:ZestCheck [path]` — runs `zest check` on the current buffer (or given path)
- `:ZestExplain [code]` — explains a diagnostic code (e.g. `:ZestExplain leak`) or lists all codes
- `:ZestFmt` — formats the current `.zest` buffer via `zest lsp` or `zest fmt`
