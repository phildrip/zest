# Zest for Visual Studio Code

Syntax highlighting, Core `.zest` snippets, and built-in Language Server (`zest lsp`) support for Zest.

## Features

- Syntax highlighting for `.zest` files (`interface`, `struct`, `enum`, `union`, primitive types, `std.zest` ownership/concurrency types, `@builtins`, doc comments, multiline strings)
- Practical Core `.zest` snippets (`interface`, `boxiface`, `rciface`, `ownedslice`, `box`, `slotmap`, `outslice`, `scope`, `simiotest`, `test`, `fn`)
- Live diagnostics, hover, go-to-definition, symbols, formatting, and quick-fixes via `zest lsp`
- Command palette actions: **Zest: Explain Diagnostic Code** (`zest explain`) and **Zest: Restart Language Server**

## Quick Setup (Development / Local Install)

1. Ensure `zest` is on your `PATH` (or set `"zest.path"` in VS Code Settings).
2. Install the single Node dependency for LSP transport:
   ```bash
   cd editors/vscode
   npm install
   ```
3. Launch VS Code in this directory and press **F5** to open an Extension Development Host, or symlink `editors/vscode` into `~/.vscode/extensions/zest-lang`.

## Settings

| Setting | Default | Description |
| --- | --- | --- |
| `zest.path` | `"zest"` | Path to the `zest` compiler binary |
| `zest.lsp.enable` | `true` | Enable the built-in `zest lsp` server |
| `zest.formatOnSave` | `false` | Format `.zest` files automatically on save |
