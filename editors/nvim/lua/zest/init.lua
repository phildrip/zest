-- Neovim integration for Zest (.zest): native LSP (`zest lsp`), `:ZestCheck`,
-- `:ZestExplain`, `:ZestFmt`, and optional format-on-save.
local M = {}

local defaults = {
  zest_path = "zest",
  lsp = {
    enable = true,
    on_attach = nil,
    capabilities = nil,
  },
  format_on_save = false,
}

local function merge_opts(opts)
  return vim.tbl_deep_extend("force", {}, defaults, opts or {})
end

local function find_root_dir(fname)
  local markers = { "build.zig.zon", "build.zig", ".git" }
  if vim.fs and vim.fs.root then
    return vim.fs.root(fname, markers) or vim.fn.getcwd()
  end
  local found = vim.fs.find(markers, { path = fname, upward = true })[1]
  return found and vim.fs.dirname(found) or vim.fn.getcwd()
end

local function show_scratch(title, lines)
  local existing = vim.fn.bufnr(title)
  local buf
  if existing ~= -1 and vim.api.nvim_buf_is_valid(existing) then
    buf = existing
    local win = vim.fn.bufwinid(buf)
    if win ~= -1 then
      vim.api.nvim_set_current_win(win)
    else
      vim.cmd("botright split")
      vim.api.nvim_win_set_buf(0, buf)
    end
  else
    vim.cmd("botright new")
    buf = vim.api.nvim_get_current_buf()
    vim.bo[buf].buftype = "nofile"
    vim.bo[buf].bufhidden = "wipe"
    vim.bo[buf].swapfile = false
    vim.bo[buf].filetype = "markdown"
    pcall(vim.api.nvim_buf_set_name, buf, title)
    vim.keymap.set("n", "q", "<cmd>close<cr>", { buffer = buf, silent = true })
  end

  vim.bo[buf].modifiable = true
  vim.api.nvim_buf_set_lines(buf, 0, -1, false, lines)
  vim.bo[buf].modifiable = false
end

local function setup_lsp(cfg)
  if not cfg.lsp.enable then
    return
  end

  local cmd = { cfg.zest_path, "lsp" }
  local root_markers = { "build.zig.zon", "build.zig", ".git" }

  -- 1. Neovim 0.11+ native `vim.lsp.config` + `vim.lsp.enable`.
  if vim.lsp and (type(vim.lsp.config) == "table" or type(vim.lsp.config) == "function") then
    if type(vim.lsp.enable) == "function" then
      local server_cfg = {
        cmd = cmd,
        filetypes = { "zest" },
        root_markers = root_markers,
      }
      if cfg.lsp.on_attach then
        server_cfg.on_attach = cfg.lsp.on_attach
      end
      if cfg.lsp.capabilities then
        server_cfg.capabilities = cfg.lsp.capabilities
      end
      vim.lsp.config("zest", server_cfg)
      vim.lsp.enable("zest")
      return
    end
  end

  -- 2. Fallback for Neovim 0.10 with nvim-lspconfig.
  local ok_lspconfig, lspconfig = pcall(require, "lspconfig")
  local ok_configs, configs = pcall(require, "lspconfig.configs")
  if ok_lspconfig and ok_configs then
    if not configs.zest then
      configs.zest = {
        default_config = {
          cmd = cmd,
          filetypes = { "zest" },
          root_dir = find_root_dir,
          single_file_support = true,
        },
      }
    end
    lspconfig.zest.setup({
      cmd = cmd,
      on_attach = cfg.lsp.on_attach,
      capabilities = cfg.lsp.capabilities,
    })
    return
  end

  -- 3. Zero-plugin fallback via `vim.lsp.start`.
  local group = vim.api.nvim_create_augroup("ZestLspFallback", { clear = true })
  vim.api.nvim_create_autocmd("FileType", {
    group = group,
    pattern = "zest",
    callback = function(args)
      vim.lsp.start({
        name = "zest",
        cmd = cmd,
        root_dir = find_root_dir(args.file),
        on_attach = cfg.lsp.on_attach,
        capabilities = cfg.lsp.capabilities,
      })
    end,
  })
end

local function setup_commands(cfg)
  vim.api.nvim_create_user_command("ZestCheck", function(cmd_opts)
    local target = (cmd_opts.args ~= "" and cmd_opts.args) or vim.api.nvim_buf_get_name(0)
    if target == "" then
      vim.notify("ZestCheck: current buffer has no file path", vim.log.levels.WARN)
      return
    end
    local output = vim.fn.systemlist({ cfg.zest_path, "check", target })
    if vim.v.shell_error == 0 then
      vim.notify("ZestCheck: OK (" .. target .. ")", vim.log.levels.INFO)
    else
      show_scratch("ZestCheck: " .. target, output)
    end
  end, { nargs = "?", complete = "file", desc = "Run `zest check` on the current file or given path" })

  vim.api.nvim_create_user_command("ZestExplain", function(cmd_opts)
    local argv = { cfg.zest_path, "explain" }
    if cmd_opts.args ~= "" then
      table.insert(argv, cmd_opts.args)
    else
      table.insert(argv, "--list")
    end
    local output = vim.fn.systemlist(argv)
    local title = cmd_opts.args ~= "" and ("ZestExplain: " .. cmd_opts.args) or "ZestExplain: list"
    show_scratch(title, output)
  end, { nargs = "?", desc = "Explain a Zest diagnostic code (`zest explain`)" })

  vim.api.nvim_create_user_command("ZestFmt", function()
    local clients = vim.lsp.get_clients({ bufnr = 0, name = "zest" })
    if #clients > 0 then
      vim.lsp.buf.format({ bufnr = 0, name = "zest" })
      return
    end
    local buf = vim.api.nvim_get_current_buf()
    local view = vim.fn.winsaveview()
    local src = table.concat(vim.api.nvim_buf_get_lines(buf, 0, -1, false), "\n") .. "\n"
    local formatted = vim.fn.systemlist({ cfg.zest_path, "fmt", "--stdin" }, src)
    if vim.v.shell_error == 0 then
      vim.api.nvim_buf_set_lines(buf, 0, -1, false, formatted)
      vim.fn.winrestview(view)
    else
      vim.notify("ZestFmt failed:\n" .. table.concat(formatted, "\n"), vim.log.levels.ERROR)
    end
  end, { desc = "Format the current Zest buffer" })
end

function M.setup(opts)
  local cfg = merge_opts(opts)

  if vim.treesitter and vim.treesitter.language and vim.treesitter.language.register then
    pcall(vim.treesitter.language.register, "zig", "zest")
  end

  setup_lsp(cfg)
  setup_commands(cfg)

  if cfg.format_on_save then
    local group = vim.api.nvim_create_augroup("ZestFormatOnSave", { clear = true })
    vim.api.nvim_create_autocmd("BufWritePre", {
      group = group,
      pattern = "*.zest",
      callback = function(args)
        local clients = vim.lsp.get_clients({ bufnr = args.buf, name = "zest" })
        if #clients > 0 then
          vim.lsp.buf.format({ bufnr = args.buf, name = "zest", timeout_ms = 2000 })
        end
      end,
    })
  end
end

return M
