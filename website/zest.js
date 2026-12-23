/* Zest website — subtle vanilla JS enhancements + Core .zest WASM demos.
 * Zero frameworks, zero external requests; every page degrades cleanly without JS.
 */
(function () {
  'use strict';

  const scriptSrc = (document.currentScript && document.currentScript.src) ? document.currentScript.src : window.location.href;
  const wasmUrl = new URL('wasm/zest_demo.wasm', scriptSrc).toString();

  /* ------------------------------------------------------------------
   * 1. Theme toggle (Auto / Light / Dark), persisted in localStorage
   * ------------------------------------------------------------------ */
  const THEME_KEY = 'zest-theme';
  const THEMES = ['auto', 'light', 'dark'];
  const THEME_LABELS = { auto: 'Theme: Auto', light: 'Theme: Light', dark: 'Theme: Dark' };

  function readSavedTheme() {
    try {
      const v = window.localStorage.getItem(THEME_KEY);
      return THEMES.indexOf(v) !== -1 ? v : 'auto';
    } catch (_) {
      return 'auto';
    }
  }

  function applyTheme(mode) {
    const root = document.documentElement;
    if (mode === 'light' || mode === 'dark') {
      root.setAttribute('data-theme', mode);
    } else {
      root.removeAttribute('data-theme');
    }
    try {
      window.localStorage.setItem(THEME_KEY, mode);
    } catch (_) {
      // Storage may be disabled in private browsing; ignore.
    }
    window.dispatchEvent(new CustomEvent('zest:themechange', { detail: { mode: mode } }));
  }

  function initThemeToggle() {
    let current = readSavedTheme();
    applyTheme(current);

    const mount = document.querySelector('.header-top') || document.querySelector('.site-nav');
    if (!mount) return;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'theme-toggle';
    btn.textContent = THEME_LABELS[current];
    btn.title = 'Cycle color theme (Auto, Light, Dark)';
    btn.setAttribute('aria-label', THEME_LABELS[current]);

    btn.addEventListener('click', function () {
      const nextIdx = (THEMES.indexOf(current) + 1) % THEMES.length;
      current = THEMES[nextIdx];
      applyTheme(current);
      btn.textContent = THEME_LABELS[current];
      btn.setAttribute('aria-label', THEME_LABELS[current]);
    });

    mount.appendChild(btn);
  }

  /* ------------------------------------------------------------------
   * 2. Subtle Copy button on <pre><code> blocks
   * ------------------------------------------------------------------ */
  function copyText(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      return navigator.clipboard.writeText(text);
    }
    return new Promise(function (resolve, reject) {
      try {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        const ok = document.execCommand('copy');
        document.body.removeChild(ta);
        if (ok) resolve();
        else reject(new Error('copy failed'));
      } catch (err) {
        reject(err);
      }
    });
  }

  function initCopyButtons() {
    const blocks = document.querySelectorAll('pre > code');
    blocks.forEach(function (codeEl) {
      const pre = codeEl.parentElement;
      if (!pre) return;

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'copy-btn';
      btn.textContent = 'Copy';
      btn.setAttribute('aria-label', 'Copy code to clipboard');

      let resetTimer = null;
      btn.addEventListener('click', function () {
        copyText(codeEl.textContent || '').then(function () {
          btn.textContent = 'Copied';
          btn.classList.add('copied');
          if (resetTimer) window.clearTimeout(resetTimer);
          resetTimer = window.setTimeout(function () {
            btn.textContent = 'Copy';
            btn.classList.remove('copied');
          }, 1500);
        }).catch(function () {
          btn.textContent = 'Failed';
          if (resetTimer) window.clearTimeout(resetTimer);
          resetTimer = window.setTimeout(function () {
            btn.textContent = 'Copy';
          }, 1500);
        });
      });

      pre.appendChild(btn);
    });
  }

  /* ------------------------------------------------------------------
   * 3. Shared lazy loader for wasm/zest_demo.wasm (Core .zest -> WASM)
   * ------------------------------------------------------------------ */
  let wasmPromise = null;

  function loadWasm() {
    if (wasmPromise) return wasmPromise;
    wasmPromise = fetch(wasmUrl)
      .then(function (resp) {
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        if (typeof WebAssembly.instantiateStreaming === 'function') {
          return WebAssembly.instantiateStreaming(resp.clone()).catch(function () {
            return resp.arrayBuffer().then(function (buf) {
              return WebAssembly.instantiate(buf);
            });
          });
        }
        return resp.arrayBuffer().then(function (buf) {
          return WebAssembly.instantiate(buf);
        });
      })
      .then(function (result) {
        return result.instance.exports;
      });
    return wasmPromise;
  }

  function hex32(n) {
    return '0x' + (n >>> 0).toString(16).padStart(8, '0');
  }

  function hex64(bi) {
    return '0x' + BigInt.asUintN(64, bi).toString(16).padStart(16, '0');
  }

  /* ------------------------------------------------------------------
   * 4. Interactive SlotMap ABA Visualizer (safety.html)
   * ------------------------------------------------------------------ */
  function initSlotMapDemo() {
    const root = document.getElementById('slotmap-demo');
    if (!root) return;

    const gridEl = root.querySelector('[data-slot-grid]');
    const handleEl = root.querySelector('[data-handle-bits]');
    const logEl = root.querySelector('[data-slot-log]');
    const statusEl = root.querySelector('[data-slot-status]');
    const btnAlloc = root.querySelector('[data-action="alloc"]');
    const btnFree = root.querySelector('[data-action="free"]');
    const btnStale = root.querySelector('[data-action="stale"]');
    const btnReset = root.querySelector('[data-action="reset"]');

    const SLOT_COUNT = 16;
    const INVALID_HANDLE = 0xFFFFFFFF;

    let wasm = null;
    let selectedIdx = 0;
    let nextVal = 101;
    let staleHandle = null;
    let logLines = [];

    function pushLog(msg, kind) {
      logLines.unshift({ msg: msg, kind: kind || '' });
      if (logLines.length > 8) logLines.length = 8;
      logEl.textContent = '';
      logLines.forEach(function (entry, i) {
        const span = document.createElement('span');
        if (entry.kind === 'ok') span.className = 'demo-log-ok';
        else if (entry.kind === 'err') span.className = 'demo-log-err';
        span.textContent = entry.msg + (i + 1 < logLines.length ? '\n' : '');
        logEl.appendChild(span);
      });
    }

    function formatHandle(h) {
      const idx = h & 0xFFFFF;
      const gen = (h >>> 20) & 0xFFF;
      return hex32(h) + '  [(gen=' + gen + ' << 20) | idx=' + idx + ']';
    }

    function getSlot(idx) {
      const packed = BigInt.asUintN(64, wasm.slotmap_slot_state(idx));
      return {
        occupied: ((packed >> 44n) & 1n) === 1n,
        gen: Number((packed >> 32n) & 0xFFFn),
        val: Number(packed & 0xFFFFFFFFn),
      };
    }

    function render() {
      gridEl.textContent = '';
      let firstOccupied = -1;
      for (let i = 0; i < SLOT_COUNT; i++) {
        const s = getSlot(i);
        if (s.occupied && firstOccupied === -1) firstOccupied = i;

        const cell = document.createElement('button');
        cell.type = 'button';
        cell.className = 'slot-cell';
        if (s.occupied) cell.classList.add('occupied');
        if (s.gen === 0) cell.classList.add('retired');
        if (i === selectedIdx) cell.classList.add('selected');

        const head = document.createElement('span');
        head.className = 'slot-cell-head';
        const idxSpan = document.createElement('span');
        idxSpan.textContent = '#' + i;
        const genSpan = document.createElement('span');
        genSpan.textContent = s.gen === 0 ? 'RET' : 'g' + s.gen;
        head.appendChild(idxSpan);
        head.appendChild(genSpan);

        const valSpan = document.createElement('span');
        valSpan.className = 'slot-cell-val';
        valSpan.textContent = s.occupied ? 'val=' + s.val : (s.gen === 0 ? 'retired' : 'free');

        cell.appendChild(head);
        cell.appendChild(valSpan);
        cell.addEventListener('click', function () {
          selectedIdx = i;
          render();
        });
        gridEl.appendChild(cell);
      }

      const sel = getSlot(selectedIdx);
      if (sel.occupied) {
        const h = (((sel.gen & 0xFFF) << 20) | (selectedIdx & 0xFFFFF)) >>> 0;
        handleEl.textContent = 'Selected live Handle: ' + formatHandle(h);
      } else if (staleHandle !== null) {
        handleEl.textContent = 'Saved stale Handle: ' + formatHandle(staleHandle);
      } else {
        handleEl.textContent = 'Slot #' + selectedIdx + ' is empty (gen=' + sel.gen + ')';
      }

      btnFree.disabled = firstOccupied === -1;
      btnStale.disabled = staleHandle === null;
      if (staleHandle !== null) {
        const sg = (staleHandle >>> 20) & 0xFFF;
        const si = staleHandle & 0xFFFFF;
        btnStale.textContent = 'Lookup Stale Handle (idx=' + si + ', g' + sg + ')';
      } else {
        btnStale.textContent = 'Lookup Stale Handle';
      }
    }

    function seedInitialAbaScenario() {
      wasm.slotmap_reset();
      nextVal = 101;
      logLines = [];

      const h0 = wasm.slotmap_alloc(nextVal++) >>> 0;
      wasm.slotmap_alloc(nextVal++);
      wasm.slotmap_free(h0);
      staleHandle = h0;
      const h0New = wasm.slotmap_alloc(nextVal++) >>> 0;
      selectedIdx = 0;

      pushLog('alloc(103) -> ' + formatHandle(h0New) + '  (reused slot #0 at gen=2)', 'ok');
      pushLog('free(' + hex32(h0) + ') -> 1  (slot #0 gen bumped 1 -> 2; stale handle saved)', 'ok');
      pushLog('Ready: click "Lookup Stale Handle" to watch WASM reject ' + hex32(h0), '');
      render();
    }

    btnAlloc.addEventListener('click', function () {
      if (!wasm) return;
      const val = nextVal++;
      const h = wasm.slotmap_alloc(val) >>> 0;
      if (h === INVALID_HANDLE) {
        pushLog('slotmap_alloc(' + val + ') -> 0xffffffff  (ERR: map full)', 'err');
      } else {
        selectedIdx = h & 0xFFFFF;
        pushLog('slotmap_alloc(' + val + ') -> ' + formatHandle(h), 'ok');
      }
      render();
    });

    btnFree.addEventListener('click', function () {
      if (!wasm) return;
      let targetIdx = selectedIdx;
      let s = getSlot(targetIdx);
      if (!s.occupied) {
        targetIdx = -1;
        for (let i = 0; i < SLOT_COUNT; i++) {
          if (getSlot(i).occupied) {
            targetIdx = i;
            s = getSlot(i);
            break;
          }
        }
      }
      if (targetIdx === -1) return;
      const h = (((s.gen & 0xFFF) << 20) | (targetIdx & 0xFFFFF)) >>> 0;
      const ok = wasm.slotmap_free(h) >>> 0;
      if (ok === 1) {
        staleHandle = h;
        selectedIdx = targetIdx;
        const after = getSlot(targetIdx);
        pushLog(
          'slotmap_free(' + hex32(h) + ') -> 1  (slot #' + targetIdx + ' gen ' + s.gen + ' -> ' + after.gen + ')',
          'ok'
        );
      } else {
        pushLog('slotmap_free(' + hex32(h) + ') -> 0  (ERR: stale handle)', 'err');
      }
      render();
    });

    btnStale.addEventListener('click', function () {
      if (!wasm || staleHandle === null) return;
      const h = staleHandle;
      const idx = h & 0xFFFFF;
      const gen = (h >>> 20) & 0xFFF;
      const res = wasm.slotmap_get(h);
      const cur = getSlot(idx);
      if (res < 0n) {
        pushLog(
          'slotmap_get(' + hex32(h) + ') -> -1  (ERR: stale generation; handle g' + gen + ' != slot #' + idx + ' g' + cur.gen + ')',
          'err'
        );
      } else {
        pushLog('slotmap_get(' + hex32(h) + ') -> ' + res.toString(), 'ok');
      }
      selectedIdx = idx;
      render();
    });

    btnReset.addEventListener('click', function () {
      if (!wasm) return;
      wasm.slotmap_reset();
      nextVal = 101;
      staleHandle = null;
      selectedIdx = 0;
      logLines = [];
      pushLog('slotmap_reset() -> all 16 slots cleared to gen=1', '');
      render();
    });

    loadWasm()
      .then(function (exports) {
        wasm = exports;
        btnAlloc.disabled = false;
        btnReset.disabled = false;
        if (statusEl) statusEl.textContent = 'Loaded wasm/zest_demo.wasm (checked .zest code compiled to standalone WebAssembly).';
        seedInitialAbaScenario();
      })
      .catch(function (err) {
        if (statusEl) {
          statusEl.textContent = 'WASM unavailable (' + err.message + '). Serve website/ over HTTP (e.g. python3 -m http.server -d website) to run live.';
        }
      });
  }

  /* ------------------------------------------------------------------
   * 5. Interactive Core .zest WASM Runner (benchmarks.html)
   * ------------------------------------------------------------------ */
  function initWasmBenchDemo() {
    const root = document.getElementById('wasm-bench-demo');
    if (!root) return;

    const inputEl = root.querySelector('[data-wasm-input]');
    const crcEl = root.querySelector('[data-out-crc32]');
    const fnvEl = root.querySelector('[data-out-fnv1a]');
    const utf8El = root.querySelector('[data-out-utf8]');
    const benchBtn = root.querySelector('[data-action="bench-crc32"]');
    const invalidBtn = root.querySelector('[data-action="invalid-utf8"]');
    const benchOutEl = root.querySelector('[data-bench-out]');
    const statusEl = root.querySelector('[data-bench-status]');

    let wasm = null;
    const encoder = new TextEncoder();

    function getBufferView() {
      const ptr = wasm.zest_buf_ptr() >>> 0;
      const cap = wasm.zest_buf_cap() >>> 0;
      return new Uint8Array(wasm.memory.buffer, ptr, cap);
    }

    function runInputKernels() {
      if (!wasm) return;
      const view = getBufferView();
      const text = inputEl.value;
      // Encode directly into WASM linear memory on a UTF-8 codepoint boundary
      // (zero intermediate allocation, never splits a multi-byte sequence at 64 KiB).
      const result = encoder.encodeInto(text, view);
      const written = result.written;
      const truncated = result.read < text.length;

      const crc = wasm.zest_crc32(written) >>> 0;
      const fnv = wasm.zest_fnv1a(written);
      const valid = wasm.zest_utf8_valid(written) >>> 0;

      crcEl.textContent = hex32(crc);
      fnvEl.textContent = hex64(fnv);
      const suffix = truncated
        ? ' (truncated to ' + written + ' B)'
        : ' (' + written + ' B)';
      utf8El.textContent = (valid === 1 ? 'Valid UTF-8' : 'Invalid UTF-8') + suffix;
    }

    inputEl.addEventListener('input', runInputKernels);

    if (invalidBtn) {
      invalidBtn.addEventListener('click', function () {
        if (!wasm) return;
        const view = getBufferView();
        // Write raw invalid UTF-8 bytes (UTF-16 surrogate U+D800: ED A0 80) directly into WASM memory.
        view[0] = 0xED;
        view[1] = 0xA0;
        view[2] = 0x80;
        const crc = wasm.zest_crc32(3) >>> 0;
        const fnv = wasm.zest_fnv1a(3);
        const valid = wasm.zest_utf8_valid(3) >>> 0;

        crcEl.textContent = hex32(crc);
        fnvEl.textContent = hex64(fnv);
        utf8El.textContent = (valid === 1 ? 'Valid UTF-8' : 'Invalid UTF-8 (0xED 0xA0 0x80 surrogate)');
      });
    }

    benchBtn.addEventListener('click', function () {
      if (!wasm) return;
      const view = getBufferView();
      const len = view.length; // 65536 bytes (64 KiB)
      const rounds = 256;      // 256 * 64 KiB = 16 MiB
      for (let i = 0; i < len; i++) {
        view[i] = (i * 31 + 7) & 0xFF;
      }

      const t0 = performance.now();
      const checksum = wasm.zest_bench_crc32(len, rounds) >>> 0;
      const elapsedMs = performance.now() - t0;
      const mibPerSec = elapsedMs > 0 ? (16 / (elapsedMs / 1000)) : 0;

      benchOutEl.textContent =
        '16 MiB CRC32 in .zest WASM: ' +
        elapsedMs.toFixed(2) + ' ms (' +
        mibPerSec.toFixed(1) + ' MiB/s) · checksum ' + hex32(checksum);

      // Restore current text input into scratch buffer so state stays consistent.
      runInputKernels();
    });

    loadWasm()
      .then(function (exports) {
        wasm = exports;
        benchBtn.disabled = false;
        if (invalidBtn) invalidBtn.disabled = false;
        if (statusEl) statusEl.textContent = 'Loaded wasm/zest_demo.wasm (checked .zest code compiled to standalone WebAssembly).';
        runInputKernels();
      })
      .catch(function (err) {
        if (statusEl) {
          statusEl.textContent = 'WASM unavailable (' + err.message + '). Serve website/ over HTTP (e.g. python3 -m http.server -d website) to run live.';
        }
      });
  }

  /* ------------------------------------------------------------------
   * 6. Progressive-enhancement OS Tabs (install.html)
   * ------------------------------------------------------------------ */
  function detectOs() {
    const plat = (
      (navigator.userAgentData && navigator.userAgentData.platform) ||
      navigator.platform ||
      ''
    ).toLowerCase();
    const ua = (navigator.userAgent || '').toLowerCase();

    if (plat.indexOf('win') !== -1 || ua.indexOf('windows') !== -1) {
      return 'windows';
    }
    if (
      (plat.indexOf('mac') !== -1 || ua.indexOf('macintosh') !== -1) &&
      ua.indexOf('iphone') === -1 &&
      ua.indexOf('ipad') === -1 &&
      ua.indexOf('android') === -1
    ) {
      return 'macos';
    }
    /* Default to Linux on Linux, Android, and unknown platforms. */
    return 'linux';
  }

  function initOsTabs() {
    const root = document.querySelector('[data-os-tabs]');
    if (!root) return;

    const panels = Array.prototype.slice.call(root.querySelectorAll('[data-os-panel]'));
    if (panels.length === 0) return;

    const tabList = document.createElement('div');
    tabList.className = 'os-tablist';
    tabList.setAttribute('role', 'tablist');
    tabList.setAttribute('aria-label', 'Operating system');

    const tabs = [];

    function selectOs(osId, focusTab) {
      tabs.forEach(function (tab) {
        const active = tab.getAttribute('data-os-tab') === osId;
        tab.setAttribute('aria-selected', active ? 'true' : 'false');
        tab.tabIndex = active ? 0 : -1;
        if (active && focusTab) tab.focus();
      });
      panels.forEach(function (panel) {
        const active = panel.getAttribute('data-os-panel') === osId;
        panel.hidden = !active;
      });
    }

    panels.forEach(function (panel) {
      const osId = panel.getAttribute('data-os-panel');
      const label = panel.getAttribute('data-os-label') || osId;
      const tabId = 'os-tab-' + osId;
      const panelId = panel.id || ('os-panel-' + osId);
      panel.id = panelId;
      panel.setAttribute('role', 'tabpanel');
      panel.setAttribute('aria-labelledby', tabId);

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.id = tabId;
      btn.className = 'os-tab';
      btn.textContent = label;
      btn.setAttribute('role', 'tab');
      btn.setAttribute('data-os-tab', osId);
      btn.setAttribute('aria-controls', panelId);

      btn.addEventListener('click', function () {
        selectOs(osId, false);
      });

      btn.addEventListener('keydown', function (e) {
        const idx = tabs.indexOf(btn);
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
          e.preventDefault();
          const dir = e.key === 'ArrowRight' ? 1 : -1;
          const next = tabs[(idx + dir + tabs.length) % tabs.length];
          selectOs(next.getAttribute('data-os-tab'), true);
        } else if (e.key === 'Home') {
          e.preventDefault();
          selectOs(tabs[0].getAttribute('data-os-tab'), true);
        } else if (e.key === 'End') {
          e.preventDefault();
          selectOs(tabs[tabs.length - 1].getAttribute('data-os-tab'), true);
        }
      });

      tabs.push(btn);
      tabList.appendChild(btn);
    });

    root.classList.add('os-tabs-ready');
    root.insertBefore(tabList, root.firstChild);

    const detected = detectOs();
    const valid = panels.some(function (p) { return p.getAttribute('data-os-panel') === detected; });
    selectOs(valid ? detected : panels[0].getAttribute('data-os-panel'), false);
  }

  /* ------------------------------------------------------------------
   * 7. Syntax Highlighting: Zest's std.zig.Tokenizer in WASM + Shell
   * ------------------------------------------------------------------ */
  const ZIG_TOK_CLASSES = {
    1: 'tok-kw',
    2: 'tok-bi',
    3: 'tok-ty',
    4: 'tok-str',
    5: 'tok-num',
    6: 'tok-cm',
    7: 'tok-fn',
  };

  function highlightZestBlock(codeEl, wasm, encoder, decoder) {
    const text = codeEl.textContent || '';
    if (!text) return;

    const bufPtr = wasm.zest_buf_ptr() >>> 0;
    const bufCap = wasm.zest_buf_cap() >>> 0;
    const bufView = new Uint8Array(wasm.memory.buffer, bufPtr, bufCap);
    const encoded = encoder.encodeInto(text, bufView);
    const written = encoded.written;

    const count = wasm.zest_lex_zig(written) >>> 0;
    const tokPtr = wasm.zest_tok_ptr() >>> 0;
    const bytes = new Uint8Array(wasm.memory.buffer, bufPtr, written);
    const toks = new Uint32Array(wasm.memory.buffer, tokPtr, count * 3);

    const frag = document.createDocumentFragment();
    let cursor = 0;

    for (let i = 0; i < count; i++) {
      const start = toks[i * 3];
      const end = toks[i * 3 + 1];
      const kind = toks[i * 3 + 2];
      if (start < cursor || end > written || end <= start) continue;

      if (start > cursor) {
        frag.appendChild(document.createTextNode(decoder.decode(bytes.subarray(cursor, start))));
      }
      const cls = ZIG_TOK_CLASSES[kind];
      const tokText = decoder.decode(bytes.subarray(start, end));
      if (cls) {
        const span = document.createElement('span');
        span.className = cls;
        span.textContent = tokText;
        frag.appendChild(span);
      } else {
        frag.appendChild(document.createTextNode(tokText));
      }
      cursor = end;
    }

    if (cursor < written) {
      frag.appendChild(document.createTextNode(decoder.decode(bytes.subarray(cursor, written))));
    }
    if (encoded.read < text.length) {
      frag.appendChild(document.createTextNode(text.slice(encoded.read)));
    }

    codeEl.textContent = '';
    codeEl.appendChild(frag);
  }

  function highlightShellBlock(codeEl) {
    const text = codeEl.textContent || '';
    if (!text) return;

    const frag = document.createDocumentFragment();
    const lines = text.split('\n');

    function appendSpan(cls, str) {
      const span = document.createElement('span');
      span.className = cls;
      span.textContent = str;
      frag.appendChild(span);
    }

    lines.forEach(function (line, lineIdx) {
      let i = 0;
      const n = line.length;
      let plainStart = 0;

      function flushPlain(end) {
        if (end > plainStart) {
          frag.appendChild(document.createTextNode(line.slice(plainStart, end)));
        }
      }

      while (i < n) {
        const ch = line[i];
        const atWordBoundary = i === 0 || /\s/.test(line[i - 1]);

        // Line comment: `#...` at start of line or preceded by whitespace
        if (ch === '#' && atWordBoundary) {
          flushPlain(i);
          appendSpan('tok-cm', line.slice(i));
          plainStart = n;
          break;
        }

        // Quoted strings: "..." or '...'
        if (ch === '"' || ch === "'") {
          const quote = ch;
          let j = i + 1;
          while (j < n && line[j] !== quote) {
            if (quote === '"' && line[j] === '\\' && j + 1 < n) j += 2;
            else j += 1;
          }
          if (j < n) j += 1;
          flushPlain(i);
          appendSpan('tok-str', line.slice(i, j));
          i = j;
          plainStart = i;
          continue;
        }

        // Environment / shell variables: `$env:PATH`, `$PWD`, `${VAR}`
        if (ch === '$' && i + 1 < n && /[A-Za-z_{]/.test(line[i + 1])) {
          let j = i + 1;
          if (line[j] === '{') {
            while (j < n && line[j] !== '}') j += 1;
            if (j < n) j += 1;
          } else {
            while (j < n && /[A-Za-z0-9_:]/.test(line[j])) j += 1;
          }
          flushPlain(i);
          appendSpan('tok-bi', line.slice(i, j));
          i = j;
          plainStart = i;
          continue;
        }

        // CLI flags: `--flag`, `-O...`, `-D...`, `-c`, `-xf`, `-Algorithm`
        if (ch === '-' && atWordBoundary && i + 1 < n && /[A-Za-z-]/.test(line[i + 1])) {
          let j = i + 1;
          while (j < n && !/\s/.test(line[j]) && line[j] !== '=' && line[j] !== '"' && line[j] !== "'") {
            j += 1;
          }
          if (j > i + 1 || line[i + 1] === '-') {
            flushPlain(i);
            appendSpan('tok-flag', line.slice(i, j));
            i = j;
            plainStart = i;
            continue;
          }
        }

        // Shell operators/keywords (`&&`, `export`, `cd`) at word boundary
        if (atWordBoundary) {
          const rest = line.slice(i);
          const kwMatch = rest.match(/^(?:export|cd)(?=\s|$)|^&&(?=\s|$)/);
          if (kwMatch) {
            flushPlain(i);
            appendSpan('tok-kw', kwMatch[0]);
            i += kwMatch[0].length;
            plainStart = i;
            continue;
          }
        }

        i += 1;
      }

      flushPlain(n);
      if (lineIdx + 1 < lines.length) {
        frag.appendChild(document.createTextNode('\n'));
      }
    });

    codeEl.textContent = '';
    codeEl.appendChild(frag);
  }

  function initSyntaxHighlighting() {
    const shellBlocks = document.querySelectorAll('pre > code.lang-sh, pre > code.lang-ps');
    shellBlocks.forEach(highlightShellBlock);

    const zestBlocks = document.querySelectorAll('pre > code.lang-zest');
    if (zestBlocks.length === 0) return;

    const encoder = new TextEncoder();
    const decoder = new TextDecoder();
    loadWasm()
      .then(function (wasm) {
        if (typeof wasm.zest_lex_zig !== 'function') return;
        zestBlocks.forEach(function (codeEl) {
          highlightZestBlock(codeEl, wasm, encoder, decoder);
        });
      })
      .catch(function () {
        // Degrade silently to plain monospace code if WASM cannot be loaded.
      });
  }

  document.addEventListener('DOMContentLoaded', function () {
    initThemeToggle();
    initCopyButtons();
    initSyntaxHighlighting();
    initSlotMapDemo();
    initWasmBenchDemo();
    initOsTabs();
  });
})();
