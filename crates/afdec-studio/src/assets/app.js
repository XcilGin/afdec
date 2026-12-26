(() => {
  'use strict';

  const PROVIDER_PRESETS = {
    openai: {
      name: 'OpenAI',
      kind: 'open_ai_compat',
      base_url: 'https://api.openai.com/v1',
      model: 'gpt-4.1',
      supports_vision: true,
    },
    deepseek: {
      name: 'DeepSeek',
      kind: 'open_ai_compat',
      base_url: 'https://api.deepseek.com/v1',
      model: 'deepseek-chat',
      supports_vision: false,
    },
    anthropic: {
      name: 'Anthropic Claude',
      kind: 'anthropic',
      base_url: 'https://api.anthropic.com',
      model: 'claude-sonnet-4-20250514',
      supports_vision: true,
    },
    gemini: {
      name: 'Google Gemini',
      kind: 'gemini',
      base_url: 'https://generativelanguage.googleapis.com',
      model: 'gemini-2.5-pro',
      supports_vision: true,
    },
    openrouter: {
      name: 'OpenRouter',
      kind: 'open_ai_compat',
      base_url: 'https://openrouter.ai/api/v1',
      model: 'anthropic/claude-sonnet-4',
      supports_vision: true,
    },
    siliconflow: {
      name: '硅基流动 SiliconFlow',
      kind: 'open_ai_compat',
      base_url: 'https://api.siliconflow.cn/v1',
      model: 'deepseek-ai/DeepSeek-V3',
      supports_vision: false,
    },
    ollama: {
      name: 'Ollama (本地模型)',
      kind: 'open_ai_compat',
      base_url: 'http://127.0.0.1:11434/v1',
      model: 'qwen2.5-coder:14b',
      supports_vision: false,
    },
    custom: {
      name: '自定义兼容接口',
      kind: 'open_ai_compat',
      base_url: 'https://',
      model: '',
      supports_vision: true,
    },
  };

  const ACCENT_NAMES = {
    indigo: '靛蓝',
    vermilion: '朱红',
    green: '翠绿',
    mono: '单色',
  };

  const SETTINGS_PAGE_META = {
    api: {
      title: 'API 模型',
      sub: '配置个人 API Key 进行内置对话，密钥以 0600 权限仅存本机。',
    },
    cli: {
      title: '外部 CLI',
      sub: '无需填写路径或配置表单，复制提示词即可让本地 AI CLI 实时共享当前工作区。',
    },
    look: {
      title: '外观与配色',
      sub: '日夜双色机身与 4 套信号强调色，实时切换不中断当前工作。',
    },
    general: {
      title: '引擎与代理',
      sub: '配置全局网络代理、单轮最大工具步数并查看本地共享 MCP 端点。',
    },
  };

  const MUTATING_TOOLS = new Set([
    'code_write',
    'code_patch_batch',
    'visual_write_vg',
    'scene_mutate_symbol',
    'author_compile_patch',
    'workspace_save',
    'tx_commit',
    'recipe_apply',
  ]);

  const SESSION_TOOLS = new Set([
    'workspace_open',
    'workspace_create',
    'workspace_close',
    'tx_begin',
    'tx_rollback',
    'tx_checkout',
    'workspace_pin_revision',
  ]);

  // Capture launch token once, persist to sessionStorage, clean URL bar.
  const urlParams = new URLSearchParams(window.location.search);
  let authToken = urlParams.get('token') || sessionStorage.getItem('afdec_token') || '';
  if (urlParams.get('token')) {
    sessionStorage.setItem('afdec_token', authToken);
    urlParams.delete('token');
    const clean = window.location.pathname + (urlParams.toString() ? '?' + urlParams.toString() : '');
    window.history.replaceState({}, '', clean);
  }

  const state = {
    version: '',
    mcpUrl: '',
    afdecBin: '',
    mode: document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light',
    accent: document.documentElement.getAttribute('data-accent') || 'indigo',
    config: {
      active_provider_id: null,
      max_tool_turns: 18,
      global_proxy_url: null,
      recent_workspaces: [],
      providers: [],
    },
    workspaces: [],
    activeWorkspaceId: null,
    codeUnits: [],
    sessions: [],
    activeSessionId: null,
    envKeys: [],
    activity: [],
    unreadActivity: 0,
    externalCliLastTool: null,
    cliPromptMode: 'live',
    inspectorTab: 'preview',
    inspectorOpen: true,
    sidebarOpen: true,
    quickPromptsOpen: false,
    activeCodeUri: null,
    activeCodeText: '',
    expandedRuns: new Set(),
    // Running chat stream state
    running: false,
    activeRunId: null,
    activeAbort: null,
    streamingMsg: null,
    runStartMs: 0,
    liveTimerId: null,
    editingProviderId: null,
  };

  const $ = (id) => document.getElementById(id);

  function icon(name, cls = 'ic') {
    return `<svg class="${cls}" aria-hidden="true"><use href="#ic-${name}"></use></svg>`;
  }

  // ==================== Stage Palette & Theme Management ====================

  function paletteIdOf(mode, accent) {
    if (accent === 'mono') return mode === 'dark' ? 'black-mono' : 'mono';
    return (mode === 'dark' ? 'black-' : 'white-') + accent;
  }

  function applyPalette(mode, accent) {
    const nextMode = mode === 'dark' ? 'dark' : 'light';
    const nextAccent = ACCENT_NAMES[accent] ? accent : 'indigo';
    state.mode = nextMode;
    state.accent = nextAccent;

    document.documentElement.setAttribute('data-theme', nextMode);
    document.documentElement.setAttribute('data-accent', nextAccent);

    const pid = paletteIdOf(nextMode, nextAccent);
    try {
      localStorage.setItem('afdec_palette', pid);
      localStorage.setItem('afdec_theme', nextMode);
    } catch {}

    const useEl = $('themeIconUse')?.querySelector('use');
    if (useEl) useEl.setAttribute('href', nextMode === 'dark' ? '#ic-sun' : '#ic-moon');

    syncLookControls();
    if (stageAnim.canvas && stageAnim.canvas.isConnected) {
      drawStageBattleFrame(stageAnim.canvas, stageAnim.frame);
    }

    // Sync native macOS window appearance when hosted inside Afdec Studio.app WKWebView
    try {
      if (window.webkit?.messageHandlers?.afdecTheme) {
        window.webkit.messageHandlers.afdecTheme.postMessage({
          dark: nextMode === 'dark',
          bg: nextMode === 'dark' ? '#0E0E0D' : '#F3F3F1',
        });
      }
    } catch {}
  }

  function applyTheme(mode) {
    applyPalette(mode, state.accent);
  }

  function applyPaletteById(id) {
    if (!id) return;
    if (id === 'mono') return applyPalette('light', 'mono');
    if (id === 'black-mono') return applyPalette('dark', 'mono');
    if (id.startsWith('black-')) return applyPalette('dark', id.slice(6));
    if (id.startsWith('white-')) return applyPalette('light', id.slice(6));
  }

  window.afdecSetTheme = applyTheme;
  window.afdecSetPalette = applyPaletteById;

  function syncLookControls() {
    $('modeDayBtn')?.classList.toggle('active', state.mode === 'light');
    $('modeNightBtn')?.classList.toggle('active', state.mode === 'dark');
    document.querySelectorAll('.swatch-btn').forEach((b) => {
      b.classList.toggle('selected', b.dataset.accent === state.accent);
      b.setAttribute('aria-checked', String(b.dataset.accent === state.accent));
    });
    if ($('accentNameLabel')) {
      $('accentNameLabel').textContent = ACCENT_NAMES[state.accent] || '靛蓝';
    }
    $('swSidebar')?.setAttribute('aria-checked', String(state.sidebarOpen));
    $('swInspector')?.setAttribute('aria-checked', String(state.inspectorOpen));
  }

  // ==================== Native <dialog> Light-Dismiss Fallback (Modern Web Guidance) ====================

  function installDialogLightDismissFallback() {
    if ('closedBy' in HTMLDialogElement.prototype) return;
    const isOutside = (e, dlg) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    document.querySelectorAll('dialog[closedby="any"]').forEach((dlg) => {
      let pressedOutside = false;
      dlg.addEventListener('pointerdown', (e) => {
        pressedOutside = isOutside(e, dlg);
      });
      dlg.addEventListener('pointerup', (e) => {
        if (pressedOutside && isOutside(e, dlg)) {
          dlg.close();
        }
        pressedOutside = false;
      });
    });
  }

  function showModalDialog(dlg) {
    if (!dlg) return;
    if (typeof dlg.showModal === 'function') {
      if (!dlg.open) dlg.showModal();
    } else {
      dlg.setAttribute('open', '');
    }
  }

  function closeModalDialog(dlg) {
    if (!dlg) return;
    if (typeof dlg.close === 'function') {
      if (dlg.open) dlg.close();
    } else {
      dlg.removeAttribute('open');
    }
  }

  // ==================== HTTP & Utility Helpers ====================

  async function api(method, path, body) {
    const headers = { Accept: 'application/json' };
    if (authToken) headers['X-Afdec-Token'] = authToken;
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    const resp = await fetch(path, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const text = await resp.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { error: text }; }
    if (!resp.ok) {
      throw new Error(data.error || `请求失败 (HTTP ${resp.status})`);
    }
    return data;
  }

  function toast(msg, kind = 'info') {
    const el = document.createElement('div');
    el.className = `toast ${kind}`;
    el.textContent = msg;
    $('toastStack').appendChild(el);
    setTimeout(() => el.remove(), 3400);
  }

  function escapeHtml(s) {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function copyText(text, okMsg = '已复制到剪贴板') {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => toast(okMsg, 'ok')).catch(() => fallbackCopy(text, okMsg));
    } else {
      fallbackCopy(text, okMsg);
    }
  }

  function fallbackCopy(text, okMsg) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); toast(okMsg, 'ok'); } catch { toast('复制失败', 'err'); }
    ta.remove();
  }

  function toolKeyframeKind(toolName) {
    if (MUTATING_TOOLS.has(toolName)) return 'diamond';
    if (SESSION_TOOLS.has(toolName)) return 'filled';
    return 'hollow';
  }

  function keyframeHtml(kind) {
    return `<span class="kf kf-${kind}" aria-hidden="true"></span>`;
  }

  function summarizeToolArgs(args) {
    if (!args || typeof args !== 'object') return '';
    const keys = ['uri', 'path', 'movie', 'query', 'target', 'out_path', 'alias', 'action'];
    for (const k of keys) {
      const v = args[k];
      if (typeof v === 'string' && v.trim()) return v.trim();
      if (v && typeof v === 'object' && v.uri) return String(v.uri);
      if (v && typeof v === 'object' && v.kind) return `${v.kind}${v.movie ? ` · ${v.movie}` : ''}`;
    }
    const entries = Object.entries(args).filter(([k]) => k !== 'workspace_id');
    if (entries.length === 0) return '';
    return entries.slice(0, 2).map(([k, v]) => `${k}=${typeof v === 'string' ? v : JSON.stringify(v)}`).join(' · ');
  }

  // ==================== Animated 24fps Stage Specimen Canvas (Ported from FlashAIMaster Ui.Stage) ====================

  const stageAnim = {
    frame: 52,
    timer: null,
    canvas: null,
    reduced: window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches,
  };

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function parseHexOrRgb(str) {
    if (!str) return [20, 20, 20];
    const s = str.trim();
    if (s.startsWith('#')) {
      const h = s.slice(1);
      if (h.length === 6) {
        return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
      }
      if (h.length === 3) {
        return [parseInt(h[0] + h[0], 16), parseInt(h[1] + h[1], 16), parseInt(h[2] + h[2], 16)];
      }
    }
    const m = s.match(/(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
    if (m) return [Number(m[1]), Number(m[2]), Number(m[3])];
    return [20, 20, 20];
  }

  function mixRgb(c1, c2, t) {
    const a = parseHexOrRgb(c1), b = parseHexOrRgb(c2);
    return `rgb(${Math.round(a[0] + (b[0] - a[0]) * t)},${Math.round(a[1] + (b[1] - a[1]) * t)},${Math.round(a[2] + (b[2] - a[2]) * t)})`;
  }

  function rgbaOf(c, a) {
    const [r, g, b] = parseHexOrRgb(c);
    return `rgba(${r},${g},${b},${Math.max(0, Math.min(1, a))})`;
  }

  function fillRoundRect(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
    ctx.fill();
  }

  function strokeRoundRect(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
    ctx.stroke();
  }

  function drawStageBattleFrame(canvas, f) {
    if (!canvas) return;
    const W = 420, H = 122, FRAMES = 120;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const needW = Math.round(W * dpr), needH = Math.round(H * dpr);
    if (canvas.width !== needW || canvas.height !== needH) {
      canvas.width = needW;
      canvas.height = needH;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dark = state.mode === 'dark';
    const cText = cssVar('--text');
    const cMuted = cssVar('--muted');
    const cSurface = cssVar('--surface');
    const cRaised = cssVar('--raised');
    const cLine = cssVar('--line');
    const cLineSoft = cssVar('--line-soft');
    const cAccent = cssVar('--accent');
    const cAccentHi = cssVar('--accent-hi');
    const cOnAccent = cssVar('--on-accent');
    const cWarn = cssVar('--warn');
    const cErr = cssVar('--err');

    const ink = cText;
    const inkMid = mixRgb(cText, cMuted, 0.45);
    const bgTint = mixRgb(cSurface, cRaised, 0.85);
    const sill = mixRgb(cSurface, cLine, dark ? 0.42 : 0.52);

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = cSurface;
    ctx.fillRect(0, 0, W, H);

    const t = (f / FRAMES) * Math.PI * 2;
    const groundY = 98;

    // 1. Distant mountains & tiny castle silhouette + drifting clouds
    ctx.fillStyle = sill;
    ctx.beginPath();
    ctx.moveTo(0, groundY);
    ctx.lineTo(18, 72); ctx.lineTo(42, 82); ctx.lineTo(96, 62);
    ctx.lineTo(148, 86); ctx.lineTo(204, 54); ctx.lineTo(254, 80);
    ctx.lineTo(310, 64); ctx.lineTo(366, 84); ctx.lineTo(420, 68);
    ctx.lineTo(420, groundY); ctx.closePath();
    ctx.fill();

    ctx.fillRect(142, 71, 22, 27);
    ctx.fillRect(138, 66, 7, 32);
    ctx.fillRect(161, 66, 7, 32);
    ctx.fillRect(138, 63, 2, 3); ctx.fillRect(143, 63, 2, 3);
    ctx.fillRect(161, 63, 2, 3); ctx.fillRect(166, 63, 2, 3);

    const cloudShift = (f * 0.45) % 440;
    ctx.fillStyle = rgbaOf(cLine, dark ? 0.24 : 0.48);
    const drawCloud = (cx, cy, s) => {
      fillRoundRect(ctx, cx, cy, 26 * s, 7 * s, 3.5 * s);
      ctx.beginPath();
      ctx.ellipse(cx + 11 * s, cy + 1 * s, 6 * s, 5 * s, 0, 0, Math.PI * 2);
      ctx.fill();
    };
    drawCloud(((110 + cloudShift) % 440) - 20, 27, 1.0);
    drawCloud(((285 + cloudShift * 0.7) % 440) - 20, 34, 0.8);

    // Ground strip & horizon
    ctx.fillStyle = bgTint;
    ctx.fillRect(0, groundY, W, H - groundY);
    ctx.fillStyle = cLine;
    ctx.fillRect(0, groundY, W, 1);
    ctx.fillStyle = cLineSoft;
    for (let gx = 22; gx < W; gx += 46) {
      fillRoundRect(ctx, gx, groundY + 6 + (gx % 3) * 3, 14, 1.5, 1);
    }

    // Animation phases
    const charging = f >= 24 && f < 44;
    const firing = f >= 44 && f < 72;
    const aftermath = f >= 72 && f < 104;
    const resetting = f >= 104;

    const chargeP = charging ? (f - 24) / 20 : 0;
    const fireP = firing ? (f - 44) / 28 : 0;
    const recoil = firing ? (f < 48 ? 5.5 * (1 - (f - 44) / 4) : 2.2 + Math.sin(f * 2.1) * 0.6) : 0;

    let hp = 1.0;
    if (firing) hp = Math.max(0, 1 - Math.min(1, (f - 44) / 14));
    else if (aftermath) hp = 0;
    else if (resetting) hp = (f - 104) / 16;

    // 2. Minimal RPG HUD
    ctx.font = '700 9.5px "JetBrains Mono", monospace';
    ctx.fillStyle = cMuted;
    ctx.fillText('HERO', 14, 17);

    const modTag = 'AFDEC · PATCH';
    const mw = ctx.measureText(modTag).width + 12;
    ctx.fillStyle = rgbaOf(cAccent, dark ? 0.2 : 0.11);
    fillRoundRect(ctx, 46, 7.5, mw, 13, 6);
    ctx.fillStyle = cAccent;
    ctx.fillText(modTag, 52, 17);

    const dLbl = 'DRAGON';
    const dw = ctx.measureText(dLbl).width;
    ctx.fillStyle = cMuted;
    ctx.fillText(dLbl, W - 14 - 88 - 8 - dw, 17);
    const barX = W - 14 - 88, barY = 10.5, barW = 88, barH = 6.5;
    ctx.fillStyle = cRaised;
    fillRoundRect(ctx, barX, barY, barW, barH, 3.5);
    if (hp > 0.005) {
      ctx.fillStyle = hp < 0.35 ? cErr : inkMid;
      fillRoundRect(ctx, barX, barY, barW * hp, barH, 3.5);
    }
    ctx.strokeStyle = cLine;
    ctx.lineWidth = 0.8;
    strokeRoundRect(ctx, barX, barY, barW, barH, 3.5);

    // 3. Medieval Knight + Sci-Fi Railgun
    const hx = 74 - recoil;
    const hy = groundY;
    const bob = firing ? 0 : Math.sin(t * 2) * 1.1;

    ctx.fillStyle = rgbaOf(cText, dark ? 0.18 : 0.09);
    ctx.beginPath();
    ctx.ellipse(hx + 1, groundY + 0.5, 17, 2.5, 0, 0, Math.PI * 2);
    ctx.fill();

    // Cape
    const capeWave = Math.sin(t * 3 + (firing ? 2.5 : 0)) * (firing ? 5.0 : 2.8);
    ctx.fillStyle = inkMid;
    ctx.beginPath();
    ctx.moveTo(hx - 4, hy - 34 + bob);
    ctx.bezierCurveTo(hx - 18, hy - 26 + bob, hx - 22 - (firing ? 6 : 0), hy - 14 + capeWave, hx - 27 - (firing ? 5 : 0), hy - 5 + capeWave * 0.5);
    ctx.lineTo(hx - 12, hy - 7 + capeWave * 0.3);
    ctx.bezierCurveTo(hx - 10, hy - 16, hx - 6, hy - 24 + bob, hx - 1, hy - 30 + bob);
    ctx.closePath();
    ctx.fill();

    // Legs & boots
    ctx.strokeStyle = ink;
    ctx.lineWidth = 4.2;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(hx - 3, hy - 15 + bob); ctx.lineTo(hx - 8, hy - 2);
    ctx.moveTo(hx + 4, hy - 15 + bob); ctx.lineTo(hx + 9, hy - 2);
    ctx.stroke();
    ctx.fillStyle = ink;
    fillRoundRect(ctx, hx - 11, hy - 4, 7, 4, 2);
    fillRoundRect(ctx, hx + 6, hy - 4, 8, 4, 2);

    // Torso
    fillRoundRect(ctx, hx - 7.5, hy - 34 + bob, 16, 20, 5);
    ctx.fillStyle = cSurface;
    ctx.fillRect(hx - 6.5, hy - 20 + bob, 14, 1.5);
    fillRoundRect(ctx, hx - 3, hy - 31 + bob, 5, 2, 1);

    // Helmet & plume
    const headY = hy - 49 + bob;
    ctx.fillStyle = inkMid;
    ctx.beginPath();
    ctx.moveTo(hx - 1, headY + 1);
    ctx.bezierCurveTo(hx - 7, headY - 7, hx - 16, headY - 4 + capeWave * 0.4, hx - 18, headY + 2 + capeWave * 0.5);
    ctx.bezierCurveTo(hx - 12, headY + 2, hx - 6, headY + 1, hx - 1, headY + 3);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = ink;
    fillRoundRect(ctx, hx - 7, headY, 15.5, 14.5, 6);
    ctx.fillStyle = cSurface;
    fillRoundRect(ctx, hx + 1.5, headY + 5, 6.5, 2.4, 1.2);
    if (charging || firing) {
      ctx.fillStyle = cAccent;
      ctx.beginPath();
      ctx.ellipse(hx + 5.6, headY + 6.2, 1.1, 1.0, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    // Sci-Fi Laser Cannon
    const gx = hx - 1, gy = hy - 31 + bob;
    ctx.fillStyle = ink;
    fillRoundRect(ctx, gx - 3, gy + 1, 34, 9.5, 3);
    fillRoundRect(ctx, gx + 28, gy + 0.5, 26, 3.2, 1.5);
    fillRoundRect(ctx, gx + 28, gy + 7.2, 26, 3.2, 1.5);
    fillRoundRect(ctx, gx + 8, gy + 9.5, 4.5, 5.5, 1.5);
    ctx.fillStyle = cSurface;
    ctx.fillRect(gx + 26, gy + 3.8, 25, 3.2);
    ctx.fillStyle = rgbaOf(cAccent, firing ? 1 : charging ? 0.5 + 0.5 * chargeP : 0.52);
    ctx.fillRect(gx + 26, gy + 4.4, 25, 2.0);
    for (let ci = 0; ci < 3; ci++) {
      const lit = firing || (charging && chargeP >= (ci + 0.2) / 3);
      ctx.fillStyle = lit ? cAccent : rgbaOf(cAccent, 0.37);
      fillRoundRect(ctx, gx + 31 + ci * 7, gy - 0.5, 3.2, 11.8, 1.5);
    }
    ctx.fillStyle = firing || charging ? cAccentHi : cAccent;
    fillRoundRect(ctx, gx + 13, gy + 3.2, 9, 4.8, 2);
    ctx.strokeStyle = rgbaOf(cAccent, 0.75);
    ctx.lineWidth = 1.1;
    strokeRoundRect(ctx, gx + 16, gy - 4.5, 8, 3.5, 1.5);

    const muzzleX = gx + 54, muzzleY = gy + 5.4;

    // 4. Fantasy Dragon
    const dizzy = firing || aftermath;
    const dShakeX = firing ? Math.sin(f * 3.7) * 3.5 + 5.5 : aftermath ? 4.0 : 0;
    const dShakeY = firing ? Math.cos(f * 4.3) * 1.6 : 0;
    const dBob = dizzy ? 0 : Math.sin(t * 2 + 1.0) * 2.0;
    const dx = 334 + dShakeX, dy = groundY + dShakeY;

    ctx.fillStyle = rgbaOf(cText, dark ? 0.18 : 0.09);
    ctx.beginPath();
    ctx.ellipse(dx + 1, groundY + 0.5, 35, 3, 0, 0, Math.PI * 2);
    ctx.fill();

    // Tail
    const tailWag = Math.sin(t * 3) * (dizzy ? 1.5 : 4.0);
    ctx.strokeStyle = ink;
    ctx.lineWidth = 4.5;
    ctx.beginPath();
    ctx.moveTo(dx + 16, dy - 16 + dBob);
    ctx.bezierCurveTo(dx + 34, dy - 14 + dBob, dx + 46, dy - 22 + tailWag, dx + 52, dy - 33 + tailWag);
    ctx.stroke();
    const txp = dx + 52, typ = dy - 33 + tailWag;
    ctx.fillStyle = ink;
    ctx.beginPath();
    ctx.moveTo(txp, typ - 6); ctx.lineTo(txp + 5, typ); ctx.lineTo(txp, typ + 4); ctx.lineTo(txp - 5, typ);
    ctx.closePath();
    ctx.fill();

    // Wings
    const drawWing = (bx, by, tx, ty, ex, ey, col) => {
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(tx, ty);
      ctx.quadraticCurveTo(tx + 9, (ty + ey) / 2, ex, ey);
      ctx.quadraticCurveTo((ex + bx) / 2 + 4, ey - 5, (ex + bx) / 2, (ey + by) / 2 + 4);
      ctx.quadraticCurveTo((ex + bx) / 2 - 5, (ey + by) / 2 - 2, bx, by);
      ctx.closePath();
      ctx.fill();
    };
    const wingFlap = dizzy ? 10 : Math.sin(t * 4) * 9;
    drawWing(dx + 4, dy - 32 + dBob, dx + 26, dy - 56 + dBob + wingFlap * 0.7, dx + 38, dy - 34 + dBob + wingFlap * 0.4, inkMid);
    drawWing(dx + 10, dy - 30 + dBob, dx + 36, dy - 60 + dBob + wingFlap, dx + 46, dy - 30 + dBob + wingFlap * 0.5, ink);

    // Legs & body
    ctx.fillStyle = ink;
    fillRoundRect(ctx, dx + 4, dy - 16 + dBob * 0.4, 10, 15, 4);
    fillRoundRect(ctx, dx - 16, dy - 15 + dBob * 0.4, 8, 14, 3);
    fillRoundRect(ctx, dx + 1, dy - 4, 12, 4, 2);
    fillRoundRect(ctx, dx - 20, dy - 4, 11, 4, 2);
    ctx.beginPath();
    ctx.ellipse(dx + 1, dy - 23.5 + dBob, 21, 12.5, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = cSurface;
    for (let bi = 0; bi < 3; bi++) {
      fillRoundRect(ctx, dx - 15 + bi * 7, dy - 18 + dBob, 5, 2, 1);
    }

    // Neck & head
    const headLean = aftermath ? 5 : firing ? 4 : 0;
    const dhx = dx - 28 + headLean, dhy = dy - 50 + dBob + (aftermath ? 4 : 0);
    ctx.fillStyle = ink;
    ctx.beginPath();
    ctx.moveTo(dx - 14, dy - 26 + dBob);
    ctx.bezierCurveTo(dx - 22, dy - 34 + dBob, dhx + 12, dhy + 12, dhx + 11, dhy + 6);
    ctx.lineTo(dhx + 20, dhy + 8);
    ctx.bezierCurveTo(dx - 6, dy - 34 + dBob, dx - 4, dy - 24 + dBob, dx - 4, dy - 22 + dBob);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = inkMid;
    ctx.beginPath();
    ctx.moveTo(dhx + 16, dhy + 3); ctx.lineTo(dhx + 27, dhy - 5); ctx.lineTo(dhx + 20, dhy + 6); ctx.closePath();
    ctx.fill();
    ctx.fillStyle = ink;
    ctx.beginPath();
    ctx.moveTo(dhx + 12, dhy + 2); ctx.lineTo(dhx + 22, dhy - 8); ctx.lineTo(dhx + 17, dhy + 4); ctx.closePath();
    ctx.fill();

    fillRoundRect(ctx, dhx - 8, dhy, 26, 12, 6);
    const jawOpen = (f >= 4 && f < 22) ? 4.5 : (firing ? 3.5 : 1.0);
    fillRoundRect(ctx, dhx - 6, dhy + 9 + jawOpen, 18, 4.5, 2);
    ctx.fillStyle = cSurface;
    ctx.fillRect(dhx - 4, dhy + 10.5, 2.2, 2.6);

    if (dizzy) {
      ctx.strokeStyle = cSurface;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(dhx + 2, dhy + 3.2); ctx.lineTo(dhx + 6.5, dhy + 7.5);
      ctx.moveTo(dhx + 6.5, dhy + 3.2); ctx.lineTo(dhx + 2, dhy + 7.5);
      ctx.stroke();
    } else {
      ctx.fillStyle = cWarn;
      ctx.beginPath();
      ctx.ellipse(dhx + 4.4, dhy + 5.4, 2.4, 1.9, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.ellipse(dhx + 4.1, dhy + 5.4, 0.9, 1.1, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    // 5. Dragon Fireball (frames 6..44)
    if (f >= 6 && f < 45) {
      const fp = (f - 6) / 38;
      const fx = (dhx - 10) - fp * 118;
      const fy = (dhy + 11) + Math.sin(fp * Math.PI * 3) * 3.0 + fp * 14;
      const fr = 5.5 + Math.sin(f * 0.9) * 1.2;
      ctx.fillStyle = rgbaOf(cWarn, 0.28);
      ctx.beginPath(); ctx.ellipse(fx, fy, fr * 1.7, fr * 1.3, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = cWarn;
      ctx.beginPath(); ctx.ellipse(fx, fy, fr * 1.05, fr * 0.85, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = cSurface;
      ctx.beginPath(); ctx.ellipse(fx, fy, fr * 0.45, fr * 0.4, 0, 0, Math.PI * 2); ctx.fill();
    }

    // 6. Sci-Fi Charge-Up (frames 24..44)
    if (charging) {
      const r = 2.5 + chargeP * 8.5;
      ctx.fillStyle = rgbaOf(cAccent, 0.18 + 0.28 * chargeP);
      ctx.beginPath(); ctx.arc(muzzleX, muzzleY, r * 1.7, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = cAccent;
      ctx.beginPath(); ctx.arc(muzzleX, muzzleY, r, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = cOnAccent;
      ctx.beginPath(); ctx.arc(muzzleX, muzzleY, r * 0.48, 0, Math.PI * 2); ctx.fill();
      for (let pi = 0; pi < 6; pi++) {
        const ang = pi * Math.PI / 3 + chargeP * 4.2;
        const dist = (1 - chargeP) * 24 + 4;
        ctx.fillStyle = rgbaOf(cAccent, 0.48 + 0.52 * chargeP);
        ctx.beginPath(); ctx.arc(muzzleX + Math.cos(ang) * dist, muzzleY + Math.sin(ang) * dist, 1.7, 0, Math.PI * 2); ctx.fill();
      }
    }

    // 7. MEGA LASER BEAM (frames 44..72)
    if (firing) {
      const hitX = dhx + 4, hitY = muzzleY - 1;
      const fade = f > 65 ? (72 - f) / 7 : 1;
      const pulse = 1 + Math.sin(f * 2.4) * 0.14;
      const beamW = hitX - muzzleX;

      const oh = 20 * pulse * fade;
      ctx.fillStyle = rgbaOf(cAccent, 0.22 * fade);
      fillRoundRect(ctx, muzzleX - 2, muzzleY - oh / 2, beamW + 10, oh, oh / 2);

      const mh = 10 * pulse * fade;
      ctx.fillStyle = rgbaOf(cAccent, 0.92 * fade);
      fillRoundRect(ctx, muzzleX, muzzleY - mh / 2, beamW + 6, mh, mh / 2);

      const ch = 4.0 * pulse * fade;
      ctx.fillStyle = rgbaOf(cOnAccent, 0.96 * fade);
      fillRoundRect(ctx, muzzleX, muzzleY - ch / 2, beamW + 4, ch, ch / 2);

      ctx.lineWidth = 1.5;
      for (let ri = 0; ri < 3; ri++) {
        const rp = (fireP * 3.2 + ri / 3) % 1;
        const rx = muzzleX + rp * beamW;
        const rh = (14 + rp * 6) * fade;
        ctx.strokeStyle = rgbaOf(cAccent, 0.7 * fade * (1 - rp * 0.4));
        ctx.beginPath(); ctx.ellipse(rx, muzzleY, 3, rh / 2, 0, 0, Math.PI * 2); ctx.stroke();
      }

      const drawStar = (cx, cy, r) => {
        for (let k = 0; k < 2; k++) {
          const rr = k === 0 ? r : r * 0.52;
          const ri = rr * 0.28;
          ctx.beginPath();
          for (let i = 0; i < 8; i++) {
            const a = i * Math.PI / 4;
            const rad = i % 2 === 0 ? rr : ri;
            const sx = cx + Math.cos(a) * rad, sy = cy + Math.sin(a) * rad;
            if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          }
          ctx.closePath();
          ctx.fillStyle = k === 0 ? cAccent : cOnAccent;
          ctx.fill();
        }
      };
      drawStar(muzzleX + 1, muzzleY, 11 * pulse * fade);
      drawStar(hitX, hitY, 15 * pulse * fade);

      for (let si = 0; si < 5; si++) {
        const sp = ((f - 44 + si * 3) % 10) / 10;
        const ang = -1.3 + si * 0.65;
        const sx = hitX - Math.cos(ang) * sp * 28;
        const sy = hitY + Math.sin(ang) * sp * 24;
        ctx.fillStyle = rgbaOf(cAccent, 0.85 * (1 - sp) * fade);
        fillRoundRect(ctx, sx - 2, sy - 2, 4, 4, 2);
      }

      const dmgY = 44 - Math.min(1, fireP * 1.4) * 14;
      const dmgAlpha = Math.min(1, (72 - f) / 6);
      ctx.font = '700 13.5px "JetBrains Mono", monospace';
      ctx.fillStyle = rgbaOf(cAccent, dmgAlpha);
      ctx.fillText('-99999!', dhx - 24, dmgY);
    }

    // 8. Aftermath: smoke wisps, dizzy stars, surrender flag
    if (aftermath) {
      const ap = (f - 72) / 32;
      for (let wi = 0; wi < 3; wi++) {
        const wp = (ap * 1.6 + wi * 0.28) % 1;
        const sx = muzzleX + Math.sin(wp * 5 + wi) * 4 + wp * 5;
        const sy = muzzleY - 4 - wp * 22;
        const sr = 2.5 + wp * 4.5;
        ctx.fillStyle = rgbaOf(cMuted, 0.5 * (1 - wp));
        ctx.beginPath(); ctx.arc(sx, sy, sr, 0, Math.PI * 2); ctx.fill();
      }
      for (let si = 0; si < 3; si++) {
        const ang = f * 0.22 + si * Math.PI * 2 / 3;
        ctx.fillStyle = cAccent;
        ctx.beginPath(); ctx.arc(dhx + 6 + Math.cos(ang) * 14, dhy - 10 + Math.sin(ang) * 4, 2.1, 0, Math.PI * 2); ctx.fill();
      }
      const flagLift = Math.min(1, (f - 72) / 6);
      const wave = Math.sin(f * 0.45) * 4.0;
      const fx = dx - 22, fy = dy - 18;
      const fTopX = fx - 8 + wave * 0.6, fTopY = fy - 30 * flagLift;
      ctx.strokeStyle = ink;
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(fx, fy); ctx.lineTo(fTopX, fTopY); ctx.stroke();
      if (flagLift > 0.5) {
        ctx.beginPath();
        ctx.moveTo(fTopX, fTopY);
        ctx.quadraticCurveTo(fTopX - 9, fTopY - 2 + wave * 0.4, fTopX - 18, fTopY + 1 + wave * 0.5);
        ctx.lineTo(fTopX - 17, fTopY + 11 + wave * 0.4);
        ctx.quadraticCurveTo(fTopX - 8, fTopY + 9 + wave * 0.3, fTopX + 1, fTopY + 10);
        ctx.closePath();
        ctx.fillStyle = cSurface;
        ctx.fill();
        ctx.strokeStyle = inkMid;
        ctx.lineWidth = 1.1;
        ctx.stroke();
      }
    }

    ctx.restore();
  }

  function startStageAnim(canvas) {
    stopStageAnim();
    stageAnim.canvas = canvas;
    drawStageBattleFrame(canvas, stageAnim.frame);
    if (stageAnim.reduced) return;
    stageAnim.timer = setInterval(() => {
      if (!stageAnim.canvas || !stageAnim.canvas.isConnected) {
        stopStageAnim();
        return;
      }
      stageAnim.frame = (stageAnim.frame + 1) % 120;
      drawStageBattleFrame(stageAnim.canvas, stageAnim.frame);
    }, Math.round(1000 / 24));
  }

  function stopStageAnim() {
    if (stageAnim.timer) {
      clearInterval(stageAnim.timer);
      stageAnim.timer = null;
    }
    stageAnim.canvas = null;
  }

  // ==================== CLI Prompt & Snippet Generators ====================

  function buildCliConnectPrompt(mode = state.cliPromptMode) {
    const mcpUrl = state.mcpUrl || 'http://127.0.0.1:8788/mcp';
    const bin = state.afdecBin || 'afdec';
    const openWsLines = state.workspaces.map((ws) => {
      const m = ws.overview?.movies?.[0];
      const alias = m ? m.alias : `workspace_${ws.workspace_id}`;
      const vm = m ? String(m.vm || '').toUpperCase() : 'SWF';
      const p = ws.root_path ? ` (${ws.root_path})` : '';
      return `  - workspace_id=${ws.workspace_id} | ${alias} [${vm}, r${ws.head_revision}]${p}`;
    });

    if (mode === 'standalone') {
      return [
        '请帮我把本地的 Afdec（AI 原生 Flash/SWF 反编译与语义编辑引擎）配置为你的常驻 MCP 工具服务器（名称：`afdec`），完成后调用 `workspace_status` 或列出可用工具确认接入成功：',
        '',
        '- 传输方式：`stdio`',
        `- 启动命令：\`${bin}\``,
        '- 启动参数：`["mcp"]`',
        '',
        '标准 MCP JSON 参考：',
        JSON.stringify({ mcpServers: { afdec: { command: bin, args: ['mcp'] } } }, null, 2),
      ].join('\n');
    }

    const lines = [
      '请帮我把本地正在运行的 Afdec Studio（AI 原生 Flash/SWF 语义引擎）接入为你的 MCP 工具服务器（名称：`afdec`），完成后调用 `graph_overview` 或 `workspace_status` 验证连接成功：',
      '',
      '1. 优先方式（Streamable HTTP MCP，实时共享我当前 Afdec Studio 窗口的工作区与预览）：',
      `   - URL: ${mcpUrl}`,
      '',
      '2. 若你仅支持 stdio MCP，请使用下面命令桥接到同一实时工作区：',
      `   - command: ${bin}`,
      `   - args: ["mcp-proxy", "--url", "${mcpUrl}"]`,
    ];
    if (openWsLines.length > 0) {
      lines.push(
        '',
        '当前我已经在 Afdec Studio 中打开了以下工作区，连上后你可以直接操作，无需重新打开：',
        ...openWsLines,
      );
    }
    lines.push(
      '',
      '接入成功后，你调用 Afdec 对 SWF 所做的分析、修改与 visual_render 渲染都会实时同步显示在我的 Afdec Studio 窗口中。',
    );
    return lines.join('\n');
  }

  function renderCliPromptPanel() {
    const mcpUrl = state.mcpUrl || 'http://127.0.0.1:8788/mcp';
    const bin = state.afdecBin || 'afdec';
    const isLive = state.cliPromptMode !== 'standalone';

    $('promptModeLive')?.classList.toggle('active', isLive);
    $('promptModeStandalone')?.classList.toggle('active', !isLive);

    if ($('cliPromptPreview')) {
      $('cliPromptPreview').textContent = buildCliConnectPrompt(state.cliPromptMode);
    }

    const claudeCmd = isLive
      ? `claude mcp add --transport http afdec ${mcpUrl}`
      : `claude mcp add afdec -- "${bin}" mcp`;
    const codexCmd = isLive
      ? `codex mcp add afdec -- "${bin}" mcp-proxy --url ${mcpUrl}`
      : `codex mcp add afdec -- "${bin}" mcp`;
    const jsonCfg = isLive
      ? JSON.stringify({ mcpServers: { afdec: { command: bin, args: ['mcp-proxy', '--url', mcpUrl] } } }, null, 2)
      : JSON.stringify({ mcpServers: { afdec: { command: bin, args: ['mcp'] } } }, null, 2);

    if ($('snipClaude')) $('snipClaude').textContent = claudeCmd;
    if ($('snipCodex')) $('snipCodex').textContent = codexCmd;
    if ($('snipJson')) $('snipJson').textContent = jsonCfg;

    const statusPill = $('cliConnectStatusPill');
    if (statusPill) {
      if (state.externalCliLastTool) {
        statusPill.className = 'status-pill pill-ok';
        statusPill.textContent = `已联动 · 最近 ${state.externalCliLastTool}`;
      } else {
        statusPill.className = 'status-pill pill-info';
        statusPill.textContent = '等待 CLI 接入';
      }
    }
  }

  // ==================== Safe Markdown Renderer (GFM Tables, Quotes, Lists, Code) ====================

  function formatInlineMd(escapedLine) {
    return escapedLine
      .replace(/`([^`\n]+)`/g, '<code>$1</code>')
      .replace(/~~([^~]+)~~/g, '<del>$1</del>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  }

  function renderMarkdown(raw) {
    if (!raw) return '';
    const codeBlocks = [];
    let src = String(raw).replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || 'text', code });
      return `\u0000CODEBLOCK_${idx}\u0000`;
    });

    src = escapeHtml(src);
    const lines = src.split('\n');
    const out = [];
    let listType = null; // 'ul' | 'ol' | null

    const closeList = () => {
      if (listType) {
        out.push(`</${listType}>`);
        listType = null;
      }
    };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const trimmed = line.trim();

      const cbMatch = trimmed.match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
      if (cbMatch) {
        closeList();
        const cb = codeBlocks[Number(cbMatch[1])];
        out.push(
          `<div class="md-code-block">` +
            `<div class="md-code-head"><span>${escapeHtml(cb.lang)}</span>` +
            `<button class="btn-stage btn-ghost btn-xs copy-code-btn" type="button" data-code="${escapeHtml(cb.code)}">复制</button></div>` +
            `<pre><code>${escapeHtml(cb.code)}</code></pre></div>`
        );
        continue;
      }

      // GFM Table detection
      if (
        trimmed.includes('|') &&
        i + 1 < lines.length &&
        /^\s*\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/.test(lines[i + 1])
      ) {
        closeList();
        const parseCells = (row) =>
          row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => formatInlineMd(c.trim()));
        const headers = parseCells(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes('|') && lines[i].trim() !== '') {
          rows.push(parseCells(lines[i]));
          i++;
        }
        i--;
        out.push(
          `<div class="md-table-wrap"><table class="md-table"><thead><tr>${headers
            .map((h) => `<th>${h}</th>`)
            .join('')}</tr></thead><tbody>${rows
            .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`)
            .join('')}</tbody></table></div>`
        );
        continue;
      }

      if (/^([-*_]){3,}$/.test(trimmed)) {
        closeList();
        out.push('<hr />');
        continue;
      }

      const h = line.match(/^(#{1,4})\s+(.+)$/);
      if (h) {
        closeList();
        out.push(`<h${h[1].length}>${formatInlineMd(h[2])}</h${h[1].length}>`);
        continue;
      }

      const bq = line.match(/^&gt;\s?(.*)$/);
      if (bq) {
        closeList();
        out.push(`<blockquote>${formatInlineMd(bq[1])}</blockquote>`);
        continue;
      }

      const ul = line.match(/^\s*[-*]\s+(.+)$/);
      if (ul) {
        if (listType !== 'ul') { closeList(); out.push('<ul>'); listType = 'ul'; }
        out.push(`<li>${formatInlineMd(ul[1])}</li>`);
        continue;
      }

      const ol = line.match(/^\s*\d+\.\s+(.+)$/);
      if (ol) {
        if (listType !== 'ol') { closeList(); out.push('<ol>'); listType = 'ol'; }
        out.push(`<li>${formatInlineMd(ol[1])}</li>`);
        continue;
      }

      if (trimmed === '') {
        closeList();
        continue;
      }

      closeList();
      out.push(`<p>${formatInlineMd(line)}</p>`);
    }

    closeList();
    return out.join('\n').replace(/\u0000CODEBLOCK_(\d+)\u0000/g, (_, idx) => {
      const cb = codeBlocks[Number(idx)];
      return `<div class="md-code-block"><div class="md-code-head"><span>${escapeHtml(cb.lang)}</span></div><pre><code>${escapeHtml(cb.code)}</code></pre></div>`;
    });
  }

  // ==================== Bootstrap & Live SSE Sync ====================

  async function bootstrap() {
    try {
      const data = await api('GET', '/api/bootstrap');
      state.version = data.version || '0.1.0';
      state.mcpUrl = data.mcp_url || '';
      state.afdecBin = data.afdec_bin || '';
      state.config = data.config || state.config;
      state.workspaces = data.workspaces || [];
      state.sessions = data.sessions || [];
      state.envKeys = data.env_keys || [];
      state.activity = data.recent_activity || [];

      const ext = state.activity.find((a) => a.source === 'mcp_client');
      if (ext) state.externalCliLastTool = ext.tool;

      if (state.workspaces.length > 0 && !state.activeWorkspaceId) {
        state.activeWorkspaceId = state.workspaces[0].workspace_id;
      }
      if (state.sessions.length > 0 && !state.activeSessionId) {
        state.activeSessionId = state.sessions[0].id;
      }

      $('appVersion').textContent = `v${state.version}`;
      const port = state.mcpUrl.match(/:(\d+)\//)?.[1] || '';
      const mcpShort = port ? `MCP :${port}` : 'MCP Live';
      if ($('statusMcpLabel')) $('statusMcpLabel').textContent = mcpShort;
      $('infoMcpUrl').textContent = state.mcpUrl;
      $('infoAfdecBin').textContent = state.afdecBin;

      renderAll();
      if (state.activeWorkspaceId) {
        loadCodeUnits();
      }
      connectEventStream();
    } catch (e) {
      toast(`初始化失败：${e.message}`, 'err');
    }
  }

  function connectEventStream() {
    const qs = authToken ? `?token=${encodeURIComponent(authToken)}` : '';
    const es = new EventSource(`/api/events${qs}`);
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'workspace_changed' && Array.isArray(msg.workspaces)) {
          state.workspaces = msg.workspaces;
          if (!state.workspaces.some((w) => w.workspace_id === state.activeWorkspaceId)) {
            state.activeWorkspaceId = state.workspaces[0]?.workspace_id ?? null;
          }
          renderChrome();
          renderWorkspaces();
          renderComposerMeta();
          renderCliPromptPanel();
          if (state.activeWorkspaceId) loadCodeUnits();
          if (getActiveSession()?.messages?.length === 0) renderChat();
        } else if (msg.type === 'mcp_activity' && msg.entry) {
          state.activity.unshift(msg.entry);
          if (state.activity.length > 60) state.activity.pop();
          if (msg.entry.source === 'mcp_client') {
            const firstTime = !state.externalCliLastTool;
            state.externalCliLastTool = msg.entry.tool;
            renderChrome();
            renderCliPromptPanel();
            if (firstTime) {
              toast(`已检测到外部 CLI 接入（${msg.entry.tool}），工作区实时同步中`, 'ok');
            }
            if (msg.entry.image_png_base64) {
              showPreviewImage(msg.entry.image_png_base64, `来自外部 CLI · ${msg.entry.tool} (${msg.entry.duration_ms}ms)`);
            }
          }
          if (state.inspectorTab !== 'activity' || !state.inspectorOpen) {
            state.unreadActivity++;
          }
          renderActivity();
          renderChrome();
        }
      } catch {}
    };
    es.onerror = () => {
      es.close();
      setTimeout(connectEventStream, 3000);
    };
  }

  // ==================== Anchored Popovers (Model Picker & Workspace Menu) ====================

  function closePopovers() {
    $('modelPopover')?.classList.add('hidden');
    $('wsPopover')?.classList.add('hidden');
    $('modelChipBtn')?.setAttribute('aria-expanded', 'false');
    $('wsChipBtn')?.setAttribute('aria-expanded', 'false');
    $('wsNameBtn')?.setAttribute('aria-expanded', 'false');
  }

  function positionPopover(pop, anchor, preferAbove) {
    pop.classList.remove('hidden');
    const a = anchor.getBoundingClientRect();
    const p = pop.getBoundingClientRect();
    const vw = window.innerWidth, vh = window.innerHeight;
    let left = a.left;
    if (left + p.width > vw - 10) left = Math.max(10, a.right - p.width);
    if (left < 10) left = 10;

    let top;
    if (preferAbove) {
      top = a.top - p.height - 6;
      if (top < 10 && a.bottom + 6 + p.height <= vh - 10) top = a.bottom + 6;
    } else {
      top = a.bottom + 6;
      if (top + p.height > vh - 10 && a.top - p.height - 6 >= 10) top = a.top - p.height - 6;
    }
    pop.style.left = `${Math.round(left)}px`;
    pop.style.top = `${Math.round(Math.max(10, top))}px`;
  }

  function openModelPopover(anchor) {
    const pop = $('modelPopover');
    const wasOpen = !pop.classList.contains('hidden');
    closePopovers();
    if (wasOpen) return;

    pop.innerHTML = '';
    const head = document.createElement('div');
    head.className = 'pop-head';
    head.textContent = '内置对话模型';
    pop.appendChild(head);

    if (state.config.providers.length === 0) {
      const empty = document.createElement('button');
      empty.className = 'pop-item';
      empty.type = 'button';
      empty.innerHTML = `<span class="pop-item-main"><span class="pop-item-title">尚未配置 API Key</span><span class="pop-item-sub">点击前往设置填写个人密钥</span></span>`;
      empty.addEventListener('click', () => { closePopovers(); openHub('api'); });
      pop.appendChild(empty);
    } else {
      for (const p of state.config.providers) {
        const isSel = p.id === state.config.active_provider_id;
        const item = document.createElement('button');
        item.className = `pop-item ${isSel ? 'selected' : ''}`;
        item.type = 'button';
        item.innerHTML = `
          <span class="pop-item-main">
            <span class="pop-item-title">${escapeHtml(p.name)}${p.effective_key_ready ? '' : '（未填 Key）'}</span>
            <span class="pop-item-sub">${escapeHtml(p.model)}</span>
          </span>
          ${isSel ? `<span class="pop-check">${icon('check', 'ic ic-sm')}</span>` : ''}
        `;
        item.addEventListener('click', () => {
          closePopovers();
          updateGlobalConfig({ active_provider_id: p.id });
        });
        pop.appendChild(item);
      }
    }

    const sep = document.createElement('div');
    sep.className = 'pop-sep';
    pop.appendChild(sep);

    const manage = document.createElement('button');
    manage.className = 'pop-item';
    manage.type = 'button';
    manage.innerHTML = `<span class="pop-item-main"><span class="pop-item-title">管理 API Key 与模型…</span></span>${icon('settings', 'ic ic-sm')}`;
    manage.addEventListener('click', () => { closePopovers(); openHub('api'); });
    pop.appendChild(manage);

    anchor.setAttribute('aria-expanded', 'true');
    positionPopover(pop, anchor, true);
  }

  function openWorkspacePopover(anchor, preferAbove) {
    const pop = $('wsPopover');
    const wasOpen = !pop.classList.contains('hidden');
    closePopovers();
    if (wasOpen) return;

    pop.innerHTML = '';

    const addItem = (title, sub, icName, onClick, selected = false) => {
      const btn = document.createElement('button');
      btn.className = `pop-item ${selected ? 'selected' : ''}`;
      btn.type = 'button';
      btn.innerHTML = `
        <span class="pop-item-main">
          <span class="pop-item-title">${escapeHtml(title)}</span>
          ${sub ? `<span class="pop-item-sub">${escapeHtml(sub)}</span>` : ''}
        </span>
        ${selected ? `<span class="pop-check">${icon('check', 'ic ic-sm')}</span>` : (icName ? icon(icName, 'ic ic-sm') : '')}
      `;
      btn.addEventListener('click', () => { closePopovers(); onClick(); });
      pop.appendChild(btn);
    };

    if (state.workspaces.length > 0) {
      const h = document.createElement('div');
      h.className = 'pop-head';
      h.textContent = '已打开工作区';
      pop.appendChild(h);
      for (const ws of state.workspaces) {
        const m = ws.overview?.movies?.[0];
        const alias = m?.alias || `Workspace #${ws.workspace_id}`;
        const vm = m ? String(m.vm || '').toUpperCase() : 'SWF';
        addItem(
          alias,
          `${vm} · r${ws.head_revision} · ${ws.overview?.total_symbols || 0} 符号`,
          null,
          () => {
            state.activeWorkspaceId = ws.workspace_id;
            renderAll();
            loadCodeUnits();
          },
          ws.workspace_id === state.activeWorkspaceId
        );
      }
      const sep = document.createElement('div');
      sep.className = 'pop-sep';
      pop.appendChild(sep);
    }

    addItem('打开 SWF 文件…', null, 'open', pickAndOpenFile);
    addItem('打开多 SWF 游戏目录…', null, 'folder-open', pickAndOpenFolder);
    addItem('新建空白 SWF 工作区…', null, 'plus', () => showModalDialog($('createSwfModal')));

    const rec = (state.config.recent_workspaces || []).slice(0, 5);
    if (rec.length > 0) {
      const sep2 = document.createElement('div');
      sep2.className = 'pop-sep';
      pop.appendChild(sep2);
      const hr = document.createElement('div');
      hr.className = 'pop-head';
      hr.textContent = '最近打开';
      pop.appendChild(hr);
      for (const p of rec) {
        const short = p.split(/[/\\]/).filter(Boolean).slice(-2).join('/') || p;
        addItem(short, p, null, () => openWorkspacePath(p));
      }
    }

    anchor.setAttribute('aria-expanded', 'true');
    positionPopover(pop, anchor, preferAbove);
  }

  // ==================== Render Functions ====================

  function getActiveWorkspace() {
    return state.workspaces.find((w) => w.workspace_id === state.activeWorkspaceId) || null;
  }

  function renderAll() {
    renderChrome();
    renderWorkspaces();
    renderSessions();
    renderChat();
    renderComposerMeta();
    renderActivity();
    renderCliPromptPanel();
    syncLookControls();
  }

  function renderChrome() {
    const ws = getActiveWorkspace();
    const firstMovie = ws?.overview?.movies?.[0];
    const hasWs = Boolean(ws);

    $('wsNameText').textContent = hasWs ? (firstMovie?.alias || `Workspace #${ws.workspace_id}`) : 'Afdec Studio';
    $('titleStatusDot').classList.toggle('hidden', !hasWs);

    const vmTag = $('titleVmTag');
    const revTag = $('titleRevTag');
    if (hasWs) {
      vmTag.textContent = firstMovie ? String(firstMovie.vm || 'SWF').toUpperCase() : 'SWF';
      revTag.textContent = `r${ws.head_revision}`;
      vmTag.classList.remove('hidden');
      revTag.classList.remove('hidden');
    } else {
      vmTag.classList.add('hidden');
      revTag.classList.add('hidden');
    }

    // Action Bar (FlashAIMaster actionBar)
    const actionBar = $('actionBar');
    actionBar.classList.toggle('hidden', !hasWs);
    if (hasWs) {
      const saveBtn = $('btnActSave');
      const dirty = (ws.head_revision || 0) > 0;
      saveBtn.classList.toggle('btn-signal', dirty);
      saveBtn.classList.toggle('btn-outline', !dirty);
    }

    // API Key alert dot if no provider configured
    const activeProv = state.config.providers.find((x) => x.id === state.config.active_provider_id);
    $('apiKeyDot')?.classList.toggle('hidden', Boolean(activeProv && activeProv.effective_key_ready));

    // CLI live status
    const cliBtn = $('btnOpenCliHub');
    const cliDot = $('cliLiveDot');
    const cliLbl = $('cliLinkBtnLabel');
    if (state.externalCliLastTool) {
      cliBtn.classList.add('connected');
      cliDot.className = 'status-dot dot-live';
      cliLbl.textContent = 'CLI 已联动';
    } else {
      cliBtn.classList.remove('connected');
      cliDot.className = 'status-dot dot-muted';
      cliLbl.textContent = '链接 CLI';
    }

    // Unread signal dots
    $('inspectorSignalDot')?.classList.toggle('hidden', state.inspectorOpen || state.unreadActivity === 0);
    const actBadge = $('actActivityBadge');
    if (actBadge) {
      actBadge.textContent = String(state.unreadActivity);
      actBadge.classList.toggle('hidden', state.unreadActivity === 0);
    }

    // Footer status strip
    if ($('statusEngineText')) {
      $('statusEngineText').textContent = activeProv ? `${activeProv.name} · ${activeProv.model}` : '未配置 API 模型';
    }

    $('app').classList.toggle('sidebar-collapsed', !state.sidebarOpen);
    $('app').classList.toggle('inspector-collapsed', !state.inspectorOpen);
  }

  function renderWorkspaces() {
    const rec = state.config.recent_workspaces || [];
    const recWrap = $('recentWorkspacesWrap');
    const recSel = $('recentSelect');
    if (rec.length > 0) {
      recWrap.classList.remove('hidden');
      recSel.innerHTML = '<option value="">最近打开的工作区…</option>';
      for (const p of rec) {
        const opt = document.createElement('option');
        opt.value = p;
        const short = p.split(/[/\\]/).filter(Boolean).slice(-2).join('/');
        opt.textContent = short || p;
        recSel.appendChild(opt);
      }
    } else {
      recWrap.classList.add('hidden');
    }

    const list = $('workspaceList');
    list.innerHTML = '';
    if (state.workspaces.length === 0) {
      list.innerHTML = '<div class="ws-empty-note">暂未打开 SWF 文件或游戏目录</div>';
      $('wsQuickBrowser').classList.add('hidden');
      return;
    }

    for (const ws of state.workspaces) {
      const ov = ws.overview || {};
      const movies = ov.movies || [];
      const firstMovie = movies[0];
      const title = firstMovie ? firstMovie.alias : `Workspace #${ws.workspace_id}`;
      const vm = firstMovie ? String(firstMovie.vm || '').toUpperCase() : 'SWF';
      const isActive = ws.workspace_id === state.activeWorkspaceId;

      const card = document.createElement('div');
      card.className = `ws-card ${isActive ? 'active' : ''}`;
      card.innerHTML = `
        <div class="ws-card-top">
          <div class="ws-title-wrap">
            <span class="ws-active-dot" aria-hidden="true"></span>
            <span class="ws-name" title="${escapeHtml(ws.root_path || title)}">${escapeHtml(title)}</span>
          </div>
          <div class="ws-badges">
            <span class="mono-tag">${escapeHtml(vm)}</span>
            <span class="mono-tag">r${ws.head_revision}</span>
          </div>
        </div>
        <div class="ws-meta">
          ${ov.movie_count || 0} 影片 · ${ov.total_symbols || 0} 符号 · ${(ov.total_as3_classes || 0) + (ov.total_as2_units || 0)} 单元
        </div>
        <div class="ws-actions">
          <button class="btn-stage btn-ghost" data-act="render" type="button">渲染</button>
          <button class="btn-stage btn-ghost" data-act="verify" type="button">校验</button>
          <button class="btn-stage btn-ghost" data-act="save" type="button">保存</button>
          <button class="btn-stage btn-ghost ws-close-btn" data-act="close" type="button" title="关闭工作区" aria-label="关闭工作区">${icon('close', 'ic ic-xs')}</button>
        </div>
      `;
      card.addEventListener('click', (e) => {
        const actBtn = e.target.closest('button[data-act]');
        if (actBtn) {
          e.stopPropagation();
          handleWorkspaceAction(ws.workspace_id, actBtn.dataset.act);
          return;
        }
        state.activeWorkspaceId = ws.workspace_id;
        renderChrome();
        renderWorkspaces();
        renderComposerMeta();
        renderCliPromptPanel();
        loadCodeUnits();
        if (getActiveSession()?.messages?.length === 0) renderChat();
      });
      list.appendChild(card);
    }

    $('wsQuickBrowser').classList.remove('hidden');
    renderCodeUnits();
  }

  async function loadCodeUnits() {
    if (!state.activeWorkspaceId) {
      state.codeUnits = [];
      renderCodeUnits();
      return;
    }
    try {
      const res = await api('POST', '/api/tool', {
        tool: 'code_list_units',
        arguments: { workspace_id: state.activeWorkspaceId, limit: 120 },
      });
      state.codeUnits = res.result?.units || [];
      renderCodeUnits();
    } catch {
      state.codeUnits = [];
      renderCodeUnits();
    }
  }

  function renderCodeUnits() {
    const q = ($('unitFilterInput').value || '').trim().toLowerCase();
    const list = $('unitList');
    list.innerHTML = '';
    const filtered = state.codeUnits.filter((u) => {
      const text = `${u.uri || ''} ${u.name || ''}`.toLowerCase();
      return !q || text.includes(q);
    });
    if (filtered.length === 0) {
      list.innerHTML = '<div class="ws-empty-note">无匹配代码单元</div>';
      return;
    }
    for (const u of filtered.slice(0, 80)) {
      const uri = u.uri || '';
      const label = uri.replace(/^swf:\/\/[^/]+\/(as3|as2)\//, '');
      const row = document.createElement('div');
      row.className = 'unit-item';
      row.innerHTML = `
        <span class="unit-left">${icon('file-code', 'ic')}<span class="unit-name" title="${escapeHtml(uri)}">${escapeHtml(label)}</span></span>
        <button class="unit-mention" type="button" title="插入 URI 到输入框">@</button>
      `;
      row.addEventListener('click', (e) => {
        if (e.target.closest('.unit-mention')) {
          e.stopPropagation();
          insertIntoComposer(uri);
          return;
        }
        inspectCodeUri(uri);
      });
      list.appendChild(row);
    }
  }

  function renderSessions() {
    const list = $('sessionList');
    list.innerHTML = '';
    for (const s of state.sessions) {
      const item = document.createElement('div');
      item.className = `session-item ${s.id === state.activeSessionId ? 'active' : ''}`;
      item.innerHTML = `
        <span class="session-title">${escapeHtml(s.title || '新对话')}</span>
        <button class="session-del" type="button" title="删除会话" aria-label="删除会话">${icon('close', 'ic ic-xs')}</button>
      `;
      item.addEventListener('click', async (e) => {
        if (e.target.closest('.session-del')) {
          e.stopPropagation();
          await deleteSession(s.id);
          return;
        }
        state.activeSessionId = s.id;
        renderSessions();
        renderChat();
      });
      list.appendChild(item);
    }
  }

  function getActiveSession() {
    return state.sessions.find((s) => s.id === state.activeSessionId) || state.sessions[0] || null;
  }

  function renderChat() {
    const sess = getActiveSession();
    const msgs = sess ? [...(sess.messages || [])] : [];
    if (state.streamingMsg && state.streamingMsg.session_id === sess?.id) {
      msgs.push(state.streamingMsg);
    }

    const emptyEl = $('chatEmptyState');
    const listEl = $('chatMessages');
    listEl.innerHTML = '';

    if (msgs.length === 0) {
      emptyEl.classList.remove('hidden');
      renderStageEmpty(emptyEl);
      return;
    }

    stopStageAnim();
    emptyEl.classList.add('hidden');
    for (let idx = 0; idx < msgs.length; idx++) {
      listEl.appendChild(createMessageNode(msgs[idx], idx));
    }
    scrollChatToBottom();
  }

  function renderStageEmpty(container) {
    const ws = getActiveWorkspace();
    const m = ws?.overview?.movies?.[0];
    const hasApi = state.config.providers.length > 0;

    if (!ws) {
      container.innerHTML = `
        <div class="stage-canvas">
          <span class="stage-corner-l">舞台 · SWF WORKSPACE</span>
          <span class="stage-corner-r">24 fps</span>
          <div class="stage-specimen-card" id="stageSpecimenCard" title="点击选择 .swf 文件">
            <canvas id="stageCanvas" aria-label="Afdec Stage 动画演示"></canvas>
          </div>
          <div class="stage-invite">
            <h2>拖入 .swf 文件或游戏目录</h2>
            <p>纯 Rust 零涟漪语义引擎，内置 BYOK 对话或实时共享给本地 AI CLI</p>
          </div>
          <div class="stage-cta-row">
            <button id="btnStageChoose" class="btn-stage btn-ink btn-big" type="button">
              ${icon('open', 'ic')}
              <span>选择文件…</span>
            </button>
          </div>
          <div class="stage-links">
            <button class="btn-link" id="btnStageFolder" type="button">打开目录</button>
            <span class="dot-sep">·</span>
            <button class="btn-link" id="btnStageNew" type="button">新建空白 SWF</button>
            <span class="dot-sep">·</span>
            <button class="btn-link" id="btnStageApi" type="button">${hasApi ? '管理 API Key' : '配置 API Key'}</button>
            <span class="dot-sep">·</span>
            <button class="btn-link" id="btnStageCopyCli" type="button">一键复制 CLI 接入提示词</button>
          </div>
        </div>
      `;
      container.querySelector('#stageSpecimenCard')?.addEventListener('click', pickAndOpenFile);
      container.querySelector('#btnStageChoose')?.addEventListener('click', pickAndOpenFile);
      container.querySelector('#btnStageFolder')?.addEventListener('click', pickAndOpenFolder);
      container.querySelector('#btnStageNew')?.addEventListener('click', () => showModalDialog($('createSwfModal')));
      container.querySelector('#btnStageApi')?.addEventListener('click', () => openHub('api'));
      container.querySelector('#btnStageCopyCli')?.addEventListener('click', () => {
        copyText(buildCliConnectPrompt('live'), '已复制接入提示词，直接粘贴发送给你的 CLI 即可');
      });
    } else {
      const alias = m?.alias || `Workspace #${ws.workspace_id}`;
      const vm = m ? String(m.vm || 'SWF').toUpperCase() : 'SWF';
      const dims = m?.stage_size_px ? `${Math.round(m.stage_size_px.w)}×${Math.round(m.stage_size_px.h)}` : '';
      const fps = m?.fps ? `${Math.round(m.fps)} fps` : '24 fps';
      const prompts = [
        '总览当前打开的 SWF 结构、核心类和保护信号',
        '渲染舞台第 1 帧并开启 debug_overlay 标注组件',
        '执行完整静态校验并报告问题',
        '列出最核心的 20 个代码单元并简要说明用途',
      ];
      container.innerHTML = `
        <div class="stage-canvas">
          <span class="stage-corner-l">${escapeHtml(alias)} · ${escapeHtml(vm)} · r${ws.head_revision}</span>
          <span class="stage-corner-r">${escapeHtml(dims ? `${dims} · ${fps}` : fps)}</span>
          <div class="stage-specimen-card" id="stageSpecimenCard" title="点击渲染当前舞台">
            <canvas id="stageCanvas" aria-label="Afdec Stage 动画演示"></canvas>
          </div>
          <div class="stage-invite">
            <h2>${escapeHtml(alias)} 已就绪</h2>
            <p>${ws.overview?.movie_count || 0} 影片 · ${ws.overview?.total_symbols || 0} 符号 · ${(ws.overview?.total_as3_classes || 0) + (ws.overview?.total_as2_units || 0)} 代码单元 — 直接在下方描述需要分析或修改的内容。</p>
          </div>
          <div class="stage-prompt-grid">
            ${prompts.map((p) => `<button class="stage-prompt-pill" type="button">${escapeHtml(p)}</button>`).join('')}
          </div>
          <div class="stage-links">
            <button class="btn-link" id="btnStageRender" type="button">立即渲染舞台</button>
            <span class="dot-sep">·</span>
            <button class="btn-link" id="btnStageVerify" type="button">运行静态校验</button>
            <span class="dot-sep">·</span>
            <button class="btn-link" id="btnStageCopyCli" type="button">复制 CLI 接入提示词</button>
          </div>
        </div>
      `;
      container.querySelector('#stageSpecimenCard')?.addEventListener('click', () => handleWorkspaceAction(ws.workspace_id, 'render'));
      container.querySelector('#btnStageRender')?.addEventListener('click', () => handleWorkspaceAction(ws.workspace_id, 'render'));
      container.querySelector('#btnStageVerify')?.addEventListener('click', () => handleWorkspaceAction(ws.workspace_id, 'verify'));
      container.querySelector('#btnStageCopyCli')?.addEventListener('click', () => {
        copyText(buildCliConnectPrompt('live'), '已复制接入提示词，直接粘贴发送给你的 CLI 即可');
      });
      container.querySelectorAll('.stage-prompt-pill').forEach((btn) => {
        btn.addEventListener('click', () => {
          $('chatInput').value = btn.textContent;
          updateSendButton();
          sendMessage();
        });
      });
    }

    const canvas = container.querySelector('#stageCanvas');
    if (canvas) startStageAnim(canvas);
  }

  // ==================== Flash Timeline RunCard & Transcript Node Builder ====================

  function buildRunBlockNode(m, runKey) {
    const steps = m.tool_steps || [];
    const hasThinking = Boolean(m.thinking && m.thinking.trim());
    const isLive = Boolean(m.streaming);
    if (!isLive && steps.length === 0 && !hasThinking) return null;

    const wrap = document.createElement('div');
    const isExpanded = isLive || state.expandedRuns.has(runKey);
    wrap.className = `run-block ${isExpanded ? 'expanded' : ''}`;

    const totalMs = steps.reduce((acc, s) => acc + (Number(s.duration_ms) || 0), 0);
    const kinds = new Set(steps.map((s) => toolKeyframeKind(s.name)));
    const orderedKinds = ['hollow', 'filled', 'diamond'].filter((k) => kinds.has(k));

    // When completed, render FlashAIMaster's folded 32px summary chip above the toggleable card
    if (!isLive) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'run-chip';
      const label = steps.length > 0 ? `已执行 ${steps.length} 步` : '思考过程';
      const sumParts = [];
      if (steps.length > 0) sumParts.push(`${totalMs}ms`);
      const errCount = steps.filter((s) => !s.ok).length;
      if (errCount > 0) sumParts.push(`${errCount} 错误`);
      else if (steps.length > 0 && kinds.has('diamond')) sumParts.push('已写入修改');
      else if (steps.length > 0) sumParts.push('只读检视');
      if (m.engine_label) sumParts.push(m.engine_label);

      chip.innerHTML = `
        ${orderedKinds.length > 0 ? `<span class="run-chip-marks">${orderedKinds.map(keyframeHtml).join('')}</span>` : keyframeHtml('tick')}
        <span class="run-chip-label">${escapeHtml(label)}</span>
        <span class="run-chip-sum">${icon('engine', 'ic ic-xs')}<span>${escapeHtml(sumParts.join(' · '))}</span></span>
        <span class="run-chip-chev">${icon('chevron-right', 'ic ic-xs')}</span>
      `;
      chip.addEventListener('click', () => {
        if (state.expandedRuns.has(runKey)) state.expandedRuns.delete(runKey);
        else state.expandedRuns.add(runKey);
        const nowOpen = state.expandedRuns.has(runKey);
        wrap.classList.toggle('expanded', nowOpen);
        card.classList.toggle('hidden', !nowOpen);
      });
      wrap.appendChild(chip);
    }

    const card = document.createElement('div');
    card.className = `run-card ${isLive ? 'is-live' : ''} ${isExpanded ? '' : 'hidden'}`;

    if (isLive) {
      const elapsedSec = state.runStartMs ? Math.max(0, Math.floor((Date.now() - state.runStartMs) / 1000)) : 0;
      const head = document.createElement('div');
      head.className = 'run-card-header';
      head.innerHTML = `
        <div class="run-card-head-l">
          <span class="live-pulse" aria-hidden="true"></span>
          <span class="run-card-title">${escapeHtml(m.status || '正在处理…')}</span>
          ${steps.length > 0 ? `<span class="run-card-steps-count">${steps.length} 步</span>` : ''}
        </div>
        <span class="run-card-timer" data-live-timer="1">${elapsedSec}s</span>
      `;
      card.appendChild(head);
    }

    const ruler = document.createElement('div');
    ruler.className = 'run-ruler';
    ruler.setAttribute('aria-hidden', 'true');
    card.appendChild(ruler);

    const entries = document.createElement('div');
    entries.className = 'run-entries';

    if (hasThinking) {
      const th = document.createElement('details');
      th.className = 'run-step';
      th.innerHTML = `
        <summary>
          <span class="run-step-rail">${keyframeHtml('tick')}</span>
          <span class="run-step-name">thinking</span>
          <span class="run-step-detail">${escapeHtml(m.thinking.replace(/\s+/g, ' ').slice(0, 96))}</span>
        </summary>
        <div class="run-step-body"><pre>${escapeHtml(m.thinking)}</pre></div>
      `;
      entries.appendChild(th);
    }

    for (const step of steps) {
      const kf = step.running ? 'playhead' : toolKeyframeKind(step.name);
      const isMut = kf === 'diamond' || kf === 'filled';
      const det = document.createElement('details');
      det.className = `run-step ${step.running ? 'is-running' : ''} ${isMut ? 'is-mutating' : ''}`;
      const detail = summarizeToolArgs(step.arguments);
      const durText = step.running ? '运行中…' : (step.ok ? `${step.duration_ms}ms` : '失败');
      const durCls = step.running ? '' : (step.ok ? 'is-ok' : 'is-err');

      det.innerHTML = `
        <summary>
          <span class="run-step-rail">${keyframeHtml(kf)}</span>
          <span class="run-step-name">${escapeHtml(step.name)}</span>
          <span class="run-step-detail">${escapeHtml(detail)}</span>
          <span class="run-step-dur ${durCls}">${escapeHtml(durText)}</span>
        </summary>
        <div class="run-step-body">
          <div class="caption-label">参数</div>
          <pre>${escapeHtml(JSON.stringify(step.arguments ?? {}, null, 2))}</pre>
          ${step.error ? `<div class="run-step-err">错误：${escapeHtml(step.error)}</div>` : ''}
          ${step.result_preview ? `<div class="caption-label">返回摘要</div><pre>${escapeHtml(step.result_preview)}</pre>` : ''}
        </div>
      `;
      entries.appendChild(det);
    }

    if (isLive && !steps.some((s) => s.running)) {
      const tail = document.createElement('div');
      tail.className = 'run-tail-row';
      tail.innerHTML = `<span class="run-step-rail">${keyframeHtml('playhead')}</span><span>正在思考…</span>`;
      entries.appendChild(tail);
    }

    card.appendChild(entries);
    wrap.appendChild(card);
    return wrap;
  }

  function createMessageNode(m, idx) {
    const row = document.createElement('div');
    row.className = `msg-row ${m.role}`;

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';

    if (m.role === 'user') {
      bubble.textContent = m.content || '';
    } else {
      const runKey = m.id || `msg_${idx}`;
      const runBlock = buildRunBlockNode(m, runKey);
      if (runBlock) bubble.appendChild(runBlock);

      // Inline render images from visual_render / visual_diff
      const renderSteps = (m.tool_steps || []).filter((s) => s.image_png_base64);
      if (renderSteps.length > 0) {
        const rendersWrap = document.createElement('div');
        rendersWrap.className = 'inline-renders';
        for (const step of renderSteps) {
          const imgWrap = document.createElement('div');
          imgWrap.className = 'inline-render-wrap';
          const img = document.createElement('img');
          img.className = 'inline-render-img';
          img.src = `data:image/png;base64,${step.image_png_base64}`;
          img.alt = step.name;
          img.addEventListener('click', () => openLightbox(img.src, `${step.name} (${step.duration_ms}ms)`));
          imgWrap.appendChild(img);
          rendersWrap.appendChild(imgWrap);
        }
        bubble.appendChild(rendersWrap);
      }

      if (m.content) {
        const md = document.createElement('div');
        md.className = 'md-body';
        md.innerHTML = renderMarkdown(m.content);
        md.querySelectorAll('.copy-code-btn').forEach((btn) => {
          btn.addEventListener('click', () => copyText(btn.dataset.code || '', '已复制代码块'));
        });
        bubble.appendChild(md);
      }
    }

    row.appendChild(bubble);
    return row;
  }

  function scrollChatToBottom() {
    const el = $('chatScroll');
    if (el) el.scrollTop = el.scrollHeight;
  }

  function updateSendButton() {
    const btn = $('btnSend');
    const iconUse = $('sendBtnIcon')?.querySelector('use');
    if (!btn) return;
    if (state.running) {
      btn.disabled = false;
      btn.classList.add('is-stop');
      btn.title = '停止';
      btn.setAttribute('aria-label', '停止');
      if (iconUse) iconUse.setAttribute('href', '#ic-stop');
    } else {
      const hasText = Boolean(($('chatInput')?.value || '').trim());
      btn.disabled = !hasText;
      btn.classList.remove('is-stop');
      btn.title = '发送';
      btn.setAttribute('aria-label', '发送');
      if (iconUse) iconUse.setAttribute('href', '#ic-send');
    }
  }

  function renderComposerMeta() {
    const ws = getActiveWorkspace();
    const wsLabel = $('wsChipLabel');
    const sbWs = $('statusWsText');
    if (ws) {
      const m = ws.overview?.movies?.[0];
      const alias = m?.alias || `#${ws.workspace_id}`;
      const vm = m ? String(m.vm || '').toUpperCase() : 'SWF';
      if (wsLabel) wsLabel.textContent = `${alias} · r${ws.head_revision}`;
      if (sbWs) sbWs.textContent = `${alias} (${vm} · r${ws.head_revision})`;
    } else {
      if (wsLabel) wsLabel.textContent = '未打开 SWF';
      if (sbWs) sbWs.textContent = '未打开工作区';
    }

    const p = state.config.providers.find((x) => x.id === state.config.active_provider_id);
    const modelChip = $('modelChipBtn');
    const modelLbl = $('modelChipLabel');
    if (p) {
      modelLbl.textContent = p.model || p.name;
      modelChip.classList.toggle('is-alert', !p.effective_key_ready);
      modelChip.title = `${p.name} · ${p.model}`;
    } else {
      modelLbl.textContent = '配置模型';
      modelChip.classList.add('is-alert');
      modelChip.title = '尚未配置 API Key，点击前往设置';
    }

    // Quick prompts toggle chip
    const qpChip = $('quickPromptsChip');
    qpChip?.classList.toggle('is-on', state.quickPromptsOpen);
    qpChip?.setAttribute('aria-pressed', String(state.quickPromptsOpen));

    const chips = $('quickChips');
    chips.innerHTML = '';
    const prompts = ws
      ? [
          '总览当前打开的 SWF 结构、核心类和保护信号',
          '渲染舞台第 1 帧并开启 debug_overlay 标注组件',
          '执行完整静态校验并报告问题',
          '列出最核心的 20 个代码单元并简要说明用途',
        ]
      : [
          '请介绍 Afdec 能帮我做哪些 Flash SWF 分析与修改？',
        ];
    for (const text of prompts) {
      const b = document.createElement('button');
      b.className = 'quick-chip';
      b.type = 'button';
      b.textContent = text;
      b.addEventListener('click', () => {
        $('chatInput').value = text;
        updateSendButton();
        sendMessage();
      });
      chips.appendChild(b);
    }
    chips.classList.toggle('hidden', !state.quickPromptsOpen);

    updateSendButton();
  }

  function renderActivity() {
    const badge = $('activityBadge');
    if (state.unreadActivity > 0) {
      badge.textContent = String(state.unreadActivity);
      badge.classList.remove('hidden');
    } else {
      badge.classList.add('hidden');
    }

    const list = $('activityList');
    list.innerHTML = '';
    if (state.activity.length === 0) {
      list.innerHTML = '<div class="preview-placeholder">暂无引擎调用记录。内置对话或外部 CLI 调用工具后将实时显示在这里。</div>';
      return;
    }
    for (const item of state.activity) {
      const div = document.createElement('div');
      div.className = 'activity-item';
      const kf = toolKeyframeKind(item.tool);
      const srcPill = item.source === 'mcp_client'
        ? '<span class="status-pill pill-ok">CLI</span>'
        : '<span class="mono-tag">Studio</span>';
      const okPill = item.ok
        ? `<span class="status-pill pill-ok">${item.duration_ms}ms</span>`
        : '<span class="status-pill pill-err">ERR</span>';
      div.innerHTML = `
        <div class="activity-top">
          <span class="activity-title">${keyframeHtml(kf)}<span class="activity-tool">${escapeHtml(item.tool)}</span></span>
          <div class="activity-badges">${srcPill}${okPill}</div>
        </div>
        <div class="activity-args">${escapeHtml(summarizeToolArgs(item.arguments) || JSON.stringify(item.arguments || {}))}</div>
      `;
      if (item.image_png_base64) {
        const img = document.createElement('img');
        img.src = `data:image/png;base64,${item.image_png_base64}`;
        img.style.maxWidth = '100%';
        img.style.maxHeight = '140px';
        img.style.marginTop = '7px';
        img.style.borderRadius = '6px';
        img.style.cursor = 'zoom-in';
        img.style.display = 'block';
        img.addEventListener('click', () => openLightbox(img.src, item.tool));
        div.appendChild(img);
      }
      list.appendChild(div);
    }
  }

  function showPreviewImage(b64, metaText) {
    const img = document.createElement('img');
    img.src = `data:image/png;base64,${b64}`;
    img.alt = metaText || 'SWF Render';
    img.addEventListener('click', () => openLightbox(img.src, metaText));
    const wrap = $('previewCanvasWrap');
    wrap.innerHTML = '';
    wrap.appendChild(img);
    $('previewMeta').textContent = metaText || '';
  }

  // ==================== Workspace Operations ====================

  async function pickAndOpenFile() {
    try {
      const res = await api('POST', '/api/picker', { kind: 'file' });
      if (res.path) await openWorkspacePath(res.path);
    } catch (e) { toast(e.message, 'err'); }
  }

  async function pickAndOpenFolder() {
    try {
      const res = await api('POST', '/api/picker', { kind: 'folder' });
      if (res.path) await openWorkspacePath(res.path);
    } catch (e) { toast(e.message, 'err'); }
  }

  async function openWorkspacePath(path) {
    const trimmed = (path || '').trim();
    if (!trimmed) return;
    $('dropOverlay')?.classList.add('hidden');
    try {
      toast('正在挂载并索引 SWF…');
      const res = await api('POST', '/api/workspaces/open', { path: trimmed });
      state.workspaces = res.workspaces || [];
      state.config = res.config || state.config;
      state.activeWorkspaceId = res.workspace_id;
      $('manualPathInput').value = '';
      renderAll();
      await loadCodeUnits();
      toast('SWF 工作区已打开', 'ok');
    } catch (e) {
      toast(`打开失败：${e.message}`, 'err');
    }
  }
  window.afdecOpenPath = openWorkspacePath;

  async function handleWorkspaceAction(wsId, action) {
    state.activeWorkspaceId = wsId;
    if (action === 'render') {
      state.inspectorOpen = true;
      switchInspectorTab('preview');
      renderChrome();
      await renderVisualPreview();
    } else if (action === 'verify') {
      try {
        toast('正在执行静态校验…');
        const res = await api('POST', '/api/tool', {
          tool: 'code_verify',
          arguments: { workspace_id: wsId, target: 'all_movies' },
        });
        const report = res.result || {};
        showCodeInspector(
          `verify://workspace/${wsId} (${report.ok ? 'PASS' : 'FAILED'})`,
          JSON.stringify(report, null, 2)
        );
        toast(report.ok ? `校验通过（${report.checked_units || 0} 单元）` : '静态校验发现错误，已展示详情', report.ok ? 'ok' : 'err');
      } catch (e) {
        toast(`校验失败：${e.message}`, 'err');
      }
    } else if (action === 'save') {
      try {
        const ws = state.workspaces.find((w) => w.workspace_id === wsId);
        const defaultName = (ws?.overview?.movies?.[0]?.alias || 'output') + '.mod.swf';
        const picked = await api('POST', '/api/picker', { kind: 'save', default_name: defaultName });
        if (!picked.path) return;
        const res = await api('POST', '/api/tool', {
          tool: 'workspace_save',
          arguments: { workspace_id: wsId, out_path: picked.path },
        });
        toast(`已保存至 ${res.result?.out_path || picked.path}`, 'ok');
      } catch (e) {
        toast(`保存失败：${e.message}`, 'err');
      }
    } else if (action === 'close') {
      try {
        const res = await api('POST', '/api/workspaces/close', { workspace_id: wsId });
        state.workspaces = res.workspaces || [];
        state.activeWorkspaceId = state.workspaces[0]?.workspace_id ?? null;
        renderAll();
        if (state.activeWorkspaceId) loadCodeUnits();
        toast('工作区已关闭');
      } catch (e) {
        toast(`关闭失败：${e.message}`, 'err');
      }
    }
  }

  async function renderVisualPreview() {
    if (!state.activeWorkspaceId) {
      toast('请先打开一个 SWF 工作区', 'err');
      return;
    }
    const ws = getActiveWorkspace();
    const alias = ws?.overview?.movies?.[0]?.alias || 'main';
    const rawTarget = ($('renderTargetInput').value || 'stage').trim();
    const frame = Math.max(1, Number($('renderFrameInput').value) || 1);
    const scale = Number($('renderScaleSelect').value) || 1;
    const overlay = $('renderOverlayCheck').checked;

    const target = rawTarget.toLowerCase() === 'stage'
      ? { kind: 'stage', movie: alias, frame }
      : { kind: 'symbol', uri: rawTarget.startsWith('swf://') ? rawTarget : `swf://${alias}/symbol/${rawTarget}`, frame };

    $('previewCanvasWrap').innerHTML = '<div class="preview-placeholder">正在无头光栅化渲染…</div>';
    try {
      const res = await api('POST', '/api/tool', {
        tool: 'visual_render',
        arguments: {
          workspace_id: state.activeWorkspaceId,
          target,
          scale,
          debug_overlay: overlay ? { show_bounds: true, show_labels: true, show_origin_crosshair: true } : null,
        },
      });
      const b64 = res.image_png_base64 || res.result?.png_base64;
      if (!b64) throw new Error('引擎未返回 PNG 图像');
      const r = res.result || {};
      showPreviewImage(b64, `${r.width_px || '?'}×${r.height_px || '?'} px · ${r.child_boxes?.length ?? 0} 组件 · ${res.duration_ms}ms`);
    } catch (e) {
      $('previewCanvasWrap').innerHTML = `<div class="preview-placeholder" style="color:var(--err)">渲染失败：${escapeHtml(e.message)}</div>`;
    }
  }

  async function inspectCodeUri(uri) {
    if (!state.activeWorkspaceId) return;
    state.inspectorOpen = true;
    switchInspectorTab('code');
    renderChrome();
    $('codeUriTitle').textContent = uri;
    $('codeContentPre').textContent = '正在反编译读取…';
    try {
      const res = await api('POST', '/api/tool', {
        tool: 'code_read',
        arguments: { workspace_id: state.activeWorkspaceId, uri },
      });
      showCodeInspector(uri, res.result?.source || JSON.stringify(res.result, null, 2));
    } catch (e) {
      showCodeInspector(uri, `读取失败：${e.message}`);
    }
  }

  function showCodeInspector(title, text) {
    state.inspectorOpen = true;
    switchInspectorTab('code');
    renderChrome();
    state.activeCodeUri = title;
    state.activeCodeText = text;
    $('codeUriTitle').textContent = title;
    $('codeContentPre').textContent = text;
    $('btnInsertUri').classList.toggle('hidden', !title.startsWith('swf://'));
    $('btnCopyCode').classList.remove('hidden');
  }

  function switchInspectorTab(tab) {
    state.inspectorTab = tab;
    if (tab === 'activity') state.unreadActivity = 0;
    document.querySelectorAll('.inspector-segmented .seg-opt').forEach((b) => {
      const on = b.dataset.tab === tab;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', String(on));
    });
    $('tabPreview').classList.toggle('active', tab === 'preview');
    $('tabCode').classList.toggle('active', tab === 'code');
    $('tabActivity').classList.toggle('active', tab === 'activity');
    renderActivity();
    renderChrome();
  }

  function insertIntoComposer(text) {
    const ta = $('chatInput');
    const sep = ta.value && !ta.value.endsWith(' ') ? ' ' : '';
    ta.value = `${ta.value}${sep}${text} `;
    ta.focus();
    autoResizeTextarea();
    updateSendButton();
  }

  function openLightbox(src, caption) {
    $('lightboxImg').src = src;
    $('lightboxCaption').textContent = caption || '';
    showModalDialog($('lightbox'));
  }

  // ==================== Chat & Streaming ====================

  async function createNewSession() {
    try {
      const res = await api('POST', '/api/sessions', { title: '新对话' });
      state.sessions = res.sessions || [];
      state.activeSessionId = res.session?.id || state.sessions[0]?.id;
      renderSessions();
      renderChat();
    } catch (e) {
      toast(`新建对话失败：${e.message}`, 'err');
    }
  }

  async function deleteSession(id) {
    try {
      const res = await api('DELETE', `/api/sessions/${encodeURIComponent(id)}`);
      state.sessions = res.sessions || [];
      if (state.activeSessionId === id) {
        state.activeSessionId = state.sessions[0]?.id ?? null;
      }
      renderSessions();
      renderChat();
    } catch (e) {
      toast(`删除失败：${e.message}`, 'err');
    }
  }

  function startLiveTimer() {
    stopLiveTimer();
    state.runStartMs = Date.now();
    state.liveTimerId = setInterval(() => {
      const sec = Math.max(0, Math.floor((Date.now() - state.runStartMs) / 1000));
      document.querySelectorAll('[data-live-timer="1"]').forEach((el) => {
        el.textContent = `${sec}s`;
      });
    }, 300);
  }

  function stopLiveTimer() {
    if (state.liveTimerId) {
      clearInterval(state.liveTimerId);
      state.liveTimerId = null;
    }
  }

  async function sendMessage() {
    if (state.running) return;
    const input = $('chatInput');
    const text = input.value.trim();
    if (!text) return;

    if (!state.config.active_provider_id) {
      toast('请先配置 API Key（或点击右上角复制提示词链接自己的 CLI）', 'err');
      openHub('api');
      return;
    }

    let sess = getActiveSession();
    if (!sess) {
      await createNewSession();
      sess = getActiveSession();
    }

    input.value = '';
    autoResizeTextarea();

    sess.messages.push({
      id: `local_${Date.now()}`,
      role: 'user',
      content: text,
      tool_steps: [],
      timestamp_ms: Date.now(),
    });
    if (sess.messages.length === 1) {
      sess.title = text.slice(0, 28);
      renderSessions();
    }

    state.running = true;
    state.activeRunId = null;
    state.activeAbort = new AbortController();
    state.streamingMsg = {
      id: `stream_${Date.now()}`,
      session_id: sess.id,
      role: 'assistant',
      engine_label: 'API Agent',
      content: '',
      thinking: '',
      status: '正在连接模型…',
      tool_steps: [],
      streaming: true,
    };
    startLiveTimer();
    renderComposerMeta();
    renderChat();

    try {
      const headers = { 'Content-Type': 'application/json', Accept: 'text/event-stream' };
      if (authToken) headers['X-Afdec-Token'] = authToken;

      const resp = await fetch('/api/chat/send', {
        method: 'POST',
        headers,
        signal: state.activeAbort.signal,
        body: JSON.stringify({
          session_id: sess.id,
          message: text,
          provider_id: state.config.active_provider_id,
          active_workspace_id: state.activeWorkspaceId,
        }),
      });

      if (!resp.ok) {
        const errText = await resp.text();
        let errObj = {};
        try { errObj = JSON.parse(errText); } catch {}
        throw new Error(errObj.error || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let sep;
        while ((sep = buf.indexOf('\n\n')) !== -1) {
          const block = buf.slice(0, sep);
          buf = buf.slice(sep + 2);
          for (const line of block.split('\n')) {
            if (line.startsWith('data:')) {
              const payload = line.slice(5).trim();
              if (!payload) continue;
              try {
                handleAgentEvent(JSON.parse(payload), sess);
              } catch {}
            }
          }
        }
      }
    } catch (e) {
      if (e.name !== 'AbortError') {
        toast(`执行出错：${e.message}`, 'err');
        if (state.streamingMsg) {
          state.streamingMsg.content += `\n\n> **错误**：${e.message}`;
          state.streamingMsg.status = null;
          state.streamingMsg.streaming = false;
          sess.messages.push({ ...state.streamingMsg });
        }
      }
    } finally {
      stopLiveTimer();
      state.running = false;
      state.activeRunId = null;
      state.activeAbort = null;
      state.streamingMsg = null;
      renderComposerMeta();
      renderChat();
    }
  }

  function handleAgentEvent(ev, sess) {
    const sm = state.streamingMsg;
    if (!sm) return;

    switch (ev.type) {
      case 'run_started':
        state.activeRunId = ev.run_id;
        sm.engine_label = ev.engine_label;
        sm.status = '正在思考…';
        renderChat();
        break;
      case 'status':
        sm.status = ev.text;
        renderChat();
        break;
      case 'thinking_delta':
        sm.status = '正在推理…';
        sm.thinking += ev.delta || '';
        renderChat();
        break;
      case 'text_delta':
        sm.status = '正在回复…';
        sm.content += ev.delta || '';
        renderChat();
        break;
      case 'tool_start':
        sm.status = `执行 ${ev.name}…`;
        sm.tool_steps.push({
          call_id: ev.call_id,
          name: ev.name,
          arguments: ev.arguments,
          running: true,
          ok: true,
          duration_ms: 0,
          result_preview: '',
        });
        renderChat();
        break;
      case 'tool_done': {
        sm.status = '正在处理…';
        const existing = sm.tool_steps.find((s) => s.call_id === ev.call_id);
        const updated = {
          call_id: ev.call_id,
          name: ev.name,
          arguments: existing ? existing.arguments : {},
          running: false,
          ok: ev.ok,
          duration_ms: ev.duration_ms,
          result_preview: ev.result_preview || '',
          error: ev.error || null,
          image_png_base64: ev.image_png_base64 || null,
        };
        if (existing) Object.assign(existing, updated);
        else sm.tool_steps.push(updated);
        renderChat();
        break;
      }
      case 'run_completed':
        if (ev.session_title) sess.title = ev.session_title;
        if (ev.message) sess.messages.push(ev.message);
        state.streamingMsg = null;
        renderSessions();
        renderChat();
        break;
      case 'run_error':
        toast(ev.error || '执行失败', 'err');
        sm.content += (sm.content ? '\n\n' : '') + `> **执行失败**：${ev.error}`;
        sm.status = null;
        sm.streaming = false;
        sess.messages.push({ ...sm });
        state.streamingMsg = null;
        renderChat();
        break;
    }
  }

  async function stopRunning() {
    if (state.activeRunId) {
      api('POST', '/api/chat/cancel', { run_id: state.activeRunId }).catch(() => {});
    }
    if (state.activeAbort) {
      state.activeAbort.abort();
    }
    toast('已停止当前任务');
  }

  // ==================== Settings Dialog (FlashAIMaster SettingsDialog) ====================

  function openHub(tab = 'api') {
    closePopovers();
    switchHubTab(tab);
    renderHubProviders();
    renderCliPromptPanel();
    syncLookControls();
    $('cfgGlobalProxy').value = state.config.global_proxy_url || '';
    $('cfgMaxTurns').value = String(state.config.max_tool_turns || 18);
    showModalDialog($('hubModal'));
  }

  function closeHub() {
    closeModalDialog($('hubModal'));
  }

  function switchHubTab(tab) {
    const key = SETTINGS_PAGE_META[tab] ? tab : 'api';
    document.querySelectorAll('.settings-nav-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.hubTab === key);
    });
    $('hubPanelApi').classList.toggle('active', key === 'api');
    $('hubPanelCli').classList.toggle('active', key === 'cli');
    $('hubPanelLook').classList.toggle('active', key === 'look');
    $('hubPanelGeneral').classList.toggle('active', key === 'general');

    const meta = SETTINGS_PAGE_META[key];
    $('hubPageTitle').textContent = meta.title;
    $('hubPageSub').textContent = meta.sub;
    if (key === 'cli') renderCliPromptPanel();
    if (key === 'look') syncLookControls();
  }

  function renderHubProviders() {
    const list = $('providerList');
    list.innerHTML = '';

    const envWrap = $('envKeyChips');
    envWrap.innerHTML = '';
    for (const ek of state.envKeys.filter((e) => e.present)) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'mini-chip';
      chip.textContent = `使用 env:${ek.var_name}`;
      chip.addEventListener('click', () => {
        $('provApiKey').value = `env:${ek.var_name}`;
        $('provApiKey').type = 'text';
        $('btnToggleKeyVis').textContent = '隐藏';
      });
      envWrap.appendChild(chip);
    }

    if (state.config.providers.length === 0) {
      list.innerHTML = '<div class="ws-empty-note">点击上方预设或右侧填写新配置</div>';
    } else {
      for (const p of state.config.providers) {
        const isActive = p.id === state.config.active_provider_id;
        const isSel = p.id === state.editingProviderId;
        const item = document.createElement('div');
        item.className = `profile-item ${isSel ? 'selected' : ''}`;
        item.innerHTML = `
          <div class="profile-item-title">
            <span>${escapeHtml(p.name)}</span>
            ${isActive ? '<span class="status-pill pill-ok">当前</span>' : ''}
          </div>
          <div class="profile-item-sub">${escapeHtml(p.model)}</div>
          <div class="profile-item-sub">${escapeHtml(p.api_key_masked || '(无 Key / 本地)')}</div>
        `;
        item.addEventListener('click', () => loadProviderForm(p));
        list.appendChild(item);
      }
    }

    if (!state.editingProviderId && state.config.providers.length > 0 && !$('provName').value) {
      const active = state.config.providers.find((x) => x.id === state.config.active_provider_id) || state.config.providers[0];
      loadProviderForm(active);
    }
  }

  function loadProviderForm(p) {
    state.editingProviderId = p ? p.id : null;
    $('provId').value = p ? p.id : '';
    $('provName').value = p ? p.name : '';
    $('provKind').value = p ? p.kind : 'open_ai_compat';
    $('provBaseUrl').value = p ? p.base_url : '';
    $('provApiKey').value = '';
    $('provApiKey').type = 'password';
    $('btnToggleKeyVis').textContent = '显示';
    $('provApiKey').placeholder = p && p.has_api_key
      ? `已保存 (${p.api_key_masked}) — 留空保持不变，输入新 Key 可覆盖`
      : 'sk-... 或 env:OPENAI_API_KEY';
    $('provKeyStatus').textContent = p && p.has_api_key ? `已存：${p.api_key_masked}` : '';
    $('provModel').value = p ? p.model : '';
    $('provVision').checked = p ? !!p.supports_vision : true;
    $('provMaxTokens').value = p ? String(p.max_tokens || 8192) : '8192';
    $('provTemp').value = p && p.temperature != null ? String(p.temperature) : '';
    $('provProxy').value = p && p.proxy_url ? p.proxy_url : '';
    $('btnDeleteProvider').classList.toggle('hidden', !p);
    $('provTestBanner').classList.add('hidden');
    const items = $('providerList').querySelectorAll('.profile-item');
    state.config.providers.forEach((pr, idx) => {
      if (items[idx]) items[idx].classList.toggle('selected', pr.id === state.editingProviderId);
    });
  }

  function applyProviderPreset(key) {
    const preset = PROVIDER_PRESETS[key];
    if (!preset) return;
    loadProviderForm(null);
    $('provName').value = preset.name;
    $('provKind').value = preset.kind;
    $('provBaseUrl').value = preset.base_url;
    $('provModel').value = preset.model;
    $('provVision').checked = preset.supports_vision;
    $('provApiKey').focus();
  }

  function collectProviderDraft() {
    const tempRaw = $('provTemp').value.trim();
    return {
      id: $('provId').value.trim() || null,
      name: $('provName').value.trim(),
      kind: $('provKind').value,
      base_url: $('provBaseUrl').value.trim(),
      api_key: $('provApiKey').value.trim(),
      keep_existing_key: Boolean($('provId').value.trim()),
      model: $('provModel').value.trim(),
      supports_vision: $('provVision').checked,
      max_tokens: Number($('provMaxTokens').value) || 8192,
      temperature: tempRaw === '' ? null : Number(tempRaw),
      proxy_url: $('provProxy').value.trim() || null,
      set_active: true,
    };
  }

  async function saveProviderForm() {
    const draft = collectProviderDraft();
    if (!draft.name || !draft.base_url || !draft.model) {
      toast('请填写名称、Base URL 和模型名称', 'err');
      return;
    }
    try {
      const res = await api('POST', '/api/providers', draft);
      state.config = res.config;
      state.editingProviderId = res.id;
      const saved = state.config.providers.find((x) => x.id === res.id);
      renderHubProviders();
      if (saved) loadProviderForm(saved);
      renderAll();
      toast(`已保存并启用「${draft.name}」`, 'ok');
    } catch (e) {
      toast(`保存失败：${e.message}`, 'err');
    }
  }

  async function testProviderDraft() {
    const draft = collectProviderDraft();
    const banner = $('provTestBanner');
    banner.className = 'test-banner';
    banner.textContent = '正在向模型发送连接探测请求…';
    banner.classList.remove('hidden');
    try {
      const res = await api('POST', '/api/providers/test', draft);
      banner.className = `test-banner ${res.ok ? 'ok' : 'err'}`;
      banner.textContent = res.ok
        ? `OK · ${res.message}${res.preview ? ` — ${res.preview}` : ''}`
        : `ERR · ${res.message}`;
    } catch (e) {
      banner.className = 'test-banner err';
      banner.textContent = `ERR · ${e.message}`;
    }
  }

  async function fetchModelsForDraft() {
    const draft = collectProviderDraft();
    const btn = $('btnFetchModels');
    btn.disabled = true;
    btn.textContent = '拉取中…';
    try {
      const res = await api('POST', '/api/providers/models', draft);
      const models = res.models || [];
      const dl = $('fetchedModelsList');
      dl.innerHTML = '';
      for (const m of models) {
        const opt = document.createElement('option');
        opt.value = m;
        dl.appendChild(opt);
      }
      toast(`拉取到 ${models.length} 个可用模型，可在模型输入框下拉选择`, 'ok');
      $('provModel').focus();
    } catch (e) {
      toast(`拉取模型失败：${e.message}`, 'err');
    } finally {
      btn.disabled = false;
      btn.textContent = '拉取模型列表';
    }
  }

  async function deleteCurrentProvider() {
    const id = $('provId').value.trim();
    if (!id) return;
    try {
      const res = await api('DELETE', `/api/providers/${encodeURIComponent(id)}`);
      state.config = res.config;
      state.editingProviderId = null;
      loadProviderForm(state.config.providers[0] || null);
      renderHubProviders();
      renderAll();
      toast('已删除该 API 配置');
    } catch (e) {
      toast(`删除失败：${e.message}`, 'err');
    }
  }

  async function updateGlobalConfig(patch) {
    try {
      const res = await api('PUT', '/api/config', patch);
      state.config = res.config;
      renderChrome();
      renderComposerMeta();
    } catch (e) {
      toast(`更新配置失败：${e.message}`, 'err');
    }
  }

  // ==================== Event Wiring ====================

  function autoResizeTextarea() {
    const ta = $('chatInput');
    if (!ta) return;
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 168) + 'px';
  }

  function wireEvents() {
    applyPalette(state.mode, state.accent);
    installDialogLightDismissFallback();

    // Titlebar controls
    $('btnToggleSidebar')?.addEventListener('click', () => {
      state.sidebarOpen = !state.sidebarOpen;
      renderChrome();
      syncLookControls();
    });
    $('wsNameBtn')?.addEventListener('click', (e) => {
      e.stopPropagation();
      openWorkspacePopover($('wsNameBtn'), false);
    });
    $('btnOpenApiHub')?.addEventListener('click', () => openHub('api'));
    $('btnOpenCliHub')?.addEventListener('click', () => openHub('cli'));
    $('btnOpenSettings')?.addEventListener('click', () => openHub('look'));
    $('btnToggleTheme')?.addEventListener('click', () => {
      applyTheme(state.mode === 'dark' ? 'light' : 'dark');
    });
    $('btnToggleInspector')?.addEventListener('click', () => {
      state.inspectorOpen = !state.inspectorOpen;
      if (state.inspectorOpen && state.inspectorTab === 'activity') state.unreadActivity = 0;
      renderChrome();
      syncLookControls();
    });
    $('statusMcpBtn')?.addEventListener('click', () => openHub('cli'));

    // Action Bar
    $('btnActRender')?.addEventListener('click', () => {
      if (state.activeWorkspaceId) handleWorkspaceAction(state.activeWorkspaceId, 'render');
    });
    $('btnActVerify')?.addEventListener('click', () => {
      if (state.activeWorkspaceId) handleWorkspaceAction(state.activeWorkspaceId, 'verify');
    });
    $('btnActCode')?.addEventListener('click', () => {
      state.inspectorOpen = true;
      switchInspectorTab('code');
      renderChrome();
    });
    $('btnActActivity')?.addEventListener('click', () => {
      state.inspectorOpen = true;
      switchInspectorTab('activity');
      renderChrome();
    });
    $('btnActSave')?.addEventListener('click', () => {
      if (state.activeWorkspaceId) handleWorkspaceAction(state.activeWorkspaceId, 'save');
    });

    // Composer Chips & SendButton
    $('modelChipBtn')?.addEventListener('click', (e) => {
      e.stopPropagation();
      openModelPopover($('modelChipBtn'));
    });
    $('wsChipBtn')?.addEventListener('click', (e) => {
      e.stopPropagation();
      openWorkspacePopover($('wsChipBtn'), true);
    });
    $('quickPromptsChip')?.addEventListener('click', () => {
      state.quickPromptsOpen = !state.quickPromptsOpen;
      renderComposerMeta();
    });
    $('btnSend')?.addEventListener('click', () => {
      if (state.running) stopRunning();
      else sendMessage();
    });
    $('chatInput')?.addEventListener('input', () => {
      autoResizeTextarea();
      updateSendButton();
    });
    $('chatInput')?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        if (!state.running) sendMessage();
      }
    });

    // Global click & Escape to dismiss anchored popovers
    document.addEventListener('click', (e) => {
      if (!e.target.closest('.stage-popover')) closePopovers();
    });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') closePopovers();
    });
    window.addEventListener('resize', closePopovers);

    // Drag & Drop Overlay (FlashAIMaster DropOverlay)
    let dragDepth = 0;
    window.addEventListener('dragenter', (e) => {
      if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files')) {
        dragDepth++;
        $('dropOverlay')?.classList.remove('hidden');
      }
    });
    window.addEventListener('dragover', (e) => {
      if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files')) {
        e.preventDefault();
      }
    });
    window.addEventListener('dragleave', () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) $('dropOverlay')?.classList.add('hidden');
    });
    window.addEventListener('drop', (e) => {
      dragDepth = 0;
      $('dropOverlay')?.classList.add('hidden');
      const file = e.dataTransfer?.files?.[0];
      if (file) {
        e.preventDefault();
        // Native macOS WKWebView handles drop directly via DropWebView -> afdecOpenPath;
        // in plain browser mode guide the user to the native picker if path is unavailable.
        if (file.path) {
          openWorkspacePath(file.path);
        } else {
          toast('浏览器安全策略限制直接读取本地路径，请使用「打开 SWF」选择文件或直接使用桌面端拖入', 'info');
        }
      }
    });

    // Settings Dialog Navigation & Appearance Controls
    $('btnCloseHub')?.addEventListener('click', closeHub);
    document.querySelectorAll('.settings-nav-btn').forEach((b) => {
      b.addEventListener('click', () => switchHubTab(b.dataset.hubTab));
    });
    $('modeDayBtn')?.addEventListener('click', () => applyPalette('light', state.accent));
    $('modeNightBtn')?.addEventListener('click', () => applyPalette('dark', state.accent));
    document.querySelectorAll('.swatch-btn').forEach((b) => {
      b.addEventListener('click', () => applyPalette(state.mode, b.dataset.accent));
    });
    $('swSidebar')?.addEventListener('click', () => {
      state.sidebarOpen = !state.sidebarOpen;
      renderChrome();
      syncLookControls();
    });
    $('swInspector')?.addEventListener('click', () => {
      state.inspectorOpen = !state.inspectorOpen;
      renderChrome();
      syncLookControls();
    });

    // CLI prompt mode & copy buttons
    $('promptModeLive')?.addEventListener('click', () => {
      state.cliPromptMode = 'live';
      renderCliPromptPanel();
    });
    $('promptModeStandalone')?.addEventListener('click', () => {
      state.cliPromptMode = 'standalone';
      renderCliPromptPanel();
    });
    $('btnCopyMcpUrl')?.addEventListener('click', () => copyText(state.mcpUrl, `已复制共享 MCP 地址：${state.mcpUrl}`));
    $('btnCopyCliPrompt')?.addEventListener('click', () => {
      copyText(buildCliConnectPrompt(state.cliPromptMode), '已复制接入提示词，直接发给你的 CLI 即可');
    });
    $('btnCopySnipClaude')?.addEventListener('click', () => copyText($('snipClaude').textContent, '已复制 Claude Code 命令'));
    $('btnCopySnipCodex')?.addEventListener('click', () => copyText($('snipCodex').textContent, '已复制 Codex CLI 命令'));
    $('btnCopySnipJson')?.addEventListener('click', () => copyText($('snipJson').textContent, '已复制 mcpServers JSON'));

    // Inspector Segmented Tabs
    document.querySelectorAll('.inspector-segmented .seg-opt').forEach((b) => {
      b.addEventListener('click', () => switchInspectorTab(b.dataset.tab));
    });

    // Sidebar Workspace Pickers & Creation
    $('btnPickFile')?.addEventListener('click', pickAndOpenFile);
    $('btnPickFolder')?.addEventListener('click', pickAndOpenFolder);
    $('manualPathInput')?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.isComposing) {
        e.preventDefault();
        openWorkspacePath($('manualPathInput').value);
      }
    });
    $('recentSelect')?.addEventListener('change', (e) => {
      if (e.target.value) {
        openWorkspacePath(e.target.value);
        e.target.value = '';
      }
    });

    $('btnCreateSwf')?.addEventListener('click', () => showModalDialog($('createSwfModal')));
    $('btnCloseCreateSwf')?.addEventListener('click', () => closeModalDialog($('createSwfModal')));
    $('btnCancelCreateSwf')?.addEventListener('click', () => closeModalDialog($('createSwfModal')));
    $('btnConfirmCreateSwf')?.addEventListener('click', async () => {
      try {
        const res = await api('POST', '/api/tool', {
          tool: 'workspace_create',
          arguments: {
            alias: $('newSwfAlias').value.trim() || 'main',
            vm: $('newSwfVm').value,
            width_px: Number($('newSwfW').value) || 800,
            height_px: Number($('newSwfH').value) || 600,
            fps: Number($('newSwfFps').value) || 30,
          },
        });
        closeModalDialog($('createSwfModal'));
        const wsList = await api('GET', '/api/workspaces');
        state.workspaces = wsList.workspaces || [];
        state.activeWorkspaceId = res.result?.workspace_id || state.workspaces[0]?.workspace_id;
        renderAll();
        loadCodeUnits();
        toast('已创建空白 SWF 工作区', 'ok');
      } catch (e) {
        toast(`创建失败：${e.message}`, 'err');
      }
    });

    // Code browser & Preview controls
    $('unitFilterInput')?.addEventListener('input', renderCodeUnits);
    $('btnRefreshUnits')?.addEventListener('click', loadCodeUnits);
    $('btnRenderNow')?.addEventListener('click', renderVisualPreview);
    $('btnInsertUri')?.addEventListener('click', () => {
      if (state.activeCodeUri) insertIntoComposer(state.activeCodeUri);
    });
    $('btnCopyCode')?.addEventListener('click', () => copyText(state.activeCodeText, '已复制代码内容'));
    $('btnClearActivity')?.addEventListener('click', () => {
      state.activity = [];
      state.unreadActivity = 0;
      renderActivity();
      renderChrome();
    });

    // Sessions
    $('btnNewChat')?.addEventListener('click', createNewSession);

    // Provider Hub Controls
    document.querySelectorAll('.preset-strip .preset-chip').forEach((btn) => {
      btn.addEventListener('click', () => applyProviderPreset(btn.dataset.preset));
    });
    $('btnNewProvider')?.addEventListener('click', () => loadProviderForm(null));
    $('btnToggleKeyVis')?.addEventListener('click', () => {
      const inp = $('provApiKey');
      const show = inp.type === 'password';
      inp.type = show ? 'text' : 'password';
      $('btnToggleKeyVis').textContent = show ? '隐藏' : '显示';
    });
    $('btnFetchModels')?.addEventListener('click', fetchModelsForDraft);
    $('btnTestProvider')?.addEventListener('click', testProviderDraft);
    $('btnSaveProvider')?.addEventListener('click', saveProviderForm);
    $('btnDeleteProvider')?.addEventListener('click', deleteCurrentProvider);

    // General Settings
    $('btnSaveGeneral')?.addEventListener('click', async () => {
      await updateGlobalConfig({
        global_proxy_url: $('cfgGlobalProxy').value.trim() || null,
        max_tool_turns: Math.max(1, Math.min(40, Number($('cfgMaxTurns').value) || 18)),
      });
      toast('通用设置已保存', 'ok');
    });

    // Lightbox close button
    $('btnCloseLightbox')?.addEventListener('click', () => closeModalDialog($('lightbox')));
  }

  wireEvents();
  bootstrap();
})();
