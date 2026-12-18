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

  // Capture launch token from query string once, persist to sessionStorage, and clean URL bar.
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
    cliPromptMode: 'live', // 'live' | 'standalone'
    inspectorTab: 'preview',
    inspectorOpen: true,
    activeCodeUri: null,
    activeCodeText: '',
    // Running chat stream state
    running: false,
    activeRunId: null,
    activeAbort: null,
    streamingMsg: null,
    editingProviderId: null,
  };

  const $ = (id) => document.getElementById(id);

  function icon(name, cls = 'ic') {
    return `<svg class="${cls}" aria-hidden="true"><use href="#ic-${name}"></use></svg>`;
  }

  function applyTheme(theme) {
    const next = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('afdec_theme', next); } catch {}
    const useEl = $('themeIconUse')?.querySelector('use');
    if (useEl) useEl.setAttribute('href', next === 'dark' ? '#ic-sun' : '#ic-moon');
  }
  window.afdecSetTheme = applyTheme;

  // ==================== HTTP Helpers ====================

  async function api(method, path, body) {
    const headers = { 'Accept': 'application/json' };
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

  // ==================== Prompt & Snippet Generators for User's Own CLI ====================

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

    const promptText = buildCliConnectPrompt(state.cliPromptMode);
    if ($('cliPromptPreview')) {
      $('cliPromptPreview').textContent = promptText;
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
        statusPill.className = 'tag tag-ok';
        statusPill.textContent = `已联动 · 最近 ${state.externalCliLastTool}`;
      } else {
        statusPill.className = 'tag tag-info';
        statusPill.textContent = '等待 CLI 接入';
      }
    }
  }

  // ==================== Safe Markdown Renderer ====================

  function renderMarkdown(raw) {
    if (!raw) return '';
    const codeBlocks = [];
    let src = String(raw).replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || 'text', code });
      return `\u0000CODEBLOCK_${idx}\u0000`;
    });

    src = escapeHtml(src);
    src = src.replace(/`([^`\n]+)`/g, '<code>$1</code>');
    src = src.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    src = src.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');

    const lines = src.split('\n');
    const out = [];
    let inList = false;

    for (const line of lines) {
      const cbMatch = line.trim().match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
      if (cbMatch) {
        if (inList) { out.push('</ul>'); inList = false; }
        const cb = codeBlocks[Number(cbMatch[1])];
        out.push(
          `<div class="md-code-block">` +
            `<div class="md-code-head"><span>${escapeHtml(cb.lang)}</span>` +
            `<button class="btn btn-ghost btn-xs copy-code-btn" data-code="${escapeHtml(cb.code)}">复制</button></div>` +
            `<pre><code>${escapeHtml(cb.code)}</code></pre></div>`
        );
        continue;
      }
      const h = line.match(/^(#{1,4})\s+(.+)$/);
      if (h) {
        if (inList) { out.push('</ul>'); inList = false; }
        const lvl = h[1].length;
        out.push(`<h${lvl}>${h[2]}</h${lvl}>`);
        continue;
      }
      const li = line.match(/^\s*[-*]\s+(.+)$/);
      if (li) {
        if (!inList) { out.push('<ul>'); inList = true; }
        out.push(`<li>${li[1]}</li>`);
        continue;
      }
      if (inList && line.trim() === '') {
        out.push('</ul>');
        inList = false;
        continue;
      }
      if (line.trim() === '') {
        out.push('');
      } else {
        out.push(`<p>${line}</p>`);
      }
    }
    if (inList) out.push('</ul>');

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
      $('mcpPortLabel').textContent = mcpShort;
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
          renderWorkspaces();
          renderComposerMeta();
          renderCliPromptPanel();
          if (state.activeWorkspaceId) loadCodeUnits();
        } else if (msg.type === 'mcp_activity' && msg.entry) {
          state.activity.unshift(msg.entry);
          if (state.activity.length > 60) state.activity.pop();
          if (msg.entry.source === 'mcp_client') {
            const firstTime = !state.externalCliLastTool;
            state.externalCliLastTool = msg.entry.tool;
            renderTopbar();
            renderCliPromptPanel();
            if (firstTime) {
              toast(`已检测到外部 CLI 接入（${msg.entry.tool}），工作区实时同步中`, 'ok');
            }
            if (msg.entry.image_png_base64) {
              showPreviewImage(msg.entry.image_png_base64, `来自外部 CLI · ${msg.entry.tool} (${msg.entry.duration_ms}ms)`);
            }
          }
          if (state.inspectorTab !== 'activity') {
            state.unreadActivity++;
          }
          renderActivity();
        }
      } catch { /* ignore */ }
    };
    es.onerror = () => {
      es.close();
      setTimeout(connectEventStream, 3000);
    };
  }

  // ==================== Render Functions ====================

  function renderAll() {
    renderTopbar();
    renderWorkspaces();
    renderSessions();
    renderChat();
    renderComposerMeta();
    renderActivity();
    renderCliPromptPanel();
  }

  function renderTopbar() {
    const sel = $('activeEngineSelect');
    sel.innerHTML = '';

    if (state.config.providers.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = '内置对话：未配置 API Key';
      sel.appendChild(opt);
    } else {
      for (const p of state.config.providers) {
        const opt = document.createElement('option');
        opt.value = p.id;
        const warn = p.effective_key_ready ? '' : ' [未填 Key]';
        opt.textContent = `${p.name} · ${p.model}${warn}`;
        if (p.id === state.config.active_provider_id) opt.selected = true;
        sel.appendChild(opt);
      }
    }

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

    const sbEng = $('statusEngineText');
    if (sbEng) {
      const p = state.config.providers.find((x) => x.id === state.config.active_provider_id);
      sbEng.textContent = p ? `${p.name} · ${p.model}` : '未配置 API 模型';
    }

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
      list.innerHTML = '<div class="text-muted" style="padding:6px 2px">暂未打开 SWF 文件或游戏目录</div>';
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
          <span class="ws-name" title="${escapeHtml(ws.root_path || title)}">${escapeHtml(title)}</span>
          <div class="ws-badges">
            <span class="tag tag-brand">${escapeHtml(vm)}</span>
            <span class="tag">r${ws.head_revision}</span>
          </div>
        </div>
        <div class="ws-meta">
          ${ov.movie_count || 0} 影片 · ${ov.total_symbols || 0} 符号 · ${(ov.total_as3_classes || 0) + (ov.total_as2_units || 0)} 单元
        </div>
        <div class="ws-actions">
          <button class="btn btn-outline" data-act="render">渲染</button>
          <button class="btn btn-outline" data-act="verify">校验</button>
          <button class="btn btn-outline" data-act="save">保存</button>
          <button class="btn btn-ghost ws-close-btn" data-act="close" title="关闭工作区">${icon('x', 'ic ic-xs')}</button>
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
        renderWorkspaces();
        renderComposerMeta();
        renderCliPromptPanel();
        loadCodeUnits();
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
      list.innerHTML = '<div class="text-muted" style="padding:6px">无匹配代码单元</div>';
      return;
    }
    for (const u of filtered.slice(0, 80)) {
      const uri = u.uri || '';
      const label = uri.replace(/^swf:\/\/[^/]+\/(as3|as2)\//, '');
      const row = document.createElement('div');
      row.className = 'unit-item';
      row.innerHTML = `
        <span class="unit-left">${icon('file-code', 'ic')}<span class="unit-name" title="${escapeHtml(uri)}">${escapeHtml(label)}</span></span>
        <button class="unit-mention" title="插入 URI 到输入框">@</button>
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
        <button class="session-del" title="删除会话">${icon('x', 'ic ic-xs')}</button>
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
      renderEmptyOnboarding(emptyEl);
      return;
    }

    emptyEl.classList.add('hidden');
    for (const m of msgs) {
      listEl.appendChild(createMessageNode(m));
    }
    scrollChatToBottom();
  }

  function renderEmptyOnboarding(container) {
    const hasApi = state.config.providers.length > 0;
    const previewPrompt = buildCliConnectPrompt('live').split('\n').slice(0, 5).join('\n');

    container.innerHTML = `
      <div class="welcome-hero">
        <div class="welcome-kicker">AFDEC STUDIO · PURE RUST SWF SEMANTIC ENGINE</div>
        <h1>开始分析或编辑 Flash SWF</h1>
        <p>配置个人 API Key 直接在窗口内调用 28 个引擎工具，或复制接入提示词将当前工作区实时共享给本地 AI CLI。</p>
      </div>
      <div class="onboard-grid">
        <div class="onboard-card">
          <div class="onboard-card-head">
            <h3>${icon('key-round', 'ic')} <span>配置个人 API Key</span></h3>
            ${hasApi ? '<span class="tag tag-ok">已配置</span>' : '<span class="tag">BYOK</span>'}
          </div>
          <p>支持 OpenAI、DeepSeek、Anthropic Claude、Google Gemini、OpenRouter、Ollama 及任意兼容接口，内置流式工具闭环与渲染图回看。</p>
          <div class="onboard-chips">
            <button class="preset-chip onboard-preset" data-preset="openai">OpenAI</button>
            <button class="preset-chip onboard-preset" data-preset="deepseek">DeepSeek</button>
            <button class="preset-chip onboard-preset" data-preset="anthropic">Claude</button>
            <button class="preset-chip onboard-preset" data-preset="gemini">Gemini</button>
            <button class="preset-chip onboard-preset" data-preset="openrouter">OpenRouter</button>
            <button class="preset-chip onboard-preset" data-preset="ollama">Ollama 本地</button>
          </div>
          <div class="spacer"></div>
          <button class="btn btn-primary btn-sm" id="btnOnboardApi">配置 / 管理 API Key</button>
        </div>

        <div class="onboard-card">
          <div class="onboard-card-head">
            <h3>${icon('terminal', 'ic')} <span>链接自己的 CLI</span></h3>
            ${state.externalCliLastTool ? '<span class="tag tag-ok">已联动</span>' : '<span class="tag tag-info">免填配置</span>'}
          </div>
          <p>复制下方提示词直接发给 <strong>Claude Code / Codex / Gemini CLI / Cursor</strong>，自动接入共享实时 MCP 引擎，修改与渲染同步可见。</p>
          <div class="onboard-prompt-preview">${escapeHtml(previewPrompt)}</div>
          <div class="spacer"></div>
          <div style="display:flex;gap:6px">
            <button class="btn btn-primary btn-sm flex-1" id="btnOnboardCopyPrompt">${icon('copy', 'ic ic-xs')} <span>一键复制接入提示词</span></button>
            <button class="btn btn-outline btn-sm" id="btnOnboardCli">详情</button>
          </div>
        </div>
      </div>
    `;

    container.querySelectorAll('.onboard-preset').forEach((btn) => {
      btn.addEventListener('click', () => {
        openHub('api');
        applyProviderPreset(btn.dataset.preset);
      });
    });
    container.querySelector('#btnOnboardApi')?.addEventListener('click', () => openHub('api'));
    container.querySelector('#btnOnboardCli')?.addEventListener('click', () => openHub('cli'));
    container.querySelector('#btnOnboardCopyPrompt')?.addEventListener('click', () => {
      copyText(buildCliConnectPrompt('live'), '已复制接入提示词，直接粘贴发送给你的 CLI 即可');
    });
  }

  function createMessageNode(m) {
    const row = document.createElement('div');
    row.className = `msg-row ${m.role}`;

    const head = document.createElement('div');
    head.className = 'msg-head';
    head.textContent = m.role === 'user' ? '你' : (m.engine_label || 'Afdec Assistant');
    row.appendChild(head);

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';

    if (m.role === 'user') {
      bubble.textContent = m.content || '';
    } else {
      if (m.status) {
        const st = document.createElement('div');
        st.className = 'status-line';
        st.innerHTML = `<span class="status-dot dot-info"></span><span>${escapeHtml(m.status)}</span>`;
        bubble.appendChild(st);
      }

      if (m.thinking) {
        const det = document.createElement('details');
        det.className = 'thinking-box';
        det.innerHTML = `<summary>思考过程</summary><pre>${escapeHtml(m.thinking)}</pre>`;
        bubble.appendChild(det);
      }

      if (m.tool_steps && m.tool_steps.length > 0) {
        const stepsWrap = document.createElement('div');
        stepsWrap.className = 'tool-steps';
        for (const step of m.tool_steps) {
          const det = document.createElement('details');
          det.className = 'tool-card';
          const tagClass = step.running ? 'tag-info' : (step.ok ? 'tag-ok' : 'tag-err');
          const statusLabel = step.running ? '执行中…' : (step.ok ? `${step.duration_ms}ms` : '失败');
          det.innerHTML = `
            <summary>
              <span class="tool-card-left">${icon('chevron-right', 'ic ic-xs tool-chev')}<strong>${escapeHtml(step.name)}</strong></span>
              <span class="tag ${tagClass}">${escapeHtml(statusLabel)}</span>
            </summary>
            <div class="tool-card-body">
              <div class="text-muted">参数：</div>
              <pre>${escapeHtml(JSON.stringify(step.arguments ?? {}, null, 2))}</pre>
              ${step.error ? `<div class="text-muted" style="color:var(--err)">错误：${escapeHtml(step.error)}</div>` : ''}
              ${step.result_preview ? `<div class="text-muted">返回摘要：</div><pre>${escapeHtml(step.result_preview)}</pre>` : ''}
            </div>
          `;
          stepsWrap.appendChild(det);

          if (step.image_png_base64) {
            const imgWrap = document.createElement('div');
            imgWrap.className = 'inline-render-wrap';
            const img = document.createElement('img');
            img.className = 'inline-render-img';
            img.src = `data:image/png;base64,${step.image_png_base64}`;
            img.alt = step.name;
            img.addEventListener('click', () => openLightbox(img.src, `${step.name} (${step.duration_ms}ms)`));
            imgWrap.appendChild(img);
            stepsWrap.appendChild(imgWrap);
          }
        }
        bubble.appendChild(stepsWrap);
      }

      const md = document.createElement('div');
      md.className = 'md-body';
      md.innerHTML = m.content ? renderMarkdown(m.content) : (m.streaming ? '<span class="text-muted">正在思考…</span>' : '');
      md.querySelectorAll('.copy-code-btn').forEach((btn) => {
        btn.addEventListener('click', () => copyText(btn.dataset.code || '', '已复制代码块'));
      });
      bubble.appendChild(md);
    }

    row.appendChild(bubble);
    return row;
  }

  function scrollChatToBottom() {
    const el = $('chatScroll');
    el.scrollTop = el.scrollHeight;
  }

  function renderComposerMeta() {
    const ws = state.workspaces.find((w) => w.workspace_id === state.activeWorkspaceId);
    const wsPill = $('composerWsPill');
    const sbWs = $('statusWsText');
    if (ws) {
      const m = ws.overview?.movies?.[0];
      const alias = m?.alias || `#${ws.workspace_id}`;
      const vm = m ? String(m.vm || '').toUpperCase() : 'SWF';
      wsPill.textContent = `SWF: ${alias} (r${ws.head_revision})`;
      if (sbWs) sbWs.textContent = `${alias} · ${vm} · r${ws.head_revision}`;
    } else {
      wsPill.textContent = '未打开 SWF';
      if (sbWs) sbWs.textContent = '无打开工作区';
    }

    const hint = $('composerModeHint');
    const p = state.config.providers.find((x) => x.id === state.config.active_provider_id);
    hint.textContent = p
      ? `API 直连 · ${p.name} / ${p.model}`
      : '使用内置对话请先配置 API Key，或点右上角复制提示词给自己的 CLI';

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
      b.textContent = text;
      b.addEventListener('click', () => {
        $('chatInput').value = text;
        sendMessage();
      });
      chips.appendChild(b);
    }

    $('btnStop').classList.toggle('hidden', !state.running);
    $('btnSend').classList.toggle('hidden', state.running);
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
      list.innerHTML = '<div class="text-muted" style="padding:10px">暂无引擎调用记录。内置对话或外部 CLI 调用工具后将实时显示在这里。</div>';
      return;
    }
    for (const item of state.activity) {
      const div = document.createElement('div');
      div.className = 'activity-item';
      const srcPill = item.source === 'mcp_client'
        ? '<span class="tag tag-info">CLI</span>'
        : '<span class="tag">Studio</span>';
      const okPill = item.ok
        ? `<span class="tag tag-ok">${item.duration_ms}ms</span>`
        : '<span class="tag tag-err">ERR</span>';
      div.innerHTML = `
        <div class="activity-top">
          <span class="mono" style="font-weight:600">${escapeHtml(item.tool)}</span>
          <div style="display:flex;gap:4px">${srcPill}${okPill}</div>
        </div>
        <div class="activity-args">${escapeHtml(JSON.stringify(item.arguments || {}))}</div>
      `;
      if (item.image_png_base64) {
        const img = document.createElement('img');
        img.src = `data:image/png;base64,${item.image_png_base64}`;
        img.style.maxWidth = '100%';
        img.style.maxHeight = '140px';
        img.style.marginTop = '6px';
        img.style.borderRadius = '4px';
        img.style.cursor = 'zoom-in';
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

  async function openWorkspacePath(path) {
    const trimmed = (path || '').trim();
    if (!trimmed) return;
    try {
      toast('正在挂载并索引 SWF…');
      const res = await api('POST', '/api/workspaces/open', { path: trimmed });
      state.workspaces = res.workspaces || [];
      state.config = res.config || state.config;
      state.activeWorkspaceId = res.workspace_id;
      $('manualPathInput').value = '';
      renderWorkspaces();
      renderComposerMeta();
      renderCliPromptPanel();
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
      renderTopbar();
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
        renderWorkspaces();
        renderComposerMeta();
        renderCliPromptPanel();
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
    const ws = state.workspaces.find((w) => w.workspace_id === state.activeWorkspaceId);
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
    renderTopbar();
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
    renderTopbar();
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
    document.querySelectorAll('.inspector-tabs .tab-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.tab === tab);
    });
    $('tabPreview').classList.toggle('active', tab === 'preview');
    $('tabCode').classList.toggle('active', tab === 'code');
    $('tabActivity').classList.toggle('active', tab === 'activity');
    renderActivity();
  }

  function insertIntoComposer(text) {
    const ta = $('chatInput');
    const sep = ta.value && !ta.value.endsWith(' ') ? ' ' : '';
    ta.value = `${ta.value}${sep}${text} `;
    ta.focus();
    autoResizeTextarea();
  }

  function openLightbox(src, caption) {
    $('lightboxImg').src = src;
    $('lightboxCaption').textContent = caption || '';
    $('lightbox').classList.remove('hidden');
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

  async function sendMessage() {
    if (state.running) return;
    const input = $('chatInput');
    const text = input.value.trim();
    if (!text) return;

    if (!state.config.active_provider_id) {
      toast('请先填写并保存一个 API Key 配置（或点右上角复制提示词给自己的 CLI）', 'err');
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
      session_id: sess.id,
      role: 'assistant',
      engine_label: 'API Agent',
      content: '',
      thinking: '',
      status: '正在连接模型…',
      tool_steps: [],
      streaming: true,
    };
    renderComposerMeta();
    renderChat();

    try {
      const headers = { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' };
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
              } catch { /* ignore */ }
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
        sm.status = null;
        renderChat();
        break;
      case 'status':
        sm.status = ev.text;
        renderChat();
        break;
      case 'thinking_delta':
        sm.status = null;
        sm.thinking += ev.delta || '';
        renderChat();
        break;
      case 'text_delta':
        sm.status = null;
        sm.content += ev.delta || '';
        renderChat();
        break;
      case 'tool_start':
        sm.status = `正在执行 ${ev.name}…`;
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
        sm.status = null;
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

  // ==================== Connection Hub (API Keys & CLI Prompt) ====================

  function openHub(tab = 'api') {
    $('hubModal').classList.remove('hidden');
    switchHubTab(tab);
    renderHubProviders();
    renderCliPromptPanel();
    $('cfgGlobalProxy').value = state.config.global_proxy_url || '';
    $('cfgMaxTurns').value = String(state.config.max_tool_turns || 18);
  }

  function closeHub() {
    $('hubModal').classList.add('hidden');
  }

  function switchHubTab(tab) {
    document.querySelectorAll('.hub-tab').forEach((b) => b.classList.toggle('active', b.dataset.hubTab === tab));
    $('hubPanelApi').classList.toggle('active', tab === 'api');
    $('hubPanelCli').classList.toggle('active', tab === 'cli');
    $('hubPanelGeneral').classList.toggle('active', tab === 'general');
    if (tab === 'cli') renderCliPromptPanel();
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
      list.innerHTML = '<div class="text-muted" style="padding:8px">点击上方预设或右侧填写新配置</div>';
    } else {
      for (const p of state.config.providers) {
        const isActive = p.id === state.config.active_provider_id;
        const isSel = p.id === state.editingProviderId;
        const item = document.createElement('div');
        item.className = `profile-item ${isSel ? 'selected' : ''}`;
        item.innerHTML = `
          <div class="profile-item-title">
            <span>${escapeHtml(p.name)}</span>
            ${isActive ? '<span class="tag tag-ok">当前</span>' : ''}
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
      renderTopbar();
      renderComposerMeta();
    } catch (e) {
      toast(`更新配置失败：${e.message}`, 'err');
    }
  }

  // ==================== Event Wiring ====================

  function autoResizeTextarea() {
    const ta = $('chatInput');
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 180) + 'px';
  }

  function wireEvents() {
    applyTheme(document.documentElement.getAttribute('data-theme') || 'light');
    $('btnToggleTheme')?.addEventListener('click', () => {
      const cur = document.documentElement.getAttribute('data-theme') || 'light';
      applyTheme(cur === 'dark' ? 'light' : 'dark');
    });
    $('statusMcpBtn')?.addEventListener('click', () => openHub('cli'));
    $('mcpCopyPill').addEventListener('click', () => openHub('cli'));
    $('btnCopyMcpUrl').addEventListener('click', () => copyText(state.mcpUrl, `已复制共享 MCP 地址：${state.mcpUrl}`));

    $('activeEngineSelect').addEventListener('change', (e) => {
      updateGlobalConfig({ active_provider_id: e.target.value || null });
    });

    $('btnOpenApiHub').addEventListener('click', () => openHub('api'));
    $('btnOpenCliHub').addEventListener('click', () => openHub('cli'));
    $('btnCloseHub').addEventListener('click', closeHub);
    $('hubModal').addEventListener('click', (e) => { if (e.target === $('hubModal')) closeHub(); });
    document.querySelectorAll('.hub-tab').forEach((b) => {
      b.addEventListener('click', () => switchHubTab(b.dataset.hubTab));
    });

    // CLI prompt mode & copy buttons
    $('promptModeLive').addEventListener('click', () => {
      state.cliPromptMode = 'live';
      renderCliPromptPanel();
    });
    $('promptModeStandalone').addEventListener('click', () => {
      state.cliPromptMode = 'standalone';
      renderCliPromptPanel();
    });
    $('btnCopyCliPrompt').addEventListener('click', () => {
      copyText(buildCliConnectPrompt(state.cliPromptMode), '已复制接入提示词，直接发给你的 CLI 即可');
    });
    $('btnCopySnipClaude').addEventListener('click', () => copyText($('snipClaude').textContent, '已复制 Claude Code 命令'));
    $('btnCopySnipCodex').addEventListener('click', () => copyText($('snipCodex').textContent, '已复制 Codex CLI 命令'));
    $('btnCopySnipJson').addEventListener('click', () => copyText($('snipJson').textContent, '已复制 mcpServers JSON'));

    // Inspector toggle & tabs
    $('btnToggleInspector').addEventListener('click', () => {
      state.inspectorOpen = !state.inspectorOpen;
      renderTopbar();
    });
    document.querySelectorAll('.inspector-tabs .tab-btn').forEach((b) => {
      b.addEventListener('click', () => switchInspectorTab(b.dataset.tab));
    });

    // Workspace pickers & creation
    $('btnPickFile').addEventListener('click', async () => {
      try {
        const res = await api('POST', '/api/picker', { kind: 'file' });
        if (res.path) await openWorkspacePath(res.path);
      } catch (e) { toast(e.message, 'err'); }
    });
    $('btnPickFolder').addEventListener('click', async () => {
      try {
        const res = await api('POST', '/api/picker', { kind: 'folder' });
        if (res.path) await openWorkspacePath(res.path);
      } catch (e) { toast(e.message, 'err'); }
    });
    $('manualPathInput').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.isComposing) {
        e.preventDefault();
        openWorkspacePath($('manualPathInput').value);
      }
    });
    $('recentSelect').addEventListener('change', (e) => {
      if (e.target.value) {
        openWorkspacePath(e.target.value);
        e.target.value = '';
      }
    });

    $('btnCreateSwf').addEventListener('click', () => $('createSwfModal').classList.remove('hidden'));
    $('btnCloseCreateSwf').addEventListener('click', () => $('createSwfModal').classList.add('hidden'));
    $('btnConfirmCreateSwf').addEventListener('click', async () => {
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
        $('createSwfModal').classList.add('hidden');
        const wsList = await api('GET', '/api/workspaces');
        state.workspaces = wsList.workspaces || [];
        state.activeWorkspaceId = res.result?.workspace_id || state.workspaces[0]?.workspace_id;
        renderWorkspaces();
        renderComposerMeta();
        renderCliPromptPanel();
        loadCodeUnits();
        toast('已创建空白 SWF 工作区', 'ok');
      } catch (e) {
        toast(`创建失败：${e.message}`, 'err');
      }
    });

    // Code browser & Preview controls
    $('unitFilterInput').addEventListener('input', renderCodeUnits);
    $('btnRefreshUnits').addEventListener('click', loadCodeUnits);
    $('btnRenderNow').addEventListener('click', renderVisualPreview);
    $('btnInsertUri').addEventListener('click', () => {
      if (state.activeCodeUri) insertIntoComposer(state.activeCodeUri);
    });
    $('btnCopyCode').addEventListener('click', () => copyText(state.activeCodeText, '已复制代码内容'));
    $('btnClearActivity').addEventListener('click', () => {
      state.activity = [];
      state.unreadActivity = 0;
      renderActivity();
    });

    // Sessions & Chat Composer
    $('btnNewChat').addEventListener('click', createNewSession);
    $('btnSend').addEventListener('click', sendMessage);
    $('btnStop').addEventListener('click', stopRunning);
    $('chatInput').addEventListener('input', autoResizeTextarea);
    $('chatInput').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        sendMessage();
      }
    });

    // Provider Hub Controls
    document.querySelectorAll('.preset-strip .preset-chip').forEach((btn) => {
      btn.addEventListener('click', () => applyProviderPreset(btn.dataset.preset));
    });
    $('btnNewProvider').addEventListener('click', () => loadProviderForm(null));
    $('btnToggleKeyVis').addEventListener('click', () => {
      const inp = $('provApiKey');
      const show = inp.type === 'password';
      inp.type = show ? 'text' : 'password';
      $('btnToggleKeyVis').textContent = show ? '隐藏' : '显示';
    });
    $('btnFetchModels').addEventListener('click', fetchModelsForDraft);
    $('btnTestProvider').addEventListener('click', testProviderDraft);
    $('btnSaveProvider').addEventListener('click', saveProviderForm);
    $('btnDeleteProvider').addEventListener('click', deleteCurrentProvider);

    // General Settings
    $('btnSaveGeneral').addEventListener('click', async () => {
      await updateGlobalConfig({
        global_proxy_url: $('cfgGlobalProxy').value.trim() || null,
        max_tool_turns: Math.max(1, Math.min(40, Number($('cfgMaxTurns').value) || 18)),
      });
      toast('通用设置已保存', 'ok');
    });

    // Lightbox & Escape key
    $('btnCloseLightbox').addEventListener('click', () => $('lightbox').classList.add('hidden'));
    $('lightbox').addEventListener('click', (e) => { if (e.target === $('lightbox')) $('lightbox').classList.add('hidden'); });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        $('lightbox').classList.add('hidden');
        $('createSwfModal').classList.add('hidden');
        closeHub();
      }
    });
  }

  wireEvents();
  bootstrap();
})();
