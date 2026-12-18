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
      active_mode: 'api',
      active_provider_id: null,
      active_cli_id: null,
      max_tool_turns: 18,
      global_proxy_url: null,
      recent_workspaces: [],
      providers: [],
      clis: [],
    },
    workspaces: [],
    activeWorkspaceId: null,
    codeUnits: [],
    sessions: [],
    activeSessionId: null,
    detectedClis: [],
    envKeys: [],
    activity: [],
    unreadActivity: 0,
    inspectorTab: 'preview',
    inspectorOpen: true,
    activeCodeUri: null,
    activeCodeText: '',
    // Running chat stream state
    running: false,
    activeRunId: null,
    activeAbort: null,
    streamingMsg: null,
    // Connection hub editor selections
    editingProviderId: null,
    editingCliId: null,
  };

  const $ = (id) => document.getElementById(id);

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

    // Inline code
    src = src.replace(/`([^`\n]+)`/g, '<code>$1</code>');
    // Bold & italic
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
      state.detectedClis = data.detected_clis || [];
      state.envKeys = data.env_keys || [];
      state.activity = data.recent_activity || [];

      if (state.workspaces.length > 0 && !state.activeWorkspaceId) {
        state.activeWorkspaceId = state.workspaces[0].workspace_id;
      }
      if (state.sessions.length > 0 && !state.activeSessionId) {
        state.activeSessionId = state.sessions[0].id;
      }

      $('appVersion').textContent = `v${state.version} · SWF Engine`;
      const port = state.mcpUrl.match(/:(\d+)\//)?.[1] || '';
      $('mcpPortLabel').textContent = port ? `MCP :${port}` : 'MCP Live';
      $('hubMcpUrl').textContent = state.mcpUrl;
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
          if (state.activeWorkspaceId) loadCodeUnits();
        } else if (msg.type === 'mcp_activity' && msg.entry) {
          state.activity.unshift(msg.entry);
          if (state.activity.length > 60) state.activity.pop();
          if (state.inspectorTab !== 'activity') {
            state.unreadActivity++;
          }
          renderActivity();
        }
      } catch { /* ignore heartbeat/noise */ }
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
  }

  function renderTopbar() {
    const mode = state.config.active_mode || 'api';
    $('modeBtnApi').classList.toggle('active', mode === 'api');
    $('modeBtnCli').classList.toggle('active', mode === 'cli');

    const sel = $('activeEngineSelect');
    sel.innerHTML = '';

    if (mode === 'api') {
      if (state.config.providers.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = '未配置 API Key — 点击右侧添加 →';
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
    } else {
      if (state.config.clis.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = '未链接本地 CLI — 点击右侧链接 →';
        sel.appendChild(opt);
      } else {
        for (const c of state.config.clis) {
          const opt = document.createElement('option');
          opt.value = c.id;
          opt.textContent = `⌘ ${c.name} (${c.command})`;
          if (c.id === state.config.active_cli_id) opt.selected = true;
          sel.appendChild(opt);
        }
      }
    }

    $('app').classList.toggle('inspector-collapsed', !state.inspectorOpen);
  }

  function renderWorkspaces() {
    // Recent select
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
            <span class="pill pill-amber">${escapeHtml(vm)}</span>
            <span class="pill">r${ws.head_revision}</span>
          </div>
        </div>
        <div class="ws-meta">
          ${ov.movie_count || 0} 影片 · ${ov.total_symbols || 0} 符号 · ${(ov.total_as3_classes || 0) + (ov.total_as2_units || 0)} 代码单元
        </div>
        <div class="ws-actions">
          <button class="btn btn-secondary" data-act="render">渲染</button>
          <button class="btn btn-secondary" data-act="verify">校验</button>
          <button class="btn btn-secondary" data-act="save">保存</button>
          <button class="btn btn-ghost" data-act="close" title="关闭工作区">✕</button>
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
        <span class="unit-name" title="${escapeHtml(uri)}">${escapeHtml(label)}</span>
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
        <button class="session-del" title="删除会话">✕</button>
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
    const hasCli = state.config.clis.length > 0;
    const availableDetected = state.detectedClis.filter((d) => d.available);

    const detectedHtml = availableDetected.length > 0
      ? availableDetected.map((d) => {
          const linked = state.config.clis.some((c) => c.preset === d.preset);
          return `
            <div class="cli-quick-row">
              <div style="min-width:0">
                <div style="font-weight:600;font-size:12.5px">⌘ ${escapeHtml(d.name)}</div>
                <div class="text-muted mono" style="font-size:11px;overflow:hidden;text-overflow:ellipsis">${escapeHtml(d.version || d.resolved_path || d.binary_name)}</div>
              </div>
              <button class="btn ${linked ? 'btn-secondary' : 'btn-primary'} btn-xs quick-link-cli" data-preset="${escapeHtml(d.preset)}">
                ${linked ? '切换到此 CLI' : '一键链接'}
              </button>
            </div>
          `;
        }).join('')
      : `<div class="text-muted">未在常见 PATH 中检测到 claude / codex / gemini，可点击下方手动指定路径或自定义 CLI。</div>`;

    container.innerHTML = `
      <div class="welcome-hero">
        <h1>Afdec Studio</h1>
        <p>填写自己的 API Key，或直接链接本机 AI CLI，实时反编译、预览与修改 Flash SWF</p>
      </div>
      <div class="onboard-grid">
        <div class="onboard-card">
          <h3>🔑 填写自己的 API Key ${hasApi ? '<span class="pill pill-green">已配置</span>' : ''}</h3>
          <p>支持 OpenAI、DeepSeek、Anthropic Claude、Google Gemini、OpenRouter、Ollama 及任意兼容接口，直驱 Afdec 全部 28 个语义工具。</p>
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
          <h3>⌘ 链接自己的本机 CLI ${hasCli ? '<span class="pill pill-cyan">已链接</span>' : ''}</h3>
          <p>直接桥接本机 Coding CLI，自动挂载到 Afdec Studio 实时共享 MCP 引擎，工具调用与 SWF 渲染实时同步到界面。</p>
          ${detectedHtml}
          <div class="spacer"></div>
          <button class="btn btn-secondary btn-sm" id="btnOnboardCli">管理 / 添加自定义 CLI</button>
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
    container.querySelectorAll('.quick-link-cli').forEach((btn) => {
      btn.addEventListener('click', () => quickEnableDetectedCli(btn.dataset.preset));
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
        st.textContent = `● ${m.status}`;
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
          const pillClass = step.running ? 'pill-cyan' : (step.ok ? 'pill-green' : 'pill-red');
          const statusLabel = step.running ? '执行中…' : (step.ok ? `${step.duration_ms}ms` : '失败');
          det.innerHTML = `
            <summary>
              <span class="tool-card-left"><span>⚙</span><strong>${escapeHtml(step.name)}</strong></span>
              <span class="pill ${pillClass}">${escapeHtml(statusLabel)}</span>
            </summary>
            <div class="tool-card-body">
              <div class="text-muted">参数：</div>
              <pre>${escapeHtml(JSON.stringify(step.arguments ?? {}, null, 2))}</pre>
              ${step.error ? `<div class="text-muted" style="color:var(--red)">错误：${escapeHtml(step.error)}</div>` : ''}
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
    if (ws) {
      const alias = ws.overview?.movies?.[0]?.alias || `#${ws.workspace_id}`;
      wsPill.textContent = `SWF: ${alias} (r${ws.head_revision})`;
    } else {
      wsPill.textContent = '未打开 SWF';
    }

    const mode = state.config.active_mode;
    const hint = $('composerModeHint');
    if (mode === 'api') {
      const p = state.config.providers.find((x) => x.id === state.config.active_provider_id);
      hint.textContent = p ? `API 直连 · ${p.name} / ${p.model}` : '请先配置 API Key';
    } else {
      const c = state.config.clis.find((x) => x.id === state.config.active_cli_id);
      hint.textContent = c ? `本地 CLI 桥接 · ${c.name} (共享 MCP)` : '请先链接本地 CLI';
    }

    // Context-aware starter chips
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
      list.innerHTML = '<div class="text-muted" style="padding:10px">暂无引擎调用记录。通过 API 或本地 CLI 调用工具后将实时显示在这里。</div>';
      return;
    }
    for (const item of state.activity) {
      const div = document.createElement('div');
      div.className = 'activity-item';
      const srcPill = item.source === 'mcp_client'
        ? '<span class="pill pill-cyan">MCP/CLI</span>'
        : '<span class="pill">Studio</span>';
      const okPill = item.ok
        ? `<span class="pill pill-green">${item.duration_ms}ms</span>`
        : '<span class="pill pill-red">ERR</span>';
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
      const img = document.createElement('img');
      img.src = `data:image/png;base64,${b64}`;
      img.alt = rawTarget;
      img.addEventListener('click', () => openLightbox(img.src, `${rawTarget} · Frame ${frame}`));
      const wrap = $('previewCanvasWrap');
      wrap.innerHTML = '';
      wrap.appendChild(img);
      const r = res.result || {};
      $('previewMeta').textContent = `${r.width_px || '?'}×${r.height_px || '?'} px · ${r.child_boxes?.length ?? 0} 组件 · ${res.duration_ms}ms`;
    } catch (e) {
      $('previewCanvasWrap').innerHTML = `<div class="preview-placeholder" style="color:var(--red)">渲染失败：${escapeHtml(e.message)}</div>`;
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

    const mode = state.config.active_mode || 'api';
    if (mode === 'api' && !state.config.active_provider_id) {
      toast('请先填写并保存一个 API Key 配置', 'err');
      openHub('api');
      return;
    }
    if (mode === 'cli' && !state.config.active_cli_id) {
      toast('请先链接并启用一个本地 CLI', 'err');
      openHub('cli');
      return;
    }

    let sess = getActiveSession();
    if (!sess) {
      await createNewSession();
      sess = getActiveSession();
    }

    input.value = '';
    autoResizeTextarea();

    // Optimistically push user message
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
      engine_label: mode === 'api' ? 'API Agent' : 'Local CLI',
      content: '',
      thinking: '',
      status: mode === 'cli' ? '正在启动本地 CLI…' : '正在连接模型…',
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
          mode,
          provider_id: state.config.active_provider_id,
          cli_id: state.config.active_cli_id,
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

  // ==================== Connection Hub (API Keys & Local CLIs) ====================

  function openHub(tab = 'api') {
    $('hubModal').classList.remove('hidden');
    switchHubTab(tab);
    renderHubProviders();
    renderHubClis();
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
  }

  function renderHubProviders() {
    const list = $('providerList');
    list.innerHTML = '';

    // Env key quick chips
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
            ${isActive ? '<span class="pill pill-green">当前</span>' : ''}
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
    renderHubProvidersListHighlight();
  }

  function renderHubProvidersListHighlight() {
    // Lightweight re-render of profile list selection
    const list = $('providerList');
    const items = list.querySelectorAll('.profile-item');
    state.config.providers.forEach((p, idx) => {
      if (items[idx]) items[idx].classList.toggle('selected', p.id === state.editingProviderId);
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
        ? `✓ ${res.message}${res.preview ? ` — 回复：${res.preview}` : ''}`
        : `✕ ${res.message}`;
    } catch (e) {
      banner.className = 'test-banner err';
      banner.textContent = `✕ ${e.message}`;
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

  // ==================== CLI Hub Logic ====================

  function renderHubClis() {
    const grid = $('detectedCliGrid');
    grid.innerHTML = '';
    for (const d of state.detectedClis) {
      const linked = state.config.clis.find((c) => c.preset === d.preset);
      const card = document.createElement('div');
      card.className = `detected-card ${d.available ? 'available' : ''}`;
      card.innerHTML = `
        <div class="detected-info">
          <div class="detected-name">
            <span class="dot ${d.available ? 'dot-live' : 'dot-off'}"></span>
            <span>${escapeHtml(d.name)}</span>
          </div>
          <div class="detected-path" title="${escapeHtml(d.resolved_path || '')}">
            ${d.available ? escapeHtml(d.version || d.resolved_path) : `未检测到 \`${escapeHtml(d.binary_name)}\``}
          </div>
        </div>
        <button class="btn ${d.available ? 'btn-primary' : 'btn-secondary'} btn-xs">
          ${linked ? '使用此 CLI' : (d.available ? '一键链接' : '手动配置')}
        </button>
      `;
      card.querySelector('button').addEventListener('click', () => {
        if (d.available) {
          quickEnableDetectedCli(d.preset);
        } else {
          loadCliForm({
            id: '',
            name: d.name,
            preset: d.preset,
            command: d.binary_name,
            args_template: [],
            extra_args: [],
            working_dir: '',
            prompt_via_stdin: false,
            env: {},
            enabled: true,
          });
        }
      });
      grid.appendChild(card);
    }

    const list = $('cliProfileList');
    list.innerHTML = '';
    if (state.config.clis.length === 0) {
      list.innerHTML = '<div class="text-muted" style="padding:8px">点击上方「一键链接」或添加自定义 CLI</div>';
    } else {
      for (const c of state.config.clis) {
        const isActive = c.id === state.config.active_cli_id;
        const isSel = c.id === state.editingCliId;
        const item = document.createElement('div');
        item.className = `profile-item ${isSel ? 'selected' : ''}`;
        item.innerHTML = `
          <div class="profile-item-title">
            <span>⌘ ${escapeHtml(c.name)}</span>
            ${isActive ? '<span class="pill pill-cyan">当前</span>' : ''}
          </div>
          <div class="profile-item-sub">${escapeHtml(c.command)}</div>
        `;
        item.addEventListener('click', () => loadCliForm(c));
        list.appendChild(item);
      }
    }

    if (!state.editingCliId && state.config.clis.length > 0 && !$('cliName').value) {
      const active = state.config.clis.find((x) => x.id === state.config.active_cli_id) || state.config.clis[0];
      loadCliForm(active);
    }
  }

  async function quickEnableDetectedCli(preset) {
    const existing = state.config.clis.find((c) => c.preset === preset);
    if (existing) {
      await updateGlobalConfig({ active_mode: 'cli', active_cli_id: existing.id });
      loadCliForm(existing);
      renderHubClis();
      toast(`已切换到本地 CLI「${existing.name}」`, 'ok');
      return;
    }
    const det = state.detectedClis.find((d) => d.preset === preset);
    if (!det) return;
    try {
      const res = await api('POST', '/api/clis', {
        id: det.id_hint,
        name: det.name,
        preset: det.preset,
        command: det.resolved_path || det.binary_name,
        args_template: [],
        extra_args: [],
        working_dir: null,
        prompt_via_stdin: false,
        env: {},
        enabled: true,
        set_active: true,
      });
      state.config = res.config;
      state.editingCliId = res.id;
      renderHubClis();
      renderAll();
      toast(`已链接并启用「${det.name}」`, 'ok');
    } catch (e) {
      toast(`链接失败：${e.message}`, 'err');
    }
  }

  function loadCliForm(c) {
    state.editingCliId = c && c.id ? c.id : null;
    $('cliId').value = c && c.id ? c.id : '';
    $('cliName').value = c ? c.name : '';
    $('cliPreset').value = c ? (c.preset || 'custom') : 'custom';
    $('cliCommand').value = c ? c.command : '';
    $('cliArgsTemplate').value = c && c.args_template ? c.args_template.join('\n') : '';
    $('cliExtraArgs').value = c && c.extra_args ? c.extra_args.join(' ') : '';
    $('cliWorkDir').value = c && c.working_dir ? c.working_dir : '';
    $('cliStdinPrompt').checked = !!(c && c.prompt_via_stdin);
    const envLines = c && c.env ? Object.entries(c.env).map(([k, v]) => `${k}=${v}`).join('\n') : '';
    $('cliEnvInput').value = envLines;
    $('btnDeleteCli').classList.toggle('hidden', !(c && c.id));
    $('cliTestBanner').classList.add('hidden');
    syncCliPresetFields();
    renderHubClis();
  }

  function syncCliPresetFields() {
    const isCustom = $('cliPreset').value === 'custom';
    $('cliCustomArgsWrap').classList.toggle('hidden', !isCustom);
  }

  function collectCliDraft() {
    const env = {};
    for (const line of $('cliEnvInput').value.split('\n')) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const idx = trimmed.indexOf('=');
      if (idx > 0) {
        env[trimmed.slice(0, idx).trim()] = trimmed.slice(idx + 1).trim();
      }
    }
    const argsTemplate = $('cliArgsTemplate').value
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);
    const extraArgs = $('cliExtraArgs').value
      .trim()
      .split(/\s+/)
      .filter(Boolean);

    return {
      id: $('cliId').value.trim() || null,
      name: $('cliName').value.trim(),
      preset: $('cliPreset').value,
      command: $('cliCommand').value.trim(),
      args_template: argsTemplate,
      extra_args: extraArgs,
      working_dir: $('cliWorkDir').value.trim() || null,
      prompt_via_stdin: $('cliStdinPrompt').checked,
      env,
      enabled: true,
      set_active: true,
    };
  }

  async function saveCliForm() {
    const draft = collectCliDraft();
    if (!draft.name || !draft.command) {
      toast('请填写 CLI 名称和可执行命令/路径', 'err');
      return;
    }
    try {
      const res = await api('POST', '/api/clis', draft);
      state.config = res.config;
      state.editingCliId = res.id;
      const saved = state.config.clis.find((x) => x.id === res.id);
      if (saved) loadCliForm(saved);
      renderAll();
      toast(`已保存并启用 CLI「${draft.name}」`, 'ok');
    } catch (e) {
      toast(`保存失败：${e.message}`, 'err');
    }
  }

  async function testCliDraft() {
    const draft = collectCliDraft();
    if (!draft.command) {
      toast('请先填写 CLI 命令或路径', 'err');
      return;
    }
    const banner = $('cliTestBanner');
    banner.className = 'test-banner';
    banner.textContent = '正在检测本机 CLI 可执行性与版本…';
    banner.classList.remove('hidden');
    try {
      const res = await api('POST', '/api/clis/test', { ...draft, id: draft.id || 'probe' });
      banner.className = `test-banner ${res.ok ? 'ok' : 'err'}`;
      banner.textContent = res.ok
        ? `✓ ${res.message} (${res.resolved_path})`
        : `✕ ${res.message}`;
    } catch (e) {
      banner.className = 'test-banner err';
      banner.textContent = `✕ ${e.message}`;
    }
  }

  async function deleteCurrentCli() {
    const id = $('cliId').value.trim();
    if (!id) return;
    try {
      const res = await api('DELETE', `/api/clis/${encodeURIComponent(id)}`);
      state.config = res.config;
      state.editingCliId = null;
      loadCliForm(state.config.clis[0] || null);
      renderAll();
      toast('已删除该 CLI 配置');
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
    $('mcpCopyPill').addEventListener('click', () => copyText(state.mcpUrl, `已复制共享 MCP 地址：${state.mcpUrl}`));
    $('btnCopyMcpUrl').addEventListener('click', () => copyText(state.mcpUrl, `已复制共享 MCP 地址：${state.mcpUrl}`));

    // Mode switch & active engine selector
    $('modeBtnApi').addEventListener('click', () => updateGlobalConfig({ active_mode: 'api' }));
    $('modeBtnCli').addEventListener('click', () => updateGlobalConfig({ active_mode: 'cli' }));
    $('activeEngineSelect').addEventListener('change', (e) => {
      const val = e.target.value || null;
      if (state.config.active_mode === 'api') {
        updateGlobalConfig({ active_provider_id: val });
      } else {
        updateGlobalConfig({ active_cli_id: val });
      }
    });

    $('btnOpenHub').addEventListener('click', () => openHub(state.config.active_mode || 'api'));
    $('btnCloseHub').addEventListener('click', closeHub);
    $('hubModal').addEventListener('click', (e) => { if (e.target === $('hubModal')) closeHub(); });
    document.querySelectorAll('.hub-tab').forEach((b) => {
      b.addEventListener('click', () => switchHubTab(b.dataset.hubTab));
    });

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

    // CLI Hub Controls
    $('btnRescanClis').addEventListener('click', async () => {
      try {
        const res = await api('GET', '/api/clis/detect');
        state.detectedClis = res.detected_clis || [];
        renderHubClis();
        toast('已重新扫描本机 CLI', 'ok');
      } catch (e) { toast(e.message, 'err'); }
    });
    $('btnNewCli').addEventListener('click', () => loadCliForm({
      id: '',
      name: '',
      preset: 'custom',
      command: '',
      args_template: ['--mcp-config', '{{mcp_config_file}}', '-p', '{{prompt}}'],
      extra_args: [],
      working_dir: '',
      prompt_via_stdin: false,
      env: {},
      enabled: true,
    }));
    $('cliPreset').addEventListener('change', syncCliPresetFields);
    $('btnPickCliBin').addEventListener('click', async () => {
      try {
        const res = await api('POST', '/api/picker', { kind: 'binary' });
        if (res.path) $('cliCommand').value = res.path;
      } catch (e) { toast(e.message, 'err'); }
    });
    $('btnPickCliWorkDir').addEventListener('click', async () => {
      try {
        const res = await api('POST', '/api/picker', { kind: 'folder' });
        if (res.path) $('cliWorkDir').value = res.path;
      } catch (e) { toast(e.message, 'err'); }
    });
    document.querySelectorAll('.placeholder-chips .mini-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        const ta = $('cliArgsTemplate');
        const sep = ta.value && !ta.value.endsWith('\n') ? '\n' : '';
        ta.value = `${ta.value}${sep}${chip.dataset.ph}`;
        ta.focus();
      });
    });
    $('btnTestCli').addEventListener('click', testCliDraft);
    $('btnSaveCli').addEventListener('click', saveCliForm);
    $('btnDeleteCli').addEventListener('click', deleteCurrentCli);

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
