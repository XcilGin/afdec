//! Single-port local HTTP/1.1 + SSE server hosting:
//! - `/` & static Studio workbench assets (embedded via `include_str!`)
//! - `/api/*` token-authenticated Studio APIs (API Key CRUD/test/models, CLI bridge/detect/test,
//!   workspaces, native picker, 28-tool proxy, streaming chat, live SSE sync)
//! - `/mcp` & `/sse` live Streamable HTTP MCP endpoint sharing the exact same `DaemonCore` (`Engine`).

use crate::agent::{run_chat_turn, AgentEvent, ChatTurnRequest};
use crate::cli_bridge::{detect_local_clis, test_cli_profile};
use crate::config::{
    generate_id, generate_launch_token, now_ms, ApiProviderProfile, ChatMode, ChatSession,
    CliPresetKind, CliProfile, ProviderKind, SessionStore, StudioConfig,
};
use crate::llm::{fetch_provider_models, test_provider_connection, CancelController};
use crate::picker::{pick_path, PickerKind};
use afdec_daemon::io_prim::{write_all_and_flush, FrameBuffer, HttpRequest};
use afdec_daemon::{
    dispatch_tool_scoped, handle_mcp_http_request, is_allowed_local_origin, DaemonCore,
    ToolObservation,
};
use afdec_engine::afdec_core::{ClientScopeId, WorkspaceId};
use afdec_engine::{CancellationToken, Engine, WorkspaceOpenRequest};
use afdec_proto::{RpcId, ToolId};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, mpsc};

const INDEX_HTML: &str = include_str!("assets/index.html");
const STYLE_CSS: &str = include_str!("assets/style.css");
const APP_JS: &str = include_str!("assets/app.js");

/// Startup options for `afdec ui`.
#[derive(Debug, Clone)]
pub struct StudioOptions {
    pub addr: String,
    pub open_browser: bool,
    pub print_url_json: bool,
    pub initial_workspace: Option<PathBuf>,
    pub auth_required: bool,
}

impl Default for StudioOptions {
    fn default() -> Self {
        Self {
            addr: "127.0.0.1:8788".to_owned(),
            open_browser: true,
            print_url_json: false,
            initial_workspace: None,
            auth_required: true,
        }
    }
}

pub struct ActiveRunHandle {
    pub cancel_ctrl: CancelController,
    pub cancel_tok: CancellationToken,
}

/// Shared state owned by the running Afdec Studio server.
pub struct StudioState {
    pub core: Arc<DaemonCore>,
    pub token: String,
    pub auth_required: bool,
    pub mcp_url: String,
    pub afdec_bin: PathBuf,
    pub config: Mutex<StudioConfig>,
    pub sessions: Mutex<SessionStore>,
    pub active_runs: Mutex<FxHashMap<String, ActiveRunHandle>>,
    pub event_bus: broadcast::Sender<String>,
    pub tool_obs_bus: broadcast::Sender<ToolObservation>,
    pub recent_activity: Mutex<VecDeque<Value>>,
}

impl StudioState {
    pub fn record_tool_observation(&self, obs: ToolObservation) {
        let _ = self.tool_obs_bus.send(obs.clone());

        let is_mutating = !obs.tool.is_read_only();
        let entry = json!({
            "id": generate_id("act"),
            "timestamp_ms": now_ms(),
            "tool": obs.tool.mcp_name(),
            "rpc_method": obs.tool.rpc_method(),
            "scope_id": obs.scope_id,
            "source": if obs.scope_id == ClientScopeId::DEFAULT.0 { "studio" } else { "mcp_client" },
            "ok": obs.ok,
            "duration_ms": obs.duration_ms,
            "arguments": obs.arguments,
            "error": obs.error_message,
            "has_image": obs.image_png_base64.is_some(),
            "image_png_base64": obs.image_png_base64,
        });

        {
            let mut q = self
                .recent_activity
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            q.push_front(entry.clone());
            while q.len() > 60 {
                q.pop_back();
            }
        }

        let act_event = json!({
            "type": "mcp_activity",
            "entry": entry,
        });
        if let Ok(s) = serde_json::to_string(&act_event) {
            let _ = self.event_bus.send(s);
        }

        if is_mutating {
            self.broadcast_workspaces_changed();
        }
    }

    pub fn broadcast_workspaces_changed(&self) {
        let payload = json!({
            "type": "workspace_changed",
            "workspaces": list_workspace_summaries(&self.core.engine),
        });
        if let Ok(s) = serde_json::to_string(&payload) {
            let _ = self.event_bus.send(s);
        }
    }
}

/// Binds the Afdec Studio server, returning the bound address, URL, and ready `TcpListener`.
pub async fn bind_studio_server(
    core: Arc<DaemonCore>,
    opts: &StudioOptions,
) -> io::Result<(TcpListener, SocketAddr, Arc<StudioState>)> {
    let listener = match TcpListener::bind(&opts.addr).await {
        Ok(l) => l,
        Err(e) if opts.addr == "127.0.0.1:8788" => {
            eprintln!("[afdec ui] default port 8788 busy ({e}); binding ephemeral 127.0.0.1:0");
            TcpListener::bind("127.0.0.1:0").await?
        }
        Err(e) => return Err(e),
    };
    let local_addr = listener.local_addr()?;
    let token = generate_launch_token();
    let mcp_url = format!("http://{local_addr}/mcp");
    let afdec_bin = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("afdec"));

    let mut cfg = StudioConfig::load();
    let mut sessions = SessionStore::load();
    if sessions.sessions.is_empty() {
        sessions.sessions.push(ChatSession::new("新对话"));
    }

    // Pre-open initial workspace if requested via `--workspace`
    if let Some(ref init_ws) = opts.initial_workspace {
        match core.engine.workspace_open(
            &WorkspaceOpenRequest {
                path: init_ws.clone(),
                max_depth: 8,
                alias: None,
            },
            None,
        ) {
            Ok(_) => {
                cfg.push_recent_workspace(&init_ws.to_string_lossy());
                let _ = cfg.save();
            }
            Err(e) => {
                eprintln!(
                    "[afdec ui] warning: failed to open initial workspace `{}`: {e}",
                    init_ws.display()
                );
            }
        }
    }

    let (event_bus, _) = broadcast::channel(128);
    let (tool_obs_bus, _) = broadcast::channel(128);

    let state = Arc::new(StudioState {
        core: Arc::clone(&core),
        token,
        auth_required: opts.auth_required,
        mcp_url,
        afdec_bin,
        config: Mutex::new(cfg),
        sessions: Mutex::new(sessions),
        active_runs: Mutex::new(FxHashMap::default()),
        event_bus,
        tool_obs_bus,
        recent_activity: Mutex::new(VecDeque::new()),
    });

    // Wire DaemonCore's live tool observer so external/bridged MCP calls sync the Studio UI instantly.
    let state_weak = Arc::downgrade(&state);
    core.set_tool_observer(Some(Arc::new(move |obs| {
        if let Some(st) = state_weak.upgrade() {
            st.record_tool_observation(obs);
        }
    })));

    Ok((listener, local_addr, state))
}

/// Runs the Afdec Studio server until terminated.
pub async fn run_studio(opts: StudioOptions) -> io::Result<()> {
    let core = DaemonCore::new(Arc::new(Engine::new()));
    let (listener, local_addr, state) = bind_studio_server(core, &opts).await?;

    let launch_url = if state.auth_required {
        format!("http://{local_addr}/?token={}", state.token)
    } else {
        format!("http://{local_addr}/")
    };

    if opts.print_url_json {
        let info = json!({
            "url": launch_url,
            "mcp_url": state.mcp_url,
            "port": local_addr.port(),
            "token": state.token,
        });
        println!("{info}");
        let _ = io::Write::flush(&mut io::stdout());
    } else {
        eprintln!("╔══════════════════════════════════════════════════════════════════╗");
        eprintln!("║  Afdec Studio is running                                        ║");
        eprintln!("║  Web UI : {launch_url}");
        eprintln!("║  MCP    : {}", state.mcp_url);
        eprintln!("╚══════════════════════════════════════════════════════════════════╝");
    }

    if opts.open_browser {
        open_in_default_browser(&launch_url);
    }

    serve_studio_listener(state, listener).await
}

pub async fn serve_studio_listener(state: Arc<StudioState>, listener: TcpListener) -> io::Result<()> {
    loop {
        let (stream, _peer) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let st = Arc::clone(&state);
        tokio::spawn(async move {
            if let Err(e) = handle_connection(st, stream).await {
                eprintln!("[afdec ui] connection error: {e}");
            }
        });
    }
}

fn open_in_default_browser(url: &str) {
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = std::process::Command::new("rundll32.exe")
            .args(["url.dll,FileProtocolHandler", url])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
}

async fn handle_connection(state: Arc<StudioState>, mut stream: TcpStream) -> io::Result<()> {
    let mut buf = FrameBuffer::new();
    let req = match buf.read_http_request(&mut stream).await {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) if e.kind() == io::ErrorKind::InvalidData => {
            let body = json!({ "error": e.to_string() }).to_string();
            let resp = format_studio_response(
                "400 Bad Request",
                "application/json; charset=utf-8",
                &[],
                body.as_bytes(),
            );
            return write_all_and_flush(&mut stream, &resp).await;
        }
        Err(e) => return Err(e),
    };

    let path_clean = req.path.split('?').next().unwrap_or("/").to_owned();

    // 1. Live Streamable HTTP MCP endpoint sharing the exact same `DaemonCore`
    if matches!(path_clean.as_str(), "/mcp" | "/sse") {
        return handle_mcp_http_request(Arc::clone(&state.core), req, &mut stream).await;
    }

    // 2. Strict localhost Origin protection for all Studio UI & API routes
    if let Some(origin) = req.header("origin") {
        if !is_allowed_local_origin(origin) {
            let resp = format_studio_response(
                "403 Forbidden",
                "application/json; charset=utf-8",
                &[],
                br#"{"error":"forbidden_origin"}"#,
            );
            return write_all_and_flush(&mut stream, &resp).await;
        }
    }

    if req.method == "OPTIONS" {
        let resp = format_studio_response("204 No Content", "text/plain", &[], b"");
        return write_all_and_flush(&mut stream, &resp).await;
    }

    // 3. Embedded static UI assets
    if req.method == "GET" && path_clean == "/app.css" {
        let resp = format_studio_response(
            "200 OK",
            "text/css; charset=utf-8",
            &[("Cache-Control", "no-cache")],
            STYLE_CSS.as_bytes(),
        );
        return write_all_and_flush(&mut stream, &resp).await;
    }
    if req.method == "GET" && path_clean == "/app.js" {
        let resp = format_studio_response(
            "200 OK",
            "application/javascript; charset=utf-8",
            &[("Cache-Control", "no-cache")],
            APP_JS.as_bytes(),
        );
        return write_all_and_flush(&mut stream, &resp).await;
    }
    if req.method == "GET" && (path_clean == "/" || path_clean == "/index.html") {
        if state.auth_required && !is_authorized(&state, &req) {
            let html = r#"<!doctype html><html><head><meta charset="utf-8"><title>Afdec Studio</title></head>
<body style="background:#0b0d11;color:#e5e7eb;font-family:-apple-system,sans-serif;display:flex;align-items:center;justify-content:center;height:100vh;margin:0">
<div style="max-width:440px;padding:28px;border-radius:14px;background:#141821;border:1px solid rgba(255,255,255,.1)">
<h2 style="margin:0 0 10px;color:#f59e0b">需要会话令牌</h2>
<p style="margin:0;line-height:1.6;color:#9ca3af">请使用终端中 <code>afdec ui</code> 打印的完整链接（包含 <code>?token=...</code>）或直接通过 <strong>Afdec Studio.app</strong> 打开。</p>
</div></body></html>"#;
            let resp = format_studio_response(
                "401 Unauthorized",
                "text/html; charset=utf-8",
                &[],
                html.as_bytes(),
            );
            return write_all_and_flush(&mut stream, &resp).await;
        }
        let cookie = format!(
            "afdec_session={}; Path=/; HttpOnly; SameSite=Strict",
            state.token
        );
        let resp = format_studio_response(
            "200 OK",
            "text/html; charset=utf-8",
            &[
                ("Cache-Control", "no-cache"),
                ("Set-Cookie", &cookie),
            ],
            INDEX_HTML.as_bytes(),
        );
        return write_all_and_flush(&mut stream, &resp).await;
    }

    // 4. Token-protected `/api/*` endpoints
    if path_clean.starts_with("/api/") {
        if state.auth_required && !is_authorized(&state, &req) {
            return write_json(&mut stream, "401 Unauthorized", &json!({ "error": "unauthorized" })).await;
        }
        return handle_api_request(state, req, &path_clean, &mut stream).await;
    }

    write_json(&mut stream, "404 Not Found", &json!({ "error": "not_found" })).await
}

fn is_authorized(state: &StudioState, req: &HttpRequest) -> bool {
    if !state.auth_required {
        return true;
    }
    if let Some(h) = req.header("x-afdec-token") {
        if h.trim() == state.token {
            return true;
        }
    }
    if let Some(q) = query_param(&req.path, "token") {
        if q == state.token {
            return true;
        }
    }
    for (k, v) in &req.headers {
        if k == "cookie" {
            for part in v.split(';') {
                if let Some((ck, cv)) = part.trim().split_once('=') {
                    if ck.trim() == "afdec_session" && cv.trim() == state.token {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn query_param(full_path: &str, key: &str) -> Option<String> {
    let qs = full_path.split_once('?')?.1;
    for pair in qs.split('&') {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if k == key {
            return Some(percent_decode(v));
        }
    }
    None
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn format_studio_response(
    status: &str,
    content_type: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> Vec<u8> {
    let mut head = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Length: {}\r\n\
         Content-Type: {content_type}\r\n\
         X-Frame-Options: DENY\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Referrer-Policy: no-referrer\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    let mut out = Vec::with_capacity(head.len() + body.len());
    out.extend_from_slice(head.as_bytes());
    out.extend_from_slice(body);
    out
}

async fn write_json(stream: &mut TcpStream, status: &str, val: &Value) -> io::Result<()> {
    let body = serde_json::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    let resp = format_studio_response(status, "application/json; charset=utf-8", &[], &body);
    write_all_and_flush(stream, &resp).await
}

fn parse_body_json<T: serde::de::DeserializeOwned>(req: &HttpRequest) -> Result<T, String> {
    serde_json::from_slice(&req.body).map_err(|e| format!("invalid JSON payload: {e}"))
}

pub fn list_workspace_summaries(engine: &Engine) -> Vec<Value> {
    let mut ids = engine.list_workspaces();
    ids.sort_by_key(|w| w.0);
    let mut out = Vec::with_capacity(ids.len());
    for ws_id in ids {
        let Ok(status) = engine.workspace_detailed_status(ws_id) else {
            continue;
        };
        let Ok(overview) = engine.workspace_overview(ws_id, None) else {
            continue;
        };
        let root_path = engine
            .with_workspace_graph(ws_id, |g| {
                Ok(g.root_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()))
            })
            .ok()
            .flatten();
        out.push(json!({
            "workspace_id": ws_id.0,
            "root_path": root_path,
            "head_revision": status.head_revision.0,
            "status": status.status,
            "active_transactions": status.active_transactions,
            "memory_bytes": status.memory_bytes,
            "revision_history": status.revision_history,
            "overview": overview,
        }));
    }
    out
}

#[derive(Deserialize)]
struct ConfigUpdatePayload {
    active_mode: Option<ChatMode>,
    active_provider_id: Option<Option<String>>,
    active_cli_id: Option<Option<String>>,
    max_tool_turns: Option<u32>,
    global_proxy_url: Option<Option<String>>,
}

#[derive(Deserialize)]
struct ProviderUpsertPayload {
    id: Option<String>,
    name: String,
    #[serde(default)]
    kind: ProviderKind,
    base_url: String,
    #[serde(default)]
    api_key: String,
    #[serde(default)]
    keep_existing_key: bool,
    model: String,
    #[serde(default = "default_true_fn")]
    supports_vision: bool,
    #[serde(default = "default_max_tok_fn")]
    max_tokens: u32,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    proxy_url: Option<String>,
    #[serde(default)]
    extra_headers: BTreeMap<String, String>,
    #[serde(default)]
    set_active: bool,
}

fn default_true_fn() -> bool {
    true
}
fn default_max_tok_fn() -> u32 {
    8192
}

#[derive(Deserialize)]
struct ProviderTestPayload {
    id: Option<String>,
    name: Option<String>,
    kind: Option<ProviderKind>,
    base_url: Option<String>,
    api_key: Option<String>,
    model: Option<String>,
    proxy_url: Option<String>,
    #[serde(default)]
    extra_headers: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct CliUpsertPayload {
    id: Option<String>,
    name: String,
    #[serde(default)]
    preset: CliPresetKind,
    command: String,
    #[serde(default)]
    args_template: Vec<String>,
    #[serde(default)]
    extra_args: Vec<String>,
    #[serde(default)]
    working_dir: Option<String>,
    #[serde(default)]
    prompt_via_stdin: bool,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default = "default_true_fn")]
    enabled: bool,
    #[serde(default)]
    set_active: bool,
}

#[derive(Deserialize)]
struct PickerPayload {
    kind: PickerKind,
    default_name: Option<String>,
}

#[derive(Deserialize)]
struct ToolCallPayload {
    tool: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Deserialize)]
struct WorkspaceOpenApiPayload {
    path: String,
    #[serde(default = "default_max_depth")]
    max_depth: u8,
}

fn default_max_depth() -> u8 {
    8
}

#[derive(Deserialize)]
struct WorkspaceCloseApiPayload {
    workspace_id: u64,
}

#[derive(Deserialize)]
struct SessionCreatePayload {
    title: Option<String>,
}

#[derive(Deserialize)]
struct ChatSendPayload {
    session_id: Option<String>,
    message: String,
    mode: Option<ChatMode>,
    provider_id: Option<String>,
    cli_id: Option<String>,
    active_workspace_id: Option<u64>,
}

#[derive(Deserialize)]
struct ChatCancelPayload {
    run_id: String,
}

#[derive(Serialize)]
struct EnvKeyHint {
    var_name: &'static str,
    present: bool,
}

fn detect_env_key_hints() -> Vec<EnvKeyHint> {
    [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
    ]
    .into_iter()
    .map(|var_name| EnvKeyHint {
        var_name,
        present: std::env::var(var_name)
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false),
    })
    .collect()
}

fn resolve_provider_for_probe(
    cfg: &StudioConfig,
    p: ProviderTestPayload,
) -> Result<(ApiProviderProfile, Option<String>), String> {
    let existing = p
        .id
        .as_deref()
        .and_then(|id| cfg.providers.iter().find(|x| x.id == id))
        .cloned();

    let base = match existing {
        Some(mut ex) => {
            if let Some(n) = p.name {
                ex.name = n;
            }
            if let Some(k) = p.kind {
                ex.kind = k;
            }
            if let Some(u) = p.base_url {
                if !u.trim().is_empty() {
                    ex.base_url = u;
                }
            }
            if let Some(k) = p.api_key {
                if !k.trim().is_empty() {
                    ex.api_key = k;
                }
            }
            if let Some(m) = p.model {
                if !m.trim().is_empty() {
                    ex.model = m;
                }
            }
            if p.proxy_url.is_some() {
                ex.proxy_url = p.proxy_url;
            }
            if !p.extra_headers.is_empty() {
                ex.extra_headers = p.extra_headers;
            }
            ex
        }
        None => ApiProviderProfile {
            id: p.id.unwrap_or_else(|| "probe".to_owned()),
            name: p.name.unwrap_or_else(|| "Probe".to_owned()),
            kind: p.kind.unwrap_or(ProviderKind::OpenAiCompat),
            base_url: p
                .base_url
                .ok_or_else(|| "请填写 API Base URL".to_owned())?,
            api_key: p.api_key.unwrap_or_default(),
            model: p.model.unwrap_or_default(),
            supports_vision: true,
            max_tokens: 128,
            temperature: None,
            proxy_url: p.proxy_url,
            extra_headers: p.extra_headers,
        },
    };
    let proxy = cfg.effective_proxy_for(&base);
    Ok((base, proxy))
}

async fn handle_api_request(
    state: Arc<StudioState>,
    req: HttpRequest,
    path: &str,
    stream: &mut TcpStream,
) -> io::Result<()> {
    match (req.method.as_str(), path) {
        ("GET", "/api/bootstrap") => {
            let detected_clis = tokio::task::spawn_blocking(detect_local_clis)
                .await
                .unwrap_or_default();
            let config_view = state
                .config
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .to_view();
            let sessions = state
                .sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .sessions
                .clone();
            let activity: Vec<Value> = state
                .recent_activity
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .cloned()
                .collect();
            let workspaces = list_workspace_summaries(&state.core.engine);

            write_json(
                stream,
                "200 OK",
                &json!({
                    "version": env!("CARGO_PKG_VERSION"),
                    "mcp_url": state.mcp_url,
                    "afdec_bin": state.afdec_bin.to_string_lossy(),
                    "config": config_view,
                    "workspaces": workspaces,
                    "sessions": sessions,
                    "detected_clis": detected_clis,
                    "env_keys": detect_env_key_hints(),
                    "recent_activity": activity,
                }),
            )
            .await
        }

        ("GET", "/api/events") => {
            let mut rx = state.event_bus.subscribe();
            let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n\r\n: afdec-studio-connected\n\n";
            write_all_and_flush(stream, head).await?;
            let mut probe = [0u8; 1];
            loop {
                let ev = tokio::select! {
                    ev = rx.recv() => ev,
                    _ = stream.peek(&mut probe) => break,
                };
                match ev {
                    Ok(payload) => {
                        let frame = format!("data: {payload}\n\n");
                        if write_all_and_flush(stream, frame.as_bytes()).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            Ok(())
        }

        ("GET", "/api/config") => {
            let view = state
                .config
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .to_view();
            write_json(stream, "200 OK", &json!({ "config": view })).await
        }

        ("PUT", "/api/config") => {
            let payload: ConfigUpdatePayload = match parse_body_json(&req) {
                Ok(p) => p,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            let save_res = {
                let mut cfg = state.config.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(m) = payload.active_mode {
                    cfg.active_mode = m;
                }
                if let Some(pid) = payload.active_provider_id {
                    cfg.active_provider_id = pid;
                }
                if let Some(cid) = payload.active_cli_id {
                    cfg.active_cli_id = cid;
                }
                if let Some(turns) = payload.max_tool_turns {
                    cfg.max_tool_turns = turns.clamp(1, 40);
                }
                if let Some(proxy) = payload.global_proxy_url {
                    cfg.global_proxy_url = proxy.filter(|s| !s.trim().is_empty());
                }
                cfg.save().map(|()| cfg.to_view())
            };
            match save_res {
                Ok(view) => write_json(stream, "200 OK", &json!({ "config": view })).await,
                Err(e) => {
                    write_json(
                        stream,
                        "500 Internal Server Error",
                        &json!({ "error": format!("保存配置失败：{e}") }),
                    )
                    .await
                }
            }
        }

        ("POST", "/api/providers") => {
            let p: ProviderUpsertPayload = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            if p.name.trim().is_empty() || p.base_url.trim().is_empty() || p.model.trim().is_empty()
            {
                return write_json(
                    stream,
                    "400 Bad Request",
                    &json!({ "error": "名称、Base URL 和模型名不能为空" }),
                )
                .await;
            }
            let save_res = {
                let mut cfg = state.config.lock().unwrap_or_else(|e| e.into_inner());
                let target_id = p
                    .id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| generate_id("prov"));

                let existing_key = cfg
                    .providers
                    .iter()
                    .find(|x| x.id == target_id)
                    .map(|x| x.api_key.clone())
                    .unwrap_or_default();

                let resolved_key = if p.api_key.trim().is_empty() && p.keep_existing_key {
                    existing_key
                } else {
                    p.api_key.trim().to_owned()
                };

                let entry = ApiProviderProfile {
                    id: target_id.clone(),
                    name: p.name.trim().to_owned(),
                    kind: p.kind,
                    base_url: p.base_url.trim().to_owned(),
                    api_key: resolved_key,
                    model: p.model.trim().to_owned(),
                    supports_vision: p.supports_vision,
                    max_tokens: p.max_tokens.clamp(64, 131072),
                    temperature: p.temperature,
                    proxy_url: p.proxy_url.filter(|s| !s.trim().is_empty()),
                    extra_headers: p.extra_headers,
                };

                if let Some(slot) = cfg.providers.iter_mut().find(|x| x.id == target_id) {
                    *slot = entry;
                } else {
                    cfg.providers.push(entry);
                }

                if p.set_active || cfg.active_provider_id.is_none() {
                    cfg.active_provider_id = Some(target_id.clone());
                    cfg.active_mode = ChatMode::Api;
                }

                cfg.save().map(|()| (target_id, cfg.to_view()))
            };
            match save_res {
                Ok((saved_id, view)) => {
                    write_json(stream, "200 OK", &json!({ "id": saved_id, "config": view })).await
                }
                Err(e) => {
                    write_json(
                        stream,
                        "500 Internal Server Error",
                        &json!({ "error": format!("保存配置失败：{e}") }),
                    )
                    .await
                }
            }
        }

        ("DELETE", p) if p.starts_with("/api/providers/") => {
            let id = percent_decode(p.trim_start_matches("/api/providers/"));
            let view = {
                let mut cfg = state.config.lock().unwrap_or_else(|e| e.into_inner());
                cfg.providers.retain(|x| x.id != id);
                if cfg.active_provider_id.as_deref() == Some(id.as_str()) {
                    cfg.active_provider_id = cfg.providers.first().map(|x| x.id.clone());
                }
                let _ = cfg.save();
                cfg.to_view()
            };
            write_json(stream, "200 OK", &json!({ "config": view })).await
        }

        ("POST", "/api/providers/test") => {
            let p: ProviderTestPayload = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            let resolved = {
                let cfg = state.config.lock().unwrap_or_else(|e| e.into_inner());
                resolve_provider_for_probe(&cfg, p)
            };
            let (profile, proxy) = match resolved {
                Ok(pair) => pair,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            if profile.model.trim().is_empty() {
                return write_json(
                    stream,
                    "400 Bad Request",
                    &json!({ "error": "请先填写模型名称再测试连接" }),
                )
                .await;
            }
            let res = tokio::task::spawn_blocking(move || {
                test_provider_connection(&profile, proxy.as_deref())
            })
            .await
            .unwrap_or_else(|e| crate::llm::ProviderTestResult {
                ok: false,
                latency_ms: 0,
                status_code: 0,
                message: format!("测试任务异常：{e}"),
                preview: None,
            });
            write_json(stream, "200 OK", &json!(res)).await
        }

        ("POST", "/api/providers/models") => {
            let p: ProviderTestPayload = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            let resolved = {
                let cfg = state.config.lock().unwrap_or_else(|e| e.into_inner());
                resolve_provider_for_probe(&cfg, p)
            };
            let (profile, proxy) = match resolved {
                Ok(pair) => pair,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            let res = tokio::task::spawn_blocking(move || {
                fetch_provider_models(&profile, proxy.as_deref())
            })
            .await
            .map_err(|e| format!("拉取模型失败：{e}"))
            .and_then(|r| r);

            match res {
                Ok(models) => write_json(stream, "200 OK", &json!({ "models": models })).await,
                Err(e) => write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            }
        }

        ("GET", "/api/clis/detect") => {
            let detected = tokio::task::spawn_blocking(detect_local_clis)
                .await
                .unwrap_or_default();
            write_json(stream, "200 OK", &json!({ "detected_clis": detected })).await
        }

        ("POST", "/api/clis") => {
            let p: CliUpsertPayload = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            if p.name.trim().is_empty() || p.command.trim().is_empty() {
                return write_json(
                    stream,
                    "400 Bad Request",
                    &json!({ "error": "CLI 名称和可执行命令/路径不能为空" }),
                )
                .await;
            }
            let save_res = {
                let mut cfg = state.config.lock().unwrap_or_else(|e| e.into_inner());
                let target_id = p
                    .id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| generate_id("cli"));
                let entry = CliProfile {
                    id: target_id.clone(),
                    name: p.name.trim().to_owned(),
                    preset: p.preset,
                    command: p.command.trim().to_owned(),
                    args_template: p.args_template,
                    extra_args: p.extra_args,
                    working_dir: p.working_dir.filter(|s| !s.trim().is_empty()),
                    prompt_via_stdin: p.prompt_via_stdin,
                    env: p.env,
                    enabled: p.enabled,
                };
                if let Some(slot) = cfg.clis.iter_mut().find(|x| x.id == target_id) {
                    *slot = entry;
                } else {
                    cfg.clis.push(entry);
                }
                if p.set_active || cfg.active_cli_id.is_none() {
                    cfg.active_cli_id = Some(target_id.clone());
                    if p.set_active {
                        cfg.active_mode = ChatMode::Cli;
                    }
                }
                cfg.save().map(|()| (target_id, cfg.to_view()))
            };
            match save_res {
                Ok((saved_id, view)) => {
                    write_json(stream, "200 OK", &json!({ "id": saved_id, "config": view })).await
                }
                Err(e) => {
                    write_json(
                        stream,
                        "500 Internal Server Error",
                        &json!({ "error": format!("保存 CLI 配置失败：{e}") }),
                    )
                    .await
                }
            }
        }

        ("DELETE", p) if p.starts_with("/api/clis/") => {
            let id = percent_decode(p.trim_start_matches("/api/clis/"));
            let view = {
                let mut cfg = state.config.lock().unwrap_or_else(|e| e.into_inner());
                cfg.clis.retain(|x| x.id != id);
                if cfg.active_cli_id.as_deref() == Some(id.as_str()) {
                    cfg.active_cli_id = cfg.clis.first().map(|x| x.id.clone());
                }
                let _ = cfg.save();
                cfg.to_view()
            };
            write_json(stream, "200 OK", &json!({ "config": view })).await
        }

        ("POST", "/api/clis/test") => {
            let cli: CliProfile = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            let res = tokio::task::spawn_blocking(move || test_cli_profile(&cli))
                .await
                .unwrap_or_else(|e| crate::cli_bridge::CliTestResult {
                    ok: false,
                    resolved_path: None,
                    version: None,
                    message: format!("检测异常：{e}"),
                });
            write_json(stream, "200 OK", &json!(res)).await
        }

        ("POST", "/api/picker") => {
            let p: PickerPayload = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            let res = tokio::task::spawn_blocking(move || {
                pick_path(p.kind, p.default_name.as_deref())
            })
            .await
            .map_err(|e| format!("picker failed: {e}"))
            .and_then(|r| r);
            match res {
                Ok(path) => write_json(stream, "200 OK", &json!({ "path": path })).await,
                Err(e) => write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            }
        }

        ("GET", "/api/workspaces") => {
            let workspaces = list_workspace_summaries(&state.core.engine);
            write_json(stream, "200 OK", &json!({ "workspaces": workspaces })).await
        }

        ("POST", "/api/workspaces/open") => {
            let p: WorkspaceOpenApiPayload = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            let path_str = p.path.trim().to_owned();
            if path_str.is_empty() {
                return write_json(stream, "400 Bad Request", &json!({ "error": "路径不能为空" })).await;
            }
            let st_clone = Arc::clone(&state);
            let open_path = PathBuf::from(&path_str);
            let res = tokio::task::spawn_blocking(move || {
                st_clone.core.engine.workspace_open(
                    &WorkspaceOpenRequest {
                        path: open_path,
                        max_depth: p.max_depth.clamp(1, 16),
                        alias: None,
                    },
                    None,
                )
            })
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r.map_err(|e| e.to_string()));

            match res {
                Ok(handle) => {
                    {
                        let mut cfg = state.config.lock().unwrap_or_else(|e| e.into_inner());
                        cfg.push_recent_workspace(&path_str);
                        let _ = cfg.save();
                    }
                    state.broadcast_workspaces_changed();
                    let workspaces = list_workspace_summaries(&state.core.engine);
                    let cfg_view = state
                        .config
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .to_view();
                    write_json(
                        stream,
                        "200 OK",
                        &json!({
                            "workspace_id": handle.workspace_id.0,
                            "workspaces": workspaces,
                            "config": cfg_view,
                        }),
                    )
                    .await
                }
                Err(e) => write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            }
        }

        ("POST", "/api/workspaces/close") => {
            let p: WorkspaceCloseApiPayload = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            match state.core.engine.workspace_close(WorkspaceId(p.workspace_id)) {
                Ok(()) => {
                    state.broadcast_workspaces_changed();
                    let workspaces = list_workspace_summaries(&state.core.engine);
                    write_json(stream, "200 OK", &json!({ "workspaces": workspaces })).await
                }
                Err(e) => {
                    write_json(stream, "400 Bad Request", &json!({ "error": e.to_string() })).await
                }
            }
        }

        ("POST", "/api/tool") => {
            let p: ToolCallPayload = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            let Some(tool_id) = ToolId::from_any_name(&p.tool) else {
                return write_json(
                    stream,
                    "400 Bad Request",
                    &json!({ "error": format!("未知 Afdec 工具 `{}`", p.tool) }),
                )
                .await;
            };
            let st_clone = Arc::clone(&state);
            let args = if p.arguments.is_null() {
                json!({})
            } else {
                p.arguments
            };
            let args_for_obs = args.clone();
            let started = std::time::Instant::now();
            let res = tokio::task::spawn_blocking(move || {
                let tok = CancellationToken::new();
                let noop = |_: &str, _: u64, _: Option<u64>, _: &str| {};
                dispatch_tool_scoped(
                    &st_clone.core.engine,
                    ClientScopeId::DEFAULT,
                    tool_id,
                    args,
                    true,
                    &RpcId::Number(1),
                    &tok,
                    &noop,
                )
            })
            .await
            .map_err(|e| format!("task failed: {e}"));
            let duration_ms = started.elapsed().as_millis() as u64;

            match res {
                Ok(Ok(out)) => {
                    state.record_tool_observation(ToolObservation {
                        tool: tool_id,
                        scope_id: ClientScopeId::DEFAULT.0,
                        arguments: args_for_obs,
                        ok: true,
                        duration_ms,
                        result_json: Some(out.json_result.clone()),
                        image_png_base64: out.mcp_image_png_base64.clone(),
                        error_message: None,
                    });
                    write_json(
                        stream,
                        "200 OK",
                        &json!({
                            "ok": true,
                            "duration_ms": duration_ms,
                            "result": out.json_result,
                            "image_png_base64": out.mcp_image_png_base64,
                        }),
                    )
                    .await
                }
                Ok(Err(rpc_err)) => {
                    state.record_tool_observation(ToolObservation {
                        tool: tool_id,
                        scope_id: ClientScopeId::DEFAULT.0,
                        arguments: args_for_obs,
                        ok: false,
                        duration_ms,
                        result_json: None,
                        image_png_base64: None,
                        error_message: Some(rpc_err.message.clone()),
                    });
                    write_json(
                        stream,
                        "400 Bad Request",
                        &json!({
                            "ok": false,
                            "error": rpc_err.message,
                            "rpc_error": rpc_err,
                        }),
                    )
                    .await
                }
                Err(e) => {
                    write_json(stream, "500 Internal Server Error", &json!({ "error": e })).await
                }
            }
        }

        ("GET", "/api/sessions") => {
            let sessions = state
                .sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .sessions
                .clone();
            write_json(stream, "200 OK", &json!({ "sessions": sessions })).await
        }

        ("POST", "/api/sessions") => {
            let p: SessionCreatePayload = parse_body_json(&req).unwrap_or(SessionCreatePayload {
                title: None,
            });
            let sess = ChatSession::new(
                p.title
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("新对话"),
            );
            let sessions = {
                let mut store = state.sessions.lock().unwrap_or_else(|e| e.into_inner());
                store.sessions.insert(0, sess.clone());
                let _ = store.save();
                store.sessions.clone()
            };
            write_json(
                stream,
                "200 OK",
                &json!({ "session": sess, "sessions": sessions }),
            )
            .await
        }

        ("DELETE", p) if p.starts_with("/api/sessions/") => {
            let id = percent_decode(p.trim_start_matches("/api/sessions/"));
            let sessions = {
                let mut store = state.sessions.lock().unwrap_or_else(|e| e.into_inner());
                store.sessions.retain(|s| s.id != id);
                if store.sessions.is_empty() {
                    store.sessions.push(ChatSession::new("新对话"));
                }
                let _ = store.save();
                store.sessions.clone()
            };
            write_json(stream, "200 OK", &json!({ "sessions": sessions })).await
        }

        ("POST", "/api/chat/cancel") => {
            let p: ChatCancelPayload = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            let cancelled = {
                let map = state.active_runs.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(h) = map.get(&p.run_id) {
                    h.cancel_ctrl.cancel();
                    h.cancel_tok.cancel();
                    true
                } else {
                    false
                }
            };
            write_json(stream, "200 OK", &json!({ "cancelled": cancelled })).await
        }

        ("POST", "/api/chat/send") => {
            let p: ChatSendPayload = match parse_body_json(&req) {
                Ok(v) => v,
                Err(e) => return write_json(stream, "400 Bad Request", &json!({ "error": e })).await,
            };
            if p.message.trim().is_empty() {
                return write_json(stream, "400 Bad Request", &json!({ "error": "消息不能为空" })).await;
            }

            let run_id = generate_id("run");
            let session_id = p.session_id.unwrap_or_else(|| {
                let store = state.sessions.lock().unwrap_or_else(|e| e.into_inner());
                store
                    .sessions
                    .first()
                    .map(|s| s.id.clone())
                    .unwrap_or_else(|| generate_id("chat"))
            });

            let (mode, provider, proxy_url, cli, max_tool_turns) = {
                let cfg = state.config.lock().unwrap_or_else(|e| e.into_inner());
                let mode = p.mode.unwrap_or(cfg.active_mode);
                let prov = p
                    .provider_id
                    .as_deref()
                    .or(cfg.active_provider_id.as_deref())
                    .and_then(|id| cfg.providers.iter().find(|x| x.id == id))
                    .cloned();
                let proxy = prov.as_ref().and_then(|pr| cfg.effective_proxy_for(pr));
                let cli = p
                    .cli_id
                    .as_deref()
                    .or(cfg.active_cli_id.as_deref())
                    .and_then(|id| cfg.clis.iter().find(|x| x.id == id))
                    .cloned();
                (mode, prov, proxy, cli, cfg.max_tool_turns)
            };

            let cancel_ctrl = CancelController::new();
            let cancel_tok = CancellationToken::new();
            {
                let mut map = state.active_runs.lock().unwrap_or_else(|e| e.into_inner());
                map.insert(
                    run_id.clone(),
                    ActiveRunHandle {
                        cancel_ctrl: cancel_ctrl.clone(),
                        cancel_tok: cancel_tok.clone(),
                    },
                );
            }

            let sse_head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n";
            write_all_and_flush(stream, sse_head).await?;

            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
            let st_turn = Arc::clone(&state);
            let run_id_for_cleanup = run_id.clone();
            let cc_for_turn = cancel_ctrl.clone();
            let ct_for_turn = cancel_tok.clone();

            tokio::spawn(async move {
                run_chat_turn(
                    Arc::clone(&st_turn),
                    ChatTurnRequest {
                        run_id,
                        session_id,
                        user_message: p.message,
                        mode,
                        provider,
                        proxy_url,
                        cli,
                        active_workspace_id: p.active_workspace_id,
                        max_tool_turns,
                    },
                    cc_for_turn,
                    ct_for_turn,
                    ev_tx,
                )
                .await;
                st_turn
                    .active_runs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&run_id_for_cleanup);
            });

            while let Some(ev) = ev_rx.recv().await {
                if let Ok(json_str) = serde_json::to_string(&ev) {
                    let frame = format!("data: {json_str}\n\n");
                    if write_all_and_flush(stream, frame.as_bytes()).await.is_err() {
                        cancel_ctrl.cancel();
                        cancel_tok.cancel();
                        break;
                    }
                }
            }
            Ok(())
        }

        _ => write_json(stream, "404 Not Found", &json!({ "error": "unknown_endpoint" })).await,
    }
}
