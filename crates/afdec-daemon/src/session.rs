//! Concurrent session, causal read/write ordering classifier, and RAII cancellation coordinator
//! (`DaemonCore`) shared across MCP (`stdio`/HTTP) and Local JSON-RPC 2.0 (`stdio`/Socket/Pipe/TCP).

use crate::dispatch::{
    dispatch_host_rpc_scoped, dispatch_tool_scoped, handle_mcp_resource_templates,
    handle_mcp_resources_list_scoped, handle_mcp_resources_read_scoped,
};
use afdec_engine::afdec_core::ClientScopeId;
use afdec_engine::{CancellationToken, Engine};
use afdec_proto::{
    all_mcp_tool_descriptors, negotiate_protocol_version, AfdecProgressParams, CancelRequestParams,
    JsonRpcIncoming, JsonRpcNotification, JsonRpcResponse, McpCallToolParams, McpCallToolResult,
    McpContentBlock, McpImplementationInfo, McpInitializeParams, McpInitializeResult,
    McpListToolsResult, McpReadResourceParams, McpResourcesCapability, McpServerCapabilities,
    McpToolsCapability, RpcErrorObject, RpcId, RpcIdKey, ToolId,
};
use rustc_hash::FxHashMap;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use tokio::sync::broadcast;

/// Structured telemetry emitted after any MCP or JSON-RPC tool invocation on [`DaemonCore`].
#[derive(Debug, Clone)]
pub struct ToolObservation {
    pub tool: ToolId,
    pub scope_id: u64,
    pub arguments: Value,
    pub ok: bool,
    pub duration_ms: u64,
    pub result_json: Option<Value>,
    pub image_png_base64: Option<String>,
    pub error_message: Option<String>,
}

/// Optional callback observing tool executions across the shared [`DaemonCore`].
pub type ToolObserver = Arc<dyn Fn(ToolObservation) + Send + Sync>;

/// Protocol personality active on a connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtocolMode {
    Mcp,
    LocalJsonRpc,
}

#[derive(Clone)]
struct InFlightEntry {
    nonce: u64,
    token: CancellationToken,
}

/// RAII guard for an in-flight or queued cancellable JSON-RPC request.
///
/// Guarantees that the `(scope_id, RpcIdKey)` entry in [`DaemonCore`] is **always** removed when
/// the request finishes, hits a fast-path early return (`ping`, `initialize`, `tools/list`,
/// invalid `jsonrpc`), is cancelled, or aborts — eliminating any possibility of long-lived
/// daemon memory leaks.
pub struct RequestRegistration {
    core: Option<Arc<DaemonCore>>,
    reg_key: Option<(u64, RpcIdKey, u64)>,
    token: CancellationToken,
}

impl Default for RequestRegistration {
    fn default() -> Self {
        Self::untracked()
    }
}

impl RequestRegistration {
    /// Creates a non-registered token (used for notifications that carry no request `id`).
    pub fn untracked() -> Self {
        Self {
            core: None,
            reg_key: None,
            token: CancellationToken::new(),
        }
    }

    #[inline]
    pub fn token(&self) -> &CancellationToken {
        &self.token
    }
}

impl Drop for RequestRegistration {
    fn drop(&mut self) {
        if let (Some(core), Some((scope_id, key, nonce))) = (&self.core, &self.reg_key) {
            let map_key = (*scope_id, key.clone());
            let mut guard = mtx_lock(&core.in_flight);
            if guard.get(&map_key).is_some_and(|e| e.nonce == *nonce) {
                guard.remove(&map_key);
            }
        }
    }
}

#[inline]
fn mtx_lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The notification queue is allocated only for sessions with a GET listener.
pub(crate) struct HttpSession {
    pub scope_id: u64,
    events: OnceLock<broadcast::Sender<String>>,
}

impl HttpSession {
    pub fn subscribe(&self) -> broadcast::Receiver<String> {
        self.events
            .get_or_init(|| broadcast::channel(64).0)
            .subscribe()
    }

    pub fn notify(&self, message: String) {
        if let Some(events) = self.events.get() {
            let _ = events.send(message);
        }
    }
}

/// Shared resident daemon state owning the synchronous `Engine`, connection-scoped active
/// cancellable requests, and SSE notification broadcast bus.
pub struct DaemonCore {
    pub engine: Arc<Engine>,
    in_flight: Mutex<FxHashMap<(u64, RpcIdKey), InFlightEntry>>,
    http_sessions: Mutex<FxHashMap<String, Arc<HttpSession>>>,
    tool_observer: Mutex<Option<ToolObserver>>,
    next_session_id: AtomicU64,
    next_scope_id: AtomicU64,
    next_reg_nonce: AtomicU64,
}

impl DaemonCore {
    pub fn new(engine: Arc<Engine>) -> Arc<Self> {
        Arc::new(Self {
            engine,
            in_flight: Mutex::new(FxHashMap::default()),
            http_sessions: Mutex::new(FxHashMap::default()),
            tool_observer: Mutex::new(None),
            next_session_id: AtomicU64::new(1),
            next_scope_id: AtomicU64::new(1),
            next_reg_nonce: AtomicU64::new(1),
        })
    }

    /// Registers or clears an optional observer notified after every tool invocation.
    pub fn set_tool_observer(&self, observer: Option<ToolObserver>) {
        *mtx_lock(&self.tool_observer) = observer;
    }

    fn notify_tool_observer(&self, obs: ToolObservation) {
        let observer = mtx_lock(&self.tool_observer).clone();
        if let Some(cb) = observer {
            cb(obs);
        }
    }

    /// Allocates a unique per-connection cancellation scope ID so concurrent clients using
    /// overlapping JSON-RPC IDs (e.g. `"id": 1`) never collide.
    pub fn allocate_connection_scope(&self) -> u64 {
        self.next_scope_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Keep active POSTs and GET subscriptions attached to their original scope.
    pub(crate) fn http_session(&self, session_id: &str) -> Arc<HttpSession> {
        let mut map = mtx_lock(&self.http_sessions);
        if let Some(session) = map.get(session_id) {
            return Arc::clone(session);
        }
        if map.len() >= 4096 {
            map.retain(|_, session| {
                Arc::strong_count(session) > 1
                    || session
                        .events
                        .get()
                        .is_some_and(|tx| tx.receiver_count() > 0)
            });
        }
        let session = Arc::new(HttpSession {
            scope_id: self.allocate_connection_scope(),
            events: OnceLock::new(),
        });
        map.insert(session_id.to_owned(), Arc::clone(&session));
        session
    }

    /// Removes an HTTP `Mcp-Session-Id` scope mapping on `DELETE`.
    pub fn remove_http_session(&self, session_id: &str) {
        mtx_lock(&self.http_sessions).remove(session_id);
    }

    /// Generates a unique `Mcp-Session-Id` string for Streamable HTTP clients.
    pub fn allocate_session_id(&self) -> String {
        let id = self.next_session_id.fetch_add(1, Ordering::Relaxed);
        format!("afdec-session-{id}")
    }

    /// Returns the number of currently registered in-flight requests across all connections.
    pub fn in_flight_count(&self) -> usize {
        mtx_lock(&self.in_flight).len()
    }

    /// Registers a new in-flight request token synchronously on the reader loop BEFORE scheduling,
    /// returning an RAII [`RequestRegistration`] that cleans up automatically on drop.
    pub fn register_scoped_request(
        self: &Arc<Self>,
        scope_id: u64,
        id: Option<&RpcId>,
    ) -> RequestRegistration {
        let tok = CancellationToken::new();
        let Some(key) = id.and_then(RpcId::to_key) else {
            return RequestRegistration {
                core: None,
                reg_key: None,
                token: tok,
            };
        };
        let nonce = self.next_reg_nonce.fetch_add(1, Ordering::Relaxed);
        mtx_lock(&self.in_flight).insert(
            (scope_id, key.clone()),
            InFlightEntry {
                nonce,
                token: tok.clone(),
            },
        );
        RequestRegistration {
            core: Some(Arc::clone(self)),
            reg_key: Some((scope_id, key, nonce)),
            token: tok,
        }
    }

    /// Triggers cooperative cancellation for `id` within `scope_id`.
    pub fn cancel_scoped_request(&self, scope_id: u64, id: &RpcId) -> bool {
        let Some(key) = id.to_key() else {
            return false;
        };
        let guard = mtx_lock(&self.in_flight);
        if let Some(entry) = guard.get(&(scope_id, key)) {
            entry.token.cancel();
            return true;
        }
        false
    }

    /// Triggers cooperative cancellation for every in-flight request belonging to `scope_id`
    /// (e.g. when a disconnected client breaks stdout/socket write).
    pub fn cancel_all_scoped_requests(&self, scope_id: u64) -> usize {
        let guard = mtx_lock(&self.in_flight);
        let mut count = 0usize;
        for ((sid, _), entry) in guard.iter() {
            if *sid == scope_id {
                entry.token.cancel();
                count += 1;
            }
        }
        count
    }

    /// Inspects whether `incoming` is a cancellation notification (`$/cancelRequest` or
    /// `notifications/cancelled`) and triggers it immediately on the caller's async reader loop
    /// (zero blocking!). Returns `true` if `incoming` was a cancellation notification.
    pub fn try_handle_cancel_notification_scoped(
        &self,
        scope_id: u64,
        incoming: &JsonRpcIncoming,
    ) -> bool {
        if incoming.id.is_some() {
            return false;
        }
        if incoming.method == "$/cancelRequest" || incoming.method == "notifications/cancelled" {
            if let Some(ref params) = incoming.params {
                if let Ok(parsed) = serde_json::from_value::<CancelRequestParams>(params.clone()) {
                    let _ = self.cancel_scoped_request(scope_id, &parsed.id);
                }
            }
            return true;
        }
        false
    }

    /// Classifies whether `incoming` is strictly read-only (eligible to share a concurrent read
    /// permit after preceding writes) vs a mutating / handshake barrier operation (which must
    /// execute under an exclusive FIFO write permit on the connection).
    pub fn is_readonly_message(mode: ProtocolMode, incoming: &JsonRpcIncoming) -> bool {
        if incoming.id.is_none() {
            // Notifications (such as `notifications/initialized`) act as lightweight FIFO barriers
            // and never emit any wire response.
            return false;
        }
        match incoming.method.as_str() {
            "ping"
            | "tools/list"
            | "resources/list"
            | "resources/templates/list"
            | "resources/read"
            | "rpc.discover"
            | "afdec.tools" => true,
            "initialize"
            | "host.prepare_swf"
            | "host_prepare_swf"
            | "host.export_bundle"
            | "host_export_bundle"
            | "host.combine_swf"
            | "host_combine_swf" => false,
            "tools/call" if mode == ProtocolMode::Mcp => {
                let Some(ref params) = incoming.params else {
                    return true;
                };
                let Some(name) = params.get("name").and_then(Value::as_str) else {
                    return true;
                };
                let args = params.get("arguments");
                is_tool_call_readonly(name, args)
            }
            other => is_tool_call_readonly(other, incoming.params.as_ref()),
        }
    }

    /// Executes one JSON-RPC message asynchronously (offloading CPU/disk work to `spawn_blocking`)
    /// and returns `Some(JsonRpcResponse)` for requests, or **`None` for notifications** (strictly
    /// obeying the JSON-RPC 2.0 Notification silence rule).
    pub async fn execute_message(
        self: &Arc<Self>,
        mode: ProtocolMode,
        incoming: JsonRpcIncoming,
        registration: RequestRegistration,
        scope_id: u64,
        notify_cb: Arc<dyn Fn(JsonRpcNotification) + Send + Sync>,
    ) -> Option<JsonRpcResponse> {
        let _raii_guard = registration;

        if incoming.jsonrpc != "2.0" {
            return incoming.id.map(|id| {
                JsonRpcResponse::err(
                    id,
                    RpcErrorObject::invalid_request("jsonrpc field must be \"2.0\""),
                )
            });
        }

        // Notifications (omitted `id`) MUST NEVER produce any JSON-RPC response frame.
        let Some(req_id) = incoming.id else {
            if incoming.method == "$/cancelRequest" || incoming.method == "notifications/cancelled"
            {
                if let Some(params) = incoming.params {
                    if let Ok(parsed) = serde_json::from_value::<CancelRequestParams>(params) {
                        let _ = self.cancel_scoped_request(scope_id, &parsed.id);
                    }
                }
            }
            return None;
        };

        if _raii_guard.token().is_cancelled() {
            return Some(JsonRpcResponse::err(
                req_id.clone(),
                RpcErrorObject::cancelled(req_id),
            ));
        }

        let method = incoming.method;
        let params = incoming.params.unwrap_or_else(|| json!({}));

        // Fast-path lightweight protocol control methods (no blocking thread needed;
        // `_raii_guard` automatically cleans up `in_flight` on return!).
        match method.as_str() {
            "ping" => {
                return Some(JsonRpcResponse::ok(req_id, json!({})));
            }
            "initialize" if mode == ProtocolMode::Mcp => {
                let init_params: McpInitializeParams =
                    serde_json::from_value(params).unwrap_or_default();
                let proto_ver =
                    negotiate_protocol_version(init_params.protocol_version.as_deref());
                let res = McpInitializeResult {
                    protocol_version: proto_ver.to_owned(),
                    capabilities: McpServerCapabilities {
                        tools: McpToolsCapability {
                            list_changed: false,
                        },
                        resources: McpResourcesCapability {
                            subscribe: false,
                            list_changed: false,
                        },
                    },
                    server_info: McpImplementationInfo {
                        name: "afdec".to_owned(),
                        version: env!("CARGO_PKG_VERSION").to_owned(),
                    },
                    instructions: Some(
                        "Afdec AI-native SWF engine: 28 orthogonal semantic tools for multi-SWF \
                         inspection, MVCC isolated transactions, cross-layer impact analysis, \
                         Afdec-AS3/AS2 editing with avmplus verification, Afdec-VG vector authoring, \
                         headless PNG rendering, structured visual diffs, and replayable semantic patch recipes."
                            .to_owned(),
                    ),
                };
                return Some(JsonRpcResponse::ok(
                    req_id,
                    serde_json::to_value(res).unwrap_or_else(|_| json!({})),
                ));
            }
            "tools/list" if mode == ProtocolMode::Mcp => {
                let list = McpListToolsResult {
                    tools: all_mcp_tool_descriptors(),
                };
                return Some(JsonRpcResponse::ok(
                    req_id,
                    serde_json::to_value(list).unwrap_or_else(|_| json!({ "tools": [] })),
                ));
            }
            "resources/templates/list" if mode == ProtocolMode::Mcp => {
                let templates = handle_mcp_resource_templates();
                return Some(JsonRpcResponse::ok(
                    req_id,
                    json!({ "resourceTemplates": templates }),
                ));
            }
            "rpc.discover" | "afdec.tools" => {
                let tools: Vec<Value> = ToolId::ALL
                    .iter()
                    .map(|t| {
                        json!({
                            "rpc_method": t.rpc_method(),
                            "mcp_name": t.mcp_name(),
                            "description": t.description(),
                            "input_schema": t.input_json_schema(),
                        })
                    })
                    .collect();
                return Some(JsonRpcResponse::ok(req_id, json!({ "tools": tools })));
            }
            _ => {}
        }

        // Offload Engine work to Tokio blocking pool so async I/O and `$/cancelRequest` never stall!
        let core = Arc::clone(self);
        let id_for_task = req_id.clone();
        let cancel_for_task = _raii_guard.token().clone();

        let resp_res = tokio::task::spawn_blocking(move || {
            let req_id_for_panic = id_for_task.clone();
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if cancel_for_task.is_cancelled() {
                    return JsonRpcResponse::err(
                        id_for_task.clone(),
                        RpcErrorObject::cancelled(id_for_task),
                    );
                }

                match (mode, method.as_str()) {
                    (ProtocolMode::Mcp, "tools/call") => {
                        let call: McpCallToolParams = match serde_json::from_value(params) {
                            Ok(c) => c,
                            Err(e) => {
                                return JsonRpcResponse::err(
                                    id_for_task,
                                    RpcErrorObject::invalid_params(e.to_string()),
                                );
                            }
                        };
                        let Some(tool) = ToolId::from_any_name(&call.name) else {
                            return JsonRpcResponse::err(
                                id_for_task,
                                RpcErrorObject::invalid_params(format!(
                                    "unknown MCP tool `{}`",
                                    call.name
                                )),
                            );
                        };
                        let progress_token = call
                            .meta
                            .as_ref()
                            .and_then(|m| m.get("progressToken"))
                            .cloned();
                        let args = call.arguments.unwrap_or_else(|| json!({}));
                        let req_id_ref = &id_for_task;
                        let progress_cb = |phase: &str,
                                           completed: u64,
                                           total: Option<u64>,
                                           message: &str| {
                            if let Some(ref tok) = progress_token {
                                let notif = JsonRpcNotification::new(
                                    "notifications/progress",
                                    json!({
                                        "progressToken": tok,
                                        "progress": completed,
                                        "total": total,
                                        "message": format!("[{phase}] {message}"),
                                    }),
                                );
                                notify_cb(notif);
                            }
                        };

                        let started = Instant::now();
                        let args_for_obs = args.clone();
                        match dispatch_tool_scoped(
                            &core.engine,
                            ClientScopeId::new(scope_id),
                            tool,
                            args,
                            true,
                            req_id_ref,
                            &cancel_for_task,
                            &progress_cb,
                        ) {
                            Ok(dispatched) => {
                                let duration_ms = started.elapsed().as_millis() as u64;
                                core.notify_tool_observer(ToolObservation {
                                    tool,
                                    scope_id,
                                    arguments: args_for_obs,
                                    ok: true,
                                    duration_ms,
                                    result_json: Some(dispatched.json_result.clone()),
                                    image_png_base64: dispatched.mcp_image_png_base64.clone(),
                                    error_message: None,
                                });
                                let text_payload = serde_json::to_string(&dispatched.json_result)
                                    .unwrap_or_else(|_| "{}".to_owned());
                                let content = if let Some(png_b64) = dispatched.mcp_image_png_base64
                                {
                                    vec![
                                        McpContentBlock::Image {
                                            data: png_b64,
                                            mime_type: "image/png".to_owned(),
                                        },
                                        McpContentBlock::Text { text: text_payload },
                                    ]
                                } else {
                                    vec![McpContentBlock::Text { text: text_payload }]
                                };
                                let call_res = McpCallToolResult {
                                    content,
                                    is_error: None,
                                };
                                JsonRpcResponse::ok(
                                    id_for_task,
                                    serde_json::to_value(call_res).unwrap_or_else(|_| json!({})),
                                )
                            }
                            Err(err) => {
                                let duration_ms = started.elapsed().as_millis() as u64;
                                core.notify_tool_observer(ToolObservation {
                                    tool,
                                    scope_id,
                                    arguments: args_for_obs,
                                    ok: false,
                                    duration_ms,
                                    result_json: None,
                                    image_png_base64: None,
                                    error_message: Some(err.message.clone()),
                                });
                                JsonRpcResponse::err(id_for_task, err)
                            }
                        }
                    }
                    (ProtocolMode::Mcp, "resources/list") => {
                        let resources = handle_mcp_resources_list_scoped(
                            &core.engine,
                            ClientScopeId::new(scope_id),
                        );
                        JsonRpcResponse::ok(id_for_task, json!({ "resources": resources }))
                    }
                    (ProtocolMode::Mcp, "resources/read") => {
                        let read_p: McpReadResourceParams = match serde_json::from_value(params) {
                            Ok(r) => r,
                            Err(e) => {
                                return JsonRpcResponse::err(
                                    id_for_task,
                                    RpcErrorObject::invalid_params(e.to_string()),
                                );
                            }
                        };
                        match handle_mcp_resources_read_scoped(
                            &core.engine,
                            ClientScopeId::new(scope_id),
                            read_p,
                            &id_for_task,
                        ) {
                            Ok(res) => JsonRpcResponse::ok(
                                id_for_task,
                                serde_json::to_value(res).unwrap_or_else(|_| json!({})),
                            ),
                            Err(err) => JsonRpcResponse::err(id_for_task, err),
                        }
                    }
                    _ => {
                        if mode == ProtocolMode::LocalJsonRpc {
                            if let Some(host_res) = dispatch_host_rpc_scoped(
                                &core.engine,
                                ClientScopeId::new(scope_id),
                                &method,
                                params.clone(),
                                &id_for_task,
                                &cancel_for_task,
                            ) {
                                return match host_res {
                                    Ok(val) => JsonRpcResponse::ok(id_for_task, val),
                                    Err(err) => JsonRpcResponse::err(id_for_task, err),
                                };
                            }
                        }

                        // Direct JSON-RPC 2.0 tool invocation (supports both `scene.get_symbol` and `scene_get_symbol`)
                        let Some(tool) = ToolId::from_any_name(&method) else {
                            return JsonRpcResponse::err(
                                id_for_task,
                                RpcErrorObject::method_not_found(&method),
                            );
                        };
                        let explicit_token = params
                            .get("progress_token")
                            .or_else(|| params.get("_meta").and_then(|m| m.get("progressToken")))
                            .cloned();
                        let emit_default_progress = mode == ProtocolMode::LocalJsonRpc
                            && matches!(
                                tool,
                                ToolId::WorkspaceOpen
                                    | ToolId::TxApplyBatch
                                    | ToolId::TxRecipe
                                    | ToolId::CodeVerify
                            );
                        let id_clone = id_for_task.clone();
                        let progress_cb = |phase: &str,
                                           completed: u64,
                                           total: Option<u64>,
                                           message: &str| {
                            if emit_default_progress || explicit_token.is_some() {
                                let payload = AfdecProgressParams {
                                    request_id: Some(id_clone.clone()),
                                    token: explicit_token.clone(),
                                    phase: phase.to_owned(),
                                    completed,
                                    total,
                                    message: message.to_owned(),
                                };
                                let notif = JsonRpcNotification::new(
                                    "afdec/progress",
                                    serde_json::to_value(payload).unwrap_or_else(|_| json!({})),
                                );
                                notify_cb(notif);
                            }
                        };

                        let started = Instant::now();
                        let args_for_obs = params.clone();
                        match dispatch_tool_scoped(
                            &core.engine,
                            ClientScopeId::new(scope_id),
                            tool,
                            params,
                            false,
                            &id_for_task,
                            &cancel_for_task,
                            &progress_cb,
                        ) {
                            Ok(dispatched) => {
                                let duration_ms = started.elapsed().as_millis() as u64;
                                core.notify_tool_observer(ToolObservation {
                                    tool,
                                    scope_id,
                                    arguments: args_for_obs,
                                    ok: true,
                                    duration_ms,
                                    result_json: Some(dispatched.json_result.clone()),
                                    image_png_base64: dispatched.mcp_image_png_base64.clone(),
                                    error_message: None,
                                });
                                JsonRpcResponse::ok(id_for_task, dispatched.json_result)
                            }
                            Err(err) => {
                                let duration_ms = started.elapsed().as_millis() as u64;
                                core.notify_tool_observer(ToolObservation {
                                    tool,
                                    scope_id,
                                    arguments: args_for_obs,
                                    ok: false,
                                    duration_ms,
                                    result_json: None,
                                    image_png_base64: None,
                                    error_message: Some(err.message.clone()),
                                });
                                JsonRpcResponse::err(id_for_task, err)
                            }
                        }
                    }
                }
            }))
            .unwrap_or_else(|payload| {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_owned()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unexpected internal panic".to_owned()
                };
                JsonRpcResponse::err(
                    req_id_for_panic,
                    RpcErrorObject::internal_error(format!("AFDEC_INTERNAL_PANIC: {msg}")),
                )
            })
        })
        .await;

        match resp_res {
            Ok(resp) => Some(resp),
            Err(join_err) => Some(JsonRpcResponse::err(
                req_id,
                RpcErrorObject::internal_error(format!("worker task failed: {join_err}")),
            )),
        }
    }
}

fn is_tool_call_readonly(name: &str, args: Option<&Value>) -> bool {
    let Some(tool) = ToolId::from_any_name(name) else {
        return true;
    };
    let is_dry_run = args
        .and_then(|a| a.get("dry_run").or_else(|| a.get("validate_only")))
        .and_then(Value::as_bool)
        == Some(true);
    match tool {
        ToolId::AssetManage => {
            let action = args
                .and_then(|a| a.get("action"))
                .and_then(Value::as_str)
                .unwrap_or("");
            matches!(action, "list" | "read" | "export_bundle")
        }
        ToolId::TxRecipe => {
            let action = args
                .and_then(|a| a.get("action"))
                .and_then(Value::as_str)
                .unwrap_or("");
            is_dry_run || matches!(action, "relocate")
        }
        ToolId::CodeWrite | ToolId::CodePatchStructural | ToolId::TxApplyBatch => is_dry_run,
        other => other.is_read_only(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_events_and_cancel_are_scoped_even_with_identical_request_ids() {
        let core = DaemonCore::new(Arc::new(Engine::new()));
        let a = core.http_session("a");
        let b = core.http_session("b");
        let mut rx_a = a.subscribe();
        let mut rx_b = b.subscribe();
        core.http_session("a").notify("progress".into());
        assert_eq!(rx_a.try_recv().unwrap(), "progress");
        assert!(rx_b.try_recv().is_err());
        let id = RpcId::Number(1);
        let req_a = core.register_scoped_request(a.scope_id, Some(&id));
        let req_b = core.register_scoped_request(b.scope_id, Some(&id));
        assert!(!core.cancel_scoped_request(core.allocate_connection_scope(), &id));
        assert!(core.cancel_scoped_request(a.scope_id, &id));
        assert!(req_a.token().is_cancelled());
        assert!(!req_b.token().is_cancelled());
    }

    #[tokio::test]
    async fn raii_request_registration_never_leaks_on_fast_paths_or_drop() {
        let core = DaemonCore::new(Arc::new(Engine::new()));
        let scope = core.allocate_connection_scope();
        assert_eq!(core.in_flight_count(), 0);

        // 1. Direct Drop without executing
        {
            let _reg = core.register_scoped_request(scope, Some(&RpcId::Number(101)));
            assert_eq!(core.in_flight_count(), 1);
        }
        assert_eq!(core.in_flight_count(), 0);

        // 2. Fast-path early returns (`initialize`, `ping`, `tools/list`, invalid `jsonrpc`)
        for (id, method, ver) in [
            (1, "initialize", "2.0"),
            (2, "ping", "2.0"),
            (3, "tools/list", "2.0"),
            (4, "resources/templates/list", "2.0"),
            (5, "rpc.discover", "2.0"),
            (6, "ping", "1.0"),
        ] {
            let incoming = JsonRpcIncoming {
                jsonrpc: ver.to_owned(),
                id: Some(RpcId::Number(id)),
                method: method.to_owned(),
                params: None,
            };
            let reg = core.register_scoped_request(scope, incoming.id.as_ref());
            assert_eq!(core.in_flight_count(), 1);
            let resp = core
                .execute_message(ProtocolMode::Mcp, incoming, reg, scope, Arc::new(|_| {}))
                .await;
            assert!(resp.is_some());
            assert_eq!(
                core.in_flight_count(),
                0,
                "fast-path `{method}` (jsonrpc={ver}) must clean up in_flight via RAII"
            );
        }
    }
}
