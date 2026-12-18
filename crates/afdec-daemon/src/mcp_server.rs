//! MCP Server transport layer & shared connection-level causal FIFO Read/Write Barrier Pipeline:
//! - `stdio` (newline-delimited JSON-RPC 2.0 + transparent LSP `Content-Length` auto-detect;
//!   strict zero-contamination on `stdout`, diagnostics strictly to `stderr`);
//! - Streamable HTTP (`POST` JSON / SSE + `GET` live SSE notification stream + `DELETE` + CORS);
//! - `StreamPipeline`: non-blocking reader-loop cancellation intercept + per-connection FIFO
//!   read/write barrier scheduler guaranteeing Write-after-Write, Write-after-Read, and
//!   Read-after-Write causal consistency while executing consecutive read-only requests in parallel
//!   and draining all in-flight work cleanly on half-close EOF.

use crate::io_prim::{
    encode_rpc_frame, format_http_response, format_sse_headers, format_sse_message,
    write_all_and_flush, FrameBuffer, HttpRequest, ReadMcpFrame,
};
use crate::session::{DaemonCore, ProtocolMode, RequestRegistration};
use afdec_proto::{
    FramingMode, JsonRpcIncoming, JsonRpcNotification, JsonRpcResponse, RpcErrorObject, RpcId,
};
use serde_json::Value;
use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, RwLock};

/// Runs the MCP server over `stdin`/`stdout` until EOF, draining all pipelined requests before exit.
///
/// Never writes any log output to `stdout`; every diagnostic line goes strictly to `stderr`.
pub async fn run_mcp_stdio(core: Arc<DaemonCore>) -> io::Result<()> {
    let mut stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();

    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Vec<u8>>();
    let pipeline = StreamPipeline::spawn(Arc::clone(&core), ProtocolMode::Mcp, out_tx);
    let writer_core = Arc::clone(&core);
    let writer_scope = pipeline.scope_id();
    let writer_handle = tokio::spawn(async move {
        while let Some(frame) = out_rx.recv().await {
            if let Err(e) = write_all_and_flush(&mut stdout, &frame).await {
                eprintln!("[afdec mcp] stdout write error: {e}");
                writer_core.cancel_all_scoped_requests(writer_scope);
                break;
            }
        }
    });

    let mut reader_buf = FrameBuffer::new();
    loop {
        match reader_buf.read_mcp_frame_resilient(&mut stdin).await? {
            ReadMcpFrame::Frame(raw_bytes, framing) => {
                pipeline.ingest_raw_frame(framing, raw_bytes);
            }
            ReadMcpFrame::TooLarge(framing) => {
                pipeline.emit_invalid_request(framing, "incoming frame exceeded 64 MiB limit");
            }
            ReadMcpFrame::InvalidFrame(framing, msg) => {
                pipeline.emit_invalid_request(framing, msg);
            }
            ReadMcpFrame::Eof => break,
        }
    }

    // Wait for every queued & concurrent in-flight task to finish and enqueue its response,
    // then wait for `writer_handle` to flush all bytes to `stdout` before exiting!
    pipeline.shutdown().await;
    let _ = writer_handle.await;
    Ok(())
}

/// Binds an MCP Streamable HTTP listener on `addr` (supports `"127.0.0.1:0"` for ephemeral ports).
pub async fn bind_mcp_http(addr: &str) -> io::Result<(TcpListener, SocketAddr)> {
    let listener = TcpListener::bind(addr).await?;
    let local_addr = listener.local_addr()?;
    Ok((listener, local_addr))
}

/// Runs the MCP Streamable HTTP server on `addr` (`POST` JSON/SSE + `GET` SSE + `DELETE` + `OPTIONS`).
pub async fn run_mcp_http(core: Arc<DaemonCore>, addr: &str) -> io::Result<()> {
    let (listener, local_addr) = bind_mcp_http(addr).await?;
    eprintln!("[afdec mcp] Streamable HTTP server listening on http://{local_addr}/mcp");
    serve_mcp_http_listener(core, listener).await
}

/// Serves MCP Streamable HTTP connections on an already-bound `TcpListener`.
pub async fn serve_mcp_http_listener(
    core: Arc<DaemonCore>,
    listener: TcpListener,
) -> io::Result<()> {
    loop {
        let (stream, _peer) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let core_clone = Arc::clone(&core);
        tokio::spawn(async move {
            if let Err(e) = handle_http_connection(core_clone, stream).await {
                eprintln!("[afdec mcp http] connection error: {e}");
            }
        });
    }
}

async fn handle_http_connection(core: Arc<DaemonCore>, mut stream: TcpStream) -> io::Result<()> {
    let mut buf = FrameBuffer::new();
    let req = match buf.read_http_request(&mut stream).await {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) if e.kind() == io::ErrorKind::InvalidData => {
            let body = serde_json::to_vec(&JsonRpcResponse::err(
                RpcId::Null,
                RpcErrorObject::invalid_request(e.to_string()),
            ))
            .unwrap_or_else(|_| br#"{"error":"bad_request"}"#.to_vec());
            let resp = format_http_response(
                "400 Bad Request",
                Some("application/json"),
                &[],
                &body,
            );
            let _ = write_all_and_flush(&mut stream, &resp).await;
            return Ok(());
        }
        Err(e) => return Err(e),
    };

    if let Some(origin) = req.header("origin") {
        if !is_allowed_local_origin(origin) {
            let resp = format_http_response(
                "403 Forbidden",
                Some("application/json"),
                &[],
                br#"{"error":"forbidden_origin"}"#,
            );
            return write_all_and_flush(&mut stream, &resp).await;
        }
    }

    let path_clean = req.path.split('?').next().unwrap_or("/");
    if !matches!(path_clean, "/" | "/mcp" | "/sse") {
        let resp = format_http_response(
            "404 Not Found",
            Some("application/json"),
            &[],
            br#"{"error":"not_found"}"#,
        );
        return write_all_and_flush(&mut stream, &resp).await;
    }

    handle_mcp_http_request(core, req, &mut stream).await
}

/// Handles a parsed HTTP request against the MCP Streamable HTTP endpoint (`OPTIONS`/`DELETE`/`GET`/`POST`).
pub async fn handle_mcp_http_request(
    core: Arc<DaemonCore>,
    req: HttpRequest,
    stream: &mut TcpStream,
) -> io::Result<()> {
    if let Some(origin) = req.header("origin") {
        if !is_allowed_local_origin(origin) {
            let resp = format_http_response(
                "403 Forbidden",
                Some("application/json"),
                &[],
                br#"{"error":"forbidden_origin"}"#,
            );
            return write_all_and_flush(stream, &resp).await;
        }
    }

    match req.method.as_str() {
        "OPTIONS" => {
            let resp = format_http_response("204 No Content", None, &[], b"");
            write_all_and_flush(stream, &resp).await
        }
        "DELETE" => {
            if let Some(sid) = req.header("mcp-session-id") {
                core.remove_http_session(sid);
            }
            let resp = format_http_response(
                "200 OK",
                Some("application/json"),
                &[],
                br#"{"closed":true}"#,
            );
            write_all_and_flush(stream, &resp).await
        }
        "GET" => {
            let sid = req
                .header("mcp-session-id")
                .map(str::to_owned)
                .unwrap_or_else(|| core.allocate_session_id());
            let mut rx = core.http_session(&sid).subscribe();
            write_all_and_flush(stream, &format_sse_headers(&sid)).await?;
            write_all_and_flush(stream, b": afdec-sse-connected\n\n").await?;

            let mut probe = [0u8; 1];
            loop {
                // A disconnected, idle GET must release its subscriber even if
                // the session never sends another progress notification.
                let event = tokio::select! {
                    event = rx.recv() => event,
                    _ = stream.peek(&mut probe) => break,
                };
                match event {
                    Ok(msg_json) => {
                        if write_all_and_flush(stream, &format_sse_message(&msg_json))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            Ok(())
        }
        "POST" => {
            let explicit_sid = req.header("mcp-session-id").map(str::to_owned);
            let session_id = explicit_sid.unwrap_or_else(|| core.allocate_session_id());
            let session = core.http_session(&session_id);
            let scope_id = session.scope_id;
            let accept = req.header("accept").unwrap_or("application/json");
            let wants_sse_only =
                accept.contains("text/event-stream") && !accept.contains("application/json");

            let parsed_payload = match parse_jsonrpc_wire_bytes(&req.body) {
                Ok(p) => p,
                Err(err_resp) => {
                    let body = serde_json::to_vec(&err_resp).unwrap_or_default();
                    let resp = format_http_response(
                        "400 Bad Request",
                        Some("application/json"),
                        &[("Mcp-Session-Id", &session_id)],
                        &body,
                    );
                    return write_all_and_flush(stream, &resp).await;
                }
            };

            let (is_batch, items) = match parsed_payload {
                ParsedWirePayload::Empty => {
                    let resp = format_http_response(
                        "202 Accepted",
                        None,
                        &[("Mcp-Session-Id", &session_id)],
                        b"",
                    );
                    return write_all_and_flush(stream, &resp).await;
                }
                ParsedWirePayload::Single(item) => (false, vec![item]),
                ParsedWirePayload::Batch(list) => (true, list),
            };

            let wants_sse_only = wants_sse_only
                && items.iter().any(|item| match item {
                    WireItem::Valid(msg) => msg.id.is_some(),
                    WireItem::Invalid(_) => true,
                });
            let mut responses = Vec::new();
            let (sse_tx_local, mut sse_rx_local) = mpsc::unbounded_channel::<String>();

            if wants_sse_only {
                write_all_and_flush(stream, &format_sse_headers(&session_id)).await?;
            }

            for item in items {
                match item {
                    WireItem::Invalid(err_resp) => {
                        if wants_sse_only {
                            if let Ok(resp_json) = serde_json::to_string(&err_resp) {
                                write_all_and_flush(stream, &format_sse_message(&resp_json))
                                    .await?;
                            }
                        } else {
                            responses.push(err_resp);
                        }
                    }
                    WireItem::Valid(msg) => {
                        if core.try_handle_cancel_notification_scoped(scope_id, &msg) {
                            continue;
                        }
                        let reg = core.register_scoped_request(scope_id, msg.id.as_ref());
                        let notify_session = Arc::clone(&session);
                        let tx_notif = sse_tx_local.clone();
                        let notify_cb: Arc<dyn Fn(JsonRpcNotification) + Send + Sync> =
                            Arc::new(move |notif| {
                                if let Ok(s) = serde_json::to_string(&notif) {
                                    if wants_sse_only {
                                        let _ = tx_notif.send(s);
                                    } else {
                                        notify_session.notify(s);
                                    }
                                }
                            });
                        let response =
                            core.execute_message(ProtocolMode::Mcp, msg, reg, scope_id, notify_cb);
                        tokio::pin!(response);
                        let result = loop {
                            tokio::select! {
                                result = &mut response => break result,
                                Some(event) = sse_rx_local.recv(), if wants_sse_only => {
                                    write_all_and_flush(stream, &format_sse_message(&event)).await?;
                                }
                            }
                        };
                        if let Some(resp) = result {
                            if wants_sse_only {
                                while let Ok(notif_json) = sse_rx_local.try_recv() {
                                    write_all_and_flush(
                                        stream,
                                        &format_sse_message(&notif_json),
                                    )
                                    .await?;
                                }
                                if let Ok(resp_json) = serde_json::to_string(&resp) {
                                    write_all_and_flush(
                                        stream,
                                        &format_sse_message(&resp_json),
                                    )
                                    .await?;
                                }
                            } else {
                                responses.push(resp);
                            }
                        }
                    }
                }
            }

            if wants_sse_only {
                while let Ok(notif_json) = sse_rx_local.try_recv() {
                    write_all_and_flush(stream, &format_sse_message(&notif_json)).await?;
                }
                return Ok(());
            }

            // Pure notification(s): return HTTP 202 Accepted with empty body (MCP Streamable HTTP spec)
            if responses.is_empty() {
                let resp = format_http_response(
                    "202 Accepted",
                    None,
                    &[("Mcp-Session-Id", &session_id)],
                    b"",
                );
                return write_all_and_flush(stream, &resp).await;
            }

            let body = if is_batch {
                serde_json::to_vec(&responses).unwrap_or_default()
            } else {
                serde_json::to_vec(&responses[0]).unwrap_or_default()
            };
            let resp = format_http_response(
                "200 OK",
                Some("application/json"),
                &[("Mcp-Session-Id", &session_id)],
                &body,
            );
            write_all_and_flush(stream, &resp).await
        }
        _ => {
            let resp = format_http_response(
                "405 Method Not Allowed",
                Some("application/json"),
                &[],
                br#"{"error":"method_not_allowed"}"#,
            );
            write_all_and_flush(stream, &resp).await
        }
    }
}

pub fn is_allowed_local_origin(origin: &str) -> bool {
    let o = origin.trim();
    if o.is_empty() || o.eq_ignore_ascii_case("null") {
        return true;
    }
    let lower = o.to_ascii_lowercase();
    for scheme in [
        "file://",
        "app://",
        "tauri://",
        "vscode-webview://",
        "electron://",
    ] {
        if lower.starts_with(scheme) {
            return true;
        }
    }
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"));
    let Some(host_port) = rest else {
        return false;
    };
    let host_port = host_port.split('/').next().unwrap_or(host_port);
    if let Some(bracketed) = host_port.strip_prefix('[') {
        return bracketed
            .split(']')
            .next()
            .is_some_and(|h| h == "::1" || h == "0:0:0:0:0:0:0:1");
    }
    let host = host_port.split(':').next().unwrap_or(host_port);
    matches!(host, "localhost" | "127.0.0.1") || host.ends_with(".localhost")
}

// ============================================================================
// Per-Connection Non-Blocking Reader + Causal FIFO Read/Write Barrier Pipeline
// ============================================================================

enum BatchScheduledItem {
    Valid(JsonRpcIncoming, RequestRegistration),
    Invalid(JsonRpcResponse),
}

enum ScheduledEnvelope {
    /// Immediate wire error frame (e.g. `-32700 Parse error` or `-32600 Invalid Request`),
    /// serialized behind preceding pipelined operations to preserve wire causal order.
    ImmediateWire(Vec<u8>),
    /// Notification without `id` (acts as a lightweight FIFO barrier; NEVER writes to `out_tx`).
    Notification {
        incoming: JsonRpcIncoming,
        reg: RequestRegistration,
    },
    /// Single JSON-RPC request (`readonly == true` shares concurrent read lock; `false` acquires
    /// exclusive FIFO write barrier lock).
    SingleRequest {
        framing: FramingMode,
        incoming: JsonRpcIncoming,
        reg: RequestRegistration,
        readonly: bool,
    },
    /// JSON-RPC 2.0 batch array (executed under write barrier; silent if all items are notifications).
    Batch {
        framing: FramingMode,
        items: Vec<BatchScheduledItem>,
    },
}

/// Per-connection causal request pipeline shared by MCP `stdio` and all Local JSON-RPC transports.
pub(crate) struct StreamPipeline {
    core: Arc<DaemonCore>,
    mode: ProtocolMode,
    scope_id: u64,
    sched_tx: Option<mpsc::UnboundedSender<ScheduledEnvelope>>,
    dispatcher_handle: tokio::task::JoinHandle<()>,
}

impl StreamPipeline {
    pub fn spawn(
        core: Arc<DaemonCore>,
        mode: ProtocolMode,
        out_tx: mpsc::UnboundedSender<Vec<u8>>,
    ) -> Self {
        let scope_id = core.allocate_connection_scope();
        let (sched_tx, mut sched_rx) = mpsc::unbounded_channel::<ScheduledEnvelope>();
        let core_disp = Arc::clone(&core);

        let dispatcher_handle = tokio::spawn(async move {
            let order_gate = Arc::new(RwLock::new(()));

            while let Some(env) = sched_rx.recv().await {
                match env {
                    ScheduledEnvelope::ImmediateWire(wire) => {
                        let _barrier = order_gate.write().await;
                        let _ = out_tx.send(wire);
                    }
                    ScheduledEnvelope::Notification { incoming, reg } => {
                        let _barrier = order_gate.write().await;
                        let noop_notify: Arc<dyn Fn(JsonRpcNotification) + Send + Sync> =
                            Arc::new(|_| {});
                        // Execute for side effects (if any); strictly discard return value so
                        // notifications NEVER write a single byte to `out_tx`.
                        let _ = core_disp
                            .execute_message(mode, incoming, reg, scope_id, noop_notify)
                            .await;
                    }
                    ScheduledEnvelope::SingleRequest {
                        framing,
                        incoming,
                        reg,
                        readonly,
                    } => {
                        if readonly {
                            // Acquire shared read permit in arrival order:
                            // - Waits if an earlier write is still running;
                            // - Runs concurrently with adjacent read-only requests;
                            // - Prevents any *subsequent* write from starting until this read finishes!
                            let read_permit = Arc::clone(&order_gate).read_owned().await;
                            let core_task = Arc::clone(&core_disp);
                            let tx_task = out_tx.clone();
                            tokio::spawn(async move {
                                let _hold_read = read_permit;
                                let notify_cb =
                                    make_wire_notify_cb(tx_task.clone(), framing);
                                if let Some(resp) = core_task
                                    .execute_message(mode, incoming, reg, scope_id, notify_cb)
                                    .await
                                {
                                    if let Ok(bytes) = serde_json::to_vec(&resp) {
                                        let _ = tx_task.send(encode_rpc_frame(framing, &bytes));
                                    }
                                }
                            });
                        } else {
                            // Exclusive write/handshake barrier: waits for all earlier reads & writes,
                            // executes, and enqueues its wire response before releasing the barrier.
                            let _write_permit = order_gate.write().await;
                            let notify_cb = make_wire_notify_cb(out_tx.clone(), framing);
                            if let Some(resp) = core_disp
                                .execute_message(mode, incoming, reg, scope_id, notify_cb)
                                .await
                            {
                                if let Ok(bytes) = serde_json::to_vec(&resp) {
                                    let _ = out_tx.send(encode_rpc_frame(framing, &bytes));
                                }
                            }
                        }
                    }
                    ScheduledEnvelope::Batch { framing, items } => {
                        let _write_permit = order_gate.write().await;
                        let mut results = Vec::with_capacity(items.len());
                        for item in items {
                            match item {
                                BatchScheduledItem::Invalid(err_resp) => results.push(err_resp),
                                BatchScheduledItem::Valid(msg, reg) => {
                                    let notify_cb = make_wire_notify_cb(out_tx.clone(), framing);
                                    if let Some(resp) = core_disp
                                        .execute_message(mode, msg, reg, scope_id, notify_cb)
                                        .await
                                    {
                                        results.push(resp);
                                    }
                                }
                            }
                        }
                        // JSON-RPC 2.0 §6: If the batch contained ONLY notifications, server MUST NOT
                        // return an empty array `[]` — it must return nothing at all!
                        if !results.is_empty() {
                            if let Ok(bytes) = serde_json::to_vec(&results) {
                                let _ = out_tx.send(encode_rpc_frame(framing, &bytes));
                            }
                        }
                    }
                }
            }

            // Half-close EOF drain: wait for all concurrent read tasks to push their responses
            // into `out_tx` and drop their `OwnedRwLockReadGuard` before closing `out_tx`!
            let _drain_all = order_gate.write().await;
            drop(out_tx);
        });

        Self {
            core,
            mode,
            scope_id,
            sched_tx: Some(sched_tx),
            dispatcher_handle,
        }
    }

    /// Synchronously ingests one complete wire frame on the reader loop (zero `.await` blocking!).
    ///
    /// Cancellation notifications (`$/cancelRequest`, `notifications/cancelled`) fire immediately
    /// on the reader loop so even a blocked or queued write/verify/open aborts with zero delay.
    pub fn ingest_raw_frame(&self, framing: FramingMode, raw_bytes: Vec<u8>) {
        let Some(ref sched_tx) = self.sched_tx else {
            return;
        };

        let parsed = match parse_jsonrpc_wire_bytes(&raw_bytes) {
            Ok(p) => p,
            Err(err_resp) => {
                if let Ok(bytes) = serde_json::to_vec(&err_resp) {
                    let _ = sched_tx.send(ScheduledEnvelope::ImmediateWire(encode_rpc_frame(
                        framing, &bytes,
                    )));
                }
                return;
            }
        };

        match parsed {
            ParsedWirePayload::Empty => {}
            ParsedWirePayload::Single(WireItem::Invalid(err_resp)) => {
                if let Ok(bytes) = serde_json::to_vec(&err_resp) {
                    let _ = sched_tx.send(ScheduledEnvelope::ImmediateWire(encode_rpc_frame(
                        framing, &bytes,
                    )));
                }
            }
            ParsedWirePayload::Single(WireItem::Valid(incoming)) => {
                // Zero-latency reader-loop cancellation intercept!
                if self
                    .core
                    .try_handle_cancel_notification_scoped(self.scope_id, &incoming)
                {
                    return;
                }
                if incoming.id.is_none() {
                    let _ = sched_tx.send(ScheduledEnvelope::Notification {
                        incoming,
                        reg: RequestRegistration::untracked(),
                    });
                    return;
                }
                let reg = self
                    .core
                    .register_scoped_request(self.scope_id, incoming.id.as_ref());
                let readonly = DaemonCore::is_readonly_message(self.mode, &incoming);
                let _ = sched_tx.send(ScheduledEnvelope::SingleRequest {
                    framing,
                    incoming,
                    reg,
                    readonly,
                });
            }
            ParsedWirePayload::Batch(list) => {
                let mut scheduled = Vec::with_capacity(list.len());
                for item in list {
                    match item {
                        WireItem::Invalid(err_resp) => {
                            scheduled.push(BatchScheduledItem::Invalid(err_resp));
                        }
                        WireItem::Valid(msg) => {
                            if self
                                .core
                                .try_handle_cancel_notification_scoped(self.scope_id, &msg)
                            {
                                continue;
                            }
                            let reg = if msg.id.is_some() {
                                self.core
                                    .register_scoped_request(self.scope_id, msg.id.as_ref())
                            } else {
                                RequestRegistration::untracked()
                            };
                            scheduled.push(BatchScheduledItem::Valid(msg, reg));
                        }
                    }
                }
                if !scheduled.is_empty() {
                    let _ = sched_tx.send(ScheduledEnvelope::Batch {
                        framing,
                        items: scheduled,
                    });
                }
            }
        }
    }

    /// Connection cancellation scope ID owned by this pipeline.
    pub fn scope_id(&self) -> u64 {
        self.scope_id
    }

    /// Emits a JSON-RPC `-32600 Invalid Request` frame without terminating the connection.
    pub fn emit_invalid_request(&self, framing: FramingMode, message: impl Into<String>) {
        let Some(ref sched_tx) = self.sched_tx else {
            return;
        };
        let err_resp = JsonRpcResponse::err(RpcId::Null, RpcErrorObject::invalid_request(message));
        if let Ok(bytes) = serde_json::to_vec(&err_resp) {
            let _ = sched_tx.send(ScheduledEnvelope::ImmediateWire(encode_rpc_frame(
                framing, &bytes,
            )));
        }
    }

    /// Signals input EOF and awaits complete execution and output-queue draining of all requests.
    pub async fn shutdown(mut self) {
        self.sched_tx.take();
        let _ = self.dispatcher_handle.await;
    }
}

fn make_wire_notify_cb(
    out_tx: mpsc::UnboundedSender<Vec<u8>>,
    framing: FramingMode,
) -> Arc<dyn Fn(JsonRpcNotification) + Send + Sync> {
    Arc::new(move |notif| {
        if let Ok(bytes) = serde_json::to_vec(&notif) {
            let _ = out_tx.send(encode_rpc_frame(framing, &bytes));
        }
    })
}

enum WireItem {
    Valid(JsonRpcIncoming),
    Invalid(JsonRpcResponse),
}

enum ParsedWirePayload {
    Empty,
    Single(WireItem),
    Batch(Vec<WireItem>),
}

fn parse_jsonrpc_wire_bytes(raw_bytes: &[u8]) -> Result<ParsedWirePayload, Box<JsonRpcResponse>> {
    let text = std::str::from_utf8(raw_bytes).map_err(|e| {
        Box::new(JsonRpcResponse::err(
            RpcId::Null,
            RpcErrorObject::parse_error(format!("invalid UTF-8: {e}")),
        ))
    })?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(ParsedWirePayload::Empty);
    }

    let val: Value = serde_json::from_str(trimmed).map_err(|e| {
        Box::new(JsonRpcResponse::err(
            RpcId::Null,
            RpcErrorObject::parse_error(e.to_string()),
        ))
    })?;

    match val {
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err(Box::new(JsonRpcResponse::err(
                    RpcId::Null,
                    RpcErrorObject::invalid_request("empty JSON-RPC batch"),
                )));
            }
            let items = arr.into_iter().map(parse_single_jsonrpc_object).collect();
            Ok(ParsedWirePayload::Batch(items))
        }
        other => Ok(ParsedWirePayload::Single(parse_single_jsonrpc_object(
            other,
        ))),
    }
}

fn parse_single_jsonrpc_object(val: Value) -> WireItem {
    let fallback_id = val
        .as_object()
        .and_then(|o| o.get("id"))
        .and_then(|id_val| match id_val {
            Value::Null => Some(RpcId::Null),
            Value::Number(n) => n.as_i64().map(RpcId::Number),
            Value::String(s) => Some(RpcId::String(s.clone())),
            _ => None,
        })
        .unwrap_or(RpcId::Null);

    if !val.is_object() {
        return WireItem::Invalid(JsonRpcResponse::err(
            RpcId::Null,
            RpcErrorObject::invalid_request("JSON-RPC request must be a JSON object"),
        ));
    }

    match serde_json::from_value::<JsonRpcIncoming>(val) {
        Ok(incoming) => WireItem::Valid(incoming),
        Err(e) => WireItem::Invalid(JsonRpcResponse::err(
            fallback_id,
            RpcErrorObject::invalid_request(e.to_string()),
        )),
    }
}
