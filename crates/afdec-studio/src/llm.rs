//! Multi-provider BYOK streaming & tool-calling LLM client supporting:
//! - OpenAI & OpenAI-compatible APIs (OpenAI, DeepSeek, OpenRouter, SiliconFlow, Groq, Ollama, LM Studio, custom)
//! - Anthropic Messages API (Claude)
//! - Google Gemini API (`streamGenerateContent?alt=sse`)
//!
//! Uses native OS `curl` via `0600` RAII config/body temp files so:
//! - Zero external TLS/HTTP crates are added to the workspace
//! - API keys NEVER appear in process command-line arguments (`ps aux`)
//! - System proxies (`HTTPS_PROXY` / `ALL_PROXY`) and OS Keychain certs work automatically.

use crate::config::{ApiProviderProfile, ProviderKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
const STATUS_SENTINEL: &str = "__AFDEC_HTTP_STATUS__:";

/// Cooperative cancellation controller capable of terminating an active child process immediately.
#[derive(Clone, Default)]
pub struct CancelController {
    cancelled: Arc<AtomicBool>,
    active_child: Arc<Mutex<Option<Child>>>,
}

impl CancelController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub fn attach_child(&self, child: Child) -> bool {
        let mut guard = self
            .active_child
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.is_cancelled() {
            let mut c = child;
            let _ = c.kill();
            let _ = c.wait();
            return false;
        }
        *guard = Some(child);
        true
    }

    pub fn wait_and_detach_child(&self) -> Option<std::process::ExitStatus> {
        let child = self
            .active_child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        child.and_then(|mut c| c.wait().ok())
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        let mut guard = self
            .active_child
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(child) = guard.as_mut() {
            let _ = child.kill();
        }
    }
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn create_private_temp_file(prefix: &str, bytes: &[u8]) -> Result<TempFileGuard, String> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = env::temp_dir().join(format!("{prefix}-{}-{seq}.tmp", std::process::id()));
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&path)
            .map_err(|e| format!("failed to create temp file: {e}"))?;
        f.write_all(bytes)
            .map_err(|e| format!("failed to write temp file: {e}"))?;
    }
    #[cfg(not(unix))]
    {
        fs::write(&path, bytes).map_err(|e| format!("failed to write temp file: {e}"))?;
    }
    Ok(TempFileGuard(path))
}

fn escape_curl_cfg_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(ch, '\r' | '\n' | '\0') {
            continue;
        }
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }
    out
}

fn build_curl_config(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body_path: Option<&Path>,
    proxy_url: Option<&str>,
) -> String {
    let mut cfg = String::new();
    cfg.push_str(&format!("url = \"{}\"\n", escape_curl_cfg_value(url)));
    cfg.push_str(&format!("request = \"{}\"\n", escape_curl_cfg_value(method)));
    for (k, v) in headers {
        let line = format!("{k}: {v}");
        cfg.push_str(&format!("header = \"{}\"\n", escape_curl_cfg_value(&line)));
    }
    if let Some(p) = body_path {
        let p_str = format!("@{}", p.display());
        cfg.push_str(&format!(
            "data-binary = \"{}\"\n",
            escape_curl_cfg_value(&p_str)
        ));
    }
    if let Some(proxy) = proxy_url.map(str::trim).filter(|s| !s.is_empty()) {
        cfg.push_str(&format!("proxy = \"{}\"\n", escape_curl_cfg_value(proxy)));
    }
    cfg
}

/// Tool call produced by an LLM turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

/// Normalized tool definition sent to an LLM provider.
#[derive(Debug, Clone)]
pub struct LlmToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Normalized conversation item for multi-turn tool-calling loops.
#[derive(Debug, Clone)]
pub enum LlmMessage {
    User {
        text: String,
        images_png_b64: Vec<String>,
    },
    Assistant {
        text: String,
        thinking: Option<String>,
        tool_calls: Vec<LlmToolCall>,
    },
    ToolResult {
        call_id: String,
        name: String,
        content: String,
        image_png_base64: Option<String>,
        is_error: bool,
    },
}

/// Incremental delta emitted while streaming a model turn.
#[derive(Debug, Clone)]
pub enum LlmStreamDelta {
    Thinking(String),
    Text(String),
}

/// Completed result of a single LLM turn.
#[derive(Debug, Clone, Default)]
pub struct LlmTurnOutput {
    pub text: String,
    pub thinking: Option<String>,
    pub tool_calls: Vec<LlmToolCall>,
    pub finish_reason: Option<String>,
}

/// Connectivity test outcome returned to the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderTestResult {
    pub ok: bool,
    pub latency_ms: u64,
    pub status_code: u16,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
}

/// Normalizes a `schemars`-generated JSON Schema so OpenAI, Anthropic, and Gemini all accept it cleanly.
pub fn sanitize_schema_for_llm(schema: Value, kind: ProviderKind) -> Value {
    let mut sanitized = sanitize_schema_node(schema, kind);
    if let Some(obj) = sanitized.as_object_mut() {
        obj.remove("$schema");
        obj.remove("definitions");
        obj.remove("$defs");
        obj.remove("title");
        obj.insert("type".to_owned(), Value::String("object".to_owned()));
        obj.entry("properties".to_owned())
            .or_insert_with(|| Value::Object(Map::new()));
    }
    sanitized
}

fn sanitize_schema_node(node: Value, kind: ProviderKind) -> Value {
    match node {
        Value::Array(arr) => Value::Array(
            arr.into_iter()
                .map(|v| sanitize_schema_node(v, kind))
                .collect(),
        ),
        Value::Object(mut map) => {
            map.remove("$schema");
            map.remove("definitions");
            map.remove("$defs");

            // Strip Rust schemars numeric formats rejected by Gemini and strict gateways
            if let Some(fmt) = map.get("format").and_then(Value::as_str) {
                if matches!(
                    fmt,
                    "uint"
                        | "uint8"
                        | "uint16"
                        | "uint32"
                        | "uint64"
                        | "int8"
                        | "int16"
                        | "int32"
                        | "int64"
                        | "float"
                        | "double"
                ) {
                    map.remove("format");
                }
            }

            // Convert JSON Schema nullable array type `["string", "null"]` -> `"string"`
            if let Some(Value::Array(types)) = map.get("type").cloned() {
                let non_null: Vec<String> = types
                    .into_iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .filter(|t| t != "null")
                    .collect();
                if non_null.len() == 1 {
                    map.insert("type".to_owned(), Value::String(non_null[0].clone()));
                    if kind == ProviderKind::Gemini {
                        map.insert("nullable".to_owned(), Value::Bool(true));
                    }
                } else if !non_null.is_empty() {
                    map.insert("type".to_owned(), Value::String(non_null[0].clone()));
                } else {
                    map.insert("type".to_owned(), Value::String("string".to_owned()));
                }
            }

            // Convert `"const": X` to `"enum": [X]` for universal support
            if let Some(cval) = map.remove("const") {
                map.entry("enum".to_owned())
                    .or_insert_with(|| Value::Array(vec![cval]));
            }

            // Handle `anyOf` / `oneOf` nullable wrappers & Gemini compatibility
            for combinator in ["anyOf", "oneOf"] {
                if let Some(Value::Array(branches)) = map.get(combinator).cloned() {
                    let mut non_null = Vec::new();
                    let mut had_null = false;
                    for b in branches {
                        let is_null = b
                            .as_object()
                            .and_then(|o| o.get("type"))
                            .and_then(Value::as_str)
                            == Some("null");
                        if is_null {
                            had_null = true;
                        } else {
                            non_null.push(sanitize_schema_node(b, kind));
                        }
                    }

                    if non_null.len() == 1 {
                        map.remove(combinator);
                        if let Value::Object(single) = non_null.remove(0) {
                            for (k, v) in single {
                                map.entry(k).or_insert(v);
                            }
                        }
                        if had_null && kind == ProviderKind::Gemini {
                            map.insert("nullable".to_owned(), Value::Bool(true));
                        }
                    } else if kind == ProviderKind::Gemini {
                        map.remove(combinator);
                        // If all branches are string enums, merge them; otherwise emit a permissive object/string
                        let all_string_enums = !non_null.is_empty()
                            && non_null.iter().all(|b| {
                                b.as_object().is_some_and(|o| {
                                    o.get("enum").and_then(Value::as_array).is_some()
                                })
                            });
                        if all_string_enums {
                            let mut merged = Vec::new();
                            for b in non_null {
                                if let Some(arr) = b.get("enum").and_then(Value::as_array) {
                                    for item in arr {
                                        if let Some(s) = item.as_str() {
                                            if !merged.iter().any(|x| x == &Value::String(s.to_owned())) {
                                                merged.push(Value::String(s.to_owned()));
                                            }
                                        }
                                    }
                                }
                            }
                            map.insert("type".to_owned(), Value::String("string".to_owned()));
                            if !merged.is_empty() {
                                map.insert("enum".to_owned(), Value::Array(merged));
                            }
                        } else if !map.contains_key("type") {
                            map.insert("type".to_owned(), Value::String("object".to_owned()));
                        }
                    } else {
                        map.insert(combinator.to_owned(), Value::Array(non_null));
                    }
                }
            }

            if kind == ProviderKind::Gemini {
                map.remove("additionalProperties");
                map.remove("additionalItems");
                map.remove("exclusiveMinimum");
                map.remove("exclusiveMaximum");
                map.remove("default");
                map.remove("examples");
                map.remove("minItems");
                map.remove("maxItems");
                map.remove("uniqueItems");
            }

            // Recursively sanitize child schemas
            if let Some(Value::Object(props)) = map.remove("properties") {
                let mut new_props = Map::with_capacity(props.len());
                for (pk, pv) in props {
                    new_props.insert(pk, sanitize_schema_node(pv, kind));
                }
                map.insert("properties".to_owned(), Value::Object(new_props));
            }
            if let Some(items) = map.remove("items") {
                map.insert("items".to_owned(), sanitize_schema_node(items, kind));
            }
            if let Some(Value::Object(ap)) = map.get("additionalProperties").cloned() {
                map.insert(
                    "additionalProperties".to_owned(),
                    sanitize_schema_node(Value::Object(ap), kind),
                );
            }

            // Ensure Gemini arrays always declare `items` and objects declare valid type
            if kind == ProviderKind::Gemini {
                if map.get("type").and_then(Value::as_str) == Some("array")
                    && !map.contains_key("items")
                {
                    map.insert("items".to_owned(), json!({ "type": "object" }));
                }
                if !map.contains_key("type") {
                    if map.contains_key("properties") {
                        map.insert("type".to_owned(), Value::String("object".to_owned()));
                    } else if map.contains_key("items") {
                        map.insert("type".to_owned(), Value::String("array".to_owned()));
                    } else if map.contains_key("enum") {
                        map.insert("type".to_owned(), Value::String("string".to_owned()));
                    } else {
                        map.insert("type".to_owned(), Value::String("string".to_owned()));
                    }
                }
            }

            Value::Object(map)
        }
        other => other,
    }
}

fn openai_chat_url(base_url: &str) -> String {
    let b = base_url.trim().trim_end_matches('/');
    if b.ends_with("/chat/completions") {
        b.to_owned()
    } else {
        format!("{b}/chat/completions")
    }
}

fn openai_models_url(base_url: &str) -> String {
    let b = base_url.trim().trim_end_matches('/');
    if let Some(prefix) = b.strip_suffix("/chat/completions") {
        format!("{prefix}/models")
    } else {
        format!("{b}/models")
    }
}

fn anthropic_messages_url(base_url: &str) -> String {
    let b = base_url.trim().trim_end_matches('/');
    if b.ends_with("/v1/messages") || b.ends_with("/messages") {
        b.to_owned()
    } else if b.ends_with("/v1") {
        format!("{b}/messages")
    } else {
        format!("{b}/v1/messages")
    }
}

fn anthropic_models_url(base_url: &str) -> String {
    let b = base_url.trim().trim_end_matches('/');
    if let Some(prefix) = b.strip_suffix("/messages") {
        format!("{prefix}/models")
    } else if b.ends_with("/v1") {
        format!("{b}/models")
    } else {
        format!("{b}/v1/models")
    }
}

fn gemini_stream_url(base_url: &str, model: &str) -> String {
    let b = base_url.trim().trim_end_matches('/');
    let model_clean = model.trim().strip_prefix("models/").unwrap_or(model.trim());
    if b.ends_with("/v1beta") || b.ends_with("/v1") {
        format!("{b}/models/{model_clean}:streamGenerateContent?alt=sse")
    } else {
        format!("{b}/v1beta/models/{model_clean}:streamGenerateContent?alt=sse")
    }
}

fn gemini_models_url(base_url: &str) -> String {
    let b = base_url.trim().trim_end_matches('/');
    if b.ends_with("/v1beta") || b.ends_with("/v1") {
        format!("{b}/models?pageSize=100")
    } else {
        format!("{b}/v1beta/models?pageSize=100")
    }
}

fn extract_api_error_message(status: u16, raw_body: &str) -> String {
    let trimmed = raw_body.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if let Some(msg) = val
            .get("error")
            .and_then(|e| {
                e.get("message")
                    .and_then(Value::as_str)
                    .or_else(|| e.as_str())
            })
            .or_else(|| val.get("message").and_then(Value::as_str))
            .or_else(|| val.get("detail").and_then(Value::as_str))
        {
            return format!("HTTP {status}: {msg}");
        }
    }
    if trimmed.is_empty() {
        format!("HTTP {status} (empty response body)")
    } else {
        let snippet: String = trimmed.chars().take(400).collect();
        format!("HTTP {status}: {snippet}")
    }
}

fn system_curl_command() -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let sys_curl = Path::new(r"C:\Windows\System32\curl.exe");
        let mut cmd = if sys_curl.is_file() {
            Command::new(sys_curl)
        } else {
            Command::new("curl.exe")
        };
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd
    }
    #[cfg(not(windows))]
    {
        Command::new("curl")
    }
}

fn execute_curl_json(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: Option<&Value>,
    proxy_url: Option<&str>,
    timeout_secs: u64,
) -> Result<(u16, String), String> {
    let body_guard = match body {
        Some(v) => {
            let bytes =
                serde_json::to_vec(v).map_err(|e| format!("failed to serialize request: {e}"))?;
            Some(create_private_temp_file("afdec-body", &bytes)?)
        }
        None => None,
    };
    let cfg_text = build_curl_config(
        method,
        url,
        headers,
        body_guard.as_ref().map(|g| g.0.as_path()),
        proxy_url,
    );
    let cfg_guard = create_private_temp_file("afdec-curl", cfg_text.as_bytes())?;

    let mut cmd = system_curl_command();
    let out = cmd
        .args([
            "-sS",
            "--connect-timeout",
            "15",
            "--max-time",
            &timeout_secs.to_string(),
            "-K",
        ])
        .arg(&cfg_guard.0)
        .args(["-w", &format!("\n{STATUS_SENTINEL}%{{http_code}}\n")])
        .output()
        .map_err(|e| format!("failed to invoke system `curl`: {e}"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        return Err(if stderr.is_empty() {
            format!("curl exited with status {}", out.status)
        } else {
            format!("网络请求失败：{stderr}")
        });
    }

    let stdout_str = String::from_utf8_lossy(&out.stdout);
    let mut status_code = 0u16;
    let mut body_out = String::new();
    for line in stdout_str.lines() {
        if let Some(code_str) = line.strip_prefix(STATUS_SENTINEL) {
            status_code = code_str.trim().parse().unwrap_or(0);
        } else {
            if !body_out.is_empty() {
                body_out.push('\n');
            }
            body_out.push_str(line);
        }
    }
    Ok((status_code, body_out))
}

/// Fetches available model IDs from the provider's `/models` endpoint.
pub fn fetch_provider_models(
    profile: &ApiProviderProfile,
    proxy_url: Option<&str>,
) -> Result<Vec<String>, String> {
    let api_key = profile.effective_api_key();
    let mut headers = Vec::new();
    for (k, v) in &profile.extra_headers {
        headers.push((k.clone(), v.clone()));
    }

    let url = match profile.kind {
        ProviderKind::OpenAiCompat => {
            if !api_key.is_empty() {
                headers.push(("Authorization".to_owned(), format!("Bearer {api_key}")));
            }
            openai_models_url(&profile.base_url)
        }
        ProviderKind::Anthropic => {
            if !api_key.is_empty() {
                headers.push(("x-api-key".to_owned(), api_key));
            }
            headers.push(("anthropic-version".to_owned(), "2023-06-01".to_owned()));
            anthropic_models_url(&profile.base_url)
        }
        ProviderKind::Gemini => {
            if !api_key.is_empty() {
                headers.push(("x-goog-api-key".to_owned(), api_key));
            }
            gemini_models_url(&profile.base_url)
        }
    };

    let (status, body) = execute_curl_json("GET", &url, &headers, None, proxy_url, 25)?;
    if !(200..300).contains(&status) {
        return Err(extract_api_error_message(status, &body));
    }

    let val: Value =
        serde_json::from_str(&body).map_err(|e| format!("invalid JSON from /models: {e}"))?;
    let mut models = Vec::new();
    match profile.kind {
        ProviderKind::OpenAiCompat | ProviderKind::Anthropic => {
            if let Some(arr) = val.get("data").and_then(Value::as_array) {
                for item in arr {
                    if let Some(id) = item.get("id").and_then(Value::as_str) {
                        models.push(id.to_owned());
                    }
                }
            }
        }
        ProviderKind::Gemini => {
            if let Some(arr) = val.get("models").and_then(Value::as_array) {
                for item in arr {
                    if let Some(name) = item.get("name").and_then(Value::as_str) {
                        let short = name.strip_prefix("models/").unwrap_or(name);
                        if !short.contains("embedding") {
                            models.push(short.to_owned());
                        }
                    }
                }
            }
        }
    }
    models.sort();
    models.dedup();
    Ok(models)
}

/// Tests connectivity and API Key validity with a tiny non-destructive probe.
pub fn test_provider_connection(
    profile: &ApiProviderProfile,
    proxy_url: Option<&str>,
) -> ProviderTestResult {
    let started = Instant::now();
    let cancel = CancelController::new();
    let messages = vec![LlmMessage::User {
        text: "Reply with exactly OK.".to_owned(),
        images_png_b64: Vec::new(),
    }];

    // Use a minimal max_tokens clone so testing is super fast and cheap
    let mut test_profile = profile.clone();
    test_profile.max_tokens = 32;

    match stream_llm_turn(
        &test_profile,
        "You are a connectivity check. Reply with OK.",
        &messages,
        &[],
        proxy_url,
        &cancel,
        |_| {},
    ) {
        Ok(out) => {
            let latency_ms = started.elapsed().as_millis() as u64;
            let preview = out.text.trim().chars().take(120).collect::<String>();
            ProviderTestResult {
                ok: true,
                latency_ms,
                status_code: 200,
                message: format!("连接成功 ({latency_ms} ms)"),
                preview: if preview.is_empty() {
                    Some("(empty reply)".to_owned())
                } else {
                    Some(preview)
                },
            }
        }
        Err(err) => {
            let latency_ms = started.elapsed().as_millis() as u64;
            let status_code = err
                .strip_prefix("HTTP ")
                .and_then(|s| s.split(':').next())
                .and_then(|n| n.trim().parse::<u16>().ok())
                .unwrap_or(0);
            ProviderTestResult {
                ok: false,
                latency_ms,
                status_code,
                message: err,
                preview: None,
            }
        }
    }
}

/// Streams a single LLM turn (with optional tool definitions), emitting incremental deltas via `on_delta`.
pub fn stream_llm_turn<F>(
    profile: &ApiProviderProfile,
    system_prompt: &str,
    messages: &[LlmMessage],
    tools: &[LlmToolDef],
    proxy_url: Option<&str>,
    cancel: &CancelController,
    mut on_delta: F,
) -> Result<LlmTurnOutput, String>
where
    F: FnMut(LlmStreamDelta),
{
    if cancel.is_cancelled() {
        return Err("已取消请求".to_owned());
    }

    let api_key = profile.effective_api_key();
    let (url, headers, req_body) = match profile.kind {
        ProviderKind::OpenAiCompat => {
            build_openai_request(profile, &api_key, system_prompt, messages, tools)
        }
        ProviderKind::Anthropic => {
            build_anthropic_request(profile, &api_key, system_prompt, messages, tools)
        }
        ProviderKind::Gemini => {
            build_gemini_request(profile, &api_key, system_prompt, messages, tools)
        }
    };

    let body_bytes =
        serde_json::to_vec(&req_body).map_err(|e| format!("failed to serialize LLM body: {e}"))?;
    let body_guard = create_private_temp_file("afdec-llm-body", &body_bytes)?;
    let cfg_text = build_curl_config("POST", &url, &headers, Some(&body_guard.0), proxy_url);
    let cfg_guard = create_private_temp_file("afdec-llm-curl", cfg_text.as_bytes())?;

    let mut cmd = system_curl_command();
    cmd.args([
        "-sS",
        "-N",
        "--connect-timeout",
        "20",
        "--max-time",
        "300",
        "-K",
    ])
    .arg(&cfg_guard.0)
    .args(["-w", &format!("\n{STATUS_SENTINEL}%{{http_code}}\n")])
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to invoke system `curl`: {e}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "curl stdout unavailable".to_owned())?;
    let stderr = child.stderr.take();

    if !cancel.attach_child(child) {
        return Err("已取消请求".to_owned());
    }

    // Drain stderr on a tiny helper thread so curl never blocks on stderr pipe.
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut err_pipe) = stderr {
            let _ = std::io::Read::read_to_string(&mut err_pipe, &mut buf);
        }
        buf
    });

    let mut acc = StreamAccumulator::new(profile.kind);
    let mut http_status: u16 = 0;
    let mut non_sse_body = String::new();
    let mut saw_sse_data = false;

    let reader = BufReader::new(stdout);
    for line_res in reader.lines() {
        if cancel.is_cancelled() {
            let _ = cancel.wait_and_detach_child();
            let _ = stderr_handle.join();
            return Err("已取消请求".to_owned());
        }
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        if let Some(code_str) = line.strip_prefix(STATUS_SENTINEL) {
            http_status = code_str.trim().parse().unwrap_or(0);
            continue;
        }
        if let Some(ev) = line.strip_prefix("event:") {
            acc.last_event = ev.trim().to_owned();
            continue;
        }
        if let Some(data_raw) = line.strip_prefix("data:") {
            let data = data_raw.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            saw_sse_data = true;
            acc.ingest_sse_json(data, &mut on_delta);
            continue;
        }
        if !line.trim().is_empty() && non_sse_body.len() < 65536 {
            if !non_sse_body.is_empty() {
                non_sse_body.push('\n');
            }
            non_sse_body.push_str(&line);
        }
    }

    let exit_status = cancel.wait_and_detach_child();
    let stderr_text = stderr_handle.join().unwrap_or_default();

    if cancel.is_cancelled() {
        return Err("已取消请求".to_owned());
    }
    if http_status == 0 {
        let msg = stderr_text.trim();
        return Err(if msg.is_empty() {
            format!(
                "网络请求中断（exit: {:?}）",
                exit_status.and_then(|s| s.code())
            )
        } else {
            format!("网络请求失败：{msg}")
        });
    }
    if !(200..300).contains(&http_status) {
        return Err(extract_api_error_message(http_status, &non_sse_body));
    }

    // Fallback: some OpenAI-compatible gateways ignore `stream: true` and return a single JSON object.
    if !saw_sse_data && !non_sse_body.trim().is_empty() {
        acc.ingest_non_streaming_json(&non_sse_body, &mut on_delta);
    }

    Ok(acc.finish())
}

fn build_openai_request(
    profile: &ApiProviderProfile,
    api_key: &str,
    system_prompt: &str,
    messages: &[LlmMessage],
    tools: &[LlmToolDef],
) -> (String, Vec<(String, String)>, Value) {
    let mut headers = vec![("Content-Type".to_owned(), "application/json".to_owned())];
    if !api_key.is_empty() {
        headers.push(("Authorization".to_owned(), format!("Bearer {api_key}")));
    }
    for (k, v) in &profile.extra_headers {
        headers.push((k.clone(), v.clone()));
    }

    let mut wire_msgs: Vec<Value> = Vec::new();
    if !system_prompt.trim().is_empty() {
        wire_msgs.push(json!({ "role": "system", "content": system_prompt }));
    }

    let mut idx = 0;
    while idx < messages.len() {
        match &messages[idx] {
            LlmMessage::User {
                text,
                images_png_b64,
            } => {
                if profile.supports_vision && !images_png_b64.is_empty() {
                    let mut parts = vec![json!({ "type": "text", "text": text })];
                    for b64 in images_png_b64 {
                        parts.push(json!({
                            "type": "image_url",
                            "image_url": { "url": format!("data:image/png;base64,{b64}") }
                        }));
                    }
                    wire_msgs.push(json!({ "role": "user", "content": parts }));
                } else {
                    wire_msgs.push(json!({ "role": "user", "content": text }));
                }
                idx += 1;
            }
            LlmMessage::Assistant {
                text, tool_calls, ..
            } => {
                let mut obj = Map::new();
                obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
                if text.is_empty() && !tool_calls.is_empty() {
                    obj.insert("content".to_owned(), Value::Null);
                } else {
                    obj.insert("content".to_owned(), Value::String(text.clone()));
                }
                if !tool_calls.is_empty() {
                    let tc_arr: Vec<Value> = tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned())
                                }
                            })
                        })
                        .collect();
                    obj.insert("tool_calls".to_owned(), Value::Array(tc_arr));
                }
                wire_msgs.push(Value::Object(obj));
                idx += 1;
            }
            LlmMessage::ToolResult { .. } => {
                // Collect consecutive tool results so any attached rendered PNGs are sent right after the tool batch
                let mut attached_images: Vec<(String, String)> = Vec::new();
                while idx < messages.len() {
                    if let LlmMessage::ToolResult {
                        call_id,
                        name,
                        content,
                        image_png_base64,
                        ..
                    } = &messages[idx]
                    {
                        wire_msgs.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": content
                        }));
                        if profile.supports_vision {
                            if let Some(b64) = image_png_base64 {
                                attached_images.push((name.clone(), b64.clone()));
                            }
                        }
                        idx += 1;
                    } else {
                        break;
                    }
                }
                if !attached_images.is_empty() {
                    let mut parts = vec![json!({
                        "type": "text",
                        "text": format!(
                            "Attached rendered PNG preview(s) from Afdec tool(s): {}",
                            attached_images
                                .iter()
                                .map(|(n, _)| n.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })];
                    for (_, b64) in attached_images {
                        parts.push(json!({
                            "type": "image_url",
                            "image_url": { "url": format!("data:image/png;base64,{b64}") }
                        }));
                    }
                    wire_msgs.push(json!({ "role": "user", "content": parts }));
                }
            }
        }
    }

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(profile.model.clone()));
    body.insert("messages".to_owned(), Value::Array(wire_msgs));
    body.insert("stream".to_owned(), Value::Bool(true));
    if profile.max_tokens > 0 {
        body.insert("max_tokens".to_owned(), json!(profile.max_tokens));
    }
    if let Some(temp) = profile.temperature {
        body.insert("temperature".to_owned(), json!(temp));
    }
    if !tools.is_empty() {
        let tool_arr: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": sanitize_schema_for_llm(t.parameters.clone(), ProviderKind::OpenAiCompat),
                    }
                })
            })
            .collect();
        body.insert("tools".to_owned(), Value::Array(tool_arr));
    }

    (openai_chat_url(&profile.base_url), headers, Value::Object(body))
}

fn build_anthropic_request(
    profile: &ApiProviderProfile,
    api_key: &str,
    system_prompt: &str,
    messages: &[LlmMessage],
    tools: &[LlmToolDef],
) -> (String, Vec<(String, String)>, Value) {
    let mut headers = vec![
        ("Content-Type".to_owned(), "application/json".to_owned()),
        ("anthropic-version".to_owned(), "2023-06-01".to_owned()),
    ];
    if !api_key.is_empty() {
        headers.push(("x-api-key".to_owned(), api_key.to_owned()));
    }
    for (k, v) in &profile.extra_headers {
        headers.push((k.clone(), v.clone()));
    }

    let mut wire_msgs: Vec<Value> = Vec::new();
    let mut idx = 0;
    while idx < messages.len() {
        match &messages[idx] {
            LlmMessage::User {
                text,
                images_png_b64,
            } => {
                if profile.supports_vision && !images_png_b64.is_empty() {
                    let mut blocks = vec![json!({ "type": "text", "text": text })];
                    for b64 in images_png_b64 {
                        blocks.push(json!({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": b64
                            }
                        }));
                    }
                    wire_msgs.push(json!({ "role": "user", "content": blocks }));
                } else {
                    wire_msgs.push(json!({ "role": "user", "content": text }));
                }
                idx += 1;
            }
            LlmMessage::Assistant {
                text, tool_calls, ..
            } => {
                let mut blocks: Vec<Value> = Vec::new();
                if !text.is_empty() {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
                for tc in tool_calls {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments
                    }));
                }
                if blocks.is_empty() {
                    blocks.push(json!({ "type": "text", "text": "" }));
                }
                wire_msgs.push(json!({ "role": "assistant", "content": blocks }));
                idx += 1;
            }
            LlmMessage::ToolResult { .. } => {
                let mut blocks: Vec<Value> = Vec::new();
                while idx < messages.len() {
                    if let LlmMessage::ToolResult {
                        call_id,
                        content,
                        image_png_base64,
                        is_error,
                        ..
                    } = &messages[idx]
                    {
                        let result_content = if profile.supports_vision {
                            if let Some(b64) = image_png_base64 {
                                json!([
                                    { "type": "text", "text": content },
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": b64
                                        }
                                    }
                                ])
                            } else {
                                Value::String(content.clone())
                            }
                        } else {
                            Value::String(content.clone())
                        };
                        let mut item = json!({
                            "type": "tool_result",
                            "tool_use_id": call_id,
                            "content": result_content
                        });
                        if *is_error {
                            if let Some(obj) = item.as_object_mut() {
                                obj.insert("is_error".to_owned(), Value::Bool(true));
                            }
                        }
                        blocks.push(item);
                        idx += 1;
                    } else {
                        break;
                    }
                }
                wire_msgs.push(json!({ "role": "user", "content": blocks }));
            }
        }
    }

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(profile.model.clone()));
    body.insert(
        "max_tokens".to_owned(),
        json!(profile.max_tokens.max(1)),
    );
    body.insert("stream".to_owned(), Value::Bool(true));
    if !system_prompt.trim().is_empty() {
        body.insert("system".to_owned(), Value::String(system_prompt.to_owned()));
    }
    body.insert("messages".to_owned(), Value::Array(wire_msgs));
    if let Some(temp) = profile.temperature {
        body.insert("temperature".to_owned(), json!(temp));
    }
    if !tools.is_empty() {
        let tool_arr: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": sanitize_schema_for_llm(t.parameters.clone(), ProviderKind::Anthropic),
                })
            })
            .collect();
        body.insert("tools".to_owned(), Value::Array(tool_arr));
    }

    (
        anthropic_messages_url(&profile.base_url),
        headers,
        Value::Object(body),
    )
}

fn build_gemini_request(
    profile: &ApiProviderProfile,
    api_key: &str,
    system_prompt: &str,
    messages: &[LlmMessage],
    tools: &[LlmToolDef],
) -> (String, Vec<(String, String)>, Value) {
    let mut headers = vec![("Content-Type".to_owned(), "application/json".to_owned())];
    if !api_key.is_empty() {
        headers.push(("x-goog-api-key".to_owned(), api_key.to_owned()));
    }
    for (k, v) in &profile.extra_headers {
        headers.push((k.clone(), v.clone()));
    }

    let mut contents: Vec<Value> = Vec::new();
    let mut idx = 0;
    while idx < messages.len() {
        match &messages[idx] {
            LlmMessage::User {
                text,
                images_png_b64,
            } => {
                let mut parts = vec![json!({ "text": text })];
                if profile.supports_vision {
                    for b64 in images_png_b64 {
                        parts.push(json!({
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": b64
                            }
                        }));
                    }
                }
                contents.push(json!({ "role": "user", "parts": parts }));
                idx += 1;
            }
            LlmMessage::Assistant {
                text, tool_calls, ..
            } => {
                let mut parts: Vec<Value> = Vec::new();
                if !text.is_empty() {
                    parts.push(json!({ "text": text }));
                }
                for tc in tool_calls {
                    let mut p = Map::new();
                    p.insert(
                        "functionCall".to_owned(),
                        json!({
                            "name": tc.name,
                            "args": tc.arguments
                        }),
                    );
                    if let Some(ref sig) = tc.thought_signature {
                        p.insert("thoughtSignature".to_owned(), Value::String(sig.clone()));
                    }
                    parts.push(Value::Object(p));
                }
                if parts.is_empty() {
                    parts.push(json!({ "text": "" }));
                }
                contents.push(json!({ "role": "model", "parts": parts }));
                idx += 1;
            }
            LlmMessage::ToolResult { .. } => {
                let mut parts: Vec<Value> = Vec::new();
                while idx < messages.len() {
                    if let LlmMessage::ToolResult {
                        name,
                        content,
                        image_png_base64,
                        is_error,
                        ..
                    } = &messages[idx]
                    {
                        let resp_val = if *is_error {
                            json!({ "error": content })
                        } else {
                            serde_json::from_str::<Value>(content)
                                .map(|parsed| json!({ "result": parsed }))
                                .unwrap_or_else(|_| json!({ "result": content }))
                        };
                        parts.push(json!({
                            "functionResponse": {
                                "name": name,
                                "response": resp_val
                            }
                        }));
                        if profile.supports_vision {
                            if let Some(b64) = image_png_base64 {
                                parts.push(json!({
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": b64
                                    }
                                }));
                            }
                        }
                        idx += 1;
                    } else {
                        break;
                    }
                }
                contents.push(json!({ "role": "user", "parts": parts }));
            }
        }
    }

    let mut body = Map::new();
    body.insert("contents".to_owned(), Value::Array(contents));
    if !system_prompt.trim().is_empty() {
        body.insert(
            "systemInstruction".to_owned(),
            json!({ "parts": [{ "text": system_prompt }] }),
        );
    }
    let mut gen_cfg = Map::new();
    if profile.max_tokens > 0 {
        gen_cfg.insert("maxOutputTokens".to_owned(), json!(profile.max_tokens));
    }
    if let Some(temp) = profile.temperature {
        gen_cfg.insert("temperature".to_owned(), json!(temp));
    }
    if !gen_cfg.is_empty() {
        body.insert("generationConfig".to_owned(), Value::Object(gen_cfg));
    }
    if !tools.is_empty() {
        let decls: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": sanitize_schema_for_llm(t.parameters.clone(), ProviderKind::Gemini),
                })
            })
            .collect();
        body.insert(
            "tools".to_owned(),
            json!([{ "functionDeclarations": decls }]),
        );
    }

    (
        gemini_stream_url(&profile.base_url, &profile.model),
        headers,
        Value::Object(body),
    )
}

struct PartialToolCall {
    id: String,
    name: String,
    args_buf: String,
    thought_signature: Option<String>,
}

struct StreamAccumulator {
    kind: ProviderKind,
    last_event: String,
    text: String,
    thinking: String,
    partial_tools: BTreeMap<usize, PartialToolCall>,
    ready_tools: Vec<LlmToolCall>,
    finish_reason: Option<String>,
    gemini_call_seq: usize,
}

impl StreamAccumulator {
    fn new(kind: ProviderKind) -> Self {
        Self {
            kind,
            last_event: String::new(),
            text: String::new(),
            thinking: String::new(),
            partial_tools: BTreeMap::new(),
            ready_tools: Vec::new(),
            finish_reason: None,
            gemini_call_seq: 0,
        }
    }

    fn ingest_sse_json<F: FnMut(LlmStreamDelta)>(&mut self, data: &str, on_delta: &mut F) {
        let Ok(val) = serde_json::from_str::<Value>(data) else {
            return;
        };
        match self.kind {
            ProviderKind::OpenAiCompat => self.ingest_openai_chunk(&val, on_delta),
            ProviderKind::Anthropic => self.ingest_anthropic_chunk(&val, on_delta),
            ProviderKind::Gemini => self.ingest_gemini_chunk(&val, on_delta),
        }
    }

    fn ingest_non_streaming_json<F: FnMut(LlmStreamDelta)>(&mut self, raw: &str, on_delta: &mut F) {
        let Ok(val) = serde_json::from_str::<Value>(raw) else {
            return;
        };
        match self.kind {
            ProviderKind::OpenAiCompat => {
                if let Some(msg) = val
                    .get("choices")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("message"))
                {
                    if let Some(rc) = msg.get("reasoning_content").and_then(Value::as_str) {
                        if !rc.is_empty() {
                            self.thinking.push_str(rc);
                            on_delta(LlmStreamDelta::Thinking(rc.to_owned()));
                        }
                    }
                    if let Some(t) = msg.get("content").and_then(Value::as_str) {
                        if !t.is_empty() {
                            self.text.push_str(t);
                            on_delta(LlmStreamDelta::Text(t.to_owned()));
                        }
                    }
                    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                        for (idx, tc) in tcs.iter().enumerate() {
                            let id = tc
                                .get("id")
                                .and_then(Value::as_str)
                                .map(str::to_owned)
                                .unwrap_or_else(|| format!("call_{idx}"));
                            let name = tc
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned();
                            let args_str = tc
                                .get("function")
                                .and_then(|f| f.get("arguments"))
                                .and_then(Value::as_str)
                                .unwrap_or("{}");
                            let arguments = serde_json::from_str(args_str)
                                .unwrap_or_else(|_| Value::Object(Map::new()));
                            if !name.is_empty() {
                                self.ready_tools.push(LlmToolCall {
                                    id,
                                    name,
                                    arguments,
                                    thought_signature: None,
                                });
                            }
                        }
                    }
                }
            }
            ProviderKind::Anthropic => {
                if let Some(blocks) = val.get("content").and_then(Value::as_array) {
                    for b in blocks {
                        match b.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(Value::as_str) {
                                    self.text.push_str(t);
                                    on_delta(LlmStreamDelta::Text(t.to_owned()));
                                }
                            }
                            Some("thinking") => {
                                if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                                    self.thinking.push_str(t);
                                    on_delta(LlmStreamDelta::Thinking(t.to_owned()));
                                }
                            }
                            Some("tool_use") => {
                                let id = b
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("toolu_0")
                                    .to_owned();
                                let name = b
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_owned();
                                let arguments = b
                                    .get("input")
                                    .cloned()
                                    .unwrap_or_else(|| Value::Object(Map::new()));
                                if !name.is_empty() {
                                    self.ready_tools.push(LlmToolCall {
                                        id,
                                        name,
                                        arguments,
                                        thought_signature: None,
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            ProviderKind::Gemini => self.ingest_gemini_chunk(&val, on_delta),
        }
    }

    fn ingest_openai_chunk<F: FnMut(LlmStreamDelta)>(&mut self, val: &Value, on_delta: &mut F) {
        let Some(choice) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        else {
            return;
        };
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(fr.to_owned());
        }
        let Some(delta) = choice.get("delta") else {
            return;
        };
        if let Some(rc) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(Value::as_str)
        {
            if !rc.is_empty() {
                self.thinking.push_str(rc);
                on_delta(LlmStreamDelta::Thinking(rc.to_owned()));
            }
        }
        if let Some(t) = delta.get("content").and_then(Value::as_str) {
            if !t.is_empty() {
                self.text.push_str(t);
                on_delta(LlmStreamDelta::Text(t.to_owned()));
            }
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let entry = self
                    .partial_tools
                    .entry(idx)
                    .or_insert_with(|| PartialToolCall {
                        id: format!("call_{idx}"),
                        name: String::new(),
                        args_buf: String::new(),
                        thought_signature: None,
                    });
                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                    if !id.is_empty() {
                        entry.id = id.to_owned();
                    }
                }
                if let Some(f) = tc.get("function") {
                    if let Some(n) = f.get("name").and_then(Value::as_str) {
                        entry.name.push_str(n);
                    }
                    if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                        entry.args_buf.push_str(a);
                    }
                }
            }
        }
    }

    fn ingest_anthropic_chunk<F: FnMut(LlmStreamDelta)>(&mut self, val: &Value, on_delta: &mut F) {
        let ev_type = val
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or(self.last_event.as_str());
        match ev_type {
            "content_block_start" => {
                let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                if let Some(cb) = val.get("content_block") {
                    if cb.get("type").and_then(Value::as_str) == Some("tool_use") {
                        let id = cb
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("toolu_0")
                            .to_owned();
                        let name = cb
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        self.partial_tools.insert(
                            idx,
                            PartialToolCall {
                                id,
                                name,
                                args_buf: String::new(),
                                thought_signature: None,
                            },
                        );
                    }
                }
            }
            "content_block_delta" => {
                let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let Some(delta) = val.get("delta") else {
                    return;
                };
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        if let Some(t) = delta.get("text").and_then(Value::as_str) {
                            if !t.is_empty() {
                                self.text.push_str(t);
                                on_delta(LlmStreamDelta::Text(t.to_owned()));
                            }
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(t) = delta.get("thinking").and_then(Value::as_str) {
                            if !t.is_empty() {
                                self.thinking.push_str(t);
                                on_delta(LlmStreamDelta::Thinking(t.to_owned()));
                            }
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(part) = delta.get("partial_json").and_then(Value::as_str) {
                            if let Some(entry) = self.partial_tools.get_mut(&idx) {
                                entry.args_buf.push_str(part);
                            }
                        }
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(sr) = val
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str)
                {
                    self.finish_reason = Some(sr.to_owned());
                }
            }
            _ => {}
        }
    }

    fn ingest_gemini_chunk<F: FnMut(LlmStreamDelta)>(&mut self, val: &Value, on_delta: &mut F) {
        let Some(cand) = val
            .get("candidates")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        else {
            return;
        };
        if let Some(fr) = cand.get("finishReason").and_then(Value::as_str) {
            self.finish_reason = Some(fr.to_owned());
        }
        let Some(parts) = cand
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(Value::as_array)
        else {
            return;
        };
        for part in parts {
            let is_thought = part.get("thought").and_then(Value::as_bool).unwrap_or(false);
            if let Some(t) = part.get("text").and_then(Value::as_str) {
                if !t.is_empty() {
                    if is_thought {
                        self.thinking.push_str(t);
                        on_delta(LlmStreamDelta::Thinking(t.to_owned()));
                    } else {
                        self.text.push_str(t);
                        on_delta(LlmStreamDelta::Text(t.to_owned()));
                    }
                }
            }
            if let Some(fc) = part.get("functionCall") {
                if let Some(name) = fc.get("name").and_then(Value::as_str) {
                    let args = fc
                        .get("args")
                        .cloned()
                        .unwrap_or_else(|| Value::Object(Map::new()));
                    let sig = part
                        .get("thoughtSignature")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    self.gemini_call_seq += 1;
                    self.ready_tools.push(LlmToolCall {
                        id: format!("gemini_call_{}", self.gemini_call_seq),
                        name: name.to_owned(),
                        arguments: args,
                        thought_signature: sig,
                    });
                }
            }
        }
    }

    fn finish(mut self) -> LlmTurnOutput {
        for (_, pt) in self.partial_tools {
            if pt.name.trim().is_empty() {
                continue;
            }
            let args = if pt.args_buf.trim().is_empty() {
                Value::Object(Map::new())
            } else {
                serde_json::from_str(&pt.args_buf).unwrap_or_else(|_| Value::Object(Map::new()))
            };
            self.ready_tools.push(LlmToolCall {
                id: pt.id,
                name: pt.name,
                arguments: args,
                thought_signature: pt.thought_signature,
            });
        }
        LlmTurnOutput {
            text: self.text,
            thinking: (!self.thinking.is_empty()).then_some(self.thinking),
            tool_calls: self.ready_tools,
            finish_reason: self.finish_reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_schema_strips_uint_formats_and_nullable_arrays_for_gemini() {
        let raw = json!({
            "type": "object",
            "properties": {
                "frame": { "type": ["integer", "null"], "format": "uint16" },
                "mode": { "anyOf": [{ "type": "string", "enum": ["a", "b"] }, { "type": "null" }] }
            },
            "additionalProperties": false
        });
        let cleaned = sanitize_schema_for_llm(raw, ProviderKind::Gemini);
        assert!(cleaned.get("additionalProperties").is_none());
        let frame = &cleaned["properties"]["frame"];
        assert_eq!(frame["type"], "integer");
        assert_eq!(frame["nullable"], true);
        assert!(frame.get("format").is_none());
        let mode = &cleaned["properties"]["mode"];
        assert_eq!(mode["type"], "string");
        assert_eq!(mode["nullable"], true);
    }

    #[test]
    fn openai_streaming_accumulator_reassembles_split_tool_calls() {
        let mut acc = StreamAccumulator::new(ProviderKind::OpenAiCompat);
        let mut deltas = Vec::new();
        acc.ingest_sse_json(
            r#"{"choices":[{"delta":{"reasoning_content":"think ","content":"hi"}}]}"#,
            &mut |d| deltas.push(d),
        );
        acc.ingest_sse_json(
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"workspace_open","arguments":"{\"path\":"}}]}}]}"#,
            &mut |d| deltas.push(d),
        );
        acc.ingest_sse_json(
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"/tmp/a.swf\"}"}}]},"finish_reason":"tool_calls"}]}"#,
            &mut |d| deltas.push(d),
        );
        let out = acc.finish();
        assert_eq!(out.text, "hi");
        assert_eq!(out.thinking.as_deref(), Some("think "));
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "workspace_open");
        assert_eq!(out.tool_calls[0].arguments["path"], "/tmp/a.swf");
    }
}
