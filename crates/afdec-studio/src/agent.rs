//! Unified Agent orchestrator executing turns in either:
//! - **BYOK API Key Mode**: native multi-turn streaming & 28-tool loop against OpenAI/Compat, Anthropic, or Gemini
//! - **Bridged Local CLI Mode**: spawns the user's linked CLI connected to Afdec Studio's live shared MCP server,
//!   streaming stdout/stderr AND live MCP tool observations (including rendered PNGs) in real time.

use crate::cli_bridge::{run_cli_turn, CliStreamEvent};
use crate::config::{
    generate_id, now_ms, ApiProviderProfile, ChatMessage, ChatMode, ChatSession, ChatToolStep,
    CliProfile,
};
use crate::llm::{stream_llm_turn, CancelController, LlmMessage, LlmStreamDelta, LlmToolDef};
use crate::server::StudioState;
use afdec_daemon::{dispatch_tool_scoped, ToolObservation};
use afdec_engine::afdec_core::ClientScopeId;
use afdec_engine::{CancellationToken, Engine};
use afdec_proto::{all_mcp_tool_descriptors, RpcId, ToolId};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;

const MAX_LLM_TOOL_RESULT_CHARS: usize = 42_000;
const MAX_UI_PREVIEW_CHARS: usize = 2_400;

/// Streaming SSE events emitted by `POST /api/chat/send`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    RunStarted {
        run_id: String,
        session_id: String,
        mode: ChatMode,
        engine_label: String,
    },
    Status {
        text: String,
    },
    ThinkingDelta {
        delta: String,
    },
    TextDelta {
        delta: String,
    },
    ToolStart {
        call_id: String,
        name: String,
        arguments: Value,
    },
    ToolDone {
        call_id: String,
        name: String,
        ok: bool,
        duration_ms: u64,
        result_preview: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        image_png_base64: Option<String>,
    },
    RunCompleted {
        session_id: String,
        session_title: String,
        message: ChatMessage,
    },
    RunError {
        error: String,
    },
}

pub struct ChatTurnRequest {
    pub run_id: String,
    pub session_id: String,
    pub user_message: String,
    pub mode: ChatMode,
    pub provider: Option<ApiProviderProfile>,
    pub proxy_url: Option<String>,
    pub cli: Option<CliProfile>,
    pub active_workspace_id: Option<u64>,
    pub max_tool_turns: u32,
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut iter = s.char_indices();
    if let Some((byte_idx, _)) = iter.nth(max_chars) {
        let mut out = s[..byte_idx].to_owned();
        out.push_str("\n… [truncated; use detail_level=\"summary\" or pagination for smaller payloads]");
        out
    } else {
        s.to_owned()
    }
}

fn describe_open_workspaces(engine: &Engine, active_workspace_id: Option<u64>) -> String {
    let mut ids = engine.list_workspaces();
    ids.sort_by_key(|w| w.0);
    if ids.is_empty() {
        return "Currently open workspaces: (none). If the user supplies a .swf file or directory path, call `workspace_open` first.".to_owned();
    }
    let mut out = String::from("Currently open live workspaces in this Afdec engine:\n");
    for ws_id in ids {
        let marker = if active_workspace_id == Some(ws_id.0) {
            " [ACTIVE]"
        } else {
            ""
        };
        if let (Ok(status), Ok(ov)) = (
            engine.workspace_detailed_status(ws_id),
            engine.workspace_overview(ws_id, None),
        ) {
            let root = engine
                .with_workspace_graph(ws_id, |g| {
                    Ok(g.root_path
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned()))
                })
                .ok()
                .flatten();
            out.push_str(&format!(
                "- workspace_id={}{} | head=r{} | root=`{}` | movies={} | symbols={} | as3_classes={} | as2_units={}\n",
                ws_id.0,
                marker,
                status.head_revision.0,
                root.as_deref().unwrap_or("(in-memory)"),
                ov.movie_count,
                ov.total_symbols,
                ov.total_as3_classes,
                ov.total_as2_units
            ));
            for m in ov.movies.iter().take(12) {
                out.push_str(&format!(
                    "    * alias=`{}` vm={:?} swf_v={} {}x{} @ {:.1}fps frames={} rel_path=`{}`\n",
                    m.alias,
                    m.vm,
                    m.swf_version,
                    m.stage_size_px.w as i64,
                    m.stage_size_px.h as i64,
                    m.fps,
                    m.frame_count,
                    m.rel_path.as_deref().unwrap_or("(in-memory)")
                ));
            }
        }
    }
    out
}

fn build_api_system_prompt(engine: &Engine, active_workspace_id: Option<u64>) -> String {
    let ws_summary = describe_open_workspaces(engine, active_workspace_id);
    format!(
        "You are Afdec Studio Assistant, an expert AI Flash/SWF reverse-engineering, decompilation, \
         visual authoring, and binary patching engineer backed by the live Afdec semantic engine.\n\n\
         {ws_summary}\n\
         Guidelines:\n\
         1. Use Afdec's semantic tools directly instead of guessing SWF contents. Prefer `detail_level: \"summary\"` or `\"standard\"` and pagination (`limit`, `cursor`) to stay crisp.\n\
         2. Before calling `code_write`, always call `code_read` first to inspect the exact bijective Afdec-AS3/AS2 source and obtain its `content_hash` (`expected_hash`).\n\
         3. For complex multi-step modifications, inspect impact with `graph_impact` / `graph_xref` and verify with `code_verify` before saving via `workspace_save`.\n\
         4. Use `visual_render` (with optional `debug_overlay: true`) and `visual_diff` whenever the user asks to preview, inspect UI layout, or compare visual changes.\n\
         5. Respond clearly in the user's language (Chinese if the user writes in Chinese) with concrete URIs, revision IDs, and verification status."
    )
}

fn build_cli_prompt(
    engine: &Engine,
    active_workspace_id: Option<u64>,
    prior_messages: &[ChatMessage],
    user_message: &str,
) -> String {
    let ws_summary = describe_open_workspaces(engine, active_workspace_id);
    let mut prompt = format!(
        "[Afdec Studio Live Context]\n\
         You are connected to Afdec Studio's live shared MCP server (`afdec`). \
         All tools you call through the `afdec` MCP server operate directly on the live workspaces shown below, \
         and your edits and renders update Afdec Studio's UI in real time.\n\n\
         {ws_summary}\n"
    );

    // Include up to last 6 turns of compact conversation context for continuity
    let recent_start = prior_messages.len().saturating_sub(6);
    let recent = &prior_messages[recent_start..];
    if !recent.is_empty() {
        prompt.push_str("\n[Recent Conversation Context]\n");
        for m in recent {
            let snippet = truncate_chars(&m.content, 800);
            prompt.push_str(&format!("{}: {}\n", m.role, snippet));
        }
    }

    prompt.push_str("\n[Current User Request]\n");
    prompt.push_str(user_message);
    prompt
}

fn build_afdec_tool_defs() -> Vec<LlmToolDef> {
    all_mcp_tool_descriptors()
        .into_iter()
        .map(|d| LlmToolDef {
            name: d.name,
            description: d.description,
            parameters: d.input_schema,
        })
        .collect()
}

fn active_workspace_source_path(engine: &Engine, active_workspace_id: Option<u64>) -> Option<String> {
    let ws_id = active_workspace_id
        .map(afdec_engine::afdec_core::WorkspaceId)
        .or_else(|| {
            let mut ids = engine.list_workspaces();
            ids.sort_by_key(|w| w.0);
            ids.first().copied()
        })?;
    engine
        .with_workspace_graph(ws_id, |g| {
            Ok(g.root_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()))
        })
        .ok()
        .flatten()
}

fn build_session_history_for_api(messages: &[ChatMessage]) -> Vec<LlmMessage> {
    let start = messages.len().saturating_sub(24);
    let mut out = Vec::new();
    for msg in &messages[start..] {
        if msg.role == "user" {
            out.push(LlmMessage::User {
                text: msg.content.clone(),
                images_png_b64: Vec::new(),
            });
        } else if msg.role == "assistant" {
            let mut content = msg.content.clone();
            if !msg.tool_steps.is_empty() {
                let summary: Vec<String> = msg
                    .tool_steps
                    .iter()
                    .map(|s| {
                        format!(
                            "{}({})",
                            s.name,
                            if s.ok { "ok" } else { "err" }
                        )
                    })
                    .collect();
                if !content.is_empty() {
                    content.push_str("\n\n");
                }
                content.push_str(&format!("[Previous tools used: {}]", summary.join(", ")));
            }
            out.push(LlmMessage::Assistant {
                text: content,
                thinking: None,
                tool_calls: Vec::new(),
            });
        }
    }
    out
}

/// Executes one complete chat turn (API Key mode or Bridged CLI mode), streaming [`AgentEvent`]s.
pub async fn run_chat_turn(
    state: Arc<StudioState>,
    req: ChatTurnRequest,
    cancel_ctrl: CancelController,
    cancel_tok: CancellationToken,
    tx: mpsc::UnboundedSender<AgentEvent>,
) {
    let engine_label = match req.mode {
        ChatMode::Api => req
            .provider
            .as_ref()
            .map(|p| format!("{} · {}", p.name, p.model))
            .unwrap_or_else(|| "API".to_owned()),
        ChatMode::Cli => req
            .cli
            .as_ref()
            .map(|c| format!("CLI · {}", c.name))
            .unwrap_or_else(|| "CLI".to_owned()),
    };

    let _ = tx.send(AgentEvent::RunStarted {
        run_id: req.run_id.clone(),
        session_id: req.session_id.clone(),
        mode: req.mode,
        engine_label: engine_label.clone(),
    });

    // Append user message to session immediately & snapshot prior messages
    let (prior_messages, session_title) = {
        let mut store = state.sessions.lock().unwrap_or_else(|e| e.into_inner());
        let sess = match store.sessions.iter_mut().find(|s| s.id == req.session_id) {
            Some(s) => s,
            None => {
                let mut created = ChatSession::new("新对话");
                created.id = req.session_id.clone();
                store.sessions.insert(0, created);
                &mut store.sessions[0]
            }
        };
        let prior = sess.messages.clone();
        if sess.messages.is_empty() {
            let title_snippet: String = req.user_message.trim().chars().take(28).collect();
            if !title_snippet.is_empty() {
                sess.title = title_snippet;
            }
        }
        let title = sess.title.clone();
        sess.messages.push(ChatMessage {
            id: generate_id("msg"),
            role: "user".to_owned(),
            content: req.user_message.clone(),
            thinking: None,
            engine_label: None,
            tool_steps: Vec::new(),
            timestamp_ms: now_ms(),
        });
        sess.updated_ms = now_ms();
        let _ = store.save();
        (prior, title)
    };

    let outcome = match req.mode {
        ChatMode::Api => {
            let Some(provider) = req.provider else {
                let _ = tx.send(AgentEvent::RunError {
                    error: "尚未配置或选择 API Key，请点击右上角「配置 API Key / 链接 CLI」添加。".to_owned(),
                });
                return;
            };
            run_api_agent_loop(
                Arc::clone(&state),
                provider,
                req.proxy_url,
                req.active_workspace_id,
                req.max_tool_turns.clamp(1, 40),
                &prior_messages,
                &req.user_message,
                cancel_ctrl,
                cancel_tok,
                tx.clone(),
            )
            .await
        }
        ChatMode::Cli => {
            let Some(cli) = req.cli else {
                let _ = tx.send(AgentEvent::RunError {
                    error: "尚未链接或选择本地 CLI，请点击右上角「配置 API Key / 链接 CLI」启用或添加。".to_owned(),
                });
                return;
            };
            run_bridged_cli_turn(
                Arc::clone(&state),
                cli,
                req.active_workspace_id,
                &prior_messages,
                &req.user_message,
                cancel_ctrl,
                tx.clone(),
            )
            .await
        }
    };

    match outcome {
        Ok((text, thinking, tool_steps)) => {
            let assistant_msg = ChatMessage {
                id: generate_id("msg"),
                role: "assistant".to_owned(),
                content: text,
                thinking,
                engine_label: Some(engine_label),
                tool_steps,
                timestamp_ms: now_ms(),
            };
            {
                let mut store = state.sessions.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(sess) = store.sessions.iter_mut().find(|s| s.id == req.session_id) {
                    sess.messages.push(assistant_msg.clone());
                    sess.updated_ms = now_ms();
                    let _ = store.save();
                }
            }
            let _ = tx.send(AgentEvent::RunCompleted {
                session_id: req.session_id,
                session_title,
                message: assistant_msg,
            });
        }
        Err(err) => {
            let _ = tx.send(AgentEvent::RunError { error: err });
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_api_agent_loop(
    state: Arc<StudioState>,
    provider: ApiProviderProfile,
    proxy_url: Option<String>,
    active_workspace_id: Option<u64>,
    max_turns: u32,
    prior_messages: &[ChatMessage],
    user_message: &str,
    cancel_ctrl: CancelController,
    cancel_tok: CancellationToken,
    tx: mpsc::UnboundedSender<AgentEvent>,
) -> Result<(String, Option<String>, Vec<ChatToolStep>), String> {
    let tools = build_afdec_tool_defs();
    let mut llm_messages = build_session_history_for_api(prior_messages);
    llm_messages.push(LlmMessage::User {
        text: user_message.to_owned(),
        images_png_b64: Vec::new(),
    });

    let mut combined_text = String::new();
    let mut combined_thinking = String::new();
    let mut recorded_steps: Vec<ChatToolStep> = Vec::new();
    let mut call_seq: i64 = 1;

    for turn_idx in 0..max_turns {
        if cancel_ctrl.is_cancelled() || cancel_tok.is_cancelled() {
            return Err("已停止生成".to_owned());
        }

        let sys_prompt = build_api_system_prompt(&state.core.engine, active_workspace_id);
        let provider_clone = provider.clone();
        let msgs_clone = llm_messages.clone();
        let tools_clone = tools.clone();
        let proxy_clone = proxy_url.clone();
        let cancel_clone = cancel_ctrl.clone();
        let tx_delta = tx.clone();

        if turn_idx > 0 && !combined_text.is_empty() && !combined_text.ends_with('\n') {
            combined_text.push_str("\n\n");
            let _ = tx.send(AgentEvent::TextDelta {
                delta: "\n\n".to_owned(),
            });
        }

        let turn_out = tokio::task::spawn_blocking(move || {
            stream_llm_turn(
                &provider_clone,
                &sys_prompt,
                &msgs_clone,
                &tools_clone,
                proxy_clone.as_deref(),
                &cancel_clone,
                |delta| match delta {
                    LlmStreamDelta::Thinking(t) => {
                        let _ = tx_delta.send(AgentEvent::ThinkingDelta { delta: t });
                    }
                    LlmStreamDelta::Text(t) => {
                        let _ = tx_delta.send(AgentEvent::TextDelta { delta: t });
                    }
                },
            )
        })
        .await
        .map_err(|e| format!("LLM task join error: {e}"))??;

        if !turn_out.text.is_empty() {
            combined_text.push_str(&turn_out.text);
        }
        if let Some(ref th) = turn_out.thinking {
            if !combined_thinking.is_empty() {
                combined_thinking.push('\n');
            }
            combined_thinking.push_str(th);
        }

        if turn_out.tool_calls.is_empty() {
            break;
        }

        llm_messages.push(LlmMessage::Assistant {
            text: turn_out.text.clone(),
            thinking: turn_out.thinking.clone(),
            tool_calls: turn_out.tool_calls.clone(),
        });

        for tc in turn_out.tool_calls {
            if cancel_ctrl.is_cancelled() || cancel_tok.is_cancelled() {
                return Err("已停止生成".to_owned());
            }

            let _ = tx.send(AgentEvent::ToolStart {
                call_id: tc.id.clone(),
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            });

            let Some(tool_id) = ToolId::from_any_name(&tc.name) else {
                let err_msg = format!("unknown Afdec tool `{}`", tc.name);
                let step = ChatToolStep {
                    call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    arguments: tc.arguments.clone(),
                    ok: false,
                    duration_ms: 0,
                    result_preview: String::new(),
                    error: Some(err_msg.clone()),
                    image_png_base64: None,
                };
                let _ = tx.send(AgentEvent::ToolDone {
                    call_id: step.call_id.clone(),
                    name: step.name.clone(),
                    ok: false,
                    duration_ms: 0,
                    result_preview: String::new(),
                    error: Some(err_msg.clone()),
                    image_png_base64: None,
                });
                recorded_steps.push(step);
                llm_messages.push(LlmMessage::ToolResult {
                    call_id: tc.id,
                    name: tc.name,
                    content: json!({ "error": err_msg }).to_string(),
                    image_png_base64: None,
                    is_error: true,
                });
                continue;
            };

            let state_tool = Arc::clone(&state);
            let args_clone = tc.arguments.clone();
            let cancel_tool = cancel_tok.clone();
            let req_num = call_seq;
            call_seq += 1;

            let started = Instant::now();
            let dispatch_res = tokio::task::spawn_blocking(move || {
                let noop = |_phase: &str, _done: u64, _total: Option<u64>, _msg: &str| {};
                dispatch_tool_scoped(
                    &state_tool.core.engine,
                    ClientScopeId::DEFAULT,
                    tool_id,
                    args_clone,
                    true,
                    &RpcId::Number(req_num),
                    &cancel_tool,
                    &noop,
                )
            })
            .await
            .map_err(|e| format!("tool dispatch task failed: {e}"))?;
            let duration_ms = started.elapsed().as_millis() as u64;

            match dispatch_res {
                Ok(out) => {
                    let full_json =
                        serde_json::to_string(&out.json_result).unwrap_or_else(|_| "{}".to_owned());
                    let llm_payload = truncate_chars(&full_json, MAX_LLM_TOOL_RESULT_CHARS);
                    let ui_preview = truncate_chars(&full_json, MAX_UI_PREVIEW_CHARS);

                    state.record_tool_observation(ToolObservation {
                        tool: tool_id,
                        scope_id: ClientScopeId::DEFAULT.0,
                        arguments: tc.arguments.clone(),
                        ok: true,
                        duration_ms,
                        result_json: Some(out.json_result.clone()),
                        image_png_base64: out.mcp_image_png_base64.clone(),
                        error_message: None,
                    });

                    let step = ChatToolStep {
                        call_id: tc.id.clone(),
                        name: tool_id.mcp_name().to_owned(),
                        arguments: tc.arguments.clone(),
                        ok: true,
                        duration_ms,
                        result_preview: ui_preview.clone(),
                        error: None,
                        image_png_base64: out.mcp_image_png_base64.clone(),
                    };
                    let _ = tx.send(AgentEvent::ToolDone {
                        call_id: step.call_id.clone(),
                        name: step.name.clone(),
                        ok: true,
                        duration_ms,
                        result_preview: ui_preview,
                        error: None,
                        image_png_base64: out.mcp_image_png_base64.clone(),
                    });
                    recorded_steps.push(step);
                    llm_messages.push(LlmMessage::ToolResult {
                        call_id: tc.id,
                        name: tool_id.mcp_name().to_owned(),
                        content: llm_payload,
                        image_png_base64: out.mcp_image_png_base64,
                        is_error: false,
                    });
                }
                Err(rpc_err) => {
                    let err_json = serde_json::to_string(&rpc_err)
                        .unwrap_or_else(|_| rpc_err.message.clone());
                    let err_msg = rpc_err.message.clone();

                    state.record_tool_observation(ToolObservation {
                        tool: tool_id,
                        scope_id: ClientScopeId::DEFAULT.0,
                        arguments: tc.arguments.clone(),
                        ok: false,
                        duration_ms,
                        result_json: None,
                        image_png_base64: None,
                        error_message: Some(err_msg.clone()),
                    });

                    let step = ChatToolStep {
                        call_id: tc.id.clone(),
                        name: tool_id.mcp_name().to_owned(),
                        arguments: tc.arguments.clone(),
                        ok: false,
                        duration_ms,
                        result_preview: String::new(),
                        error: Some(err_msg.clone()),
                        image_png_base64: None,
                    };
                    let _ = tx.send(AgentEvent::ToolDone {
                        call_id: step.call_id.clone(),
                        name: step.name.clone(),
                        ok: false,
                        duration_ms,
                        result_preview: String::new(),
                        error: Some(err_msg),
                        image_png_base64: None,
                    });
                    recorded_steps.push(step);
                    llm_messages.push(LlmMessage::ToolResult {
                        call_id: tc.id,
                        name: tool_id.mcp_name().to_owned(),
                        content: truncate_chars(&err_json, 8000),
                        image_png_base64: None,
                        is_error: true,
                    });
                }
            }
        }
    }

    Ok((
        combined_text,
        (!combined_thinking.is_empty()).then_some(combined_thinking),
        recorded_steps,
    ))
}

async fn run_bridged_cli_turn(
    state: Arc<StudioState>,
    cli: CliProfile,
    active_workspace_id: Option<u64>,
    prior_messages: &[ChatMessage],
    user_message: &str,
    cancel_ctrl: CancelController,
    tx: mpsc::UnboundedSender<AgentEvent>,
) -> Result<(String, Option<String>, Vec<ChatToolStep>), String> {
    let prompt = build_cli_prompt(
        &state.core.engine,
        active_workspace_id,
        prior_messages,
        user_message,
    );
    let ws_path = active_workspace_source_path(&state.core.engine, active_workspace_id);
    let mcp_url = state.mcp_url.clone();
    let afdec_bin = state.afdec_bin.clone();

    let mut obs_rx = state.tool_obs_bus.subscribe();
    let (cli_ev_tx, mut cli_ev_rx) = mpsc::unbounded_channel::<CliStreamEvent>();

    let mut handle = tokio::task::spawn_blocking(move || {
        run_cli_turn(
            &cli,
            &prompt,
            &mcp_url,
            &afdec_bin,
            ws_path.as_deref(),
            &cancel_ctrl,
            |ev| {
                let _ = cli_ev_tx.send(ev);
            },
        )
    });

    let mut recorded_steps: Vec<ChatToolStep> = Vec::new();
    let mut obs_seq: u64 = 1;

    let forward_obs = |obs: ToolObservation,
                       steps: &mut Vec<ChatToolStep>,
                       seq: &mut u64,
                       out_tx: &mpsc::UnboundedSender<AgentEvent>| {
        // Only attach observations coming from non-default scopes (external/bridged MCP HTTP sessions)
        if obs.scope_id == ClientScopeId::DEFAULT.0 {
            return;
        }
        let call_id = format!("cli_mcp_{}", *seq);
        *seq += 1;
        let preview = obs
            .result_json
            .as_ref()
            .and_then(|v| serde_json::to_string(v).ok())
            .map(|s| truncate_chars(&s, MAX_UI_PREVIEW_CHARS))
            .unwrap_or_default();
        let step = ChatToolStep {
            call_id: call_id.clone(),
            name: obs.tool.mcp_name().to_owned(),
            arguments: obs.arguments,
            ok: obs.ok,
            duration_ms: obs.duration_ms,
            result_preview: preview.clone(),
            error: obs.error_message.clone(),
            image_png_base64: obs.image_png_base64.clone(),
        };
        let _ = out_tx.send(AgentEvent::ToolDone {
            call_id,
            name: step.name.clone(),
            ok: step.ok,
            duration_ms: step.duration_ms,
            result_preview: preview,
            error: step.error.clone(),
            image_png_base64: step.image_png_base64.clone(),
        });
        steps.push(step);
    };

    let cli_result = loop {
        tokio::select! {
            res = &mut handle => break res,
            Some(ev) = cli_ev_rx.recv() => {
                match ev {
                    CliStreamEvent::Thinking(d) => { let _ = tx.send(AgentEvent::ThinkingDelta { delta: d }); }
                    CliStreamEvent::Text(d) => { let _ = tx.send(AgentEvent::TextDelta { delta: d }); }
                    CliStreamEvent::Status(s) => { let _ = tx.send(AgentEvent::Status { text: s }); }
                }
            }
            Ok(obs) = obs_rx.recv() => {
                forward_obs(obs, &mut recorded_steps, &mut obs_seq, &tx);
            }
        }
    };

    // Drain any final events queued right before CLI exit
    while let Ok(ev) = cli_ev_rx.try_recv() {
        match ev {
            CliStreamEvent::Thinking(d) => {
                let _ = tx.send(AgentEvent::ThinkingDelta { delta: d });
            }
            CliStreamEvent::Text(d) => {
                let _ = tx.send(AgentEvent::TextDelta { delta: d });
            }
            CliStreamEvent::Status(s) => {
                let _ = tx.send(AgentEvent::Status { text: s });
            }
        }
    }
    while let Ok(obs) = obs_rx.try_recv() {
        forward_obs(obs, &mut recorded_steps, &mut obs_seq, &tx);
    }

    let (text, thinking) = cli_result.map_err(|e| format!("CLI task join error: {e}"))??;
    Ok((text, thinking, recorded_steps))
}
