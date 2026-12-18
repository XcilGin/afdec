//! BYOK API Agent orchestrator: native multi-turn streaming & 28-tool Afdec execution loop
//! against OpenAI / OpenAI-compatible, Anthropic Claude, and Google Gemini APIs.

use crate::config::{
    generate_id, now_ms, ApiProviderProfile, ChatMessage, ChatSession, ChatToolStep,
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
    pub provider: Option<ApiProviderProfile>,
    pub proxy_url: Option<String>,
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
                    .map(|s| format!("{}({})", s.name, if s.ok { "ok" } else { "err" }))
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

/// Executes one complete BYOK API Agent turn, streaming [`AgentEvent`]s.
pub async fn run_chat_turn(
    state: Arc<StudioState>,
    req: ChatTurnRequest,
    cancel_ctrl: CancelController,
    cancel_tok: CancellationToken,
    tx: mpsc::UnboundedSender<AgentEvent>,
) {
    let engine_label = req
        .provider
        .as_ref()
        .map(|p| format!("{} · {}", p.name, p.model))
        .unwrap_or_else(|| "API".to_owned());

    let _ = tx.send(AgentEvent::RunStarted {
        run_id: req.run_id.clone(),
        session_id: req.session_id.clone(),
        engine_label: engine_label.clone(),
    });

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

    let Some(provider) = req.provider else {
        let _ = tx.send(AgentEvent::RunError {
            error: "尚未配置 API Key。请点击「配置 API Key」填入你的密钥，或点击「链接自己的 CLI」复制接入提示词直接发给你的本地 CLI。".to_owned(),
        });
        return;
    };

    let outcome = run_api_agent_loop(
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
    .await;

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
