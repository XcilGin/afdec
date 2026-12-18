//! Afdec Studio — Zero-dependency embedded local AI workbench & CLI bridge for Afdec.
//!
//! Features:
//! - Bring Your Own API Key (BYOK): OpenAI / OpenAI-compatible, Anthropic Claude, Google Gemini
//!   with full streaming + 28-tool Afdec execution loop & multimodal PNG rendering feedback.
//! - Local CLI Bridge: Auto-detect and invoke local AI Coding CLIs (`claude`, `codex`, `gemini`,
//!   `opencode`, or custom CLIs) attached directly to Afdec Studio's live shared MCP server via
//!   Streamable HTTP or `afdec mcp-proxy`.
//! - Live Shared SWF Workspace: Open/inspect/preview/verify/save SWF files synchronized in real
//!   time across the UI, built-in API Agent, and bridged local CLIs.

#![forbid(unsafe_code)]

pub mod agent;
pub mod cli_bridge;
pub mod config;
pub mod llm;
pub mod mcp_proxy;
pub mod picker;
pub mod server;

pub use mcp_proxy::run_mcp_proxy;
pub use server::{bind_studio_server, run_studio, serve_studio_listener, StudioOptions, StudioState};
