//! Afdec Studio — Zero-dependency embedded local AI workbench & live shared MCP host for Afdec.
//!
//! Features:
//! - Bring Your Own API Key (BYOK): OpenAI / OpenAI-compatible, Anthropic Claude, Google Gemini
//!   with full streaming + 28-tool Afdec execution loop & multimodal PNG rendering feedback.
//! - Zero-Form CLI Linking: Generates a ready-to-paste prompt & live shared MCP bridge (`afdec mcp-proxy`)
//!   so users simply send one prompt to their own CLI (Claude Code, Codex, Gemini CLI, Cursor, Antigravity)
//!   and watch edits & renders sync live inside Afdec Studio.

#![forbid(unsafe_code)]

pub mod agent;
pub mod config;
pub mod llm;
pub mod mcp_proxy;
pub mod picker;
pub mod server;

pub use mcp_proxy::run_mcp_proxy;
pub use server::{bind_studio_server, run_studio, serve_studio_listener, StudioOptions, StudioState};
