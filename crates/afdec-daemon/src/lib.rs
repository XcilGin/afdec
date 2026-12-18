//! Layer 4 (Milestone M5): Dual-Protocol High-Concurrency Async Daemon (`tokio` multi-thread):
//! - MCP Server (`stdio` zero-stdout-pollution + Streamable HTTP POST/SSE)
//! - Local High-Speed JSON-RPC 2.0 Server (`stdio`, Unix Domain Socket, Windows Named Pipe, TCP)
//!   supporting NDJSON and LSP `Content-Length` framing, `$/cancelRequest`, and `afdec/progress`.
//!
//! This is the ONLY crate in the workspace allowed to introduce `tokio` (`ARCHITECTURE.md` §5).

#![forbid(unsafe_code)]

pub mod dispatch;
pub mod io_prim;
pub mod mcp_server;
pub mod rpc_server;
pub mod session;

pub use dispatch::{
    dispatch_tool, dispatch_tool_scoped, engine_error_to_rpc, DispatchedToolOutput,
};
pub use mcp_server::{
    bind_mcp_http, handle_mcp_http_request, is_allowed_local_origin, run_mcp_http, run_mcp_stdio,
    serve_mcp_http_listener,
};
pub use rpc_server::{run_rpc_daemon, DaemonTransport};
pub use session::{DaemonCore, ProtocolMode, ToolObservation, ToolObserver};
pub use tokio;
