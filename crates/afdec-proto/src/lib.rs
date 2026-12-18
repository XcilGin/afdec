//! Layer 4 (Milestone M5): Transport-Independent Single-Source-of-Truth 24-Tool Protocol
//! Contract (`serde` + `schemars`), Dual JSON-RPC / MCP Routing Table, Token-Budget Projection,
//! Opaque Cursor Pagination, RFC 4648 Base64, and Structured `-32001`..`-32099` Error Payloads.
//!
//! Strictly depends ONLY on `afdec-core` + whitelisted serialization crates (zero `tokio`, zero I/O).

#![forbid(unsafe_code)]

pub mod base64;
pub mod error;
pub mod mcp;
pub mod pagination;
pub mod pattern;
pub mod registry;
pub mod rpc;
pub mod tools;

pub use afdec_core;
pub use serde_json;

pub use base64::{decode_base64, encode_base64, encode_base64_url_nopad, Base64Error};
pub use error::{
    ProtoErrorData, RpcErrorObject, JSONRPC_INTERNAL_ERROR, JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST, JSONRPC_METHOD_NOT_FOUND, JSONRPC_PARSE_ERROR,
};
pub use mcp::{
    negotiate_protocol_version, McpCallToolParams, McpCallToolResult, McpContentBlock,
    McpImplementationInfo, McpInitializeParams, McpInitializeResult, McpListToolsResult,
    McpReadResourceParams, McpReadResourceResult, McpResource, McpResourceContents,
    McpResourceTemplate, McpResourcesCapability, McpServerCapabilities, McpToolAnnotations,
    McpToolDescriptor, McpToolsCapability, MCP_PROTOCOL_VERSION_2024, MCP_PROTOCOL_VERSION_LATEST,
};
pub use pagination::{
    clamp_limit, decode_cursor, encode_cursor, paginate_items, DetailLevel, DetailProjectable,
    PageSlice, DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT,
};
pub use pattern::{MatchSpan, TextMatcher};
pub use registry::{all_mcp_tool_descriptors, ToolId};
pub use rpc::{
    AfdecProgressParams, CancelRequestParams, FramingMode, JsonRpcIncoming, JsonRpcNotification,
    JsonRpcResponse, RpcId, RpcIdKey,
};
pub use tools::*;
