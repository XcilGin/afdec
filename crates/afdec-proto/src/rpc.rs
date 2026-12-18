//! JSON-RPC 2.0 wire envelopes, framing mode, cancellation, and progress notification payloads.

use crate::error::RpcErrorObject;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Wire framing protocol for local JSON-RPC 2.0 daemon (`docs/spec/05` §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FramingMode {
    /// Newline-delimited single-line UTF-8 JSON (`{...}\n`), optimal for JVM 21 / socket streams.
    #[default]
    Ndjson,
    /// LSP-style `Content-Length: N\r\n\r\n<payload>` framing.
    Lsp,
}

/// JSON-RPC 2.0 request identifier (integer, string, or null).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum RpcId {
    Number(i64),
    String(String),
    Null,
}

impl RpcId {
    /// Converts a non-null [`RpcId`] into a hashable key for in-flight request cancellation maps.
    pub fn to_key(&self) -> Option<RpcIdKey> {
        match self {
            Self::Number(n) => Some(RpcIdKey::Number(*n)),
            Self::String(s) => Some(RpcIdKey::String(s.clone())),
            Self::Null => None,
        }
    }
}

/// Hashable key for tracking active cancellable JSON-RPC requests.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum RpcIdKey {
    Number(i64),
    String(String),
}

/// Incoming JSON-RPC 2.0 message (either a request with `id` or a notification without `id`).
///
/// Uses a custom deserializer on `id` so an **omitted** `"id"` field deserializes as `None`
/// (Notification — server MUST NOT reply), whereas an explicit `"id": null` deserializes as
/// `Some(RpcId::Null)` (Request — server MUST reply with `"id": null`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcIncoming {
    pub jsonrpc: String,
    #[serde(default, deserialize_with = "deserialize_optional_rpc_id")]
    pub id: Option<RpcId>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

fn deserialize_optional_rpc_id<'de, D>(deserializer: D) -> Result<Option<RpcId>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Value::deserialize(deserializer)?;
    match v {
        Value::Null => Ok(Some(RpcId::Null)),
        Value::Number(n) => n
            .as_i64()
            .map(|i| Some(RpcId::Number(i)))
            .ok_or_else(|| serde::de::Error::custom("JSON-RPC numeric `id` must fit in i64")),
        Value::String(s) => Ok(Some(RpcId::String(s))),
        _ => Err(serde::de::Error::custom(
            "JSON-RPC `id` must be a string, integer, or null",
        )),
    }
}

/// Outgoing JSON-RPC 2.0 response (`result` XOR `error`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: &'static str,
    pub id: RpcId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcErrorObject>,
}

impl JsonRpcResponse {
    pub fn ok(id: RpcId, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: RpcId, error: RpcErrorObject) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(error),
        }
    }
}

/// Outgoing JSON-RPC 2.0 notification (`afdec/progress`, `notifications/progress`, etc.).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcNotification {
    pub jsonrpc: &'static str,
    pub method: String,
    pub params: Value,
}

impl JsonRpcNotification {
    pub fn new(method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            method: method.into(),
            params,
        }
    }
}

/// Parameters for `$/cancelRequest` (and MCP `notifications/cancelled`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CancelRequestParams {
    #[serde(alias = "requestId")]
    pub id: RpcId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Parameters emitted on `afdec/progress` notifications (`docs/spec/05` §2.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AfdecProgressParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<RpcId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token: Option<Value>,
    pub phase: String,
    pub completed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    pub message: String,
}
