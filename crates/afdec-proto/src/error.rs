//! Canonical JSON-RPC 2.0 and Afdec domain error objects (`-32001`..`-32099`) per
//! `docs/spec/05-daemon-transactions-and-protocol.md` §5.

use crate::rpc::RpcId;
use afdec_core::{AfdecErrorCode, VerifyReport};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Standard JSON-RPC 2.0 error codes.
pub const JSONRPC_PARSE_ERROR: i32 = -32700;
pub const JSONRPC_INVALID_REQUEST: i32 = -32600;
pub const JSONRPC_METHOD_NOT_FOUND: i32 = -32601;
pub const JSONRPC_INVALID_PARAMS: i32 = -32602;
pub const JSONRPC_INTERNAL_ERROR: i32 = -32603;

/// Strongly-typed `error.data` payloads for all 13 Afdec domain error codes (`docs/spec/05` §5).
///
/// All spec-mandated fields are always serialized (emitting `null` rather than omitting keys when
/// optional context is unavailable) so AI agents and typed JSON-RPC clients can index `error.data`
/// deterministically without missing-key surprises.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "error_name")]
pub enum ProtoErrorData {
    ContainerCorrupt {
        path: Option<String>,
        byte_offset: Option<usize>,
        detail: String,
    },
    WorkspaceNotFound {
        workspace_id: Option<u64>,
    },
    UriNotFound {
        uri: String,
        suggestions: Vec<String>,
    },
    OptimisticLockMismatch {
        uri: String,
        expected_hash: String,
        actual_hash: String,
    },
    AmbiguousUri {
        query: String,
        candidates: Vec<String>,
    },
    DialectSyntaxError {
        uri: Option<String>,
        line: u32,
        column: u32,
        expected: Option<String>,
        found: Option<String>,
        snippet: Option<String>,
        message: String,
    },
    SymbolResolutionError {
        uri: Option<String>,
        line: u32,
        symbol: String,
        candidate_namespaces: Vec<String>,
        message: String,
    },
    TxStateConflict {
        current_state: String,
        requested_action: String,
        detail: String,
    },
    VerificationFailed {
        verify_report: VerifyReport,
    },
    TopologyInvariantViolation {
        cycle_or_conflict_ids: Vec<u16>,
        detail: String,
    },
    VisualGeometryError {
        uri: Option<String>,
        primitive_index: Option<usize>,
        detail: String,
    },
    RenderFailed {
        target: String,
        reason: String,
    },
    Cancelled {
        request_id: RpcId,
    },
}

impl ProtoErrorData {
    /// Returns the canonical [`AfdecErrorCode`] corresponding to this structured error payload.
    pub fn error_code(&self) -> AfdecErrorCode {
        match self {
            Self::ContainerCorrupt { .. } => AfdecErrorCode::ContainerCorrupt,
            Self::WorkspaceNotFound { .. } => AfdecErrorCode::WorkspaceNotFound,
            Self::UriNotFound { .. } => AfdecErrorCode::UriNotFound,
            Self::OptimisticLockMismatch { .. } => AfdecErrorCode::OptimisticLockMismatch,
            Self::AmbiguousUri { .. } => AfdecErrorCode::AmbiguousUri,
            Self::DialectSyntaxError { .. } => AfdecErrorCode::DialectSyntaxError,
            Self::SymbolResolutionError { .. } => AfdecErrorCode::SymbolResolutionError,
            Self::TxStateConflict { .. } => AfdecErrorCode::TxStateConflict,
            Self::VerificationFailed { .. } => AfdecErrorCode::VerificationFailed,
            Self::TopologyInvariantViolation { .. } => AfdecErrorCode::TopologyInvariantViolation,
            Self::VisualGeometryError { .. } => AfdecErrorCode::VisualGeometryError,
            Self::RenderFailed { .. } => AfdecErrorCode::RenderFailed,
            Self::Cancelled { .. } => AfdecErrorCode::Cancelled,
        }
    }
}

/// Wire JSON-RPC 2.0 `error` object carrying canonical code, message, and structured `data`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RpcErrorObject {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl RpcErrorObject {
    /// Constructs a JSON-RPC error object directly from a typed [`ProtoErrorData`].
    pub fn from_proto(message: impl Into<String>, data: ProtoErrorData) -> Self {
        let code = data.error_code().code();
        let data_val = serde_json::to_value(&data).ok();
        Self {
            code,
            message: message.into(),
            data: data_val,
        }
    }

    pub fn parse_error(detail: impl Into<String>) -> Self {
        let msg = detail.into();
        Self {
            code: JSONRPC_PARSE_ERROR,
            message: format!("Parse error: {msg}"),
            data: Some(json!({ "detail": msg })),
        }
    }

    pub fn invalid_request(detail: impl Into<String>) -> Self {
        let msg = detail.into();
        Self {
            code: JSONRPC_INVALID_REQUEST,
            message: format!("Invalid Request: {msg}"),
            data: Some(json!({ "detail": msg })),
        }
    }

    pub fn method_not_found(method: &str) -> Self {
        Self {
            code: JSONRPC_METHOD_NOT_FOUND,
            message: format!("Method not found: `{method}`"),
            data: Some(json!({ "method": method })),
        }
    }

    pub fn invalid_params(detail: impl Into<String>) -> Self {
        let msg = detail.into();
        Self {
            code: JSONRPC_INVALID_PARAMS,
            message: format!("Invalid params: {msg}"),
            data: Some(json!({ "detail": msg })),
        }
    }

    pub fn internal_error(detail: impl Into<String>) -> Self {
        let msg = detail.into();
        Self {
            code: JSONRPC_INTERNAL_ERROR,
            message: format!("Internal error: {msg}"),
            data: Some(json!({ "detail": msg })),
        }
    }

    pub fn cancelled(request_id: RpcId) -> Self {
        Self::from_proto(
            "Cancelled: operation cancelled by client",
            ProtoErrorData::Cancelled { request_id },
        )
    }

    /// Returns the typed [`AfdecErrorCode`] if `self.code` lies in `-32001`..`-32099`.
    pub fn afdec_code(&self) -> Option<AfdecErrorCode> {
        AfdecErrorCode::from_code(self.code)
    }
}
