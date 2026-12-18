//! Canonical Engine error hierarchy mapping 1-to-1 to all 13 `AfdecErrorCode`s (`-32001`..`-32099`)
//! and structured JSON-RPC/MCP `error.data` payloads (`docs/spec/05` §5).

use afdec_author::AuthorError;
use afdec_avm1::{As2DialectError, Avm1Error};
use afdec_avm2::{AbcError, DialectError};
use afdec_core::{AfdecErrorCode, SourceSpan, VerifyReport, WorkspaceId};
use afdec_graph::GraphError;
use afdec_render::RenderError;
use afdec_swf::SwfError;
use afdec_vg::VgError;
use serde_json::{json, Value};
use thiserror::Error;

/// Unified error type returned by all [`crate::Engine`] operations.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("container corrupt: {0}")]
    ContainerCorrupt(String),

    #[error("workspace `{0}` not found")]
    WorkspaceNotFound(WorkspaceId),

    #[error("URI `{uri}` not found")]
    UriNotFound {
        uri: String,
        suggestions: Vec<String>,
    },

    #[error("optimistic lock mismatch on `{uri}`: expected `{expected_hash}`, actual `{actual_hash}`")]
    OptimisticLockMismatch {
        uri: String,
        expected_hash: String,
        actual_hash: String,
    },

    #[error("ambiguous URI `{uri}` matches multiple candidates")]
    AmbiguousUri {
        uri: String,
        candidates: Vec<String>,
    },

    #[error("dialect syntax error at {line}:{column}: {message}")]
    DialectSyntax {
        line: u32,
        column: u32,
        span: Option<SourceSpan>,
        expected: Option<String>,
        found: Option<String>,
        message: String,
    },

    #[error("symbol resolution error at {line}:{column} for `{symbol}`: {message}")]
    SymbolResolution {
        line: u32,
        column: u32,
        span: Option<SourceSpan>,
        symbol: String,
        candidate_namespaces: Vec<String>,
        message: String,
    },

    #[error("transaction state conflict: {0}")]
    TxStateConflict(String),

    #[error("verification failed ({} error(s))", report.error_count())]
    VerificationFailed { report: VerifyReport },

    #[error("topology invariant violation: {0}")]
    TopologyInvariantViolation(String),

    #[error("visual geometry error: {0}")]
    VisualGeometry(String),

    #[error("render failed: {0}")]
    RenderFailed(String),

    #[error("operation cancelled")]
    Cancelled,
}

impl EngineError {
    /// Returns the canonical [`AfdecErrorCode`] (`docs/spec/05` §5).
    pub fn code(&self) -> AfdecErrorCode {
        match self {
            Self::ContainerCorrupt(_) => AfdecErrorCode::ContainerCorrupt,
            Self::WorkspaceNotFound(_) => AfdecErrorCode::WorkspaceNotFound,
            Self::UriNotFound { .. } => AfdecErrorCode::UriNotFound,
            Self::OptimisticLockMismatch { .. } => AfdecErrorCode::OptimisticLockMismatch,
            Self::AmbiguousUri { .. } => AfdecErrorCode::AmbiguousUri,
            Self::DialectSyntax { .. } => AfdecErrorCode::DialectSyntaxError,
            Self::SymbolResolution { .. } => AfdecErrorCode::SymbolResolutionError,
            Self::TxStateConflict(_) => AfdecErrorCode::TxStateConflict,
            Self::VerificationFailed { .. } => AfdecErrorCode::VerificationFailed,
            Self::TopologyInvariantViolation(_) => AfdecErrorCode::TopologyInvariantViolation,
            Self::VisualGeometry(_) => AfdecErrorCode::VisualGeometryError,
            Self::RenderFailed(_) => AfdecErrorCode::RenderFailed,
            Self::Cancelled => AfdecErrorCode::Cancelled,
        }
    }

    /// Returns the JSON-RPC 2.0 numeric error code (`-32001`..`-32099`).
    #[inline]
    pub fn numeric_code(&self) -> i32 {
        self.code().code()
    }

    /// Returns the structured `error.data` payload for JSON-RPC 2.0 / MCP error reporting.
    pub fn error_data(&self) -> Value {
        match self {
            Self::ContainerCorrupt(detail) => json!({ "detail": detail }),
            Self::WorkspaceNotFound(id) => json!({ "workspace_id": id.0 }),
            Self::UriNotFound { uri, suggestions } => {
                json!({ "uri": uri, "suggestions": suggestions })
            }
            Self::OptimisticLockMismatch {
                uri,
                expected_hash,
                actual_hash,
            } => json!({
                "uri": uri,
                "expected_hash": expected_hash,
                "actual_hash": actual_hash
            }),
            Self::AmbiguousUri { uri, candidates } => {
                json!({ "uri": uri, "candidates": candidates })
            }
            Self::DialectSyntax {
                line,
                column,
                span,
                expected,
                found,
                message,
            } => json!({
                "line": line,
                "column": column,
                "span": span,
                "expected": expected,
                "found": found,
                "message": message
            }),
            Self::SymbolResolution {
                line,
                column,
                span,
                symbol,
                candidate_namespaces,
                message,
            } => json!({
                "line": line,
                "column": column,
                "span": span,
                "symbol": symbol,
                "candidate_namespaces": candidate_namespaces,
                "message": message
            }),
            Self::TxStateConflict(detail) => json!({ "detail": detail }),
            Self::VerificationFailed { report } => json!({ "report": report }),
            Self::TopologyInvariantViolation(detail) => json!({ "detail": detail }),
            Self::VisualGeometry(detail) => json!({ "detail": detail }),
            Self::RenderFailed(detail) => json!({ "detail": detail }),
            Self::Cancelled => json!({ "cancelled": true }),
        }
    }
}

impl From<SwfError> for EngineError {
    fn from(e: SwfError) -> Self {
        match e {
            SwfError::TopologyViolation(msg) => Self::TopologyInvariantViolation(msg),
            other => Self::ContainerCorrupt(other.to_string()),
        }
    }
}

impl From<AbcError> for EngineError {
    fn from(e: AbcError) -> Self {
        Self::ContainerCorrupt(e.to_string())
    }
}

impl From<Avm1Error> for EngineError {
    fn from(e: Avm1Error) -> Self {
        Self::ContainerCorrupt(e.to_string())
    }
}

impl From<DialectError> for EngineError {
    fn from(e: DialectError) -> Self {
        match e {
            DialectError::Syntax {
                line,
                column,
                span,
                expected,
                found,
                message,
            } => Self::DialectSyntax {
                line,
                column,
                span: Some(span),
                expected: Some(expected),
                found: Some(found),
                message,
            },
            DialectError::SymbolResolution {
                line,
                column,
                span,
                symbol,
                candidate_namespaces,
                message,
            } => Self::SymbolResolution {
                line,
                column,
                span: Some(span),
                symbol,
                candidate_namespaces,
                message,
            },
            DialectError::VerificationFailed { report } => Self::VerificationFailed { report },
            DialectError::Compile { span, message } => Self::DialectSyntax {
                line: span.map_or(1, |s| s.start_line),
                column: span.map_or(1, |s| s.start_column),
                span,
                expected: None,
                found: None,
                message,
            },
            DialectError::Abc(abc) => Self::from(abc),
        }
    }
}

impl From<As2DialectError> for EngineError {
    fn from(e: As2DialectError) -> Self {
        match e {
            As2DialectError::Syntax {
                line,
                column,
                span,
                expected,
                found,
                message,
            } => Self::DialectSyntax {
                line,
                column,
                span: Some(span),
                expected: Some(expected),
                found: Some(found),
                message,
            },
            As2DialectError::VerificationFailed { report } => Self::VerificationFailed { report },
            As2DialectError::Compile { span, message } => Self::DialectSyntax {
                line: span.map_or(1, |s| s.start_line),
                column: span.map_or(1, |s| s.start_column),
                span,
                expected: None,
                found: None,
                message,
            },
            As2DialectError::Avm1(a) => Self::from(a),
        }
    }
}

impl From<VgError> for EngineError {
    fn from(e: VgError) -> Self {
        Self::VisualGeometry(e.to_string())
    }
}

impl From<RenderError> for EngineError {
    fn from(e: RenderError) -> Self {
        match e {
            RenderError::Graph(g) => Self::from(g),
            other => Self::RenderFailed(other.to_string()),
        }
    }
}

impl From<GraphError> for EngineError {
    fn from(e: GraphError) -> Self {
        match e {
            GraphError::UriNotFound { uri, suggestions } => Self::UriNotFound { uri, suggestions },
            GraphError::AmbiguousUri { query, candidates } => Self::AmbiguousUri {
                uri: query,
                candidates: candidates.into_iter().map(|u| u.to_string()).collect(),
            },
            GraphError::VerificationFailed { report } => Self::VerificationFailed { report },
            GraphError::TopologyViolation(msg) => Self::TopologyInvariantViolation(msg),
            GraphError::InvalidOperation(msg) => Self::TopologyInvariantViolation(msg),
            GraphError::Cancelled => Self::Cancelled,
            GraphError::Swf(s) => Self::from(s),
            GraphError::Avm2(a) => Self::from(a),
            GraphError::As3Dialect(d) => Self::from(d),
            GraphError::Avm1(a) => Self::from(a),
            GraphError::As2Dialect(d) => Self::from(d),
            GraphError::Vg(v) => Self::from(v),
            GraphError::UriParse(u) => Self::UriNotFound {
                uri: u.to_string(),
                suggestions: Vec::new(),
            },
            GraphError::Io { path, detail } => {
                Self::ContainerCorrupt(format!("I/O error at `{path}`: {detail}"))
            }
        }
    }
}

impl From<AuthorError> for EngineError {
    fn from(e: AuthorError) -> Self {
        match e {
            AuthorError::InvalidSpec(msg) => Self::TopologyInvariantViolation(msg),
            AuthorError::Swf(s) => Self::from(s),
            AuthorError::Abc(a) => Self::from(a),
            AuthorError::As3Dialect(d) => Self::from(d),
            AuthorError::As2Dialect(d) => Self::from(d),
            AuthorError::Avm1(a) => Self::from(a),
            AuthorError::Graph(g) => Self::from(g),
            AuthorError::VerificationFailed { report } => Self::VerificationFailed { report },
            AuthorError::Io { path, detail } => {
                Self::ContainerCorrupt(format!("I/O error at `{path}`: {detail}"))
            }
        }
    }
}
