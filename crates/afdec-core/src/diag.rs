//! Structured diagnostics (`Diagnostic`, `VerifyReport`, `Severity`) and canonical JSON-RPC/MCP
//! error codes (`-32001`..`-32099`) per `docs/spec/05-daemon-transactions-and-protocol.md` §5.

use crate::span::SourceSpan;
use crate::uri::AfdecUri;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
pub use serde_json::{Map as JsonMap, Value as JsonValue};
use std::fmt;

/// Diagnostic severity level.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

/// Structured causal diagnostic emitted by SWF, AVM1, AVM2, and VG verifiers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Diagnostic {
    pub severity: Severity,
    /// Stable machine-readable diagnostic code (e.g., `"SWF_USE_BEFORE_DEFINE"`, `"AVM2_STACK_MISMATCH"`).
    pub code: String,
    /// Entity URI associated with the diagnostic.
    pub uri: AfdecUri,
    /// Human- and LLM-readable explanation.
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_span: Option<SourceSpan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytecode_offset: Option<u32>,
    /// Optional structured causal payload (e.g. conflicting predecessor stack snapshots).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub causal_context: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix_hint: Option<String>,
}

impl Diagnostic {
    /// Constructs an error-severity diagnostic.
    pub fn error(
        code: impl Into<String>,
        uri: AfdecUri,
        message: impl Into<String>,
    ) -> Self {
        Self::new(Severity::Error, code, uri, message)
    }

    /// Constructs a warning-severity diagnostic.
    pub fn warning(
        code: impl Into<String>,
        uri: AfdecUri,
        message: impl Into<String>,
    ) -> Self {
        Self::new(Severity::Warning, code, uri, message)
    }

    /// Constructs an info-severity diagnostic.
    pub fn info(
        code: impl Into<String>,
        uri: AfdecUri,
        message: impl Into<String>,
    ) -> Self {
        Self::new(Severity::Info, code, uri, message)
    }

    /// Constructs a diagnostic with the given severity.
    pub fn new(
        severity: Severity,
        code: impl Into<String>,
        uri: AfdecUri,
        message: impl Into<String>,
    ) -> Self {
        Self {
            severity,
            code: code.into(),
            uri,
            message: message.into(),
            source_span: None,
            bytecode_offset: None,
            causal_context: None,
            fix_hint: None,
        }
    }

    pub fn with_source_span(mut self, span: SourceSpan) -> Self {
        self.source_span = Some(span);
        self
    }

    pub fn with_bytecode_offset(mut self, offset: u32) -> Self {
        self.bytecode_offset = Some(offset);
        self
    }

    pub fn with_causal_context(mut self, context: serde_json::Value) -> Self {
        self.causal_context = Some(context);
        self
    }

    pub fn with_fix_hint(mut self, hint: impl Into<String>) -> Self {
        self.fix_hint = Some(hint.into());
        self
    }
}

/// Aggregated verification report returned by `afdec-swf`, `afdec-avm1`, `afdec-avm2`, and `VerifyPipeline`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct VerifyReport {
    /// `true` iff no diagnostic has [`Severity::Error`].
    pub ok: bool,
    pub checked_units: u32,
    pub duration_ms: u64,
    pub diagnostics: Vec<Diagnostic>,
}

impl VerifyReport {
    /// Builds a `VerifyReport` and computes `ok` automatically from `diagnostics`.
    pub fn from_diagnostics(
        checked_units: u32,
        duration_ms: u64,
        diagnostics: Vec<Diagnostic>,
    ) -> Self {
        let ok = !diagnostics.iter().any(|d| d.severity == Severity::Error);
        Self {
            ok,
            checked_units,
            duration_ms,
            diagnostics,
        }
    }

    /// Counts diagnostics with [`Severity::Error`].
    pub fn error_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .count()
    }

    /// Counts diagnostics with [`Severity::Warning`].
    pub fn warning_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Warning)
            .count()
    }

    /// Merges another report into `self`.
    pub fn merge(&mut self, other: Self) {
        self.ok = self.ok && other.ok;
        self.checked_units = self.checked_units.saturating_add(other.checked_units);
        self.duration_ms = self.duration_ms.saturating_add(other.duration_ms);
        self.diagnostics.extend(other.diagnostics);
    }
}

/// Canonical JSON-RPC 2.0 / MCP server error codes (`-32001`..`-32099`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum AfdecErrorCode {
    ContainerCorrupt = -32001,
    WorkspaceNotFound = -32002,
    UriNotFound = -32003,
    OptimisticLockMismatch = -32004,
    AmbiguousUri = -32005,
    DialectSyntaxError = -32010,
    SymbolResolutionError = -32011,
    TxStateConflict = -32020,
    VerificationFailed = -32030,
    TopologyInvariantViolation = -32031,
    VisualGeometryError = -32040,
    RenderFailed = -32050,
    Cancelled = -32099,
}

impl AfdecErrorCode {
    /// Returns the numeric JSON-RPC 2.0 error code.
    #[inline]
    pub const fn code(self) -> i32 {
        self as i32
    }

    /// Returns the canonical PascalCase error name from the protocol spec.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ContainerCorrupt => "ContainerCorrupt",
            Self::WorkspaceNotFound => "WorkspaceNotFound",
            Self::UriNotFound => "UriNotFound",
            Self::OptimisticLockMismatch => "OptimisticLockMismatch",
            Self::AmbiguousUri => "AmbiguousUri",
            Self::DialectSyntaxError => "DialectSyntaxError",
            Self::SymbolResolutionError => "SymbolResolutionError",
            Self::TxStateConflict => "TxStateConflict",
            Self::VerificationFailed => "VerificationFailed",
            Self::TopologyInvariantViolation => "TopologyInvariantViolation",
            Self::VisualGeometryError => "VisualGeometryError",
            Self::RenderFailed => "RenderFailed",
            Self::Cancelled => "Cancelled",
        }
    }

    /// Resolves a numeric JSON-RPC error code to [`AfdecErrorCode`].
    #[inline]
    pub const fn from_code(code: i32) -> Option<Self> {
        match code {
            -32001 => Some(Self::ContainerCorrupt),
            -32002 => Some(Self::WorkspaceNotFound),
            -32003 => Some(Self::UriNotFound),
            -32004 => Some(Self::OptimisticLockMismatch),
            -32005 => Some(Self::AmbiguousUri),
            -32010 => Some(Self::DialectSyntaxError),
            -32011 => Some(Self::SymbolResolutionError),
            -32020 => Some(Self::TxStateConflict),
            -32030 => Some(Self::VerificationFailed),
            -32031 => Some(Self::TopologyInvariantViolation),
            -32040 => Some(Self::VisualGeometryError),
            -32050 => Some(Self::RenderFailed),
            -32099 => Some(Self::Cancelled),
            _ => None,
        }
    }
}

impl fmt::Display for AfdecErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.name(), self.code())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_report_and_error_codes() {
        let warn = Diagnostic::warning("SWF_WARN", AfdecUri::stage("main"), "minor quirk");
        let mut rep = VerifyReport::from_diagnostics(1, 0, vec![warn]);
        assert!(rep.ok);
        assert_eq!(rep.warning_count(), 1);
        assert_eq!(rep.error_count(), 0);

        let err = Diagnostic::error("SWF_USE_BEFORE_DEFINE", AfdecUri::stage("main"), "missing")
            .with_bytecode_offset(42)
            .with_fix_hint("define character first");
        let rep2 = VerifyReport::from_diagnostics(1, 2, vec![err]);
        assert!(!rep2.ok);
        rep.merge(rep2);
        assert!(!rep.ok);
        assert_eq!(rep.checked_units, 2);
        assert_eq!(rep.error_count(), 1);

        assert_eq!(AfdecErrorCode::ContainerCorrupt.code(), -32001);
        assert_eq!(
            AfdecErrorCode::from_code(-32031),
            Some(AfdecErrorCode::TopologyInvariantViolation)
        );
        assert_eq!(AfdecErrorCode::from_code(-99999), None);
    }
}
