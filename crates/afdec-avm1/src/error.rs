//! Strongly-typed errors emitted by AVM1 binary decoding, cluster relocation,
//! `Afdec-AS2` dialect lexing/parsing/compilation, and static verification.

use afdec_core::{
    AfdecErrorCode, AfdecUri, As2Target, ClusterId, Diagnostic, JsonMap, JsonValue, SourceSpan,
    TagSlotId, VerifyReport,
};
use afdec_swf::SwfError;
use thiserror::Error;

/// Errors returned by AVM1 action binary codec, cluster extraction, relocation, and SWF bridging.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Avm1Error {
    #[error(
        "unexpected end of AVM1 action stream at byte offset {byte_offset} (needed {needed} bytes, {remaining} remaining)"
    )]
    UnexpectedEof {
        byte_offset: u32,
        needed: usize,
        remaining: usize,
    },

    #[error("malformed AVM1 action {opcode:#04x} at byte offset {byte_offset}: {detail}")]
    MalformedAction {
        byte_offset: u32,
        opcode: u8,
        detail: String,
    },

    #[error("AVM1 action payload length {len} exceeds u16::MAX (65535) for opcode {opcode:#04x}")]
    PayloadLengthOverflow { opcode: u8, len: usize },

    #[error("AVM1 signed 16-bit branch offset {0} out of range (-32768..=32767)")]
    BranchOffsetOverflow(i64),

    #[error("AVM1 block body size {0} exceeds u16::MAX (65535)")]
    BlockSizeOverflow(usize),

    #[error("invalid AVM1 relocation target: {0}")]
    InvalidRelocationTarget(String),

    #[error("AVM1 TimelineCodeCluster({0}) not found")]
    ClusterNotFound(ClusterId),

    #[error("AVM1 script entry `{0}` not found")]
    EntryNotFound(As2Target),

    #[error("SWF TagSlotId({0}) not found in timeline")]
    SwfSlotNotFound(TagSlotId),

    #[error("underlying SWF container error: {0}")]
    Swf(#[from] SwfError),
}

/// Errors produced by `Afdec-AS2` lexing, parsing, compilation, or mandatory post-compile
/// static verification.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum As2DialectError {
    #[error("Afdec-AS2 syntax error at {line}:{column}: {message}")]
    Syntax {
        line: u32,
        column: u32,
        span: SourceSpan,
        expected: String,
        found: String,
        message: String,
    },

    #[error("Afdec-AS2 compilation error: {message}")]
    Compile {
        span: Option<SourceSpan>,
        message: String,
    },

    #[error("AVM1 static verification failed with {} error(s)", report.error_count())]
    VerificationFailed { report: VerifyReport },

    #[error("underlying AVM1 error: {0}")]
    Avm1(#[from] Avm1Error),
}

impl As2DialectError {
    /// Maps this error to its canonical JSON-RPC / MCP error code (`docs/spec/05` §5).
    pub const fn error_code(&self) -> AfdecErrorCode {
        match self {
            Self::Syntax { .. } => AfdecErrorCode::DialectSyntaxError,
            Self::Compile { .. } => AfdecErrorCode::DialectSyntaxError,
            Self::VerificationFailed { .. } => AfdecErrorCode::VerificationFailed,
            Self::Avm1(_) => AfdecErrorCode::ContainerCorrupt,
        }
    }

    /// Converts this error into structured [`Diagnostic`] entries bound to `uri`.
    pub fn to_diagnostics(&self, uri: &AfdecUri) -> Vec<Diagnostic> {
        match self {
            Self::Syntax {
                span,
                expected,
                found,
                message,
                ..
            } => {
                let mut ctx = JsonMap::new();
                ctx.insert("expected".to_owned(), JsonValue::from(expected.clone()));
                ctx.insert("found".to_owned(), JsonValue::from(found.clone()));
                vec![
                    Diagnostic::error("AFDEC_AS2_SYNTAX_ERROR", uri.clone(), message.clone())
                        .with_source_span(*span)
                        .with_causal_context(JsonValue::Object(ctx)),
                ]
            }
            Self::Compile { span, message } => {
                let mut d =
                    Diagnostic::error("AFDEC_AS2_COMPILE_ERROR", uri.clone(), message.clone());
                if let Some(s) = span {
                    d = d.with_source_span(*s);
                }
                vec![d]
            }
            Self::VerificationFailed { report } => report.diagnostics.clone(),
            Self::Avm1(err) => vec![Diagnostic::error(
                "AVM1_BINARY_ERROR",
                uri.clone(),
                err.to_string(),
            )],
        }
    }
}
