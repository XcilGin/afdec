//! Strongly-typed errors emitted by AVM2 ABC binary parsing, encoding, relocation, and SWF bridging.

use afdec_core::{AfdecErrorCode, AfdecUri, Diagnostic, JsonMap, JsonValue, SourceSpan, TagSlotId, VerifyReport};
use thiserror::Error;

/// Errors returned by AVM2 ABC binary decoding, pool interning, instruction coding, and emission.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AbcError {
    #[error("unexpected end of ABC stream at byte offset {byte_offset} (needed {needed} bytes, {remaining} remaining)")]
    UnexpectedEof {
        byte_offset: u32,
        needed: usize,
        remaining: usize,
    },

    #[error("invalid u30 value {value:#010x} at byte offset {byte_offset} (upper two bits must be zero)")]
    InvalidU30 { byte_offset: u32, value: u32 },

    #[error("u30 value {0:#010x} exceeds 30-bit maximum (0x3FFFFFFF)")]
    U30Overflow(u32),

    #[error("s24 branch offset {0} out of 24-bit signed range (-8388608..=8388607)")]
    S24Overflow(i32),

    #[error("invalid constant kind byte {kind:#04x} at byte offset {byte_offset}")]
    InvalidConstantKind { byte_offset: u32, kind: u8 },

    #[error("invalid namespace kind byte {kind:#04x} at byte offset {byte_offset}")]
    InvalidNamespaceKind { byte_offset: u32, kind: u8 },

    #[error("invalid multiname kind byte {kind:#04x} at byte offset {byte_offset}")]
    InvalidMultinameKind { byte_offset: u32, kind: u8 },

    #[error("invalid trait kind nibble {kind:#04x} at byte offset {byte_offset}")]
    InvalidTraitKind { byte_offset: u32, kind: u8 },

    #[error("constant pool `{pool}` index {index} out of bounds (pool has {len} stored entries)")]
    PoolIndexOutOfBounds {
        pool: &'static str,
        index: u32,
        len: u32,
    },

    #[error("ABC entity `{entity}` index {index} out of bounds (table length {len})")]
    EntityIndexOutOfBounds {
        entity: &'static str,
        index: u32,
        len: u32,
    },

    #[error("unknown AVM2 opcode {opcode:#04x} at bytecode offset {byte_offset}")]
    UnknownOpcode { byte_offset: u32, opcode: u8 },

    #[error("malformed ABC binary at byte offset {byte_offset}: {detail}")]
    MalformedAbc { byte_offset: u32, detail: String },

    #[error("invalid bytecode relocation target: {detail}")]
    InvalidRelocationTarget { detail: String },

    #[error("SWF TagSlotId({0}) not found in container")]
    SwfSlotNotFound(TagSlotId),

    #[error("SWF TagSlotId({slot_id}) has tag code {code}, expected DoABC(72) or DoABC2(82)")]
    NotAnAbcTag { slot_id: TagSlotId, code: u16 },
}

/// Errors produced by `Afdec-AS3` lexing, parsing, symbol/namespace resolution, incremental
/// compilation, or mandatory post-compile `avmplus` static verification.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DialectError {
    #[error("Afdec-AS3 syntax error at {line}:{column}: {message}")]
    Syntax {
        line: u32,
        column: u32,
        span: SourceSpan,
        expected: String,
        found: String,
        message: String,
    },

    #[error("Afdec-AS3 symbol resolution error at {line}:{column} for `{symbol}`: {message}")]
    SymbolResolution {
        line: u32,
        column: u32,
        span: SourceSpan,
        symbol: String,
        candidate_namespaces: Vec<String>,
        message: String,
    },

    #[error("Afdec-AS3 compilation error: {message}")]
    Compile {
        span: Option<SourceSpan>,
        message: String,
    },

    #[error("AVM2 static verification failed with {} error(s)", report.error_count())]
    VerificationFailed { report: VerifyReport },

    #[error("underlying ABC error: {0}")]
    Abc(#[from] AbcError),
}

impl DialectError {
    /// Maps this error to its canonical JSON-RPC / MCP error code (`docs/spec/05` §5).
    pub const fn error_code(&self) -> AfdecErrorCode {
        match self {
            Self::Syntax { .. } => AfdecErrorCode::DialectSyntaxError,
            Self::SymbolResolution { .. } => AfdecErrorCode::SymbolResolutionError,
            Self::Compile { .. } => AfdecErrorCode::DialectSyntaxError,
            Self::VerificationFailed { .. } => AfdecErrorCode::VerificationFailed,
            Self::Abc(_) => AfdecErrorCode::ContainerCorrupt,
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
                vec![Diagnostic::error("AFDEC_AS3_SYNTAX_ERROR", uri.clone(), message.clone())
                    .with_source_span(*span)
                    .with_causal_context(JsonValue::Object(ctx))]
            }
            Self::SymbolResolution {
                span,
                symbol,
                candidate_namespaces,
                message,
                ..
            } => {
                let mut ctx = JsonMap::new();
                ctx.insert("symbol".to_owned(), JsonValue::from(symbol.clone()));
                ctx.insert(
                    "candidate_namespaces".to_owned(),
                    JsonValue::Array(
                        candidate_namespaces
                            .iter()
                            .map(|s| JsonValue::from(s.clone()))
                            .collect(),
                    ),
                );
                let mut d = Diagnostic::error(
                    "AFDEC_AS3_SYMBOL_RESOLUTION_ERROR",
                    uri.clone(),
                    message.clone(),
                )
                .with_source_span(*span)
                .with_causal_context(JsonValue::Object(ctx));
                if !candidate_namespaces.is_empty() {
                    d = d.with_fix_hint(format!(
                        "Qualify `{symbol}` with one of: {}",
                        candidate_namespaces.join(", ")
                    ));
                }
                vec![d]
            }
            Self::Compile { span, message } => {
                let mut d =
                    Diagnostic::error("AFDEC_AS3_COMPILE_ERROR", uri.clone(), message.clone());
                if let Some(s) = span {
                    d = d.with_source_span(*s);
                }
                vec![d]
            }
            Self::VerificationFailed { report } => report.diagnostics.clone(),
            Self::Abc(err) => vec![Diagnostic::error(
                "AVM2_ABC_ERROR",
                uri.clone(),
                err.to_string(),
            )],
        }
    }
}
