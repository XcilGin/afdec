//! Strongly-typed Layer 1 semantic graph error model mapped to canonical JSON-RPC/MCP error codes.

use afdec_core::{AfdecErrorCode, AfdecUri, VerifyReport};
use thiserror::Error;

/// Error returned by `afdec-graph` scene, timeline, Xref, multi-SWF, and micro-patch operations.
#[derive(Debug, Error)]
pub enum GraphError {
    #[error("I/O error on `{path}`: {detail}")]
    Io { path: String, detail: String },

    #[error("SWF container error: {0}")]
    Swf(#[from] afdec_swf::SwfError),

    #[error("AVM1 error: {0}")]
    Avm1(#[from] afdec_avm1::Avm1Error),

    #[error("Afdec-AS2 dialect error: {0}")]
    As2Dialect(#[from] afdec_avm1::As2DialectError),

    #[error("AVM2 ABC error: {0}")]
    Avm2(#[from] afdec_avm2::AbcError),

    #[error("Afdec-AS3 dialect error: {0}")]
    As3Dialect(#[from] afdec_avm2::DialectError),

    #[error("Afdec-VG visual geometry error: {0}")]
    Vg(#[from] afdec_vg::VgError),

    #[error("URI parse error: {0}")]
    UriParse(#[from] afdec_core::UriParseError),

    #[error("URI not found: `{uri}`")]
    UriNotFound {
        uri: String,
        suggestions: Vec<String>,
    },

    #[error("ambiguous URI `{query}` matched {} candidate(s)", candidates.len())]
    AmbiguousUri {
        query: String,
        candidates: Vec<AfdecUri>,
    },

    #[error("static verification failed with {} error(s)", report.error_count())]
    VerificationFailed { report: VerifyReport },

    #[error("timeline/SWF topology invariant violation: {0}")]
    TopologyViolation(String),

    #[error("invalid graph operation: {0}")]
    InvalidOperation(String),

    #[error("graph operation cancelled")]
    Cancelled,
}

impl GraphError {
    /// Maps this error to its canonical JSON-RPC 2.0 / MCP [`AfdecErrorCode`].
    pub fn error_code(&self) -> AfdecErrorCode {
        match self {
            Self::Io { .. } | Self::Swf(_) | Self::Avm1(_) | Self::Avm2(_) => {
                AfdecErrorCode::ContainerCorrupt
            }
            Self::As2Dialect(afdec_avm1::As2DialectError::VerificationFailed { .. })
            | Self::As3Dialect(afdec_avm2::DialectError::VerificationFailed { .. })
            | Self::VerificationFailed { .. } => AfdecErrorCode::VerificationFailed,
            Self::As3Dialect(afdec_avm2::DialectError::SymbolResolution { .. }) => {
                AfdecErrorCode::SymbolResolutionError
            }
            Self::As2Dialect(_) | Self::As3Dialect(_) => AfdecErrorCode::DialectSyntaxError,
            Self::Vg(e) => e.error_code(),
            Self::UriParse(_) | Self::UriNotFound { .. } => AfdecErrorCode::UriNotFound,
            Self::AmbiguousUri { .. } => AfdecErrorCode::AmbiguousUri,
            Self::TopologyViolation(_) => AfdecErrorCode::TopologyInvariantViolation,
            Self::InvalidOperation(_) => AfdecErrorCode::SymbolResolutionError,
            Self::Cancelled => AfdecErrorCode::Cancelled,
        }
    }
}
