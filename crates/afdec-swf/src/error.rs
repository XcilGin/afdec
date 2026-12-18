//! Error types for Layer 0 SWF binary parsing, verification, and emission.

use afdec_core::AfdecErrorCode;
use thiserror::Error;

/// Errors returned by `afdec-swf` parsing, encoding, and topology operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SwfError {
    #[error("corrupt SWF container at byte offset {byte_offset}: {detail}")]
    ContainerCorrupt { byte_offset: u32, detail: String },

    #[error("malformed SWF tag {code} at byte offset {byte_offset}: {detail}")]
    MalformedTag {
        code: u16,
        byte_offset: u32,
        detail: String,
    },

    #[error("SWF encoding error: {0}")]
    EncodeError(String),

    #[error("SWF topology invariant violation: {0}")]
    TopologyViolation(String),
}

impl SwfError {
    /// Maps this error to the canonical JSON-RPC / MCP [`AfdecErrorCode`].
    #[inline]
    pub const fn error_code(&self) -> AfdecErrorCode {
        match self {
            Self::ContainerCorrupt { .. } | Self::MalformedTag { .. } => {
                AfdecErrorCode::ContainerCorrupt
            }
            Self::TopologyViolation(_) => AfdecErrorCode::TopologyInvariantViolation,
            Self::EncodeError(_) => AfdecErrorCode::VerificationFailed,
        }
    }
}
