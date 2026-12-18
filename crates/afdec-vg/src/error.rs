//! Error types for `afdec-vg`, mapping cleanly onto canonical `AfdecErrorCode` values.

use afdec_core::AfdecErrorCode;
use afdec_swf::SwfError;
use thiserror::Error;

/// Unified error type returned by `afdec-vg` shape/morph/UI/SVG codecs and topology algorithms.
#[derive(Debug, Clone, Error)]
pub enum VgError {
    #[error("SWF shape/morph bitstream corrupt at byte {byte_offset}: {detail}")]
    BitstreamCorrupt { byte_offset: u32, detail: String },

    #[error("visual geometry error: {0}")]
    Geometry(String),

    #[error("invalid SVG path syntax at offset {offset}: {detail}")]
    InvalidPathSyntax { offset: usize, detail: String },

    #[error("invalid SVG document: {0}")]
    InvalidSvg(String),

    #[error("visual asset encoding failed: {0}")]
    Encode(String),

    #[error("unsupported visual asset feature: {0}")]
    Unsupported(String),
}

impl VgError {
    /// Maps this error to its canonical JSON-RPC / MCP [`AfdecErrorCode`].
    #[inline]
    pub const fn error_code(&self) -> AfdecErrorCode {
        match self {
            Self::BitstreamCorrupt { .. } => AfdecErrorCode::ContainerCorrupt,
            Self::InvalidPathSyntax { .. } | Self::InvalidSvg(_) => {
                AfdecErrorCode::DialectSyntaxError
            }
            Self::Geometry(_) | Self::Encode(_) | Self::Unsupported(_) => {
                AfdecErrorCode::VisualGeometryError
            }
        }
    }
}

impl From<SwfError> for VgError {
    fn from(err: SwfError) -> Self {
        match err {
            SwfError::ContainerCorrupt {
                byte_offset,
                detail,
            }
            | SwfError::MalformedTag {
                byte_offset,
                detail,
                ..
            } => Self::BitstreamCorrupt {
                byte_offset,
                detail,
            },
            SwfError::EncodeError(msg) => Self::Encode(msg),
            other => Self::Geometry(other.to_string()),
        }
    }
}
