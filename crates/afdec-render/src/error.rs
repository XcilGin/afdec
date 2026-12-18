//! Strongly-typed error definitions for `afdec-render`.

use afdec_core::AfdecErrorCode;
use afdec_graph::GraphError;
use afdec_vg::VgError;
use thiserror::Error;

/// Error returned by headless rendering and bounds measurement operations.
#[derive(Debug, Error)]
pub enum RenderError {
    #[error("graph resolution error: {0}")]
    Graph(#[from] GraphError),

    #[error("visual geometry error: {0}")]
    Vg(#[from] VgError),

    #[error("render output dimensions {width}x{height} exceed limit ({max_dim}x{max_dim})")]
    DimensionsExceeded {
        width: u32,
        height: u32,
        max_dim: u32,
    },

    #[error("render failed for `{target}`: {reason}")]
    RenderFailed { target: String, reason: String },

    #[error("PNG encoding failed: {0}")]
    PngEncode(String),
}

impl RenderError {
    /// Maps this error to its canonical JSON-RPC 2.0 / MCP [`AfdecErrorCode`].
    pub fn error_code(&self) -> AfdecErrorCode {
        match self {
            Self::Graph(e) => e.error_code(),
            Self::Vg(e) => e.error_code(),
            Self::DimensionsExceeded { .. } | Self::RenderFailed { .. } | Self::PngEncode(_) => {
                AfdecErrorCode::RenderFailed
            }
        }
    }
}
