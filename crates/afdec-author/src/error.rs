//! Structured error types for `afdec-author` (`MovieBuilder` and `PatchCompiler`).

use afdec_avm1::{As2DialectError, Avm1Error};
use afdec_avm2::{AbcError, DialectError};
use afdec_core::VerifyReport;
use afdec_graph::GraphError;
use afdec_swf::SwfError;
use thiserror::Error;

/// Unified error type returned by [`crate::MovieBuilder`] and [`crate::PatchCompiler`].
#[derive(Debug, Error)]
pub enum AuthorError {
    #[error("invalid authoring specification: {0}")]
    InvalidSpec(String),

    #[error(transparent)]
    Swf(#[from] SwfError),

    #[error(transparent)]
    Abc(#[from] AbcError),

    #[error(transparent)]
    As3Dialect(#[from] DialectError),

    #[error(transparent)]
    As2Dialect(#[from] As2DialectError),

    #[error(transparent)]
    Avm1(#[from] Avm1Error),

    #[error(transparent)]
    Graph(#[from] GraphError),

    #[error("static verification failed ({} error(s))", report.error_count())]
    VerificationFailed { report: VerifyReport },

    #[error("I/O error at `{path}`: {detail}")]
    Io { path: String, detail: String },
}
