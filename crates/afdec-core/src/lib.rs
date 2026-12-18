//! Core strongly-typed identifiers, byte/source spans, URI grammar, exact geometry/color primitives,
//! and structured diagnostic/error contracts shared across all Afdec crates.
//!
//! Design axiom: zero I/O, zero async runtime, zero SWF binary format details, 100% `Send + Sync`.

#![forbid(unsafe_code)]

pub mod color;
pub mod diag;
pub mod geom;
pub mod id;
pub mod pattern;
pub mod span;
pub mod uri;

pub use color::{ColorTransform, Rgb, Rgba, RgbaHex, RgbaHexParseError};
pub use diag::{AfdecErrorCode, Diagnostic, JsonMap, JsonValue, Severity, VerifyReport};
pub use geom::{Fixed16, Fixed8, Matrix2D, Matrix2DFloat, Rect, RectPx, Twips};
pub use id::{
    AbcId, As2UnitId, CharacterId, ClassIdx, ClientScopeId, ClusterId, MethodId, MovieId,
    RevisionId, TagSlotId, TrackId, TxId, WorkspaceId,
};
pub use pattern::{MatchSpan, TextMatcher};
pub use span::{
    ceil_char_boundary, centered_utf8_snippet, extract_line_with_char_col, floor_char_boundary,
    safe_str_slice, ByteSpan, LineColIndex, SourceSpan,
};
pub use uri::{
    sanitize_movie_alias, validate_movie_alias, AfdecUri, As2Target, AssetUriKind, CodeTarget,
    CodeUri, EntityTarget, SymbolSelector, SymbolTarget, SymbolUri, UriParseError,
};
