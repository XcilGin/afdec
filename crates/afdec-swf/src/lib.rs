//! Layer 0: Zero-Ripple, Span-Preserving SWF Binary Container and Minimal Differential Re-emitter.
//!
//! Strictly implements `docs/spec/01-binary-container-and-dirty-patching.md` with zero external
//! SWF parsing crates and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod allocator;
pub mod bitstream;
pub mod buffer;
pub mod codepage;
pub(crate) mod codepage_tables;
pub mod compression;
pub mod container;
pub mod emit;
pub mod error;
pub mod header;
pub mod tag;
pub mod verify;

pub use allocator::CharacterIdAllocator;
pub use bitstream::{min_signed_bits, min_unsigned_bits, BitReader, BitWriter};
pub use buffer::{PayloadSlice, RawSwfBuffer, SwfString};
pub use codepage::{detect_container_codepage, SwfCodepage};
pub use compression::{
    compress_swf_container, compress_zlib_payload, decompress_swf_container,
    decompress_zlib_payload, Compression,
};
pub use container::{ClusterConstraint, SwfContainer};
pub use emit::{emit_swf, emit_uncompressed_body, EmitOptions, EmitStats};
pub use error::SwfError;
pub use header::SwfHeader;
pub use tag::{
    tag_code, tag_requires_long_header, HeaderEncoding, OpaqueTagMeta, TagOrigin, TagPayload,
    TagSlot, TypedTag,
};
pub use verify::verify_container;

/// Convenience top-level parser: parses a raw `.swf` file (`FWS` / `CWS` / `ZWS`) into [`SwfContainer`].
pub fn parse_swf(raw_file: &[u8]) -> Result<SwfContainer, SwfError> {
    SwfContainer::parse(raw_file)
}
