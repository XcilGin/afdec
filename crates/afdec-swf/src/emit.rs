//! Dirty-Only minimal differential SWF emitter (`docs/spec/01` §5.2).

use crate::bitstream::BitWriter;
use crate::compression::{compress_swf_container, Compression};
use crate::container::SwfContainer;
use crate::error::SwfError;
use crate::tag::encode::{
    encode_typed_tag_body, slot_effective_code, slot_has_sprite_trailing, write_record_header,
};
use crate::tag::{tag_code, TagPayload, TagSlot, TypedTag};

/// Emission options controlling outer compression and trailing byte preservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmitOptions {
    /// Target compression format (`None` preserves the container's original compression).
    pub target_compression: Option<Compression>,
    /// Zlib / LZMA compression preset (`0..=9`, default `6`).
    pub zlib_level: u32,
    /// When `true`, preserves any non-standard bytes after `End(0)` verbatim.
    pub preserve_trailing_bytes: bool,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            target_compression: None,
            zlib_level: 6,
            preserve_trailing_bytes: true,
        }
    }
}

/// Telemetry returned by [`emit_uncompressed_body`] and [`emit_swf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EmitStats {
    pub dirty_tags_reencoded: usize,
    pub untouched_tags_verbatim: usize,
}

/// Emits the uncompressed SWF body (from logical file offset 8 onward) using the Zero-Ripple
/// fast path for all untouched header spans, tags, and nested `DefineSprite` sub-tags.
pub fn emit_uncompressed_body(
    container: &SwfContainer,
    options: &EmitOptions,
) -> Result<(Vec<u8>, EmitStats), SwfError> {
    let raw = container.raw.as_slice();
    let mut out = Vec::with_capacity(raw.len().max(64));
    let mut stats = EmitStats::default();

    // 1. Header body (RECT + frame_rate_fixed8 + frame_count)
    if !container.header.dirty {
        if let Some(rect_span) = container.header.raw_frame_size_span {
            out.extend_from_slice(rect_span.slice(raw));
        } else {
            let mut hw = BitWriter::new();
            hw.write_rect(&container.header.frame_size)?;
            out.extend_from_slice(&hw.into_bytes());
        }
    } else {
        let mut hw = BitWriter::new();
        hw.write_rect(&container.header.frame_size)?;
        out.extend_from_slice(&hw.into_bytes());
    }
    out.extend_from_slice(&container.header.frame_rate_fixed8.to_le_bytes());
    out.extend_from_slice(&container.header.frame_count.to_le_bytes());

    // 2. Root tag stream (recursively handles DefineSprite partial dirty sub-tags)
    emit_tag_stream(
        &container.tags,
        raw,
        container.header.version,
        options,
        &mut out,
        &mut stats,
    )?;

    // Ensure root stream ends with End(0) if omitted on a raw constructed tag vector.
    if container.tags.last().map(slot_effective_code) != Some(tag_code::END) {
        out.extend_from_slice(&[0x00, 0x00]);
    }

    // 3. Optional trailing non-standard bytes after End(0)
    if options.preserve_trailing_bytes {
        if let Some(ref trailing) = container.trailing_bytes {
            out.extend_from_slice(trailing.as_slice(raw));
        }
    }

    Ok((out, stats))
}

/// Emits a complete `.swf` file wrapped in the requested (or original) compression envelope.
pub fn emit_swf(
    container: &SwfContainer,
    options: &EmitOptions,
) -> Result<(Vec<u8>, EmitStats), SwfError> {
    let (uncompressed_body, stats) = emit_uncompressed_body(container, options)?;
    let target_compression = options
        .target_compression
        .unwrap_or(container.header.compression);
    let swf_bytes = compress_swf_container(
        target_compression,
        container.header.version,
        &uncompressed_body,
        options.zlib_level,
    )?;
    Ok((swf_bytes, stats))
}

fn emit_tag_stream(
    tags: &[TagSlot],
    raw: &[u8],
    swf_version: u8,
    options: &EmitOptions,
    out: &mut Vec<u8>,
    stats: &mut EmitStats,
) -> Result<(), SwfError> {
    let mut pending_copy: Option<(usize, usize)> = None;
    for slot in tags {
        let drop_sprite_trailing =
            !options.preserve_trailing_bytes && slot_has_sprite_trailing(slot);
        if !slot.needs_reencode_in(raw) && !drop_sprite_trailing {
            // Fast Path: 100% verbatim copy of original header + body from RawSwfBuffer,
            // coalescing adjacent untouched tags into a single contiguous slice copy.
            let origin = slot.origin.expect("clean slot must have TagOrigin");
            if origin.header_span.end == origin.body_span.start {
                let seg_start = origin.header_span.start as usize;
                let seg_end = origin.body_span.end as usize;
                match pending_copy {
                    Some((p_start, p_end)) if p_end == seg_start => {
                        pending_copy = Some((p_start, seg_end));
                    }
                    Some((p_start, p_end)) => {
                        out.extend_from_slice(&raw[p_start..p_end]);
                        pending_copy = Some((seg_start, seg_end));
                    }
                    None => {
                        pending_copy = Some((seg_start, seg_end));
                    }
                }
            } else {
                if let Some((p_start, p_end)) = pending_copy.take() {
                    out.extend_from_slice(&raw[p_start..p_end]);
                }
                out.extend_from_slice(origin.header_span.slice(raw));
                out.extend_from_slice(origin.body_span.slice(raw));
            }
            stats.untouched_tags_verbatim += 1;
            continue;
        }
        if let Some((p_start, p_end)) = pending_copy.take() {
            out.extend_from_slice(&raw[p_start..p_end]);
        }

        // Dirty Path: encode body into temporary buffer, preserving HeaderEncoding where legal
        let mut body_buf = Vec::new();
        match &slot.payload {
            TagPayload::Parsed(typed) => match &**typed {
                TypedTag::DefineSprite(sprite) => {
                    body_buf.extend_from_slice(&sprite.id.0.to_le_bytes());
                    body_buf.extend_from_slice(&sprite.frame_count.to_le_bytes());
                    emit_tag_stream(
                        &sprite.sub_tags,
                        raw,
                        swf_version,
                        options,
                        &mut body_buf,
                        stats,
                    )?;
                    if sprite.sub_tags.last().map(slot_effective_code) != Some(tag_code::END) {
                        body_buf.extend_from_slice(&[0x00, 0x00]);
                    }
                    if options.preserve_trailing_bytes {
                        if let Some(ref trailing) = sprite.trailing_bytes {
                            body_buf.extend_from_slice(trailing.as_slice(raw));
                        }
                    }
                }
                other => {
                    encode_typed_tag_body(other, raw, swf_version, &mut body_buf)?;
                }
            },
            TagPayload::Opaque { span, owned, .. } => {
                let bytes = owned.as_deref().unwrap_or_else(|| span.slice(raw));
                body_buf.extend_from_slice(bytes);
            }
        }

        let effective_code = slot_effective_code(slot);
        write_record_header(out, effective_code, body_buf.len(), slot.header_encoding)?;
        out.extend_from_slice(&body_buf);
        stats.dirty_tags_reencoded += 1;
    }
    if let Some((p_start, p_end)) = pending_copy.take() {
        out.extend_from_slice(&raw[p_start..p_end]);
    }

    Ok(())
}
