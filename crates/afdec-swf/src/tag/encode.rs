//! Complete Tier-1 `TypedTag` and SWF `RecordHeader` binary encoder (used only on dirty/new tags).

use crate::bitstream::{min_signed_bits, min_unsigned_bits, BitWriter};
use crate::buffer::SwfString;
use crate::error::SwfError;
use crate::tag::types::*;
use crate::tag::{tag_code, HeaderEncoding, TagPayload, TagSlot, TypedTag};

/// Writes a SWF `RecordHeader` preserving `Short` vs `ForcedLong` (auto-upgrading to 6-byte long
/// whenever `body_len >= 63`).
pub fn write_record_header(
    out: &mut Vec<u8>,
    code: u16,
    body_len: usize,
    encoding: HeaderEncoding,
) -> Result<(), SwfError> {
    if code > 1023 {
        return Err(SwfError::EncodeError(format!(
            "SWF tag code {code} exceeds 10-bit limit (1023)"
        )));
    }
    if encoding == HeaderEncoding::Short
        && body_len < 63
        && !crate::tag::tag_requires_long_header(code)
    {
        let hdr = (code << 6) | (body_len as u16);
        out.extend_from_slice(&hdr.to_le_bytes());
    } else {
        let len_u32 = u32::try_from(body_len).map_err(|_| {
            SwfError::EncodeError(format!("tag {code} payload exceeds u32::MAX ({body_len})"))
        })?;
        let hdr = (code << 6) | 0x3F;
        out.extend_from_slice(&hdr.to_le_bytes());
        out.extend_from_slice(&len_u32.to_le_bytes());
    }
    Ok(())
}

/// Encodes any Tier-1 `TypedTag` body into `out` (including `DefineSprite`, preserving untouched
/// sibling sub-tags verbatim from `raw_buf`).
pub fn encode_typed_tag_body(
    tag: &TypedTag,
    raw_buf: &[u8],
    swf_version: u8,
    out: &mut Vec<u8>,
) -> Result<(), SwfError> {
    if let TypedTag::DefineSprite(sprite) = tag {
        encode_define_sprite_body(sprite, raw_buf, swf_version, true, out)?;
        return Ok(());
    }

    let mut w = BitWriter::new();
    match tag {
        TypedTag::End | TypedTag::ShowFrame => {}
        TypedTag::SetBackgroundColor(rgb) => w.write_rgb(*rgb),
        TypedTag::FrameLabel(fl) => {
            w.write_c_string(&fl.name);
            if fl.is_anchor {
                if !fl.name.is_terminated() {
                    w.write_u8(0);
                }
                w.write_u8(1);
            }
        }
        TypedTag::FileAttributes(fa) => w.write_bytes(&fa.to_bytes()),
        TypedTag::Metadata(xml) => w.write_c_string(xml),
        TypedTag::SetTabIndex(t) => {
            w.write_u16(t.depth);
            w.write_u16(t.tab_index);
        }
        TypedTag::EnableDebugger(pw) => w.write_c_string(pw),
        TypedTag::EnableDebugger2(d) => {
            w.write_u16(d.reserved);
            w.write_c_string(&d.password_md5);
        }
        TypedTag::ScriptLimits(s) => {
            w.write_u16(s.max_recursion_depth);
            w.write_u16(s.script_timeout_seconds);
        }
        TypedTag::ProductInfo(p) => {
            w.write_u32(p.product_id);
            w.write_u32(p.edition);
            w.write_u8(p.major_version);
            w.write_u8(p.minor_version);
            w.write_u64(p.build_number);
            w.write_u64(p.compile_date);
        }
        TypedTag::DefineSceneAndFrameLabelData(sc) => {
            let sc_count = u32::try_from(sc.scenes.len()).map_err(|_| {
                SwfError::EncodeError(
                    "DefineSceneAndFrameLabelData scene count exceeds u32::MAX".to_owned(),
                )
            })?;
            w.write_encoded_u32(sc_count);
            for rec in &sc.scenes {
                w.write_encoded_u32(rec.frame_offset);
                write_c_string_nonterminal(&mut w, &rec.name);
            }
            let fl_count = u32::try_from(sc.frame_labels.len()).map_err(|_| {
                SwfError::EncodeError(
                    "DefineSceneAndFrameLabelData frame label count exceeds u32::MAX".to_owned(),
                )
            })?;
            w.write_encoded_u32(fl_count);
            let last_idx = sc.frame_labels.len().saturating_sub(1);
            for (idx, rec) in sc.frame_labels.iter().enumerate() {
                w.write_encoded_u32(rec.frame_num);
                if idx < last_idx {
                    write_c_string_nonterminal(&mut w, &rec.label);
                } else {
                    w.write_c_string(&rec.label);
                }
            }
        }

        // DisplayList
        TypedTag::PlaceObject(p) => {
            w.write_u16(p.character_id.0);
            w.write_u16(p.depth);
            w.write_matrix(&p.matrix)?;
            if let Some(ref cx) = p.color_transform {
                w.write_cxform(cx, false)?;
            }
        }
        TypedTag::RemoveObject(r) => {
            w.write_u16(r.character_id.0);
            w.write_u16(r.depth);
        }
        TypedTag::RemoveObject2(r) => w.write_u16(r.depth),
        TypedTag::PlaceObject2(p) => encode_place_object2(&mut w, p, raw_buf, swf_version)?,
        TypedTag::PlaceObject3(p) => encode_place_object3(&mut w, p, raw_buf, swf_version, false)?,
        TypedTag::PlaceObject4(p) => {
            let amf_bytes = p.amf_data.as_ref().map(|s| s.as_slice(raw_buf));
            let has_trailing = amf_bytes.is_some_and(|b| !b.is_empty());
            encode_place_object3(&mut w, &p.base, raw_buf, swf_version, has_trailing)?;
            if let Some(bytes) = amf_bytes {
                w.write_bytes(bytes);
            }
        }

        // Vector & Morphing
        TypedTag::DefineShape(s) => {
            w.write_u16(s.id.0);
            w.write_rect(&s.shape_bounds)?;
            if s.version == ShapeVersion::V4 {
                let eb = s.edge_bounds.unwrap_or(s.shape_bounds);
                w.write_rect(&eb)?;
                w.write_u8(s.shape4_flags.unwrap_or(0));
            }
            w.write_bytes(s.shape_with_style.as_slice(raw_buf));
        }
        TypedTag::DefineMorphShape(m) => {
            w.write_u16(m.id.0);
            w.write_rect(&m.start_bounds)?;
            w.write_rect(&m.end_bounds)?;
            if m.is_v2 {
                w.write_rect(&m.start_edge_bounds.unwrap_or(m.start_bounds))?;
                w.write_rect(&m.end_edge_bounds.unwrap_or(m.end_bounds))?;
                w.write_u8(m.morph2_flags.unwrap_or(0));
            }
            w.write_u32(m.end_edges_offset);
            w.write_bytes(m.morph_data.as_slice(raw_buf));
        }
        TypedTag::DefineScalingGrid(g) => {
            w.write_u16(g.character_id.0);
            w.write_rect(&g.splitter)?;
        }

        // Text & Font
        TypedTag::DefineText(t) => encode_define_text(&mut w, t)?,
        TypedTag::DefineEditText(t) => encode_define_edit_text(&mut w, t)?,
        TypedTag::DefineFont(f) => {
            w.write_u16(f.id.0);
            for &off in &f.offset_table {
                w.write_u16(off);
            }
            w.write_bytes(f.glyph_shapes_data.as_slice(raw_buf));
        }
        TypedTag::DefineFontInfo(f) => {
            w.write_u16(f.font_id.0);
            w.write_len_prefixed_bytes(&f.font_name_bytes)?;
            w.write_u8(f.flags);
            if f.is_v2 {
                w.write_u8(f.language_code.unwrap_or(0));
            }
            let wide_codes = (f.flags & 0x01) != 0 || f.is_v2;
            for &code in &f.code_table {
                if wide_codes {
                    w.write_u16(code);
                } else {
                    let narrow = u8::try_from(code).map_err(|_| {
                        SwfError::EncodeError(format!(
                            "DefineFontInfo narrow code_table entry {code} exceeds 255"
                        ))
                    })?;
                    w.write_u8(narrow);
                }
            }
        }
        TypedTag::DefineFont2(f) => encode_define_font2(&mut w, f, raw_buf)?,
        TypedTag::DefineFontAlignZones(z) => {
            w.write_u16(z.font_id.0);
            w.write_u8(z.flags);
            for rec in &z.zones {
                let n = u8::try_from(rec.zone_data.len()).map_err(|_| {
                    SwfError::EncodeError("FontZoneRecord zone_data exceeds u8::MAX".to_owned())
                })?;
                w.write_u8(n);
                for &(coord, range) in &rec.zone_data {
                    w.write_u16(coord);
                    w.write_u16(range);
                }
                w.write_u8(rec.zone_mask);
            }
        }
        TypedTag::CsmTextSettings(c) => {
            w.write_u16(c.text_id.0);
            w.write_u8(c.flags);
            w.write_u32(c.thickness_bits);
            w.write_u32(c.sharpness_bits);
            w.write_u8(c.reserved);
        }
        TypedTag::DefineFontName(f) => {
            w.write_u16(f.font_id.0);
            write_c_string_nonterminal(&mut w, &f.font_name);
            w.write_c_string(&f.font_copyright);
        }

        // Interactive & Components
        TypedTag::DefineSprite(_) => unreachable!("handled above"),
        TypedTag::DefineButton(b) => {
            w.write_u16(b.id.0);
            for rec in &b.characters {
                if rec.flags == 0 {
                    return Err(SwfError::EncodeError(
                        "DefineButton ButtonRecord flags cannot be 0 (reserved for end sentinel)"
                            .to_owned(),
                    ));
                }
                w.write_u8(rec.flags);
                w.write_u16(rec.character_id.0);
                w.write_u16(rec.depth);
                w.write_matrix(&rec.matrix)?;
            }
            w.write_u8(0);
            w.write_bytes(b.actions.as_slice(raw_buf));
        }
        TypedTag::DefineButton2(b) => encode_define_button2(&mut w, b, raw_buf)?,
        TypedTag::DefineButtonCxform(b) => {
            w.write_u16(b.button_id.0);
            for cx in &b.color_transforms {
                w.write_cxform(cx, false)?;
            }
        }
        TypedTag::DefineButtonSound(b) => {
            w.write_u16(b.button_id.0);
            for entry in [
                &b.over_up_to_idle,
                &b.idle_to_over_up,
                &b.over_up_to_over_down,
                &b.over_down_to_over_up,
            ] {
                match entry {
                    Some((sid, info)) => {
                        if sid.is_stage() {
                            return Err(SwfError::EncodeError(
                                "DefineButtonSound active sound slot cannot use CharacterId(0)"
                                    .to_owned(),
                            ));
                        }
                        w.write_u16(sid.0);
                        encode_sound_info(&mut w, info)?;
                    }
                    None => w.write_u16(0),
                }
            }
        }

        // Asset Linking & Bitmaps
        TypedTag::ExportAssets(e) => {
            let count = u16::try_from(e.exports.len())
                .map_err(|_| SwfError::EncodeError("ExportAssets count exceeds u16::MAX".to_owned()))?;
            w.write_u16(count);
            let last_idx = e.exports.len().saturating_sub(1);
            for (idx, item) in e.exports.iter().enumerate() {
                w.write_u16(item.id.0);
                if idx < last_idx {
                    write_c_string_nonterminal(&mut w, &item.name);
                } else {
                    w.write_c_string(&item.name);
                }
            }
        }
        TypedTag::ImportAssets(imp) => {
            write_c_string_nonterminal(&mut w, &imp.url);
            if imp.is_v2 {
                let (r1, r2) = imp.v2_reserved.unwrap_or((1, 0));
                w.write_u8(r1);
                w.write_u8(r2);
            }
            let count = u16::try_from(imp.imports.len())
                .map_err(|_| SwfError::EncodeError("ImportAssets count exceeds u16::MAX".to_owned()))?;
            w.write_u16(count);
            let last_idx = imp.imports.len().saturating_sub(1);
            for (idx, item) in imp.imports.iter().enumerate() {
                w.write_u16(item.id.0);
                if idx < last_idx {
                    write_c_string_nonterminal(&mut w, &item.name);
                } else {
                    w.write_c_string(&item.name);
                }
            }
        }
        TypedTag::SymbolClass(s) => {
            let count = u16::try_from(s.symbols.len())
                .map_err(|_| SwfError::EncodeError("SymbolClass count exceeds u16::MAX".to_owned()))?;
            w.write_u16(count);
            let last_idx = s.symbols.len().saturating_sub(1);
            for (idx, item) in s.symbols.iter().enumerate() {
                w.write_u16(item.id.0);
                if idx < last_idx {
                    write_c_string_nonterminal(&mut w, &item.name);
                } else {
                    w.write_c_string(&item.name);
                }
            }
        }
        TypedTag::DefineBinaryData(b) => {
            w.write_u16(b.id.0);
            w.write_u32(b.reserved);
            w.write_bytes(b.data.as_slice(raw_buf));
        }
        TypedTag::JpegTables(data) => w.write_bytes(data.as_slice(raw_buf)),
        TypedTag::DefineBits(b) => {
            w.write_u16(b.id.0);
            w.write_bytes(b.jpeg_data.as_slice(raw_buf));
        }
        TypedTag::DefineBitsJpeg2(b) => {
            w.write_u16(b.id.0);
            w.write_bytes(b.image_data.as_slice(raw_buf));
        }
        TypedTag::DefineBitsJpeg3(b) => {
            let img = b.image_data.as_slice(raw_buf);
            let alpha_off = u32::try_from(img.len()).map_err(|_| {
                SwfError::EncodeError("DefineBitsJPEG3 image_data exceeds u32::MAX".to_owned())
            })?;
            w.write_u16(b.id.0);
            w.write_u32(alpha_off);
            w.write_bytes(img);
            w.write_bytes(b.bitmap_alpha_data.as_slice(raw_buf));
        }
        TypedTag::DefineBitsJpeg4(b) => {
            let img = b.image_data.as_slice(raw_buf);
            let alpha_off = u32::try_from(img.len()).map_err(|_| {
                SwfError::EncodeError("DefineBitsJPEG4 image_data exceeds u32::MAX".to_owned())
            })?;
            w.write_u16(b.id.0);
            w.write_u32(alpha_off);
            w.write_u16(b.deblock_param);
            w.write_bytes(img);
            w.write_bytes(b.bitmap_alpha_data.as_slice(raw_buf));
        }
        TypedTag::DefineBitsLossless(b) => {
            w.write_u16(b.id.0);
            w.write_u8(b.bitmap_format);
            w.write_u16(b.width);
            w.write_u16(b.height);
            if b.bitmap_format == 3 {
                w.write_u8(b.bitmap_color_table_size.unwrap_or(0));
            }
            w.write_bytes(b.zlib_bitmap_data.as_slice(raw_buf));
        }

        // Dual-VM Scripts
        TypedTag::DoAction(actions) => w.write_bytes(actions.as_slice(raw_buf)),
        TypedTag::DoInitAction(a) => {
            w.write_u16(a.sprite_id.0);
            w.write_bytes(a.actions.as_slice(raw_buf));
        }
        TypedTag::DoAbc(abc) => w.write_bytes(abc.as_slice(raw_buf)),
        TypedTag::DoAbc2(abc) => {
            let abc_slice = abc.abc_data.as_slice(raw_buf);
            w.write_u32(abc.flags);
            if !abc_slice.is_empty() {
                write_c_string_nonterminal(&mut w, &abc.name);
            } else {
                w.write_c_string(&abc.name);
            }
            w.write_bytes(abc_slice);
        }
    }

    out.extend_from_slice(&w.into_bytes());
    Ok(())
}

#[inline]
fn write_c_string_nonterminal(w: &mut BitWriter, s: &SwfString) {
    w.write_bytes(s.raw_bytes());
    w.write_u8(0);
}

#[inline]
pub(crate) fn slot_effective_code(slot: &TagSlot) -> u16 {
    match &slot.payload {
        TagPayload::Parsed(typed) => typed.tag_code(),
        TagPayload::Opaque { .. } => slot.code,
    }
}

#[inline]
pub(crate) fn slot_has_sprite_trailing(slot: &TagSlot) -> bool {
    if let TagPayload::Parsed(ref typed) = slot.payload {
        if let TypedTag::DefineSprite(ref sprite) = **typed {
            return sprite.trailing_bytes.is_some()
                || sprite.sub_tags.iter().any(slot_has_sprite_trailing);
        }
    }
    false
}

/// Encodes a `DefineSprite` body (`SpriteId + FrameCount + SubTags + End(0) + optional trailing`),
/// copying untouched sibling sub-tags verbatim from `raw_buf` and re-encoding dirty sub-tags.
pub(crate) fn encode_define_sprite_body(
    sprite: &DefineSpriteTag,
    raw_buf: &[u8],
    swf_version: u8,
    preserve_trailing_bytes: bool,
    out: &mut Vec<u8>,
) -> Result<(), SwfError> {
    out.extend_from_slice(&sprite.id.0.to_le_bytes());
    out.extend_from_slice(&sprite.frame_count.to_le_bytes());

    let mut pending_copy: Option<(usize, usize)> = None;
    for sub in &sprite.sub_tags {
        let drop_trailing = !preserve_trailing_bytes && slot_has_sprite_trailing(sub);
        if !sub.needs_reencode_in(raw_buf) && !drop_trailing {
            let origin = sub.origin.expect("clean sub-tag must have TagOrigin");
            if origin.header_span.end == origin.body_span.start {
                let seg_start = origin.header_span.start as usize;
                let seg_end = origin.body_span.end as usize;
                match pending_copy {
                    Some((p_start, p_end)) if p_end == seg_start => {
                        pending_copy = Some((p_start, seg_end));
                    }
                    Some((p_start, p_end)) => {
                        out.extend_from_slice(&raw_buf[p_start..p_end]);
                        pending_copy = Some((seg_start, seg_end));
                    }
                    None => {
                        pending_copy = Some((seg_start, seg_end));
                    }
                }
            } else {
                if let Some((p_start, p_end)) = pending_copy.take() {
                    out.extend_from_slice(&raw_buf[p_start..p_end]);
                }
                out.extend_from_slice(origin.header_span.slice(raw_buf));
                out.extend_from_slice(origin.body_span.slice(raw_buf));
            }
            continue;
        }
        if let Some((p_start, p_end)) = pending_copy.take() {
            out.extend_from_slice(&raw_buf[p_start..p_end]);
        }

        let mut sub_body = Vec::new();
        match &sub.payload {
            TagPayload::Parsed(typed) => match &**typed {
                TypedTag::DefineSprite(inner) => {
                    encode_define_sprite_body(
                        inner,
                        raw_buf,
                        swf_version,
                        preserve_trailing_bytes,
                        &mut sub_body,
                    )?;
                }
                other => {
                    encode_typed_tag_body(other, raw_buf, swf_version, &mut sub_body)?;
                }
            },
            TagPayload::Opaque { span, owned, .. } => {
                let bytes = owned.as_deref().unwrap_or_else(|| span.slice(raw_buf));
                sub_body.extend_from_slice(bytes);
            }
        }
        let sub_code = slot_effective_code(sub);
        write_record_header(out, sub_code, sub_body.len(), sub.header_encoding)?;
        out.extend_from_slice(&sub_body);
    }
    if let Some((p_start, p_end)) = pending_copy.take() {
        out.extend_from_slice(&raw_buf[p_start..p_end]);
    }

    if sprite.sub_tags.last().map(slot_effective_code) != Some(tag_code::END) {
        out.extend_from_slice(&[0x00, 0x00]);
    }
    if preserve_trailing_bytes {
        if let Some(ref trailing) = sprite.trailing_bytes {
            out.extend_from_slice(trailing.as_slice(raw_buf));
        }
    }
    Ok(())
}

fn encode_place_object2(
    w: &mut BitWriter,
    p: &PlaceObject2Tag,
    raw_buf: &[u8],
    swf_version: u8,
) -> Result<(), SwfError> {
    let mut flags = 0u8;
    if p.is_move {
        flags |= 0x01;
    }
    if p.character_id.is_some() {
        flags |= 0x02;
    }
    if p.matrix.is_some() {
        flags |= 0x04;
    }
    if p.color_transform.is_some() {
        flags |= 0x08;
    }
    if p.ratio.is_some() {
        flags |= 0x10;
    }
    if p.name.is_some() {
        flags |= 0x20;
    }
    if p.clip_depth.is_some() {
        flags |= 0x40;
    }
    if p.clip_actions.is_some() {
        flags |= 0x80;
    }

    w.write_u8(flags);
    w.write_u16(p.depth);
    if let Some(id) = p.character_id {
        w.write_u16(id.0);
    }
    if let Some(ref m) = p.matrix {
        w.write_matrix(m)?;
    }
    if let Some(ref cx) = p.color_transform {
        w.write_cxform(cx, true)?;
    }
    if let Some(r) = p.ratio {
        w.write_u16(r);
    }
    if let Some(ref name) = p.name {
        if p.clip_depth.is_some() || p.clip_actions.is_some() {
            write_c_string_nonterminal(w, name);
        } else {
            w.write_c_string(name);
        }
    }
    if let Some(cd) = p.clip_depth {
        w.write_u16(cd);
    }
    if let Some(ref ca) = p.clip_actions {
        encode_clip_actions(w, ca, raw_buf, swf_version)?;
    }
    Ok(())
}

fn encode_place_object3(
    w: &mut BitWriter,
    p: &PlaceObject3Tag,
    raw_buf: &[u8],
    swf_version: u8,
    has_trailing_payload: bool,
) -> Result<(), SwfError> {
    let mut flags1 = 0u8;
    if p.is_move {
        flags1 |= 0x01;
    }
    if p.character_id.is_some() {
        flags1 |= 0x02;
    }
    if p.matrix.is_some() {
        flags1 |= 0x04;
    }
    if p.color_transform.is_some() {
        flags1 |= 0x08;
    }
    if p.ratio.is_some() {
        flags1 |= 0x10;
    }
    if p.name.is_some() {
        flags1 |= 0x20;
    }
    if p.clip_depth.is_some() {
        flags1 |= 0x40;
    }
    if p.clip_actions.is_some() {
        flags1 |= 0x80;
    }

    let mut flags2 = p.reserved_flags2_hi & 0x80;
    if p.surface_filter_list.is_some() {
        flags2 |= 0x01;
    }
    if p.blend_mode.is_some() {
        flags2 |= 0x02;
    }
    if p.bitmap_cache.is_some() {
        flags2 |= 0x04;
    }
    if p.has_image && p.character_id.is_none() && p.class_name.is_none() {
        return Err(SwfError::EncodeError(
            "PlaceObject3 with has_image=true and character_id=None requires class_name".to_owned(),
        ));
    }
    let write_class_name_flag = p.class_name.is_some()
        && (p.has_class_name_flag || !(p.has_image && p.character_id.is_none()));
    if write_class_name_flag {
        flags2 |= 0x08;
    }
    if p.has_image {
        flags2 |= 0x10;
    }
    if p.visible.is_some() {
        flags2 |= 0x20;
    }
    if p.background_color.is_some() {
        flags2 |= 0x40;
    }

    w.write_u8(flags1);
    w.write_u8(flags2);
    w.write_u16(p.depth);
    if let Some(ref cn) = p.class_name {
        let has_after_cn = p.character_id.is_some()
            || p.matrix.is_some()
            || p.color_transform.is_some()
            || p.ratio.is_some()
            || p.name.is_some()
            || p.clip_depth.is_some()
            || p.surface_filter_list.is_some()
            || p.blend_mode.is_some()
            || p.bitmap_cache.is_some()
            || p.visible.is_some()
            || p.background_color.is_some()
            || p.clip_actions.is_some()
            || has_trailing_payload;
        if has_after_cn {
            write_c_string_nonterminal(w, cn);
        } else {
            w.write_c_string(cn);
        }
    }
    if let Some(id) = p.character_id {
        w.write_u16(id.0);
    }
    if let Some(ref m) = p.matrix {
        w.write_matrix(m)?;
    }
    if let Some(ref cx) = p.color_transform {
        w.write_cxform(cx, true)?;
    }
    if let Some(r) = p.ratio {
        w.write_u16(r);
    }
    if let Some(ref name) = p.name {
        let has_after_name = p.clip_depth.is_some()
            || p.surface_filter_list.is_some()
            || p.blend_mode.is_some()
            || p.bitmap_cache.is_some()
            || p.visible.is_some()
            || p.background_color.is_some()
            || p.clip_actions.is_some()
            || has_trailing_payload;
        if has_after_name {
            write_c_string_nonterminal(w, name);
        } else {
            w.write_c_string(name);
        }
    }
    if let Some(cd) = p.clip_depth {
        w.write_u16(cd);
    }
    if let Some(ref filters) = p.surface_filter_list {
        encode_filter_list(w, filters)?;
    }
    if let Some(bm) = p.blend_mode {
        w.write_u8(bm.to_u8());
    }
    if let Some(bc) = p.bitmap_cache {
        w.write_u8(bc);
    }
    if let Some(vis) = p.visible {
        w.write_u8(vis);
    }
    if let Some(bg) = p.background_color {
        w.write_rgba(bg);
    }
    if let Some(ref ca) = p.clip_actions {
        encode_clip_actions(w, ca, raw_buf, swf_version)?;
    }
    Ok(())
}

fn write_clip_event_flags(w: &mut BitWriter, flags: u32, swf_version: u8) {
    if swf_version >= 6 {
        w.write_u32(flags);
    } else {
        w.write_u16(flags as u16);
    }
}

fn encode_clip_actions(
    w: &mut BitWriter,
    ca: &ClipActions,
    raw_buf: &[u8],
    swf_version: u8,
) -> Result<(), SwfError> {
    if swf_version < 6 && (ca.all_event_flags >> 16) != 0 {
        return Err(SwfError::EncodeError(format!(
            "ClipActions all_event_flags 0x{:08X} uses SWF 6+ high bits in SWF {swf_version}",
            ca.all_event_flags
        )));
    }
    w.write_u16(ca.reserved);
    write_clip_event_flags(w, ca.all_event_flags, swf_version);
    for rec in &ca.records {
        if rec.event_flags == 0 {
            return Err(SwfError::EncodeError(
                "ClipActionRecord event_flags cannot be 0 (reserved for end sentinel)".to_owned(),
            ));
        }
        if swf_version < 6 && (rec.event_flags >> 16) != 0 {
            return Err(SwfError::EncodeError(format!(
                "ClipActionRecord event_flags 0x{:08X} uses SWF 6+ high bits in SWF {swf_version}",
                rec.event_flags
            )));
        }
        write_clip_event_flags(w, rec.event_flags, swf_version);
        let bytes = rec.action_bytes.as_slice(raw_buf);
        let has_key = swf_version >= 6 && (rec.event_flags & CLIP_EVENT_KEY_PRESS) != 0;
        let total_size = bytes.len() + usize::from(has_key);
        let size_u32 = u32::try_from(total_size).map_err(|_| {
            SwfError::EncodeError("ClipActionRecord exceeds u32::MAX bytes".to_owned())
        })?;
        w.write_u32(size_u32);
        if has_key {
            w.write_u8(rec.key_code.unwrap_or(0));
        }
        w.write_bytes(bytes);
    }
    write_clip_event_flags(w, 0, swf_version);
    Ok(())
}

fn encode_filter_list(w: &mut BitWriter, filters: &[SwfFilter]) -> Result<(), SwfError> {
    let count = u8::try_from(filters.len())
        .map_err(|_| SwfError::EncodeError("Filter list count exceeds 255".to_owned()))?;
    w.write_u8(count);
    for filter in filters {
        match filter {
            SwfFilter::DropShadow {
                color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => {
                w.write_u8(0);
                w.write_rgba(*color);
                w.write_i32(blur_x.raw());
                w.write_i32(blur_y.raw());
                w.write_i32(angle.raw());
                w.write_i32(distance.raw());
                w.write_i16(strength.raw());
                w.write_u8(*flags);
            }
            SwfFilter::Blur {
                blur_x,
                blur_y,
                flags,
            } => {
                w.write_u8(1);
                w.write_i32(blur_x.raw());
                w.write_i32(blur_y.raw());
                w.write_u8(*flags);
            }
            SwfFilter::Glow {
                color,
                blur_x,
                blur_y,
                strength,
                flags,
            } => {
                w.write_u8(2);
                w.write_rgba(*color);
                w.write_i32(blur_x.raw());
                w.write_i32(blur_y.raw());
                w.write_i16(strength.raw());
                w.write_u8(*flags);
            }
            SwfFilter::Bevel {
                shadow_color,
                highlight_color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => {
                w.write_u8(3);
                w.write_rgba(*shadow_color);
                w.write_rgba(*highlight_color);
                w.write_i32(blur_x.raw());
                w.write_i32(blur_y.raw());
                w.write_i32(angle.raw());
                w.write_i32(distance.raw());
                w.write_i16(strength.raw());
                w.write_u8(*flags);
            }
            SwfFilter::GradientGlow {
                colors,
                ratios,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            }
            | SwfFilter::GradientBevel {
                colors,
                ratios,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => {
                if colors.len() != ratios.len() {
                    return Err(SwfError::EncodeError(
                        "Gradient filter colors/ratios length mismatch".to_owned(),
                    ));
                }
                let fid = if matches!(filter, SwfFilter::GradientGlow { .. }) {
                    4
                } else {
                    7
                };
                let nc = u8::try_from(colors.len()).map_err(|_| {
                    SwfError::EncodeError("Gradient filter colors exceed 255".to_owned())
                })?;
                w.write_u8(fid);
                w.write_u8(nc);
                for &c in colors {
                    w.write_rgba(c);
                }
                w.write_bytes(ratios);
                w.write_i32(blur_x.raw());
                w.write_i32(blur_y.raw());
                w.write_i32(angle.raw());
                w.write_i32(distance.raw());
                w.write_i16(strength.raw());
                w.write_u8(*flags);
            }
            SwfFilter::Convolution {
                matrix_x,
                matrix_y,
                divisor_bits,
                bias_bits,
                matrix_bits,
                default_color,
                flags,
            } => {
                let expected_cells = usize::from(*matrix_x) * usize::from(*matrix_y);
                if matrix_bits.len() != expected_cells {
                    return Err(SwfError::EncodeError(format!(
                        "Convolution filter matrix_bits length ({}) != matrix_x * matrix_y ({expected_cells})",
                        matrix_bits.len()
                    )));
                }
                w.write_u8(5);
                w.write_u8(*matrix_x);
                w.write_u8(*matrix_y);
                w.write_u32(*divisor_bits);
                w.write_u32(*bias_bits);
                for &v in matrix_bits {
                    w.write_u32(v);
                }
                w.write_rgba(*default_color);
                w.write_u8(*flags);
            }
            SwfFilter::ColorMatrix { matrix_bits } => {
                w.write_u8(6);
                for &v in matrix_bits {
                    w.write_u32(v);
                }
            }
        }
    }
    Ok(())
}

fn encode_define_text(w: &mut BitWriter, t: &DefineTextTag) -> Result<(), SwfError> {
    let mut glyph_bits = t.glyph_bits;
    let mut advance_bits = t.advance_bits;
    let mut has_any_glyph = false;
    for rec in &t.records {
        for g in &rec.glyphs {
            has_any_glyph = true;
            glyph_bits = glyph_bits.max(min_unsigned_bits(g.glyph_index));
            advance_bits = advance_bits.max(min_signed_bits(g.glyph_advance));
        }
    }
    if has_any_glyph && (glyph_bits > 32 || advance_bits > 32) {
        return Err(SwfError::EncodeError(format!(
            "DefineText bit width exceeds 32 (glyph_bits={glyph_bits}, advance_bits={advance_bits})"
        )));
    }

    w.write_u16(t.id.0);
    w.write_rect(&t.bounds)?;
    w.write_matrix(&t.matrix)?;
    w.write_u8(glyph_bits);
    w.write_u8(advance_bits);
    for rec in &t.records {
        let mut low_flags = 0u8;
        if rec.font_id.is_some() {
            low_flags |= 0x08;
        }
        if rec.color.is_some() {
            low_flags |= 0x04;
        }
        if rec.y_offset.is_some() {
            low_flags |= 0x02;
        }
        if rec.x_offset.is_some() {
            low_flags |= 0x01;
        }
        let hi_flags = rec.raw_flags_hi & 0xF0;
        let flags = if hi_flags == 0 && low_flags == 0 {
            0x80
        } else {
            hi_flags | low_flags
        };
        w.write_u8(flags);
        if let Some(fid) = rec.font_id {
            w.write_u16(fid.0);
        }
        if let Some(col) = rec.color {
            if t.has_alpha {
                w.write_rgba(col);
            } else {
                w.write_rgb(col.rgb());
            }
        }
        if let Some(x) = rec.x_offset {
            w.write_i16(x);
        }
        if let Some(y) = rec.y_offset {
            w.write_i16(y);
        }
        if rec.font_id.is_some() {
            w.write_u16(rec.text_height.unwrap_or(0));
        }
        let ng = u8::try_from(rec.glyphs.len()).map_err(|_| {
            SwfError::EncodeError("DefineText record glyph count exceeds 255".to_owned())
        })?;
        w.write_u8(ng);
        for g in &rec.glyphs {
            w.write_ub(g.glyph_index, glyph_bits);
            w.write_sb(g.glyph_advance, advance_bits);
        }
        w.align_byte();
    }
    w.write_u8(0);
    Ok(())
}

fn encode_define_edit_text(w: &mut BitWriter, t: &DefineEditTextTag) -> Result<(), SwfError> {
    w.write_u16(t.id.0);
    w.write_rect(&t.bounds)?;

    let mut flags1 = 0u8;
    if t.initial_text.is_some() {
        flags1 |= 0x80;
    }
    if t.word_wrap {
        flags1 |= 0x40;
    }
    if t.multiline {
        flags1 |= 0x20;
    }
    if t.password {
        flags1 |= 0x10;
    }
    if t.read_only {
        flags1 |= 0x08;
    }
    if t.text_color.is_some() {
        flags1 |= 0x04;
    }
    if t.max_length.is_some() {
        flags1 |= 0x02;
    }
    if t.font_id.is_some() {
        flags1 |= 0x01;
    }

    let mut flags2 = 0u8;
    if t.font_class.is_some() {
        flags2 |= 0x80;
    }
    if t.auto_size {
        flags2 |= 0x40;
    }
    if t.layout.is_some() {
        flags2 |= 0x20;
    }
    if t.no_select {
        flags2 |= 0x10;
    }
    if t.border {
        flags2 |= 0x08;
    }
    if t.was_static {
        flags2 |= 0x04;
    }
    if t.html {
        flags2 |= 0x02;
    }
    if t.use_outlines {
        flags2 |= 0x01;
    }

    w.write_u8(flags1);
    w.write_u8(flags2);

    if let Some(fid) = t.font_id {
        w.write_u16(fid.0);
    }
    if let Some(ref fc) = t.font_class {
        write_c_string_nonterminal(w, fc);
    }
    if t.font_id.is_some() || t.font_class.is_some() {
        w.write_u16(t.font_height.unwrap_or(240));
    }
    if let Some(col) = t.text_color {
        w.write_rgba(col);
    }
    if let Some(ml) = t.max_length {
        w.write_u16(ml);
    }
    if let Some(ref lay) = t.layout {
        w.write_u8(lay.align);
        w.write_u16(lay.left_margin);
        w.write_u16(lay.right_margin);
        w.write_u16(lay.indent);
        w.write_i16(lay.leading);
    }
    if t.initial_text.is_some() {
        write_c_string_nonterminal(w, &t.variable_name);
    } else {
        w.write_c_string(&t.variable_name);
    }
    if let Some(ref text) = t.initial_text {
        w.write_c_string(text);
    }
    Ok(())
}

fn encode_define_font2(
    w: &mut BitWriter,
    f: &DefineFont2Tag,
    raw_buf: &[u8],
) -> Result<(), SwfError> {
    w.write_u16(f.id.0);
    let effective_flags = if f.layout.is_none() {
        f.flags & !0x80
    } else {
        f.flags
    };
    w.write_u8(effective_flags);
    w.write_u8(f.language_code);
    w.write_len_prefixed_bytes(&f.font_name_bytes)?;
    w.write_u16(f.num_glyphs);

    let ng = usize::from(f.num_glyphs);
    if f.offset_table.len() != ng || f.code_table.len() != ng {
        return Err(SwfError::EncodeError(format!(
            "DefineFont2/3 num_glyphs ({ng}) mismatch with offset_table ({}) or code_table ({})",
            f.offset_table.len(),
            f.code_table.len()
        )));
    }

    let wide_offsets = (effective_flags & 0x08) != 0;
    let wide_codes = (effective_flags & 0x04) != 0 || f.is_v3;

    if f.num_glyphs == 0 && !f.has_empty_code_table_offset {
        if let Some(ref lay) = f.layout {
            encode_font_layout_table(w, lay, ng, wide_codes)?;
        }
        return Ok(());
    }
    let entry_size = if wide_offsets { 4usize } else { 2usize };
    let glyph_shapes = f.glyph_shapes_data.as_slice(raw_buf);
    let computed_code_table_offset = (f.offset_table.len() + 1)
        .checked_mul(entry_size)
        .and_then(|hdr| hdr.checked_add(glyph_shapes.len()))
        .ok_or_else(|| {
            SwfError::EncodeError("DefineFont2/3 code_table_offset overflow".to_owned())
        })?;

    for &off in &f.offset_table {
        if wide_offsets {
            w.write_u32(off);
        } else {
            let off_u16 = u16::try_from(off).map_err(|_| {
                SwfError::EncodeError(format!(
                    "DefineFont2/3 glyph offset {off} exceeds u16::MAX without FontFlagsWideOffsets"
                ))
            })?;
            w.write_u16(off_u16);
        }
    }
    if wide_offsets {
        let cto_u32 = u32::try_from(computed_code_table_offset).map_err(|_| {
            SwfError::EncodeError("DefineFont2/3 code_table_offset exceeds u32::MAX".to_owned())
        })?;
        w.write_u32(cto_u32);
    } else {
        let cto_u16 = u16::try_from(computed_code_table_offset).map_err(|_| {
            SwfError::EncodeError(format!(
                "DefineFont2/3 code_table_offset {computed_code_table_offset} exceeds u16::MAX without FontFlagsWideOffsets"
            ))
        })?;
        w.write_u16(cto_u16);
    }
    w.write_bytes(glyph_shapes);
    for &code in &f.code_table {
        if wide_codes {
            w.write_u16(code);
        } else {
            let narrow = u8::try_from(code).map_err(|_| {
                SwfError::EncodeError(format!(
                    "DefineFont2/3 narrow code_table entry {code} exceeds 255"
                ))
            })?;
            w.write_u8(narrow);
        }
    }
    if let Some(ref lay) = f.layout {
        encode_font_layout_table(w, lay, ng, wide_codes)?;
    }
    Ok(())
}

fn encode_font_layout_table(
    w: &mut BitWriter,
    lay: &FontLayout,
    ng: usize,
    wide_codes: bool,
) -> Result<(), SwfError> {
    if lay.advance_table.len() != ng || lay.bounds_table.len() != ng {
        return Err(SwfError::EncodeError(format!(
            "DefineFont2/3 layout table length mismatch for num_glyphs={ng}"
        )));
    }
    w.write_i16(lay.ascent);
    w.write_i16(lay.descent);
    w.write_i16(lay.leading);
    for &adv in &lay.advance_table {
        w.write_i16(adv);
    }
    for rect in &lay.bounds_table {
        w.write_rect(rect)?;
    }
    let kc = u16::try_from(lay.kerning_table.len())
        .map_err(|_| SwfError::EncodeError("Font kerning table exceeds u16::MAX".to_owned()))?;
    w.write_u16(kc);
    for k in &lay.kerning_table {
        if wide_codes {
            w.write_u16(k.code1);
            w.write_u16(k.code2);
        } else {
            let c1 = u8::try_from(k.code1).map_err(|_| {
                SwfError::EncodeError(format!(
                    "DefineFont2/3 narrow kerning code1 {} exceeds 255",
                    k.code1
                ))
            })?;
            let c2 = u8::try_from(k.code2).map_err(|_| {
                SwfError::EncodeError(format!(
                    "DefineFont2/3 narrow kerning code2 {} exceeds 255",
                    k.code2
                ))
            })?;
            w.write_u8(c1);
            w.write_u8(c2);
        }
        w.write_i16(k.adjustment);
    }
    Ok(())
}

fn encode_define_button2(
    w: &mut BitWriter,
    b: &DefineButton2Tag,
    raw_buf: &[u8],
) -> Result<(), SwfError> {
    w.write_u16(b.id.0);
    w.write_u8(b.flags);

    let mut chars_w = BitWriter::new();
    for rec in &b.characters {
        let mut rflags = rec.flags & !0x30;
        if rec.filter_list.is_some() {
            rflags |= 0x10;
        }
        if rec.blend_mode.is_some() {
            rflags |= 0x20;
        }
        if rflags == 0 {
            return Err(SwfError::EncodeError(
                "DefineButton2 ButtonRecord2 flags cannot be 0 (reserved for end sentinel)"
                    .to_owned(),
            ));
        }
        chars_w.write_u8(rflags);
        chars_w.write_u16(rec.character_id.0);
        chars_w.write_u16(rec.depth);
        chars_w.write_matrix(&rec.matrix)?;
        chars_w.write_cxform(&rec.color_transform, true)?;
        if let Some(ref fl) = rec.filter_list {
            encode_filter_list(&mut chars_w, fl)?;
        }
        if let Some(bm) = rec.blend_mode {
            chars_w.write_u8(bm.to_u8());
        }
    }
    chars_w.write_u8(0);
    let chars_bytes = chars_w.into_bytes();

    if b.actions.is_empty() {
        w.write_u16(0);
        w.write_bytes(&chars_bytes);
    } else {
        let action_offset = u16::try_from(2 + chars_bytes.len()).map_err(|_| {
            SwfError::EncodeError("DefineButton2 ActionOffset exceeds u16::MAX".to_owned())
        })?;
        w.write_u16(action_offset);
        w.write_bytes(&chars_bytes);
        let last_idx = b.actions.len() - 1;
        for (idx, cond) in b.actions.iter().enumerate() {
            let act_bytes = cond.action_bytes.as_slice(raw_buf);
            let cond_size = if idx < last_idx {
                u16::try_from(4 + act_bytes.len()).map_err(|_| {
                    SwfError::EncodeError("ButtonCondAction size exceeds u16::MAX".to_owned())
                })?
            } else {
                0u16
            };
            w.write_u16(cond_size);
            w.write_u16(cond.conditions);
            w.write_bytes(act_bytes);
        }
    }
    Ok(())
}

fn encode_sound_info(w: &mut BitWriter, info: &SoundInfo) -> Result<(), SwfError> {
    let mut flags = info.flags & 0xF0;
    if info.in_point.is_some() {
        flags |= 0x01;
    }
    if info.out_point.is_some() {
        flags |= 0x02;
    }
    if info.loop_count.is_some() {
        flags |= 0x04;
    }
    if info.envelope.is_some() {
        flags |= 0x08;
    }
    w.write_u8(flags);
    if let Some(p) = info.in_point {
        w.write_u32(p);
    }
    if let Some(p) = info.out_point {
        w.write_u32(p);
    }
    if let Some(lc) = info.loop_count {
        w.write_u16(lc);
    }
    if let Some(ref env) = info.envelope {
        let count = u8::try_from(env.len())
            .map_err(|_| SwfError::EncodeError("SoundInfo envelope count exceeds 255".to_owned()))?;
        w.write_u8(count);
        for pt in env {
            w.write_u32(pt.pos44);
            w.write_u16(pt.left_level);
            w.write_u16(pt.right_level);
        }
    }
    Ok(())
}
