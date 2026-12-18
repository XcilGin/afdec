//! Complete SWF tag stream parser (root & recursive `DefineSprite`) covering all Tier-1 tags
//! and Tier-2 `Opaque` dependency extraction.

use crate::bitstream::BitReader;
use crate::buffer::PayloadSlice;
use crate::error::SwfError;
use crate::tag::{tag_code, HeaderEncoding, TagOrigin, TagPayload, TagSlot, TypedTag};
use crate::tag::types::*;
use afdec_core::{ByteSpan, CharacterId, Fixed16, Fixed8, TagSlotId};

/// Result of parsing a tag stream (`tags` ending at `End(0)` + optional `trailing_bytes`).
pub struct ParsedTagStream {
    pub tags: Vec<TagSlot>,
    pub trailing_bytes: Option<PayloadSlice>,
}

/// Parses a tag stream from `full_raw[start..end]` with `TagOrigin` spans anchored into `full_raw`.
pub fn parse_tag_stream(
    full_raw: &[u8],
    start: usize,
    end: usize,
    swf_version: u8,
) -> Result<ParsedTagStream, SwfError> {
    let mut tags = Vec::new();
    let mut pos = start;
    let mut next_slot_id: u32 = 0;

    while pos < end {
        if pos + 2 > end {
            return Err(SwfError::ContainerCorrupt {
                byte_offset: pos as u32,
                detail: format!(
                    "truncated tag record header ({} bytes remaining)",
                    end - pos
                ),
            });
        }
        let header_start = pos;
        let code_and_len = u16::from_le_bytes([full_raw[pos], full_raw[pos + 1]]);
        let code = code_and_len >> 6;
        let short_len = code_and_len & 0x3F;

        let (body_len, header_encoding, header_len) = if short_len == 0x3F {
            if pos + 6 > end {
                return Err(SwfError::ContainerCorrupt {
                    byte_offset: pos as u32,
                    detail: format!("truncated long tag record header for tag {code}"),
                });
            }
            let long_len = u32::from_le_bytes([
                full_raw[pos + 2],
                full_raw[pos + 3],
                full_raw[pos + 4],
                full_raw[pos + 5],
            ]) as usize;
            (long_len, HeaderEncoding::ForcedLong, 6usize)
        } else {
            (usize::from(short_len), HeaderEncoding::Short, 2usize)
        };

        let body_start = header_start + header_len;
        let body_end =
            body_start
                .checked_add(body_len)
                .ok_or_else(|| SwfError::ContainerCorrupt {
                    byte_offset: header_start as u32,
                    detail: format!("tag {code} length overflow ({body_len})"),
                })?;
        if body_end > end {
            return Err(SwfError::ContainerCorrupt {
                byte_offset: header_start as u32,
                detail: format!(
                    "tag {code} body out of bounds (declared {body_len} bytes, only {} remaining)",
                    end - body_start
                ),
            });
        }

        let header_span = ByteSpan::new(header_start as u32, body_start as u32);
        let body_span = ByteSpan::new(body_start as u32, body_end as u32);
        let payload = decode_tag_payload(full_raw, code, body_span, swf_version)?;

        tags.push(TagSlot {
            slot_id: TagSlotId(next_slot_id),
            code,
            origin: Some(TagOrigin {
                header_span,
                body_span,
            }),
            header_encoding,
            payload,
            dirty: false,
            cluster_id: None,
        });
        next_slot_id = next_slot_id.saturating_add(1);
        pos = body_end;

        if code == tag_code::END {
            break;
        }
    }

    let trailing_bytes = if pos < end {
        Some(PayloadSlice::from_span(ByteSpan::new(
            pos as u32, end as u32,
        )))
    } else {
        None
    };

    Ok(ParsedTagStream {
        tags,
        trailing_bytes,
    })
}

/// Extracts `defined_id` and `referenced_ids` for known Tier-2 opaque tags.
pub fn extract_opaque_dependencies(code: u16, bytes: &[u8]) -> (Option<CharacterId>, Vec<CharacterId>) {
    let first_u16 = || -> Option<CharacterId> {
        if bytes.len() >= 2 {
            Some(CharacterId(u16::from_le_bytes([bytes[0], bytes[1]])))
        } else {
            None
        }
    };

    match code {
        tag_code::DEFINE_SOUND
        | tag_code::DEFINE_VIDEO_STREAM
        | tag_code::DEFINE_FONT4
        | tag_code::DEFINE_VIDEO
        | tag_code::DEFINE_TEXT_FORMAT => (first_u16(), Vec::new()),

        tag_code::START_SOUND
        | tag_code::VIDEO_FRAME
        | tag_code::FREE_CHARACTER
        | tag_code::NAME_CHARACTER => (None, first_u16().into_iter().collect()),

        // PlaceObject4 (94): parse flags1, flags2, depth, optional class_name C-string, then character_id(u16)
        tag_code::PLACE_OBJECT4 => {
            let mut r = BitReader::new(bytes, 0);
            let cid = (|| -> Option<CharacterId> {
                let flags1 = r.read_u8().ok()?;
                let flags2 = r.read_u8().ok()?;
                let _depth = r.read_u16().ok()?;
                let has_class_name = (flags2 & 0x08) != 0;
                let has_image = (flags2 & 0x10) != 0;
                let has_character = (flags1 & 0x02) != 0;
                if has_class_name || (has_image && !has_character) {
                    let _ = r.read_c_string().ok()?;
                }
                if has_character {
                    Some(CharacterId(r.read_u16().ok()?))
                } else {
                    None
                }
            })();
            (None, cid.into_iter().collect())
        }

        _ => (None, Vec::new()),
    }
}

fn decode_tag_payload(
    full_raw: &[u8],
    code: u16,
    body_span: ByteSpan,
    swf_version: u8,
) -> Result<TagPayload, SwfError> {
    let body = body_span.slice(full_raw);
    let mut reader = BitReader::new(body, body_span.start);

    let map_err = |e: SwfError| -> SwfError {
        match e {
            SwfError::MalformedTag { .. } => e,
            SwfError::ContainerCorrupt {
                byte_offset,
                detail,
            } => SwfError::MalformedTag {
                code,
                byte_offset,
                detail,
            },
            other => SwfError::MalformedTag {
                code,
                byte_offset: body_span.start,
                detail: other.to_string(),
            },
        }
    };

    let typed = match code {
        // Control & Metadata
        tag_code::END => TypedTag::End,
        tag_code::SHOW_FRAME => TypedTag::ShowFrame,
        tag_code::SET_BACKGROUND_COLOR => {
            TypedTag::SetBackgroundColor(reader.read_rgb().map_err(map_err)?)
        }
        tag_code::FRAME_LABEL => {
            let name = reader.read_c_string().map_err(map_err)?;
            let is_anchor = if !reader.is_eof() {
                reader.read_u8().map_err(map_err)? == 1
            } else {
                false
            };
            TypedTag::FrameLabel(FrameLabelTag { name, is_anchor })
        }
        tag_code::FILE_ATTRIBUTES => {
            let b = reader.read_bytes(4).map_err(map_err)?;
            TypedTag::FileAttributes(FileAttributesTag::from_bytes([b[0], b[1], b[2], b[3]]))
        }
        tag_code::METADATA => TypedTag::Metadata(reader.read_c_string().map_err(map_err)?),
        tag_code::SET_TAB_INDEX => {
            let depth = reader.read_u16().map_err(map_err)?;
            let tab_index = reader.read_u16().map_err(map_err)?;
            TypedTag::SetTabIndex(SetTabIndexTag { depth, tab_index })
        }
        tag_code::ENABLE_DEBUGGER => {
            TypedTag::EnableDebugger(reader.read_c_string().map_err(map_err)?)
        }
        tag_code::ENABLE_DEBUGGER2 => {
            let reserved = reader.read_u16().map_err(map_err)?;
            let password_md5 = reader.read_c_string().map_err(map_err)?;
            TypedTag::EnableDebugger2(EnableDebugger2Tag {
                reserved,
                password_md5,
            })
        }
        tag_code::SCRIPT_LIMITS => {
            let max_recursion_depth = reader.read_u16().map_err(map_err)?;
            let script_timeout_seconds = reader.read_u16().map_err(map_err)?;
            TypedTag::ScriptLimits(ScriptLimitsTag {
                max_recursion_depth,
                script_timeout_seconds,
            })
        }
        tag_code::PRODUCT_INFO => {
            let product_id = reader.read_u32().map_err(map_err)?;
            let edition = reader.read_u32().map_err(map_err)?;
            let major_version = reader.read_u8().map_err(map_err)?;
            let minor_version = reader.read_u8().map_err(map_err)?;
            let build_number = reader.read_u64().map_err(map_err)?;
            let compile_date = reader.read_u64().map_err(map_err)?;
            TypedTag::ProductInfo(ProductInfoTag {
                product_id,
                edition,
                major_version,
                minor_version,
                build_number,
                compile_date,
            })
        }
        tag_code::DEFINE_SCENE_AND_FRAME_LABEL_DATA => TypedTag::DefineSceneAndFrameLabelData(
            parse_define_scene_and_frame_label_data(&mut reader).map_err(map_err)?,
        ),

        // DisplayList
        tag_code::PLACE_OBJECT => {
            let character_id = CharacterId(reader.read_u16().map_err(map_err)?);
            let depth = reader.read_u16().map_err(map_err)?;
            let matrix = reader.read_matrix().map_err(map_err)?;
            let color_transform = if !reader.is_eof() {
                Some(reader.read_cxform(false).map_err(map_err)?)
            } else {
                None
            };
            TypedTag::PlaceObject(PlaceObjectTag {
                character_id,
                depth,
                matrix,
                color_transform,
            })
        }
        tag_code::REMOVE_OBJECT => {
            let character_id = CharacterId(reader.read_u16().map_err(map_err)?);
            let depth = reader.read_u16().map_err(map_err)?;
            TypedTag::RemoveObject(RemoveObjectTag {
                character_id,
                depth,
            })
        }
        tag_code::PLACE_OBJECT2 => {
            TypedTag::PlaceObject2(parse_place_object2(&mut reader, swf_version).map_err(map_err)?)
        }
        tag_code::REMOVE_OBJECT2 => {
            let depth = reader.read_u16().map_err(map_err)?;
            TypedTag::RemoveObject2(RemoveObject2Tag { depth })
        }
        tag_code::PLACE_OBJECT3 => {
            TypedTag::PlaceObject3(parse_place_object3(&mut reader, swf_version).map_err(map_err)?)
        }
        tag_code::PLACE_OBJECT4 => {
            let base = parse_place_object3(&mut reader, swf_version).map_err(map_err)?;
            let amf_data = if !reader.is_eof() {
                Some(PayloadSlice::from_span(reader.read_rest_span()))
            } else {
                None
            };
            TypedTag::PlaceObject4(PlaceObject4Tag { base, amf_data })
        }

        // Vector & Morphing
        tag_code::DEFINE_SHAPE
        | tag_code::DEFINE_SHAPE2
        | tag_code::DEFINE_SHAPE3
        | tag_code::DEFINE_SHAPE4 => {
            let version = match code {
                tag_code::DEFINE_SHAPE => ShapeVersion::V1,
                tag_code::DEFINE_SHAPE2 => ShapeVersion::V2,
                tag_code::DEFINE_SHAPE3 => ShapeVersion::V3,
                _ => ShapeVersion::V4,
            };
            TypedTag::DefineShape(parse_define_shape(&mut reader, version).map_err(map_err)?)
        }
        tag_code::DEFINE_MORPH_SHAPE | tag_code::DEFINE_MORPH_SHAPE2 => {
            let is_v2 = code == tag_code::DEFINE_MORPH_SHAPE2;
            TypedTag::DefineMorphShape(
                parse_define_morph_shape(&mut reader, is_v2).map_err(map_err)?,
            )
        }
        tag_code::DEFINE_SCALING_GRID => {
            let character_id = CharacterId(reader.read_u16().map_err(map_err)?);
            let splitter = reader.read_rect().map_err(map_err)?;
            TypedTag::DefineScalingGrid(DefineScalingGridTag {
                character_id,
                splitter,
            })
        }

        // Text & Font
        tag_code::DEFINE_TEXT | tag_code::DEFINE_TEXT2 => {
            let has_alpha = code == tag_code::DEFINE_TEXT2;
            TypedTag::DefineText(parse_define_text(&mut reader, has_alpha).map_err(map_err)?)
        }
        tag_code::DEFINE_EDIT_TEXT => {
            TypedTag::DefineEditText(parse_define_edit_text(&mut reader).map_err(map_err)?)
        }
        tag_code::DEFINE_FONT => {
            TypedTag::DefineFont(parse_define_font(&mut reader).map_err(map_err)?)
        }
        tag_code::DEFINE_FONT_INFO | tag_code::DEFINE_FONT_INFO2 => {
            let is_v2 = code == tag_code::DEFINE_FONT_INFO2;
            TypedTag::DefineFontInfo(parse_define_font_info(&mut reader, is_v2).map_err(map_err)?)
        }
        tag_code::DEFINE_FONT2 | tag_code::DEFINE_FONT3 => {
            let is_v3 = code == tag_code::DEFINE_FONT3;
            TypedTag::DefineFont2(parse_define_font2(&mut reader, is_v3).map_err(map_err)?)
        }
        tag_code::DEFINE_FONT_ALIGN_ZONES => {
            let font_id = CharacterId(reader.read_u16().map_err(map_err)?);
            let flags = reader.read_u8().map_err(map_err)?;
            let mut zones = Vec::new();
            while !reader.is_eof() {
                let num_zone_data = reader.read_u8().map_err(map_err)? as usize;
                let mut zone_data = Vec::with_capacity(num_zone_data);
                for _ in 0..num_zone_data {
                    let coord = reader.read_u16().map_err(map_err)?;
                    let range = reader.read_u16().map_err(map_err)?;
                    zone_data.push((coord, range));
                }
                let zone_mask = reader.read_u8().map_err(map_err)?;
                zones.push(FontZoneRecord {
                    zone_data,
                    zone_mask,
                });
            }
            TypedTag::DefineFontAlignZones(DefineFontAlignZonesTag {
                font_id,
                flags,
                zones,
            })
        }
        tag_code::CSM_TEXT_SETTINGS => {
            let text_id = CharacterId(reader.read_u16().map_err(map_err)?);
            let flags = reader.read_u8().map_err(map_err)?;
            let thickness_bits = reader.read_u32().map_err(map_err)?;
            let sharpness_bits = reader.read_u32().map_err(map_err)?;
            let reserved = reader.read_u8().map_err(map_err)?;
            TypedTag::CsmTextSettings(CsmTextSettingsTag {
                text_id,
                flags,
                thickness_bits,
                sharpness_bits,
                reserved,
            })
        }
        tag_code::DEFINE_FONT_NAME => {
            let font_id = CharacterId(reader.read_u16().map_err(map_err)?);
            let font_name = reader.read_c_string().map_err(map_err)?;
            let font_copyright = reader.read_c_string().map_err(map_err)?;
            TypedTag::DefineFontName(DefineFontNameTag {
                font_id,
                font_name,
                font_copyright,
            })
        }

        // Interactive & Components
        tag_code::DEFINE_SPRITE => {
            let id = CharacterId(reader.read_u16().map_err(map_err)?);
            let frame_count = reader.read_u16().map_err(map_err)?;
            let sub_start = body_span.start as usize + 4;
            let sub_end = body_span.end as usize;
            let parsed_sub = parse_tag_stream(full_raw, sub_start, sub_end, swf_version)?;
            TypedTag::DefineSprite(DefineSpriteTag {
                id,
                frame_count,
                sub_tags: parsed_sub.tags,
                sub_tags_dirty: false,
                trailing_bytes: parsed_sub.trailing_bytes,
            })
        }
        tag_code::DEFINE_BUTTON => {
            TypedTag::DefineButton(parse_define_button(&mut reader).map_err(map_err)?)
        }
        tag_code::DEFINE_BUTTON2 => {
            TypedTag::DefineButton2(parse_define_button2(&mut reader).map_err(map_err)?)
        }
        tag_code::DEFINE_BUTTON_CXFORM => {
            let button_id = CharacterId(reader.read_u16().map_err(map_err)?);
            let mut color_transforms = Vec::new();
            while !reader.is_eof() {
                color_transforms.push(reader.read_cxform(false).map_err(map_err)?);
            }
            TypedTag::DefineButtonCxform(DefineButtonCxformTag {
                button_id,
                color_transforms,
            })
        }
        tag_code::DEFINE_BUTTON_SOUND => {
            TypedTag::DefineButtonSound(parse_define_button_sound(&mut reader).map_err(map_err)?)
        }

        // Asset Linking & Bitmaps
        tag_code::EXPORT_ASSETS => {
            let count = reader.read_u16().map_err(map_err)? as usize;
            let mut exports = Vec::with_capacity(count);
            for _ in 0..count {
                let id = CharacterId(reader.read_u16().map_err(map_err)?);
                let name = reader.read_c_string().map_err(map_err)?;
                exports.push(AssetExport { id, name });
            }
            TypedTag::ExportAssets(ExportAssetsTag { exports })
        }
        tag_code::IMPORT_ASSETS | tag_code::IMPORT_ASSETS2 => {
            let is_v2 = code == tag_code::IMPORT_ASSETS2;
            let url = reader.read_c_string().map_err(map_err)?;
            let v2_reserved = if is_v2 {
                let r1 = reader.read_u8().map_err(map_err)?;
                let r2 = reader.read_u8().map_err(map_err)?;
                Some((r1, r2))
            } else {
                None
            };
            let count = reader.read_u16().map_err(map_err)? as usize;
            let mut imports = Vec::with_capacity(count);
            for _ in 0..count {
                let id = CharacterId(reader.read_u16().map_err(map_err)?);
                let name = reader.read_c_string().map_err(map_err)?;
                imports.push(AssetExport { id, name });
            }
            TypedTag::ImportAssets(ImportAssetsTag {
                is_v2,
                url,
                v2_reserved,
                imports,
            })
        }
        tag_code::SYMBOL_CLASS => {
            let count = reader.read_u16().map_err(map_err)? as usize;
            let mut symbols = Vec::with_capacity(count);
            for _ in 0..count {
                let id = CharacterId(reader.read_u16().map_err(map_err)?);
                let name = reader.read_c_string().map_err(map_err)?;
                symbols.push(AssetExport { id, name });
            }
            TypedTag::SymbolClass(SymbolClassTag { symbols })
        }
        tag_code::DEFINE_BINARY_DATA => {
            let id = CharacterId(reader.read_u16().map_err(map_err)?);
            let reserved = reader.read_u32().map_err(map_err)?;
            let data = PayloadSlice::from_span(reader.read_rest_span());
            TypedTag::DefineBinaryData(DefineBinaryDataTag { id, reserved, data })
        }
        tag_code::JPEG_TABLES => TypedTag::JpegTables(PayloadSlice::from_span(body_span)),
        tag_code::DEFINE_BITS => {
            let id = CharacterId(reader.read_u16().map_err(map_err)?);
            let jpeg_data = PayloadSlice::from_span(reader.read_rest_span());
            TypedTag::DefineBits(DefineBitsTag { id, jpeg_data })
        }
        tag_code::DEFINE_BITS_JPEG2 => {
            let id = CharacterId(reader.read_u16().map_err(map_err)?);
            let image_data = PayloadSlice::from_span(reader.read_rest_span());
            TypedTag::DefineBitsJpeg2(DefineBitsJpeg2Tag { id, image_data })
        }
        tag_code::DEFINE_BITS_JPEG3 => {
            let id = CharacterId(reader.read_u16().map_err(map_err)?);
            let alpha_offset = reader.read_u32().map_err(map_err)? as usize;
            let image_data = PayloadSlice::from_span(reader.read_span(alpha_offset).map_err(map_err)?);
            let bitmap_alpha_data = PayloadSlice::from_span(reader.read_rest_span());
            TypedTag::DefineBitsJpeg3(DefineBitsJpeg3Tag {
                id,
                image_data,
                bitmap_alpha_data,
            })
        }
        tag_code::DEFINE_BITS_JPEG4 => {
            let id = CharacterId(reader.read_u16().map_err(map_err)?);
            let alpha_offset = reader.read_u32().map_err(map_err)? as usize;
            let deblock_param = reader.read_u16().map_err(map_err)?;
            let image_data = PayloadSlice::from_span(reader.read_span(alpha_offset).map_err(map_err)?);
            let bitmap_alpha_data = PayloadSlice::from_span(reader.read_rest_span());
            TypedTag::DefineBitsJpeg4(DefineBitsJpeg4Tag {
                id,
                deblock_param,
                image_data,
                bitmap_alpha_data,
            })
        }
        tag_code::DEFINE_BITS_LOSSLESS | tag_code::DEFINE_BITS_LOSSLESS2 => {
            let has_alpha = code == tag_code::DEFINE_BITS_LOSSLESS2;
            let id = CharacterId(reader.read_u16().map_err(map_err)?);
            let bitmap_format = reader.read_u8().map_err(map_err)?;
            let width = reader.read_u16().map_err(map_err)?;
            let height = reader.read_u16().map_err(map_err)?;
            let bitmap_color_table_size = if bitmap_format == 3 {
                Some(reader.read_u8().map_err(map_err)?)
            } else {
                None
            };
            let zlib_bitmap_data = PayloadSlice::from_span(reader.read_rest_span());
            TypedTag::DefineBitsLossless(DefineBitsLosslessTag {
                has_alpha,
                id,
                bitmap_format,
                width,
                height,
                bitmap_color_table_size,
                zlib_bitmap_data,
            })
        }

        // Dual-VM Scripts
        tag_code::DO_ACTION => TypedTag::DoAction(PayloadSlice::from_span(body_span)),
        tag_code::DO_INIT_ACTION => {
            let sprite_id = CharacterId(reader.read_u16().map_err(map_err)?);
            let actions = PayloadSlice::from_span(reader.read_rest_span());
            TypedTag::DoInitAction(DoInitActionTag { sprite_id, actions })
        }
        tag_code::DO_ABC => TypedTag::DoAbc(PayloadSlice::from_span(body_span)),
        tag_code::DO_ABC2 => {
            let flags = reader.read_u32().map_err(map_err)?;
            let name = reader.read_c_string().map_err(map_err)?;
            let abc_data = PayloadSlice::from_span(reader.read_rest_span());
            TypedTag::DoAbc2(DoAbc2Tag {
                flags,
                name,
                abc_data,
            })
        }

        // Tier-2 & Unknown / Private Obfuscation Tags (e.g. Tag 253, Tag 255)
        _ => {
            let (defined_id, referenced_ids) = extract_opaque_dependencies(code, body);
            return Ok(TagPayload::Opaque {
                span: body_span,
                owned: None,
                defined_id,
                referenced_ids,
            });
        }
    };

    Ok(TagPayload::Parsed(std::sync::Arc::new(typed)))
}

fn parse_place_object2(
    reader: &mut BitReader<'_>,
    swf_version: u8,
) -> Result<PlaceObject2Tag, SwfError> {
    let flags = reader.read_u8()?;
    let depth = reader.read_u16()?;
    let character_id = if (flags & 0x02) != 0 {
        Some(CharacterId(reader.read_u16()?))
    } else {
        None
    };
    let matrix = if (flags & 0x04) != 0 {
        Some(reader.read_matrix()?)
    } else {
        None
    };
    let color_transform = if (flags & 0x08) != 0 {
        Some(reader.read_cxform(true)?)
    } else {
        None
    };
    let ratio = if (flags & 0x10) != 0 {
        Some(reader.read_u16()?)
    } else {
        None
    };
    let name = if (flags & 0x20) != 0 {
        Some(reader.read_c_string()?)
    } else {
        None
    };
    let clip_depth = if (flags & 0x40) != 0 {
        Some(reader.read_u16()?)
    } else {
        None
    };
    let clip_actions = if (flags & 0x80) != 0 {
        Some(parse_clip_actions(reader, swf_version)?)
    } else {
        None
    };
    Ok(PlaceObject2Tag {
        is_move: (flags & 0x01) != 0,
        depth,
        character_id,
        matrix,
        color_transform,
        ratio,
        name,
        clip_depth,
        clip_actions,
    })
}

fn parse_place_object3(
    reader: &mut BitReader<'_>,
    swf_version: u8,
) -> Result<PlaceObject3Tag, SwfError> {
    let flags1 = reader.read_u8()?;
    let flags2 = reader.read_u8()?;
    let depth = reader.read_u16()?;

    let has_class_name_flag = (flags2 & 0x08) != 0;
    let has_image = (flags2 & 0x10) != 0;
    let has_character = (flags1 & 0x02) != 0;

    // Real-world Flash Player rule (contradicting Adobe SWF v19 PDF erratum):
    // ClassName is present iff PlaceFlagHasClassName is set, OR (PlaceFlagHasImage && !PlaceFlagHasCharacter).
    let class_name = if has_class_name_flag || (has_image && !has_character) {
        Some(reader.read_c_string()?)
    } else {
        None
    };
    let character_id = if has_character {
        Some(CharacterId(reader.read_u16()?))
    } else {
        None
    };
    let matrix = if (flags1 & 0x04) != 0 {
        Some(reader.read_matrix()?)
    } else {
        None
    };
    let color_transform = if (flags1 & 0x08) != 0 {
        Some(reader.read_cxform(true)?)
    } else {
        None
    };
    let ratio = if (flags1 & 0x10) != 0 {
        Some(reader.read_u16()?)
    } else {
        None
    };
    let name = if (flags1 & 0x20) != 0 {
        Some(reader.read_c_string()?)
    } else {
        None
    };
    let clip_depth = if (flags1 & 0x40) != 0 {
        Some(reader.read_u16()?)
    } else {
        None
    };
    let surface_filter_list = if (flags2 & 0x01) != 0 {
        Some(parse_filter_list(reader)?)
    } else {
        None
    };
    let blend_mode = if (flags2 & 0x02) != 0 {
        Some(BlendMode::from_u8_lossless(reader.read_u8()?))
    } else {
        None
    };
    let bitmap_cache = if (flags2 & 0x04) != 0 {
        Some(reader.read_u8()?)
    } else {
        None
    };
    let visible = if (flags2 & 0x20) != 0 {
        Some(reader.read_u8()?)
    } else {
        None
    };
    let background_color = if (flags2 & 0x40) != 0 {
        Some(reader.read_rgba()?)
    } else {
        None
    };
    let clip_actions = if (flags1 & 0x80) != 0 {
        Some(parse_clip_actions(reader, swf_version)?)
    } else {
        None
    };

    Ok(PlaceObject3Tag {
        is_move: (flags1 & 0x01) != 0,
        depth,
        has_image,
        has_class_name_flag,
        reserved_flags2_hi: flags2 & 0x80,
        class_name,
        character_id,
        matrix,
        color_transform,
        ratio,
        name,
        clip_depth,
        surface_filter_list,
        blend_mode,
        bitmap_cache,
        visible,
        background_color,
        clip_actions,
    })
}

fn read_clip_event_flags(reader: &mut BitReader<'_>, swf_version: u8) -> Result<u32, SwfError> {
    if swf_version >= 6 {
        reader.read_u32()
    } else {
        Ok(u32::from(reader.read_u16()?))
    }
}

fn parse_clip_actions(
    reader: &mut BitReader<'_>,
    swf_version: u8,
) -> Result<ClipActions, SwfError> {
    let reserved = reader.read_u16()?;
    let all_event_flags = read_clip_event_flags(reader, swf_version)?;
    let mut records = Vec::new();
    loop {
        let event_flags = read_clip_event_flags(reader, swf_version)?;
        if event_flags == 0 {
            break;
        }
        let record_size = reader.read_u32()? as usize;
        let has_key_press = swf_version >= 6 && (event_flags & CLIP_EVENT_KEY_PRESS) != 0;
        let (key_code, action_len) = if has_key_press {
            if record_size == 0 {
                return Err(SwfError::ContainerCorrupt {
                    byte_offset: reader.abs_pos(),
                    detail: "ClipActionRecord with ClipEventKeyPress has zero length".to_owned(),
                });
            }
            (Some(reader.read_u8()?), record_size - 1)
        } else {
            (None, record_size)
        };
        let action_bytes = PayloadSlice::from_span(reader.read_span(action_len)?);
        records.push(ClipActionRecord {
            event_flags,
            key_code,
            action_bytes,
        });
    }
    Ok(ClipActions {
        reserved,
        all_event_flags,
        records,
    })
}

fn parse_filter_list(reader: &mut BitReader<'_>) -> Result<Vec<SwfFilter>, SwfError> {
    let count = reader.read_u8()? as usize;
    let mut filters = Vec::with_capacity(count);
    for _ in 0..count {
        let filter_id = reader.read_u8()?;
        let filter = match filter_id {
            0 => SwfFilter::DropShadow {
                color: reader.read_rgba()?,
                blur_x: Fixed16::from_raw(reader.read_i32()?),
                blur_y: Fixed16::from_raw(reader.read_i32()?),
                angle: Fixed16::from_raw(reader.read_i32()?),
                distance: Fixed16::from_raw(reader.read_i32()?),
                strength: Fixed8::from_raw(reader.read_i16()?),
                flags: reader.read_u8()?,
            },
            1 => SwfFilter::Blur {
                blur_x: Fixed16::from_raw(reader.read_i32()?),
                blur_y: Fixed16::from_raw(reader.read_i32()?),
                flags: reader.read_u8()?,
            },
            2 => SwfFilter::Glow {
                color: reader.read_rgba()?,
                blur_x: Fixed16::from_raw(reader.read_i32()?),
                blur_y: Fixed16::from_raw(reader.read_i32()?),
                strength: Fixed8::from_raw(reader.read_i16()?),
                flags: reader.read_u8()?,
            },
            3 => SwfFilter::Bevel {
                shadow_color: reader.read_rgba()?,
                highlight_color: reader.read_rgba()?,
                blur_x: Fixed16::from_raw(reader.read_i32()?),
                blur_y: Fixed16::from_raw(reader.read_i32()?),
                angle: Fixed16::from_raw(reader.read_i32()?),
                distance: Fixed16::from_raw(reader.read_i32()?),
                strength: Fixed8::from_raw(reader.read_i16()?),
                flags: reader.read_u8()?,
            },
            4 | 7 => {
                let num_colors = reader.read_u8()? as usize;
                let mut colors = Vec::with_capacity(num_colors);
                for _ in 0..num_colors {
                    colors.push(reader.read_rgba()?);
                }
                let ratios = reader.read_bytes(num_colors)?.to_vec();
                let blur_x = Fixed16::from_raw(reader.read_i32()?);
                let blur_y = Fixed16::from_raw(reader.read_i32()?);
                let angle = Fixed16::from_raw(reader.read_i32()?);
                let distance = Fixed16::from_raw(reader.read_i32()?);
                let strength = Fixed8::from_raw(reader.read_i16()?);
                let flags = reader.read_u8()?;
                if filter_id == 4 {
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
                } else {
                    SwfFilter::GradientBevel {
                        colors,
                        ratios,
                        blur_x,
                        blur_y,
                        angle,
                        distance,
                        strength,
                        flags,
                    }
                }
            }
            5 => {
                let matrix_x = reader.read_u8()?;
                let matrix_y = reader.read_u8()?;
                let divisor_bits = reader.read_u32()?;
                let bias_bits = reader.read_u32()?;
                let cell_count = usize::from(matrix_x) * usize::from(matrix_y);
                let mut matrix_bits = Vec::with_capacity(cell_count);
                for _ in 0..cell_count {
                    matrix_bits.push(reader.read_u32()?);
                }
                let default_color = reader.read_rgba()?;
                let flags = reader.read_u8()?;
                SwfFilter::Convolution {
                    matrix_x,
                    matrix_y,
                    divisor_bits,
                    bias_bits,
                    matrix_bits,
                    default_color,
                    flags,
                }
            }
            6 => {
                let mut matrix_bits = [0u32; 20];
                for slot in &mut matrix_bits {
                    *slot = reader.read_u32()?;
                }
                SwfFilter::ColorMatrix { matrix_bits }
            }
            other => {
                return Err(SwfError::ContainerCorrupt {
                    byte_offset: reader.abs_pos(),
                    detail: format!("unknown SWF filter ID {other}"),
                });
            }
        };
        filters.push(filter);
    }
    Ok(filters)
}

fn parse_define_shape(
    reader: &mut BitReader<'_>,
    version: ShapeVersion,
) -> Result<DefineShapeTag, SwfError> {
    let id = CharacterId(reader.read_u16()?);
    let shape_bounds = reader.read_rect()?;
    let (edge_bounds, shape4_flags) = if version == ShapeVersion::V4 {
        (Some(reader.read_rect()?), Some(reader.read_u8()?))
    } else {
        (None, None)
    };

    let mut scanner = reader.clone();
    let initial_bitmap_refs = scan_shape_initial_bitmap_refs(&mut scanner, version.version_num());
    let shape_with_style = PayloadSlice::from_span(reader.read_rest_span());

    Ok(DefineShapeTag {
        version,
        id,
        shape_bounds,
        edge_bounds,
        shape4_flags,
        shape_with_style,
        initial_bitmap_refs,
    })
}

fn push_unique_bitmap_ref(refs: &mut Vec<CharacterId>, raw_id: u16) {
    let bid = CharacterId(raw_id);
    if !bid.is_stage() && bid != CharacterId::INVALID_BITMAP_SENTINEL && !refs.contains(&bid) {
        refs.push(bid);
    }
}

fn scan_single_fill_style(
    reader: &mut BitReader<'_>,
    shape_ver: u8,
    refs: &mut Vec<CharacterId>,
) -> bool {
    let Ok(fill_type) = reader.read_u8() else {
        return false;
    };
    match fill_type {
        0x00 => reader
            .skip_bytes(if shape_ver >= 3 { 4 } else { 3 })
            .is_ok(),
        0x10 | 0x12 | 0x13 => {
            if reader.read_matrix().is_err() {
                return false;
            }
            let Ok(grad_header) = reader.read_u8() else {
                return false;
            };
            let num_grads = usize::from(grad_header & 0x0F);
            let rec_size = if shape_ver >= 3 { 5 } else { 4 };
            if reader.skip_bytes(num_grads * rec_size).is_err() {
                return false;
            }
            if fill_type == 0x13 && reader.skip_bytes(2).is_err() {
                return false;
            }
            true
        }
        0x40..=0x43 => {
            let Ok(raw_id) = reader.read_u16() else {
                return false;
            };
            push_unique_bitmap_ref(refs, raw_id);
            reader.read_matrix().is_ok()
        }
        _ => false,
    }
}

fn scan_fill_style_array(
    reader: &mut BitReader<'_>,
    shape_ver: u8,
    refs: &mut Vec<CharacterId>,
) -> bool {
    reader.align_byte();
    let Ok(first_count) = reader.read_u8() else {
        return false;
    };
    let count = if first_count == 0xFF && shape_ver >= 2 {
        match reader.read_u16() {
            Ok(ext) => usize::from(ext),
            Err(_) => return false,
        }
    } else {
        usize::from(first_count)
    };
    for _ in 0..count {
        if !scan_single_fill_style(reader, shape_ver, refs) {
            return false;
        }
    }
    true
}

fn scan_line_style_array(
    reader: &mut BitReader<'_>,
    shape_ver: u8,
    refs: &mut Vec<CharacterId>,
) -> bool {
    reader.align_byte();
    let Ok(first_count) = reader.read_u8() else {
        return false;
    };
    let count = if first_count == 0xFF && shape_ver >= 2 {
        match reader.read_u16() {
            Ok(ext) => usize::from(ext),
            Err(_) => return false,
        }
    } else {
        usize::from(first_count)
    };
    for _ in 0..count {
        if shape_ver < 4 {
            let entry_len = 2 + if shape_ver >= 3 { 4 } else { 3 };
            if reader.skip_bytes(entry_len).is_err() {
                return false;
            }
        } else {
            // LINESTYLE2 (DefineShape4): width(u16) + 16-bit MSB-first flags
            if reader.skip_bytes(2).is_err() {
                return false;
            }
            let Ok(_start_cap) = reader.read_ub(2) else {
                return false;
            };
            let Ok(join_style) = reader.read_ub(2) else {
                return false;
            };
            let Ok(has_fill_flag) = reader.read_bit() else {
                return false;
            };
            // no_hscale(1) + no_vscale(1) + pixel_hinting(1) + reserved(5) + no_close(1) + end_cap(2) = 11 bits
            if reader.read_ub(11).is_err() {
                return false;
            }
            if join_style == 2 && reader.skip_bytes(2).is_err() {
                return false;
            }
            if has_fill_flag {
                if !scan_single_fill_style(reader, shape_ver, refs) {
                    return false;
                }
            } else if reader.skip_bytes(4).is_err() {
                return false;
            }
        }
    }
    true
}

fn skip_bits_exact(reader: &mut BitReader<'_>, mut bits: u32) -> bool {
    while bits > 0 {
        let take = bits.min(32) as u8;
        if reader.read_ub(take).is_err() {
            return false;
        }
        bits -= u32::from(take);
    }
    true
}

/// Scans the full `SHAPEWITHSTYLE` stream (initial `FILLSTYLEARRAY`, initial `LINESTYLEARRAY`
/// including `DefineShape4` `LINESTYLE2` fill strokes, and all mid-stream `StateNewStyles`
/// records in `DefineShape2/3/4`) to collect every referenced bitmap `CharacterId`.
fn scan_shape_initial_bitmap_refs(reader: &mut BitReader<'_>, shape_ver: u8) -> Vec<CharacterId> {
    let mut refs = Vec::new();
    if !scan_fill_style_array(reader, shape_ver, &mut refs) {
        return refs;
    }
    if !scan_line_style_array(reader, shape_ver, &mut refs) {
        return refs;
    }
    reader.align_byte();
    let Ok(nb_byte) = reader.read_u8() else {
        return refs;
    };
    let mut num_fill_bits = nb_byte >> 4;
    let mut num_line_bits = nb_byte & 0x0F;

    loop {
        if reader.is_eof() {
            break;
        }
        let Ok(is_edge) = reader.read_bit() else {
            break;
        };
        if !is_edge {
            let Ok(flags) = reader.read_ub(5) else {
                break;
            };
            let flags = flags as u8;
            if flags == 0 {
                break;
            }
            if (flags & 0x01) != 0 {
                let Ok(move_bits) = reader.read_ub(5) else {
                    break;
                };
                if !skip_bits_exact(reader, move_bits * 2) {
                    break;
                }
            }
            if (flags & 0x02) != 0 && !skip_bits_exact(reader, u32::from(num_fill_bits)) {
                break;
            }
            if (flags & 0x04) != 0 && !skip_bits_exact(reader, u32::from(num_fill_bits)) {
                break;
            }
            if (flags & 0x08) != 0 && !skip_bits_exact(reader, u32::from(num_line_bits)) {
                break;
            }
            if (flags & 0x10) != 0 && shape_ver >= 2 {
                if !scan_fill_style_array(reader, shape_ver, &mut refs) {
                    break;
                }
                if !scan_line_style_array(reader, shape_ver, &mut refs) {
                    break;
                }
                reader.align_byte();
                let Ok(next_nb) = reader.read_u8() else {
                    break;
                };
                num_fill_bits = next_nb >> 4;
                num_line_bits = next_nb & 0x0F;
            }
        } else {
            let Ok(is_straight) = reader.read_bit() else {
                break;
            };
            let Ok(nbits_raw) = reader.read_ub(4) else {
                break;
            };
            let nbits = nbits_raw + 2;
            if is_straight {
                let Ok(general) = reader.read_bit() else {
                    break;
                };
                if general {
                    if !skip_bits_exact(reader, nbits * 2) {
                        break;
                    }
                } else {
                    if reader.read_bit().is_err() || !skip_bits_exact(reader, nbits) {
                        break;
                    }
                }
            } else if !skip_bits_exact(reader, nbits * 4) {
                break;
            }
        }
    }
    refs
}

fn parse_define_morph_shape(
    reader: &mut BitReader<'_>,
    is_v2: bool,
) -> Result<DefineMorphShapeTag, SwfError> {
    let id = CharacterId(reader.read_u16()?);
    let start_bounds = reader.read_rect()?;
    let end_bounds = reader.read_rect()?;
    let (start_edge_bounds, end_edge_bounds, morph2_flags) = if is_v2 {
        (
            Some(reader.read_rect()?),
            Some(reader.read_rect()?),
            Some(reader.read_u8()?),
        )
    } else {
        (None, None, None)
    };
    let end_edges_offset = reader.read_u32()?;

    let mut scanner = reader.clone();
    let initial_bitmap_refs = scan_morph_initial_bitmap_refs(&mut scanner, is_v2);
    let morph_data = PayloadSlice::from_span(reader.read_rest_span());

    Ok(DefineMorphShapeTag {
        is_v2,
        id,
        start_bounds,
        end_bounds,
        start_edge_bounds,
        end_edge_bounds,
        morph2_flags,
        end_edges_offset,
        morph_data,
        initial_bitmap_refs,
    })
}

fn scan_single_morph_fill_style(
    reader: &mut BitReader<'_>,
    refs: &mut Vec<CharacterId>,
) -> bool {
    let Ok(fill_type) = reader.read_u8() else {
        return false;
    };
    match fill_type {
        0x00 => reader.skip_bytes(8).is_ok(),
        0x10 | 0x12 | 0x13 => {
            if reader.read_matrix().is_err() || reader.read_matrix().is_err() {
                return false;
            }
            let Ok(num_grads) = reader.read_u8() else {
                return false;
            };
            if reader.skip_bytes(usize::from(num_grads) * 10).is_err() {
                return false;
            }
            if fill_type == 0x13 && reader.skip_bytes(4).is_err() {
                return false;
            }
            true
        }
        0x40..=0x43 => {
            let Ok(raw_id) = reader.read_u16() else {
                return false;
            };
            push_unique_bitmap_ref(refs, raw_id);
            reader.read_matrix().is_ok() && reader.read_matrix().is_ok()
        }
        _ => false,
    }
}

fn scan_morph_initial_bitmap_refs(reader: &mut BitReader<'_>, is_v2: bool) -> Vec<CharacterId> {
    let mut refs = Vec::new();
    let Ok(first_count) = reader.read_u8() else {
        return refs;
    };
    let count = if first_count == 0xFF {
        match reader.read_u16() {
            Ok(ext) => usize::from(ext),
            Err(_) => return refs,
        }
    } else {
        usize::from(first_count)
    };

    for _ in 0..count {
        if !scan_single_morph_fill_style(reader, &mut refs) {
            return refs;
        }
    }

    // Also scan MORPHLINESTYLEARRAY (for DefineMorphShape2 MORPHLINESTYLE2 HasFillFlag bitmaps)
    reader.align_byte();
    let Ok(line_first) = reader.read_u8() else {
        return refs;
    };
    let line_count = if line_first == 0xFF {
        match reader.read_u16() {
            Ok(ext) => usize::from(ext),
            Err(_) => return refs,
        }
    } else {
        usize::from(line_first)
    };
    for _ in 0..line_count {
        if !is_v2 {
            if reader.skip_bytes(12).is_err() {
                break;
            }
        } else {
            // start_width(u16) + end_width(u16)
            if reader.skip_bytes(4).is_err() {
                break;
            }
            let Ok(_start_cap) = reader.read_ub(2) else {
                break;
            };
            let Ok(join_style) = reader.read_ub(2) else {
                break;
            };
            let Ok(has_fill_flag) = reader.read_bit() else {
                break;
            };
            if reader.read_ub(11).is_err() {
                break;
            }
            if join_style == 2 && reader.skip_bytes(2).is_err() {
                break;
            }
            if has_fill_flag {
                if !scan_single_morph_fill_style(reader, &mut refs) {
                    break;
                }
            } else if reader.skip_bytes(8).is_err() {
                break;
            }
        }
    }
    refs
}

fn parse_define_text(
    reader: &mut BitReader<'_>,
    has_alpha: bool,
) -> Result<DefineTextTag, SwfError> {
    let id = CharacterId(reader.read_u16()?);
    let bounds = reader.read_rect()?;
    let matrix = reader.read_matrix()?;
    let glyph_bits = reader.read_u8()?;
    let advance_bits = reader.read_u8()?;

    let mut records = Vec::new();
    loop {
        let flags = reader.read_u8()?;
        if flags == 0 {
            break;
        }
        let raw_flags_hi = flags & 0xF0;
        let has_font = (flags & 0x08) != 0;
        let has_color = (flags & 0x04) != 0;
        let has_y_offset = (flags & 0x02) != 0;
        let has_x_offset = (flags & 0x01) != 0;

        let font_id = if has_font {
            Some(CharacterId(reader.read_u16()?))
        } else {
            None
        };
        let color = if has_color {
            if has_alpha {
                Some(reader.read_rgba()?)
            } else {
                Some(reader.read_rgb()?.with_alpha(255))
            }
        } else {
            None
        };
        let x_offset = if has_x_offset {
            Some(reader.read_i16()?)
        } else {
            None
        };
        let y_offset = if has_y_offset {
            Some(reader.read_i16()?)
        } else {
            None
        };
        let text_height = if has_font {
            Some(reader.read_u16()?)
        } else {
            None
        };
        let glyph_count = reader.read_u8()? as usize;
        let mut glyphs = Vec::with_capacity(glyph_count);
        for _ in 0..glyph_count {
            let glyph_index = reader.read_ub(glyph_bits)?;
            let glyph_advance = reader.read_sb(advance_bits)?;
            glyphs.push(GlyphEntry {
                glyph_index,
                glyph_advance,
            });
        }
        reader.align_byte();
        records.push(TextRecord {
            raw_flags_hi,
            font_id,
            color,
            x_offset,
            y_offset,
            text_height,
            glyphs,
        });
    }

    Ok(DefineTextTag {
        has_alpha,
        id,
        bounds,
        matrix,
        glyph_bits,
        advance_bits,
        records,
    })
}

fn parse_define_edit_text(reader: &mut BitReader<'_>) -> Result<DefineEditTextTag, SwfError> {
    let id = CharacterId(reader.read_u16()?);
    let bounds = reader.read_rect()?;
    let flags1 = reader.read_u8()?;
    let flags2 = reader.read_u8()?;

    let has_text = (flags1 & 0x80) != 0;
    let word_wrap = (flags1 & 0x40) != 0;
    let multiline = (flags1 & 0x20) != 0;
    let password = (flags1 & 0x10) != 0;
    let read_only = (flags1 & 0x08) != 0;
    let has_text_color = (flags1 & 0x04) != 0;
    let has_max_length = (flags1 & 0x02) != 0;
    let has_font = (flags1 & 0x01) != 0;

    let has_font_class = (flags2 & 0x80) != 0;
    let auto_size = (flags2 & 0x40) != 0;
    let has_layout = (flags2 & 0x20) != 0;
    let no_select = (flags2 & 0x10) != 0;
    let border = (flags2 & 0x08) != 0;
    let was_static = (flags2 & 0x04) != 0;
    let html = (flags2 & 0x02) != 0;
    let use_outlines = (flags2 & 0x01) != 0;

    let font_id = if has_font {
        Some(CharacterId(reader.read_u16()?))
    } else {
        None
    };
    let font_class = if has_font_class {
        Some(reader.read_c_string()?)
    } else {
        None
    };
    let font_height = if has_font || has_font_class {
        Some(reader.read_u16()?)
    } else {
        None
    };
    let text_color = if has_text_color {
        Some(reader.read_rgba()?)
    } else {
        None
    };
    let max_length = if has_max_length {
        Some(reader.read_u16()?)
    } else {
        None
    };
    let layout = if has_layout {
        Some(EditTextLayout {
            align: reader.read_u8()?,
            left_margin: reader.read_u16()?,
            right_margin: reader.read_u16()?,
            indent: reader.read_u16()?,
            leading: reader.read_i16()?,
        })
    } else {
        None
    };
    let variable_name = reader.read_c_string()?;
    let initial_text = if has_text {
        Some(reader.read_c_string()?)
    } else {
        None
    };

    Ok(DefineEditTextTag {
        id,
        bounds,
        word_wrap,
        multiline,
        password,
        read_only,
        auto_size,
        no_select,
        border,
        was_static,
        html,
        use_outlines,
        font_id,
        font_class,
        font_height,
        text_color,
        max_length,
        layout,
        variable_name,
        initial_text,
    })
}

fn parse_define_font(reader: &mut BitReader<'_>) -> Result<DefineFontTag, SwfError> {
    let id = CharacterId(reader.read_u16()?);
    if reader.is_eof() {
        return Ok(DefineFontTag {
            id,
            offset_table: Vec::new(),
            glyph_shapes_data: PayloadSlice::from_span(reader.read_rest_span()),
        });
    }
    let first_offset = reader.read_u16()?;
    let num_glyphs = usize::from(first_offset / 2);
    let mut offset_table = Vec::with_capacity(num_glyphs);
    if num_glyphs > 0 {
        offset_table.push(first_offset);
        for _ in 1..num_glyphs {
            offset_table.push(reader.read_u16()?);
        }
    }
    let glyph_shapes_data = PayloadSlice::from_span(reader.read_rest_span());
    Ok(DefineFontTag {
        id,
        offset_table,
        glyph_shapes_data,
    })
}

fn parse_define_font_info(
    reader: &mut BitReader<'_>,
    is_v2: bool,
) -> Result<DefineFontInfoTag, SwfError> {
    let font_id = CharacterId(reader.read_u16()?);
    let font_name_bytes = reader.read_len_prefixed_bytes()?;
    let flags = reader.read_u8()?;
    let language_code = if is_v2 { Some(reader.read_u8()?) } else { None };
    let wide_codes = (flags & 0x01) != 0 || is_v2;
    let mut code_table = Vec::new();
    while !reader.is_eof() {
        if wide_codes {
            code_table.push(reader.read_u16()?);
        } else {
            code_table.push(u16::from(reader.read_u8()?));
        }
    }
    Ok(DefineFontInfoTag {
        is_v2,
        font_id,
        font_name_bytes,
        flags,
        language_code,
        code_table,
    })
}

fn parse_define_font2(
    reader: &mut BitReader<'_>,
    is_v3: bool,
) -> Result<DefineFont2Tag, SwfError> {
    let id = CharacterId(reader.read_u16()?);
    let flags = reader.read_u8()?;
    let language_code = reader.read_u8()?;
    let font_name_bytes = reader.read_len_prefixed_bytes()?;
    let num_glyphs = reader.read_u16()?;

    let has_layout_flag = (flags & 0x80) != 0;
    let wide_offsets = (flags & 0x08) != 0;
    let wide_codes = (flags & 0x04) != 0 || is_v3;

    if num_glyphs == 0 {
        let empty_shapes = PayloadSlice::from_span(ByteSpan::new(
            reader.abs_pos(),
            reader.abs_pos(),
        ));
        if reader.is_eof() {
            return Ok(DefineFont2Tag {
                is_v3,
                id,
                flags,
                language_code,
                font_name_bytes,
                num_glyphs,
                has_empty_code_table_offset: false,
                offset_table: Vec::new(),
                code_table_offset: 0,
                glyph_shapes_data: empty_shapes,
                code_table: Vec::new(),
                layout: None,
            });
        }
        let cto_size = if wide_offsets { 4usize } else { 2usize };
        let tbl_start = reader.pos();
        // When FontFlagsHasLayout is set and exactly 8 bytes remain (ascent+descent+leading+kerning_count=0),
        // Flash omitted code_table_offset and wrote FontLayout directly.
        if has_layout_flag && reader.remaining() == 8 {
            let layout = Some(parse_font_layout_table(reader, 0, wide_codes)?);
            return Ok(DefineFont2Tag {
                is_v3,
                id,
                flags,
                language_code,
                font_name_bytes,
                num_glyphs,
                has_empty_code_table_offset: false,
                offset_table: Vec::new(),
                code_table_offset: 0,
                glyph_shapes_data: empty_shapes,
                code_table: Vec::new(),
                layout,
            });
        }
        if reader.remaining() >= cto_size {
            let candidate_cto = if wide_offsets {
                reader.read_u32()?
            } else {
                u32::from(reader.read_u16()?)
            };
            if let Some(cto_pos) = tbl_start.checked_add(candidate_cto as usize) {
                if cto_pos >= reader.pos() && cto_pos - reader.pos() <= reader.remaining() {
                    let shapes_len = cto_pos - reader.pos();
                    let glyph_shapes_data = PayloadSlice::from_span(reader.read_span(shapes_len)?);
                    let layout = if has_layout_flag {
                        Some(parse_font_layout_table(reader, 0, wide_codes)?)
                    } else if reader.remaining() >= 8 {
                        let saved = reader.pos();
                        match parse_font_layout_table(reader, 0, wide_codes) {
                            Ok(lay) => Some(lay),
                            Err(_) => {
                                let _ = reader.set_pos(saved);
                                None
                            }
                        }
                    } else {
                        None
                    };
                    return Ok(DefineFont2Tag {
                        is_v3,
                        id,
                        flags,
                        language_code,
                        font_name_bytes,
                        num_glyphs,
                        has_empty_code_table_offset: true,
                        offset_table: Vec::new(),
                        code_table_offset: candidate_cto,
                        glyph_shapes_data,
                        code_table: Vec::new(),
                        layout,
                    });
                }
            }
            reader.set_pos(tbl_start)?;
        }
        let layout = if has_layout_flag {
            Some(parse_font_layout_table(reader, 0, wide_codes)?)
        } else if reader.remaining() >= 8 {
            let saved = reader.pos();
            match parse_font_layout_table(reader, 0, wide_codes) {
                Ok(lay) => Some(lay),
                Err(_) => {
                    let _ = reader.set_pos(saved);
                    None
                }
            }
        } else {
            None
        };
        return Ok(DefineFont2Tag {
            is_v3,
            id,
            flags,
            language_code,
            font_name_bytes,
            num_glyphs,
            has_empty_code_table_offset: false,
            offset_table: Vec::new(),
            code_table_offset: 0,
            glyph_shapes_data: empty_shapes,
            code_table: Vec::new(),
            layout,
        });
    }

    let tbl_start = reader.pos();
    let ng = usize::from(num_glyphs);
    let mut offset_table = Vec::with_capacity(ng);
    for _ in 0..ng {
        let off = if wide_offsets {
            reader.read_u32()?
        } else {
            u32::from(reader.read_u16()?)
        };
        offset_table.push(off);
    }
    let code_table_offset = if wide_offsets {
        reader.read_u32()?
    } else {
        u32::from(reader.read_u16()?)
    };

    let code_table_pos = tbl_start
        .checked_add(code_table_offset as usize)
        .ok_or_else(|| SwfError::ContainerCorrupt {
            byte_offset: reader.abs_pos(),
            detail: "DefineFont2/3 code_table_offset overflow".to_owned(),
        })?;
    if code_table_pos < reader.pos() {
        return Err(SwfError::ContainerCorrupt {
            byte_offset: reader.abs_pos(),
            detail: format!(
                "DefineFont2/3 code_table_offset ({code_table_pos}) precedes glyph shape table ({})",
                reader.pos()
            ),
        });
    }
    let shapes_len = code_table_pos - reader.pos();
    let glyph_shapes_data = PayloadSlice::from_span(reader.read_span(shapes_len)?);

    let mut code_table = Vec::with_capacity(ng);
    for _ in 0..ng {
        if wide_codes {
            code_table.push(reader.read_u16()?);
        } else {
            code_table.push(u16::from(reader.read_u8()?));
        }
    }

    // Real-world Adobe Flash/Flex quirk: DefineFont2/3 sometimes includes a complete Layout table
    // even when FontFlagsHasLayout (0x80) is 0, OR pads 1..3 trailing zero bytes.
    let min_layout_bytes = 8usize.saturating_add(ng.saturating_mul(3));
    let layout = if has_layout_flag {
        Some(parse_font_layout_table(reader, ng, wide_codes)?)
    } else if reader.remaining() >= min_layout_bytes {
        let saved = reader.pos();
        match parse_font_layout_table(reader, ng, wide_codes) {
            Ok(lay) => Some(lay),
            Err(_) => {
                let _ = reader.set_pos(saved);
                None
            }
        }
    } else {
        None
    };

    Ok(DefineFont2Tag {
        is_v3,
        id,
        flags,
        language_code,
        font_name_bytes,
        num_glyphs,
        has_empty_code_table_offset: false,
        offset_table,
        code_table_offset,
        glyph_shapes_data,
        code_table,
        layout,
    })
}

fn parse_font_layout_table(
    reader: &mut BitReader<'_>,
    ng: usize,
    wide_codes: bool,
) -> Result<FontLayout, SwfError> {
    let ascent = reader.read_i16()?;
    let descent = reader.read_i16()?;
    let leading = reader.read_i16()?;
    let mut advance_table = Vec::with_capacity(ng);
    for _ in 0..ng {
        advance_table.push(reader.read_i16()?);
    }
    let mut bounds_table = Vec::with_capacity(ng);
    for _ in 0..ng {
        bounds_table.push(reader.read_rect()?);
    }
    let kerning_count = reader.read_u16()? as usize;
    let entry_min = if wide_codes { 6usize } else { 4usize };
    if kerning_count.saturating_mul(entry_min) > reader.remaining() {
        return Err(SwfError::ContainerCorrupt {
            byte_offset: reader.abs_pos(),
            detail: format!("FontLayout kerning_count {kerning_count} exceeds remaining tag bytes"),
        });
    }
    let mut kerning_table = Vec::with_capacity(kerning_count);
    for _ in 0..kerning_count {
        let (code1, code2) = if wide_codes {
            (reader.read_u16()?, reader.read_u16()?)
        } else {
            (u16::from(reader.read_u8()?), u16::from(reader.read_u8()?))
        };
        let adjustment = reader.read_i16()?;
        kerning_table.push(KerningRecord {
            code1,
            code2,
            adjustment,
        });
    }
    Ok(FontLayout {
        ascent,
        descent,
        leading,
        advance_table,
        bounds_table,
        kerning_table,
    })
}

fn parse_define_scene_and_frame_label_data(
    reader: &mut BitReader<'_>,
) -> Result<DefineSceneAndFrameLabelDataTag, SwfError> {
    let scene_count = reader.read_encoded_u32()? as usize;
    if scene_count > reader.remaining() {
        return Err(SwfError::ContainerCorrupt {
            byte_offset: reader.abs_pos(),
            detail: format!("DefineSceneAndFrameLabelData scene_count {scene_count} exceeds tag bytes"),
        });
    }
    let mut scenes = Vec::with_capacity(scene_count);
    for _ in 0..scene_count {
        let frame_offset = reader.read_encoded_u32()?;
        let name = reader.read_c_string()?;
        scenes.push(SceneRecord { frame_offset, name });
    }
    let label_count = if reader.is_eof() {
        0
    } else {
        reader.read_encoded_u32()? as usize
    };
    if label_count > reader.remaining() {
        return Err(SwfError::ContainerCorrupt {
            byte_offset: reader.abs_pos(),
            detail: format!("DefineSceneAndFrameLabelData label_count {label_count} exceeds tag bytes"),
        });
    }
    let mut frame_labels = Vec::with_capacity(label_count);
    for _ in 0..label_count {
        let frame_num = reader.read_encoded_u32()?;
        let label = reader.read_c_string()?;
        frame_labels.push(SceneFrameLabelRecord { frame_num, label });
    }
    Ok(DefineSceneAndFrameLabelDataTag {
        scenes,
        frame_labels,
    })
}

fn parse_define_button(reader: &mut BitReader<'_>) -> Result<DefineButtonTag, SwfError> {
    let id = CharacterId(reader.read_u16()?);
    let mut characters = Vec::new();
    loop {
        let flags = reader.read_u8()?;
        if flags == 0 {
            break;
        }
        let character_id = CharacterId(reader.read_u16()?);
        let depth = reader.read_u16()?;
        let matrix = reader.read_matrix()?;
        characters.push(ButtonRecord {
            flags,
            character_id,
            depth,
            matrix,
        });
    }
    let actions = PayloadSlice::from_span(reader.read_rest_span());
    Ok(DefineButtonTag {
        id,
        characters,
        actions,
    })
}

fn parse_define_button2(reader: &mut BitReader<'_>) -> Result<DefineButton2Tag, SwfError> {
    let id = CharacterId(reader.read_u16()?);
    let flags = reader.read_u8()?;
    let action_offset_pos = reader.pos();
    let action_offset = reader.read_u16()?;

    let mut characters = Vec::new();
    loop {
        let rec_flags = reader.read_u8()?;
        if rec_flags == 0 {
            break;
        }
        let character_id = CharacterId(reader.read_u16()?);
        let depth = reader.read_u16()?;
        let matrix = reader.read_matrix()?;
        let color_transform = reader.read_cxform(true)?;
        let filter_list = if (rec_flags & 0x10) != 0 {
            Some(parse_filter_list(reader)?)
        } else {
            None
        };
        let blend_mode = if (rec_flags & 0x20) != 0 {
            Some(BlendMode::from_u8_lossless(reader.read_u8()?))
        } else {
            None
        };
        characters.push(ButtonRecord2 {
            flags: rec_flags,
            character_id,
            depth,
            matrix,
            color_transform,
            filter_list,
            blend_mode,
        });
    }

    let mut actions = Vec::new();
    if action_offset != 0 {
        let actions_start = action_offset_pos + usize::from(action_offset);
        reader.set_pos(actions_start)?;
        while !reader.is_eof() {
            let cond_size = reader.read_u16()?;
            let conditions = reader.read_u16()?;
            if cond_size == 0 {
                let action_bytes = PayloadSlice::from_span(reader.read_rest_span());
                actions.push(ButtonCondAction {
                    conditions,
                    action_bytes,
                });
                break;
            }
            if cond_size < 4 {
                return Err(SwfError::ContainerCorrupt {
                    byte_offset: reader.abs_pos(),
                    detail: format!("ButtonCondAction size {cond_size} < 4"),
                });
            }
            let action_len = usize::from(cond_size - 4);
            let action_bytes = PayloadSlice::from_span(reader.read_span(action_len)?);
            actions.push(ButtonCondAction {
                conditions,
                action_bytes,
            });
        }
    }

    Ok(DefineButton2Tag {
        id,
        flags,
        characters,
        actions,
    })
}

fn parse_define_button_sound(reader: &mut BitReader<'_>) -> Result<DefineButtonSoundTag, SwfError> {
    let button_id = CharacterId(reader.read_u16()?);
    let read_slot = |r: &mut BitReader<'_>| -> Result<Option<(CharacterId, SoundInfo)>, SwfError> {
        let sid = r.read_u16()?;
        if sid == 0 {
            Ok(None)
        } else {
            Ok(Some((CharacterId(sid), parse_sound_info(r)?)))
        }
    };
    let over_up_to_idle = read_slot(reader)?;
    let idle_to_over_up = read_slot(reader)?;
    let over_up_to_over_down = read_slot(reader)?;
    let over_down_to_over_up = read_slot(reader)?;
    Ok(DefineButtonSoundTag {
        button_id,
        over_up_to_idle,
        idle_to_over_up,
        over_up_to_over_down,
        over_down_to_over_up,
    })
}

fn parse_sound_info(reader: &mut BitReader<'_>) -> Result<SoundInfo, SwfError> {
    let flags = reader.read_u8()?;
    let in_point = if (flags & 0x01) != 0 {
        Some(reader.read_u32()?)
    } else {
        None
    };
    let out_point = if (flags & 0x02) != 0 {
        Some(reader.read_u32()?)
    } else {
        None
    };
    let loop_count = if (flags & 0x04) != 0 {
        Some(reader.read_u16()?)
    } else {
        None
    };
    let envelope = if (flags & 0x08) != 0 {
        let count = reader.read_u8()? as usize;
        let mut points = Vec::with_capacity(count);
        for _ in 0..count {
            points.push(SoundEnvelopePoint {
                pos44: reader.read_u32()?,
                left_level: reader.read_u16()?,
                right_level: reader.read_u16()?,
            });
        }
        Some(points)
    } else {
        None
    };
    Ok(SoundInfo {
        flags,
        in_point,
        out_point,
        loop_count,
        envelope,
    })
}
