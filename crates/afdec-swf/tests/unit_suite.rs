//! Comprehensive M0 unit tests for `afdec-swf` (bitstream, headers, FWS/CWS/ZWS,
//! ForcedLong preservation, nested DefineSprite partial dirty patching, topology verifier,
//! CharacterIdAllocator, and Tier-1 encode/decode symmetry).

use afdec_core::{
    CharacterId, ClusterId, ColorTransform, Fixed16, Fixed8, Matrix2D, Rect, Rgb, Rgba, TagSlotId,
    Twips,
};
use afdec_swf::tag::encode::encode_typed_tag_body;
use afdec_swf::tag::{
    tag_code, AssetExport, BlendMode, ButtonCondAction, ButtonRecord2, ClipActionRecord,
    ClipActions, DefineButton2Tag, DefineEditTextTag, DefineFont2Tag, DefineShapeTag,
    DefineSpriteTag, DefineTextTag, DoAbc2Tag, EditTextLayout, ExportAssetsTag, FileAttributesTag,
    FontLayout, GlyphEntry, ImportAssetsTag, KerningRecord, PlaceObject2Tag,
    PlaceObject3Tag, ShapeVersion, SwfFilter, SymbolClassTag, TextRecord, CLIP_EVENT_KEY_PRESS,
};
use afdec_swf::{
    compress_swf_container, emit_swf, emit_uncompressed_body, min_signed_bits, min_unsigned_bits,
    parse_swf, verify_container, BitReader, BitWriter, CharacterIdAllocator, Compression,
    EmitOptions, HeaderEncoding, PayloadSlice, RawSwfBuffer, SwfContainer, SwfError, SwfHeader,
    SwfString, TagPayload, TagSlot, TypedTag,
};

fn build_raw_swf(
    compression: Compression,
    version: u8,
    rect_raw: Option<&[u8]>,
    frame_rate_fixed8: u16,
    frame_count: u16,
    raw_tags: &[u8],
    trailing: &[u8],
) -> Vec<u8> {
    let mut body = Vec::new();
    match rect_raw {
        Some(r) => body.extend_from_slice(r),
        None => {
            let mut bw = BitWriter::new();
            bw.write_rect(&Rect::new(Twips(0), Twips(11000), Twips(0), Twips(8000)))
                .expect("write rect");
            body.extend_from_slice(&bw.into_bytes());
        }
    }
    body.extend_from_slice(&frame_rate_fixed8.to_le_bytes());
    body.extend_from_slice(&frame_count.to_le_bytes());
    body.extend_from_slice(raw_tags);
    body.extend_from_slice(trailing);
    compress_swf_container(compression, version, &body, 6).expect("compress swf")
}

fn push_raw_tag(buf: &mut Vec<u8>, code: u16, body: &[u8], force_long: bool) {
    if !force_long && body.len() < 63 {
        let hdr = (code << 6) | (body.len() as u16);
        buf.extend_from_slice(&hdr.to_le_bytes());
    } else {
        let hdr = (code << 6) | 0x3F;
        buf.extend_from_slice(&hdr.to_le_bytes());
        buf.extend_from_slice(&(body.len() as u32).to_le_bytes());
    }
    buf.extend_from_slice(body);
}

#[test]
fn bitstream_signed_unsigned_fixed_boundaries() {
    assert_eq!(min_signed_bits(0), 0);
    assert_eq!(min_signed_bits(1), 2);
    assert_eq!(min_signed_bits(-1), 1);
    assert_eq!(min_signed_bits(2), 3);
    assert_eq!(min_signed_bits(-2), 2);
    assert_eq!(min_signed_bits(7), 4);
    assert_eq!(min_signed_bits(-8), 4);
    assert_eq!(min_signed_bits(-9), 5);
    assert_eq!(min_signed_bits(i32::MAX), 32);
    assert_eq!(min_signed_bits(i32::MIN), 32);

    assert_eq!(min_unsigned_bits(0), 0);
    assert_eq!(min_unsigned_bits(1), 1);
    assert_eq!(min_unsigned_bits(u32::MAX), 32);

    let signed_vals: &[(i32, u8)] = &[
        (0, 0),
        (0, 1),
        (-1, 1),
        (1, 2),
        (-2, 2),
        (7, 4),
        (-8, 4),
        (-9, 5),
        (32767, 16),
        (-32768, 16),
        (i32::MAX, 32),
        (i32::MIN, 32),
    ];
    let mut w = BitWriter::new();
    for &(v, bits) in signed_vals {
        w.write_sb(v, bits);
    }
    let fb_vals = [
        Fixed16::ZERO,
        Fixed16::ONE,
        Fixed16::from_raw(-65536),
        Fixed16::from_raw(-1),
        Fixed16::from_raw(0x1234_5678),
        Fixed16::from_raw(i32::MIN),
    ];
    for &fv in &fb_vals {
        w.write_fb(fv, 32);
    }
    w.write_ub(0, 0);
    w.write_ub(0xDEAD_BEEF, 32);
    let bytes = w.into_bytes();

    let mut r = BitReader::new(&bytes, 0);
    for &(expected, bits) in signed_vals {
        assert_eq!(r.read_sb(bits).expect("read_sb"), expected);
    }
    for &expected in &fb_vals {
        assert_eq!(r.read_fb(32).expect("read_fb"), expected);
    }
    assert_eq!(r.read_ub(0).expect("read_ub 0"), 0);
    assert_eq!(r.read_ub(32).expect("read_ub 32"), 0xDEAD_BEEF);
}

#[test]
fn non_minimal_header_rect_preserved_when_clean_and_compacted_when_dirty() {
    // Deliberately encode Rect(0, 100, 0, 100) using Nbits = 20 instead of minimal Nbits = 8
    let mut non_minimal_rect = BitWriter::new();
    non_minimal_rect.write_ub(20, 5);
    non_minimal_rect.write_sb(0, 20);
    non_minimal_rect.write_sb(100, 20);
    non_minimal_rect.write_sb(0, 20);
    non_minimal_rect.write_sb(100, 20);
    let rect_bytes = non_minimal_rect.into_bytes();
    assert_eq!(rect_bytes.len(), 11); // (5 + 80 + 7) / 8 = 11 bytes

    let mut raw_tags = Vec::new();
    push_raw_tag(&mut raw_tags, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut raw_tags, tag_code::END, &[], false);

    let swf_bytes = build_raw_swf(
        Compression::None,
        10,
        Some(&rect_bytes),
        24 << 8,
        1,
        &raw_tags,
        &[],
    );

    let mut container = parse_swf(&swf_bytes).expect("parse");
    assert_eq!(
        container.header.frame_size,
        Rect::new(Twips(0), Twips(100), Twips(0), Twips(100))
    );
    assert_eq!(container.header.raw_frame_size_span.map(|s| s.len()), Some(11));

    // Clean emit preserves exact 11-byte non-minimal RECT
    let (clean_body, stats) = emit_uncompressed_body(&container, &EmitOptions::default()).expect("emit clean");
    assert_eq!(stats.dirty_tags_reencoded, 0);
    assert_eq!(&clean_body[..11], &rect_bytes[..]);
    assert_eq!(*blake3::hash(&clean_body).as_bytes(), container.raw.content_hash);

    // Dirty header re-encodes RECT minimally (5 + 4*8 = 37 bits = 5 bytes)
    container.header.dirty = true;
    let (dirty_body, _) = emit_uncompressed_body(&container, &EmitOptions::default()).expect("emit dirty");
    let reparsed = parse_swf(
        &compress_swf_container(Compression::None, 10, &dirty_body, 6).expect("wrap"),
    )
    .expect("reparse");
    assert_eq!(reparsed.header.frame_size, container.header.frame_size);
    assert_eq!(reparsed.header.raw_frame_size_span.map(|s| s.len()), Some(5));
}

#[test]
fn short_vs_forced_long_header_roundtrip_and_auto_upgrade() {
    let mut raw_tags = Vec::new();
    // 3-byte SetBackgroundColor with Short header (2B header)
    push_raw_tag(&mut raw_tags, tag_code::SET_BACKGROUND_COLOR, &[10, 20, 30], false);
    // 4-byte ScriptLimits with ForcedLong header (< 63B yet 6B header!)
    push_raw_tag(&mut raw_tags, tag_code::SCRIPT_LIMITS, &[0, 1, 15, 0], true);
    // 5-byte FrameLabel "abc\0" with Short header
    push_raw_tag(&mut raw_tags, tag_code::FRAME_LABEL, b"abc\0", false);
    push_raw_tag(&mut raw_tags, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut raw_tags, tag_code::END, &[], false);

    let swf = build_raw_swf(Compression::None, 9, None, 24 << 8, 1, &raw_tags, b"TAIL123");
    let mut container = parse_swf(&swf).expect("parse");

    assert_eq!(container.tags[0].header_encoding, HeaderEncoding::Short);
    assert_eq!(container.tags[1].header_encoding, HeaderEncoding::ForcedLong);
    assert_eq!(container.tags[1].origin.unwrap().header_span.len(), 6);
    assert_eq!(container.tags[2].header_encoding, HeaderEncoding::Short);

    // 1. Clean emit preserves exact bytes including ForcedLong and trailing bytes
    let (emitted_clean, stats) = emit_swf(&container, &EmitOptions::default()).expect("emit clean");
    assert_eq!(stats.dirty_tags_reencoded, 0);
    assert_eq!(emitted_clean, swf);

    // 2. Mutate the <63B ForcedLong tag -> must KEEP 6-byte ForcedLong header
    container.tags[1].dirty = true;
    if let TagPayload::Parsed(ref mut typed) = container.tags[1].payload {
        if let TypedTag::ScriptLimits(ref mut sl) = *std::sync::Arc::make_mut(typed) {
            sl.script_timeout_seconds = 30;
        }
    }
    // 3. Mutate the Short FrameLabel tag to >= 63 bytes -> must AUTO-UPGRADE to 6-byte long header
    let long_label = "x".repeat(80);
    container.tags[2].dirty = true;
    if let TagPayload::Parsed(ref mut typed) = container.tags[2].payload {
        if let TypedTag::FrameLabel(ref mut fl) = *std::sync::Arc::make_mut(typed) {
            fl.name = SwfString::from_utf8(&long_label);
        }
    }

    let (emitted_dirty, dirty_stats) =
        emit_swf(&container, &EmitOptions::default()).expect("emit dirty");
    assert_eq!(dirty_stats.dirty_tags_reencoded, 2);

    let reparsed = parse_swf(&emitted_dirty).expect("reparse dirty");
    assert_eq!(reparsed.tags[0].header_encoding, HeaderEncoding::Short);
    assert_eq!(reparsed.tags[1].header_encoding, HeaderEncoding::ForcedLong);
    assert_eq!(reparsed.tags[1].origin.unwrap().header_span.len(), 6);
    assert_eq!(reparsed.tags[2].header_encoding, HeaderEncoding::ForcedLong);
    assert_eq!(reparsed.tags[2].origin.unwrap().header_span.len(), 6);
    assert_eq!(
        reparsed
            .trailing_bytes
            .as_ref()
            .map(|t| t.as_slice(reparsed.raw.as_slice())),
        Some(&b"TAIL123"[..])
    );
}

#[test]
fn fws_cws_zws_three_way_interconversion() {
    let mut raw_tags = Vec::new();
    push_raw_tag(&mut raw_tags, tag_code::FILE_ATTRIBUTES, &[0x08, 0, 0, 0], false);
    push_raw_tag(&mut raw_tags, tag_code::SET_BACKGROUND_COLOR, &[0xFF, 0xCC, 0x00], false);
    // Add enough data to exercise LZMA dictionary matching cleanly
    let blob = b"Afdec-LZMA-ZWS-Roundtrip-Payload-Block-0123456789!".repeat(64);
    let mut bin_body = Vec::new();
    bin_body.extend_from_slice(&1u16.to_le_bytes());
    bin_body.extend_from_slice(&0u32.to_le_bytes());
    bin_body.extend_from_slice(&blob);
    push_raw_tag(&mut raw_tags, tag_code::DEFINE_BINARY_DATA, &bin_body, true);
    push_raw_tag(&mut raw_tags, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut raw_tags, tag_code::END, &[], false);

    let fws_bytes = build_raw_swf(Compression::None, 15, None, 30 << 8, 1, &raw_tags, &[]);
    let fws_container = parse_swf(&fws_bytes).expect("parse FWS");
    let expected_hash = fws_container.raw.content_hash;

    // FWS -> CWS
    let (cws_bytes, _) = emit_swf(
        &fws_container,
        &EmitOptions {
            target_compression: Some(Compression::Zlib),
            ..EmitOptions::default()
        },
    )
    .expect("emit CWS");
    assert_eq!(&cws_bytes[0..3], b"CWS");
    let cws_container = parse_swf(&cws_bytes).expect("parse CWS");
    assert_eq!(cws_container.raw.content_hash, expected_hash);

    // CWS -> ZWS
    let (zws_bytes, _) = emit_swf(
        &cws_container,
        &EmitOptions {
            target_compression: Some(Compression::Lzma),
            ..EmitOptions::default()
        },
    )
    .expect("emit ZWS");
    assert_eq!(&zws_bytes[0..3], b"ZWS");
    let declared_uncompressed = u32::from_le_bytes([zws_bytes[4], zws_bytes[5], zws_bytes[6], zws_bytes[7]]);
    let declared_compressed = u32::from_le_bytes([zws_bytes[8], zws_bytes[9], zws_bytes[10], zws_bytes[11]]) as usize;
    assert_eq!(declared_uncompressed as usize, fws_container.raw.len() + 8);
    assert_eq!(declared_compressed, zws_bytes.len() - 17);

    let zws_container = parse_swf(&zws_bytes).expect("parse ZWS");
    assert_eq!(zws_container.header.compression, Compression::Lzma);
    assert_eq!(zws_container.raw.content_hash, expected_hash);

    // ZWS -> FWS
    let (back_fws, _) = emit_swf(
        &zws_container,
        &EmitOptions {
            target_compression: Some(Compression::None),
            ..EmitOptions::default()
        },
    )
    .expect("emit FWS from ZWS");
    assert_eq!(back_fws, fws_bytes);

    // Direct FWS -> ZWS -> CWS -> FWS
    let (zws2, _) = emit_swf(
        &fws_container,
        &EmitOptions {
            target_compression: Some(Compression::Lzma),
            ..EmitOptions::default()
        },
    )
    .expect("FWS->ZWS");
    let c_zws2 = parse_swf(&zws2).expect("parse ZWS2");
    let (cws2, _) = emit_swf(
        &c_zws2,
        &EmitOptions {
            target_compression: Some(Compression::Zlib),
            ..EmitOptions::default()
        },
    )
    .expect("ZWS->CWS");
    let c_cws2 = parse_swf(&cws2).expect("parse CWS2");
    assert_eq!(c_cws2.raw.content_hash, expected_hash);
}

#[test]
fn nested_define_sprite_partial_dirty_subtag_preserves_siblings_verbatim() {
    // DefineShape(1) minimal body
    let mut shape_w = BitWriter::new();
    shape_w.write_u16(1);
    shape_w
        .write_rect(&Rect::new(Twips(0), Twips(200), Twips(0), Twips(200)))
        .expect("shape rect");
    shape_w.write_bytes(&[0x00, 0x00, 0x00, 0x00]); // empty styles & EndShapeRecord
    let shape_body = shape_w.into_bytes();

    // Build DefineSprite(2) with:
    //   sub[0]: ForcedLong (<63B) PlaceObject2 placing char 1 at depth 1 with non-minimal matrix bytes
    //   sub[1]: FrameLabel "old_lbl" (Short)
    //   sub[2]: DoAction [0x00] (ForcedLong)
    //   sub[3]: ShowFrame (Short)
    //   sub[4]: End (Short)
    let mut sprite_body = Vec::new();
    sprite_body.extend_from_slice(&2u16.to_le_bytes()); // sprite_id = 2
    sprite_body.extend_from_slice(&1u16.to_le_bytes()); // frame_count = 1

    // PlaceObject2: flags=0x06 (HasCharacter|HasMatrix), depth=1, char_id=1, non-minimal matrix (NTranslateBits=16 for (0,0)!)
    let mut po2_w = BitWriter::new();
    po2_w.write_u8(0x06);
    po2_w.write_u16(1);
    po2_w.write_u16(1);
    po2_w.write_bit(false); // no scale
    po2_w.write_bit(false); // no rotate
    po2_w.write_ub(16, 5); // deliberately non-minimal NTranslateBits=16 for (0, 0)
    po2_w.write_sb(0, 16);
    po2_w.write_sb(0, 16);
    po2_w.align_byte();
    let po2_body = po2_w.into_bytes();

    push_raw_tag(&mut sprite_body, tag_code::PLACE_OBJECT2, &po2_body, true); // ForcedLong!
    push_raw_tag(&mut sprite_body, tag_code::FRAME_LABEL, b"old_lbl\0", false);
    push_raw_tag(&mut sprite_body, tag_code::DO_ACTION, &[0x00], true); // ForcedLong!
    push_raw_tag(&mut sprite_body, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut sprite_body, tag_code::END, &[], false);

    let mut raw_tags = Vec::new();
    push_raw_tag(&mut raw_tags, tag_code::DEFINE_SHAPE, &shape_body, false);
    push_raw_tag(&mut raw_tags, tag_code::DEFINE_SPRITE, &sprite_body, true);
    push_raw_tag(&mut raw_tags, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut raw_tags, tag_code::END, &[], false);

    let swf = build_raw_swf(Compression::None, 8, None, 24 << 8, 1, &raw_tags, &[]);
    let mut container = parse_swf(&swf).expect("parse");
    assert!(verify_container(&container, "main").ok);

    // Record exact original bytes of sub[0] (PlaceObject2 ForcedLong + non-minimal matrix) and sub[2] (DoAction ForcedLong)
    let sp = container.sprite(CharacterId(2)).expect("sprite 2");
    let o0 = sp.sub_tags[0].origin.unwrap();
    let orig_sub0_bytes = [
        o0.header_span.slice(container.raw.as_slice()),
        o0.body_span.slice(container.raw.as_slice()),
    ]
    .concat();
    let o2 = sp.sub_tags[2].origin.unwrap();
    let orig_sub2_bytes = [
        o2.header_span.slice(container.raw.as_slice()),
        o2.body_span.slice(container.raw.as_slice()),
    ]
    .concat();

    // Mark ONLY sub[1] (FrameLabel) dirty and rename to a longer label
    {
        let sp = container.sprite_mut(CharacterId(2)).expect("sprite 2");
        sp.sub_tags[1].dirty = true;
        if let TagPayload::Parsed(ref mut typed) = sp.sub_tags[1].payload {
            if let TypedTag::FrameLabel(ref mut fl) = *std::sync::Arc::make_mut(typed) {
                fl.name = SwfString::from_utf8("mutated_longer_label");
            }
        }
        sp.sub_tags_dirty = true;
    }

    let (emitted, stats) = emit_swf(&container, &EmitOptions::default()).expect("emit");
    // Dirty: 1 sub-tag (FrameLabel) + 1 enclosing DefineSprite = 2 re-encoded tags
    assert_eq!(stats.dirty_tags_reencoded, 2);

    let reparsed = parse_swf(&emitted).expect("reparse");
    assert!(verify_container(&reparsed, "main").ok);
    let sp2 = reparsed.sprite(CharacterId(2)).expect("sprite 2 reparsed");

    // Verify sub[0] and sub[2] kept ZERO byte changes (still ForcedLong, still non-minimal matrix!)
    let n0 = sp2.sub_tags[0].origin.unwrap();
    let new_sub0_bytes = [
        n0.header_span.slice(reparsed.raw.as_slice()),
        n0.body_span.slice(reparsed.raw.as_slice()),
    ]
    .concat();
    assert_eq!(new_sub0_bytes, orig_sub0_bytes);

    let n2 = sp2.sub_tags[2].origin.unwrap();
    let new_sub2_bytes = [
        n2.header_span.slice(reparsed.raw.as_slice()),
        n2.body_span.slice(reparsed.raw.as_slice()),
    ]
    .concat();
    assert_eq!(new_sub2_bytes, orig_sub2_bytes);

    // Verify sub[1] has the updated label
    match &sp2.sub_tags[1].payload {
        TagPayload::Parsed(t) => match &**t {
            TypedTag::FrameLabel(fl) => assert_eq!(fl.name.as_str(), "mutated_longer_label"),
            other => panic!("expected FrameLabel, got {other:?}"),
        },
        _ => panic!("expected parsed FrameLabel"),
    }
}

#[test]
fn topology_validator_catches_all_invariant_violations() {
    let make_container = |tags: Vec<TagSlot>, frame_count: u16| SwfContainer {
        header: SwfHeader {
            compression: Compression::None,
            version: 10,
            frame_size: Rect::new(Twips(0), Twips(11000), Twips(0), Twips(8000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 24 << 8,
            frame_count,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags,
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: CharacterIdAllocator::new(),
    };

    // 1. FileAttributes(69) at slot 1 -> SWF_FILE_ATTRIBUTES_NOT_FIRST
    let c1 = make_container(
        vec![
            TagSlot::new_parsed(TagSlotId(0), TypedTag::SetBackgroundColor(Rgb::WHITE)),
            TagSlot::new_parsed(TagSlotId(1), TypedTag::FileAttributes(FileAttributesTag::default())),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
        ],
        1,
    );
    let r1 = verify_container(&c1, "main");
    assert!(!r1.ok);
    assert!(r1.diagnostics.iter().any(|d| d.code == "SWF_FILE_ATTRIBUTES_NOT_FIRST"));

    // 2. Use-Before-Define (PlaceObject2 references CharacterId(10) before DefineShape(10))
    let shape10 = TypedTag::DefineShape(DefineShapeTag {
        version: ShapeVersion::V1,
        id: CharacterId(10),
        shape_bounds: Rect::default(),
        edge_bounds: None,
        shape4_flags: None,
        shape_with_style: PayloadSlice::from_owned(vec![0, 0, 0, 0]),
        initial_bitmap_refs: Vec::new(),
    });
    let place10 = TypedTag::PlaceObject2(PlaceObject2Tag {
        is_move: false,
        depth: 1,
        character_id: Some(CharacterId(10)),
        matrix: None,
        color_transform: None,
        ratio: None,
        name: None,
        clip_depth: None,
        clip_actions: None,
    });
    let c2 = make_container(
        vec![
            TagSlot::new_parsed(TagSlotId(0), place10.clone()),
            TagSlot::new_parsed(TagSlotId(1), shape10.clone()),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
        ],
        1,
    );
    let r2 = verify_container(&c2, "main");
    assert!(!r2.ok);
    assert!(r2.diagnostics.iter().any(|d| d.code == "SWF_USE_BEFORE_DEFINE"));

    // 3. Duplicate CharacterId(10)
    let c3 = make_container(
        vec![
            TagSlot::new_parsed(TagSlotId(0), shape10.clone()),
            TagSlot::new_parsed(TagSlotId(1), shape10.clone()),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
        ],
        1,
    );
    let r3 = verify_container(&c3, "main");
    assert!(!r3.ok);
    assert!(r3.diagnostics.iter().any(|d| d.code == "SWF_DUPLICATE_CHARACTER_ID"));

    // 4. SymbolClass(0) Document Class allowed; SymbolClass(99) rejected
    let c4_ok = make_container(
        vec![
            TagSlot::new_parsed(
                TagSlotId(0),
                TypedTag::SymbolClass(SymbolClassTag {
                    symbols: vec![AssetExport {
                        id: CharacterId::STAGE,
                        name: SwfString::from_utf8("MainDoc"),
                    }],
                }),
            ),
            TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::End),
        ],
        1,
    );
    assert!(verify_container(&c4_ok, "main").ok);

    let c4_bad = make_container(
        vec![
            TagSlot::new_parsed(
                TagSlotId(0),
                TypedTag::SymbolClass(SymbolClassTag {
                    symbols: vec![AssetExport {
                        id: CharacterId(99),
                        name: SwfString::from_utf8("MissingSym"),
                    }],
                }),
            ),
            TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::End),
        ],
        1,
    );
    assert!(!verify_container(&c4_bad, "main").ok);

    // 5. TimelineCodeCluster indivisibility: split -> error; insert_tag_respecting_clusters -> ok
    let mut c5 = make_container(
        vec![
            TagSlot::new_parsed(TagSlotId(0), TypedTag::DoAction(PayloadSlice::from_owned(vec![0]))),
            TagSlot::new_opaque(TagSlotId(1), 253, vec![1, 2, 3], HeaderEncoding::ForcedLong),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::DoAction(PayloadSlice::from_owned(vec![0]))),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(4), TypedTag::End),
        ],
        1,
    );
    c5.register_root_cluster(ClusterId(1), vec![TagSlotId(0), TagSlotId(1), TagSlotId(2)])
        .expect("register cluster");
    assert!(verify_container(&c5, "main").ok);

    // Safe insertion attempting index 1 (middle of cluster) gets automatically relocated before cluster!
    c5.insert_tag_respecting_clusters(1, TagSlot::new_parsed(TagSlotId(5), shape10.clone()));
    assert!(verify_container(&c5, "main").ok);

    // Raw forced split inside cluster -> SWF_CODE_CLUSTER_SPLIT!
    c5.tags.insert(2, TagSlot::new_parsed(TagSlotId(6), TypedTag::SetBackgroundColor(Rgb::BLACK)));
    let r5 = verify_container(&c5, "main");
    assert!(!r5.ok);
    assert!(r5.diagnostics.iter().any(|d| d.code == "SWF_CODE_CLUSTER_SPLIT"));

    // 6. ShowFrame count mismatch on root & DefineSprite, vs canonical empty 1-frame sprite
    let c6_root = make_container(
        vec![
            TagSlot::new_parsed(TagSlotId(0), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(1), TypedTag::End),
        ],
        2, // mismatch!
    );
    let r6 = verify_container(&c6_root, "main");
    assert!(!r6.ok);
    assert!(r6.diagnostics.iter().any(|d| d.code == "SWF_FRAME_COUNT_MISMATCH"));

    let empty_flash_sprite = TypedTag::DefineSprite(DefineSpriteTag {
        id: CharacterId(5),
        frame_count: 1,
        sub_tags: vec![TagSlot::new_parsed(TagSlotId(0), TypedTag::End)],
        sub_tags_dirty: false,
        trailing_bytes: None,
    });
    let c6_empty_sprite = make_container(
        vec![
            TagSlot::new_parsed(TagSlotId(0), empty_flash_sprite),
            TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::End),
        ],
        1,
    );
    assert!(verify_container(&c6_empty_sprite, "main").ok);
}

#[test]
fn character_id_allocator_monotonic_and_wraparound() {
    let mut alloc = CharacterIdAllocator::new();
    assert!(alloc.is_used(CharacterId::STAGE));
    alloc.mark_used(CharacterId(10));
    assert_eq!(alloc.allocate(), Some(CharacterId(11)));
    assert_eq!(alloc.allocate(), Some(CharacterId(12)));

    // Freeing 11 does NOT immediately reuse 11 before reaching 65535
    alloc.free(CharacterId(11));
    assert_eq!(alloc.allocate(), Some(CharacterId(13)));

    // Simulate reaching 65535 -> wraps around and reuses lowest free hole (1)
    alloc.mark_used(CharacterId(65535));
    assert_eq!(alloc.allocate(), Some(CharacterId(1)));
}

#[test]
fn tier1_dirty_encode_decode_symmetry() {
    let mut tags = Vec::new();
    let mut sid = 0u32;
    let mut push = |t: TypedTag| {
        tags.push(TagSlot::new_parsed(TagSlotId(sid), t));
        sid += 1;
    };

    push(TypedTag::FileAttributes(FileAttributesTag {
        action_script_3: true,
        use_network: true,
        ..FileAttributesTag::default()
    }));
    push(TypedTag::ImportAssets(ImportAssetsTag {
        is_v2: true,
        url: SwfString::from_utf8("shared.swf"),
        v2_reserved: Some((1, 0)),
        imports: vec![AssetExport {
            id: CharacterId(1),
            name: SwfString::from_utf8("SharedIcon"),
        }],
    }));
    push(TypedTag::DefineFont2(DefineFont2Tag {
        is_v3: true,
        id: CharacterId(2),
        flags: 0x04, // unflagged layout quirk!
        language_code: 1,
        font_name_bytes: b"_sans\0".to_vec(),
        num_glyphs: 0,
        has_empty_code_table_offset: true,
        offset_table: Vec::new(),
        code_table_offset: 2,
        glyph_shapes_data: PayloadSlice::empty_owned(),
        code_table: Vec::new(),
        layout: Some(FontLayout {
            ascent: 1000,
            descent: 200,
            leading: 100,
            advance_table: Vec::new(),
            bounds_table: Vec::new(),
            kerning_table: vec![KerningRecord {
                code1: 65,
                code2: 86,
                adjustment: -40,
            }],
        }),
    }));
    push(TypedTag::DefineEditText(DefineEditTextTag {
        id: CharacterId(3),
        bounds: Rect::new(Twips(0), Twips(2000), Twips(0), Twips(400)),
        word_wrap: true,
        multiline: false,
        password: false,
        read_only: true,
        auto_size: false,
        no_select: true,
        border: false,
        was_static: false,
        html: false,
        use_outlines: true,
        font_id: Some(CharacterId(2)),
        font_class: None,
        font_height: Some(240),
        text_color: Some(Rgba::new(255, 255, 255, 255)),
        max_length: Some(32),
        layout: Some(EditTextLayout {
            align: 2,
            left_margin: 0,
            right_margin: 0,
            indent: 0,
            leading: 40,
        }),
        variable_name: SwfString::from_utf8("hp_text"),
        initial_text: Some(SwfString::from_utf8("100/100")),
    }));
    push(TypedTag::DefineText(DefineTextTag {
        has_alpha: true,
        id: CharacterId(4),
        bounds: Rect::new(Twips(0), Twips(1000), Twips(0), Twips(300)),
        matrix: Matrix2D::IDENTITY,
        glyph_bits: 4,
        advance_bits: 8,
        records: vec![TextRecord {
            raw_flags_hi: 0x80,
            font_id: Some(CharacterId(2)),
            color: Some(Rgba::new(10, 20, 30, 255)),
            x_offset: Some(10),
            y_offset: Some(200),
            text_height: Some(240),
            glyphs: vec![GlyphEntry {
                glyph_index: 0,
                glyph_advance: 60,
            }],
        }],
    }));
    push(TypedTag::DefineButton2(DefineButton2Tag {
        id: CharacterId(5),
        flags: 0,
        characters: vec![ButtonRecord2 {
            flags: 0x0F,
            character_id: CharacterId(1),
            depth: 1,
            matrix: Matrix2D::IDENTITY,
            color_transform: ColorTransform::IDENTITY,
            filter_list: Some(vec![SwfFilter::Blur {
                blur_x: Fixed16::from_raw(4 << 16),
                blur_y: Fixed16::from_raw(4 << 16),
                flags: 0x08,
            }]),
            blend_mode: Some(BlendMode::Multiply),
        }],
        actions: vec![ButtonCondAction {
            conditions: 0x0008,
            action_bytes: PayloadSlice::from_owned(vec![0x00]),
        }],
    }));
    push(TypedTag::PlaceObject3(PlaceObject3Tag {
        is_move: false,
        depth: 1,
        has_image: true,
        has_class_name_flag: false,
        reserved_flags2_hi: 0,
        class_name: None,
        character_id: Some(CharacterId(1)),
        matrix: Some(Matrix2D {
            tx: Twips(100),
            ty: Twips(-200),
            ..Matrix2D::IDENTITY
        }),
        color_transform: None,
        ratio: None,
        name: Some(SwfString::from_utf8("icon1")),
        clip_depth: None,
        surface_filter_list: Some(vec![SwfFilter::DropShadow {
            color: Rgba::new(0, 0, 0, 128),
            blur_x: Fixed16::from_raw(5 << 16),
            blur_y: Fixed16::from_raw(5 << 16),
            angle: Fixed16::from_raw(51472),
            distance: Fixed16::from_raw(4 << 16),
            strength: Fixed8::ONE,
            flags: 0x21,
        }]),
        blend_mode: Some(BlendMode::Screen),
        bitmap_cache: Some(1),
        visible: Some(1),
        background_color: Some(Rgba::new(1, 2, 3, 255)),
        clip_actions: Some(ClipActions {
            reserved: 0,
            all_event_flags: CLIP_EVENT_KEY_PRESS,
            records: vec![ClipActionRecord {
                event_flags: CLIP_EVENT_KEY_PRESS,
                key_code: Some(b'q'),
                action_bytes: PayloadSlice::from_owned(vec![0x00]),
            }],
        }),
    }));
    push(TypedTag::ExportAssets(ExportAssetsTag {
        exports: vec![AssetExport {
            id: CharacterId(5),
            name: SwfString::from_utf8("BtnBuy"),
        }],
    }));
    push(TypedTag::DoAbc2(DoAbc2Tag {
        flags: 1,
        name: SwfString::from_utf8("frame1"),
        abc_data: PayloadSlice::from_owned(vec![0x10, 0x00, 0x2E, 0x00]),
    }));
    push(TypedTag::ShowFrame);
    push(TypedTag::End);

    let container = SwfContainer {
        header: SwfHeader {
            compression: Compression::Zlib,
            version: 10,
            frame_size: Rect::new(Twips(0), Twips(11000), Twips(0), Twips(8000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 24 << 8,
            frame_count: 1,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags,
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: CharacterIdAllocator::new(),
    };
    assert!(verify_container(&container, "main").ok);

    let (emitted, _) = emit_swf(&container, &EmitOptions::default()).expect("emit");
    let reparsed = parse_swf(&emitted).expect("reparse");
    assert!(verify_container(&reparsed, "main").ok);
    assert_eq!(reparsed.tags.len(), container.tags.len());

    // Re-emitting reparsed clean container yields identical blake3 body hash
    let (emitted2, stats2) = emit_swf(&reparsed, &EmitOptions::default()).expect("emit2");
    assert_eq!(stats2.dirty_tags_reencoded, 0);
    let reparsed2 = parse_swf(&emitted2).expect("reparse2");
    assert_eq!(reparsed2.raw.content_hash, reparsed.raw.content_hash);
}

#[test]
fn zws_non_eopm_raw_lzma1_fallback_and_header_length_spec() {
    // 9-byte uncompressed SWF body:
    // RECT(0,0,0,0) = [0x00], fps = 24.0 ([0x00, 0x18]), frame_count = 1 ([0x01, 0x00]),
    // ShowFrame = [0x40, 0x00], End = [0x00, 0x00].
    let expected_body: &[u8] = &[0x00, 0x00, 0x18, 0x01, 0x00, 0x40, 0x00, 0x00, 0x00];
    // Raw LZMA1 literal stream WITHOUT EOPM marker (writeEndMark = 0), rejected when header size is u64::MAX,
    // requiring the exact uncompressed_body_len fallback in decode_zws_lzma1:
    let lzma_props: [u8; 5] = [0x5D, 0x00, 0x10, 0x00, 0x00];
    let raw_lzma_no_eopm: [u8; 14] = [
        0x00, 0x00, 0x00, 0x04, 0xAF, 0x27, 0x6B, 0xB9, 0xB6, 0x38, 0x00, 0x00, 0x00, 0x00,
    ];

    let uncompressed_file_len: u32 = 8 + expected_body.len() as u32;
    let compressed_data_len: u32 = raw_lzma_no_eopm.len() as u32; // strictly excludes 12B ZWS hdr + 5B props!

    let mut zws = Vec::with_capacity(17 + raw_lzma_no_eopm.len());
    zws.extend_from_slice(b"ZWS");
    zws.push(15);
    zws.extend_from_slice(&uncompressed_file_len.to_le_bytes());
    zws.extend_from_slice(&compressed_data_len.to_le_bytes());
    zws.extend_from_slice(&lzma_props);
    zws.extend_from_slice(&raw_lzma_no_eopm);
    assert_eq!(zws.len() - 17, compressed_data_len as usize);

    let container = parse_swf(&zws).expect("parse non-EOPM ZWS");
    assert_eq!(container.header.compression, Compression::Lzma);
    assert_eq!(container.raw.as_slice(), expected_body);
    assert_eq!(container.header.frame_rate_fixed8, 24 << 8);
    assert_eq!(container.header.frame_count, 1);
    assert!(verify_container(&container, "zws_no_eopm").ok);

    // Off-by-5 compressed_data_length (erroneously counting 5-byte lzma_props) must be rejected as out-of-bounds:
    let mut bad_zws = zws.clone();
    bad_zws[8..12].copy_from_slice(&(compressed_data_len + 5).to_le_bytes());
    assert!(matches!(
        parse_swf(&bad_zws),
        Err(SwfError::ContainerCorrupt { .. })
    ));

    // Truncated CWS and FWS must also be rejected cleanly:
    let bad_cws = b"CWS\x0A\x20\x00\x00\x00\x78\x9C\xFF";
    assert!(matches!(
        parse_swf(bad_cws),
        Err(SwfError::ContainerCorrupt { .. })
    ));
    let bad_fws = b"FWS\x0A\x40\x00\x00\x00\x00\x00";
    assert!(matches!(
        parse_swf(bad_fws),
        Err(SwfError::ContainerCorrupt { .. })
    ));
}

#[test]
fn matrix_and_cxform_zero_active_fields_and_negative_extremes() {
    // 1. Identity MATRIX encodes to single 0x00 byte (HasScale=0, HasRotate=0, NTranslateBits=0)
    let mut w_id = BitWriter::new();
    w_id.write_matrix(&Matrix2D::IDENTITY).expect("identity matrix");
    assert_eq!(w_id.into_bytes(), vec![0x00]);

    // 2. Zero-scale MATRIX (a=0, d=0) must emit NScaleBits=1 (not 0) per Adobe SWF bit-width rule
    let zero_scale = Matrix2D {
        a: Fixed16::ZERO,
        d: Fixed16::ZERO,
        ..Matrix2D::IDENTITY
    };
    let mut w_zs = BitWriter::new();
    w_zs.write_matrix(&zero_scale).expect("zero scale matrix");
    let zs_bytes = w_zs.into_bytes();
    let mut r_check = BitReader::new(&zs_bytes, 0);
    assert!(r_check.read_bit().unwrap()); // HasScale = 1
    assert_eq!(r_check.read_ub(5).unwrap(), 1); // NScaleBits = 1
    let mut r_zs = BitReader::new(&zs_bytes, 0);
    assert_eq!(r_zs.read_matrix().expect("read zero scale"), zero_scale);

    // 3. Extreme 31-bit signed negative/positive scale, skew, and translate round-trip
    let extreme_m = Matrix2D {
        a: Fixed16::from_raw(-(1 << 30)),
        b: Fixed16::from_raw(-1),
        c: Fixed16::from_raw((1 << 30) - 1),
        d: Fixed16::from_raw(-65536),
        tx: Twips(-(1 << 30)),
        ty: Twips((1 << 30) - 1),
    };
    let mut w_ex = BitWriter::new();
    w_ex.write_matrix(&extreme_m).expect("extreme 31-bit matrix");
    let ex_bytes = w_ex.into_bytes();
    let mut r_ex = BitReader::new(&ex_bytes, 0);
    assert_eq!(r_ex.read_matrix().expect("read extreme matrix"), extreme_m);

    // 4. 32-bit i32::MIN scale exceeds SWF UB[5] max width (31) -> clean EncodeError
    let overflow_m = Matrix2D {
        a: Fixed16::from_raw(i32::MIN),
        ..Matrix2D::IDENTITY
    };
    let mut w_ov = BitWriter::new();
    assert!(matches!(
        w_ov.write_matrix(&overflow_m),
        Err(SwfError::EncodeError(_))
    ));

    // 5. CXFORM: Identity (1 byte 0x00), all-zero multipliers (Nbits=1), and negative extremes
    let mut w_cx_id = BitWriter::new();
    w_cx_id
        .write_cxform(&ColorTransform::IDENTITY, true)
        .expect("identity cxform");
    assert_eq!(w_cx_id.into_bytes(), vec![0x00]);

    let zero_mult_cx = ColorTransform {
        r_mult: 0,
        g_mult: 0,
        b_mult: 0,
        a_mult: 0,
        r_add: 0,
        g_add: 0,
        b_add: 0,
        a_add: 0,
    };
    let mut w_zm = BitWriter::new();
    w_zm.write_cxform(&zero_mult_cx, true).expect("zero mult cxform");
    let zm_bytes = w_zm.into_bytes();
    let mut r_zm_hdr = BitReader::new(&zm_bytes, 0);
    assert!(!r_zm_hdr.read_bit().unwrap()); // HasAdd = 0
    assert!(r_zm_hdr.read_bit().unwrap()); // HasMult = 1
    assert_eq!(r_zm_hdr.read_ub(4).unwrap(), 1); // Nbits = 1
    let mut r_zm = BitReader::new(&zm_bytes, 0);
    assert_eq!(r_zm.read_cxform(true).expect("read zero mult cx"), zero_mult_cx);

    let neg_cx = ColorTransform {
        r_mult: -256,
        g_mult: -1,
        b_mult: 16383,
        a_mult: -16384,
        r_add: -255,
        g_add: -1,
        b_add: 255,
        a_add: -128,
    };
    let mut w_neg = BitWriter::new();
    w_neg.write_cxform(&neg_cx, true).expect("negative cxform");
    let neg_bytes = w_neg.into_bytes();
    let mut r_neg = BitReader::new(&neg_bytes, 0);
    assert_eq!(r_neg.read_cxform(true).expect("read negative cx"), neg_cx);
}

#[test]
fn nested_define_sprite_dirty_bubbling_without_outer_dirty_flag_and_direct_body_encode() {
    // Build a 2-level nested DefineSprite in raw SWF bytes so all parsed TagSlots start clean
    // (dirty == false, sub_tags_dirty == false, origin == Some(_)).
    let mut inner_sprite_body = Vec::new();
    inner_sprite_body.extend_from_slice(&3u16.to_le_bytes()); // inner sprite id = 3
    inner_sprite_body.extend_from_slice(&1u16.to_le_bytes()); // frame_count = 1
    push_raw_tag(&mut inner_sprite_body, tag_code::FRAME_LABEL, b"leaf_v1\0", false);
    push_raw_tag(&mut inner_sprite_body, tag_code::DO_ACTION, &[0x00], true); // ForcedLong sibling!
    push_raw_tag(&mut inner_sprite_body, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut inner_sprite_body, tag_code::END, &[], false);

    let mut outer_sprite_body = Vec::new();
    outer_sprite_body.extend_from_slice(&2u16.to_le_bytes()); // outer sprite id = 2
    outer_sprite_body.extend_from_slice(&1u16.to_le_bytes()); // frame_count = 1
    push_raw_tag(&mut outer_sprite_body, tag_code::DEFINE_SPRITE, &inner_sprite_body, true);
    push_raw_tag(&mut outer_sprite_body, tag_code::FRAME_LABEL, b"outer_lbl\0", false);
    push_raw_tag(&mut outer_sprite_body, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut outer_sprite_body, tag_code::END, &[], false);

    let mut raw_tags = Vec::new();
    push_raw_tag(&mut raw_tags, tag_code::DEFINE_SPRITE, &outer_sprite_body, true);
    push_raw_tag(&mut raw_tags, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut raw_tags, tag_code::END, &[], false);

    let swf = build_raw_swf(Compression::None, 9, None, 24 << 8, 1, &raw_tags, &[]);
    let clean = parse_swf(&swf).expect("parse nested sprites");
    assert!(!clean.tags[0].needs_reencode_in(clean.raw.as_slice()));

    // Case A: Mutate deep inner leaf sub-tag WITHOUT setting outer/inner slot.dirty or sub_tags_dirty!
    let mut c_leaf = clean.clone();
    {
        let outer = c_leaf.sprite_mut(CharacterId(2)).expect("outer sprite");
        assert!(!outer.sub_tags_dirty);
        if let TagPayload::Parsed(ref mut inner_box) = outer.sub_tags[0].payload {
            if let TypedTag::DefineSprite(ref mut inner) = *std::sync::Arc::make_mut(inner_box) {
                inner.sub_tags[0].dirty = true;
                if let TagPayload::Parsed(ref mut leaf_box) = inner.sub_tags[0].payload {
                    if let TypedTag::FrameLabel(ref mut fl) = *std::sync::Arc::make_mut(leaf_box) {
                        fl.name = SwfString::from_utf8("leaf_v2_mutated");
                    }
                }
                // Deliberately keep inner.sub_tags_dirty = false and outer.sub_tags_dirty = false!
            }
        }
    }
    assert!(!c_leaf.tags[0].dirty);
    assert!(c_leaf.tags[0].needs_reencode());
    assert!(c_leaf.tags[0].needs_reencode_in(c_leaf.raw.as_slice()));

    // Also verify encode_typed_tag_body directly supports TypedTag::DefineSprite (used by afdec-graph & afdec-avm1)
    if let TagPayload::Parsed(ref outer_typed) = c_leaf.tags[0].payload {
        let mut direct_sprite_buf = Vec::new();
        encode_typed_tag_body(
            outer_typed,
            c_leaf.raw.as_slice(),
            c_leaf.header.version,
            &mut direct_sprite_buf,
        )
        .expect("direct encode_typed_tag_body on DefineSprite");
        assert!(!direct_sprite_buf.is_empty());
        assert!(direct_sprite_buf
            .windows(b"leaf_v2_mutated".len())
            .any(|w| w == b"leaf_v2_mutated"));
    }

    let (emitted_leaf, stats_leaf) = emit_swf(&c_leaf, &EmitOptions::default()).expect("emit leaf");
    assert_eq!(stats_leaf.dirty_tags_reencoded, 3); // leaf + inner sprite + outer sprite
    let reparsed_leaf = parse_swf(&emitted_leaf).expect("reparse leaf");
    let outer_after = reparsed_leaf.sprite(CharacterId(2)).unwrap();
    if let TagPayload::Parsed(ref inner_box) = outer_after.sub_tags[0].payload {
        if let TypedTag::DefineSprite(ref inner) = **inner_box {
            // ForcedLong sibling sub_tag[1] remained ForcedLong verbatim!
            assert_eq!(inner.sub_tags[1].header_encoding, HeaderEncoding::ForcedLong);
            if let TagPayload::Parsed(ref leaf_box) = inner.sub_tags[0].payload {
                if let TypedTag::FrameLabel(ref fl) = **leaf_box {
                    assert_eq!(fl.name.as_str(), "leaf_v2_mutated");
                } else {
                    panic!("expected inner FrameLabel");
                }
            }
        }
    }

    // Case B: Delete a clean sub-tag from outer sprite WITHOUT setting slot.dirty or sub_tags_dirty!
    let mut c_del = clean.clone();
    {
        let outer = c_del.sprite_mut(CharacterId(2)).unwrap();
        let removed = outer.sub_tags.remove(1); // remove clean "outer_lbl" FrameLabel
        assert_eq!(removed.code, tag_code::FRAME_LABEL);
        assert!(!outer.sub_tags_dirty);
    }
    assert!(!c_del.tags[0].dirty);
    assert!(c_del.tags[0].needs_reencode());
    let (emitted_del, _) = emit_swf(&c_del, &EmitOptions::default()).expect("emit deleted subtag");
    let reparsed_del = parse_swf(&emitted_del).expect("reparse deleted subtag");
    assert_eq!(reparsed_del.sprite(CharacterId(2)).unwrap().sub_tags.len(), 3);

    // Case C: Modify DefineSprite.frame_count directly WITHOUT setting slot.dirty or sub_tags_dirty!
    let mut c_fc = clean.clone();
    c_fc.sprite_mut(CharacterId(2)).unwrap().frame_count = 9;
    assert!(!c_fc.tags[0].dirty);
    assert!(c_fc.tags[0].needs_reencode_in(c_fc.raw.as_slice()));
    let (emitted_fc, _) = emit_swf(&c_fc, &EmitOptions::default()).expect("emit frame_count edit");
    let reparsed_fc = parse_swf(&emitted_fc).expect("reparse frame_count edit");
    assert_eq!(reparsed_fc.sprite(CharacterId(2)).unwrap().frame_count, 9);
}

#[test]
fn header_fps_frame_count_preserve_rect_and_tier1_tier2_hardening_guards() {
    // 1. Non-minimal 11-byte RECT preserved when updating FPS or frame_count via setters
    let mut non_minimal_rect = BitWriter::new();
    non_minimal_rect.write_ub(20, 5);
    for v in [0, 100, 0, 100] {
        non_minimal_rect.write_sb(v, 20);
    }
    let rect_bytes = non_minimal_rect.into_bytes();
    assert_eq!(rect_bytes.len(), 11);

    let mut raw_tags = Vec::new();
    // Tier-2 Opaque defining tags: DefineSound(14) id=7, DefineVideoStream(60) id=25, DefineFont4(91) id=42
    push_raw_tag(
        &mut raw_tags,
        tag_code::DEFINE_SOUND,
        &[7, 0, 0x3F, 1, 0, 0, 0],
        false,
    );
    push_raw_tag(
        &mut raw_tags,
        tag_code::DEFINE_VIDEO_STREAM,
        &[25, 0, 1, 0, 160, 0, 120, 0, 0, 2],
        false,
    );
    push_raw_tag(
        &mut raw_tags,
        tag_code::DEFINE_FONT4,
        b"\x2A\x00\x00CFFFont\0",
        false,
    );
    push_raw_tag(&mut raw_tags, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut raw_tags, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut raw_tags, tag_code::END, &[], false);

    let swf = build_raw_swf(
        Compression::None,
        10,
        Some(&rect_bytes),
        24 << 8,
        1,
        &raw_tags,
        &[],
    );
    let mut container = parse_swf(&swf).expect("parse");

    // Verify CharacterIdAllocator marked all Tier-2 Opaque audio/video/font IDs as occupied!
    assert!(container.allocator.is_used(CharacterId(7)));
    assert!(container.allocator.is_used(CharacterId(25)));
    assert!(container.allocator.is_used(CharacterId(42)));
    assert_eq!(container.allocator.allocate(), Some(CharacterId(43)));

    // Updating FPS and frame_count does NOT compact the 11-byte non-minimal RECT
    container.header.set_fps(60.0);
    container.header.set_frame_count(2);
    assert!(!container.header.dirty);
    let (body_after_fps, _) =
        emit_uncompressed_body(&container, &EmitOptions::default()).expect("emit after fps");
    assert_eq!(&body_after_fps[..11], &rect_bytes[..]);
    let reparsed_fps = parse_swf(
        &compress_swf_container(Compression::None, 10, &body_after_fps, 6).expect("wrap"),
    )
    .expect("reparse fps");
    assert_eq!(reparsed_fps.header.frame_rate_fixed8, 60 << 8);
    assert_eq!(reparsed_fps.header.frame_count, 2);
    assert_eq!(
        reparsed_fps.header.raw_frame_size_span.map(|s| s.len()),
        Some(11)
    );
    assert!(verify_container(&reparsed_fps, "main").ok);

    // 2. DefineText auto-widens glyph_bits / advance_bits on mutated wide/negative glyphs (no silent truncation!)
    let wide_text = TypedTag::DefineText(DefineTextTag {
        has_alpha: false,
        id: CharacterId(50),
        bounds: Rect::new(Twips(0), Twips(1000), Twips(0), Twips(400)),
        matrix: Matrix2D::IDENTITY,
        glyph_bits: 2,   // too narrow for 511!
        advance_bits: 4, // too narrow for -400!
        records: vec![TextRecord {
            raw_flags_hi: 0x00, // legacy 0x00 high nibble preserved when low nibble != 0
            font_id: None,
            color: Some(Rgba::new(255, 0, 128, 255)),
            x_offset: Some(-20),
            y_offset: None,
            text_height: None,
            glyphs: vec![GlyphEntry {
                glyph_index: 511,
                glyph_advance: -400,
            }],
        }],
    });
    let mut text_buf = Vec::new();
    encode_typed_tag_body(&wide_text, &[], 10, &mut text_buf).expect("encode wide DefineText");

    // 3. PlaceObject3 with stale has_class_name_flag=true after clearing class_name=None stays aligned
    let po3_stale = TypedTag::PlaceObject3(PlaceObject3Tag {
        is_move: true,
        depth: 5,
        has_image: false,
        has_class_name_flag: true, // stale flag with class_name = None!
        reserved_flags2_hi: 0,
        class_name: None,
        character_id: None,
        matrix: Some(Matrix2D {
            tx: Twips(320),
            ty: Twips(-160),
            ..Matrix2D::IDENTITY
        }),
        color_transform: None,
        ratio: None,
        name: Some(SwfString::from_utf8("hero_mc")),
        clip_depth: None,
        surface_filter_list: None,
        blend_mode: None,
        bitmap_cache: None,
        visible: None,
        background_color: None,
        clip_actions: None,
    });
    let mut c_guard = SwfContainer {
        header: SwfHeader {
            compression: Compression::None,
            version: 10,
            frame_size: Rect::new(Twips(0), Twips(2000), Twips(0), Twips(2000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 24 << 8,
            frame_count: 1,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: vec![
            TagSlot::new_parsed(TagSlotId(0), wide_text),
            TagSlot::new_parsed(TagSlotId(1), po3_stale),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
        ],
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: CharacterIdAllocator::new(),
    };
    let (guard_swf, _) = emit_swf(&c_guard, &EmitOptions::default()).expect("emit guard swf");
    let guard_reparsed = parse_swf(&guard_swf).expect("reparse guard swf");
    match &guard_reparsed.tags[0].payload {
        TagPayload::Parsed(t) => match &**t {
            TypedTag::DefineText(dt) => {
                assert_eq!(dt.records[0].raw_flags_hi, 0x00);
                assert_eq!(dt.records[0].glyphs[0].glyph_index, 511);
                assert_eq!(dt.records[0].glyphs[0].glyph_advance, -400);
            }
            other => panic!("expected DefineText, got {other:?}"),
        },
        _ => panic!("expected parsed DefineText"),
    }
    match &guard_reparsed.tags[1].payload {
        TagPayload::Parsed(t) => match &**t {
            TypedTag::PlaceObject3(p3) => {
                assert!(!p3.has_class_name_flag);
                assert_eq!(p3.class_name, None);
                assert_eq!(p3.name.as_ref().map(|s| s.as_str()), Some("hero_mc"));
                assert_eq!(p3.matrix.map(|m| (m.tx, m.ty)), Some((Twips(320), Twips(-160))));
            }
            other => panic!("expected PlaceObject3, got {other:?}"),
        },
        _ => panic!("expected parsed PlaceObject3"),
    }

    // 4. SWF 5 ClipActions with SWF 6+ CLIP_EVENT_KEY_PRESS must return EncodeError
    c_guard.header.version = 5;
    let bad_swf5_po2 = TypedTag::PlaceObject2(PlaceObject2Tag {
        is_move: true,
        depth: 1,
        character_id: None,
        matrix: None,
        color_transform: None,
        ratio: None,
        name: None,
        clip_depth: None,
        clip_actions: Some(ClipActions {
            reserved: 0,
            all_event_flags: CLIP_EVENT_KEY_PRESS,
            records: vec![ClipActionRecord {
                event_flags: CLIP_EVENT_KEY_PRESS,
                key_code: Some(b'a'),
                action_bytes: PayloadSlice::from_owned(vec![0x00]),
            }],
        }),
    });
    let mut bad_buf = Vec::new();
    assert!(matches!(
        encode_typed_tag_body(&bad_swf5_po2, &[], 5, &mut bad_buf),
        Err(SwfError::EncodeError(_))
    ));
}

#[test]
fn cws_requires_exact_length_and_a_complete_zlib_stream() {
    let good = build_raw_swf(Compression::Zlib, 14, None, 24 << 8, 1, &[64, 0, 0, 0], &[]);
    assert!(parse_swf(&good).is_ok());
    let len = u32::from_le_bytes(good[4..8].try_into().unwrap());
    for declared in [len - 1, len + 1, u32::MAX] {
        let mut changed = good.clone();
        changed[4..8].copy_from_slice(&declared.to_le_bytes());
        assert!(parse_swf(&changed).is_err());
    }
    assert!(parse_swf(&good[..good.len() - 1]).is_err());

    // Corrupting the 4-byte Adler32 trailer of an outer CWS container (even after emitting
    // 100% of declared uncompressed body bytes) MUST strictly fail.
    let mut bad_adler_cws = good.clone();
    let last_idx = bad_adler_cws.len() - 1;
    bad_adler_cws[last_idx] ^= 0xFF;
    assert!(
        parse_swf(&bad_adler_cws).is_err(),
        "CWS outer container must reject corrupted Adler32 trailer"
    );
}

#[test]
fn embedded_bitmap_zlib_payload_recovers_full_pixels_with_corrupt_adler32_only() {
    use afdec_swf::{compress_zlib_payload, decompress_zlib_payload};

    // 4x4 32-bit ARGB pixel buffer (64 bytes)
    let pixels: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
    let valid_zlib = compress_zlib_payload(&pixels, 6).expect("compress zlib bitmap payload");
    assert_eq!(
        decompress_zlib_payload(&valid_zlib, pixels.len()).expect("clean zlib payload"),
        pixels
    );

    // 1. Corrupting the trailing 4-byte Adler32 checksum after full pixel emission recovers cleanly
    let mut bad_adler = valid_zlib.clone();
    let n = bad_adler.len();
    bad_adler[n - 1] ^= 0xFF;
    bad_adler[n - 2] ^= 0x55;
    let recovered = decompress_zlib_payload(&bad_adler, pixels.len())
        .expect("full-pixel bitmap payload with corrupted Adler32 must recover");
    assert_eq!(recovered, pixels);

    // 2. Truncating the trailing 4-byte Adler32 trailer after full pixel emission also recovers cleanly
    let truncated_adler = &valid_zlib[..valid_zlib.len() - 4];
    let recovered_trunc = decompress_zlib_payload(truncated_adler, pixels.len())
        .expect("full-pixel bitmap payload with truncated Adler32 must recover");
    assert_eq!(recovered_trunc, pixels);

    // 3. Mid-stream corruption / insufficient pixels (`produced < max_output_bytes`) MUST still fail
    assert!(
        decompress_zlib_payload(&bad_adler, pixels.len() + 4).is_err(),
        "corrupted Zlib stream that has not produced full max_output_bytes must fail"
    );
    assert!(
        decompress_zlib_payload(&[0x78, 0x9C, 0xFF, 0x00, 0x00], pixels.len()).is_err(),
        "corrupted deflate block before emitting max_output_bytes must fail"
    );
}

#[test]
fn window4_mandatory_long_headers_zws_version_shape_bitmaps_and_fws_bound() {
    use afdec_swf::tag::decode::extract_opaque_dependencies;
    use afdec_swf::tag::{DefineBinaryDataTag, DefineBitsLosslessTag};
    use afdec_swf::compress_zlib_payload;

    // 1. P0-1: < 63-byte streaming asset tags MUST always emit 6-byte ForcedLong RecordHeaders
    let small_zlib = compress_zlib_payload(&[255, 255, 0, 0], 6).expect("compress 1x1 argb");
    let mut lossless_slot = TagSlot::new_parsed(
        TagSlotId(0),
        TypedTag::DefineBitsLossless(DefineBitsLosslessTag {
            has_alpha: true,
            id: CharacterId(1),
            bitmap_format: 5,
            width: 1,
            height: 1,
            bitmap_color_table_size: None,
            zlib_bitmap_data: PayloadSlice::from_owned(small_zlib),
        }),
    );
    assert_eq!(lossless_slot.header_encoding, HeaderEncoding::ForcedLong);
    // Even if a caller manually forces Short on a dirty mandatory-long tag, write_record_header upgrades it
    lossless_slot.header_encoding = HeaderEncoding::Short;

    let bin_slot = TagSlot::new_parsed(
        TagSlotId(1),
        TypedTag::DefineBinaryData(DefineBinaryDataTag {
            id: CharacterId(2),
            reserved: 0,
            data: PayloadSlice::from_owned(vec![1, 2, 3, 4]),
        }),
    );
    let jpeg_tbl_slot = TagSlot::new_parsed(
        TagSlotId(2),
        TypedTag::JpegTables(PayloadSlice::from_owned(Vec::new())),
    );
    let container = SwfContainer {
        header: SwfHeader {
            compression: Compression::None,
            version: 10,
            frame_size: Rect::new(Twips(0), Twips(1000), Twips(0), Twips(1000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 24 << 8,
            frame_count: 1,
            dirty: true,
        },
        raw: RawSwfBuffer::new(Vec::new()),
        tags: vec![
            lossless_slot,
            bin_slot,
            jpeg_tbl_slot,
            TagSlot::new_parsed(TagSlotId(3), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(4), TypedTag::End),
        ],
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: CharacterIdAllocator::new(),
    };
    let (emitted, _) = emit_swf(&container, &EmitOptions::default()).expect("emit forced long");
    let reparsed = parse_swf(&emitted).expect("reparse forced long");
    for idx in 0..3 {
        assert_eq!(
            reparsed.tags[idx].header_encoding,
            HeaderEncoding::ForcedLong,
            "tag idx {idx} (code {}) must use 6-byte long header",
            reparsed.tags[idx].code
        );
        assert_eq!(reparsed.tags[idx].origin.unwrap().header_span.len(), 6);
    }

    // 2. P0-6: ZWS auto-upgrades SWF v9 -> v13 and rejects legacy SWF v6
    let (zws_v9, _) = emit_swf(
        &reparsed,
        &EmitOptions {
            target_compression: Some(Compression::Lzma),
            ..EmitOptions::default()
        },
    )
    .expect("emit ZWS from v10");
    assert_eq!(&zws_v9[0..3], b"ZWS");
    assert_eq!(zws_v9[3], 13, "ZWS must bump version < 13 up to 13");
    assert!(
        compress_swf_container(Compression::Lzma, 6, &emitted[8..], 6).is_err(),
        "ZWS must reject legacy SWF version < 7"
    );

    // 3. P0-4 / P1-1: PlaceObject4 opaque dep reads CharacterId at [4..6], not [0..2] flags
    let (def_id, ref_ids) = extract_opaque_dependencies(94, &[0x06, 0x00, 0x01, 0x00, 0x2A, 0x00]);
    assert_eq!(def_id, None);
    assert_eq!(ref_ids, vec![CharacterId(42)]);

    // 4. P1-1: DefineShape4 bitmap scan finds initial fill (#10), LINESTYLE2 HasFillFlag (#20), and StateNewStyles (#30)
    let mut sw = BitWriter::new();
    // Initial FILLSTYLEARRAY: 1 clipped bitmap fill (0x41) referencing #10
    sw.write_u8(1);
    sw.write_u8(0x41);
    sw.write_u16(10);
    sw.write_matrix(&Matrix2D::IDENTITY).unwrap();
    // Initial LINESTYLEARRAY (LINESTYLE2): 1 entry with HasFillFlag=1 referencing #20
    sw.write_u8(1);
    sw.write_u16(20); // width
    sw.write_ub(0, 2); // start_cap
    sw.write_ub(0, 2); // join = Round
    sw.write_bit(true); // has_fill_flag = 1
    sw.write_ub(0, 11); // rest of flags
    sw.write_u8(0x41);
    sw.write_u16(20);
    sw.write_matrix(&Matrix2D::IDENTITY).unwrap();
    // NumFillBits=1, NumLineBits=1
    sw.write_u8(0x11);
    // StyleChangeRecord with StateNewStyles=1 (flags = 0x10) introducing bitmap #30
    sw.write_bit(false);
    sw.write_ub(0x10, 5);
    sw.align_byte();
    sw.write_u8(1);
    sw.write_u8(0x41);
    sw.write_u16(30);
    sw.write_matrix(&Matrix2D::IDENTITY).unwrap();
    sw.write_u8(0); // 0 line styles
    sw.write_u8(0x10); // NumFillBits=1, NumLineBits=0
    // EndShapeRecord (type=0, flags=0)
    sw.write_bit(false);
    sw.write_ub(0, 5);
    sw.align_byte();
    let sw_bytes = sw.into_bytes();

    let mut shape4_body = BitWriter::new();
    shape4_body.write_u16(50);
    shape4_body
        .write_rect(&Rect::new(Twips(0), Twips(200), Twips(0), Twips(200)))
        .unwrap();
    shape4_body
        .write_rect(&Rect::new(Twips(0), Twips(200), Twips(0), Twips(200)))
        .unwrap();
    shape4_body.write_u8(0); // shape4_flags
    let mut shape4_raw = shape4_body.into_bytes();
    shape4_raw.extend_from_slice(&sw_bytes);
    let mut tags_for_shape = Vec::new();
    push_raw_tag(&mut tags_for_shape, tag_code::DEFINE_SHAPE4, &shape4_raw, true);
    push_raw_tag(&mut tags_for_shape, tag_code::SHOW_FRAME, &[], false);
    push_raw_tag(&mut tags_for_shape, tag_code::END, &[], false);
    let shape_swf = build_raw_swf(Compression::None, 9, None, 24 << 8, 1, &tags_for_shape, &[]);
    let parsed_shape_swf = parse_swf(&shape_swf).expect("parse shape4 swf");
    assert_eq!(
        parsed_shape_swf.tags[0].shape_bitmap_refs(),
        vec![CharacterId(10), CharacterId(20), CharacterId(30)]
    );

    // 5. P2-3: FWS without End(0) + external footer bytes past declared uncompressed_file_length
    let mut no_end_tags = Vec::new();
    push_raw_tag(&mut no_end_tags, tag_code::SHOW_FRAME, &[], false);
    let mut fws_no_end = build_raw_swf(Compression::None, 9, None, 24 << 8, 1, &no_end_tags, &[]);
    fws_no_end.extend_from_slice(b"EXTERNAL_EXE_FOOTER");
    let parsed_bounded = parse_swf(&fws_no_end).expect("parse FWS bounded by declared_len");
    assert_eq!(parsed_bounded.tags.len(), 1);
    assert_eq!(parsed_bounded.tags[0].code, tag_code::SHOW_FRAME);
    assert_eq!(
        parsed_bounded
            .trailing_bytes
            .as_ref()
            .map(|t| t.as_slice(parsed_bounded.raw.as_slice())),
        Some(&b"EXTERNAL_EXE_FOOTER"[..])
    );
}
