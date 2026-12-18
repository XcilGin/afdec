//! Strictly read-only real commercial game SWF corpus lossless round-trip verification.
//!
//! Reads all `.swf` files under `AFDEC_CORPUS_DIR` into memory ONLY
//! (never writes, creates, or modifies any file outside memory) and asserts for 100% of files:
//! 1. `parse_swf` succeeds with zero errors;
//! 2. `verify_container` passes with `ok == true` (zero Error diagnostics);
//! 3. `emit_swf` (clean, zero dirty marks) succeeds with `dirty_tags_reencoded == 0`;
//! 4. Re-parsing the emitted SWF yields an uncompressed payload whose BLAKE3 hash is 100%
//!    byte-for-byte identical to the original file's uncompressed payload hash.

use afdec_swf::tag::{ClipActions, TagPayload, TagSlot, TypedTag};
use afdec_swf::{
    emit_swf, parse_swf, verify_container, Compression, EmitOptions, PayloadSlice,
};
use std::fs;
use std::path::{Path, PathBuf};

fn resolve_corpus_dir() -> Option<PathBuf> {
    let raw = std::env::var_os("AFDEC_CORPUS_DIR")?;
    let p = PathBuf::from(raw);
    p.is_dir().then_some(p)
}

fn collect_swf_files_readonly(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read corpus directory {}: {e}", dir.display()));
    let mut paths: Vec<PathBuf> = entries
        .map(|entry| entry.expect("dir entry").path())
        .collect();
    paths.sort();

    for path in paths {
        let meta = fs::metadata(&path)
            .unwrap_or_else(|e| panic!("failed to stat {}: {e}", path.display()));
        if meta.is_dir() {
            collect_swf_files_readonly(&path, out);
        } else if meta.is_file() {
            let is_swf = path
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("swf"))
                .unwrap_or(false);
            if is_swf {
                out.push(path);
            }
        }
    }
}

#[test]
fn real_commercial_swf_corpus_lossless_roundtrip() {
    let Some(root) = resolve_corpus_dir() else {
        eprintln!("[corpus_roundtrip] Skipping commercial roundtrip: AFDEC_CORPUS_DIR not present");
        return;
    };
    let root = root.as_path();

    let mut swf_paths = Vec::new();
    collect_swf_files_readonly(root, &mut swf_paths);
    if swf_paths.is_empty() {
        eprintln!("[corpus_roundtrip] Skipping: 0 SWF files in {}", root.display());
        return;
    }

    let mut total_bytes: u64 = 0;
    let mut total_tags: usize = 0;

    for path in &swf_paths {
        let raw_bytes = fs::read(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        total_bytes += raw_bytes.len() as u64;

        let container = parse_swf(&raw_bytes)
            .unwrap_or_else(|e| panic!("parse_swf failed for {}: {e}", path.display()));
        let orig_hash = container.raw.content_hash;
        let orig_body_len = container.raw.len();
        total_tags += container.tags.len();

        let report = verify_container(&container, "corpus");
        assert!(
            report.ok,
            "verify_container failed for {} with {} errors: {:#?}",
            path.display(),
            report.error_count(),
            report.diagnostics
        );

        let (emitted_swf, stats) = emit_swf(&container, &EmitOptions::default())
            .unwrap_or_else(|e| panic!("emit_swf failed for {}: {e}", path.display()));
        assert_eq!(
            stats.dirty_tags_reencoded,
            0,
            "clean emit re-encoded dirty tags for {}",
            path.display()
        );

        let reparsed = parse_swf(&emitted_swf)
            .unwrap_or_else(|e| panic!("re-parse failed for {}: {e}", path.display()));
        assert_eq!(
            reparsed.raw.len(),
            orig_body_len,
            "uncompressed body length mismatch for {}",
            path.display()
        );
        assert_eq!(
            reparsed.raw.content_hash,
            orig_hash,
            "BLAKE3 uncompressed payload hash mismatch for {}",
            path.display()
        );
    }

    eprintln!(
        "Corpus lossless round-trip PASSED: {} SWF files, {} root tags, {:.2} MiB total (100% BLAKE3 byte-identical).",
        swf_paths.len(),
        total_tags,
        total_bytes as f64 / (1024.0 * 1024.0)
    );
}

fn mark_slot_dirty_recursive(slot: &mut TagSlot) -> usize {
    slot.dirty = true;
    let mut count = 1usize;
    if let TagPayload::Parsed(ref mut typed) = slot.payload {
        if matches!(&**typed, TypedTag::DefineSprite(_)) {
            if let TypedTag::DefineSprite(ref mut sprite) = *std::sync::Arc::make_mut(typed) {
                sprite.sub_tags_dirty = true;
                for sub in &mut sprite.sub_tags {
                    count += mark_slot_dirty_recursive(sub);
                }
            }
        }
    }
    count
}

fn assert_slice_eq(a: &PayloadSlice, raw_a: &[u8], b: &PayloadSlice, raw_b: &[u8], ctx: &str) {
    assert_eq!(
        a.as_slice(raw_a),
        b.as_slice(raw_b),
        "PayloadSlice byte mismatch at {ctx}"
    );
}

fn assert_clip_actions_eq(
    a: &Option<ClipActions>,
    raw_a: &[u8],
    b: &Option<ClipActions>,
    raw_b: &[u8],
    ctx: &str,
) {
    match (a, b) {
        (None, None) => {}
        (Some(ca), Some(cb)) => {
            assert_eq!(ca.reserved, cb.reserved, "ClipActions.reserved at {ctx}");
            assert_eq!(
                ca.all_event_flags, cb.all_event_flags,
                "ClipActions.all_event_flags at {ctx}"
            );
            assert_eq!(
                ca.records.len(),
                cb.records.len(),
                "ClipActions.records.len() at {ctx}"
            );
            for (ra, rb) in ca.records.iter().zip(cb.records.iter()) {
                assert_eq!(ra.event_flags, rb.event_flags, "ClipActionRecord.event_flags at {ctx}");
                assert_eq!(ra.key_code, rb.key_code, "ClipActionRecord.key_code at {ctx}");
                assert_slice_eq(&ra.action_bytes, raw_a, &rb.action_bytes, raw_b, ctx);
            }
        }
        _ => panic!("ClipActions presence mismatch at {ctx}"),
    }
}

fn assert_slot_semantically_eq(
    a: &TagSlot,
    raw_a: &[u8],
    b: &TagSlot,
    raw_b: &[u8],
    ctx: &str,
) {
    assert_eq!(a.code, b.code, "tag code mismatch at {ctx}");
    assert_eq!(
        a.defined_ids(),
        b.defined_ids(),
        "defined_ids mismatch at {ctx}"
    );
    assert_eq!(
        a.referenced_ids(),
        b.referenced_ids(),
        "referenced_ids mismatch at {ctx}"
    );

    match (&a.payload, &b.payload) {
        (
            TagPayload::Opaque {
                span: sa,
                owned: oa,
                defined_id: da,
                referenced_ids: ra,
            },
            TagPayload::Opaque {
                span: sb,
                owned: ob,
                defined_id: db,
                referenced_ids: rb,
            },
        ) => {
            assert_eq!(da, db, "Opaque defined_id at {ctx}");
            assert_eq!(ra, rb, "Opaque referenced_ids at {ctx}");
            let ba = oa.as_deref().unwrap_or_else(|| sa.slice(raw_a));
            let bb = ob.as_deref().unwrap_or_else(|| sb.slice(raw_b));
            assert_eq!(ba, bb, "Opaque body bytes at {ctx}");
        }
        (TagPayload::Parsed(ta), TagPayload::Parsed(tb)) => match (&**ta, &**tb) {
            (TypedTag::End, TypedTag::End) | (TypedTag::ShowFrame, TypedTag::ShowFrame) => {}
            (TypedTag::SetBackgroundColor(x), TypedTag::SetBackgroundColor(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::FrameLabel(x), TypedTag::FrameLabel(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::FileAttributes(x), TypedTag::FileAttributes(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::Metadata(x), TypedTag::Metadata(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::SetTabIndex(x), TypedTag::SetTabIndex(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::EnableDebugger(x), TypedTag::EnableDebugger(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::EnableDebugger2(x), TypedTag::EnableDebugger2(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::ScriptLimits(x), TypedTag::ScriptLimits(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::ProductInfo(x), TypedTag::ProductInfo(y)) => assert_eq!(x, y, "{ctx}"),
            (
                TypedTag::DefineSceneAndFrameLabelData(x),
                TypedTag::DefineSceneAndFrameLabelData(y),
            ) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::PlaceObject(x), TypedTag::PlaceObject(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::RemoveObject(x), TypedTag::RemoveObject(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::RemoveObject2(x), TypedTag::RemoveObject2(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::PlaceObject2(x), TypedTag::PlaceObject2(y)) => {
                assert_eq!(x.is_move, y.is_move, "{ctx}");
                assert_eq!(x.depth, y.depth, "{ctx}");
                assert_eq!(x.character_id, y.character_id, "{ctx}");
                assert_eq!(x.matrix, y.matrix, "{ctx}");
                assert_eq!(x.color_transform, y.color_transform, "{ctx}");
                assert_eq!(x.ratio, y.ratio, "{ctx}");
                assert_eq!(x.name, y.name, "{ctx}");
                assert_eq!(x.clip_depth, y.clip_depth, "{ctx}");
                assert_clip_actions_eq(&x.clip_actions, raw_a, &y.clip_actions, raw_b, ctx);
            }
            (TypedTag::PlaceObject3(x), TypedTag::PlaceObject3(y)) => {
                assert_eq!(x.is_move, y.is_move, "{ctx}");
                assert_eq!(x.depth, y.depth, "{ctx}");
                assert_eq!(x.has_image, y.has_image, "{ctx}");
                assert_eq!(x.has_class_name_flag, y.has_class_name_flag, "{ctx}");
                assert_eq!(x.reserved_flags2_hi, y.reserved_flags2_hi, "{ctx}");
                assert_eq!(x.class_name, y.class_name, "{ctx}");
                assert_eq!(x.character_id, y.character_id, "{ctx}");
                assert_eq!(x.matrix, y.matrix, "{ctx}");
                assert_eq!(x.color_transform, y.color_transform, "{ctx}");
                assert_eq!(x.ratio, y.ratio, "{ctx}");
                assert_eq!(x.name, y.name, "{ctx}");
                assert_eq!(x.clip_depth, y.clip_depth, "{ctx}");
                assert_eq!(x.surface_filter_list, y.surface_filter_list, "{ctx}");
                assert_eq!(x.blend_mode, y.blend_mode, "{ctx}");
                assert_eq!(x.bitmap_cache, y.bitmap_cache, "{ctx}");
                assert_eq!(x.visible, y.visible, "{ctx}");
                assert_eq!(x.background_color, y.background_color, "{ctx}");
                assert_clip_actions_eq(&x.clip_actions, raw_a, &y.clip_actions, raw_b, ctx);
            }
            (TypedTag::PlaceObject4(px), TypedTag::PlaceObject4(py)) => {
                let (x, y) = (&px.base, &py.base);
                assert_eq!(x.is_move, y.is_move, "{ctx}");
                assert_eq!(x.depth, y.depth, "{ctx}");
                assert_eq!(x.has_image, y.has_image, "{ctx}");
                assert_eq!(x.has_class_name_flag, y.has_class_name_flag, "{ctx}");
                assert_eq!(x.reserved_flags2_hi, y.reserved_flags2_hi, "{ctx}");
                assert_eq!(x.class_name, y.class_name, "{ctx}");
                assert_eq!(x.character_id, y.character_id, "{ctx}");
                assert_eq!(x.matrix, y.matrix, "{ctx}");
                assert_eq!(x.color_transform, y.color_transform, "{ctx}");
                assert_eq!(x.ratio, y.ratio, "{ctx}");
                assert_eq!(x.name, y.name, "{ctx}");
                assert_eq!(x.clip_depth, y.clip_depth, "{ctx}");
                assert_eq!(x.surface_filter_list, y.surface_filter_list, "{ctx}");
                assert_eq!(x.blend_mode, y.blend_mode, "{ctx}");
                assert_eq!(x.bitmap_cache, y.bitmap_cache, "{ctx}");
                assert_eq!(x.visible, y.visible, "{ctx}");
                assert_eq!(x.background_color, y.background_color, "{ctx}");
                assert_clip_actions_eq(&x.clip_actions, raw_a, &y.clip_actions, raw_b, ctx);
                match (&px.amf_data, &py.amf_data) {
                    (None, None) => {}
                    (Some(sa), Some(sb)) => assert_slice_eq(sa, raw_a, sb, raw_b, ctx),
                    _ => panic!("PlaceObject4 amf_data mismatch at {ctx}"),
                }
            }
            (TypedTag::DefineShape(x), TypedTag::DefineShape(y)) => {
                assert_eq!(x.version, y.version, "{ctx}");
                assert_eq!(x.id, y.id, "{ctx}");
                assert_eq!(x.shape_bounds, y.shape_bounds, "{ctx}");
                assert_eq!(x.edge_bounds, y.edge_bounds, "{ctx}");
                assert_eq!(x.shape4_flags, y.shape4_flags, "{ctx}");
                assert_eq!(x.initial_bitmap_refs, y.initial_bitmap_refs, "{ctx}");
                assert_slice_eq(&x.shape_with_style, raw_a, &y.shape_with_style, raw_b, ctx);
            }
            (TypedTag::DefineMorphShape(x), TypedTag::DefineMorphShape(y)) => {
                assert_eq!(x.is_v2, y.is_v2, "{ctx}");
                assert_eq!(x.id, y.id, "{ctx}");
                assert_eq!(x.start_bounds, y.start_bounds, "{ctx}");
                assert_eq!(x.end_bounds, y.end_bounds, "{ctx}");
                assert_eq!(x.start_edge_bounds, y.start_edge_bounds, "{ctx}");
                assert_eq!(x.end_edge_bounds, y.end_edge_bounds, "{ctx}");
                assert_eq!(x.morph2_flags, y.morph2_flags, "{ctx}");
                assert_eq!(x.end_edges_offset, y.end_edges_offset, "{ctx}");
                assert_eq!(x.initial_bitmap_refs, y.initial_bitmap_refs, "{ctx}");
                assert_slice_eq(&x.morph_data, raw_a, &y.morph_data, raw_b, ctx);
            }
            (TypedTag::DefineScalingGrid(x), TypedTag::DefineScalingGrid(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::DefineText(x), TypedTag::DefineText(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::DefineEditText(x), TypedTag::DefineEditText(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::DefineFont(x), TypedTag::DefineFont(y)) => {
                assert_eq!(x.id, y.id, "{ctx}");
                assert_eq!(x.offset_table, y.offset_table, "{ctx}");
                assert_slice_eq(
                    &x.glyph_shapes_data,
                    raw_a,
                    &y.glyph_shapes_data,
                    raw_b,
                    ctx,
                );
            }
            (TypedTag::DefineFontInfo(x), TypedTag::DefineFontInfo(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::DefineFont2(x), TypedTag::DefineFont2(y)) => {
                assert_eq!(x.is_v3, y.is_v3, "{ctx}");
                assert_eq!(x.id, y.id, "{ctx}");
                assert_eq!(x.flags, y.flags, "{ctx}");
                assert_eq!(x.language_code, y.language_code, "{ctx}");
                assert_eq!(x.font_name_bytes, y.font_name_bytes, "{ctx}");
                assert_eq!(x.num_glyphs, y.num_glyphs, "{ctx}");
                assert_eq!(
                    x.has_empty_code_table_offset, y.has_empty_code_table_offset,
                    "{ctx}"
                );
                assert_eq!(x.offset_table, y.offset_table, "{ctx}");
                assert_eq!(x.code_table_offset, y.code_table_offset, "{ctx}");
                assert_eq!(x.code_table, y.code_table, "{ctx}");
                assert_eq!(x.layout, y.layout, "{ctx}");
                assert_slice_eq(
                    &x.glyph_shapes_data,
                    raw_a,
                    &y.glyph_shapes_data,
                    raw_b,
                    ctx,
                );
            }
            (TypedTag::DefineFontAlignZones(x), TypedTag::DefineFontAlignZones(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::CsmTextSettings(x), TypedTag::CsmTextSettings(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::DefineFontName(x), TypedTag::DefineFontName(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::DefineSprite(x), TypedTag::DefineSprite(y)) => {
                assert_eq!(x.id, y.id, "{ctx}");
                assert_eq!(x.frame_count, y.frame_count, "{ctx}");
                assert_eq!(
                    x.sub_tags.len(),
                    y.sub_tags.len(),
                    "sprite {} sub_tags.len() at {ctx}",
                    x.id.0
                );
                for (sub_idx, (sa, sb)) in x.sub_tags.iter().zip(y.sub_tags.iter()).enumerate() {
                    let sub_ctx = format!("{ctx}/sprite[{}].sub[{sub_idx}]", x.id.0);
                    assert_slot_semantically_eq(sa, raw_a, sb, raw_b, &sub_ctx);
                }
                assert_eq!(
                    x.trailing_bytes.as_ref().map(|t| t.as_slice(raw_a)),
                    y.trailing_bytes.as_ref().map(|t| t.as_slice(raw_b)),
                    "sprite trailing_bytes at {ctx}"
                );
            }
            (TypedTag::DefineButton(x), TypedTag::DefineButton(y)) => {
                assert_eq!(x.id, y.id, "{ctx}");
                assert_eq!(x.characters, y.characters, "{ctx}");
                assert_slice_eq(&x.actions, raw_a, &y.actions, raw_b, ctx);
            }
            (TypedTag::DefineButton2(x), TypedTag::DefineButton2(y)) => {
                assert_eq!(x.id, y.id, "{ctx}");
                assert_eq!(x.flags, y.flags, "{ctx}");
                assert_eq!(x.characters, y.characters, "{ctx}");
                assert_eq!(x.actions.len(), y.actions.len(), "{ctx}");
                for (ca, cb) in x.actions.iter().zip(y.actions.iter()) {
                    assert_eq!(ca.conditions, cb.conditions, "{ctx}");
                    assert_slice_eq(&ca.action_bytes, raw_a, &cb.action_bytes, raw_b, ctx);
                }
            }
            (TypedTag::DefineButtonCxform(x), TypedTag::DefineButtonCxform(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::DefineButtonSound(x), TypedTag::DefineButtonSound(y)) => {
                assert_eq!(x, y, "{ctx}");
            }
            (TypedTag::ExportAssets(x), TypedTag::ExportAssets(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::ImportAssets(x), TypedTag::ImportAssets(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::SymbolClass(x), TypedTag::SymbolClass(y)) => assert_eq!(x, y, "{ctx}"),
            (TypedTag::DefineBinaryData(x), TypedTag::DefineBinaryData(y)) => {
                assert_eq!(x.id, y.id, "{ctx}");
                assert_eq!(x.reserved, y.reserved, "{ctx}");
                assert_slice_eq(&x.data, raw_a, &y.data, raw_b, ctx);
            }
            (TypedTag::JpegTables(x), TypedTag::JpegTables(y)) => {
                assert_slice_eq(x, raw_a, y, raw_b, ctx);
            }
            (TypedTag::DefineBits(x), TypedTag::DefineBits(y)) => {
                assert_eq!(x.id, y.id, "{ctx}");
                assert_slice_eq(&x.jpeg_data, raw_a, &y.jpeg_data, raw_b, ctx);
            }
            (TypedTag::DefineBitsJpeg2(x), TypedTag::DefineBitsJpeg2(y)) => {
                assert_eq!(x.id, y.id, "{ctx}");
                assert_slice_eq(&x.image_data, raw_a, &y.image_data, raw_b, ctx);
            }
            (TypedTag::DefineBitsJpeg3(x), TypedTag::DefineBitsJpeg3(y)) => {
                assert_eq!(x.id, y.id, "{ctx}");
                assert_slice_eq(&x.image_data, raw_a, &y.image_data, raw_b, ctx);
                assert_slice_eq(&x.bitmap_alpha_data, raw_a, &y.bitmap_alpha_data, raw_b, ctx);
            }
            (TypedTag::DefineBitsJpeg4(x), TypedTag::DefineBitsJpeg4(y)) => {
                assert_eq!(x.id, y.id, "{ctx}");
                assert_eq!(x.deblock_param, y.deblock_param, "{ctx}");
                assert_slice_eq(&x.image_data, raw_a, &y.image_data, raw_b, ctx);
                assert_slice_eq(&x.bitmap_alpha_data, raw_a, &y.bitmap_alpha_data, raw_b, ctx);
            }
            (TypedTag::DefineBitsLossless(x), TypedTag::DefineBitsLossless(y)) => {
                assert_eq!(x.has_alpha, y.has_alpha, "{ctx}");
                assert_eq!(x.id, y.id, "{ctx}");
                assert_eq!(x.bitmap_format, y.bitmap_format, "{ctx}");
                assert_eq!(x.width, y.width, "{ctx}");
                assert_eq!(x.height, y.height, "{ctx}");
                assert_eq!(
                    x.bitmap_color_table_size, y.bitmap_color_table_size,
                    "{ctx}"
                );
                assert_slice_eq(&x.zlib_bitmap_data, raw_a, &y.zlib_bitmap_data, raw_b, ctx);
            }
            (TypedTag::DoAction(x), TypedTag::DoAction(y)) => {
                assert_slice_eq(x, raw_a, y, raw_b, ctx);
            }
            (TypedTag::DoInitAction(x), TypedTag::DoInitAction(y)) => {
                assert_eq!(x.sprite_id, y.sprite_id, "{ctx}");
                assert_slice_eq(&x.actions, raw_a, &y.actions, raw_b, ctx);
            }
            (TypedTag::DoAbc(x), TypedTag::DoAbc(y)) => {
                assert_slice_eq(x, raw_a, y, raw_b, ctx);
            }
            (TypedTag::DoAbc2(x), TypedTag::DoAbc2(y)) => {
                assert_eq!(x.flags, y.flags, "{ctx}");
                assert_eq!(x.name, y.name, "{ctx}");
                assert_slice_eq(&x.abc_data, raw_a, &y.abc_data, raw_b, ctx);
            }
            (lhs, rhs) => panic!("TypedTag variant mismatch at {ctx}: {lhs:?} vs {rhs:?}"),
        },
        (lhs, rhs) => panic!("TagPayload kind mismatch at {ctx}: {lhs:?} vs {rhs:?}"),
    }
}

#[test]
fn real_commercial_swf_corpus_forced_dirty_tier1_semantic_equivalence() {
    let Some(root) = resolve_corpus_dir() else {
        eprintln!(
            "[corpus_roundtrip] Skipping forced-dirty corpus test: AFDEC_CORPUS_DIR not present"
        );
        return;
    };
    let root = root.as_path();

    let mut swf_paths = Vec::new();
    collect_swf_files_readonly(root, &mut swf_paths);
    if swf_paths.is_empty() {
        return;
    }

    let emit_fws_opts = EmitOptions {
        target_compression: Some(Compression::None),
        zlib_level: 6,
        preserve_trailing_bytes: true,
    };

    let mut total_reencoded_slots: usize = 0;

    for path in &swf_paths {
        let raw_bytes =
            fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let orig = parse_swf(&raw_bytes)
            .unwrap_or_else(|e| panic!("parse_swf failed for {}: {e}", path.display()));

        // Pass 1: Force SwfHeader, every root TagSlot, and every nested DefineSprite sub-tag dirty!
        let mut dirty1 = orig.clone();
        dirty1.header.dirty = true;
        let mut expected_dirty = 0usize;
        for slot in &mut dirty1.tags {
            expected_dirty += mark_slot_dirty_recursive(slot);
        }

        let (emitted1, stats1) = emit_swf(&dirty1, &emit_fws_opts).unwrap_or_else(|e| {
            panic!("forced-dirty emit_swf failed for {}: {e}", path.display())
        });
        assert_eq!(
            stats1.untouched_tags_verbatim,
            0,
            "expected 0 verbatim tags on forced-dirty pass for {}",
            path.display()
        );
        assert_eq!(
            stats1.dirty_tags_reencoded,
            expected_dirty,
            "dirty re-encoded count mismatch for {}",
            path.display()
        );
        total_reencoded_slots += stats1.dirty_tags_reencoded;

        let reparsed1 = parse_swf(&emitted1).unwrap_or_else(|e| {
            panic!(
                "re-parse after forced-dirty emit failed for {}: {e}",
                path.display()
            )
        });
        let report1 = verify_container(&reparsed1, "corpus_dirty");
        assert!(
            report1.ok,
            "verify_container after forced-dirty emit failed for {}: {:#?}",
            path.display(),
            report1.diagnostics
        );

        assert_eq!(reparsed1.header.version, orig.header.version);
        assert_eq!(reparsed1.header.frame_size, orig.header.frame_size);
        assert_eq!(
            reparsed1.header.frame_rate_fixed8,
            orig.header.frame_rate_fixed8
        );
        assert_eq!(reparsed1.header.frame_count, orig.header.frame_count);
        assert_eq!(reparsed1.allocator, orig.allocator);
        assert_eq!(reparsed1.tags.len(), orig.tags.len());

        let raw0 = orig.raw.as_slice();
        let raw1 = reparsed1.raw.as_slice();
        for (idx, (s0, s1)) in orig.tags.iter().zip(reparsed1.tags.iter()).enumerate() {
            let ctx = format!("{}#root[{idx}]", path.display());
            assert_slot_semantically_eq(s0, raw0, s1, raw1, &ctx);
        }
        assert_eq!(
            orig.trailing_bytes.as_ref().map(|t| t.as_slice(raw0)),
            reparsed1.trailing_bytes.as_ref().map(|t| t.as_slice(raw1)),
            "root trailing_bytes mismatch for {}",
            path.display()
        );

        // Pass 2: Force dirty again on reparsed1 -> canonical encoding must be 100% byte-idempotent!
        let mut dirty2 = reparsed1.clone();
        dirty2.header.dirty = true;
        for slot in &mut dirty2.tags {
            let _ = mark_slot_dirty_recursive(slot);
        }
        let (emitted2, stats2) = emit_swf(&dirty2, &emit_fws_opts).unwrap_or_else(|e| {
            panic!("second forced-dirty emit failed for {}: {e}", path.display())
        });
        assert_eq!(stats2.dirty_tags_reencoded, expected_dirty);
        assert_eq!(
            emitted2,
            emitted1,
            "second-pass forced-dirty re-encoding was not byte-idempotent for {}",
            path.display()
        );
    }

    eprintln!(
        "Corpus forced-dirty Tier-1 semantic equivalence & idempotence PASSED: {} SWF files, {} total root+sprite slots force-reencoded (100% semantically identical & byte-idempotent).",
        swf_paths.len(),
        total_reencoded_slots
    );
}

#[test]
fn synthetic_in_memory_swf_lossless_and_forced_dirty_roundtrip() {
    use afdec_core::{Matrix2D, Rect, Rgb, TagSlotId, Twips};
    use afdec_swf::tag::{
        DefineShapeTag, DefineSpriteTag, FileAttributesTag, PlaceObject2Tag, ShapeVersion,
    };
    use afdec_swf::{CharacterIdAllocator, RawSwfBuffer, SwfContainer, SwfHeader};

    let mut alloc = CharacterIdAllocator::new();
    let shape_id = alloc.allocate().unwrap();
    let sprite_id = alloc.allocate().unwrap();

    let initial = SwfContainer {
        header: SwfHeader {
            compression: Compression::Zlib,
            version: 10,
            frame_size: Rect::new(Twips(0), Twips(8000), Twips(0), Twips(6000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 30 << 8,
            frame_count: 1,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: vec![
            TagSlot::new_parsed(
                TagSlotId(0),
                TypedTag::FileAttributes(FileAttributesTag {
                    action_script_3: false,
                    ..Default::default()
                }),
            ),
            TagSlot::new_parsed(TagSlotId(1), TypedTag::SetBackgroundColor(Rgb::new(16, 32, 48))),
            TagSlot::new_parsed(
                TagSlotId(2),
                TypedTag::DefineShape(DefineShapeTag {
                    version: ShapeVersion::V1,
                    id: shape_id,
                    shape_bounds: Rect::new(Twips(0), Twips(200), Twips(0), Twips(200)),
                    edge_bounds: None,
                    shape4_flags: None,
                    initial_bitmap_refs: Vec::new(),
                    // Empty valid SHAPEWITHSTYLE: FillStyleCount=0, LineStyleCount=0, NumFillBits/NumLineBits=0, EndShapeRecord=0
                    shape_with_style: PayloadSlice::from_owned(vec![0x00, 0x00, 0x00, 0x00]),
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(3),
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: sprite_id,
                    frame_count: 1,
                    sub_tags: vec![
                        TagSlot::new_parsed(
                            TagSlotId(1),
                            TypedTag::PlaceObject2(PlaceObject2Tag {
                                is_move: false,
                                depth: 1,
                                character_id: Some(shape_id),
                                matrix: Some(Matrix2D::IDENTITY),
                                color_transform: None,
                                ratio: None,
                                name: None,
                                clip_depth: None,
                                clip_actions: None,
                            }),
                        ),
                        TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
                        TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
                    ],
                    sub_tags_dirty: true,
                    trailing_bytes: None,
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(4),
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 1,
                    character_id: Some(sprite_id),
                    matrix: Some(Matrix2D::IDENTITY),
                    color_transform: None,
                    ratio: None,
                    name: None,
                    clip_depth: None,
                    clip_actions: None,
                }),
            ),
            TagSlot::new_parsed(TagSlotId(5), TypedTag::DoAction(PayloadSlice::from_owned(vec![0x07, 0x00]))),
            TagSlot::new_parsed(TagSlotId(6), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(7), TypedTag::End),
        ],
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: alloc,
    };

    let (raw_bytes, _) = emit_swf(&initial, &EmitOptions::default()).expect("emit synthetic CWS");
    let orig = parse_swf(&raw_bytes).expect("parse synthetic CWS");
    assert!(verify_container(&orig, "synthetic").ok);

    // 1. Clean zero-dirty emit -> 100% BLAKE3 uncompressed payload identical
    let (clean_emitted, clean_stats) =
        emit_swf(&orig, &EmitOptions::default()).expect("clean emit");
    assert_eq!(clean_stats.dirty_tags_reencoded, 0);
    let clean_reparsed = parse_swf(&clean_emitted).expect("reparse clean emit");
    assert_eq!(clean_reparsed.raw.content_hash, orig.raw.content_hash);

    // 2. Forced-dirty Tier-1 semantic equivalence & Pass-2 byte idempotence
    let mut dirty1 = orig.clone();
    dirty1.header.dirty = true;
    for slot in &mut dirty1.tags {
        let _ = mark_slot_dirty_recursive(slot);
    }
    let fws_opts = EmitOptions {
        target_compression: Some(Compression::None),
        zlib_level: 6,
        preserve_trailing_bytes: true,
    };
    let (emitted1, _) = emit_swf(&dirty1, &fws_opts).expect("forced dirty emit 1");
    let reparsed1 = parse_swf(&emitted1).expect("reparse forced dirty 1");
    for (idx, (s0, s1)) in orig.tags.iter().zip(reparsed1.tags.iter()).enumerate() {
        assert_slot_semantically_eq(
            s0,
            orig.raw.as_slice(),
            s1,
            reparsed1.raw.as_slice(),
            &format!("synthetic[{idx}]"),
        );
    }
    let mut dirty2 = reparsed1.clone();
    dirty2.header.dirty = true;
    for slot in &mut dirty2.tags {
        let _ = mark_slot_dirty_recursive(slot);
    }
    let (emitted2, _) = emit_swf(&dirty2, &fws_opts).expect("forced dirty emit 2");
    assert_eq!(emitted2, emitted1);
}
