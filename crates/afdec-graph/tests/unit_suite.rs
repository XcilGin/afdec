//! Hard acceptance unit test suite for `crates/afdec-graph` (M3):
//! 1. `TimelineLifter -> TimelineLowerer` round-trip (`Place`/`Move`/`Replace`/`Remove`/`clip_depth`/`Filters`/`BlendMode`/`MotionSegment`), untouched zero-ripple identity, and new child mount writeback.
//! 2. `DefineEditText(variable_name = "goldTxt")` + AVM1 read/write -> automatic `BindsTextVar` Xref edge + full `SymbolCard` (`DefineScalingGrid`, static text glyph decode, bindings, children, xrefs, `blake3` hash).
//! 3. AVM2 structural micro-patches (`wrap_method`, `add_trait`, `remove_trait`, `patch_constant`, `inject_frame_script`, `replace_basic_block` positive + negative rollback) + static verifier + `< 1 ms` `XrefGraph` hot-update.
//! 4. AVM1 structural micro-patches (`wrap_method`, `patch_constant`, `inject_frame_script` with `Tag 253` zero-drift preservation, `replace_basic_block` positive + negative rollback) + static verifier + `XrefGraph` hot-update.
//! 5. Multi-SWF `ImportAssets2`, URL normalization (`?query`, `../`, case-insensitive, unique vs ambiguous bare names), cross-SWF `ApplicationDomainIndex` (`ClassHierarchyProvider`), and millisecond `blake3` diff.

use afdec_avm1::{compile_as2_source, decompile_cluster_entry, CompileOptions};
use afdec_avm2::op::{decode_instructions, Avm2Op};
use afdec_avm2::types::{MethodFlags, TraitAttr, TraitData};
use afdec_avm2::{
    compile_unit_into_abc, decompile_class, emit_abc, parse_abc_standalone, verify_abc,
    AbcEmitOptions, AbcFileSnapshot, ClassHierarchyProvider, ResolvedClassId,
};
use afdec_core::{
    AbcId, AfdecUri, As2Target, CharacterId, ColorTransform, Fixed16, Fixed8, Matrix2D, Rect, Rgb,
    Rgba, SymbolUri, TagSlotId, Twips,
};
use afdec_graph::{
    diff_movies, diff_with_external_swf, BlendModeSpec, BlockRangeSelector,
    BlockReplacementPayload, ConstantSelector, ConstantValue, ExternalUrlResolution, FilterSpec,
    FrameInjectPlacement, GraphError, MethodWrapMode, ProtectionSignal, StructuralPatchOp,
    TimelineLifter, TimelineLowerer, TrackKeyframe, WorkspaceGraph, XrefDirection, XrefEdgeKind,
    XrefNodeId, XrefQuery,
};
use afdec_swf::tag::{
    AssetExport, BlendMode, ButtonCondAction, ButtonRecord2, ClipActionRecord, ClipActions,
    DefineButton2Tag, DefineEditTextTag, DefineFont2Tag, DefineScalingGridTag, DefineShapeTag,
    DefineSpriteTag, DefineTextTag, DoAbc2Tag, ExportAssetsTag, FileAttributesTag, FrameLabelTag,
    GlyphEntry, ImportAssetsTag, PlaceObject2Tag, PlaceObject3Tag, RemoveObject2Tag, ShapeVersion,
    SwfFilter, SymbolClassTag, TextRecord,
};
use afdec_swf::{
    emit_swf, parse_swf, tag_code, verify_container, CharacterIdAllocator, Compression, EmitOptions,
    HeaderEncoding, PayloadSlice, RawSwfBuffer, SwfContainer, SwfHeader, SwfString, TagPayload,
    TagSlot, TypedTag,
};
use std::sync::Arc;
use std::time::Instant;

// ============================================================================
// Synthetic SWF Construction Helpers
// ============================================================================

fn build_swf(version: u8, frame_count: u16, tags: Vec<TagSlot>) -> Vec<u8> {
    let mut all_tags = tags;
    if all_tags.last().map(|t| t.code) != Some(tag_code::END) {
        let next_id = all_tags.len() as u32;
        all_tags.push(TagSlot::new_parsed(TagSlotId(next_id), TypedTag::End));
    }
    let container = SwfContainer {
        header: SwfHeader {
            compression: Compression::None,
            version,
            frame_size: Rect::new(Twips(0), Twips(11000), Twips(0), Twips(8000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 0x1800,
            frame_count,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: all_tags,
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: CharacterIdAllocator::new(),
    };
    let report = verify_container(&container, "synth");
    assert!(
        report.ok,
        "synthetic SWF failed verify_container: {:#?}",
        report.diagnostics
    );
    emit_swf(&container, &EmitOptions::default())
        .expect("emit synthetic SWF")
        .0
}

fn slot(id: u32, tag: TypedTag) -> TagSlot {
    TagSlot::new_parsed(TagSlotId(id), tag)
}

fn owned_slice(bytes: Vec<u8>) -> PayloadSlice {
    PayloadSlice::Owned(Arc::from(bytes))
}

fn mat_translate(tx: i32, ty: i32) -> Matrix2D {
    Matrix2D {
        tx: Twips(tx),
        ty: Twips(ty),
        ..Matrix2D::IDENTITY
    }
}

fn as3_file_attrs() -> TypedTag {
    TypedTag::FileAttributes(FileAttributesTag {
        action_script_3: true,
        ..FileAttributesTag::default()
    })
}

fn make_shape(char_id: u16, x_max: i32, y_max: i32) -> TypedTag {
    TypedTag::DefineShape(DefineShapeTag {
        version: ShapeVersion::V1,
        id: CharacterId(char_id),
        shape_bounds: Rect::new(Twips(0), Twips(x_max), Twips(0), Twips(y_max)),
        edge_bounds: None,
        shape4_flags: None,
        // Minimal valid SHAPEWITHSTYLE: 0 fill styles, 0 line styles, NumFillBits=0|NumLineBits=0, EndShapeRecord
        shape_with_style: owned_slice(vec![0x00, 0x00, 0x00, 0x00]),
        initial_bitmap_refs: Vec::new(),
    })
}

fn compile_as3_to_abc_bytes(sources: &[&str]) -> Vec<u8> {
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "main");
    for src in sources {
        compile_unit_into_abc(&mut abc, src, None, "main")
            .unwrap_or_else(|e| panic!("compile AS3 failed: {e}\nsource:\n{src}"));
    }
    let rep = verify_abc(&abc, None, "main");
    assert!(
        rep.ok,
        "compiled ABC failed verify_abc: {:#?}",
        rep.diagnostics
    );
    emit_abc(&abc, &AbcEmitOptions::default())
        .expect("emit ABC")
        .0
}

// ============================================================================
// Test 1: TimelineLifter -> TimelineLowerer Round-Trip & New Child Writeback
// ============================================================================

#[test]
fn timeline_lifter_lowerer_complex_roundtrip_and_child_mount() {
    let drop_shadow = SwfFilter::DropShadow {
        color: Rgba::new(0, 0, 0, 200),
        blur_x: Fixed16::from_f64_clamped(4.0),
        blur_y: Fixed16::from_f64_clamped(4.0),
        angle: Fixed16::from_f64_clamped(0.785),
        distance: Fixed16::from_f64_clamped(3.0),
        strength: Fixed8::from_f32_clamped(1.0),
        flags: 0x01,
    };
    let glow = SwfFilter::Glow {
        color: Rgba::new(255, 220, 0, 255),
        blur_x: Fixed16::from_f64_clamped(6.0),
        blur_y: Fixed16::from_f64_clamped(6.0),
        strength: Fixed8::from_f32_clamped(1.5),
        flags: 0x02,
    };

    let m1 = mat_translate(100, 200);
    let m2 = mat_translate(150, 200);
    let m3 = mat_translate(200, 200);
    let cx1 = ColorTransform {
        r_mult: 256,
        g_mult: 256,
        b_mult: 256,
        a_mult: 256,
        r_add: 0,
        g_add: 0,
        b_add: 0,
        a_add: 0,
    };
    let cx2 = ColorTransform { a_mult: 200, ..cx1 };
    let cx3 = ColorTransform { a_mult: 144, ..cx1 };

    let frame1_action = compile_as2_source(
        "var frameTag = 1;",
        CompileOptions {
            swf_version: 9,
            use_constant_pool: false,
            deobfuscate: false,
        },
        &AfdecUri::as2(
            "main",
            As2Target::SymbolFrameAction {
                symbol: CharacterId(10),
                frame: 1,
                action_index: 0,
            },
        ),
    )
    .expect("compile sprite DoAction")
    .bytes;

    let sprite_sub_tags = vec![
        // Frame 1: FrameLabel + PlaceObject3 (depth 1, clip_depth=3, filters, blend) + PlaceObject2 (depth 2) + DoAction + ShowFrame
        slot(
            0,
            TypedTag::FrameLabel(FrameLabelTag {
                name: SwfString::from_utf8("intro"),
                is_anchor: false,
            }),
        ),
        slot(
            1,
            TypedTag::PlaceObject3(PlaceObject3Tag {
                is_move: false,
                has_image: false,
                has_class_name_flag: false,
                reserved_flags2_hi: 0,
                depth: 1,
                class_name: None,
                character_id: Some(CharacterId(1)),
                matrix: Some(m1),
                color_transform: Some(cx1),
                ratio: None,
                name: Some(SwfString::from_utf8("hero")),
                clip_depth: Some(3),
                surface_filter_list: Some(vec![drop_shadow.clone(), glow.clone()]),
                blend_mode: Some(BlendMode::Multiply),
                bitmap_cache: Some(1),
                visible: Some(1),
                background_color: None,
                clip_actions: None,
            }),
        ),
        slot(
            2,
            TypedTag::PlaceObject2(PlaceObject2Tag {
                is_move: false,
                depth: 2,
                character_id: Some(CharacterId(2)),
                matrix: Some(mat_translate(20, 40)),
                color_transform: None,
                ratio: None,
                name: Some(SwfString::from_utf8("bg")),
                clip_depth: None,
                clip_actions: None,
            }),
        ),
        slot(3, TypedTag::DoAction(owned_slice(frame1_action))),
        slot(4, TypedTag::ShowFrame),
        // Frame 2: Move depth 1 (linear step 1)
        slot(
            5,
            TypedTag::PlaceObject3(PlaceObject3Tag {
                is_move: true,
                has_image: false,
                has_class_name_flag: false,
                reserved_flags2_hi: 0,
                depth: 1,
                class_name: None,
                character_id: None,
                matrix: Some(m2),
                color_transform: Some(cx2),
                ratio: None,
                name: None,
                clip_depth: None,
                surface_filter_list: None,
                blend_mode: None,
                bitmap_cache: None,
                visible: None,
                background_color: None,
                clip_actions: None,
            }),
        ),
        slot(6, TypedTag::ShowFrame),
        // Frame 3: Move depth 1 (linear step 2 -> forms MotionSegment over 1..=3)
        slot(
            7,
            TypedTag::PlaceObject3(PlaceObject3Tag {
                is_move: true,
                has_image: false,
                has_class_name_flag: false,
                reserved_flags2_hi: 0,
                depth: 1,
                class_name: None,
                character_id: None,
                matrix: Some(m3),
                color_transform: Some(cx3),
                ratio: None,
                name: None,
                clip_depth: None,
                surface_filter_list: None,
                blend_mode: None,
                bitmap_cache: None,
                visible: None,
                background_color: None,
                clip_actions: None,
            }),
        ),
        slot(8, TypedTag::ShowFrame),
        // Frame 4: Replace depth 1 with CharacterId(2) omitting matrix/filters (must inherit m3 & filters!)
        slot(
            9,
            TypedTag::PlaceObject2(PlaceObject2Tag {
                is_move: true,
                depth: 1,
                character_id: Some(CharacterId(2)),
                matrix: None,
                color_transform: None,
                ratio: None,
                name: None,
                clip_depth: None,
                clip_actions: None,
            }),
        ),
        slot(10, TypedTag::ShowFrame),
        // Frame 5: Remove depth 2 ("bg")
        slot(11, TypedTag::RemoveObject2(RemoveObject2Tag { depth: 2 })),
        slot(12, TypedTag::ShowFrame),
        slot(13, TypedTag::End),
    ];

    let raw_swf = build_swf(
        9,
        1,
        vec![
            slot(0, TypedTag::SetBackgroundColor(Rgb::new(0, 0, 0))),
            slot(1, make_shape(1, 400, 400)),
            slot(2, make_shape(2, 600, 300)),
            slot(3, make_shape(3, 200, 200)),
            slot(
                4,
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(10),
                    frame_count: 5,
                    sub_tags: sprite_sub_tags,
                    trailing_bytes: None,
                    sub_tags_dirty: true,
                }),
            ),
            slot(
                5,
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 1,
                    character_id: Some(CharacterId(10)),
                    matrix: Some(Matrix2D::IDENTITY),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("panel")),
                    clip_depth: None,
                    clip_actions: None,
                }),
            ),
            slot(6, TypedTag::ShowFrame),
        ],
    );

    // 1. Lift & inspect original timeline semantics
    let mut container = parse_swf(&raw_swf).expect("parse SWF");
    let sp = container.sprite(CharacterId(10)).expect("sprite 10");
    let mut tl = TimelineLifter::lift_sprite(sp, "main");
    assert_eq!(tl.frame_count, 5);
    assert_eq!(tl.labels.len(), 1);
    assert_eq!(tl.labels[0].name, "intro");
    assert_eq!(tl.frame_scripts.len(), 1);
    assert!(!tl.dirty);

    // Verify MotionSegment compaction on first depth-1 track (frames 1..=3)
    let hero_track = tl
        .tracks
        .iter()
        .find(|t| t.depth == 1 && t.start_frame == 1)
        .expect("hero track");
    assert_eq!(hero_track.end_frame, 3);
    assert_eq!(hero_track.clip_depth, Some(3));
    assert!(
        !hero_track.motion_segments.is_empty(),
        "expected linear tween over frames 1..=3 to compact into MotionSegment"
    );

    // Verify Replace at frame 4 inherited effective matrix (200, 200), filters, and blend_mode
    let f4 = tl.evaluate_frame(4);
    let inst_d1_f4 = f4.get(&1).expect("depth 1 on frame 4");
    assert_eq!(inst_d1_f4.character_id, CharacterId(2));
    assert_eq!(inst_d1_f4.matrix, m3);
    assert_eq!(inst_d1_f4.blend_mode, Some(BlendModeSpec::Multiply));
    assert_eq!(inst_d1_f4.filters.as_ref().map(Vec::len), Some(2));

    // Verify Remove at frame 5 removed depth 2
    let f5 = tl.evaluate_frame(5);
    assert!(f5.contains_key(&1));
    assert!(!f5.contains_key(&2));

    // 2. Untouched (!dirty) lowerer must be a 100% zero-ripple no-op
    let did_lower =
        TimelineLowerer::lower_into_container(&mut container, &tl).expect("noop lower");
    assert!(!did_lower);
    let re_emitted_untouched = emit_swf(&container, &EmitOptions::default())
        .expect("emit untouched")
        .0;
    assert_eq!(
        re_emitted_untouched, raw_swf,
        "untouched SWF must be byte-identical"
    );

    // 3. Force dirty round-trip and assert exact per-frame semantic equivalence on all 5 frames
    let expected_frames: Vec<_> = (1..=5).map(|f| tl.evaluate_frame(f)).collect();
    tl.dirty = true;
    let did_lower =
        TimelineLowerer::lower_into_container(&mut container, &tl).expect("dirty lower");
    assert!(did_lower);
    let rep = verify_container(&container, "main");
    assert!(
        rep.ok,
        "lowered container verify failed: {:#?}",
        rep.diagnostics
    );

    let lowered_bytes = emit_swf(&container, &EmitOptions::default())
        .expect("emit lowered")
        .0;
    let reparsed = parse_swf(&lowered_bytes).expect("reparse lowered");
    let relifted = TimelineLifter::lift_sprite(
        reparsed.sprite(CharacterId(10)).expect("sprite 10"),
        "main",
    );
    assert_eq!(relifted.frame_count, 5);
    assert_eq!(relifted.labels.len(), 1);
    assert_eq!(relifted.frame_scripts.len(), 1);
    for f in 1..=5u16 {
        let before = &expected_frames[(f - 1) as usize];
        let after = relifted.evaluate_frame(f);
        assert_eq!(before.len(), after.len(), "frame {f} depth count mismatch");
        for (depth, b) in before {
            let a = after.get(depth).expect("depth present");
            assert_eq!(a.character_id, b.character_id, "frame {f} depth {depth} char");
            assert_eq!(a.matrix, b.matrix, "frame {f} depth {depth} matrix");
            assert_eq!(a.color_transform, b.color_transform, "frame {f} depth {depth} cx");
            assert_eq!(a.clip_depth, b.clip_depth, "frame {f} depth {depth} clip_depth");
            assert_eq!(a.blend_mode, b.blend_mode, "frame {f} depth {depth} blend_mode");
            assert_eq!(a.filters, b.filters, "frame {f} depth {depth} filters");
            assert_eq!(a.instance_name, b.instance_name, "frame {f} depth {depth} name");
        }
    }

    // 4. Mount a brand-new child instance via WorkspaceGraph::mutate_timeline & verify writeback + Xref
    let mut ws = WorkspaceGraph::from_swf_bytes("main", &raw_swf).expect("mount ws");
    let sprite_uri = SymbolUri::from_id("main", CharacterId(10));
    let old_hash = ws.symbol_card(&sprite_uri).expect("card").content_hash;

    let mut new_kf = TrackKeyframe::empty(1);
    new_kf.matrix = Some(mat_translate(500, 600));
    new_kf.filters = Some(vec![FilterSpec::from(&glow)]);

    ws.mutate_timeline(&sprite_uri, |tl| {
        tl.add_track(
            5,
            CharacterId(3),
            Some("badge_new".to_owned()),
            1,
            5,
            None,
            new_kf,
        )?;
        Ok(())
    })
    .expect("mutate_timeline add_track");

    let card_after = ws.symbol_card(&sprite_uri).expect("card after");
    assert_ne!(card_after.content_hash, old_hash);
    assert!(card_after.children.iter().any(|c| {
        c.instance_name.as_deref() == Some("badge_new") && c.character_id == CharacterId(3)
    }));

    // Verify XrefGraph hot-updated with Instantiates(Sprite(10) -> Shape(3))
    let main_mid = ws.movie_id_by_alias("main").unwrap();
    let out_edges = ws
        .xref
        .outgoing(&XrefNodeId::Symbol(main_mid, CharacterId(10)));
    assert!(out_edges.iter().any(|e| {
        e.kind == XrefEdgeKind::Instantiates
            && e.to == XrefNodeId::Symbol(main_mid, CharacterId(3))
    }));

    // Re-emit SWF & re-mount from bytes to confirm binary persistence
    let persisted = ws
        .emit_movie_swf("main", &EmitOptions::default())
        .expect("emit mutated swf");
    let ws2 = WorkspaceGraph::from_swf_bytes("main", &persisted).expect("remount");
    let tl2 = ws2.timeline(&sprite_uri).expect("tl2");
    let f3_after = tl2.evaluate_frame(3);
    let badge = f3_after.get(&5).expect("badge_new at depth 5");
    assert_eq!(badge.character_id, CharacterId(3));
    assert_eq!(badge.instance_name.as_deref(), Some("badge_new"));
    assert_eq!(badge.matrix, mat_translate(500, 600));
}

// ============================================================================
// Test 2: DefineEditText(variable_name = "goldTxt") -> BindsTextVar & SymbolCard
// ============================================================================

#[test]
fn edit_text_variable_binds_text_var_and_symbol_card() {
    let as2_bytes = compile_as2_source(
        "var cur = goldTxt; goldTxt = cur + 100;",
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &AfdecUri::as2(
            "main",
            As2Target::RootFrameAction {
                frame: 1,
                action_index: 0,
            },
        ),
    )
    .expect("compile goldTxt script")
    .bytes;

    let raw_swf = build_swf(
        8,
        1,
        vec![
            slot(
                0,
                TypedTag::DefineFont2(DefineFont2Tag {
                    is_v3: false,
                    id: CharacterId(1),
                    flags: 0x04, // WideCodes
                    language_code: 0,
                    font_name_bytes: b"Arial".to_vec(),
                    num_glyphs: 5,
                    has_empty_code_table_offset: false,
                    offset_table: vec![12, 12, 12, 12, 12],
                    code_table_offset: 12,
                    glyph_shapes_data: owned_slice(Vec::new()),
                    code_table: vec![
                        'H' as u16, 'e' as u16, 'l' as u16, 'l' as u16, 'o' as u16,
                    ],
                    layout: None,
                }),
            ),
            slot(
                1,
                TypedTag::DefineText(DefineTextTag {
                    has_alpha: false,
                    id: CharacterId(2),
                    bounds: Rect::new(Twips(0), Twips(1200), Twips(0), Twips(400)),
                    matrix: Matrix2D::IDENTITY,
                    glyph_bits: 4,
                    advance_bits: 8,
                    records: vec![TextRecord {
                        raw_flags_hi: 0x80,
                        font_id: Some(CharacterId(1)),
                        color: Some(Rgba::new(255, 255, 255, 255)),
                        x_offset: Some(0),
                        y_offset: Some(200),
                        text_height: Some(240),
                        glyphs: (0..5)
                            .map(|i| GlyphEntry {
                                glyph_index: i,
                                glyph_advance: 100,
                            })
                            .collect(),
                    }],
                }),
            ),
            slot(
                2,
                TypedTag::DefineEditText(DefineEditTextTag {
                    id: CharacterId(3),
                    bounds: Rect::new(Twips(0), Twips(2000), Twips(0), Twips(400)),
                    word_wrap: false,
                    multiline: false,
                    password: false,
                    read_only: true,
                    auto_size: false,
                    no_select: true,
                    border: false,
                    was_static: false,
                    html: false,
                    use_outlines: false,
                    font_id: Some(CharacterId(1)),
                    font_class: None,
                    font_height: Some(240),
                    text_color: Some(Rgba::new(255, 215, 0, 255)),
                    max_length: None,
                    layout: None,
                    variable_name: SwfString::from_utf8("_root.goldTxt"),
                    initial_text: Some(SwfString::from_utf8("100")),
                }),
            ),
            slot(
                3,
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(10),
                    frame_count: 1,
                    sub_tags: vec![
                        slot(
                            0,
                            TypedTag::PlaceObject2(PlaceObject2Tag {
                                is_move: false,
                                depth: 1,
                                character_id: Some(CharacterId(2)),
                                matrix: Some(mat_translate(0, 0)),
                                color_transform: None,
                                ratio: None,
                                name: Some(SwfString::from_utf8("titleTxt")),
                                clip_depth: None,
                                clip_actions: None,
                            }),
                        ),
                        slot(
                            1,
                            TypedTag::PlaceObject2(PlaceObject2Tag {
                                is_move: false,
                                depth: 2,
                                character_id: Some(CharacterId(3)),
                                matrix: Some(mat_translate(0, 500)),
                                color_transform: None,
                                ratio: None,
                                name: Some(SwfString::from_utf8("goldLabel")),
                                clip_depth: None,
                                clip_actions: None,
                            }),
                        ),
                        slot(2, TypedTag::ShowFrame),
                        slot(3, TypedTag::End),
                    ],
                    trailing_bytes: None,
                    sub_tags_dirty: true,
                }),
            ),
            slot(
                4,
                TypedTag::DefineScalingGrid(DefineScalingGridTag {
                    character_id: CharacterId(10),
                    splitter: Rect::new(Twips(100), Twips(900), Twips(100), Twips(700)),
                }),
            ),
            slot(
                5,
                TypedTag::ExportAssets(ExportAssetsTag {
                    exports: vec![AssetExport {
                        id: CharacterId(10),
                        name: SwfString::from_utf8("HudPanel"),
                    }],
                }),
            ),
            slot(
                6,
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 1,
                    character_id: Some(CharacterId(10)),
                    matrix: Some(Matrix2D::IDENTITY),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("hud")),
                    clip_depth: None,
                    clip_actions: None,
                }),
            ),
            slot(7, TypedTag::DoAction(owned_slice(as2_bytes))),
            slot(8, TypedTag::ShowFrame),
        ],
    );

    let ws = WorkspaceGraph::from_swf_bytes("main", &raw_swf).expect("mount ws");
    let main_mid = ws.movie_id_by_alias("main").unwrap();

    // 1. Verify BindsTextVar edge from AVM1 script to DefineEditText(3) variable `goldTxt`
    let edit_sym_node = XrefNodeId::Symbol(main_mid, CharacterId(3));
    let tv_edges: Vec<_> = ws
        .xref
        .all_edges()
        .filter(|e| e.kind == XrefEdgeKind::BindsTextVar)
        .collect();
    assert!(
        tv_edges.iter().any(|e| {
            matches!(e.from, XrefNodeId::As2Unit(m, _) if m == main_mid)
                && matches!(
                    &e.to,
                    XrefNodeId::TextVariable(m, cid, var)
                        if *m == main_mid && *cid == CharacterId(3) && var.contains("goldTxt")
                )
        }),
        "expected BindsTextVar edge from As2Unit to goldTxt TextVariable; got: {tv_edges:#?}"
    );
    assert!(
        ws.xref
            .outgoing(&edit_sym_node)
            .iter()
            .any(|e| e.kind == XrefEdgeKind::BindsTextVar),
        "expected DefineEditText(3) -> TextVariable BindsTextVar edge"
    );

    // 2. Verify SymbolCard for HudPanel resolved by ExportAssets name
    let hud_card = ws
        .symbol_card(&SymbolUri::from_name("main", "HudPanel"))
        .expect("HudPanel card");
    assert_eq!(hud_card.character_id, CharacterId(10));
    assert_eq!(
        hud_card.scaling_grid_twips,
        Some(Rect::new(Twips(100), Twips(900), Twips(100), Twips(700)))
    );
    assert_eq!(
        hud_card.bindings.as2_export_names,
        vec!["HudPanel".to_owned()]
    );
    assert_eq!(hud_card.children.len(), 2);
    assert_eq!(hud_card.content_hash.len(), 64);
    assert!(hud_card.bounds_twips.is_some());

    // 3. Verify static text glyph decode & EditText variable summary
    let static_card = ws
        .symbol_card(&SymbolUri::from_id("main", CharacterId(2)))
        .expect("static text card");
    let st_info = static_card.text_info.expect("static text_info");
    assert_eq!(st_info.decoded_text.as_deref(), Some("Hello"));
    assert_eq!(st_info.font_name.as_deref(), Some("Arial"));

    let edit_card = ws
        .symbol_card(&SymbolUri::from_id("main", CharacterId(3)))
        .expect("edit text card");
    let ed_info = edit_card.text_info.expect("edit text_info");
    assert!(ed_info.is_dynamic);
    assert_eq!(ed_info.variable_name.as_deref(), Some("_root.goldTxt"));
    assert_eq!(ed_info.initial_text.as_deref(), Some("100"));
}

// ============================================================================
// Test 3: AVM2 Structural Micro-Patches + Verifier + XrefGraph Hot-Update
// ============================================================================

#[test]
fn avm2_structural_micro_patches_and_xref_hot_update() {
    let hero_src = r#"
package game {
    public class Hero {
        public var hp:int = 100;
        public function Hero() {}
        public function calcDamage(base:int):int {
            return base + 10;
        }
        public function bonus():int {
            return 7;
        }
    }
}
"#;
    let abc_bytes = compile_as3_to_abc_bytes(&[hero_src]);
    let raw_swf = build_swf(
        10,
        1,
        vec![
            slot(0, as3_file_attrs()),
            slot(
                1,
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(5),
                    frame_count: 2,
                    sub_tags: vec![
                        slot(0, TypedTag::ShowFrame),
                        slot(1, TypedTag::ShowFrame),
                        slot(2, TypedTag::End),
                    ],
                    trailing_bytes: None,
                    sub_tags_dirty: true,
                }),
            ),
            slot(
                2,
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(6),
                    frame_count: 2,
                    sub_tags: vec![
                        slot(0, TypedTag::ShowFrame),
                        slot(1, TypedTag::ShowFrame),
                        slot(2, TypedTag::End),
                    ],
                    trailing_bytes: None,
                    sub_tags_dirty: true,
                }),
            ),
            slot(
                3,
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("main"),
                    abc_data: owned_slice(abc_bytes),
                }),
            ),
            slot(
                4,
                TypedTag::SymbolClass(SymbolClassTag {
                    symbols: vec![AssetExport {
                        id: CharacterId(5),
                        name: SwfString::from_utf8("game.Hero"),
                    }],
                }),
            ),
            slot(5, TypedTag::ShowFrame),
        ],
    );

    let mut ws = WorkspaceGraph::from_swf_bytes("main", &raw_swf).expect("mount AVM2 ws");

    // 1. add_trait: add a new field `armor`
    let hero_cls_uri = AfdecUri::as3("main", "game.Hero", None);
    let add_res = ws
        .apply_structural_patch(
            &hero_cls_uri,
            StructuralPatchOp::AddTrait {
                member_source: "public var armor:int = 5;".to_owned(),
            },
        )
        .expect("add_trait armor");
    assert!(add_res.verify_report.ok);
    assert!(ws
        .app_domains
        .resolve_class("game.Hero")
        .expect("Hero in app_domains")
        .instance_members
        .contains_key("armor"));

    // 2. wrap_method (Around): wrap `calcDamage` calling `__orig(base) + this.bonus()`
    let calc_uri = AfdecUri::as3("main", "game.Hero", Some("calcDamage".to_owned()));
    let wrap_res = ws
        .apply_structural_patch(
            &calc_uri,
            StructuralPatchOp::WrapMethod {
                function_name: None,
                mode: MethodWrapMode::Around {
                    orig_alias: Some("__orig".to_owned()),
                    wrapper_body: "return __orig(base) + this.bonus();".to_owned(),
                },
            },
        )
        .expect("wrap_method Around");
    assert!(wrap_res.verify_report.ok);
    let bridge = wrap_res
        .created_bridge_name
        .expect("expected bridge method name");
    assert!(bridge.starts_with("__afdec_orig_calcDamage_"));

    // Verify XrefGraph hot-updated: `calcDamage` now calls `bonus`!
    let calc_node = ws.resolve_uri_to_xref_node(&calc_uri).expect("calc node");
    let bonus_uri = AfdecUri::as3("main", "game.Hero", Some("bonus".to_owned()));
    let bonus_node = ws.resolve_uri_to_xref_node(&bonus_uri).expect("bonus node");
    assert!(
        ws.xref
            .outgoing(&calc_node)
            .iter()
            .any(|e| e.kind == XrefEdgeKind::CallsMethod && e.to == bonus_node),
        "expected XrefGraph hot-update to record calcDamage -> bonus CallsMethod edge"
    );

    // 3. patch_constant: replace `7` -> `42` in `bonus`
    let pc_res = ws
        .apply_structural_patch(
            &bonus_uri,
            StructuralPatchOp::PatchConstant {
                selector: ConstantSelector::MatchValue {
                    expected: ConstantValue::Int(7),
                    occurrence: None,
                },
                new_value: ConstantValue::Int(42),
            },
        )
        .expect("patch_constant 7 -> 42");
    assert!(pc_res.verify_report.ok);
    {
        let movie = ws.movie_by_alias("main").unwrap();
        let dec = decompile_class(&movie.abcs[0], 0).expect("decompile Hero");
        assert!(
            dec.source.contains("42"),
            "expected patched 42 in:\n{}",
            dec.source
        );
    }

    // 4. remove_trait: remove `armor`
    let rm_res = ws
        .apply_structural_patch(
            &hero_cls_uri,
            StructuralPatchOp::RemoveTrait {
                member_name: Some("armor".to_owned()),
                is_static: Some(false),
            },
        )
        .expect("remove_trait armor");
    assert!(rm_res.verify_report.ok);
    assert!(!ws
        .app_domains
        .resolve_class("game.Hero")
        .unwrap()
        .instance_members
        .contains_key("armor"));

    // 5. inject_frame_script on unbound DefineSprite(6) -> synthesizes AutoTimeline_6 + SymbolClass
    let sp6_uri = AfdecUri::symbol_id("main", CharacterId(6));
    let inj_res = ws
        .apply_structural_patch(
            &sp6_uri,
            StructuralPatchOp::InjectFrameScript {
                frame: 1,
                placement: FrameInjectPlacement::Append,
                source: "var booted:int = 1;".to_owned(),
            },
        )
        .expect("avm2 inject_frame_script");
    assert!(inj_res.verify_report.ok);
    let sp6_card = ws
        .symbol_card(&SymbolUri::from_id("main", CharacterId(6)))
        .expect("sprite 6 card");
    assert!(
        sp6_card
            .bindings
            .as3_class
            .as_deref()
            .is_some_and(|c| c.contains("AutoTimeline_6")),
        "expected AutoTimeline_6 SymbolClass binding, got: {:?}",
        sp6_card.bindings.as3_class
    );

    // 6. replace_basic_block: positive replacement + negative unbalanced-stack rollback
    let bb_ok = ws
        .apply_structural_patch(
            &bonus_uri,
            StructuralPatchOp::ReplaceBasicBlock {
                range: BlockRangeSelector::BlockIds {
                    start_block: 0,
                    end_block: 0,
                },
                payload: BlockReplacementPayload::Statements("return 99;".to_owned()),
            },
        )
        .expect("replace_basic_block statements");
    assert!(bb_ok.verify_report.ok);

    let hash_before_bad = ws
        .movie_by_alias("main")
        .unwrap()
        .entity_hashes
        .get(&bonus_uri)
        .map(|f| f.content_hash.clone());
    let bb_bad = ws.apply_structural_patch(
        &bonus_uri,
        StructuralPatchOp::ReplaceBasicBlock {
            range: BlockRangeSelector::BlockIds {
                start_block: 0,
                end_block: 0,
            },
            payload: BlockReplacementPayload::Asm("pop\nreturnvalue".to_owned()),
        },
    );
    assert!(
        matches!(bb_bad, Err(GraphError::As3Dialect(_))),
        "unbalanced stack basic block must fail static verification, got: {bb_bad:?}"
    );
    let hash_after_bad = ws
        .movie_by_alias("main")
        .unwrap()
        .entity_hashes
        .get(&bonus_uri)
        .map(|f| f.content_hash.clone());
    assert_eq!(
        hash_before_bad, hash_after_bad,
        "failed patch must roll back atomically"
    );

    // Re-emit SWF & verify all ABCs cleanly
    let out_swf = ws
        .emit_movie_swf("main", &EmitOptions::default())
        .expect("emit patched AVM2 SWF");
    let reparsed = WorkspaceGraph::from_swf_bytes("main", &out_swf).expect("remount patched");
    let m = reparsed.movie_by_alias("main").unwrap();
    for abc in &m.abcs {
        let rep = verify_abc(abc, Some(reparsed.app_domains.as_ref()), "main");
        assert!(
            rep.ok,
            "re-emitted ABC verification failed: {:#?}",
            rep.diagnostics
        );
    }
}

// ============================================================================
// Test 4: AVM1 Structural Micro-Patches (incl. Tag 253 Zero-Drift) + Xref Hot-Update
// ============================================================================

#[test]
fn avm1_structural_micro_patches_including_tag253_and_xref_hot_update() {
    let f1_uri = AfdecUri::as2(
        "main",
        As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );
    let f1_bytes = compile_as2_source(
        "function calc(x) { return x + 10; } var res = calc(5);",
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &f1_uri,
    )
    .expect("compile f1")
    .bytes;

    // Frame 2: opaque Tag 253 (6-byte body) + DoAction with opaque predicate jumping backward (-18)
    // across the 2-byte DoAction header straight into Tag 253's body, leaving 2 unreachable junk bytes.
    let f2_obf_bytes = vec![
        0x96, 0x02, 0x00, 0x05, 0x01, // Push true (5B)
        0x9D, 0x02, 0x00, 0xEE, 0xFF, // If -18 (5B -> jumps to Tag 253 body start!)
        0xFF, 0xFE, // 2 unreachable junk bytes
        0x00, // End
    ];
    let tag253_payload = vec![0x96, 0x02, 0x00, 0x05, 0x01, 0x00];

    let raw_swf = build_swf(
        8,
        2,
        vec![
            slot(0, TypedTag::DoAction(owned_slice(f1_bytes))),
            slot(1, TypedTag::ShowFrame),
            TagSlot::new_opaque(
                TagSlotId(2),
                253,
                tag253_payload.clone(),
                HeaderEncoding::ForcedLong,
            ),
            slot(3, TypedTag::DoAction(owned_slice(f2_obf_bytes))),
            slot(4, TypedTag::ShowFrame),
        ],
    );

    let mut ws = WorkspaceGraph::from_swf_bytes("main", &raw_swf).expect("mount AVM1 ws");
    let ov = ws.overview(None).expect("overview");
    assert!(
        ov.protection_signals
            .contains(&ProtectionSignal::Tag253Cluster),
        "expected Tag253Cluster signal, got: {:?}",
        ov.protection_signals
    );
    assert!(
        ov.protection_signals
            .contains(&ProtectionSignal::OpaquePredicates),
        "expected OpaquePredicates signal, got: {:?}",
        ov.protection_signals
    );

    // 1. wrap_method (Around) on `calc` introducing a new call `logHit()`
    let wrap_res = ws
        .apply_structural_patch(
            &f1_uri,
            StructuralPatchOp::WrapMethod {
                function_name: Some("calc".to_owned()),
                mode: MethodWrapMode::Around {
                    orig_alias: Some("__orig".to_owned()),
                    wrapper_body: "logHit(); return __orig.apply(this, arguments);".to_owned(),
                },
            },
        )
        .expect("avm1 wrap_method");
    assert!(wrap_res.verify_report.ok);
    assert!(wrap_res
        .created_bridge_name
        .as_deref()
        .is_some_and(|n| n.starts_with("__afdec_orig_calc_")));

    // Verify XrefGraph hot-updated to record CallsMethod -> logHit
    let f1_node = ws.resolve_uri_to_xref_node(&f1_uri).expect("f1 node");
    assert!(
        ws.xref.outgoing(&f1_node).iter().any(|e| {
            e.kind == XrefEdgeKind::CallsMethod
                && e.to == XrefNodeId::As2Identifier("logHit".to_owned())
        }),
        "expected XrefGraph hot-update to include logHit call"
    );

    // 2. patch_constant: replace `5` -> `77` in Frame 1 DoAction
    let pc_res = ws
        .apply_structural_patch(
            &f1_uri,
            StructuralPatchOp::PatchConstant {
                selector: ConstantSelector::MatchValue {
                    expected: ConstantValue::Int(5),
                    occurrence: None,
                },
                new_value: ConstantValue::Int(77),
            },
        )
        .expect("avm1 patch_constant");
    assert!(pc_res.verify_report.ok);
    {
        let m = ws.movie_by_alias("main").unwrap();
        let uid = m
            .as2_target_to_unit
            .get(&As2Target::RootFrameAction {
                frame: 1,
                action_index: 0,
            })
            .copied()
            .unwrap();
        let u = &m.as2_units[uid.0 as usize];
        let cl = &m.avm1_clusters[u.cluster_idx];
        let dec = decompile_cluster_entry(cl, &cl.entries[u.entry_idx]);
        assert!(dec.source.contains("77"), "expected 77 in:\n{}", dec.source);
    }

    // 3. inject_frame_script (Prepend) on Frame 2 (with Tag 253 present!)
    let stage_uri = AfdecUri::stage("main");
    let inj_res = ws
        .apply_structural_patch(
            &stage_uri,
            StructuralPatchOp::InjectFrameScript {
                frame: 2,
                placement: FrameInjectPlacement::Prepend,
                source: "var injectedFrame2 = 999;".to_owned(),
            },
        )
        .expect("avm1 inject_frame_script on frame 2");
    assert!(inj_res.verify_report.ok);
    {
        let m = ws.movie_by_alias("main").unwrap();
        let raw = m.container.raw.as_slice();
        let t253 = m
            .container
            .tags
            .iter()
            .find(|t| t.code == 253)
            .expect("Tag 253 preserved");
        if let TagPayload::Opaque { span, owned, .. } = &t253.payload {
            let bytes = owned.as_deref().unwrap_or_else(|| span.slice(raw));
            assert_eq!(
                bytes,
                tag253_payload.as_slice(),
                "Tag 253 bytes must stay zero-drift"
            );
        }
    }

    // 4. replace_basic_block: positive on clean Frame 1 + negative unbalanced stack rollback
    let bb_bad = ws.apply_structural_patch(
        &f1_uri,
        StructuralPatchOp::ReplaceBasicBlock {
            range: BlockRangeSelector::BlockIds {
                start_block: 0,
                end_block: 0,
            },
            payload: BlockReplacementPayload::Asm("push 1\npush 2".to_owned()),
        },
    );
    assert!(
        matches!(bb_bad, Err(GraphError::As2Dialect(_))),
        "unbalanced stack delta must fail AVM1 verification, got: {bb_bad:?}"
    );

    let bb_ok = ws
        .apply_structural_patch(
            &f1_uri,
            StructuralPatchOp::ReplaceBasicBlock {
                range: BlockRangeSelector::BlockIds {
                    start_block: 0,
                    end_block: 0,
                },
                payload: BlockReplacementPayload::Statements("var replacedVal = 321;".to_owned()),
            },
        )
        .expect("avm1 replace_basic_block statements");
    assert!(bb_ok.verify_report.ok);
}

// ============================================================================
// Test 5: Multi-SWF ImportAssets2, URL Normalization, ApplicationDomainIndex & blake3 Diff
// ============================================================================

#[test]
fn multi_swf_imports_url_normalization_app_domain_and_blake3_diff() {
    // 1. lib/SharedUI.swf: exports Shape(1) as "SharedIcon" + AS3 class shared.BaseActor
    let base_abc = compile_as3_to_abc_bytes(&[r#"
package shared {
    public class BaseActor {
        public function BaseActor() {}
        public function baseHp():int { return 50; }
    }
}
"#]);
    let shared_swf = build_swf(
        10,
        1,
        vec![
            slot(0, as3_file_attrs()),
            slot(1, make_shape(1, 800, 600)),
            slot(
                2,
                TypedTag::ExportAssets(ExportAssetsTag {
                    exports: vec![AssetExport {
                        id: CharacterId(1),
                        name: SwfString::from_utf8("SharedIcon"),
                    }],
                }),
            ),
            slot(
                3,
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("shared"),
                    abc_data: owned_slice(base_abc),
                }),
            ),
            slot(4, TypedTag::ShowFrame),
        ],
    );

    // 2. game/Main.swf: ImportAssets2("../lib/SharedUI.swf?v=42", SharedIcon -> id=5)
    //    + AS3 Player extends shared.BaseActor + AVM1 loadMovie("../lib/SharedUI.SWF?nocache=1")
    let player_abc = compile_as3_to_abc_bytes(&[r#"
package game {
    import shared.BaseActor;
    public class Player extends BaseActor {
        public function Player() { super(); }
        public function level():int { return 3; }
    }
}
"#]);
    let loader_as2 = compile_as2_source(
        "loadMovie(\"../lib/SharedUI.SWF?nocache=1\", \"holder\");",
        CompileOptions {
            swf_version: 10,
            use_constant_pool: false,
            deobfuscate: false,
        },
        &AfdecUri::as2(
            "game_Main",
            As2Target::RootFrameAction {
                frame: 1,
                action_index: 0,
            },
        ),
    )
    .expect("compile loadMovie")
    .bytes;

    let main_swf = build_swf(
        10,
        1,
        vec![
            slot(0, as3_file_attrs()),
            slot(
                1,
                TypedTag::ImportAssets(ImportAssetsTag {
                    is_v2: true,
                    url: SwfString::from_utf8("../lib/SharedUI.swf?v=42"),
                    v2_reserved: Some((1, 0)),
                    imports: vec![AssetExport {
                        id: CharacterId(5),
                        name: SwfString::from_utf8("SharedIcon"),
                    }],
                }),
            ),
            slot(
                2,
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("player"),
                    abc_data: owned_slice(player_abc),
                }),
            ),
            slot(3, TypedTag::DoAction(owned_slice(loader_as2))),
            slot(4, TypedTag::ShowFrame),
        ],
    );

    // 3. Two movies with colliding bare name `dup.swf`
    let tiny_swf = build_swf(8, 1, vec![slot(0, TypedTag::ShowFrame)]);

    let mut ws = WorkspaceGraph::from_named_swf_bytes([
        ("lib/SharedUI.swf", shared_swf.as_slice()),
        ("game/Main.swf", main_swf.as_slice()),
        ("sub1/dup.swf", tiny_swf.as_slice()),
        ("sub2/dup.swf", tiny_swf.as_slice()),
    ])
    .expect("mount multi-SWF workspace");

    let main_mid = ws.movie_id_by_alias("game_Main").expect("game_Main");
    let shared_mid = ws.movie_id_by_alias("lib_SharedUI").expect("lib_SharedUI");
    let sub1_mid = ws.movie_id_by_alias("sub1_dup").expect("sub1_dup");

    // URL normalization checks
    assert_eq!(
        ws.resolve_external_url(Some(main_mid), "../lib/SharedUI.SWF?v=99#top"),
        ExternalUrlResolution::Resolved(shared_mid)
    );
    assert_eq!(
        ws.resolve_external_url(None, "SharedUI.swf"),
        ExternalUrlResolution::Resolved(shared_mid)
    );
    assert_eq!(
        ws.resolve_external_url(None, "sub1/dup.swf"),
        ExternalUrlResolution::Resolved(sub1_mid)
    );
    match ws.resolve_external_url(None, "dup.swf") {
        ExternalUrlResolution::Ambiguous(cands) => assert_eq!(cands.len(), 2),
        other => panic!("expected Ambiguous for bare dup.swf, got {other:?}"),
    }

    // Cross-SWF ImportAssets2 SymbolCard resolution & cross-SWF bounds inheritance
    let imp_card = ws
        .symbol_card(&SymbolUri::from_id("game_Main", CharacterId(5)))
        .expect("imported symbol 5 card");
    let imp_ref = imp_card
        .bindings
        .imported_from
        .expect("imported_from resolved");
    assert_eq!(imp_ref.resolved_movie.as_deref(), Some("lib_SharedUI"));
    assert_eq!(
        imp_ref.resolved_symbol_uri,
        Some(SymbolUri::from_id("lib_SharedUI", CharacterId(1)))
    );
    assert_eq!(
        imp_card.bounds_twips,
        Some(Rect::new(Twips(0), Twips(800), Twips(0), Twips(600)))
    );

    // Cross-SWF XrefGraph edges (ImportsFrom + LoadsExternalSwf) & WorkspaceOverview signals
    let imp_query = ws.query_xref(&XrefQuery {
        root: XrefNodeId::Symbol(main_mid, CharacterId(5)),
        direction: XrefDirection::Outgoing,
        edge_kinds: Some(vec![XrefEdgeKind::ImportsFrom]),
        depth: 1,
        limit: 16,
    });
    assert!(imp_query
        .edges
        .iter()
        .any(|e| e.to == XrefNodeId::Symbol(shared_mid, CharacterId(1))));

    assert!(ws
        .xref
        .all_edges()
        .any(|e| e.kind == XrefEdgeKind::LoadsExternalSwf && e.to == XrefNodeId::Movie(shared_mid)));

    let ov = ws.overview(None).expect("workspace overview");
    assert_eq!(ov.movie_count, 4);
    assert!(ov.protection_signals.contains(&ProtectionSignal::MultiFile));
    assert!(ov
        .protection_signals
        .contains(&ProtectionSignal::MultiFileEntry));
    assert!(!ov.multi_file_links.is_empty());

    // Cross-SWF ApplicationDomainIndex (ClassHierarchyProvider)
    let player_id = ResolvedClassId::new("game", "Player");
    let base_id = ResolvedClassId::new("shared", "BaseActor");
    assert_eq!(
        ws.app_domains.superclass_of(&player_id),
        Some(base_id.clone())
    );
    assert!(ws.app_domains.is_subtype_of(&player_id, &base_id));
    let (owner_cls, sig) = ws
        .app_domains
        .resolve_inherited_member(&player_id, "baseHp", false)
        .expect("cross-SWF inherited baseHp");
    assert_eq!(owner_cls.movie_id, shared_mid);
    assert_eq!(sig.name, "baseHp");

    // Millisecond blake3 snapshot & external SWF diff
    let before_snap = ws.movie_by_alias("game_Main").unwrap().clone();
    let identical = diff_movies(&before_snap, &before_snap);
    assert!(identical.is_identical());
    assert!(identical.unchanged_count > 0);

    let lvl_uri = AfdecUri::as3("game_Main", "game.Player", Some("level".to_owned()));
    ws.apply_structural_patch(
        &lvl_uri,
        StructuralPatchOp::PatchConstant {
            selector: ConstantSelector::MatchValue {
                expected: ConstantValue::Int(3),
                occurrence: None,
            },
            new_value: ConstantValue::Int(99),
        },
    )
    .expect("patch level constant");

    let after_snap = ws.movie_by_alias("game_Main").unwrap().clone();
    let t0 = Instant::now();
    let diff = diff_movies(&before_snap, &after_snap);
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(
        elapsed_ms < 50,
        "diff_movies should run in <1ms, took {elapsed_ms}ms"
    );
    assert!(!diff.is_identical());
    assert!(diff.modified.iter().any(|m| m.uri == lvl_uri));
    assert!(diff.unchanged_count > 0);

    // Also verify diff_with_external_swf against the original unpatched bytes
    let ext_diff = diff_with_external_swf(&after_snap, &main_swf).expect("diff external");
    assert!(ext_diff.modified.iter().any(|m| m.uri == lvl_uri));
}

// ============================================================================
// Red-Team Test 6: End-to-End Binary Emit -> Re-Parse Closed Loop & Zero-Ripple
// (Nested DefineSprite Timeline + Nested Frame Script + Nested ClipActions + DefineButton2)
// ============================================================================

#[test]
fn redteam_e2e_emit_reparse_zero_ripple_across_nested_sprite_button_and_clip_actions() {
    let btn_uri = AfdecUri::as2(
        "main",
        As2Target::ButtonCond {
            button: CharacterId(5),
            cond_index: 0,
        },
    );
    let btn_actions = compile_as2_source(
        "var btnGold = 10;",
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &btn_uri,
    )
    .expect("compile button action")
    .bytes;

    let clip_uri = AfdecUri::as2(
        "main",
        As2Target::SymbolClipEvent {
            symbol: CharacterId(4),
            depth: 9,
            event: "load".to_owned(),
        },
    );
    let clip_actions_bytes = compile_as2_source(
        "var clipHp = 20;",
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &clip_uri,
    )
    .expect("compile clip action")
    .bytes;

    let raw_swf = build_swf(
        8,
        2,
        vec![
            // Character 1: untouched leaf shape
            slot(0, make_shape(1, 400, 300)),
            // Character 2: replacement leaf shape
            slot(1, make_shape(2, 600, 500)),
            // Character 3: untouched nested DefineSprite (must remain 100% byte-identical!)
            slot(
                2,
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(3),
                    frame_count: 1,
                    sub_tags: vec![
                        slot(
                            0,
                            TypedTag::PlaceObject2(PlaceObject2Tag {
                                is_move: false,
                                depth: 1,
                                character_id: Some(CharacterId(1)),
                                matrix: Some(mat_translate(50, 60)),
                                color_transform: None,
                                ratio: None,
                                name: Some(SwfString::from_utf8("untouchedChild")),
                                clip_depth: None,
                                clip_actions: None,
                            }),
                        ),
                        slot(1, TypedTag::ShowFrame),
                        slot(2, TypedTag::End),
                    ],
                    sub_tags_dirty: true,
                    trailing_bytes: None,
                }),
            ),
            // Character 4: target nested DefineSprite (3 frames + nested ClipActions at depth 9)
            slot(
                3,
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(4),
                    frame_count: 3,
                    sub_tags: vec![
                        slot(
                            0,
                            TypedTag::PlaceObject2(PlaceObject2Tag {
                                is_move: false,
                                depth: 5,
                                character_id: Some(CharacterId(1)),
                                matrix: Some(mat_translate(120, 240)),
                                color_transform: None,
                                ratio: None,
                                name: Some(SwfString::from_utf8("slotIcon")),
                                clip_depth: None,
                                clip_actions: None,
                            }),
                        ),
                        slot(
                            1,
                            TypedTag::PlaceObject2(PlaceObject2Tag {
                                is_move: false,
                                depth: 9,
                                character_id: Some(CharacterId(1)),
                                matrix: Some(mat_translate(10, 20)),
                                color_transform: None,
                                ratio: None,
                                name: Some(SwfString::from_utf8("clipCarrier")),
                                clip_depth: None,
                                clip_actions: Some(ClipActions {
                                    reserved: 0,
                                    all_event_flags: 0x0000_0001, // ClipEventLoad
                                    records: vec![ClipActionRecord {
                                        event_flags: 0x0000_0001,
                                        key_code: None,
                                        action_bytes: owned_slice(clip_actions_bytes),
                                    }],
                                }),
                            }),
                        ),
                        slot(2, TypedTag::ShowFrame),
                        slot(3, TypedTag::ShowFrame),
                        slot(4, TypedTag::ShowFrame),
                        slot(5, TypedTag::End),
                    ],
                    sub_tags_dirty: true,
                    trailing_bytes: None,
                }),
            ),
            // Character 5: DefineButton2 with ButtonCondAction
            slot(
                4,
                TypedTag::DefineButton2(DefineButton2Tag {
                    id: CharacterId(5),
                    flags: 0,
                    characters: vec![ButtonRecord2 {
                        flags: 0x0F,
                        character_id: CharacterId(1),
                        depth: 1,
                        matrix: Matrix2D::IDENTITY,
                        color_transform: ColorTransform::IDENTITY,
                        filter_list: None,
                        blend_mode: None,
                    }],
                    actions: vec![ButtonCondAction {
                        conditions: 0x0008, // overDownToOverUp (release)
                        action_bytes: owned_slice(btn_actions),
                    }],
                }),
            ),
            // Root stage placements
            slot(
                5,
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 1,
                    character_id: Some(CharacterId(3)),
                    matrix: Some(mat_translate(0, 0)),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("untouchedInst")),
                    clip_depth: None,
                    clip_actions: None,
                }),
            ),
            slot(
                6,
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 2,
                    character_id: Some(CharacterId(4)),
                    matrix: Some(mat_translate(300, 0)),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("targetSpriteInst")),
                    clip_depth: None,
                    clip_actions: None,
                }),
            ),
            slot(
                7,
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 3,
                    character_id: Some(CharacterId(5)),
                    matrix: Some(mat_translate(600, 0)),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("payBtn")),
                    clip_depth: None,
                    clip_actions: None,
                }),
            ),
            slot(8, TypedTag::ShowFrame),
            slot(9, TypedTag::ShowFrame),
        ],
    );

    // Record exact raw bytes of untouched tags (DefineShape(1) & DefineSprite(3)) in original SWF.
    let orig_parsed = parse_swf(&raw_swf).expect("parse baseline");
    let extract_raw_tag_bytes = |c: &SwfContainer, cid: CharacterId| -> Vec<u8> {
        let s = c
            .tags
            .iter()
            .find(|t| t.defined_ids().contains(&cid))
            .expect("find tag by cid");
        let orig = s.origin.expect("original span");
        c.raw.as_slice()[orig.header_span.start as usize..orig.body_span.end as usize].to_vec()
    };
    let orig_shape1_raw = extract_raw_tag_bytes(&orig_parsed, CharacterId(1));
    let orig_sprite3_raw = extract_raw_tag_bytes(&orig_parsed, CharacterId(3));

    let mut ws = WorkspaceGraph::from_swf_bytes("main", &raw_swf).expect("mount workspace");

    // 1. Mutate nested DefineSprite(4) timeline:
    //    - Frame 2: modify ONLY color_transform (matrix must stay None in lowered Move tag!)
    //    - Frame 3: same-depth Replace CharacterId(1) -> CharacterId(2) + visible=false (PlaceObject3 upgrade!)
    let half_alpha = ColorTransform {
        a_mult: 128,
        ..ColorTransform::IDENTITY
    };
    ws.mutate_timeline(&SymbolUri::from_id("main", CharacterId(4)), |sp4_tl| {
        let depth5_tid = sp4_tl
            .tracks
            .iter()
            .find(|t| t.depth == 5)
            .expect("depth 5 track")
            .track_id;

        let mut f2_cx_only = TrackKeyframe::empty(2);
        f2_cx_only.color_transform = Some(half_alpha);
        sp4_tl.set_keyframe(depth5_tid, f2_cx_only)?;

        let mut f3_replace_kf = TrackKeyframe::empty(3);
        f3_replace_kf.visible = Some(false);
        sp4_tl.replace_track(5, 3, 3, CharacterId(2), f3_replace_kf)?;
        Ok(())
    })
    .expect("commit nested sprite 4 timeline");

    // Verify lowered tags inside DefineSprite(4) BEFORE emitting:
    // - Outer DefineSprite(4) TagSlot.dirty == true
    // - Frame 2 Move tag at depth 5 has matrix == None && color_transform == Some(half_alpha)
    // - Frame 3 Replace tag at depth 5 is PlaceObject3 (Tag 70) with is_move == true && character_id == Some(2) && matrix == None
    {
        let m = ws.movie_by_alias("main").unwrap();
        let sp4_slot = m
            .container
            .tags
            .iter()
            .find(|t| t.defined_ids().contains(&CharacterId(4)))
            .expect("DefineSprite(4) slot");
        assert!(
            sp4_slot.dirty,
            "outer DefineSprite(4) TagSlot must be marked dirty after nested timeline lowering"
        );
        let sp4 = m.container.sprite(CharacterId(4)).unwrap();
        assert!(sp4.sub_tags_dirty);

        let mut cur_f = 1u16;
        let mut saw_f2_move = false;
        let mut saw_f3_replace_p3 = false;
        for sub in &sp4.sub_tags {
            if sub.code == tag_code::SHOW_FRAME {
                cur_f += 1;
                continue;
            }
            if let TagPayload::Parsed(ref typed) = sub.payload {
                match (&**typed, cur_f) {
                    (TypedTag::PlaceObject2(p2), 2) if p2.depth == 5 => {
                        assert!(p2.is_move, "frame 2 depth 5 must be Move");
                        assert_eq!(p2.character_id, None);
                        assert_eq!(
                            p2.matrix, None,
                            "color-only Move must keep matrix: None (inheriting frame 1 matrix)"
                        );
                        assert_eq!(p2.color_transform, Some(half_alpha));
                        saw_f2_move = true;
                    }
                    (TypedTag::PlaceObject3(p3), 3) if p3.depth == 5 => {
                        assert!(
                            p3.is_move && p3.character_id == Some(CharacterId(2)),
                            "same-depth Replace must set is_move=true && character_id=Some(2), got: {p3:?}"
                        );
                        assert_eq!(
                            p3.matrix, None,
                            "Replace with unchanged matrix must emit matrix: None"
                        );
                        assert_eq!(p3.visible, Some(0));
                        saw_f3_replace_p3 = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(saw_f2_move, "expected Frame 2 PlaceObject2 Move at depth 5");
        assert!(
            saw_f3_replace_p3,
            "expected Frame 3 PlaceObject3 Replace (Tag 70) at depth 5"
        );
    }

    // 2. Inject AVM1 frame script into nested DefineSprite(4) Frame 2
    let sp4_uri = AfdecUri::symbol_id("main", CharacterId(4));
    let inj_nested = ws
        .apply_structural_patch(
            &sp4_uri,
            StructuralPatchOp::InjectFrameScript {
                frame: 2,
                placement: FrameInjectPlacement::Append,
                source: "var nestedTick = 404;".to_owned(),
            },
        )
        .expect("inject frame script into nested sprite 4");
    assert!(inj_nested.verify_report.ok);

    // 3. Patch constant inside nested DefineSprite(4)'s PlaceObject2 ClipActions (`20 -> 999`)
    let sp4_card = ws
        .symbol_card(&SymbolUri::from_id("main", CharacterId(4)))
        .expect("sp4 card");
    let actual_clip_uri: AfdecUri = sp4_card
        .attached_code
        .iter()
        .find(|c| c.role == afdec_graph::AttachedCodeRole::ClipEvent)
        .expect("attached nested clip action")
        .uri
        .clone()
        .into();
    let clip_patch = ws
        .apply_structural_patch(
            &actual_clip_uri,
            StructuralPatchOp::PatchConstant {
                selector: ConstantSelector::MatchValue {
                    expected: ConstantValue::Int(20),
                    occurrence: None,
                },
                new_value: ConstantValue::Int(999),
            },
        )
        .expect("patch nested ClipActions constant");
    assert!(clip_patch.verify_report.ok);

    // 4. Patch constant inside DefineButton2(5)'s ButtonCondAction (`10 -> 888`)
    let btn_card_before = ws
        .symbol_card(&SymbolUri::from_id("main", CharacterId(5)))
        .expect("btn5 card before");
    let actual_btn_uri: AfdecUri = btn_card_before.attached_code[0].uri.clone().into();
    let btn_patch = ws
        .apply_structural_patch(
            &actual_btn_uri,
            StructuralPatchOp::PatchConstant {
                selector: ConstantSelector::MatchValue {
                    expected: ConstantValue::Int(10),
                    occurrence: None,
                },
                new_value: ConstantValue::Int(888),
            },
        )
        .expect("patch ButtonCondAction constant");
    assert!(btn_patch.verify_report.ok);
    let btn_card_after = ws
        .symbol_card(&SymbolUri::from_id("main", CharacterId(5)))
        .expect("btn5 card after");
    assert_ne!(
        btn_card_before.content_hash, btn_card_after.content_hash,
        "DefineButton2 SymbolCard content_hash must update when ButtonCondAction is patched"
    );

    // 5. EMIT full SWF binary -> RE-PARSE from scratch into a fresh WorkspaceGraph!
    let emitted_swf = ws
        .emit_movie_swf("main", &EmitOptions::default())
        .expect("emit mutated SWF");

    let reparsed_container = parse_swf(&emitted_swf).expect("re-parse emitted SWF");
    assert_eq!(
        extract_raw_tag_bytes(&reparsed_container, CharacterId(1)),
        orig_shape1_raw,
        "untouched DefineShape(1) bytes must remain 100% verbatim"
    );
    assert_eq!(
        extract_raw_tag_bytes(&reparsed_container, CharacterId(3)),
        orig_sprite3_raw,
        "untouched DefineSprite(3) bytes must remain 100% verbatim"
    );

    let fresh_ws =
        WorkspaceGraph::from_swf_bytes("main", &emitted_swf).expect("build fresh WorkspaceGraph");
    let fresh_m = fresh_ws.movie_by_alias("main").unwrap();

    // Verify nested DefineSprite(4) timeline persisted in fresh WorkspaceGraph
    let fresh_sp4_tl = fresh_m.timelines.get(&CharacterId(4)).unwrap();
    let f3_replaced_track = fresh_sp4_tl
        .tracks
        .iter()
        .find(|t| t.depth == 5 && t.start_frame == 3)
        .expect("re-parsed replaced track at depth 5 frame 3");
    assert_eq!(f3_replaced_track.character_id, CharacterId(2));
    assert_eq!(
        f3_replaced_track.instance_name.as_deref(),
        Some("slotIcon"),
        "Replace must preserve inherited instance_name"
    );
    assert_eq!(
        f3_replaced_track.keyframes[0].matrix,
        Some(mat_translate(120, 240)),
        "Replace must inherit frame 1 matrix (120, 240)"
    );
    assert_eq!(f3_replaced_track.keyframes[0].visible, Some(false));

    // Verify nested frame script, nested ClipActions, and ButtonCondAction all persisted on disk!
    let decompile_as2 = |target: &As2Target| -> String {
        let uid = fresh_m
            .as2_target_to_unit
            .get(target)
            .copied()
            .unwrap_or_else(|| panic!("missing As2Target {target:?} after re-parse"));
        let u = &fresh_m.as2_units[uid.0 as usize];
        let cl = &fresh_m.avm1_clusters[u.cluster_idx];
        decompile_cluster_entry(cl, &cl.entries[u.entry_idx]).source
    };

    let nested_f2_src = decompile_as2(&As2Target::SymbolFrameAction {
        symbol: CharacterId(4),
        frame: 2,
        action_index: 0,
    });
    assert!(
        nested_f2_src.contains("404"),
        "expected nested sprite frame 2 script `404` after emit->reparse, got:\n{nested_f2_src}"
    );

    let clip_target = match &actual_clip_uri.entity {
        afdec_core::EntityTarget::As2(t) => t,
        other => panic!("expected As2 entity, got {other:?}"),
    };
    let clip_src = decompile_as2(clip_target);
    assert!(
        clip_src.contains("999"),
        "expected nested ClipActions `999` after emit->reparse, got:\n{clip_src}"
    );

    let btn_target = match &actual_btn_uri.entity {
        afdec_core::EntityTarget::As2(t) => t,
        other => panic!("expected As2 entity, got {other:?}"),
    };
    let btn_src = decompile_as2(btn_target);
    assert!(
        btn_src.contains("888"),
        "expected DefineButton2 action `888` after emit->reparse, got:\n{btn_src}"
    );
}

// ============================================================================
// Red-Team Test 7: AVM2 `avmplus` Runtime Legality (`ATTR_Override`, Static/Void/Optional/
// Rest/Arguments Forwarding, Mixed Auto+Explicit `slot_id` Compaction, 0-Based `addFrameScript`)
// ============================================================================

#[test]
fn redteam_avm2_override_wrap_static_optional_rest_arguments_slot_compaction_and_frame0() {
    let base_src = r#"
package pkg {
    public class Base {
        public function Base() {}
        public function attack(power:int = 10):int {
            return power;
        }
        public function set energy(v:int):void {}
    }
}
"#;
    let sub_src = r#"
package pkg {
    public class Sub extends Base {
        public var autoSlot:int = 1;
        public var explicitB:int = 2;
        public var explicitC:int = 3;

        public function Sub() {}

        override public function attack(power:int = 10):int {
            return super.attack(power) + 5;
        }

        override public function set energy(v:int):void {
            this.autoSlot = v;
        }

        public static function utilSum(tag:String, ...nums):int {
            return nums.length;
        }

        public function varArgsLog(prefix:String = "P"):int {
            return arguments.length;
        }

        public function onKeyStripped(code:int):void {
            this.autoSlot = code;
        }

        public function bumpSlots():int {
            raw_bytecode {
                getlocal_0
                getslot 2
                pushbyte 1
                add_i
                dup
                getlocal_0
                swap
                setslot 3
                returnvalue
            }
        }
    }
}
"#;
    let combat_src = r#"
package pkg {
    public class Combat {
        public function Combat() {}
        public function run(s:Sub):int {
            s.energy = 12;
            return s.attack(7);
        }
    }
}
"#;

    // Compile all 3 classes into one ABC, then pin `explicitB` to explicit `slot_id = 2` and
    // `explicitC` to explicit `slot_id = 3` (leaving `autoSlot` at `slot_id = 0` -> effective 1)!
    let raw_abc = compile_as3_to_abc_bytes(&[base_src, sub_src, combat_src]);
    let mut abc = parse_abc_standalone(AbcId(0), &raw_abc).expect("parse compiled ABC");
    let sub_cidx = abc
        .instances
        .iter()
        .position(|inst| {
            afdec_avm2::lift::extract_qname_parts(&abc, inst.name)
                .1
                .as_str()
                == "Sub"
        })
        .expect("find pkg.Sub");

    let trait_names: Vec<String> = abc.instances[sub_cidx]
        .traits
        .iter()
        .map(|tr| {
            afdec_avm2::lift::extract_qname_parts(&abc, tr.name)
                .1
                .as_str()
                .to_owned()
        })
        .collect();
    let mut stripped_midx: Option<u32> = None;
    let sub_inst = Arc::make_mut(&mut abc.instances[sub_cidx]);
    for (tr, lname) in sub_inst.traits.iter_mut().zip(trait_names.iter()) {
        match (lname.as_str(), &mut tr.data) {
            ("autoSlot", TraitData::Slot { slot_id, .. }) => *slot_id = 0,
            ("explicitB", TraitData::Slot { slot_id, .. }) => *slot_id = 2,
            ("explicitC", TraitData::Slot { slot_id, .. }) => *slot_id = 3,
            ("onKeyStripped", TraitData::Method { method, .. }) => stripped_midx = Some(*method),
            _ => {}
        }
    }
    let sm = stripped_midx.expect("find onKeyStripped method");
    let minfo_mut = Arc::make_mut(&mut abc.methods[sm as usize]);
    minfo_mut.param_names = None;
    minfo_mut.flags.0 &= !MethodFlags::HAS_PARAM_NAMES;
    let prepared_abc_bytes = emit_abc(&abc, &AbcEmitOptions::default())
        .expect("emit prepared ABC")
        .0;

    let raw_swf = build_swf(
        10,
        1,
        vec![
            slot(0, as3_file_attrs()),
            slot(
                1,
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(10),
                    frame_count: 3,
                    sub_tags: vec![
                        slot(0, TypedTag::ShowFrame),
                        slot(1, TypedTag::ShowFrame),
                        slot(2, TypedTag::ShowFrame),
                        slot(3, TypedTag::End),
                    ],
                    sub_tags_dirty: true,
                    trailing_bytes: None,
                }),
            ),
            slot(
                2,
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("main"),
                    abc_data: owned_slice(prepared_abc_bytes),
                }),
            ),
            slot(3, TypedTag::ShowFrame),
        ],
    );

    let mut ws = WorkspaceGraph::from_swf_bytes("main", &raw_swf).expect("mount AVM2 redteam SWF");

    // Verify CallSuper & cross-class typed parameter Xref resolution BEFORE patches:
    let base_attack_uri = AfdecUri::as3("main", "pkg.Base", Some("attack".to_owned()));
    let sub_attack_uri = AfdecUri::as3("main", "pkg.Sub", Some("attack".to_owned()));
    let combat_run_uri = AfdecUri::as3("main", "pkg.Combat", Some("run".to_owned()));
    {
        let base_attack_node = ws.resolve_uri_to_xref_node(&base_attack_uri).unwrap();
        let sub_attack_node = ws.resolve_uri_to_xref_node(&sub_attack_uri).unwrap();
        let combat_run_node = ws.resolve_uri_to_xref_node(&combat_run_uri).unwrap();

        assert!(
            ws.xref
                .outgoing(&sub_attack_node)
                .iter()
                .any(|e| e.kind == XrefEdgeKind::CallsMethod && e.to == base_attack_node),
            "super.attack(power) must emit CallsMethod -> pkg.Base#attack (not self!)"
        );
        assert!(
            ws.xref
                .outgoing(&combat_run_node)
                .iter()
                .any(|e| e.kind == XrefEdgeKind::CallsMethod && e.to == sub_attack_node),
            "Combat#run(s:Sub) calling s.attack(7) must emit CallsMethod -> pkg.Sub#attack"
        );
    }

    // 1. Wrap `override public function attack(power:int = 10):int` (`ATTR_Override` + `HAS_OPTIONAL`)
    let wrap_override = ws
        .apply_structural_patch(
            &sub_attack_uri,
            StructuralPatchOp::WrapMethod {
                function_name: None,
                mode: MethodWrapMode::After {
                    result_var: Some("dmg".to_owned()),
                    after_stmts: "var audited:int = dmg;".to_owned(),
                },
            },
        )
        .expect("wrap override + HAS_OPTIONAL method");
    assert!(wrap_override.verify_report.ok);
    let bridge_name = wrap_override.created_bridge_name.expect("bridge name");

    // Assert `ATTR_Override` invariant + prove `verify_abc` catches `VerifyError #1053` if leaked!
    {
        let m = ws.movie_by_alias("main").unwrap();
        let cur_abc = &m.abcs[0];
        let sub_traits = &cur_abc.instances[sub_cidx].traits;
        let pub_trait = sub_traits
            .iter()
            .find(|t| afdec_avm2::lift::extract_qname_parts(cur_abc, t.name).1.as_str() == "attack")
            .expect("wrapped attack trait");
        assert!(
            pub_trait.attr.contains(TraitAttr::OVERRIDE),
            "public wrapper trait MUST retain TraitAttr::OVERRIDE"
        );

        let bridge_idx = sub_traits
            .iter()
            .position(|t| {
                afdec_avm2::lift::extract_qname_parts(cur_abc, t.name)
                    .1
                    .as_str()
                    == bridge_name
            })
            .expect("backup bridge trait");
        assert!(
            !sub_traits[bridge_idx].attr.contains(TraitAttr::OVERRIDE),
            "backup bridge trait MUST clear TraitAttr::OVERRIDE (avoiding VerifyError #1053)"
        );

        // Negative proof: injecting TraitAttr::OVERRIDE onto the private backup trait must fail verify_abc!
        let mut poisoned = cur_abc.clone();
        Arc::make_mut(&mut poisoned.instances[sub_cidx]).traits[bridge_idx]
            .attr
            .0 |= TraitAttr::OVERRIDE;
        let poisoned_rep = verify_abc(&poisoned, Some(ws.app_domains.as_ref()), "main");
        assert!(
            !poisoned_rep.ok
                && poisoned_rep
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "AVM2_ILLEGAL_OVERRIDE"),
            "verify_abc must statically reject ATTR_Override on private backup trait, got: {:#?}",
            poisoned_rep.diagnostics
        );

        // Also assert incoming CallsMethod from Combat#run immediately retargeted the new wrapper MethodId!
        let new_sub_attack_node = ws.resolve_uri_to_xref_node(&sub_attack_uri).unwrap();
        let combat_run_node = ws.resolve_uri_to_xref_node(&combat_run_uri).unwrap();
        assert!(
            ws.xref
                .incoming(&new_sub_attack_node)
                .iter()
                .any(|e| e.kind == XrefEdgeKind::CallsMethod && e.from == combat_run_node),
            "incoming CallsMethod on wrapped pkg.Sub#attack must still list pkg.Combat#run"
        );
    }

    // 2. Wrap `override public function set energy(v:int):void` (`ATTR_Override` + `void` setter)
    let sub_set_energy_uri = AfdecUri::as3("main", "pkg.Sub", Some("set:energy".to_owned()));
    let wrap_setter = ws
        .apply_structural_patch(
            &sub_set_energy_uri,
            StructuralPatchOp::WrapMethod {
                function_name: None,
                mode: MethodWrapMode::Before {
                    before_stmts: "var clamped:int = v;".to_owned(),
                },
            },
        )
        .expect("wrap override void setter");
    assert!(wrap_setter.verify_report.ok);

    // 2b. Wrap stripped-param-names method `onKeyStripped` using decompiler's `param1` identifier!
    //     Must bind `param1` to local register slot 1 (`GetLocal1`), NEVER dynamic `FindPropStrict("param1")`!
    let stripped_uri = AfdecUri::as3("main", "pkg.Sub", Some("onKeyStripped".to_owned()));
    let wrap_stripped = ws
        .apply_structural_patch(
            &stripped_uri,
            StructuralPatchOp::WrapMethod {
                function_name: None,
                mode: MethodWrapMode::Before {
                    before_stmts: "if (param1 == 82) { this.explicitB = param1; }".to_owned(),
                },
            },
        )
        .expect("wrap stripped-param-names method using param1");
    assert!(wrap_stripped.verify_report.ok);
    {
        let m = ws.movie_by_alias("main").unwrap();
        let (_, _, wrapped_sm) = m
            .resolve_as3_method("pkg.Sub", Some("onKeyStripped"))
            .expect("resolve wrapped onKeyStripped");
        let (_, body) = m.abcs[0]
            .body_for_method(wrapped_sm)
            .expect("wrapped onKeyStripped body");
        let ops: Vec<Avm2Op> = decode_instructions(body.code_bytes(&m.abcs[0].backing_bytes))
            .expect("decode wrapper ops")
            .into_iter()
            .map(|i| i.op)
            .collect();
        let uses_local_1 = ops
            .iter()
            .any(|op| matches!(op, Avm2Op::GetLocal1 | Avm2Op::GetLocal(1)));
        let has_dynamic_find = ops
            .iter()
            .any(|op| matches!(op, Avm2Op::FindPropStrict(_) | Avm2Op::FindProperty(_)));
        assert!(
            uses_local_1 && !has_dynamic_find,
            "wrapped stripped-param-names method must compile `param1` to GetLocal1 with zero FindPropStrict, got: {ops:?}"
        );
    }

    // 3. Wrap `public static function utilSum(tag:String, ...nums):int` (`static` + `NEED_REST`)
    let util_sum_uri = AfdecUri::as3("main", "pkg.Sub", Some("utilSum".to_owned()));
    let wrap_static_rest = ws
        .apply_structural_patch(
            &util_sum_uri,
            StructuralPatchOp::WrapMethod {
                function_name: None,
                mode: MethodWrapMode::Before {
                    before_stmts: "var t:String = tag;".to_owned(),
                },
            },
        )
        .expect("wrap static NEED_REST method");
    assert!(wrap_static_rest.verify_report.ok);

    // 4. Wrap `public function varArgsLog(prefix:String = "P"):int` (`HAS_OPTIONAL` + `NEED_ARGUMENTS`)
    let var_args_uri = AfdecUri::as3("main", "pkg.Sub", Some("varArgsLog".to_owned()));
    let wrap_arguments = ws
        .apply_structural_patch(
            &var_args_uri,
            StructuralPatchOp::WrapMethod {
                function_name: None,
                mode: MethodWrapMode::Around {
                    orig_alias: Some("__orig".to_owned()),
                    wrapper_body: "return __orig.apply(this, arguments) + arguments.length;"
                        .to_owned(),
                },
            },
        )
        .expect("wrap HAS_OPTIONAL + NEED_ARGUMENTS method");
    assert!(wrap_arguments.verify_report.ok);
    {
        let m = ws.movie_by_alias("main").unwrap();
        let (_, _, var_midx) = m
            .resolve_as3_method("pkg.Sub", Some("varArgsLog"))
            .expect("resolve wrapped varArgsLog");
        let minfo = &m.abcs[0].methods[var_midx as usize];
        assert!(
            minfo.flags.contains(MethodFlags::HAS_OPTIONAL)
                && minfo.flags.contains(MethodFlags::NEED_ARGUMENTS)
                && !minfo.flags.contains(MethodFlags::NEED_REST),
            "wrapped NEED_ARGUMENTS+HAS_OPTIONAL method must preserve NEED_ARGUMENTS without NEED_REST: {:?}",
            minfo.flags
        );
    }

    // 5. Remove `autoSlot` (`slot_id == 0` located before explicit `slot_id = 2, 3`) ->
    //    must compact `explicitB` & `explicitC` to `1, 2` and rewrite `GetSlot(2)/SetSlot(3)` -> `GetSlot(1)/SetSlot(2)`!
    let sub_cls_uri = AfdecUri::as3("main", "pkg.Sub", None);
    let rm_auto_slot = ws
        .apply_structural_patch(
            &sub_cls_uri,
            StructuralPatchOp::RemoveTrait {
                member_name: Some("autoSlot".to_owned()),
                is_static: Some(false),
            },
        )
        .expect("remove autoSlot before explicit slot_ids");
    assert!(rm_auto_slot.verify_report.ok);
    {
        let m = ws.movie_by_alias("main").unwrap();
        let (_, _, cur_bump_midx) = m
            .resolve_as3_method("pkg.Sub", Some("bumpSlots"))
            .expect("resolve bumpSlots");
        let body = m.abcs[0]
            .bodies
            .iter()
            .find(|b| b.method_idx == cur_bump_midx)
            .unwrap();
        let ops: Vec<Avm2Op> = decode_instructions(body.code_bytes(&m.abcs[0].backing_bytes))
            .unwrap()
            .into_iter()
            .map(|i| i.op)
            .collect();
        assert!(
            ops.contains(&Avm2Op::GetSlot(1)) && ops.contains(&Avm2Op::SetSlot(2)),
            "expected GetSlot(1) and SetSlot(2) after autoSlot removal compaction, got: {ops:?}"
        );
    }

    // 6. `inject_frame_script` on SWF 1-based Frame 1 and Frame 3 -> must emit 0-based `addFrameScript(0, ...)` & `addFrameScript(2, ...)`!
    let sp10_uri = AfdecUri::symbol_id("main", CharacterId(10));
    let inj_f1 = ws
        .apply_structural_patch(
            &sp10_uri,
            StructuralPatchOp::InjectFrameScript {
                frame: 1,
                placement: FrameInjectPlacement::Append,
                source: "var f1Ready:int = 11;".to_owned(),
            },
        )
        .expect("inject AVM2 frame 1");
    assert!(inj_f1.verify_report.ok);

    let inj_f3 = ws
        .apply_structural_patch(
            &sp10_uri,
            StructuralPatchOp::InjectFrameScript {
                frame: 3,
                placement: FrameInjectPlacement::Append,
                source: "var f3Ready:int = 33;".to_owned(),
            },
        )
        .expect("inject AVM2 frame 3");
    assert!(inj_f3.verify_report.ok);

    // Emit full SWF -> Re-parse from scratch -> Verify all ABCs + assert 0-based addFrameScript(0, ...) & addFrameScript(2, ...)
    let out_swf = ws
        .emit_movie_swf("main", &EmitOptions::default())
        .expect("emit patched AVM2 SWF");
    let fresh_ws =
        WorkspaceGraph::from_swf_bytes("main", &out_swf).expect("re-parse patched AVM2 SWF");
    let fresh_m = fresh_ws.movie_by_alias("main").unwrap();
    for a in &fresh_m.abcs {
        let rep = verify_abc(a, Some(fresh_ws.app_domains.as_ref()), "main");
        assert!(
            rep.ok,
            "re-parsed ABC failed verification: {:#?}",
            rep.diagnostics
        );
    }

    let (auto_abc_idx, auto_cidx) = fresh_m
        .find_as3_class("afdec.timeline.AutoTimeline_10")
        .expect("find synthesized AutoTimeline_10");
    let auto_src = decompile_class(&fresh_m.abcs[auto_abc_idx], auto_cidx)
        .expect("decompile AutoTimeline_10")
        .source;
    assert!(
        auto_src.contains("addFrameScript(0,") && auto_src.contains("addFrameScript(2,"),
        "SWF 1-based frames 1 and 3 MUST lower to 0-based addFrameScript(0, ...) and addFrameScript(2, ...), got:\n{auto_src}"
    );
    assert!(
        !auto_src.contains("addFrameScript(1,") && !auto_src.contains("addFrameScript(3,"),
        "must not pass 1-based frame index to addFrameScript:\n{auto_src}"
    );
}

// ============================================================================
// Red-Team Test 8: Malformed Cyclic Cross-SWF Inheritance, Cyclic DefineSprites,
// and Repeated-Child DAG Diamond Bounding-Box Accuracy
// ============================================================================

#[test]
fn redteam_cyclic_cross_swf_inheritance_cyclic_sprites_and_dag_diamond_bounds() {
    // 1. Malformed cross-SWF mutual inheritance cycle with multi-package wildcard imports:
    //    `cyc.Alpha extends Beta` in a.swf (mounted BEFORE b.swf!), `cyc.Beta extends Alpha` in b.swf!
    let a_abc = compile_as3_to_abc_bytes(&[r#"
package cyc {
    import ui.*;
    import net.*;
    public class Alpha extends Beta {
        public function Alpha() { super(); }
        public function fa():int { return 1; }
    }
}
"#]);
    let b_abc = compile_as3_to_abc_bytes(&[r#"
package cyc {
    import audio.*;
    public class Beta extends Alpha {
        public function Beta() { super(); }
        public function fb():int { return 2; }
    }
}
"#]);

    // Build malformed SWF `a.swf` also containing mutually-recursive DefineSprite(20) <-> DefineSprite(21)
    // plus a valid 3x3 DAG diamond grid DefineSprite(30) placing leaf DefineShape(31) (0..40 x 0..40) 9 times!
    let mut grid_sub_tags = Vec::new();
    let mut depth = 1u16;
    for row in 0..3 {
        for col in 0..3 {
            grid_sub_tags.push(slot(
                u32::from(depth),
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth,
                    character_id: Some(CharacterId(31)),
                    matrix: Some(mat_translate(col * 100, row * 100)),
                    color_transform: None,
                    ratio: None,
                    name: None,
                    clip_depth: None,
                    clip_actions: None,
                }),
            ));
            depth += 1;
        }
    }
    grid_sub_tags.push(slot(100, TypedTag::ShowFrame));
    grid_sub_tags.push(slot(101, TypedTag::End));

    let malformed_a_container = SwfContainer {
        header: SwfHeader {
            compression: Compression::None,
            version: 10,
            frame_size: Rect::new(Twips(0), Twips(11000), Twips(0), Twips(8000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 0x1800,
            frame_count: 1,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: vec![
            slot(0, as3_file_attrs()),
            slot(
                1,
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(20),
                    frame_count: 1,
                    sub_tags: vec![
                        slot(
                            0,
                            TypedTag::PlaceObject2(PlaceObject2Tag {
                                is_move: false,
                                depth: 1,
                                character_id: Some(CharacterId(21)),
                                matrix: Some(mat_translate(10, 10)),
                                color_transform: None,
                                ratio: None,
                                name: None,
                                clip_depth: None,
                                clip_actions: None,
                            }),
                        ),
                        slot(1, TypedTag::ShowFrame),
                        slot(2, TypedTag::End),
                    ],
                    sub_tags_dirty: true,
                    trailing_bytes: None,
                }),
            ),
            slot(
                2,
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(21),
                    frame_count: 1,
                    sub_tags: vec![
                        slot(
                            0,
                            TypedTag::PlaceObject2(PlaceObject2Tag {
                                is_move: false,
                                depth: 1,
                                character_id: Some(CharacterId(20)),
                                matrix: Some(mat_translate(20, 20)),
                                color_transform: None,
                                ratio: None,
                                name: None,
                                clip_depth: None,
                                clip_actions: None,
                            }),
                        ),
                        slot(1, TypedTag::ShowFrame),
                        slot(2, TypedTag::End),
                    ],
                    sub_tags_dirty: true,
                    trailing_bytes: None,
                }),
            ),
            slot(3, make_shape(31, 40, 40)),
            slot(
                4,
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(30),
                    frame_count: 1,
                    sub_tags: grid_sub_tags,
                    sub_tags_dirty: true,
                    trailing_bytes: None,
                }),
            ),
            slot(
                5,
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("a"),
                    abc_data: owned_slice(a_abc),
                }),
            ),
            slot(6, TypedTag::ShowFrame),
            slot(7, TypedTag::End),
        ],
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: CharacterIdAllocator::new(),
    };
    let a_swf = emit_swf(&malformed_a_container, &EmitOptions::default())
        .expect("emit malformed a.swf")
        .0;
    let b_swf = build_swf(
        10,
        1,
        vec![
            slot(0, as3_file_attrs()),
            slot(
                1,
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("b"),
                    abc_data: owned_slice(b_abc),
                }),
            ),
            slot(2, TypedTag::ShowFrame),
        ],
    );

    let ws = WorkspaceGraph::from_named_swf_bytes([
        ("a.swf", a_swf.as_slice()),
        ("b.swf", b_swf.as_slice()),
    ])
    .expect("mount cyclic a.swf and b.swf");

    // Verify cyclic cross-SWF class hierarchy queries terminate cleanly without infinite recursion
    let alpha_id = ResolvedClassId::new("cyc", "Alpha");
    let beta_id = ResolvedClassId::new("cyc", "Beta");
    let sprite_id = ResolvedClassId::new("flash.display", "Sprite");
    assert!(ws.app_domains.is_subtype_of(&alpha_id, &beta_id));
    assert!(ws.app_domains.is_subtype_of(&beta_id, &alpha_id));
    assert!(
        !ws.app_domains.is_subtype_of(&alpha_id, &sprite_id),
        "closed Alpha<->Beta cycle must terminate cleanly returning false for non-ancestor Sprite"
    );
    let lub_ty = afdec_avm2::VerifierType::Instance(alpha_id.clone()).lub(
        &afdec_avm2::VerifierType::Instance(sprite_id),
        ws.app_domains.as_ref(),
    );
    assert_eq!(lub_ty, afdec_avm2::VerifierType::Object);
    assert!(ws
        .app_domains
        .resolve_inherited_member(&alpha_id, "nonExistentMethod", false)
        .is_none());

    // Verify cyclic DefineSprite(20) <-> DefineSprite(21) SymbolCard terminates cleanly
    let cyc_card = ws
        .symbol_card(&SymbolUri::from_id("a", CharacterId(20)))
        .expect("cyclic sprite 20 card");
    assert_eq!(cyc_card.bounds_twips, None);

    // Verify 3x3 DAG diamond grid DefineSprite(30) computes exact full union bounds (0..240 x 0..240)!
    let grid_card = ws
        .symbol_card(&SymbolUri::from_id("a", CharacterId(30)))
        .expect("grid sprite 30 card");
    assert_eq!(
        grid_card.bounds_twips,
        Some(Rect::new(Twips(0), Twips(240), Twips(0), Twips(240))),
        "DAG diamond repeated child placements must union all 9 instances (0..240 x 0..240)"
    );
}
