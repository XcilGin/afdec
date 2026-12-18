//! Comprehensive acceptance suite for `P1-3` (Structured Component-Level Visual Diff Engine)
//! and `P0-2` (Render Cache Memory Accounting, Budget LRU Eviction & Deterministic PNG Reloading):
//! 1. Unchanged multi-layer hierarchical scenes produce zero pixel/structural false positives + sub-pixel epsilon filtering;
//! 2. Component translation, scaling, rotation, added/removed components, and hierarchy attribution (no passive child spam);
//! 3. Appearance diffs: `ColorTransform` / alpha opacity, `BlendMode`, surface filters (`Glow` / `DropShadow`), and `CharacterId` costume swaps;
//! 4. Dynamic `DefineEditText` text growth triggering bounding-box overflow (`overflow_changed` / `newly_overflowing`), font size & color diffs;
//! 5. Overlapping panels front/back z-order occlusion flip (`OcclusionFlipped`, both named and unnamed) + newly introduced overlap (`NewOverlapOcclusion`) + high-contrast diff overlay PNG verification;
//! 6. `HeadlessRenderer::memory_stats()`, `resident_cache_bytes()`, `purge_unused_font_outlines()`, `RenderCacheBudget` LRU eviction, `clear_caches()`, and 100% bit-exact `blake3` PNG digest invariance before and after eviction.

use afdec_core::{
    CharacterId, ColorTransform, Fixed16, Fixed8, Matrix2D, Rect, RectPx, Rgba, RgbaHex,
    SymbolSelector, SymbolTarget, SymbolUri, TagSlotId, Twips,
};
use afdec_graph::{BlendModeSpec, WorkspaceGraph};
use afdec_render::{
    diff_workspace_renders, HeadlessRenderer, OcclusionChangeKind, RenderCacheBudget,
    RenderRequest, RenderTarget, VisualDiffOptions, VisualDiffRequest,
};
use afdec_swf::tag::{
    BlendMode, DefineBitsLosslessTag, DefineEditTextTag, DefineFont2Tag, DefineShapeTag,
    DefineSpriteTag, DefineTextTag, EditTextLayout, GlyphEntry, PlaceObject2Tag, PlaceObject3Tag,
    RemoveObject2Tag, SwfFilter, TextRecord,
};
use afdec_swf::{
    compress_zlib_payload, emit_swf, CharacterIdAllocator, Compression, EmitOptions, PayloadSlice,
    RawSwfBuffer, SwfContainer, SwfHeader, SwfString, TagSlot, TypedTag,
};
use afdec_vg::{
    emit_shape_spec, encode_plain_shape, ShapeEmitOptions, ShapeRecord, StyleChangeRecord,
    SwfShape, VgFill, VgLayer, VgPrimitive, VgShapeSpec,
};
use std::io::Cursor;

// ============================================================================
// Synthetic In-Memory SWF Builders & PNG Helpers
// ============================================================================

fn mat_translate(tx_px: f32, ty_px: f32) -> Matrix2D {
    Matrix2D {
        tx: Twips::from_px_f32(tx_px),
        ty: Twips::from_px_f32(ty_px),
        ..Matrix2D::IDENTITY
    }
}

fn mat_scale_translate(sx: f64, sy: f64, tx_px: f32, ty_px: f32) -> Matrix2D {
    Matrix2D {
        a: Fixed16::from_f64_clamped(sx),
        d: Fixed16::from_f64_clamped(sy),
        tx: Twips::from_px_f32(tx_px),
        ty: Twips::from_px_f32(ty_px),
        ..Matrix2D::IDENTITY
    }
}

fn mat_rotate_translate(deg: f64, tx_px: f32, ty_px: f32) -> Matrix2D {
    let rad = deg.to_radians();
    let cos = rad.cos();
    let sin = rad.sin();
    Matrix2D {
        a: Fixed16::from_f64_clamped(cos),
        b: Fixed16::from_f64_clamped(sin),
        c: Fixed16::from_f64_clamped(-sin),
        d: Fixed16::from_f64_clamped(cos),
        tx: Twips::from_px_f32(tx_px),
        ty: Twips::from_px_f32(ty_px),
    }
}

fn make_solid_rect_shape(id: u16, x: f32, y: f32, w: f32, h: f32, color: Rgba) -> DefineShapeTag {
    let spec = VgShapeSpec {
        layers: vec![VgLayer {
            fill: Some(VgFill::Solid {
                color: RgbaHex(color),
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x,
                y,
                w,
                h,
                rx: 0.0,
                ry: 0.0,
            }],
        }],
        ..Default::default()
    };
    emit_shape_spec(CharacterId(id), &spec, &ShapeEmitOptions::default())
        .expect("emit rect shape")
        .tag
}

fn build_swf(frame_w_px: i32, frame_h_px: i32, frame_count: u16, tags: Vec<TypedTag>) -> Vec<u8> {
    let mut c = SwfContainer {
        header: SwfHeader {
            compression: Compression::None,
            version: 10,
            frame_size: Rect::new(
                Twips::ZERO,
                Twips(frame_w_px * 20),
                Twips::ZERO,
                Twips(frame_h_px * 20),
            ),
            raw_frame_size_span: None,
            frame_rate_fixed8: 24 << 8,
            frame_count: frame_count.max(1),
            dirty: true,
        },
        raw: RawSwfBuffer::new(Vec::new()),
        tags: Vec::new(),
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: CharacterIdAllocator::new(),
    };
    for (i, t) in tags.into_iter().enumerate() {
        c.tags.push(TagSlot::new_parsed(TagSlotId(i as u32), t));
    }
    c.tags
        .push(TagSlot::new_parsed(TagSlotId(99_999), TypedTag::End));
    let (bytes, _) = emit_swf(&c, &EmitOptions::default()).expect("emit synthetic swf");
    bytes
}

fn decode_png_rgba(png_bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let decoder = png::Decoder::new(Cursor::new(png_bytes));
    let mut reader = decoder.read_info().expect("valid PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size().expect("PNG buffer size")];
    let info = reader.next_frame(&mut buf).expect("valid PNG frame");
    assert_eq!(info.color_type, png::ColorType::Rgba);
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    (info.width, info.height, buf[..info.buffer_size()].to_vec())
}

fn pixel_at(rgba: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let o = ((y * w + x) * 4) as usize;
    [rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]
}

fn place2(depth: u16, char_id: u16, matrix: Matrix2D, name: Option<&str>) -> TypedTag {
    TypedTag::PlaceObject2(PlaceObject2Tag {
        is_move: false,
        depth,
        character_id: Some(CharacterId(char_id)),
        matrix: Some(matrix),
        color_transform: None,
        ratio: None,
        name: name.map(SwfString::from_utf8),
        clip_depth: None,
        clip_actions: None,
    })
}

// ============================================================================
// 1. Unchanged Scene Zero False Positives & Sub-Pixel Noise Filtering
// ============================================================================

#[test]
fn unchanged_scene_produces_zero_false_positives_and_filters_subpixel_noise() {
    let bg_shape = make_solid_rect_shape(1, 0.0, 0.0, 140.0, 80.0, Rgba::new(34, 42, 68, 255));
    let btn_shape = make_solid_rect_shape(2, 0.0, 0.0, 60.0, 24.0, Rgba::new(230, 80, 60, 255));
    let edit_txt = DefineEditTextTag {
        id: CharacterId(3),
        bounds: Rect::new(Twips(0), Twips(2000), Twips(0), Twips(520)),
        word_wrap: true,
        multiline: true,
        password: false,
        read_only: true,
        auto_size: false,
        no_select: true,
        border: false,
        was_static: false,
        html: false,
        use_outlines: false,
        font_id: None,
        font_class: Some(SwfString::from_utf8("_sans")),
        font_height: Some(280),
        text_color: Some(Rgba::new(255, 255, 255, 255)),
        max_length: None,
        layout: None,
        variable_name: SwfString::from_utf8("titleVar"),
        initial_text: Some(SwfString::from_utf8("Ready")),
    };

    let card_sprite = DefineSpriteTag {
        id: CharacterId(4),
        frame_count: 1,
        sub_tags: vec![
            TagSlot::new_parsed(TagSlotId(1), place2(1, 1, Matrix2D::IDENTITY, Some("bg"))),
            TagSlot::new_parsed(
                TagSlotId(2),
                place2(2, 2, mat_translate(40.0, 44.0), Some("btnStart")),
            ),
            TagSlot::new_parsed(
                TagSlotId(3),
                place2(3, 3, mat_translate(12.0, 10.0), Some("lblTitle")),
            ),
            TagSlot::new_parsed(TagSlotId(4), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(5), TypedTag::End),
        ],
        sub_tags_dirty: true,
        trailing_bytes: None,
    };

    let swf = build_swf(
        220,
        140,
        1,
        vec![
            TypedTag::DefineShape(bg_shape.clone()),
            TypedTag::DefineShape(btn_shape.clone()),
            TypedTag::DefineEditText(edit_txt.clone()),
            TypedTag::DefineSprite(card_sprite.clone()),
            place2(1, 4, mat_translate(20.0, 20.0), Some("hudCard")),
            TypedTag::ShowFrame,
        ],
    );

    let ws_a = WorkspaceGraph::from_swf_bytes("main", &swf).unwrap();
    let ws_b = WorkspaceGraph::from_swf_bytes("main", &swf).unwrap();
    let req = RenderRequest::new(RenderTarget::Stage {
        movie: "main".into(),
        frame: 1,
    });

    let mut renderer = HeadlessRenderer::new();
    let report = renderer
        .diff_renders(&ws_a, &req, &ws_b, &req, &VisualDiffOptions::default())
        .expect("diff unchanged scene");

    assert!(report.identical_pixels);
    assert_eq!(report.changed_pixel_count, 0);
    assert_eq!(report.changed_ratio, 0.0);
    assert_eq!(report.max_channel_delta, 0);
    assert_eq!(report.changed_bounds_px, None);
    assert!(!report.has_structural_changes);
    assert!(report.added_components.is_empty());
    assert!(report.removed_components.is_empty());
    assert!(report.geometry_changes.is_empty());
    assert!(report.appearance_changes.is_empty());
    assert!(report.text_changes.is_empty());
    assert!(report.occlusion_and_order_changes.is_empty());
    assert_eq!(report.before_components.len(), 4); // hudCard + bg + btnStart + lblTitle

    // Verify sub-pixel translation noise (0.10 px = 2 twips) is suppressed when epsilon_px = 0.50
    let swf_subpx = build_swf(
        220,
        140,
        1,
        vec![
            TypedTag::DefineShape(bg_shape),
            TypedTag::DefineShape(btn_shape),
            TypedTag::DefineEditText(edit_txt),
            TypedTag::DefineSprite(card_sprite),
            place2(1, 4, mat_translate(20.10, 20.05), Some("hudCard")),
            TypedTag::ShowFrame,
        ],
    );
    let ws_subpx = WorkspaceGraph::from_swf_bytes("main", &swf_subpx).unwrap();
    let subpx_opts = VisualDiffOptions {
        epsilon_px: 0.5,
        ..Default::default()
    };
    let subpx_report = renderer
        .diff_renders(&ws_a, &req, &ws_subpx, &req, &subpx_opts)
        .expect("diff sub-pixel shift");
    assert!(
        subpx_report.geometry_changes.is_empty(),
        "sub-pixel jitter below epsilon_px must not trigger geometry_changes: {:?}",
        subpx_report.geometry_changes
    );
}

// ============================================================================
// 2. Geometry Diffs (Translation, Scale, Rotation), Added/Removed & Attribution
// ============================================================================

#[test]
fn geometry_translation_scaling_rotation_and_added_removed_components() {
    let panel_bg = make_solid_rect_shape(1, 0.0, 0.0, 80.0, 40.0, Rgba::new(40, 120, 210, 255));
    let panel_icon = make_solid_rect_shape(2, 0.0, 0.0, 16.0, 16.0, Rgba::new(255, 220, 60, 255));
    let arrow_shape = make_solid_rect_shape(3, -20.0, -5.0, 40.0, 10.0, Rgba::new(80, 230, 140, 255));
    let splash_tip = make_solid_rect_shape(4, 0.0, 0.0, 50.0, 16.0, Rgba::new(180, 180, 200, 255));
    let toast_banner = make_solid_rect_shape(5, 0.0, 0.0, 90.0, 22.0, Rgba::new(255, 140, 0, 255));

    // Container sprite #6 ("panelCard") with two internal child shapes that do NOT move locally
    let panel_sprite = DefineSpriteTag {
        id: CharacterId(6),
        frame_count: 1,
        sub_tags: vec![
            TagSlot::new_parsed(TagSlotId(1), place2(1, 1, Matrix2D::IDENTITY, Some("bg"))),
            TagSlot::new_parsed(
                TagSlotId(2),
                place2(2, 2, mat_translate(8.0, 8.0), Some("icon")),
            ),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(4), TypedTag::End),
        ],
        sub_tags_dirty: true,
        trailing_bytes: None,
    };

    // Multi-frame Stage:
    // Frame 1: panelCard at (20, 25) 1x1, compassArrow at (170, 50) 0 deg, splashTip at depth 3
    // Frame 2: panelCard moved to (55, 45) & scaled (1.5x, 1.25x -> 120x50, dx=+35, dy=+20, dw=+40, dh=+10),
    //          compassArrow rotated +30 deg, splashTip removed, toastBanner added at depth 4!
    let swf = build_swf(
        260,
        160,
        2,
        vec![
            TypedTag::DefineShape(panel_bg),
            TypedTag::DefineShape(panel_icon),
            TypedTag::DefineShape(arrow_shape),
            TypedTag::DefineShape(splash_tip),
            TypedTag::DefineShape(toast_banner),
            TypedTag::DefineSprite(panel_sprite),
            // Frame 1
            place2(1, 6, mat_translate(20.0, 25.0), Some("panelCard")),
            place2(2, 3, mat_rotate_translate(0.0, 170.0, 50.0), Some("compassArrow")),
            place2(3, 4, mat_translate(20.0, 120.0), Some("splashTip")),
            TypedTag::ShowFrame,
            // Frame 2
            TypedTag::PlaceObject2(PlaceObject2Tag {
                is_move: true,
                depth: 1,
                character_id: None,
                matrix: Some(mat_scale_translate(1.5, 1.25, 55.0, 45.0)),
                color_transform: None,
                ratio: None,
                name: None,
                clip_depth: None,
                clip_actions: None,
            }),
            TypedTag::PlaceObject2(PlaceObject2Tag {
                is_move: true,
                depth: 2,
                character_id: None,
                matrix: Some(mat_rotate_translate(30.0, 170.0, 50.0)),
                color_transform: None,
                ratio: None,
                name: None,
                clip_depth: None,
                clip_actions: None,
            }),
            TypedTag::RemoveObject2(RemoveObject2Tag { depth: 3 }),
            place2(4, 5, mat_translate(140.0, 118.0), Some("toastBanner")),
            TypedTag::ShowFrame,
        ],
    );

    let ws = WorkspaceGraph::from_swf_bytes("game", &swf).unwrap();
    let req_f1 = RenderRequest::new(RenderTarget::Stage {
        movie: "game".into(),
        frame: 1,
    });
    let req_f2 = RenderRequest::new(RenderTarget::Stage {
        movie: "game".into(),
        frame: 2,
    });

    let mut renderer = HeadlessRenderer::new();
    let vreq = VisualDiffRequest::new(req_f1, req_f2);
    let report = renderer.diff_request(&ws, &ws, &vreq).expect("diff frames 1->2");

    assert!(!report.identical_pixels);
    assert!(report.changed_pixel_count > 500);
    assert!(report.changed_ratio > 0.01);
    assert!(report.max_channel_delta >= 180);
    assert!(report.changed_bounds_px.is_some());
    assert!(report.has_structural_changes);

    // Added & Removed
    assert_eq!(report.removed_components.len(), 1);
    assert_eq!(report.removed_components[0].component_id, "splashTip");
    assert_eq!(report.added_components.len(), 1);
    assert_eq!(report.added_components[0].component_id, "toastBanner");

    // Geometry: ONLY `panelCard` and `compassArrow` should be attributed (no duplicate internal `panelCard/bg` or `panelCard/icon`!)
    assert_eq!(
        report.geometry_changes.len(),
        2,
        "passive children inside moved panelCard must not spam geometry_changes: {:?}",
        report.geometry_changes
    );

    let panel_geo = report
        .geometry_changes
        .iter()
        .find(|g| g.component_id == "panelCard")
        .expect("panelCard geometry diff");
    assert!(panel_geo.translated);
    assert!(panel_geo.resized);
    assert!(!panel_geo.rotated_or_skewed);
    assert!((panel_geo.dx_px - 35.0).abs() < 0.1, "dx={}", panel_geo.dx_px);
    assert!((panel_geo.dy_px - 20.0).abs() < 0.1, "dy={}", panel_geo.dy_px);
    assert!((panel_geo.dw_px - 40.0).abs() < 0.1, "dw={}", panel_geo.dw_px);
    assert!((panel_geo.dh_px - 10.0).abs() < 0.1, "dh={}", panel_geo.dh_px);
    assert!((panel_geo.scale_x_after - 1.5).abs() < 0.01);
    assert!((panel_geo.scale_y_after - 1.25).abs() < 0.01);

    let arrow_geo = report
        .geometry_changes
        .iter()
        .find(|g| g.component_id == "compassArrow")
        .expect("compassArrow geometry diff");
    assert!(arrow_geo.rotated_or_skewed);
    assert!(
        (arrow_geo.delta_rotation_deg - 30.0).abs() < 0.5,
        "delta_rot={}",
        arrow_geo.delta_rotation_deg
    );
}

// ============================================================================
// 3. Appearance Diffs: Alpha / ColorTransform, BlendMode, Filters & Costume Swap
// ============================================================================

#[test]
fn appearance_alpha_blend_mode_filters_and_character_costume_swap() {
    let backdrop = make_solid_rect_shape(1, 0.0, 0.0, 180.0, 120.0, Rgba::new(30, 50, 80, 255));
    let orb = make_solid_rect_shape(2, 0.0, 0.0, 50.0, 50.0, Rgba::new(120, 180, 255, 255));
    let sword_bronze = make_solid_rect_shape(10, 0.0, 0.0, 32.0, 32.0, Rgba::new(176, 118, 58, 255));
    let sword_gold = make_solid_rect_shape(11, 0.0, 0.0, 32.0, 32.0, Rgba::new(255, 215, 0, 255));

    let swf_before = build_swf(
        200,
        140,
        1,
        vec![
            TypedTag::DefineShape(backdrop.clone()),
            TypedTag::DefineShape(orb.clone()),
            TypedTag::DefineShape(sword_bronze.clone()),
            TypedTag::DefineShape(sword_gold.clone()),
            place2(1, 1, Matrix2D::IDENTITY, Some("backdrop")),
            TypedTag::PlaceObject3(PlaceObject3Tag {
                is_move: false,
                depth: 2,
                has_image: false,
                has_class_name_flag: false,
                reserved_flags2_hi: 0,
                class_name: None,
                character_id: Some(CharacterId(2)),
                matrix: Some(mat_translate(30.0, 30.0)),
                color_transform: Some(ColorTransform::IDENTITY),
                ratio: None,
                name: Some(SwfString::from_utf8("fxOrb")),
                clip_depth: None,
                surface_filter_list: None,
                blend_mode: Some(BlendMode::Normal),
                bitmap_cache: None,
                visible: None,
                background_color: None,
                clip_actions: None,
            }),
            place2(3, 10, mat_translate(120.0, 24.0), Some("weaponSlot")),
            place2(4, 10, mat_translate(120.0, 72.0), None), // unnamed depth:4 costume slot
            TypedTag::ShowFrame,
        ],
    );

    let mut half_alpha = ColorTransform::IDENTITY;
    half_alpha.a_mult = 128; // ~50% alpha
    half_alpha.r_add = 30;

    let glow = SwfFilter::Glow {
        color: Rgba::new(255, 80, 200, 255),
        blur_x: Fixed16::from_f64_clamped(8.0),
        blur_y: Fixed16::from_f64_clamped(8.0),
        strength: Fixed8::from_f32_clamped(2.0),
        flags: 0x21,
    };

    let swf_after = build_swf(
        200,
        140,
        1,
        vec![
            TypedTag::DefineShape(backdrop),
            TypedTag::DefineShape(orb),
            TypedTag::DefineShape(sword_bronze),
            TypedTag::DefineShape(sword_gold),
            place2(1, 1, Matrix2D::IDENTITY, Some("backdrop")),
            TypedTag::PlaceObject3(PlaceObject3Tag {
                is_move: false,
                depth: 2,
                has_image: false,
                has_class_name_flag: false,
                reserved_flags2_hi: 0,
                class_name: None,
                character_id: Some(CharacterId(2)),
                matrix: Some(mat_translate(30.0, 30.0)),
                color_transform: Some(half_alpha),
                ratio: None,
                name: Some(SwfString::from_utf8("fxOrb")),
                clip_depth: None,
                surface_filter_list: Some(vec![glow]),
                blend_mode: Some(BlendMode::Screen),
                bitmap_cache: None,
                visible: None,
                background_color: None,
                clip_actions: None,
            }),
            place2(3, 11, mat_translate(120.0, 24.0), Some("weaponSlot")), // #10 -> #11 named
            place2(4, 11, mat_translate(120.0, 72.0), None),               // #10 -> #11 unnamed at depth 4
            TypedTag::ShowFrame,
        ],
    );

    let ws_before = WorkspaceGraph::from_swf_bytes("ui", &swf_before).unwrap();
    let ws_after = WorkspaceGraph::from_swf_bytes("ui", &swf_after).unwrap();
    let req = RenderRequest::new(RenderTarget::Stage {
        movie: "ui".into(),
        frame: 1,
    });

    let report = diff_workspace_renders(
        &ws_before,
        &req,
        &ws_after,
        &req,
        &VisualDiffOptions::default(),
    )
    .expect("appearance diff");

    assert!(report.added_components.is_empty(), "costume swaps must pair rather than add/remove");
    assert!(report.removed_components.is_empty());
    assert_eq!(report.appearance_changes.len(), 3);

    let orb_diff = report
        .appearance_changes
        .iter()
        .find(|a| a.component_id == "fxOrb")
        .expect("fxOrb appearance diff");
    assert!(orb_diff.alpha_changed);
    assert!((orb_diff.alpha_before - 1.0).abs() < 0.01);
    assert!((orb_diff.alpha_after - (127.0 / 255.0)).abs() < 0.02);
    assert!(orb_diff.color_transform_changed);
    assert!(orb_diff.blend_mode_changed);
    assert_eq!(orb_diff.blend_mode_before, BlendModeSpec::Normal);
    assert_eq!(orb_diff.blend_mode_after, BlendModeSpec::Screen);
    assert!(orb_diff.filters_changed);
    assert_eq!(orb_diff.added_filters.len(), 1);
    assert_eq!(orb_diff.added_filters[0].kind, "glow");
    assert!(orb_diff.removed_filters.is_empty());

    let weapon_named = report
        .appearance_changes
        .iter()
        .find(|a| a.instance_name.as_deref() == Some("weaponSlot"))
        .expect("named weaponSlot costume swap");
    assert!(weapon_named.character_changed);
    assert_eq!(weapon_named.character_id_before, CharacterId(10));
    assert_eq!(weapon_named.character_id_after, CharacterId(11));

    let weapon_unnamed = report
        .appearance_changes
        .iter()
        .find(|a| a.instance_name.is_none())
        .expect("unnamed depth:4 costume swap");
    assert!(weapon_unnamed.character_changed);
    assert_eq!(weapon_unnamed.character_id_before, CharacterId(10));
    assert_eq!(weapon_unnamed.character_id_after, CharacterId(11));
}

// ============================================================================
// 4. Dynamic EditText Growth Triggering Box Overflow + Font Size & Color Diff
// ============================================================================

#[test]
fn dynamic_text_growth_triggers_box_overflow_and_style_changes() {
    let make_edit_swf = |text: &str, font_height_twips: u16, color: Rgba| {
        let edit = DefineEditTextTag {
            id: CharacterId(20),
            bounds: Rect::new(Twips(0), Twips(2000), Twips(0), Twips(560)), // 100 x 28 px tight box
            word_wrap: true,
            multiline: true,
            password: false,
            read_only: true,
            auto_size: false,
            no_select: true,
            border: true,
            was_static: false,
            html: false,
            use_outlines: false,
            font_id: None,
            font_class: Some(SwfString::from_utf8("Arial")),
            font_height: Some(font_height_twips),
            text_color: Some(color),
            max_length: None,
            layout: Some(EditTextLayout {
                align: 0,
                left_margin: 0,
                right_margin: 0,
                indent: 0,
                leading: 40,
            }),
            variable_name: SwfString::from_utf8("statusMsg"),
            initial_text: Some(SwfString::from_utf8(text)),
        };
        build_swf(
            140,
            60,
            1,
            vec![
                TypedTag::DefineEditText(edit),
                place2(1, 20, mat_translate(10.0, 12.0), Some("lblStatus")),
                TypedTag::ShowFrame,
            ],
        )
    };

    let swf_fit = make_edit_swf("HP: 99", 280, Rgba::new(20, 20, 20, 255)); // 14 px, fits in 1 line
    let swf_ovf = make_edit_swf(
        "CRITICAL OVERFLOW: Boss enraged phase 3 unlocked — incoming lethal AoE strike!",
        320, // 16 px
        Rgba::new(220, 30, 40, 255),
    );

    let ws_fit = WorkspaceGraph::from_swf_bytes("hud", &swf_fit).unwrap();
    let ws_ovf = WorkspaceGraph::from_swf_bytes("hud", &swf_ovf).unwrap();
    let req = RenderRequest::new(RenderTarget::Stage {
        movie: "hud".into(),
        frame: 1,
    });

    let mut renderer = HeadlessRenderer::new();
    let report = renderer
        .diff_renders(
            &ws_fit,
            &req,
            &ws_ovf,
            &req,
            &VisualDiffOptions {
                emit_diff_png: true,
                ..Default::default()
            },
        )
        .expect("diff dynamic text overflow");

    assert!(!report.identical_pixels);
    assert_eq!(report.text_changes.len(), 1);
    let tc = &report.text_changes[0];
    assert_eq!(tc.component_id, "lblStatus");
    assert!(tc.is_dynamic);
    assert!(tc.text_changed);
    assert_eq!(tc.text_before, "HP: 99");
    assert!(tc.font_size_changed);
    assert_eq!(tc.font_size_px_before, Some(14.0));
    assert_eq!(tc.font_size_px_after, Some(16.0));
    assert!(tc.color_changed);
    assert!(!tc.overflows_before);
    assert!(tc.overflows_after);
    assert!(tc.overflow_changed);
    assert!(tc.newly_overflowing);
    assert!(tc.lines_after >= 3, "expected wrapped multi-line overflow, got {}", tc.lines_after);
    assert!(report.diff_png_bytes.is_some());

    // Also verify diffing a standalone leaf `RenderTarget::Symbol` (`DefineEditText` #20) directly
    let sym_req = RenderRequest::new(RenderTarget::Symbol {
        uri: SymbolUri {
            movie: "hud".into(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(20))),
        },
        frame: 1,
    });
    let sym_report = renderer
        .diff_renders(
            &ws_fit,
            &sym_req,
            &ws_ovf,
            &sym_req,
            &VisualDiffOptions::default(),
        )
        .expect("diff standalone EditText symbol");
    assert_eq!(sym_report.text_changes.len(), 1);
    assert!(sym_report.text_changes[0].newly_overflowing);
}

// ============================================================================
// 5. Overlapping Panels Z-Order Occlusion Flip & Unintended Overlap + Diff PNG
// ============================================================================

#[test]
fn overlapping_panels_z_order_occlusion_flip_new_overlap_and_diff_png() {
    let blue_panel = make_solid_rect_shape(1, 0.0, 0.0, 100.0, 80.0, Rgba::new(25, 95, 220, 255));
    let red_panel = make_solid_rect_shape(2, 0.0, 0.0, 100.0, 80.0, Rgba::new(230, 45, 60, 255));
    let chip_left = make_solid_rect_shape(3, 0.0, 0.0, 50.0, 24.0, Rgba::new(40, 190, 110, 255));
    let chip_right = make_solid_rect_shape(4, 0.0, 0.0, 50.0, 24.0, Rgba::new(240, 180, 30, 255));

    // Frame 1:
    // - depth 1: panelBlue at (20, 20) -> [20..120, 20..100]
    // - depth 2: panelRed at (60, 40)  -> [60..160, 40..120] (occludes panelBlue over [60..120, 40..100] = 60x60!)
    // - depth 3: chipLeft at (20, 135) -> [20..70, 135..159]
    // - depth 4: chipRight at (110, 135) -> [110..160, 135..159] (disjoint from chipLeft!)
    //
    // Frame 2:
    // - depth 1: panelRed at (60, 40)
    // - depth 2: panelBlue at (20, 20) (z-order flipped: panelBlue now occludes panelRed!)
    // - depth 3: chipLeft moved to (80, 135) -> [80..130, 135..159] (now overlaps chipRight over [110..130, 135..159]!)
    // - depth 4: chipRight stays at (110, 135) (occludes moved chipLeft!)
    let swf_named = build_swf(
        200,
        180,
        2,
        vec![
            TypedTag::DefineShape(blue_panel.clone()),
            TypedTag::DefineShape(red_panel.clone()),
            TypedTag::DefineShape(chip_left),
            TypedTag::DefineShape(chip_right),
            // Frame 1
            place2(1, 1, mat_translate(20.0, 20.0), Some("panelBlue")),
            place2(2, 2, mat_translate(60.0, 40.0), Some("panelRed")),
            place2(3, 3, mat_translate(20.0, 135.0), Some("chipLeft")),
            place2(4, 4, mat_translate(110.0, 135.0), Some("chipRight")),
            TypedTag::ShowFrame,
            // Frame 2: swap depths 1 & 2, and slide chipLeft into chipRight
            TypedTag::RemoveObject2(RemoveObject2Tag { depth: 1 }),
            TypedTag::RemoveObject2(RemoveObject2Tag { depth: 2 }),
            place2(1, 2, mat_translate(60.0, 40.0), Some("panelRed")),
            place2(2, 1, mat_translate(20.0, 20.0), Some("panelBlue")),
            TypedTag::PlaceObject2(PlaceObject2Tag {
                is_move: true,
                depth: 3,
                character_id: None,
                matrix: Some(mat_translate(80.0, 135.0)),
                color_transform: None,
                ratio: None,
                name: None,
                clip_depth: None,
                clip_actions: None,
            }),
            TypedTag::ShowFrame,
        ],
    );

    let ws = WorkspaceGraph::from_swf_bytes("occl", &swf_named).unwrap();
    let f1 = RenderRequest::new(RenderTarget::Stage {
        movie: "occl".into(),
        frame: 1,
    });
    let f2 = RenderRequest::new(RenderTarget::Stage {
        movie: "occl".into(),
        frame: 2,
    });

    let mut renderer = HeadlessRenderer::new();
    let report = renderer
        .diff_renders(
            &ws,
            &f1,
            &ws,
            &f2,
            &VisualDiffOptions {
                emit_diff_png: true,
                ..Default::default()
            },
        )
        .expect("diff occlusion flip");

    assert!(report.added_components.is_empty());
    assert!(report.removed_components.is_empty());
    assert!(!report.identical_pixels);
    // Overlap [60..120, 40..100] = 3,600 pixels flipped from red to blue + chipLeft slide pixels
    assert!(
        report.changed_pixel_count >= 3600,
        "changed_pixel_count={}",
        report.changed_pixel_count
    );

    // 1. Verify `OcclusionFlipped` between `panelBlue` and `panelRed`
    let flip = report
        .occlusion_and_order_changes
        .iter()
        .find(|o| o.kind == OcclusionChangeKind::OcclusionFlipped)
        .expect("must detect OcclusionFlipped between panelBlue and panelRed");
    assert!(flip.order_flipped);
    assert!(flip.active_occlusion_changed);
    assert_eq!(flip.occluding_component_before.as_deref(), Some("panelRed"));
    assert_eq!(flip.occluded_component_before.as_deref(), Some("panelBlue"));
    assert_eq!(flip.occluding_component_after.as_deref(), Some("panelBlue"));
    assert_eq!(flip.occluded_component_after.as_deref(), Some("panelRed"));
    assert_eq!(
        flip.overlap_bounds_after_px,
        Some(RectPx::new(60.0, 40.0, 60.0, 60.0))
    );
    assert!((flip.overlap_area_after_px2 - 3600.0).abs() < 0.5);

    // 2. Verify `NewOverlapOcclusion` between `chipLeft` and `chipRight`
    let new_ov = report
        .occlusion_and_order_changes
        .iter()
        .find(|o| o.kind == OcclusionChangeKind::NewOverlapOcclusion)
        .expect("must detect NewOverlapOcclusion between chipLeft and chipRight");
    assert!(!new_ov.order_flipped);
    assert!(new_ov.active_occlusion_changed);
    assert_eq!(new_ov.overlap_bounds_before_px, None);
    assert_eq!(
        new_ov.overlap_bounds_after_px,
        Some(RectPx::new(110.0, 135.0, 20.0, 24.0))
    );
    assert_eq!(new_ov.occluding_component_after.as_deref(), Some("chipRight"));
    assert_eq!(new_ov.occluded_component_after.as_deref(), Some("chipLeft"));

    // 3. Verify diff annotation PNG decoding & visual contrast
    let diff_png = report.diff_png_bytes.as_deref().expect("diff PNG bytes emitted");
    let (dw, dh, diff_rgba) = decode_png_rgba(diff_png);
    assert_eq!((dw, dh), (200, 180));

    // Unchanged interior of panelBlue (35, 35) must be rendered as semi-transparent grayscale (`R == G == B`)
    let gray_px = pixel_at(&diff_rgba, dw, 35, 35);
    assert_eq!(gray_px[0], gray_px[1], "unchanged base pixel should be grayscale: {gray_px:?}");
    assert_eq!(gray_px[1], gray_px[2], "unchanged base pixel should be grayscale: {gray_px:?}");
    assert!(gray_px[3] > 30 && gray_px[3] < 200, "unchanged base pixel should be semi-transparent: {gray_px:?}");

    // Interior of flipped overlap region (90, 70) must be bright saturated highlight!
    let hi_px = pixel_at(&diff_rgba, dw, 90, 70);
    assert!(
        hi_px[0] >= 220 && hi_px[3] >= 185 && hi_px[0] > hi_px[1] + 80,
        "changed overlap interior must be highlighted vividly: {hi_px:?}"
    );

    // 4. Also verify UNNAMED overlapping panels swapping depths (`instance_name: None`)
    let swf_unnamed = build_swf(
        180,
        140,
        2,
        vec![
            TypedTag::DefineShape(blue_panel),
            TypedTag::DefineShape(red_panel),
            place2(1, 1, mat_translate(20.0, 20.0), None),
            place2(2, 2, mat_translate(60.0, 40.0), None),
            TypedTag::ShowFrame,
            TypedTag::RemoveObject2(RemoveObject2Tag { depth: 1 }),
            TypedTag::RemoveObject2(RemoveObject2Tag { depth: 2 }),
            place2(1, 2, mat_translate(60.0, 40.0), None),
            place2(2, 1, mat_translate(20.0, 20.0), None),
            TypedTag::ShowFrame,
        ],
    );
    let ws_unnamed = WorkspaceGraph::from_swf_bytes("anon", &swf_unnamed).unwrap();
    let u1 = RenderRequest::new(RenderTarget::Stage {
        movie: "anon".into(),
        frame: 1,
    });
    let u2 = RenderRequest::new(RenderTarget::Stage {
        movie: "anon".into(),
        frame: 2,
    });
    let unnamed_rep = renderer
        .diff_renders(&ws_unnamed, &u1, &ws_unnamed, &u2, &VisualDiffOptions::default())
        .expect("diff unnamed occlusion flip");
    assert!(unnamed_rep.added_components.is_empty());
    assert!(unnamed_rep.removed_components.is_empty());
    assert_eq!(unnamed_rep.occlusion_and_order_changes.len(), 1);
    assert_eq!(
        unnamed_rep.occlusion_and_order_changes[0].kind,
        OcclusionChangeKind::OcclusionFlipped
    );
    assert_eq!(
        unnamed_rep.occlusion_and_order_changes[0]
            .occluding_component_after
            .as_deref(),
        Some("char:#1")
    );
}

// ============================================================================
// 6. P0-2 Cache Memory Stats, Outline Purge, Budget LRU & BLAKE3 PNG Invariance
// ============================================================================

fn make_embedded_square_font3(id: u16) -> DefineFont2Tag {
    let size = 14_000;
    let glyph = SwfShape {
        records: vec![
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((0, -size)),
                fill_style_0: Some(0),
                fill_style_1: Some(1),
                line_style: None,
                new_styles: None,
            }),
            ShapeRecord::StraightEdge { dx: size, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: size },
            ShapeRecord::StraightEdge { dx: -size, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: -size },
        ],
    };
    let g_bytes = encode_plain_shape(&glyph.records, 1, 0).expect("encode glyph");
    let mut shapes_blob = Vec::new();
    let mut offsets = Vec::new();
    let base = (3 + 1) * 4;
    for _ in 0..3 {
        offsets.push((base + shapes_blob.len()) as u32);
        shapes_blob.extend_from_slice(&g_bytes);
    }
    let code_table_offset = (base + shapes_blob.len()) as u32;
    DefineFont2Tag {
        is_v3: true,
        id: CharacterId(id),
        flags: 0x0C,
        language_code: 0,
        font_name_bytes: b"EmbeddedV3".to_vec(),
        num_glyphs: 3,
        has_empty_code_table_offset: false,
        offset_table: offsets,
        code_table_offset,
        glyph_shapes_data: PayloadSlice::from_owned(shapes_blob),
        code_table: vec![b'A' as u16, b'B' as u16, b'C' as u16],
        layout: None,
    }
}

#[test]
fn cache_budget_lru_eviction_memory_stats_drop_and_blake3_png_determinism() {
    // Build a mixed scene exercising:
    // - Host CJK + Latin system font outlines (`DefineEditText` with 24+ distinct characters)
    // - Embedded `DefineFont3` (`DefineText`)
    // - Compiled `DefineShape` vector cache
    // - Decoded `DefineBitsLossless` bitmap cache
    let font3 = make_embedded_square_font3(1);
    let static_txt = DefineTextTag {
        has_alpha: true,
        id: CharacterId(2),
        bounds: Rect::new(Twips(0), Twips(1600), Twips(0), Twips(600)),
        matrix: Matrix2D::IDENTITY,
        glyph_bits: 4,
        advance_bits: 12,
        records: vec![TextRecord {
            raw_flags_hi: 0x80,
            font_id: Some(CharacterId(1)),
            color: Some(Rgba::new(255, 220, 80, 255)),
            x_offset: Some(40),
            y_offset: Some(420),
            text_height: Some(320),
            glyphs: vec![
                GlyphEntry {
                    glyph_index: 0,
                    glyph_advance: 360,
                },
                GlyphEntry {
                    glyph_index: 1,
                    glyph_advance: 360,
                },
                GlyphEntry {
                    glyph_index: 2,
                    glyph_advance: 360,
                },
            ],
        }],
    };

    let cjk_edit = DefineEditTextTag {
        id: CharacterId(3),
        bounds: Rect::new(Twips(0), Twips(5200), Twips(0), Twips(1600)), // 260 x 80 px
        word_wrap: true,
        multiline: true,
        password: false,
        read_only: true,
        auto_size: false,
        no_select: true,
        border: true,
        was_static: false,
        html: false,
        use_outlines: false,
        font_id: None,
        font_class: Some(SwfString::from_utf8("SimHei")),
        font_height: Some(320),
        text_color: Some(Rgba::new(24, 28, 36, 255)),
        max_length: None,
        layout: None,
        variable_name: SwfString::from_utf8("arenaLog"),
        initial_text: Some(SwfString::from_utf8(
            "金庸群侠传武林大会 Round 9: 独孤九剑 vs 降龙十八掌 HP=9876",
        )),
    };

    let panel_shape = make_solid_rect_shape(4, 0.0, 0.0, 280.0, 130.0, Rgba::new(28, 36, 54, 255));

    let mut bmp_raw = Vec::with_capacity(16 * 16 * 4);
    for _ in 0..(16 * 16) {
        bmp_raw.extend_from_slice(&[255, 64, 196, 120]);
    }
    let bmp_tag = DefineBitsLosslessTag {
        has_alpha: true,
        id: CharacterId(5),
        bitmap_format: 5,
        width: 16,
        height: 16,
        bitmap_color_table_size: None,
        zlib_bitmap_data: PayloadSlice::from_owned(compress_zlib_payload(&bmp_raw, 6).unwrap()),
    };

    let swf = build_swf(
        300,
        150,
        1,
        vec![
            TypedTag::DefineFont2(font3),
            TypedTag::DefineText(static_txt),
            TypedTag::DefineEditText(cjk_edit),
            TypedTag::DefineShape(panel_shape),
            TypedTag::DefineBitsLossless(bmp_tag),
            place2(1, 4, mat_translate(10.0, 10.0), Some("bgPanel")),
            place2(2, 5, mat_translate(250.0, 16.0), Some("avatarBmp")),
            place2(3, 2, mat_translate(18.0, 16.0), Some("embHeader")),
            place2(4, 3, mat_translate(18.0, 48.0), Some("cjkBody")),
            TypedTag::ShowFrame,
        ],
    );

    let ws = WorkspaceGraph::from_swf_bytes("bench", &swf).unwrap();
    let req = RenderRequest::new(RenderTarget::Stage {
        movie: "bench".into(),
        frame: 1,
    });

    // 1. Fresh renderer starts with 0 resident bytes (lazy font discovery)
    let mut renderer = HeadlessRenderer::new();
    let stats_cold = renderer.memory_stats();
    assert_eq!(stats_cold.font_metrics_table_bytes, 0);
    assert_eq!(stats_cold.loaded_font_outline_bytes, 0);
    assert_eq!(stats_cold.loaded_font_file_count, 0);
    assert_eq!(stats_cold.glyph_cache_entries, 0);
    assert_eq!(stats_cold.glyph_cache_bytes, 0);
    assert_eq!(stats_cold.total_bytes, 0);
    assert_eq!(renderer.resident_cache_bytes(), 0);

    // 2. First render populates font metrics, full outline buffer(s), glyph paths, bitmap & shape caches
    let out_initial = renderer.render(&ws, &req).expect("initial render");
    let digest_initial = blake3::hash(&out_initial.png_bytes);
    let stats_warm = renderer.memory_stats();

    assert_eq!(renderer.resident_cache_bytes(), stats_warm.total_bytes);
    assert!(
        stats_warm.glyph_cache_entries >= 15,
        "expected >= 15 cached glyphs, got {}",
        stats_warm.glyph_cache_entries
    );
    assert!(stats_warm.glyph_cache_bytes > 0);
    assert!(
        stats_warm.total_bytes
            >= stats_warm.font_metrics_table_bytes
                + stats_warm.loaded_font_outline_bytes
                + stats_warm.glyph_cache_bytes
    );

    let has_host_fonts = renderer.system_fonts().face_count() > 0;
    if has_host_fonts {
        assert!(stats_warm.font_metrics_table_bytes > 0);
        assert!(
            stats_warm.loaded_font_outline_bytes > 0 && stats_warm.loaded_font_file_count >= 1,
            "host font outline file bytes must be accounted when loaded: {stats_warm:?}"
        );
    }

    // 3. Explicit `purge_unused_font_outlines()` drops multi-MiB outline file buffers to 0
    //    while preserving lightweight metrics tables and compiled glyph paths!
    let freed_outlines = renderer.purge_unused_font_outlines();
    assert_eq!(freed_outlines, stats_warm.loaded_font_outline_bytes);

    let stats_purged = renderer.memory_stats();
    assert_eq!(stats_purged.loaded_font_outline_bytes, 0);
    assert_eq!(stats_purged.loaded_font_file_count, 0);
    assert_eq!(
        stats_purged.font_metrics_table_bytes,
        stats_warm.font_metrics_table_bytes
    );
    assert_eq!(
        stats_purged.glyph_cache_entries,
        stats_warm.glyph_cache_entries
    );
    if has_host_fonts {
        assert!(stats_purged.total_bytes < stats_warm.total_bytes);
    }

    // Warm glyph-cache re-render produces 100% identical PNG without even needing to reload font files!
    let out_warm_glyphs = renderer.render(&ws, &req).expect("render from warm glyph paths");
    assert_eq!(blake3::hash(&out_warm_glyphs.png_bytes), digest_initial);
    assert_eq!(out_warm_glyphs.png_bytes, out_initial.png_bytes);
    assert_eq!(renderer.memory_stats().loaded_font_outline_bytes, 0);

    // 4. Enforce tight `RenderCacheBudget { max_glyph_entries: 6, max_outline_bytes: 0 }`:
    //    evicts glyph cache down to <= 6 entries, forces on-demand outline file reload during next
    //    render, and automatically unloads outline bytes back to 0 post-render!
    renderer.set_cache_budget(RenderCacheBudget::new(6, 0));
    let stats_tight_pre = renderer.memory_stats();
    assert!(
        stats_tight_pre.glyph_cache_entries <= 6,
        "glyph_cache_entries={} exceeded max_glyph_entries=6",
        stats_tight_pre.glyph_cache_entries
    );
    assert_eq!(stats_tight_pre.loaded_font_outline_bytes, 0);
    assert!(stats_tight_pre.glyph_cache_bytes < stats_warm.glyph_cache_bytes);

    let out_under_tight_budget = renderer
        .render(&ws, &req)
        .expect("render under tight LRU budget with disk outline reload");
    assert_eq!(
        blake3::hash(&out_under_tight_budget.png_bytes),
        digest_initial,
        "PNG BLAKE3 digest after LRU glyph eviction + font outline reload MUST match 100%!"
    );
    assert_eq!(out_under_tight_budget.png_bytes, out_initial.png_bytes);

    let stats_tight_post = renderer.memory_stats();
    assert!(stats_tight_post.glyph_cache_entries <= 6);
    assert_eq!(stats_tight_post.loaded_font_outline_bytes, 0);
    assert_eq!(stats_tight_post.loaded_font_file_count, 0);

    // 5. `clear_caches()` releases all glyph, shape, bitmap, and outline caches down to metrics tables only
    renderer.clear_caches();
    let stats_cleared = renderer.memory_stats();
    assert_eq!(stats_cleared.loaded_font_outline_bytes, 0);
    assert_eq!(stats_cleared.loaded_font_file_count, 0);
    assert_eq!(stats_cleared.glyph_cache_entries, 0);
    assert_eq!(stats_cleared.glyph_cache_bytes, 0);
    assert_eq!(stats_cleared.total_bytes, stats_cleared.font_metrics_table_bytes);

    // Restore default budget and verify full cold reload still produces the exact same PNG byte-for-byte
    renderer.set_cache_budget(RenderCacheBudget::default());
    let out_reloaded = renderer.render(&ws, &req).expect("render after clear_caches");
    assert_eq!(blake3::hash(&out_reloaded.png_bytes), digest_initial);
    assert_eq!(out_reloaded.png_bytes, out_initial.png_bytes);
}
