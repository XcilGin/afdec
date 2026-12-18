//! Comprehensive unit test suite for `crates/afdec-vg`:
//! - `DefineShape1..4` & `DefineMorphShape1..2` bit-level codec symmetry;
//! - Half-edge planar topology (multi-degree figure-8 vertex, shared curved boundary, inner hole);
//! - SVG Cubic Bézier (`C`/`S`) & Elliptical Arc (`A`) subdivision `<= 0.5 twip` max geometric error;
//! - `SimpleButton` omitted `hit` state auto-synthesis;
//! - `VgMorphShapeSpec`, `VgEditTextSpec`, 8 filters, 14 blend modes, and `Afdec-VG <-> SVG` bridge.

use afdec_core::{CharacterId, ColorTransform, Fixed16, Fixed8, Matrix2D, Rect, RectPx, Rgba, RgbaHex, Twips};
use afdec_swf::tag::{BlendMode, ShapeVersion, SwfFilter};
use afdec_vg::*;

#[test]
fn define_shape_1_to_4_and_morph_1_to_2_bitstream_roundtrip() {
    let shape4 = SwfShapeWithStyle {
        fill_styles: vec![
            SwfFillStyle::Solid(Rgba::new(220, 40, 60, 200)),
            SwfFillStyle::LinearGradient {
                matrix: Matrix2D {
                    a: Fixed16::from_raw(0x0002_0000),
                    d: Fixed16::from_raw(0x0001_0000),
                    tx: Twips(400),
                    ty: Twips(200),
                    ..Matrix2D::IDENTITY
                },
                spread: SwfSpreadMode::Reflect,
                interpolation: SwfInterpolationMode::LinearRgb,
                stops: vec![
                    SwfGradientStop {
                        ratio: 0,
                        color: Rgba::new(255, 0, 0, 255),
                    },
                    SwfGradientStop {
                        ratio: 255,
                        color: Rgba::new(0, 0, 255, 128),
                    },
                ],
            },
            SwfFillStyle::FocalGradient {
                matrix: Matrix2D::IDENTITY,
                spread: SwfSpreadMode::Repeat,
                interpolation: SwfInterpolationMode::NormalRgb,
                stops: vec![
                    SwfGradientStop {
                        ratio: 0,
                        color: Rgba::OPAQUE_WHITE,
                    },
                    SwfGradientStop {
                        ratio: 255,
                        color: Rgba::TRANSPARENT,
                    },
                ],
                focal_point: Fixed8::from_raw(-128), // -0.5
            },
            SwfFillStyle::Bitmap {
                bitmap_id: CharacterId(42),
                matrix: Matrix2D {
                    a: Fixed16::from_raw(20 << 16),
                    d: Fixed16::from_raw(20 << 16),
                    ..Matrix2D::IDENTITY
                },
                repeat: false,
                smoothed: true,
            },
        ],
        line_styles: vec![
            SwfLineStyle {
                width: 60,
                start_cap: SwfLineCap::Square,
                end_cap: SwfLineCap::Butt,
                join: SwfLineJoin::Miter,
                miter_limit: 0x0480, // 4.5
                no_hscale: true,
                no_vscale: false,
                pixel_hinting: true,
                no_close: true,
                has_fill_flag: true,
                fill: SwfFillStyle::LinearGradient {
                    matrix: Matrix2D::IDENTITY,
                    spread: SwfSpreadMode::Pad,
                    interpolation: SwfInterpolationMode::NormalRgb,
                    stops: vec![
                        SwfGradientStop {
                            ratio: 0,
                            color: Rgba::new(10, 20, 30, 255),
                        },
                        SwfGradientStop {
                            ratio: 255,
                            color: Rgba::new(240, 250, 255, 255),
                        },
                    ],
                },
            },
        ],
        records: vec![
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((100, -50)),
                fill_style_0: Some(0),
                fill_style_1: Some(1),
                line_style: Some(1),
                new_styles: None,
            }),
            ShapeRecord::StraightEdge { dx: 1000, dy: 0 },
            ShapeRecord::CurvedEdge {
                control_dx: 200,
                control_dy: 400,
                anchor_dx: -200,
                anchor_dy: 400,
            },
            // Test StateNewStyles byte alignment + style table switch
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((0, 0)),
                fill_style_0: Some(0),
                fill_style_1: Some(0),
                line_style: Some(0),
                new_styles: Some((
                    vec![SwfFillStyle::Bitmap {
                        bitmap_id: CharacterId(99),
                        matrix: Matrix2D::IDENTITY,
                        repeat: true,
                        smoothed: false,
                    }],
                    vec![SwfLineStyle::solid(20, Rgba::OPAQUE_BLACK)],
                )),
            }),
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: None,
                fill_style_0: None,
                fill_style_1: Some(1),
                line_style: Some(1),
                new_styles: None,
            }),
            ShapeRecord::StraightEdge { dx: 0, dy: 500 },
        ],
    };

    let encoded = encode_shape_with_style(&shape4, ShapeVersion::V4).expect("encode V4");
    let decoded = decode_shape_with_style(&encoded, ShapeVersion::V4).expect("decode V4");
    assert_eq!(decoded, shape4);
    assert_eq!(
        collect_shape_bitmap_refs(&decoded),
        vec![CharacterId(42), CharacterId(99)]
    );

    // Also test V1/V2/V3 solid shape + large delta (> 65535 twips) auto-subdivision
    let huge = SwfShapeWithStyle {
        fill_styles: vec![SwfFillStyle::Solid(Rgba::new(10, 20, 30, 255))],
        line_styles: vec![SwfLineStyle::solid(40, Rgba::new(255, 255, 255, 255))],
        records: vec![
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((0, 0)),
                fill_style_1: Some(1),
                line_style: Some(1),
                ..Default::default()
            }),
            ShapeRecord::StraightEdge { dx: 150_000, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: 1000 },
            ShapeRecord::StraightEdge {
                dx: -150_000,
                dy: 0,
            },
            ShapeRecord::StraightEdge {
                dx: 0,
                dy: -1000,
            },
        ],
    };
    for ver in [ShapeVersion::V1, ShapeVersion::V2, ShapeVersion::V3] {
        let bytes = encode_shape_with_style(&huge, ver).expect("encode huge");
        let dec = decode_shape_with_style(&bytes, ver).expect("decode huge");
        // Verify total net displacement is exact (0, 0) and max X reached 150_000
        let mut x = 0i32;
        let mut max_x = 0i32;
        for rec in &dec.records {
            if let ShapeRecord::StraightEdge { dx, .. } = rec {
                x += dx;
                max_x = max_x.max(x);
            }
        }
        assert_eq!(x, 0);
        assert_eq!(max_x, 150_000);
    }

    // MorphShape1 & MorphShape2 roundtrip + midpoint interpolation
    let morph = SwfMorphShapeData {
        fill_styles: vec![MorphFillStyle::Solid {
            start_color: Rgba::new(0, 0, 0, 255),
            end_color: Rgba::new(200, 100, 50, 255),
        }],
        line_styles: vec![MorphLineStyle {
            start_width: 20,
            end_width: 100,
            start_cap: SwfLineCap::Round,
            end_cap: SwfLineCap::Square,
            join: SwfLineJoin::Miter,
            miter_limit: 0x0300,
            no_hscale: false,
            no_vscale: false,
            pixel_hinting: false,
            no_close: false,
            has_fill_flag: false,
            fill: MorphFillStyle::Solid {
                start_color: Rgba::OPAQUE_BLACK,
                end_color: Rgba::OPAQUE_WHITE,
            },
        }],
        start_edges: vec![
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((0, 0)),
                fill_style_1: Some(1),
                line_style: Some(1),
                ..Default::default()
            }),
            ShapeRecord::StraightEdge { dx: 200, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: 200 },
            ShapeRecord::StraightEdge { dx: -200, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: -200 },
        ],
        end_edges: vec![
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((100, 100)),
                ..Default::default()
            }),
            ShapeRecord::StraightEdge { dx: 400, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: 400 },
            ShapeRecord::StraightEdge { dx: -400, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: -400 },
        ],
    };
    for is_v2 in [false, true] {
        let (mbytes, end_off) = encode_morph_shape_data(&morph, is_v2).expect("encode morph");
        let mdec = decode_morph_shape_data(&mbytes, end_off, is_v2).expect("decode morph");
        assert_eq!(mdec.fill_styles, morph.fill_styles);
        assert_eq!(mdec.start_edges, morph.start_edges);
        assert_eq!(mdec.end_edges, morph.end_edges);
        let mid = interpolate_morph_shape(&mdec, 32768);
        assert_eq!(mid.fill_styles.len(), 1);
        assert_eq!(mid.fill_styles[0], SwfFillStyle::Solid(Rgba::new(100, 50, 25, 255)));
    }
}

#[test]
fn half_edge_extractor_handles_pinch_vertex_shared_curve_and_inner_hole() {
    // 1. Degree-4 figure-8 pinch vertex at (200, 200): two CW squares touching only at (200, 200)
    let fig8 = vec![
        // Top-left CW square [0,200]x[0,200]
        QuadEdgeI32::Line { p0: (0, 0), p1: (200, 0) },
        QuadEdgeI32::Line { p0: (200, 0), p1: (200, 200) },
        QuadEdgeI32::Line { p0: (200, 200), p1: (0, 200) },
        QuadEdgeI32::Line { p0: (0, 200), p1: (0, 0) },
        // Bottom-right CW square [200,400]x[200,400]
        QuadEdgeI32::Line { p0: (200, 200), p1: (400, 200) },
        QuadEdgeI32::Line { p0: (400, 200), p1: (400, 400) },
        QuadEdgeI32::Line { p0: (400, 400), p1: (200, 400) },
        QuadEdgeI32::Line { p0: (200, 400), p1: (200, 200) },
    ];
    let rings = extract_closed_rings_from_half_edges(&fig8);
    assert_eq!(rings.len(), 2, "figure-8 degree-4 vertex must split into 2 non-crossing simple rings");
    for r in &rings {
        assert_eq!(r.edges.len(), 4);
        assert!((r.signed_area_2x - 80_000.0).abs() < 1e-3);
    }

    // 2. Shared curved boundary between fill1 (left) and fill2 (right), plus inner hole in fill1
    let shared_shape = SwfShapeWithStyle {
        fill_styles: vec![
            SwfFillStyle::Solid(Rgba::new(255, 60, 60, 255)),
            SwfFillStyle::Solid(Rgba::new(60, 120, 255, 255)),
        ],
        line_styles: vec![],
        records: vec![
            // Outer border of left region (fill1 = 1) from (0,0) -> (1000,0)
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((0, 0)),
                fill_style_0: Some(0),
                fill_style_1: Some(1),
                ..Default::default()
            }),
            ShapeRecord::StraightEdge { dx: 1000, dy: 0 },
            // Shared curved boundary (1000,0) -> ctrl(1400, 500) -> (1000, 1000): right=fill1(1), left=fill2(2)
            ShapeRecord::StyleChange(StyleChangeRecord {
                fill_style_0: Some(2),
                fill_style_1: Some(1),
                ..Default::default()
            }),
            ShapeRecord::CurvedEdge {
                control_dx: 400,
                control_dy: 500,
                anchor_dx: -400,
                anchor_dy: 500,
            },
            // Finish left region: (1000,1000) -> (0,1000) -> (0,0)
            ShapeRecord::StyleChange(StyleChangeRecord {
                fill_style_0: Some(0),
                fill_style_1: Some(1),
                ..Default::default()
            }),
            ShapeRecord::StraightEdge { dx: -1000, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: -1000 },
            // Finish right region: (1000,0) -> (2000,0) -> (2000,1000) -> (1000,1000) with fill1=2
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((1000, 0)),
                fill_style_0: Some(0),
                fill_style_1: Some(2),
                ..Default::default()
            }),
            ShapeRecord::StraightEdge { dx: 1000, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: 1000 },
            ShapeRecord::StraightEdge { dx: -1000, dy: 0 },
            // Inner CCW hole inside left region [200..600] x [200..600]
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((200, 200)),
                fill_style_0: Some(0),
                fill_style_1: Some(1),
                ..Default::default()
            }),
            ShapeRecord::StraightEdge { dx: 0, dy: 400 },
            ShapeRecord::StraightEdge { dx: 400, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: -400 },
            ShapeRecord::StraightEdge { dx: -400, dy: 0 },
        ],
    };

    let layers = extract_layers_from_swf_shape(&shared_shape, false, CoordUnit::Px);
    assert_eq!(layers.len(), 2, "must extract 2 color fill layers");
    // Layer 0 (red) should have 1 Path primitive containing BOTH outer contour and inner hole (2 Z's)
    assert_eq!(layers[0].primitives.len(), 1);
    if let VgPrimitive::Path { ref d } = layers[0].primitives[0] {
        assert_eq!(d.matches('Z').count(), 2, "red layer path must contain outer + hole: {d}");
        assert!(d.contains('Q'), "shared curved boundary must preserve quadratic curve: {d}");
    } else {
        panic!("expected Path primitive");
    }
    // Layer 1 (blue) should have 1 outer Path containing the reversed shared Q curve
    assert_eq!(layers[1].primitives.len(), 1);
    if let VgPrimitive::Path { ref d } = layers[1].primitives[0] {
        assert_eq!(d.matches('Z').count(), 1);
        assert!(d.contains('Q'));
    } else {
        panic!("expected Path primitive");
    }
}

#[test]
fn svg_cubic_and_arc_subdivision_error_strictly_le_half_twip() {
    // 1. Complex S-curve cubic Bézier in twips (800 x 600 px = 16000 x 12000 twips)
    let p0 = PointF64::new(0.0, 0.0);
    let p1 = PointF64::new(6000.0, -5000.0);
    let p2 = PointF64::new(10000.0, 7000.0);
    let p3 = PointF64::new(16000.0, 1000.0);
    let mut quads = Vec::new();
    approx_cubic_to_quads(p0, p1, p2, p3, DEFAULT_TOLERANCE_TWIPS, &mut quads);
    assert!(quads.len() >= 4);

    let eval_cubic = |t: f64| -> PointF64 {
        let mt = 1.0 - t;
        PointF64::new(
            mt * mt * mt * p0.x
                + 3.0 * mt * mt * t * p1.x
                + 3.0 * mt * t * t * p2.x
                + t * t * t * p3.x,
            mt * mt * mt * p0.y
                + 3.0 * mt * mt * t * p1.y
                + 3.0 * mt * t * t * p2.y
                + t * t * t * p3.y,
        )
    };

    // Verify both continuous f64 approximation AND quantized integer-twip quadratic edges <= 0.5 twip!
    let quantized = quantize_contour_to_twips(&QuadContourF64 {
        segments: quads.clone(),
        closed: false,
    });

    let mut max_err_continuous = 0.0f64;
    let mut max_err_quantized = 0.0f64;
    for i in 0..=500 {
        let t = f64::from(i) / 500.0;
        let target = eval_cubic(t);

        let min_d_cont = quads
            .iter()
            .map(|seg| min_dist_to_quad_seg_f64(target, *seg))
            .fold(f64::INFINITY, f64::min);
        max_err_continuous = max_err_continuous.max(min_d_cont);

        let min_d_quant = quantized
            .iter()
            .map(|edge| min_dist_to_quad_edge_i32(target, *edge))
            .fold(f64::INFINITY, f64::min);
        max_err_quantized = max_err_quantized.max(min_d_quant);
    }
    assert!(
        max_err_continuous <= 0.5,
        "continuous cubic->quad max error {max_err_continuous:.4} twips exceeded 0.5 twip"
    );
    assert!(
        max_err_quantized <= 0.5,
        "quantized integer-twip cubic->quad max error {max_err_quantized:.4} twips exceeded 0.5 twip"
    );

    // 2. Rotated Elliptical Arc `A` via SVG path parser (including compact packed arc flags `11`)
    let d_arc = "M 100 200 A 250 120 35 11 420 260";
    let contours = parse_svg_path_to_quads(d_arc, 20.0, DEFAULT_TOLERANCE_TWIPS).expect("parse arc");
    assert_eq!(contours.len(), 1);
    let arc_segs = &contours[0].segments;
    assert!(arc_segs.len() >= 4);

    // Also test direct circle arc of radius 300px = 6000 twips: every point on every quad must lie
    // within <= 0.5 twip of exact radius 6000.0 from center (6000, 6000)!
    let mut circle_segs = Vec::new();
    approx_arc_to_quads(
        PointF64::new(12000.0, 6000.0),
        6000.0,
        6000.0,
        0.0,
        true,
        true,
        PointF64::new(6000.0, 0.0),
        DEFAULT_TOLERANCE_TWIPS,
        &mut circle_segs,
    );
    let center = PointF64::new(6000.0, 6000.0);
    let mut max_radial_err = 0.0f64;
    for seg in &circle_segs {
        for k in 0..=40 {
            let pt = seg.eval(f64::from(k) / 40.0);
            let err = (pt.dist(center) - 6000.0).abs();
            max_radial_err = max_radial_err.max(err);
        }
    }
    assert!(
        max_radial_err <= 0.5,
        "elliptical arc max radial error {max_radial_err:.4} twips exceeded 0.5 twip"
    );
}

fn min_dist_to_quad_seg_f64(pt: PointF64, seg: QuadSegmentF64) -> f64 {
    const N: usize = 16;
    let mut best_k = 0usize;
    let mut best = f64::INFINITY;
    for k in 0..=N {
        let d = pt.dist(seg.eval(k as f64 / N as f64));
        if d < best {
            best = d;
            best_k = k;
        }
    }
    let mut lo = (best_k.saturating_sub(1)) as f64 / N as f64;
    let mut hi = (best_k + 1).min(N) as f64 / N as f64;
    for _ in 0..24 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if pt.dist(seg.eval(m1)) < pt.dist(seg.eval(m2)) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    pt.dist(seg.eval((lo + hi) * 0.5))
}

fn min_dist_to_quad_edge_i32(pt: PointF64, edge: QuadEdgeI32) -> f64 {
    const N: usize = 16;
    let mut best_k = 0usize;
    let mut best = f64::INFINITY;
    for k in 0..=N {
        let d = pt.dist(edge.eval(k as f64 / N as f64));
        if d < best {
            best = d;
            best_k = k;
        }
    }
    let mut lo = (best_k.saturating_sub(1)) as f64 / N as f64;
    let mut hi = (best_k + 1).min(N) as f64 / N as f64;
    for _ in 0..24 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if pt.dist(edge.eval(m1)) < pt.dist(edge.eval(m2)) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    pt.dist(edge.eval((lo + hi) * 0.5))
}

#[test]
fn simple_button_omitted_hit_state_auto_synthesizes_hit_geometry() {
    // AI omits `hit` in JSON completely
    let json = r#"{
        "track_as_menu": false,
        "up": [
            { "depth": 1, "character_id": 10 }
        ],
        "over": [
            { "depth": 1, "character_id": 11 }
        ],
        "down": [
            { "depth": 1, "character_id": 12 }
        ]
    }"#;
    let spec: VgButtonSpec = serde_json::from_str(json).expect("deserialize VgButtonSpec without hit");
    assert!(spec.hit.is_empty());

    let mut next_id = 50u16;
    let compiled = compile_button_spec(
        CharacterId(20),
        &spec,
        Vec::new(),
        |cid| match cid.0 {
            10 => Some(Rect::from_xywh(Twips(200), Twips(100), Twips(2400), Twips(800))),
            _ => None,
        },
        || {
            let id = CharacterId(next_id);
            next_id += 1;
            id
        },
    )
    .expect("compile button");

    assert_eq!(compiled.helper_shapes.len(), 1, "must synthesize invisible hit rectangle DefineShape");
    let hit_shape = &compiled.helper_shapes[0];
    assert_eq!(hit_shape.id, CharacterId(50));
    assert_eq!(
        hit_shape.shape_bounds,
        Rect::from_xywh(Twips(200), Twips(100), Twips(2400), Twips(800))
    );

    let hit_records: Vec<_> = compiled
        .button
        .characters
        .iter()
        .filter(|r| (r.flags & 0x08) != 0)
        .collect();
    assert_eq!(hit_records.len(), 1, "DefineButton2 must contain active hit-test record");
    assert_eq!(hit_records[0].character_id, CharacterId(50));

    // Also test fallback when child bounds are unknown: must reuse `up` records with 0x08 hit bit
    let compiled_fallback = compile_button_spec(
        CharacterId(21),
        &spec,
        Vec::new(),
        |_| None,
        || CharacterId(99),
    )
    .expect("compile fallback button");
    assert!(compiled_fallback.helper_shapes.is_empty());
    assert!(
        compiled_fallback
            .button
            .characters
            .iter()
            .any(|r| r.character_id == CharacterId(10) && (r.flags & 0x08) != 0),
        "fallback button must set hit bit on up record"
    );
}

#[test]
fn svg_bridge_and_filters_blend_modes_edit_text_roundtrip() {
    let orig = VgShapeSpec {
        coordinate_unit: CoordUnit::Px,
        scaling_grid: Some(RectPx::new(8.0, 8.0, 84.0, 24.0)),
        uses_non_scaling_strokes: true,
        uses_fill_winding: false,
        layers: vec![
            VgLayer {
                fill: Some(VgFill::FocalGradient {
                    matrix: Matrix2D {
                        a: Fixed16::from_raw(0x0001_0000),
                        d: Fixed16::from_raw(0x0001_0000),
                        tx: Twips(1000),
                        ty: Twips(400),
                        ..Matrix2D::IDENTITY
                    },
                    focal_point: 0.5,
                    spread: SpreadMode::Reflect,
                    linear_rgb: true,
                    stops: vec![
                        GradientStop {
                            offset: 0.0,
                            color: RgbaHex::new(255, 220, 100, 255),
                        },
                        GradientStop {
                            offset: 1.0,
                            color: RgbaHex::new(180, 60, 10, 200),
                        },
                    ],
                }),
                stroke: Some(VgStroke {
                    width_px: 2.5,
                    fill: VgFill::Solid {
                        color: RgbaHex::new(20, 30, 40, 255),
                    },
                    start_cap: LineCap::Square,
                    end_cap: LineCap::Butt,
                    join: LineJoin::Miter,
                    miter_limit: 4.0,
                    no_hscale: true,
                    no_vscale: false,
                    pixel_hinting: true,
                    no_close: false,
                }),
                primitives: vec![VgPrimitive::Rect {
                    x: 0.0,
                    y: 0.0,
                    w: 100.0,
                    h: 40.0,
                    rx: 6.0,
                    ry: 6.0,
                }],
            },
            VgLayer {
                fill: Some(VgFill::Bitmap {
                    bitmap_char_id: CharacterId(77),
                    matrix: Matrix2D {
                        a: Fixed16::from_raw(20 << 16),
                        d: Fixed16::from_raw(20 << 16),
                        ..Matrix2D::IDENTITY
                    },
                    repeat: false,
                    smoothed: true,
                }),
                stroke: None,
                primitives: vec![VgPrimitive::Ellipse {
                    cx: 50.0,
                    cy: 20.0,
                    rx: 12.0,
                    ry: 12.0,
                }],
            },
        ],
    };

    let svg = shape_to_svg(&orig, None);
    assert!(svg.contains("data-afdec-scaling-grid=\"8,8,84,24\""));
    assert!(svg.contains("data-afdec-bitmap-id=\"77\""));
    let back = svg_to_shape(&svg).expect("svg_to_shape roundtrip");
    assert_eq!(back.scaling_grid, orig.scaling_grid);
    assert_eq!(back.uses_non_scaling_strokes, orig.uses_non_scaling_strokes);
    assert_eq!(back.layers.len(), 2);
    assert_eq!(back.layers[0].stroke, orig.layers[0].stroke);
    assert_eq!(back.layers[1].fill, orig.layers[1].fill);

    // EditText roundtrip
    let edit_spec = VgEditTextSpec {
        bounds_px: RectPx::new(0.0, 0.0, 180.0, 36.0),
        font_ref: Some(VgFontRef::Embedded {
            char_id: CharacterId(5),
        }),
        font_size_px: 16.0,
        color: Some(RgbaHex::new(255, 255, 255, 255)),
        align: TextAlign::Center,
        initial_text: Some("开始游戏".to_owned()),
        variable_name: Some("_root.btnLabel".to_owned()),
        html: false,
        multiline: true,
        word_wrap: true,
        selectable: false,
        read_only: true,
        password: false,
        border: true,
        auto_size: false,
        use_outlines: true,
        max_length: Some(64),
        leading_px: 4.0,
        indent_px: 2.0,
        left_margin_px: 6.0,
        right_margin_px: 6.0,
    };
    let edit_tag = emit_edit_text_spec(CharacterId(15), &edit_spec);
    let edit_back = extract_edit_text_spec(&edit_tag);
    assert_eq!(edit_back, edit_spec);

    // All 8 filters & 14 blend modes roundtrip
    let all_filters = vec![
        VgFilter::DropShadow {
            color: RgbaHex::new(0, 0, 0, 180),
            blur_x: 6.0,
            blur_y: 6.0,
            angle_rad: 0.785,
            distance: 4.0,
            strength: 1.5,
            inner: false,
            knockout: false,
            composite_source: true,
            passes: 2,
        },
        VgFilter::Blur {
            blur_x: 8.0,
            blur_y: 4.0,
            passes: 3,
        },
        VgFilter::Glow {
            color: RgbaHex::new(0, 255, 255, 255),
            blur_x: 10.0,
            blur_y: 10.0,
            strength: 2.0,
            inner: true,
            knockout: false,
            composite_source: true,
            passes: 1,
        },
        VgFilter::Bevel {
            shadow_color: RgbaHex::new(0, 0, 0, 255),
            highlight_color: RgbaHex::new(255, 255, 255, 255),
            blur_x: 4.0,
            blur_y: 4.0,
            angle_rad: 0.785,
            distance: 3.0,
            strength: 1.0,
            inner: true,
            knockout: false,
            composite_source: true,
            on_top: false,
            passes: 1,
        },
        VgFilter::GradientGlow {
            stops: vec![
                GradientStop::from_ratio(0, Rgba::TRANSPARENT),
                GradientStop::from_ratio(255, Rgba::OPAQUE_WHITE),
            ],
            blur_x: 5.0,
            blur_y: 5.0,
            angle_rad: 0.0,
            distance: 0.0,
            strength: 1.0,
            inner: false,
            knockout: false,
            composite_source: true,
            on_top: false,
            passes: 1,
        },
        VgFilter::Convolution {
            matrix_x: 3,
            matrix_y: 3,
            divisor: 1.0,
            bias: 0.0,
            matrix: vec![0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0],
            default_color: RgbaHex::new(0, 0, 0, 0),
            clamp: true,
            preserve_alpha: true,
        },
        VgFilter::ColorMatrix {
            matrix: [
                1.0, 0.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
            ],
        },
        VgFilter::GradientBevel {
            stops: vec![
                GradientStop::from_ratio(0, Rgba::OPAQUE_BLACK),
                GradientStop::from_ratio(255, Rgba::OPAQUE_WHITE),
            ],
            blur_x: 4.0,
            blur_y: 4.0,
            angle_rad: 0.5,
            distance: 2.0,
            strength: 1.0,
            inner: false,
            knockout: false,
            composite_source: true,
            on_top: true,
            passes: 1,
        },
    ];
    for f in &all_filters {
        let swf_f = SwfFilter::from(f);
        let back_f = VgFilter::from(&swf_f);
        let swf_f2 = SwfFilter::from(&back_f);
        assert_eq!(swf_f, swf_f2);
    }

    for raw in 1u8..=14u8 {
        let bm = BlendMode::from_u8(raw);
        let vg_bm = VgBlendMode::from(bm);
        assert_eq!(BlendMode::from(vg_bm), bm);
    }
    let _ = ColorTransform::IDENTITY;
}

#[test]
fn redteam_bitstream_zero_bits_260_extended_styles_linestyle2_fill_and_shape1_guards() {
    // 1. NumFillBits == 0 & NumLineBits == 0 roundtrip + explicit overflow rejection
    let empty_shape = SwfShapeWithStyle {
        fill_styles: Vec::new(),
        line_styles: Vec::new(),
        records: vec![
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((100, 200)),
                fill_style_0: Some(0),
                fill_style_1: Some(0),
                line_style: Some(0),
                new_styles: None,
            }),
            ShapeRecord::StraightEdge { dx: 40, dy: 0 },
        ],
    };
    let bytes0 = encode_shape_with_style(&empty_shape, ShapeVersion::V4).expect("0-bit styles");
    let dec0 = decode_shape_with_style(&bytes0, ShapeVersion::V4).expect("decode 0-bit styles");
    assert_eq!(dec0, empty_shape);

    // Non-zero index with 0 style bits MUST return VgError::Encode (never silently truncate!)
    let bad_zero = SwfShapeWithStyle {
        fill_styles: Vec::new(),
        line_styles: Vec::new(),
        records: vec![ShapeRecord::StyleChange(StyleChangeRecord {
            move_to: None,
            fill_style_0: None,
            fill_style_1: Some(1),
            line_style: None,
            new_styles: None,
        })],
    };
    assert!(encode_shape_with_style(&bad_zero, ShapeVersion::V4).is_err());

    // 2. >= 255 (260) extended style count (0xFF + u16) + StateNewStyles alignment + LINESTYLE2 HasFillFlag
    let fills_260: Vec<SwfFillStyle> = (0..260u32)
        .map(|i| SwfFillStyle::Solid(Rgba::new((i & 0xFF) as u8, ((i >> 1) & 0xFF) as u8, 99, 255)))
        .collect();
    let focal_stroke_fill = SwfFillStyle::FocalGradient {
        matrix: Matrix2D::IDENTITY,
        spread: SwfSpreadMode::Reflect,
        interpolation: SwfInterpolationMode::LinearRgb,
        stops: vec![
            SwfGradientStop {
                ratio: 0,
                color: Rgba::new(255, 10, 20, 255),
            },
            SwfGradientStop {
                ratio: 255,
                color: Rgba::new(10, 20, 255, 128),
            },
        ],
        focal_point: Fixed8::from_f32_clamped(-0.5),
    };
    let miter_filled_line = SwfLineStyle {
        width: 60,
        start_cap: SwfLineCap::Square,
        end_cap: SwfLineCap::Butt,
        join: SwfLineJoin::Miter,
        miter_limit: 0x0580, // 5.5
        no_hscale: true,
        no_vscale: false,
        pixel_hinting: true,
        no_close: true,
        has_fill_flag: true,
        fill: focal_stroke_fill,
    };

    let shape_260 = SwfShapeWithStyle {
        fill_styles: fills_260.clone(),
        line_styles: vec![miter_filled_line.clone()],
        records: vec![
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((15, -35)),
                fill_style_0: None,
                fill_style_1: Some(260),
                line_style: Some(1),
                new_styles: None,
            }),
            ShapeRecord::StraightEdge { dx: 333, dy: -111 },
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((0, 0)),
                fill_style_0: Some(0),
                fill_style_1: Some(0),
                line_style: None,
                new_styles: Some((fills_260.clone(), vec![miter_filled_line])),
            }),
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: None,
                fill_style_0: None,
                fill_style_1: Some(259),
                line_style: Some(1),
                new_styles: None,
            }),
            ShapeRecord::CurvedEdge {
                control_dx: 50,
                control_dy: 90,
                anchor_dx: -50,
                anchor_dy: 90,
            },
        ],
    };
    let enc_260 = encode_shape_with_style(&shape_260, ShapeVersion::V4).expect("encode 260");
    let dec_260 = decode_shape_with_style(&enc_260, ShapeVersion::V4).expect("decode 260");
    assert_eq!(dec_260, shape_260);

    // DefineShape1 (V1) rejects >= 256 styles and rejects StateNewStyles
    assert!(encode_shape_with_style(&shape_260, ShapeVersion::V1).is_err());
    let v1_with_new = SwfShapeWithStyle {
        fill_styles: vec![SwfFillStyle::Solid(Rgba::OPAQUE_WHITE)],
        line_styles: Vec::new(),
        records: vec![ShapeRecord::StyleChange(StyleChangeRecord {
            move_to: None,
            fill_style_0: None,
            fill_style_1: None,
            line_style: None,
            new_styles: Some((vec![SwfFillStyle::Solid(Rgba::OPAQUE_BLACK)], Vec::new())),
        })],
    };
    assert!(encode_shape_with_style(&v1_with_new, ShapeVersion::V1).is_err());
}

#[test]
fn redteam_tangent_curved_pinch_out_of_order_strokes_noclose_and_closed_ellipse_error() {
    // 1. Two CW quadratic loops touching tangentially at (0, 0) along vertical axis Y!
    // Left loop: (0,0) -> (-200, 0) -> (0, -200) -> Quad(ctrl=(0, -100), p1=(0,0)) [arrives going DOWN, b=(0,-100)]
    // Wait: both outgoing edges from (0,0) depart tangentially UP (ctrl=(0, -100)), one curving RIGHT to (+200, -200)
    // and one curving LEFT to (-200, -200)! Control-tangent + chord tie-breaker must split into 2 simple CW lobes!
    let half_edges = vec![
        // Right lobe (CW in Y-down: (0,0) -> Quad(ctrl=(0,-100), (+200,-200)) -> (+200,0) -> (0,0))
        QuadEdgeI32::Quad {
            p0: (0, 0),
            ctrl: (0, -100),
            p1: (200, -200),
        },
        QuadEdgeI32::Line {
            p0: (200, -200),
            p1: (200, 0),
        },
        QuadEdgeI32::Line {
            p0: (200, 0),
            p1: (0, 0),
        },
        // Left lobe (CW in Y-down: (0,0) -> (-200,0) -> (-200,-200) -> Quad(ctrl=(0,-100), (0,0)))
        QuadEdgeI32::Line {
            p0: (0, 0),
            p1: (-200, 0),
        },
        QuadEdgeI32::Line {
            p0: (-200, 0),
            p1: (-200, -200),
        },
        QuadEdgeI32::Quad {
            p0: (-200, -200),
            ctrl: (0, -100),
            p1: (0, 0),
        },
    ];
    let rings = extract_closed_rings_from_half_edges(&half_edges);
    assert_eq!(rings.len(), 2, "tangential curved pinch vertex must decompose into 2 simple lobes");
    assert!(rings.iter().all(|r| r.signed_area_2x > 0.0));

    // 2. Out-of-order & reversed undirected SWF stroke rectangle: stitches to 1 closed Z loop when no_close=false,
    //    and omits Z when no_close=true!
    for no_close in [false, true] {
        let mut ls = SwfLineStyle::solid(40, Rgba::OPAQUE_BLACK);
        ls.no_close = no_close;
        let stroke_shape = SwfShapeWithStyle {
            fill_styles: Vec::new(),
            line_styles: vec![ls],
            records: vec![
                // Top edge (0,0)->(200,0)
                ShapeRecord::StyleChange(StyleChangeRecord {
                    move_to: Some((0, 0)),
                    fill_style_0: None,
                    fill_style_1: None,
                    line_style: Some(1),
                    new_styles: None,
                }),
                ShapeRecord::StraightEdge { dx: 200, dy: 0 },
                // Bottom edge emitted out-of-order & reversed: (0,200)->(200,200)
                ShapeRecord::StyleChange(StyleChangeRecord {
                    move_to: Some((0, 200)),
                    fill_style_0: None,
                    fill_style_1: None,
                    line_style: None,
                    new_styles: None,
                }),
                ShapeRecord::StraightEdge { dx: 200, dy: 0 },
                // Left edge: (0,0)->(0,200)
                ShapeRecord::StyleChange(StyleChangeRecord {
                    move_to: Some((0, 0)),
                    fill_style_0: None,
                    fill_style_1: None,
                    line_style: None,
                    new_styles: None,
                }),
                ShapeRecord::StraightEdge { dx: 0, dy: 200 },
                // Right edge: (200,200)->(200,0)
                ShapeRecord::StyleChange(StyleChangeRecord {
                    move_to: Some((200, 200)),
                    fill_style_0: None,
                    fill_style_1: None,
                    line_style: None,
                    new_styles: None,
                }),
                ShapeRecord::StraightEdge { dx: 0, dy: -200 },
            ],
        };
        let layers = extract_layers_from_swf_shape(&stroke_shape, false, CoordUnit::Px);
        assert_eq!(layers.len(), 1);
        let VgPrimitive::Path { ref d } = layers[0].primitives[0] else {
            panic!("expected Path");
        };
        assert_eq!(d.matches('M').count(), 1, "out-of-order edges must stitch into 1 chain: {d}");
        assert_eq!(d.contains('Z'), !no_close, "no_close={no_close} mismatch in {d}");
    }

    // 3. Fractional-coordinate closed Circle/Ellipse quantized error <= 0.5 twip everywhere (including theta=0!)
    let cx_tw = 1000.48;
    let cy_tw = 1000.48;
    let r_tw = 800.0;
    let contours = primitive_to_quad_contours(
        &VgPrimitive::Ellipse {
            cx: (cx_tw / 20.0) as f32,
            cy: (cy_tw / 20.0) as f32,
            rx: (r_tw / 20.0) as f32,
            ry: (r_tw / 20.0) as f32,
        },
        CoordUnit::Px,
        DEFAULT_TOLERANCE_TWIPS,
    )
    .expect("ellipse contours");
    let q_edges = quantize_contour_to_twips(&contours[0]);
    let center = PointF64::new(cx_tw, cy_tw);
    let mut max_loop_err = 0.0f64;
    for k in 0..360 {
        let ang = (f64::from(k) / 360.0) * std::f64::consts::TAU;
        let pt = PointF64::new(center.x + r_tw * ang.cos(), center.y + r_tw * ang.sin());
        let d = q_edges
            .iter()
            .map(|e| min_dist_to_quad_edge_i32(pt, *e))
            .fold(f64::INFINITY, f64::min);
        max_loop_err = max_loop_err.max(d);
    }
    assert!(
        max_loop_err <= 0.5,
        "closed fractional circle quantized error {max_loop_err:.4} twips exceeded 0.5 twip"
    );

    // 4. Degenerate zero-radius SVG Arc `A 0 50 ...` degrades cleanly to a single straight line
    let deg_arc = parse_svg_path_to_quads("M 10 20 A 0 50 0 1 0 90 80", 20.0, 0.1).unwrap();
    assert_eq!(deg_arc.len(), 1);
    assert!(matches!(deg_arc[0].segments[0], QuadSegmentF64::Line { .. }));
}

#[test]
fn window4_glyph_winding_planar_weld_collinear_curves_and_svg_units() {
    use std::collections::HashSet;

    // 1. P1-2: Overlapping clockwise CJK-like strokes inside DefineFont glyph keep Non-Zero Winding
    //    (two nested CW boxes must BOTH remain outer contours, NEVER inverted into a hole!)
    let mut glyph_recs = Vec::new();
    // Outer CW rect: (0,0) -> (400,0) -> (400,400) -> (0,400) -> (0,0) with fill_style_1 = 1
    glyph_recs.push(ShapeRecord::StyleChange(StyleChangeRecord {
        move_to: Some((0, 0)),
        fill_style_0: None,
        fill_style_1: Some(1),
        line_style: None,
        new_styles: None,
    }));
    glyph_recs.push(ShapeRecord::StraightEdge { dx: 400, dy: 0 });
    glyph_recs.push(ShapeRecord::StraightEdge { dx: 0, dy: 400 });
    glyph_recs.push(ShapeRecord::StraightEdge { dx: -400, dy: 0 });
    glyph_recs.push(ShapeRecord::StraightEdge { dx: 0, dy: -400 });
    // Inner same-orientation CW rect: (100,100) -> (300,100) -> (300,300) -> (100,300) -> (100,100)
    glyph_recs.push(ShapeRecord::StyleChange(StyleChangeRecord {
        move_to: Some((100, 100)),
        fill_style_0: None,
        fill_style_1: None,
        line_style: None,
        new_styles: None,
    }));
    glyph_recs.push(ShapeRecord::StraightEdge { dx: 200, dy: 0 });
    glyph_recs.push(ShapeRecord::StraightEdge { dx: 0, dy: 200 });
    glyph_recs.push(ShapeRecord::StraightEdge { dx: -200, dy: 0 });
    glyph_recs.push(ShapeRecord::StraightEdge { dx: 0, dy: -200 });
    let glyph_bytes = encode_plain_shape(&glyph_recs, 1, 0).expect("encode glyph");
    let contours = extract_glyph_contours(&glyph_bytes).expect("extract glyph contours");
    assert_eq!(
        contours.len(),
        2,
        "same-winding overlapping glyph strokes must stay 2 solid outer contours under Non-Zero Winding"
    );
    assert!(contours.iter().all(|c| c.holes.is_empty()));

    // 2. P1-3: planar_weld welds collinear partially overlapping rects + crossing circle cleanly
    let weld_spec = VgShapeSpec {
        coordinate_unit: CoordUnit::Px,
        scaling_grid: None,
        uses_non_scaling_strokes: false,
        uses_fill_winding: false,
        layers: vec![
            VgLayer {
                fill: Some(VgFill::Solid {
                    color: RgbaHex(Rgba::new(255, 0, 0, 255)),
                }),
                stroke: None,
                primitives: vec![VgPrimitive::Rect {
                    x: 0.0,
                    y: 0.0,
                    w: 100.0,
                    h: 50.0,
                    rx: 0.0,
                    ry: 0.0,
                }],
            },
            VgLayer {
                fill: Some(VgFill::Solid {
                    color: RgbaHex(Rgba::new(0, 255, 0, 255)),
                }),
                stroke: None,
                primitives: vec![VgPrimitive::Rect {
                    x: 25.0,
                    y: 50.0,
                    w: 50.0,
                    h: 50.0,
                    rx: 0.0,
                    ry: 0.0,
                }],
            },
            VgLayer {
                fill: Some(VgFill::Solid {
                    color: RgbaHex(Rgba::new(0, 0, 255, 255)),
                }),
                stroke: None,
                primitives: vec![VgPrimitive::Ellipse {
                    cx: 50.0,
                    cy: 50.0,
                    rx: 30.0,
                    ry: 30.0,
                }],
            },
        ],
    };
    let emitted = emit_shape_spec(
        CharacterId(99),
        &weld_spec,
        &ShapeEmitOptions {
            planar_weld: true,
            ..ShapeEmitOptions::default()
        },
    )
    .expect("emit planar_weld shape");
    let decoded = decode_shape_with_style(
        emitted.tag.shape_with_style.as_slice(&[]),
        emitted.tag.version,
    )
    .expect("decode welded shape");
    // Verify zero duplicate undirected edges in emitted planarized shape
    let mut pen = (0i32, 0i32);
    let mut seen_edges: HashSet<QuadEdgeI32> = HashSet::new();
    for rec in &decoded.records {
        match *rec {
            ShapeRecord::StyleChange(ref sc) => {
                if let Some(m) = sc.move_to {
                    pen = m;
                }
            }
            ShapeRecord::StraightEdge { dx, dy } => {
                let next = (pen.0 + dx, pen.1 + dy);
                let e = QuadEdgeI32::Line { p0: pen, p1: next };
                let ce = if e.start() <= e.end() { e } else { e.reversed() };
                assert!(
                    seen_edges.insert(ce),
                    "planar_weld emitted duplicate undirected straight edge {ce:?}"
                );
                pen = next;
            }
            ShapeRecord::CurvedEdge {
                control_dx,
                control_dy,
                anchor_dx,
                anchor_dy,
            } => {
                let ctrl = (pen.0 + control_dx, pen.1 + control_dy);
                let next = (ctrl.0 + anchor_dx, ctrl.1 + anchor_dy);
                let e = QuadEdgeI32::Quad {
                    p0: pen,
                    ctrl,
                    p1: next,
                };
                let ce = if e.start() <= e.end() { e } else { e.reversed() };
                assert!(
                    seen_edges.insert(ce),
                    "planar_weld emitted duplicate undirected curved edge {ce:?}"
                );
                pen = next;
            }
        }
    }

    // 3. P1-4: SVG pattern 20x default, objectBoundingBox gradient + gradientTransform, Twips export
    let ext_svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 100">
      <defs>
        <pattern id="p" data-afdec-bitmap-id="7"/>
        <linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="0%" gradientTransform="rotate(0)">
          <stop offset="0%" stop-color="#ff0000"/>
          <stop offset="100%" stop-color="#0000ff"/>
        </linearGradient>
      </defs>
      <rect x="10" y="20" width="200" height="40" fill="url(#g)" stroke="url(#p)" stroke-width="2"/>
    </svg>"##;
    let parsed_svg = svg_to_shape(ext_svg).expect("parse external svg");
    assert_eq!(parsed_svg.layers.len(), 1);
    match parsed_svg.layers[0].fill.as_ref().expect("gradient fill") {
        VgFill::LinearGradient { matrix, .. } => {
            let mf = matrix.to_float64();
            assert!(
                (mf.tx_px - 110.0).abs() < 0.5,
                "objectBoundingBox gradient center tx_px expected ~110.0, got {}",
                mf.tx_px
            );
            assert!(
                (mf.a - (100.0 / 819.2)).abs() < 0.01,
                "objectBoundingBox gradient scale a expected ~{}, got {}",
                100.0 / 819.2,
                mf.a
            );
        }
        other => panic!("expected LinearGradient, got {other:?}"),
    }
    match &parsed_svg.layers[0].stroke.as_ref().expect("bitmap stroke").fill {
        VgFill::Bitmap {
            bitmap_char_id,
            matrix,
            ..
        } => {
            assert_eq!(*bitmap_char_id, CharacterId(7));
            let mf = matrix.to_float64();
            assert!(
                (mf.a - 20.0).abs() < 0.01 && (mf.d - 20.0).abs() < 0.01,
                "SVG <pattern> without data-afdec-matrix must default to 20.0 twips/px, got ({}, {})",
                mf.a,
                mf.d
            );
        }
        other => panic!("expected Bitmap fill, got {other:?}"),
    }

    let twips_spec = VgShapeSpec {
        coordinate_unit: CoordUnit::Twips,
        scaling_grid: None,
        uses_non_scaling_strokes: false,
        uses_fill_winding: false,
        layers: parsed_svg.layers,
    };
    let twips_svg = shape_to_svg(&twips_spec, Some(RectPx::new(0.0, 0.0, 300.0, 100.0)));
    assert!(
        twips_svg.contains("x1=\"-16384\"") && twips_svg.contains("x2=\"16384\""),
        "CoordUnit::Twips SVG export must emit ±16384 gradient box, got:\n{twips_svg}"
    );
}
