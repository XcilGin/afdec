//! Unit & visual-regression acceptance suite for `afdec-render` + `afdec-vg`:
//! 1. Shared curved boundary dual-color + inner-hole `DefineShape4` roundtrip (PSNR & zero seam cracks);
//! 2. All 6 SWF bitmap tag formats (`DefineBits`+`JPEGTables`, `JPEG2`, `JPEG3`, `Lossless` 3/4/5);
//! 3. Embedded `DefineFont2`/`DefineFont3` (`1024` vs `20480` EM) + host CJK fallback & `measure_bounds` overflow;
//! 4. `clip_depth` mask, `ColorTransform`, `Glow`/`DropShadow`/`Blur`/`ColorMatrix`, `ButtonState`,
//!    `isolate_child_path`, and multimodal `debug_overlay` PNG verification.

use afdec_core::{
    CharacterId, ColorTransform, Fixed16, Fixed8, Matrix2D, Rect, RectPx, Rgb, Rgba, RgbaHex,
    SymbolSelector, SymbolTarget, SymbolUri, TagSlotId, Twips,
};
use afdec_graph::WorkspaceGraph;
use afdec_render::{
    decode_jpeg_or_image, decode_lossless, ButtonStateKind, DebugOverlayOptions, HeadlessRenderer,
    MeasureBoundsRequest, RenderRequest, RenderTarget,
};
use afdec_swf::tag::{
    BlendMode, DefineBitsJpeg2Tag, DefineBitsJpeg3Tag, DefineBitsLosslessTag, DefineBitsTag,
    DefineEditTextTag, DefineFont2Tag, DefineShapeTag, DefineSpriteTag, DefineTextTag,
    EditTextLayout, GlyphEntry, PlaceObject2Tag, PlaceObject3Tag, ShapeVersion, SwfFilter,
    TextRecord,
};
use afdec_swf::{
    compress_zlib_payload, emit_swf, CharacterIdAllocator, Compression, EmitOptions, PayloadSlice,
    RawSwfBuffer, SwfContainer, SwfHeader, SwfString, TagSlot, TypedTag,
};
use afdec_vg::{
    compile_button_spec, emit_shape_spec, encode_plain_shape, encode_shape_with_style,
    extract_shape_spec, shape_to_svg, svg_to_shape, CoordUnit, GradientStop, ShapeEmitOptions,
    ShapeRecord, SpreadMode, StyleChangeRecord, SwfFillStyle, SwfGradientStop,
    SwfInterpolationMode, SwfShape, SwfShapeWithStyle, SwfSpreadMode, VgButtonChild, VgButtonSpec,
    VgFill, VgLayer, VgPrimitive, VgShapeSpec,
};
use std::io::Cursor;

// ============================================================================
// Helper: Minimal SWF Container Builder & PNG Decoder / PSNR Metrics
// ============================================================================

fn mat_translate(tx_px: f32, ty_px: f32) -> Matrix2D {
    Matrix2D {
        tx: Twips::from_px_f32(tx_px),
        ty: Twips::from_px_f32(ty_px),
        ..Matrix2D::IDENTITY
    }
}

fn mat_scale(sx: f64, sy: f64) -> Matrix2D {
    Matrix2D {
        a: Fixed16::from_f64_clamped(sx),
        d: Fixed16::from_f64_clamped(sy),
        ..Matrix2D::IDENTITY
    }
}

fn build_swf_bytes(frame_w_px: i32, frame_h_px: i32, tags: Vec<TypedTag>) -> Vec<u8> {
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
            frame_count: 1,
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
        .push(TagSlot::new_parsed(TagSlotId(9999), TypedTag::End));
    let (bytes, _) = emit_swf(&c, &EmitOptions::default()).expect("emit test swf");
    bytes
}

fn decode_png_verify(png_bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let decoder = png::Decoder::new(Cursor::new(png_bytes));
    let mut reader = decoder.read_info().expect("valid PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size().expect("buf size")];
    let info = reader.next_frame(&mut buf).expect("valid PNG frame");
    assert_eq!(info.color_type, png::ColorType::Rgba);
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    let data = buf[..info.buffer_size()].to_vec();
    assert_eq!(data.len(), (info.width * info.height * 4) as usize);
    (info.width, info.height, data)
}

fn compute_psnr_and_match_ratio(a: &[u8], b: &[u8]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut mse_sum = 0.0f64;
    let mut matching_pixels = 0usize;
    let total_pixels = a.len() / 4;
    for i in 0..total_pixels {
        let o = i * 4;
        let mut max_diff = 0i32;
        for c in 0..4 {
            let d = i32::from(a[o + c]) - i32::from(b[o + c]);
            mse_sum += f64::from(d * d);
            max_diff = max_diff.max(d.abs());
        }
        if max_diff <= 2 {
            matching_pixels += 1;
        }
    }
    let mse = mse_sum / (a.len() as f64);
    let psnr = if mse <= 1e-12 {
        99.9
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    };
    (psnr, matching_pixels as f64 / total_pixels.max(1) as f64)
}

fn pixel_at(rgba: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let o = ((y * w + x) * 4) as usize;
    [rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]
}

// ============================================================================
// Gate 1: Shared Curved Boundary Dual-Color + Inner Hole DefineShape4 Roundtrip
// ============================================================================

#[test]
fn curved_shared_boundary_and_hole_shape4_roundtrip_psnr_and_no_seams() {
    // Construct a raw SWF DefineShape4 with:
    // - Fill 1 (Red) on left [0..70, 0..100] with curved right edge bulging to x=90 at y=50
    // - Fill 2 (Blue) on right [70..140, 0..100] sharing that exact curved quadratic edge
    //   via double-sided (fillStyle0 = 1, fillStyle1 = 2)!
    // - Inner square hole [20..45, 35..65] inside Fill 1 (transparent interior!)
    // Coordinates in twips (1 px = 20 twips):
    let red = Rgba::new(230, 57, 70, 255);
    let blue = Rgba::new(29, 53, 87, 255);

    let shape = SwfShapeWithStyle {
        fill_styles: vec![
            SwfFillStyle::Solid(red),
            SwfFillStyle::Solid(blue),
        ],
        line_styles: Vec::new(),
        records: vec![
            // Left outer boundary of Red: (1400, 2000) -> (0, 2000) -> (0, 0) -> (1400, 0)
            // With fillStyle1 = 1 (fill on right of CW edge)
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((1400, 2000)),
                fill_style_0: Some(0),
                fill_style_1: Some(1),
                line_style: Some(0),
                new_styles: None,
            }),
            ShapeRecord::StraightEdge { dx: -1400, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: -2000 },
            ShapeRecord::StraightEdge { dx: 1400, dy: 0 },
            // Shared curved boundary from (1400, 0) down to (1400, 2000) via control (2000, 1000):
            // Moving downwards: Right side is Red (fillStyle1 = 1), Left side is Blue (fillStyle0 = 2)!
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: None,
                fill_style_0: Some(2),
                fill_style_1: Some(1),
                line_style: None,
                new_styles: None,
            }),
            ShapeRecord::CurvedEdge {
                control_dx: 600,
                control_dy: 1000,
                anchor_dx: -600,
                anchor_dy: 1000,
            },
            // Right outer boundary of Blue: (1400, 0) -> (2800, 0) -> (2800, 2000) -> (1400, 2000)
            // Moving CW around Blue: Right side is Blue (fillStyle1 = 2), Left side is empty (0)
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((1400, 0)),
                fill_style_0: Some(0),
                fill_style_1: Some(2),
                line_style: None,
                new_styles: None,
            }),
            ShapeRecord::StraightEdge { dx: 1400, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: 2000 },
            ShapeRecord::StraightEdge { dx: -1400, dy: 0 },
            // Inner Hole inside Red: [400..900, 700..1300] (20..45 px, 35..65 px)
            // Drawn CCW with fillStyle1 = 1 so interior of hole is empty and outside is Red!
            ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some((400, 700)),
                fill_style_0: Some(0),
                fill_style_1: Some(1),
                line_style: None,
                new_styles: None,
            }),
            ShapeRecord::StraightEdge { dx: 0, dy: 600 },
            ShapeRecord::StraightEdge { dx: 500, dy: 0 },
            ShapeRecord::StraightEdge { dx: 0, dy: -600 },
            ShapeRecord::StraightEdge { dx: -500, dy: 0 },
        ],
    };

    let encoded_orig = encode_shape_with_style(&shape, ShapeVersion::V4).expect("encode orig");
    let orig_bounds = Rect::new(Twips(0), Twips(2800), Twips(0), Twips(2000));
    let orig_tag = DefineShapeTag {
        version: ShapeVersion::V4,
        id: CharacterId(1),
        shape_bounds: orig_bounds,
        edge_bounds: Some(orig_bounds),
        shape4_flags: Some(0x01),
        shape_with_style: PayloadSlice::from_owned(encoded_orig),
        initial_bitmap_refs: Vec::new(),
    };

    // Helper to build a single-shape SWF and render it at fixed 140x100 region
    let render_shape_tag = |tag: DefineShapeTag| {
        let swf = build_swf_bytes(
            140,
            100,
            vec![
                TypedTag::DefineShape(tag),
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 1,
                    character_id: Some(CharacterId(1)),
                    matrix: Some(Matrix2D::IDENTITY),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("dual")),
                    clip_depth: None,
                    clip_actions: None,
                }),
                TypedTag::ShowFrame,
            ],
        );
        let ws = WorkspaceGraph::from_swf_bytes("main", &swf).expect("mount");
        let mut renderer = HeadlessRenderer::new();
        let mut req = RenderRequest::new(RenderTarget::Symbol {
            uri: SymbolUri {
                movie: "main".to_owned(),
                target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(1))),
            },
            frame: 1,
        });
        req.region_px = Some(RectPx::new(0.0, 0.0, 140.0, 100.0));
        req.padding_px = 0.0;
        let out = renderer.render(&ws, &req).expect("render");
        let (w, h, rgba) = decode_png_verify(&out.png_bytes);
        assert_eq!((w, h), (140, 100));
        rgba
    };

    let raw_empty = RawSwfBuffer::new(Vec::new());
    let extracted_spec =
        extract_shape_spec(&orig_tag, raw_empty.as_slice(), None, CoordUnit::Px)
            .expect("extract Afdec-VG");
    // Also exercise full SVG bidirectional bridge!
    let svg = shape_to_svg(&extracted_spec, Some(RectPx::new(0.0, 0.0, 140.0, 100.0)));
    let roundtrip_spec = svg_to_shape(&svg).expect("parse SVG back to Afdec-VG");

    let rgba_orig = render_shape_tag(orig_tag);

    // 1. Recompile via default StateNewStyles painter's order
    let emitted_default = emit_shape_spec(
        CharacterId(1),
        &roundtrip_spec,
        &ShapeEmitOptions {
            planar_weld: false,
            ..Default::default()
        },
    )
    .expect("emit default");
    let rgba_default = render_shape_tag(emitted_default.tag);

    // 2. Recompile via planar_weld: true shared-edge compiler
    let emitted_welded = emit_shape_spec(
        CharacterId(1),
        &roundtrip_spec,
        &ShapeEmitOptions {
            planar_weld: true,
            ..Default::default()
        },
    )
    .expect("emit welded");
    let rgba_welded = render_shape_tag(emitted_welded.tag);

    // Check critical geometric invariants on all 3 renders:
    for (label, img) in [
        ("orig", &rgba_orig),
        ("state_new_styles", &rgba_default),
        ("planar_weld", &rgba_welded),
    ] {
        // Inner hole center (32, 50) MUST be transparent (zero hole fill bug)
        let hole_px = pixel_at(img, 140, 32, 50);
        assert_eq!(hole_px[3], 0, "{label}: inner hole center must be transparent, got {hole_px:?}");

        // Solid Red region (10, 50)
        let red_px = pixel_at(img, 140, 10, 50);
        assert_eq!(red_px, [230, 57, 70, 255], "{label}: left red pixel mismatch");

        // Solid Blue region (120, 50)
        let blue_px = pixel_at(img, 140, 120, 50);
        assert_eq!(blue_px, [29, 53, 87, 255], "{label}: right blue pixel mismatch");

        // Curved shared boundary bulge at y=50 is at x = 0.25*70 + 0.5*100 + 0.25*70 = 85 px!
        // Scan across x=75..95 at y=50: EVERY pixel must be solid opaque (zero seam cracks!)
        for x in 75..=95 {
            let seam_px = pixel_at(img, 140, x, 50);
            assert!(
                seam_px[3] >= 250,
                "{label}: seam hole/crack detected at ({x}, 50): {seam_px:?}"
            );
        }
    }

    let (psnr_def, match_def) = compute_psnr_and_match_ratio(&rgba_orig, &rgba_default);
    assert!(
        psnr_def >= 45.0 && match_def >= 0.995,
        "default roundtrip quality too low: PSNR={psnr_def:.2} dB, match={:.2}%",
        match_def * 100.0
    );

    let (psnr_weld, match_weld) = compute_psnr_and_match_ratio(&rgba_orig, &rgba_welded);
    assert!(
        psnr_weld >= 45.0 && match_weld >= 0.995,
        "planar_weld roundtrip quality too low: PSNR={psnr_weld:.2} dB, match={:.2}%",
        match_weld * 100.0
    );
}

// ============================================================================
// Gate 2: All 6 SWF Bitmap Decoders + Bitmap Fill Shader
// ============================================================================

/// Minimal valid 1x1 baseline RGB JPEG (greenish pixel) split into tables + scan for testing.
fn make_minimal_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(Cursor::new(&mut out), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().expect("png hdr");
    wr.write_image_data(rgba).expect("png data");
    drop(wr);
    out
}

#[test]
fn all_swf_bitmap_formats_decode_and_render_with_shader() {
    // 1. DefineBitsLossless format 3 (indexed palette, non-4-aligned width = 5x4 -> stride = 8!)
    let mut fmt3_raw = Vec::new();
    // 2 palette entries (RGB): [0] = red, [1] = green
    fmt3_raw.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
    for y in 0..4 {
        for x in 0..5 {
            fmt3_raw.push(if (x + y) % 2 == 0 { 0 } else { 1 });
        }
        // 3 padding bytes to align row to 4-byte boundary!
        fmt3_raw.extend_from_slice(&[0, 0, 0]);
    }
    let fmt3_zlib = compress_zlib_payload(&fmt3_raw, 6).expect("zlib fmt3");
    let tag_fmt3 = DefineBitsLosslessTag {
        has_alpha: false,
        id: CharacterId(10),
        bitmap_format: 3,
        width: 5,
        height: 4,
        bitmap_color_table_size: Some(1), // 1 + 1 = 2 colors
        zlib_bitmap_data: PayloadSlice::from_owned(fmt3_zlib),
    };
    let pix3 = decode_lossless(&tag_fmt3, &[]).expect("decode lossless fmt3");
    assert_eq!((pix3.width(), pix3.height()), (5, 4));
    assert_eq!(pix3.pixel(0, 0).unwrap().red(), 255);
    assert_eq!(pix3.pixel(1, 0).unwrap().green(), 255);
    assert_eq!(pix3.pixel(4, 3).unwrap().green(), 255); // (4+3)%2 == 1 -> green (proves 4-byte stride!)

    // 2. DefineBitsLossless format 4 (PIX15 big-endian, 3x2 -> stride = 8 bytes!)
    let mut fmt4_raw = Vec::new();
    let blue15: u16 = 0x001F; // R=0, G=0, B=31
    let red15: u16 = 0x7C00; // R=31, G=0, B=0
    for y in 0..2 {
        for x in 0..3 {
            let v = if x == y { red15 } else { blue15 };
            fmt4_raw.extend_from_slice(&v.to_be_bytes());
        }
        fmt4_raw.extend_from_slice(&[0, 0]); // pad 6 -> 8
    }
    let tag_fmt4 = DefineBitsLosslessTag {
        has_alpha: false,
        id: CharacterId(11),
        bitmap_format: 4,
        width: 3,
        height: 2,
        bitmap_color_table_size: None,
        zlib_bitmap_data: PayloadSlice::from_owned(compress_zlib_payload(&fmt4_raw, 6).unwrap()),
    };
    let pix4 = decode_lossless(&tag_fmt4, &[]).expect("decode lossless fmt4");
    assert_eq!(pix4.pixel(0, 0).unwrap().red(), 255);
    assert_eq!(pix4.pixel(2, 1).unwrap().blue(), 255);

    // 3. DefineBitsLossless2 format 5 (premultiplied ARGB32)
    let mut fmt5_raw = Vec::new();
    for _ in 0..4 {
        // A=128, R=128, G=0, B=64 (premultiplied)
        fmt5_raw.extend_from_slice(&[128, 128, 0, 64]);
    }
    let tag_fmt5 = DefineBitsLosslessTag {
        has_alpha: true,
        id: CharacterId(12),
        bitmap_format: 5,
        width: 2,
        height: 2,
        bitmap_color_table_size: None,
        zlib_bitmap_data: PayloadSlice::from_owned(compress_zlib_payload(&fmt5_raw, 6).unwrap()),
    };
    let pix5 = decode_lossless(&tag_fmt5, &[]).expect("decode lossless2 fmt5");
    let p5 = pix5.pixel(0, 0).unwrap();
    assert_eq!((p5.red(), p5.green(), p5.blue(), p5.alpha()), (128, 0, 64, 128));

    // 4. DefineBitsJPEG2 with embedded PNG bytes
    let png_2x2 = make_minimal_png(
        2,
        2,
        &[
            10, 200, 30, 255, 10, 200, 30, 255, 10, 200, 30, 255, 10, 200, 30, 255,
        ],
    );
    let pix_png = decode_jpeg_or_image(None, &png_2x2, None).expect("decode embedded PNG");
    assert_eq!((pix_png.width(), pix_png.height()), (2, 2));
    assert_eq!(pix_png.pixel(1, 1).unwrap().green(), 200);

    // 5. DefineBitsJPEG2 / DefineBitsJPEG3 / DefineBits + JPEGTables with Flash FF D9 FF D8 quirk
    // Standard minimal 1x1 baseline JPEG (solid bright pixel)
    const MINI_JPEG: &[u8] = &[
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06, 0x07, 0x06,
        0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B,
        0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20,
        0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29, 0x2C, 0x30, 0x31,
        0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32, 0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF,
        0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00,
        0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0xFF, 0xC4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x08,
        0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x3F, 0xFF, 0xD9,
    ];
    let mut quirky = vec![0xFF, 0xD9, 0xFF, 0xD8];
    quirky.extend_from_slice(MINI_JPEG);
    let alpha_1x1 = compress_zlib_payload(&[100u8], 6).unwrap();
    let pix_j3 =
        decode_jpeg_or_image(None, &quirky, Some(&alpha_1x1)).expect("decode quirky JPEG3+alpha");
    assert_eq!((pix_j3.width(), pix_j3.height()), (1, 1));
    assert_eq!(pix_j3.pixel(0, 0).unwrap().alpha(), 100);

    // 6. Render a DefineShape4 filled with Bitmap shader (DefineBitsJPEG2) inside a SWF
    let shape_spec = VgShapeSpec {
        coordinate_unit: CoordUnit::Px,
        layers: vec![VgLayer {
            fill: Some(VgFill::Bitmap {
                bitmap_char_id: CharacterId(20),
                matrix: mat_scale(20.0, 20.0), // 1:1 bitmap pixel -> shape twips
                repeat: true,
                smoothed: false,
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 0.0,
                y: 0.0,
                w: 20.0,
                h: 20.0,
                rx: 0.0,
                ry: 0.0,
            }],
        }],
        ..Default::default()
    };
    let emitted =
        emit_shape_spec(CharacterId(21), &shape_spec, &ShapeEmitOptions::default()).unwrap();
    let swf = build_swf_bytes(
        40,
        40,
        vec![
            TypedTag::JpegTables(PayloadSlice::from_owned(vec![0xFF, 0xD8, 0xFF, 0xD9])),
            TypedTag::DefineBits(DefineBitsTag {
                id: CharacterId(19),
                jpeg_data: PayloadSlice::from_owned(MINI_JPEG.to_vec()),
            }),
            TypedTag::DefineBitsJpeg2(DefineBitsJpeg2Tag {
                id: CharacterId(20),
                image_data: PayloadSlice::from_owned(png_2x2),
            }),
            TypedTag::DefineBitsJpeg3(DefineBitsJpeg3Tag {
                id: CharacterId(22),
                image_data: PayloadSlice::from_owned(quirky),
                bitmap_alpha_data: PayloadSlice::from_owned(alpha_1x1),
            }),
            TypedTag::DefineShape(emitted.tag),
            TypedTag::PlaceObject2(PlaceObject2Tag {
                is_move: false,
                depth: 1,
                character_id: Some(CharacterId(21)),
                matrix: Some(Matrix2D::IDENTITY),
                color_transform: None,
                ratio: None,
                name: None,
                clip_depth: None,
                clip_actions: None,
            }),
            TypedTag::ShowFrame,
        ],
    );
    let ws = WorkspaceGraph::from_swf_bytes("bmp", &swf).unwrap();
    let mut renderer = HeadlessRenderer::new();
    let out = renderer
        .render(&ws, &RenderRequest::new(RenderTarget::Stage { movie: "bmp".into(), frame: 1 }))
        .unwrap();
    let (_, _, rgba) = decode_png_verify(&out.png_bytes);
    let center = pixel_at(&rgba, out.width_px, 10, 10);
    assert_eq!(center, [10, 200, 30, 255], "bitmap fill shader must sample green PNG");
}

// ============================================================================
// Gate 3: Embedded DefineFont2/3 + Host CJK Fallback + measure_bounds Overflow
// ============================================================================

fn make_square_glyph_shape(size: i32) -> Vec<u8> {
    // Filled square from (0, -size) to (size, 0) (above baseline, matching SWF glyph Y-down)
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
    encode_plain_shape(&glyph.records, 1, 0).expect("encode glyph")
}

#[test]
fn embedded_font2_font3_and_cjk_fallback_with_measure_bounds_overflow() {
    // DefineFont2 (1024 EM) square glyph 0..800, -800..0
    let g2 = make_square_glyph_shape(800);
    let font2 = DefineFont2Tag {
        is_v3: false,
        id: CharacterId(30),
        flags: 0x04, // WideCodes
        language_code: 0,
        font_name_bytes: b"TestV2".to_vec(),
        num_glyphs: 1,
        has_empty_code_table_offset: false,
        offset_table: vec![4], // (1 + 1) * 2 bytes
        code_table_offset: (4 + g2.len()) as u32,
        glyph_shapes_data: PayloadSlice::from_owned(g2),
        code_table: vec![b'A' as u16],
        layout: None,
    };

    // DefineFont3 (20480 EM = 20x!) square glyph 0..16000, -16000..0 -> identical normalized size!
    let g3 = make_square_glyph_shape(16000);
    let font3 = DefineFont2Tag {
        is_v3: true,
        id: CharacterId(31),
        flags: 0x0C, // WideOffsets | WideCodes
        language_code: 0,
        font_name_bytes: b"TestV3".to_vec(),
        num_glyphs: 1,
        has_empty_code_table_offset: false,
        offset_table: vec![8], // (1 + 1) * 4 bytes
        code_table_offset: (8 + g3.len()) as u32,
        glyph_shapes_data: PayloadSlice::from_owned(g3),
        code_table: vec![b'A' as u16],
        layout: None,
    };

    let make_static_text = |id: u16, font_id: u16| {
        TypedTag::DefineText(DefineTextTag {
            has_alpha: true,
            id: CharacterId(id),
            bounds: Rect::new(Twips(0), Twips(800), Twips(0), Twips(800)),
            matrix: Matrix2D::IDENTITY,
            glyph_bits: 4,
            advance_bits: 12,
            records: vec![TextRecord {
                raw_flags_hi: 0x80,
                font_id: Some(CharacterId(font_id)),
                color: Some(Rgba::new(255, 255, 255, 255)),
                x_offset: Some(100), // 5 px
                y_offset: Some(600), // 30 px baseline
                text_height: Some(400), // 20 px height
                glyphs: vec![GlyphEntry {
                    glyph_index: 0,
                    glyph_advance: 400,
                }],
            }],
        })
    };

    // Dynamic CJK EditText using host system font fallback (no embedded outlines)
    let cjk_edit = DefineEditTextTag {
        id: CharacterId(34),
        bounds: Rect::new(Twips(0), Twips(2400), Twips(0), Twips(640)), // 120 x 32 px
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
        font_height: Some(320), // 16 px
        text_color: Some(Rgba::new(20, 20, 20, 255)),
        max_length: None,
        layout: Some(EditTextLayout {
            align: 0,
            left_margin: 0,
            right_margin: 0,
            indent: 0,
            leading: 40,
        }),
        variable_name: SwfString::from_utf8("txtHero"),
        initial_text: Some(SwfString::from_utf8("金庸群侠传HP:99")),
    };

    let swf = build_swf_bytes(
        200,
        100,
        vec![
            TypedTag::DefineFont2(font2),
            TypedTag::DefineFont2(font3),
            make_static_text(32, 30),
            make_static_text(33, 31),
            TypedTag::DefineEditText(cjk_edit),
            TypedTag::ShowFrame,
        ],
    );

    let ws = WorkspaceGraph::from_swf_bytes("txt", &swf).unwrap();
    let mut renderer = HeadlessRenderer::new();

    // Verify DefineFont2 (1024 EM) & DefineFont3 (20480 EM) render identically!
    let mut req2 = RenderRequest::new(RenderTarget::Symbol {
        uri: SymbolUri {
            movie: "txt".into(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(32))),
        },
        frame: 1,
    });
    req2.region_px = Some(RectPx::new(0.0, 0.0, 40.0, 40.0));
    let out2 = renderer.render(&ws, &req2).unwrap();

    let mut req3 = req2.clone();
    req3.target = RenderTarget::Symbol {
        uri: SymbolUri {
            movie: "txt".into(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(33))),
        },
        frame: 1,
    };
    let out3 = renderer.render(&ws, &req3).unwrap();
    assert_eq!(
        out2.rgba_pixels, out3.rgba_pixels,
        "DefineFont2 (1024 EM) and DefineFont3 (20480 EM) must normalize to identical pixels"
    );
    // Square glyph covers x=[5..21], y=[14..30]
    assert_eq!(pixel_at(&out2.rgba_pixels, out2.width_px, 12, 22), [255, 255, 255, 255]);

    // Verify CJK EditText renders visible dark glyph pixels over its white border box
    let cjk_uri = SymbolUri {
        movie: "txt".into(),
        target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(34))),
    };
    let out_cjk = renderer
        .render(
            &ws,
            &RenderRequest::new(RenderTarget::Symbol {
                uri: cjk_uri.clone(),
                frame: 1,
            }),
        )
        .unwrap();
    let (_, _, cjk_rgba) = decode_png_verify(&out_cjk.png_bytes);
    // Count dark text pixels inside interior (excluding border)
    let dark_pixels = cjk_rgba
        .chunks_exact(4)
        .filter(|p| p[3] > 200 && p[0] < 80 && p[1] < 80 && p[2] < 80)
        .count();
    assert!(
        dark_pixels > 80,
        "CJK EditText must render visible glyphs via host fallback (dark_pixels={dark_pixels})"
    );

    // Verify measure_bounds text overflow detection (fit vs overflow)
    let m_fit = renderer
        .measure_bounds(
            &ws,
            &MeasureBoundsRequest {
                uri: cjk_uri.clone(),
                frame: Some(1),
                override_text: Some("HP:99".to_owned()),
            },
        )
        .unwrap();
    assert_eq!(m_fit.text_lines, Some(1));
    assert_eq!(m_fit.text_overflows_box, Some(false));

    let m_overflow = renderer
        .measure_bounds(
            &ws,
            &MeasureBoundsRequest {
                uri: cjk_uri,
                frame: Some(1),
                override_text: Some(
                    "金庸群侠传超长动态文本溢出测试：第一行第二行第三行绝对超出32像素高度"
                        .to_owned(),
                ),
            },
        )
        .unwrap();
    assert!(m_overflow.text_lines.unwrap_or(0) >= 2);
    assert_eq!(m_overflow.text_overflows_box, Some(true));
}

// ============================================================================
// Gate 4: clip_depth + ColorTransform + Filters + Button + isolate + debug_overlay
// ============================================================================

#[test]
fn clip_depth_cxform_filters_button_isolate_and_debug_overlay() {
    // Shape 1: Semi-transparent artist mask rectangle [20..80, 20..80] (alpha 80!)
    let mask_spec = VgShapeSpec {
        layers: vec![VgLayer {
            fill: Some(VgFill::Solid {
                color: RgbaHex(Rgba::new(0, 255, 0, 80)),
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 20.0,
                y: 20.0,
                w: 60.0,
                h: 60.0,
                rx: 0.0,
                ry: 0.0,
            }],
        }],
        ..Default::default()
    };
    let mask_shape =
        emit_shape_spec(CharacterId(1), &mask_spec, &ShapeEmitOptions::default()).unwrap();

    // Shape 2: Large yellow/orange gradient rect [0..120, 0..120] (gets clipped by mask!)
    let big_spec = VgShapeSpec {
        layers: vec![VgLayer {
            fill: Some(VgFill::LinearGradient {
                matrix: mat_translate(60.0, 60.0),
                spread: SpreadMode::Pad,
                linear_rgb: false,
                stops: vec![
                    GradientStop {
                        offset: 0.0,
                        color: RgbaHex(Rgba::new(255, 220, 40, 255)),
                    },
                    GradientStop {
                        offset: 1.0,
                        color: RgbaHex(Rgba::new(255, 80, 20, 255)),
                    },
                ],
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 0.0,
                y: 0.0,
                w: 120.0,
                h: 120.0,
                rx: 0.0,
                ry: 0.0,
            }],
        }],
        ..Default::default()
    };
    let big_shape =
        emit_shape_spec(CharacterId(2), &big_spec, &ShapeEmitOptions::default()).unwrap();

    // Shape 3: Badge circle [0..40, 0..40] with Glow + DropShadow + ColorTransform
    let badge_spec = VgShapeSpec {
        layers: vec![VgLayer {
            fill: Some(VgFill::Solid {
                color: RgbaHex(Rgba::new(255, 255, 255, 255)),
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Ellipse {
                cx: 20.0,
                cy: 20.0,
                rx: 18.0,
                ry: 18.0,
            }],
        }],
        ..Default::default()
    };
    let badge_shape =
        emit_shape_spec(CharacterId(3), &badge_spec, &ShapeEmitOptions::default()).unwrap();

    // Button 4: Omit `hit` state -> compile_button_spec auto-synthesizes hit helper shape #5!
    let btn_spec = VgButtonSpec {
        track_as_menu: false,
        up: vec![VgButtonChild {
            depth: 1,
            character_id: CharacterId(3),
            matrix: Matrix2D::IDENTITY,
            color_transform: ColorTransform::IDENTITY,
            filters: Vec::new(),
            blend_mode: afdec_vg::VgBlendMode::Normal,
        }],
        over: Vec::new(),
        down: Vec::new(),
        hit: Vec::new(),
    };
    let compiled_btn = compile_button_spec(
        CharacterId(4),
        &btn_spec,
        Vec::new(),
        |cid| {
            (cid == CharacterId(3)).then_some(Rect::new(
                Twips(40),
                Twips(760),
                Twips(40),
                Twips(760),
            ))
        },
        || CharacterId(5),
    )
    .expect("compile button");
    let hit_helper = compiled_btn
        .helper_shapes
        .into_iter()
        .next()
        .expect("auto hit shape synthesized");

    // Sprite 6 ("heroPanel"): holds mask@depth1(clip_depth=2), big_shape@depth2, badge@depth3(filters+cxform)
    let mut cx_tint = ColorTransform::IDENTITY;
    cx_tint.r_mult = 256;
    cx_tint.g_mult = 64;
    cx_tint.b_mult = 64;
    cx_tint.a_mult = 256;

    let glow = SwfFilter::Glow {
        color: Rgba::new(0, 255, 255, 255),
        blur_x: Fixed16::from_f64_clamped(6.0),
        blur_y: Fixed16::from_f64_clamped(6.0),
        strength: Fixed8::from_f32_clamped(2.0),
        flags: 0x21, // composite_source=1, passes=1
    };
    let drop_shadow = SwfFilter::DropShadow {
        color: Rgba::new(0, 0, 0, 220),
        blur_x: Fixed16::from_f64_clamped(4.0),
        blur_y: Fixed16::from_f64_clamped(4.0),
        angle: Fixed16::from_f64_clamped(0.785),
        distance: Fixed16::from_f64_clamped(4.0),
        strength: Fixed8::from_f32_clamped(1.5),
        flags: 0x21,
    };

    let sprite6 = DefineSpriteTag {
        id: CharacterId(6),
        frame_count: 1,
        sub_tags: vec![
            TagSlot::new_parsed(
                TagSlotId(1),
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 1,
                    character_id: Some(CharacterId(1)),
                    matrix: Some(Matrix2D::IDENTITY),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("maskLayer")),
                    clip_depth: Some(2),
                    clip_actions: None,
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(2),
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 2,
                    character_id: Some(CharacterId(2)),
                    matrix: Some(Matrix2D::IDENTITY),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("clippedGrad")),
                    clip_depth: None,
                    clip_actions: None,
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(3),
                TypedTag::PlaceObject3(PlaceObject3Tag {
                    is_move: false,
                    depth: 3,
                    has_image: false,
                    has_class_name_flag: false,
                    reserved_flags2_hi: 0,
                    class_name: None,
                    character_id: Some(CharacterId(3)),
                    matrix: Some(mat_translate(100.0, 30.0)),
                    color_transform: Some(cx_tint),
                    ratio: None,
                    name: Some(SwfString::from_utf8("badge")),
                    clip_depth: None,
                    surface_filter_list: Some(vec![glow, drop_shadow]),
                    blend_mode: Some(BlendMode::Normal),
                    bitmap_cache: None,
                    visible: None,
                    background_color: None,
                    clip_actions: None,
                }),
            ),
            TagSlot::new_parsed(TagSlotId(4), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(5), TypedTag::End),
        ],
        sub_tags_dirty: true,
        trailing_bytes: None,
    };

    let swf = build_swf_bytes(
        180,
        140,
        vec![
            TypedTag::SetBackgroundColor(Rgb::new(16, 16, 24)),
            TypedTag::DefineShape(mask_shape.tag),
            TypedTag::DefineShape(big_shape.tag),
            TypedTag::DefineShape(badge_shape.tag),
            TypedTag::DefineShape(hit_helper),
            TypedTag::DefineButton2(compiled_btn.button),
            TypedTag::DefineSprite(sprite6),
            TypedTag::PlaceObject2(PlaceObject2Tag {
                is_move: false,
                depth: 1,
                character_id: Some(CharacterId(6)),
                matrix: Some(Matrix2D::IDENTITY),
                color_transform: None,
                ratio: None,
                name: Some(SwfString::from_utf8("heroPanel")),
                clip_depth: None,
                clip_actions: None,
            }),
            TypedTag::ShowFrame,
        ],
    );

    let ws = WorkspaceGraph::from_swf_bytes("scene", &swf).unwrap();
    let mut renderer = HeadlessRenderer::new();

    // 1. Render Stage cleanly & verify clip_depth mask + ColorTransform + Glow/DropShadow!
    let out_clean = renderer
        .render(
            &ws,
            &RenderRequest::new(RenderTarget::Stage {
                movie: "scene".into(),
                frame: 1,
            }),
        )
        .unwrap();
    let (w, h, rgba_clean) = decode_png_verify(&out_clean.png_bytes);
    assert_eq!((w, h), (180, 140));

    // Inside clip mask (50, 50): opaque gradient pixel!
    let inside = pixel_at(&rgba_clean, w, 50, 50);
    assert_eq!(inside[3], 255, "clipped child inside mask must be opaque even when artist mask had alpha=80");
    assert!(inside[0] > 200, "gradient pixel should be warm orange/yellow: {inside:?}");

    // Outside clip mask (5, 5): clipped away -> transparent!
    let outside = pixel_at(&rgba_clean, w, 5, 5);
    assert_eq!(outside[3], 0, "clipped child outside mask must be transparent: {outside:?}");

    // Badge center (120, 50): tinted red via ColorTransform (R=255, G~64, B~64)
    let badge_center = pixel_at(&rgba_clean, w, 120, 50);
    assert!(
        badge_center[0] > 230 && badge_center[1] < 90 && badge_center[3] == 255,
        "ColorTransform red tint expected on badge: {badge_center:?}"
    );

    // Glow halo just outside badge radius (120, 29 -> 21px from center, radius 18px) should have cyan glow!
    let halo = pixel_at(&rgba_clean, w, 120, 29);
    assert!(halo[3] > 20, "Glow filter halo should illuminate outside badge radius: {halo:?}");

    // 2. Render with multimodal debug_overlay (bounds + labels + origin crosshair + grid)
    let mut req_ov = RenderRequest::new(RenderTarget::Symbol {
        uri: SymbolUri {
            movie: "scene".into(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(6))),
        },
        frame: 1,
    });
    req_ov.region_px = Some(RectPx::new(0.0, 0.0, 180.0, 140.0));
    req_ov.debug_overlay = Some(DebugOverlayOptions {
        show_bounds: true,
        show_labels: true,
        show_origin_crosshair: true,
        grid_step_px: Some(32),
    });
    let out_ov = renderer.render(&ws, &req_ov).unwrap();
    let (ow, oh, rgba_ov) = decode_png_verify(&out_ov.png_bytes);
    assert_eq!((ow, oh), (180, 140));
    assert_eq!(out_ov.child_boxes.len(), 2, "mask is hidden; clippedGrad + badge recorded");
    assert_eq!(out_ov.child_boxes[0].clipped_by_depth, Some(2));
    assert_ne!(rgba_clean, rgba_ov, "debug_overlay must draw visible annotations");

    // 3. Render auto-synthesized ButtonState::Hit
    let out_hit = renderer
        .render(
            &ws,
            &RenderRequest::new(RenderTarget::ButtonState {
                uri: SymbolUri {
                    movie: "scene".into(),
                    target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(4))),
                },
                state: ButtonStateKind::Hit,
            }),
        )
        .unwrap();
    let (_, _, hit_rgba) = decode_png_verify(&out_hit.png_bytes);
    let opaque_hit = hit_rgba.chunks_exact(4).filter(|p| p[3] > 200).count();
    assert!(opaque_hit > 500, "auto-synthesized Hit state must render solid clickable area");

    // 4. Render with isolate_child_path ("heroPanel/badge")
    let mut req_iso = RenderRequest::new(RenderTarget::Stage {
        movie: "scene".into(),
        frame: 1,
    });
    req_iso.isolate_child_path = Some("heroPanel/badge".to_owned());
    let out_iso = renderer.render(&ws, &req_iso).unwrap();
    let (iw, ih, iso_rgba) = decode_png_verify(&out_iso.png_bytes);
    assert!(iw < 100 && ih < 100, "isolated badge should auto-fit tightly ({iw}x{ih})");
    assert_eq!(out_iso.child_boxes.len(), 1);
    assert_eq!(out_iso.child_boxes[0].instance_name.as_deref(), Some("badge"));
    assert!(iso_rgba.chunks_exact(4).any(|p| p[0] > 200 && p[3] == 255));
}

#[test]
fn redteam_gradient_16384_box_font3_layout_clip_range_bevel_and_cropped_overlay() {
    use afdec_swf::tag::{FontLayout, KerningRecord};
    use afdec_vg::VgStroke;

    // 1. Commercial Flash `[-16384, +16384]` twips (`[-819.2, +819.2]` px) exact vertical gradient matrix:
    //    From commercial `UI.swf` Shape #1609: 12x12 px box (0..240 twips), center (6, 6) px = (120, 120) twips,
    //    a = 0, b = -6.0 / 819.2 = -0.00732421875, c = +0.00732421875, d = 0 -> start(-819.2,0) maps to y=12 (bottom=Red),
    //    end(+819.2,0) maps to y=0 (top=Blue)!
    let flash_grad_mat = Matrix2D {
        a: Fixed16::ZERO,
        b: Fixed16::from_f64_clamped(-6.0 / 819.2),
        c: Fixed16::from_f64_clamped(6.0 / 819.2),
        d: Fixed16::ZERO,
        tx: Twips(120),
        ty: Twips(120),
    };
    let grad_box_spec = VgShapeSpec {
        layers: vec![VgLayer {
            fill: Some(VgFill::LinearGradient {
                matrix: flash_grad_mat,
                spread: SpreadMode::Pad,
                linear_rgb: false,
                stops: vec![
                    GradientStop {
                        offset: 0.0,
                        color: RgbaHex(Rgba::new(255, 0, 0, 255)), // y = 12 (bottom)
                    },
                    GradientStop {
                        offset: 1.0,
                        color: RgbaHex(Rgba::new(0, 0, 255, 255)), // y = 0 (top)
                    },
                ],
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 0.0,
                y: 0.0,
                w: 12.0,
                h: 12.0,
                rx: 0.0,
                ry: 0.0,
            }],
        }],
        ..Default::default()
    };
    let grad_shape =
        emit_shape_spec(CharacterId(1), &grad_box_spec, &ShapeEmitOptions::default()).unwrap();

    // 2. DefineFont2 (1024 EM) vs DefineFont3 (20480 EM = 20x!) WITH FontLayout (advance, ascent, descent, leading, kerning)
    //    used by DefineEditText (`use_outlines = true`)!
    let g2 = make_square_glyph_shape(700);
    let font2 = DefineFont2Tag {
        is_v3: false,
        id: CharacterId(2),
        flags: 0x84, // HasLayout | WideCodes
        language_code: 0,
        font_name_bytes: b"LayoutV2".to_vec(),
        num_glyphs: 1,
        has_empty_code_table_offset: false,
        offset_table: vec![4],
        code_table_offset: (4 + g2.len()) as u32,
        glyph_shapes_data: PayloadSlice::from_owned(g2),
        code_table: vec![b'X' as u16],
        layout: Some(FontLayout {
            ascent: 800,
            descent: 224,
            leading: 100,
            advance_table: vec![750],
            bounds_table: vec![Rect::new(Twips(0), Twips(700), Twips(-700), Twips(0))],
            kerning_table: vec![KerningRecord {
                code1: b'X' as u16,
                code2: b'X' as u16,
                adjustment: -50,
            }],
        }),
    };

    let g3 = make_square_glyph_shape(14000); // 700 * 20
    let font3 = DefineFont2Tag {
        is_v3: true,
        id: CharacterId(3),
        flags: 0x8C, // HasLayout | WideOffsets | WideCodes
        language_code: 0,
        font_name_bytes: b"LayoutV3".to_vec(),
        num_glyphs: 1,
        has_empty_code_table_offset: false,
        offset_table: vec![8],
        code_table_offset: (8 + g3.len()) as u32,
        glyph_shapes_data: PayloadSlice::from_owned(g3),
        code_table: vec![b'X' as u16],
        layout: Some(FontLayout {
            ascent: 16000,          // 800 * 20
            descent: 4480,          // 224 * 20
            leading: 2000,          // 100 * 20
            advance_table: vec![15000], // 750 * 20
            bounds_table: vec![Rect::new(Twips(0), Twips(14000), Twips(-14000), Twips(0))],
            kerning_table: vec![KerningRecord {
                code1: b'X' as u16,
                code2: b'X' as u16,
                adjustment: -1000, // -50 * 20
            }],
        }),
    };

    let make_outlined_edit = |id: u16, fid: u16| {
        TypedTag::DefineEditText(DefineEditTextTag {
            id: CharacterId(id),
            bounds: Rect::new(Twips(0), Twips(1600), Twips(0), Twips(800)),
            word_wrap: false,
            multiline: false,
            password: false,
            read_only: true,
            auto_size: false,
            no_select: true,
            border: false,
            was_static: false,
            html: false,
            use_outlines: true,
            font_id: Some(CharacterId(fid)),
            font_class: None,
            font_height: Some(400), // 20px
            text_color: Some(Rgba::new(255, 255, 255, 255)),
            max_length: None,
            layout: None,
            variable_name: SwfString::empty(),
            initial_text: Some(SwfString::from_utf8("XX")),
        })
    };

    // 3. Mixed scaling + non-scaling strokes inside one DefineShape4
    let mut non_scaling_stroke = VgStroke::solid(2.0, RgbaHex(Rgba::new(0, 255, 0, 255)));
    non_scaling_stroke.no_hscale = true;
    non_scaling_stroke.no_vscale = true;
    let mixed_stroke_spec = VgShapeSpec {
        uses_non_scaling_strokes: true,
        layers: vec![
            VgLayer {
                fill: None,
                stroke: Some(VgStroke::solid(4.0, RgbaHex(Rgba::new(255, 0, 0, 255)))), // SHOULD scale!
                primitives: vec![VgPrimitive::Path {
                    d: "M 10 10 L 50 10".into(),
                }],
            },
            VgLayer {
                fill: None,
                stroke: Some(non_scaling_stroke), // MUST stay ~2px even at 3x scale!
                primitives: vec![VgPrimitive::Path {
                    d: "M 10 30 L 50 30".into(),
                }],
            },
        ],
        ..Default::default()
    };
    let mixed_stroke_shape =
        emit_shape_spec(CharacterId(6), &mixed_stroke_spec, &ShapeEmitOptions::default()).unwrap();

    // 4. Sprite 7: tests clip_depth range (mask@1 clip_depth=2 clips depth 2, UNMASKS depth 3,
    //    and depth 4 with Bevel filter + off-screen sibling@5 for cropped debug_overlay culling!)
    let mask_rect_spec = VgShapeSpec {
        layers: vec![VgLayer {
            fill: Some(VgFill::Solid {
                color: RgbaHex(Rgba::OPAQUE_WHITE),
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 10.0,
                y: 10.0,
                w: 30.0,
                h: 30.0,
                rx: 0.0,
                ry: 0.0,
            }],
        }],
        ..Default::default()
    };
    let mask_rect =
        emit_shape_spec(CharacterId(8), &mask_rect_spec, &ShapeEmitOptions::default()).unwrap();

    let wide_bar_spec = VgShapeSpec {
        layers: vec![VgLayer {
            fill: Some(VgFill::Solid {
                color: RgbaHex(Rgba::new(20, 220, 60, 255)),
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 0.0,
                y: 15.0,
                w: 100.0,
                h: 20.0,
                rx: 0.0,
                ry: 0.0,
            }],
        }],
        ..Default::default()
    };
    let wide_bar =
        emit_shape_spec(CharacterId(9), &wide_bar_spec, &ShapeEmitOptions::default()).unwrap();

    let bevel = SwfFilter::Bevel {
        shadow_color: Rgba::new(10, 10, 10, 255),
        highlight_color: Rgba::new(255, 255, 255, 255),
        blur_x: Fixed16::from_f64_clamped(3.0),
        blur_y: Fixed16::from_f64_clamped(3.0),
        angle: Fixed16::from_f64_clamped(0.785),
        distance: Fixed16::from_f64_clamped(3.0),
        strength: Fixed8::from_f32_clamped(2.0),
        flags: 0x31, // composite_source | on_top | 1 pass
    };

    let sprite7 = DefineSpriteTag {
        id: CharacterId(7),
        frame_count: 1,
        sub_tags: vec![
            TagSlot::new_parsed(
                TagSlotId(1),
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 1,
                    character_id: Some(CharacterId(8)),
                    matrix: Some(Matrix2D::IDENTITY),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("mask1")),
                    clip_depth: Some(2),
                    clip_actions: None,
                }),
            ),
            // Depth 2: clipped to x=[10..40]
            TagSlot::new_parsed(
                TagSlotId(2),
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 2,
                    character_id: Some(CharacterId(9)),
                    matrix: Some(Matrix2D::IDENTITY),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("clipped2")),
                    clip_depth: None,
                    clip_actions: None,
                }),
            ),
            // Depth 3 (> clip_depth=2!): MUST automatically escape mask and render at x=80!
            TagSlot::new_parsed(
                TagSlotId(3),
                TypedTag::PlaceObject3(PlaceObject3Tag {
                    is_move: false,
                    depth: 3,
                    has_image: false,
                    has_class_name_flag: false,
                    reserved_flags2_hi: 0,
                    class_name: None,
                    character_id: Some(CharacterId(9)),
                    matrix: Some(mat_translate(0.0, 40.0)),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("unmasked3")),
                    clip_depth: None,
                    surface_filter_list: Some(vec![bevel]),
                    blend_mode: None,
                    bitmap_cache: None,
                    visible: None,
                    background_color: None,
                    clip_actions: None,
                }),
            ),
            // Depth 4: far off-screen child at (300, 300) to verify cropped debug_overlay culling
            TagSlot::new_parsed(
                TagSlotId(4),
                TypedTag::PlaceObject2(PlaceObject2Tag {
                    is_move: false,
                    depth: 4,
                    character_id: Some(CharacterId(8)),
                    matrix: Some(mat_translate(300.0, 300.0)),
                    color_transform: None,
                    ratio: None,
                    name: Some(SwfString::from_utf8("farOffscreen")),
                    clip_depth: None,
                    clip_actions: None,
                }),
            ),
            TagSlot::new_parsed(TagSlotId(5), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(6), TypedTag::End),
        ],
        sub_tags_dirty: true,
        trailing_bytes: None,
    };

    let swf = build_swf_bytes(
        200,
        200,
        vec![
            TypedTag::DefineShape(grad_shape.tag),
            TypedTag::DefineFont2(font2),
            TypedTag::DefineFont2(font3),
            make_outlined_edit(4, 2),
            make_outlined_edit(5, 3),
            TypedTag::DefineShape(mixed_stroke_shape.tag),
            TypedTag::DefineShape(mask_rect.tag),
            TypedTag::DefineShape(wide_bar.tag),
            TypedTag::DefineSprite(sprite7),
            TypedTag::ShowFrame,
        ],
    );

    let ws = WorkspaceGraph::from_swf_bytes("rt", &swf).unwrap();
    let mut renderer = HeadlessRenderer::new();

    // Check 1: 16384-twip gradient box top (Blue) vs bottom (Red)
    let mut req_g = RenderRequest::new(RenderTarget::Symbol {
        uri: SymbolUri {
            movie: "rt".into(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(1))),
        },
        frame: 1,
    });
    req_g.region_px = Some(RectPx::new(0.0, 0.0, 12.0, 12.0));
    let out_g = renderer.render(&ws, &req_g).unwrap();
    let top_px = pixel_at(&out_g.rgba_pixels, 12, 6, 1);
    let bot_px = pixel_at(&out_g.rgba_pixels, 12, 6, 10);
    assert!(top_px[2] > 200 && top_px[0] < 60, "top of 12x12 gradient must be Blue, got {top_px:?}");
    assert!(bot_px[0] > 200 && bot_px[2] < 60, "bottom of 12x12 gradient must be Red, got {bot_px:?}");

    // Check 2: DefineFont2 (1024 EM) vs DefineFont3 (20480 EM) FontLayout in DefineEditText
    let uri_et2 = SymbolUri {
        movie: "rt".into(),
        target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(4))),
    };
    let uri_et3 = SymbolUri {
        movie: "rt".into(),
        target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(5))),
    };
    let mb2 = renderer
        .measure_bounds(&ws, &MeasureBoundsRequest { uri: uri_et2.clone(), frame: Some(1), override_text: None })
        .unwrap();
    let mb3 = renderer
        .measure_bounds(&ws, &MeasureBoundsRequest { uri: uri_et3.clone(), frame: Some(1), override_text: None })
        .unwrap();
    assert!(
        (mb2.text_measured_width_px.unwrap() - mb3.text_measured_width_px.unwrap()).abs() < 0.05,
        "DefineFont2 and DefineFont3 FontLayout advance+kerning must match within 0.05px: {mb2:?} vs {mb3:?}"
    );
    let out_et2 = renderer.render(&ws, &RenderRequest::new(RenderTarget::Symbol { uri: uri_et2, frame: 1 })).unwrap();
    let out_et3 = renderer.render(&ws, &RenderRequest::new(RenderTarget::Symbol { uri: uri_et3, frame: 1 })).unwrap();
    assert_eq!(out_et2.rgba_pixels, out_et3.rgba_pixels, "DefineFont3 EditText outline pixels must match DefineFont2");

    // Check 3: Mixed scaling + non-scaling strokes at scale = 3.0
    let mut req_st = RenderRequest::new(RenderTarget::Symbol {
        uri: SymbolUri {
            movie: "rt".into(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(6))),
        },
        frame: 1,
    });
    req_st.region_px = Some(RectPx::new(0.0, 0.0, 60.0, 45.0));
    req_st.scale = 3.0;
    let out_st = renderer.render(&ws, &req_st).unwrap();
    // Scaling 4px stroke at y=10 -> at 3x scale centered around y=30, spans ~12px (y=25..35 opaque red!)
    assert_eq!(pixel_at(&out_st.rgba_pixels, out_st.width_px, 90, 26)[0], 255);
    // Non-scaling 2px stroke at y=30 -> at 3x scale centered around y=90, stays ~2px wide (y=86 must be transparent!)
    assert_eq!(pixel_at(&out_st.rgba_pixels, out_st.width_px, 90, 90)[1], 255);
    assert_eq!(pixel_at(&out_st.rgba_pixels, out_st.width_px, 90, 86)[3], 0);

    // Check 4: clip_depth range [2..=2] clips depth 2, unmasks depth 3, intersects child_boxes,
    //          and culls farOffscreen label under cropped region_px + scale = 2.0!
    let mut req_sp = RenderRequest::new(RenderTarget::Symbol {
        uri: SymbolUri {
            movie: "rt".into(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(CharacterId(7))),
        },
        frame: 1,
    });
    req_sp.region_px = Some(RectPx::new(0.0, 0.0, 110.0, 90.0));
    req_sp.scale = 2.0;
    let out_sp_clean = renderer.render(&ws, &req_sp).unwrap();
    // Depth 2 at x=80, y=25 (image: 160, 50) is OUTSIDE mask x=[10..40] -> transparent!
    assert_eq!(pixel_at(&out_sp_clean.rgba_pixels, out_sp_clean.width_px, 160, 50)[3], 0);
    // Depth 2 at x=25, y=25 (image: 50, 50) is INSIDE mask -> opaque green!
    assert_eq!(pixel_at(&out_sp_clean.rgba_pixels, out_sp_clean.width_px, 50, 50)[3], 255);
    // Depth 3 (> clip_depth=2) at x=80, y=65 (image: 160, 130) ESCAPED mask -> opaque!
    assert_eq!(pixel_at(&out_sp_clean.rgba_pixels, out_sp_clean.width_px, 160, 130)[3], 255);

    // Clipped child_boxes[0] world bounds must be intersected with mask [10..40, 10..40]!
    let cb_clipped = &out_sp_clean.child_boxes[0];
    assert_eq!(cb_clipped.clipped_by_depth, Some(2));
    assert!((cb_clipped.bounds_world_px.x - 10.0).abs() < 0.5);
    assert!((cb_clipped.bounds_world_px.w - 30.0).abs() < 0.5);
    assert!((cb_clipped.bounds_image_px.x - 20.0).abs() < 1.0);
    assert!((cb_clipped.bounds_image_px.w - 60.0).abs() < 1.0);

    // Enable debug_overlay on the cropped 110x90 @ 2.0x render: top-left pixel (2, 2) must stay
    // transparent (proving farOffscreen at (300,300) did NOT clamp its label onto (1,1)!)
    req_sp.debug_overlay = Some(DebugOverlayOptions {
        show_bounds: true,
        show_labels: true,
        show_origin_crosshair: false,
        grid_step_px: None,
    });
    let out_sp_ov = renderer.render(&ws, &req_sp).unwrap();
    assert_eq!(
        pixel_at(&out_sp_ov.rgba_pixels, out_sp_ov.width_px, 2, 2)[3],
        0,
        "off-viewport child label must be culled, not clamped onto top-left corner"
    );
}

// Keep unused imports clean
#[allow(dead_code)]
const _EXTRA_IMPORTS: Option<(SwfGradientStop, SwfInterpolationMode, SwfSpreadMode)> = None;
