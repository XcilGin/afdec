//! Integration test verifying `afdec-graph` (`WorkspaceGraph` / `SymbolCard`) <-> `afdec-vg`
//! (`Afdec-VG` & SVG) read/write, scaling grid sync, and auto-hit `SimpleButton` creation.

use afdec_core::{CharacterId, Rect, RectPx, RgbaHex, SymbolUri, Twips};
use afdec_graph::{SymbolKind, VgFormat, WorkspaceGraph};
use afdec_swf::{
    emit_swf, Compression, EmitOptions, HeaderEncoding, RawSwfBuffer, SwfContainer, SwfHeader,
    TagSlot, TypedTag,
};
use afdec_vg::{
    CoordUnit, VgButtonChild, VgButtonSpec, VgFill, VgLayer, VgPrimitive, VgShapeSpec,
    VisualAssetSpec,
};

fn build_empty_swf_bytes() -> Vec<u8> {
    let container = SwfContainer {
        header: SwfHeader {
            compression: Compression::None,
            version: 10,
            frame_size: Rect::from_xywh(Twips::ZERO, Twips::ZERO, Twips(11000), Twips(8000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 24 << 8,
            frame_count: 1,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: vec![
            TagSlot::new_parsed(afdec_core::TagSlotId(0), TypedTag::ShowFrame),
            TagSlot::new_parsed(afdec_core::TagSlotId(1), TypedTag::End),
        ],
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: afdec_swf::CharacterIdAllocator::new(),
    };
    let _ = HeaderEncoding::Short;
    emit_swf(&container, &EmitOptions::default())
        .expect("emit blank swf")
        .0
}

#[test]
fn workspace_graph_vg_and_svg_read_write_with_symbol_card_and_auto_hit_button() {
    let raw = build_empty_swf_bytes();
    let mut ws = WorkspaceGraph::from_swf_bytes("main", &raw).expect("open blank swf");

    // 1. Write a new rounded-rect shape with 9-slice scaling grid via Afdec-VG
    let panel_spec = VgShapeSpec {
        coordinate_unit: CoordUnit::Px,
        scaling_grid: Some(RectPx::new(10.0, 10.0, 100.0, 30.0)),
        uses_non_scaling_strokes: false,
        uses_fill_winding: false,
        layers: vec![VgLayer {
            fill: Some(VgFill::Solid {
                color: RgbaHex::new(40, 120, 220, 255),
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 0.0,
                y: 0.0,
                w: 120.0,
                h: 50.0,
                rx: 8.0,
                ry: 8.0,
            }],
        }],
    };
    let panel_out = ws
        .write_vg("main", None, &VisualAssetSpec::Shape(panel_spec), false)
        .expect("write shape");
    assert_eq!(panel_out.character_id, CharacterId(1));

    // Verify SymbolCard seamlessly reflects bounds, scaling_grid, and VG editability
    let card = ws.symbol_card(&panel_out.uri).expect("symbol card");
    assert_eq!(card.kind, SymbolKind::Shape);
    assert!(card.is_visual_vg_editable());
    assert_eq!(
        card.scaling_grid_twips,
        Some(RectPx::new(10.0, 10.0, 100.0, 30.0).to_rect_twips())
    );

    // Read back as SVG and verify data-afdec-scaling-grid metadata preserved
    let svg_read = ws
        .read_vg_formatted(&panel_out.uri, VgFormat::Svg)
        .expect("read svg");
    let svg = svg_read.svg.expect("svg text");
    assert!(svg.contains("data-afdec-scaling-grid=\"10,10,100,30\""));

    // 2. Write a SimpleButton omitting `hit` state -> WorkspaceGraph auto-synthesizes hit shape BEFORE button
    let btn_spec = VgButtonSpec {
        track_as_menu: false,
        up: vec![VgButtonChild {
            depth: 1,
            character_id: panel_out.character_id,
            matrix: Default::default(),
            color_transform: Default::default(),
            filters: Vec::new(),
            blend_mode: Default::default(),
        }],
        over: Vec::new(),
        down: Vec::new(),
        hit: Vec::new(),
    };
    let btn_out = ws
        .write_vg("main", None, &VisualAssetSpec::SimpleButton(btn_spec), false)
        .expect("write auto-hit button");
    assert_eq!(btn_out.synthesized_helper_ids.len(), 1);
    let btn_card = ws.symbol_card(&btn_out.uri).expect("button card");
    assert_eq!(btn_card.kind, SymbolKind::Button);
    assert!(btn_card.is_visual_vg_editable());

    let btn_read = ws.read_card_vg(&btn_card).expect("read button back");
    if let VisualAssetSpec::SimpleButton(read_btn) = btn_read {
        assert_eq!(read_btn.up.len(), 1);
        assert_eq!(read_btn.hit.len(), 1, "hit state must be populated after auto-synthesis");
        assert_eq!(read_btn.hit[0].character_id, btn_out.synthesized_helper_ids[0]);
    } else {
        panic!("expected SimpleButton");
    }

    // 3. Emit final SWF and re-parse from bytes to verify 100% binary validity
    let movie = ws.movie_by_alias("main").unwrap();
    let (emitted_bytes, _) = emit_swf(&movie.container, &EmitOptions::default()).expect("emit swf");
    let reparsed = WorkspaceGraph::from_swf_bytes("main", &emitted_bytes).expect("reparse swf");
    let reparsed_btn = reparsed
        .read_vg(&SymbolUri::from_id("main", btn_out.character_id))
        .expect("read reparsed button");
    assert!(matches!(reparsed_btn, VisualAssetSpec::SimpleButton(_)));
}
