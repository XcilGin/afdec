//! End-to-end integration test suite for `afdec_graph::impact` (P1-2 & P2-1 Analysis Core):
//! Cross-code, scene/UI grid regularity, 9-slice background coupling, asset tracking, and
//! multi-SWF impact boundary & breakage risk analysis across AVM2 (AS3) and AVM1 (AS2).

use afdec_avm1::{compile_as2_program, parse_as2_program, CompileOptions as Avm1CompileOptions};
use afdec_avm2::codec::{emit_abc, AbcEmitOptions};
use afdec_avm2::compile::{compile_unit_with_options, Avm2CompileOptions};
use afdec_avm2::{AbcFileSnapshot, ClassHierarchyProvider};
use afdec_core::{
    AbcId, AfdecUri, CharacterId, Matrix2D, MovieId, Rect, RectPx, Rgba, RgbaHex, SymbolUri,
    TagSlotId, Twips,
};
use afdec_graph::{
    analyze_impact, ApplicationDomainIndex, CrossSwfRiskKind, ImpactQuery, ImpactRole,
    MovieSnapshot, SymbolKind, VmKind, WorkspaceGraph,
};
use afdec_swf::tag::{
    AssetExport, DefineBinaryDataTag, DefineBitsLosslessTag, DefineSpriteTag, DoAbc2Tag,
    ExportAssetsTag, FileAttributesTag, ImportAssetsTag, PlaceObject2Tag, SymbolClassTag,
};
use afdec_swf::{
    compress_zlib_payload, emit_swf, tag_code, CharacterIdAllocator, Compression, EmitOptions,
    PayloadSlice, RawSwfBuffer, SwfContainer, SwfHeader, SwfString, TagSlot, TypedTag,
};
use afdec_vg::{
    emit_edit_text_spec, emit_shape_spec, CoordUnit, ShapeEmitOptions, TextAlign, VgEditTextSpec,
    VgFill, VgLayer, VgPrimitive, VgShapeSpec, VgStroke,
};

fn build_swf_bytes(version: u8, as3: bool, mut tags: Vec<TagSlot>) -> Vec<u8> {
    let mut full_tags = Vec::with_capacity(tags.len() + 3);
    full_tags.push(TagSlot::new_parsed(
        TagSlotId(1),
        TypedTag::FileAttributes(FileAttributesTag {
            action_script_3: as3,
            use_network: true,
            ..Default::default()
        }),
    ));
    full_tags.append(&mut tags);
    if !full_tags.iter().any(|t| t.code == tag_code::SHOW_FRAME) {
        full_tags.push(TagSlot::new_parsed(TagSlotId(9000), TypedTag::ShowFrame));
    }
    if !full_tags.iter().any(|t| t.code == tag_code::END) {
        full_tags.push(TagSlot::new_parsed(TagSlotId(9001), TypedTag::End));
    }
    for (idx, slot) in full_tags.iter_mut().enumerate() {
        slot.slot_id = TagSlotId((idx + 1) as u32);
    }

    let mut alloc = CharacterIdAllocator::new();
    for slot in &full_tags {
        for cid in slot.defined_ids() {
            alloc.mark_used(cid);
        }
    }
    let frame_count = full_tags
        .iter()
        .filter(|t| t.code == tag_code::SHOW_FRAME)
        .count()
        .max(1) as u16;

    let container = SwfContainer {
        header: SwfHeader {
            compression: Compression::Zlib,
            version,
            frame_size: Rect::new(Twips(0), Twips(16000), Twips(0), Twips(12000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 30 << 8,
            frame_count,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: full_tags,
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: alloc,
    };
    emit_swf(&container, &EmitOptions::default())
        .expect("emit synthetic SWF")
        .0
}

fn compile_abc_tag(
    name: &str,
    movie_alias: &str,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    sources: &[&str],
) -> DoAbc2Tag {
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(1), name);
    for src in sources {
        compile_unit_with_options(
            &mut abc,
            src,
            hierarchy,
            movie_alias,
            Avm2CompileOptions {
                strict_domain: true,
            },
        )
        .expect("compile synthetic AS3 source");
    }
    let (abc_bytes, _) = emit_abc(&abc, &AbcEmitOptions::default()).expect("emit ABC");
    DoAbc2Tag {
        flags: 1,
        name: SwfString::from_utf8(name),
        abc_data: PayloadSlice::from_owned(abc_bytes),
    }
}

fn make_lossless_bitmap_tag(cid: CharacterId, width: u16, height: u16, rgba: [u8; 4]) -> TypedTag {
    let count = usize::from(width) * usize::from(height);
    let mut argb = Vec::with_capacity(count * 4);
    for _ in 0..count {
        // Premultiplied ARGB for DefineBitsLossless2 format 5
        argb.extend_from_slice(&[rgba[3], rgba[0], rgba[1], rgba[2]]);
    }
    let compressed = compress_zlib_payload(&argb, 6).expect("compress lossless bitmap");
    TypedTag::DefineBitsLossless(DefineBitsLosslessTag {
        has_alpha: true,
        id: cid,
        bitmap_format: 5,
        width,
        height,
        bitmap_color_table_size: None,
        zlib_bitmap_data: PayloadSlice::from_owned(compressed),
    })
}

fn make_rect_shape_tags(
    cid: CharacterId,
    w_px: f32,
    h_px: f32,
    fill_rgba: Rgba,
    stroke_rgba: Rgba,
    scaling_grid: Option<RectPx>,
    bitmap_fill_cid: Option<CharacterId>,
) -> Vec<TypedTag> {
    let mut layers = vec![VgLayer {
        fill: Some(VgFill::Solid {
            color: RgbaHex(fill_rgba),
        }),
        stroke: Some(VgStroke::solid(2.0, RgbaHex(stroke_rgba))),
        primitives: vec![VgPrimitive::Rect {
            x: 0.0,
            y: 0.0,
            w: w_px,
            h: h_px,
            rx: 4.0,
            ry: 4.0,
        }],
    }];
    if let Some(bmp_id) = bitmap_fill_cid {
        layers.push(VgLayer {
            fill: Some(VgFill::Bitmap {
                bitmap_char_id: bmp_id,
                matrix: Matrix2D::IDENTITY,
                repeat: false,
                smoothed: true,
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 4.0,
                y: 4.0,
                w: 16.0,
                h: 16.0,
                rx: 0.0,
                ry: 0.0,
            }],
        });
    }
    let spec = VgShapeSpec {
        coordinate_unit: CoordUnit::Px,
        scaling_grid,
        uses_non_scaling_strokes: false,
        uses_fill_winding: false,
        layers,
    };
    let emitted = emit_shape_spec(
        cid,
        &spec,
        &ShapeEmitOptions {
            planar_weld: false,
            swf_version: 14,
            ..ShapeEmitOptions::default()
        },
    )
    .expect("emit shape spec");
    let mut out = vec![TypedTag::DefineShape(emitted.tag)];
    if let Some(sg) = emitted.scaling_grid {
        out.push(TypedTag::DefineScalingGrid(sg));
    }
    out
}

fn place_child_tag(
    depth: u16,
    cid: CharacterId,
    x_px: f64,
    y_px: f64,
    name: Option<&str>,
) -> TagSlot {
    TagSlot::new_parsed(
        TagSlotId(depth as u32),
        TypedTag::PlaceObject2(PlaceObject2Tag {
            is_move: false,
            depth,
            character_id: Some(cid),
            matrix: Some(Matrix2D {
                tx: Twips::from_px_f64(x_px),
                ty: Twips::from_px_f64(y_px),
                ..Matrix2D::IDENTITY
            }),
            color_transform: None,
            ratio: None,
            name: name.map(SwfString::from_utf8),
            clip_depth: None,
            clip_actions: None,
        }),
    )
}

/// Builds the synthetic 2-SWF backpack game workspace (`core_game.swf` + `ui_bag.swf`):
/// - `core_game.swf`:
///   - `game.Inventory` with `MAX_SLOTS = 30`, `new Array(MAX_SLOTS)`, `isFull()` (`>= MAX_SLOTS`),
///     `findEmptySlot()` (`for (var i = 0; i < MAX_SLOTS; ...)`), `addItem()` (`>= 30`), and
///     `saveBag()` (`SharedObject.getLocal` + `ByteArray.writeInt`).
///   - `game.VipInventory extends Inventory` overriding `addItem` (polymorphic contract risk).
///   - `game.GameRoot` calling `Inventory` methods and dynamically loading `"ui_bag.swf"`.
///   - Exported `"SlotCellSkin"` shape + lossless icon bitmap.
/// - `ui_bag.swf`:
///   - Imports `"SlotCellSkin"` from `"core_game.swf"` via `ImportAssets2`.
///   - `BagPanel` `DefineSprite` bound to `ui.BagPanel` containing:
///     - `BagBg` 320x280 9-slice `DefineShape` + `DefineScalingGrid` `(16, 16, 288, 248)` enclosing the grid
///     - 30 placed `SlotCell` child tracks (`slot_0`..`slot_29`) in a 6x5 uniform 48x48px grid
///     - `CapLabel` `DefineEditText` bound to variable `"bagSlotCapText"`
///     - Header badge bitmap + binary layout asset
///   - `ui.BagPanel#syncWithInventory(inv:Inventory)` calling `Inventory` across SWF `ApplicationDomain`.
fn build_multi_swf_backpack_workspace() -> WorkspaceGraph {
    let core_inventory_src = r#"
        package game {
            import flash.net.SharedObject;
            import flash.utils.ByteArray;

            public class Inventory {
                public static const MAX_SLOTS:int = 30;
                public var slots:Array;
                public var usedCount:int = 0;

                public function Inventory() {
                    this.slots = new Array(MAX_SLOTS);
                }

                public function isFull():Boolean {
                    if (this.usedCount >= MAX_SLOTS) {
                        return true;
                    }
                    return false;
                }

                public function findEmptySlot():int {
                    for (var i:int = 0; i < MAX_SLOTS; i = i + 1) {
                        if (this.slots[i] == null) {
                            return i;
                        }
                    }
                    return -1;
                }

                public function addItem(itemId:int):Boolean {
                    if (this.usedCount >= 30) {
                        return false;
                    }
                    var idx:int = this.findEmptySlot();
                    if (idx < 0) {
                        return false;
                    }
                    this.slots[idx] = itemId;
                    this.usedCount = this.usedCount + 1;
                    return true;
                }

                public function saveBag():void {
                    var so:SharedObject = SharedObject.getLocal("player_bag_v1");
                    var buf:ByteArray = new ByteArray();
                    buf.writeInt(MAX_SLOTS);
                    for (var i:int = 0; i < this.slots.length; i = i + 1) {
                        buf.writeInt(int(this.slots[i]));
                    }
                    so.data.bagBytes = buf;
                    so.flush();
                }
            }
        }
    "#;

    let core_vip_src = r#"
        package game {
            public class VipInventory extends Inventory {
                public function VipInventory() {
                    super();
                }

                override public function addItem(itemId:int):Boolean {
                    return super.addItem(itemId);
                }
            }
        }
    "#;

    let core_root_src = r#"
        package game {
            import flash.display.Loader;
            import flash.display.Sprite;
            import flash.net.URLRequest;

            public class GameRoot extends Sprite {
                public var bag:Inventory;

                public function GameRoot() {
                    super();
                    this.bag = new Inventory();
                }

                public function openBagPanel():void {
                    var loader:Loader = new Loader();
                    loader.load(new URLRequest("ui_bag.swf"));
                }

                public function lootDrop(itemId:int):Boolean {
                    if (this.bag.isFull()) {
                        return false;
                    }
                    var ok:Boolean = this.bag.addItem(itemId);
                    if (ok) {
                        this.bag.saveBag();
                    }
                    return ok;
                }
            }
        }
    "#;

    let mut core_tags: Vec<TagSlot> = Vec::new();
    // CharacterId(1): 16x16 slot icon lossless bitmap
    core_tags.push(TagSlot::new_parsed(
        TagSlotId(10),
        make_lossless_bitmap_tag(CharacterId(1), 16, 16, [0x40, 0x90, 0xE0, 0xFF]),
    ));
    // CharacterId(2): 44x44 SlotCellSkin vector shape referencing bitmap CharacterId(1)
    for t in make_rect_shape_tags(
        CharacterId(2),
        44.0,
        44.0,
        Rgba::new(0x2A, 0x30, 0x3C, 0xFF),
        Rgba::new(0x70, 0x80, 0x98, 0xFF),
        None,
        Some(CharacterId(1)),
    ) {
        core_tags.push(TagSlot::new_parsed(TagSlotId(11), t));
    }
    // ExportAssets: CharacterId(2) -> "SlotCellSkin"
    core_tags.push(TagSlot::new_parsed(
        TagSlotId(12),
        TypedTag::ExportAssets(ExportAssetsTag {
            exports: vec![AssetExport {
                id: CharacterId(2),
                name: SwfString::from_utf8("SlotCellSkin"),
            }],
        }),
    ));
    let core_abc = compile_abc_tag(
        "core_frame1",
        "core_game",
        None,
        &[core_inventory_src, core_vip_src, core_root_src],
    );
    core_tags.push(TagSlot::new_parsed(TagSlotId(13), TypedTag::DoAbc2(core_abc)));
    core_tags.push(TagSlot::new_parsed(
        TagSlotId(14),
        TypedTag::SymbolClass(SymbolClassTag {
            symbols: vec![AssetExport {
                id: CharacterId::STAGE,
                name: SwfString::from_utf8("game.GameRoot"),
            }],
        }),
    ));
    core_tags.push(TagSlot::new_parsed(TagSlotId(15), TypedTag::ShowFrame));
    core_tags.push(TagSlot::new_parsed(TagSlotId(16), TypedTag::End));

    let core_bytes = build_swf_bytes(14, true, core_tags);
    let core_snap = MovieSnapshot::from_swf_bytes(
        MovieId(0),
        "core_game".to_owned(),
        Some("core_game.swf".to_owned()),
        &core_bytes,
    )
    .expect("parse core_game.swf");

    let mut shared_domain = ApplicationDomainIndex::new();
    shared_domain.add_movie_abcs(MovieId(0), &core_snap.abcs);

    // Build `ui_bag.swf`
    let ui_slot_src = r#"
        package ui {
            import flash.display.Sprite;
            public class SlotCell extends Sprite {
                public function SlotCell() {
                    super();
                }
            }
        }
    "#;

    let ui_panel_src = r#"
        package ui {
            import flash.display.Sprite;
            import game.Inventory;

            public dynamic class BagPanel extends Sprite {
                public var bagSlotCapText:String = "30";

                public function BagPanel() {
                    super();
                }

                public function syncWithInventory(inv:Inventory):void {
                    this.bagSlotCapText = String(Inventory.MAX_SLOTS);
                    if (inv.isFull()) {
                        this.alpha = 0.9;
                    }
                    for (var i:int = 0; i < Inventory.MAX_SLOTS; i = i + 1) {
                        if (i >= 30) {
                            break;
                        }
                    }
                    inv.addItem(1001);
                }
            }
        }
    "#;

    let ui_root_src = r#"
        package ui {
            import flash.display.Sprite;
            public dynamic class BagUiRoot extends Sprite {
                public function BagUiRoot() {
                    super();
                }
            }
        }
    "#;

    let mut ui_tags: Vec<TagSlot> = Vec::new();
    // CharacterId(1): ImportAssets2("core_game.swf" -> "SlotCellSkin")
    ui_tags.push(TagSlot::new_parsed(
        TagSlotId(10),
        TypedTag::ImportAssets(ImportAssetsTag {
            is_v2: true,
            url: SwfString::from_utf8("core_game.swf"),
            v2_reserved: Some((1, 0)),
            imports: vec![AssetExport {
                id: CharacterId(1),
                name: SwfString::from_utf8("SlotCellSkin"),
            }],
        }),
    ));
    // CharacterId(2): Header badge lossless bitmap
    ui_tags.push(TagSlot::new_parsed(
        TagSlotId(11),
        make_lossless_bitmap_tag(CharacterId(2), 16, 16, [0xE8, 0xC0, 0x40, 0xFF]),
    ));
    // CharacterId(3): Binary layout metadata
    ui_tags.push(TagSlot::new_parsed(
        TagSlotId(12),
        TypedTag::DefineBinaryData(DefineBinaryDataTag {
            id: CharacterId(3),
            reserved: 0,
            data: PayloadSlice::from_owned(b"{\"cols\":6,\"rows\":5,\"slots\":30}".to_vec()),
        }),
    ));
    // CharacterId(4): 320x280 BagBg 9-slice background shape (encloses the 6x5 48px slot grid!)
    let nine_slice = RectPx {
        x: 16.0,
        y: 16.0,
        w: 288.0,
        h: 248.0,
    };
    for t in make_rect_shape_tags(
        CharacterId(4),
        320.0,
        280.0,
        Rgba::new(0x18, 0x1C, 0x24, 0xF0),
        Rgba::new(0xC8, 0xA8, 0x58, 0xFF),
        Some(nine_slice),
        Some(CharacterId(2)),
    ) {
        ui_tags.push(TagSlot::new_parsed(TagSlotId(13), t));
    }
    // CharacterId(5): SlotCell DefineSprite placing imported SlotCellSkin (CharacterId(1))
    ui_tags.push(TagSlot::new_parsed(
        TagSlotId(14),
        TypedTag::DefineSprite(DefineSpriteTag {
            id: CharacterId(5),
            frame_count: 1,
            sub_tags: vec![
                place_child_tag(1, CharacterId(1), 0.0, 0.0, Some("skin")),
                TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
                TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
            ],
            sub_tags_dirty: true,
            trailing_bytes: None,
        }),
    ));
    // CharacterId(6): Dynamic text field bound to `bagSlotCapText`
    let edit_text_tag = emit_edit_text_spec(
        CharacterId(6),
        &VgEditTextSpec {
            bounds_px: RectPx {
                x: 0.0,
                y: 0.0,
                w: 120.0,
                h: 20.0,
            },
            font_ref: None,
            font_size_px: 14.0,
            color: Some(RgbaHex(Rgba::new(0xFF, 0xFF, 0xFF, 0xFF))),
            align: TextAlign::Right,
            initial_text: Some("0 / 30".to_owned()),
            variable_name: Some("bagSlotCapText".to_owned()),
            html: false,
            multiline: false,
            word_wrap: false,
            selectable: false,
            read_only: true,
            password: false,
            border: false,
            auto_size: false,
            use_outlines: false,
            max_length: None,
            leading_px: 0.0,
            indent_px: 0.0,
            left_margin_px: 0.0,
            right_margin_px: 0.0,
        },
    );
    ui_tags.push(TagSlot::new_parsed(
        TagSlotId(15),
        TypedTag::DefineEditText(edit_text_tag),
    ));

    // CharacterId(7): BagPanel DefineSprite with:
    //   depth 1 -> BagBg (9-slice shape CharacterId(4)) at (0, 0)
    //   depth 2 -> CapLabel (DefineEditText CharacterId(6)) at (180, 4)
    //   depths 10..=39 -> 30 SlotCell instances (6 cols x 5 rows, 48x48px pitch, origin (16, 24))
    let mut bag_sub_tags = Vec::with_capacity(34);
    bag_sub_tags.push(place_child_tag(1, CharacterId(4), 0.0, 0.0, Some("bg")));
    bag_sub_tags.push(place_child_tag(
        2,
        CharacterId(6),
        180.0,
        4.0,
        Some("capTxt"),
    ));
    for idx in 0..30usize {
        let col = idx % 6;
        let row = idx / 6;
        let x_px = 16.0 + (col as f64) * 48.0;
        let y_px = 24.0 + (row as f64) * 48.0;
        let inst_name = format!("slot_{idx}");
        bag_sub_tags.push(place_child_tag(
            (10 + idx) as u16,
            CharacterId(5),
            x_px,
            y_px,
            Some(&inst_name),
        ));
    }
    bag_sub_tags.push(TagSlot::new_parsed(TagSlotId(90), TypedTag::ShowFrame));
    bag_sub_tags.push(TagSlot::new_parsed(TagSlotId(91), TypedTag::End));

    ui_tags.push(TagSlot::new_parsed(
        TagSlotId(16),
        TypedTag::DefineSprite(DefineSpriteTag {
            id: CharacterId(7),
            frame_count: 1,
            sub_tags: bag_sub_tags,
            sub_tags_dirty: true,
            trailing_bytes: None,
        }),
    ));

    let ui_abc = compile_abc_tag(
        "ui_frame1",
        "ui_bag",
        Some(&shared_domain),
        &[ui_slot_src, ui_panel_src, ui_root_src],
    );
    ui_tags.push(TagSlot::new_parsed(TagSlotId(17), TypedTag::DoAbc2(ui_abc)));
    ui_tags.push(TagSlot::new_parsed(
        TagSlotId(18),
        TypedTag::SymbolClass(SymbolClassTag {
            symbols: vec![
                AssetExport {
                    id: CharacterId::STAGE,
                    name: SwfString::from_utf8("ui.BagUiRoot"),
                },
                AssetExport {
                    id: CharacterId(5),
                    name: SwfString::from_utf8("ui.SlotCell"),
                },
                AssetExport {
                    id: CharacterId(7),
                    name: SwfString::from_utf8("ui.BagPanel"),
                },
            ],
        }),
    ));
    ui_tags.push(place_child_tag(
        1,
        CharacterId(7),
        40.0,
        30.0,
        Some("bagPanel"),
    ));
    ui_tags.push(TagSlot::new_parsed(TagSlotId(20), TypedTag::ShowFrame));
    ui_tags.push(TagSlot::new_parsed(TagSlotId(21), TypedTag::End));

    let ui_bytes = build_swf_bytes(14, true, ui_tags);

    WorkspaceGraph::from_named_swf_bytes([
        ("core_game.swf", core_bytes.as_slice()),
        ("ui_bag.swf", ui_bytes.as_slice()),
    ])
    .expect("mount multi-SWF backpack game workspace")
}

#[test]
fn multi_swf_avm2_backpack_capacity_impact_slice_end_to_end() {
    let ws = build_multi_swf_backpack_workspace();

    // ------------------------------------------------------------------------
    // 1. Seed directly by `AfdecUri` (`swf://core_game/as3/game.Inventory#MAX_SLOTS`)
    //    AND verify full slice across all 6 code roles, UI 6x5 grid + 9-slice bg,
    //    leaf bitmap/vector assets, and cross-SWF impact boundary!
    // ------------------------------------------------------------------------
    let seed_uri: AfdecUri = "swf://core_game/as3/game.Inventory#MAX_SLOTS"
        .parse()
        .expect("valid seed URI");
    let query_from_uri = ImpactQuery::from_uri(seed_uri);
    let report = analyze_impact(&ws, &query_from_uri).expect("analyze_impact from URI");

    assert!(
        report.effective_numeric_clues.contains(&30),
        "inferred numeric clue 30 must be extracted from MAX_SLOTS const: {:?}",
        report.effective_numeric_clues
    );

    // Role 1: ConstantOrFieldDefinition
    let defs = report.hits_by_role(ImpactRole::ConstantOrFieldDefinition);
    assert!(
        defs.iter()
            .any(|h| h.uri.to_string() == "swf://core_game/as3/game.Inventory#MAX_SLOTS"),
        "expected MAX_SLOTS ConstantOrFieldDefinition, got {defs:#?}"
    );

    // Role 2: CollectionOrSlotAllocation (`new Array(MAX_SLOTS)`)
    let allocs = report.hits_by_role(ImpactRole::CollectionOrSlotAllocation);
    assert!(
        allocs.iter().any(|h| {
            h.uri.to_string() == "swf://core_game/as3/game.Inventory#constructor"
                && h.snippet.contains("Array")
        }),
        "expected Inventory constructor `new Array(MAX_SLOTS)` allocation, got {allocs:#?}"
    );

    // Role 3: BoundaryPredicate (`usedCount >= MAX_SLOTS` in `isFull` & `usedCount >= 30` in `addItem`)
    let preds = report.hits_by_role(ImpactRole::BoundaryPredicate);
    assert!(
        preds
            .iter()
            .any(|h| h.uri.to_string() == "swf://core_game/as3/game.Inventory#isFull"),
        "expected `isFull` BoundaryPredicate, got {preds:#?}"
    );
    assert!(
        preds
            .iter()
            .any(|h| h.uri.to_string() == "swf://core_game/as3/game.Inventory#addItem"),
        "expected `addItem` (`>= 30`) BoundaryPredicate, got {preds:#?}"
    );

    // Role 4: LoopIterationBound (`findEmptySlot`, `saveBag` via tracked `slots.length`, and cross-SWF `BagPanel#syncWithInventory`)
    let loops = report.hits_by_role(ImpactRole::LoopIterationBound);
    assert!(
        loops
            .iter()
            .any(|h| h.uri.to_string() == "swf://core_game/as3/game.Inventory#findEmptySlot"),
        "expected `findEmptySlot` LoopIterationBound, got {loops:#?}"
    );
    assert!(
        loops
            .iter()
            .any(|h| h.uri.to_string() == "swf://core_game/as3/game.Inventory#saveBag"),
        "expected `saveBag` tracked-collection LoopIterationBound, got {loops:#?}"
    );
    assert!(
        loops.iter().any(|h| {
            h.uri.to_string() == "swf://ui_bag/as3/ui.BagPanel#syncWithInventory" && h.cross_swf
        }),
        "expected cross-SWF `ui.BagPanel#syncWithInventory` LoopIterationBound, got {loops:#?}"
    );

    // Role 5: SerializationOrPersistence (`SharedObject.getLocal` & `ByteArray` in `saveBag`)
    let persist = report.hits_by_role(ImpactRole::SerializationOrPersistence);
    assert!(
        persist
            .iter()
            .any(|h| h.uri.to_string() == "swf://core_game/as3/game.Inventory#saveBag"),
        "expected `saveBag` SharedObject/ByteArray SerializationOrPersistence hit, got {persist:#?}"
    );

    // Role 6: CallersAndOverrides (upstream callers, cross-SWF callers, and `VipInventory#addItem` polymorphic override!)
    let callers = report.hits_by_role(ImpactRole::CallersAndOverrides);
    assert!(
        callers
            .iter()
            .any(|h| h.uri.to_string() == "swf://core_game/as3/game.GameRoot#lootDrop"),
        "expected `GameRoot#lootDrop` caller in CallersAndOverrides, got {callers:#?}"
    );
    assert!(
        callers.iter().any(|h| {
            h.uri.to_string() == "swf://core_game/as3/game.VipInventory#addItem"
                && h.polymorphic_contract_risk
        }),
        "expected `VipInventory#addItem` override with polymorphic_contract_risk=true, got {callers:#?}"
    );
    assert!(
        callers.iter().any(|h| {
            h.uri.to_string() == "swf://ui_bag/as3/ui.BagPanel#syncWithInventory"
                && h.cross_swf
                && h.polymorphic_contract_risk
        }),
        "expected cross-SWF `ui.BagPanel#syncWithInventory` caller with polymorphic_contract_risk=true, got {callers:#?}"
    );

    // Scene, UI 6x5 Slot Grid & 9-Slice ScalingGrid Background Coupling
    let bag_panel_slice = report
        .symbols
        .iter()
        .find(|s| s.card.bindings.as3_class.as_deref() == Some("ui.BagPanel"))
        .expect("BagPanel DefineSprite must be included in symbol slice");
    assert!(
        bag_panel_slice
            .bound_text_variables
            .contains(&"bagSlotCapText".to_owned()),
        "BagPanel slice must surface child dynamic text variable `bagSlotCapText`"
    );

    let grid = report
        .grid_layouts
        .iter()
        .find(|g| g.container_uri == SymbolUri::from_id("ui_bag", CharacterId(7)))
        .expect("BagPanel 6x5 repeated slot grid must be detected");
    assert_eq!(grid.instance_count, 30);
    assert_eq!(grid.cols, 6);
    assert_eq!(grid.rows, 5);
    assert_eq!(grid.col_spacing_px, Some(48.0));
    assert_eq!(grid.row_spacing_px, Some(48.0));
    assert!(grid.uniform_pitch);
    assert_eq!(
        grid.instance_name_pattern.as_deref(),
        Some("slot_{0..29}")
    );
    assert_eq!(grid.matches_capacity_clue, Some(30));

    let bg_coupling = grid
        .coupled_backgrounds
        .iter()
        .find(|b| b.character_id == CharacterId(4))
        .expect("9-slice BagBg shape must be coupled with the 6x5 slot grid");
    assert!(bg_coupling.has_nine_slice_grid);
    assert!(bg_coupling.encloses_grid);
    let sg_px = bg_coupling
        .scaling_grid_px
        .expect("9-slice scaling_grid_px must be reported");
    assert!((sg_px.x - 16.0).abs() < 0.1 && (sg_px.w - 288.0).abs() < 0.1);

    // Referenced Leaf Assets (Bitmaps & Shapes across both SWFs)
    assert!(
        report
            .assets
            .iter()
            .any(|a| a.movie == "ui_bag" && a.kind == SymbolKind::Bitmap),
        "ui_bag badge bitmap asset must be captured in report.assets: {:#?}",
        report.assets
    );
    assert!(
        report
            .assets
            .iter()
            .any(|a| a.movie == "core_game" && a.kind == SymbolKind::Bitmap),
        "core_game SlotCellSkin bitmap fill asset must be captured across ImportAssets: {:#?}",
        report.assets
    );

    // Cross-SWF Impact Boundary & Breakage Risks
    assert_eq!(
        report.cross_swf.affected_movies,
        vec!["core_game".to_owned(), "ui_bag".to_owned()]
    );
    assert!(
        report
            .cross_swf
            .links
            .iter()
            .any(|l| l.mechanism == "loads_external_swf"
                && l.from_movie == "core_game"
                && l.to_movie == "ui_bag"),
        "expected LoadsExternalSwf edge core_game -> ui_bag, got {:#?}",
        report.cross_swf.links
    );
    assert!(
        report
            .cross_swf
            .links
            .iter()
            .any(|l| l.mechanism == "import_assets"
                && l.from_movie == "ui_bag"
                && l.to_movie == "core_game"),
        "expected ImportAssets edge ui_bag -> core_game, got {:#?}",
        report.cross_swf.links
    );
    assert!(
        report
            .cross_swf
            .breakage_risks
            .iter()
            .any(|r| r.kind == CrossSwfRiskKind::ExportLinkageContract),
        "expected ExportLinkageContract breakage risk"
    );
    assert!(
        report
            .cross_swf
            .breakage_risks
            .iter()
            .any(|r| r.kind == CrossSwfRiskKind::CrossDomainMethodSignature),
        "expected CrossDomainMethodSignature breakage risk"
    );
    assert!(
        report
            .cross_swf
            .breakage_risks
            .iter()
            .any(|r| r.kind == CrossSwfRiskKind::DynamicSwfLoadCoupling),
        "expected DynamicSwfLoadCoupling breakage risk"
    );

    // ------------------------------------------------------------------------
    // 2. Seed purely from Intent Keywords + Capacity Constant Clue `30` (zero URI!)
    // ------------------------------------------------------------------------
    let intent_query = ImpactQuery::from_intent(["MAX_SLOTS", "bagSlotCapText", "slot"], [30]);
    let intent_report = analyze_impact(&ws, &intent_query).expect("analyze_impact from intent");
    for role in [
        ImpactRole::ConstantOrFieldDefinition,
        ImpactRole::CollectionOrSlotAllocation,
        ImpactRole::BoundaryPredicate,
        ImpactRole::LoopIterationBound,
        ImpactRole::SerializationOrPersistence,
        ImpactRole::CallersAndOverrides,
    ] {
        assert!(
            intent_report.has_role(role),
            "intent-seeded report missing role {role:?}"
        );
    }
    assert!(
        intent_report
            .grid_layouts
            .iter()
            .any(|g| g.instance_count == 30 && g.cols == 6 && g.rows == 5),
        "intent-seeded report must also discover the 6x5 30-slot BagPanel grid"
    );
    assert_eq!(
        intent_report.affected_movie_aliases(),
        &["core_game".to_owned(), "ui_bag".to_owned()]
    );
}

#[test]
fn avm1_as2_dual_vm_impact_slice_and_dynamic_text_binding() {
    let as2_src = r#"
        var MAX_BAG_SLOTS = 30;
        var bagItems = new Array(MAX_BAG_SLOTS);

        function isBagFull(count) {
            if (count >= MAX_BAG_SLOTS) {
                return true;
            }
            return false;
        }

        function initBagSlots() {
            for (var i = 0; i < MAX_BAG_SLOTS; i++) {
                bagItems[i] = 0;
            }
            bagCapLabel = MAX_BAG_SLOTS;
        }

        function saveBagToLocal() {
            var so = SharedObject.getLocal("legacy_bag_so");
            so.data.items = bagItems;
            so.flush();
        }
    "#;

    let prog = parse_as2_program(as2_src).expect("parse synthetic AS2 program");
    let target_uri = AfdecUri::as2(
        "legacy_bag",
        afdec_core::As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );
    let compiled = compile_as2_program(
        &prog,
        Avm1CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &target_uri,
    )
    .expect("compile synthetic AS2 program");

    let mut tags: Vec<TagSlot> = Vec::new();
    for t in make_rect_shape_tags(
        CharacterId(1),
        40.0,
        40.0,
        Rgba::new(0x30, 0x38, 0x44, 0xFF),
        Rgba::new(0x90, 0xA0, 0xB0, 0xFF),
        None,
        None,
    ) {
        tags.push(TagSlot::new_parsed(TagSlotId(10), t));
    }
    let edit_txt = emit_edit_text_spec(
        CharacterId(2),
        &VgEditTextSpec {
            bounds_px: RectPx {
                x: 0.0,
                y: 0.0,
                w: 100.0,
                h: 20.0,
            },
            font_ref: None,
            font_size_px: 12.0,
            color: Some(RgbaHex(Rgba::new(0xFF, 0xEE, 0xAA, 0xFF))),
            align: TextAlign::Left,
            initial_text: Some("30".to_owned()),
            variable_name: Some("bagCapLabel".to_owned()),
            html: false,
            multiline: false,
            word_wrap: false,
            selectable: false,
            read_only: true,
            password: false,
            border: false,
            auto_size: false,
            use_outlines: false,
            max_length: None,
            leading_px: 0.0,
            indent_px: 0.0,
            left_margin_px: 0.0,
            right_margin_px: 0.0,
        },
    );
    tags.push(TagSlot::new_parsed(
        TagSlotId(11),
        TypedTag::DefineEditText(edit_txt),
    ));

    // LegacyBagClip sprite placing 30 cell shapes (6x5) + `bagCapLabel` text field
    let mut sub_tags = Vec::with_capacity(33);
    sub_tags.push(place_child_tag(1, CharacterId(2), 4.0, 2.0, Some("capField")));
    for idx in 0..30usize {
        let col = idx % 6;
        let row = idx / 6;
        let name = format!("cell_{idx}");
        sub_tags.push(place_child_tag(
            (10 + idx) as u16,
            CharacterId(1),
            8.0 + (col as f64) * 44.0,
            26.0 + (row as f64) * 44.0,
            Some(&name),
        ));
    }
    sub_tags.push(TagSlot::new_parsed(TagSlotId(80), TypedTag::ShowFrame));
    sub_tags.push(TagSlot::new_parsed(TagSlotId(81), TypedTag::End));
    tags.push(TagSlot::new_parsed(
        TagSlotId(12),
        TypedTag::DefineSprite(DefineSpriteTag {
            id: CharacterId(3),
            frame_count: 1,
            sub_tags,
            sub_tags_dirty: true,
            trailing_bytes: None,
        }),
    ));
    tags.push(TagSlot::new_parsed(
        TagSlotId(13),
        TypedTag::ExportAssets(ExportAssetsTag {
            exports: vec![AssetExport {
                id: CharacterId(3),
                name: SwfString::from_utf8("LegacyBagClip"),
            }],
        }),
    ));
    tags.push(TagSlot::new_parsed(
        TagSlotId(14),
        TypedTag::DoAction(PayloadSlice::from_owned(compiled.bytes)),
    ));
    tags.push(place_child_tag(1, CharacterId(3), 20.0, 20.0, Some("bagMc")));
    tags.push(TagSlot::new_parsed(TagSlotId(16), TypedTag::ShowFrame));
    tags.push(TagSlot::new_parsed(TagSlotId(17), TypedTag::End));

    let swf_bytes = build_swf_bytes(8, false, tags);
    let ws = WorkspaceGraph::from_swf_bytes("legacy_bag", &swf_bytes).expect("mount AVM1 SWF");

    let report = analyze_impact(
        &ws,
        &ImpactQuery::from_intent(["MAX_BAG_SLOTS", "bagCapLabel"], [30]),
    )
    .expect("analyze AVM1 impact");

    assert!(report.code_hits.iter().all(|h| h.vm == VmKind::Avm1));
    assert!(report.has_role(ImpactRole::ConstantOrFieldDefinition));
    assert!(report.has_role(ImpactRole::CollectionOrSlotAllocation));
    assert!(report.has_role(ImpactRole::BoundaryPredicate));
    assert!(report.has_role(ImpactRole::LoopIterationBound));
    assert!(report.has_role(ImpactRole::SerializationOrPersistence));
    assert!(
        report
            .symbols
            .iter()
            .any(|s| s.card.bindings.as2_export_names.contains(&"LegacyBagClip".to_owned())),
        "LegacyBagClip container must be traced upward from `bagCapLabel` & 30-cell grid"
    );
    assert!(
        report
            .grid_layouts
            .iter()
            .any(|g| g.instance_count == 30 && g.cols == 6 && g.rows == 5),
        "30-cell 6x5 AS2 LegacyBagClip grid must be detected"
    );
}
