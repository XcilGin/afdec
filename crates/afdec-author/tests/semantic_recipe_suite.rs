//! End-to-end integration test suite for `afdec_author::recipe` (P2-1 & P2-2):
//! Compound Intent Change Extraction (`extract_recipe`), JSON Serialization Invariants,
//! Multi-Signal Cross-Version Relocation (`relocate_recipe` / `apply_recipe_to_graph`) across
//! shifted `CharacterId`s & shuffled ABC constant pools, Parameterized Intent Overrides,
//! Round-Trip Equivalence (`verify_roundtrip_equivalence`), and Ambiguity/Low-Confidence Rejection.

use afdec_author::{
    apply_recipe_to_graph, extract_recipe, relocate_recipe, AuthorError, RecipeApplyOptions,
    RecipeMetadata, RecipeStepOp, SemanticPatchRecipe, SemanticTargetAnchor,
    SEMANTIC_RECIPE_SCHEMA_VERSION,
};
use afdec_avm1::{
    compile_and_write_entry, compile_as2_program, parse_as2_program,
    CompileOptions as Avm1CompileOptions,
};
use afdec_avm2::codec::{emit_abc, write_abc_to_swf, AbcEmitOptions};
use afdec_avm2::compile::{
    compile_method_with_options, compile_unit_with_options, Avm2CompileOptions,
};
use afdec_avm2::lift::lift_class;
use afdec_avm2::pool::{NamespaceInfo, NamespaceKind};
use afdec_avm2::printer::print_compilation_unit;
use afdec_avm2::AbcFileSnapshot;
use afdec_core::{
    AbcId, AfdecUri, As2Target, CharacterId, Matrix2D, Rect, RectPx, Rgba, RgbaHex, SymbolUri,
    TagSlotId, Twips,
};
use afdec_graph::canonical::{
    verify_roundtrip_equivalence, verify_roundtrip_equivalence_with_options,
};
use afdec_graph::{
    analyze_impact, ConstantSelector, ConstantValue, ImpactQuery, MethodWrapMode,
    StructuralPatchOp, TrackKeyframe, WorkspaceGraph,
};
use afdec_swf::tag::{
    AssetExport, DefineBinaryDataTag, DefineBitsLosslessTag, DefineSpriteTag, DoAbc2Tag,
    DoInitActionTag, ExportAssetsTag, FileAttributesTag, PlaceObject2Tag, RemoveObject2Tag,
    SymbolClassTag,
};
use afdec_swf::{
    compress_zlib_payload, emit_swf, tag_code, CharacterIdAllocator, Compression, EmitOptions,
    PayloadSlice, RawSwfBuffer, SwfContainer, SwfHeader, SwfString, TagSlot, TypedTag,
};
use afdec_vg::{
    emit_edit_text_spec, emit_shape_spec, CoordUnit, ShapeEmitOptions, TextAlign, VgEditTextSpec,
    VgFill, VgLayer, VgPrimitive, VgShapeSpec, VgStroke, VisualAssetSpec,
};
use std::sync::Arc;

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

fn make_lossless_bitmap_tag(cid: CharacterId, width: u16, height: u16, rgba: [u8; 4]) -> TypedTag {
    let count = usize::from(width) * usize::from(height);
    let mut argb = Vec::with_capacity(count * 4);
    for _ in 0..count {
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

fn make_panel_shape_spec(
    w_px: f32,
    h_px: f32,
    fill_rgba: Rgba,
    stroke_rgba: Rgba,
    scaling_grid: Option<RectPx>,
    bitmap_fill_cid: Option<CharacterId>,
) -> VgShapeSpec {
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
                x: 6.0,
                y: 6.0,
                w: 16.0,
                h: 16.0,
                rx: 0.0,
                ry: 0.0,
            }],
        });
    }
    VgShapeSpec {
        coordinate_unit: CoordUnit::Px,
        scaling_grid,
        uses_non_scaling_strokes: false,
        uses_fill_winding: false,
        layers,
    }
}

fn emit_shape_tags(cid: CharacterId, spec: &VgShapeSpec) -> Vec<TypedTag> {
    let emitted = emit_shape_spec(
        cid,
        spec,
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

/// Constructs Game **v1.0** (`version_1_1_drift = false`) or Official Update **v1.1** (`version_1_1_drift = true`).
///
/// In **v1.1**:
/// 1. 12 brand-new official symbols (`CharacterId(1)..=CharacterId(12)`) are prepended at the start of
///    the SWF, shifting **every single original `CharacterId` by `+12`** (`1..=6` -> `13..=18`).
/// 2. The ABC `ConstantPool` is bloated and shuffled with 160 prepended strings, 160 ints, 40 doubles,
///    and 40 namespaces (crossing the 1-byte -> 2-byte `u30` LEB128 boundary and changing pool indices).
/// 3. Two new unrelated classes (`game.DailyQuest`, `ui.NoticePopup`) are compiled ahead of `game.Inventory`
///    (shifting `ClassIdx` and `MethodId`), AND `game.Inventory` itself gains a new official method
///    `public function sortSlots():int`.
fn build_backpack_game_workspace(version_1_1_drift: bool) -> WorkspaceGraph {
    let shift: u16 = if version_1_1_drift { 12 } else { 0 };
    let mut tags: Vec<TagSlot> = Vec::new();

    if version_1_1_drift {
        // Prepend 12 brand-new official v1.1 assets (`CharacterId(1)..=CharacterId(12)`):
        // - 1..=4: 4 distinct bitmaps
        for i in 1..=4u16 {
            tags.push(TagSlot::new_parsed(
                TagSlotId(i as u32),
                make_lossless_bitmap_tag(
                    CharacterId(i),
                    8 + i * 2,
                    8 + i * 2,
                    [(i * 40) as u8, 0x55, 0x99, 0xFF],
                ),
            ));
        }
        // - 5..=8: 4 distinct decorative shapes
        for i in 5..=8u16 {
            let spec = make_panel_shape_spec(
                20.0 + (i as f32) * 7.0,
                18.0 + (i as f32) * 5.0,
                Rgba::new((i * 25) as u8, 0x70, 0x40, 0xFF),
                Rgba::new(0x10, 0x10, 0x10, 0xFF),
                None,
                None,
            );
            for t in emit_shape_tags(CharacterId(i), &spec) {
                tags.push(TagSlot::new_parsed(TagSlotId(i as u32), t));
            }
        }
        // - 9..=10: 2 binary config blobs
        for i in 9..=10u16 {
            tags.push(TagSlot::new_parsed(
                TagSlotId(i as u32),
                TypedTag::DefineBinaryData(DefineBinaryDataTag {
                    id: CharacterId(i),
                    reserved: 0,
                    data: PayloadSlice::from_owned(format!("v1.1_table_{i}").into_bytes()),
                }),
            ));
        }
        // - 11..=12: 2 new v1.1 UI sprites (`NoticePopup`, `EventBanner`)
        tags.push(TagSlot::new_parsed(
            TagSlotId(11),
            TypedTag::DefineSprite(DefineSpriteTag {
                id: CharacterId(11),
                frame_count: 1,
                sub_tags: vec![
                    place_child_tag(1, CharacterId(5), 0.0, 0.0, Some("popupBg")),
                    TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
                    TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
                ],
                sub_tags_dirty: true,
                trailing_bytes: None,
            }),
        ));
        tags.push(TagSlot::new_parsed(
            TagSlotId(12),
            TypedTag::DefineSprite(DefineSpriteTag {
                id: CharacterId(12),
                frame_count: 1,
                sub_tags: vec![
                    place_child_tag(1, CharacterId(6), 0.0, 0.0, Some("bannerBg")),
                    TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
                    TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
                ],
                sub_tags_dirty: true,
                trailing_bytes: None,
            }),
        ));
    }

    let badge_bmp_cid = CharacterId(1 + shift);
    let bag_bg_cid = CharacterId(2 + shift);
    let slot_skin_cid = CharacterId(3 + shift);
    let slot_cell_cid = CharacterId(4 + shift);
    let cap_label_cid = CharacterId(5 + shift);
    let bag_panel_cid = CharacterId(6 + shift);

    // Original CharacterId(1 + shift): BadgeBitmap (16x16 gold badge)
    tags.push(TagSlot::new_parsed(
        TagSlotId(101),
        make_lossless_bitmap_tag(badge_bmp_cid, 16, 16, [0xF0, 0xC8, 0x48, 0xFF]),
    ));

    // Original CharacterId(2 + shift): Anonymous unexported BagBg 9-slice shape referencing BadgeBitmap
    let bag_bg_spec = make_panel_shape_spec(
        320.0,
        280.0,
        Rgba::new(0x1A, 0x20, 0x2C, 0xF2),
        Rgba::new(0xD4, 0xAF, 0x37, 0xFF),
        Some(RectPx {
            x: 16.0,
            y: 16.0,
            w: 288.0,
            h: 248.0,
        }),
        Some(badge_bmp_cid),
    );
    for t in emit_shape_tags(bag_bg_cid, &bag_bg_spec) {
        tags.push(TagSlot::new_parsed(TagSlotId(102), t));
    }

    // Original CharacterId(3 + shift): SlotCellSkin (44x44)
    let cell_skin_spec = make_panel_shape_spec(
        44.0,
        44.0,
        Rgba::new(0x2D, 0x37, 0x48, 0xFF),
        Rgba::new(0x71, 0x80, 0x96, 0xFF),
        None,
        None,
    );
    for t in emit_shape_tags(slot_skin_cid, &cell_skin_spec) {
        tags.push(TagSlot::new_parsed(TagSlotId(103), t));
    }

    // Original CharacterId(4 + shift): SlotCell DefineSprite (`ui.SlotCell`)
    tags.push(TagSlot::new_parsed(
        TagSlotId(104),
        TypedTag::DefineSprite(DefineSpriteTag {
            id: slot_cell_cid,
            frame_count: 1,
            sub_tags: vec![
                place_child_tag(1, slot_skin_cid, 0.0, 0.0, Some("skin")),
                TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
                TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
            ],
            sub_tags_dirty: true,
            trailing_bytes: None,
        }),
    ));

    // Original CharacterId(5 + shift): CapLabel DefineEditText (`bagCapText`)
    let cap_text_tag = emit_edit_text_spec(
        cap_label_cid,
        &VgEditTextSpec {
            bounds_px: RectPx {
                x: 0.0,
                y: 0.0,
                w: 110.0,
                h: 20.0,
            },
            font_ref: None,
            font_size_px: 14.0,
            color: Some(RgbaHex(Rgba::new(0xFF, 0xFF, 0xFF, 0xFF))),
            align: TextAlign::Right,
            initial_text: Some("0 / 30".to_owned()),
            variable_name: Some("bagCapText".to_owned()),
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
        TagSlotId(105),
        TypedTag::DefineEditText(cap_text_tag),
    ));

    // Original CharacterId(6 + shift): BagPanel DefineSprite (`ui.BagPanel`) with 30 SlotCell tracks (6x5)
    let mut bag_sub_tags = Vec::with_capacity(34);
    bag_sub_tags.push(place_child_tag(1, bag_bg_cid, 0.0, 0.0, Some("bg")));
    bag_sub_tags.push(place_child_tag(
        2,
        cap_label_cid,
        190.0,
        4.0,
        Some("capTxt"),
    ));
    for idx in 0..30usize {
        let col = idx % 6;
        let row = idx / 6;
        let inst_name = format!("slot_{idx}");
        bag_sub_tags.push(place_child_tag(
            (10 + idx) as u16,
            slot_cell_cid,
            16.0 + (col as f64) * 48.0,
            24.0 + (row as f64) * 48.0,
            Some(&inst_name),
        ));
    }
    bag_sub_tags.push(TagSlot::new_parsed(TagSlotId(90), TypedTag::ShowFrame));
    bag_sub_tags.push(TagSlot::new_parsed(TagSlotId(91), TypedTag::End));
    tags.push(TagSlot::new_parsed(
        TagSlotId(106),
        TypedTag::DefineSprite(DefineSpriteTag {
            id: bag_panel_cid,
            frame_count: 1,
            sub_tags: bag_sub_tags,
            sub_tags_dirty: true,
            trailing_bytes: None,
        }),
    ));

    // Build DoAbc2Tag (bloating & shuffling ConstantPool and adding new classes/methods in v1.1!)
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(200), "frame1");
    if version_1_1_drift {
        let pool = Arc::make_mut(&mut abc.cpool);
        for i in 0..160 {
            let s = pool
                .intern_string(format!("__v1_1_shuffled_pool_str_{i:03}__"))
                .unwrap();
            pool.intern_int(50_000 + i).unwrap();
            if i < 40 {
                pool.intern_double((i as f64) * 3.25 + 0.5).unwrap();
                pool.intern_namespace(NamespaceInfo {
                    kind: NamespaceKind::PackageNamespace,
                    name: s,
                })
                .unwrap();
            }
        }
        // Prepend two brand-new v1.1 classes BEFORE `game.Inventory` so ClassIdx & MethodIds shift!
        let daily_quest_src = r#"
            package game {
                public class DailyQuest {
                    public var questId:int = 701;
                    public var completed:Boolean = false;
                    public function DailyQuest() {}
                    public function markDone():void {
                        this.completed = true;
                    }
                }
            }
        "#;
        let notice_popup_src = r#"
            package ui {
                import flash.display.Sprite;
                public dynamic class NoticePopup extends Sprite {
                    public var titleText:String = "Patch 1.1 Notes";
                    public function NoticePopup() {
                        super();
                    }
                }
            }
        "#;
        for src in [daily_quest_src, notice_popup_src] {
            compile_unit_with_options(
                &mut abc,
                src,
                None,
                "game",
                Avm2CompileOptions {
                    strict_domain: true,
                },
            )
            .expect("compile v1.1 new classes");
        }
    }

    let extra_v1_1_inventory_method = if version_1_1_drift {
        r#"
            public function sortSlots():int {
                return this.used;
            }
        "#
    } else {
        ""
    };

    let inventory_src = format!(
        r#"
        package game {{
            import flash.net.SharedObject;

            public class Inventory {{
                public static const MAX_SLOTS:int = 30;
                public var slots:Array;
                public var used:int = 0;
                public var saveCount:int = 0;

                public function Inventory() {{
                    this.slots = new Array(MAX_SLOTS);
                }}

                public function isFull():Boolean {{
                    return this.used >= 30;
                }}

                public function addItem(itemId:int):Boolean {{
                    if (this.used >= 30) {{
                        return false;
                    }}
                    this.slots[this.used] = itemId;
                    this.used = this.used + 1;
                    return true;
                }}

                public function save():void {{
                    var so:SharedObject = SharedObject.getLocal("bag_save_v1");
                    so.data.used = this.used;
                    so.flush();
                }}

                {extra_v1_1_inventory_method}
            }}
        }}
        "#
    );

    let slot_cell_src = r#"
        package ui {
            import flash.display.Sprite;
            public class SlotCell extends Sprite {
                public function SlotCell() {
                    super();
                }
            }
        }
    "#;
    let bag_panel_src = r#"
        package ui {
            import flash.display.Sprite;
            public dynamic class BagPanel extends Sprite {
                public function BagPanel() {
                    super();
                }
            }
        }
    "#;
    let game_root_src = r#"
        package game {
            import flash.display.Sprite;
            public dynamic class GameRoot extends Sprite {
                public var bag:Inventory;
                public function GameRoot() {
                    super();
                    this.bag = new Inventory();
                }
            }
        }
    "#;

    let sources: Vec<&str> = if version_1_1_drift {
        // Compile in different class order in v1.1 as well!
        vec![slot_cell_src, bag_panel_src, inventory_src.as_str(), game_root_src]
    } else {
        vec![inventory_src.as_str(), slot_cell_src, bag_panel_src, game_root_src]
    };

    for src in sources {
        compile_unit_with_options(
            &mut abc,
            src,
            None,
            "game",
            Avm2CompileOptions {
                strict_domain: true,
            },
        )
        .expect("compile game AS3 class");
    }

    let (abc_bytes, _) = emit_abc(&abc, &AbcEmitOptions::default()).expect("emit ABC");
    tags.push(TagSlot::new_parsed(
        TagSlotId(201),
        TypedTag::DoAbc2(DoAbc2Tag {
            flags: 1,
            name: SwfString::from_utf8("frame1"),
            abc_data: PayloadSlice::from_owned(abc_bytes),
        }),
    ));

    let mut symbol_bindings = vec![
        AssetExport {
            id: CharacterId::STAGE,
            name: SwfString::from_utf8("game.GameRoot"),
        },
        AssetExport {
            id: slot_cell_cid,
            name: SwfString::from_utf8("ui.SlotCell"),
        },
        AssetExport {
            id: bag_panel_cid,
            name: SwfString::from_utf8("ui.BagPanel"),
        },
    ];
    if version_1_1_drift {
        symbol_bindings.push(AssetExport {
            id: CharacterId(11),
            name: SwfString::from_utf8("ui.NoticePopup"),
        });
    }
    tags.push(TagSlot::new_parsed(
        TagSlotId(202),
        TypedTag::SymbolClass(SymbolClassTag {
            symbols: symbol_bindings,
        }),
    ));

    tags.push(place_child_tag(
        1,
        bag_panel_cid,
        40.0,
        20.0,
        Some("bagPanel"),
    ));
    tags.push(TagSlot::new_parsed(TagSlotId(204), TypedTag::ShowFrame));
    tags.push(TagSlot::new_parsed(TagSlotId(205), TypedTag::End));

    let swf_bytes = build_swf_bytes(14, true, tags);
    WorkspaceGraph::from_swf_bytes("game", &swf_bytes).expect("mount game workspace")
}

/// Applies the compound "Expand Backpack 30 -> 60 + UI Resize + Method Edit" modifications on v1.0.
fn author_v1_0_compound_backpack_expansion(v1_base: &WorkspaceGraph) -> WorkspaceGraph {
    let mut ws = v1_base.clone();

    // 1. Patch `game.Inventory#MAX_SLOTS` const `30 -> 60`
    ws.apply_structural_patch(
        &"swf://game/as3/game.Inventory#MAX_SLOTS".parse().unwrap(),
        StructuralPatchOp::PatchConstant {
            selector: ConstantSelector::MatchValue {
                expected: ConstantValue::Int(30),
                occurrence: None,
            },
            new_value: ConstantValue::Int(60),
        },
    )
    .expect("patch MAX_SLOTS 30 -> 60");

    // 2. Patch `game.Inventory#isFull` constant `30 -> 60`
    ws.apply_structural_patch(
        &"swf://game/as3/game.Inventory#isFull".parse().unwrap(),
        StructuralPatchOp::PatchConstant {
            selector: ConstantSelector::MatchValue {
                expected: ConstantValue::Int(30),
                occurrence: None,
            },
            new_value: ConstantValue::Int(60),
        },
    )
    .expect("patch isFull 30 -> 60");

    // 3. Add helper trait `remainingCapacity():int` on `game.Inventory`
    ws.apply_structural_patch(
        &"swf://game/as3/game.Inventory".parse().unwrap(),
        StructuralPatchOp::AddTrait {
            member_source: "public function remainingCapacity():int { return 60 - this.used; }"
                .to_owned(),
        },
    )
    .expect("add remainingCapacity trait");

    // 4. Modify `game.Inventory#addItem` method logic (calls `this.remainingCapacity()` + expanded capacity `60`)
    {
        let mid = ws.movie_id_by_alias("game").unwrap();
        let movie_arc = ws.movies[&mid].clone();
        let (abc_idx, cidx, method_idx) = movie_arc
            .resolve_as3_method("game.Inventory", Some("addItem"))
            .unwrap();
        let mut working = (*movie_arc).clone();
        let new_add_item = r#"
            public function addItem(itemId:int):Boolean {
                if (this.remainingCapacity() <= 0 || this.used >= 60) {
                    return false;
                }
                this.slots[this.used] = itemId;
                this.used = this.used + 1;
                return true;
            }
        "#;
        let res = compile_method_with_options(
            &mut working.abcs[abc_idx],
            method_idx,
            new_add_item,
            Some(ws.app_domains.as_ref()),
            "game",
            Avm2CompileOptions {
                strict_domain: true,
            },
        )
        .expect("compile modified addItem");
        write_abc_to_swf(
            &mut working.container,
            &working.abcs[abc_idx],
            &AbcEmitOptions::default(),
        )
        .unwrap();
        working.refresh_as3_method_hash(abc_idx, cidx, res.method_idx);
        ws.movies.insert(mid, Arc::new(working));
        ws.sync_after_as3_method_edit(mid, abc_idx, cidx, res.method_idx, res.signature_changed);
    }

    // 5. Wrap `game.Inventory#save` to increment `this.saveCount` before flushing SharedObject
    ws.apply_structural_patch(
        &"swf://game/as3/game.Inventory#save".parse().unwrap(),
        StructuralPatchOp::WrapMethod {
            function_name: None,
            mode: MethodWrapMode::Before {
                before_stmts: "this.saveCount = this.saveCount + 1;".to_owned(),
            },
        },
    )
    .expect("wrap Inventory#save");

    // 6. Create a brand-new visual `ExpansionBadge` shape (referencing v1.0's BadgeBitmap CharacterId(1))
    let badge_shape_out = ws
        .write_vg(
            "game",
            None,
            &VisualAssetSpec::Shape(make_panel_shape_spec(
                24.0,
                24.0,
                Rgba::new(0x28, 0x70, 0x40, 0xFF),
                Rgba::new(0xF0, 0xE0, 0x90, 0xFF),
                None,
                Some(CharacterId(1)),
            )),
            false,
        )
        .expect("create new ExpansionBadge shape");

    // 7. Resize anonymous 9-slice `BagBg` (`CharacterId(2)` in v1.0) from 320x280 -> 320x520
    //    while preserving its 16px 9-slice splitter margins AND `BadgeBitmap` fill!
    let bag_bg_uri = SymbolUri::from_id("game", CharacterId(2));
    ws.write_vg(
        "game",
        Some(&bag_bg_uri),
        &VisualAssetSpec::Shape(make_panel_shape_spec(
            320.0,
            520.0,
            Rgba::new(0x1A, 0x20, 0x2C, 0xF2),
            Rgba::new(0xD4, 0xAF, 0x37, 0xFF),
            Some(RectPx {
                x: 16.0,
                y: 16.0,
                w: 288.0,
                h: 488.0,
            }),
            Some(CharacterId(1)),
        )),
        false,
    )
    .expect("resize 9-slice BagBg shape");

    // 8. Update `CapLabel` (`CharacterId(5)` in v1.0) initial text `"0 / 30"` -> `"0 / 60"`
    let cap_label_uri = SymbolUri::from_id("game", CharacterId(5));
    let mut cap_spec = ws.read_vg(&cap_label_uri).expect("read CapLabel VG");
    if let VisualAssetSpec::EditText(ref mut et) = cap_spec {
        et.initial_text = Some("0 / 60".to_owned());
    }
    ws.write_vg("game", Some(&cap_label_uri), &cap_spec, false)
        .expect("update CapLabel initial text");

    // 9. Expand `BagPanel` (`CharacterId(6)` in v1.0) timeline from 30 -> 60 `SlotCell` tracks
    //    (`slot_30`..`slot_59` in rows 5..9) + place the new `ExpansionBadge` at depth 3!
    let bag_panel_uri = SymbolUri::from_id("game", CharacterId(6));
    let new_badge_cid = badge_shape_out.character_id;
    ws.mutate_timeline(&bag_panel_uri, |tl| {
        let mut badge_kf = TrackKeyframe::empty(1);
        badge_kf.matrix = Some(Matrix2D {
            tx: Twips::from_px_f64(288.0),
            ty: Twips::from_px_f64(4.0),
            ..Matrix2D::IDENTITY
        });
        tl.add_track(
            3,
            new_badge_cid,
            Some("expansionBadge".to_owned()),
            1,
            1,
            None,
            badge_kf,
        )?;
        for idx in 30..60usize {
            let col = idx % 6;
            let row = idx / 6;
            let mut kf = TrackKeyframe::empty(1);
            kf.matrix = Some(Matrix2D {
                tx: Twips::from_px_f64(16.0 + (col as f64) * 48.0),
                ty: Twips::from_px_f64(24.0 + (row as f64) * 48.0),
                ..Matrix2D::IDENTITY
            });
            tl.add_track(
                (10 + idx) as u16,
                CharacterId(4),
                Some(format!("slot_{idx}")),
                1,
                1,
                None,
                kf,
            )?;
        }
        Ok(())
    })
    .expect("expand BagPanel timeline to 60 slots");

    ws
}

#[test]
fn extract_and_replay_compound_backpack_expansion_across_drifted_v1_1() {
    let v1_base = build_backpack_game_workspace(false);
    let v1_modified = author_v1_0_compound_backpack_expansion(&v1_base);

    let meta = RecipeMetadata::new("expand_backpack_30_to_60")
        .with_description("Compound 30 -> 60 backpack expansion across AS3 logic, 9-slice bg & 6x10 slot grid")
        .with_source_version("1.0.0")
        .with_int_param("old_capacity", 30)
        .with_int_param("new_capacity", 60);

    // 1. Extract declarative SemanticPatchRecipe & verify JSON serialization drift-resistance invariants
    let extracted = extract_recipe(&v1_base, &v1_modified, meta).expect("extract_recipe on v1.0");
    assert_eq!(extracted.schema_version, SEMANTIC_RECIPE_SCHEMA_VERSION);
    assert!(
        extracted.steps.len() >= 7,
        "expected compound multi-step recipe, got {} steps",
        extracted.steps.len()
    );

    let json = extracted.to_json_pretty().expect("serialize recipe JSON");
    assert!(
        !json.contains("bytecode_offset"),
        "recipe JSON must never depend on raw bytecode offsets"
    );
    assert!(
        !json.contains("\"ns_anchor\""),
        "recipe JSON must never depend on raw constant-pool ns_anchor u30 indices"
    );
    assert!(
        !json.contains("\"mn_anchor\""),
        "recipe JSON must never depend on raw constant-pool mn_anchor u30 indices"
    );
    // Any dehydrated `bitmap_char_id` in `VisualAssetSpec` must be scrubbed to `0`
    assert!(
        !json.contains("\"bitmap_char_id\": 1"),
        "embedded VG bitmap_char_id must be scrubbed to 0 and bound via LogicalSymbolId:\n{json}"
    );

    let recipe =
        SemanticPatchRecipe::from_json_str(&json).expect("deserialize & validate recipe JSON");
    assert_eq!(recipe, extracted);

    // 2. Construct simulated official update v1.1 (all CharacterIds shifted +12, ABC pool shuffled
    //    & bloated across 2-byte LEB128 boundary, new classes added, and `Inventory#sortSlots()` added)
    let v1_1 = build_backpack_game_workspace(true);
    let v1_1_movie = v1_1.movie_by_alias("game").unwrap();
    assert_eq!(
        v1_1_movie
            .as3_symbol_bindings
            .get(&CharacterId(18))
            .map(String::as_str),
        Some("ui.BagPanel"),
        "BagPanel must be shifted from CharacterId(6) -> CharacterId(18) in v1.1"
    );
    assert!(v1_1_movie.find_as3_class("game.DailyQuest").is_some());
    assert!(
        v1_1_movie
            .resolve_as3_method("game.Inventory", Some("sortSlots"))
            .is_some(),
        "v1.1 must carry newly added official method `game.Inventory#sortSlots`"
    );

    // 3. Relocate & apply the v1.0 JSON recipe onto v1.1!
    let plan = relocate_recipe(&recipe, &v1_1).expect("relocate_recipe onto v1.1");
    let relocated_cids: Vec<u16> = plan
        .symbol_bindings
        .values()
        .map(|b| b.character_id.0)
        .collect();
    // Every anchored non-stage symbol in v1.1 must be in the shifted >= 13 range!
    assert!(
        relocated_cids.iter().all(|&id| id == 0 || id >= 13),
        "all relocated v1.1 symbols must map to shifted >= 13 CharacterIds, got {relocated_cids:?}"
    );
    for b in plan.symbol_bindings.values() {
        assert!(
            b.confidence >= 0.85,
            "expected high-confidence relocation for `{}`, got {:.3}",
            b.logical_id,
            b.confidence
        );
    }

    let (patched_v1_1, exec_report) =
        apply_recipe_to_graph(&recipe, &v1_1, &RecipeApplyOptions::default())
            .expect("apply_recipe_to_graph onto v1.1");
    assert!(
        exec_report.verify_report.ok,
        "patched v1.1 must pass avmplus + SWF static verification: {:#?}",
        exec_report.verify_report
    );
    assert_eq!(exec_report.allocated_symbols.len(), 1);

    // 4. Verify 100% round-trip semantic equivalence (both standard emit and `compact_abc_pools = true`)!
    let rt = verify_roundtrip_equivalence(&patched_v1_1)
        .expect("verify_roundtrip_equivalence on patched v1.1");
    assert!(
        rt.ok,
        "roundtrip equivalence mismatch on patched v1.1: {:#?}",
        rt.mismatches
    );
    let rt_compact = verify_roundtrip_equivalence_with_options(
        &patched_v1_1,
        &EmitOptions::default(),
        true,
    )
    .expect("verify_roundtrip_equivalence_with_options(compact_abc_pools=true)");
    assert!(
        rt_compact.ok,
        "compact-pool roundtrip equivalence mismatch on patched v1.1: {:#?}",
        rt_compact.mismatches
    );

    // 5. Verify relocated UI geometry, remapped CharacterIds, and preserved v1.1 official code!
    let patched_movie = patched_v1_1.movie_by_alias("game").unwrap();

    // BagPanel (`CharacterId(18)`) must now contain 60 SlotCell tracks (`CharacterId(16)`) + new badge!
    let bag_tl = patched_movie
        .timelines
        .get(&CharacterId(18))
        .expect("shifted BagPanel timeline");
    let slot_tracks: Vec<_> = bag_tl
        .tracks
        .iter()
        .filter(|t| t.character_id == CharacterId(16))
        .collect();
    assert_eq!(
        slot_tracks.len(),
        60,
        "BagPanel in patched v1.1 must have 60 SlotCell tracks pointing to shifted CharacterId(16)"
    );
    assert!(
        bag_tl
            .tracks
            .iter()
            .any(|t| t.instance_name.as_deref() == Some("expansionBadge") && t.character_id.0 > 18),
        "newly allocated ExpansionBadge must be placed with its new v1.1 CharacterId"
    );

    // Resized anonymous BagBg (`CharacterId(14)`) must have 320x520 bounds, (16,16,288,488) 9-slice,
    // and bitmap fill remapped to shifted `BadgeBitmap` `CharacterId(13)`!
    let bg_vg = patched_v1_1
        .read_vg(&SymbolUri::from_id("game", CharacterId(14)))
        .expect("read relocated BagBg VG");
    match bg_vg {
        VisualAssetSpec::Shape(s) => {
            let sg = s.scaling_grid.expect("9-slice grid on BagBg");
            assert!((sg.h - 488.0).abs() < 0.1, "expected resized 9-slice h=488, got {sg:?}");
            let bmp_id = s
                .layers
                .iter()
                .find_map(|l| match &l.fill {
                    Some(VgFill::Bitmap { bitmap_char_id, .. }) => Some(*bitmap_char_id),
                    _ => None,
                })
                .expect("bitmap fill on BagBg");
            assert_eq!(
                bmp_id,
                CharacterId(13),
                "BagBg bitmap fill must remap from v1.0 CharacterId(1) -> v1.1 CharacterId(13)"
            );
        }
        other => panic!("expected Shape, got {other:?}"),
    }

    // Impact analysis on `patched_v1_1` must now see capacity `60` and a 6x10 60-slot grid enclosed by BagBg!
    let impact_after = analyze_impact(
        &patched_v1_1,
        &ImpactQuery::from_uri("swf://game/as3/game.Inventory#MAX_SLOTS".parse().unwrap()),
    )
    .expect("impact analysis on patched v1.1");
    assert!(impact_after.effective_numeric_clues.contains(&60));
    let grid_after = impact_after
        .grid_layouts
        .iter()
        .find(|g| g.container_uri == SymbolUri::from_id("game", CharacterId(18)))
        .expect("6x10 grid on relocated BagPanel");
    assert_eq!(grid_after.instance_count, 60);
    assert_eq!(grid_after.cols, 6);
    assert_eq!(grid_after.rows, 10);
    assert!(
        grid_after
            .coupled_backgrounds
            .iter()
            .any(|b| b.character_id == CharacterId(14) && b.has_nine_slice_grid && b.encloses_grid),
        "resized 9-slice BagBg must enclose the expanded 6x10 60-slot grid"
    );

    // Lift `game.Inventory` in `patched_v1_1` and verify all edits + v1.1's `sortSlots()` coexist!
    let (inv_abc_idx, inv_cidx) = patched_movie
        .find_as3_class("game.Inventory")
        .expect("game.Inventory in patched v1.1");
    let (inv_unit, _) =
        lift_class(&patched_movie.abcs[inv_abc_idx], inv_cidx).expect("lift patched Inventory");
    let inv_src = print_compilation_unit(&inv_unit);
    assert!(
        inv_src.contains("MAX_SLOTS:int = 60"),
        "expected MAX_SLOTS = 60 in:\n{inv_src}"
    );
    assert!(
        inv_src.contains("function remainingCapacity()"),
        "expected added trait `remainingCapacity` in:\n{inv_src}"
    );
    assert!(
        inv_src.contains("this.remainingCapacity()"),
        "expected modified `addItem` calling `remainingCapacity()` in:\n{inv_src}"
    );
    assert!(
        inv_src.contains(".saveCount + 1") && inv_src.contains("__afdec_orig_save_0"),
        "expected wrapped `save` body in:\n{inv_src}"
    );
    assert!(
        inv_src.contains("function sortSlots()"),
        "v1.1's newly added official method `sortSlots()` MUST be preserved by surgical recipe replay:\n{inv_src}"
    );
}

#[test]
fn parameterized_intent_override_replays_custom_capacity_90_onto_v1_1() {
    let v1_base = build_backpack_game_workspace(false);
    let v1_modified = author_v1_0_compound_backpack_expansion(&v1_base);
    let meta = RecipeMetadata::new("parameterized_backpack_expansion")
        .with_int_param("old_capacity", 30)
        .with_int_param("new_capacity", 60);

    let json = extract_recipe(&v1_base, &v1_modified, meta)
        .expect("extract recipe")
        .to_json_pretty()
        .expect("to json");
    let recipe = SemanticPatchRecipe::from_json_str(&json).expect("from json");

    let v1_1 = build_backpack_game_workspace(true);
    let opts = RecipeApplyOptions::default().with_int_param("new_capacity", 90);
    let (patched_90, report) =
        apply_recipe_to_graph(&recipe, &v1_1, &opts).expect("apply with new_capacity=90");
    assert!(report.verify_report.ok);
    assert!(verify_roundtrip_equivalence(&patched_90).unwrap().ok);

    let movie = patched_90.movie_by_alias("game").unwrap();
    let (ai, ci) = movie.find_as3_class("game.Inventory").unwrap();
    let (unit, _) = lift_class(&movie.abcs[ai], ci).unwrap();
    let src = print_compilation_unit(&unit);
    assert!(
        src.contains("MAX_SLOTS:int = 90"),
        "parameterized override must set MAX_SLOTS = 90:\n{src}"
    );
    assert!(
        src.contains("return 90 - this.used") || src.contains("90 - this.used"),
        "parameterized AddAs3Trait must substitute 90 in remainingCapacity():\n{src}"
    );
    assert!(
        src.contains(">= 90"),
        "parameterized PatchConstant / WriteAs3Method must substitute 90:\n{src}"
    );
}

#[test]
fn broken_or_ambiguous_anchors_deterministically_reject_without_mutating_target() {
    let v1_base = build_backpack_game_workspace(false);
    let v1_modified = author_v1_0_compound_backpack_expansion(&v1_base);
    let recipe = extract_recipe(
        &v1_base,
        &v1_modified,
        RecipeMetadata::new("safety_rejection_test")
            .with_int_param("old_capacity", 30)
            .with_int_param("new_capacity", 60),
    )
    .expect("extract recipe");

    // ------------------------------------------------------------------------
    // Case A: Incompatible v2.0 where target classes/symbols were gutted (< 0.65 confidence)
    // ------------------------------------------------------------------------
    let mut gutted_abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(1), "frame1");
    compile_unit_with_options(
        &mut gutted_abc,
        r#"
            package audio {
                import flash.display.Sprite;
                public class SoundMixerRoot extends Sprite {
                    public var masterVolume:Number = 0.75;
                    public function SoundMixerRoot() { super(); }
                    public function muteAll():void { this.masterVolume = 0.0; }
                }
            }
        "#,
        None,
        "game",
        Avm2CompileOptions::default(),
    )
    .unwrap();
    let (gutted_abc_bytes, _) = emit_abc(&gutted_abc, &AbcEmitOptions::default()).unwrap();
    let mut gutted_tags = Vec::new();
    gutted_tags.push(TagSlot::new_parsed(
        TagSlotId(1),
        make_lossless_bitmap_tag(CharacterId(1), 4, 4, [0x12, 0x34, 0x56, 0xFF]),
    ));
    for t in emit_shape_tags(
        CharacterId(2),
        &make_panel_shape_spec(
            8.0,
            8.0,
            Rgba::new(0xFF, 0x00, 0x00, 0xFF),
            Rgba::new(0x00, 0x00, 0x00, 0xFF),
            None,
            None,
        ),
    ) {
        gutted_tags.push(TagSlot::new_parsed(TagSlotId(2), t));
    }
    gutted_tags.push(TagSlot::new_parsed(
        TagSlotId(3),
        TypedTag::DoAbc2(DoAbc2Tag {
            flags: 1,
            name: SwfString::from_utf8("frame1"),
            abc_data: PayloadSlice::from_owned(gutted_abc_bytes),
        }),
    ));
    gutted_tags.push(TagSlot::new_parsed(
        TagSlotId(4),
        TypedTag::SymbolClass(SymbolClassTag {
            symbols: vec![AssetExport {
                id: CharacterId::STAGE,
                name: SwfString::from_utf8("audio.SoundMixerRoot"),
            }],
        }),
    ));
    let v2_incompatible =
        WorkspaceGraph::from_swf_bytes("game", &build_swf_bytes(14, true, gutted_tags)).unwrap();

    let err_low_conf = apply_recipe_to_graph(
        &recipe,
        &v2_incompatible,
        &RecipeApplyOptions::default(),
    )
    .expect_err("destroyed anchors in incompatible v2.0 MUST be rejected");
    let msg_low = err_low_conf.to_string();
    assert!(
        msg_low.contains("relocation failed") && msg_low.contains("missing"),
        "expected detailed low-confidence diagnostic listing missing anchors, got: {msg_low}"
    );

    // ------------------------------------------------------------------------
    // Case B: Tied Ambiguous Anonymous Symbol Candidates (margin 0.000 < 0.080)
    //   Construct a target workspace where `ui.BagPanel` has 2 frames placing TWO
    //   100% identical unexported 320x280 9-slice background shapes (`CharacterId(2)` on frame 1
    //   at depth 1 and `CharacterId(7)` on frame 2 at depth 1) — identical geometry, bounds,
    //   9-slice grid, parent class, and depth!
    // ------------------------------------------------------------------------
    let mut ambig_tags: Vec<TagSlot> = Vec::new();
    ambig_tags.push(TagSlot::new_parsed(
        TagSlotId(10),
        make_lossless_bitmap_tag(CharacterId(1), 16, 16, [0xF0, 0xC8, 0x48, 0xFF]),
    ));
    let twin_bg_spec = make_panel_shape_spec(
        320.0,
        280.0,
        Rgba::new(0x1A, 0x20, 0x2C, 0xF2),
        Rgba::new(0xD4, 0xAF, 0x37, 0xFF),
        Some(RectPx {
            x: 16.0,
            y: 16.0,
            w: 288.0,
            h: 248.0,
        }),
        Some(CharacterId(1)),
    );
    // Twin 1: CharacterId(2)
    for t in emit_shape_tags(CharacterId(2), &twin_bg_spec) {
        ambig_tags.push(TagSlot::new_parsed(TagSlotId(11), t));
    }
    // Twin 2: CharacterId(7) (100% identical anonymous 9-slice shape!)
    for t in emit_shape_tags(CharacterId(7), &twin_bg_spec) {
        ambig_tags.push(TagSlot::new_parsed(TagSlotId(12), t));
    }
    // BagPanel placing CharacterId(2) on frame 1 depth 1, and CharacterId(7) on frame 2 depth 1
    ambig_tags.push(TagSlot::new_parsed(
        TagSlotId(13),
        TypedTag::DefineSprite(DefineSpriteTag {
            id: CharacterId(6),
            frame_count: 2,
            sub_tags: vec![
                place_child_tag(1, CharacterId(2), 0.0, 0.0, Some("bg")),
                TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
                TagSlot::new_parsed(
                    TagSlotId(3),
                    TypedTag::RemoveObject2(RemoveObject2Tag { depth: 1 }),
                ),
                place_child_tag(1, CharacterId(7), 0.0, 0.0, Some("bg")),
                TagSlot::new_parsed(TagSlotId(5), TypedTag::ShowFrame),
                TagSlot::new_parsed(TagSlotId(6), TypedTag::End),
            ],
            sub_tags_dirty: true,
            trailing_bytes: None,
        }),
    ));
    let mut ambig_abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(20), "frame1");
    compile_unit_with_options(
        &mut ambig_abc,
        r#"
            package ui {
                import flash.display.Sprite;
                public dynamic class BagPanel extends Sprite {
                    public function BagPanel() { super(); }
                }
            }
        "#,
        None,
        "game",
        Avm2CompileOptions::default(),
    )
    .unwrap();
    let (ambig_abc_bytes, _) = emit_abc(&ambig_abc, &AbcEmitOptions::default()).unwrap();
    ambig_tags.push(TagSlot::new_parsed(
        TagSlotId(21),
        TypedTag::DoAbc2(DoAbc2Tag {
            flags: 1,
            name: SwfString::from_utf8("frame1"),
            abc_data: PayloadSlice::from_owned(ambig_abc_bytes),
        }),
    ));
    ambig_tags.push(TagSlot::new_parsed(
        TagSlotId(22),
        TypedTag::SymbolClass(SymbolClassTag {
            symbols: vec![AssetExport {
                id: CharacterId(6),
                name: SwfString::from_utf8("ui.BagPanel"),
            }],
        }),
    ));
    let ambig_sym_ws =
        WorkspaceGraph::from_swf_bytes("game", &build_swf_bytes(14, true, ambig_tags)).unwrap();

    // Build a minimal single-shape recipe targeting BagBg from v1.0 and attempt relocation on `ambig_sym_ws`
    let mut single_bg_mod = v1_base.clone();
    single_bg_mod
        .write_vg(
            "game",
            Some(&SymbolUri::from_id("game", CharacterId(2))),
            &VisualAssetSpec::Shape(make_panel_shape_spec(
                320.0,
                400.0,
                Rgba::new(0x1A, 0x20, 0x2C, 0xF2),
                Rgba::new(0xD4, 0xAF, 0x37, 0xFF),
                Some(RectPx {
                    x: 16.0,
                    y: 16.0,
                    w: 288.0,
                    h: 368.0,
                }),
                Some(CharacterId(1)),
            )),
            false,
        )
        .unwrap();
    let bg_only_recipe = extract_recipe(
        &v1_base,
        &single_bg_mod,
        RecipeMetadata::new("resize_bg_only"),
    )
    .unwrap();

    let err_ambig_sym = relocate_recipe(&bg_only_recipe, &ambig_sym_ws)
        .expect_err("tied twin anonymous shapes MUST be rejected for ambiguity");
    let msg_ambig_sym = err_ambig_sym.to_string();
    assert!(
        msg_ambig_sym.contains("ambiguous symbol relocation")
            && msg_ambig_sym.contains("swf://game/symbol/2")
            && msg_ambig_sym.contains("swf://game/symbol/7"),
        "expected ambiguity error listing both tied symbol candidates, got: {msg_ambig_sym}"
    );

    // ------------------------------------------------------------------------
    // Case C: Tied Ambiguous Code Candidates (renamed/obfuscated twin methods with identical body)
    // ------------------------------------------------------------------------
    let mut twin_code_abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(1), "frame1");
    compile_unit_with_options(
        &mut twin_code_abc,
        r#"
            package game {
                import flash.display.Sprite;
                public class Inventory extends Sprite {
                    public var used:int = 0;
                    public function Inventory() { super(); }
                    public function obfCheckA():Boolean { return this.used >= 30; }
                    public function obfCheckB():Boolean { return this.used >= 30; }
                }
            }
        "#,
        None,
        "game",
        Avm2CompileOptions::default(),
    )
    .unwrap();
    let (twin_code_bytes, _) = emit_abc(&twin_code_abc, &AbcEmitOptions::default()).unwrap();
    let twin_code_ws = WorkspaceGraph::from_swf_bytes(
        "game",
        &build_swf_bytes(
            14,
            true,
            vec![
                TagSlot::new_parsed(
                    TagSlotId(2),
                    TypedTag::DoAbc2(DoAbc2Tag {
                        flags: 1,
                        name: SwfString::from_utf8("frame1"),
                        abc_data: PayloadSlice::from_owned(twin_code_bytes),
                    }),
                ),
                TagSlot::new_parsed(
                    TagSlotId(3),
                    TypedTag::SymbolClass(SymbolClassTag {
                        symbols: vec![AssetExport {
                            id: CharacterId::STAGE,
                            name: SwfString::from_utf8("game.Inventory"),
                        }],
                    }),
                ),
            ],
        ),
    )
    .unwrap();

    // Corrupt `isFull` step's `member_name` anchor so both `obfCheckA` and `obfCheckB` tie identically
    let mut method_only_recipe = recipe.clone();
    method_only_recipe.symbol_anchors.clear();
    method_only_recipe.steps.retain(|st| {
        matches!(
            &st.op,
            RecipeStepOp::PatchConstant { target_code, .. }
                if target_code.member_name.as_deref() == Some("isFull")
        )
    });
    assert_eq!(method_only_recipe.steps.len(), 1);
    if let RecipeStepOp::PatchConstant {
        ref mut target_code,
        ..
    } = method_only_recipe.steps[0].op
    {
        // Clear `member_name` to simulate stripped/obfuscated member name facing two identical twin bodies
        target_code.member_name = None;
        method_only_recipe.steps[0].target_anchor =
            Some(SemanticTargetAnchor::Code(target_code.clone()));
    }

    let err_ambig_code = relocate_recipe(&method_only_recipe, &twin_code_ws)
        .expect_err("tied twin methods MUST be rejected for ambiguity");
    let msg_ambig_code = err_ambig_code.to_string();
    assert!(
        matches!(err_ambig_code, AuthorError::InvalidSpec(_))
            && msg_ambig_code.contains("ambiguous code relocation")
            && msg_ambig_code.contains("obfCheckA")
            && msg_ambig_code.contains("obfCheckB"),
        "expected ambiguity error listing both tied method candidates, got: {msg_ambig_code}"
    );
}

#[test]
fn avm1_as2_recipe_extraction_and_shifted_character_id_replay() {
    let build_avm1_ws = |shift: u16| -> WorkspaceGraph {
        let mut tags: Vec<TagSlot> = Vec::new();
        for dummy_id in 1..=shift {
            for t in emit_shape_tags(
                CharacterId(dummy_id),
                &make_panel_shape_spec(
                    12.0 + f32::from(dummy_id) * 3.0,
                    12.0,
                    Rgba::new(0x44, 0x55, 0x66, 0xFF),
                    Rgba::new(0x11, 0x11, 0x11, 0xFF),
                    None,
                    None,
                ),
            ) {
                tags.push(TagSlot::new_parsed(TagSlotId(dummy_id as u32), t));
            }
        }
        let shape_cid = CharacterId(1 + shift);
        let sprite_cid = CharacterId(2 + shift);
        for t in emit_shape_tags(
            shape_cid,
            &make_panel_shape_spec(
                200.0,
                140.0,
                Rgba::new(0x20, 0x28, 0x34, 0xFF),
                Rgba::new(0xB8, 0x98, 0x48, 0xFF),
                None,
                None,
            ),
        ) {
            tags.push(TagSlot::new_parsed(TagSlotId(50), t));
        }
        tags.push(TagSlot::new_parsed(
            TagSlotId(51),
            TypedTag::DefineSprite(DefineSpriteTag {
                id: sprite_cid,
                frame_count: 1,
                sub_tags: vec![
                    place_child_tag(1, shape_cid, 0.0, 0.0, Some("panelBg")),
                    TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
                    TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
                ],
                sub_tags_dirty: true,
                trailing_bytes: None,
            }),
        ));
        tags.push(TagSlot::new_parsed(
            TagSlotId(52),
            TypedTag::ExportAssets(ExportAssetsTag {
                exports: vec![AssetExport {
                    id: sprite_cid,
                    name: SwfString::from_utf8("As2BagWidget"),
                }],
            }),
        ));

        let init_prog = parse_as2_program(
            "var bagLimit = 30; function canLoot(cur) { return cur < bagLimit; }",
        )
        .unwrap();
        let init_uri = AfdecUri::as2(
            "as2_game",
            As2Target::SymbolInit {
                symbol: sprite_cid,
            },
        );
        let compiled = compile_as2_program(
            &init_prog,
            Avm1CompileOptions {
                swf_version: 8,
                use_constant_pool: true,
                deobfuscate: false,
            },
            &init_uri,
        )
        .unwrap();
        tags.push(TagSlot::new_parsed(
            TagSlotId(53),
            TypedTag::DoInitAction(DoInitActionTag {
                sprite_id: sprite_cid,
                actions: PayloadSlice::from_owned(compiled.bytes),
            }),
        ));
        tags.push(place_child_tag(1, sprite_cid, 10.0, 10.0, Some("bagMc")));
        tags.push(TagSlot::new_parsed(TagSlotId(55), TypedTag::ShowFrame));
        tags.push(TagSlot::new_parsed(TagSlotId(56), TypedTag::End));

        WorkspaceGraph::from_swf_bytes("as2_game", &build_swf_bytes(8, false, tags)).unwrap()
    };

    let as2_v1_0 = build_avm1_ws(0);
    let mut as2_v1_0_mod = as2_v1_0.clone();
    // Modify DoInitAction on `CharacterId(2)` in v1.0 (`bagLimit = 30` -> `bagLimit = 60`)
    {
        let mid = as2_v1_0_mod.movie_id_by_alias("as2_game").unwrap();
        let movie_arc = as2_v1_0_mod.movies[&mid].clone();
        let prev_cpool = WorkspaceGraph::movie_fallback_cpool(&movie_arc);
        let prev_count = movie_arc.as2_units.len();
        let mut working = (*movie_arc).clone();
        let target = As2Target::SymbolInit {
            symbol: CharacterId(2),
        };
        let uid = working.as2_target_to_unit[&target];
        let cl_idx = working.as2_units[uid.0 as usize].cluster_idx;
        compile_and_write_entry(
            &mut working.container,
            &mut working.avm1_clusters[cl_idx],
            &target,
            "var bagLimit = 60; function canLoot(cur) { return cur < bagLimit; }",
            Avm1CompileOptions {
                swf_version: 8,
                use_constant_pool: true,
                deobfuscate: false,
            },
            "as2_game",
        )
        .unwrap();
        working.refresh_after_avm1_mutation(Some(CharacterId(2)));
        as2_v1_0_mod.movies.insert(mid, Arc::new(working));
        as2_v1_0_mod.sync_after_avm1_edit(
            mid,
            Some(&target),
            &prev_cpool,
            false,
            prev_count,
            Some(CharacterId(2)),
        );
    }

    let as2_recipe_json = extract_recipe(
        &as2_v1_0,
        &as2_v1_0_mod,
        RecipeMetadata::new("as2_bag_expand_30_to_60")
            .with_int_param("old_capacity", 30)
            .with_int_param("new_capacity", 60),
    )
    .expect("extract AS2 recipe")
    .to_json_pretty()
    .unwrap();
    let as2_recipe = SemanticPatchRecipe::from_json_str(&as2_recipe_json).unwrap();

    // Replay onto AVM1 v1.1 where prepended shapes shifted `As2BagWidget` from CharacterId(2) -> CharacterId(9)!
    let as2_v1_1 = build_avm1_ws(7);
    let (patched_as2_v1_1, as2_exec) =
        apply_recipe_to_graph(&as2_recipe, &as2_v1_1, &RecipeApplyOptions::default())
            .expect("replay AS2 recipe onto shifted CharacterId(9)");
    assert!(as2_exec.verify_report.ok);
    assert!(
        verify_roundtrip_equivalence(&patched_as2_v1_1)
            .expect("roundtrip equivalence on patched AVM1 v1.1")
            .ok
    );

    let impact = analyze_impact(
        &patched_as2_v1_1,
        &ImpactQuery::from_intent(["bagLimit"], [60]),
    )
    .expect("impact on patched AS2 v1.1");
    assert!(
        impact
            .code_hits
            .iter()
            .any(|h| h.uri.to_string() == "swf://as2_game/as2/symbol[9].init"),
        "AS2 DoInitAction on relocated CharacterId(9) must now define bagLimit = 60: {:#?}",
        impact.code_hits
    );
}
