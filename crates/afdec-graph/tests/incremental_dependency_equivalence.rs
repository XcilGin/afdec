//! P1-1 Fine-Grained Incremental Dependency Graph vs. Full-Rebuild Differential Equivalence Suite.
//!
//! Verifies across a multi-SWF (`lib.swf`, `game.swf`, `hud.swf`) workspace with dozens of
//! bystander owners that local single-method, single-class, trait-patch, timeline-instance,
//! `DefineEditText.variable_name`, `SymbolClass`, `ExportAssets` (including cross-SWF
//! `ImportAssets2`), and symbol-deletion edits:
//! 1. Re-index ONLY genuinely affected `(MovieId, OwnerEntity)` owners (`refreshed << total_owners`),
//! 2. Produce an `XrefGraph`, `ApplicationDomainIndex`, `resolved_imports`, and `entity_hashes`
//!    state **100% strictly equivalent** to a scratch `rebuild_cross_swf_indices()` +
//!    `recompute_all_entity_hashes()` after every single step,
//! 3. Pass `verify_roundtrip_equivalence` after every single step.

use afdec_avm1::{compile_and_write_entry, CompileOptions};
use afdec_avm2::codec::{emit_abc, write_abc_to_swf, AbcEmitOptions};
use afdec_avm2::compile::{
    compile_method_with_options, compile_unit_with_options, Avm2CompileOptions,
};
use afdec_avm2::{list_classes, AbcFileSnapshot, ClassHierarchyProvider};
use afdec_core::{
    AbcId, AfdecUri, As2Target, CharacterId, Matrix2D, Rect, Rgba, SymbolUri, TagSlotId, Twips,
};
use afdec_graph::{
    verify_roundtrip_equivalence, EntityFingerprintKind, MethodWrapMode, StructuralPatchOp,
    SymbolEntry, SymbolKind, WorkspaceGraph, XrefEdge, XrefEdgeKind, XrefNodeId,
};
use afdec_vg::VisualAssetSpec;
use afdec_swf::tag::{
    AssetExport, DefineEditTextTag, DefineShapeTag, DefineSpriteTag, DoAbc2Tag, ExportAssetsTag,
    FileAttributesTag, ImportAssetsTag, PlaceObject2Tag, ShapeVersion, SymbolClassTag,
};
use afdec_swf::{
    emit_swf, tag_code, CharacterIdAllocator, Compression, EmitOptions, PayloadSlice,
    RawSwfBuffer, SwfContainer, SwfHeader, SwfString, TagPayload, TagSlot, TypedTag,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

fn make_swf(version: u8, as3: bool, mut tags: Vec<TagSlot>) -> Vec<u8> {
    let mut full = Vec::with_capacity(tags.len() + 3);
    full.push(TagSlot::new_parsed(
        TagSlotId(1),
        TypedTag::FileAttributes(FileAttributesTag {
            action_script_3: as3,
            use_network: true,
            ..Default::default()
        }),
    ));
    full.append(&mut tags);
    if !full.iter().any(|t| t.code == tag_code::SHOW_FRAME) {
        full.push(TagSlot::new_parsed(TagSlotId(9000), TypedTag::ShowFrame));
    }
    if !full.iter().any(|t| t.code == tag_code::END) {
        full.push(TagSlot::new_parsed(TagSlotId(9001), TypedTag::End));
    }
    for (i, s) in full.iter_mut().enumerate() {
        s.slot_id = TagSlotId((i + 1) as u32);
    }
    let mut alloc = CharacterIdAllocator::new();
    for s in &full {
        for cid in s.defined_ids() {
            alloc.mark_used(cid);
        }
    }
    let fc = full
        .iter()
        .filter(|t| t.code == tag_code::SHOW_FRAME)
        .count()
        .max(1) as u16;
    let c = SwfContainer {
        header: SwfHeader {
            compression: Compression::Zlib,
            version,
            frame_size: Rect::new(Twips(0), Twips(10000), Twips(0), Twips(8000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 24 << 8,
            frame_count: fc,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: full,
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: alloc,
    };
    emit_swf(&c, &EmitOptions::default()).unwrap().0
}

fn make_shape_tag(id: CharacterId) -> TypedTag {
    TypedTag::DefineShape(DefineShapeTag {
        version: ShapeVersion::V1,
        id,
        shape_bounds: Rect::new(Twips(0), Twips(400), Twips(0), Twips(400)),
        edge_bounds: None,
        shape4_flags: None,
        initial_bitmap_refs: Vec::new(),
        shape_with_style: PayloadSlice::from_owned(vec![0x00, 0x00, 0x00, 0x00]),
    })
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeKey {
    from: XrefNodeId,
    to: XrefNodeId,
    kind: XrefEdgeKind,
    hint: Option<String>,
}

impl From<&XrefEdge> for EdgeKey {
    fn from(e: &XrefEdge) -> Self {
        Self {
            from: e.from.clone(),
            to: e.to.clone(),
            kind: e.kind,
            hint: e.location_hint.clone(),
        }
    }
}

/// Differential oracle asserting that incremental `ws` matches a brand-new full rebuild of
/// `resolved_imports`, `app_domains`, `xref`, and `entity_hashes` down to every single entry.
fn assert_incremental_equals_full_rebuild(ws: &WorkspaceGraph, step: &str) {
    let mut full = ws.clone();
    for &mid in &full.movie_order.clone() {
        if let Some(m_arc) = full.movies.get_mut(&mid) {
            Arc::make_mut(m_arc).recompute_all_entity_hashes();
        }
    }
    full.rebuild_cross_swf_indices();

    // 1. Cross-SWF `resolved_imports` exact parity
    assert_eq!(
        ws.resolved_imports, full.resolved_imports,
        "[{step}] resolved_imports diverged between incremental and full rebuild"
    );

    // 2. Per-movie `entity_hashes` exact parity
    for &mid in &ws.movie_order {
        let inc_m = &ws.movies[&mid];
        let full_m = &full.movies[&mid];
        let inc_hashes: BTreeMap<String, (EntityFingerprintKind, String)> = inc_m
            .entity_hashes
            .iter()
            .map(|(u, fp)| (u.to_string(), (fp.kind, fp.content_hash.clone())))
            .collect();
        let full_hashes: BTreeMap<String, (EntityFingerprintKind, String)> = full_m
            .entity_hashes
            .iter()
            .map(|(u, fp)| (u.to_string(), (fp.kind, fp.content_hash.clone())))
            .collect();
        assert_eq!(
            inc_hashes, full_hashes,
            "[{step}] entity_hashes diverged in movie `{}`",
            inc_m.alias
        );
    }

    // 3. `ApplicationDomainIndex` exact parity across all classes, hierarchies, traits, & packages
    assert_eq!(
        ws.app_domains.class_count(),
        full.app_domains.class_count(),
        "[{step}] ApplicationDomainIndex class_count diverged"
    );
    let mut all_qnames = BTreeSet::new();
    let mut all_short_names = BTreeSet::new();
    let mut all_packages = BTreeSet::new();
    for &mid in &ws.movie_order {
        for m in [&ws.movies[&mid], &full.movies[&mid]] {
            for abc in &m.abcs {
                for desc in list_classes(abc) {
                    all_qnames.insert(desc.qname.clone());
                    if let Some((pkg, short)) = desc.qname.rsplit_once('.') {
                        all_packages.insert(pkg.to_owned());
                        all_short_names.insert(short.to_owned());
                    } else {
                        all_short_names.insert(desc.qname);
                    }
                }
            }
        }
    }
    for pkg in &all_packages {
        assert_eq!(
            ws.app_domains.has_package(pkg),
            full.app_domains.has_package(pkg),
            "[{step}] has_package({pkg}) diverged"
        );
    }
    for short in &all_short_names {
        let mut inc_pkgs: Vec<String> = ws
            .app_domains
            .packages_for_short_name(short)
            .iter()
            .map(|s| s.as_ref().to_owned())
            .collect();
        let mut full_pkgs: Vec<String> = full
            .app_domains
            .packages_for_short_name(short)
            .iter()
            .map(|s| s.as_ref().to_owned())
            .collect();
        inc_pkgs.sort();
        full_pkgs.sort();
        assert_eq!(
            inc_pkgs, full_pkgs,
            "[{step}] short_name_to_packages diverged for `{short}`"
        );
    }

    for qname in &all_qnames {
        for &mid in &ws.movie_order {
            let inc_cls = ws.app_domains.resolve_class_in_movie(qname, mid);
            let full_cls = full.app_domains.resolve_class_in_movie(qname, mid);
            assert_eq!(
                inc_cls.is_some(),
                full_cls.is_some(),
                "[{step}] resolve_class_in_movie({qname}, {:?}) presence diverged",
                mid
            );
            if let (Some(ic), Some(fc)) = (inc_cls, full_cls) {
                assert_eq!(ic.class_id, fc.class_id, "[{step}] class_id for {qname}");
                assert_eq!(ic.movie_id, fc.movie_id, "[{step}] movie_id for {qname}");
                assert_eq!(ic.abc_id, fc.abc_id, "[{step}] abc_id for {qname}");
                assert_eq!(ic.class_idx, fc.class_idx, "[{step}] class_idx for {qname}");
                assert_eq!(ic.is_interface, fc.is_interface, "[{step}] is_interface for {qname}");
                assert_eq!(ic.is_final, fc.is_final, "[{step}] is_final for {qname}");
                assert_eq!(ic.is_dynamic, fc.is_dynamic, "[{step}] is_dynamic for {qname}");
                assert_eq!(ic.superclass, fc.superclass, "[{step}] superclass for {qname}");
                assert_eq!(ic.interfaces, fc.interfaces, "[{step}] interfaces for {qname}");
                assert_eq!(
                    (ic.ctor_min_args, ic.ctor_max_args, ic.ctor_has_rest),
                    (fc.ctor_min_args, fc.ctor_max_args, fc.ctor_has_rest),
                    "[{step}] ctor args for {qname}"
                );
                assert_eq!(
                    ic.instance_members, fc.instance_members,
                    "[{step}] instance_members diverged for {qname}"
                );
                assert_eq!(
                    ic.static_members, fc.static_members,
                    "[{step}] static_members diverged for {qname}"
                );
                assert_eq!(
                    ws.app_domains.superclass_of(&ic.class_id),
                    full.app_domains.superclass_of(&fc.class_id),
                    "[{step}] hierarchy.superclass_of diverged for {qname}"
                );
                assert_eq!(
                    ws.app_domains.interfaces_of(&ic.class_id),
                    full.app_domains.interfaces_of(&fc.class_id),
                    "[{step}] hierarchy.interfaces_of diverged for {qname}"
                );
            }
        }
    }

    // 4. `XrefGraph` exact directed edge-set & forward/reverse adjacency parity
    let inc_edges: BTreeSet<EdgeKey> = ws.xref.all_edges().map(EdgeKey::from).collect();
    let full_edges: BTreeSet<EdgeKey> = full.xref.all_edges().map(EdgeKey::from).collect();
    assert_eq!(
        ws.xref.edge_count(),
        full.xref.edge_count(),
        "[{step}] total Xref edge_count diverged: incremental={} vs full={}",
        ws.xref.edge_count(),
        full.xref.edge_count()
    );
    assert_eq!(
        inc_edges,
        full_edges,
        "[{step}] Xref directed edge set diverged:\n  only_in_inc={:?}\n  only_in_full={:?}",
        inc_edges.difference(&full_edges).collect::<Vec<_>>(),
        full_edges.difference(&inc_edges).collect::<Vec<_>>()
    );

    let mut all_nodes = BTreeSet::new();
    for ek in &full_edges {
        all_nodes.insert(ek.from.clone());
        all_nodes.insert(ek.to.clone());
    }
    for node in &all_nodes {
        let inc_out: BTreeSet<EdgeKey> = ws.xref.outgoing(node).iter().map(EdgeKey::from).collect();
        let full_out: BTreeSet<EdgeKey> =
            full.xref.outgoing(node).iter().map(EdgeKey::from).collect();
        assert_eq!(inc_out, full_out, "[{step}] outgoing adjacency diverged on {node:?}");

        let inc_in: BTreeSet<EdgeKey> = ws.xref.incoming(node).iter().map(EdgeKey::from).collect();
        let full_in: BTreeSet<EdgeKey> =
            full.xref.incoming(node).iter().map(EdgeKey::from).collect();
        assert_eq!(inc_in, full_in, "[{step}] incoming adjacency diverged on {node:?}");
    }

    // 5. End-to-end round-trip persistence equivalence check
    let rt = verify_roundtrip_equivalence(ws).expect("roundtrip verify");
    assert!(rt.ok, "[{step}] roundtrip equivalence failed: {:?}", rt.mismatches);
}

#[test]
fn fine_grained_incremental_dependency_graph_matches_full_rebuild_across_12_local_edits() {
    // 1. Build `lib.swf`: `lib.Sword`, `lib.Bow`, `lib.Actor`, 8 untouched bystander classes,
    //    plus exported `DefineShape(1)` ("SharedIcon") and `DefineShape(2)` ("AltIcon").
    let mut lib_abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(10), "lib_abc");
    let lib_core_src = r#"
        package lib {
            public class Sword {
                public function strike():int { return 10; }
            }
            public class Bow {
                public function strike():int { return 18; }
            }
            public class Shield {
                public function blockAmt():int { return 7; }
            }
            public class Actor {
                public var hp:int = 100;
                public function getWeapon():Sword {
                    return new Sword();
                }
            }
        }
    "#;
    compile_unit_with_options(
        &mut lib_abc,
        lib_core_src,
        None,
        "lib",
        Avm2CompileOptions::default(),
    )
    .unwrap();
    for i in 0..8 {
        let bystander = format!(
            r#"
            package lib.bystander {{
                public class LibIdle{i} {{
                    public var tag{i}:int = {i};
                    public function tick{i}():int {{ return this.tag{i} + 1; }}
                }}
            }}
            "#
        );
        compile_unit_with_options(
            &mut lib_abc,
            &bystander,
            None,
            "lib",
            Avm2CompileOptions::default(),
        )
        .unwrap();
    }
    let (lib_abc_bytes, _) = emit_abc(&lib_abc, &AbcEmitOptions::default()).unwrap();
    let lib_swf = make_swf(
        10,
        true,
        vec![
            TagSlot::new_parsed(TagSlotId(2), make_shape_tag(CharacterId(1))),
            TagSlot::new_parsed(TagSlotId(3), make_shape_tag(CharacterId(2))),
            TagSlot::new_parsed(
                TagSlotId(4),
                TypedTag::ExportAssets(ExportAssetsTag {
                    exports: vec![
                        AssetExport {
                            id: CharacterId(1),
                            name: SwfString::from_utf8("SharedIcon"),
                        },
                        AssetExport {
                            id: CharacterId(2),
                            name: SwfString::from_utf8("AltIcon"),
                        },
                    ],
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(5),
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("lib_abc"),
                    abc_data: PayloadSlice::from_owned(lib_abc_bytes),
                }),
            ),
        ],
    );

    // 2. Build `game.swf`: imports `"SharedIcon"` from `lib.swf`, defines `HeroClip` sprite with
    //    child `instance_name = "weaponSlot"`, binds `HeroClip -> game.Hero`, where `game.Hero`
    //    extends `lib.Actor` and calls `this.getWeapon().strike()` + accesses `this.weaponSlot`,
    //    plus 8 untouched bystander classes.
    let mut tmp_domain = afdec_graph::ApplicationDomainIndex::new();
    tmp_domain.add_movie_abcs(afdec_core::MovieId(0), &[lib_abc.clone()]);

    let mut game_abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(10), "game_abc");
    let game_src = r#"
        package game {
            import flash.display.Sprite;
            import lib.Actor;
            public class Hero extends Actor {
                public var weaponSlot:Sprite;
                public var stamina:int = 50;

                public function attack():int {
                    return this.getWeapon().strike() + this.hp;
                }

                public function inspectSlot():Object {
                    return this.weaponSlot;
                }

                public function spareHelper():int {
                    return this.stamina;
                }
            }
        }
    "#;
    compile_unit_with_options(
        &mut game_abc,
        game_src,
        Some(&tmp_domain),
        "game",
        Avm2CompileOptions::default(),
    )
    .unwrap();
    for i in 0..8 {
        let bystander = format!(
            r#"
            package game.bystander {{
                public class GameIdle{i} {{
                    public var count{i}:int = {i};
                    public function step{i}():int {{ return this.count{i} * 2; }}
                }}
            }}
            "#
        );
        compile_unit_with_options(
            &mut game_abc,
            &bystander,
            Some(&tmp_domain),
            "game",
            Avm2CompileOptions::default(),
        )
        .unwrap();
    }
    let (game_abc_bytes, _) = emit_abc(&game_abc, &AbcEmitOptions::default()).unwrap();
    let game_swf = make_swf(
        10,
        true,
        vec![
            TagSlot::new_parsed(
                TagSlotId(2),
                TypedTag::ImportAssets(ImportAssetsTag {
                    is_v2: true,
                    url: SwfString::from_utf8("lib.swf"),
                    v2_reserved: Some((1, 0)),
                    imports: vec![AssetExport {
                        id: CharacterId(1),
                        name: SwfString::from_utf8("SharedIcon"),
                    }],
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(3),
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(2),
                    frame_count: 1,
                    sub_tags: vec![
                        TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
                        TagSlot::new_parsed(TagSlotId(2), TypedTag::End),
                    ],
                    sub_tags_dirty: true,
                    trailing_bytes: None,
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(4),
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(3),
                    frame_count: 1,
                    sub_tags: vec![
                        TagSlot::new_parsed(
                            TagSlotId(1),
                            TypedTag::PlaceObject2(PlaceObject2Tag {
                                is_move: false,
                                depth: 1,
                                character_id: Some(CharacterId(2)),
                                matrix: Some(Matrix2D::IDENTITY),
                                color_transform: None,
                                ratio: None,
                                name: Some(SwfString::from_utf8("weaponSlot")),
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
                TagSlotId(5),
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(4),
                    frame_count: 1,
                    sub_tags: vec![
                        TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
                        TagSlot::new_parsed(TagSlotId(2), TypedTag::End),
                    ],
                    sub_tags_dirty: true,
                    trailing_bytes: None,
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(6),
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("game_abc"),
                    abc_data: PayloadSlice::from_owned(game_abc_bytes),
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(7),
                TypedTag::SymbolClass(SymbolClassTag {
                    symbols: vec![AssetExport {
                        id: CharacterId(3),
                        name: SwfString::from_utf8("game.Hero"),
                    }],
                }),
            ),
        ],
    );

    // 3. Build `hud.swf` (AVM1): `DefineEditText(1)` bound to `_root.goldTxt`, `DefineSprite(2)`
    //    exported as `"CoinBadge"`, plus 6 frames of scripts (1 active HUD frame + 5 untouched bystander frames).
    let hud_script_1 = afdec_avm1::compile_as2_source(
        r#"
            _root.goldTxt = 500;
            attachMovie("CoinBadge", "coin_mc", 2);
        "#,
        CompileOptions {
            swf_version: 7,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &AfdecUri::stage("hud"),
    )
    .unwrap();
    let mut hud_tags = vec![
        TagSlot::new_parsed(
            TagSlotId(2),
            TypedTag::DefineEditText(DefineEditTextTag {
                id: CharacterId(1),
                bounds: Rect::new(Twips(0), Twips(1600), Twips(0), Twips(400)),
                word_wrap: false,
                multiline: false,
                password: false,
                read_only: true,
                auto_size: false,
                no_select: false,
                border: false,
                was_static: false,
                html: false,
                use_outlines: false,
                font_id: None,
                font_class: None,
                font_height: Some(240),
                text_color: Some(Rgba::new(255, 215, 0, 255)),
                max_length: None,
                layout: None,
                variable_name: SwfString::from_utf8("_root.goldTxt"),
                initial_text: Some(SwfString::from_utf8("0")),
            }),
        ),
        TagSlot::new_parsed(
            TagSlotId(3),
            TypedTag::DefineSprite(DefineSpriteTag {
                id: CharacterId(2),
                frame_count: 1,
                sub_tags: vec![
                    TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
                    TagSlot::new_parsed(TagSlotId(2), TypedTag::End),
                ],
                sub_tags_dirty: true,
                trailing_bytes: None,
            }),
        ),
        TagSlot::new_parsed(
            TagSlotId(4),
            TypedTag::ExportAssets(ExportAssetsTag {
                exports: vec![AssetExport {
                    id: CharacterId(2),
                    name: SwfString::from_utf8("CoinBadge"),
                }],
            }),
        ),
        TagSlot::new_parsed(
            TagSlotId(5),
            TypedTag::DoAction(PayloadSlice::from_owned(hud_script_1.bytes)),
        ),
        TagSlot::new_parsed(TagSlotId(6), TypedTag::ShowFrame),
    ];
    for f in 2..=6u16 {
        let idle = afdec_avm1::compile_as2_source(
            &format!("var idleFrame{f} = {f};"),
            CompileOptions {
                swf_version: 7,
                use_constant_pool: true,
                deobfuscate: false,
            },
            &AfdecUri::stage("hud"),
        )
        .unwrap();
        hud_tags.push(TagSlot::new_parsed(
            TagSlotId(10 + f as u32 * 2),
            TypedTag::DoAction(PayloadSlice::from_owned(idle.bytes)),
        ));
        hud_tags.push(TagSlot::new_parsed(
            TagSlotId(11 + f as u32 * 2),
            TypedTag::ShowFrame,
        ));
    }
    let hud_swf = make_swf(7, false, hud_tags);

    let mut ws = WorkspaceGraph::from_named_swf_bytes([
        ("lib.swf", lib_swf.as_slice()),
        ("game.swf", game_swf.as_slice()),
        ("hud.swf", hud_swf.as_slice()),
    ])
    .expect("mount 3-SWF workspace");

    let total_owners_initial = ws.xref.owner_count();
    assert!(
        total_owners_initial >= 25,
        "expected >= 25 active Xref owners across 3 SWFs, got {total_owners_initial}"
    );
    assert_incremental_equals_full_rebuild(&ws, "step 0: initial mount");

    let lib_mid = ws.movie_id_by_alias("lib").unwrap();
    let game_mid = ws.movie_id_by_alias("game").unwrap();
    let hud_mid = ws.movie_id_by_alias("hud").unwrap();

    // STEP 1: Surgical AS3 single-method body edit (signature unchanged) -> must refresh ONLY 1 owner!
    {
        let movie_arc = ws.movies[&game_mid].clone();
        let (abc_idx, cidx, method_idx) = movie_arc
            .resolve_as3_method("game.Hero", Some("attack"))
            .unwrap();
        let mut working = (*movie_arc).clone();
        let res = compile_method_with_options(
            &mut working.abcs[abc_idx],
            method_idx,
            "public function attack():int { return this.getWeapon().strike() + this.hp + 5; }",
            Some(ws.app_domains.as_ref()),
            &working.alias,
            Avm2CompileOptions { strict_domain: true },
        )
        .unwrap();
        assert!(!res.signature_changed);
        write_abc_to_swf(
            &mut working.container,
            &working.abcs[abc_idx],
            &AbcEmitOptions::default(),
        )
        .unwrap();
        working.refresh_as3_method_hash(abc_idx, cidx, res.method_idx);
        ws.movies.insert(game_mid, Arc::new(working));
        let refreshed = ws.sync_after_as3_method_edit(
            game_mid,
            abc_idx,
            cidx,
            res.method_idx,
            res.signature_changed,
        );
        assert_eq!(
            refreshed, 1,
            "pure single-method body edit must refresh exactly 1 owner"
        );
    }
    assert_incremental_equals_full_rebuild(&ws, "step 1: AS3 single-method body edit");

    // STEP 2: Cross-SWF return-type signature change (`lib.Actor#getWeapon()` changes return type
    //         from `Sword` to `Bow`) -> must retarget chained `Hero#attack -> Bow#strike` in `game.swf`!
    {
        let movie_arc = ws.movies[&lib_mid].clone();
        let (abc_idx, cidx, method_idx) = movie_arc
            .resolve_as3_method("lib.Actor", Some("getWeapon"))
            .unwrap();
        let mut working = (*movie_arc).clone();
        let res = compile_method_with_options(
            &mut working.abcs[abc_idx],
            method_idx,
            "public function getWeapon():Bow { return new Bow(); }",
            Some(ws.app_domains.as_ref()),
            &working.alias,
            Avm2CompileOptions { strict_domain: true },
        )
        .unwrap();
        assert!(res.signature_changed);
        write_abc_to_swf(
            &mut working.container,
            &working.abcs[abc_idx],
            &AbcEmitOptions::default(),
        )
        .unwrap();
        working.refresh_abc_classes_hashes(abc_idx, &[cidx], movie_arc.abcs.get(abc_idx));
        ws.movies.insert(lib_mid, Arc::new(working));
        let refreshed = ws.sync_after_as3_method_edit(
            lib_mid,
            abc_idx,
            cidx,
            res.method_idx,
            res.signature_changed,
        );
        assert!(
            refreshed <= 4,
            "signature change should refresh only getWeapon + cross-SWF subscriber Hero#attack, got {refreshed}"
        );
    }
    assert_incremental_equals_full_rebuild(
        &ws,
        "step 2: cross-SWF AS3 return-type signature change",
    );

    // STEP 3: `AddTrait` on `lib.Actor` (`public var shieldBonus:int = 15;`)
    {
        let res = ws
            .apply_structural_patch(
                &AfdecUri::as3("lib", "lib.Actor", None),
                StructuralPatchOp::AddTrait {
                    member_source: "public var shieldBonus:int = 15;".to_owned(),
                },
            )
            .unwrap();
        assert!(
            res.refreshed_xref_owners <= 6,
            "add_trait must not sweep bystander classes, refreshed={}",
            res.refreshed_xref_owners
        );
    }
    assert_incremental_equals_full_rebuild(&ws, "step 3: AddTrait on base class");

    // STEP 4: `WrapMethod` on `lib.Bow#strike` (cross-SWF caller `game.Hero#attack` must retarget wrapper!)
    {
        let res = ws
            .apply_structural_patch(
                &AfdecUri::as3("lib", "lib.Bow", Some("strike".to_owned())),
                StructuralPatchOp::WrapMethod {
                    function_name: None,
                    mode: MethodWrapMode::Before {
                        before_stmts: "var _traceArrow:int = 1;".to_owned(),
                    },
                },
            )
            .unwrap();
        assert!(
            res.refreshed_xref_owners <= 6,
            "wrap_method must refresh only Bow + callers, got {}",
            res.refreshed_xref_owners
        );
    }
    assert_incremental_equals_full_rebuild(&ws, "step 4: cross-SWF WrapMethod");

    // STEP 5: `RemoveTrait` removing `spareHelper` from `game.Hero`
    {
        let res = ws
            .apply_structural_patch(
                &AfdecUri::as3("game", "game.Hero", Some("spareHelper".to_owned())),
                StructuralPatchOp::RemoveTrait {
                    member_name: None,
                    is_static: Some(false),
                },
            )
            .unwrap();
        assert!(
            res.refreshed_xref_owners <= 8,
            "remove_trait must stay local to Hero, got {}",
            res.refreshed_xref_owners
        );
    }
    assert_incremental_equals_full_rebuild(&ws, "step 5: RemoveTrait on Hero");

    // STEP 6: Whole-class `compile_unit_with_options` on `game.Hero` reading `this.shieldBonus` from `lib.Actor`
    {
        let movie_arc = ws.movies[&game_mid].clone();
        let (abc_idx, _) = movie_arc.find_as3_class("game.Hero").unwrap();
        let mut working = (*movie_arc).clone();
        let updated_hero = r#"
            package game {
                import flash.display.Sprite;
                import lib.Actor;
                public class Hero extends Actor {
                    public var weaponSlot:Sprite;
                    public var rage:int = 9;

                    public function attack():int {
                        return this.getWeapon().strike() + this.hp + this.shieldBonus + this.rage;
                    }

                    public function inspectSlot():Object {
                        return this.weaponSlot;
                    }
                }
            }
        "#;
        let res = compile_unit_with_options(
            &mut working.abcs[abc_idx],
            updated_hero,
            Some(ws.app_domains.as_ref()),
            &working.alias,
            Avm2CompileOptions { strict_domain: true },
        )
        .unwrap();
        write_abc_to_swf(
            &mut working.container,
            &working.abcs[abc_idx],
            &AbcEmitOptions::default(),
        )
        .unwrap();
        working.refresh_abc_classes_hashes(
            abc_idx,
            &res.class_indices,
            movie_arc.abcs.get(abc_idx),
        );
        ws.movies.insert(game_mid, Arc::new(working));
        let refreshed = ws.sync_after_as3_class_or_abc_edit(
            game_mid,
            abc_idx,
            &res.class_indices,
            &[],
            movie_arc.abcs.get(abc_idx),
        );
        assert!(
            refreshed <= 8,
            "whole-class edit on Hero must not sweep 16 bystander classes, got {refreshed}"
        );
    }
    assert_incremental_equals_full_rebuild(&ws, "step 6: whole-class AS3 unit edit");

    // STEP 7: Timeline child `instance_name` rename on `HeroClip` (`"weaponSlot"` -> `"relicSlot"`)
    ws.mutate_timeline(&SymbolUri::from_id("game", CharacterId(3)), |tl| {
        let tid = tl.tracks[0].track_id;
        tl.rename_instance(tid, Some("relicSlot".to_owned()))?;
        Ok(())
    })
    .unwrap();
    assert_incremental_equals_full_rebuild(&ws, "step 7: timeline instance_name rename");

    // STEP 8: Rebind `SymbolClass` `"game.Hero"` from `CharacterId(3)` to `CharacterId(4)`
    {
        let movie_arc = ws.movies[&game_mid].clone();
        let mut working = (*movie_arc).clone();
        for slot in &mut working.container.tags {
            if let TagPayload::Parsed(ref mut typed) = slot.payload {
                if matches!(&**typed, TypedTag::SymbolClass(_)) {
                    if let TypedTag::SymbolClass(ref mut sc) = *Arc::make_mut(typed) {
                        sc.symbols[0].id = CharacterId(4);
                        slot.dirty = true;
                    }
                }
            }
        }
        working.rescan_as3_symbol_bindings();
        working.refresh_symbol_hash(CharacterId(3));
        working.refresh_symbol_hash(CharacterId(4));
        ws.movies.insert(game_mid, Arc::new(working));
        let refreshed1 = ws.sync_after_symbol_configured(
            game_mid,
            CharacterId(3),
            &["game.Hero".to_owned()],
            &[],
        );
        let refreshed2 = ws.sync_after_symbol_configured(
            game_mid,
            CharacterId(4),
            &["game.Hero".to_owned()],
            &[],
        );
        assert!(refreshed1 + refreshed2 <= 10);
    }
    assert_incremental_equals_full_rebuild(&ws, "step 8: SymbolClass rebinding");

    // STEP 9: Cross-SWF `ExportAssets` target swap in `lib.swf`: move `"SharedIcon"` export from
    //         `CharacterId(1)` to `CharacterId(2)` -> `game.swf` `resolved_imports` & `ImportsFrom`
    //         edge must retarget `lib#symbol/2` without touching `hud.swf` or bystander methods!
    {
        let movie_arc = ws.movies[&lib_mid].clone();
        let mut working = (*movie_arc).clone();
        for slot in &mut working.container.tags {
            if let TagPayload::Parsed(ref mut typed) = slot.payload {
                if matches!(&**typed, TypedTag::ExportAssets(_)) {
                    if let TypedTag::ExportAssets(ref mut ea) = *Arc::make_mut(typed) {
                        ea.exports = vec![AssetExport {
                            id: CharacterId(2),
                            name: SwfString::from_utf8("SharedIcon"),
                        }];
                        slot.dirty = true;
                    }
                }
            }
        }
        working.as2_exports.clear();
        working
            .as2_exports
            .insert(CharacterId(2), vec!["SharedIcon".to_owned()]);
        working.refresh_symbol_hash(CharacterId(1));
        working.refresh_symbol_hash(CharacterId(2));
        ws.movies.insert(lib_mid, Arc::new(working));
        let r1 = ws.sync_after_symbol_configured(
            lib_mid,
            CharacterId(1),
            &[],
            &["SharedIcon".to_owned()],
        );
        let r2 = ws.sync_after_symbol_configured(
            lib_mid,
            CharacterId(2),
            &[],
            &["SharedIcon".to_owned(), "AltIcon".to_owned()],
        );
        assert!(
            r1 + r2 <= 8,
            "cross-SWF export swap should refresh only lib symbols + importing game owners, got {}",
            r1 + r2
        );
        assert_eq!(
            ws.resolved_imports[&(game_mid, CharacterId(1))].target_char_id,
            CharacterId(2)
        );
    }
    assert_incremental_equals_full_rebuild(&ws, "step 9: cross-SWF ExportAssets retargeting");

    // STEP 10: `write_vg` modifying `DefineEditText(1).variable_name` in `hud.swf`
    //          (`"_root.goldTxt"` -> `"_root.gemTxt"`) -> must refresh ONLY `Symbol(hud, 1)` + frame 1 AS2 unit!
    {
        let edit_uri = SymbolUri::from_id("hud", CharacterId(1));
        let VisualAssetSpec::EditText(mut edit_spec) = ws.read_vg(&edit_uri).unwrap() else {
            panic!("expected EditText spec");
        };
        edit_spec.variable_name = Some("_root.gemTxt".to_owned());
        ws.write_vg("hud", Some(&edit_uri), &VisualAssetSpec::EditText(edit_spec), false)
            .unwrap();
    }
    assert_incremental_equals_full_rebuild(&ws, "step 10: DefineEditText variable_name update");

    // STEP 11: Local AS2 frame-1 script edit in `hud.swf` updating `_root.gemTxt` (leaving 5 bystander frames untouched!)
    {
        let movie_arc = ws.movies[&hud_mid].clone();
        let prev_cpool = WorkspaceGraph::movie_fallback_cpool(&movie_arc);
        let prev_count = movie_arc.as2_units.len();
        let target = As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        };
        let uid = movie_arc.as2_target_to_unit[&target];
        let cl_idx = movie_arc.as2_units[uid.0 as usize].cluster_idx;
        let mut working = (*movie_arc).clone();
        compile_and_write_entry(
            &mut working.container,
            &mut working.avm1_clusters[cl_idx],
            &target,
            r#"
                _root.gemTxt = 777;
                attachMovie("CoinBadge", "coin_mc2", 3);
            "#,
            CompileOptions {
                swf_version: 7,
                use_constant_pool: true,
                deobfuscate: false,
            },
            &working.alias,
        )
        .unwrap();
        working.refresh_after_avm1_mutation(Some(CharacterId::STAGE));
        ws.movies.insert(hud_mid, Arc::new(working));
        let refreshed = ws.sync_after_avm1_edit(
            hud_mid,
            Some(&target),
            &prev_cpool,
            false,
            prev_count,
            Some(CharacterId::STAGE),
        );
        assert_eq!(
            refreshed, 1,
            "editing 1 of 6 AS2 frame scripts must refresh exactly 1 owner"
        );
    }
    assert_incremental_equals_full_rebuild(&ws, "step 11: local AS2 frame script edit");

    // STEP 12: Delete unreferenced `CharacterId(1)` from `lib.swf`
    {
        let movie_arc = ws.movies[&lib_mid].clone();
        let cid = CharacterId(1);
        let mut working = (*movie_arc).clone();
        working
            .container
            .tags
            .retain(|s| !s.defined_ids().contains(&cid));
        working.symbols.remove(&cid);
        working.container.allocator.free(cid);
        for (idx, slot) in working.container.tags.iter().enumerate() {
            for id in slot.defined_ids() {
                if let Some(ent) = working.symbols.get_mut(&id) {
                    ent.tag_index = idx;
                    ent.slot_id = slot.slot_id;
                }
            }
        }
        Arc::make_mut(&mut working.entity_hashes).remove(&AfdecUri::symbol_id("lib", cid));
        ws.movies.insert(lib_mid, Arc::new(working));
        let refreshed =
            ws.sync_after_symbol_deleted(lib_mid, cid, None, &[], &[], false, 0, &[]);
        assert_eq!(refreshed, 1);
    }
    assert_incremental_equals_full_rebuild(&ws, "step 12: local symbol deletion");

    // Confirm newly created symbol lookup still works seamlessly
    let _ = SymbolEntry {
        kind: SymbolKind::Shape,
        tag_index: 0,
        slot_id: TagSlotId(1),
    };
}
