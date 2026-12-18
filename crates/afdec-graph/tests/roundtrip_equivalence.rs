//! P0-3 Independent Round-Trip Semantic Equivalence & Constant-Pool-Order-Insensitive
//! Canonical Fingerprint Test Suite (`crates/afdec-graph/src/canonical.rs`).
//!
//! Covers:
//! 1. Constant-pool `u30` index reordering & `compact_pools: true` varint-width invariance
//!    (including colliding `PrivateNs` intra-pool equivalence-class preservation).
//! 2. AS3 single-method edit, default-parameter value edit, whole-class edit, and structural patches.
//! 3. AS2 script modification, frame-script injection, and `ActionConstantPool` layout invariance.
//! 4. Same-batch: add bitmap + binary assets, create sprite with 9-slice `DefineScalingGrid`,
//!    place visual child, and rename export linkage & timeline instance name.
//! 5. Timeline `BlendModeSpec` and `FilterSpec` (`Glow`, `DropShadow`) keyframe edits.
//! 6. Symbol deletion and CoW revision branch switching (`branch_a` / `branch_b` / `base`)
//!    followed by `emit_swf -> re-parse -> semantic graph compare` 100% equivalence.
//! 7. Pinpointed structured `RoundtripMismatch` diagnostics (`uri` + `field`) upon deliberate desync.

use afdec_avm1::action::{encode_actions, Action, PushValue};
use afdec_avm1::{compile_and_write_entry, Avm1String, CompileOptions};
use afdec_avm2::codec::{
    emit_abc, parse_abc_standalone, write_abc_to_swf, AbcEmitOptions,
};
use afdec_avm2::compile::{
    compile_method_with_options, compile_unit_with_options, Avm2CompileOptions,
};
use afdec_avm2::pool::{MultinameInfo, NamespaceInfo, NamespaceKind};
use afdec_avm2::{AbcFileSnapshot, ConstantKind, InstanceFlags, OptionDetail, TraitAttr, TraitData, TraitInfo};
use afdec_core::{
    AbcId, AfdecUri, As2Target, CharacterId, Fixed16, Fixed8, Matrix2D, MovieId, Rect, Rgba,
    SymbolUri, TagSlotId, Twips,
};
use afdec_graph::{
    canonical_as2_unit_fingerprint, canonical_as3_class_fingerprint,
    canonical_as3_method_fingerprint, canonical_scaling_grid_fingerprint,
    canonical_symbol_card_fingerprint, canonical_timeline_fingerprint,
    canonical_visual_fingerprint, collect_workspace_canonical_fingerprints,
    verify_roundtrip_equivalence, verify_roundtrip_equivalence_with_options, BlendModeSpec,
    FilterSpec, FrameInjectPlacement, MethodWrapMode, MovieSnapshot, RoundtripMismatchCategory,
    StructuralPatchOp, SymbolEntry, SymbolKind, TimelineLifter, TrackKeyframe, WorkspaceGraph,
    XrefEdge, XrefEdgeKind, XrefNodeId,
};
use afdec_swf::tag::{
    AssetExport, DefineBinaryDataTag, DefineBitsLosslessTag, DefineEditTextTag,
    DefineScalingGridTag, DefineSpriteTag, DoAbc2Tag, DoInitActionTag, ExportAssetsTag,
    FileAttributesTag, PlaceObject2Tag, SymbolClassTag,
};
use afdec_swf::{
    compress_zlib_payload, emit_swf, tag_code, CharacterIdAllocator, Compression, EmitOptions,
    PayloadSlice, RawSwfBuffer, SwfContainer, SwfHeader, SwfString, TagPayload, TagSlot, TypedTag,
};
use std::sync::Arc;

fn build_swf_bytes(version: u8, as3: bool, mut tags: Vec<TagSlot>) -> Vec<u8> {
    let mut full_tags = Vec::with_capacity(tags.len() + 2);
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
            frame_size: Rect::new(Twips(0), Twips(12000), Twips(0), Twips(8000)),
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

fn compile_abc_tag(slot_id: TagSlotId, name: &str, sources: &[&str]) -> DoAbc2Tag {
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), slot_id, name);
    for src in sources {
        compile_unit_with_options(&mut abc, src, None, "main", Avm2CompileOptions::default())
            .expect("compile synthetic AS3 unit");
    }
    let (abc_bytes, _) = emit_abc(&abc, &AbcEmitOptions::default()).expect("emit ABC");
    DoAbc2Tag {
        flags: 1,
        name: SwfString::from_utf8(name),
        abc_data: PayloadSlice::from_owned(abc_bytes),
    }
}

#[test]
fn canonical_as3_fingerprint_is_invariant_to_u30_pool_reordering_and_preserves_private_ns_classes()
{
    let mut bloated = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(1), "frame1");
    // Pre-seed >140 unused strings and ints so all subsequent real class/method indices sit > 128
    // (forcing 2-byte LEB128 `u30` operands that shrink to 1-byte operands after `compact_pools`!).
    {
        let cpool = Arc::make_mut(&mut bloated.cpool);
        for i in 0..150 {
            cpool
                .intern_string(format!("__dead_pad_str_{i}__"))
                .unwrap();
            cpool.intern_int(100_000 + i).unwrap();
        }
    }

    let vault_src = r#"
        package pkg {
            public class Vault {
                public var reserve:int = 500;

                public function compute(amount:int = 10, label:String = "gold"):int {
                    var total:int = this.reserve + amount;
                    try {
                        if (label == "gold") {
                            total = total + 77;
                        } else {
                            total = total - 3;
                        }
                    } catch (err:Error) {
                        total = 0;
                    }
                    return total;
                }
            }
        }
    "#;
    compile_unit_with_options(
        &mut bloated,
        vault_src,
        None,
        "main",
        Avm2CompileOptions::default(),
    )
    .expect("compile Vault into bloated pool");

    // Append two colliding PrivateNs slots with the exact same name `"priv"` to verify
    // intra-pool PrivateNs equivalence-class distinction AND pool-compaction invariance.
    let (mn_a, mn_b, int_qname, val_11, val_22) = {
        let cpool = Arc::make_mut(&mut bloated.cpool);
        let priv_str = cpool.intern_string("pkg:Vault").unwrap();
        let priv_ns_a = cpool
            .intern_namespace(NamespaceInfo {
                kind: NamespaceKind::PrivateNs,
                name: priv_str,
            })
            .unwrap();
        let priv_ns_b = cpool
            .intern_namespace(NamespaceInfo {
                kind: NamespaceKind::PrivateNs,
                name: priv_str,
            })
            .unwrap();
        assert_ne!(priv_ns_a, priv_ns_b);
        let secret_name = cpool.intern_string("secretSlot").unwrap();
        let int_qname = cpool
            .intern_qname(NamespaceKind::PackageNamespace, "", "int")
            .unwrap();
        let mn_a = cpool
            .intern_multiname(MultinameInfo::QName {
                ns: priv_ns_a,
                name: secret_name,
            })
            .unwrap();
        let mn_b = cpool
            .intern_multiname(MultinameInfo::QName {
                ns: priv_ns_b,
                name: secret_name,
            })
            .unwrap();
        let val_11 = cpool.intern_int(11).unwrap();
        let val_22 = cpool.intern_int(22).unwrap();
        (mn_a, mn_b, int_qname, val_11, val_22)
    };

    Arc::make_mut(&mut bloated.instances[0]).traits.push(TraitInfo {
        name: mn_a,
        attr: TraitAttr::empty(),
        data: TraitData::Slot {
            slot_id: 0,
            type_name: int_qname,
            vindex: val_11,
            vkind: Some(ConstantKind::Int),
        },
        metadata: None,
    });
    Arc::make_mut(&mut bloated.instances[0]).traits.push(TraitInfo {
        name: mn_b,
        attr: TraitAttr::empty(),
        data: TraitData::Slot {
            slot_id: 0,
            type_name: int_qname,
            vindex: val_22,
            vkind: Some(ConstantKind::Int),
        },
        metadata: None,
    });
    assert!(
        !bloated.instances[0]
            .flags
            .contains(InstanceFlags::CLASS_INTERFACE)
    );

    let (uncompacted_bytes, _) =
        emit_abc(&bloated, &AbcEmitOptions { compact_pools: false }).expect("emit uncompacted");
    let (compacted_bytes, stats) =
        emit_abc(&bloated, &AbcEmitOptions { compact_pools: true }).expect("emit compacted");
    assert!(
        compacted_bytes.len() < uncompacted_bytes.len(),
        "pool compaction must strip the 150 dead strings/ints ({} vs {})",
        compacted_bytes.len(),
        uncompacted_bytes.len()
    );
    assert!(stats.pools_compacted);

    let abc_uncompacted =
        parse_abc_standalone(AbcId(0), &uncompacted_bytes).expect("parse uncompacted");
    let abc_compacted =
        parse_abc_standalone(AbcId(0), &compacted_bytes).expect("parse compacted");

    // 1. Canonical class & method fingerprints MUST match 100% despite u30 renumbering & branch relocation!
    let cls_fp_before = canonical_as3_class_fingerprint(&abc_uncompacted, 0).unwrap();
    let cls_fp_after = canonical_as3_class_fingerprint(&abc_compacted, 0).unwrap();
    assert_eq!(
        cls_fp_before, cls_fp_after,
        "canonical AS3 class fingerprint must be invariant to u30 constant-pool compaction"
    );
    for midx in 0..abc_uncompacted.methods.len() as u32 {
        assert_eq!(
            canonical_as3_method_fingerprint(&abc_uncompacted, midx),
            canonical_as3_method_fingerprint(&abc_compacted, midx),
            "canonical AS3 method #{midx} fingerprint must be invariant to u30 pool compaction"
        );
    }

    // 2. Meanwhile, raw optimistic-lock `entity_hashes` MUST differ (confirming `expected_hash` remains untouched).
    let swf_before = build_swf_bytes(
        10,
        true,
        vec![TagSlot::new_parsed(
            TagSlotId(2),
            TypedTag::DoAbc2(DoAbc2Tag {
                flags: 1,
                name: SwfString::from_utf8("frame1"),
                abc_data: PayloadSlice::from_owned(uncompacted_bytes),
            }),
        )],
    );
    let swf_after = build_swf_bytes(
        10,
        true,
        vec![TagSlot::new_parsed(
            TagSlotId(2),
            TypedTag::DoAbc2(DoAbc2Tag {
                flags: 1,
                name: SwfString::from_utf8("frame1"),
                abc_data: PayloadSlice::from_owned(compacted_bytes),
            }),
        )],
    );
    let ws_before = WorkspaceGraph::from_swf_bytes("main", &swf_before).unwrap();
    let ws_after = WorkspaceGraph::from_swf_bytes("main", &swf_after).unwrap();
    let vault_uri = AfdecUri::as3("main", "pkg.Vault", Some("compute".to_owned()));
    assert_ne!(
        ws_before.movie_by_alias("main").unwrap().entity_hashes[&vault_uri].content_hash,
        ws_after.movie_by_alias("main").unwrap().entity_hashes[&vault_uri].content_hash,
        "optimistic-lock abc_hash intentionally reflects raw u30 layout"
    );
    assert_eq!(
        collect_workspace_canonical_fingerprints(&ws_before).unwrap(),
        collect_workspace_canonical_fingerprints(&ws_after).unwrap(),
        "workspace-wide canonical fingerprints must be 100% identical across constant-pool compaction"
    );

    // 3. Collapsing the two distinct `PrivateNs` slots onto the SAME `PrivateNs` slot must change the canonical hash!
    let mut collapsed = abc_compacted.clone();
    let first_priv_mn = collapsed.instances[0].traits[1].name;
    Arc::make_mut(&mut collapsed.instances[0]).traits[2].name = first_priv_mn;
    assert_ne!(
        cls_fp_after,
        canonical_as3_class_fingerprint(&collapsed, 0).unwrap(),
        "merging two distinct PrivateNs equivalence classes must produce a distinct canonical fingerprint"
    );

    // 4. Changing an optional parameter default value (`10` -> `20`) must change the canonical method & class hash!
    let mut opt_changed = abc_compacted.clone();
    let idx_20 = Arc::make_mut(&mut opt_changed.cpool).intern_int(20).unwrap();
    for m in &mut opt_changed.methods {
        if m.options.is_some() {
            let mm = Arc::make_mut(m);
            if let Some(ref mut opts) = mm.options {
                opts[0] = OptionDetail {
                    val: idx_20,
                    kind: ConstantKind::Int,
                };
            }
        }
    }
    assert_ne!(
        cls_fp_after,
        canonical_as3_class_fingerprint(&opt_changed, 0).unwrap(),
        "modifying default parameter constant must change canonical class fingerprint"
    );
}

#[test]
fn roundtrip_as3_single_method_whole_class_and_default_param_edits() {
    let weapon_src = r#"
        package pkg {
            public class Weapon {
                public var power:int = 15;
                public function strike(mult:int = 2):int {
                    return this.power * mult;
                }
            }
        }
    "#;
    let hero_src = r#"
        package pkg {
            public class Hero {
                public var baseAtk:int = 10;
                public function calcDamage(w:Weapon, bonus:int = 5):int {
                    return this.baseAtk + w.strike(2) + bonus;
                }
            }
        }
    "#;
    let swf = build_swf_bytes(
        10,
        true,
        vec![TagSlot::new_parsed(
            TagSlotId(2),
            TypedTag::DoAbc2(compile_abc_tag(
                TagSlotId(2),
                "frame1",
                &[weapon_src, hero_src],
            )),
        )],
    );
    let mut ws = WorkspaceGraph::from_swf_bytes("main", &swf).expect("mount AS3 SWF");
    let rep0 = verify_roundtrip_equivalence(&ws).expect("initial roundtrip");
    assert!(rep0.ok, "initial roundtrip mismatches: {:?}", rep0.mismatches);

    // Step 1: Surgical single-method edit + default parameter modification (`bonus:int = 5` -> `bonus:int = 25`)
    {
        let mid = ws.movie_id_by_alias("main").unwrap();
        let movie_arc = ws.movies.get(&mid).unwrap().clone();
        let (abc_idx, cidx, method_idx) = movie_arc
            .resolve_as3_method("pkg.Hero", Some("calcDamage"))
            .unwrap();
        let mut working = (*movie_arc).clone();
        let new_method_src = r#"
            public function calcDamage(w:Weapon, bonus:int = 25):int {
                return this.baseAtk * 2 + w.strike(3) + bonus;
            }
        "#;
        let res = compile_method_with_options(
            &mut working.abcs[abc_idx],
            method_idx,
            new_method_src,
            Some(ws.app_domains.as_ref()),
            &working.alias,
            Avm2CompileOptions { strict_domain: true },
        )
        .expect("surgical method compile with updated default param");
        write_abc_to_swf(
            &mut working.container,
            &working.abcs[abc_idx],
            &AbcEmitOptions::default(),
        )
        .unwrap();
        working.refresh_abc_classes_hashes(abc_idx, &[cidx], movie_arc.abcs.get(abc_idx));
        ws.movies.insert(mid, Arc::new(working));
        ws.sync_after_as3_method_edit(mid, abc_idx, cidx, res.method_idx, res.signature_changed);
    }
    let rep1 = verify_roundtrip_equivalence(&ws).expect("after single-method + default-param edit");
    assert!(rep1.ok, "mismatches: {:?}", rep1.mismatches);
    let rep1_compact =
        verify_roundtrip_equivalence_with_options(&ws, &EmitOptions::default(), true)
            .expect("compacted pool roundtrip");
    assert!(rep1_compact.ok, "compacted mismatches: {:?}", rep1_compact.mismatches);

    // Step 2: Whole-class edit (adding traits, updating constructor & methods)
    {
        let mid = ws.movie_id_by_alias("main").unwrap();
        let movie_arc = ws.movies.get(&mid).unwrap().clone();
        let (abc_idx, _) = movie_arc.find_as3_class("pkg.Hero").unwrap();
        let mut working = (*movie_arc).clone();
        let updated_hero_unit = r#"
            package pkg {
                public class Hero {
                    public var baseAtk:int = 30;
                    public var critBonus:int = 12;

                    public function calcDamage(w:Weapon, bonus:int = 40):int {
                        return this.totalBase() + w.strike(4) + bonus;
                    }

                    public function totalBase():int {
                        return this.baseAtk + this.critBonus;
                    }
                }
            }
        "#;
        let res = compile_unit_with_options(
            &mut working.abcs[abc_idx],
            updated_hero_unit,
            Some(ws.app_domains.as_ref()),
            &working.alias,
            Avm2CompileOptions { strict_domain: true },
        )
        .expect("whole-class compile");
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
        ws.movies.insert(mid, Arc::new(working));
        ws.sync_after_as3_class_or_abc_edit(
            mid,
            abc_idx,
            &res.class_indices,
            &[],
            movie_arc.abcs.get(abc_idx),
        );
    }
    let rep2 = verify_roundtrip_equivalence(&ws).expect("after whole-class edit");
    assert!(rep2.ok, "mismatches: {:?}", rep2.mismatches);

    // Step 3: Structural micro-patches (AddTrait + WrapMethod + RemoveTrait)
    ws.apply_structural_patch(
        &AfdecUri::as3("main", "pkg.Weapon", None),
        StructuralPatchOp::AddTrait {
            member_source: "public var durability:int = 100;".to_owned(),
        },
    )
    .expect("add_trait");
    ws.apply_structural_patch(
        &AfdecUri::as3("main", "pkg.Weapon", Some("strike".to_owned())),
        StructuralPatchOp::WrapMethod {
            function_name: None,
            mode: MethodWrapMode::Before {
                before_stmts: "this.durability = this.durability - 1;".to_owned(),
            },
        },
    )
    .expect("wrap_method");
    let rep3 = verify_roundtrip_equivalence(&ws).expect("after add_trait + wrap_method");
    assert!(rep3.ok, "mismatches: {:?}", rep3.mismatches);
}

#[test]
fn roundtrip_as2_script_modification_and_cpool_reordering_invariance() {
    // Verify canonical_as2_unit_fingerprint invariance between ConstantPool+Constant8 vs Constant16 vs inline String
    let actions_cpool_a = encode_actions(&[
        Action::ConstantPool(vec![
            Avm1String::from_utf8("gold"),
            Avm1String::from_utf8("bonus"),
        ]),
        Action::Push(vec![PushValue::Constant8(0), PushValue::Int(100)]),
        Action::SetVariable,
        Action::Push(vec![PushValue::Constant8(1), PushValue::Int(25)]),
        Action::SetVariable,
        Action::End,
    ])
    .unwrap();
    let actions_cpool_reordered = encode_actions(&[
        Action::ConstantPool(vec![
            Avm1String::from_utf8("unused_padding"),
            Avm1String::from_utf8("bonus"),
            Avm1String::from_utf8("gold"),
        ]),
        Action::Push(vec![PushValue::Constant16(2), PushValue::Int(100)]),
        Action::SetVariable,
        Action::Push(vec![
            PushValue::String(Avm1String::from_utf8("bonus")),
            PushValue::Int(25),
        ]),
        Action::SetVariable,
        Action::End,
    ])
    .unwrap();

    let swf_a = build_swf_bytes(
        7,
        false,
        vec![TagSlot::new_parsed(
            TagSlotId(2),
            TypedTag::DoAction(PayloadSlice::from_owned(actions_cpool_a.clone())),
        )],
    );
    let swf_b = build_swf_bytes(
        7,
        false,
        vec![TagSlot::new_parsed(
            TagSlotId(2),
            TypedTag::DoAction(PayloadSlice::from_owned(actions_cpool_reordered)),
        )],
    );
    let snap_a = MovieSnapshot::from_swf_bytes(MovieId(0), "main".to_owned(), None, &swf_a).unwrap();
    let snap_b = MovieSnapshot::from_swf_bytes(MovieId(0), "main".to_owned(), None, &swf_b).unwrap();
    assert_eq!(
        canonical_as2_unit_fingerprint(&snap_a, snap_a.as2_units[0].unit_id),
        canonical_as2_unit_fingerprint(&snap_b, snap_b.as2_units[0].unit_id),
        "AS2 canonical fingerprint must be invariant to ConstantPool reordering & Constant8/16/String form"
    );

    // Now test full AS2 SWF editing + frame script injection -> roundtrip equivalence
    let edit_txt = DefineEditTextTag {
        id: CharacterId(1),
        bounds: Rect::new(Twips(0), Twips(2000), Twips(0), Twips(400)),
        word_wrap: false,
        multiline: false,
        password: false,
        read_only: true,
        auto_size: false,
        no_select: false,
        border: true,
        was_static: false,
        html: false,
        use_outlines: false,
        font_id: None,
        font_class: None,
        font_height: Some(240),
        text_color: Some(Rgba::new(255, 255, 255, 255)),
        max_length: None,
        layout: None,
        variable_name: SwfString::from_utf8("_root.scoreTxt"),
        initial_text: Some(SwfString::from_utf8("0")),
    };
    let coin_sprite = DefineSpriteTag {
        id: CharacterId(2),
        frame_count: 1,
        sub_tags: vec![
            TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::End),
        ],
        sub_tags_dirty: true,
        trailing_bytes: None,
    };
    let swf_as2 = build_swf_bytes(
        7,
        false,
        vec![
            TagSlot::new_parsed(TagSlotId(2), TypedTag::DefineEditText(edit_txt)),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::DefineSprite(coin_sprite)),
            TagSlot::new_parsed(
                TagSlotId(4),
                TypedTag::ExportAssets(ExportAssetsTag {
                    exports: vec![AssetExport {
                        id: CharacterId(2),
                        name: SwfString::from_utf8("CoinClip"),
                    }],
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(5),
                TypedTag::DoInitAction(DoInitActionTag {
                    sprite_id: CharacterId(2),
                    actions: PayloadSlice::from_owned(actions_cpool_a.clone()),
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(6),
                TypedTag::DoAction(PayloadSlice::from_owned(actions_cpool_a)),
            ),
        ],
    );

    let mut ws = WorkspaceGraph::from_swf_bytes("main", &swf_as2).expect("mount AS2 SWF");
    assert!(verify_roundtrip_equivalence(&ws).unwrap().ok);

    // Edit root frame 1 AS2 script to update `_root.scoreTxt` and call `attachMovie("CoinClip", ...)`
    {
        let mid = ws.movie_id_by_alias("main").unwrap();
        let movie_arc = ws.movies.get(&mid).unwrap().clone();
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
                var coins = 999;
                _root.scoreTxt = coins;
                attachMovie("CoinClip", "coin1", 10);
            "#,
            CompileOptions {
                swf_version: 7,
                use_constant_pool: true,
                deobfuscate: false,
            },
            &working.alias,
        )
        .expect("compile AS2 script");
        working.refresh_after_avm1_mutation(Some(CharacterId::STAGE));
        ws.movies.insert(mid, Arc::new(working));
        ws.sync_after_avm1_edit(
            mid,
            Some(&target),
            &prev_cpool,
            false,
            prev_count,
            Some(CharacterId::STAGE),
        );
    }

    // Also inject a frame script onto CoinClip (DefineSprite 2)
    ws.apply_structural_patch(
        &AfdecUri::symbol_id("main", CharacterId(2)),
        StructuralPatchOp::InjectFrameScript {
            frame: 1,
            placement: FrameInjectPlacement::Append,
            source: "stop();".to_owned(),
        },
    )
    .expect("inject AS2 sprite frame script");

    let rep = verify_roundtrip_equivalence(&ws).expect("AS2 roundtrip check");
    assert!(rep.ok, "AS2 roundtrip mismatches: {:?}", rep.mismatches);
}

#[test]
fn roundtrip_same_batch_add_assets_create_sprite_with_scaling_grid_and_rename() {
    let base_swf = build_swf_bytes(10, true, Vec::new());
    let mut ws = WorkspaceGraph::from_swf_bytes("main", &base_swf).expect("mount base SWF");

    // 1. Author a visual SVG shape symbol (`write_svg`)
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80">
        <rect x="0" y="0" width="120" height="80" fill="#2b579a" stroke="#ffffff" stroke-width="2"/>
    </svg>"##;
    let vg_out = ws
        .write_svg("main", None, svg, false)
        .expect("author SVG shape");
    let shape_cid = vg_out.character_id;

    // 2. Same batch: add a lossless RGBA bitmap asset, a binary data asset, create a DefineSprite
    //    with a 9-slice `DefineScalingGrid` + initial export `"Panel_Draft"`, place the shape inside
    //    it, then rename export `"Panel_Draft"` -> `"Panel_Final"` and child instance `"bg0"` -> `"panelBg"`!
    let (bmp_cid, bin_cid, sprite_cid) = {
        let mid = ws.movie_id_by_alias("main").unwrap();
        let movie_arc = ws.movies.get(&mid).unwrap().clone();
        let mut working = (*movie_arc).clone();

        let bmp_cid = working.container.allocator.allocate().unwrap();
        let argb = vec![255u8; 4 * 4 * 4];
        let zlib_pixels = compress_zlib_payload(&argb, 6).unwrap();
        let bmp_tag = TypedTag::DefineBitsLossless(DefineBitsLosslessTag {
            has_alpha: true,
            id: bmp_cid,
            bitmap_format: 5,
            width: 4,
            height: 4,
            bitmap_color_table_size: None,
            zlib_bitmap_data: PayloadSlice::from_owned(zlib_pixels),
        });

        let bin_cid = working.container.allocator.allocate().unwrap();
        let bin_tag = TypedTag::DefineBinaryData(DefineBinaryDataTag {
            id: bin_cid,
            reserved: 0,
            data: PayloadSlice::from_owned(b"{\"level\":7,\"boss\":true}".to_vec()),
        });

        let sprite_cid = working.container.allocator.allocate().unwrap();
        let sprite_tag = TypedTag::DefineSprite(DefineSpriteTag {
            id: sprite_cid,
            frame_count: 1,
            sub_tags: vec![
                TagSlot::new_parsed(
                    TagSlotId(1),
                    TypedTag::PlaceObject2(PlaceObject2Tag {
                        is_move: false,
                        depth: 1,
                        character_id: Some(shape_cid),
                        matrix: Some(Matrix2D::IDENTITY),
                        color_transform: None,
                        ratio: None,
                        name: Some(SwfString::from_utf8("bg0")),
                        clip_depth: None,
                        clip_actions: None,
                    }),
                ),
                TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
                TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
            ],
            sub_tags_dirty: true,
            trailing_bytes: None,
        });

        let grid_rect = Rect::from_xywh(Twips(200), Twips(200), Twips(2000), Twips(1200));
        let grid_tag = TypedTag::DefineScalingGrid(DefineScalingGridTag {
            character_id: sprite_cid,
            splitter: grid_rect,
        });
        let exp_tag = TypedTag::ExportAssets(ExportAssetsTag {
            exports: vec![AssetExport {
                id: sprite_cid,
                name: SwfString::from_utf8("Panel_Draft"),
            }],
        });

        let show_pos = working
            .container
            .tags
            .iter()
            .position(|s| s.code == tag_code::SHOW_FRAME)
            .unwrap();
        for (off, t) in [bmp_tag, bin_tag, sprite_tag, grid_tag, exp_tag]
            .into_iter()
            .enumerate()
        {
            let sid = working.container.next_root_slot_id();
            working
                .container
                .insert_tag_respecting_clusters(show_pos + off, TagSlot::new_parsed(sid, t));
        }

        // Rename export in the same batch: `"Panel_Draft"` -> `"Panel_Final"`
        for slot in &mut working.container.tags {
            if let TagPayload::Parsed(ref mut typed) = slot.payload {
                if matches!(&**typed, TypedTag::ExportAssets(_)) {
                    if let TypedTag::ExportAssets(ref mut ea) = *Arc::make_mut(typed) {
                        for e in &mut ea.exports {
                            if e.id == sprite_cid {
                                e.name = SwfString::from_utf8("Panel_Final");
                            }
                        }
                        slot.dirty = true;
                    }
                }
            }
        }

        // Sync snapshot indices for the batch
        for (idx, slot) in working.container.tags.iter().enumerate() {
            for cid in slot.defined_ids() {
                let kind = if cid == bmp_cid {
                    SymbolKind::Bitmap
                } else if cid == bin_cid {
                    SymbolKind::BinaryData
                } else if cid == sprite_cid {
                    SymbolKind::Sprite
                } else {
                    working.symbols[&cid].kind
                };
                working.symbols.insert(
                    cid,
                    SymbolEntry {
                        kind,
                        tag_index: idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
        }
        working.scaling_grids.insert(sprite_cid, grid_rect);
        working
            .as2_exports
            .insert(sprite_cid, vec!["Panel_Final".to_owned()]);
        if let Some(sp) = working.container.sprite(sprite_cid) {
            let tl = TimelineLifter::lift_sprite(sp, &working.alias);
            Arc::make_mut(&mut working.timelines).insert(sprite_cid, tl);
        }
        working.refresh_symbol_hash(bmp_cid);
        working.refresh_symbol_hash(bin_cid);
        working.refresh_symbol_hash(sprite_cid);

        ws.movies.insert(mid, Arc::new(working));
        ws.sync_after_symbol_configured(
            mid,
            sprite_cid,
            &[],
            &["Panel_Draft".to_owned(), "Panel_Final".to_owned()],
        );
        (bmp_cid, bin_cid, sprite_cid)
    };

    // Rename child instance inside `Panel_Final` sprite timeline (`"bg0"` -> `"panelBg"`) and place `Panel_Final` onto Stage
    let sprite_uri = SymbolUri::from_id("main", sprite_cid);
    ws.mutate_timeline(&sprite_uri, |tl| {
        let tid = tl.tracks[0].track_id;
        tl.rename_instance(tid, Some("panelBg".to_owned()))?;
        Ok(())
    })
    .expect("rename sprite child instance");

    ws.mutate_timeline(&SymbolUri::stage("main"), |tl| {
        tl.add_track(
            5,
            sprite_cid,
            Some("hudPanel".to_owned()),
            1,
            1,
            None,
            TrackKeyframe::empty(1),
        )?;
        Ok(())
    })
    .expect("place sprite on Stage");

    let rep = verify_roundtrip_equivalence(&ws).expect("batch roundtrip equivalence");
    assert!(
        rep.ok,
        "batch asset + scaling-grid sprite + rename roundtrip mismatches: {:?}",
        rep.mismatches
    );
    assert!(rep.checked_symbols >= 4);

    // Check individual canonical fingerprint helpers are deterministic & non-empty
    assert_eq!(
        canonical_visual_fingerprint(&ws, &SymbolUri::from_id("main", shape_cid))
            .unwrap()
            .len(),
        64
    );
    assert_eq!(
        canonical_symbol_card_fingerprint(&ws, &sprite_uri)
            .unwrap()
            .len(),
        64
    );
    let grid = ws.movie_by_alias("main").unwrap().scaling_grids.get(&sprite_cid).copied();
    assert_ne!(
        canonical_scaling_grid_fingerprint(grid),
        canonical_scaling_grid_fingerprint(None)
    );
    assert!(ws.movie_by_alias("main").unwrap().symbols.contains_key(&bmp_cid));
    assert!(ws.movie_by_alias("main").unwrap().symbols.contains_key(&bin_cid));
}

#[test]
fn roundtrip_timeline_blend_mode_and_surface_filters_modification() {
    let base_swf = build_swf_bytes(10, true, Vec::new());
    let mut ws = WorkspaceGraph::from_swf_bytes("main", &base_swf).unwrap();

    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
        <circle cx="32" cy="32" r="28" fill="#ff8800"/>
    </svg>"##;
    let orb_cid = ws.write_svg("main", None, svg, false).unwrap().character_id;

    let stage_uri = SymbolUri::stage("main");
    let before_tl_fp = canonical_timeline_fingerprint(ws.timeline(&stage_uri).unwrap());

    ws.mutate_timeline(&stage_uri, |tl| {
        tl.frame_count = 6;
        tl.dirty = true;
        tl.add_frame_label(1, "intro".to_owned(), false);
        tl.add_frame_label(4, "overdrive".to_owned(), false);

        let mut kf1 = TrackKeyframe::empty(1);
        kf1.matrix = Some(Matrix2D {
            tx: Twips(400),
            ty: Twips(600),
            ..Matrix2D::IDENTITY
        });
        kf1.blend_mode = Some(BlendModeSpec::Screen);
        kf1.cache_as_bitmap = Some(true);
        kf1.filters = Some(vec![FilterSpec::Glow {
            color: Rgba::new(255, 200, 64, 255),
            blur_x: Fixed16::from_f64_clamped(8.0),
            blur_y: Fixed16::from_f64_clamped(8.0),
            strength: Fixed8::from_f32_clamped(2.0),
            flags: 0x01,
        }]);
        let tid = tl.add_track(
            3,
            orb_cid,
            Some("sunOrb".to_owned()),
            1,
            6,
            None,
            kf1,
        )?;

        let mut kf4 = TrackKeyframe::empty(4);
        kf4.matrix = Some(Matrix2D {
            tx: Twips(1600),
            ty: Twips(900),
            ..Matrix2D::IDENTITY
        });
        kf4.blend_mode = Some(BlendModeSpec::Multiply);
        kf4.filters = Some(vec![FilterSpec::DropShadow {
            color: Rgba::new(0, 0, 0, 200),
            blur_x: Fixed16::from_f64_clamped(6.0),
            blur_y: Fixed16::from_f64_clamped(6.0),
            angle: Fixed16::from_f64_clamped(0.785),
            distance: Fixed16::from_f64_clamped(4.0),
            strength: Fixed8::from_f32_clamped(1.5),
            flags: 0x01,
        }]);
        tl.set_keyframe(tid, kf4)?;
        Ok(())
    })
    .expect("mutate stage timeline blend modes & surface filters");

    let after_tl_fp = canonical_timeline_fingerprint(ws.timeline(&stage_uri).unwrap());
    assert_ne!(before_tl_fp, after_tl_fp);

    let rep = verify_roundtrip_equivalence(&ws).expect("blend_mode + filter roundtrip");
    assert!(
        rep.ok,
        "timeline blend_mode & surface filter roundtrip mismatches: {:?}",
        rep.mismatches
    );
}

#[test]
fn roundtrip_delete_symbol_and_branch_checkout_equivalence() {
    let class_src = r#"
        package ui {
            import flash.display.Sprite;
            public class TempBadge extends Sprite {
                public function ping():int { return 1; }
            }
        }
    "#;
    let swf = build_swf_bytes(
        10,
        true,
        vec![
            TagSlot::new_parsed(
                TagSlotId(2),
                TypedTag::DefineSprite(DefineSpriteTag {
                    id: CharacterId(1),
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
                TypedTag::DefineScalingGrid(DefineScalingGridTag {
                    character_id: CharacterId(2),
                    splitter: Rect::from_xywh(Twips(100), Twips(100), Twips(800), Twips(600)),
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(5),
                TypedTag::ExportAssets(ExportAssetsTag {
                    exports: vec![AssetExport {
                        id: CharacterId(2),
                        name: SwfString::from_utf8("TempBadgeExport"),
                    }],
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(6),
                TypedTag::DoAbc2(compile_abc_tag(TagSlotId(6), "frame1", &[class_src])),
            ),
            TagSlot::new_parsed(
                TagSlotId(7),
                TypedTag::SymbolClass(SymbolClassTag {
                    symbols: vec![AssetExport {
                        id: CharacterId(2),
                        name: SwfString::from_utf8("ui.TempBadge"),
                    }],
                }),
            ),
        ],
    );

    // Baseline revision (`main_rev0`)
    let base_ws = WorkspaceGraph::from_swf_bytes("main", &swf).unwrap();
    let base_canon = collect_workspace_canonical_fingerprints(&base_ws).unwrap();
    assert!(verify_roundtrip_equivalence(&base_ws).unwrap().ok);

    // Branch A: Delete `CharacterId(2)` (cleaning tag, scaling grid, ExportAssets, SymbolClass, hashes, Xrefs)
    let mut branch_delete = base_ws.clone();
    {
        let mid = branch_delete.movie_id_by_alias("main").unwrap();
        let movie_arc = branch_delete.movies.get(&mid).unwrap().clone();
        let cid = CharacterId(2);
        let old_cls = movie_arc.as3_symbol_bindings.get(&cid).cloned();
        let old_exps = movie_arc.as2_exports.get(&cid).cloned().unwrap_or_default();
        let mut working = (*movie_arc).clone();
        working.container.tags.retain(|s| {
            if s.defined_ids().contains(&cid) {
                return false;
            }
            if let TagPayload::Parsed(ref t) = s.payload {
                match &**t {
                    TypedTag::DefineScalingGrid(g) if g.character_id == cid => return false,
                    _ => {}
                }
            }
            true
        });
        for slot in &mut working.container.tags {
            if let TagPayload::Parsed(ref mut typed) = slot.payload {
                if matches!(&**typed, TypedTag::SymbolClass(_)) {
                    if let TypedTag::SymbolClass(ref mut sc) = *Arc::make_mut(typed) {
                        sc.symbols.retain(|e| e.id != cid);
                        slot.dirty = true;
                    }
                } else if matches!(&**typed, TypedTag::ExportAssets(_)) {
                    if let TypedTag::ExportAssets(ref mut ea) = *Arc::make_mut(typed) {
                        ea.exports.retain(|e| e.id != cid);
                        slot.dirty = true;
                    }
                }
            }
        }
        working.container.tags.retain(|s| {
            !matches!(
                &s.payload,
                TagPayload::Parsed(t)
                    if matches!(&**t, TypedTag::SymbolClass(sc) if sc.symbols.is_empty())
                        || matches!(&**t, TypedTag::ExportAssets(ea) if ea.exports.is_empty())
            )
        });
        working.symbols.remove(&cid);
        Arc::make_mut(&mut working.timelines).remove(&cid);
        working.scaling_grids.remove(&cid);
        working.as3_symbol_bindings.remove(&cid);
        working.as2_exports.remove(&cid);
        working.container.allocator.free(cid);
        for (idx, slot) in working.container.tags.iter().enumerate() {
            for id in slot.defined_ids() {
                if let Some(ent) = working.symbols.get_mut(&id) {
                    ent.tag_index = idx;
                    ent.slot_id = slot.slot_id;
                }
            }
        }
        Arc::make_mut(&mut working.entity_hashes).remove(&AfdecUri::symbol_id("main", cid));
        branch_delete.movies.insert(mid, Arc::new(working));
        branch_delete.sync_after_symbol_deleted(
            mid,
            cid,
            old_cls.as_deref(),
            &old_exps,
            &[],
            false,
            0,
            &[],
        );
    }

    // Branch B: Diverge from `base_ws` by keeping `CharacterId(2)`, adding trait to `ui.TempBadge`, and placing on Stage
    let mut branch_feature = base_ws.clone();
    branch_feature
        .apply_structural_patch(
            &AfdecUri::as3("main", "ui.TempBadge", None),
            StructuralPatchOp::AddTrait {
                member_source: "public var badgeLevel:int = 9;".to_owned(),
            },
        )
        .unwrap();
    branch_feature
        .mutate_timeline(&SymbolUri::stage("main"), |tl| {
            tl.add_track(
                1,
                CharacterId(2),
                Some("badgeInst".to_owned()),
                1,
                1,
                None,
                TrackKeyframe::empty(1),
            )?;
            Ok(())
        })
        .unwrap();

    // Checkout sequence: Branch A -> Base -> Branch B, verifying 100% export+reparse equivalence at each checkout!
    let active_a = branch_delete.clone();
    let rep_a = verify_roundtrip_equivalence(&active_a).expect("branch_delete roundtrip");
    assert!(rep_a.ok, "branch_delete mismatches: {:?}", rep_a.mismatches);
    assert!(!active_a
        .movie_by_alias("main")
        .unwrap()
        .symbols
        .contains_key(&CharacterId(2)));

    let active_base = base_ws.clone();
    let rep_base = verify_roundtrip_equivalence(&active_base).expect("checkout base roundtrip");
    assert!(rep_base.ok, "checkout base mismatches: {:?}", rep_base.mismatches);
    assert_eq!(
        collect_workspace_canonical_fingerprints(&active_base).unwrap(),
        base_canon,
        "switching back to base branch must preserve 100% original canonical fingerprints"
    );

    let active_b = branch_feature.clone();
    let rep_b = verify_roundtrip_equivalence(&active_b).expect("checkout branch_feature roundtrip");
    assert!(rep_b.ok, "branch_feature mismatches: {:?}", rep_b.mismatches);
}

#[test]
fn roundtrip_verifier_pinpoints_exact_uri_and_field_on_desync() {
    let swf = build_swf_bytes(
        10,
        true,
        vec![TagSlot::new_parsed(
            TagSlotId(2),
            TypedTag::DefineSprite(DefineSpriteTag {
                id: CharacterId(1),
                frame_count: 1,
                sub_tags: vec![
                    TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
                    TagSlot::new_parsed(TagSlotId(2), TypedTag::End),
                ],
                sub_tags_dirty: true,
                trailing_bytes: None,
            }),
        )],
    );
    let mut desynced = WorkspaceGraph::from_swf_bytes("main", &swf).unwrap();
    let mid = desynced.movie_id_by_alias("main").unwrap();

    // Inject deliberate in-memory drift without writing corresponding SWF tags
    let movie_mut = Arc::make_mut(desynced.movies.get_mut(&mid).unwrap());
    movie_mut.scaling_grids.insert(
        CharacterId(1),
        Rect::from_xywh(Twips(40), Twips(40), Twips(400), Twips(400)),
    );
    movie_mut
        .as3_symbol_bindings
        .insert(CharacterId(1), "ghost.UnpersistedClass".to_owned());
    Arc::make_mut(&mut desynced.xref).replace_owner_edges(
        XrefNodeId::Symbol(mid, CharacterId(1)),
        vec![XrefEdge {
            from: XrefNodeId::Symbol(mid, CharacterId(1)),
            to: XrefNodeId::ExternalUrl("ghost.swf".to_owned()),
            kind: XrefEdgeKind::LoadsExternalSwf,
            location_hint: Some("injected".to_owned()),
        }],
    );

    let rep = verify_roundtrip_equivalence(&desynced).expect("run diagnostic roundtrip verifier");
    assert!(!rep.ok, "verifier must reject desynchronized workspace");

    let has_mismatch = |uri: &str, field: &str, cat: RoundtripMismatchCategory| -> bool {
        rep.mismatches
            .iter()
            .any(|m| m.uri == uri && m.field == field && m.category == cat)
    };
    assert!(
        has_mismatch(
            "swf://main/symbol/1",
            "symbol.scaling_grid",
            RoundtripMismatchCategory::SymbolTable
        ),
        "expected symbol.scaling_grid mismatch in {:?}",
        rep.mismatches
    );
    assert!(
        has_mismatch(
            "swf://main/symbol/1",
            "symbol.as3_class",
            RoundtripMismatchCategory::SymbolTable
        ),
        "expected symbol.as3_class mismatch in {:?}",
        rep.mismatches
    );
    assert!(
        has_mismatch(
            "swf://main/symbol/1",
            "xref.outgoing_edges",
            RoundtripMismatchCategory::XrefEdgeSet
        ),
        "expected xref.outgoing_edges mismatch in {:?}",
        rep.mismatches
    );
}
