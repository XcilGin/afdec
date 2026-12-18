//! Real-world commercial SWF corpus integration & performance tests for `crates/afdec-graph`.
//!
//! **STRICTLY READ-ONLY**: never creates, modifies, or deletes any file under
//! `AFDEC_CORPUS_DIR`.

use afdec_core::{CharacterId, SymbolUri};
use afdec_graph::{
    diff_movies, ProtectionSignal, SymbolKind, WorkspaceGraph, WorkspaceOpenOptions, XrefEdgeKind,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

const AS3_CORPUS_FILES: &[(&str, &str)] = &[
    ("racing3d", "3D曲道赛车.swf"),
    ("moyu", "魔域.swf"),
    ("chaoshikong", "超时空战士.swf"),
    ("leiyan", "雷炎之怒1.1无敌版.swf"),
];

fn resolve_corpus_dir() -> Option<PathBuf> {
    let raw = std::env::var_os("AFDEC_CORPUS_DIR")?;
    let p = PathBuf::from(raw);
    p.is_dir().then_some(p)
}

#[test]
fn corpus_jinyong3_260_swf_multi_file_graph_and_symbol_card_idempotency() {
    let Some(root) = resolve_corpus_dir() else {
        eprintln!("[skip] AFDEC_CORPUS_DIR not present");
        return;
    };
    let dir = root.join("金庸群侠传3加强版");
    if !dir.is_dir() {
        eprintln!("[skip] corpus directory not found: {}", dir.display());
        return;
    }

    let t0 = Instant::now();
    let ws = WorkspaceGraph::open_dir(&dir, WorkspaceOpenOptions::default())
        .expect("mount 261-SWF 金庸群侠传3加强版 workspace with zero errors");
    let build_elapsed = t0.elapsed();

    assert!(
        ws.movies.len() >= 260,
        "expected >= 260 SWFs in 金庸群侠传3加强版, got {}",
        ws.movies.len()
    );

    let ov = ws.overview(None).expect("workspace overview");
    assert!(
        ov.protection_signals
            .contains(&ProtectionSignal::Tag253Cluster),
        "expected Tag253Cluster signal in 金庸群侠传3加强版, got: {:?}",
        ov.protection_signals
    );
    assert!(
        ov.protection_signals.contains(&ProtectionSignal::MultiFile),
        "expected MultiFile signal in workspace overview, got: {:?}",
        ov.protection_signals
    );
    assert!(
        ov.protection_signals
            .contains(&ProtectionSignal::MultiFileEntry),
        "expected MultiFileEntry signal in workspace overview, got: {:?}",
        ov.protection_signals
    );

    // Count Xref edge kinds across the full 261-SWF graph
    let mut edge_counts: BTreeMap<XrefEdgeKind, usize> = BTreeMap::new();
    for edge in ws.xref.all_edges() {
        *edge_counts.entry(edge.kind).or_insert(0) += 1;
    }
    assert!(
        ws.xref.edge_count() > 1000,
        "expected rich global XrefGraph (>1000 edges), got {}",
        ws.xref.edge_count()
    );
    assert!(
        edge_counts.get(&XrefEdgeKind::LoadsExternalSwf).copied().unwrap_or(0) > 0,
        "expected cross-file LoadsExternalSwf edges, counts={edge_counts:?}"
    );
    assert!(
        !ov.multi_file_links.is_empty(),
        "expected non-empty multi_file_links in WorkspaceOverview"
    );

    eprintln!(
        "[corpus/jinyong3] mounted {} SWFs + {} sidecars in {:.2}s | symbols={} as2_units={} xref_edges={} resolved_imports={} multi_file_links={}",
        ov.movie_count,
        ov.sidecar_file_count,
        build_elapsed.as_secs_f64(),
        ov.total_symbols,
        ov.total_as2_units,
        ov.total_xref_edges,
        ws.resolved_imports.len(),
        ov.multi_file_links.len(),
    );
    eprintln!("[corpus/jinyong3] signals={:?}", ov.protection_signals);
    eprintln!("[corpus/jinyong3] xref_by_kind={edge_counts:?}");

    // Find a complex UI DefineSprite (preferring UI.swf or any movie with rich UI hierarchy)
    let mut best_candidate: Option<(String, CharacterId, usize)> = None;
    let preferred_aliases = ["UI", "play", "war", "map"];
    for alias in preferred_aliases {
        if let Ok(movie) = ws.movie_by_alias(alias) {
            for (&cid, entry) in &movie.symbols {
                if entry.kind == SymbolKind::Sprite {
                    if let Some(tl) = movie.timelines.get(&cid) {
                        let score = tl.tracks.len() + tl.frame_scripts.len() * 2;
                        if best_candidate
                            .as_ref()
                            .map_or(true, |&(_, _, best_score)| score > best_score)
                        {
                            best_candidate = Some((alias.to_owned(), cid, score));
                        }
                    }
                }
            }
        }
    }
    let (ui_alias, ui_cid, ui_score) =
        best_candidate.expect("expected at least one complex UI DefineSprite");
    assert!(ui_score >= 3, "expected complex UI sprite (score >= 3), got {ui_score}");

    let sym_uri = SymbolUri::from_id(&ui_alias, ui_cid);
    let card1 = ws.symbol_card(&sym_uri).expect("build complex UI SymbolCard");
    assert_eq!(card1.kind, SymbolKind::Sprite);
    assert_eq!(card1.content_hash.len(), 64);
    assert!(!card1.children.is_empty(), "complex UI sprite must have children");
    assert!(
        card1.bounds_twips.is_some(),
        "complex UI sprite should compute non-empty bounding box"
    );

    // Verify deterministic idempotent content_hash by independently loading the same SWF read-only
    let ui_movie = ws.movie_by_alias(&ui_alias).unwrap();
    let ui_rel = ui_movie.rel_path.as_deref().unwrap();
    let ui_full_path = dir.join(ui_rel);
    let ws_single = WorkspaceGraph::open_file(
        &ui_full_path,
        WorkspaceOpenOptions {
            alias: Some(ui_alias.clone()),
            ..Default::default()
        },
    )
    .expect("independently open single UI SWF");
    let card2 = ws_single
        .symbol_card(&sym_uri)
        .expect("build second independent SymbolCard");
    assert_eq!(
        card1.content_hash, card2.content_hash,
        "SymbolCard blake3 content_hash must be 100% deterministic & idempotent"
    );
    assert_eq!(card1.children.len(), card2.children.len());
    assert_eq!(card1.bounds_twips, card2.bounds_twips);

    let single_movie = ws_single.movie_by_alias(&ui_alias).unwrap();
    let diff = diff_movies(ui_movie, single_movie);
    assert!(
        diff.is_identical(),
        "identical SWF snapshots must produce 0 diff entries, got added={} removed={} modified={}",
        diff.added.len(),
        diff.removed.len(),
        diff.modified.len()
    );

    eprintln!(
        "[corpus/jinyong3] verified complex UI SymbolCard {} (children={}, attached_code={}, bounds={:?}, hash={}..)",
        card1.uri,
        card1.children.len(),
        card1.attached_code.len(),
        card1.bounds_twips,
        &card1.content_hash[..16],
    );
}

#[test]
fn corpus_large_as3_commercial_swfs_graph_and_symbol_cards() {
    let Some(root) = resolve_corpus_dir() else {
        eprintln!("[skip] AFDEC_CORPUS_DIR not present");
        return;
    };
    let mut as3_verified_count = 0usize;
    let mut any_found = false;

    for &(alias, rel_name) in AS3_CORPUS_FILES {
        let path = root.join(rel_name);
        if !path.is_file() {
            eprintln!("[skip] AS3 corpus file not found: {}", path.display());
            continue;
        }
        any_found = true;

        let t0 = Instant::now();
        let ws = WorkspaceGraph::open_file(
            &path,
            WorkspaceOpenOptions {
                alias: Some(alias.to_owned()),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("failed to mount commercial SWF {}: {e}", path.display()));
        let elapsed = t0.elapsed();

        let ov = ws.overview(None).expect("overview");
        if ov.total_as3_classes > 20 {
            as3_verified_count += 1;
            assert!(
                ws.app_domains.class_count() > 20,
                "expected > 20 classes in ApplicationDomainIndex for {alias}"
            );
            assert!(
                ws.xref.edge_count() > 500,
                "expected rich AS3 XrefGraph (>500 edges) for {alias}, got {}",
                ws.xref.edge_count()
            );
        }

        let movie = ws.movie_by_alias(alias).unwrap();
        // Pick the richest DefineSprite (preferring one with SymbolClass binding + children)
        let mut best_sprite: Option<(CharacterId, usize)> = None;
        for (&cid, entry) in &movie.symbols {
            if entry.kind == SymbolKind::Sprite {
                if let Some(tl) = movie.timelines.get(&cid) {
                    let has_as3 = usize::from(movie.as3_symbol_bindings.contains_key(&cid)) * 10;
                    let score = tl.tracks.len() + has_as3;
                    if best_sprite.map_or(true, |(_, bs)| score > bs) {
                        best_sprite = Some((cid, score));
                    }
                }
            }
        }

        if let Some((cid, _)) = best_sprite {
            let uri = SymbolUri::from_id(alias, cid);
            let card1 = ws.symbol_card(&uri).expect("sprite SymbolCard");
            assert_eq!(card1.content_hash.len(), 64);

            // Idempotency check against a second independent mount
            let ws2 = WorkspaceGraph::open_file(
                &path,
                WorkspaceOpenOptions {
                    alias: Some(alias.to_owned()),
                    ..Default::default()
                },
            )
            .expect("second open_file for idempotency");
            let card2 = ws2.symbol_card(&uri).expect("second sprite SymbolCard");
            assert_eq!(card1.content_hash, card2.content_hash);
            assert!(diff_movies(movie, ws2.movie_by_alias(alias).unwrap()).is_identical());

            eprintln!(
                "[corpus/single/{alias}] vm={:?} mounted in {:.2}s | symbols={} classes={} xref_edges={} signals={:?} | top_sprite={} children={} as3_binding={:?} hash={}..",
                movie.vm,
                elapsed.as_secs_f64(),
                ov.total_symbols,
                ov.total_as3_classes,
                ov.total_xref_edges,
                ov.protection_signals,
                card1.uri,
                card1.children.len(),
                card1.bindings.as3_class,
                &card1.content_hash[..16],
            );
        } else {
            eprintln!(
                "[corpus/single/{alias}] vm={:?} mounted in {:.2}s | symbols={} classes={} xref_edges={} signals={:?}",
                movie.vm,
                elapsed.as_secs_f64(),
                ov.total_symbols,
                ov.total_as3_classes,
                ov.total_xref_edges,
                ov.protection_signals,
            );
        }
    }

    if any_found {
        assert!(
            as3_verified_count >= 1,
            "expected at least one large commercial AS3 SWF with > 20 classes"
        );
    }
}

#[test]
fn synthetic_in_memory_multi_swf_graph_and_symbol_card_idempotency() {
    use afdec_core::{Matrix2D, Rect, TagSlotId, Twips};
    use afdec_swf::tag::{
        AssetExport, DefineShapeTag, DefineSpriteTag, ExportAssetsTag, ImportAssetsTag,
        PlaceObject2Tag, ShapeVersion,
    };
    use afdec_swf::{
        emit_swf, CharacterIdAllocator, Compression, EmitOptions, PayloadSlice, RawSwfBuffer,
        SwfContainer, SwfHeader, SwfString, TagSlot, TypedTag,
    };

    let build_swf = |tags: Vec<TagSlot>| -> Vec<u8> {
        let mut alloc = CharacterIdAllocator::new();
        for t in &tags {
            for id in t.defined_ids() {
                alloc.mark_used(id);
            }
        }
        let c = SwfContainer {
            header: SwfHeader {
                compression: Compression::Zlib,
                version: 8,
                frame_size: Rect::new(Twips(0), Twips(8000), Twips(0), Twips(6000)),
                raw_frame_size_span: None,
                frame_rate_fixed8: 24 << 8,
                frame_count: 1,
                dirty: true,
            },
            raw: RawSwfBuffer::empty(),
            tags,
            cluster_constraints: Vec::new(),
            trailing_bytes: None,
            allocator: alloc,
        };
        emit_swf(&c, &EmitOptions::default()).unwrap().0
    };

    let lib_swf = build_swf(vec![
        TagSlot::new_parsed(
            TagSlotId(0),
            TypedTag::DefineShape(DefineShapeTag {
                version: ShapeVersion::V1,
                id: CharacterId(1),
                shape_bounds: Rect::new(Twips(0), Twips(400), Twips(0), Twips(300)),
                edge_bounds: None,
                shape4_flags: None,
                initial_bitmap_refs: Vec::new(),
                shape_with_style: PayloadSlice::from_owned(vec![0x00, 0x00, 0x00, 0x00]),
            }),
        ),
        TagSlot::new_parsed(
            TagSlotId(1),
            TypedTag::ExportAssets(ExportAssetsTag {
                exports: vec![AssetExport {
                    id: CharacterId(1),
                    name: SwfString::from_utf8("SharedBadge"),
                }],
            }),
        ),
        TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
        TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
    ]);

    let host_swf = build_swf(vec![
        TagSlot::new_parsed(
            TagSlotId(0),
            TypedTag::ImportAssets(ImportAssetsTag {
                is_v2: true,
                url: SwfString::from_utf8("lib.swf"),
                v2_reserved: Some((1, 0)),
                imports: vec![AssetExport {
                    id: CharacterId(1),
                    name: SwfString::from_utf8("SharedBadge"),
                }],
            }),
        ),
        TagSlot::new_parsed(
            TagSlotId(1),
            TypedTag::DefineSprite(DefineSpriteTag {
                id: CharacterId(2),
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
                            name: Some(SwfString::from_utf8("badge_mc")),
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
        TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
        TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
    ]);

    let ws1 = WorkspaceGraph::from_named_swf_bytes([
        ("lib.swf", lib_swf.as_slice()),
        ("host.swf", host_swf.as_slice()),
    ])
    .expect("mount synthetic multi-SWF graph");
    let ws2 = WorkspaceGraph::from_named_swf_bytes([
        ("lib.swf", lib_swf.as_slice()),
        ("host.swf", host_swf.as_slice()),
    ])
    .expect("second mount");

    let ov = ws1.overview(None).unwrap();
    assert_eq!(ov.movie_count, 2);
    assert_eq!(ws1.resolved_imports.len(), 1);
    assert!(!ov.multi_file_links.is_empty());

    let card1 = ws1
        .symbol_card(&SymbolUri::from_id("host", CharacterId(2)))
        .expect("host sprite card");
    let card2 = ws2
        .symbol_card(&SymbolUri::from_id("host", CharacterId(2)))
        .expect("second host sprite card");
    assert_eq!(card1.content_hash, card2.content_hash);
    assert_eq!(card1.bounds_twips, Some(Rect::new(Twips(0), Twips(400), Twips(0), Twips(300))));
    assert!(diff_movies(ws1.movie_by_alias("host").unwrap(), ws2.movie_by_alias("host").unwrap()).is_identical());
}
