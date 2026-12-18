//! Strictly read-only real commercial protected AVM1 SWF game corpus verification gate.
//!
//! Reads into memory ONLY (NEVER modifies, creates, or deletes any file in `AFDEC_CORPUS_DIR`):
//! - `<AFDEC_CORPUS_DIR>/狂扁小朋友.swf` (SWF 6)
//! - `<AFDEC_CORPUS_DIR>/华纳史诗冒险连载二十三.swf` (SWF 5, legacy GBK)
//! - ALL `.swf` files under `<AFDEC_CORPUS_DIR>/金庸群侠传3加强版` (DoSWF Tag 253 protected)
//!
//! Enforces two hard acceptance gates:
//! 1. **100% Zero-Panic Cluster Construction + `Afdec-AS2` Decompile + Parse Gate** across all 263 SWFs;
//! 2. **Sampled Real `Tag 253`-Protected Surgical Edit -> Compile -> AVM1 Static Verify -> Layer 0
//!    Minimal Diff In-Memory SWF + Zero-Drift Untouched Clusters Gate**.

use afdec_avm1::{
    compile_and_write_entry, compile_as2_program, decompile_cluster_entry,
    extract_clusters_from_swf, inspect_clusters_from_swf, parse_as2_program, verify_actions,
    verify_cluster, verify_swf_avm1, Action, CompileOptions,
};
use afdec_core::AfdecUri;
use afdec_swf::{emit_swf, parse_swf, verify_container, EmitOptions};
use rustc_hash::FxHashMap;
use std::fs;
use std::path::{Path, PathBuf};

fn resolve_corpus_dir() -> Option<PathBuf> {
    let raw = std::env::var_os("AFDEC_CORPUS_DIR")?;
    let p = PathBuf::from(raw);
    p.is_dir().then_some(p)
}

fn collect_avm1_corpus_paths_readonly(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for single in ["狂扁小朋友.swf", "华纳史诗冒险连载二十三.swf"] {
        let p = root.join(single);
        if p.is_file() {
            out.push(p);
        }
    }

    let jinyong_dir = root.join("金庸群侠传3加强版");
    if jinyong_dir.is_dir() {
        let mut jinyong_swfs = Vec::new();
        collect_swfs_recursive(&jinyong_dir, &mut jinyong_swfs);
        out.extend(jinyong_swfs);
    }
    out
}

fn collect_swfs_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
        .map(|e| e.expect("dir entry").path())
        .collect();
    entries.sort();
    for path in entries {
        let meta = fs::metadata(&path).expect("stat");
        if meta.is_dir() {
            collect_swfs_recursive(&path, out);
        } else if meta.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("swf"))
        {
            out.push(path);
        }
    }
}

#[test]
fn real_commercial_avm1_corpus_100_percent_cluster_decompile_and_parse() {
    let Some(root) = resolve_corpus_dir() else {
        eprintln!("[corpus_avm1] Skipping commercial AVM1 corpus: AFDEC_CORPUS_DIR not present");
        return;
    };
    let paths = collect_avm1_corpus_paths_readonly(&root);
    if paths.is_empty() {
        eprintln!("[corpus_avm1] Skipping: 0 matching AVM1 corpus files in {}", root.display());
        return;
    }

    let mut total_clusters: usize = 0;
    let mut total_cross_tag_clusters: usize = 0;
    let mut total_tag253_clusters: usize = 0;
    let mut total_cross_tag_edges: usize = 0;
    let mut total_entries: usize = 0;
    let mut total_source_bytes: usize = 0;
    let mut total_raw_blocks: usize = 0;
    let mut total_cjk_utf8_scripts: usize = 0;
    let mut total_non_utf8_hex_scripts: usize = 0;
    let mut sampled_recompiles: usize = 0;

    for path in &paths {
        let raw_bytes = fs::read(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let mut container = parse_swf(&raw_bytes)
            .unwrap_or_else(|e| panic!("parse_swf failed for {}: {e}", path.display()));
        let swf_version = container.header.version;
        let raw_has_literal_fffd = container
            .raw
            .as_slice()
            .windows(3)
            .any(|w| w == [0xEF, 0xBF, 0xBD]);

        let clusters = extract_clusters_from_swf(&mut container)
            .unwrap_or_else(|e| panic!("extract_clusters_from_swf failed for {}: {e}", path.display()));

        total_clusters += clusters.len();
        for cl in &clusters {
            if cl.is_cross_tag() {
                total_cross_tag_clusters += 1;

                // Red-Team Gate 1A: Verify adjacent member TagSlots in the virtual stream are physically
                // separated by the exact 2-byte Short or 6-byte Long SWF RecordHeader!
                let tl_tags: &[afdec_swf::TagSlot] = if cl.timeline_owner.is_stage() {
                    &container.tags
                } else {
                    container
                        .sprite(cl.timeline_owner)
                        .map(|sp| sp.sub_tags.as_slice())
                        .unwrap_or(&[])
                };
                let mut member_origins = Vec::with_capacity(cl.member_slots.len());
                for sid in &cl.member_slots {
                    if let Some(slot) = tl_tags.iter().find(|t| t.slot_id == *sid) {
                        if let Some(orig) = slot.origin {
                            let hdr_len = orig.header_span.len();
                            assert!(
                                hdr_len == 2 || hdr_len == 6,
                                "unexpected RecordHeader len {hdr_len} in {}",
                                path.display()
                            );
                            member_origins.push(orig);
                        }
                    }
                }
                for pair in member_origins.windows(2) {
                    assert_eq!(
                        pair[0].body_span.end, pair[1].header_span.start,
                        "non-contiguous virtual stream between cross-tag cluster slots in {}",
                        path.display()
                    );
                    assert_eq!(
                        pair[1].body_span.start - pair[0].body_span.end,
                        pair[1].header_span.len(),
                        "virtual gap between cross-tag bodies MUST equal exact RecordHeader bytes (2 or 6)"
                    );
                }

                // Red-Team Gate 1B: Verify 100% of cross-tag CFG edges land strictly on valid
                // decoded instruction start boundaries!
                if let Some(ref cfg) = cl.cfg {
                    for (&from_pc, succs) in &cfg.folded_edges {
                        let Some(&from_slot) = cfg.instr_slots.get(&from_pc) else {
                            continue;
                        };
                        for &to_pc in succs {
                            if let Some(&to_slot) = cfg.instr_slots.get(&to_pc) {
                                if from_slot != to_slot {
                                    total_cross_tag_edges += 1;
                                    assert!(
                                        cfg.instructions.contains_key(&to_pc),
                                        "cross-tag jump {} -> {} misaligned in {}",
                                        from_pc,
                                        to_pc,
                                        path.display()
                                    );
                                }
                            } else {
                                let is_valid_end = cfg.nested_regions.iter().any(|r| r.body_end == to_pc)
                                    || cl.entries.iter().any(|e| e.declared_span.end == to_pc);
                                assert!(
                                    is_valid_end,
                                    "cross-tag edge from {from_pc} landed on non-instruction offset {to_pc} in {}",
                                    path.display()
                                );
                            }
                        }
                    }
                }
            }
            if cl.protection.has_tag253 {
                total_tag253_clusters += 1;
            }
            let has_non_utf8_raw = cl.cfg.as_ref().is_some_and(|cfg| {
                cfg.instructions.values().any(|d| match &d.action {
                    Action::ConstantPool(p) => p.iter().any(|s| !s.is_valid_utf8()),
                    _ => false,
                })
            });

            for entry in &cl.entries {
                total_entries += 1;
                let dec = decompile_cluster_entry(cl, entry);
                total_source_bytes += dec.source.len();
                total_raw_blocks += dec.raw_block_count;

                // Red-Team Gate 3: Zero U+FFFD garbling across all Chinese UTF-8 & legacy GBK scripts!
                if !raw_has_literal_fffd {
                    assert!(
                        !dec.source.contains('\u{FFFD}'),
                        "GARBLED U+FFFD DETECTED in decompiled output for {} entry {}:\n{}",
                        path.display(),
                        entry.target,
                        dec.source
                    );
                }
                if dec.source.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)) {
                    total_cjk_utf8_scripts += 1;
                }
                if has_non_utf8_raw && dec.source.contains("\\x") {
                    total_non_utf8_hex_scripts += 1;
                }

                // Every decompiled script MUST be 100% syntactically valid Afdec-AS2!
                let parsed = parse_as2_program(&dec.source).unwrap_or_else(|e| {
                    panic!(
                        "parse_as2_program failed on decompiled output for {} entry {}: {e}\n--- SOURCE ---\n{}",
                        path.display(),
                        entry.target,
                        dec.source
                    )
                });

                // Red-Team Gate 4: Sampled full bijective `decompile -> recompile -> verify_actions`
                // across diverse real entries (every 200th entry + non-UTF-8 GBK + @fn2 + on/onClipEvent),
                // excluding only scripts with cross-frame ConstantPool `c8:`/`c16:` refs lacking local pool.
                let should_sample_recompile = total_entries % 150 == 1
                    || (has_non_utf8_raw && sampled_recompiles < 20)
                    || (dec.source.contains("@fn2(") && sampled_recompiles % 7 == 0);
                if should_sample_recompile
                    && !dec.source.contains(" c8:")
                    && !dec.source.contains(" c16:")
                    && !dec.source.contains(", c8:")
                    && !dec.source.contains(", c16:")
                {
                    let uri = AfdecUri::as2("corpus", entry.target.clone());
                    let recomp = compile_as2_program(
                        &parsed,
                        CompileOptions {
                            swf_version,
                            use_constant_pool: true,
                            deobfuscate: true,
                        },
                        &uri,
                    )
                    .unwrap_or_else(|e| {
                        panic!(
                            "bijective recompile failed for {} entry {}: {e}\n--- SOURCE ---\n{}",
                            path.display(),
                            entry.target,
                            dec.source
                        )
                    });
                    assert!(recomp.verify_report.ok);
                    assert!(verify_actions(&recomp.bytes, swf_version, uri).ok);
                    sampled_recompiles += 1;
                }
            }
        }
    }

    assert!(
        total_tag253_clusters >= 4_000,
        "expected >= 4,000 Tag 253 cross-tag clusters across 金庸群侠传3加强版, found {total_tag253_clusters}"
    );
    assert!(
        total_cross_tag_edges >= 9_000,
        "expected >= 9,000 aligned cross-tag CFG edges (forward + return) across corpus, found {total_cross_tag_edges}"
    );
    assert!(
        total_entries >= 18_000,
        "expected >= 18,000 AVM1 script entries across 263 SWFs, found {total_entries}"
    );
    assert!(
        total_cjk_utf8_scripts >= 100,
        "expected >= 100 real Chinese CJK scripts preserved without U+FFFD, found {total_cjk_utf8_scripts}"
    );
    assert!(
        sampled_recompiles >= 100,
        "expected >= 100 sampled real corpus entries recompiled & verified, found {sampled_recompiles}"
    );

    eprintln!(
        "Commercial AVM1 corpus PASSED (read-only): {} SWFs, {} clusters ({} cross-tag, {} Tag 253 protected, {} exact-aligned cross-tag jump edges), {} script entries ({} UTF-8 CJK, {} legacy non-UTF-8 hex-preserved, 0 U+FFFD), {} sampled full recompiles verified, {:.2} MiB Afdec-AS2 ({} raw_actions fallbacks) — 0 panics, 0 syntax errors!",
        paths.len(),
        total_clusters,
        total_cross_tag_clusters,
        total_tag253_clusters,
        total_cross_tag_edges,
        total_entries,
        total_cjk_utf8_scripts,
        total_non_utf8_hex_scripts,
        sampled_recompiles,
        total_source_bytes as f64 / (1024.0 * 1024.0),
        total_raw_blocks,
    );
}

#[test]
fn real_tag253_protected_surgical_edit_verify_and_zero_drift() {
    let Some(root) = resolve_corpus_dir() else {
        eprintln!(
            "[corpus_avm1] Skipping Tag 253 surgical edit gate: AFDEC_CORPUS_DIR not present"
        );
        return;
    };
    let jinyong = root.join("金庸群侠传3加强版");

    // Find real Tag 253 protected SWFs in 金庸群侠传3加强版 + classic SWF 6 / SWF 5 games.
    let mut sample_targets: Vec<PathBuf> = Vec::new();
    for single in ["狂扁小朋友.swf", "华纳史诗冒险连载二十三.swf"] {
        let p = root.join(single);
        if p.is_file() {
            sample_targets.push(p);
        }
    }
    if jinyong.is_dir() {
        let mut all_jinyong = Vec::new();
        collect_swfs_recursive(&jinyong, &mut all_jinyong);
        for wanted in ["UI.swf", "root.swf", "war.swf", "map.swf"] {
            if let Some(found) = all_jinyong
                .iter()
                .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(wanted))
            {
                sample_targets.push(found.clone());
            }
        }
    }
    if sample_targets.is_empty() {
        return;
    }

    let mut tested_tag253_edits = 0usize;

    for path in &sample_targets {
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("sample.swf");
        let raw_bytes = fs::read(path).expect("read sample SWF");

        for deobfuscate in [false, true] {
            let mut container = parse_swf(&raw_bytes).expect("parse sample SWF");
            let mut clusters = extract_clusters_from_swf(&mut container).expect("extract clusters");
            if clusters.is_empty() {
                continue;
            }

            // Pick a Tag 253-protected cluster if this SWF has any; otherwise pick the first DoAction cluster.
            let target_cluster_idx = clusters
                .iter()
                .position(|c| c.protection.has_tag253 && !c.entries.is_empty())
                .unwrap_or(0);
            let is_tag253 = clusters[target_cluster_idx].protection.has_tag253;

            // Snapshot BLAKE3 content hashes of ALL untouched clusters keyed by (timeline_owner, first_entry_target).
            let mut untouched_hashes: FxHashMap<(afdec_core::CharacterId, afdec_core::As2Target), [u8; 32]> =
                FxHashMap::default();
            for (ci, cl) in clusters.iter().enumerate() {
                if ci == target_cluster_idx {
                    continue;
                }
                if let Some(first_e) = cl.entries.first() {
                    untouched_hashes.insert(
                        (cl.timeline_owner, first_e.target.clone()),
                        cl.content_hash(&container),
                    );
                }
            }

            let target_entry = clusters[target_cluster_idx].entries[0].clone();
            let orig_decompiled =
                decompile_cluster_entry(&clusters[target_cluster_idx], &target_entry);

            // Inject a clean observable AS2 statement into the real script and compile back!
            let patched_source = match &target_entry.kind {
                afdec_avm1::ClusterEntryKind::ClipAction { .. }
                | afdec_avm1::ClusterEntryKind::ButtonAction { .. } => {
                    // Insert `_global.__afdec_patch = 2026;` inside the handler body right after first `{`
                    if let Some(pos) = orig_decompiled.source.find('{') {
                        let mut s = orig_decompiled.source.clone();
                        s.insert_str(pos + 1, "\n    _global.__afdec_patch = 2026;\n");
                        s
                    } else {
                        format!("_global.__afdec_patch = 2026;\n{}", orig_decompiled.source)
                    }
                }
                _ => format!("_global.__afdec_patch = 2026;\n{}", orig_decompiled.source),
            };

            let swf_version = container.header.version;
            let compiled = compile_and_write_entry(
                &mut container,
                &mut clusters[target_cluster_idx],
                &target_entry.target,
                &patched_source,
                CompileOptions {
                    swf_version,
                    use_constant_pool: true,
                    deobfuscate,
                },
                label,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "compile_and_write_entry failed for {label} (deobfuscate={deobfuscate}) entry {}: {e}",
                    target_entry.target
                )
            });
            assert!(
                compiled.verify_report.ok,
                "compiled AVM1 static verifier failed for {label}: {:#?}",
                compiled.verify_report.diagnostics
            );

            // Verify SWF Layer 0 container invariants (ClusterConstraints, ShowFrame, Define-Before-Use, End)!
            let swf_rep = verify_container(&container, label);
            assert!(
                swf_rep.ok,
                "verify_container failed for {label} (deobfuscate={deobfuscate}): {:#?}",
                swf_rep.diagnostics
            );

            // Emit minimal-diff in-memory SWF (NEVER writes to disk!).
            let emit_opts = EmitOptions {
                zlib_level: 1,
                ..EmitOptions::default()
            };
            let (emitted_swf, emit_stats) =
                emit_swf(&container, &emit_opts).expect("emit in-memory SWF");
            assert!(
                emit_stats.dirty_tags_reencoded >= 1 && emit_stats.dirty_tags_reencoded <= 2,
                "expected minimal Layer 0 diff (1..=2 dirty tags for root or sprite+subtag) for {label}, got {}",
                emit_stats.dirty_tags_reencoded
            );
            assert!(
                emit_stats.untouched_tags_verbatim > 50,
                "expected untouched tags copied verbatim for {label}, got {}",
                emit_stats.untouched_tags_verbatim
            );

            // Re-parse emitted in-memory SWF and assert:
            // 1. Modified cluster passes verify_cluster (strict) and whole-SWF verify_swf_avm1 passes with 0 errors!
            // 2. 100% of untouched clusters have ZERO byte drift!
            let reparsed = parse_swf(&emitted_swf).expect("re-parse emitted SWF");
            let full_avm1_rep = verify_swf_avm1(&reparsed, label);
            assert!(
                full_avm1_rep.ok,
                "verify_swf_avm1 failed on re-parsed {label} (deobfuscate={deobfuscate}): {:#?}",
                &full_avm1_rep.diagnostics[..full_avm1_rep.diagnostics.len().min(5)]
            );

            let reparsed_clusters =
                inspect_clusters_from_swf(&reparsed).expect("inspect re-parsed clusters");
            let mut matched_untouched = 0usize;
            for rcl in &reparsed_clusters {
                if let Some(first_e) = rcl.entries.first() {
                    if first_e.target == target_entry.target
                        && rcl.timeline_owner == target_entry_owner(&clusters[target_cluster_idx])
                    {
                        let cl_rep = verify_cluster(rcl, label, true);
                        assert!(
                            cl_rep.ok,
                            "modified cluster verify_cluster failed for {label}: {:#?}",
                            cl_rep.diagnostics
                        );
                    } else if let Some(&expected_hash) =
                        untouched_hashes.get(&(rcl.timeline_owner, first_e.target.clone()))
                    {
                        assert_eq!(
                            rcl.content_hash(&reparsed),
                            expected_hash,
                            "ZERO-DRIFT VIOLATION on untouched cluster {} in {label} (deobfuscate={deobfuscate})",
                            first_e.target
                        );
                        matched_untouched += 1;
                    }
                }
            }
            assert_eq!(
                matched_untouched,
                untouched_hashes.len(),
                "every untouched cluster in {label} must survive with zero byte drift"
            );

            if is_tag253 {
                tested_tag253_edits += 1;
            }
        }
    }

    assert!(
        tested_tag253_edits >= 6,
        "expected >= 6 real Tag 253 protected surgical edits (both LocalRelocate & DeobfuscateCollapse), got {tested_tag253_edits}"
    );
    eprintln!(
        "Real commercial AVM1 surgical edit + static verify + zero-drift gate PASSED: {} Tag 253 edits across {} games!",
        tested_tag253_edits,
        sample_targets.len()
    );
}

fn target_entry_owner(cl: &afdec_avm1::TimelineCodeCluster) -> afdec_core::CharacterId {
    cl.timeline_owner
}

#[test]
fn synthetic_in_memory_avm1_cluster_decompile_surgical_edit_and_zero_drift() {
    use afdec_avm1::compile_as2_source;
    use afdec_core::{Rect, TagSlotId, Twips};
    use afdec_swf::{
        CharacterIdAllocator, Compression, PayloadSlice, RawSwfBuffer, SwfContainer, SwfHeader,
        TagSlot, TypedTag,
    };

    let swf_version = 8u8;
    let opts = CompileOptions {
        swf_version,
        use_constant_pool: true,
        deobfuscate: false,
    };
    let frame1 = compile_as2_source(
        "var gold = 100; gold = gold + 50; stop();",
        opts,
        &AfdecUri::stage("synthetic"),
    )
    .expect("compile synthetic frame 1");
    let frame2 = compile_as2_source(
        "var level = 2; _root.ready = true;",
        opts,
        &AfdecUri::stage("synthetic"),
    )
    .expect("compile synthetic frame 2");

    let initial = SwfContainer {
        header: SwfHeader {
            compression: Compression::Zlib,
            version: swf_version,
            frame_size: Rect::new(Twips(0), Twips(11000), Twips(0), Twips(8000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 24 << 8,
            frame_count: 2,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: vec![
            TagSlot::new_parsed(TagSlotId(0), TypedTag::DoAction(PayloadSlice::from_owned(frame1.bytes))),
            TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::DoAction(PayloadSlice::from_owned(frame2.bytes))),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(4), TypedTag::End),
        ],
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: CharacterIdAllocator::new(),
    };
    let (raw_swf, _) = emit_swf(&initial, &EmitOptions::default()).expect("emit synthetic AVM1 SWF");

    let mut container = parse_swf(&raw_swf).expect("parse synthetic AVM1 SWF");
    let mut clusters = extract_clusters_from_swf(&mut container).expect("extract clusters");
    assert_eq!(clusters.len(), 2);

    let untouched_hash = clusters[1].content_hash(&container);
    let dec0 = decompile_cluster_entry(&clusters[0], &clusters[0].entries[0]);
    assert!(parse_as2_program(&dec0.source).is_ok());

    let patched = format!("_global.__patched = 1;\n{}", dec0.source);
    let target = clusters[0].entries[0].target.clone();
    let compiled = compile_and_write_entry(
        &mut container,
        &mut clusters[0],
        &target,
        &patched,
        opts,
        "synthetic",
    )
    .expect("surgical edit synthetic cluster 0");
    assert!(compiled.verify_report.ok);
    assert!(verify_container(&container, "synthetic").ok);

    let (emitted, stats) = emit_swf(&container, &EmitOptions::default()).expect("emit edited SWF");
    assert_eq!(stats.dirty_tags_reencoded, 1);
    assert!(stats.untouched_tags_verbatim >= 4);

    let reparsed = parse_swf(&emitted).expect("reparse edited SWF");
    assert!(verify_swf_avm1(&reparsed, "synthetic").ok);
    let reparsed_clusters = inspect_clusters_from_swf(&reparsed).expect("inspect clusters");
    assert_eq!(reparsed_clusters.len(), 2);
    assert!(verify_cluster(&reparsed_clusters[0], "synthetic", true).ok);
    assert_eq!(
        reparsed_clusters[1].content_hash(&reparsed),
        untouched_hash,
        "untouched AVM1 cluster must keep zero byte drift"
    );
}
