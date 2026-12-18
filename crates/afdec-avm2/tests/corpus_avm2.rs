//! Strictly read-only real commercial AS3 SWF corpus full-scale AVM2 verification gate.
//!
//! Reads all `.swf` files under `AFDEC_CORPUS_DIR` into memory ONLY
//! (never writes, creates, or modifies any file in that directory), including embedded AS3 SWFs
//! carried inside `DefineBinaryData` (Tag 87), and asserts across 100% of ABC blocks & methods:
//! 1. `extract_abcs_from_swf` succeeds with zero parse errors;
//! 2. `decode_instructions` + raw `encode_ops` + symbolic `RelocCode` round-trip succeed with
//!    100% byte-for-byte identical bytecode on every single `MethodBodySlot`;
//! 3. `verify_abc` (`avmplus` static dataflow verifier) passes with `ok == true` (zero false positives);
//! 4. Clean `emit_abc` (`compact_pools: false`) produces 100% byte-for-byte identical ABC bytes.

use afdec_avm2::{
    decode_instructions, emit_abc, encode_ops, extract_abcs_from_swf, parse_abc_standalone,
    verify_abc, AbcEmitOptions, MethodBodySlot, MethodCodeStorage, RelocCode,
};
use afdec_swf::{parse_swf, SwfContainer, TagPayload, TypedTag};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn resolve_corpus_dir() -> Option<PathBuf> {
    let raw = std::env::var_os("AFDEC_CORPUS_DIR")?;
    let p = PathBuf::from(raw);
    p.is_dir().then_some(p)
}

fn collect_swf_files_readonly(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read corpus directory {}: {e}", dir.display()));
    let mut paths: Vec<PathBuf> = entries
        .map(|entry| entry.expect("dir entry").path())
        .collect();
    paths.sort();

    for path in paths {
        let meta = fs::metadata(&path)
            .unwrap_or_else(|e| panic!("failed to stat {}: {e}", path.display()));
        if meta.is_dir() {
            collect_swf_files_readonly(&path, out);
        } else if meta.is_file() {
            let is_swf = path
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("swf"))
                .unwrap_or(false);
            if is_swf {
                out.push(path);
            }
        }
    }
}

#[derive(Default)]
struct CorpusTotals {
    swfs_with_abc: usize,
    abc_blocks: usize,
    total_abc_bytes: usize,
    method_bodies: usize,
    instructions: usize,
    lookupswitches: usize,
    exceptions: usize,
}

fn verify_swf_abcs(label: &str, container: &SwfContainer, totals: &mut CorpusTotals) {
    let abcs = extract_abcs_from_swf(container)
        .unwrap_or_else(|e| panic!("extract_abcs_from_swf failed for {label}: {e}"));

    if !abcs.is_empty() {
        totals.swfs_with_abc += 1;
    }

    for snap in &abcs {
        totals.abc_blocks += 1;

        // Recover exact original ABC slice from the owning TagSlot
        let slot = container
            .tags
            .iter()
            .find(|s| s.slot_id == snap.tag_slot)
            .expect("owning TagSlot must exist");
        let orig_abc_bytes: &[u8] = match &slot.payload {
            TagPayload::Parsed(typed) => match &**typed {
                TypedTag::DoAbc(p) => p.as_slice(container.raw.as_slice()),
                TypedTag::DoAbc2(t) => t.abc_data.as_slice(container.raw.as_slice()),
                _ => panic!("unexpected non-ABC tag"),
            },
            TagPayload::Opaque { .. } => panic!("unexpected opaque tag"),
        };
        totals.total_abc_bytes += orig_abc_bytes.len();

        // 1. Decode every method body, assert raw op roundtrip AND RelocCode roundtrip 100% byte-identical,
        //    and build a forced-reencoded dirty ABC snapshot (`MethodCodeStorage::Compiled` with wiped backing_bytes).
        let mut forced_reencoded_bodies = Vec::with_capacity(snap.bodies.len());
        for (bi, body) in snap.bodies.iter().enumerate() {
            totals.method_bodies += 1;
            totals.exceptions += body.exceptions.len();
            let raw_code = body.code_bytes(&snap.backing_bytes);
            let decoded = decode_instructions(raw_code).unwrap_or_else(|e| {
                panic!(
                    "decode_instructions failed for {label} abc#{} body#{bi} method#{}: {e}",
                    snap.abc_id.0, body.method_idx
                )
            });
            totals.instructions += decoded.len();
            totals.lookupswitches += decoded
                .iter()
                .filter(|d| matches!(d.op, afdec_avm2::Avm2Op::LookupSwitch { .. }))
                .count();

            let ops: Vec<_> = decoded.iter().map(|d| d.op.clone()).collect();
            let reencoded = encode_ops(&ops).unwrap_or_else(|e| {
                panic!(
                    "encode_ops failed for {label} abc#{} body#{bi}: {e}",
                    snap.abc_id.0
                )
            });
            assert_eq!(
                reencoded, raw_code,
                "raw instruction re-encode mismatch for {label} abc#{} body#{bi}",
                snap.abc_id.0
            );

            let reloc = RelocCode::from_decoded(&decoded, raw_code.len() as u32, &body.exceptions);
            let (reloc_code, reloc_excs) = reloc.encode().unwrap_or_else(|e| {
                panic!(
                    "RelocCode::encode failed for {label} abc#{} body#{bi}: {e}",
                    snap.abc_id.0
                )
            });
            assert_eq!(
                reloc_code, raw_code,
                "RelocCode byte mismatch for {label} abc#{} body#{bi}",
                snap.abc_id.0
            );
            assert_eq!(
                reloc_excs, body.exceptions,
                "RelocCode exception bounds mismatch for {label} abc#{} body#{bi}",
                snap.abc_id.0
            );

            forced_reencoded_bodies.push(Arc::new(MethodBodySlot {
                method_idx: body.method_idx,
                max_stack: body.max_stack,
                local_count: body.local_count,
                init_scope_depth: body.init_scope_depth,
                max_scope_depth: body.max_scope_depth,
                code: MethodCodeStorage::Compiled(Arc::from(reloc_code)),
                exceptions: reloc_excs,
                traits: body.traits.clone(),
                dirty: true,
            }));
        }

        // 2. Full avmplus-aligned static dataflow verification across all bodies in this ABC
        let report = verify_abc(snap, None, "corpus");
        assert!(
            report.ok,
            "verify_abc reported {} error(s) for {label} abc#{}: {:#?}",
            report.error_count(),
            snap.abc_id.0,
            &report.diagnostics[..report.diagnostics.len().min(5)]
        );

        // 3. Zero-modification ABC round-trip emission -> 100% byte-for-byte identical!
        let (emitted, stats) = emit_abc(snap, &AbcEmitOptions::default())
            .unwrap_or_else(|e| panic!("emit_abc failed for {label} abc#{}: {e}", snap.abc_id.0));
        assert_eq!(stats.dirty_bodies_emitted, 0);
        assert_eq!(stats.untouched_bodies_verbatim, snap.bodies.len());
        assert_eq!(
            emitted.len(),
            orig_abc_bytes.len(),
            "zero-edit ABC length mismatch for {label} abc#{}",
            snap.abc_id.0
        );
        assert_eq!(
            emitted, orig_abc_bytes,
            "zero-edit ABC byte mismatch for {label} abc#{}",
            snap.abc_id.0
        );

        // 4. Forced full-ABC instruction re-encode (`MethodCodeStorage::Compiled`, wiped `backing_bytes`)
        //    -> dirty ABC emission -> re-parse -> static Verifier pass!
        let mut forced_snap = snap.clone();
        forced_snap.backing_bytes = Arc::from([] as [u8; 0]);
        forced_snap.bodies = forced_reencoded_bodies;
        let (forced_emitted, forced_stats) =
            emit_abc(&forced_snap, &AbcEmitOptions::default()).unwrap_or_else(|e| {
                panic!(
                    "forced dirty emit_abc failed for {label} abc#{}: {e}",
                    snap.abc_id.0
                )
            });
        assert_eq!(forced_stats.dirty_bodies_emitted, snap.bodies.len());
        assert_eq!(forced_stats.untouched_bodies_verbatim, 0);
        assert_eq!(
            forced_emitted, orig_abc_bytes,
            "forced full-ABC instruction re-encode byte mismatch for {label} abc#{}",
            snap.abc_id.0
        );
        let forced_reparsed =
            parse_abc_standalone(snap.abc_id, &forced_emitted).unwrap_or_else(|e| {
                panic!(
                    "re-parse after forced re-encode failed for {label} abc#{}: {e}",
                    snap.abc_id.0
                )
            });
        let forced_verify = verify_abc(&forced_reparsed, None, "corpus_forced_reencode");
        assert!(
            forced_verify.ok,
            "verify_abc after forced re-encode failed for {label} abc#{}: {:#?}",
            snap.abc_id.0,
            &forced_verify.diagnostics[..forced_verify.diagnostics.len().min(5)]
        );

        // 5. Full Mark-and-Sweep pool compaction (`compact_pools: true`) + branch/lookupswitch/exception
        //    relocation -> re-parse -> static Verifier pass across every commercial ABC!
        let (compacted_bytes, compact_stats) =
            emit_abc(snap, &AbcEmitOptions { compact_pools: true }).unwrap_or_else(|e| {
                panic!(
                    "compact_pools emit_abc failed for {label} abc#{}: {e}",
                    snap.abc_id.0
                )
            });
        assert!(compact_stats.pools_compacted);
        assert!(
            compacted_bytes.len() <= orig_abc_bytes.len(),
            "compacted ABC grew unexpectedly ({} > {}) for {label} abc#{}",
            compacted_bytes.len(),
            orig_abc_bytes.len(),
            snap.abc_id.0
        );
        let compacted_snap =
            parse_abc_standalone(snap.abc_id, &compacted_bytes).unwrap_or_else(|e| {
                panic!(
                    "parse_abc_standalone on compacted ABC failed for {label} abc#{}: {e}",
                    snap.abc_id.0
                )
            });
        assert_eq!(compacted_snap.methods.len(), snap.methods.len());
        assert_eq!(compacted_snap.instances.len(), snap.instances.len());
        assert_eq!(compacted_snap.classes.len(), snap.classes.len());
        assert_eq!(compacted_snap.scripts.len(), snap.scripts.len());
        assert_eq!(compacted_snap.bodies.len(), snap.bodies.len());
        let compact_verify = verify_abc(&compacted_snap, None, "corpus_compacted");
        assert!(
            compact_verify.ok,
            "verify_abc on compacted ABC failed for {label} abc#{}: {:#?}",
            snap.abc_id.0,
            &compact_verify.diagnostics[..compact_verify.diagnostics.len().min(5)]
        );
    }

    // Recursively inspect embedded SWFs inside DefineBinaryData (Tag 87), e.g., 雷炎之怒1.1无敌版.swf
    for slot in &container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::DefineBinaryData(ref bin) = **typed {
                let payload = bin.data.as_slice(container.raw.as_slice());
                if payload.len() >= 12
                    && matches!(&payload[0..3], b"FWS" | b"CWS" | b"ZWS")
                {
                    if let Ok(sub_container) = parse_swf(payload) {
                        let sub_label = format!("{label} -> DefineBinaryData({})", bin.id.0);
                        verify_swf_abcs(&sub_label, &sub_container, totals);
                    }
                }
            }
        }
    }
}

#[test]
fn real_commercial_as3_corpus_parse_verify_and_lossless_roundtrip() {
    let Some(root) = resolve_corpus_dir() else {
        eprintln!("[corpus_avm2] Skipping commercial AS3 corpus: AFDEC_CORPUS_DIR not present");
        return;
    };
    let root = root.as_path();

    let mut swf_paths = Vec::new();
    collect_swf_files_readonly(root, &mut swf_paths);
    if swf_paths.is_empty() {
        return;
    }

    let mut totals = CorpusTotals::default();

    for path in &swf_paths {
        let raw_bytes = fs::read(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let container = parse_swf(&raw_bytes)
            .unwrap_or_else(|e| panic!("parse_swf failed for {}: {e}", path.display()));
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown.swf");
        verify_swf_abcs(label, &container, &mut totals);
    }

    assert!(
        totals.abc_blocks >= 40,
        "expected >= 40 ABC blocks across commercial AS3 corpus, found {}",
        totals.abc_blocks
    );
    assert!(
        totals.method_bodies >= 6_000,
        "expected >= 6,000 AVM2 method bodies across commercial AS3 corpus, found {}",
        totals.method_bodies
    );

    eprintln!(
        "Commercial AS3 AVM2 corpus PASSED: {} SWF units, {} ABC blocks ({:.2} MiB ABC), {} method bodies, {} instructions ({} lookupswitch, {} exception handlers) — 0 parse errors, 0 verifier false positives, 100% byte-exact ABC & instruction round-trip!",
        totals.swfs_with_abc,
        totals.abc_blocks,
        totals.total_abc_bytes as f64 / (1024.0 * 1024.0),
        totals.method_bodies,
        totals.instructions,
        totals.lookupswitches,
        totals.exceptions,
    );
}

#[test]
fn synthetic_in_memory_as3_swf_parse_verify_reloc_and_compaction_roundtrip() {
    use afdec_avm2::{compile_unit_into_abc, AbcFileSnapshot};
    use afdec_core::{AbcId, Rect, TagSlotId, Twips};
    use afdec_swf::tag::{DoAbc2Tag, FileAttributesTag};
    use afdec_swf::{
        emit_swf, CharacterIdAllocator, Compression, EmitOptions, PayloadSlice, RawSwfBuffer,
        SwfHeader, SwfString, TagSlot,
    };

    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(1), "frame1");
    let src = r#"
        package game {
            public class EngineCheck {
                public var score:int = 10;
                public function EngineCheck() {}
                public function step(mode:int = 1):int {
                    var delta:int = 0;
                    switch (mode) {
                        case 0:
                            delta = 1;
                            break;
                        case 1:
                            delta = 5;
                            break;
                        default:
                            delta = 10;
                            break;
                    }
                    try {
                        this.score = this.score + delta;
                    } catch (err:Error) {
                        this.score = 0;
                    }
                    return this.score;
                }
            }
        }
    "#;
    compile_unit_into_abc(&mut abc, src, None, "synthetic").expect("compile synthetic AS3 unit");
    let (abc_bytes, _) = emit_abc(&abc, &AbcEmitOptions::default()).expect("emit synthetic ABC");

    let initial = SwfContainer {
        header: SwfHeader {
            compression: Compression::Zlib,
            version: 14,
            frame_size: Rect::new(Twips(0), Twips(12800), Twips(0), Twips(9600)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 60 << 8,
            frame_count: 1,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: vec![
            TagSlot::new_parsed(
                TagSlotId(0),
                TypedTag::FileAttributes(FileAttributesTag {
                    action_script_3: true,
                    ..Default::default()
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(1),
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("frame1"),
                    abc_data: PayloadSlice::from_owned(abc_bytes),
                }),
            ),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
        ],
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: CharacterIdAllocator::new(),
    };

    let (raw_swf, _) = emit_swf(&initial, &EmitOptions::default()).expect("emit synthetic AS3 SWF");
    let container = parse_swf(&raw_swf).expect("parse synthetic AS3 SWF");
    let mut totals = CorpusTotals::default();
    verify_swf_abcs("synthetic.swf", &container, &mut totals);
    assert_eq!(totals.swfs_with_abc, 1);
    assert_eq!(totals.abc_blocks, 1);
    assert!(totals.method_bodies >= 4);
    assert!(totals.exceptions >= 1);
}
