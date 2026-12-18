//! Milestone M6 Real Commercial Large-Sample Release Performance Gate (`ARCHITECTURE.md` §6):
//!
//! **STRICTLY READ-ONLY**: never creates, modifies, or deletes any file under
//! `AFDEC_CORPUS_DIR`. Temporary differential export tests write exclusively
//! inside `std::env::temp_dir()` and clean up via RAII `Drop`.
//!
//! Hard Release SLA Gates (`#[cfg(not(debug_assertions))]`):
//! 1. ~20 MB+ commercial SWF (`雷炎之怒1.1无敌版.swf`, 26 MB) cold-start open & core index < 200 ms
//! 2. Single-method incremental `Afdec-AS3` compile + `avmplus` static verification < 10 ms
//! 3. Standalone `Patch SWF` host-context compile + static verification < 5 ms
//! 4. Single-component headless PNG render (with `debug_overlay`) < 30 ms

use afdec_engine::afdec_author::{
    AuthorCompression, AuthorVmKind, PatchCompileRequest, PatchSourceFile,
};
use afdec_engine::afdec_core::{CharacterId, CodeUri, SymbolUri};
use afdec_engine::afdec_graph::{DomainMemberKind, SymbolKind};
use afdec_engine::afdec_render::{DebugOverlayOptions, RenderRequest, RenderTarget};
use afdec_engine::{
    CodeReadFormat, Engine, MutationOp, WorkspaceOpenRequest, WorkspaceSaveRequest,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn resolve_corpus_dir() -> Option<PathBuf> {
    let raw = std::env::var_os("AFDEC_CORPUS_DIR")?;
    let p = PathBuf::from(raw);
    p.is_dir().then_some(p)
}

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        Self {
            path: std::env::temp_dir().join(format!("afdec_m6_{name}_{nanos}.swf")),
        }
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn snapshot_dir_fingerprint(dir: &Path) -> Vec<(String, u64, u128)> {
    let mut entries = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let meta = e.metadata().ok();
            let len = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            let mtime = meta
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            entries.push((name, len, mtime));
        }
    }
    entries.sort();
    entries
}

#[test]
fn m6_real_commercial_corpus_release_performance_and_readonly_gate() {
    let Some(corpus_root) = resolve_corpus_dir() else {
        eprintln!("[M6 skip] commercial corpus directory not present (AFDEC_CORPUS_DIR)");
        return;
    };
    let corpus_root = corpus_root.as_path();

    let is_release = !cfg!(debug_assertions);
    let before_fp = snapshot_dir_fingerprint(corpus_root);
    let engine = Engine::new();

    // ========================================================================
    // 1. Cold-Start Open & Core Indexing on 26 MB `雷炎之怒1.1无敌版.swf`
    // ========================================================================
    let leiyan_path = corpus_root.join("雷炎之怒1.1无敌版.swf");
    if !leiyan_path.is_file() {
        eprintln!(
            "[M6 skip] 雷炎之怒1.1无敌版.swf not present in {}",
            corpus_root.display()
        );
        return;
    }
    let leiyan_size_mb = fs::metadata(&leiyan_path).unwrap().len() as f64 / (1024.0 * 1024.0);

    let t_open = Instant::now();
    let leiyan_handle = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path: leiyan_path.clone(),
                max_depth: 1,
                alias: Some("leiyan".to_owned()),
            },
            None,
        )
        .expect("open 26MB 雷炎之怒1.1无敌版.swf");
    let leiyan_open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let leiyan_ws = leiyan_handle.workspace_id;

    eprintln!(
        "[M6 Bench 1] 雷炎之怒1.1无敌版.swf ({leiyan_size_mb:.2} MB) cold-start open + core index = {leiyan_open_ms:.2} ms | symbols={} classes={} xref_edges={}",
        leiyan_handle.overview.total_symbols,
        leiyan_handle.overview.total_as3_classes,
        leiyan_handle.overview.total_xref_edges,
    );
    if is_release {
        assert!(
            leiyan_open_ms < 200.0,
            "M6 Release SLA FAILED: 26MB SWF cold-start open took {leiyan_open_ms:.2} ms (limit < 200 ms)"
        );
    }

    // ========================================================================
    // 2. Single-Method Incremental `Afdec-AS3` Compile + `avmplus` Static Verify (< 10 ms)
    // ========================================================================
    let target_method_uri: CodeUri = engine
        .with_workspace_graph(leiyan_ws, |ws| {
            let movie = ws.movie_by_alias("leiyan")?;
            for abc in &movie.abcs {
                for cls in afdec_engine::afdec_avm2::lift::list_classes(abc) {
                    let inst = &abc.instances[cls.class_idx];
                    for tr in &inst.traits {
                        if let afdec_engine::afdec_avm2::TraitData::Method { method, .. } = tr.data
                        {
                            if let Some((_, body)) = abc.body_for_method(method) {
                                let code_len = body.code_bytes(&abc.backing_bytes).len();
                                if (12..=180).contains(&code_len) {
                                    let (_, lname, _) =
                                        afdec_engine::afdec_avm2::lift::extract_qname_parts(
                                            abc, tr.name,
                                        );
                                    let candidate = CodeUri::as3(
                                        "leiyan",
                                        &cls.qname,
                                        Some(lname.as_str().to_owned()),
                                    );
                                    if movie
                                        .resolve_as3_method(&cls.qname, Some(lname.as_str()))
                                        .is_some()
                                    {
                                        return Ok(candidate);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            panic!("expected an editable AS3 method in 雷炎之怒1.1无敌版.swf")
        })
        .expect("find target AS3 method");

    let decompiled = engine
        .code_read(leiyan_ws, &target_method_uri, CodeReadFormat::Decompiled)
        .expect("decompile target commercial AS3 method");

    // Warm up once, then measure hot single-method surgical compile + avmplus verify
    let _warm_edit = engine
        .apply_op(
            leiyan_ws,
            MutationOp::CodeWrite {
                uri: target_method_uri.clone(),
                source: decompiled.content.clone(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect("warm surgical AS3 method recompile");

    let t_method = Instant::now();
    let method_res = engine
        .apply_op(
            leiyan_ws,
            MutationOp::CodeWrite {
                uri: target_method_uri.clone(),
                source: decompiled.content.clone(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect("hot surgical AS3 method recompile + verify");
    let method_compile_ms = t_method.elapsed().as_secs_f64() * 1000.0;
    assert!(method_res.committed);
    assert!(method_res.verify_report.as_ref().unwrap().ok);

    eprintln!(
        "[M6 Bench 2] Single-method incremental Afdec-AS3 compile + avmplus verify ({target_method_uri}) = {method_compile_ms:.3} ms"
    );
    if is_release {
        assert!(
            method_compile_ms < 10.0,
            "M6 Release SLA FAILED: single-method incremental compile+verify took {method_compile_ms:.3} ms (limit < 10 ms)"
        );
    }

    // Verify Zero-Ripple differential writeback (`untouched_tags_verbatim > 99%`)
    let tmp_mod = TempFileGuard::new("leiyan_mod");
    let save_res = engine
        .workspace_save(
            leiyan_ws,
            &WorkspaceSaveRequest {
                output_path: tmp_mod.path.clone(),
                movie_alias: None,
                compression: None,
                compact_pools: false,
                preserve_trailing_bytes: true,
            },
        )
        .expect("save zero-ripple mod swf");
    let st = &save_res.saved_files[0];
    let total_tags = st.dirty_tags_reencoded + st.untouched_tags_verbatim;
    let verbatim_pct = (st.untouched_tags_verbatim as f64 / total_tags.max(1) as f64) * 100.0;
    eprintln!(
        "[M6 Zero-Ripple] dirty_tags={} untouched_verbatim={} ({verbatim_pct:.2}% verbatim)",
        st.dirty_tags_reencoded, st.untouched_tags_verbatim
    );
    assert!(verbatim_pct > 99.0);

    // ========================================================================
    // 3. Standalone Host-Context `Patch SWF` Compile + Static Verify (< 5 ms)
    // ========================================================================
    let host_class_qname: (String, String) = engine
        .with_workspace_graph(leiyan_ws, |ws| {
            for entry in ws.app_domains.all_classes() {
                if !entry.is_interface
                    && !entry.is_final
                    && !entry.class_id.name.is_empty()
                    && entry
                        .class_id
                        .name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_')
                    && entry
                        .class_id
                        .ns_uri
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
                    && entry
                        .instance_members
                        .values()
                        .flatten()
                        .any(|m| m.kind == DomainMemberKind::Slot)
                {
                    return Ok((
                        entry.class_id.ns_uri.to_string(),
                        entry.class_id.name.to_string(),
                    ));
                }
            }
            Ok(("flash.display".to_owned(), "Sprite".to_owned()))
        })
        .expect("pick host class");

    let import_stmt = if host_class_qname.0.is_empty() {
        String::new()
    } else {
        format!("import {}.{};", host_class_qname.0, host_class_qname.1)
    };
    let patch_src = format!(
        r#"
        package m6patch {{
            import flash.display.Sprite;
            {import_stmt}
            public class LiveHook extends Sprite {{
                public var hostRef:{cls};
                public function LiveHook() {{ super(); }}
                public function attach(target:{cls}):void {{ this.hostRef = target; }}
            }}
        }}
        "#,
        cls = host_class_qname.1
    );
    let patch_req = PatchCompileRequest {
        vm: AuthorVmKind::Avm2,
        sources: vec![PatchSourceFile {
            virtual_path: "m6patch/LiveHook.as".to_owned(),
            source: patch_src,
        }],
        entry_class: Some("m6patch.LiveHook".to_owned()),
        swf_version: 14,
        compression: AuthorCompression::None,
        target_movie: None,
        abc_name: Some("m6_live_hook".to_owned()),
    };
    // Warm up BuiltinCatalog OnceLock, then measure hot compile+verify
    let _ = engine
        .compile_patch_swf(Some(leiyan_ws), &patch_req)
        .expect("warm host patch compile");
    let patch_out = engine
        .compile_patch_swf(Some(leiyan_ws), &patch_req)
        .expect("hot host patch compile");
    assert!(patch_out.verify_report.ok);
    eprintln!(
        "[M6 Bench 3] Host-linked Patch SWF compile + verify = {:.3} ms ({} bytes)",
        patch_out.compile_and_verify_ms,
        patch_out.swf_bytes.len()
    );
    if is_release {
        assert!(
            patch_out.compile_and_verify_ms < 5.0,
            "M6 Release SLA FAILED: host Patch SWF compile+verify took {:.3} ms (limit < 5 ms)",
            patch_out.compile_and_verify_ms
        );
    }

    // ========================================================================
    // 4. Single-Component Headless PNG Render (with `debug_overlay`, < 30 ms)
    // ========================================================================
    let render_cid: CharacterId = engine
        .with_workspace_graph(leiyan_ws, |ws| {
            let movie = ws.movie_by_alias("leiyan")?;
            let mut best: Option<(CharacterId, usize)> = None;
            for (&cid, entry) in &movie.symbols {
                if entry.kind == SymbolKind::Sprite {
                    if let Some(tl) = movie.timelines.get(&cid) {
                        if (2..=25).contains(&tl.tracks.len())
                            && best.map_or(true, |(_, n)| tl.tracks.len() > n)
                        {
                            best = Some((cid, tl.tracks.len()));
                        }
                    }
                }
            }
            Ok(best.map_or(CharacterId::STAGE, |(cid, _)| cid))
        })
        .expect("pick UI sprite");

    let render_req = RenderRequest {
        target: RenderTarget::Symbol {
            uri: SymbolUri::from_id("leiyan", render_cid),
            frame: 1,
        },
        scale: 1.0,
        region_px: None,
        padding_px: 4.0,
        background: None,
        isolate_child_path: None,
        debug_overlay: Some(DebugOverlayOptions::default()),
    };
    // Warm up host system font discovery once, then measure component render
    let _warm_render = engine
        .visual_render(leiyan_ws, &render_req)
        .expect("warm render");
    let t_render = Instant::now();
    let render_out = engine
        .visual_render(leiyan_ws, &render_req)
        .expect("hot component render with debug_overlay");
    let render_ms = t_render.elapsed().as_secs_f64() * 1000.0;
    assert!(render_out.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    eprintln!(
        "[M6 Bench 4] Single-component PNG render + debug_overlay (char={}, {}x{}, {} boxes) = {render_ms:.2} ms",
        render_cid.0,
        render_out.width_px,
        render_out.height_px,
        render_out.child_boxes.len()
    );
    if is_release {
        assert!(
            render_ms < 30.0,
            "M6 Release SLA FAILED: component render + debug_overlay took {render_ms:.2} ms (limit < 30 ms)"
        );
    }

    // Close first workspace to verify clean memory drop before opening additional giant samples
    engine.workspace_close(leiyan_ws).expect("close leiyan ws");

    // ========================================================================
    // 5. Additional Giant Commercial Samples (Release-mode full telemetry)
    // ========================================================================
    if is_release {
        let dnf_path = corpus_root.join("传动DNF.swf");
        if dnf_path.is_file() {
            let dnf_mb = fs::metadata(&dnf_path).unwrap().len() as f64 / (1024.0 * 1024.0);
            let t_dnf = Instant::now();
            let dnf_h = engine
                .workspace_open(
                    &WorkspaceOpenRequest {
                        path: dnf_path,
                        max_depth: 1,
                        alias: Some("dnf".to_owned()),
                    },
                    None,
                )
                .expect("open 47MB 传动DNF.swf");
            let dnf_ms = t_dnf.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[M6 Bench 5] 传动DNF.swf ({dnf_mb:.2} MB) cold-start open + core index = {dnf_ms:.2} ms | symbols={} classes={} as2_units={} xref_edges={}",
                dnf_h.overview.total_symbols,
                dnf_h.overview.total_as3_classes,
                dnf_h.overview.total_as2_units,
                dnf_h.overview.total_xref_edges,
            );
            engine.workspace_close(dnf_h.workspace_id).unwrap();
        }

        let jy_path = corpus_root.join("金庸群侠传3加强版");
        if jy_path.is_dir() {
            let t_jy = Instant::now();
            let jy_h = engine
                .workspace_open(
                    &WorkspaceOpenRequest {
                        path: jy_path,
                        max_depth: 8,
                        alias: None,
                    },
                    None,
                )
                .expect("open 261-SWF 金庸群侠传3加强版");
            let jy_ms = t_jy.elapsed().as_secs_f64() * 1000.0;
            assert!(jy_h.overview.movie_count >= 260);
            eprintln!(
                "[M6 Bench 6] 金庸群侠传3加强版 ({} SWFs) multi-file open + global Xref = {jy_ms:.2} ms ({:.2} s) | symbols={} as2_units={} xref_edges={}",
                jy_h.overview.movie_count,
                jy_ms / 1000.0,
                jy_h.overview.total_symbols,
                jy_h.overview.total_as2_units,
                jy_h.overview.total_xref_edges,
            );
            engine.workspace_close(jy_h.workspace_id).unwrap();
        }
    }

    // Verify 100% read-only integrity of corpus directory
    let after_fp = snapshot_dir_fingerprint(corpus_root);
    assert_eq!(
        before_fp, after_fp,
        "STRICT READ-ONLY VIOLATION: corpus directory changed!"
    );
}

#[test]
fn synthetic_in_memory_m6_pipeline_open_edit_patch_and_render_smoke() {
    use afdec_engine::afdec_author::{AuthorSourceUnit, MovieBuildSpec, MovieBuilder};
    use afdec_engine::afdec_graph::VgFormat;

    let mut spec = MovieBuildSpec::avm2(320.0, 240.0, 60.0);
    spec.alias = "synth".to_owned();
    spec.document_class = None;
    spec.initial_sources.push(AuthorSourceUnit {
        virtual_path: "game/Actor.as".to_owned(),
        source: r#"
            package game {
                public class Actor {
                    public var hp:int = 100;
                    public function Actor() {}
                    public function boost(delta:int = 5):int {
                        this.hp = this.hp + delta;
                        return this.hp;
                    }
                }
            }
        "#
        .to_owned(),
    });
    let swf_bytes = MovieBuilder::build_swf_bytes(&spec).expect("build synthetic SWF bytes");
    let src_file = TempFileGuard::new("synth_src");
    fs::write(&src_file.path, &swf_bytes).expect("write synthetic temp SWF");

    let engine = Engine::new();
    let handle = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path: src_file.path.clone(),
                max_depth: 1,
                alias: Some("synth".to_owned()),
            },
            None,
        )
        .expect("open synthetic workspace");
    let ws_id = handle.workspace_id;

    let method_uri = CodeUri::as3("synth", "game.Actor", Some("boost".to_owned()));
    let read_before = engine
        .code_read(ws_id, &method_uri, CodeReadFormat::Decompiled)
        .expect("read boost method");
    let edit_res = engine
        .apply_op(
            ws_id,
            MutationOp::CodeWrite {
                uri: method_uri.clone(),
                source: "public function boost(delta:int = 25):int { this.hp = this.hp + delta * 2; return this.hp; }".to_owned(),
                expected_hash: Some(read_before.content_hash),
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect("surgical method edit");
    assert!(edit_res.committed);

    let _vg_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "synth".to_owned(),
                target_uri: None,
                format: VgFormat::Svg,
                spec: None,
                svg: Some("<svg viewBox=\"0 0 60 40\"><rect x=\"2\" y=\"2\" width=\"56\" height=\"36\" fill=\"#22aa88\"/></svg>".to_owned()),
                planar_weld: true,
            },
            None,
        )
        .expect("write synthetic SVG shape");

    let patch_req = PatchCompileRequest {
        vm: AuthorVmKind::Avm2,
        sources: vec![PatchSourceFile {
            virtual_path: "mod/SynthHook.as".to_owned(),
            source: "package mod { import game.Actor; public class SynthHook { public function SynthHook() {} public function apply(a:Actor):int { return a.boost(); } } }".to_owned(),
        }],
        entry_class: Some("mod.SynthHook".to_owned()),
        swf_version: 14,
        compression: AuthorCompression::None,
        target_movie: Some("synth".to_owned()),
        abc_name: Some("synth_hook".to_owned()),
    };
    let patch_out = engine
        .compile_patch_swf(Some(ws_id), &patch_req)
        .expect("compile host-linked patch against synthetic workspace");
    assert!(patch_out.verify_report.ok);

    let render_out = engine
        .visual_render(
            ws_id,
            &RenderRequest {
                target: RenderTarget::Symbol {
                    uri: SymbolUri::from_id("synth", CharacterId(1)),
                    frame: 1,
                },
                scale: 1.0,
                region_px: None,
                padding_px: 2.0,
                background: None,
                isolate_child_path: None,
                debug_overlay: Some(DebugOverlayOptions::default()),
            },
        )
        .expect("render synthetic symbol");
    assert!(render_out.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let dst_file = TempFileGuard::new("synth_out");
    let saved = engine
        .workspace_save(
            ws_id,
            &WorkspaceSaveRequest {
                output_path: dst_file.path.clone(),
                movie_alias: None,
                compression: None,
                compact_pools: false,
                preserve_trailing_bytes: true,
            },
        )
        .expect("save synthetic workspace");
    assert_eq!(saved.saved_files.len(), 1);
    engine.workspace_close(ws_id).expect("close synthetic workspace");
}
