//! Hard acceptance test suite for `crates/afdec-engine`:
//! 1. From-scratch AVM2 closed loop (`workspace_create` -> Afdec-VG panel/button/EditText -> AS3 class -> VerifyPipeline -> headless PNG render -> save `.swf` -> re-open);
//! 2. From-scratch AVM1 closed loop (`workspace_create(avm1)` -> Afdec-VG panel/button/EditText -> AS2 scripts -> VerifyPipeline -> headless PNG render -> save `.swf` -> re-open);
//! 3. `apply_batch` step-3 atomicity (unbalanced stack bytecode + undefined symbol) & zero `head`/`XrefGraph` pollution + `dry_run`;
//! 4. Explicit multi-step transaction (`Begin` -> staged `render` preview -> failed `Commit` `TxFailed` -> repair -> `Commit` + `Rollback`);
//! 5. CoW snapshot DAG `O(1)` `checkout` across historical, forward, and divergent branches + optimistic lock (`-32004`) + cooperative cancellation (`-32099`) + minimal-diff `workspace_save` telemetry.

use afdec_author::MovieBuildSpec;
use afdec_core::{
    AfdecErrorCode, As2Target, CharacterId, CodeUri, Matrix2D, RectPx, RevisionId, Rgb, Rgba,
    RgbaHex, SymbolUri, Twips,
};
use afdec_engine::{
    CancellationToken, CodeReadFormat, Engine, EngineError, MutationOp, MutationStepOutput,
    SceneSymbolOp, TimelineMutationOp, TxAction, WorkspaceOpenRequest, WorkspaceSaveRequest,
    WorkspaceStatus,
};
use afdec_graph::{TrackKeyframe, VgFormat};
use afdec_render::{RenderRequest, RenderTarget};
use afdec_vg::{
    CoordUnit, TextAlign, VgButtonChild, VgButtonSpec, VgEditTextSpec, VgFill, VgLayer,
    VgPrimitive, VgShapeSpec, VisualAssetSpec,
};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn translate_px(dx: f64, dy: f64) -> Matrix2D {
    Matrix2D {
        tx: Twips::from_px_f64(dx),
        ty: Twips::from_px_f64(dy),
        ..Matrix2D::IDENTITY
    }
}

fn temp_swf_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("afdec_engine_test_{tag}_{nanos}.swf"))
}

fn rect_shape(w: f32, h: f32, fill_rgba: Rgba) -> VisualAssetSpec {
    VisualAssetSpec::Shape(VgShapeSpec {
        coordinate_unit: CoordUnit::Px,
        layers: vec![VgLayer {
            fill: Some(VgFill::Solid {
                color: RgbaHex(fill_rgba),
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 0.0,
                y: 0.0,
                w,
                h,
                rx: 8.0,
                ry: 8.0,
            }],
        }],
        ..VgShapeSpec::default()
    })
}

fn dynamic_text(w: f32, h: f32, initial_text: &str, var_name: Option<&str>) -> VisualAssetSpec {
    VisualAssetSpec::EditText(VgEditTextSpec {
        bounds_px: RectPx {
            x: 0.0,
            y: 0.0,
            w,
            h,
        },
        font_ref: None,
        font_size_px: 18.0,
        color: Some(RgbaHex(Rgba::new(0xFF, 0xFF, 0xFF, 0xFF))),
        align: TextAlign::Center,
        initial_text: Some(initial_text.to_owned()),
        variable_name: var_name.map(str::to_owned),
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
    })
}

fn extract_visual_char_id(step: &MutationStepOutput) -> CharacterId {
    match step {
        MutationStepOutput::Visual(v) => v.character_id,
        other => panic!("expected Visual step output, got {other:?}"),
    }
}

fn extract_symbol_char_id(step: &MutationStepOutput) -> CharacterId {
    match step {
        MutationStepOutput::Symbol { character_id, .. } => *character_id,
        other => panic!("expected Symbol step output, got {other:?}"),
    }
}

#[test]
fn from_scratch_avm2_vg_ui_as3_verify_render_save_reopen_closed_loop() {
    let engine = Engine::new();
    let mut spec = MovieBuildSpec::avm2(400.0, 240.0, 60.0);
    spec.bg_color = Rgb::new(0x10, 0x14, 0x1E);
    spec.document_class = Some("ui.AppRoot".to_owned());

    let handle = engine
        .workspace_create(&spec)
        .expect("workspace_create(avm2)");
    let ws_id = handle.workspace_id;
    assert_eq!(handle.head_revision, RevisionId(0));

    // 1. Draw panel background shape, button face shapes, SimpleButton (auto hit-state), and EditText
    let panel_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(320.0, 160.0, Rgba::new(0x28, 0x3C, 0x5A, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .expect("create panel shape");
    let panel_id = extract_visual_char_id(&panel_res.step_outputs[0]);

    let btn_up_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(120.0, 40.0, Rgba::new(0x2E, 0xCC, 0x71, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .expect("create button up shape");
    let btn_up_id = extract_visual_char_id(&btn_up_res.step_outputs[0]);

    let btn_down_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(120.0, 40.0, Rgba::new(0x1E, 0x84, 0x49, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .expect("create button down shape");
    let btn_down_id = extract_visual_char_id(&btn_down_res.step_outputs[0]);

    let btn_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(VisualAssetSpec::SimpleButton(VgButtonSpec {
                    track_as_menu: false,
                    up: vec![VgButtonChild {
                        depth: 1,
                        character_id: btn_up_id,
                        matrix: Matrix2D::IDENTITY,
                        color_transform: Default::default(),
                        filters: Vec::new(),
                        blend_mode: Default::default(),
                    }],
                    over: vec![VgButtonChild {
                        depth: 1,
                        character_id: btn_up_id,
                        matrix: Matrix2D::IDENTITY,
                        color_transform: Default::default(),
                        filters: Vec::new(),
                        blend_mode: Default::default(),
                    }],
                    down: vec![VgButtonChild {
                        depth: 1,
                        character_id: btn_down_id,
                        matrix: Matrix2D::IDENTITY,
                        color_transform: Default::default(),
                        filters: Vec::new(),
                        blend_mode: Default::default(),
                    }],
                    hit: Vec::new(), // auto-synthesized hit state!
                })),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .expect("create SimpleButton");
    let btn_id = extract_visual_char_id(&btn_res.step_outputs[0]);

    let txt_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(dynamic_text(280.0, 32.0, "READY", None)),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .expect("create EditText");
    let txt_id = extract_visual_char_id(&txt_res.step_outputs[0]);

    // 2. Create a UI Panel Sprite, mount panel+button+text inside it, place Sprite on Stage,
    //    and write & bind the `ui.HudPanel` AS3 class with MouseEvent.CLICK logic!
    let sprite_res = engine
        .apply_op(
            ws_id,
            MutationOp::SceneMutateSymbol(SceneSymbolOp::CreateSprite {
                movie_alias: "main".to_owned(),
                frame_count: 1,
                export_name: None,
                as3_class: None,
            }),
            None,
        )
        .expect("create HudPanel sprite");
    let sprite_id = extract_symbol_char_id(&sprite_res.step_outputs[0]);

    let mut kf_btn = TrackKeyframe::empty(1);
    kf_btn.matrix = Some(translate_px(100.0, 95.0));
    let mut kf_txt = TrackKeyframe::empty(1);
    kf_txt.matrix = Some(translate_px(20.0, 30.0));
    let mut kf_panel = TrackKeyframe::empty(1);
    kf_panel.matrix = Some(translate_px(40.0, 40.0));

    let hud_as3 = r#"
        package ui {
            import flash.display.MovieClip;
            import flash.display.SimpleButton;
            import flash.events.MouseEvent;
            import flash.text.TextField;
            public class HudPanel extends MovieClip {
                public var startBtn:SimpleButton;
                public var statusTxt:TextField;
                public var clicks:int = 0;
                public function HudPanel() {
                    super();
                    if (this.startBtn != null) {
                        this.startBtn.addEventListener(MouseEvent.CLICK, this.onStartClick);
                    }
                }
                private function onStartClick(e:MouseEvent):void {
                    this.clicks = this.clicks + 1;
                    if (this.statusTxt != null) {
                        this.statusTxt.text = "STARTED";
                    }
                }
            }
        }
    "#;

    let batch_res = engine
        .apply_batch(
            ws_id,
            vec![
                MutationOp::SceneMutateTimeline {
                    uri: SymbolUri::from_id("main", sprite_id),
                    ops: vec![
                        TimelineMutationOp::AddTrack {
                            depth: 1,
                            character_id: panel_id,
                            instance_name: None,
                            start_frame: 1,
                            end_frame: 1,
                            clip_depth: None,
                            initial_keyframe: TrackKeyframe::empty(1),
                        },
                        TimelineMutationOp::AddTrack {
                            depth: 2,
                            character_id: btn_id,
                            instance_name: Some("startBtn".to_owned()),
                            start_frame: 1,
                            end_frame: 1,
                            clip_depth: None,
                            initial_keyframe: kf_btn,
                        },
                        TimelineMutationOp::AddTrack {
                            depth: 3,
                            character_id: txt_id,
                            instance_name: Some("statusTxt".to_owned()),
                            start_frame: 1,
                            end_frame: 1,
                            clip_depth: None,
                            initial_keyframe: kf_txt,
                        },
                    ],
                },
                MutationOp::SceneMutateTimeline {
                    uri: SymbolUri::stage("main"),
                    ops: vec![TimelineMutationOp::AddTrack {
                        depth: 1,
                        character_id: sprite_id,
                        instance_name: Some("hud".to_owned()),
                        start_frame: 1,
                        end_frame: 1,
                        clip_depth: None,
                        initial_keyframe: kf_panel,
                    }],
                },
                MutationOp::CodeWrite {
                    uri: CodeUri::as3("main", "ui.HudPanel", None),
                    source: hud_as3.to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
                MutationOp::SceneMutateSymbol(SceneSymbolOp::BindClass {
                    uri: SymbolUri::from_id("main", sprite_id),
                    class_name: Some("ui.HudPanel".to_owned()),
                }),
            ],
            false,
            Some("assemble HudPanel UI & AS3 logic".to_owned()),
            None,
        )
        .expect("atomic batch UI + AS3 build");
    assert!(batch_res.committed);
    assert!(batch_res.verify_report.as_ref().unwrap().ok);

    // 3. Full VerifyPipeline check
    let full_rep = engine
        .verify_workspace(ws_id, None, None)
        .expect("full verify");
    assert!(full_rep.ok, "unexpected verify errors: {:?}", full_rep.diagnostics);

    // 4. Headless PNG Render
    let render_out = engine
        .visual_render(
            ws_id,
            &RenderRequest {
                target: RenderTarget::Stage {
                    movie: "main".to_owned(),
                    frame: 1,
                },
                scale: 1.0,
                region_px: None,
                padding_px: 0.0,
                background: Some(RgbaHex(Rgba::new(0x10, 0x14, 0x1E, 0xFF))),
                isolate_child_path: None,
                debug_overlay: None,
            },
        )
        .expect("headless render AVM2 UI");
    assert!(render_out.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert!(render_out.width_px > 0 && render_out.height_px > 0);
    assert!(render_out.png_bytes.len() > 256);

    // 5. Save `.swf` to disk and re-open cleanly
    let swf_path = temp_swf_path("avm2_closed_loop");
    let save_res = engine
        .workspace_save(
            ws_id,
            &WorkspaceSaveRequest {
                output_path: swf_path.clone(),
                movie_alias: None,
                compression: None,
                compact_pools: true,
                preserve_trailing_bytes: true,
            },
        )
        .expect("save avm2 swf");
    assert_eq!(save_res.saved_files.len(), 1);
    assert_eq!(save_res.saved_files[0].sha256.len(), 64);

    let reopened = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path: swf_path.clone(),
                max_depth: 1,
                alias: Some("reopened".to_owned()),
            },
            None,
        )
        .expect("reopen saved avm2 swf");
    let reopen_verify = engine
        .verify_workspace(reopened.workspace_id, None, None)
        .expect("verify reopened avm2");
    assert!(reopen_verify.ok);
    let read_code = engine
        .code_read(
            reopened.workspace_id,
            &CodeUri::as3("reopened", "ui.HudPanel", None),
            CodeReadFormat::Decompiled,
        )
        .expect("decompile reopened HudPanel");
    assert!(read_code.content.contains("onStartClick"));

    let _ = std::fs::remove_file(&swf_path);
}

#[test]
fn from_scratch_avm1_vg_ui_as2_verify_render_save_reopen_closed_loop() {
    let engine = Engine::new();
    let spec = MovieBuildSpec::avm1(400.0, 240.0, 30.0);
    let handle = engine
        .workspace_create(&spec)
        .expect("workspace_create(avm1)");
    let ws_id = handle.workspace_id;

    let bg_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(300.0, 140.0, Rgba::new(0x34, 0x49, 0x5E, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .expect("avm1 panel");
    let bg_id = extract_visual_char_id(&bg_res.step_outputs[0]);

    let btn_face_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(100.0, 36.0, Rgba::new(0xE6, 0x7E, 0x22, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .expect("avm1 btn face");
    let btn_face_id = extract_visual_char_id(&btn_face_res.step_outputs[0]);

    let btn_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(VisualAssetSpec::SimpleButton(VgButtonSpec {
                    track_as_menu: false,
                    up: vec![VgButtonChild {
                        depth: 1,
                        character_id: btn_face_id,
                        matrix: Matrix2D::IDENTITY,
                        color_transform: Default::default(),
                        filters: Vec::new(),
                        blend_mode: Default::default(),
                    }],
                    over: Vec::new(),
                    down: Vec::new(),
                    hit: Vec::new(),
                })),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .expect("avm1 SimpleButton");
    let btn_id = extract_visual_char_id(&btn_res.step_outputs[0]);

    let txt_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(dynamic_text(200.0, 30.0, "HP: 100", Some("hp_label"))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .expect("avm1 EditText");
    let txt_id = extract_visual_char_id(&txt_res.step_outputs[0]);

    let mut kf_btn = TrackKeyframe::empty(1);
    kf_btn.matrix = Some(translate_px(100.0, 80.0));
    let mut kf_txt = TrackKeyframe::empty(1);
    kf_txt.matrix = Some(translate_px(50.0, 20.0));

    engine
        .apply_batch(
            ws_id,
            vec![
                MutationOp::SceneMutateTimeline {
                    uri: SymbolUri::stage("main"),
                    ops: vec![
                        TimelineMutationOp::AddTrack {
                            depth: 1,
                            character_id: bg_id,
                            instance_name: None,
                            start_frame: 1,
                            end_frame: 1,
                            clip_depth: None,
                            initial_keyframe: TrackKeyframe::empty(1),
                        },
                        TimelineMutationOp::AddTrack {
                            depth: 2,
                            character_id: btn_id,
                            instance_name: Some("healBtn".to_owned()),
                            start_frame: 1,
                            end_frame: 1,
                            clip_depth: None,
                            initial_keyframe: kf_btn,
                        },
                        TimelineMutationOp::AddTrack {
                            depth: 3,
                            character_id: txt_id,
                            instance_name: None,
                            start_frame: 1,
                            end_frame: 1,
                            clip_depth: None,
                            initial_keyframe: kf_txt,
                        },
                    ],
                },
                MutationOp::CodeWrite {
                    uri: CodeUri::as2(
                        "main",
                        As2Target::RootFrameAction {
                            frame: 1,
                            action_index: 0,
                        },
                    ),
                    source: "var hp_label = \"HP: 100\"; stop();".to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
                MutationOp::CodeWrite {
                    uri: CodeUri::as2(
                        "main",
                        As2Target::ButtonCond {
                            button: btn_id,
                            cond_index: 0,
                        },
                    ),
                    source: "on(release) { _root.hp_label = \"HP: 999\"; }".to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
            ],
            false,
            Some("assemble AVM1 UI + AS2 scripts".to_owned()),
            None,
        )
        .expect("avm1 batch");

    let verify_rep = engine
        .verify_workspace(ws_id, None, None)
        .expect("verify avm1");
    assert!(verify_rep.ok);

    let render_out = engine
        .visual_render(
            ws_id,
            &RenderRequest {
                target: RenderTarget::Stage {
                    movie: "main".to_owned(),
                    frame: 1,
                },
                scale: 1.0,
                region_px: None,
                padding_px: 0.0,
                background: Some(RgbaHex(Rgba::new(0x00, 0x00, 0x00, 0xFF))),
                isolate_child_path: None,
                debug_overlay: None,
            },
        )
        .expect("render avm1 UI");
    assert!(render_out.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let swf_path = temp_swf_path("avm1_closed_loop");
    engine
        .workspace_save(
            ws_id,
            &WorkspaceSaveRequest {
                output_path: swf_path.clone(),
                movie_alias: None,
                compression: None,
                compact_pools: false,
                preserve_trailing_bytes: true,
            },
        )
        .expect("save avm1 swf");

    let reopened = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path: swf_path.clone(),
                max_depth: 1,
                alias: Some("avm1_reopen".to_owned()),
            },
            None,
        )
        .expect("reopen avm1 swf");
    let units = engine
        .code_list_units(reopened.workspace_id, None)
        .expect("list avm1 units");
    assert!(
        units.len() >= 2,
        "expected both frame1 DoAction and button cond action, got {}",
        units.len()
    );
    assert!(
        engine
            .verify_workspace(reopened.workspace_id, None, None)
            .unwrap()
            .ok
    );

    let _ = std::fs::remove_file(&swf_path);
}

#[test]
fn apply_batch_step3_failure_atomic_rollback_and_zero_xref_pollution() {
    let engine = Engine::new();
    let mut spec = MovieBuildSpec::avm2(640.0, 480.0, 60.0);
    spec.document_class = Some("app.Root".to_owned());
    let handle = engine.workspace_create(&spec).expect("create");
    let ws_id = handle.workspace_id;

    let (before_rev, before_symbols, before_classes, before_xref_edges) = {
        let (_, rev) = engine.workspace_status(ws_id).unwrap();
        let ws = engine.snapshot_graph(ws_id).unwrap();
        let m = ws.movie_by_alias("main").unwrap();
        (
            rev,
            m.symbols.len(),
            ws.app_domains.class_count(),
            ws.xref.edge_count(),
        )
    };

    // Subcase A: Step 3 injects unbalanced-stack raw_bytecode -> must fail with -32030 & causal report
    let err_stack = engine
        .apply_batch(
            ws_id,
            vec![
                MutationOp::VisualWriteVg {
                    movie_alias: "main".to_owned(),
                    target_uri: None,
                    format: VgFormat::AfdecVg,
                    spec: Some(rect_shape(50.0, 50.0, Rgba::new(0xFF, 0, 0, 0xFF))),
                    svg: None,
                    planar_weld: false,
                },
                MutationOp::CodeWrite {
                    uri: CodeUri::as3("main", "app.GoodHelper", None),
                    source: r#"
                        package app {
                            public class GoodHelper {
                                public function ping():int { return 42; }
                            }
                        }
                    "#
                    .to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
                MutationOp::CodeWrite {
                    uri: CodeUri::as3("main", "app.BrokenStack", None),
                    source: r#"
                        package app {
                            public class BrokenStack {
                                public function crash(flag:Boolean):void {
                                    raw_bytecode(in: [flag], out: [], stack_delta: 0) {
                                        getlocal 1
                                        iffalse L_else
                                        pushbyte 1
                                        pushbyte 2
                                        jump L_merge
                                      L_else:
                                        pushbyte 3
                                      L_merge:
                                        pop
                                    }
                                }
                            }
                        }
                    "#
                    .to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
            ],
            false,
            None,
            None,
        )
        .expect_err("step 3 unbalanced stack must fail batch atomically");

    assert_eq!(err_stack.code(), AfdecErrorCode::VerificationFailed);
    assert_eq!(err_stack.numeric_code(), -32030);
    if let EngineError::VerificationFailed { ref report } = err_stack {
        assert!(!report.ok);
        assert!(report.error_count() >= 1);
    } else {
        panic!("expected VerificationFailed, got {err_stack:?}");
    }

    // Assert 100% zero pollution on head, symbols, app_domains, and XrefGraph!
    let (_, after_rev) = engine.workspace_status(ws_id).unwrap();
    let ws_after = engine.snapshot_graph(ws_id).unwrap();
    assert_eq!(after_rev, before_rev);
    assert_eq!(ws_after.movie_by_alias("main").unwrap().symbols.len(), before_symbols);
    assert_eq!(ws_after.app_domains.class_count(), before_classes);
    assert_eq!(ws_after.xref.edge_count(), before_xref_edges);
    assert!(ws_after.app_domains.resolve_class("app.GoodHelper").is_none());

    // Subcase B: Step 3 references an undefined symbol -> must fail & leave zero pollution!
    let err_sym = engine
        .apply_batch(
            ws_id,
            vec![
                MutationOp::VisualWriteVg {
                    movie_alias: "main".to_owned(),
                    target_uri: None,
                    format: VgFormat::AfdecVg,
                    spec: Some(rect_shape(40.0, 40.0, Rgba::new(0, 0xFF, 0, 0xFF))),
                    svg: None,
                    planar_weld: false,
                },
                MutationOp::CodeWrite {
                    uri: CodeUri::as3("main", "app.GoodHelper2", None),
                    source: r#"
                        package app {
                            public class GoodHelper2 {
                                public function ok():int { return 7; }
                            }
                        }
                    "#
                    .to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
                MutationOp::CodeWrite {
                    uri: CodeUri::as3("main", "app.BadRef", None),
                    source: r#"
                        package app {
                            public class BadRef {
                                public function oops():int {
                                    return totallyUndefinedGlobalSymbol + 1;
                                }
                            }
                        }
                    "#
                    .to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
            ],
            false,
            None,
            None,
        )
        .expect_err("step 3 undefined symbol must fail batch atomically");
    assert_eq!(err_sym.code(), AfdecErrorCode::SymbolResolutionError);

    let (_, after_rev_b) = engine.workspace_status(ws_id).unwrap();
    let ws_after_b = engine.snapshot_graph(ws_id).unwrap();
    assert_eq!(after_rev_b, before_rev);
    assert_eq!(ws_after_b.movie_by_alias("main").unwrap().symbols.len(), before_symbols);
    assert_eq!(ws_after_b.app_domains.class_count(), before_classes);
    assert_eq!(ws_after_b.xref.edge_count(), before_xref_edges);

    // Subcase C: `dry_run: true` returns diff & VerifyReport without advancing `head`
    let dry = engine
        .apply_batch(
            ws_id,
            vec![MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(60.0, 60.0, Rgba::new(0, 0, 0xFF, 0xFF))),
                svg: None,
                planar_weld: false,
            }],
            true,
            None,
            None,
        )
        .expect("dry_run batch");
    assert!(dry.dry_run);
    assert!(!dry.committed);
    assert_eq!(dry.revision_id, before_rev);
    assert!(dry.verify_report.unwrap().ok);
    assert!(!dry.diff.unwrap().is_empty());
    assert_eq!(engine.workspace_status(ws_id).unwrap().1, before_rev);
}

#[test]
fn explicit_transaction_staged_render_failed_commit_repair_and_rollback() {
    let engine = Engine::new();
    let mut spec = MovieBuildSpec::avm2(320.0, 200.0, 60.0);
    spec.document_class = Some("app.Main".to_owned());
    let handle = engine.workspace_create(&spec).expect("create");
    let ws_id = handle.workspace_id;

    // Render empty committed stage first
    let render_req = RenderRequest {
        target: RenderTarget::Stage {
            movie: "main".to_owned(),
            frame: 1,
        },
        scale: 1.0,
        region_px: None,
        padding_px: 0.0,
        background: Some(RgbaHex(Rgba::new(0, 0, 0, 0xFF))),
        isolate_child_path: None,
        debug_overlay: None,
    };
    let committed_png_before = engine.visual_render(ws_id, &render_req).unwrap().png_bytes;

    // Begin explicit transaction
    let begin = engine
        .tx_control(
            ws_id,
            TxAction::Begin {
                description: Some("multi-step UI edit".to_owned()),
            },
            None,
        )
        .expect("begin tx");
    assert_eq!(begin.status, WorkspaceStatus::TxPending);

    // Nested Begin must fail with -32020 TxStateConflict
    let conflict = engine
        .tx_control(ws_id, TxAction::Begin { description: None }, None)
        .expect_err("nested begin must fail");
    assert_eq!(conflict.code(), AfdecErrorCode::TxStateConflict);

    // Stage a bright red rectangle on Stage inside the uncommitted tx
    let shape_step = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(200.0, 100.0, Rgba::new(0xFF, 0x20, 0x20, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .expect("stage shape");
    assert!(!shape_step.committed);
    let shape_id = extract_visual_char_id(&shape_step.step_outputs[0]);

    engine
        .apply_op(
            ws_id,
            MutationOp::SceneMutateTimeline {
                uri: SymbolUri::stage("main"),
                ops: vec![TimelineMutationOp::AddTrack {
                    depth: 1,
                    character_id: shape_id,
                    instance_name: Some("banner".to_owned()),
                    start_frame: 1,
                    end_frame: 1,
                    clip_depth: None,
                    initial_keyframe: TrackKeyframe::empty(1),
                }],
            },
            None,
        )
        .expect("place staged banner");

    // Staged preview render MUST reflect the uncommitted red banner!
    let staged_png = engine.visual_render(ws_id, &render_req).unwrap().png_bytes;
    assert_ne!(
        staged_png, committed_png_before,
        "staged transaction render preview must show uncommitted visual edits"
    );

    // Stage a dangling SymbolClass binding (non-existent AS3 class) so Commit fails VerifyPipeline -> TxFailed
    engine
        .apply_op(
            ws_id,
            MutationOp::SceneMutateSymbol(SceneSymbolOp::BindClass {
                uri: SymbolUri::from_id("main", shape_id),
                class_name: Some("app.MissingBannerClass".to_owned()),
            }),
            None,
        )
        .expect("stage dangling SymbolClass");

    let commit_err = engine
        .tx_control(ws_id, TxAction::Commit { description: None }, None)
        .expect_err("commit with dangling SymbolClass must fail verification");
    assert_eq!(commit_err.code(), AfdecErrorCode::VerificationFailed);
    assert_eq!(
        engine.workspace_status(ws_id).unwrap().0,
        WorkspaceStatus::TxFailed,
        "failed commit must enter TxFailed while keeping active_tx alive for repair"
    );

    // Repair inside TxFailed by creating the missing class `app.MissingBannerClass`
    engine
        .apply_op(
            ws_id,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("main", "app.MissingBannerClass", None),
                source: r#"
                    package app {
                        import flash.display.Shape;
                        public class MissingBannerClass extends Shape {
                            public function MissingBannerClass() { super(); }
                        }
                    }
                "#
                .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect("repair missing class");
    assert_eq!(
        engine.workspace_status(ws_id).unwrap().0,
        WorkspaceStatus::TxPending
    );

    // Commit now succeeds!
    let committed = engine
        .tx_control(
            ws_id,
            TxAction::Commit {
                description: Some("repaired banner commit".to_owned()),
            },
            None,
        )
        .expect("repaired commit succeeds");
    assert_eq!(committed.status, WorkspaceStatus::Committed);
    assert_eq!(committed.head_revision, RevisionId(1));
    assert!(committed.verify_report.unwrap().ok);

    // Start a second transaction, mutate, then Rollback -> head & staged changes vanish cleanly
    engine
        .tx_control(ws_id, TxAction::Begin { description: None }, None)
        .unwrap();
    engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(10.0, 10.0, Rgba::new(0xFF, 0xFF, 0, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .unwrap();
    let rb = engine
        .tx_control(ws_id, TxAction::Rollback, None)
        .expect("rollback");
    assert_eq!(rb.status, WorkspaceStatus::Committed);
    assert_eq!(rb.head_revision, RevisionId(1));
    assert_eq!(
        engine
            .snapshot_graph(ws_id)
            .unwrap()
            .movie_by_alias("main")
            .unwrap()
            .symbols
            .len(),
        1
    );
}

#[test]
fn cow_dag_o1_checkout_historical_and_forward_divergent_branches_and_locks() {
    let engine = Engine::new();
    let mut spec = MovieBuildSpec::avm2(400.0, 300.0, 60.0);
    spec.document_class = Some("app.Main".to_owned());
    let handle = engine.workspace_create(&spec).expect("create");
    let ws_id = handle.workspace_id;

    // r1: add class A
    let r1 = engine
        .apply_op(
            ws_id,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("main", "app.ClassA", None),
                source: "package app { public class ClassA { public function v():int { return 1; } } }"
                    .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .unwrap()
        .revision_id;
    assert_eq!(r1, RevisionId(1));

    // r2: add class B
    let r2 = engine
        .apply_op(
            ws_id,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("main", "app.ClassB", None),
                source: "package app { public class ClassB { public function v():int { return 2; } } }"
                    .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .unwrap()
        .revision_id;
    assert_eq!(r2, RevisionId(2));

    // r3: add shape + class C
    let r3 = engine
        .apply_batch(
            ws_id,
            vec![
                MutationOp::VisualWriteVg {
                    movie_alias: "main".to_owned(),
                    target_uri: None,
                    format: VgFormat::AfdecVg,
                    spec: Some(rect_shape(80.0, 80.0, Rgba::new(0x11, 0x88, 0xEE, 0xFF))),
                    svg: None,
                    planar_weld: false,
                },
                MutationOp::CodeWrite {
                    uri: CodeUri::as3("main", "app.ClassC", None),
                    source: "package app { public class ClassC { public function v():int { return 3; } } }"
                        .to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
            ],
            false,
            None,
            None,
        )
        .unwrap()
        .revision_id;
    assert_eq!(r3, RevisionId(3));

    // Checkout historical r1 in O(1)
    engine
        .tx_control(ws_id, TxAction::Checkout { target_revision: r1 }, None)
        .expect("checkout r1");
    {
        let ws = engine.snapshot_graph(ws_id).unwrap();
        assert!(ws.app_domains.resolve_class("app.ClassA").is_some());
        assert!(ws.app_domains.resolve_class("app.ClassB").is_none());
        assert!(ws.app_domains.resolve_class("app.ClassC").is_none());
    }

    // Commit divergent branch r4 from historical r1 (adds ClassD, must NOT overwrite r2/r3!)
    let r4 = engine
        .apply_op(
            ws_id,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("main", "app.ClassD", None),
                source: "package app { public class ClassD { public function v():int { return 4; } } }"
                    .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .unwrap()
        .revision_id;
    assert_eq!(r4, RevisionId(4));

    // Checkout forward branch r3 -> ClassB & ClassC intact, ClassD absent!
    engine
        .tx_control(ws_id, TxAction::Checkout { target_revision: r3 }, None)
        .expect("checkout forward r3");
    {
        let ws = engine.snapshot_graph(ws_id).unwrap();
        assert!(ws.app_domains.resolve_class("app.ClassB").is_some());
        assert!(ws.app_domains.resolve_class("app.ClassC").is_some());
        assert!(ws.app_domains.resolve_class("app.ClassD").is_none());
    }

    // Checkout sibling branch r4 -> ClassD intact, ClassB/C absent!
    engine
        .tx_control(ws_id, TxAction::Checkout { target_revision: r4 }, None)
        .expect("checkout branch r4");
    {
        let ws = engine.snapshot_graph(ws_id).unwrap();
        assert!(ws.app_domains.resolve_class("app.ClassA").is_some());
        assert!(ws.app_domains.resolve_class("app.ClassD").is_some());
        assert!(ws.app_domains.resolve_class("app.ClassB").is_none());
    }

    // Optimistic concurrency lock check (`-32004 OptimisticLockMismatch`)
    let lock_err = engine
        .apply_op(
            ws_id,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("main", "app.ClassD", None),
                source: "package app { public class ClassD { public function v():int { return 40; } } }"
                    .to_owned(),
                expected_hash: Some("0000deadbeef".to_owned()),
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect_err("mismatched expected_hash must return -32004");
    assert_eq!(lock_err.code(), AfdecErrorCode::OptimisticLockMismatch);
    assert_eq!(lock_err.numeric_code(), -32004);

    // Cooperative CancellationToken check (`-32099 Cancelled`)
    let tok = CancellationToken::new();
    tok.cancel();
    let cancel_err = engine
        .verify_workspace(ws_id, None, Some(&tok))
        .expect_err("pre-cancelled token must return -32099");
    assert_eq!(cancel_err.code(), AfdecErrorCode::Cancelled);
    assert_eq!(cancel_err.numeric_code(), -32099);

    // Minimal differential `workspace_save` telemetry (`dirty_tags_reencoded >= 1 && untouched_tags_verbatim >= 1`)
    let swf_path = temp_swf_path("diff_save");
    let save = engine
        .workspace_save(
            ws_id,
            &WorkspaceSaveRequest {
                output_path: swf_path.clone(),
                movie_alias: None,
                compression: None,
                compact_pools: false,
                preserve_trailing_bytes: true,
            },
        )
        .expect("differential save");
    let st = &save.saved_files[0];
    assert!(
        st.dirty_tags_reencoded >= 1,
        "expected >= 1 dirty tag reencoded, got {}",
        st.dirty_tags_reencoded
    );
    assert!(
        st.untouched_tags_verbatim >= 1,
        "expected >= 1 untouched tag copied verbatim, got {}",
        st.untouched_tags_verbatim
    );
    let _ = std::fs::remove_file(&swf_path);
}

#[test]
fn red_team_explicit_tx_read_your_own_writes_and_rollback_render_cache_isolation() {
    use afdec_graph::StructuralPatchOp;

    let engine = Engine::new();
    let mut spec = MovieBuildSpec::avm2(200.0, 120.0, 60.0);
    spec.document_class = Some("app.Main".to_owned());
    let ws_id = engine.workspace_create(&spec).unwrap().workspace_id;

    // Seed Revision 1: blue shape #1 placed on root Stage + `getScore()` method on `app.Main`
    let blue_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(80.0, 60.0, Rgba::new(0x10, 0x40, 0xF0, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .unwrap();
    let shape_id = match blue_res.step_outputs[0] {
        MutationStepOutput::Visual(ref v) => v.character_id,
        _ => panic!("expected visual output"),
    };
    let mut kf_card = TrackKeyframe::empty(1);
    kf_card.matrix = Some(translate_px(10.0, 10.0));
    engine
        .apply_batch(
            ws_id,
            vec![
                MutationOp::SceneMutateTimeline {
                    uri: SymbolUri::stage("main"),
                    ops: vec![TimelineMutationOp::AddTrack {
                        depth: 1,
                        character_id: shape_id,
                        instance_name: Some("card".to_owned()),
                        start_frame: 1,
                        end_frame: 1,
                        clip_depth: None,
                        initial_keyframe: kf_card,
                    }],
                },
                MutationOp::CodeWrite {
                    uri: CodeUri::as3("main", "app.Main", None),
                    source: r#"
                        package app {
                            import flash.display.MovieClip;
                            public class Main extends MovieClip {
                                public function Main() { super(); }
                                public function getScore():int { return 10; }
                            }
                        }
                    "#
                    .to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
            ],
            false,
            Some("seed blue card + Main.getScore".to_owned()),
            None,
        )
        .unwrap();

    let render_req = RenderRequest {
        target: RenderTarget::Stage {
            movie: "main".to_owned(),
            frame: 1,
        },
        scale: 1.0,
        region_px: None,
        padding_px: 0.0,
        background: None,
        isolate_child_path: None,
        debug_overlay: None,
    };
    let committed_blue_png = engine.visual_render(ws_id, &render_req).unwrap().png_bytes;
    let committed_head = engine.workspace_status(ws_id).unwrap().1;

    // Open Explicit Tx #1:
    // Step 1: AddTrait `bonus:int = 90` + overwrite shape #1 to GREEN
    engine
        .tx_control(
            ws_id,
            TxAction::Begin {
                description: Some("tx1".to_owned()),
            },
            None,
        )
        .unwrap();
    engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: Some(SymbolUri::from_id("main", shape_id)),
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(80.0, 60.0, Rgba::new(0x00, 0xE0, 0x20, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .unwrap();
    let tx1_green_png = engine.visual_render(ws_id, &render_req).unwrap().png_bytes;
    assert_ne!(tx1_green_png, committed_blue_png);

    engine
        .apply_op(
            ws_id,
            MutationOp::CodeStructuralPatch {
                uri: CodeUri::as3("main", "app.Main", None).into(),
                op: StructuralPatchOp::AddTrait {
                    member_source: "public var bonus:int = 90;".to_owned(),
                },
            },
            None,
        )
        .expect("stage AddTrait bonus");

    // Step 2 (Read-Your-Own-Writes!): surgical method edit referencing uncommitted `this.bonus`,
    // plus `scene_inspect_symbol`, `code_read`, and `tx_control(Diff)`!
    engine
        .apply_op(
            ws_id,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("main", "app.Main", Some("getScore".to_owned())),
                source: "public function getScore():int { return 10 + this.bonus; }".to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect("code.write inside active tx MUST see trait added in Step 1");
    let staged_code = engine
        .code_read(
            ws_id,
            &CodeUri::as3("main", "app.Main", None),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(
        staged_code.content.contains("bonus"),
        "staged code_read must reflect uncommitted trait + method edit"
    );
    let tx_diff = engine
        .tx_control(ws_id, TxAction::Diff, None)
        .unwrap()
        .diff
        .expect("staged diff");
    assert!(!tx_diff.report.modified.is_empty());

    // Rollback Tx #1 -> verify 100% zero interior-mutability pollution on committed `head`!
    engine.tx_control(ws_id, TxAction::Rollback, None).unwrap();
    assert_eq!(engine.workspace_status(ws_id).unwrap().1, committed_head);
    let post_rollback_code = engine
        .code_read(
            ws_id,
            &CodeUri::as3("main", "app.Main", None),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(
        !post_rollback_code.content.contains("bonus"),
        "rolled-back AddTrait must leave 0 trace in committed AbcFileSnapshot / AbcIndexCache"
    );
    assert_eq!(
        engine.visual_render(ws_id, &render_req).unwrap().png_bytes,
        committed_blue_png,
        "post-rollback render must match committed blue PNG byte-for-byte"
    );

    // Open Explicit Tx #2 with the EXACT SAME `(ws_id, head, op_count == 1)` tuple,
    // overwriting shape #1 to RED -> must NOT collide with Tx #1's cached GREEN vector paths!
    engine
        .tx_control(
            ws_id,
            TxAction::Begin {
                description: Some("tx2".to_owned()),
            },
            None,
        )
        .unwrap();
    engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: Some(SymbolUri::from_id("main", shape_id)),
                format: VgFormat::AfdecVg,
                spec: Some(rect_shape(80.0, 60.0, Rgba::new(0xF5, 0x10, 0x10, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .unwrap();
    let tx2_red_png = engine.visual_render(ws_id, &render_req).unwrap().png_bytes;
    assert_ne!(
        tx2_red_png, tx1_green_png,
        "HeadlessRenderer cache MUST NOT return stale pixels from rolled-back Tx #1!"
    );
    assert_ne!(tx2_red_png, committed_blue_png);

    // Also verify `SymbolClass(0)` `#2023` guard in VerifyPipeline when binding Stage to a non-Sprite class
    engine
        .apply_batch(
            ws_id,
            vec![
                MutationOp::CodeWrite {
                    uri: CodeUri::as3("main", "app.NotASprite", None),
                    source: "package app { public class NotASprite { public function NotASprite() {} } }"
                        .to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
                MutationOp::SceneMutateSymbol(SceneSymbolOp::BindClass {
                    uri: SymbolUri::stage("main"),
                    class_name: Some("app.NotASprite".to_owned()),
                }),
            ],
            false,
            None,
            None,
        )
        .unwrap();
    match engine.tx_control(ws_id, TxAction::Commit { description: None }, None) {
        Err(EngineError::VerificationFailed { report }) => {
            assert!(
                report
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "SWF_INVALID_DOCUMENT_CLASS"),
                "VerifyPipeline must reject non-Sprite SymbolClass(0) with SWF_INVALID_DOCUMENT_CLASS (#2023), got {:?}",
                report.diagnostics
            );
        }
        other => panic!("expected VerificationFailed(#2023), got {other:?}"),
    }
    engine.tx_control(ws_id, TxAction::Rollback, None).unwrap();
}

#[test]
fn red_team_define_before_use_transitive_hoisting_save_reopen_closed_loop() {
    use afdec_engine::AssetManageOp;

    let engine = Engine::new();
    let spec = MovieBuildSpec::avm2(320.0, 240.0, 60.0);
    let ws_id = engine.workspace_create(&spec).unwrap().workspace_id;

    // 1. Create early DefineSprite #1 (with scaling grid + export name) AND parent DefineSprite #2
    //    that ALREADY places #1, mounted on Root Stage Frame 1!
    let sp1_out = engine
        .apply_op(
            ws_id,
            MutationOp::SceneMutateSymbol(SceneSymbolOp::CreateSprite {
                movie_alias: "main".to_owned(),
                frame_count: 1,
                export_name: Some("EarlyPanel".to_owned()),
                as3_class: None,
            }),
            None,
        )
        .unwrap();
    let early_sprite_id = match sp1_out.step_outputs[0] {
        MutationStepOutput::Symbol { character_id, .. } => character_id,
        _ => panic!("expected sprite #1"),
    };
    engine
        .apply_op(
            ws_id,
            MutationOp::SceneMutateSymbol(SceneSymbolOp::SetScalingGrid {
                uri: SymbolUri::from_id("main", early_sprite_id),
                splitter_px: Some(RectPx {
                    x: 4.0,
                    y: 4.0,
                    w: 72.0,
                    h: 52.0,
                }),
            }),
            None,
        )
        .unwrap();

    let sp2_out = engine
        .apply_op(
            ws_id,
            MutationOp::SceneMutateSymbol(SceneSymbolOp::CreateSprite {
                movie_alias: "main".to_owned(),
                frame_count: 1,
                export_name: Some("OuterShell".to_owned()),
                as3_class: None,
            }),
            None,
        )
        .unwrap();
    let outer_sprite_id = match sp2_out.step_outputs[0] {
        MutationStepOutput::Symbol { character_id, .. } => character_id,
        _ => panic!("expected sprite #2"),
    };

    let mut kf_inner = TrackKeyframe::empty(1);
    kf_inner.matrix = Some(translate_px(8.0, 8.0));
    let mut kf_shell = TrackKeyframe::empty(1);
    kf_shell.matrix = Some(translate_px(16.0, 16.0));
    engine
        .apply_batch(
            ws_id,
            vec![
                MutationOp::SceneMutateTimeline {
                    uri: SymbolUri::from_id("main", outer_sprite_id),
                    ops: vec![TimelineMutationOp::AddTrack {
                        depth: 1,
                        character_id: early_sprite_id,
                        instance_name: Some("inner".to_owned()),
                        start_frame: 1,
                        end_frame: 1,
                        clip_depth: None,
                        initial_keyframe: kf_inner,
                    }],
                },
                MutationOp::SceneMutateTimeline {
                    uri: SymbolUri::stage("main"),
                    ops: vec![TimelineMutationOp::AddTrack {
                        depth: 1,
                        character_id: outer_sprite_id,
                        instance_name: Some("shell".to_owned()),
                        start_frame: 1,
                        end_frame: 1,
                        clip_depth: None,
                        initial_keyframe: kf_shell,
                    }],
                },
            ],
            false,
            Some("mount early_sprite inside outer_sprite on stage".to_owned()),
            None,
        )
        .unwrap();

    // 2. Now create a 3-hop chain of NEW definitions AFTER `outer_sprite_id` in container.tags:
    //    Bitmap #3 -> Bitmap-Filled Shape #4 (with Scale9 grid) -> Button #5!
    let rgba = vec![
        0xFF, 0x80, 0x00, 0xFF, 0x20, 0xA0, 0xFF, 0xFF,
        0x20, 0xA0, 0xFF, 0xFF, 0xFF, 0x80, 0x00, 0xFF,
    ];
    let bmp_out = engine
        .apply_op(
            ws_id,
            MutationOp::AssetManage(AssetManageOp::CreateBitmapRgba {
                movie_alias: "main".to_owned(),
                width: 2,
                height: 2,
                rgba,
            }),
            None,
        )
        .unwrap();
    let bmp_id = match bmp_out.step_outputs[0] {
        MutationStepOutput::Asset { character_id, .. } => character_id,
        _ => panic!("expected bitmap"),
    };

    let bmp_shape_spec = VisualAssetSpec::Shape(VgShapeSpec {
        coordinate_unit: CoordUnit::Px,
        layers: vec![VgLayer {
            fill: Some(VgFill::Bitmap {
                bitmap_char_id: bmp_id,
                matrix: Matrix2D::IDENTITY,
                repeat: true,
                smoothed: false,
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 0.0,
                y: 0.0,
                w: 80.0,
                h: 40.0,
                rx: 0.0,
                ry: 0.0,
            }],
        }],
        scaling_grid: Some(RectPx {
            x: 5.0,
            y: 5.0,
            w: 70.0,
            h: 30.0,
        }),
        uses_fill_winding: false,
        uses_non_scaling_strokes: false,
    });
    let shp_out = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(bmp_shape_spec),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .unwrap();
    let shp_id = match shp_out.step_outputs[0] {
        MutationStepOutput::Visual(ref v) => v.character_id,
        _ => panic!("expected shape"),
    };

    let btn_spec = VisualAssetSpec::SimpleButton(VgButtonSpec {
        track_as_menu: false,
        up: vec![VgButtonChild {
            depth: 1,
            character_id: shp_id,
            matrix: Matrix2D::IDENTITY,
            color_transform: Default::default(),
            filters: Vec::new(),
            blend_mode: Default::default(),
        }],
        over: vec![VgButtonChild {
            depth: 1,
            character_id: shp_id,
            matrix: Matrix2D::IDENTITY,
            color_transform: Default::default(),
            filters: Vec::new(),
            blend_mode: Default::default(),
        }],
        down: vec![VgButtonChild {
            depth: 1,
            character_id: shp_id,
            matrix: Matrix2D::IDENTITY,
            color_transform: Default::default(),
            filters: Vec::new(),
            blend_mode: Default::default(),
        }],
        hit: Vec::new(),
    });
    let btn_out = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(btn_spec),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .unwrap();
    let btn_id = match btn_out.step_outputs[0] {
        MutationStepOutput::Visual(ref v) => v.character_id,
        _ => panic!("expected button"),
    };

    // 3. Mount `btn_id` (#5 -> #4 -> #3) inside `early_sprite_id` (#1, which is BEFORE `outer_sprite_id` #2!):
    //    Previously, pushing #1 forward past #5 placed #1 AFTER #2 (breaking #2 -> #1 and #1's DefineScalingGrid/ExportAssets)!
    //    Now backward transitive hoisting places [#3, #4, DefineScalingGrid(#4), hit_helper, #5] BEFORE #1 < #2!
    let mut kf_new_btn = TrackKeyframe::empty(1);
    kf_new_btn.matrix = Some(translate_px(4.0, 4.0));
    engine
        .apply_op(
            ws_id,
            MutationOp::SceneMutateTimeline {
                uri: SymbolUri::from_id("main", early_sprite_id),
                ops: vec![TimelineMutationOp::AddTrack {
                    depth: 1,
                    character_id: btn_id,
                    instance_name: Some("new_btn".to_owned()),
                    start_frame: 1,
                    end_frame: 1,
                    clip_depth: None,
                    initial_keyframe: kf_new_btn,
                }],
            },
            None,
        )
        .expect("backward transitive Define-Before-Use hoisting must succeed cleanly");

    // Verify circular dependency (`early_sprite_id` trying to mount `outer_sprite_id` which already contains `early_sprite_id`)
    // is deterministically rejected with `-32031 TopologyInvariantViolation`!
    let cycle_err = engine
        .apply_op(
            ws_id,
            MutationOp::SceneMutateTimeline {
                uri: SymbolUri::from_id("main", early_sprite_id),
                ops: vec![TimelineMutationOp::AddTrack {
                    depth: 2,
                    character_id: outer_sprite_id,
                    instance_name: None,
                    start_frame: 1,
                    end_frame: 1,
                    clip_depth: None,
                    initial_keyframe: TrackKeyframe::empty(1),
                }],
            },
            None,
        )
        .expect_err("circular DefineSprite reference must be rejected");
    assert_eq!(cycle_err.code(), AfdecErrorCode::TopologyInvariantViolation);

    // Verify strict root tag stream ordering: FileAttributes(0), and bmp < shp < btn < early_sprite < outer_sprite!
    {
        let ws = engine.snapshot_graph(ws_id).unwrap();
        let movie = ws.movie_by_alias("main").unwrap();
        assert_eq!(movie.container.tags[0].code, afdec_swf::tag_code::FILE_ATTRIBUTES);
        let pos_of = |cid: CharacterId| movie.symbols[&cid].tag_index;
        assert!(pos_of(bmp_id) < pos_of(shp_id));
        assert!(pos_of(shp_id) < pos_of(btn_id));
        assert!(pos_of(btn_id) < pos_of(early_sprite_id));
        assert!(pos_of(early_sprite_id) < pos_of(outer_sprite_id));
    }

    // 4. End-to-end `workspace.save` -> re-`workspace.open` -> `verify_workspace` + `visual_render` closed loop!
    let saved_path = temp_swf_path("define_before_use_hoist");
    engine
        .workspace_save(
            ws_id,
            &WorkspaceSaveRequest {
                output_path: saved_path.clone(),
                movie_alias: None,
                compression: None,
                compact_pools: true,
                preserve_trailing_bytes: false,
            },
        )
        .expect("save hoisted workspace");

    let reopened = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path: saved_path.clone(),
                alias: Some("reopened".to_owned()),
                max_depth: 1,
            },
            None,
        )
        .expect("reopen hoisted swf");
    let full_rep = engine
        .verify_workspace(reopened.workspace_id, None, None)
        .expect("full verify reopened swf");
    assert!(
        full_rep.ok,
        "reopened SWF failed full verification: {:?}",
        full_rep.diagnostics
    );
    let rendered = engine
        .visual_render(
            reopened.workspace_id,
            &RenderRequest {
                target: RenderTarget::Stage {
                    movie: "reopened".to_owned(),
                    frame: 1,
                },
                scale: 1.0,
                region_px: None,
                padding_px: 0.0,
                background: None,
                isolate_child_path: None,
                debug_overlay: None,
            },
        )
        .expect("render reopened swf");
    assert!(rendered.png_bytes.len() > 100);
    let _ = std::fs::remove_file(&saved_path);
}
