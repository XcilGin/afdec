//! P0-1 & P0-2 (+ P0-3 round-trip hook) acceptance suite for `afdec-core` & `afdec-engine`:
//! 1. Strongly-typed `TxId` & `ClientScopeId` (`Display`, `FromStr`, `Serialize`, `Deserialize`, `JsonSchema`);
//! 2. Dual-client MVCC snapshot isolation (zero dirty-read leakage, render-cache isolation, non-hijacked implicit writes, non-blocking `workspace_save`);
//! 3. Concurrent independent draft transactions: disjoint-`MovieId` automatic grafting + cross-file `VerifyPipeline`, and same-`MovieId` conflict interception (`OptimisticLockMismatch` / `TxStateConflict`) preserving drafts;
//! 4. Explicit `TxId` cross-client collaborative editing + single-client legacy `tx_id: None` pipeline compatibility;
//! 5. Pointer-deduplicated `WorkspaceMemoryBreakdown` (eliminating `N * (raw + size_bytes)` inflation across repeated single-method edits) + `sample_process_rss_bytes()`;
//! 6. Revision pinning, `RetentionPolicy` count & memory budgets, automatic/manual DAG pruning protecting `head` + `tx.base_revision` + `pinned_revisions` with nearest-surviving-ancestor `parent_revision` re-linking, `verify_workspace_roundtrip` / `verify_reparse: true`, and `workspace_close` cleanup.

use afdec_author::MovieBuildSpec;
use afdec_core::{
    AfdecErrorCode, ClientScopeId, CodeUri, RectPx, RevisionId, Rgb, Rgba, RgbaHex, SymbolUri,
    TxId,
};
use afdec_engine::{
    sample_process_rss_bytes, ApplyBatchOptions, AssetManageOp, CodeReadFormat, Engine,
    EngineError, MutationOp, RetentionPolicy, SceneSymbolOp, TimelineMutationOp, TxAction,
    TxContext, WorkspaceOpenRequest, WorkspaceSaveOptions, WorkspaceSaveRequest, WorkspaceStatus,
};
use afdec_graph::{StructuralPatchOp, TrackKeyframe, VgFormat};
use afdec_render::{RenderRequest, RenderTarget};
use afdec_vg::{CoordUnit, VgFill, VgLayer, VgPrimitive, VgShapeSpec, VisualAssetSpec};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "afdec_tx_mem_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn solid_rect(w: f32, h: f32, rgba: Rgba) -> VisualAssetSpec {
    VisualAssetSpec::Shape(VgShapeSpec {
        coordinate_unit: CoordUnit::Px,
        layers: vec![VgLayer {
            fill: Some(VgFill::Solid {
                color: RgbaHex(rgba),
            }),
            stroke: None,
            primitives: vec![VgPrimitive::Rect {
                x: 0.0,
                y: 0.0,
                w,
                h,
                rx: 0.0,
                ry: 0.0,
            }],
        }],
        scaling_grid: Option::<RectPx>::None,
        uses_fill_winding: false,
        uses_non_scaling_strokes: false,
    })
}

#[test]
fn strong_tx_id_and_client_scope_id_roundtrip_and_schema() {
    let tx = TxId::new(42);
    assert_eq!(tx.get(), 42);
    assert_eq!(tx.to_string(), "42");
    assert_eq!("42".parse::<TxId>().unwrap(), tx);
    assert_eq!("tx-42".parse::<TxId>().unwrap(), tx);
    assert_eq!(
        serde_json::from_str::<TxId>(&serde_json::to_string(&tx).unwrap()).unwrap(),
        tx
    );
    let tx_schema = schemars::schema_for!(TxId);
    assert!(serde_json::to_string(&tx_schema).unwrap().contains("uint64"));

    assert_eq!(ClientScopeId::DEFAULT, ClientScopeId(0));
    let scope = ClientScopeId::new(77);
    assert_eq!(scope.get(), 77);
    assert_eq!(scope.to_string(), "77");
    assert_eq!("77".parse::<ClientScopeId>().unwrap(), scope);
    assert_eq!("scope-77".parse::<ClientScopeId>().unwrap(), scope);
    assert_eq!("client-77".parse::<ClientScopeId>().unwrap(), scope);
    assert_eq!(
        serde_json::from_str::<ClientScopeId>(&serde_json::to_string(&scope).unwrap()).unwrap(),
        scope
    );
    let scope_schema = schemars::schema_for!(ClientScopeId);
    assert!(serde_json::to_string(&scope_schema)
        .unwrap()
        .contains("uint64"));
}

#[test]
fn dual_client_snapshot_isolation_zero_dirty_reads_and_isolated_implicit_writes() {
    let tmp = TempDirGuard::new("dual_client_iso");
    let engine = Engine::new();
    let mut spec = MovieBuildSpec::avm2(160.0, 120.0, 60.0);
    spec.bg_color = Rgb::new(0x10, 0x10, 0x18);
    spec.document_class = Some("app.Main".to_owned());
    let ws_id = engine.workspace_create(&spec).unwrap().workspace_id;

    // Seed committed r1: blue card on Stage + `app.Main#getScore() == 10`
    let shape_res = engine
        .apply_op(
            ws_id,
            MutationOp::VisualWriteVg {
                movie_alias: "main".to_owned(),
                target_uri: None,
                format: VgFormat::AfdecVg,
                spec: Some(solid_rect(100.0, 80.0, Rgba::new(0x10, 0x40, 0xF0, 0xFF))),
                svg: None,
                planar_weld: false,
            },
            None,
        )
        .unwrap();
    let shape_id = match shape_res.step_outputs[0] {
        afdec_engine::MutationStepOutput::Visual(ref v) => v.character_id,
        _ => panic!("expected visual output"),
    };
    let seeded = engine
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
                        initial_keyframe: TrackKeyframe::empty(1),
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
            Some("seed committed baseline".to_owned()),
            None,
        )
        .unwrap();
    let base_head = seeded.revision_id;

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

    let ctx_a = TxContext::for_scope(ClientScopeId::new(1));
    let ctx_b = TxContext::for_scope(ClientScopeId::new(2));

    // Client A opens an explicit transaction and stages uncommitted code + red visual mutations
    let begin_a = engine
        .tx_control_with_ctx(
            ws_id,
            ctx_a,
            TxAction::Begin {
                description: Some("client A draft".to_owned()),
            },
            None,
        )
        .expect("client A begin");
    let tx_a_id = begin_a.tx_id.expect("Begin must allocate monotonic TxId");
    assert_eq!(begin_a.status, WorkspaceStatus::TxPending);

    // Duplicate Begin from same ClientScopeId without independent flag -> TxStateConflict
    let dup_err = engine
        .tx_control_with_ctx(ws_id, ctx_a, TxAction::Begin { description: None }, None)
        .expect_err("same scope duplicate Begin must return TxStateConflict");
    assert_eq!(dup_err.code(), AfdecErrorCode::TxStateConflict);

    engine
        .apply_batch_with_ctx(
            ws_id,
            ctx_a, // tx_id: None auto-binds strictly to Client A's own active tx!
            vec![
                MutationOp::VisualWriteVg {
                    movie_alias: "main".to_owned(),
                    target_uri: Some(SymbolUri::from_id("main", shape_id)),
                    format: VgFormat::AfdecVg,
                    spec: Some(solid_rect(100.0, 80.0, Rgba::new(0xF0, 0x10, 0x10, 0xFF))),
                    svg: None,
                    planar_weld: false,
                },
                MutationOp::CodeWrite {
                    uri: CodeUri::as3("main", "app.Main", Some("getScore".to_owned())),
                    source: "public function getScore():int { return 999; }".to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
            ],
            false,
            None,
            None,
        )
        .expect("stage edits into client A draft");

    // Client A reads & renders its own uncommitted draft
    let code_a = engine
        .code_read_with_ctx(
            ws_id,
            ctx_a,
            &CodeUri::as3("main", "app.Main", Some("getScore".to_owned())),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(code_a.content.contains("999"));
    let red_png_a = engine
        .visual_render_with_ctx(ws_id, ctx_a, &render_req)
        .unwrap()
        .png_bytes;
    assert_ne!(red_png_a, committed_blue_png);

    // Client B (sharing the same workspace_id!) MUST observe 100% clean committed `head`:
    // zero dirty-read leakage, zero render-cache leakage, and `Committed` status!
    assert_eq!(
        engine.workspace_status_with_ctx(ws_id, ctx_b).unwrap(),
        (WorkspaceStatus::Committed, base_head)
    );
    let code_b = engine
        .code_read_with_ctx(
            ws_id,
            ctx_b,
            &CodeUri::as3("main", "app.Main", Some("getScore".to_owned())),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(
        code_b.content.contains("10") && !code_b.content.contains("999"),
        "Client B must never dirty-read Client A's uncommitted method edit: {}",
        code_b.content
    );
    let png_b = engine
        .visual_render_with_ctx(ws_id, ctx_b, &render_req)
        .unwrap()
        .png_bytes;
    assert_eq!(
        png_b, committed_blue_png,
        "Client B render must never leak Client A's uncommitted render cache"
    );

    // Client A with `read_committed_only: true` also reads committed `head`!
    let code_a_committed = engine
        .code_read_with_ctx(
            ws_id,
            ctx_a.with_read_committed(true),
            &CodeUri::as3("main", "app.Main", Some("getScore".to_owned())),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(code_a_committed.content.contains("10"));

    // `workspace_save` on committed `head` MUST NOT be blocked by Client A's open draft!
    let saved_head_path = tmp.path().join("committed_head.swf");
    let save_res = engine
        .workspace_save(
            ws_id,
            &WorkspaceSaveRequest {
                output_path: saved_head_path.clone(),
                movie_alias: None,
                compression: None,
                compact_pools: false,
                preserve_trailing_bytes: true,
            },
        )
        .expect("workspace_save must export committed head without blocking on Client A's draft");
    assert_eq!(save_res.revision_id, base_head);
    assert!(saved_head_path.is_file());

    // Optional caller-scoped pre-save guard blocks Client A if requested, while still allowing Client B!
    let guard_a_err = engine
        .workspace_save_with_options(
            ws_id,
            &WorkspaceSaveRequest {
                output_path: tmp.path().join("blocked_a.swf"),
                movie_alias: None,
                compression: None,
                compact_pools: false,
                preserve_trailing_bytes: true,
            },
            &WorkspaceSaveOptions {
                target_revision: None,
                tx_context: Some(ctx_a),
                require_no_caller_active_tx: true,
                verify_before_save: true,
            },
        )
        .expect_err("require_no_caller_active_tx must catch Client A's own uncommitted tx");
    assert_eq!(guard_a_err.code(), AfdecErrorCode::TxStateConflict);

    engine
        .workspace_save_with_options(
            ws_id,
            &WorkspaceSaveRequest {
                output_path: tmp.path().join("allowed_b.swf"),
                movie_alias: None,
                compression: None,
                compact_pools: false,
                preserve_trailing_bytes: true,
            },
            &WorkspaceSaveOptions {
                target_revision: None,
                tx_context: Some(ctx_b),
                require_no_caller_active_tx: true,
                verify_before_save: true,
            },
        )
        .expect("Client B has no open tx so require_no_caller_active_tx + verify_before_save succeeds");

    // Client B executes an implicit single-step write (`tx_id: None`):
    // MUST commit directly onto `head` as a new RevisionId (`committed: true`),
    // NEVER falling into Client A's uncommitted transaction!
    let implicit_b = engine
        .apply_op_with_ctx(
            ws_id,
            ctx_b,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("main", "app.ClientBHelper", None),
                source: "package app { public class ClientBHelper { public static function tag():int { return 77; } } }"
                    .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect("Client B implicit atomic commit");
    assert!(implicit_b.committed);
    assert!(implicit_b.tx_id.is_none());
    assert!(implicit_b.revision_id.0 > base_head.0);

    // Client A's Diff still compares strictly against `tx_a.base_revision` (not polluted by Client B!)
    let diff_a = engine
        .tx_control_with_ctx(ws_id, ctx_a, TxAction::Diff, None)
        .unwrap()
        .diff
        .unwrap();
    assert_eq!(diff_a.base_revision, base_head);

    // Client A rolls back `tx_a` -> Client B's committed `app.ClientBHelper` stays 100% intact,
    // and `getScore()` remains `10`!
    let rb_a = engine
        .tx_control_with_ctx(ws_id, ctx_a, TxAction::Rollback, None)
        .expect("rollback tx_a");
    assert_eq!(rb_a.tx_id, Some(tx_a_id));
    assert_eq!(rb_a.head_revision, implicit_b.revision_id);

    let post_b_helper = engine
        .code_read_with_ctx(
            ws_id,
            ctx_b,
            &CodeUri::as3("main", "app.ClientBHelper", None),
            CodeReadFormat::Decompiled,
        )
        .expect("ClientBHelper must survive Client A rollback");
    assert!(post_b_helper.content.contains("77"));

    let post_score = engine
        .code_read_with_ctx(
            ws_id,
            ctx_a,
            &CodeUri::as3("main", "app.Main", Some("getScore".to_owned())),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(post_score.content.contains("10") && !post_score.content.contains("999"));
}

#[test]
fn parallel_drafts_disjoint_movie_grafting_and_same_movie_conflict_interception() {
    let tmp = TempDirGuard::new("mvcc_graft_conflict");
    let swf_dir = tmp.path().join("multi");
    std::fs::create_dir_all(&swf_dir).unwrap();

    // Author two separate SWFs (`core.swf` and `hud.swf`) and mount them together as a multi-SWF workspace
    let bootstrap = Engine::new();
    for (alias, cls_src) in [
        (
            "core",
            r#"
                package core {
                    import flash.display.Sprite;
                    public class SharedApi extends Sprite {
                        public function SharedApi() { super(); }
                        public static function calc(x:int):int { return x + 1; }
                    }
                }
            "#,
        ),
        (
            "hud",
            r#"
                package hud {
                    import flash.display.Sprite;
                    public class HudView extends Sprite {
                        public function HudView() { super(); }
                        public function labelVal():int { return 5; }
                    }
                }
            "#,
        ),
    ] {
        let mut spec = MovieBuildSpec::avm2(200.0, 150.0, 60.0);
        spec.alias = alias.to_owned();
        let wid = bootstrap.workspace_create(&spec).unwrap().workspace_id;
        let cls_name = if alias == "core" {
            "core.SharedApi"
        } else {
            "hud.HudView"
        };
        bootstrap
            .apply_op(
                wid,
                MutationOp::CodeWrite {
                    uri: CodeUri::as3(alias, cls_name, None),
                    source: cls_src.to_owned(),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                },
                None,
            )
            .unwrap();
        bootstrap
            .workspace_save(
                wid,
                &WorkspaceSaveRequest {
                    output_path: swf_dir.join(format!("{alias}.swf")),
                    movie_alias: None,
                    compression: None,
                    compact_pools: false,
                    preserve_trailing_bytes: true,
                },
            )
            .unwrap();
    }

    let engine = Engine::new();
    let ws_id = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path: swf_dir,
                max_depth: 2,
                alias: None,
            },
            None,
        )
        .expect("open 2-SWF directory workspace")
        .workspace_id;

    let ctx_1 = TxContext::for_scope(ClientScopeId::new(10));
    let ctx_2 = TxContext::for_scope(ClientScopeId::new(20));

    // 1. Both Client 1 and Client 2 concurrently Begin from r0:
    //    Client 1 edits `core` (Movie 0), Client 2 edits `hud` (Movie 1) calling `core.SharedApi.calc(10)`!
    let b1 = engine
        .tx_control_with_ctx(ws_id, ctx_1, TxAction::Begin { description: None }, None)
        .unwrap();
    let b2 = engine
        .tx_control_with_ctx(ws_id, ctx_2, TxAction::Begin { description: None }, None)
        .unwrap();
    assert_ne!(b1.tx_id, b2.tx_id);

    engine
        .apply_op_with_ctx(
            ws_id,
            ctx_1,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("core", "core.SharedApi", Some("calc".to_owned())),
                source: "public static function calc(x:int):int { return x * 10; }".to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect("stage core edit in tx1");

    engine
        .apply_op_with_ctx(
            ws_id,
            ctx_2,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("hud", "hud.HudView", None),
                source: r#"
                    package hud {
                        import flash.display.Sprite;
                        import core.SharedApi;
                        public class HudView extends Sprite {
                            public function HudView() { super(); }
                            public function labelVal():int { return SharedApi.calc(10); }
                        }
                    }
                "#
                .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect("stage hud edit in tx2");

    let c1 = engine
        .tx_control_with_ctx(
            ws_id,
            ctx_1,
            TxAction::Commit {
                description: Some("commit core".to_owned()),
            },
            None,
        )
        .expect("commit tx1");
    assert_eq!(c1.head_revision, RevisionId(1));

    // Client 2 commits tx2 (`base_revision == r0 != r1`) -> disjoint `MovieId`s automatically graft
    // `hud` onto `r1`, rebuild cross-SWF ApplicationDomain & XrefGraph, verify cross-file, and commit r2!
    let c2 = engine
        .tx_commit_with_options(
            ws_id,
            ctx_2,
            Some("graft hud onto r1".to_owned()),
            true, // also verify full round-trip equivalence after grafting!
            None,
        )
        .expect("disjoint-MovieId concurrent commit must graft cleanly");
    assert_eq!(c2.head_revision, RevisionId(2));
    assert!(c2.verify_report.unwrap().ok);
    assert!(c2.roundtrip_report.unwrap().ok);

    // Verify BOTH edits are present in committed r2!
    let core_r2 = engine
        .code_read(
            ws_id,
            &CodeUri::as3("core", "core.SharedApi", Some("calc".to_owned())),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(core_r2.content.contains("10"));
    let hud_r2 = engine
        .code_read(
            ws_id,
            &CodeUri::as3("hud", "hud.HudView", Some("labelVal".to_owned())),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(hud_r2.content.contains("calc"));

    // 2. Cross-file verification gate during disjoint-MovieId grafting:
    //    Seed `core.SharedWidget extends Sprite` at r3 so both clients start from r3.
    //    Client 1 (in `core`) changes `core.SharedWidget` to `extends Object` (no longer a Sprite!) and commits r4.
    //    Concurrently, Client 2 (in `hud`, still based on r3 where `SharedWidget` extended Sprite!)
    //    binds `hud` Root Stage (`SymbolClass(0)`) -> `"core.SharedWidget"` (valid in r3!).
    //    On Client 2 Commit, disjoint-MovieId grafting merges `hud` onto r4 and runs cross-file
    //    `VerifyPipeline::verify_full`, which deterministically catches `SWF_INVALID_DOCUMENT_CLASS` (#2023)!
    engine
        .apply_op(
            ws_id,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("core", "core.SharedWidget", None),
                source: r#"
                    package core {
                        import flash.display.Sprite;
                        public class SharedWidget extends Sprite {
                            public function SharedWidget() { super(); }
                        }
                    }
                "#
                .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect("seed concrete core.SharedWidget extends Sprite at r3");

    engine
        .tx_control_with_ctx(ws_id, ctx_1, TxAction::Begin { description: None }, None)
        .unwrap();
    engine
        .tx_control_with_ctx(ws_id, ctx_2, TxAction::Begin { description: None }, None)
        .unwrap();

    engine
        .apply_op_with_ctx(
            ws_id,
            ctx_1,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("core", "core.SharedWidget", None),
                source: r#"
                    package core {
                        public class SharedWidget {
                            public function SharedWidget() {}
                        }
                    }
                "#
                .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .unwrap();
    engine
        .tx_control_with_ctx(ws_id, ctx_1, TxAction::Commit { description: None }, None)
        .expect("commit r4 changing core.SharedWidget superclass to Object");

    engine
        .apply_op_with_ctx(
            ws_id,
            ctx_2,
            MutationOp::SceneMutateSymbol(SceneSymbolOp::BindClass {
                uri: SymbolUri::stage("hud"),
                class_name: Some("core.SharedWidget".to_owned()),
            }),
            None,
        )
        .unwrap();
    let cross_err = engine
        .tx_control_with_ctx(ws_id, ctx_2, TxAction::Commit { description: None }, None)
        .expect_err("grafted cross-SWF Stage SymbolClass(0)-to-non-Sprite must fail VerifyPipeline");
    assert_eq!(cross_err.code(), AfdecErrorCode::VerificationFailed);
    assert_eq!(
        engine.workspace_status_with_ctx(ws_id, ctx_2).unwrap().0,
        WorkspaceStatus::TxFailed
    );
    engine
        .tx_control_with_ctx(ws_id, ctx_2, TxAction::Rollback, None)
        .unwrap();

    // 3. Same-Movie Entity Conflict Interception:
    //    Client 1 and Client 2 both Begin at r4 and both edit `core.SharedApi#calc`!
    engine
        .tx_control_with_ctx(ws_id, ctx_1, TxAction::Begin { description: None }, None)
        .unwrap();
    engine
        .tx_control_with_ctx(ws_id, ctx_2, TxAction::Begin { description: None }, None)
        .unwrap();

    engine
        .apply_op_with_ctx(
            ws_id,
            ctx_1,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("core", "core.SharedApi", Some("calc".to_owned())),
                source: "public static function calc(x:int):int { return x * 100; }".to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .unwrap();
    engine
        .apply_op_with_ctx(
            ws_id,
            ctx_2,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("core", "core.SharedApi", Some("calc".to_owned())),
                source: "public static function calc(x:int):int { return x - 1; }".to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .unwrap();

    let r5 = engine
        .tx_control_with_ctx(ws_id, ctx_1, TxAction::Commit { description: None }, None)
        .expect("tx1 commits first")
        .head_revision;

    let conflict_err = engine
        .tx_control_with_ctx(ws_id, ctx_2, TxAction::Commit { description: None }, None)
        .expect_err("conflicting edit on same entity must be intercepted");
    assert_eq!(conflict_err.code(), AfdecErrorCode::OptimisticLockMismatch);
    if let EngineError::OptimisticLockMismatch { ref uri, .. } = conflict_err {
        assert_eq!(uri, "swf://core/as3/core.SharedApi#calc");
    } else {
        panic!("expected OptimisticLockMismatch, got {conflict_err:?}");
    }

    // Draft tx2 MUST still be preserved intact so Client 2 can inspect its draft and Rollback!
    assert_eq!(
        engine.workspace_status_with_ctx(ws_id, ctx_2).unwrap(),
        (WorkspaceStatus::TxPending, r5)
    );
    let draft_c2 = engine
        .code_read_with_ctx(
            ws_id,
            ctx_2,
            &CodeUri::as3("core", "core.SharedApi", Some("calc".to_owned())),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(draft_c2.content.contains('-'));
    engine
        .tx_control_with_ctx(ws_id, ctx_2, TxAction::Rollback, None)
        .expect("clean rollback of preserved conflicting draft");
}

#[test]
fn explicit_shared_tx_id_multi_agent_collaboration_and_single_client_compat() {
    let engine = Engine::new();
    let mut spec = MovieBuildSpec::avm2(200.0, 120.0, 60.0);
    spec.document_class = Some("collab.Board".to_owned());
    let ws_id = engine.workspace_create(&spec).unwrap().workspace_id;

    // Legacy single-client pipeline without TxContext / TxId (`begin -> write -> commit`)
    engine
        .tx_control(ws_id, TxAction::Begin { description: None }, None)
        .unwrap();
    engine
        .apply_op(
            ws_id,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("main", "collab.Board", None),
                source: r#"
                    package collab {
                        import flash.display.MovieClip;
                        public class Board extends MovieClip {
                            public function Board() { super(); }
                            public function compute():int { return 1; }
                        }
                    }
                "#
                .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .unwrap();
    let r1 = engine
        .tx_control(ws_id, TxAction::Commit { description: None }, None)
        .unwrap()
        .head_revision;
    assert_eq!(r1, RevisionId(1));

    // Agent 1 opens a transaction and shares `shared_tx` with Agent 2 and Agent 3
    let agent1 = ClientScopeId::new(101);
    let agent2 = ClientScopeId::new(202);
    let agent3 = ClientScopeId::new(303);
    let bystander = ClientScopeId::new(999);

    let begin = engine
        .tx_control_with_ctx(
            ws_id,
            TxContext::for_scope(agent1),
            TxAction::Begin {
                description: Some("collaborative refactor".to_owned()),
            },
            None,
        )
        .unwrap();
    let shared_tx = begin.tx_id.expect("allocated shared TxId");

    // Agent 1 adds a trait `sharedBonus` using its own scope
    engine
        .apply_op_with_ctx(
            ws_id,
            TxContext::for_scope_and_tx(agent1, shared_tx),
            MutationOp::CodeStructuralPatch {
                uri: CodeUri::as3("main", "collab.Board", None).into(),
                op: StructuralPatchOp::AddTrait {
                    member_source: "public var sharedBonus:int = 41;".to_owned(),
                },
            },
            None,
        )
        .expect("Agent 1 adds trait");

    // Bystander (without `shared_tx`) sees committed r1 (`compute() == 1`, no `sharedBonus`)
    let bystander_code = engine
        .code_read_with_ctx(
            ws_id,
            TxContext::for_scope(bystander),
            &CodeUri::as3("main", "collab.Board", None),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(!bystander_code.content.contains("sharedBonus"));

    // Agent 2 explicitly passes `shared_tx` -> reads Agent 1's uncommitted `sharedBonus` and updates `compute()`!
    let agent2_ctx = TxContext::for_scope_and_tx(agent2, shared_tx);
    let agent2_view = engine
        .code_read_with_ctx(
            ws_id,
            agent2_ctx,
            &CodeUri::as3("main", "collab.Board", None),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(agent2_view.content.contains("sharedBonus"));

    engine
        .apply_op_with_ctx(
            ws_id,
            agent2_ctx,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("main", "collab.Board", Some("compute".to_owned())),
                source: "public function compute():int { return 1 + this.sharedBonus; }"
                    .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .expect("Agent 2 collaborates on shared_tx");

    // Agent 3 verifies & commits `shared_tx`
    let agent3_ctx = TxContext::for_scope_and_tx(agent3, shared_tx);
    let verify_res = engine
        .tx_control_with_ctx(ws_id, agent3_ctx, TxAction::Verify, None)
        .unwrap();
    assert!(verify_res.verify_report.unwrap().ok);

    let commit_res = engine
        .tx_commit_with_options(
            ws_id,
            agent3_ctx,
            Some("multi-agent commit".to_owned()),
            true,
            None,
        )
        .expect("Agent 3 commits shared_tx");
    assert_eq!(commit_res.head_revision, RevisionId(2));
    assert!(commit_res.roundtrip_report.unwrap().ok);

    // Using `shared_tx` after commit must deterministically fail with `TxStateConflict`
    let stale_tx_err = engine
        .code_read_with_ctx(
            ws_id,
            TxContext::for_tx(shared_tx),
            &CodeUri::as3("main", "collab.Board", None),
            CodeReadFormat::Decompiled,
        )
        .expect_err("closed TxId must be rejected");
    assert_eq!(stale_tx_err.code(), AfdecErrorCode::TxStateConflict);

    // Bystander now sees the committed collaborative result!
    let final_code = engine
        .code_read_with_ctx(
            ws_id,
            TxContext::for_scope(bystander),
            &CodeUri::as3("main", "collab.Board", None),
            CodeReadFormat::Decompiled,
        )
        .unwrap();
    assert!(final_code.content.contains("sharedBonus"));
}

#[test]
fn pointer_deduplicated_memory_breakdown_eliminates_multi_edit_inflation_and_samples_rss() {
    let tmp = TempDirGuard::new("mem_dedup");
    let swf_path = tmp.path().join("heavy_asset.swf");

    // Build an SWF with a 256 KiB binary payload + an AS3 class, save it, and open from disk so
    // `SwfContainer.raw` holds a real ~257 KiB uncompressed buffer and `movie.size_bytes` is non-zero.
    {
        let builder_engine = Engine::new();
        let mut spec = MovieBuildSpec::avm2(320.0, 240.0, 60.0);
        spec.document_class = Some("bench.App".to_owned());
        let wid = builder_engine.workspace_create(&spec).unwrap().workspace_id;

        // Pseudo-random incompressible 256 KiB binary payload
        let mut blob = vec![0u8; 256 * 1024];
        let mut lcg = 0x1234_5678_9ABC_DEF0u64;
        for b in &mut blob {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (lcg >> 32) as u8;
        }

        builder_engine
            .apply_batch(
                wid,
                vec![
                    MutationOp::AssetManage(AssetManageOp::CreateBinary {
                        movie_alias: "main".to_owned(),
                        data: blob,
                    }),
                    MutationOp::CodeWrite {
                        uri: CodeUri::as3("main", "bench.App", None),
                        source: r#"
                            package bench {
                                import flash.display.MovieClip;
                                public class App extends MovieClip {
                                    public function App() { super(); }
                                    public function step(n:int):int { return n + 1; }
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
            .unwrap();
        builder_engine
            .workspace_save(
                wid,
                &WorkspaceSaveRequest {
                    output_path: swf_path.clone(),
                    movie_alias: None,
                    compression: None,
                    compact_pools: true,
                    preserve_trailing_bytes: true,
                },
            )
            .unwrap();
    }

    let engine = Engine::new();
    let ws_id = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path: swf_path,
                max_depth: 1,
                alias: Some("main".to_owned()),
            },
            None,
        )
        .unwrap()
        .workspace_id;

    let raw_len = engine
        .with_workspace_graph(ws_id, |ws| {
            Ok(ws.movie_by_alias("main")?.container.raw.len())
        })
        .unwrap();
    assert!(raw_len >= 256 * 1024);

    let st0 = engine.workspace_detailed_status(ws_id).unwrap();
    assert_eq!(st0.memory_breakdown.shared_raw_swf_bytes, raw_len);
    assert_eq!(st0.memory_breakdown.exclusive_dirty_bytes, 0);
    assert!(st0.memory_breakdown.semantic_index_bytes > 0);
    assert_eq!(st0.memory_bytes, st0.memory_breakdown.total_bytes());

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let rss = st0
            .process_rss_bytes
            .expect("process_rss_bytes must resolve on Linux/macOS");
        assert!(rss > 1024 * 1024, "expected realistic RSS > 1 MiB, got {rss}");
        assert!(sample_process_rss_bytes().unwrap() > 1024 * 1024);
    }

    // Perform 4 consecutive surgical single-method edits (`r1..r4`), keeping all 5 revisions in DAG!
    // Old buggy formula would have reported `5 * (raw_len + disk_size) > 2.5 MiB` (> 5x inflation!).
    for i in 1..=4 {
        let res = engine
            .apply_batch_with_options(
                ws_id,
                TxContext::default(),
                vec![MutationOp::CodeWrite {
                    uri: CodeUri::as3("main", "bench.App", Some("step".to_owned())),
                    source: format!(
                        "public function step(n:int):int {{ return n + {}; }}",
                        i * 10
                    ),
                    expected_hash: None,
                    deobfuscate_cluster: false,
                }],
                ApplyBatchOptions {
                    dry_run: false,
                    verify_reparse: i == 4,
                    description: Some(format!("edit #{i}")),
                },
                None,
            )
            .unwrap();
        if i == 4 {
            assert!(res.roundtrip_report.expect("verify_reparse report").ok);
        }
    }

    let st4 = engine.workspace_detailed_status(ws_id).unwrap();
    assert_eq!(st4.revision_history.len(), 5);
    assert_eq!(
        st4.memory_breakdown.shared_raw_swf_bytes,
        st0.memory_breakdown.shared_raw_swf_bytes,
        "shared_raw_swf_bytes MUST stay 100% constant (1x) across 5 CoW revisions!"
    );
    assert!(st4.memory_breakdown.exclusive_dirty_bytes > 0);
    let delta_bytes = st4.memory_bytes.saturating_sub(st0.memory_bytes);
    assert!(
        delta_bytes < 64 * 1024,
        "4 surgical method edits on a 256 KiB SWF should add < 64 KiB delta, got {delta_bytes} bytes (before={}, after={})",
        st0.memory_bytes,
        st4.memory_bytes
    );

    let rt = engine
        .verify_workspace_roundtrip(ws_id, TxContext::default())
        .expect("verify_workspace_roundtrip");
    assert!(rt.ok, "roundtrip mismatches: {:?}", rt.mismatches);
}

#[test]
fn revision_pinning_retention_pruning_dag_relinking_memory_budget_and_workspace_close() {
    let tmp = TempDirGuard::new("retention_prune");
    let engine = Engine::new();
    let spec = MovieBuildSpec::avm2(200.0, 150.0, 60.0);
    let ws_id = engine.workspace_create(&spec).unwrap().workspace_id;

    // Commit r1, r2, r3
    let mut revs = vec![RevisionId(0)];
    for step in 1..=3 {
        let r = engine
            .apply_op(
                ws_id,
                MutationOp::AssetManage(AssetManageOp::CreateBinary {
                    movie_alias: "main".to_owned(),
                    data: vec![step as u8; 16 * 1024],
                }),
                None,
            )
            .unwrap()
            .revision_id;
        revs.push(r);
    }
    assert_eq!(
        revs,
        vec![RevisionId(0), RevisionId(1), RevisionId(2), RevisionId(3)]
    );

    // Baseline r0 is auto-pinned on workspace creation so retention pruning never loses diff baseline
    assert_eq!(engine.pinned_revisions(ws_id).unwrap(), vec![RevisionId(0)]);
    // Explicitly unpin r0 to test root eviction & DAG parent re-linking, then pin r1!
    assert!(engine.unpin_revision(ws_id, RevisionId(0)).unwrap());
    engine.pin_revision(ws_id, RevisionId(1)).unwrap();
    assert_eq!(engine.pinned_revisions(ws_id).unwrap(), vec![RevisionId(1)]);

    // Client Hold opens an active draft transaction anchored at `base_revision = r3`!
    let ctx_hold = TxContext::for_scope(ClientScopeId::new(500));
    engine
        .tx_control_with_ctx(
            ws_id,
            ctx_hold,
            TxAction::Begin {
                description: Some("hold r3".to_owned()),
            },
            None,
        )
        .unwrap();

    // Advance head to r4 and r5 via implicit commits from default client
    for step in 4..=5 {
        let r = engine
            .apply_op(
                ws_id,
                MutationOp::AssetManage(AssetManageOp::CreateBinary {
                    movie_alias: "main".to_owned(),
                    data: vec![step as u8; 16 * 1024],
                }),
                None,
            )
            .unwrap()
            .revision_id;
        revs.push(r);
    }
    assert_eq!(engine.workspace_status(ws_id).unwrap().1, RevisionId(5));

    // Set `max_unpinned_revisions: Some(1)`:
    // Must evict `r0`, `r2`, `r4`, while strictly protecting:
    // - `r1` (pinned)
    // - `r3` (`ctx_hold`'s active transaction `base_revision`)
    // - `r5` (current `head`)
    let prune_res = engine
        .set_retention_policy(
            ws_id,
            RetentionPolicy {
                max_unpinned_revisions: Some(1),
                max_workspace_memory_bytes: None,
            },
        )
        .expect("set retention policy");
    assert_eq!(
        prune_res.evicted_revisions,
        vec![RevisionId(0), RevisionId(2), RevisionId(4)]
    );
    assert!(prune_res.memory_bytes_after < prune_res.memory_bytes_before);

    let history_map: BTreeMap<RevisionId, Option<RevisionId>> = engine
        .list_revisions(ws_id)
        .unwrap()
        .into_iter()
        .map(|s| (s.revision_id, s.parent_revision))
        .collect();
    assert_eq!(history_map.len(), 3);
    // Verify nearest-surviving-ancestor causal DAG parent re-linking:
    // r0 evicted -> r1.parent_revision == None
    // r2 evicted -> r3.parent_revision == Some(r1)
    // r4 evicted -> r5.parent_revision == Some(r3)
    assert_eq!(history_map[&RevisionId(1)], None);
    assert_eq!(history_map[&RevisionId(3)], Some(RevisionId(1)));
    assert_eq!(history_map[&RevisionId(5)], Some(RevisionId(3)));

    // Verify branching DAG re-linking:
    // Checkout pinned r1, commit sibling branch r6 (`parent = r1`), pin r6, checkout r5,
    // then Rollback `ctx_hold` (releasing protection on r3!) -> automatic pruning evicts r3
    // and re-links r5.parent_revision -> Some(r1) while sibling r6.parent_revision stays Some(r1)!
    engine
        .tx_control(
            ws_id,
            TxAction::Checkout {
                target_revision: RevisionId(1),
            },
            None,
        )
        .unwrap();
    // Temporarily allow 3 unpinned revisions while creating r6 before pinning it
    engine
        .set_retention_policy(
            ws_id,
            RetentionPolicy {
                max_unpinned_revisions: Some(3),
                max_workspace_memory_bytes: None,
            },
        )
        .unwrap();
    let r6 = engine
        .apply_op(
            ws_id,
            MutationOp::CodeWrite {
                uri: CodeUri::as3("main", "branch.Side", None),
                source: "package branch { public class Side { public static function id():int { return 6; } } }"
                    .to_owned(),
                expected_hash: None,
                deobfuscate_cluster: false,
            },
            None,
        )
        .unwrap()
        .revision_id;
    assert_eq!(r6, RevisionId(6));
    engine.pin_revision(ws_id, r6).unwrap();

    engine
        .tx_control(
            ws_id,
            TxAction::Checkout {
                target_revision: RevisionId(5),
            },
            None,
        )
        .unwrap();
    engine
        .set_retention_policy(
            ws_id,
            RetentionPolicy {
                max_unpinned_revisions: Some(1),
                max_workspace_memory_bytes: None,
            },
        )
        .unwrap();
    // r3 is STILL alive solely because `ctx_hold` has `base_revision == r3`!
    assert!(engine
        .list_revisions(ws_id)
        .unwrap()
        .iter()
        .any(|r| r.revision_id == RevisionId(3)));

    // Rollback `ctx_hold` -> releases `r3` protection and automatically prunes `r3`, re-linking `r5 -> r1`!
    engine
        .tx_control_with_ctx(ws_id, ctx_hold, TxAction::Rollback, None)
        .unwrap();
    let post_rb_map: BTreeMap<RevisionId, Option<RevisionId>> = engine
        .list_revisions(ws_id)
        .unwrap()
        .into_iter()
        .map(|s| (s.revision_id, s.parent_revision))
        .collect();
    assert!(!post_rb_map.contains_key(&RevisionId(3)));
    assert_eq!(post_rb_map[&RevisionId(1)], None);
    assert_eq!(post_rb_map[&RevisionId(5)], Some(RevisionId(1)));
    assert_eq!(post_rb_map[&RevisionId(6)], Some(RevisionId(1)));

    // Historical pinned revision r1 can still be exported directly via `workspace_save_revision`!
    let r1_swf = tmp.path().join("pinned_r1.swf");
    let saved_r1 = engine
        .workspace_save_revision(
            ws_id,
            &WorkspaceSaveRequest {
                output_path: r1_swf.clone(),
                movie_alias: None,
                compression: None,
                compact_pools: false,
                preserve_trailing_bytes: true,
            },
            RevisionId(1),
        )
        .expect("save historical pinned r1");
    assert_eq!(saved_r1.revision_id, RevisionId(1));
    assert!(r1_swf.is_file());

    // Unpin r1 & r6 and enforce a tight memory budget (`max_workspace_memory_bytes: Some(1)`):
    // Must evict r1 and r6 while NEVER evicting protected `head` (`r5`)!
    assert!(engine.unpin_revision(ws_id, RevisionId(1)).unwrap());
    assert!(engine.unpin_revision(ws_id, RevisionId(6)).unwrap());
    let mem_prune = engine
        .set_retention_policy(
            ws_id,
            RetentionPolicy {
                max_unpinned_revisions: None,
                max_workspace_memory_bytes: Some(1),
            },
        )
        .unwrap();
    assert_eq!(mem_prune.remaining_revisions, 1);
    let only_left = engine.list_revisions(ws_id).unwrap();
    assert_eq!(only_left.len(), 1);
    assert_eq!(only_left[0].revision_id, RevisionId(5));
    assert_eq!(only_left[0].parent_revision, None);

    // Close workspace -> frees state and rejects subsequent access with WorkspaceNotFound
    engine.workspace_close(ws_id).expect("close workspace");
    assert!(!engine.list_workspaces().contains(&ws_id));
    let closed_err = engine
        .workspace_status(ws_id)
        .expect_err("closed workspace must return WorkspaceNotFound");
    assert_eq!(closed_err.code(), AfdecErrorCode::WorkspaceNotFound);
}
