//! Exercise public tool semantics on small in-memory movies, including edits
//! that previously produced successful but incorrect commits.
use afdec_daemon::dispatch_tool;
use afdec_engine::{CancellationToken, Engine};
use afdec_proto::{RpcId, ToolId::*};
use serde_json::{json, Value};

fn run(engine: &Engine, tool: afdec_proto::ToolId, params: Value) -> Result<Value, i32> {
    dispatch_tool(
        engine,
        tool,
        params,
        false,
        &RpcId::Number(1),
        &CancellationToken::new(),
        &|_, _, _, _| {},
    )
    .map(|out| out.json_result)
    .map_err(|err| err.code)
}

fn workspace() -> Engine {
    let engine = Engine::new();
    run(
        &engine,
        WorkspaceCreate,
        json!({"alias":"main","vm":"avm2"}),
    )
    .unwrap();
    engine
}

#[test]
fn batch_resolves_real_ids_and_keeps_one_output_per_edit() {
    let e = workspace();
    let grid = json!({"x":1.0,"y":2.0,"w":40.0,"h":20.0});
    let ops = json!([
        {"op":"asset_manage","action":"add","mime_hint":"text/plain","payload_base64_or_utf8":"abc"},
        {"op":"scene_mutate_symbol","action":"create","spec":{
            "export_name":"Card","scaling_grid_px":grid,
            "timeline_ops":[{"op":"add_frame_label","frame":1,"name":"start"}]
        }},
        {"op":"scene_mutate_symbol","action":"update","uri":"swf://main/symbol/Card",
            "spec":{"export_name":"Panel","frame_count":2}}
    ]);
    let dry = run(&e, TxApplyBatch, json!({"ops":ops,"dry_run":true})).unwrap();
    let res = run(&e, TxApplyBatch, json!({"ops":ops})).unwrap();
    assert_eq!(res["revision_id"], 1);
    assert_eq!(res["applied_count"], 3);
    assert_eq!(res["step_outputs"], dry["step_outputs"]);
    assert_eq!(res["step_outputs"][2]["character_id"], 2);
    let asset = run(&e, SceneGetSymbol, json!({"uri":"swf://main/symbol/1"})).unwrap();
    assert!(asset.get("scaling_grid_px").is_none());
    let panel = json!({"uri":"swf://main/symbol/Panel"});
    assert_eq!(
        run(&e, SceneGetSymbol, panel.clone()).unwrap()["scaling_grid_px"],
        grid
    );
    let tl = run(&e, SceneGetTimeline, panel).unwrap();
    assert_eq!(tl["frame_count"], 2);
    assert_eq!(tl["labels"][0]["name"], "start");
}

#[test]
fn wrong_asset_kinds_cannot_overwrite_or_remove_an_existing_sprite() {
    let e = workspace();
    run(&e, SceneMutateSymbol, json!({"action":"create"})).unwrap();
    for uri in ["swf://main/binary/1", "swf://main/symbol/1"] {
        for action in ["replace", "remove", "read"] {
            assert!(run(&e, AssetManage, json!({
                "action":action,"uri":uri,"payload_base64_or_utf8":"abc","mime_hint":"text/plain"
            })).is_err());
        }
    }
    assert!(run(
        &e,
        VisualWriteVg,
        json!({
            "target_uri":"swf://main/symbol/1","format":"svg",
            "spec_or_svg":"<svg><rect width='4' height='8'/></svg>"
        })
    )
    .is_err());
    assert_eq!(
        run(&e, WorkspaceStatus, json!({})).unwrap()["head_revision"],
        1
    );
    assert_eq!(
        run(&e, SceneGetSymbol, json!({"uri":"swf://main/symbol/1"})).unwrap()["kind"],
        "sprite"
    );
}

#[test]
fn edits_are_bound_to_the_requested_as3_declaration() {
    let e = workspace();
    let src = "package game {public class Hero {public function hp():int {return 1;}}}";
    let hero = "swf://main/as3/game.Hero";
    let hp = "swf://main/as3/game.Hero#hp";
    let saved = run(&e, CodeWrite, json!({"uri":hero,"source":src})).unwrap();
    let wrong = "package game {public class Other {}}";
    assert_eq!(
        run(
            &e,
            CodeWrite,
            json!({
                "uri":hero,"source":wrong,"expected_hash":saved["new_hash"]
            })
        ),
        Err(-32011)
    );
    assert_eq!(
        run(
            &e,
            CodeWrite,
            json!({
                "uri":hp,"source":"public function mana():int {return 2;}"
            })
        ),
        Err(-32011)
    );
    assert_eq!(
        run(&e, CodeRead, json!({"uri":"swf://main/as3/game.Other"})),
        Err(-32003)
    );
    assert_eq!(
        run(&e, WorkspaceStatus, json!({})).unwrap()["head_revision"],
        1
    );
}

#[test]
fn stale_defaults_and_same_index_literals_on_sibling_branches_are_distinct() {
    let e = workspace();
    let hero = "swf://main/as3/game.Hero";
    let calc = "swf://main/as3/game.Hero#calc";
    run(&e, CodeWrite, json!({"uri":hero,"source":
        "package game { public class Hero { public function calc(level:int = 10):int { return level; } } }"
    })).unwrap();
    let old = run(&e, CodeRead, json!({"uri":calc})).unwrap();
    let change = json!({"uri":calc,"expected_hash":old["content_hash"],
        "source":"public function calc(level:int = 20):int { return level; }"});
    let new = run(&e, CodeWrite, change.clone()).unwrap();
    assert_ne!(new["new_hash"], old["content_hash"]);
    assert_eq!(run(&e, CodeWrite, change), Err(-32004));
    let branch = |n| {
        run(
            &e,
            TxControl,
            json!({"action":"checkout","target_revision":1}),
        )
        .unwrap();
        run(
            &e,
            CodeWrite,
            json!({"uri":calc,
                "source":format!("public function calc(level:int = 10):int {{return {n};}}")
            }),
        )
        .unwrap()
    };
    let left = branch(1000001);
    let right = branch(1000002);
    assert_ne!(left["new_hash"], right["new_hash"]);
    let diff = run(
        &e,
        GraphDiffRevisions,
        json!({
            "from_revision":left["revision_id"],"to_revision":right["revision_id"]
        }),
    )
    .unwrap();
    assert_eq!(diff["modified_count"], 2);
}

#[test]
fn a_blend_only_edit_changes_the_stage_fingerprint() {
    let e = workspace();
    run(&e, SceneMutateSymbol, json!({"action":"create"})).unwrap();
    let edit = |op| {
        run(
            &e,
            SceneMutateSymbol,
            json!({
                "action":"update","uri":"swf://main/stage","spec":{"timeline_ops":[op]}
            }),
        )
        .unwrap()
    };
    edit(
        json!({"op":"add_track","depth":1,"character_id":1,"start_frame":1,"end_frame":1,
        "initial_keyframe":{"frame":1,"blend_mode":"screen"}}),
    );
    let res = edit(json!({"op":"set_keyframe","track_id":1,
        "keyframe":{"frame":1,"blend_mode":"multiply"}}));
    assert_eq!(res["diff"]["modified"][0]["uri"], "swf://main/stage");
}

#[test]
fn late_cancel_does_not_change_a_commit_into_a_retryable_failure() {
    let e = workspace();
    let token = CancellationToken::new();
    let result = dispatch_tool(
        &e,
        TxApplyBatch,
        json!({"ops":[{"op":"scene_mutate_symbol","action":"create"}]}),
        false,
        &RpcId::Number(2),
        &token,
        &|_, done, _, _| {
            if done == 1 {
                token.cancel();
            }
        },
    )
    .unwrap();
    assert!(token.is_cancelled());
    assert_eq!(result.json_result["revision_id"], 1);
}

#[test]
fn mcp_resources_must_disambiguate_shared_movie_aliases() {
    let e = workspace();
    run(&e, WorkspaceCreate, json!({"alias":"main","vm":"avm2"})).unwrap();
    let params = afdec_proto::McpReadResourceParams {
        uri: "swf://main/stage".into(),
    };
    let err = afdec_daemon::dispatch::handle_mcp_resources_read(&e, params, &RpcId::Number(2))
        .unwrap_err();
    assert_eq!(err.code, -32005);
}

#[test]
fn failed_multi_movie_preparation_leaves_existing_output_intact() {
    let e = workspace();
    let root = std::env::temp_dir().join(format!("afdec-save-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    struct Temp(std::path::PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = Temp(root.clone());
    for alias in ["a.swf", "b.swf"] {
        run(
            &e,
            WorkspaceSave,
            json!({"out_path":root.join("in").join(alias)}),
        )
        .unwrap();
    }
    let ws = run(&e, WorkspaceOpen, json!({"path":root.join("in")})).unwrap();
    let out = root.join("out");
    std::fs::create_dir_all(out.join("b.swf")).unwrap();
    std::fs::write(out.join("a.swf"), b"previous version").unwrap();
    assert!(run(
        &e,
        WorkspaceSave,
        json!({
            "workspace_id":ws["workspace_id"],"out_path":out
        })
    )
    .is_err());
    assert_eq!(
        std::fs::read(out.join("a.swf")).unwrap(),
        b"previous version"
    );
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 2);
}

#[test]
fn dry_run_precheck_outline_and_unit_weights_preserve_mvcc_state() {
    let e = workspace();
    let hero_uri = "swf://main/as3/game.Hero";
    let base_src = r#"package game {
    public class Hero {
        public var hp:int = 100;
        public function get alive():Boolean {
            return this.hp > 0;
        }
        public function hit(dmg:int):int {
            this.hp = this.hp - dmg;
            return this.hp;
        }
    }
}"#;
    let committed = run(&e, CodeWrite, json!({"uri": hero_uri, "source": base_src})).unwrap();
    assert_eq!(committed["committed"], true);
    assert_eq!(committed["dry_run"], false);
    let rev_before = committed["revision_id"].as_u64().unwrap();

    // 1. code.list_units must expose exact bytecode/instruction weights & class summary
    let listed = run(&e, CodeListUnits, json!({})).unwrap();
    let units = listed["units"].as_array().unwrap();
    let hero_item = units
        .iter()
        .find(|u| u["name"] == "game.Hero")
        .expect("game.Hero in code.list_units");
    assert_eq!(hero_item["unit_kind"], "class");
    assert!(hero_item["bytecode_bytes"].as_u64().unwrap() > 0);
    assert!(hero_item["instruction_count"].as_u64().unwrap() > 0);
    assert_eq!(hero_item["method_count"], 3);
    assert_eq!(hero_item["field_count"], 1);

    // 2. code.read(view="outline") must return structural outline + 1-based member line spans
    let outline_res = run(&e, CodeRead, json!({"uri": hero_uri, "view": "outline"})).unwrap();
    let members = outline_res["outline"]["members"].as_array().unwrap();
    assert!(members.iter().any(|m| m["name"] == "hp"));
    assert!(members.iter().any(|m| m["name"] == "get:alive"));
    let hit_mem = members
        .iter()
        .find(|m| m["name"] == "hit")
        .expect("hit member in outline");
    let span = hit_mem["line_span"].as_array().expect("hit line_span");
    assert!(span[0].as_u64().unwrap() >= 1);
    assert!(span[1].as_u64().unwrap() >= span[0].as_u64().unwrap());

    // 3. Begin an explicit transaction and verify dry_run / validate_only do NOT mutate head or tx
    let tx = run(&e, TxControl, json!({"action": "begin"})).unwrap();
    let tx_id = tx["tx_id"].as_u64().unwrap();

    let complex_dry_src = r#"package game {
    public class Hero {
        public var hp:int = 100;
        public var shield:int = 50;
        public function get alive():Boolean {
            return (this.hp + this.shield) > 0;
        }
        public function hit(dmg:int):int {
            var mitigated:int = dmg;
            var scaleFn:Function = function(v:int):int {
                return v > 10 ? v - 5 : v;
            };
            mitigated = int(scaleFn(mitigated));
            for (var i:int = 0; i < 3; i++) {
                if (this.shield > 0 && mitigated > 0) {
                    this.shield = this.shield - 1;
                    mitigated = mitigated - 1;
                }
            }
            this.hp = this.hp - mitigated;
            return this.hp;
        }
    }
}
class InternalArmorHelper {
    public static function clampZero(v:int):int {
        return v < 0 ? 0 : v;
    }
}"#;
    let dry_write = run(
        &e,
        CodeWrite,
        json!({
            "tx_id": tx_id,
            "uri": hero_uri,
            "source": complex_dry_src,
            "dry_run": true
        }),
    )
    .unwrap();
    assert_eq!(dry_write["dry_run"], true);
    assert_eq!(dry_write["committed"], false);
    assert_eq!(dry_write["verify_report"]["ok"], true);

    let dry_patch = run(
        &e,
        CodePatchStructural,
        json!({
            "tx_id": tx_id,
            "uri": "swf://main/as3/game.Hero#hit",
            "validate_only": true,
            "op": {
                "op": "wrap_method",
                "mode": {
                    "mode": "before",
                    "before_stmts": "if (dmg < 0) { dmg = 0; }"
                }
            }
        }),
    )
    .unwrap();
    assert_eq!(dry_patch["dry_run"], true);
    assert_eq!(dry_patch["committed"], false);
    assert_eq!(dry_patch["verify_report"]["ok"], true);

    let st = run(&e, WorkspaceStatus, json!({})).unwrap();
    assert_eq!(st["head_revision"].as_u64(), Some(rev_before));
    let read_in_tx = run(
        &e,
        CodeRead,
        json!({"tx_id": tx_id, "uri": hero_uri, "view": "dialect"}),
    )
    .unwrap();
    assert!(
        !read_in_tx["source"].as_str().unwrap().contains("shield"),
        "dry_run must not mutate active transaction snapshot"
    );
    run(&e, TxControl, json!({"action": "rollback", "tx_id": tx_id})).unwrap();
}

#[test]
fn timeline_orchestration_wav_sound_and_standalone_asset_bundle_export() {
    let e = workspace();

    // 1. High-density declarative VG shape with Group, RoundedRect, Star, RegularPolygon, Arc & planar_weld
    let vg = run(
        &e,
        VisualWriteVg,
        json!({
            "format": "afdec_vg",
            "planar_weld": true,
            "spec_or_svg": {
                "kind": "shape",
                "coordinate_unit": "px",
                "layers": [
                    {
                        "type": "group",
                        "opacity": 0.95,
                        "layers": [
                            {
                                "fill": {
                                    "type": "linear_gradient",
                                    "x0": 0.0, "y0": 0.0, "x1": 80.0, "y1": 80.0,
                                    "linear_rgb": true,
                                    "stops": [
                                        {"offset": 0.0, "color": "#FF6B6BFF"},
                                        {"offset": 0.5, "color": "#FFD93DFF"},
                                        {"offset": 1.0, "color": "#6BCB77FF"}
                                    ]
                                },
                                "primitives": [
                                    {"type": "rounded_rect", "x": 0.0, "y": 0.0, "w": 80.0, "h": 80.0, "radius": 12.0},
                                    {"type": "star", "cx": 40.0, "cy": 40.0, "outer_r": 24.0, "inner_r": 10.0, "points": 5}
                                ]
                            },
                            {
                                "stroke": {"width": 2.0, "color": "#1E293BFF"},
                                "primitives": [
                                    {"type": "regular_polygon", "cx": 40.0, "cy": 40.0, "r": 30.0, "sides": 6},
                                    {"type": "arc", "cx": 40.0, "cy": 40.0, "rx": 34.0, "ry": 34.0, "start_deg": 0.0, "sweep_deg": 180.0}
                                ]
                            }
                        ]
                    }
                ]
            }
        }),
    )
    .unwrap();
    let shape_cid = vg["character_id"].as_u64().unwrap();

    // 2. Synthesize minimal valid 16-bit mono 22050 Hz RIFF WAV and add via asset.manage
    let sample_rate: u32 = 22050;
    let num_samples: u32 = 220;
    let data_bytes: u32 = num_samples * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..num_samples {
        let sample: i16 = if (i / 20) % 2 == 0 { 4000 } else { -4000 };
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    let wav_b64 = afdec_proto::encode_base64(&wav);
    let snd = run(
        &e,
        AssetManage,
        json!({
            "action": "add",
            "mime_hint": "audio/wav",
            "payload_base64_or_utf8": wav_b64
        }),
    )
    .unwrap();
    let snd_uri = snd["uri"].as_str().unwrap().to_owned();
    assert!(snd_uri.contains("/asset/sound/"));

    // 3. Create multi-frame Sprite, extend tracks & keyframes, verify Standard timeline keeps all keyframes
    let spr = run(
        &e,
        SceneMutateSymbol,
        json!({
            "action": "create",
            "spec": {
                "export_name": "ui.BadgeAnim",
                "frame_count": 2,
                "timeline_ops": [
                    {
                        "op": "add_track",
                        "depth": 1,
                        "character_id": shape_cid,
                        "instance_name": "badge",
                        "start_frame": 1,
                        "end_frame": 2,
                        "initial_keyframe": {"frame": 1, "x_px": 0.0, "y_px": 0.0}
                    }
                ]
            }
        }),
    )
    .unwrap();
    let spr_uri = spr["uri"].as_str().unwrap().to_owned();

    run(
        &e,
        SceneMutateSymbol,
        json!({
            "action": "update",
            "uri": spr_uri,
            "spec": {
                "timeline_ops": [
                    {"op": "set_frame_count", "frame_count": 12, "extend_active_tracks": true},
                    {"op": "set_keyframe", "track_id": 1, "keyframe": {"frame": 6, "x_px": 40.0, "y_px": 20.0}},
                    {"op": "set_keyframe", "track_id": 1, "keyframe": {"frame": 12, "x_px": 80.0, "y_px": 0.0}},
                    {"op": "set_tween", "track_id": 1, "start_frame": 1, "end_frame": 6, "easing": 0.0},
                    {"op": "add_frame_label", "frame": 6, "name": "mid_斩击"}
                ]
            }
        }),
    )
    .unwrap();

    let tl = run(
        &e,
        SceneGetTimeline,
        json!({"uri": spr_uri, "detail_level": "standard"}),
    )
    .unwrap();
    assert_eq!(tl["frame_count"], 12);
    assert_eq!(tl["tracks"][0]["end_frame"], 12);
    let kfs = tl["tracks"][0]["keyframes"].as_array().unwrap();
    assert!(
        kfs.len() >= 3,
        "DetailLevel::Standard must preserve 100% of intermediate keyframes, got {}",
        kfs.len()
    );

    // 4. Export standalone dependency-closed asset bundle (.swf) and verify it parses & passes CodeVerify
    let bundle = run(
        &e,
        AssetManage,
        json!({
            "action": "export_bundle",
            "uris": [spr_uri, snd_uri],
            "include_code": true,
            "compress": false
        }),
    )
    .unwrap();
    let exported_ids = bundle["exported_character_ids"].as_array().unwrap();
    assert!(
        exported_ids.len() >= 3,
        "bundle must include sprite, transitive shape, and sound"
    );
    let swf_bytes =
        afdec_proto::decode_base64(bundle["content_utf8_or_base64"].as_str().unwrap()).unwrap();
    let tmp_swf =
        std::env::temp_dir().join(format!("afdec_bundle_verify_{}.swf", std::process::id()));
    std::fs::write(&tmp_swf, &swf_bytes).unwrap();
    let opened = run(&e, WorkspaceOpen, json!({"path": tmp_swf})).unwrap();
    let bundle_ws = opened["workspace_id"].as_u64().unwrap();
    let ver = run(&e, CodeVerify, json!({"workspace_id": bundle_ws})).unwrap();
    assert_eq!(ver["ok"], true);
    let _ = std::fs::remove_file(&tmp_swf);
}

#[tokio::test]
async fn multilingual_search_columns_flexible_xref_and_resilient_framing() {
    use afdec_daemon::io_prim::{encode_rpc_frame, FrameBuffer, ReadMcpFrame, ReadRpcFrame};
    use afdec_proto::FramingMode;

    let e = workspace();
    let src = "package game {\n    public class SkillBook {\n        public var title:String = \"武林绝学_降龙十八掌\";\n        public function castPalm():String { return this.title; }\n    }\n}";
    run(
        &e,
        CodeWrite,
        json!({"uri": "swf://main/as3/game.SkillBook", "source": src}),
    )
    .unwrap();

    // 1. Multilingual UTF-8 search with exact 1-based line & Unicode char column
    let hit_res = run(
        &e,
        GraphSearch,
        json!({"query": "降龙十八掌", "scopes": ["code", "constant"]}),
    )
    .unwrap();
    let matches = hit_res["matches"].as_array().unwrap();
    assert!(matches.len() >= 2, "must hit both code and constant scopes");
    let code_hit = matches
        .iter()
        .find(|m| m["scope"] == "code")
        .expect("code scope match");
    assert_eq!(code_hit["line_or_offset"], 3);
    assert!(
        code_hit["column"].as_u64().unwrap() > 30,
        "1-based Unicode char column must locate substring inside line 3"
    );

    // 2. Flexible bare-class Xref query rolls up class + member edges
    let xref = run(&e, GraphXref, json!({"uri": "SkillBook", "depth": 3})).unwrap();
    assert_eq!(xref["root"], "swf://main/as3/game.SkillBook");

    // 3. Fuzzy URI suggestions on typo
    let err = dispatch_tool(
        &e,
        CodeRead,
        json!({"uri": "swf://main/as3/game.SkillBok"}),
        false,
        &RpcId::Number(77),
        &CancellationToken::new(),
        &|_, _, _, _| {},
    )
    .unwrap_err();
    assert_eq!(err.code, -32003);
    let suggestions = err.data.unwrap()["suggestions"].as_array().unwrap().clone();
    assert!(
        suggestions
            .iter()
            .any(|s| s.as_str().unwrap().contains("game.SkillBook")),
        "expected fuzzy suggestion for game.SkillBook, got {suggestions:?}"
    );

    // 4. Resilient LSP & MCP frame recovery after malformed LSP header
    let bad_lsp = b"Content-Length: not_an_int\r\n\r\n";
    let good_ping = encode_rpc_frame(
        FramingMode::Lsp,
        br#"{"jsonrpc":"2.0","id":42,"method":"ping"}"#,
    );
    let mut stream_bytes = Vec::new();
    stream_bytes.extend_from_slice(bad_lsp);
    stream_bytes.extend_from_slice(&good_ping);

    let mut slice_rpc: &[u8] = &stream_bytes;
    let mut fb_rpc = FrameBuffer::new();
    let first = fb_rpc
        .read_rpc_frame_resilient(&mut slice_rpc, FramingMode::Lsp)
        .await
        .unwrap();
    assert!(matches!(first, ReadRpcFrame::InvalidFrame(_)));
    let second = fb_rpc
        .read_rpc_frame_resilient(&mut slice_rpc, FramingMode::Lsp)
        .await
        .unwrap();
    assert!(matches!(second, ReadRpcFrame::Frame(_)));

    let mut slice_mcp: &[u8] = &stream_bytes;
    let mut fb_mcp = FrameBuffer::new();
    let m_first = fb_mcp.read_mcp_frame_resilient(&mut slice_mcp).await.unwrap();
    assert!(matches!(
        m_first,
        ReadMcpFrame::InvalidFrame(FramingMode::Lsp, _)
    ));
    let m_second = fb_mcp.read_mcp_frame_resilient(&mut slice_mcp).await.unwrap();
    assert!(matches!(
        m_second,
        ReadMcpFrame::Frame(_, FramingMode::Lsp)
    ));
}
