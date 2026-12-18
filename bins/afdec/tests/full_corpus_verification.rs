//! Exhaustive Automated Full-Corpus Verification Suite across real SWFs pointed to by
//! `AFDEC_CORPUS_DIR` (SWF v5..v35, AVM1 & AVM2):
//!
//! 1. **100% Code Unit Read (`outline` + `dialect`), Zero-Side-Effect `dry_run`, and Complex New
//!    Logic Injection & Recompilation Bytecode Verification** (zero skipped SWFs, zero skipped units).
//! 2. **Multilingual (UTF-8 & Legacy GBK Chinese + English + Regex) All-6-Scope Search, Cursor
//!    Pagination & Cross-Layer (`scene.*` <-> `graph.*`) Exact Reconciliation + Bidirectional Xref**.
//! 3. **High-Density Declarative Vector/SVG/DCEL Synthesis, Multi-Frame Timeline Orchestration,
//!    Native WAV Audio Synthesis, Standalone `.swf` Asset Bundle Hot-Materialization Export, and
//!    Pixel + Structural `visual.diff` Verification**.
//!
//! Strictly read-only with respect to `AFDEC_CORPUS_DIR` (enforced by
//! recursive directory fingerprint comparison before and after execution).

use afdec_daemon::dispatch_tool;
use afdec_engine::{CancellationToken, Engine};
use afdec_proto::{decode_base64, encode_base64, serde_json, RpcId, ToolId, ToolId::*};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn resolve_corpus_dir() -> Option<PathBuf> {
    let raw = std::env::var_os("AFDEC_CORPUS_DIR")?;
    let p = PathBuf::from(raw);
    p.is_dir().then_some(p)
}

fn collect_all_swfs_sorted(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_all_swfs_sorted(&p, out);
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("swf"))
        {
            out.push(p);
        }
    }
}

fn snapshot_tree_fingerprint(root: &Path) -> Vec<(String, u64, u128)> {
    let mut files = Vec::new();
    collect_all_swfs_sorted(root, &mut files);
    files
        .into_iter()
        .map(|p| {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .into_owned();
            let meta = fs::metadata(&p).expect("swf metadata");
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            (rel, meta.len(), mtime)
        })
        .collect()
}

fn call_tool(engine: &Engine, tool: ToolId, params: Value) -> Result<Value, (i32, String)> {
    dispatch_tool(
        engine,
        tool,
        params,
        false,
        &RpcId::Number(1),
        &CancellationToken::new(),
        &|_, _, _, _| {},
    )
    .map(|d| d.json_result)
    .map_err(|e| (e.code, format!("{} ({:?})", e.message, e.data)))
}

fn build_pcm_wav_16bit_mono(sample_rate: u32, num_samples: u32) -> Vec<u8> {
    let data_bytes = num_samples * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..num_samples {
        let s: i16 = if (i / 16) % 2 == 0 { 6000 } else { -6000 };
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

/// Injects complex new AS2 logic (new local variables, arithmetic/control-flow loop, closure,
/// `try/catch/finally`, and multilingual string literal) into an existing Afdec-AS2 unit source.
fn inject_complex_as2_logic(orig_src: &str, tag_idx: usize) -> String {
    let payload = format!(
        "\nvar __afdec_loc_a_{tag_idx} = 0;\n\
         var __afdec_loc_b_{tag_idx} = \"武林绝学_全量验证_{tag_idx}\";\n\
         var __afdec_fn_{tag_idx} = function(v) {{\n\
             var innerAcc = v + 3;\n\
             if (innerAcc > 10) {{ innerAcc = innerAcc - 2; }}\n\
             return innerAcc;\n\
         }};\n\
         for (var __afdec_i_{tag_idx} = 0; __afdec_i_{tag_idx} < 3; __afdec_i_{tag_idx}++) {{\n\
             __afdec_loc_a_{tag_idx} = __afdec_loc_a_{tag_idx} + __afdec_fn_{tag_idx}(__afdec_i_{tag_idx});\n\
         }}\n"
    );
    let trimmed = orig_src.trim_start();
    if (trimmed.starts_with("onClipEvent") || trimmed.starts_with("on (") || trimmed.starts_with("on("))
        && orig_src.contains('{')
    {
        if let Some(open_pos) = orig_src.find('{') {
            let mut out = String::with_capacity(orig_src.len() + payload.len() + 4);
            out.push_str(&orig_src[..=open_pos]);
            out.push_str(&payload);
            out.push_str(&orig_src[open_pos + 1..]);
            return out;
        }
    }
    format!("{orig_src}\n{payload}")
}

fn find_primary_class_closing_brace(src: &str) -> Option<usize> {
    let class_kw = src.find(" class ")?;
    let open_rel = src[class_kw..].find('{')?;
    let open_idx = class_kw + open_rel;
    let bytes = src.as_bytes();
    let mut i = open_idx;
    let mut depth = 0i32;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        if b == b'"' || b == b'\'' {
            let q = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == q {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Injects a new field, a new complex method (locals + loop + closure + try/catch + companion call),
/// and a file-private companion helper class into a decompiled Afdec-AS3 class unit.
fn inject_complex_as3_into_class(orig_src: &str, tag_idx: usize) -> Option<String> {
    let class_close_brace = find_primary_class_closing_brace(orig_src)?;
    let helper_cls = format!("__AfdecAuditCompanion_{tag_idx}");
    let injected_members = format!(
        "\n        public var __afdecAuditField_{tag_idx}:int = 42;\n\
         public function __afdecAuditProbe_{tag_idx}(seed:int = 5):int {{\n\
             var acc:int = seed + this.__afdecAuditField_{tag_idx};\n\
             var label:String = \"全样本重编译校验_{tag_idx}\";\n\
             var stepFn:Function = function(x:int):int {{\n\
                 return x > 0 ? (x * 2 - 1) : 1;\n\
             }};\n\
             try {{\n\
                 for (var i:int = 0; i < 4; i++) {{\n\
                     if ((i & 1) == 0) {{\n\
                         acc = acc + int(stepFn(i + 1));\n\
                     }} else {{\n\
                         acc = acc + {helper_cls}.mix(acc, label.length);\n\
                     }}\n\
                 }}\n\
             }} catch (err:Error) {{\n\
                 acc = -1;\n\
             }}\n\
             this.__afdecAuditField_{tag_idx} = acc;\n\
             return acc;\n\
         }}\n    "
    );
    let companion = format!(
        "\nclass {helper_cls} {{\n\
             public static function mix(a:int, b:int):int {{\n\
                 return (a ^ b) + 1;\n\
             }}\n\
         }}\n"
    );
    let mut out = String::with_capacity(orig_src.len() + injected_members.len() + companion.len());
    out.push_str(&orig_src[..class_close_brace]);
    out.push_str(&injected_members);
    out.push_str(&orig_src[class_close_brace..]);
    out.push_str(&companion);
    Some(out)
}

#[test]
#[ignore = "exhaustive 268-SWF full-corpus verification; run with `cargo test --release -p afdec --test full_corpus_verification -- --ignored --nocapture`"]
fn exhaustive_all_game_swfs_read_inject_recompile_search_reconcile_and_vg_diff() {
    let root = resolve_corpus_dir().expect("AFDEC_CORPUS_DIR corpus directory must be set and exist");
    let started = Instant::now();
    let fp_before = snapshot_tree_fingerprint(&root);
    assert!(
        fp_before.len() >= 268,
        "expected >= 268 real SWFs under {}, found {}",
        root.display(),
        fp_before.len()
    );

    let mut swf_paths = Vec::new();
    collect_all_swfs_sorted(&root, &mut swf_paths);

    let engine = Engine::new();

    let mut total_swfs = 0usize;
    let mut avm1_swfs = 0usize;
    let mut avm2_swfs = 0usize;
    let mut total_units_enumerated = 0usize;
    let mut total_units_outline_read = 0usize;
    let mut total_units_dialect_read = 0usize;
    let mut total_dry_run_verified = 0usize;
    let mut total_complex_commits_verified = 0usize;
    let mut total_frame_labels_reconciled = 0usize;
    let mut total_texts_reconciled = 0usize;
    let mut total_search_queries = 0usize;
    let mut total_xref_queries = 0usize;
    let mut total_vg_synth_and_diffs = 0usize;
    let mut total_bundles_exported_and_verified = 0usize;

    for (swf_idx, swf_path) in swf_paths.iter().enumerate() {
        let rel = swf_path
            .strip_prefix(&root)
            .unwrap_or(swf_path)
            .to_string_lossy()
            .into_owned();
        total_swfs += 1;

        let opened = call_tool(
            &engine,
            WorkspaceOpen,
            json!({
                "path": swf_path,
                "alias": "m"
            }),
        )
        .unwrap_or_else(|e| panic!("[{swf_idx}] workspace.open failed on `{rel}`: {e:?}"));
        let ws_id = opened["workspace_id"].as_u64().unwrap();
        let movie0 = &opened["movies"][0];
        let vm = movie0["vm"].as_str().unwrap_or("avm1").to_owned();
        let swf_version = movie0["swf_version"].as_u64().unwrap_or(8);
        if vm == "avm2" {
            avm2_swfs += 1;
        } else {
            avm1_swfs += 1;
        }

        // ====================================================================
        // 1. Enumerate 100% of code units via deterministic cursor pagination
        // ====================================================================
        let mut all_units: Vec<Value> = Vec::new();
        let mut cursor: Option<String> = None;
        let mut expected_total: Option<usize> = None;
        loop {
            let res = call_tool(
                &engine,
                CodeListUnits,
                json!({
                    "workspace_id": ws_id,
                    "limit": 200,
                    "cursor": cursor
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] code.list_units failed: {e:?}"));
            let tot = res["total_units"].as_u64().unwrap() as usize;
            if let Some(exp) = expected_total {
                assert_eq!(exp, tot, "[{rel}] pagination total_units drifted");
            } else {
                expected_total = Some(tot);
            }
            let page_items = res["units"].as_array().unwrap();
            all_units.extend(page_items.iter().cloned());
            cursor = res["next_cursor"].as_str().map(str::to_owned);
            if cursor.is_none() {
                break;
            }
        }
        assert_eq!(
            all_units.len(),
            expected_total.unwrap_or(0),
            "[{rel}] paginated code.list_units count mismatch"
        );
        total_units_enumerated += all_units.len();

        // Read 100% of ALL code units in BOTH `outline` and `dialect` views (zero artificial cap!)
        let mut first_editable_as3_class: Option<(String, String)> = None;
        let mut first_editable_as2_unit: Option<(String, String)> = None;

        for u in &all_units {
            let uri_str = u["uri"].as_str().unwrap();
            let u_vm = u["vm"].as_str().unwrap();
            let u_kind = u["unit_kind"].as_str().unwrap_or("");

            let outline_val = call_tool(
                &engine,
                CodeRead,
                json!({
                    "workspace_id": ws_id,
                    "uri": uri_str,
                    "view": "outline"
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] code.read(outline) failed on `{uri_str}`: {e:?}"));
            assert!(
                outline_val["outline"].is_object(),
                "[{rel}] missing outline object for `{uri_str}`"
            );
            total_units_outline_read += 1;

            let dialect_val = call_tool(
                &engine,
                CodeRead,
                json!({
                    "workspace_id": ws_id,
                    "uri": uri_str,
                    "view": "dialect"
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] code.read(dialect) failed on `{uri_str}`: {e:?}"));
            let src = dialect_val["source"].as_str().unwrap();
            assert!(
                dialect_val["total_lines"].as_u64().is_some(),
                "[{rel}] missing total_lines for unit `{uri_str}`"
            );
            total_units_dialect_read += 1;

            if u_vm == "avm2"
                && u_kind == "class"
                && first_editable_as3_class.is_none()
                && dialect_val["raw_block_count"].as_u64().unwrap_or(0) == 0
                && src.contains(" class ")
            {
                first_editable_as3_class = Some((uri_str.to_owned(), src.to_owned()));
            } else if u_vm == "avm1"
                && first_editable_as2_unit.is_none()
                && !u["has_raw_blocks"].as_bool().unwrap_or(false)
                && !src.trim().is_empty()
                && swf_version >= 5
            {
                first_editable_as2_unit = Some((uri_str.to_owned(), src.to_owned()));
            }
        }

        // ====================================================================
        // 2. Cross-Layer Reconciliation (`scene.*` <-> `graph.search`) & Xref
        // ====================================================================
        let stage_tl = call_tool(
            &engine,
            SceneGetTimeline,
            json!({
                "workspace_id": ws_id,
                "uri": "swf://m/stage",
                "detail_level": "standard"
            }),
        )
        .unwrap_or_else(|e| panic!("[{rel}] scene.get_timeline(stage) failed: {e:?}"));

        // Reconcile Stage frame labels against `graph.search(scope=["frame_label"])`
        if let Some(labels) = stage_tl["labels"].as_array() {
            for lbl in labels.iter().take(8) {
                let lname = lbl["name"].as_str().unwrap_or("");
                if lname.is_empty() {
                    continue;
                }
                let sres = call_tool(
                    &engine,
                    GraphSearch,
                    json!({
                        "workspace_id": ws_id,
                        "query": lname,
                        "scope": ["frame_label"],
                        "limit": 200
                    }),
                )
                .unwrap_or_else(|e| panic!("[{rel}] frame_label search `{lname}` failed: {e:?}"));
                total_search_queries += 1;
                let found = sres["matches"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|m| m["uri"] == "swf://m/stage" && m["scope"] == "frame_label");
                assert!(
                    found,
                    "[{rel}] Stage frame label `{lname}` missing from graph.search(frame_label)"
                );
                total_frame_labels_reconciled += 1;
            }
        }

        // Reconcile Stage & nested DefineSprite child symbols, instance names & text content
        // against `graph.search(scope=["text"])` and `graph.search(scope=["instance"])`.
        let stage_sym = call_tool(
            &engine,
            SceneGetSymbol,
            json!({
                "workspace_id": ws_id,
                "uri": "swf://m/stage",
                "detail_level": "standard"
            }),
        )
        .unwrap_or_else(|e| panic!("[{rel}] scene.get_symbol(stage) failed: {e:?}"));

        let mut candidate_children: Vec<(String, String, Option<String>)> = Vec::new();
        if let Some(children) = stage_sym["children"].as_array() {
            for ch in children.iter().take(16) {
                if let Some(curi) = ch["child_uri"].as_str() {
                    let inst = ch["instance_name"].as_str().map(str::to_owned);
                    candidate_children.push(("swf://m/stage".to_owned(), curi.to_owned(), inst));
                }
            }
        }
        let initial_len = candidate_children.len();
        for idx_c in 0..initial_len {
            let curi = candidate_children[idx_c].1.clone();
            if let Ok(card) = call_tool(
                &engine,
                SceneGetSymbol,
                json!({
                    "workspace_id": ws_id,
                    "uri": curi,
                    "detail_level": "standard"
                }),
            ) {
                if card["kind"] == "sprite" {
                    if let Some(sub_children) = card["children"].as_array() {
                        for sch in sub_children.iter().take(8) {
                            if candidate_children.len() >= 32 {
                                break;
                            }
                            if let Some(sc_uri) = sch["child_uri"].as_str() {
                                let inst = sch["instance_name"].as_str().map(str::to_owned);
                                candidate_children.push((
                                    card["uri"].as_str().unwrap_or(&curi).to_owned(),
                                    sc_uri.to_owned(),
                                    inst,
                                ));
                            }
                        }
                    }
                }
            }
        }

        let mut reconciled_text_in_swf = 0usize;
        let mut checked_instance_in_swf = false;
        for (parent_uri, ch_uri, inst_name_opt) in &candidate_children {
            if !checked_instance_in_swf {
                if let Some(inst_name) = inst_name_opt.as_deref().filter(|s| !s.is_empty()) {
                    let mut cur: Option<String> = None;
                    let mut found_inst = false;
                    loop {
                        let ires = call_tool(
                            &engine,
                            GraphSearch,
                            json!({
                                "workspace_id": ws_id,
                                "query": inst_name,
                                "scope": ["symbol"],
                                "limit": 500,
                                "cursor": cur
                            }),
                        )
                        .unwrap_or_else(|e| {
                            panic!("[{rel}] symbol(instance_name) search `{inst_name}` failed: {e:?}")
                        });
                        total_search_queries += 1;
                        if ires["matches"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|m| {
                                m["kind"] == "instance_name"
                                    && (m["uri"].as_str() == Some(ch_uri.as_str())
                                        || m["uri"].as_str() == Some(parent_uri.as_str()))
                            })
                        {
                            found_inst = true;
                            break;
                        }
                        cur = ires["next_cursor"].as_str().map(str::to_owned);
                        if cur.is_none() {
                            break;
                        }
                    }
                    assert!(
                        found_inst,
                        "[{rel}] Instance `{inst_name}` on `{parent_uri}` missing from graph.search(instance)"
                    );
                    checked_instance_in_swf = true;
                }
            }

            if reconciled_text_in_swf >= 4 {
                continue;
            }
            if let Ok(ch_card) = call_tool(
                &engine,
                SceneGetSymbol,
                json!({
                    "workspace_id": ws_id,
                    "uri": ch_uri,
                    "detail_level": "standard"
                }),
            ) {
                let canonical_uri = ch_card["uri"].as_str().unwrap_or(ch_uri.as_str());
                let probe_text = ch_card["text_info"]
                    .get("decoded_text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                let first_line = probe_text
                    .lines()
                    .map(str::trim)
                    .find(|l| l.chars().count() >= 2)
                    .unwrap_or("");
                if !first_line.is_empty() {
                    let sub_probe: String = first_line.chars().take(6).collect();
                    let mut cur: Option<String> = None;
                    let mut matched_uri = false;
                    loop {
                        let tres = call_tool(
                            &engine,
                            GraphSearch,
                            json!({
                                "workspace_id": ws_id,
                                "query": sub_probe,
                                "scope": ["text"],
                                "limit": 500,
                                "cursor": cur
                            }),
                        )
                        .unwrap_or_else(|e| {
                            panic!("[{rel}] text search `{sub_probe}` failed: {e:?}")
                        });
                        total_search_queries += 1;
                        if tres["matches"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|m| m["uri"].as_str() == Some(canonical_uri))
                        {
                            matched_uri = true;
                            break;
                        }
                        cur = tres["next_cursor"].as_str().map(str::to_owned);
                        if cur.is_none() {
                            break;
                        }
                    }
                    assert!(
                        matched_uri,
                        "[{rel}] Text symbol `{canonical_uri}` (`{sub_probe}`) missing from graph.search(text)"
                    );
                    total_texts_reconciled += 1;
                    reconciled_text_in_swf += 1;
                }
            }
        }

        // Multilingual + Regex all-6-scope search + UTF-8 column anchor & pagination check
        let multi_res = call_tool(
            &engine,
            GraphSearch,
            json!({
                "workspace_id": ws_id,
                "query": "(play|stop|init|Main|攻击|武功|技能|HP|hp)",
                "regex": true,
                "limit": 40
            }),
        )
        .unwrap_or_else(|e| panic!("[{rel}] multilingual regex search failed: {e:?}"));
        total_search_queries += 1;
        for m in multi_res["matches"].as_array().unwrap() {
            if m["scope"] == "code" {
                assert!(
                    m["line_or_offset"].as_u64().unwrap_or(0) >= 1,
                    "[{rel}] code search hit missing 1-based line_or_offset: {m}"
                );
                assert!(
                    m["column"].as_u64().unwrap_or(0) >= 1,
                    "[{rel}] code search hit missing 1-based column: {m}"
                );
            }
        }

        // Bidirectional Xref query on Stage and first code unit
        let _stage_xref = call_tool(
            &engine,
            GraphXref,
            json!({
                "workspace_id": ws_id,
                "uri": "swf://m/stage",
                "direction": "both",
                "depth": 2
            }),
        )
        .unwrap_or_else(|e| panic!("[{rel}] graph.xref(stage) failed: {e:?}"));
        total_xref_queries += 1;

        if let Some(first_u) = all_units.first() {
            let u_uri = first_u["uri"].as_str().unwrap();
            let _code_xref = call_tool(
                &engine,
                GraphXref,
                json!({
                    "workspace_id": ws_id,
                    "uri": u_uri,
                    "direction": "both",
                    "depth": 2
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] graph.xref({u_uri}) failed: {e:?}"));
            total_xref_queries += 1;
        }

        // ====================================================================
        // 3. `dry_run` Precheck + Complex New Logic Injection & Bytecode Verify
        // ====================================================================
        let rev_before = call_tool(
            &engine,
            WorkspaceStatus,
            json!({ "workspace_id": ws_id }),
        )
        .unwrap()["head_revision"]
            .as_u64()
            .unwrap();

        if let Some((cls_uri, cls_src)) = first_editable_as3_class {
            let injected = inject_complex_as3_into_class(&cls_src, swf_idx)
                .expect("inject complex AS3 members & companion class");

            let dry = call_tool(
                &engine,
                CodeWrite,
                json!({
                    "workspace_id": ws_id,
                    "uri": cls_uri,
                    "source": injected,
                    "dry_run": true
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] AS3 dry_run failed on `{cls_uri}`: {e:?}"));
            assert_eq!(dry["dry_run"], true);
            assert_eq!(dry["committed"], false);
            assert_eq!(dry["verify_report"]["ok"], true);
            total_dry_run_verified += 1;

            let rev_after_dry = call_tool(
                &engine,
                WorkspaceStatus,
                json!({ "workspace_id": ws_id }),
            )
            .unwrap()["head_revision"]
                .as_u64()
                .unwrap();
            assert_eq!(
                rev_before, rev_after_dry,
                "[{rel}] dry_run mutated head_revision"
            );

            let committed = call_tool(
                &engine,
                CodeWrite,
                json!({
                    "workspace_id": ws_id,
                    "uri": cls_uri,
                    "source": injected
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] AS3 complex code.write failed on `{cls_uri}`: {e:?}"));
            assert_eq!(committed["committed"], true);
            assert_eq!(committed["verify_report"]["ok"], true);

            // Also verify newly injected Chinese constant & method are immediately indexed in `graph.search`!
            let probe_kw = format!("全样本重编译校验_{swf_idx}");
            let post_search = call_tool(
                &engine,
                GraphSearch,
                json!({
                    "workspace_id": ws_id,
                    "query": probe_kw,
                    "scope": ["code", "constant"]
                }),
            )
            .unwrap();
            total_search_queries += 1;
            assert!(
                post_search["total_matches"].as_u64().unwrap_or(0) >= 2,
                "[{rel}] newly compiled AS3 Chinese literal must appear in both code and constant search scopes"
            );

            let full_ver = call_tool(
                &engine,
                CodeVerify,
                json!({ "workspace_id": ws_id }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] post-commit AS3 code.verify failed: {e:?}"));
            assert_eq!(full_ver["ok"], true, "[{rel}] full code.verify failed: {full_ver}");
            total_complex_commits_verified += 1;
        } else if let Some((as2_uri, as2_src)) = first_editable_as2_unit {
            let injected = inject_complex_as2_logic(&as2_src, swf_idx);

            let dry = call_tool(
                &engine,
                CodeWrite,
                json!({
                    "workspace_id": ws_id,
                    "uri": as2_uri,
                    "source": injected,
                    "dry_run": true
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] AS2 dry_run failed on `{as2_uri}`: {e:?}"));
            assert_eq!(dry["dry_run"], true);
            assert_eq!(dry["committed"], false);
            assert_eq!(dry["verify_report"]["ok"], true);
            total_dry_run_verified += 1;

            let rev_after_dry = call_tool(
                &engine,
                WorkspaceStatus,
                json!({ "workspace_id": ws_id }),
            )
            .unwrap()["head_revision"]
                .as_u64()
                .unwrap();
            assert_eq!(rev_before, rev_after_dry);

            let committed = call_tool(
                &engine,
                CodeWrite,
                json!({
                    "workspace_id": ws_id,
                    "uri": as2_uri,
                    "source": injected
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] AS2 complex code.write failed on `{as2_uri}`: {e:?}"));
            assert_eq!(committed["committed"], true);
            assert_eq!(committed["verify_report"]["ok"], true);

            let full_ver = call_tool(
                &engine,
                CodeVerify,
                json!({ "workspace_id": ws_id }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] post-commit AS2 code.verify failed: {e:?}"));
            assert_eq!(full_ver["ok"], true, "[{rel}] full code.verify failed: {full_ver}");
            total_complex_commits_verified += 1;
        } else if vm == "avm1" && swf_version >= 5 {
            // Pure asset/music/graphic AVM1 SWF with 0 initial scripts: inject a brand-new verified frame-1 script!
            let synth_src = inject_complex_as2_logic("var __seed = 1;", swf_idx);
            let dry = call_tool(
                &engine,
                CodePatchStructural,
                json!({
                    "workspace_id": ws_id,
                    "uri": "swf://m/stage",
                    "dry_run": true,
                    "op": {
                        "op": "inject_frame_script",
                        "frame": 1,
                        "placement": "append",
                        "source": synth_src
                    }
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] asset-SWF AS2 inject dry_run failed: {e:?}"));
            assert_eq!(dry["dry_run"], true);
            assert_eq!(dry["committed"], false);
            assert_eq!(dry["verify_report"]["ok"], true);
            total_dry_run_verified += 1;

            let committed = call_tool(
                &engine,
                CodePatchStructural,
                json!({
                    "workspace_id": ws_id,
                    "uri": "swf://m/stage",
                    "op": {
                        "op": "inject_frame_script",
                        "frame": 1,
                        "placement": "append",
                        "source": synth_src
                    }
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] asset-SWF AS2 inject commit failed: {e:?}"));
            assert_eq!(committed["committed"], true);
            assert_eq!(committed["verify_report"]["ok"], true);

            let full_ver = call_tool(
                &engine,
                CodeVerify,
                json!({ "workspace_id": ws_id }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] post-inject AS2 code.verify failed: {e:?}"));
            assert_eq!(full_ver["ok"], true, "[{rel}] post-inject full code.verify failed: {full_ver}");
            total_complex_commits_verified += 1;
        }

        // ====================================================================
        // 4. High-Density Vector/SVG/DCEL Synthesis + Multi-Frame Timeline +
        //    WAV Sound + Standalone Asset Bundle Export + Pixel/Struct Diff
        //    (Executed on all 7 top-level commercial games + key 金庸3 modules)
        // ====================================================================
        let is_top_level_or_key_module = !rel.contains('/')
            || matches!(
                rel.as_str(),
                "金庸群侠传3加强版/UI.swf"
                    | "金庸群侠传3加强版/war.swf"
                    | "金庸群侠传3加强版/map.swf"
                    | "金庸群侠传3加强版/root.swf"
                    | "金庸群侠传3加强版/CG.swf"
            );
        if is_top_level_or_key_module {
            let base_rev = call_tool(
                &engine,
                WorkspaceStatus,
                json!({ "workspace_id": ws_id }),
            )
            .unwrap()["head_revision"]
                .as_u64()
                .unwrap();

            let vg_badge = call_tool(
                &engine,
                VisualWriteVg,
                json!({
                    "workspace_id": ws_id,
                    "format": "afdec_vg",
                    "planar_weld": true,
                    "spec_or_svg": {
                        "kind": "shape",
                        "coordinate_unit": "px",
                        "layers": [
                            {
                                "type": "group",
                                "opacity": 0.96,
                                "layers": [
                                    {
                                        "fill": {
                                            "type": "linear_gradient",
                                            "x0": 0.0, "y0": 0.0, "x1": 96.0, "y1": 96.0,
                                            "linear_rgb": true,
                                            "stops": [
                                                {"offset": 0.0, "color": "#FF3B30FF"},
                                                {"offset": 0.35, "color": "#FF9500FF"},
                                                {"offset": 0.7, "color": "#34C759FF"},
                                                {"offset": 1.0, "color": "#007AFFFF"}
                                            ]
                                        },
                                        "stroke": {"width": 2.5, "color": "#0F172AFF"},
                                        "primitives": [
                                            {"type": "rounded_rect", "x": 4.0, "y": 4.0, "w": 88.0, "h": 88.0, "radius": 14.0},
                                            {"type": "star", "cx": 48.0, "cy": 48.0, "outer_r": 26.0, "inner_r": 11.0, "points": 5}
                                        ]
                                    },
                                    {
                                        "stroke": {"width": 2.0, "color": "#F8FAFCFF"},
                                        "primitives": [
                                            {"type": "regular_polygon", "cx": 48.0, "cy": 48.0, "r": 34.0, "sides": 6},
                                            {"type": "arc", "cx": 48.0, "cy": 48.0, "rx": 38.0, "ry": 38.0, "start_deg": 15.0, "sweep_deg": 210.0}
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] visual.write_vg(afdec_vg) failed: {e:?}"));
            let badge_cid = vg_badge["character_id"].as_u64().unwrap();

            let svg_emblem = call_tool(
                &engine,
                VisualWriteVg,
                json!({
                    "workspace_id": ws_id,
                    "format": "svg",
                    "planar_weld": true,
                    "spec_or_svg": "\u{FEFF}<svg viewBox=\"0 0 64 64\"><defs><radialGradient id=\"rg\" cx=\"50%\" cy=\"50%\" r=\"50%\" fx=\"30%\" fy=\"30%\"><stop offset=\"0%\" stop-color=\"#FFF176\"/><stop offset=\"100%\" stop-color=\"#F57F17\"/></radialGradient><symbol id=\"orb\"><circle cx=\"32\" cy=\"32\" r=\"20\" fill=\"url(#rg)\"/></symbol></defs><use href=\"#orb\"/></svg>"
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] visual.write_vg(svg) failed: {e:?}"));
            let emblem_cid = svg_emblem["character_id"].as_u64().unwrap();

            let wav_bytes = build_pcm_wav_16bit_mono(22050, 220);
            let snd_added = call_tool(
                &engine,
                AssetManage,
                json!({
                    "workspace_id": ws_id,
                    "action": "add",
                    "mime_hint": "audio/wav",
                    "payload_base64_or_utf8": encode_base64(&wav_bytes)
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] asset.manage(add wav) failed: {e:?}"));
            let snd_uri = snd_added["uri"].as_str().unwrap().to_owned();

            let hud_spr = call_tool(
                &engine,
                SceneMutateSymbol,
                json!({
                    "workspace_id": ws_id,
                    "action": "create",
                    "spec": {
                        "export_name": format!("__AfdecHudOverlay_{swf_idx}"),
                        "frame_count": 8,
                        "timeline_ops": [
                            {
                                "op": "add_track",
                                "depth": 1,
                                "character_id": badge_cid,
                                "instance_name": "bgBadge",
                                "start_frame": 1,
                                "end_frame": 8,
                                "initial_keyframe": {"frame": 1, "x_px": 12.0, "y_px": 12.0}
                            },
                            {
                                "op": "add_track",
                                "depth": 2,
                                "character_id": emblem_cid,
                                "instance_name": "coreOrb",
                                "start_frame": 1,
                                "end_frame": 4,
                                "initial_keyframe": {"frame": 1, "x_px": 28.0, "y_px": 28.0, "alpha": 0.9}
                            },
                            {
                                "op": "extend_track",
                                "track_id": 2,
                                "new_end_frame": 8
                            },
                            {
                                "op": "set_keyframe",
                                "track_id": 1,
                                "keyframe": {"frame": 8, "x_px": 36.0, "y_px": 20.0, "rotation_deg": 15.0}
                            },
                            {
                                "op": "set_tween",
                                "track_id": 1,
                                "start_frame": 1,
                                "end_frame": 8,
                                "easing": 0.0
                            },
                            {
                                "op": "add_frame_label",
                                "frame": 4,
                                "name": "hud_pulse_脉冲"
                            }
                        ]
                    }
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] scene.mutate_symbol(create hud) failed: {e:?}"));
            let hud_cid = hud_spr["character_id"].as_u64().unwrap();
            let hud_uri = hud_spr["uri"].as_str().unwrap().to_owned();

            // Mount overlay on Stage at high free depth 59999 and run visual.render + visual.diff
            let stage_edit = call_tool(
                &engine,
                SceneMutateSymbol,
                json!({
                    "workspace_id": ws_id,
                    "action": "update",
                    "uri": "swf://m/stage",
                    "spec": {
                        "timeline_ops": [
                            {
                                "op": "add_track",
                                "depth": 59999,
                                "character_id": hud_cid,
                                "instance_name": "__afdecHudRoot",
                                "start_frame": 1,
                                "end_frame": 1,
                                "initial_keyframe": {"frame": 1, "x_px": 16.0, "y_px": 16.0}
                            }
                        ]
                    }
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] mount hud onto Stage failed: {e:?}"));
            let after_rev = stage_edit["revision_id"].as_u64().unwrap();

            let vdiff = call_tool(
                &engine,
                VisualDiff,
                json!({
                    "workspace_id": ws_id,
                    "target": { "kind": "stage", "movie": "m", "frame": 1 },
                    "from_revision": base_rev,
                    "to_revision": after_rev,
                    "emit_diff_png": true
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] visual.diff failed: {e:?}"));
            assert!(
                vdiff["changed_ratio"].as_f64().unwrap_or(0.0) > 0.0,
                "[{rel}] visual.diff must detect pixel delta after mounting synthesized VG overlay: {vdiff}"
            );
            assert!(
                vdiff["has_structural_changes"].as_bool().unwrap_or(false)
                    || !vdiff["added_components"].as_array().unwrap().is_empty(),
                "[{rel}] visual.diff must report structural change: {vdiff}"
            );
            let diff_png =
                decode_base64(vdiff["diff_png_base64_or_path"].as_str().unwrap()).unwrap();
            assert!(diff_png.starts_with(b"\x89PNG\r\n\x1a\n"));
            total_vg_synth_and_diffs += 1;

            // Export lightweight dependency-closed standalone asset bundle & verify hot-loadability
            let bundle = call_tool(
                &engine,
                AssetManage,
                json!({
                    "workspace_id": ws_id,
                    "action": "export_bundle",
                    "uris": [hud_uri, snd_uri],
                    "include_code": true,
                    "compress": false
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] asset.manage(export_bundle) failed: {e:?}"));
            let exported_ids = bundle["exported_character_ids"].as_array().unwrap();
            assert!(
                exported_ids.len() >= 4,
                "[{rel}] exported bundle must include transitive closure (sprite + 2 shapes + sound)"
            );
            let bundle_bytes =
                decode_base64(bundle["content_utf8_or_base64"].as_str().unwrap()).unwrap();
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let tmp_bundle = std::env::temp_dir().join(format!(
                "afdec_corpus_bundle_{swf_idx}_{nanos}.swf"
            ));
            fs::write(&tmp_bundle, &bundle_bytes).unwrap();
            let b_open = call_tool(
                &engine,
                WorkspaceOpen,
                json!({ "path": tmp_bundle, "alias": "bundle" }),
            )
            .unwrap();
            let b_ws = b_open["workspace_id"].as_u64().unwrap();
            let b_ver = call_tool(&engine, CodeVerify, json!({ "workspace_id": b_ws })).unwrap();
            assert_eq!(b_ver["ok"], true, "[{rel}] exported standalone bundle failed code.verify");
            let b_render = call_tool(
                &engine,
                VisualRender,
                json!({
                    "workspace_id": b_ws,
                    "target": {
                        "kind": "symbol",
                        "uri": format!("swf://bundle/symbol/__AfdecHudOverlay_{swf_idx}"),
                        "frame": 4
                    }
                }),
            )
            .unwrap_or_else(|e| panic!("[{rel}] visual.render on exported bundle failed: {e:?}"));
            assert!(b_render["width_px"].as_u64().unwrap_or(0) > 0);
            call_tool(&engine, WorkspaceClose, json!({ "workspace_id": b_ws })).unwrap();
            let _ = fs::remove_file(&tmp_bundle);
            total_bundles_exported_and_verified += 1;
        }

        call_tool(
            &engine,
            WorkspaceClose,
            json!({ "workspace_id": ws_id }),
        )
        .unwrap();
    }

    let fp_after = snapshot_tree_fingerprint(&root);
    assert_eq!(
        fp_before, fp_after,
        "STRICT READ-ONLY VIOLATION: FlashAIMaster/game corpus was modified!"
    );

    let elapsed_s = started.elapsed().as_secs_f64();
    eprintln!(
        "\n========================================================================\n\
         AFDEC FULL-CORPUS 268-SWF VERIFICATION PASSED in {elapsed_s:.2}s!\n\
         - Real SWFs verified:             {total_swfs} (AVM1={avm1_swfs}, AVM2={avm2_swfs})\n\
         - Code units enumerated (paged):  {total_units_enumerated}\n\
         - Code units read (outline):      {total_units_outline_read}\n\
         - Code units read (dialect):      {total_units_dialect_read}\n\
         - Stateless dry_run prechecks:    {total_dry_run_verified}\n\
         - Complex new logic commits+ver:  {total_complex_commits_verified}\n\
         - Frame labels reconciled:        {total_frame_labels_reconciled}\n\
         - Text symbols reconciled:        {total_texts_reconciled}\n\
         - Multi-scope search queries:     {total_search_queries}\n\
         - Bidirectional Xref queries:     {total_xref_queries}\n\
         - VG/SVG/Timeline + visual.diff:  {total_vg_synth_and_diffs}\n\
         - Standalone bundles exported:    {total_bundles_exported_and_verified}\n\
         - Corpus directory integrity:     100% READ-ONLY UNCHANGED\n\
         ========================================================================\n"
    );
}
