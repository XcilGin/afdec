//! Unit & contract tests for `crates/afdec-proto`:
//! - Exact 24 orthogonal tools, dotted <-> underscore bidirectional mapping, and valid MCP JSON Schemas
//! - Token-budget `DetailLevel` (`Summary` < `Standard` <= `Full`) pruning
//! - Opaque cursor pagination & scope validation
//! - All 13 `-32001`..`-32099` structured error payloads
//! - RFC 4648 Base64 & bounded zero-ReDoS `TextMatcher`.

use afdec_core::{AfdecErrorCode, AfdecUri, CharacterId, MovieId, SymbolUri, VerifyReport};
use afdec_proto::{
    all_mcp_tool_descriptors, decode_base64, decode_cursor, encode_base64, encode_cursor,
    paginate_items, DetailLevel, DetailProjectable, ProtoChildInstanceSummary, ProtoErrorData,
    ProtoSymbolBindings, ProtoXrefEdgeKind, ProtoXrefPeerSummary, ProtoXrefSummary, RpcErrorObject,
    RpcId, SceneGetSymbolResult, TextMatcher, ToolId, DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT,
};
use std::collections::BTreeSet;

#[test]
fn all_28_tools_bidirectional_names_and_valid_mcp_json_schemas() {
    assert_eq!(ToolId::COUNT, 28);
    let descriptors = all_mcp_tool_descriptors();
    assert_eq!(descriptors.len(), 28);

    let mut seen_rpc = BTreeSet::new();
    let mut seen_mcp = BTreeSet::new();
    for (&tool, desc) in ToolId::ALL.iter().zip(descriptors.iter()) {
        let rpc = tool.rpc_method();
        let mcp = tool.mcp_name();
        assert_eq!(rpc.replace('.', "_"), mcp, "dot->underscore mismatch for {rpc}");
        assert_eq!(desc.name, mcp);
        assert!(!desc.description.is_empty());
        assert!(seen_rpc.insert(rpc), "duplicate rpc method {rpc}");
        assert!(seen_mcp.insert(mcp), "duplicate mcp tool {mcp}");
        assert_eq!(ToolId::from_rpc_method(rpc), Some(tool));
        assert_eq!(ToolId::from_mcp_name(mcp), Some(tool));
        assert_eq!(ToolId::from_any_name(rpc), Some(tool));
        assert_eq!(ToolId::from_any_name(mcp), Some(tool));

        // Strict MCP schema gate: root must be `type: "object"` with a `properties` map,
        // zero `$schema`/`definitions`/`$ref`, and zero Draft-07 boolean subschemas (`true`/`false`).
        let schema = &desc.input_schema;
        assert_eq!(
            schema.get("type").and_then(|v| v.as_str()),
            Some("object"),
            "tool {mcp} inputSchema must have type=object: {schema}"
        );
        assert!(
            schema.get("properties").and_then(|v| v.as_object()).is_some(),
            "tool {mcp} inputSchema must have properties object: {schema}"
        );
        assert!(schema.get("$schema").is_none(), "tool {mcp} must strip $schema");
        assert!(
            schema.get("definitions").is_none() && schema.get("$defs").is_none(),
            "tool {mcp} must inline all definitions"
        );
        assert_strict_mcp_schema_tree(schema, mcp);

        let out_schema = tool.output_json_schema();
        assert_eq!(
            out_schema.get("type").and_then(|v| v.as_str()),
            Some("object"),
            "tool {mcp} outputSchema must have type=object"
        );
        assert_strict_mcp_schema_tree(&out_schema, mcp);
    }
}

fn assert_strict_mcp_schema_tree(node: &serde_json::Value, tool_name: &str) {
    match node {
        serde_json::Value::Bool(b) => {
            panic!("tool `{tool_name}` contains raw boolean subschema `{b}` (incompatible with strict MCP validators)");
        }
        serde_json::Value::Object(map) => {
            assert!(
                !map.contains_key("$ref"),
                "tool `{tool_name}` contains unresolved $ref: {node}"
            );
            for (k, v) in map {
                match k.as_str() {
                    "properties" | "patternProperties" => {
                        if let Some(pm) = v.as_object() {
                            for pv in pm.values() {
                                assert_strict_mcp_schema_tree(pv, tool_name);
                            }
                        }
                    }
                    "items" | "contains" | "not" | "if" | "then" | "else" => {
                        assert_strict_mcp_schema_tree(v, tool_name);
                    }
                    "allOf" | "anyOf" | "oneOf" => {
                        if let Some(arr) = v.as_array() {
                            for item in arr {
                                assert_strict_mcp_schema_tree(item, tool_name);
                            }
                        }
                    }
                    "additionalProperties" | "additionalItems" if !v.is_boolean() => {
                        assert_strict_mcp_schema_tree(v, tool_name);
                    }
                    _ => {}
                }
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                assert_strict_mcp_schema_tree(item, tool_name);
            }
        }
        _ => {}
    }
}

#[test]
fn jsonrpc_incoming_distinguishes_omitted_id_notification_from_explicit_null_id_request() {
    let notif: afdec_proto::JsonRpcIncoming =
        serde_json::from_str(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .expect("parse notification");
    assert_eq!(notif.id, None);

    let null_req: afdec_proto::JsonRpcIncoming =
        serde_json::from_str(r#"{"jsonrpc":"2.0","id":null,"method":"ping"}"#)
            .expect("parse null-id request");
    assert_eq!(null_req.id, Some(RpcId::Null));

    let num_req: afdec_proto::JsonRpcIncoming =
        serde_json::from_str(r#"{"jsonrpc":"2.0","id":42,"method":"ping"}"#)
            .expect("parse num-id request");
    assert_eq!(num_req.id, Some(RpcId::Number(42)));

    let str_req: afdec_proto::JsonRpcIncoming =
        serde_json::from_str(r#"{"jsonrpc":"2.0","id":"req-1","method":"ping"}"#)
            .expect("parse str-id request");
    assert_eq!(str_req.id, Some(RpcId::String("req-1".to_owned())));
}

#[test]
fn opaque_cursor_pagination_and_limits() {
    let items: Vec<u32> = (0..250).collect();
    let p1 = paginate_items(items.clone(), None, None, "test_scope").expect("page 1");
    assert_eq!(p1.items.len(), DEFAULT_PAGE_LIMIT);
    assert_eq!(p1.total_count, 250);
    let c1 = p1.next_cursor.expect("page 1 must have next_cursor");
    assert_eq!(decode_cursor(&c1, "test_scope").unwrap(), 50);

    // Scope mismatch must fail cleanly with -32602
    let mismatch = decode_cursor(&c1, "other_scope").expect_err("scope mismatch must error");
    assert_eq!(mismatch.code, -32602);

    // Requesting limit > MAX_PAGE_LIMIT clamps to 200
    let p2 = paginate_items(items, Some(&c1), Some(999), "test_scope").expect("page 2");
    assert_eq!(p2.items.len(), MAX_PAGE_LIMIT);
    assert_eq!(p2.items[0], 50);
    assert_eq!(p2.items[199], 249);
    assert!(p2.next_cursor.is_none());

    // Direct encode/decode roundtrip
    let cur = encode_cursor(123, "units");
    assert_eq!(decode_cursor(&cur, "units").unwrap(), 123);
}

#[test]
fn detail_level_projection_prunes_monotonically() {
    let mut children = Vec::new();
    for i in 1..=100u16 {
        children.push(ProtoChildInstanceSummary {
            depth: i,
            character_id: CharacterId(i),
            child_uri: SymbolUri::from_id("main", CharacterId(i)),
            child_kind: Some("shape".to_owned()),
            instance_name: Some(format!("child_{i}")),
            start_frame: 1,
            end_frame: 10,
            keyframe_count: 2,
            clip_depth: None,
            button_states: Vec::new(),
            initial_matrix: None,
            motion_summaries: Vec::new(),
        });
    }
    let mut incoming = Vec::new();
    for i in 0..40 {
        incoming.push(ProtoXrefPeerSummary {
            peer: format!("swf://main/symbol/{i}"),
            kind: ProtoXrefEdgeKind::Instantiates,
            location_hint: None,
        });
    }
    let base = SceneGetSymbolResult {
        detail_level: DetailLevel::Full,
        uri: SymbolUri::from_id("main", CharacterId(999)),
        movie_id: MovieId(0),
        character_id: CharacterId(999),
        kind: "sprite".to_owned(),
        content_hash: "a".repeat(64),
        bounds_px: None,
        bounds_twips: None,
        scaling_grid_px: None,
        bindings: ProtoSymbolBindings::default(),
        children_count: children.len(),
        children,
        text_info: None,
        attached_code_count: 0,
        attached_code: Vec::new(),
        xref_summary: ProtoXrefSummary {
            incoming_count: incoming.len(),
            outgoing_count: 0,
            incoming,
            outgoing: Vec::new(),
        },
    };

    let mut summary = base.clone();
    summary.project_detail(DetailLevel::Summary);
    let mut standard = base.clone();
    standard.project_detail(DetailLevel::Standard);
    let mut full = base;
    full.project_detail(DetailLevel::Full);

    assert_eq!(summary.children.len(), 0);
    assert_eq!(summary.children_count, 100);
    assert_eq!(standard.children.len(), 100);
    assert_eq!(full.children.len(), 100);

    let len_sum = serde_json::to_string(&summary).unwrap().len();
    let len_std = serde_json::to_string(&standard).unwrap().len();
    let len_full = serde_json::to_string(&full).unwrap().len();
    assert!(len_sum < len_std && len_std < len_full);
}

#[test]
fn all_13_domain_error_codes_serialize_with_spec_data_fields() {
    let cases = vec![
        (
            AfdecErrorCode::ContainerCorrupt,
            ProtoErrorData::ContainerCorrupt {
                path: Some("a.swf".into()),
                byte_offset: Some(12),
                detail: "bad magic".into(),
            },
        ),
        (
            AfdecErrorCode::WorkspaceNotFound,
            ProtoErrorData::WorkspaceNotFound {
                workspace_id: Some(7),
            },
        ),
        (
            AfdecErrorCode::UriNotFound,
            ProtoErrorData::UriNotFound {
                uri: "swf://main/symbol/99".into(),
                suggestions: vec!["swf://main/symbol/1".into()],
            },
        ),
        (
            AfdecErrorCode::OptimisticLockMismatch,
            ProtoErrorData::OptimisticLockMismatch {
                uri: "swf://main/as3/A".into(),
                expected_hash: "aaa".into(),
                actual_hash: "bbb".into(),
            },
        ),
        (
            AfdecErrorCode::AmbiguousUri,
            ProtoErrorData::AmbiguousUri {
                query: "Panel".into(),
                candidates: vec!["swf://main/symbol/1".into(), "swf://main/symbol/2".into()],
            },
        ),
        (
            AfdecErrorCode::DialectSyntaxError,
            ProtoErrorData::DialectSyntaxError {
                uri: Some("swf://main/as3/A".into()),
                line: 3,
                column: 5,
                expected: Some(";".into()),
                found: Some("}".into()),
                snippet: None,
                message: "unexpected token".into(),
            },
        ),
        (
            AfdecErrorCode::SymbolResolutionError,
            ProtoErrorData::SymbolResolutionError {
                uri: Some("swf://main/as3/A".into()),
                line: 9,
                symbol: "Foo".into(),
                candidate_namespaces: vec!["game".into()],
                message: "unresolved".into(),
            },
        ),
        (
            AfdecErrorCode::TxStateConflict,
            ProtoErrorData::TxStateConflict {
                current_state: "committed".into(),
                requested_action: "commit".into(),
                detail: "no active tx".into(),
            },
        ),
        (
            AfdecErrorCode::VerificationFailed,
            ProtoErrorData::VerificationFailed {
                verify_report: VerifyReport::from_diagnostics(1, 1, Vec::new()),
            },
        ),
        (
            AfdecErrorCode::TopologyInvariantViolation,
            ProtoErrorData::TopologyInvariantViolation {
                cycle_or_conflict_ids: vec![1, 2],
                detail: "cycle".into(),
            },
        ),
        (
            AfdecErrorCode::VisualGeometryError,
            ProtoErrorData::VisualGeometryError {
                uri: Some(AfdecUri::stage("main").to_string()),
                primitive_index: Some(0),
                detail: "bad svg".into(),
            },
        ),
        (
            AfdecErrorCode::RenderFailed,
            ProtoErrorData::RenderFailed {
                target: "stage".into(),
                reason: "exceeds 4096".into(),
            },
        ),
        (
            AfdecErrorCode::Cancelled,
            ProtoErrorData::Cancelled {
                request_id: RpcId::Number(42),
            },
        ),
    ];

    assert_eq!(cases.len(), 13);
    for (expected_code, payload) in cases {
        let obj = RpcErrorObject::from_proto(expected_code.name(), payload);
        assert_eq!(obj.code, expected_code.code());
        assert_eq!(obj.afdec_code(), Some(expected_code));
        assert!(obj.data.is_some());
    }
}

#[test]
fn base64_and_bounded_regex_matcher_work() {
    for len in [0usize, 1, 2, 3, 4, 17, 255] {
        let data: Vec<u8> = (0..len).map(|i| (i * 37 % 256) as u8).collect();
        let encoded = encode_base64(&data);
        let decoded = decode_base64(&encoded).expect("decode base64");
        assert_eq!(decoded, data);
    }

    let lit = TextMatcher::new("Hero", false).unwrap();
    assert_eq!(lit.match_score("hero"), Some(100));
    assert_eq!(lit.match_score("HeroPanel"), Some(88));
    assert_eq!(lit.match_score("my_hero_mc"), Some(86));
    assert_eq!(lit.match_score("superheroic"), Some(65));
    assert_eq!(lit.match_score("enemy"), None);

    let cn = TextMatcher::new("独孤九剑", false).unwrap();
    let span = cn.find_match("武功：独孤九剑·破剑式").expect("unicode match");
    assert_eq!(&"武功：独孤九剑·破剑式"[span.byte_start..span.byte_end], "独孤九剑");

    let re = TextMatcher::new(r"^game\.(Hero|Boss)\d+$", true).unwrap();
    assert!(re.match_score("game.Hero42").is_some());
    assert!(re.match_score("game.Boss7").is_some());
    assert!(re.match_score("ui.Hero42").is_none());

    // Guard against pathological ReDoS patterns (linear NFA time)
    let evil = TextMatcher::new("a+a+a+a+b", true).unwrap();
    assert!(evil.match_score(&"a".repeat(64)).is_none());
}
