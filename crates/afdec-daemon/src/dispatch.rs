//! Complete 28-tool protocol dispatcher & MCP resource handler bridging `afdec-proto`
//! strongly-typed contracts to the synchronous `afdec-engine` kernel with multi-client MVCC
//! `ClientScopeId` & `TxId` snapshot isolation (`P0`–`P2`).

use afdec_engine::afdec_author::{
    combine_multi_swf, prepare_host_swf, AssetBundleExportOptions, AuthorCompression, AuthorVmKind,
    CombineSwfItem, HostCombineSwfRequest, HostExportBundleRequest, HostPrepareSwfRequest,
    HostStartupPatch, MovieBuildSpec, PatchCompileRequest, PatchSourceFile, RecipeApplyOptions,
    RecipeMetadata, RecipeParamValue, SemanticPatchRecipe,
};
use afdec_engine::afdec_core::{
    AfdecUri, AssetUriKind, ClientScopeId, CodeTarget, CodeUri, Diagnostic, EntityTarget, RectPx,
    RevisionId, Rgb, SymbolSelector, SymbolTarget, SymbolUri, TxId, WorkspaceId,
};
use afdec_engine::afdec_graph::{
    AttachedCodeRole, BlockRangeSelector, BlockReplacementPayload, ConstantSelector, ConstantValue,
    CrossSwfRiskKind, FrameInjectPlacement, GraphSearchOptions, GraphSearchScope,
    ImpactAnalysisReport, ImpactQuery, ImpactRole, MethodWrapMode, StructuralPatchOp, SymbolKind,
    TrackKeyframe, VgFormat, VmKind, WorkspaceGraph, XrefDirection, XrefEdgeKind,
};
use afdec_engine::afdec_render::{
    postprocess_single_render_png, ButtonStateKind, DebugOverlayOptions, MeasureBoundsRequest,
    OcclusionChangeKind, RenderRequest, RenderTarget, StructuredVisualDiffReport,
    VisualDiffOptions, VisualDiffRequest,
};
use afdec_engine::afdec_vg::VisualAssetSpec;
use afdec_engine::{
    sample_process_rss_bytes, ApplyBatchOptions, AssetManageOp, CancellationToken,
    CodeOutlineMember, CodeReadFormat, CodeUnitOutline, Engine, EngineError, GraphXrefRequest,
    MutationOp, MutationStepOutput, RetentionPolicy, SceneSymbolOp, SemanticDiff, SnapshotSelector,
    SymbolEditTarget, TimelineMutationOp, TxAction, TxContext, WorkspaceOpenRequest,
    WorkspaceSaveOptions, WorkspaceSaveRequest,
};
use afdec_proto::{
    decode_base64, encode_base64, paginate_items, ActiveTxSummary, AssetManageAction,
    AssetManageParams, AssetManageResult, AuthorCompilePatchSwfParams, AuthorCompilePatchSwfResult,
    BatchOp, CodeListUnitsParams, CodeListUnitsResult, CodePatchStructuralParams,
    CodePatchStructuralResult, CodeReadParams, CodeReadResult, CodeVerifyParams, CodeWriteMode,
    CodeWriteParams, CodeWriteResult, DetailLevel, DetailProjectable, GraphDiffRevisionsParams,
    GraphDiffRevisionsResult, GraphImpactParams, GraphImpactResult, GraphOverviewParams,
    GraphOverviewResult, GraphSearchParams, GraphSearchResult, GraphXrefParams, GraphXrefResult,
    HostCombineSwfParams, HostExportBundleParams, HostPrepareSwfParams, McpReadResourceParams,
    McpReadResourceResult, McpResource, McpResourceContents,
    McpResourceTemplate, OpenedMovieSummary, ProtoAppearanceChange, ProtoAssetSummary,
    ProtoAttachedCodeRef, ProtoBlockRangeSelector, ProtoBlockReplacementPayload, ProtoButtonState,
    ProtoChildBoxInfo, ProtoChildInstanceSummary, ProtoCodeOutline, ProtoCodeUnitItem,
    ProtoCodeView, ProtoComponentSummary, ProtoConstantSelector, ProtoConstantValue,
    ProtoCoupledBackgroundInfo, ProtoCrossSwfBreakageRisk, ProtoCrossSwfImpactSummary,
    ProtoCrossSwfLinkEdge, ProtoDebugOverlay, ProtoErrorData, ProtoExternalImportRef,
    ProtoFrameInjectPlacement, ProtoFrameLabel, ProtoFrameScript, ProtoGeometryChange,
    ProtoGridLayoutCoupling, ProtoImpactAssetRef, ProtoImpactCodeHit, ProtoImpactSymbolSlice,
    ProtoMemoryBreakdown, ProtoMethodWrapMode, ProtoMovieOverview, ProtoMultiFileLink,
    ProtoOcclusionChange, ProtoOutlineMember, ProtoPruneRevisionsResult, ProtoRecipeParamValue,
    ProtoRenderMemoryStats, ProtoRenderTarget, ProtoRetentionPolicy, ProtoSearchMatch,
    ProtoSearchScope, ProtoSemanticDiff, ProtoStructuralPatchOp, ProtoSymbolBindings,
    ProtoTextChange, ProtoTextSymbolSummary, ProtoTimelineMutationOp, ProtoTimelineTrack,
    ProtoTrackKeyframe, ProtoUriDiffSummary, ProtoUriFingerprint, ProtoVgFormat, ProtoVmKind,
    ProtoXrefDirection, ProtoXrefEdge, ProtoXrefEdgeKind, ProtoXrefPeerSummary, ProtoXrefSummary,
    RevisionHistoryEntry, RpcErrorObject, RpcId, SaveCompression, SavedFileEntry,
    SceneGetSymbolParams, SceneGetSymbolResult, SceneGetTimelineParams, SceneGetTimelineResult,
    SceneMutateSymbolParams, SceneMutateSymbolResult, SymbolMutateAction, SymbolMutationSpec,
    TextMatcher, ToolId, TxApplyBatchParams, TxApplyBatchResult, TxControlAction, TxControlParams,
    TxControlResultWire, TxRecipeAction, TxRecipeParams, TxRecipeResult, VisualDiffParams,
    VisualDiffResult, VisualMeasureBoundsParams, VisualMeasureBoundsResult, VisualReadVgParams,
    VisualReadVgResult, VisualRenderParams, VisualRenderResult, VisualWriteVgParams,
    VisualWriteVgResult, WorkspaceCloseParams, WorkspaceCloseResult, WorkspaceCreateParams,
    WorkspaceCreateResult, WorkspaceOpenMode, WorkspaceOpenParams, WorkspaceOpenResult,
    WorkspaceSaveParams, WorkspaceSaveResultWire, WorkspaceStatusParams, WorkspaceStatusResult,
};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

/// Result of dispatching one of the 28 Afdec tools.
#[derive(Debug, Clone)]
pub struct DispatchedToolOutput {
    pub json_result: Value,
    /// Present for `visual.render` and `visual.diff(emit_diff_png=true)` in MCP mode so `tools/call` emits a native `image/png` block.
    pub mcp_image_png_base64: Option<String>,
}

/// Progress reporter callback invoked during multi-step / long-running operations.
pub type ProgressReporter<'a> = &'a (dyn Fn(&str, u64, Option<u64>, &str) + Send + Sync);

#[inline]
fn make_tx_ctx(scope: ClientScopeId, tx_id: Option<TxId>, read_committed: bool) -> TxContext {
    TxContext {
        scope: Some(scope),
        tx_id,
        read_committed_only: read_committed,
        spawn_independent_tx: false,
    }
}

/// Dispatches any of the 28 orthogonal Afdec tools synchronously under [`ClientScopeId::DEFAULT`].
pub fn dispatch_tool(
    engine: &Engine,
    tool: ToolId,
    raw_params: Value,
    is_mcp: bool,
    req_id: &RpcId,
    cancel: &CancellationToken,
    progress: ProgressReporter<'_>,
) -> Result<DispatchedToolOutput, RpcErrorObject> {
    dispatch_tool_scoped(
        engine,
        ClientScopeId::DEFAULT,
        tool,
        raw_params,
        is_mcp,
        req_id,
        cancel,
        progress,
    )
}

/// Dispatches any of the 28 orthogonal Afdec tools synchronously under an isolated session `scope`,
/// isolating any unexpected internal panic at the request boundary into a structured `-32603` diagnostic.
pub fn dispatch_tool_scoped(
    engine: &Engine,
    scope: ClientScopeId,
    tool: ToolId,
    raw_params: Value,
    is_mcp: bool,
    req_id: &RpcId,
    cancel: &CancellationToken,
    progress: ProgressReporter<'_>,
) -> Result<DispatchedToolOutput, RpcErrorObject> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dispatch_tool_scoped_inner(engine, scope, tool, raw_params, is_mcp, req_id, cancel, progress)
    })) {
        Ok(res) => res,
        Err(payload) => Err(RpcErrorObject::internal_error(format!(
            "AFDEC_INTERNAL_PANIC in `{}`: {}",
            tool.rpc_method(),
            format_panic_payload(payload)
        ))),
    }
}

fn format_panic_payload(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unexpected internal panic".to_owned()
    }
}

fn dispatch_tool_scoped_inner(
    engine: &Engine,
    scope: ClientScopeId,
    tool: ToolId,
    raw_params: Value,
    is_mcp: bool,
    req_id: &RpcId,
    cancel: &CancellationToken,
    progress: ProgressReporter<'_>,
) -> Result<DispatchedToolOutput, RpcErrorObject> {
    if cancel.is_cancelled() {
        return Err(RpcErrorObject::cancelled(req_id.clone()));
    }
    let normalized = match raw_params {
        Value::Null => json!({}),
        other => other,
    };

    let out = match tool {
        ToolId::WorkspaceOpen => {
            let p: WorkspaceOpenParams = parse_params(normalized)?;
            handle_workspace_open(engine, p, req_id, cancel, progress)?
        }
        ToolId::WorkspaceCreate => {
            let p: WorkspaceCreateParams = parse_params(normalized)?;
            handle_workspace_create(engine, p, req_id)?
        }
        ToolId::WorkspaceStatus => {
            let p: WorkspaceStatusParams = parse_params(normalized)?;
            handle_workspace_status(engine, scope, p, req_id)?
        }
        ToolId::WorkspaceSave => {
            let p: WorkspaceSaveParams = parse_params(normalized)?;
            handle_workspace_save(engine, scope, p, req_id)?
        }
        ToolId::WorkspaceClose => {
            let p: WorkspaceCloseParams = parse_params(normalized)?;
            handle_workspace_close(engine, p, req_id)?
        }
        ToolId::TxControl => {
            let p: TxControlParams = parse_params(normalized)?;
            handle_tx_control(engine, scope, p, req_id, cancel)?
        }
        ToolId::TxApplyBatch => {
            let p: TxApplyBatchParams = parse_params(normalized)?;
            handle_tx_apply_batch(engine, scope, p, req_id, cancel, progress)?
        }
        ToolId::TxRecipe => {
            let p: TxRecipeParams = parse_params(normalized)?;
            handle_tx_recipe(engine, scope, p, req_id, cancel, progress)?
        }
        ToolId::GraphOverview => {
            let p: GraphOverviewParams = parse_params(normalized)?;
            handle_graph_overview(engine, scope, p, req_id)?
        }
        ToolId::GraphSearch => {
            let p: GraphSearchParams = parse_params(normalized)?;
            handle_graph_search(engine, scope, p, req_id, cancel)?
        }
        ToolId::GraphXref => {
            let p: GraphXrefParams = parse_params(normalized)?;
            handle_graph_xref(engine, scope, p, req_id)?
        }
        ToolId::GraphDiffRevisions => {
            let p: GraphDiffRevisionsParams = parse_params(normalized)?;
            handle_graph_diff_revisions(engine, scope, p, req_id)?
        }
        ToolId::GraphImpact => {
            let p: GraphImpactParams = parse_params(normalized)?;
            handle_graph_impact(engine, scope, p, req_id)?
        }
        ToolId::SceneGetSymbol => {
            let p: SceneGetSymbolParams = parse_params(normalized)?;
            handle_scene_get_symbol(engine, scope, p, req_id)?
        }
        ToolId::SceneGetTimeline => {
            let p: SceneGetTimelineParams = parse_params(normalized)?;
            handle_scene_get_timeline(engine, scope, p, req_id)?
        }
        ToolId::SceneMutateSymbol => {
            let p: SceneMutateSymbolParams = parse_params(normalized)?;
            handle_scene_mutate_symbol(engine, scope, p, req_id, cancel)?
        }
        ToolId::AssetManage => {
            let p: AssetManageParams = parse_params(normalized)?;
            handle_asset_manage(engine, scope, p, req_id, cancel)?
        }
        ToolId::CodeListUnits => {
            let p: CodeListUnitsParams = parse_params(normalized)?;
            handle_code_list_units(engine, scope, p, req_id)?
        }
        ToolId::CodeRead => {
            let p: CodeReadParams = parse_params(normalized)?;
            handle_code_read(engine, scope, p, req_id)?
        }
        ToolId::CodeWrite => {
            let p: CodeWriteParams = parse_params(normalized)?;
            handle_code_write(engine, scope, p, req_id, cancel)?
        }
        ToolId::CodePatchStructural => {
            let p: CodePatchStructuralParams = parse_params(normalized)?;
            handle_code_patch_structural(engine, scope, p, req_id, cancel)?
        }
        ToolId::CodeVerify => {
            let p: CodeVerifyParams = parse_params(normalized)?;
            handle_code_verify(engine, scope, p, req_id, cancel, progress)?
        }
        ToolId::AuthorCompilePatchSwf => {
            let p: AuthorCompilePatchSwfParams = parse_params(normalized)?;
            handle_author_compile_patch_swf(engine, scope, p, req_id)?
        }
        ToolId::VisualReadVg => {
            let p: VisualReadVgParams = parse_params(normalized)?;
            handle_visual_read_vg(engine, scope, p, req_id)?
        }
        ToolId::VisualWriteVg => {
            let p: VisualWriteVgParams = parse_params(normalized)?;
            handle_visual_write_vg(engine, scope, p, req_id, cancel)?
        }
        ToolId::VisualRender => {
            let p: VisualRenderParams = parse_params(normalized)?;
            let out = handle_visual_render(engine, scope, p, is_mcp, req_id, cancel)?;
            if cancel.is_cancelled() {
                return Err(RpcErrorObject::cancelled(req_id.clone()));
            }
            return Ok(out);
        }
        ToolId::VisualMeasureBounds => {
            let p: VisualMeasureBoundsParams = parse_params(normalized)?;
            handle_visual_measure_bounds(engine, scope, p, req_id)?
        }
        ToolId::VisualDiff => {
            let p: VisualDiffParams = parse_params(normalized)?;
            let out = handle_visual_diff(engine, scope, p, is_mcp, req_id, cancel)?;
            if cancel.is_cancelled() {
                return Err(RpcErrorObject::cancelled(req_id.clone()));
            }
            return Ok(out);
        }
    };

    // A late cancellation cannot undo a committed write. Report the actual
    // result so the caller can safely decide whether to retry.
    if tool.is_read_only() && cancel.is_cancelled() {
        return Err(RpcErrorObject::cancelled(req_id.clone()));
    }
    Ok(DispatchedToolOutput {
        json_result: out,
        mcp_image_png_base64: None,
    })
}

// ============================================================================
// MCP Resources Projection (`resources/list`, `resources/templates/list`, `resources/read`)
// ============================================================================

pub fn handle_mcp_resources_list(engine: &Engine) -> Vec<McpResource> {
    handle_mcp_resources_list_scoped(engine, ClientScopeId::DEFAULT)
}

pub fn handle_mcp_resources_list_scoped(
    engine: &Engine,
    scope: ClientScopeId,
) -> Vec<McpResource> {
    let ctx = TxContext::for_scope(scope);
    let mut resources = Vec::new();
    for ws_id in engine.list_workspaces() {
        let _ = engine.with_workspace_graph_ctx(ws_id, ctx, |ws| {
            for &mid in &ws.movie_order {
                let Some(movie) = ws.movies.get(&mid) else {
                    continue;
                };
                resources.push(McpResource {
                    uri: AfdecUri::stage(&movie.alias).to_string(),
                    name: format!("{} (Stage)", movie.alias),
                    description: Some(format!(
                        "Root Stage SymbolCard ({:?}, SWF {}, {} frame(s))",
                        movie.vm, movie.container.header.version, movie.container.header.frame_count
                    )),
                    mime_type: Some("application/json".to_owned()),
                });
                // Surface up to 24 bound AS3/AS2 symbols per movie for instant discovery
                for (&cid, cls) in movie.as3_symbol_bindings.iter().take(24) {
                    resources.push(McpResource {
                        uri: AfdecUri::as3(&movie.alias, cls, None).to_string(),
                        name: format!("{cls} (AS3)"),
                        description: Some(format!("Bound to CharacterId({})", cid.0)),
                        mime_type: Some("text/x-actionscript".to_owned()),
                    });
                }
            }
            Ok(())
        });
    }
    resources
}

pub fn handle_mcp_resource_templates() -> Vec<McpResourceTemplate> {
    vec![
        McpResourceTemplate {
            uri_template: "swf://{movie}/stage".to_owned(),
            name: "SWF Root Stage".to_owned(),
            description: Some("Root stage SymbolCard JSON".to_owned()),
            mime_type: Some("application/json".to_owned()),
        },
        McpResourceTemplate {
            uri_template: "swf://{movie}/symbol/{id_or_name}".to_owned(),
            name: "SWF Symbol Prefab".to_owned(),
            description: Some("Unified SymbolCard JSON for a CharacterId or export/class name".to_owned()),
            mime_type: Some("application/json".to_owned()),
        },
        McpResourceTemplate {
            uri_template: "swf://{movie}/as3/{class_name}".to_owned(),
            name: "Afdec-AS3 Code Unit".to_owned(),
            description: Some("Bijective Afdec-AS3 source for a class or class#member".to_owned()),
            mime_type: Some("text/x-actionscript".to_owned()),
        },
        McpResourceTemplate {
            uri_template: "swf://{movie}/as2/{target}".to_owned(),
            name: "Afdec-AS2 Code Unit".to_owned(),
            description: Some("Bijective Afdec-AS2 source for a frame/clip/button script".to_owned()),
            mime_type: Some("text/x-actionscript".to_owned()),
        },
        McpResourceTemplate {
            uri_template: "swf://{movie}/binary/{character_id}".to_owned(),
            name: "SWF DefineBinaryData".to_owned(),
            description: Some("Embedded binary/text payload".to_owned()),
            mime_type: Some("application/octet-stream".to_owned()),
        },
        McpResourceTemplate {
            uri_template: "swf://{movie}/asset/bitmap/{character_id}".to_owned(),
            name: "SWF Bitmap Asset".to_owned(),
            description: Some("Decoded RGBA8 PNG bitmap".to_owned()),
            mime_type: Some("image/png".to_owned()),
        },
    ]
}

pub fn handle_mcp_resources_read(
    engine: &Engine,
    params: McpReadResourceParams,
    req_id: &RpcId,
) -> Result<McpReadResourceResult, RpcErrorObject> {
    handle_mcp_resources_read_scoped(engine, ClientScopeId::DEFAULT, params, req_id)
}

pub fn handle_mcp_resources_read_scoped(
    engine: &Engine,
    scope: ClientScopeId,
    params: McpReadResourceParams,
    req_id: &RpcId,
) -> Result<McpReadResourceResult, RpcErrorObject> {
    let ctx = TxContext::for_scope(scope);
    let uri: AfdecUri = params.uri.parse().map_err(|e| {
        RpcErrorObject::from_proto(
            format!("UriNotFound: invalid URI `{}`: {e}", params.uri),
            ProtoErrorData::UriNotFound {
                uri: params.uri.clone(),
                suggestions: Vec::new(),
            },
        )
    })?;

    // Locate the open workspace containing `uri.movie`
    let mut matches = Vec::new();
    for ws_id in engine.list_workspaces() {
        let found = engine
            .with_workspace_graph_ctx(ws_id, ctx, |ws| {
                Ok(ws.alias_to_movie.contains_key(&uri.movie))
            })
            .unwrap_or(false);
        if found {
            matches.push(ws_id);
        }
    }
    if matches.len() > 1 {
        return Err(RpcErrorObject::from_proto(
            "AmbiguousUri: use a read tool with an explicit workspace_id",
            ProtoErrorData::AmbiguousUri {
                query: params.uri,
                candidates: matches.iter().map(|id| id.0.to_string()).collect(),
            },
        ));
    }
    let ws_id = matches.first().copied().ok_or_else(|| {
        RpcErrorObject::from_proto(
            format!("UriNotFound: no open workspace contains movie `{}`", uri.movie),
            ProtoErrorData::UriNotFound {
                uri: params.uri.clone(),
                suggestions: Vec::new(),
            },
        )
    })?;

    match &uri.entity {
        EntityTarget::Stage | EntityTarget::Symbol(_) => {
            let sym_uri = SymbolUri::try_from(uri.clone()).map_err(|e| {
                RpcErrorObject::invalid_params(format!("invalid symbol URI: {e}"))
            })?;
            let card = engine
                .scene_inspect_symbol_with_ctx(ws_id, ctx, &sym_uri)
                .map_err(|e| engine_error_to_rpc(e, req_id))?;
            let proto_card = convert_symbol_card(card, DetailLevel::Standard);
            let text = serde_json::to_string_pretty(&proto_card)
                .map_err(|e| RpcErrorObject::internal_error(e.to_string()))?;
            Ok(McpReadResourceResult {
                contents: vec![McpResourceContents {
                    uri: params.uri,
                    mime_type: Some("application/json".to_owned()),
                    text: Some(text),
                    blob: None,
                }],
            })
        }
        EntityTarget::As3 { .. } | EntityTarget::As2(_) => {
            let code_uri = CodeUri::try_from(uri.clone())
                .map_err(|e| RpcErrorObject::invalid_params(format!("invalid code URI: {e}")))?;
            let read_out = engine
                .code_read_with_ctx(ws_id, ctx, &code_uri, CodeReadFormat::Decompiled)
                .map_err(|e| engine_error_to_rpc(e, req_id))?;
            Ok(McpReadResourceResult {
                contents: vec![McpResourceContents {
                    uri: params.uri,
                    mime_type: Some("text/x-actionscript".to_owned()),
                    text: Some(read_out.content),
                    blob: None,
                }],
            })
        }
        EntityTarget::Binary(_) | EntityTarget::Asset { .. } => {
            let asset = engine
                .asset_read_with_ctx(ws_id, ctx, &uri, false)
                .map_err(|e| engine_error_to_rpc(e, req_id))?;
            if asset.mime_type.starts_with("text/") {
                let txt = String::from_utf8_lossy(&asset.bytes).into_owned();
                Ok(McpReadResourceResult {
                    contents: vec![McpResourceContents {
                        uri: params.uri,
                        mime_type: Some(asset.mime_type),
                        text: Some(txt),
                        blob: None,
                    }],
                })
            } else {
                Ok(McpReadResourceResult {
                    contents: vec![McpResourceContents {
                        uri: params.uri,
                        mime_type: Some(asset.mime_type),
                        text: None,
                        blob: Some(encode_base64(&asset.bytes)),
                    }],
                })
            }
        }
    }
}

// ============================================================================
// Tool Handlers (#1 – #24)
// ============================================================================

fn ensure_valid_uri_alias(alias: &str) -> Result<(), RpcErrorObject> {
    format!("swf://{alias}/stage")
        .parse::<AfdecUri>()
        .map(|_| ())
        .map_err(|e| {
            RpcErrorObject::invalid_params(format!(
                "invalid movie alias `{alias}` (must match `[A-Za-z0-9._-]+`, not `.` or `..`): {e}"
            ))
        })
}

fn handle_workspace_open(
    engine: &Engine,
    p: WorkspaceOpenParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
    progress: ProgressReporter<'_>,
) -> Result<Value, RpcErrorObject> {
    if let Some(ref alias) = p.alias {
        ensure_valid_uri_alias(alias)?;
    }
    let path = PathBuf::from(&p.path);
    if !path.exists() {
        return Err(RpcErrorObject::from_proto(
            format!("ContainerCorrupt: path `{}` does not exist", p.path),
            ProtoErrorData::ContainerCorrupt {
                path: Some(p.path),
                byte_offset: None,
                detail: "path does not exist".to_owned(),
            },
        ));
    }
    match p.mode {
        Some(WorkspaceOpenMode::SingleFile) if path.is_dir() => {
            return Err(RpcErrorObject::invalid_params(format!(
                "mode=single_file but `{}` is a directory",
                p.path
            )));
        }
        Some(WorkspaceOpenMode::Directory) if !path.is_dir() => {
            return Err(RpcErrorObject::invalid_params(format!(
                "mode=directory but `{}` is not a directory",
                p.path
            )));
        }
        _ => {}
    }

    progress("open", 0, Some(2), &format!("mounting `{}`", p.path));
    let req = WorkspaceOpenRequest {
        path: path.clone(),
        max_depth: p.max_depth.unwrap_or(8),
        alias: p.alias,
    };
    let open_ctx = ErrorContext {
        path: Some(p.path.clone()),
        ..ErrorContext::default()
    };
    let handle = engine
        .workspace_open(&req, Some(cancel))
        .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &open_ctx))?;

    if p.warmup_index.unwrap_or(false) {
        let _ = engine.with_workspace_graph(handle.workspace_id, |ws| {
            for movie in ws.movies.values() {
                for abc in &movie.abcs {
                    let _ = abc.semantic_index();
                }
            }
            Ok(())
        });
    }

    progress(
        "open",
        2,
        Some(2),
        &format!(
            "mounted {} movie(s) into workspace {}",
            handle.overview.movie_count, handle.workspace_id
        ),
    );

    let movies: Vec<OpenedMovieSummary> = handle
        .overview
        .movies
        .iter()
        .map(|m| OpenedMovieSummary {
            alias: m.alias.clone(),
            path: m
                .rel_path
                .clone()
                .unwrap_or_else(|| path.display().to_string()),
            swf_version: m.swf_version,
            vm: vm_kind_str(m.vm).to_owned(),
            frame_count: m.frame_count,
            size_bytes: m.size_bytes,
        })
        .collect();

    let mut warnings = Vec::new();
    let unresolved_links = handle
        .overview
        .multi_file_links
        .iter()
        .filter(|l| l.resolved_movie.is_none())
        .count();
    if unresolved_links > 0 {
        warnings.push(format!(
            "{unresolved_links} external SWF/resource link(s) could not be resolved within mounted root"
        ));
    }

    to_json(WorkspaceOpenResult {
        workspace_id: handle.workspace_id,
        revision_id: handle.head_revision,
        movies,
        warnings,
    })
}

fn handle_workspace_create(
    engine: &Engine,
    p: WorkspaceCreateParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let vm = match p.vm {
        ProtoVmKind::Avm1 => AuthorVmKind::Avm1,
        ProtoVmKind::Avm2 => AuthorVmKind::Avm2,
    };
    let default_ver = match vm {
        AuthorVmKind::Avm1 => 8,
        AuthorVmKind::Avm2 => 14,
    };
    let alias = p.alias.unwrap_or_else(|| "main".to_owned());
    ensure_valid_uri_alias(&alias)?;
    let mut spec = MovieBuildSpec {
        alias,
        vm,
        swf_version: p.swf_version.unwrap_or(default_ver),
        width_px: f64::from(p.width_px),
        height_px: f64::from(p.height_px),
        fps: f64::from(p.fps),
        frame_count: p.frame_count.unwrap_or(1).max(1),
        document_class: p.document_class,
        ..MovieBuildSpec::default()
    };
    if let Some(bg) = p.bg_color {
        spec.bg_color = Rgb::new(bg.0.r, bg.0.g, bg.0.b);
    }
    let handle = engine
        .workspace_create(&spec)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let movie_alias = handle
        .overview
        .movies
        .first()
        .map(|m| m.alias.clone())
        .unwrap_or(spec.alias);
    to_json(WorkspaceCreateResult {
        workspace_id: handle.workspace_id,
        revision_id: handle.head_revision,
        movie_alias,
    })
}

fn convert_active_tx_summary(tx: afdec_engine::ActiveTxStatusInfo) -> ActiveTxSummary {
    ActiveTxSummary {
        tx_id: Some(tx.tx_id),
        owner_scope: tx.owner_scope,
        status: Some(workspace_status_str(tx.status).to_owned()),
        base_revision: tx.base_revision,
        description: tx.description,
        ops_count: tx.ops_count,
        dirty_movies: tx.dirty_movies,
        touched_entity_count: tx.touched_entity_count,
    }
}

fn handle_workspace_status(
    engine: &Engine,
    scope: ClientScopeId,
    p: WorkspaceStatusParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, false);
    let st = engine
        .workspace_detailed_status_with_ctx(ws_id, ctx)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let result = WorkspaceStatusResult {
        workspace_id: st.workspace_id,
        status: workspace_status_str(st.status).to_owned(),
        head_revision: st.head_revision,
        active_tx: st.active_tx.map(convert_active_tx_summary),
        active_transactions: st
            .active_transactions
            .into_iter()
            .map(convert_active_tx_summary)
            .collect(),
        pinned_revisions: st.pinned_revisions,
        retention_policy: ProtoRetentionPolicy {
            max_unpinned_revisions: st.retention_policy.max_unpinned_revisions,
            max_workspace_memory_bytes: st.retention_policy.max_workspace_memory_bytes,
        },
        revision_history: st
            .revision_history
            .into_iter()
            .map(|r| RevisionHistoryEntry {
                id: r.revision_id,
                parent_id: r.parent_revision,
                summary: r.description,
                timestamp_ms: r.timestamp_ms,
                pinned: r.pinned,
            })
            .collect(),
        memory_bytes: st.memory_bytes,
        memory_breakdown: ProtoMemoryBreakdown {
            shared_raw_swf_bytes: st.memory_breakdown.shared_raw_swf_bytes,
            exclusive_dirty_bytes: st.memory_breakdown.exclusive_dirty_bytes,
            semantic_index_bytes: st.memory_breakdown.semantic_index_bytes,
            render_cache_bytes: st.memory_breakdown.render_cache_bytes,
        },
        render_memory: ProtoRenderMemoryStats {
            font_metrics_table_bytes: st.render_memory.font_metrics_table_bytes,
            loaded_font_outline_bytes: st.render_memory.loaded_font_outline_bytes,
            loaded_font_file_count: st.render_memory.loaded_font_file_count,
            glyph_cache_entries: st.render_memory.glyph_cache_entries,
            glyph_cache_bytes: st.render_memory.glyph_cache_bytes,
            total_bytes: st.render_memory.total_bytes,
        },
        process_rss_bytes: st.process_rss_bytes,
    };
    to_json(result)
}

fn handle_workspace_save(
    engine: &Engine,
    scope: ClientScopeId,
    p: WorkspaceSaveParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let caller_ctx = TxContext::for_scope(scope);
    let cur_state = engine
        .workspace_status_with_ctx(ws_id, caller_ctx)
        .map(|(s, _)| workspace_status_str(s).to_owned());
    let save_ctx = ErrorContext {
        path: Some(p.out_path.clone()),
        current_state: cur_state.ok(),
        requested_action: Some("save".to_owned()),
        ..ErrorContext::default()
    };
    let req = WorkspaceSaveRequest {
        output_path: PathBuf::from(&p.out_path),
        movie_alias: p.movie,
        compression: map_save_compression(p.compression),
        compact_pools: p.compact_pools,
        preserve_trailing_bytes: p.preserve_trailing_bytes,
    };
    let save_opts = WorkspaceSaveOptions {
        target_revision: p.target_revision,
        tx_context: Some(caller_ctx),
        require_no_caller_active_tx: p.target_revision.is_none(),
        verify_before_save: p.verify_before_save,
    };
    let saved = engine
        .workspace_save_with_options(ws_id, &req, &save_opts)
        .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &save_ctx))?;

    let bytes_written: usize = saved.saved_files.iter().map(|f| f.size_bytes).sum();
    let dirty_tags_reencoded: usize = saved
        .saved_files
        .iter()
        .map(|f| f.dirty_tags_reencoded)
        .sum();
    let untouched_tags_verbatim: usize = saved
        .saved_files
        .iter()
        .map(|f| f.untouched_tags_verbatim)
        .sum();
    let primary_sha256 = saved
        .saved_files
        .first()
        .map(|f| f.sha256.clone())
        .unwrap_or_default();
    let primary_out = saved
        .saved_files
        .first()
        .map(|f| f.output_path.clone())
        .unwrap_or(p.out_path);

    let files: Vec<SavedFileEntry> = saved
        .saved_files
        .into_iter()
        .map(|f| SavedFileEntry {
            movie_alias: f.movie_alias,
            out_path: f.output_path,
            bytes_written: f.size_bytes,
            dirty_tags_reencoded: f.dirty_tags_reencoded,
            untouched_tags_verbatim: f.untouched_tags_verbatim,
            sha256: f.sha256,
        })
        .collect();

    to_json(WorkspaceSaveResultWire {
        revision_id: saved.revision_id,
        out_path: primary_out,
        bytes_written,
        dirty_tags_reencoded,
        untouched_tags_verbatim,
        sha256: primary_sha256,
        saved_files: files,
    })
}

fn handle_workspace_close(
    engine: &Engine,
    p: WorkspaceCloseParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    engine
        .workspace_close(ws_id)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let render_stats = if p.purge_render_caches {
        engine.clear_render_caches(true)
    } else {
        engine.renderer_memory_stats()
    };
    let remaining_workspaces = engine.list_workspaces().len();
    to_json(WorkspaceCloseResult {
        closed_workspace_id: ws_id,
        remaining_workspaces,
        render_cache_bytes_after: render_stats.total_bytes,
        process_rss_bytes: sample_process_rss_bytes(),
    })
}

fn handle_tx_control(
    engine: &Engine,
    scope: ClientScopeId,
    p: TxControlParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let mut ctx = make_tx_ctx(scope, p.tx_id, false);
    ctx.spawn_independent_tx = p.spawn_independent_tx;
    let action_name = match p.action {
        TxControlAction::Begin => "begin",
        TxControlAction::Verify => "verify",
        TxControlAction::Diff => "diff",
        TxControlAction::Commit => "commit",
        TxControlAction::Rollback => "rollback",
        TxControlAction::Checkout => "checkout",
        TxControlAction::Pin => "pin",
        TxControlAction::Unpin => "unpin",
        TxControlAction::Prune => "prune",
        TxControlAction::SetRetention => "set_retention",
    };
    let cur_state = engine
        .workspace_status_with_ctx(ws_id, ctx)
        .map(|(s, _)| workspace_status_str(s).to_owned())
        .ok();
    let tx_err_ctx = ErrorContext {
        current_state: cur_state,
        requested_action: Some(action_name.to_owned()),
        ..ErrorContext::default()
    };

    if p.purge_render_caches {
        let _ = engine.clear_render_caches(true);
    }

    match p.action {
        TxControlAction::Pin => {
            let (st, head_rev) = engine
                .workspace_status_with_ctx(ws_id, ctx)
                .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
            let rev = p.target_revision.unwrap_or(head_rev);
            engine
                .pin_revision(ws_id, rev)
                .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
            return to_json(TxControlResultWire {
                tx_id: None,
                status: workspace_status_str(st).to_owned(),
                revision_id: rev,
                verify_report: None,
                diff: None,
                roundtrip_ok: None,
                prune_result: None,
            });
        }
        TxControlAction::Unpin => {
            let rev = p.target_revision.ok_or_else(|| {
                RpcErrorObject::invalid_params("tx.control(unpin) requires `target_revision`")
            })?;
            engine
                .unpin_revision(ws_id, rev)
                .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
            let (st, head_rev) = engine
                .workspace_status_with_ctx(ws_id, ctx)
                .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
            return to_json(TxControlResultWire {
                tx_id: None,
                status: workspace_status_str(st).to_owned(),
                revision_id: head_rev,
                verify_report: None,
                diff: None,
                roundtrip_ok: None,
                prune_result: None,
            });
        }
        TxControlAction::Prune => {
            let pr = engine
                .prune_revisions(ws_id)
                .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
            let (st, head_rev) = engine
                .workspace_status_with_ctx(ws_id, ctx)
                .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
            return to_json(TxControlResultWire {
                tx_id: None,
                status: workspace_status_str(st).to_owned(),
                revision_id: head_rev,
                verify_report: None,
                diff: None,
                roundtrip_ok: None,
                prune_result: Some(ProtoPruneRevisionsResult {
                    evicted_revisions: pr.evicted_revisions,
                    remaining_revisions: pr.remaining_revisions,
                    memory_bytes_before: pr.memory_bytes_before,
                    memory_bytes_after: pr.memory_bytes_after,
                }),
            });
        }
        TxControlAction::SetRetention => {
            let pr = engine
                .set_retention_policy(
                    ws_id,
                    RetentionPolicy {
                        max_unpinned_revisions: p.max_unpinned_revisions,
                        max_workspace_memory_bytes: p.max_workspace_memory_bytes,
                    },
                )
                .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
            let (st, head_rev) = engine
                .workspace_status_with_ctx(ws_id, ctx)
                .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
            return to_json(TxControlResultWire {
                tx_id: None,
                status: workspace_status_str(st).to_owned(),
                revision_id: head_rev,
                verify_report: None,
                diff: None,
                roundtrip_ok: None,
                prune_result: Some(ProtoPruneRevisionsResult {
                    evicted_revisions: pr.evicted_revisions,
                    remaining_revisions: pr.remaining_revisions,
                    memory_bytes_before: pr.memory_bytes_before,
                    memory_bytes_after: pr.memory_bytes_after,
                }),
            });
        }
        TxControlAction::Commit => {
            let res = engine
                .tx_commit_with_options(ws_id, ctx, p.summary, p.verify_reparse, Some(cancel))
                .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
            return to_json(TxControlResultWire {
                tx_id: res.tx_id,
                status: workspace_status_str(res.status).to_owned(),
                revision_id: res.head_revision,
                verify_report: res.verify_report,
                diff: res.diff.map(convert_semantic_diff),
                roundtrip_ok: res.roundtrip_report.map(|r| r.ok),
                prune_result: None,
            });
        }
        _ => {}
    }

    let action = match p.action {
        TxControlAction::Begin => TxAction::Begin {
            description: p.summary,
        },
        TxControlAction::Verify => TxAction::Verify,
        TxControlAction::Diff => TxAction::Diff,
        TxControlAction::Rollback => TxAction::Rollback,
        TxControlAction::Checkout => {
            let rev = p.target_revision.ok_or_else(|| {
                RpcErrorObject::invalid_params("tx.control(checkout) requires `target_revision`")
            })?;
            TxAction::Checkout {
                target_revision: rev,
            }
        }
        _ => unreachable!(),
    };
    let mut res = engine
        .tx_control_with_ctx(ws_id, ctx, action, Some(cancel))
        .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
    if matches!(p.action, TxControlAction::Verify) && p.verify_reparse {
        let rt = engine
            .verify_workspace_roundtrip(ws_id, ctx)
            .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &tx_err_ctx))?;
        if !rt.ok {
            if let Some(ref mut rep) = res.verify_report {
                rep.ok = false;
                for m in &rt.mismatches {
                    let uri = m
                        .uri
                        .parse::<AfdecUri>()
                        .unwrap_or_else(|_| AfdecUri::stage("main"));
                    rep.diagnostics.push(Diagnostic::error(
                        "SWF_ROUNDTRIP_MISMATCH",
                        uri,
                        format!(
                            "round-trip semantic mismatch on `{}` ({:?}): expected {}, actual {}",
                            m.field, m.category, m.expected, m.actual
                        ),
                    ));
                }
            }
        }
        res.roundtrip_report = Some(rt);
    }
    to_json(TxControlResultWire {
        tx_id: res.tx_id,
        status: workspace_status_str(res.status).to_owned(),
        revision_id: res.head_revision,
        verify_report: res.verify_report,
        diff: res.diff.map(convert_semantic_diff),
        roundtrip_ok: res.roundtrip_report.map(|r| r.ok),
        prune_result: None,
    })
}

fn handle_tx_apply_batch(
    engine: &Engine,
    scope: ClientScopeId,
    p: TxApplyBatchParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
    progress: ProgressReporter<'_>,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, false);
    let total = p.ops.len() as u64;
    progress(
        "tx.apply_batch",
        0,
        Some(total),
        &format!("converting {total} batch operation(s)"),
    );

    let mut engine_ops: Vec<MutationOp> = Vec::with_capacity(p.ops.len());
    for batch_op in p.ops {
        engine_ops.push(convert_batch_op(engine, ws_id, ctx, batch_op, req_id)?);
    }

    let mut visual_targets = Vec::with_capacity(p.visual_diff_targets.len());
    for vt in p.visual_diff_targets {
        visual_targets.push(build_default_render_request(
            engine, ws_id, ctx, vt, 1.0, req_id,
        )?);
    }

    let res = engine
        .apply_batch_with_visual_diffs(
            ws_id,
            ctx,
            engine_ops,
            ApplyBatchOptions {
                dry_run: p.dry_run,
                verify_reparse: p.verify_reparse,
                description: p.summary,
            },
            &visual_targets,
            &VisualDiffOptions::default(),
            Some(cancel),
        )
        .map_err(|e| engine_error_to_rpc(e, req_id))?;

    progress(
        "tx.apply_batch",
        res.step_outputs.len() as u64,
        Some(total),
        "batch execution complete",
    );

    let step_values: Vec<Value> = res
        .step_outputs
        .iter()
        .map(|s| serde_json::to_value(s).unwrap_or(Value::Null))
        .collect();
    let visual_diffs: Vec<VisualDiffResult> = res
        .visual_diffs
        .into_iter()
        .map(|r| convert_visual_diff_report(r, DetailLevel::Standard, None))
        .collect();

    to_json(TxApplyBatchResult {
        tx_id: res.tx_id,
        applied_count: step_values.len(),
        committed: res.committed,
        dry_run: res.dry_run,
        revision_id: res.committed.then_some(res.revision_id),
        step_outputs: step_values,
        verify_report: res.verify_report,
        diff: res.diff.map(convert_semantic_diff),
        roundtrip_ok: res.roundtrip_report.map(|r| r.ok),
        visual_diffs,
    })
}

fn convert_recipe_param_map(
    params: BTreeMap<String, ProtoRecipeParamValue>,
) -> BTreeMap<String, RecipeParamValue> {
    params
        .into_iter()
        .map(|(k, v)| {
            let rv = match v {
                ProtoRecipeParamValue::Int(n) => RecipeParamValue::Int(n),
                ProtoRecipeParamValue::Float(f) => RecipeParamValue::Float(f),
                ProtoRecipeParamValue::Bool(b) => RecipeParamValue::Bool(b),
                ProtoRecipeParamValue::String(s) => RecipeParamValue::String(s),
            };
            (k, rv)
        })
        .collect()
}

fn load_semantic_recipe(
    inline: Option<Value>,
    recipe_path: Option<&str>,
) -> Result<SemanticPatchRecipe, RpcErrorObject> {
    if let Some(val) = inline {
        let recipe: SemanticPatchRecipe = serde_json::from_value(val).map_err(|e| {
            RpcErrorObject::invalid_params(format!("invalid `recipe` JSON payload: {e}"))
        })?;
        recipe
            .validate_invariants()
            .map_err(|e| RpcErrorObject::invalid_params(format!("invalid recipe invariants: {e}")))?;
        return Ok(recipe);
    }
    let Some(path_str) = recipe_path else {
        return Err(RpcErrorObject::invalid_params(
            "tx.recipe(relocate|apply) requires either inline `recipe` or `recipe_path`",
        ));
    };
    let text = fs::read_to_string(path_str).map_err(|e| {
        RpcErrorObject::from_proto(
            format!("ContainerCorrupt: failed to read recipe `{path_str}`: {e}"),
            ProtoErrorData::ContainerCorrupt {
                path: Some(path_str.to_owned()),
                byte_offset: None,
                detail: e.to_string(),
            },
        )
    })?;
    SemanticPatchRecipe::from_json_str(&text)
        .map_err(|e| RpcErrorObject::invalid_params(format!("invalid recipe `{path_str}`: {e}")))
}

fn handle_tx_recipe(
    engine: &Engine,
    scope: ClientScopeId,
    p: TxRecipeParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
    progress: ProgressReporter<'_>,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, false);

    match p.action {
        TxRecipeAction::Export => {
            let base_sel = p
                .from_revision
                .map(SnapshotSelector::Revision)
                .unwrap_or(SnapshotSelector::BaselineOfContext);
            let mod_sel = p
                .to_revision
                .map(SnapshotSelector::Revision)
                .unwrap_or(SnapshotSelector::ActiveContext);
            let mut meta = RecipeMetadata::new(
                p.name
                    .unwrap_or_else(|| "afdec_semantic_patch".to_owned()),
            );
            meta.description = p.description;
            meta.source_version = p.source_version;
            meta.parameters = convert_recipe_param_map(p.parameters);

            let recipe = engine
                .recipe_export(ws_id, ctx, base_sel, mod_sel, meta)
                .map_err(|e| engine_error_to_rpc(e, req_id))?;

            let out_dest = p.out_path.or(p.recipe_path);
            if let Some(ref path_str) = out_dest {
                let json_bytes = recipe
                    .to_json_pretty()
                    .map_err(|e| RpcErrorObject::internal_error(e.to_string()))?;
                afdec_engine::afdec_author::output::write_atomic(
                    PathBuf::from(path_str).as_path(),
                    json_bytes.as_bytes(),
                )
                .map_err(|e| {
                    RpcErrorObject::from_proto(
                        format!("ContainerCorrupt: failed to write recipe `{path_str}`: {e}"),
                        ProtoErrorData::ContainerCorrupt {
                            path: Some(path_str.clone()),
                            byte_offset: None,
                            detail: e.to_string(),
                        },
                    )
                })?;
            }
            let recipe_json = serde_json::to_value(&recipe)
                .map_err(|e| RpcErrorObject::internal_error(e.to_string()))?;
            to_json(TxRecipeResult {
                action: "export".to_owned(),
                out_path: out_dest,
                recipe: Some(recipe_json),
                ..TxRecipeResult::default()
            })
        }
        TxRecipeAction::Relocate => {
            let recipe = load_semantic_recipe(p.recipe, p.recipe_path.as_deref())?;
            let mut apply_opts = RecipeApplyOptions::default();
            if let Some(mc) = p.min_confidence {
                apply_opts.min_confidence = mc.clamp(0.05, 1.0);
            }
            if let Some(mm) = p.min_disambiguation_margin {
                apply_opts.min_disambiguation_margin = mm.clamp(0.0, 1.0);
            }
            apply_opts.parameters = convert_recipe_param_map(p.parameters);

            let plan = engine
                .recipe_relocate(ws_id, ctx, SnapshotSelector::ActiveContext, &recipe, &apply_opts)
                .map_err(|e| engine_error_to_rpc(e, req_id))?;
            let plan_val = serde_json::to_value(&plan)
                .map_err(|e| RpcErrorObject::internal_error(e.to_string()))?;
            to_json(TxRecipeResult {
                action: "relocate".to_owned(),
                relocation_plan: Some(plan_val),
                ..TxRecipeResult::default()
            })
        }
        TxRecipeAction::Apply => {
            let recipe = load_semantic_recipe(p.recipe, p.recipe_path.as_deref())?;
            let total_steps = recipe.steps.len() as u64;
            progress(
                "tx.recipe",
                0,
                Some(total_steps),
                &format!("applying semantic recipe `{}`", recipe.metadata.name),
            );
            let mut apply_opts = RecipeApplyOptions::default();
            if let Some(mc) = p.min_confidence {
                apply_opts.min_confidence = mc.clamp(0.05, 1.0);
            }
            if let Some(mm) = p.min_disambiguation_margin {
                apply_opts.min_disambiguation_margin = mm.clamp(0.0, 1.0);
            }
            apply_opts.parameters = convert_recipe_param_map(p.parameters);

            let mut visual_targets = Vec::with_capacity(p.visual_diff_targets.len());
            for vt in p.visual_diff_targets {
                visual_targets.push(build_default_render_request(
                    engine, ws_id, ctx, vt, 1.0, req_id,
                )?);
            }

            let res = engine
                .recipe_apply(
                    ws_id,
                    ctx,
                    &recipe,
                    &apply_opts,
                    ApplyBatchOptions {
                        dry_run: p.dry_run,
                        verify_reparse: p.verify_reparse,
                        description: p.summary,
                    },
                    &visual_targets,
                    &VisualDiffOptions::default(),
                    Some(cancel),
                )
                .map_err(|e| engine_error_to_rpc(e, req_id))?;

            progress(
                "tx.recipe",
                res.execution_report.executed_steps.len() as u64,
                Some(total_steps),
                "semantic recipe applied and verified",
            );

            let exec_val = serde_json::to_value(&res.execution_report)
                .map_err(|e| RpcErrorObject::internal_error(e.to_string()))?;
            let visual_diffs: Vec<VisualDiffResult> = res
                .visual_diffs
                .into_iter()
                .map(|r| convert_visual_diff_report(r, DetailLevel::Standard, None))
                .collect();

            to_json(TxRecipeResult {
                action: "apply".to_owned(),
                tx_id: res.tx_id,
                revision_id: res.committed.then_some(res.revision_id),
                committed: Some(res.committed),
                dry_run: Some(res.dry_run),
                execution_report: Some(exec_val),
                verify_report: Some(res.verify_report),
                roundtrip_ok: res.roundtrip_report.map(|r| r.ok),
                diff: res.diff.map(convert_semantic_diff),
                visual_diffs,
                ..TxRecipeResult::default()
            })
        }
    }
}

fn handle_graph_overview(
    engine: &Engine,
    scope: ClientScopeId,
    p: GraphOverviewParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    let ov = engine
        .workspace_overview_with_ctx(ws_id, ctx, p.movie.as_deref())
        .map_err(|e| engine_error_to_rpc(e, req_id))?;

    let primary = ov.movies.first();
    let movies: Vec<ProtoMovieOverview> = ov
        .movies
        .iter()
        .map(|m| ProtoMovieOverview {
            movie_id: m.movie_id,
            alias: m.alias.clone(),
            rel_path: m.rel_path.clone(),
            vm: vm_kind_str(m.vm).to_owned(),
            swf_version: m.swf_version,
            stage_size_px: m.stage_size_px,
            fps: m.fps,
            frame_count: m.frame_count,
            size_bytes: m.size_bytes,
            document_class: m.document_class.clone(),
            symbol_counts_by_kind: m
                .symbol_counts_by_kind
                .iter()
                .map(|(k, &v)| (symbol_kind_str(*k).to_owned(), v))
                .collect(),
            as3_class_count: m.as3_class_count,
            as2_cluster_count: m.as2_cluster_count,
            as2_unit_count: m.as2_unit_count,
            top_packages_or_clusters: m.top_packages_or_clusters.clone(),
            protection_signals: m
                .protection_signals
                .iter()
                .map(|s| protection_signal_str(*s).to_owned())
                .collect(),
        })
        .collect();

    let multi_links: Vec<ProtoMultiFileLink> = ov
        .multi_file_links
        .into_iter()
        .map(|l| ProtoMultiFileLink {
            from_movie: l.from_movie,
            to_url: l.to_url,
            resolved_movie: l.resolved_movie,
            kind: l.kind,
            count: l.count,
        })
        .collect();

    let mut symbol_counts_agg = BTreeMap::new();
    for m in &movies {
        for (k, &v) in &m.symbol_counts_by_kind {
            *symbol_counts_agg.entry(k.clone()).or_insert(0) += v;
        }
    }

    let art_style = if p.include_art_style {
        let s = engine
            .measure_art_style_with_ctx(ws_id, ctx, p.movie.as_deref())
            .map_err(|e| engine_error_to_rpc(e, req_id))?;
        (!s.is_empty()).then_some(s)
    } else {
        None
    };

    let mut res = GraphOverviewResult {
        detail_level: p.detail_level,
        movie_count: ov.movie_count,
        sidecar_file_count: ov.sidecar_file_count,
        total_symbols: ov.total_symbols,
        total_as3_classes: ov.total_as3_classes,
        total_as2_units: ov.total_as2_units,
        total_xref_edges: ov.total_xref_edges,
        vm: primary.map(|m| vm_kind_str(m.vm).to_owned()),
        swf_version: primary.map(|m| m.swf_version),
        stage_size_px: primary.map(|m| m.stage_size_px),
        fps: primary.map(|m| m.fps),
        document_class: primary.and_then(|m| m.document_class.clone()),
        symbol_counts_by_kind: symbol_counts_agg,
        top_packages_or_clusters: primary
            .map(|m| m.top_packages_or_clusters.clone())
            .unwrap_or_default(),
        multi_file_link_count: multi_links.len(),
        multi_file_links: multi_links,
        protection_signals: ov
            .protection_signals
            .iter()
            .map(|s| protection_signal_str(*s).to_owned())
            .collect(),
        art_style,
        movies,
    };
    res.project_detail(p.detail_level);
    to_json(res)
}

fn handle_graph_search(
    engine: &Engine,
    scope: ClientScopeId,
    p: GraphSearchParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Result<Value, RpcErrorObject> {
    if cancel.is_cancelled() {
        return Err(RpcErrorObject::cancelled(req_id.clone()));
    }
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    // Validate regex upfront so malformed regex returns `-32602 Invalid params`.
    let _ = TextMatcher::new(&p.query, p.regex)
        .map_err(|e| RpcErrorObject::invalid_params(format!("invalid regex `{}`: {e}", p.query)))?;

    let graph_scopes: Option<Vec<GraphSearchScope>> = p.scope.as_ref().map(|list| {
        list.iter()
            .map(|s| match s {
                ProtoSearchScope::Code => GraphSearchScope::Code,
                ProtoSearchScope::Symbol => GraphSearchScope::Symbol,
                ProtoSearchScope::Text => GraphSearchScope::Text,
                ProtoSearchScope::Constant => GraphSearchScope::Constant,
                ProtoSearchScope::Binary => GraphSearchScope::Asset,
                ProtoSearchScope::FrameLabel => GraphSearchScope::FrameLabel,
            })
            .collect()
    });

    let snap_tag = engine
        .snapshot_cursor_tag_with_ctx(ws_id, ctx)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let search_out = engine
        .graph_search_full_with_ctx(
            ws_id,
            ctx,
            &GraphSearchOptions {
                query: p.query.clone(),
                regex: p.regex,
                case_insensitive: true,
                scopes: graph_scopes,
                movie_filter: p.movie.clone(),
            },
        )
        .map_err(|e| engine_error_to_rpc(e, req_id))?;

    if cancel.is_cancelled() {
        return Err(RpcErrorObject::cancelled(req_id.clone()));
    }

    let all_matches: Vec<ProtoSearchMatch> = search_out
        .hits
        .into_iter()
        .map(|h| ProtoSearchMatch {
            uri: h.uri,
            scope: Some(match h.scope {
                GraphSearchScope::Code => ProtoSearchScope::Code,
                GraphSearchScope::Symbol => ProtoSearchScope::Symbol,
                GraphSearchScope::Text => ProtoSearchScope::Text,
                GraphSearchScope::Constant => ProtoSearchScope::Constant,
                GraphSearchScope::Asset => ProtoSearchScope::Binary,
                GraphSearchScope::FrameLabel => ProtoSearchScope::FrameLabel,
            }),
            kind: h.kind,
            snippet: h.snippet,
            line_or_offset: h.line,
            column: h.column,
            score: h.score,
        })
        .collect();

    let scope_tag = format!(
        "search:{snap_tag}:{}:{}:{:?}:{}",
        p.query,
        p.regex,
        p.scope,
        p.movie.as_deref().unwrap_or("*")
    );
    let page = paginate_items(all_matches, p.cursor.as_deref(), p.limit, &scope_tag)?;
    to_json(GraphSearchResult {
        matches: page.items,
        total_matches: page.total_count,
        next_cursor: page.next_cursor,
    })
}

fn handle_graph_xref(
    engine: &Engine,
    scope: ClientScopeId,
    p: GraphXrefParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    let snap_tag = engine
        .snapshot_cursor_tag_with_ctx(ws_id, ctx)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let depth = p.depth.unwrap_or(1).max(1);
    let req = GraphXrefRequest {
        uri: p.uri.clone(),
        direction: match p.direction {
            ProtoXrefDirection::Incoming => XrefDirection::Incoming,
            ProtoXrefDirection::Outgoing => XrefDirection::Outgoing,
            ProtoXrefDirection::Both => XrefDirection::Both,
        },
        depth,
        edge_kinds: p
            .edge_kinds
            .clone()
            .unwrap_or_default()
            .into_iter()
            .map(proto_to_engine_edge_kind)
            .collect(),
    };
    let out = engine
        .graph_xref_with_ctx(ws_id, ctx, &req)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let all_edges: Vec<ProtoXrefEdge> = out
        .edges
        .into_iter()
        .map(|e| ProtoXrefEdge {
            from: e.from_uri,
            to: e.to_uri,
            kind: engine_to_proto_edge_kind(e.kind),
            hop: e.hop,
            location_hint: e.location_hint,
        })
        .collect();
    let scope_tag = format!(
        "xref:{snap_tag}:{}:{:?}:{:?}:{depth}",
        out.origin_uri, p.direction, p.edge_kinds
    );
    let page = paginate_items(all_edges, p.cursor.as_deref(), p.limit, &scope_tag)?;
    let truncated = page.next_cursor.is_some();
    to_json(GraphXrefResult {
        root: out.origin_uri,
        edges: page.items,
        total_edges: page.total_count,
        truncated,
        next_cursor: page.next_cursor,
    })
}

fn handle_graph_diff_revisions(
    engine: &Engine,
    scope: ClientScopeId,
    p: GraphDiffRevisionsParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, false);
    let report = if let Some(ext_path) = p.compare_external_swf {
        let movie_alias = resolve_movie_alias(engine, ws_id, ctx, p.movie.as_deref(), req_id)?;
        let ext_ctx = ErrorContext {
            path: Some(ext_path.clone()),
            ..ErrorContext::default()
        };
        engine
            .graph_diff_external_swf_with_ctx(ws_id, ctx, &movie_alias, ext_path)
            .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &ext_ctx))?
    } else {
        let (_, head_rev) = engine
            .workspace_status(ws_id)
            .map_err(|e| engine_error_to_rpc(e, req_id))?;
        let from_rev = p.from_revision.unwrap_or(RevisionId(0));
        let to_rev = p.to_revision.unwrap_or(head_rev);
        let mut r = engine
            .graph_diff_revisions(ws_id, from_rev, to_rev)
            .map_err(|e| engine_error_to_rpc(e, req_id))?
            .report;
        if let Some(ref movie_filter) = p.movie {
            r.added.retain(|x| &x.uri.movie == movie_filter);
            r.removed.retain(|x| &x.uri.movie == movie_filter);
            r.modified.retain(|x| &x.uri.movie == movie_filter);
        }
        r
    };

    let added: Vec<ProtoUriFingerprint> = report
        .added
        .into_iter()
        .map(|a| ProtoUriFingerprint {
            uri: a.uri,
            kind: format!("{:?}", a.kind).to_ascii_lowercase(),
            content_hash: a.content_hash,
        })
        .collect();
    let removed: Vec<ProtoUriFingerprint> = report
        .removed
        .into_iter()
        .map(|r| ProtoUriFingerprint {
            uri: r.uri,
            kind: format!("{:?}", r.kind).to_ascii_lowercase(),
            content_hash: r.content_hash,
        })
        .collect();
    let modified: Vec<ProtoUriDiffSummary> = report
        .modified
        .into_iter()
        .map(|m| ProtoUriDiffSummary {
            uri: m.uri,
            kind: format!("{:?}", m.kind).to_ascii_lowercase(),
            old_hash: m.old_hash,
            new_hash: m.new_hash,
        })
        .collect();

    let mut res = GraphDiffRevisionsResult {
        detail_level: p.detail_level,
        unchanged_count: report.unchanged_count,
        added_count: added.len(),
        removed_count: removed.len(),
        modified_count: modified.len(),
        added,
        removed,
        modified,
    };
    res.project_detail(p.detail_level);
    to_json(res)
}

fn handle_graph_impact(
    engine: &Engine,
    scope: ClientScopeId,
    p: GraphImpactParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    let sel = p
        .revision_id
        .map(SnapshotSelector::Revision)
        .unwrap_or(SnapshotSelector::ActiveContext);
    let query = ImpactQuery {
        seed_uri: p.seed_uri,
        keywords: p.keywords,
        numeric_clues: p.numeric_clues,
        movie_filter: p.movie,
        max_hops: p.max_hops.unwrap_or(3).max(1),
        case_insensitive_keywords: p.case_insensitive_keywords.unwrap_or(true),
    };
    let report = engine
        .graph_impact_on_snapshot(ws_id, ctx, sel, &query)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let mut res = convert_impact_report(report, p.detail_level);
    res.project_detail(p.detail_level);
    to_json(res)
}

fn convert_grid_layout(g: afdec_engine::afdec_graph::GridLayoutCoupling) -> ProtoGridLayoutCoupling {
    ProtoGridLayoutCoupling {
        container_uri: g.container_uri,
        cell_symbol_uri: g.cell_symbol_uri,
        cell_character_id: g.cell_character_id,
        instance_count: g.instance_count,
        rows: g.rows,
        cols: g.cols,
        origin_px: g.origin_px,
        col_spacing_px: g.col_spacing_px,
        row_spacing_px: g.row_spacing_px,
        uniform_pitch: g.uniform_pitch,
        grid_bounds_px: g.grid_bounds_px,
        instance_name_pattern: g.instance_name_pattern,
        matches_capacity_clue: g.matches_capacity_clue,
        coupled_backgrounds: g
            .coupled_backgrounds
            .into_iter()
            .map(|b| ProtoCoupledBackgroundInfo {
                background_uri: b.background_uri,
                character_id: b.character_id,
                kind: symbol_kind_str(b.kind).to_owned(),
                depth: b.depth,
                bounds_px: b.bounds_px,
                scaling_grid_px: b.scaling_grid_px,
                has_nine_slice_grid: b.has_nine_slice_grid,
                encloses_grid: b.encloses_grid,
                coupling_note: b.coupling_note,
            })
            .collect(),
    }
}

fn convert_impact_report(report: ImpactAnalysisReport, level: DetailLevel) -> GraphImpactResult {
    let code_hits: Vec<ProtoImpactCodeHit> = report
        .code_hits
        .into_iter()
        .map(|h| ProtoImpactCodeHit {
            uri: h.uri,
            movie: h.movie,
            vm: vm_kind_str(h.vm).to_owned(),
            role: match h.role {
                ImpactRole::ConstantOrFieldDefinition => "constant_or_field_definition",
                ImpactRole::CollectionOrSlotAllocation => "collection_or_slot_allocation",
                ImpactRole::BoundaryPredicate => "boundary_predicate",
                ImpactRole::LoopIterationBound => "loop_iteration_bound",
                ImpactRole::SerializationOrPersistence => "serialization_or_persistence",
                ImpactRole::CallersAndOverrides => "callers_and_overrides",
            }
            .to_owned(),
            member_or_symbol: h.member_or_symbol,
            snippet: h.snippet,
            evidence: h.evidence,
            matched_clues: h.matched_clues,
            polymorphic_contract_risk: h.polymorphic_contract_risk,
            contract_detail: h.contract_detail,
            cross_swf: h.cross_swf,
        })
        .collect();
    let symbols: Vec<ProtoImpactSymbolSlice> = report
        .symbols
        .into_iter()
        .map(|s| ProtoImpactSymbolSlice {
            symbol: convert_symbol_card(s.card, level),
            inclusion_reason: s.inclusion_reason,
            parent_containers: s.parent_containers,
            bound_text_variables: s.bound_text_variables,
            grid_layouts: s.grid_layouts.into_iter().map(convert_grid_layout).collect(),
        })
        .collect();
    let grid_layouts: Vec<ProtoGridLayoutCoupling> = report
        .grid_layouts
        .into_iter()
        .map(convert_grid_layout)
        .collect();
    let assets: Vec<ProtoImpactAssetRef> = report
        .assets
        .into_iter()
        .map(|a| ProtoImpactAssetRef {
            uri: a.uri,
            symbol_uri: a.symbol_uri,
            movie: a.movie,
            character_id: a.character_id,
            kind: symbol_kind_str(a.kind).to_owned(),
            referenced_by: a.referenced_by,
        })
        .collect();
    let cross_swf = ProtoCrossSwfImpactSummary {
        primary_movies: report.cross_swf.primary_movies,
        affected_movies: report.cross_swf.affected_movies,
        links: report
            .cross_swf
            .links
            .into_iter()
            .map(|l| ProtoCrossSwfLinkEdge {
                from_movie: l.from_movie,
                to_movie: l.to_movie,
                mechanism: l.mechanism,
                from_entity: l.from_entity,
                to_entity: l.to_entity,
                detail: l.detail,
            })
            .collect(),
        breakage_risks: report
            .cross_swf
            .breakage_risks
            .into_iter()
            .map(|r| ProtoCrossSwfBreakageRisk {
                kind: match r.kind {
                    CrossSwfRiskKind::ExportLinkageContract => "export_linkage_contract",
                    CrossSwfRiskKind::CrossDomainMethodSignature => "cross_domain_method_signature",
                    CrossSwfRiskKind::CrossDomainInheritanceContract => {
                        "cross_domain_inheritance_contract"
                    }
                    CrossSwfRiskKind::InlinedConstantDesync => "inlined_constant_desync",
                    CrossSwfRiskKind::DynamicSwfLoadCoupling => "dynamic_swf_load_coupling",
                }
                .to_owned(),
                provider_movie: r.provider_movie,
                consumer_movie: r.consumer_movie,
                target_entity: r.target_entity,
                message: r.message,
            })
            .collect(),
    };
    GraphImpactResult {
        detail_level: level,
        resolved_seeds: report.resolved_seeds,
        effective_keywords: report.effective_keywords,
        effective_numeric_clues: report.effective_numeric_clues,
        code_hit_count: code_hits.len(),
        code_hits,
        symbol_count: symbols.len(),
        symbols,
        grid_layouts,
        assets,
        cross_swf,
    }
}

fn handle_scene_get_symbol(
    engine: &Engine,
    scope: ClientScopeId,
    p: SceneGetSymbolParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    let card = engine
        .scene_inspect_symbol_with_ctx(ws_id, ctx, &p.uri)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let res = convert_symbol_card(card, p.detail_level);
    to_json(res)
}

fn handle_scene_get_timeline(
    engine: &Engine,
    scope: ClientScopeId,
    p: SceneGetTimelineParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    let tl = engine
        .scene_read_timeline_with_ctx(ws_id, ctx, &p.uri)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let range = p.frame_range;
    let include_raw = p
        .include_raw_keyframes
        .unwrap_or(p.detail_level != DetailLevel::Summary);

    let labels: Vec<ProtoFrameLabel> = tl
        .labels
        .into_iter()
        .filter(|l| frame_in_range(l.frame, range))
        .map(|l| ProtoFrameLabel {
            frame: l.frame,
            name: l.name,
            is_anchor: l.is_anchor,
        })
        .collect();

    let frame_scripts: Vec<ProtoFrameScript> = tl
        .frame_scripts
        .into_iter()
        .filter(|fs| frame_in_range(fs.frame, range))
        .map(|fs| ProtoFrameScript {
            frame: fs.frame,
            action_index: fs.action_index,
            uri: fs.uri,
        })
        .collect();

    let tracks: Vec<ProtoTimelineTrack> = tl
        .tracks
        .into_iter()
        .filter(|tr| match range {
            Some([a, b]) => tr.start_frame <= b && tr.end_frame >= a,
            None => true,
        })
        .map(|tr| {
            let motion_summaries: Vec<String> =
                tr.motion_segments.iter().map(|m| m.summary.clone()).collect();
            let raw_kfs: Vec<ProtoTrackKeyframe> = tr
                .keyframes
                .into_iter()
                .filter(|kf| frame_in_range(kf.frame, range))
                .map(convert_track_keyframe)
                .collect();
            let keyframes = if include_raw || motion_summaries.is_empty() || raw_kfs.len() <= 2 {
                raw_kfs
            } else {
                vec![raw_kfs.first().unwrap().clone(), raw_kfs.last().unwrap().clone()]
            };
            ProtoTimelineTrack {
                track_id: tr.track_id,
                depth: tr.depth,
                character_id: tr.character_id,
                class_name: tr.class_name,
                instance_name: tr.instance_name,
                start_frame: tr.start_frame,
                end_frame: tr.end_frame,
                clip_depth: tr.clip_depth,
                clip_actions: tr.clip_actions,
                keyframes,
                motion_summaries,
            }
        })
        .collect();

    let mut res = SceneGetTimelineResult {
        detail_level: p.detail_level,
        uri: p.uri,
        frame_count: tl.frame_count,
        labels,
        track_count: tracks.len(),
        tracks,
        frame_scripts,
    };
    res.project_detail(p.detail_level);
    to_json(res)
}

fn handle_scene_mutate_symbol(
    engine: &Engine,
    scope: ClientScopeId,
    p: SceneMutateSymbolParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let tx_ctx = make_tx_ctx(scope, p.tx_id, false);

    let ctx = ErrorContext {
        uri: p.uri.as_ref().map(ToString::to_string),
        ..ErrorContext::default()
    };
    let op = build_symbol_edit(engine, ws_id, tx_ctx, p.action, p.movie, p.uri, p.spec, req_id)?;
    let res = engine
        .apply_op_with_ctx(ws_id, tx_ctx, op, Some(cancel))
        .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &ctx))?;
    let Some(MutationStepOutput::Symbol {
        uri, character_id, ..
    }) = res.step_outputs.first()
    else {
        return Err(RpcErrorObject::internal_error("missing symbol result"));
    };
    to_json(SceneMutateSymbolResult {
        uri: uri.clone(),
        character_id: *character_id,
        tx_id: res.tx_id,
        revision_id: res.committed.then_some(res.revision_id),
        committed: res.committed,
        diff: res.diff.map(convert_semantic_diff),
    })
}

fn handle_asset_manage(
    engine: &Engine,
    scope: ClientScopeId,
    p: AssetManageParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    match p.action {
        AssetManageAction::List => {
            let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
            let snap_tag = engine
                .snapshot_cursor_tag_with_ctx(ws_id, ctx)
                .map_err(|e| engine_error_to_rpc(e, req_id))?;
            let assets = engine
                .asset_list_with_ctx(ws_id, ctx, p.movie.as_deref())
                .map_err(|e| engine_error_to_rpc(e, req_id))?;
            let mapped: Vec<ProtoAssetSummary> = assets
                .into_iter()
                .map(|a| ProtoAssetSummary {
                    uri: a.uri,
                    movie: a.movie,
                    character_id: a.character_id,
                    kind: a.kind,
                    byte_len: a.byte_len,
                    as3_class: a.as3_class,
                    export_names: a.export_names,
                })
                .collect();
            let scope_str = format!("assets:{snap_tag}:{}", p.movie.as_deref().unwrap_or("*"));
            let page = paginate_items(mapped, p.cursor.as_deref(), p.limit, &scope_str)?;
            to_json(AssetManageResult {
                assets: Some(page.items),
                total_assets: Some(page.total_count),
                next_cursor: page.next_cursor,
                ..AssetManageResult::default()
            })
        }
        AssetManageAction::Read => {
            let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
            let uri = p
                .uri
                .ok_or_else(|| RpcErrorObject::invalid_params("asset.manage(read) requires `uri`"))?;
            let out = engine
                .asset_read_with_ctx(ws_id, ctx, &uri, p.inflate_zlib)
                .map_err(|e| engine_error_to_rpc(e, req_id))?;
            let byte_len = out.bytes.len();
            if let Some(ref path_str) = p.out_path {
                let path = PathBuf::from(path_str);
                afdec_engine::afdec_author::output::write_atomic(&path, &out.bytes).map_err(|e| {
                    RpcErrorObject::internal_error(format!(
                        "failed to write asset `{path_str}`: {e}"
                    ))
                })?;
                return to_json(AssetManageResult {
                    mime_type: Some(out.mime_type),
                    byte_len: Some(byte_len),
                    uri: Some(out.uri),
                    character_id: Some(out.character_id),
                    out_path: Some(path_str.clone()),
                    ..AssetManageResult::default()
                });
            }
            let (content, encoding) = if out.mime_type.starts_with("text/") {
                match String::from_utf8(out.bytes) {
                    Ok(s) => (s, "utf8".to_owned()),
                    Err(e) => (encode_base64(e.as_bytes()), "base64".to_owned()),
                }
            } else {
                (encode_base64(&out.bytes), "base64".to_owned())
            };
            to_json(AssetManageResult {
                content_utf8_or_base64: Some(content),
                encoding: Some(encoding),
                mime_type: Some(out.mime_type),
                byte_len: Some(byte_len),
                uri: Some(out.uri),
                character_id: Some(out.character_id),
                ..AssetManageResult::default()
            })
        }
        AssetManageAction::ExportBundle => {
            if cancel.is_cancelled() {
                return Err(RpcErrorObject::cancelled(req_id.clone()));
            }
            let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
            let mut uris = p.uris;
            if let Some(u) = p.uri {
                if !uris.contains(&u) {
                    uris.insert(0, u);
                }
            }
            if uris.is_empty() && p.movie.is_none() {
                return Err(RpcErrorObject::invalid_params(
                    "asset.manage(export_bundle) requires `uri`, non-empty `uris`, or `movie`",
                ));
            }
            let bundle = engine
                .asset_export_bundle_with_ctx(
                    ws_id,
                    ctx,
                    &AssetBundleExportOptions {
                        uris: uris.clone(),
                        movie_alias: p.movie,
                        include_code: p.include_code,
                        compress: p.compress,
                        out_path: p.out_path.clone(),
                    },
                )
                .map_err(|e| engine_error_to_rpc(e, req_id))?;
            let byte_len = bundle.swf_bytes.len();
            let (content_opt, encoding_opt) = if p.out_path.is_some() {
                (None, None)
            } else {
                (
                    Some(encode_base64(&bundle.swf_bytes)),
                    Some("base64".to_owned()),
                )
            };
            to_json(AssetManageResult {
                content_utf8_or_base64: content_opt,
                encoding: encoding_opt,
                mime_type: Some("application/x-shockwave-flash".to_owned()),
                byte_len: Some(byte_len),
                uri: uris.into_iter().next(),
                out_path: p.out_path,
                exported_character_ids: Some(bundle.exported_character_ids),
                symbol_bindings: Some(bundle.symbol_bindings),
                ..AssetManageResult::default()
            })
        }
        AssetManageAction::Add | AssetManageAction::Replace | AssetManageAction::Remove => {
            let ctx = make_tx_ctx(scope, p.tx_id, false);
            let op = build_asset_mutation_op(
                engine,
                ws_id,
                ctx,
                p.action,
                p.movie.as_deref(),
                p.uri.as_ref(),
                p.payload_base64_or_utf8.as_deref(),
                p.source_path.as_deref(),
                p.mime_hint.as_deref(),
                p.width,
                p.height,
                req_id,
            )?;
            let asset_uri_kind = match &op {
                MutationOp::AssetManage(
                    AssetManageOp::CreateSound { .. } | AssetManageOp::ReplaceSound { .. },
                ) => Some(Some(AssetUriKind::Sound)),
                MutationOp::AssetManage(
                    AssetManageOp::CreateBitmapPng { .. }
                    | AssetManageOp::CreateBitmapRgba { .. }
                    | AssetManageOp::ReplaceBitmapPng { .. }
                    | AssetManageOp::ReplaceBitmapRgba { .. },
                ) => Some(Some(AssetUriKind::Bitmap)),
                MutationOp::AssetManage(
                    AssetManageOp::CreateBinary { .. } | AssetManageOp::ReplaceBinary { .. },
                ) => Some(None),
                _ => None,
            };
            let res = engine
                .apply_op_with_ctx(ws_id, ctx, op, Some(cancel))
                .map_err(|e| engine_error_to_rpc(e, req_id))?;
            let (out_uri, out_cid, byte_len) = match res.step_outputs.first() {
                Some(MutationStepOutput::Asset {
                    uri,
                    character_id,
                    byte_len,
                }) => {
                    let canonical_uri = match asset_uri_kind {
                        Some(Some(k)) => AfdecUri {
                            movie: uri.movie.clone(),
                            entity: EntityTarget::Asset {
                                kind: k,
                                id: *character_id,
                            },
                        },
                        Some(None) => AfdecUri {
                            movie: uri.movie.clone(),
                            entity: EntityTarget::Binary(*character_id),
                        },
                        None => AfdecUri::from(uri.clone()),
                    };
                    (Some(canonical_uri), Some(*character_id), Some(*byte_len))
                }
                Some(MutationStepOutput::Symbol {
                    uri, character_id, ..
                }) => (Some(AfdecUri::from(uri.clone())), Some(*character_id), None),
                _ => (p.uri, None, None),
            };
            to_json(AssetManageResult {
                uri: out_uri,
                character_id: out_cid,
                byte_len,
                tx_id: res.tx_id,
                revision_id: res.committed.then_some(res.revision_id),
                ..AssetManageResult::default()
            })
        }
    }
}

fn handle_code_list_units(
    engine: &Engine,
    scope: ClientScopeId,
    p: CodeListUnitsParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    let snap_tag = engine
        .snapshot_cursor_tag_with_ctx(ws_id, ctx)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let raw_units = engine
        .code_list_units_detailed_with_ctx(ws_id, ctx, p.movie.as_deref())
        .map_err(|e| engine_error_to_rpc(e, req_id))?;

    let vm_filter = p.vm.map(|v| match v {
        ProtoVmKind::Avm1 => "avm1",
        ProtoVmKind::Avm2 => "avm2",
    });

    let filtered: Vec<ProtoCodeUnitItem> = raw_units
        .into_iter()
        .filter(|u| vm_filter.map_or(true, |vf| u.vm == vf))
        .filter(|u| {
            p.package_prefix
                .as_deref()
                .map_or(true, |pref| u.name.starts_with(pref))
        })
        .filter(|u| match p.filter_obfuscated {
            Some(true) => !u.protection_flags.is_empty() || u.has_raw_blocks,
            Some(false) => u.protection_flags.is_empty() && !u.has_raw_blocks,
            None => true,
        })
        .map(|u| ProtoCodeUnitItem {
            uri: u.uri,
            vm: u.vm,
            name: u.name,
            unit_kind: u.unit_kind,
            content_hash: u.content_hash,
            line_estimate: u.line_estimate,
            bytecode_bytes: u.bytecode_bytes,
            instruction_count: u.instruction_count,
            method_count: u.method_count,
            field_count: u.field_count,
            super_class: u.super_class,
            interfaces: u.interfaces,
            bound_symbols: u.bound_symbols,
            has_raw_blocks: u.has_raw_blocks,
            protection_flags: u.protection_flags,
        })
        .collect();

    let scope_str = format!(
        "code_units:{snap_tag}:{}:{}:{}:{:?}",
        p.movie.as_deref().unwrap_or("*"),
        vm_filter.unwrap_or("*"),
        p.package_prefix.as_deref().unwrap_or("*"),
        p.filter_obfuscated
    );
    let page = paginate_items(filtered, p.cursor.as_deref(), p.limit, &scope_str)?;
    to_json(CodeListUnitsResult {
        units: page.items,
        total_units: page.total_count,
        next_cursor: page.next_cursor,
    })
}

fn handle_code_read(
    engine: &Engine,
    scope: ClientScopeId,
    p: CodeReadParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    let fmt = match p.view {
        ProtoCodeView::Dialect => CodeReadFormat::Decompiled,
        ProtoCodeView::Outline => CodeReadFormat::Outline,
        ProtoCodeView::Ir => CodeReadFormat::IrCfg,
        ProtoCodeView::Bytecode => CodeReadFormat::RawPcode,
    };
    let out = engine
        .code_read_with_ctx(ws_id, ctx, &p.uri, fmt)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;

    let lines: Vec<&str> = out.content.lines().collect();
    let total_lines = lines.len() as u32;
    let (sliced_source, applied_range) = if let Some([start, end]) = p.line_range {
        let s_idx = start.saturating_sub(1) as usize;
        let e_idx = (end as usize).min(lines.len());
        if s_idx >= e_idx {
            (String::new(), Some([start, end]))
        } else {
            (lines[s_idx..e_idx].join("\n"), Some([start, end]))
        }
    } else {
        (out.content, None)
    };

    let xref_hints = if p.include_xref_hints {
        let xreq = GraphXrefRequest {
            uri: p.uri.to_string(),
            direction: XrefDirection::Both,
            depth: 1,
            edge_kinds: Vec::new(),
        };
        engine.graph_xref_with_ctx(ws_id, ctx, &xreq).ok().map(|xr| {
            xr.edges
                .into_iter()
                .take(64)
                .map(|e| ProtoXrefEdge {
                    from: e.from_uri,
                    to: e.to_uri,
                    kind: engine_to_proto_edge_kind(e.kind),
                    hop: e.hop,
                    location_hint: e.location_hint,
                })
                .collect()
        })
    } else {
        None
    };

    let vm = match p.uri.target {
        CodeTarget::As3 { .. } => "avm2",
        CodeTarget::As2(_) => "avm1",
    };

    to_json(CodeReadResult {
        uri: out.uri,
        vm: vm.to_owned(),
        content_hash: out.content_hash,
        view: p.view,
        total_lines,
        bytecode_bytes: out.bytecode_bytes,
        instruction_count: out.instruction_count,
        line_range: applied_range,
        source: sliced_source,
        outline: out.outline.map(convert_code_outline),
        raw_block_count: out.raw_block_count,
        xref_hints,
        diagnostics: Vec::new(),
    })
}

fn convert_code_outline(o: CodeUnitOutline) -> ProtoCodeOutline {
    ProtoCodeOutline {
        unit_kind: o.unit_kind,
        super_class: o.super_class,
        interfaces: o.interfaces,
        bound_symbols: o.bound_symbols,
        members: o
            .members
            .into_iter()
            .map(|m: CodeOutlineMember| ProtoOutlineMember {
                kind: m.kind,
                name: m.name,
                signature: m.signature,
                is_static: m.is_static,
                visibility: m.visibility,
                member_uri: m.member_uri,
                bytecode_bytes: m.bytecode_bytes,
                instruction_count: m.instruction_count,
                line_span: m.line_span,
            })
            .collect(),
    }
}

fn resolve_code_write_effective_uri(
    mode: Option<CodeWriteMode>,
    uri: &CodeUri,
    source: &str,
    req_id: &RpcId,
) -> Result<CodeUri, RpcErrorObject> {
    match (mode, &uri.target) {
        (None, _) => Ok(uri.clone()),
        (Some(CodeWriteMode::ReplaceUnit), CodeTarget::As3 { member: Some(_), .. }) => {
            Err(RpcErrorObject::invalid_params(format!(
                "code.write(mode=replace_unit) cannot target a `#member` URI (`{uri}`); omit `#member` or use `mode=\"replace_member\"`"
            )))
        }
        (Some(CodeWriteMode::ReplaceUnit), _) => Ok(uri.clone()),
        (Some(CodeWriteMode::ReplaceMember), CodeTarget::As2(_)) => {
            Err(RpcErrorObject::invalid_params(format!(
                "code.write(mode=replace_member) is only supported for AVM2 (`as3/`) targets (`{uri}`); AVM1 (`as2/`) units compile at entry granularity"
            )))
        }
        (Some(CodeWriteMode::ReplaceMember), CodeTarget::As3 { member: Some(_), .. }) => {
            Ok(uri.clone())
        }
        (
            Some(CodeWriteMode::ReplaceMember),
            CodeTarget::As3 {
                class_name,
                member: None,
            },
        ) => {
            let err_ctx = ErrorContext {
                uri: Some(uri.to_string()),
                source: Some(source),
                ..ErrorContext::default()
            };
            let decl = afdec_engine::afdec_avm2::parse_method_decl(source)
                .map_err(|d| engine_error_to_rpc_ctx(EngineError::from(d), req_id, &err_ctx))?;
            let short_cls = class_name.rsplit('.').next().unwrap_or(class_name.as_str());
            let base_anchor = match decl.kind {
                afdec_engine::afdec_avm2::ast::MethodKind::Constructor => "constructor".to_owned(),
                afdec_engine::afdec_avm2::ast::MethodKind::Getter => {
                    format!("get:{}", decl.name.as_str())
                }
                afdec_engine::afdec_avm2::ast::MethodKind::Setter => {
                    format!("set:{}", decl.name.as_str())
                }
                afdec_engine::afdec_avm2::ast::MethodKind::Normal => {
                    if decl.name.as_str() == short_cls && !decl.is_static {
                        "constructor".to_owned()
                    } else {
                        decl.name.as_str().to_owned()
                    }
                }
            };
            let anchor = match decl.ns_anchor {
                Some(ns_id) => format!("{base_anchor}@ns{ns_id}"),
                None => base_anchor,
            };
            Ok(CodeUri::as3(&uri.movie, class_name.clone(), Some(anchor)))
        }
    }
}

fn handle_code_write(
    engine: &Engine,
    scope: ClientScopeId,
    p: CodeWriteParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let tx_ctx = make_tx_ctx(scope, p.tx_id, false);
    let effective_uri = resolve_code_write_effective_uri(p.mode, &p.uri, &p.source, req_id)?;

    let code_ctx = ErrorContext {
        uri: Some(effective_uri.to_string()),
        source: Some(&p.source),
        ..ErrorContext::default()
    };
    let op = MutationOp::CodeWrite {
        uri: effective_uri.clone(),
        source: p.source.clone(),
        expected_hash: p.expected_hash,
        deobfuscate_cluster: p.deobfuscate_cluster,
    };
    let res = engine
        .apply_batch_with_options(
            ws_id,
            tx_ctx,
            vec![op],
            ApplyBatchOptions {
                dry_run: p.dry_run,
                verify_reparse: false,
                description: None,
            },
            Some(cancel),
        )
        .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &code_ctx))?;

    let (new_hash, delta) = match res.step_outputs.first() {
        Some(MutationStepOutput::Code {
            content_hash,
            compiled_bytes_delta,
            ..
        }) => (
            content_hash.clone().unwrap_or_default(),
            *compiled_bytes_delta,
        ),
        _ => (String::new(), 0),
    };
    to_json(CodeWriteResult {
        uri: effective_uri,
        new_hash,
        tx_id: res.tx_id,
        revision_id: res.committed.then_some(res.revision_id),
        committed: res.committed,
        dry_run: res.dry_run,
        verify_report: res.verify_report,
        compiled_bytes_delta: delta,
    })
}

fn handle_code_patch_structural(
    engine: &Engine,
    scope: ClientScopeId,
    p: CodePatchStructuralParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let tx_ctx = make_tx_ctx(scope, p.tx_id, false);
    let engine_patch = convert_structural_patch(p.op);
    let patch_ctx = ErrorContext {
        uri: Some(p.uri.to_string()),
        ..ErrorContext::default()
    };
    let res = engine
        .apply_batch_with_options(
            ws_id,
            tx_ctx,
            vec![MutationOp::CodeStructuralPatch {
                uri: p.uri.clone(),
                op: engine_patch,
            }],
            ApplyBatchOptions {
                dry_run: p.dry_run,
                verify_reparse: false,
                description: None,
            },
            Some(cancel),
        )
        .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &patch_ctx))?;

    let (bridge, detail) = match res.step_outputs.first() {
        Some(MutationStepOutput::StructuralPatch {
            created_bridge_name,
            detail,
            ..
        }) => (created_bridge_name.clone(), detail.clone()),
        _ => (None, "applied structural patch".to_owned()),
    };

    to_json(CodePatchStructuralResult {
        uri: p.uri,
        created_bridge_name: bridge,
        detail,
        tx_id: res.tx_id,
        revision_id: res.committed.then_some(res.revision_id),
        committed: res.committed,
        dry_run: res.dry_run,
        verify_report: res.verify_report,
        diff: res.diff.map(convert_semantic_diff),
    })
}

fn handle_code_verify(
    engine: &Engine,
    scope: ClientScopeId,
    p: CodeVerifyParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
    progress: ProgressReporter<'_>,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    progress(
        "code.verify",
        0,
        Some(1),
        &format!(
            "verifying target `{}`",
            p.target.as_deref().unwrap_or("all_movies")
        ),
    );
    let mut rep = engine
        .code_verify_target_with_ctx(ws_id, ctx, p.target.as_deref(), Some(cancel))
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    if rep.ok && p.verify_reparse {
        let rt = engine
            .verify_workspace_roundtrip(ws_id, ctx)
            .map_err(|e| engine_error_to_rpc(e, req_id))?;
        if !rt.ok {
            rep.ok = false;
            for m in &rt.mismatches {
                let uri = m
                    .uri
                    .parse::<AfdecUri>()
                    .unwrap_or_else(|_| AfdecUri::stage("main"));
                rep.diagnostics.push(Diagnostic::error(
                    "SWF_ROUNDTRIP_MISMATCH",
                    uri,
                    format!(
                        "round-trip semantic mismatch on `{}` ({:?}): expected {}, actual {}",
                        m.field, m.category, m.expected, m.actual
                    ),
                ));
            }
        }
    }
    progress(
        "code.verify",
        1,
        Some(1),
        &format!("verified {} unit(s), ok={}", rep.checked_units, rep.ok),
    );
    to_json(rep)
}

fn handle_author_compile_patch_swf(
    engine: &Engine,
    scope: ClientScopeId,
    p: AuthorCompilePatchSwfParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    // Optionally link against explicit workspace, or auto-link if exactly 1 workspace is open
    let host_ws_id = match p.workspace_id {
        Some(id) => Some(id),
        None => {
            let open = engine.list_workspaces();
            if open.len() == 1 { Some(open[0]) } else { None }
        }
    };
    let vm = match p.vm {
        ProtoVmKind::Avm1 => AuthorVmKind::Avm1,
        ProtoVmKind::Avm2 => AuthorVmKind::Avm2,
    };
    let req = PatchCompileRequest {
        vm,
        sources: p
            .sources
            .into_iter()
            .map(|s| PatchSourceFile {
                virtual_path: s.name,
                source: s.source,
            })
            .collect(),
        entry_class: p.entry_class,
        swf_version: p.swf_version.unwrap_or(0),
        compression: map_save_compression(p.compression).unwrap_or(AuthorCompression::Zlib),
        target_movie: p.target_movie,
        abc_name: None,
    };

    let out = engine
        .compile_patch_swf_with_ctx(host_ws_id, ctx, &req)
        .map_err(|e| engine_error_to_rpc(e, req_id))?;
    let byte_len = out.swf_bytes.len();

    let (swf_base64, out_path) = if let Some(path_str) = p.out_path {
        let path = PathBuf::from(&path_str);
        afdec_engine::afdec_author::output::write_atomic(&path, &out.swf_bytes).map_err(|e| {
            RpcErrorObject::from_proto(
                format!("ContainerCorrupt: failed to write patch SWF: {e}"),
                ProtoErrorData::ContainerCorrupt {
                    path: Some(path_str.clone()),
                    byte_offset: None,
                    detail: e.to_string(),
                },
            )
        })?;
        (None, Some(path_str))
    } else {
        (Some(encode_base64(&out.swf_bytes)), None)
    };

    to_json(AuthorCompilePatchSwfResult {
        swf_base64,
        out_path,
        byte_len,
        compile_ms: out.compile_and_verify_ms,
        compiled_classes: out.compiled_classes,
        verify_report: out.verify_report,
    })
}

fn handle_visual_read_vg(
    engine: &Engine,
    scope: ClientScopeId,
    p: VisualReadVgParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    let fmt = match p.format {
        ProtoVgFormat::AfdecVg => VgFormat::AfdecVg,
        ProtoVgFormat::Svg => VgFormat::Svg,
    };
    let vg_ctx = ErrorContext {
        uri: Some(p.uri.to_string()),
        ..ErrorContext::default()
    };
    let out = engine
        .visual_read_vg_with_ctx(ws_id, ctx, &p.uri, fmt)
        .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &vg_ctx))?;
    let spec_or_svg = match p.format {
        ProtoVgFormat::AfdecVg => serde_json::to_value(&out.spec).unwrap_or(Value::Null),
        ProtoVgFormat::Svg => Value::String(out.svg.unwrap_or_default()),
    };
    to_json(VisualReadVgResult {
        uri: out.uri,
        format: p.format,
        spec_or_svg,
        bounds_px: out.bounds_px,
        scaling_grid_px: out.scaling_grid_px,
    })
}

fn handle_visual_write_vg(
    engine: &Engine,
    scope: ClientScopeId,
    p: VisualWriteVgParams,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let tx_ctx = make_tx_ctx(scope, p.tx_id, false);
    let movie_alias = resolve_movie_alias(
        engine,
        ws_id,
        tx_ctx,
        p.movie
            .as_deref()
            .or(p.target_uri.as_ref().map(|u| u.movie.as_str())),
        req_id,
    )?;
    let vg_ctx = ErrorContext {
        uri: p.target_uri.as_ref().map(ToString::to_string),
        ..ErrorContext::default()
    };
    let op = build_visual_write_op(
        movie_alias,
        p.target_uri,
        p.format,
        p.spec_or_svg,
        p.planar_weld,
    )?;
    let res = engine
        .apply_op_with_ctx(ws_id, tx_ctx, op, Some(cancel))
        .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &vg_ctx))?;

    let vis = match res.step_outputs.first() {
        Some(MutationStepOutput::Visual(v)) => v,
        _ => {
            return Err(RpcErrorObject::internal_error(
                "unexpected step output from VisualWriteVg",
            ));
        }
    };
    to_json(VisualWriteVgResult {
        uri: vis.uri.clone(),
        character_id: vis.character_id,
        bounds_px: vis.bounds_px,
        quad_curve_count: vis.quad_curve_count,
        tx_id: res.tx_id,
        revision_id: res.committed.then_some(res.revision_id),
        committed: res.committed,
    })
}

fn convert_proto_render_target(
    engine: &Engine,
    ws_id: WorkspaceId,
    ctx: TxContext,
    target: ProtoRenderTarget,
    req_id: &RpcId,
) -> Result<RenderTarget, RpcErrorObject> {
    match target {
        ProtoRenderTarget::Stage { movie, frame } => {
            let alias = resolve_movie_alias(engine, ws_id, ctx, movie.as_deref(), req_id)?;
            Ok(RenderTarget::Stage {
                movie: alias,
                frame: frame.max(1),
            })
        }
        ProtoRenderTarget::Symbol { uri, frame } => Ok(RenderTarget::Symbol {
            uri,
            frame: frame.max(1),
        }),
        ProtoRenderTarget::ButtonState { uri, state } => Ok(RenderTarget::ButtonState {
            uri,
            state: match state {
                ProtoButtonState::Up => ButtonStateKind::Up,
                ProtoButtonState::Over => ButtonStateKind::Over,
                ProtoButtonState::Down => ButtonStateKind::Down,
                ProtoButtonState::Hit => ButtonStateKind::Hit,
            },
        }),
    }
}

fn build_default_render_request(
    engine: &Engine,
    ws_id: WorkspaceId,
    ctx: TxContext,
    target: ProtoRenderTarget,
    scale: f32,
    req_id: &RpcId,
) -> Result<RenderRequest, RpcErrorObject> {
    let rt = convert_proto_render_target(engine, ws_id, ctx, target, req_id)?;
    Ok(RenderRequest {
        target: rt,
        scale,
        region_px: None,
        padding_px: 4.0,
        background: None,
        isolate_child_path: None,
        debug_overlay: None,
    })
}

fn handle_visual_render(
    engine: &Engine,
    scope: ClientScopeId,
    p: VisualRenderParams,
    is_mcp: bool,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Result<DispatchedToolOutput, RpcErrorObject> {
    if cancel.is_cancelled() {
        return Err(RpcErrorObject::cancelled(req_id.clone()));
    }
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    let target = convert_proto_render_target(engine, ws_id, ctx, p.target, req_id)?;
    let target_label = match &target {
        RenderTarget::Stage { movie, frame } => format!("swf://{movie}/stage@frame={frame}"),
        RenderTarget::Symbol { uri, frame } => format!("{uri}@frame={frame}"),
        RenderTarget::ButtonState { uri, state } => format!("{uri}@state={state:?}"),
    };
    let render_ctx = ErrorContext {
        uri: Some(target_label.clone()),
        render_target: Some(target_label),
        ..ErrorContext::default()
    };
    let req = RenderRequest {
        target,
        scale: p.scale,
        region_px: p.region_px,
        padding_px: p.padding_px,
        background: p.background,
        isolate_child_path: p.isolate_child_path,
        debug_overlay: p.debug_overlay.map(|d: ProtoDebugOverlay| DebugOverlayOptions {
            show_bounds: d.show_bounds,
            show_labels: d.show_labels,
            show_origin_crosshair: d.show_origin_crosshair,
            grid_step_px: d.grid_step_px,
        }),
    };
    let (
        width_px,
        height_px,
        world_bounds_px,
        raw_child_boxes,
        png_bytes,
        render_ms,
        frame_bounds,
        total_frames,
        sheet_grid,
        sampled_from,
    ) = if let Some(ref frames_spec) = p.frames {
        let sheet = engine
            .visual_render_sheet_with_ctx(
                ws_id,
                ctx,
                &req,
                frames_spec,
                p.max_side_px,
                p.checkerboard,
            )
            .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &render_ctx))?;
        (
            sheet.width_px,
            sheet.height_px,
            sheet.union_world_bounds_px,
            sheet.first_frame_child_boxes,
            sheet.png_bytes,
            sheet.render_ms,
            sheet.frame_bounds,
            Some(sheet.total_frames),
            Some(sheet.sheet_grid),
            sheet.sampled_from,
        )
    } else {
        let out = engine
            .visual_render_with_ctx(ws_id, ctx, &req)
            .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &render_ctx))?;
        let use_checker = p.checkerboard && req.background.is_none();
        let (fw, fh, fpng) = if p.max_side_px.is_some() || use_checker {
            postprocess_single_render_png(
                &out.rgba_pixels,
                out.width_px,
                out.height_px,
                p.max_side_px,
                use_checker,
            )
            .map_err(|e| engine_error_to_rpc_ctx(EngineError::from(e), req_id, &render_ctx))?
        } else {
            (out.width_px, out.height_px, out.png_bytes)
        };
        (
            fw,
            fh,
            out.world_bounds_px,
            out.child_boxes,
            fpng,
            out.render_ms,
            Vec::new(),
            None,
            None,
            None,
        )
    };

    if let Some(ref path_str) = p.out_path {
        let path = PathBuf::from(path_str);
        afdec_engine::afdec_author::output::write_atomic(&path, &png_bytes).map_err(|e| {
            RpcErrorObject::from_proto(
                format!("RenderFailed: failed to write PNG `{path_str}`: {e}"),
                ProtoErrorData::RenderFailed {
                    target: path_str.clone(),
                    reason: e.to_string(),
                },
            )
        })?;
    }

    let child_boxes: Vec<ProtoChildBoxInfo> = raw_child_boxes
        .into_iter()
        .map(|cb| ProtoChildBoxInfo {
            depth: cb.depth,
            character_id: cb.character_id,
            uri: cb.uri,
            kind: cb.kind.map(|k| symbol_kind_str(k).to_owned()),
            instance_name: cb.instance_name,
            bounds_world_px: cb.bounds_world_px,
            bounds_image_px: cb.bounds_image_px,
            clipped_by_depth: cb.clipped_by_depth,
        })
        .collect();

    if is_mcp {
        let png_b64 = encode_base64(&png_bytes);
        let meta = VisualRenderResult {
            width_px,
            height_px,
            world_bounds_px,
            child_boxes,
            png_base64_or_path: p
                .out_path
                .clone()
                .unwrap_or_else(|| "<attached as image/png content block>".to_owned()),
            is_path: p.out_path.is_some(),
            render_ms,
            frame_bounds,
            total_frames,
            sheet_grid,
            sampled_from,
        };
        Ok(DispatchedToolOutput {
            json_result: to_json(meta)?,
            mcp_image_png_base64: Some(png_b64),
        })
    } else {
        let (png_base64_or_path, is_path) = match p.out_path {
            Some(path_str) => (path_str, true),
            None => (encode_base64(&png_bytes), false),
        };
        let wire = VisualRenderResult {
            width_px,
            height_px,
            world_bounds_px,
            child_boxes,
            png_base64_or_path,
            is_path,
            render_ms,
            frame_bounds,
            total_frames,
            sheet_grid,
            sampled_from,
        };
        Ok(DispatchedToolOutput {
            json_result: to_json(wire)?,
            mcp_image_png_base64: None,
        })
    }
}

fn handle_visual_measure_bounds(
    engine: &Engine,
    scope: ClientScopeId,
    p: VisualMeasureBoundsParams,
    req_id: &RpcId,
) -> Result<Value, RpcErrorObject> {
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
    let mb_ctx = ErrorContext {
        uri: Some(p.uri.to_string()),
        render_target: Some(p.uri.to_string()),
        ..ErrorContext::default()
    };
    let req = MeasureBoundsRequest {
        uri: p.uri,
        frame: p.frame,
        override_text: p.override_text,
    };
    let out = engine
        .visual_measure_bounds_with_ctx(ws_id, ctx, &req)
        .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &mb_ctx))?;
    let child_boxes: Vec<ProtoChildBoxInfo> = out
        .child_boxes
        .into_iter()
        .map(|cb| ProtoChildBoxInfo {
            depth: cb.depth,
            character_id: cb.character_id,
            uri: cb.uri,
            kind: cb.kind.map(|k| symbol_kind_str(k).to_owned()),
            instance_name: cb.instance_name,
            bounds_world_px: cb.bounds_world_px,
            bounds_image_px: cb.bounds_image_px,
            clipped_by_depth: cb.clipped_by_depth,
        })
        .collect();
    to_json(VisualMeasureBoundsResult {
        bounds_px: out.bounds_px,
        text_lines: out.text_lines,
        text_measured_width_px: out.text_measured_width_px,
        text_measured_height_px: out.text_measured_height_px,
        text_overflows_box: out.text_overflows_box,
        child_boxes,
    })
}

fn convert_component_summary(
    c: afdec_engine::afdec_render::ComponentSnapshot,
) -> ProtoComponentSummary {
    ProtoComponentSummary {
        component_id: c.component_id,
        parent_path: c.parent_path,
        depth: c.depth,
        paint_order: c.paint_order,
        character_id: c.character_id,
        symbol_uri: c.symbol_uri,
        symbol_kind: c.symbol_kind.map(|k| symbol_kind_str(k).to_owned()),
        instance_name: c.instance_name,
        bounds_world_px: c.bounds_world_px,
        effective_alpha: c.effective_alpha,
        blend_mode: format!("{:?}", c.blend_mode).to_ascii_lowercase(),
    }
}

fn convert_visual_diff_report(
    report: StructuredVisualDiffReport,
    level: DetailLevel,
    diff_png_override: Option<(String, bool)>,
) -> VisualDiffResult {
    let added_count = report.added_components.len();
    let removed_count = report.removed_components.len();
    let (diff_png_base64_or_path, is_path) = match diff_png_override {
        Some((s, p)) => (Some(s), p),
        None => (report.diff_png_bytes.as_deref().map(encode_base64), false),
    };
    let mut out = VisualDiffResult {
        detail_level: level,
        width_px: report.width_px,
        height_px: report.height_px,
        scale: report.scale,
        viewport_world_bounds_px: report.viewport_world_bounds_px,
        identical_pixels: report.identical_pixels,
        changed_pixel_count: report.changed_pixel_count,
        total_pixel_count: report.total_pixel_count,
        changed_ratio: report.changed_ratio,
        max_channel_delta: report.max_channel_delta,
        changed_bounds_px: report.changed_bounds_px,
        has_structural_changes: report.has_structural_changes,
        added_count,
        removed_count,
        added_components: report
            .added_components
            .into_iter()
            .map(convert_component_summary)
            .collect(),
        removed_components: report
            .removed_components
            .into_iter()
            .map(convert_component_summary)
            .collect(),
        geometry_changes: report
            .geometry_changes
            .into_iter()
            .map(|g| ProtoGeometryChange {
                component_id: g.component_id,
                parent_path: g.parent_path,
                instance_name: g.instance_name,
                character_id: g.character_id,
                bounds_before_px: g.bounds_before_px,
                bounds_after_px: g.bounds_after_px,
                dx_px: g.dx_px,
                dy_px: g.dy_px,
                dw_px: g.dw_px,
                dh_px: g.dh_px,
                delta_rotation_deg: g.delta_rotation_deg,
                translated: g.translated,
                resized: g.resized,
                rotated_or_skewed: g.rotated_or_skewed,
            })
            .collect(),
        appearance_changes: report
            .appearance_changes
            .into_iter()
            .map(|a| ProtoAppearanceChange {
                component_id: a.component_id,
                parent_path: a.parent_path,
                instance_name: a.instance_name,
                character_id_before: a.character_id_before,
                character_id_after: a.character_id_after,
                character_changed: a.character_changed,
                symbol_content_changed: a.symbol_content_changed,
                alpha_before: a.alpha_before,
                alpha_after: a.alpha_after,
                alpha_changed: a.alpha_changed,
                color_transform_changed: a.color_transform_changed,
                blend_mode_before: format!("{:?}", a.blend_mode_before).to_ascii_lowercase(),
                blend_mode_after: format!("{:?}", a.blend_mode_after).to_ascii_lowercase(),
                blend_mode_changed: a.blend_mode_changed,
                filters_changed: a.filters_changed,
                clip_changed: a.clip_changed,
            })
            .collect(),
        text_changes: report
            .text_changes
            .into_iter()
            .map(|t| ProtoTextChange {
                component_id: t.component_id,
                parent_path: t.parent_path,
                instance_name: t.instance_name,
                character_id: t.character_id,
                is_dynamic: t.is_dynamic,
                text_before: t.text_before,
                text_after: t.text_after,
                text_changed: t.text_changed,
                font_size_changed: t.font_size_changed,
                color_changed: t.color_changed,
                lines_before: t.lines_before,
                lines_after: t.lines_after,
                overflows_before: t.overflows_before,
                overflows_after: t.overflows_after,
                overflow_changed: t.overflow_changed,
                newly_overflowing: t.newly_overflowing,
            })
            .collect(),
        occlusion_and_order_changes: report
            .occlusion_and_order_changes
            .into_iter()
            .map(|o| ProtoOcclusionChange {
                kind: match o.kind {
                    OcclusionChangeKind::OcclusionFlipped => "occlusion_flipped",
                    OcclusionChangeKind::NewOverlapOcclusion => "new_overlap_occlusion",
                    OcclusionChangeKind::OverlapResolved => "overlap_resolved",
                    OcclusionChangeKind::OrderFlippedDisjoint => "order_flipped_disjoint",
                }
                .to_owned(),
                parent_path: o.parent_path,
                component_a: o.component_a,
                component_b: o.component_b,
                order_flipped: o.order_flipped,
                active_occlusion_changed: o.active_occlusion_changed,
                occluding_component_before: o.occluding_component_before,
                occluded_component_before: o.occluded_component_before,
                occluding_component_after: o.occluding_component_after,
                occluded_component_after: o.occluded_component_after,
                overlap_area_after_px2: o.overlap_area_after_px2,
            })
            .collect(),
        diff_png_base64_or_path,
        is_path,
        diff_ms: report.diff_ms,
    };
    out.project_detail(level);
    out
}

fn handle_visual_diff(
    engine: &Engine,
    scope: ClientScopeId,
    p: VisualDiffParams,
    is_mcp: bool,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Result<DispatchedToolOutput, RpcErrorObject> {
    if cancel.is_cancelled() {
        return Err(RpcErrorObject::cancelled(req_id.clone()));
    }
    let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
    let ctx = make_tx_ctx(scope, p.tx_id, false);
    let before_sel = if let Some(tid) = p.from_tx_id {
        SnapshotSelector::Transaction(tid)
    } else if let Some(rev) = p.from_revision {
        SnapshotSelector::Revision(rev)
    } else {
        SnapshotSelector::BaselineOfContext
    };
    let after_sel = if let Some(tid) = p.to_tx_id {
        SnapshotSelector::Transaction(tid)
    } else if let Some(rev) = p.to_revision {
        SnapshotSelector::Revision(rev)
    } else {
        SnapshotSelector::ActiveContext
    };

    let default_target = || ProtoRenderTarget::Stage {
        movie: None,
        frame: 1,
    };
    let before_proto = p
        .before_target
        .or_else(|| p.target.clone())
        .unwrap_or_else(default_target);
    let after_proto = p.after_target.or(p.target).unwrap_or_else(default_target);

    // Cap effective render scale when `max_side_px` is requested so large stages never blow memory/payload budgets.
    let mut effective_scale = if p.scale.is_finite() && p.scale > 0.0 {
        p.scale
    } else {
        1.0
    };
    if let Some(limit) = p.max_side_px.filter(|&l| l >= 16) {
        let max_world_dim: Option<f32> = if let Some(r) = p.region_px {
            Some(r.w.abs().max(r.h.abs()))
        } else {
            match &after_proto {
                ProtoRenderTarget::Stage { movie, .. } => {
                    let alias = resolve_movie_alias(engine, ws_id, ctx, movie.as_deref(), req_id)?;
                    engine
                        .with_workspace_graph_ctx(ws_id, ctx, |ws| {
                            Ok(ws.movie_by_alias(&alias).ok().map(|m| {
                                let fs = m.container.header.frame_size;
                                let w = (fs.x_max.0 - fs.x_min.0) as f32 / 20.0;
                                let h = (fs.y_max.0 - fs.y_min.0) as f32 / 20.0;
                                w.abs().max(h.abs())
                            }))
                        })
                        .ok()
                        .flatten()
                }
                ProtoRenderTarget::Symbol { uri, frame } => engine
                    .visual_measure_bounds_with_ctx(
                        ws_id,
                        ctx,
                        &MeasureBoundsRequest {
                            uri: uri.clone(),
                            frame: Some((*frame).max(1)),
                            override_text: None,
                        },
                    )
                    .ok()
                    .map(|mb| mb.bounds_px)
                    .map(|b| b.w.abs().max(b.h.abs()) + 8.0),
                ProtoRenderTarget::ButtonState { uri, .. } => engine
                    .visual_measure_bounds_with_ctx(
                        ws_id,
                        ctx,
                        &MeasureBoundsRequest {
                            uri: uri.clone(),
                            frame: Some(1),
                            override_text: None,
                        },
                    )
                    .ok()
                    .map(|mb| mb.bounds_px)
                    .map(|b| b.w.abs().max(b.h.abs()) + 8.0),
            }
        };
        if let Some(dim) = max_world_dim.filter(|&d| d > 1.0) {
            let cap_scale = ((limit as f32) / dim).clamp(0.05, effective_scale);
            if cap_scale < effective_scale {
                effective_scale = cap_scale;
            }
        }
    }

    let mut before_req = build_default_render_request(
        engine,
        ws_id,
        ctx,
        before_proto,
        effective_scale,
        req_id,
    )?;
    before_req.region_px = p.region_px;
    before_req.isolate_child_path = p.isolate_child_path.clone();

    let mut after_req = build_default_render_request(
        engine,
        ws_id,
        ctx,
        after_proto,
        effective_scale,
        req_id,
    )?;
    after_req.region_px = p.region_px;
    after_req.isolate_child_path = p.isolate_child_path;

    let mut opts = VisualDiffOptions::default();
    if let Some(eps) = p.epsilon_px {
        opts.epsilon_px = eps.max(0.0);
    }
    if let Some(th) = p.channel_delta_threshold {
        opts.channel_delta_threshold = th;
    }
    opts.align_viewport = p.align_viewport;
    opts.emit_diff_png = p.emit_diff_png || p.out_path.is_some();

    let report = engine
        .visual_diff_with_ctx(
            ws_id,
            ctx,
            before_sel,
            after_sel,
            &VisualDiffRequest {
                before: before_req,
                after: after_req,
                options: opts,
            },
        )
        .map_err(|e| engine_error_to_rpc(e, req_id))?;

    if let (Some(ref path_str), Some(ref png_bytes)) = (&p.out_path, &report.diff_png_bytes) {
        let path = PathBuf::from(path_str);
        afdec_engine::afdec_author::output::write_atomic(&path, png_bytes).map_err(|e| {
            RpcErrorObject::from_proto(
                format!("RenderFailed: failed to write diff PNG `{path_str}`: {e}"),
                ProtoErrorData::RenderFailed {
                    target: path_str.clone(),
                    reason: e.to_string(),
                },
            )
        })?;
    }

    let raw_png_b64 = if is_mcp {
        report.diff_png_bytes.as_deref().map(encode_base64)
    } else {
        None
    };
    let override_loc = match (&p.out_path, is_mcp, report.diff_png_bytes.is_some()) {
        (Some(path_str), _, true) => Some((path_str.clone(), true)),
        (None, true, true) => Some(("<attached as image/png content block>".to_owned(), false)),
        _ => None,
    };
    let wire = convert_visual_diff_report(report, p.detail_level, override_loc);
    Ok(DispatchedToolOutput {
        json_result: to_json(wire)?,
        mcp_image_png_base64: raw_png_b64,
    })
}

// ============================================================================
// Error Mapping (`EngineError` -> `-32001`..`-32099` with spec §5 `error.data`)
// ============================================================================

#[derive(Debug, Default)]
struct ErrorContext<'a> {
    path: Option<String>,
    uri: Option<String>,
    source: Option<&'a str>,
    current_state: Option<String>,
    requested_action: Option<String>,
    render_target: Option<String>,
}

pub fn engine_error_to_rpc(err: EngineError, req_id: &RpcId) -> RpcErrorObject {
    engine_error_to_rpc_ctx(err, req_id, &ErrorContext::default())
}

fn engine_error_to_rpc_ctx(
    err: EngineError,
    req_id: &RpcId,
    ctx: &ErrorContext<'_>,
) -> RpcErrorObject {
    let msg = format!("{}: {err}", err.code().name());
    let data = match err {
        EngineError::ContainerCorrupt(detail) => ProtoErrorData::ContainerCorrupt {
            path: ctx.path.clone(),
            byte_offset: extract_byte_offset_hint(&detail),
            detail,
        },
        EngineError::WorkspaceNotFound(id) => ProtoErrorData::WorkspaceNotFound {
            workspace_id: Some(id.0),
        },
        EngineError::UriNotFound { uri, suggestions } => {
            ProtoErrorData::UriNotFound { uri, suggestions }
        }
        EngineError::OptimisticLockMismatch {
            uri,
            expected_hash,
            actual_hash,
        } => ProtoErrorData::OptimisticLockMismatch {
            uri,
            expected_hash,
            actual_hash,
        },
        EngineError::AmbiguousUri { uri, candidates } => ProtoErrorData::AmbiguousUri {
            query: uri,
            candidates,
        },
        EngineError::DialectSyntax {
            line,
            column,
            expected,
            found,
            message,
            ..
        } => {
            let snippet = ctx.source.and_then(|src| {
                src.lines()
                    .nth(line.saturating_sub(1) as usize)
                    .map(|l| l.trim().to_owned())
            });
            ProtoErrorData::DialectSyntaxError {
                uri: ctx.uri.clone(),
                line,
                column,
                expected,
                found,
                snippet,
                message,
            }
        }
        EngineError::SymbolResolution {
            line,
            symbol,
            candidate_namespaces,
            message,
            ..
        } => ProtoErrorData::SymbolResolutionError {
            uri: ctx.uri.clone(),
            line,
            symbol,
            candidate_namespaces,
            message,
        },
        EngineError::TxStateConflict(detail) => ProtoErrorData::TxStateConflict {
            current_state: ctx
                .current_state
                .clone()
                .unwrap_or_else(|| "conflict".to_owned()),
            requested_action: ctx
                .requested_action
                .clone()
                .unwrap_or_else(|| "tx_op".to_owned()),
            detail,
        },
        EngineError::VerificationFailed { report } => ProtoErrorData::VerificationFailed {
            verify_report: report,
        },
        EngineError::TopologyInvariantViolation(detail) => {
            ProtoErrorData::TopologyInvariantViolation {
                cycle_or_conflict_ids: Vec::new(),
                detail,
            }
        }
        EngineError::VisualGeometry(detail) => ProtoErrorData::VisualGeometryError {
            uri: ctx.uri.clone(),
            primitive_index: None,
            detail,
        },
        EngineError::RenderFailed(reason) => ProtoErrorData::RenderFailed {
            target: ctx
                .render_target
                .clone()
                .or_else(|| ctx.uri.clone())
                .unwrap_or_else(|| "render".to_owned()),
            reason,
        },
        EngineError::Cancelled => ProtoErrorData::Cancelled {
            request_id: req_id.clone(),
        },
    };
    RpcErrorObject::from_proto(msg, data)
}

fn extract_byte_offset_hint(detail: &str) -> Option<usize> {
    let marker = "offset ";
    let pos = detail.find(marker)?;
    let tail = &detail[pos + marker.len()..];
    let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<usize>().ok()
    }
}

// ============================================================================
// Conversion & Resolution Helpers
// ============================================================================

fn parse_params<T: DeserializeOwned>(val: Value) -> Result<T, RpcErrorObject> {
    serde_json::from_value(val).map_err(|e| RpcErrorObject::invalid_params(e.to_string()))
}

fn to_json<T: serde::Serialize>(val: T) -> Result<Value, RpcErrorObject> {
    serde_json::to_value(val).map_err(|e| RpcErrorObject::internal_error(e.to_string()))
}

/// Resolves `workspace_id`, defaulting to the sole open workspace when omitted (`docs/spec/05` §3).
fn resolve_workspace_id(
    engine: &Engine,
    requested: Option<WorkspaceId>,
) -> Result<WorkspaceId, RpcErrorObject> {
    if let Some(id) = requested {
        return Ok(id);
    }
    let open = engine.list_workspaces();
    match open.len() {
        1 => Ok(open[0]),
        0 => Err(RpcErrorObject::from_proto(
            "WorkspaceNotFound: no workspace is currently open",
            ProtoErrorData::WorkspaceNotFound { workspace_id: None },
        )),
        _ => Err(RpcErrorObject::from_proto(
            "AmbiguousUri: multiple workspaces open; specify `workspace_id` explicitly",
            ProtoErrorData::AmbiguousUri {
                query: "workspace_id".to_owned(),
                candidates: open.into_iter().map(|id| id.0.to_string()).collect(),
            },
        )),
    }
}

/// Resolves a movie alias, inferring the sole mounted movie when `requested` is `None`.
fn resolve_movie_alias(
    engine: &Engine,
    ws_id: WorkspaceId,
    ctx: TxContext,
    requested: Option<&str>,
    req_id: &RpcId,
) -> Result<String, RpcErrorObject> {
    if let Some(alias) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(alias.to_owned());
    }
    engine
        .with_workspace_graph_ctx(ws_id, ctx, |ws: &WorkspaceGraph| {
            if ws.movie_order.len() == 1 {
                let mid = ws.movie_order[0];
                if let Some(m) = ws.movies.get(&mid) {
                    return Ok(m.alias.clone());
                }
            }
            let candidates: Vec<String> = ws
                .movie_order
                .iter()
                .filter_map(|mid| ws.movies.get(mid).map(|m| m.alias.clone()))
                .collect();
            Err(EngineError::AmbiguousUri {
                uri: "movie".to_owned(),
                candidates,
            })
        })
        .map_err(|e| engine_error_to_rpc(e, req_id))
}

#[allow(clippy::too_many_arguments)]
fn build_symbol_edit(
    engine: &Engine,
    ws_id: WorkspaceId,
    ctx: TxContext,
    action: SymbolMutateAction,
    movie: Option<String>,
    uri: Option<SymbolUri>,
    spec: SymbolMutationSpec,
    req_id: &RpcId,
) -> Result<MutationOp, RpcErrorObject> {
    let mut timeline_ops = Vec::new();
    let target = match action {
        SymbolMutateAction::Create => SymbolEditTarget::NewSprite {
            movie_alias: resolve_movie_alias(
                engine,
                ws_id,
                ctx,
                movie.as_deref().or(uri.as_ref().map(|u| u.movie.as_str())),
                req_id,
            )?,
            frame_count: spec.frame_count.unwrap_or(1),
        },
        SymbolMutateAction::Update => {
            let uri = uri.ok_or_else(|| {
                RpcErrorObject::invalid_params("scene.mutate_symbol(update) requires `uri`")
            })?;
            if spec == SymbolMutationSpec::default() {
                return Err(RpcErrorObject::invalid_params(
                    "scene.mutate_symbol(update) received empty `spec`",
                ));
            }
            if let Some(frame_count) = spec.frame_count {
                timeline_ops.push(TimelineMutationOp::SetFrameCount {
                    frame_count,
                    extend_active_tracks: spec.extend_active_tracks,
                });
            }
            SymbolEditTarget::Existing { uri }
        }
        SymbolMutateAction::Delete => {
            let uri = uri.ok_or_else(|| {
                RpcErrorObject::invalid_params("scene.mutate_symbol(delete) requires `uri`")
            })?;
            return Ok(MutationOp::SceneMutateSymbol(SceneSymbolOp::DeleteSymbol {
                uri,
            }));
        }
    };
    timeline_ops.extend(convert_timeline_ops(&spec.timeline_ops)?);
    Ok(MutationOp::SceneMutateSymbol(SceneSymbolOp::Configure {
        target,
        as3_class: if spec.clear_as3_class {
            Some(String::new())
        } else {
            spec.as3_class
        },
        export_name: if spec.clear_export_name {
            Some(String::new())
        } else {
            spec.export_name
        },
        scaling_grid_px: spec.scaling_grid_px,
        clear_scaling_grid: spec.clear_scaling_grid,
        timeline_ops,
    }))
}

fn convert_batch_op(
    engine: &Engine,
    ws_id: WorkspaceId,
    ctx: TxContext,
    op: BatchOp,
    req_id: &RpcId,
) -> Result<MutationOp, RpcErrorObject> {
    match op {
        BatchOp::CodeWrite {
            uri,
            source,
            expected_hash,
            deobfuscate_cluster,
            mode,
        } => {
            let effective_uri = resolve_code_write_effective_uri(mode, &uri, &source, req_id)?;
            Ok(MutationOp::CodeWrite {
                uri: effective_uri,
                source,
                expected_hash,
                deobfuscate_cluster,
            })
        }
        BatchOp::CodePatchStructural { uri, patch } => Ok(MutationOp::CodeStructuralPatch {
            uri,
            op: convert_structural_patch(patch),
        }),
        BatchOp::SceneMutateSymbol {
            movie,
            action,
            uri,
            spec,
        } => build_symbol_edit(engine, ws_id, ctx, action, movie, uri, spec, req_id),
        BatchOp::VisualWriteVg {
            movie,
            target_uri,
            format,
            spec_or_svg,
            planar_weld,
        } => {
            let movie_alias = resolve_movie_alias(
                engine,
                ws_id,
                ctx,
                movie
                    .as_deref()
                    .or(target_uri.as_ref().map(|u| u.movie.as_str())),
                req_id,
            )?;
            build_visual_write_op(movie_alias, target_uri, format, spec_or_svg, planar_weld)
        }
        BatchOp::AssetManage {
            action,
            movie,
            uri,
            payload_base64_or_utf8,
            source_path,
            mime_hint,
            width,
            height,
        } => build_asset_mutation_op(
            engine,
            ws_id,
            ctx,
            action,
            movie.as_deref(),
            uri.as_ref(),
            payload_base64_or_utf8.as_deref(),
            source_path.as_deref(),
            mime_hint.as_deref(),
            width,
            height,
            req_id,
        ),
    }
}

fn convert_timeline_ops(
    ops: &[ProtoTimelineMutationOp],
) -> Result<Vec<TimelineMutationOp>, RpcErrorObject> {
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        let converted = match op {
            ProtoTimelineMutationOp::AddTrack {
                depth,
                character_id,
                instance_name,
                start_frame,
                end_frame,
                clip_depth,
                initial_keyframe,
            } => TimelineMutationOp::AddTrack {
                depth: *depth,
                character_id: *character_id,
                instance_name: instance_name.clone(),
                start_frame: *start_frame,
                end_frame: *end_frame,
                clip_depth: *clip_depth,
                initial_keyframe: match initial_keyframe {
                    Some(kf) => proto_to_engine_keyframe(kf)?,
                    None => TrackKeyframe::empty(*start_frame),
                },
            },
            ProtoTimelineMutationOp::ReplaceTrack {
                depth,
                replace_frame,
                end_frame,
                new_character_id,
                override_keyframe,
            } => TimelineMutationOp::ReplaceTrack {
                depth: *depth,
                replace_frame: *replace_frame,
                end_frame: *end_frame,
                new_character_id: *new_character_id,
                override_keyframe: match override_keyframe {
                    Some(kf) => proto_to_engine_keyframe(kf)?,
                    None => TrackKeyframe::empty(*replace_frame),
                },
            },
            ProtoTimelineMutationOp::RemoveTrack { track_id } => {
                TimelineMutationOp::RemoveTrack {
                    track_id: *track_id,
                }
            }
            ProtoTimelineMutationOp::RenameInstance { track_id, new_name } => {
                TimelineMutationOp::RenameInstance {
                    track_id: *track_id,
                    new_name: new_name.clone(),
                }
            }
            ProtoTimelineMutationOp::SetKeyframe { track_id, keyframe } => {
                TimelineMutationOp::SetKeyframe {
                    track_id: *track_id,
                    keyframe: proto_to_engine_keyframe(keyframe)?,
                }
            }
            ProtoTimelineMutationOp::SetClipDepth {
                track_id,
                clip_depth,
            } => TimelineMutationOp::SetClipDepth {
                track_id: *track_id,
                clip_depth: *clip_depth,
            },
            ProtoTimelineMutationOp::SetFrameCount {
                frame_count,
                extend_active_tracks,
            } => TimelineMutationOp::SetFrameCount {
                frame_count: *frame_count,
                extend_active_tracks: *extend_active_tracks,
            },
            ProtoTimelineMutationOp::ExtendTrack {
                track_id,
                new_end_frame,
            } => TimelineMutationOp::ExtendTrack {
                track_id: *track_id,
                new_end_frame: *new_end_frame,
            },
            ProtoTimelineMutationOp::RemoveKeyframe { track_id, frame } => {
                TimelineMutationOp::RemoveKeyframe {
                    track_id: *track_id,
                    frame: *frame,
                }
            }
            ProtoTimelineMutationOp::SetTween {
                track_id,
                start_frame,
                end_frame,
                target_matrix,
                target_color_transform,
                easing,
            } => TimelineMutationOp::SetTween {
                track_id: *track_id,
                start_frame: *start_frame,
                end_frame: *end_frame,
                target_matrix: *target_matrix,
                target_color_transform: *target_color_transform,
                easing: *easing,
            },
            ProtoTimelineMutationOp::ClearTracks { depth_range } => {
                TimelineMutationOp::ClearTracks {
                    depth_range: *depth_range,
                }
            }
            ProtoTimelineMutationOp::AddFrameLabel {
                frame,
                name,
                is_anchor,
            } => TimelineMutationOp::AddFrameLabel {
                frame: *frame,
                name: name.clone(),
                is_anchor: *is_anchor,
            },
            ProtoTimelineMutationOp::RemoveFrameLabel { frame, name } => {
                TimelineMutationOp::RemoveFrameLabel {
                    frame: *frame,
                    name: name.clone(),
                }
            }
        };
        out.push(converted);
    }
    Ok(out)
}

fn proto_to_engine_keyframe(kf: &ProtoTrackKeyframe) -> Result<TrackKeyframe, RpcErrorObject> {
    use afdec_engine::afdec_core::{ColorTransform, Matrix2D, Matrix2DFloat};

    let filters = match &kf.filters {
        Some(list) => {
            let parsed = list
                .iter()
                .map(|v| serde_json::from_value(v.clone()))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| RpcErrorObject::invalid_params(format!("invalid filter spec: {e}")))?;
            Some(parsed)
        }
        None => None,
    };
    let blend_mode = match &kf.blend_mode {
        Some(v) => Some(
            serde_json::from_value(v.clone())
                .map_err(|e| RpcErrorObject::invalid_params(format!("invalid blend_mode: {e}")))?,
        ),
        None => None,
    };
    let has_srt_shorthand = kf.x_px.is_some()
        || kf.y_px.is_some()
        || kf.scale_x.is_some()
        || kf.scale_y.is_some()
        || kf.rotation_deg.is_some();
    let matrix = if has_srt_shorthand {
        let mut mf = kf.matrix.map_or_else(Matrix2DFloat::default, |m| m.to_float64());
        if kf.scale_x.is_some() || kf.scale_y.is_some() || kf.rotation_deg.is_some() {
            let sx = kf.scale_x.unwrap_or(1.0);
            let sy = kf.scale_y.unwrap_or(1.0);
            let rad = kf.rotation_deg.unwrap_or(0.0).to_radians();
            let (sin_r, cos_r) = rad.sin_cos();
            mf.a = sx * cos_r;
            mf.b = sx * sin_r;
            mf.c = -sy * sin_r;
            mf.d = sy * cos_r;
        }
        if let Some(x) = kf.x_px {
            mf.tx_px = x;
        }
        if let Some(y) = kf.y_px {
            mf.ty_px = y;
        }
        Some(Matrix2D::from_float64_lossless(mf).ok_or_else(|| {
            RpcErrorObject::invalid_params("keyframe SRT transform out of SWF Matrix2D bounds")
        })?)
    } else {
        kf.matrix
    };
    let color_transform = match kf.alpha {
        Some(alpha) => {
            if !alpha.is_finite() {
                return Err(RpcErrorObject::invalid_params(
                    "keyframe `alpha` must be finite",
                ));
            }
            let mut ct = kf.color_transform.unwrap_or(ColorTransform::IDENTITY);
            ct.a_mult = (alpha.clamp(0.0, 127.0) * 256.0).round() as i16;
            Some(ct)
        }
        None => kf.color_transform,
    };
    Ok(TrackKeyframe {
        frame: kf.frame,
        matrix,
        color_transform,
        ratio: kf.ratio,
        filters,
        blend_mode,
        cache_as_bitmap: kf.cache_as_bitmap,
        visible: kf.visible,
        background_color: kf.background_color,
        name_override: kf.name_override.clone(),
    })
}

fn convert_track_keyframe(kf: TrackKeyframe) -> ProtoTrackKeyframe {
    ProtoTrackKeyframe {
        frame: kf.frame,
        matrix: kf.matrix,
        x_px: None,
        y_px: None,
        scale_x: None,
        scale_y: None,
        rotation_deg: None,
        color_transform: kf.color_transform,
        alpha: None,
        ratio: kf.ratio,
        filters: kf.filters.map(|v| {
            v.into_iter()
                .filter_map(|f| serde_json::to_value(f).ok())
                .collect()
        }),
        blend_mode: kf.blend_mode.and_then(|b| serde_json::to_value(b).ok()),
        cache_as_bitmap: kf.cache_as_bitmap,
        visible: kf.visible,
        background_color: kf.background_color,
        name_override: kf.name_override,
    }
}

fn build_visual_write_op(
    movie_alias: String,
    target_uri: Option<SymbolUri>,
    format: ProtoVgFormat,
    spec_or_svg: Value,
    planar_weld: bool,
) -> Result<MutationOp, RpcErrorObject> {
    match format {
        ProtoVgFormat::AfdecVg => {
            let spec: VisualAssetSpec = serde_json::from_value(spec_or_svg).map_err(|e| {
                RpcErrorObject::from_proto(
                    format!("VisualGeometryError: invalid Afdec-VG spec: {e}"),
                    ProtoErrorData::VisualGeometryError {
                        uri: target_uri.as_ref().map(ToString::to_string),
                        primitive_index: None,
                        detail: e.to_string(),
                    },
                )
            })?;
            Ok(MutationOp::VisualWriteVg {
                movie_alias,
                target_uri,
                format: VgFormat::AfdecVg,
                spec: Some(spec),
                svg: None,
                planar_weld,
            })
        }
        ProtoVgFormat::Svg => {
            let svg = spec_or_svg.as_str().ok_or_else(|| {
                RpcErrorObject::invalid_params(
                    "visual.write_vg(format=svg) requires `spec_or_svg` to be an SVG XML string",
                )
            })?;
            Ok(MutationOp::VisualWriteVg {
                movie_alias,
                target_uri,
                format: VgFormat::Svg,
                spec: None,
                svg: Some(svg.to_owned()),
                planar_weld,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_asset_mutation_op(
    engine: &Engine,
    ws_id: WorkspaceId,
    ctx: TxContext,
    action: AssetManageAction,
    movie: Option<&str>,
    uri: Option<&AfdecUri>,
    payload: Option<&str>,
    source_path: Option<&str>,
    mime_hint: Option<&str>,
    width: Option<u16>,
    height: Option<u16>,
    req_id: &RpcId,
) -> Result<MutationOp, RpcErrorObject> {
    let infer_mime_from_path = |sp: &str| -> Option<&'static str> {
        let lower = sp.to_ascii_lowercase();
        if lower.ends_with(".png") {
            Some("image/png")
        } else if lower.ends_with(".mp3") {
            Some("audio/mpeg")
        } else if lower.ends_with(".wav") {
            Some("audio/wav")
        } else {
            None
        }
    };
    let is_sound_mime = |m: &str| -> bool {
        let l = m.to_ascii_lowercase();
        matches!(
            l.as_str(),
            "audio/mpeg" | "audio/mp3" | "audio/wav" | "audio/x-wav" | "audio/wave"
        )
    };

    match action {
        AssetManageAction::Remove => {
            let u = uri.ok_or_else(|| {
                RpcErrorObject::invalid_params("asset.manage(remove) requires `uri`")
            })?;
            Ok(MutationOp::AssetManage(AssetManageOp::Remove {
                uri: u.clone(),
            }))
        }
        AssetManageAction::Add => {
            let movie_alias = resolve_movie_alias(
                engine,
                ws_id,
                ctx,
                movie.or(uri.map(|u| u.movie.as_str())),
                req_id,
            )?;
            let mime = mime_hint
                .or_else(|| source_path.and_then(infer_mime_from_path))
                .unwrap_or("application/octet-stream");
            let raw_bytes = resolve_asset_input_bytes(payload, source_path, mime, "add")?;
            if mime.eq_ignore_ascii_case("image/png") {
                Ok(MutationOp::AssetManage(AssetManageOp::CreateBitmapPng {
                    movie_alias,
                    png_bytes: raw_bytes,
                }))
            } else if mime.eq_ignore_ascii_case("image/rgba") {
                let (w, h) = (
                    width.ok_or_else(|| RpcErrorObject::invalid_params("image/rgba requires `width`"))?,
                    height
                        .ok_or_else(|| RpcErrorObject::invalid_params("image/rgba requires `height`"))?,
                );
                Ok(MutationOp::AssetManage(AssetManageOp::CreateBitmapRgba {
                    movie_alias,
                    width: w,
                    height: h,
                    rgba: raw_bytes,
                }))
            } else if is_sound_mime(mime) {
                Ok(MutationOp::AssetManage(AssetManageOp::CreateSound {
                    movie_alias,
                    audio_bytes: raw_bytes,
                }))
            } else {
                Ok(MutationOp::AssetManage(AssetManageOp::CreateBinary {
                    movie_alias,
                    data: raw_bytes,
                }))
            }
        }
        AssetManageAction::Replace => {
            let u = uri.ok_or_else(|| {
                RpcErrorObject::invalid_params("asset.manage(replace) requires `uri`")
            })?;
            let sym_uri = afdec_uri_to_symbol_uri(u)?;
            let mime = mime_hint
                .or_else(|| source_path.and_then(infer_mime_from_path))
                .unwrap_or(match u.entity {
                    EntityTarget::Asset {
                        kind: AssetUriKind::Bitmap,
                        ..
                    } => "image/png",
                    EntityTarget::Asset {
                        kind: AssetUriKind::Sound,
                        ..
                    } => "audio/mpeg",
                    _ => "application/octet-stream",
                });
            let bitmap =
                mime.eq_ignore_ascii_case("image/png") || mime.eq_ignore_ascii_case("image/rgba");
            let sound = is_sound_mime(mime);
            match u.entity {
                EntityTarget::Asset {
                    kind: AssetUriKind::Bitmap,
                    ..
                } if bitmap => {}
                EntityTarget::Asset {
                    kind: AssetUriKind::Sound,
                    ..
                } if sound => {}
                EntityTarget::Binary(_) if !bitmap && !sound => {}
                EntityTarget::Symbol(_) => {}
                _ => {
                    return Err(RpcErrorObject::invalid_params(format!(
                        "replacement format `{mime}` is incompatible with `{u}`"
                    )));
                }
            }
            let raw_bytes = resolve_asset_input_bytes(payload, source_path, mime, "replace")?;
            if mime.eq_ignore_ascii_case("image/png") {
                Ok(MutationOp::AssetManage(AssetManageOp::ReplaceBitmapPng {
                    uri: sym_uri,
                    png_bytes: raw_bytes,
                }))
            } else if mime.eq_ignore_ascii_case("image/rgba") {
                let (w, h) = (
                    width.ok_or_else(|| RpcErrorObject::invalid_params("image/rgba requires `width`"))?,
                    height
                        .ok_or_else(|| RpcErrorObject::invalid_params("image/rgba requires `height`"))?,
                );
                Ok(MutationOp::AssetManage(AssetManageOp::ReplaceBitmapRgba {
                    uri: sym_uri,
                    width: w,
                    height: h,
                    rgba: raw_bytes,
                }))
            } else if sound {
                Ok(MutationOp::AssetManage(AssetManageOp::ReplaceSound {
                    uri: sym_uri,
                    audio_bytes: raw_bytes,
                }))
            } else {
                Ok(MutationOp::AssetManage(AssetManageOp::ReplaceBinary {
                    uri: sym_uri,
                    data: raw_bytes,
                }))
            }
        }
        AssetManageAction::List | AssetManageAction::Read | AssetManageAction::ExportBundle => {
            Err(RpcErrorObject::invalid_params(
                "batch asset_manage only supports mutating actions (add, replace, remove)",
            ))
        }
    }
}

fn resolve_asset_input_bytes(
    payload: Option<&str>,
    source_path: Option<&str>,
    mime: &str,
    action_name: &str,
) -> Result<Vec<u8>, RpcErrorObject> {
    if let Some(sp) = source_path.map(str::trim).filter(|s| !s.is_empty()) {
        return fs::read(sp).map_err(|e| {
            RpcErrorObject::invalid_params(format!("failed to read `source_path` `{sp}`: {e}"))
        });
    }
    let raw_str = payload.ok_or_else(|| {
        RpcErrorObject::invalid_params(format!(
            "asset.manage({action_name}) requires `payload_base64_or_utf8` or `source_path`"
        ))
    })?;
    let lower = mime.to_ascii_lowercase();
    if lower == "image/png"
        || lower == "image/rgba"
        || matches!(
            lower.as_str(),
            "audio/mpeg" | "audio/mp3" | "audio/wav" | "audio/x-wav" | "audio/wave"
        )
    {
        decode_base64(raw_str).map_err(|e| {
            RpcErrorObject::invalid_params(format!("invalid `{mime}` base64 payload: {e}"))
        })
    } else {
        decode_text_or_base64(raw_str, mime)
    }
}

fn decode_text_or_base64(raw: &str, mime: &str) -> Result<Vec<u8>, RpcErrorObject> {
    let lower = mime.to_ascii_lowercase();
    if lower.starts_with("text/")
        || lower.contains("json")
        || lower.contains("xml")
        || lower.contains("utf8")
        || lower.contains("utf-8")
    {
        Ok(raw.as_bytes().to_vec())
    } else {
        decode_base64(raw).or_else(|_| Ok(raw.as_bytes().to_vec()))
    }
}

fn afdec_uri_to_symbol_uri(uri: &AfdecUri) -> Result<SymbolUri, RpcErrorObject> {
    match &uri.entity {
        EntityTarget::Stage => Ok(SymbolUri::stage(&uri.movie)),
        EntityTarget::Symbol(sel) => Ok(SymbolUri {
            movie: uri.movie.clone(),
            target: SymbolTarget::Symbol(sel.clone()),
        }),
        EntityTarget::Binary(id) | EntityTarget::Asset { id, .. } => {
            Ok(SymbolUri::from_id(&uri.movie, *id))
        }
        _ => Err(RpcErrorObject::invalid_params(format!(
            "`{uri}` is not a symbol/asset URI"
        ))),
    }
}

fn convert_structural_patch(op: ProtoStructuralPatchOp) -> StructuralPatchOp {
    match op {
        ProtoStructuralPatchOp::WrapMethod {
            function_name,
            mode,
        } => StructuralPatchOp::WrapMethod {
            function_name,
            mode: match mode {
                ProtoMethodWrapMode::Before { before_stmts } => {
                    MethodWrapMode::Before { before_stmts }
                }
                ProtoMethodWrapMode::After {
                    result_var,
                    after_stmts,
                } => MethodWrapMode::After {
                    result_var,
                    after_stmts,
                },
                ProtoMethodWrapMode::Around {
                    orig_alias,
                    wrapper_body,
                } => MethodWrapMode::Around {
                    orig_alias,
                    wrapper_body,
                },
            },
        },
        ProtoStructuralPatchOp::AddTrait { member_source } => {
            StructuralPatchOp::AddTrait { member_source }
        }
        ProtoStructuralPatchOp::RemoveTrait {
            member_name,
            is_static,
        } => StructuralPatchOp::RemoveTrait {
            member_name,
            is_static,
        },
        ProtoStructuralPatchOp::PatchConstant {
            selector,
            new_value,
        } => StructuralPatchOp::PatchConstant {
            selector: match selector {
                ProtoConstantSelector::BytecodeOffset {
                    offset,
                    push_item_index,
                } => ConstantSelector::BytecodeOffset {
                    offset,
                    push_item_index,
                },
                ProtoConstantSelector::MatchValue {
                    expected,
                    occurrence,
                } => ConstantSelector::MatchValue {
                    expected: convert_const_val(expected),
                    occurrence,
                },
            },
            new_value: convert_const_val(new_value),
        },
        ProtoStructuralPatchOp::InjectFrameScript {
            frame,
            placement,
            source,
        } => StructuralPatchOp::InjectFrameScript {
            frame,
            placement: match placement {
                ProtoFrameInjectPlacement::Prepend => FrameInjectPlacement::Prepend,
                ProtoFrameInjectPlacement::Append => FrameInjectPlacement::Append,
                ProtoFrameInjectPlacement::Replace => FrameInjectPlacement::Replace,
            },
            source,
        },
        ProtoStructuralPatchOp::ReplaceBasicBlock { range, payload } => {
            StructuralPatchOp::ReplaceBasicBlock {
                range: match range {
                    ProtoBlockRangeSelector::BlockIds {
                        start_block,
                        end_block,
                    } => BlockRangeSelector::BlockIds {
                        start_block,
                        end_block,
                    },
                    ProtoBlockRangeSelector::BytecodeSpan {
                        start_offset,
                        end_offset,
                    } => BlockRangeSelector::BytecodeSpan {
                        start_offset,
                        end_offset,
                    },
                },
                payload: match payload {
                    ProtoBlockReplacementPayload::Asm(s) => BlockReplacementPayload::Asm(s),
                    ProtoBlockReplacementPayload::Statements(s) => {
                        BlockReplacementPayload::Statements(s)
                    }
                },
            }
        }
    }
}

fn convert_const_val(v: ProtoConstantValue) -> ConstantValue {
    match v {
        ProtoConstantValue::Int(x) => ConstantValue::Int(x),
        ProtoConstantValue::Uint(x) => ConstantValue::Uint(x),
        ProtoConstantValue::Number(x) => ConstantValue::Number(x),
        ProtoConstantValue::String(s) => ConstantValue::String(s),
        ProtoConstantValue::Bool(b) => ConstantValue::Bool(b),
    }
}

fn convert_symbol_card(
    card: afdec_engine::afdec_graph::SymbolCard,
    detail: DetailLevel,
) -> SceneGetSymbolResult {
    let children_count = card.children.len();
    let attached_code_count = card.attached_code.len();
    let mut res = SceneGetSymbolResult {
        detail_level: detail,
        uri: card.uri,
        movie_id: card.movie_id,
        character_id: card.character_id,
        kind: symbol_kind_str(card.kind).to_owned(),
        content_hash: card.content_hash,
        bounds_px: card.bounds_twips.map(RectPx::from_rect_twips),
        bounds_twips: card.bounds_twips,
        scaling_grid_px: card.scaling_grid_twips.map(RectPx::from_rect_twips),
        bindings: ProtoSymbolBindings {
            as3_class: card.bindings.as3_class,
            as2_export_names: card.bindings.as2_export_names,
            imported_from: card.bindings.imported_from.map(|imp| ProtoExternalImportRef {
                raw_url: imp.raw_url,
                export_name: imp.export_name,
                resolved_movie: imp.resolved_movie,
                resolved_symbol_uri: imp.resolved_symbol_uri,
            }),
        },
        children_count,
        children: card
            .children
            .into_iter()
            .map(|c| ProtoChildInstanceSummary {
                depth: c.depth,
                character_id: c.character_id,
                child_uri: c.child_uri,
                child_kind: c.child_kind.map(|k| symbol_kind_str(k).to_owned()),
                instance_name: c.instance_name,
                start_frame: c.start_frame,
                end_frame: c.end_frame,
                keyframe_count: c.keyframe_count,
                clip_depth: c.clip_depth,
                button_states: c.button_states,
                initial_matrix: c.initial_matrix,
                motion_summaries: c.motion_summaries,
            })
            .collect(),
        text_info: card.text_info.map(|t| ProtoTextSymbolSummary {
            is_dynamic: t.is_dynamic,
            variable_name: t.variable_name,
            initial_text: t.initial_text,
            decoded_text: t.decoded_text,
            font_id: t.font_id,
            font_name: t.font_name,
            font_height_twips: t.font_height_twips,
            text_color: t.text_color,
            html: t.html,
            multiline: t.multiline,
            word_wrap: t.word_wrap,
            read_only: t.read_only,
            password: t.password,
            auto_size: t.auto_size,
            border: t.border,
        }),
        attached_code_count,
        attached_code: card
            .attached_code
            .into_iter()
            .map(|a| ProtoAttachedCodeRef {
                uri: a.uri,
                role: attached_code_role_str(a.role).to_owned(),
                frame: a.frame,
                event: a.event,
            })
            .collect(),
        xref_summary: ProtoXrefSummary {
            incoming_count: card.xref_summary.incoming_count,
            outgoing_count: card.xref_summary.outgoing_count,
            incoming: card
                .xref_summary
                .incoming
                .into_iter()
                .map(|p| ProtoXrefPeerSummary {
                    peer: p.peer,
                    kind: engine_to_proto_edge_kind(p.kind),
                    location_hint: p.location_hint,
                })
                .collect(),
            outgoing: card
                .xref_summary
                .outgoing
                .into_iter()
                .map(|p| ProtoXrefPeerSummary {
                    peer: p.peer,
                    kind: engine_to_proto_edge_kind(p.kind),
                    location_hint: p.location_hint,
                })
                .collect(),
        },
    };
    res.project_detail(detail);
    res
}

fn convert_semantic_diff(d: SemanticDiff) -> ProtoSemanticDiff {
    ProtoSemanticDiff {
        base_revision: d.base_revision,
        target_revision: d.target_revision,
        touched_movies: d.touched_movies,
        unchanged_count: d.report.unchanged_count,
        added: d
            .report
            .added
            .into_iter()
            .map(|a| ProtoUriFingerprint {
                uri: a.uri,
                kind: format!("{:?}", a.kind).to_ascii_lowercase(),
                content_hash: a.content_hash,
            })
            .collect(),
        removed: d
            .report
            .removed
            .into_iter()
            .map(|r| ProtoUriFingerprint {
                uri: r.uri,
                kind: format!("{:?}", r.kind).to_ascii_lowercase(),
                content_hash: r.content_hash,
            })
            .collect(),
        modified: d
            .report
            .modified
            .into_iter()
            .map(|m| ProtoUriDiffSummary {
                uri: m.uri,
                kind: format!("{:?}", m.kind).to_ascii_lowercase(),
                old_hash: m.old_hash,
                new_hash: m.new_hash,
            })
            .collect(),
    }
}

fn map_save_compression(c: SaveCompression) -> Option<AuthorCompression> {
    match c {
        SaveCompression::Preserve => None,
        SaveCompression::Fws => Some(AuthorCompression::None),
        SaveCompression::Cws => Some(AuthorCompression::Zlib),
        SaveCompression::Zws => Some(AuthorCompression::Lzma),
    }
}

fn proto_to_engine_edge_kind(k: ProtoXrefEdgeKind) -> XrefEdgeKind {
    match k {
        ProtoXrefEdgeKind::Instantiates => XrefEdgeKind::Instantiates,
        ProtoXrefEdgeKind::BindsClass => XrefEdgeKind::BindsClass,
        ProtoXrefEdgeKind::ExportsAs => XrefEdgeKind::ExportsAs,
        ProtoXrefEdgeKind::ImportsFrom => XrefEdgeKind::ImportsFrom,
        ProtoXrefEdgeKind::ReadsProp => XrefEdgeKind::ReadsProp,
        ProtoXrefEdgeKind::WritesProp => XrefEdgeKind::WritesProp,
        ProtoXrefEdgeKind::CallsMethod => XrefEdgeKind::CallsMethod,
        ProtoXrefEdgeKind::BindsTextVar => XrefEdgeKind::BindsTextVar,
        ProtoXrefEdgeKind::LoadsExternalSwf => XrefEdgeKind::LoadsExternalSwf,
    }
}

fn engine_to_proto_edge_kind(k: XrefEdgeKind) -> ProtoXrefEdgeKind {
    match k {
        XrefEdgeKind::Instantiates => ProtoXrefEdgeKind::Instantiates,
        XrefEdgeKind::BindsClass => ProtoXrefEdgeKind::BindsClass,
        XrefEdgeKind::ExportsAs => ProtoXrefEdgeKind::ExportsAs,
        XrefEdgeKind::ImportsFrom => ProtoXrefEdgeKind::ImportsFrom,
        XrefEdgeKind::ReadsProp => ProtoXrefEdgeKind::ReadsProp,
        XrefEdgeKind::WritesProp => ProtoXrefEdgeKind::WritesProp,
        XrefEdgeKind::CallsMethod => ProtoXrefEdgeKind::CallsMethod,
        XrefEdgeKind::BindsTextVar => ProtoXrefEdgeKind::BindsTextVar,
        XrefEdgeKind::LoadsExternalSwf => ProtoXrefEdgeKind::LoadsExternalSwf,
    }
}

fn frame_in_range(frame: u16, range: Option<[u16; 2]>) -> bool {
    match range {
        Some([a, b]) => frame >= a && frame <= b,
        None => true,
    }
}

#[allow(dead_code)]
fn truncate_snippet(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_owned()
    } else {
        let mut out: String = trimmed.chars().take(max_chars).collect();
        out.push_str("...");
        out
    }
}

fn vm_kind_str(vm: VmKind) -> &'static str {
    match vm {
        VmKind::Avm1 => "avm1",
        VmKind::Avm2 => "avm2",
        VmKind::Hybrid => "hybrid",
    }
}

fn workspace_status_str(st: afdec_engine::WorkspaceStatus) -> &'static str {
    match st {
        afdec_engine::WorkspaceStatus::Committed => "committed",
        afdec_engine::WorkspaceStatus::TxPending => "tx_pending",
        afdec_engine::WorkspaceStatus::Verifying => "verifying",
        afdec_engine::WorkspaceStatus::TxFailed => "tx_failed",
        afdec_engine::WorkspaceStatus::Closed => "closed",
    }
}

fn symbol_kind_str(k: SymbolKind) -> &'static str {
    match k {
        SymbolKind::Stage => "stage",
        SymbolKind::Sprite => "sprite",
        SymbolKind::Button => "button",
        SymbolKind::Shape => "shape",
        SymbolKind::MorphShape => "morph_shape",
        SymbolKind::EditText => "edit_text",
        SymbolKind::StaticText => "static_text",
        SymbolKind::Bitmap => "bitmap",
        SymbolKind::Sound => "sound",
        SymbolKind::Font => "font",
        SymbolKind::BinaryData => "binary_data",
        SymbolKind::Video => "video",
        SymbolKind::ImportedExternal => "imported_external",
    }
}

fn attached_code_role_str(r: AttachedCodeRole) -> &'static str {
    match r {
        AttachedCodeRole::DocumentOrSymbolClass => "document_or_symbol_class",
        AttachedCodeRole::As2InitAction => "as2_init_action",
        AttachedCodeRole::FrameScript => "frame_script",
        AttachedCodeRole::ClipEvent => "clip_event",
        AttachedCodeRole::ButtonCondition => "button_condition",
    }
}

fn protection_signal_str(s: afdec_engine::afdec_graph::ProtectionSignal) -> &'static str {
    use afdec_engine::afdec_graph::ProtectionSignal;
    match s {
        ProtectionSignal::Tag253Cluster => "tag253_cluster",
        ProtectionSignal::CrossTagJumps => "cross_tag_jumps",
        ProtectionSignal::OpaquePredicates => "opaque_predicates",
        ProtectionSignal::ControlFlowFlattening => "control_flow_flattening",
        ProtectionSignal::UnreachableJunkBytes => "unreachable_junk_bytes",
        ProtectionSignal::NsCollision => "ns_collision",
        ProtectionSignal::NonPrintableIdentifiers => "non_printable_identifiers",
        ProtectionSignal::EmbeddedSwfPayload => "embedded_swf_payload",
        ProtectionSignal::SwfProtectTag => "swf_protect_tag",
        ProtectionSignal::MultiFile => "multi_file",
        ProtectionSignal::MultiFileEntry => "multi_file_entry",
    }
}

#[allow(dead_code)]
fn _keep_symbol_selector_used(_: &SymbolSelector) {}

// ============================================================================
// Desktop Workbench Host RPCs (`ProtocolMode::LocalJsonRpc` only)
// ============================================================================

/// Dispatches desktop workbench host methods (`host.prepare_swf`, `host.export_bundle`,
/// `host.combine_swf`) available exclusively on `ProtocolMode::LocalJsonRpc` connections so MCP
/// `tools/list` preserves its strict 28-tool contract.
pub fn dispatch_host_rpc_scoped(
    engine: &Engine,
    scope: ClientScopeId,
    method: &str,
    raw_params: Value,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Option<Result<Value, RpcErrorObject>> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dispatch_host_rpc_scoped_inner(engine, scope, method, raw_params, req_id, cancel)
    })) {
        Ok(res) => res,
        Err(payload) => Some(Err(RpcErrorObject::internal_error(format!(
            "AFDEC_INTERNAL_PANIC in `{method}`: {}",
            format_panic_payload(payload)
        )))),
    }
}

fn dispatch_host_rpc_scoped_inner(
    engine: &Engine,
    scope: ClientScopeId,
    method: &str,
    raw_params: Value,
    req_id: &RpcId,
    cancel: &CancellationToken,
) -> Option<Result<Value, RpcErrorObject>> {
    let normalized = match raw_params {
        Value::Null => json!({}),
        other => other,
    };
    match method {
        "host.prepare_swf" | "host_prepare_swf" => Some((|| {
            if cancel.is_cancelled() {
                return Err(RpcErrorObject::cancelled(req_id.clone()));
            }
            let p: HostPrepareSwfParams = parse_params(normalized)?;
            let err_ctx = ErrorContext {
                path: Some(p.input_path.clone()),
                ..ErrorContext::default()
            };
            let out = prepare_host_swf(&HostPrepareSwfRequest {
                input_path: p.input_path,
                clean_out_path: p.clean_out_path,
            })
            .map_err(|e| engine_error_to_rpc_ctx(EngineError::from(e), req_id, &err_ctx))?;
            to_json(out)
        })()),
        "host.export_bundle" | "host_export_bundle" => Some((|| {
            if cancel.is_cancelled() {
                return Err(RpcErrorObject::cancelled(req_id.clone()));
            }
            let p: HostExportBundleParams = parse_params(normalized)?;
            let ws_id = resolve_workspace_id(engine, p.workspace_id)?;
            let ctx = make_tx_ctx(scope, p.tx_id, p.read_committed);
            let err_ctx = ErrorContext {
                path: Some(p.out_path.clone()),
                ..ErrorContext::default()
            };
            let req = HostExportBundleRequest {
                movie_alias: p.movie,
                out_path: p.out_path,
                live: p.live,
                bridge_port: p.bridge_port,
                enable_fdb: p.enable_fdb,
                compress: p.compress,
                rt_source: p.rt_source,
                startup_patches: p
                    .startup_patches
                    .into_iter()
                    .map(|sp| HostStartupPatch {
                        title: sp.title,
                        code: sp.code,
                    })
                    .collect(),
                fam_meta_extra: p.fam_meta_extra,
            };
            let out = engine
                .export_host_bundle_with_ctx(ws_id, ctx, &req)
                .map_err(|e| engine_error_to_rpc_ctx(e, req_id, &err_ctx))?;
            to_json(out)
        })()),
        "host.combine_swf" | "host_combine_swf" => Some((|| {
            if cancel.is_cancelled() {
                return Err(RpcErrorObject::cancelled(req_id.clone()));
            }
            let p: HostCombineSwfParams = parse_params(normalized)?;
            let err_ctx = ErrorContext {
                path: Some(p.entry_path.clone()),
                ..ErrorContext::default()
            };
            let req = HostCombineSwfRequest {
                entry_path: p.entry_path,
                items: p
                    .items
                    .into_iter()
                    .map(|it| CombineSwfItem {
                        path: it.path,
                        rel: it.rel,
                        aliases: it.aliases,
                    })
                    .collect(),
                out_path: p.out_path,
                fam_loader_template: p.fam_loader_template,
                fam_url_loader_template: p.fam_url_loader_template,
                pack_as2_template: p.pack_as2_template,
            };
            let out = combine_multi_swf(&req)
                .map_err(|e| engine_error_to_rpc_ctx(EngineError::from(e), req_id, &err_ctx))?;
            to_json(out)
        })()),
        _ => None,
    }
}
