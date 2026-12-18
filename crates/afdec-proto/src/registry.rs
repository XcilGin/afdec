//! Single-source-of-truth 28-tool registry generating bidirectional JSON-RPC dotted method names
//! (`scene.get_symbol`) <-> MCP underscore tool names (`scene_get_symbol`) and normalized
//! `schemars` JSON Schemas (`docs/spec/05` §2.1 & §4).

use crate::mcp::{McpToolAnnotations, McpToolDescriptor};
use crate::tools::*;
use afdec_core::VerifyReport;
use schemars::{schema_for, JsonSchema};
use serde_json::{json, Value};

macro_rules! define_afdec_tools {
    (
        $(
            $variant:ident {
                rpc: $rpc:literal,
                mcp: $mcp:literal,
                req: $req:ty,
                resp: $resp:ty,
                read_only: $ro:literal,
                idempotent: $idem:literal,
                desc: $desc:literal $(,)?
            }
        ),* $(,)?
    ) => {
        /// Canonical identifier for all 28 orthogonal Afdec semantic tools.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum ToolId {
            $( $variant, )*
        }

        impl ToolId {
            /// Ordered list of all 28 Afdec tools.
            pub const ALL: &'static [ToolId] = &[
                $( ToolId::$variant, )*
            ];

            /// Total number of registered orthogonal tools (strictly 28).
            pub const COUNT: usize = Self::ALL.len();

            /// Canonical JSON-RPC 2.0 dotted method name (e.g. `"scene.get_symbol"`).
            pub const fn rpc_method(self) -> &'static str {
                match self {
                    $( ToolId::$variant => $rpc, )*
                }
            }

            /// Canonical MCP underscore tool name (e.g. `"scene_get_symbol"`).
            pub const fn mcp_name(self) -> &'static str {
                match self {
                    $( ToolId::$variant => $mcp, )*
                }
            }

            /// Concise LLM-optimized description.
            pub const fn description(self) -> &'static str {
                match self {
                    $( ToolId::$variant => $desc, )*
                }
            }

            /// Whether the tool performs strictly read-only inspection.
            pub const fn is_read_only(self) -> bool {
                match self {
                    $( ToolId::$variant => $ro, )*
                }
            }

            /// Whether repeated identical calls are idempotent.
            pub const fn is_idempotent(self) -> bool {
                match self {
                    $( ToolId::$variant => $idem, )*
                }
            }

            /// Resolves a JSON-RPC dotted method name (e.g. `"scene.get_symbol"`).
            pub fn from_rpc_method(name: &str) -> Option<Self> {
                match name {
                    $( $rpc => Some(ToolId::$variant), )*
                    _ => None,
                }
            }

            /// Resolves an MCP underscore tool name (e.g. `"scene_get_symbol"`).
            pub fn from_mcp_name(name: &str) -> Option<Self> {
                match name {
                    $( $mcp => Some(ToolId::$variant), )*
                    _ => None,
                }
            }

            /// Resolves either JSON-RPC dotted or MCP underscore tool name.
            pub fn from_any_name(name: &str) -> Option<Self> {
                Self::from_rpc_method(name).or_else(|| Self::from_mcp_name(name))
            }

            /// Generates the normalized MCP/JSON-RPC input JSON Schema from the strongly-typed request struct.
            pub fn input_json_schema(self) -> Value {
                match self {
                    $( ToolId::$variant => normalized_object_schema::<$req>(), )*
                }
            }

            /// Generates the output JSON Schema from the strongly-typed response struct.
            pub fn output_json_schema(self) -> Value {
                match self {
                    $( ToolId::$variant => normalized_object_schema::<$resp>(), )*
                }
            }

            /// Builds the [`McpToolDescriptor`] advertised by MCP `tools/list`.
            pub fn mcp_descriptor(self) -> McpToolDescriptor {
                McpToolDescriptor {
                    name: self.mcp_name().to_owned(),
                    description: self.description().to_owned(),
                    input_schema: self.input_json_schema(),
                    annotations: Some(McpToolAnnotations {
                        read_only_hint: self.is_read_only(),
                        idempotent_hint: self.is_idempotent(),
                    }),
                }
            }
        }
    };
}

fn normalized_object_schema<T: JsonSchema>() -> Value {
    let root = schema_for!(T);
    let raw = serde_json::to_value(&root).unwrap_or_else(|_| json!({ "type": "object" }));
    let defs = raw
        .get("definitions")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    let mut active_stack = Vec::new();
    let mut val = inline_and_sanitize_schema(raw, &defs, &mut active_stack);
    if let Some(obj) = val.as_object_mut() {
        obj.remove("$schema");
        obj.remove("definitions");
        obj.remove("$defs");
        obj.insert("type".to_owned(), Value::String("object".to_owned()));
        obj.entry("properties".to_owned())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
    }
    val
}

/// Recursively resolves `#/definitions/<Name>` `$ref` nodes (cycle-safe) and converts Draft-07
/// boolean subschemas (`true` / `false`, emitted by `schemars` for `serde_json::Value`) into
/// standard JSON object schemas (`{}` / `{"not": {}}`) for universal MCP host compatibility.
fn inline_and_sanitize_schema(
    node: Value,
    defs: &serde_json::Map<String, Value>,
    active_stack: &mut Vec<String>,
) -> Value {
    match node {
        Value::Bool(true) => json!({}),
        Value::Bool(false) => json!({ "not": {} }),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|v| inline_and_sanitize_schema(v, defs, active_stack))
                .collect(),
        ),
        Value::Object(map) => {
            if let Some(ref_str) = map.get("$ref").and_then(Value::as_str).map(str::to_owned) {
                if let Some(def_name) = ref_str
                    .strip_prefix("#/definitions/")
                    .or_else(|| ref_str.strip_prefix("#/$defs/"))
                {
                    if !active_stack.iter().any(|s| s == def_name) {
                        if let Some(target) = defs.get(def_name).cloned() {
                            active_stack.push(def_name.to_owned());
                            let mut resolved =
                                inline_and_sanitize_schema(target, defs, active_stack);
                            active_stack.pop();
                            // Preserve sibling description/default annotations if present on the $ref wrapper
                            if let Some(res_obj) = resolved.as_object_mut() {
                                for (k, v) in map {
                                    if k != "$ref" && !res_obj.contains_key(&k) {
                                        res_obj.insert(
                                            k,
                                            inline_and_sanitize_schema(v, defs, active_stack),
                                        );
                                    }
                                }
                            }
                            return resolved;
                        }
                    }
                    // Fallback on cyclic ref: emit permissive object schema rather than dangling $ref
                    return json!({ "type": "object" });
                }
            }

            let orig_len = map.len();
            let mut cleaned = serde_json::Map::with_capacity(orig_len);
            for (k, v) in map {
                let new_v = match k.as_str() {
                    "properties" | "patternProperties" | "definitions" | "$defs" => match v {
                        Value::Object(prop_map) => {
                            let mut out_props = serde_json::Map::with_capacity(prop_map.len());
                            for (pk, pv) in prop_map {
                                out_props.insert(
                                    pk,
                                    inline_and_sanitize_schema(pv, defs, active_stack),
                                );
                            }
                            Value::Object(out_props)
                        }
                        other => other,
                    },
                    "items" | "contains" | "not" | "if" | "then" | "else" => {
                        inline_and_sanitize_schema(v, defs, active_stack)
                    }
                    "additionalProperties" | "additionalItems" => match v {
                        Value::Bool(b) => Value::Bool(b),
                        other => inline_and_sanitize_schema(other, defs, active_stack),
                    },
                    "allOf" | "anyOf" | "oneOf" => match v {
                        Value::Array(arr) => {
                            let mut mapped: Vec<Value> = arr
                                .into_iter()
                                .map(|item| inline_and_sanitize_schema(item, defs, active_stack))
                                .collect();
                            // Flatten single-element `allOf: [{...}]` emitted by schemars for field refs
                            if k == "allOf" && mapped.len() == 1 && orig_len == 1 {
                                return mapped.pop().unwrap();
                            }
                            Value::Array(mapped)
                        }
                        other => other,
                    },
                    // Preserve `default`, `enum`, `const`, `required`, `type`, `description`, numeric bounds verbatim!
                    _ => v,
                };
                cleaned.insert(k, new_v);
            }
            // If `cleaned` ended up with `"allOf": [single_obj]` plus only metadata (`description`/`default`),
            // merge `single_obj` directly into `cleaned` so MCP clients see flat `"type"` / `"enum"`!
            if let Some( single ) = cleaned
                .get("allOf")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 1 && a[0].is_object())
                .and_then(|a| a[0].as_object().cloned())
            {
                let has_own_shape = cleaned.contains_key("type")
                    || cleaned.contains_key("properties")
                    || cleaned.contains_key("anyOf")
                    || cleaned.contains_key("oneOf");
                if !has_own_shape {
                    cleaned.remove("allOf");
                    for (sk, sv) in single {
                        cleaned.entry(sk).or_insert(sv);
                    }
                }
            }
            Value::Object(cleaned)
        }
        other => other,
    }
}

define_afdec_tools! {
    WorkspaceOpen {
        rpc: "workspace.open",
        mcp: "workspace_open",
        req: WorkspaceOpenParams,
        resp: WorkspaceOpenResult,
        read_only: false,
        idempotent: false,
        desc: "Mount a single SWF file or recursive multi-SWF game directory into a resident CoW workspace with semantic & Xref indexing.",
    },
    WorkspaceCreate {
        rpc: "workspace.create",
        mcp: "workspace_create",
        req: WorkspaceCreateParams,
        resp: WorkspaceCreateResult,
        read_only: false,
        idempotent: false,
        desc: "Author a brand-new AVM1 (AS1/2) or AVM2 (AS3) SWF movie workspace from scratch.",
    },
    WorkspaceStatus {
        rpc: "workspace.status",
        mcp: "workspace_status",
        req: WorkspaceStatusParams,
        resp: WorkspaceStatusResult,
        read_only: true,
        idempotent: true,
        desc: "Inspect workspace transaction status, head revision, revision DAG history, and resident memory footprint.",
    },
    WorkspaceSave {
        rpc: "workspace.save",
        mcp: "workspace_save",
        req: WorkspaceSaveParams,
        resp: WorkspaceSaveResultWire,
        read_only: false,
        idempotent: true,
        desc: "Export committed workspace SWF(s) to disk with zero-ripple minimal differential tag writeback and SHA-256 telemetry.",
    },
    WorkspaceClose {
        rpc: "workspace.close",
        mcp: "workspace_close",
        req: WorkspaceCloseParams,
        resp: WorkspaceCloseResult,
        read_only: false,
        idempotent: false,
        desc: "Close a resident workspace and release its revision snapshots, draft transactions, and associated render caches.",
    },
    TxControl {
        rpc: "tx.control",
        mcp: "tx_control",
        req: TxControlParams,
        resp: TxControlResultWire,
        read_only: false,
        idempotent: false,
        desc: "Control MVCC CoW transactions (begin, verify, diff, commit, rollback), O(1) revision checkout, and history pin/unpin/prune/retention.",
    },
    TxApplyBatch {
        rpc: "tx.apply_batch",
        mcp: "tx_apply_batch",
        req: TxApplyBatchParams,
        resp: TxApplyBatchResult,
        read_only: false,
        idempotent: false,
        desc: "Atomically execute multiple code, scene, visual, or asset mutations in one verified turn (supports dry_run, verify_reparse, and visual_diff_targets).",
    },
    TxRecipe {
        rpc: "tx.recipe",
        mcp: "tx_recipe",
        req: TxRecipeParams,
        resp: TxRecipeResult,
        read_only: false,
        idempotent: false,
        desc: "Export, relocate, or atomically replay drift-resistant SemanticPatchRecipe scripts across updated SWF versions.",
    },
    GraphOverview {
        rpc: "graph.overview",
        mcp: "graph_overview",
        req: GraphOverviewParams,
        resp: GraphOverviewResult,
        read_only: true,
        idempotent: true,
        desc: "Retrieve high-density workspace/movie overview: VM, stage size, symbol counts, packages, multi-SWF links, and protection signals.",
    },
    GraphSearch {
        rpc: "graph.search",
        mcp: "graph_search",
        req: GraphSearchParams,
        resp: GraphSearchResult,
        read_only: true,
        idempotent: true,
        desc: "Search across decompiled code bodies, symbols, static/dynamic text, constants, binary payloads, and frame labels with line/column anchors, regex, and cursor pagination.",
    },
    GraphXref {
        rpc: "graph.xref",
        mcp: "graph_xref",
        req: GraphXrefParams,
        resp: GraphXrefResult,
        read_only: true,
        idempotent: true,
        desc: "Traverse multi-hop incoming/outgoing strongly-typed cross-references (instantiations, bindings, calls, properties, text vars, dynamic AVM1 idents, external URLs) with cursor pagination.",
    },
    GraphDiffRevisions {
        rpc: "graph.diff_revisions",
        mcp: "graph_diff_revisions",
        req: GraphDiffRevisionsParams,
        resp: GraphDiffRevisionsResult,
        read_only: true,
        idempotent: true,
        desc: "Compute fast O(|delta|) blake3 semantic diffs between two CoW revisions or against an external SWF file on disk.",
    },
    GraphImpact {
        rpc: "graph.impact",
        mcp: "graph_impact",
        req: GraphImpactParams,
        resp: GraphImpactResult,
        read_only: true,
        idempotent: true,
        desc: "Analyze cross-code (constants, allocations, bounds, loops, persistence, calls), scene/grid layout, 9-slice, and multi-SWF impact slices.",
    },
    SceneGetSymbol {
        rpc: "scene.get_symbol",
        mcp: "scene_get_symbol",
        req: SceneGetSymbolParams,
        resp: SceneGetSymbolResult,
        read_only: true,
        idempotent: true,
        desc: "Read a unified SymbolCard prefab view: geometry, 9-slice grid, bindings, child hierarchy, text info, attached scripts, and Xrefs.",
    },
    SceneGetTimeline {
        rpc: "scene.get_timeline",
        mcp: "scene_get_timeline",
        req: SceneGetTimelineParams,
        resp: SceneGetTimelineResult,
        read_only: true,
        idempotent: true,
        desc: "Read lifted DisplayList timeline tracks, motion summaries, frame labels, and frame scripts for Stage or a DefineSprite.",
    },
    SceneMutateSymbol {
        rpc: "scene.mutate_symbol",
        mcp: "scene_mutate_symbol",
        req: SceneMutateSymbolParams,
        resp: SceneMutateSymbolResult,
        read_only: false,
        idempotent: false,
        desc: "Create, update, or delete symbols, class/export bindings, 9-slice scaling grids, and DisplayList timeline tracks/keyframes/tweens/labels.",
    },
    AssetManage {
        rpc: "asset.manage",
        mcp: "asset_manage",
        req: AssetManageParams,
        resp: AssetManageResult,
        read_only: false,
        idempotent: false,
        desc: "List, read, add/replace (PNG/RGBA bitmaps, MP3/WAV sounds, binary data), remove, or export standalone dependency-closed SWF asset bundles (`export_bundle`).",
    },
    CodeListUnits {
        rpc: "code.list_units",
        mcp: "code_list_units",
        req: CodeListUnitsParams,
        resp: CodeListUnitsResult,
        read_only: true,
        idempotent: true,
        desc: "List addressable AVM2 classes/scripts and AVM1 script units with exact bytecode/instruction weights, structural headers, content hashes, and protection flags.",
    },
    CodeRead {
        rpc: "code.read",
        mcp: "code_read",
        req: CodeReadParams,
        resp: CodeReadResult,
        read_only: true,
        idempotent: true,
        desc: "Read bijective Afdec-AS3 / Afdec-AS2 dialect source, structural member outline (`view=\"outline\"`), CFG IR, or raw bytecode with line spans and Xref hints.",
    },
    CodeWrite {
        rpc: "code.write",
        mcp: "code_write",
        req: CodeWriteParams,
        resp: CodeWriteResult,
        read_only: false,
        idempotent: false,
        desc: "Incrementally compile, statically verify (avmplus / AVM1), and atomically patch (or `dry_run` precheck) an AS3 class/method/script or AS2 code unit.",
    },
    CodePatchStructural {
        rpc: "code.patch_structural",
        mcp: "code_patch_structural",
        req: CodePatchStructuralParams,
        resp: CodePatchStructuralResult,
        read_only: false,
        idempotent: false,
        desc: "Apply verified (or `dry_run` prechecked) surgical structural patches: wrap_method, add_trait, remove_trait, patch_constant, inject_frame_script, or replace_basic_block.",
    },
    CodeVerify {
        rpc: "code.verify",
        mcp: "code_verify",
        req: CodeVerifyParams,
        resp: VerifyReport,
        read_only: true,
        idempotent: true,
        desc: "Run the unified static verification pipeline (SWF topology, SymbolClass/timeline invariants, AVM2 avmplus dataflow, AVM1 bounds).",
    },
    AuthorCompilePatchSwf {
        rpc: "author.compile_patch_swf",
        mcp: "author_compile_patch_swf",
        req: AuthorCompilePatchSwfParams,
        resp: AuthorCompilePatchSwfResult,
        read_only: false,
        idempotent: true,
        desc: "Compile and verify a standalone injectable Patch SWF linked zero-copy against the resident host workspace ApplicationDomain.",
    },
    VisualReadVg {
        rpc: "visual.read_vg",
        mcp: "visual_read_vg",
        req: VisualReadVgParams,
        resp: VisualReadVgResult,
        read_only: true,
        idempotent: true,
        desc: "Extract Shape, MorphShape, EditText, or SimpleButton symbols into declarative Afdec-VG JSON or lossless SVG.",
    },
    VisualWriteVg {
        rpc: "visual.write_vg",
        mcp: "visual_write_vg",
        req: VisualWriteVgParams,
        resp: VisualWriteVgResult,
        read_only: false,
        idempotent: false,
        desc: "Create or update Shape, MorphShape, EditText, or SimpleButton symbols from declarative Afdec-VG JSON or SVG.",
    },
    VisualRender {
        rpc: "visual.render",
        mcp: "visual_render",
        req: VisualRenderParams,
        resp: VisualRenderResult,
        read_only: true,
        idempotent: true,
        desc: "Headlessly rasterize Stage, Symbol, or ButtonState to RGBA8 PNG with optional AI debug_overlay bounding boxes and labels.",
    },
    VisualMeasureBounds {
        rpc: "visual.measure_bounds",
        mcp: "visual_measure_bounds",
        req: VisualMeasureBoundsParams,
        resp: VisualMeasureBoundsResult,
        read_only: true,
        idempotent: true,
        desc: "Measure exact tight visual bounds, child boxes, and dynamic EditText line count / box overflow without writing an image.",
    },
    VisualDiff {
        rpc: "visual.diff",
        mcp: "visual_diff",
        req: VisualDiffParams,
        resp: VisualDiffResult,
        read_only: true,
        idempotent: true,
        desc: "Compare two snapshots, frames, or button states at both component level (geometry, color, blend, text overflow, occlusion) and pixel level.",
    },
}

/// Returns all 28 MCP tool descriptors in deterministic spec order.
pub fn all_mcp_tool_descriptors() -> Vec<McpToolDescriptor> {
    ToolId::ALL.iter().map(|t| t.mcp_descriptor()).collect()
}
