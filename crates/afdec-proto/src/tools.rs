//! Strongly-typed Request & Response schemas for all 24 orthogonal Afdec tools / RPC methods
//! (`docs/spec/05-daemon-transactions-and-protocol.md` §4).
//!
//! Every request type is a top-level `struct` deriving `Serialize + Deserialize + JsonSchema`
//! so `schemars` guarantees `"type": "object"` at the root of every MCP `inputSchema`.

use crate::pagination::{DetailLevel, DetailProjectable};
use afdec_core::{
    AfdecUri, CharacterId, ClientScopeId, CodeUri, ColorTransform, Diagnostic, Matrix2D, MovieId,
    Rect, RectPx, RevisionId, Rgba, RgbaHex, SymbolUri, TrackId, TxId, VerifyReport, WorkspaceId,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

// ============================================================================
// Common Protocol Enums & Sub-Payloads
// ============================================================================

/// Target VM kind (`"avm1"` or `"avm2"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProtoVmKind {
    Avm1,
    #[default]
    Avm2,
}

/// Workspace open mode (`"single_file"` or `"directory"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceOpenMode {
    SingleFile,
    Directory,
}

/// Output compression policy for `workspace.save` and `author.compile_patch_swf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SaveCompression {
    #[default]
    Preserve,
    Fws,
    Cws,
    Zws,
}

/// Explicit transaction / CoW DAG / retention control action (`tx.control`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TxControlAction {
    Begin,
    Verify,
    Diff,
    Commit,
    Rollback,
    Checkout,
    Pin,
    Unpin,
    Prune,
    SetRetention,
}

/// Action for `tx.recipe` (`export`, `relocate`, `apply`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TxRecipeAction {
    Export,
    Relocate,
    Apply,
}

/// Category scope filter for `graph.search`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProtoSearchScope {
    Code,
    Symbol,
    Text,
    Constant,
    Binary,
    FrameLabel,
}

/// Traversal direction for `graph.xref`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProtoXrefDirection {
    Incoming,
    Outgoing,
    #[default]
    Both,
}

/// All 9 directed cross-reference edge kinds (`docs/spec/02` §4.1).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ProtoXrefEdgeKind {
    Instantiates,
    BindsClass,
    ExportsAs,
    ImportsFrom,
    ReadsProp,
    WritesProp,
    CallsMethod,
    BindsTextVar,
    LoadsExternalSwf,
}

/// Action for `scene.mutate_symbol`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SymbolMutateAction {
    Create,
    Update,
    Delete,
}

/// Action for `asset.manage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AssetManageAction {
    List,
    Read,
    Replace,
    Add,
    Remove,
    ExportBundle,
}

/// Code read projection mode (`code.read`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProtoCodeView {
    #[default]
    #[serde(alias = "decompiled")]
    Dialect,
    #[serde(alias = "summary")]
    Outline,
    #[serde(alias = "ir_cfg")]
    Ir,
    #[serde(alias = "raw_pcode")]
    Bytecode,
}

/// Code write mode (`code.write`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CodeWriteMode {
    #[default]
    ReplaceUnit,
    ReplaceMember,
}

/// Vector DSL format (`visual.read_vg` / `visual.write_vg`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProtoVgFormat {
    #[default]
    AfdecVg,
    Svg,
}

/// Button interactive state (`visual.render`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProtoButtonState {
    #[default]
    Up,
    Over,
    Down,
    Hit,
}

/// Semantic diff fingerprint entry (`added` / `removed`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoUriFingerprint {
    pub uri: AfdecUri,
    pub kind: String,
    pub content_hash: String,
}

/// Semantic diff modified entity entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoUriDiffSummary {
    pub uri: AfdecUri,
    pub kind: String,
    pub old_hash: String,
    pub new_hash: String,
}

/// Compact semantic revision diff payload shared across mutation & `tx.control` responses.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoSemanticDiff {
    pub base_revision: RevisionId,
    pub target_revision: RevisionId,
    pub touched_movies: Vec<String>,
    pub unchanged_count: usize,
    pub added: Vec<ProtoUriFingerprint>,
    pub removed: Vec<ProtoUriFingerprint>,
    pub modified: Vec<ProtoUriDiffSummary>,
}

// ============================================================================
// Domain 4.1: Workspace & Transaction Tools (#1 – #6)
// ============================================================================

/// Tool #1 (`workspace.open` / `workspace_open`): mount a single `.swf` or multi-SWF directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceOpenParams {
    /// Absolute or relative path to a `.swf` file or directory of `.swf` files.
    pub path: String,
    #[serde(default)]
    pub mode: Option<WorkspaceOpenMode>,
    #[serde(default)]
    pub max_depth: Option<u8>,
    #[serde(default)]
    pub warmup_index: Option<bool>,
    #[serde(default)]
    pub alias: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OpenedMovieSummary {
    pub alias: String,
    pub path: String,
    pub swf_version: u8,
    pub vm: String,
    pub frame_count: u16,
    pub size_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceOpenResult {
    pub workspace_id: WorkspaceId,
    pub revision_id: RevisionId,
    pub movies: Vec<OpenedMovieSummary>,
    pub warnings: Vec<String>,
}

/// Tool #2 (`workspace.create` / `workspace_create`): author a new AVM1/AVM2 SWF from scratch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceCreateParams {
    #[serde(default)]
    pub alias: Option<String>,
    #[serde(default)]
    pub vm: ProtoVmKind,
    #[serde(default)]
    pub swf_version: Option<u8>,
    #[serde(default = "default_stage_w")]
    pub width_px: f32,
    #[serde(default = "default_stage_h")]
    pub height_px: f32,
    #[serde(default = "default_fps")]
    pub fps: f32,
    #[serde(default)]
    pub frame_count: Option<u16>,
    #[serde(default)]
    pub bg_color: Option<RgbaHex>,
    #[serde(default)]
    pub document_class: Option<String>,
}

fn default_stage_w() -> f32 {
    800.0
}
fn default_stage_h() -> f32 {
    600.0
}
fn default_fps() -> f32 {
    60.0
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceCreateResult {
    pub workspace_id: WorkspaceId,
    pub revision_id: RevisionId,
    pub movie_alias: String,
}

/// Tool #3 (`workspace.status` / `workspace_status`): inspect resident workspace status & DAG.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceStatusParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ActiveTxSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_scope: Option<ClientScopeId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    pub base_revision: RevisionId,
    pub description: String,
    pub ops_count: usize,
    pub dirty_movies: Vec<String>,
    #[serde(default)]
    pub touched_entity_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RevisionHistoryEntry {
    pub id: RevisionId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<RevisionId>,
    pub summary: String,
    pub timestamp_ms: u64,
    #[serde(default)]
    pub pinned: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoRetentionPolicy {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_unpinned_revisions: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_workspace_memory_bytes: Option<usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoMemoryBreakdown {
    pub shared_raw_swf_bytes: usize,
    pub exclusive_dirty_bytes: usize,
    pub semantic_index_bytes: usize,
    pub render_cache_bytes: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoRenderMemoryStats {
    pub font_metrics_table_bytes: usize,
    pub loaded_font_outline_bytes: usize,
    pub loaded_font_file_count: usize,
    pub glyph_cache_entries: usize,
    pub glyph_cache_bytes: usize,
    pub total_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceStatusResult {
    pub workspace_id: WorkspaceId,
    pub status: String,
    pub head_revision: RevisionId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_tx: Option<ActiveTxSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_transactions: Vec<ActiveTxSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned_revisions: Vec<RevisionId>,
    #[serde(default)]
    pub retention_policy: ProtoRetentionPolicy,
    pub revision_history: Vec<RevisionHistoryEntry>,
    pub memory_bytes: usize,
    #[serde(default)]
    pub memory_breakdown: ProtoMemoryBreakdown,
    #[serde(default)]
    pub render_memory: ProtoRenderMemoryStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_rss_bytes: Option<u64>,
}

/// Tool #4 (`workspace.save` / `workspace_save`): minimal-differential writeback to `.swf`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceSaveParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub target_revision: Option<RevisionId>,
    #[serde(default)]
    pub movie: Option<String>,
    pub out_path: String,
    #[serde(default)]
    pub compression: SaveCompression,
    #[serde(default)]
    pub compact_pools: bool,
    #[serde(default = "default_true")]
    pub preserve_trailing_bytes: bool,
    #[serde(default)]
    pub verify_before_save: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SavedFileEntry {
    pub movie_alias: String,
    pub out_path: String,
    pub bytes_written: usize,
    pub dirty_tags_reencoded: usize,
    pub untouched_tags_verbatim: usize,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceSaveResultWire {
    pub revision_id: RevisionId,
    pub out_path: String,
    pub bytes_written: usize,
    pub dirty_tags_reencoded: usize,
    pub untouched_tags_verbatim: usize,
    pub sha256: String,
    pub saved_files: Vec<SavedFileEntry>,
}

/// Tool (`workspace.close` / `workspace_close`): release a resident workspace and reclaim memory.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceCloseParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    /// When `true`, also purges any idle host font outline buffers from the shared renderer.
    #[serde(default)]
    pub purge_render_caches: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceCloseResult {
    pub closed_workspace_id: WorkspaceId,
    pub remaining_workspaces: usize,
    pub render_cache_bytes_after: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_rss_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoPruneRevisionsResult {
    pub evicted_revisions: Vec<RevisionId>,
    pub remaining_revisions: usize,
    pub memory_bytes_before: usize,
    pub memory_bytes_after: usize,
}

/// Tool #5 (`tx.control` / `tx_control`): explicit MVCC CoW transaction, O(1) DAG checkout, and retention control.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TxControlParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    pub action: TxControlAction,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub target_revision: Option<RevisionId>,
    #[serde(default)]
    pub spawn_independent_tx: bool,
    #[serde(default)]
    pub verify_reparse: bool,
    #[serde(default)]
    pub max_unpinned_revisions: Option<usize>,
    #[serde(default)]
    pub max_workspace_memory_bytes: Option<usize>,
    #[serde(default)]
    pub purge_render_caches: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TxControlResultWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    pub status: String,
    pub revision_id: RevisionId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_report: Option<VerifyReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<ProtoSemanticDiff>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roundtrip_ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prune_result: Option<ProtoPruneRevisionsResult>,
}

/// Single operation inside `tx.apply_batch` (`docs/spec/05` §4.1 tool #6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BatchOp {
    CodeWrite {
        uri: CodeUri,
        source: String,
        #[serde(default)]
        expected_hash: Option<String>,
        #[serde(default)]
        deobfuscate_cluster: bool,
        #[serde(default)]
        mode: Option<CodeWriteMode>,
    },
    CodePatchStructural {
        uri: AfdecUri,
        patch: ProtoStructuralPatchOp,
    },
    SceneMutateSymbol {
        #[serde(default)]
        movie: Option<String>,
        action: SymbolMutateAction,
        #[serde(default)]
        uri: Option<SymbolUri>,
        #[serde(default)]
        spec: SymbolMutationSpec,
    },
    VisualWriteVg {
        #[serde(default)]
        movie: Option<String>,
        #[serde(default)]
        target_uri: Option<SymbolUri>,
        #[serde(default)]
        format: ProtoVgFormat,
        spec_or_svg: Value,
        #[serde(default)]
        planar_weld: bool,
    },
    AssetManage {
        action: AssetManageAction,
        #[serde(default)]
        movie: Option<String>,
        #[serde(default)]
        uri: Option<AfdecUri>,
        #[serde(default)]
        payload_base64_or_utf8: Option<String>,
        #[serde(default)]
        source_path: Option<String>,
        #[serde(default)]
        mime_hint: Option<String>,
        #[serde(default)]
        width: Option<u16>,
        #[serde(default)]
        height: Option<u16>,
    },
}

/// Tool #6 (`tx.apply_batch` / `tx_apply_batch`): atomic multi-op turn with verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TxApplyBatchParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub summary: Option<String>,
    pub ops: Vec<BatchOp>,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default)]
    pub verify_reparse: bool,
    #[serde(default)]
    pub visual_diff_targets: Vec<ProtoRenderTarget>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TxApplyBatchResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    pub applied_count: usize,
    pub committed: bool,
    pub dry_run: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision_id: Option<RevisionId>,
    pub step_outputs: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_report: Option<VerifyReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<ProtoSemanticDiff>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roundtrip_ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visual_diffs: Vec<VisualDiffResult>,
}

/// Scalar parameter value passed into `tx.recipe` for parameterized intent substitution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ProtoRecipeParamValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
}

/// Tool (`tx.recipe` / `tx_recipe`): export, relocate, or replay drift-resistant semantic edit recipes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TxRecipeParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    pub action: TxRecipeAction,
    #[serde(default)]
    pub from_revision: Option<RevisionId>,
    #[serde(default)]
    pub to_revision: Option<RevisionId>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub source_version: Option<String>,
    /// Inline `SemanticPatchRecipe` JSON object (for `relocate` / `apply`).
    #[serde(default)]
    pub recipe: Option<Value>,
    /// Path to a `.json` recipe file on disk (for `relocate` / `apply` input, or `export` output when `out_path` is omitted).
    #[serde(default)]
    pub recipe_path: Option<String>,
    #[serde(default)]
    pub out_path: Option<String>,
    #[serde(default)]
    pub parameters: BTreeMap<String, ProtoRecipeParamValue>,
    #[serde(default)]
    pub min_confidence: Option<f64>,
    #[serde(default)]
    pub min_disambiguation_margin: Option<f64>,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default)]
    pub verify_reparse: bool,
    #[serde(default)]
    pub visual_diff_targets: Vec<ProtoRenderTarget>,
    #[serde(default)]
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TxRecipeResult {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision_id: Option<RevisionId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub committed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_run: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relocation_plan: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_report: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_report: Option<VerifyReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roundtrip_ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<ProtoSemanticDiff>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visual_diffs: Vec<VisualDiffResult>,
}

// ============================================================================
// Domain 4.2: Global Search, Overview, Xref & Diff (#7 – #10)
// ============================================================================

/// Tool #7 (`graph.overview` / `graph_overview`): high-density movie/workspace overview.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphOverviewParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    #[serde(default)]
    pub movie: Option<String>,
    #[serde(default)]
    pub detail_level: DetailLevel,
    /// When `true`, measures and includes a deterministic visual art-style profile (`art_style`).
    #[serde(default)]
    pub include_art_style: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoMultiFileLink {
    pub from_movie: String,
    pub to_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_movie: Option<String>,
    pub kind: String,
    pub count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoMovieOverview {
    pub movie_id: MovieId,
    pub alias: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rel_path: Option<String>,
    pub vm: String,
    pub swf_version: u8,
    pub stage_size_px: RectPx,
    pub fps: f32,
    pub frame_count: u16,
    pub size_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document_class: Option<String>,
    pub symbol_counts_by_kind: BTreeMap<String, usize>,
    pub as3_class_count: usize,
    pub as2_cluster_count: usize,
    pub as2_unit_count: usize,
    pub top_packages_or_clusters: Vec<String>,
    pub protection_signals: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GraphOverviewResult {
    pub detail_level: DetailLevel,
    pub movie_count: usize,
    pub sidecar_file_count: usize,
    pub total_symbols: usize,
    pub total_as3_classes: usize,
    pub total_as2_units: usize,
    pub total_xref_edges: usize,
    /// Primary movie fields surfaced at top level for single-SWF ergonomics (`docs/spec/05` §4.2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vm: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swf_version: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage_size_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fps: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document_class: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_counts_by_kind: BTreeMap<String, usize>,
    pub top_packages_or_clusters: Vec<String>,
    pub multi_file_link_count: usize,
    pub multi_file_links: Vec<ProtoMultiFileLink>,
    pub protection_signals: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub art_style: Option<String>,
    pub movies: Vec<ProtoMovieOverview>,
}

impl DetailProjectable for GraphOverviewResult {
    fn project_detail(&mut self, level: DetailLevel) {
        self.detail_level = level;
        match level {
            DetailLevel::Summary => {
                self.top_packages_or_clusters.truncate(3);
                self.multi_file_links.clear();
                for m in &mut self.movies {
                    m.top_packages_or_clusters.truncate(3);
                    m.symbol_counts_by_kind.clear();
                }
                if self.movies.len() > 16 {
                    self.movies.truncate(16);
                }
            }
            DetailLevel::Standard => {
                self.top_packages_or_clusters.truncate(12);
                for m in &mut self.movies {
                    m.top_packages_or_clusters.truncate(12);
                }
            }
            DetailLevel::Full => {}
        }
    }
}

/// Tool #8 (`graph.search` / `graph_search`): cross-scope search with pagination.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphSearchParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    pub query: String,
    #[serde(default)]
    pub regex: bool,
    #[serde(default, alias = "scopes")]
    pub scope: Option<Vec<ProtoSearchScope>>,
    #[serde(default)]
    pub movie: Option<String>,
    #[serde(default)]
    pub cursor: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoSearchMatch {
    pub uri: AfdecUri,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<ProtoSearchScope>,
    pub kind: String,
    pub snippet: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_or_offset: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub column: Option<u32>,
    pub score: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphSearchResult {
    pub matches: Vec<ProtoSearchMatch>,
    pub total_matches: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

/// Tool #9 (`graph.xref` / `graph_xref`): multi-hop strongly-typed cross-reference query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphXrefParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    /// Target entity URI (`swf://...`), text-variable anchor (`...#var:<name>`), dynamic AVM1 identifier (`as2_ident:<name>`), or external SWF URL (`url:<target>`).
    pub uri: String,
    #[serde(default)]
    pub direction: ProtoXrefDirection,
    #[serde(default)]
    pub edge_kinds: Option<Vec<ProtoXrefEdgeKind>>,
    #[serde(default)]
    pub depth: Option<u32>,
    #[serde(default)]
    pub cursor: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoXrefEdge {
    pub from: String,
    pub to: String,
    pub kind: ProtoXrefEdgeKind,
    pub hop: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location_hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphXrefResult {
    pub root: String,
    pub edges: Vec<ProtoXrefEdge>,
    #[serde(default)]
    pub total_edges: usize,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

/// Tool #10 (`graph.diff_revisions` / `graph_diff_revisions`): CoW revision or external SWF diff.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphDiffRevisionsParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub from_revision: Option<RevisionId>,
    #[serde(default)]
    pub to_revision: Option<RevisionId>,
    #[serde(default)]
    pub movie: Option<String>,
    #[serde(default)]
    pub compare_external_swf: Option<String>,
    #[serde(default)]
    pub detail_level: DetailLevel,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphDiffRevisionsResult {
    pub detail_level: DetailLevel,
    pub unchanged_count: usize,
    pub added_count: usize,
    pub removed_count: usize,
    pub modified_count: usize,
    pub added: Vec<ProtoUriFingerprint>,
    pub removed: Vec<ProtoUriFingerprint>,
    pub modified: Vec<ProtoUriDiffSummary>,
}

impl DetailProjectable for GraphDiffRevisionsResult {
    fn project_detail(&mut self, level: DetailLevel) {
        self.detail_level = level;
        match level {
            DetailLevel::Summary => {
                self.added.truncate(10);
                self.removed.truncate(10);
                self.modified.truncate(10);
            }
            DetailLevel::Standard | DetailLevel::Full => {}
        }
    }
}

/// Tool (`graph.impact` / `graph_impact`): cross-code, scene, UI layout & multi-SWF impact and intent slice.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphImpactParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub revision_id: Option<RevisionId>,
    #[serde(default)]
    pub read_committed: bool,
    #[serde(default)]
    pub seed_uri: Option<AfdecUri>,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub numeric_clues: Vec<i64>,
    #[serde(default)]
    pub movie: Option<String>,
    #[serde(default)]
    pub max_hops: Option<u8>,
    #[serde(default)]
    pub case_insensitive_keywords: Option<bool>,
    #[serde(default)]
    pub detail_level: DetailLevel,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoImpactCodeHit {
    pub uri: CodeUri,
    pub movie: String,
    pub vm: String,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub member_or_symbol: Option<String>,
    pub snippet: String,
    pub evidence: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matched_clues: Vec<String>,
    pub polymorphic_contract_risk: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contract_detail: Option<String>,
    pub cross_swf: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoCoupledBackgroundInfo {
    pub background_uri: SymbolUri,
    pub character_id: CharacterId,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scaling_grid_px: Option<RectPx>,
    pub has_nine_slice_grid: bool,
    pub encloses_grid: bool,
    pub coupling_note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoGridLayoutCoupling {
    pub container_uri: SymbolUri,
    pub cell_symbol_uri: SymbolUri,
    pub cell_character_id: CharacterId,
    pub instance_count: usize,
    pub rows: usize,
    pub cols: usize,
    pub origin_px: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub col_spacing_px: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_spacing_px: Option<f64>,
    pub uniform_pitch: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_bounds_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name_pattern: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matches_capacity_clue: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coupled_backgrounds: Vec<ProtoCoupledBackgroundInfo>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoImpactSymbolSlice {
    pub symbol: SceneGetSymbolResult,
    pub inclusion_reason: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parent_containers: Vec<SymbolUri>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_text_variables: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub grid_layouts: Vec<ProtoGridLayoutCoupling>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoImpactAssetRef {
    pub uri: AfdecUri,
    pub symbol_uri: SymbolUri,
    pub movie: String,
    pub character_id: CharacterId,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub referenced_by: Vec<SymbolUri>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoCrossSwfLinkEdge {
    pub from_movie: String,
    pub to_movie: String,
    pub mechanism: String,
    pub from_entity: String,
    pub to_entity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoCrossSwfBreakageRisk {
    pub kind: String,
    pub provider_movie: String,
    pub consumer_movie: String,
    pub target_entity: String,
    pub message: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoCrossSwfImpactSummary {
    pub primary_movies: Vec<String>,
    pub affected_movies: Vec<String>,
    pub links: Vec<ProtoCrossSwfLinkEdge>,
    pub breakage_risks: Vec<ProtoCrossSwfBreakageRisk>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GraphImpactResult {
    pub detail_level: DetailLevel,
    pub resolved_seeds: Vec<AfdecUri>,
    pub effective_keywords: Vec<String>,
    pub effective_numeric_clues: Vec<i64>,
    pub code_hit_count: usize,
    pub code_hits: Vec<ProtoImpactCodeHit>,
    pub symbol_count: usize,
    pub symbols: Vec<ProtoImpactSymbolSlice>,
    pub grid_layouts: Vec<ProtoGridLayoutCoupling>,
    pub assets: Vec<ProtoImpactAssetRef>,
    pub cross_swf: ProtoCrossSwfImpactSummary,
}

impl DetailProjectable for GraphImpactResult {
    fn project_detail(&mut self, level: DetailLevel) {
        self.detail_level = level;
        match level {
            DetailLevel::Summary => {
                self.code_hits.truncate(16);
                self.symbols.truncate(8);
                self.assets.truncate(16);
            }
            DetailLevel::Standard | DetailLevel::Full => {}
        }
    }
}

// ============================================================================
// Domain 4.3: Scene, Prefab, Timeline & Assets (#11 – #14)
// ============================================================================

/// Tool #11 (`scene.get_symbol` / `scene_get_symbol`): unified SymbolCard prefab projection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SceneGetSymbolParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    pub uri: SymbolUri,
    #[serde(default)]
    pub detail_level: DetailLevel,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoExternalImportRef {
    pub raw_url: String,
    pub export_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_movie: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_symbol_uri: Option<SymbolUri>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoSymbolBindings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub as3_class: Option<String>,
    pub as2_export_names: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub imported_from: Option<ProtoExternalImportRef>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoChildInstanceSummary {
    pub depth: u16,
    pub character_id: CharacterId,
    pub child_uri: SymbolUri,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub child_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub start_frame: u16,
    pub end_frame: u16,
    pub keyframe_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_depth: Option<u16>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub button_states: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_matrix: Option<Matrix2D>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub motion_summaries: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoTextSymbolSummary {
    pub is_dynamic: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variable_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decoded_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_id: Option<CharacterId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_height_twips: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_color: Option<Rgba>,
    pub html: bool,
    pub multiline: bool,
    pub word_wrap: bool,
    pub read_only: bool,
    pub password: bool,
    pub auto_size: bool,
    pub border: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoAttachedCodeRef {
    pub uri: CodeUri,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoXrefPeerSummary {
    pub peer: String,
    pub kind: ProtoXrefEdgeKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location_hint: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoXrefSummary {
    pub incoming_count: usize,
    pub outgoing_count: usize,
    pub incoming: Vec<ProtoXrefPeerSummary>,
    pub outgoing: Vec<ProtoXrefPeerSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SceneGetSymbolResult {
    pub detail_level: DetailLevel,
    pub uri: SymbolUri,
    pub movie_id: MovieId,
    pub character_id: CharacterId,
    pub kind: String,
    pub content_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds_twips: Option<Rect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scaling_grid_px: Option<RectPx>,
    pub bindings: ProtoSymbolBindings,
    pub children_count: usize,
    pub children: Vec<ProtoChildInstanceSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_info: Option<ProtoTextSymbolSummary>,
    pub attached_code_count: usize,
    pub attached_code: Vec<ProtoAttachedCodeRef>,
    pub xref_summary: ProtoXrefSummary,
}

impl DetailProjectable for SceneGetSymbolResult {
    fn project_detail(&mut self, level: DetailLevel) {
        self.detail_level = level;
        match level {
            DetailLevel::Summary => {
                self.children.clear();
                self.attached_code.truncate(8);
                self.xref_summary.incoming.clear();
                self.xref_summary.outgoing.clear();
            }
            DetailLevel::Standard => {
                self.xref_summary.incoming.truncate(32);
                self.xref_summary.outgoing.truncate(32);
            }
            DetailLevel::Full => {}
        }
    }
}

/// Tool #12 (`scene.get_timeline` / `scene_get_timeline`): DisplayList tracks, labels & scripts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SceneGetTimelineParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    pub uri: SymbolUri,
    #[serde(default)]
    pub frame_range: Option<[u16; 2]>,
    #[serde(default)]
    pub include_raw_keyframes: Option<bool>,
    #[serde(default)]
    pub detail_level: DetailLevel,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoFrameLabel {
    pub frame: u16,
    pub name: String,
    pub is_anchor: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoFrameScript {
    pub frame: u16,
    pub action_index: u32,
    pub uri: CodeUri,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoTrackKeyframe {
    pub frame: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix: Option<Matrix2D>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_px: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_px: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_x: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_y: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_transform: Option<ColorTransform>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filters: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend_mode: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_as_bitmap: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background_color: Option<Rgba>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name_override: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoTimelineTrack {
    pub track_id: TrackId,
    pub depth: u16,
    pub character_id: CharacterId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub start_frame: u16,
    pub end_frame: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_depth: Option<u16>,
    pub clip_actions: Vec<CodeUri>,
    pub keyframes: Vec<ProtoTrackKeyframe>,
    pub motion_summaries: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SceneGetTimelineResult {
    pub detail_level: DetailLevel,
    pub uri: SymbolUri,
    pub frame_count: u16,
    pub labels: Vec<ProtoFrameLabel>,
    pub track_count: usize,
    pub tracks: Vec<ProtoTimelineTrack>,
    pub frame_scripts: Vec<ProtoFrameScript>,
}

impl DetailProjectable for SceneGetTimelineResult {
    fn project_detail(&mut self, level: DetailLevel) {
        self.detail_level = level;
        match level {
            DetailLevel::Summary => {
                for t in &mut self.tracks {
                    t.keyframes.truncate(1);
                }
                self.tracks.truncate(32);
            }
            DetailLevel::Standard | DetailLevel::Full => {}
        }
    }
}

/// Timeline mutation operation nested inside [`SymbolMutationSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ProtoTimelineMutationOp {
    AddTrack {
        depth: u16,
        character_id: CharacterId,
        #[serde(default)]
        instance_name: Option<String>,
        start_frame: u16,
        end_frame: u16,
        #[serde(default)]
        clip_depth: Option<u16>,
        #[serde(default)]
        initial_keyframe: Option<ProtoTrackKeyframe>,
    },
    ReplaceTrack {
        depth: u16,
        replace_frame: u16,
        end_frame: u16,
        new_character_id: CharacterId,
        #[serde(default)]
        override_keyframe: Option<ProtoTrackKeyframe>,
    },
    RemoveTrack {
        track_id: TrackId,
    },
    RenameInstance {
        track_id: TrackId,
        #[serde(default)]
        new_name: Option<String>,
    },
    SetKeyframe {
        track_id: TrackId,
        keyframe: ProtoTrackKeyframe,
    },
    SetClipDepth {
        track_id: TrackId,
        #[serde(default)]
        clip_depth: Option<u16>,
    },
    SetFrameCount {
        frame_count: u16,
        #[serde(default)]
        extend_active_tracks: bool,
    },
    ExtendTrack {
        track_id: TrackId,
        new_end_frame: u16,
    },
    RemoveKeyframe {
        track_id: TrackId,
        frame: u16,
    },
    SetTween {
        track_id: TrackId,
        start_frame: u16,
        end_frame: u16,
        #[serde(default)]
        target_matrix: Option<Matrix2D>,
        #[serde(default)]
        target_color_transform: Option<ColorTransform>,
        #[serde(default)]
        easing: f32,
    },
    ClearTracks {
        #[serde(default)]
        depth_range: Option<[u16; 2]>,
    },
    AddFrameLabel {
        frame: u16,
        name: String,
        #[serde(default)]
        is_anchor: bool,
    },
    RemoveFrameLabel {
        frame: u16,
        name: String,
    },
}

/// Declarative symbol & timeline mutation specification (`scene.mutate_symbol`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SymbolMutationSpec {
    #[serde(default)]
    pub frame_count: Option<u16>,
    #[serde(default)]
    pub extend_active_tracks: bool,
    #[serde(default)]
    pub export_name: Option<String>,
    #[serde(default)]
    pub clear_export_name: bool,
    #[serde(default)]
    pub as3_class: Option<String>,
    #[serde(default)]
    pub clear_as3_class: bool,
    #[serde(default)]
    pub scaling_grid_px: Option<RectPx>,
    #[serde(default)]
    pub clear_scaling_grid: bool,
    #[serde(default)]
    pub timeline_ops: Vec<ProtoTimelineMutationOp>,
}

/// Tool #13 (`scene.mutate_symbol` / `scene_mutate_symbol`): create/update/delete symbols & timelines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SceneMutateSymbolParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub movie: Option<String>,
    pub action: SymbolMutateAction,
    #[serde(default)]
    pub uri: Option<SymbolUri>,
    #[serde(default)]
    pub spec: SymbolMutationSpec,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SceneMutateSymbolResult {
    pub uri: SymbolUri,
    pub character_id: CharacterId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision_id: Option<RevisionId>,
    pub committed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<ProtoSemanticDiff>,
}

/// Tool #14 (`asset.manage` / `asset_manage`): list/read/replace/add/remove binary & media assets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AssetManageParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    pub action: AssetManageAction,
    #[serde(default)]
    pub movie: Option<String>,
    #[serde(default)]
    pub uri: Option<AfdecUri>,
    /// Multiple symbol/asset URIs to package together when `action = "export_bundle"`.
    #[serde(default)]
    pub uris: Vec<AfdecUri>,
    #[serde(default)]
    pub payload_base64_or_utf8: Option<String>,
    /// Optional local file path to read raw asset payload bytes from (`add` / `replace`).
    #[serde(default)]
    pub source_path: Option<String>,
    /// Optional local file path to write exported asset or standalone `.swf` bundle bytes to (`read` / `export_bundle`).
    #[serde(default)]
    pub out_path: Option<String>,
    #[serde(default)]
    pub inflate_zlib: bool,
    /// When `action = "export_bundle"`, preserve AVM1 `DoInitAction` or synthesize verified AVM2 stub classes for bound symbols.
    #[serde(default)]
    pub include_code: bool,
    /// When `action = "export_bundle"`, emit CWS zlib-compressed SWF (`true`, default) or uncompressed FWS (`false`).
    #[serde(default = "default_true")]
    pub compress: bool,
    #[serde(default)]
    pub mime_hint: Option<String>,
    #[serde(default)]
    pub width: Option<u16>,
    #[serde(default)]
    pub height: Option<u16>,
    #[serde(default)]
    pub cursor: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoAssetSummary {
    pub uri: AfdecUri,
    pub movie: String,
    pub character_id: CharacterId,
    pub kind: String,
    pub byte_len: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub as3_class: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub export_names: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AssetManageResult {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assets: Option<Vec<ProtoAssetSummary>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_assets: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_utf8_or_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_len: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uri: Option<AfdecUri>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub character_id: Option<CharacterId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exported_character_ids: Option<Vec<CharacterId>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol_bindings: Option<BTreeMap<u16, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision_id: Option<RevisionId>,
}

// ============================================================================
// Domain 4.4: Dual-VM Code Authoring & Structural Micro-Patching (#15 – #20)
// ============================================================================

/// Tool #15 (`code.list_units` / `code_list_units`): paginated list of AVM1/AVM2 code units.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeListUnitsParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    #[serde(default)]
    pub movie: Option<String>,
    #[serde(default)]
    pub vm: Option<ProtoVmKind>,
    #[serde(default)]
    pub package_prefix: Option<String>,
    #[serde(default)]
    pub filter_obfuscated: Option<bool>,
    #[serde(default)]
    pub cursor: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoCodeUnitItem {
    pub uri: CodeUri,
    pub vm: String,
    pub name: String,
    #[serde(default)]
    pub unit_kind: String,
    pub content_hash: String,
    pub line_estimate: u32,
    #[serde(default)]
    pub bytecode_bytes: u32,
    #[serde(default)]
    pub instruction_count: u32,
    #[serde(default)]
    pub method_count: u32,
    #[serde(default)]
    pub field_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub super_class: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interfaces: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_symbols: Vec<u16>,
    pub has_raw_blocks: bool,
    pub protection_flags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeListUnitsResult {
    pub units: Vec<ProtoCodeUnitItem>,
    pub total_units: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

/// Tool #16 (`code.read` / `code_read`): read `Afdec-AS3` / `Afdec-AS2` dialect, CFG IR, or bytecode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeReadParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    pub uri: CodeUri,
    #[serde(default)]
    pub view: ProtoCodeView,
    #[serde(default)]
    pub line_range: Option<[u32; 2]>,
    #[serde(default)]
    pub include_xref_hints: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoOutlineMember {
    pub kind: String,
    pub name: String,
    pub signature: String,
    #[serde(default)]
    pub is_static: bool,
    #[serde(default)]
    pub visibility: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub member_uri: Option<CodeUri>,
    #[serde(default)]
    pub bytecode_bytes: u32,
    #[serde(default)]
    pub instruction_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_span: Option<[u32; 2]>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoCodeOutline {
    pub unit_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub super_class: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interfaces: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_symbols: Vec<u16>,
    #[serde(default)]
    pub members: Vec<ProtoOutlineMember>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeReadResult {
    pub uri: CodeUri,
    pub vm: String,
    pub content_hash: String,
    pub view: ProtoCodeView,
    pub total_lines: u32,
    #[serde(default)]
    pub bytecode_bytes: u32,
    #[serde(default)]
    pub instruction_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_range: Option<[u32; 2]>,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<ProtoCodeOutline>,
    pub raw_block_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xref_hints: Option<Vec<ProtoXrefEdge>>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Tool #17 (`code.write` / `code_write`): compile, verify, and atomically patch AVM1/AVM2 code.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeWriteParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    pub uri: CodeUri,
    pub source: String,
    #[serde(default)]
    pub expected_hash: Option<String>,
    #[serde(default)]
    pub deobfuscate_cluster: bool,
    #[serde(default)]
    pub mode: Option<CodeWriteMode>,
    /// Stateless compile + bytecode verification preflight without advancing MVCC revision or mutating active transactions.
    #[serde(default, alias = "validate_only")]
    pub dry_run: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeWriteResult {
    pub uri: CodeUri,
    pub new_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision_id: Option<RevisionId>,
    pub committed: bool,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_report: Option<VerifyReport>,
    pub compiled_bytes_delta: i64,
}

/// Wrapping mode for `ProtoStructuralPatchOp::WrapMethod`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ProtoMethodWrapMode {
    Before {
        before_stmts: String,
    },
    After {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result_var: Option<String>,
        after_stmts: String,
    },
    Around {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        orig_alias: Option<String>,
        wrapper_body: String,
    },
}

/// Constant literal value for `ProtoStructuralPatchOp::PatchConstant`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum ProtoConstantValue {
    Int(i32),
    Uint(u32),
    Number(f64),
    String(String),
    Bool(bool),
}

/// Constant selector for `ProtoStructuralPatchOp::PatchConstant`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "by", rename_all = "snake_case")]
pub enum ProtoConstantSelector {
    BytecodeOffset {
        offset: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        push_item_index: Option<usize>,
    },
    MatchValue {
        expected: ProtoConstantValue,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        occurrence: Option<usize>,
    },
}

/// Frame script injection placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProtoFrameInjectPlacement {
    Prepend,
    Append,
    Replace,
}

/// Basic-block range selector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "by", rename_all = "snake_case")]
pub enum ProtoBlockRangeSelector {
    BlockIds { start_block: u32, end_block: u32 },
    BytecodeSpan { start_offset: u32, end_offset: u32 },
}

/// Basic-block replacement payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "source", rename_all = "snake_case")]
pub enum ProtoBlockReplacementPayload {
    Asm(String),
    Statements(String),
}

/// High-frequency dual-VM structural micro-patch op (`code.patch_structural`, `docs/spec/03` §3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ProtoStructuralPatchOp {
    WrapMethod {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        function_name: Option<String>,
        mode: ProtoMethodWrapMode,
    },
    AddTrait {
        member_source: String,
    },
    RemoveTrait {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        member_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        is_static: Option<bool>,
    },
    PatchConstant {
        selector: ProtoConstantSelector,
        new_value: ProtoConstantValue,
    },
    InjectFrameScript {
        frame: u16,
        placement: ProtoFrameInjectPlacement,
        source: String,
    },
    ReplaceBasicBlock {
        range: ProtoBlockRangeSelector,
        payload: ProtoBlockReplacementPayload,
    },
}

/// Tool #18 (`code.patch_structural` / `code_patch_structural`): surgical structural patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CodePatchStructuralParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    pub uri: AfdecUri,
    pub op: ProtoStructuralPatchOp,
    /// Stateless structural patch + bytecode verification preflight without advancing MVCC revision or mutating active transactions.
    #[serde(default, alias = "validate_only")]
    pub dry_run: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodePatchStructuralResult {
    pub uri: AfdecUri,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_bridge_name: Option<String>,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision_id: Option<RevisionId>,
    pub committed: bool,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_report: Option<VerifyReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<ProtoSemanticDiff>,
}

/// Tool #19 (`code.verify` / `code_verify`): static verification pipeline.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeVerifyParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    /// `"all_movies"` (default), `"dirty"`, a movie alias, or a specific `swf://...` URI.
    #[serde(default)]
    pub target: Option<String>,
    /// When `true`, also runs an independent emit -> reparse -> canonical semantic graph comparison (`P0-3`).
    #[serde(default)]
    pub verify_reparse: bool,
}

/// Single source unit for `author.compile_patch_swf`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoPatchSource {
    #[serde(alias = "virtual_path")]
    pub name: String,
    pub source: String,
}

/// Tool #20 (`author.compile_patch_swf` / `author_compile_patch_swf`): host-linked Patch SWF compiler.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AuthorCompilePatchSwfParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    #[serde(default)]
    pub target_movie: Option<String>,
    #[serde(default)]
    pub vm: ProtoVmKind,
    #[serde(default)]
    pub swf_version: Option<u8>,
    #[serde(default)]
    pub compression: SaveCompression,
    #[serde(default)]
    pub entry_class: Option<String>,
    pub sources: Vec<ProtoPatchSource>,
    #[serde(default)]
    pub out_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuthorCompilePatchSwfResult {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swf_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out_path: Option<String>,
    pub byte_len: usize,
    pub compile_ms: f64,
    pub compiled_classes: Vec<String>,
    pub verify_report: VerifyReport,
}

// ============================================================================
// Domain 4.5: Visual DSL & Headless Rasterization (#21 – #24)
// ============================================================================

/// Tool #21 (`visual.read_vg` / `visual_read_vg`): read Shape/Morph/EditText/Button as Afdec-VG or SVG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct VisualReadVgParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    pub uri: SymbolUri,
    #[serde(default)]
    pub format: ProtoVgFormat,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualReadVgResult {
    pub uri: SymbolUri,
    pub format: ProtoVgFormat,
    pub spec_or_svg: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scaling_grid_px: Option<RectPx>,
}

/// Tool #22 (`visual.write_vg` / `visual_write_vg`): author or update a visual symbol from Afdec-VG or SVG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualWriteVgParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub movie: Option<String>,
    #[serde(default)]
    pub target_uri: Option<SymbolUri>,
    #[serde(default)]
    pub format: ProtoVgFormat,
    /// `VisualAssetSpec` JSON object (when `format = "afdec_vg"`) or SVG XML string (`format = "svg"`).
    pub spec_or_svg: Value,
    #[serde(default)]
    pub planar_weld: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualWriteVgResult {
    pub uri: SymbolUri,
    pub character_id: CharacterId,
    pub bounds_px: RectPx,
    pub quad_curve_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision_id: Option<RevisionId>,
    pub committed: bool,
}

/// Target for `visual.render`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProtoRenderTarget {
    Stage {
        #[serde(default)]
        movie: Option<String>,
        #[serde(default = "default_frame_one")]
        frame: u16,
    },
    Symbol {
        uri: SymbolUri,
        #[serde(default = "default_frame_one")]
        frame: u16,
    },
    ButtonState {
        uri: SymbolUri,
        #[serde(default)]
        state: ProtoButtonState,
    },
}

fn default_frame_one() -> u16 {
    1
}

/// Multimodal AI debug annotation overlay options (`visual.render`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoDebugOverlay {
    #[serde(default = "default_true")]
    pub show_bounds: bool,
    #[serde(default = "default_true")]
    pub show_labels: bool,
    #[serde(default = "default_true")]
    pub show_origin_crosshair: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_step_px: Option<u32>,
}

/// Tool #23 (`visual.render` / `visual_render`): deterministic headless PNG rasterizer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualRenderParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    pub target: ProtoRenderTarget,
    #[serde(default = "default_render_scale")]
    pub scale: f32,
    #[serde(default)]
    pub region_px: Option<RectPx>,
    #[serde(default = "default_render_padding")]
    pub padding_px: f32,
    #[serde(default)]
    pub background: Option<RgbaHex>,
    #[serde(default)]
    pub isolate_child_path: Option<String>,
    #[serde(default)]
    pub debug_overlay: Option<ProtoDebugOverlay>,
    /// Optional multi-frame sprite-sheet selector (`"1-30:3"`, `"1,5,10"`, `"*"`, up to 16 frames).
    #[serde(default)]
    pub frames: Option<String>,
    /// Optional maximum longer-side pixel cap (downscales single previews or bounds sprite-sheet dimensions).
    #[serde(default)]
    pub max_side_px: Option<u32>,
    /// When `true` and `background` is omitted, composites over an `8x8` `#DCDCDC`/`#C4C4C4` checkerboard.
    #[serde(default)]
    pub checkerboard: bool,
    #[serde(default)]
    pub out_path: Option<String>,
}

fn default_render_scale() -> f32 {
    1.0
}
fn default_render_padding() -> f32 {
    4.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoChildBoxInfo {
    pub depth: u16,
    pub character_id: CharacterId,
    pub uri: SymbolUri,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub bounds_world_px: RectPx,
    pub bounds_image_px: RectPx,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clipped_by_depth: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualRenderResult {
    pub width_px: u32,
    pub height_px: u32,
    pub world_bounds_px: RectPx,
    pub child_boxes: Vec<ProtoChildBoxInfo>,
    pub png_base64_or_path: String,
    pub is_path: bool,
    pub render_ms: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frame_bounds: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_frames: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sheet_grid: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampled_from: Option<usize>,
}

/// Tool #24 (`visual.measure_bounds` / `visual_measure_bounds`): tight layout & text overflow check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct VisualMeasureBoundsParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    pub uri: SymbolUri,
    #[serde(default)]
    pub frame: Option<u16>,
    #[serde(default)]
    pub override_text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualMeasureBoundsResult {
    pub bounds_px: RectPx,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_lines: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_measured_width_px: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_measured_height_px: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_overflows_box: Option<bool>,
    pub child_boxes: Vec<ProtoChildBoxInfo>,
}

/// Tool (`visual.diff` / `visual_diff`): structured component-level & pixel-level visual comparison (`P1-3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualDiffParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub from_revision: Option<RevisionId>,
    #[serde(default)]
    pub to_revision: Option<RevisionId>,
    #[serde(default)]
    pub from_tx_id: Option<TxId>,
    #[serde(default)]
    pub to_tx_id: Option<TxId>,
    /// Shared target when comparing the same Stage/Symbol/ButtonState across snapshots.
    #[serde(default)]
    pub target: Option<ProtoRenderTarget>,
    /// Optional explicit `before` render target (overrides `target`).
    #[serde(default)]
    pub before_target: Option<ProtoRenderTarget>,
    /// Optional explicit `after` render target (overrides `target`).
    #[serde(default)]
    pub after_target: Option<ProtoRenderTarget>,
    #[serde(default = "default_render_scale")]
    pub scale: f32,
    #[serde(default)]
    pub max_side_px: Option<u32>,
    #[serde(default)]
    pub region_px: Option<RectPx>,
    #[serde(default)]
    pub isolate_child_path: Option<String>,
    #[serde(default)]
    pub epsilon_px: Option<f32>,
    #[serde(default)]
    pub channel_delta_threshold: Option<u8>,
    #[serde(default = "default_true")]
    pub align_viewport: bool,
    #[serde(default)]
    pub emit_diff_png: bool,
    #[serde(default)]
    pub out_path: Option<String>,
    #[serde(default)]
    pub detail_level: DetailLevel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoComponentSummary {
    pub component_id: String,
    pub parent_path: String,
    pub depth: u16,
    pub paint_order: usize,
    pub character_id: CharacterId,
    pub symbol_uri: SymbolUri,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub bounds_world_px: RectPx,
    pub effective_alpha: f32,
    pub blend_mode: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoGeometryChange {
    pub component_id: String,
    pub parent_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub character_id: CharacterId,
    pub bounds_before_px: RectPx,
    pub bounds_after_px: RectPx,
    pub dx_px: f32,
    pub dy_px: f32,
    pub dw_px: f32,
    pub dh_px: f32,
    pub delta_rotation_deg: f32,
    pub translated: bool,
    pub resized: bool,
    pub rotated_or_skewed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoAppearanceChange {
    pub component_id: String,
    pub parent_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub character_id_before: CharacterId,
    pub character_id_after: CharacterId,
    pub character_changed: bool,
    pub symbol_content_changed: bool,
    pub alpha_before: f32,
    pub alpha_after: f32,
    pub alpha_changed: bool,
    pub color_transform_changed: bool,
    pub blend_mode_before: String,
    pub blend_mode_after: String,
    pub blend_mode_changed: bool,
    pub filters_changed: bool,
    pub clip_changed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoTextChange {
    pub component_id: String,
    pub parent_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub character_id: CharacterId,
    pub is_dynamic: bool,
    pub text_before: String,
    pub text_after: String,
    pub text_changed: bool,
    pub font_size_changed: bool,
    pub color_changed: bool,
    pub lines_before: u32,
    pub lines_after: u32,
    pub overflows_before: bool,
    pub overflows_after: bool,
    pub overflow_changed: bool,
    pub newly_overflowing: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoOcclusionChange {
    pub kind: String,
    pub parent_path: String,
    pub component_a: String,
    pub component_b: String,
    pub order_flipped: bool,
    pub active_occlusion_changed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occluding_component_before: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occluded_component_before: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occluding_component_after: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occluded_component_after: Option<String>,
    pub overlap_area_after_px2: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualDiffResult {
    pub detail_level: DetailLevel,
    pub width_px: u32,
    pub height_px: u32,
    pub scale: f32,
    pub viewport_world_bounds_px: RectPx,
    pub identical_pixels: bool,
    pub changed_pixel_count: usize,
    pub total_pixel_count: usize,
    pub changed_ratio: f64,
    pub max_channel_delta: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_bounds_px: Option<RectPx>,
    pub has_structural_changes: bool,
    pub added_count: usize,
    pub removed_count: usize,
    pub added_components: Vec<ProtoComponentSummary>,
    pub removed_components: Vec<ProtoComponentSummary>,
    pub geometry_changes: Vec<ProtoGeometryChange>,
    pub appearance_changes: Vec<ProtoAppearanceChange>,
    pub text_changes: Vec<ProtoTextChange>,
    pub occlusion_and_order_changes: Vec<ProtoOcclusionChange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff_png_base64_or_path: Option<String>,
    #[serde(default)]
    pub is_path: bool,
    pub diff_ms: f64,
}

impl DetailProjectable for VisualDiffResult {
    fn project_detail(&mut self, level: DetailLevel) {
        self.detail_level = level;
        match level {
            DetailLevel::Summary => {
                self.added_components.truncate(8);
                self.removed_components.truncate(8);
                self.geometry_changes.truncate(16);
                self.appearance_changes.truncate(16);
                self.text_changes.truncate(16);
                self.occlusion_and_order_changes.truncate(16);
            }
            DetailLevel::Standard | DetailLevel::Full => {}
        }
    }
}

// ============================================================================
// Host Workbench Local JSON-RPC Extension Payloads (`host.*`, non-MCP)
// ============================================================================

/// Local JSON-RPC `host.prepare_swf` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct HostPrepareSwfParams {
    pub input_path: String,
    #[serde(default)]
    pub clean_out_path: Option<String>,
}

/// Single startup hook patch item for `host.export_bundle`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoHostStartupPatch {
    pub title: String,
    pub code: String,
}

/// Local JSON-RPC `host.export_bundle` request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HostExportBundleParams {
    #[serde(default)]
    pub workspace_id: Option<WorkspaceId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed: bool,
    #[serde(default)]
    pub movie: Option<String>,
    pub out_path: String,
    #[serde(default)]
    pub live: bool,
    #[serde(default)]
    pub bridge_port: Option<u16>,
    #[serde(default)]
    pub enable_fdb: bool,
    #[serde(default)]
    pub compress: bool,
    #[serde(default)]
    pub rt_source: Option<String>,
    #[serde(default)]
    pub startup_patches: Vec<ProtoHostStartupPatch>,
    #[serde(default)]
    pub fam_meta_extra: Option<Value>,
}

/// Single child item for `host.combine_swf`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtoCombineSwfItem {
    pub path: String,
    pub rel: String,
    #[serde(default)]
    pub aliases: Vec<String>,
}

/// Local JSON-RPC `host.combine_swf` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct HostCombineSwfParams {
    pub entry_path: String,
    pub items: Vec<ProtoCombineSwfItem>,
    pub out_path: String,
    #[serde(default)]
    pub fam_loader_template: Option<String>,
    #[serde(default)]
    pub fam_url_loader_template: Option<String>,
    #[serde(default)]
    pub pack_as2_template: Option<String>,
}
