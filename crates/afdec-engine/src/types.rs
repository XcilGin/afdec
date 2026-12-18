//! Strongly-typed request, response, state, and mutation payloads for `afdec-engine`
//! (`Serialize + Deserialize + JsonSchema`, aligned with `docs/spec/05` §4).

use crate::diff::SemanticDiff;
use afdec_author::{AuthorCompression, RecipeExecutionReport};
use afdec_core::{
    AfdecUri, CharacterId, ClientScopeId, CodeUri, ColorTransform, Matrix2D, RectPx, RevisionId,
    SymbolUri, TrackId, TxId, VerifyReport, WorkspaceId,
};
use afdec_graph::{
    RoundtripEquivalenceReport, StructuralPatchOp, TrackKeyframe, VgFormat, VisualWriteOutput,
    WorkspaceGraph, WorkspaceOverview, XrefDirection, XrefEdgeKind,
};
use afdec_render::{RenderMemoryStats, StructuredVisualDiffReport};
use afdec_vg::VisualAssetSpec;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;

/// Dual-mode workspace lifecycle state (`docs/spec/05` §1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceStatus {
    Committed,
    TxPending,
    Verifying,
    TxFailed,
    Closed,
}

/// Session and MVCC transaction routing context (`P0-1`).
///
/// - When `tx_id` is `Some(id)`: explicitly binds reads/writes/verify/commit/rollback to `id`,
///   regardless of `scope` (enabling multi-agent collaborative editing on a shared `TxId`).
/// - When `tx_id` is `None`:
///   - If `!read_committed_only` and `scope` owns an active transaction in the workspace,
///     automatically binds to that session's transaction (preserving 100% pipeline compatibility).
///   - Otherwise, reads observe the committed `head` snapshot (strict snapshot isolation with
///     zero dirty-read leakage) and implicit writes execute atomically on committed `head`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct TxContext {
    #[serde(default)]
    pub scope: Option<ClientScopeId>,
    #[serde(default)]
    pub tx_id: Option<TxId>,
    #[serde(default)]
    pub read_committed_only: bool,
    /// When `true` during `TxAction::Begin`, permits the same `ClientScopeId` to open an
    /// additional concurrent independent transaction in the same workspace.
    #[serde(default)]
    pub spawn_independent_tx: bool,
}

impl Default for TxContext {
    fn default() -> Self {
        Self::default_client()
    }
}

impl TxContext {
    /// Context for the default legacy client scope (`ClientScopeId::DEFAULT`, `tx_id: None`).
    #[inline]
    pub const fn default_client() -> Self {
        Self {
            scope: Some(ClientScopeId::DEFAULT),
            tx_id: None,
            read_committed_only: false,
            spawn_independent_tx: false,
        }
    }

    /// Context scoped to a specific client session (`tx_id: None`, auto-binds only to `scope`'s own tx).
    #[inline]
    pub const fn for_scope(scope: ClientScopeId) -> Self {
        Self {
            scope: Some(scope),
            tx_id: None,
            read_committed_only: false,
            spawn_independent_tx: false,
        }
    }

    /// Context explicitly targeting a specific `TxId` (supports cross-client collaborative editing).
    #[inline]
    pub const fn for_tx(tx_id: TxId) -> Self {
        Self {
            scope: None,
            tx_id: Some(tx_id),
            read_committed_only: false,
            spawn_independent_tx: false,
        }
    }

    /// Context combining a caller `ClientScopeId` and an explicit `TxId`.
    #[inline]
    pub const fn for_scope_and_tx(scope: ClientScopeId, tx_id: TxId) -> Self {
        Self {
            scope: Some(scope),
            tx_id: Some(tx_id),
            read_committed_only: false,
            spawn_independent_tx: false,
        }
    }

    /// Read-committed-only context (`tx_id: None`, `read_committed_only: true`): always reads `head`.
    #[inline]
    pub const fn read_committed() -> Self {
        Self {
            scope: None,
            tx_id: None,
            read_committed_only: true,
            spawn_independent_tx: false,
        }
    }

    /// Unscoped context (`scope: None`, `tx_id: None`): reads/writes committed `head`; `Begin` creates an unowned `TxId`.
    #[inline]
    pub const fn unscoped() -> Self {
        Self {
            scope: None,
            tx_id: None,
            read_committed_only: false,
            spawn_independent_tx: false,
        }
    }

    /// Binds an explicit `TxId`.
    #[inline]
    pub const fn with_tx_id(mut self, tx_id: TxId) -> Self {
        self.tx_id = Some(tx_id);
        self
    }

    /// Sets `read_committed_only`.
    #[inline]
    pub const fn with_read_committed(mut self, read_committed_only: bool) -> Self {
        self.read_committed_only = read_committed_only;
        self
    }

    /// Sets `spawn_independent_tx` for opening an extra parallel transaction under the same scope.
    #[inline]
    pub const fn with_independent_tx(mut self, independent: bool) -> Self {
        self.spawn_independent_tx = independent;
        self
    }
}

/// Target workspace snapshot selector for read, diff, visual comparison, impact, and recipe export (`P1` / `P2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum SnapshotSelector {
    /// Resolve via caller [`TxContext`] (active tx draft if bound, else committed `head`).
    #[default]
    ActiveContext,
    /// Current committed `head` revision.
    Head,
    /// Specific committed [`RevisionId`] in the CoW DAG.
    Revision(RevisionId),
    /// Specific active MVCC [`TxId`] draft.
    Transaction(TxId),
    /// Baseline snapshot prior to `ActiveContext`: `tx.base_revision` when bound to a transaction,
    /// or `head`'s parent revision (`head` itself when `head` has no parent).
    BaselineOfContext,
}

/// Configurable revision retention budget for automatic and manual DAG pruning (`P0-2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct RetentionPolicy {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_unpinned_revisions: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_workspace_memory_bytes: Option<usize>,
}

/// Telemetry returned after running [`crate::Engine::prune_revisions`] or updating [`RetentionPolicy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PruneRevisionsResult {
    pub evicted_revisions: Vec<RevisionId>,
    pub remaining_revisions: usize,
    pub memory_bytes_before: usize,
    pub memory_bytes_after: usize,
}

/// Pointer-deduplicated resident memory breakdown of a workspace across all live revisions and drafts (`P0-2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceMemoryBreakdown {
    /// Deduplicated uncompressed SWF/ABC backing buffers (`SwfContainer.raw` & standalone `backing_bytes`).
    pub shared_raw_swf_bytes: usize,
    /// Deduplicated owned dirty tag payloads, appended ABC constant-pool entries, and rewritten method bytecodes.
    pub exclusive_dirty_bytes: usize,
    /// Deduplicated resident bytes of symbol tables, `TimelineModel` `Arc`s, `XrefGraph` `Arc`s,
    /// `ApplicationDomainIndex` `Arc`s, and `EntityFingerprint` tables.
    pub semantic_index_bytes: usize,
    /// Resident rasterization cache bytes attributed to this workspace (default `0` when cold).
    pub render_cache_bytes: usize,
}

impl WorkspaceMemoryBreakdown {
    /// Total deduplicated resident workspace bytes across all four buckets.
    #[inline]
    pub const fn total_bytes(&self) -> usize {
        self.shared_raw_swf_bytes
            .saturating_add(self.exclusive_dirty_bytes)
            .saturating_add(self.semantic_index_bytes)
            .saturating_add(self.render_cache_bytes)
    }
}

/// Immutable, `Arc`-shared CoW revision snapshot in a workspace's revision DAG.
#[derive(Debug, Clone)]
pub struct RevisionSnapshot {
    pub revision_id: RevisionId,
    pub parent_revision: Option<RevisionId>,
    pub timestamp_ms: u64,
    pub description: String,
    pub graph: Arc<WorkspaceGraph>,
    pub render_epoch: u64,
}

/// Lightweight serializable summary of a [`RevisionSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RevisionSummary {
    pub revision_id: RevisionId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_revision: Option<RevisionId>,
    pub timestamp_ms: u64,
    pub description: String,
    #[serde(default)]
    pub pinned: bool,
}

impl RevisionSummary {
    pub fn from_snapshot(s: &RevisionSnapshot, pinned: bool) -> Self {
        Self {
            revision_id: s.revision_id,
            parent_revision: s.parent_revision,
            timestamp_ms: s.timestamp_ms,
            description: s.description.clone(),
            pinned,
        }
    }
}

impl From<&RevisionSnapshot> for RevisionSummary {
    fn from(s: &RevisionSnapshot) -> Self {
        Self::from_snapshot(s, false)
    }
}

/// Request to mount a single SWF file or a directory of SWFs into [`crate::Engine`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceOpenRequest {
    pub path: PathBuf,
    #[serde(default = "default_open_max_depth")]
    pub max_depth: u8,
    #[serde(default)]
    pub alias: Option<String>,
}

fn default_open_max_depth() -> u8 {
    8
}

/// Result of opening or creating a workspace.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceHandleInfo {
    pub workspace_id: WorkspaceId,
    pub head_revision: RevisionId,
    pub status: WorkspaceStatus,
    pub overview: WorkspaceOverview,
}

/// Request to save a workspace (or single movie) to disk with minimal differential re-encoding.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceSaveRequest {
    pub output_path: PathBuf,
    #[serde(default)]
    pub movie_alias: Option<String>,
    #[serde(default)]
    pub compression: Option<AuthorCompression>,
    #[serde(default)]
    pub compact_pools: bool,
    #[serde(default = "default_true")]
    pub preserve_trailing_bytes: bool,
}

fn default_true() -> bool {
    true
}

/// Extended options for saving a specific [`RevisionId`] or enforcing pre-save guards (`P0-1`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceSaveOptions {
    /// Specific committed revision to export; defaults to current committed `head`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_revision: Option<RevisionId>,
    /// Optional caller transaction context used when `require_no_caller_active_tx` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_context: Option<TxContext>,
    /// When `true`, rejects saving only if the calling `tx_context` currently owns an uncommitted
    /// draft transaction, without ever blocking on other clients' uncommitted transactions.
    #[serde(default)]
    pub require_no_caller_active_tx: bool,
    /// When `true`, runs full static `VerifyPipeline::verify_full` on the target snapshot before saving.
    #[serde(default)]
    pub verify_before_save: bool,
}

/// Active explicit transaction telemetry returned inside [`WorkspaceDetailedStatus`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ActiveTxStatusInfo {
    pub tx_id: TxId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_scope: Option<ClientScopeId>,
    pub status: WorkspaceStatus,
    pub base_revision: RevisionId,
    pub description: String,
    pub ops_count: usize,
    pub dirty_movies: Vec<String>,
    pub touched_entity_count: usize,
}

/// Complete workspace status snapshot (`workspace.status`, `docs/spec/05` §4.1 tool #3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceDetailedStatus {
    pub workspace_id: WorkspaceId,
    pub status: WorkspaceStatus,
    pub head_revision: RevisionId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_tx: Option<ActiveTxStatusInfo>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_transactions: Vec<ActiveTxStatusInfo>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned_revisions: Vec<RevisionId>,
    #[serde(default)]
    pub retention_policy: RetentionPolicy,
    pub revision_history: Vec<RevisionSummary>,
    pub memory_bytes: usize,
    pub memory_breakdown: WorkspaceMemoryBreakdown,
    #[serde(default)]
    pub render_memory: RenderMemoryStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_rss_bytes: Option<u64>,
}

/// Enriched addressable code unit summary returned by `code_list_units_detailed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeUnitDetailedSummary {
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

/// Summary of an asset symbol returned by `asset_list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AssetEntryInfo {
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

/// Raw or decoded asset payload returned by `asset_read`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetReadOutput {
    pub uri: AfdecUri,
    pub character_id: CharacterId,
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

/// Per-movie minimal differential emission statistics returned by `workspace_save`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SavedMovieStats {
    pub movie_alias: String,
    pub output_path: String,
    pub size_bytes: usize,
    pub sha256: String,
    pub dirty_tags_reencoded: usize,
    pub untouched_tags_verbatim: usize,
}

/// Aggregated result of `workspace_save`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceSaveResult {
    pub revision_id: RevisionId,
    pub saved_files: Vec<SavedMovieStats>,
}

/// Explicit transaction and CoW DAG checkout actions (`tx.control`, `docs/spec/05` §4.1 tool #5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum TxAction {
    Begin {
        #[serde(default)]
        description: Option<String>,
    },
    Verify,
    Diff,
    Commit {
        #[serde(default)]
        description: Option<String>,
    },
    Rollback,
    Checkout {
        target_revision: RevisionId,
    },
}

/// Structured result of `tx.control`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TxControlResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    pub status: WorkspaceStatus,
    pub head_revision: RevisionId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<SemanticDiff>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_report: Option<VerifyReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roundtrip_report: Option<RoundtripEquivalenceReport>,
}

/// Single timeline mutation step applied inside [`MutationOp::SceneMutateTimeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TimelineMutationOp {
    AddTrack {
        depth: u16,
        character_id: CharacterId,
        #[serde(default)]
        instance_name: Option<String>,
        start_frame: u16,
        end_frame: u16,
        #[serde(default)]
        clip_depth: Option<u16>,
        initial_keyframe: TrackKeyframe,
    },
    ReplaceTrack {
        depth: u16,
        replace_frame: u16,
        end_frame: u16,
        new_character_id: CharacterId,
        override_keyframe: TrackKeyframe,
    },
    RemoveTrack {
        track_id: TrackId,
    },
    RenameInstance {
        track_id: TrackId,
        new_name: Option<String>,
    },
    SetKeyframe {
        track_id: TrackId,
        keyframe: TrackKeyframe,
    },
    SetClipDepth {
        track_id: TrackId,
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

/// Resolve once, on the working graph after all preceding batch operations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "target", rename_all = "snake_case")]
pub enum SymbolEditTarget {
    NewSprite {
        movie_alias: String,
        frame_count: u16,
    },
    Existing {
        uri: SymbolUri,
    },
}

/// Symbol-level scene mutation (`scene.mutate_symbol`, `docs/spec/05` §4.3 tool #13).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SceneSymbolOp {
    /// One protocol edit, including any follow-up changes to the same symbol.
    /// An absent binding leaves it untouched, an empty name removes it.
    Configure {
        target: SymbolEditTarget,
        as3_class: Option<String>,
        export_name: Option<String>,
        scaling_grid_px: Option<RectPx>,
        clear_scaling_grid: bool,
        timeline_ops: Vec<TimelineMutationOp>,
    },
    CreateSprite {
        movie_alias: String,
        #[serde(default = "default_sprite_frames")]
        frame_count: u16,
        #[serde(default)]
        export_name: Option<String>,
        #[serde(default)]
        as3_class: Option<String>,
    },
    DeleteSymbol {
        uri: SymbolUri,
    },
    BindClass {
        uri: SymbolUri,
        class_name: Option<String>,
    },
    SetExportName {
        uri: SymbolUri,
        export_name: Option<String>,
    },
    SetScalingGrid {
        uri: SymbolUri,
        splitter_px: Option<RectPx>,
    },
}

fn default_sprite_frames() -> u16 {
    1
}

/// Bitmap / binary asset mutation (`asset.manage`, `docs/spec/05` §4.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum AssetManageOp {
    Remove {
        uri: AfdecUri,
    },
    CreateBitmapRgba {
        movie_alias: String,
        width: u16,
        height: u16,
        /// Straight (non-premultiplied) RGBA8 pixel buffer (`width * height * 4` bytes).
        rgba: Vec<u8>,
    },
    CreateBitmapPng {
        movie_alias: String,
        png_bytes: Vec<u8>,
    },
    ReplaceBitmapRgba {
        uri: SymbolUri,
        width: u16,
        height: u16,
        rgba: Vec<u8>,
    },
    ReplaceBitmapPng {
        uri: SymbolUri,
        png_bytes: Vec<u8>,
    },
    CreateBinary {
        movie_alias: String,
        data: Vec<u8>,
    },
    ReplaceBinary {
        uri: SymbolUri,
        data: Vec<u8>,
    },
    CreateSound {
        movie_alias: String,
        audio_bytes: Vec<u8>,
    },
    ReplaceSound {
        uri: SymbolUri,
        audio_bytes: Vec<u8>,
    },
}

/// Unified mutation operation accepted by single calls and `apply_batch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MutationOp {
    SceneMutateTimeline {
        uri: SymbolUri,
        ops: Vec<TimelineMutationOp>,
    },
    SceneMutateSymbol(SceneSymbolOp),
    VisualWriteVg {
        movie_alias: String,
        #[serde(default)]
        target_uri: Option<SymbolUri>,
        #[serde(default)]
        format: VgFormat,
        #[serde(default)]
        spec: Option<VisualAssetSpec>,
        #[serde(default)]
        svg: Option<String>,
        #[serde(default)]
        planar_weld: bool,
    },
    AssetManage(AssetManageOp),
    CodeWrite {
        uri: CodeUri,
        source: String,
        #[serde(default)]
        expected_hash: Option<String>,
        #[serde(default)]
        deobfuscate_cluster: bool,
    },
    CodeStructuralPatch {
        uri: AfdecUri,
        op: StructuralPatchOp,
    },
}

/// Per-operation outcome telemetry inside [`BatchMutationResult`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MutationStepOutput {
    Timeline {
        uri: SymbolUri,
        frame_count: u16,
        track_count: usize,
    },
    Symbol {
        uri: SymbolUri,
        character_id: CharacterId,
        detail: String,
    },
    Visual(VisualWriteOutput),
    Asset {
        uri: SymbolUri,
        character_id: CharacterId,
        byte_len: usize,
    },
    Code {
        uri: CodeUri,
        #[serde(skip_serializing_if = "Option::is_none")]
        content_hash: Option<String>,
        #[serde(default)]
        compiled_bytes_delta: i64,
        detail: String,
    },
    StructuralPatch {
        uri: AfdecUri,
        #[serde(skip_serializing_if = "Option::is_none")]
        created_bridge_name: Option<String>,
        detail: String,
    },
}

/// Options controlling batch mutation execution (`apply_batch_with_options`, `P0-1` & `P0-3`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ApplyBatchOptions {
    #[serde(default)]
    pub dry_run: bool,
    /// When `true`, executes `afdec_graph::canonical::verify_roundtrip_equivalence` before committing
    /// so any emit-and-reparse discrepancy aborts atomically with `VerificationFailed`.
    #[serde(default)]
    pub verify_reparse: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Result of an implicit single mutation, explicit staged mutation, or `apply_batch`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct BatchMutationResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    pub revision_id: RevisionId,
    pub status: WorkspaceStatus,
    pub dry_run: bool,
    pub committed: bool,
    pub step_outputs: Vec<MutationStepOutput>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<SemanticDiff>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_report: Option<VerifyReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roundtrip_report: Option<RoundtripEquivalenceReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visual_diffs: Vec<StructuredVisualDiffReport>,
}

/// End-to-end outcome of applying a [`afdec_author::SemanticPatchRecipe`] inside [`crate::Engine`] (`P2-2`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecipeApplyEngineResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_id: Option<TxId>,
    pub revision_id: RevisionId,
    pub status: WorkspaceStatus,
    pub dry_run: bool,
    pub committed: bool,
    pub execution_report: RecipeExecutionReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<SemanticDiff>,
    pub verify_report: VerifyReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roundtrip_report: Option<RoundtripEquivalenceReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visual_diffs: Vec<StructuredVisualDiffReport>,
}

/// Code read projection mode (`code.read`, `docs/spec/05` §4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CodeReadFormat {
    #[default]
    Decompiled,
    Outline,
    IrCfg,
    RawPcode,
}

/// Top-level member header inside [`CodeUnitOutline`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeOutlineMember {
    pub kind: String,
    pub name: String,
    pub signature: String,
    pub is_static: bool,
    pub visibility: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub member_uri: Option<CodeUri>,
    pub bytecode_bytes: u32,
    pub instruction_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_span: Option<[u32; 2]>,
}

/// Structural outline and class/script inheritance header returned by `code.read`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeUnitOutline {
    pub unit_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub super_class: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interfaces: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_symbols: Vec<u16>,
    pub members: Vec<CodeOutlineMember>,
}

/// Result of `code.read`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CodeReadOutput {
    pub uri: CodeUri,
    pub format: CodeReadFormat,
    pub content: String,
    pub content_hash: String,
    pub raw_block_count: usize,
    #[serde(default)]
    pub bytecode_bytes: u32,
    #[serde(default)]
    pub instruction_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<CodeUnitOutline>,
}

/// Summary of an addressable code unit returned by `code.list_units`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeUnitSummary {
    pub uri: CodeUri,
    pub vm: String,
    pub name: String,
    pub content_hash: String,
}

/// Category filter for `graph.search`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SearchScope {
    All,
    Classes,
    Methods,
    Symbols,
    Exports,
    Strings,
}

/// Search match entry returned by `graph.search`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SearchHit {
    pub uri: AfdecUri,
    pub category: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
}

/// Multi-hop BFS cross-reference query request (`graph.xref`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GraphXrefRequest {
    pub uri: String,
    #[serde(default = "default_xref_dir")]
    pub direction: XrefDirection,
    #[serde(default = "default_xref_depth")]
    pub depth: u32,
    #[serde(default)]
    pub edge_kinds: Vec<XrefEdgeKind>,
}

fn default_xref_dir() -> XrefDirection {
    XrefDirection::Both
}
fn default_xref_depth() -> u32 {
    1
}

/// Single resolved hop in a multi-hop `graph.xref` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphXrefEdgeView {
    pub hop: u32,
    pub from_uri: String,
    pub to_uri: String,
    pub kind: XrefEdgeKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location_hint: Option<String>,
}

/// Multi-hop BFS cross-reference result (`graph.xref`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GraphXrefOutput {
    pub origin_uri: String,
    pub depth: u32,
    pub edges: Vec<GraphXrefEdgeView>,
}
