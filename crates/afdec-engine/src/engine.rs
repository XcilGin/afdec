//! Multi-workspace resident [`Engine`], per-workspace [`WorkspaceState`] with `Arc`-shared
//! CoW [`RevisionSnapshot`] DAG (`O(1)` `checkout`), multi-client MVCC transaction isolation
//! and collaborative `TxId` staging (`P0-1`), configurable revision retention & DAG pruning,
//! pointer-deduplicated memory breakdown + process RSS (`P0-2`), and round-trip reparse
//! equivalence verification (`P0-3`).

use crate::cancel::CancellationToken;
use crate::diff::{compute_semantic_diff, SemanticDiff};
use crate::error::EngineError;
use crate::memory::{compute_workspace_memory_breakdown, sample_process_rss_bytes};
use crate::ops::{
    exec_asset_list, exec_asset_read, exec_code_list_units, exec_code_list_units_detailed,
    exec_code_read, exec_graph_search, exec_graph_xref, execute_mutation_op,
};
use crate::sha256::sha256_hex;
use crate::types::{
    ActiveTxStatusInfo, ApplyBatchOptions, AssetEntryInfo, AssetReadOutput, BatchMutationResult,
    CodeReadFormat, CodeReadOutput, CodeUnitDetailedSummary, CodeUnitSummary, GraphXrefOutput,
    GraphXrefRequest, MutationOp, MutationStepOutput, PruneRevisionsResult,
    RecipeApplyEngineResult, RetentionPolicy, RevisionSnapshot, RevisionSummary, SavedMovieStats,
    SearchHit, SearchScope, SnapshotSelector, TxAction, TxContext, TxControlResult,
    WorkspaceDetailedStatus, WorkspaceHandleInfo, WorkspaceMemoryBreakdown, WorkspaceOpenRequest,
    WorkspaceSaveOptions, WorkspaceSaveRequest, WorkspaceSaveResult, WorkspaceStatus,
};
use crate::verify::{DirtyVerifySet, VerifyPipeline};
use afdec_author::{
    apply_recipe_to_graph, extract_recipe, relocate_recipe_with_options, AuthorCompression,
    MovieBuildSpec, MovieBuilder, PatchCompileOutput, PatchCompileRequest, PatchCompiler,
    RecipeApplyOptions, RecipeMetadata, RelocatedRecipePlan, SemanticPatchRecipe,
};
use afdec_avm2::codec::{write_abc_to_swf, AbcEmitOptions};
use afdec_core::{
    AfdecUri, ClientScopeId, CodeUri, Diagnostic, EntityTarget, MovieId, RevisionId, SymbolUri,
    TxId, VerifyReport, WorkspaceId,
};
use afdec_graph::{
    analyze_impact,
    canonical::{
        verify_roundtrip_equivalence, verify_roundtrip_equivalence_with_options,
        RoundtripEquivalenceReport,
    },
    diff_movies, diff_with_external_swf, ImpactAnalysisReport, ImpactQuery, SnapshotDiffReport,
    SymbolCard, TimelineModel, VgFormat, VisualReadOutput, WorkspaceGraph, WorkspaceOpenOptions,
    WorkspaceOverview,
};
use afdec_render::{
    HeadlessRenderer, MeasureBoundsOutput, MeasureBoundsRequest, RenderCacheBudget,
    RenderMemoryStats, RenderOutput, RenderRequest, StructuredVisualDiffReport, VisualDiffOptions,
    VisualDiffRequest,
};
use afdec_swf::{emit_swf, EmitOptions};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Active explicit MVCC transaction staging buffer (`docs/spec/05` §1.1 & `P0-1`).
#[derive(Debug, Clone)]
pub struct TransactionBuffer {
    pub tx_id: TxId,
    pub owner_scope: Option<ClientScopeId>,
    pub status: WorkspaceStatus,
    pub base_revision: RevisionId,
    pub staged_graph: WorkspaceGraph,
    pub dirty: DirtyVerifySet,
    pub touched_entities: BTreeSet<(MovieId, AfdecUri)>,
    pub description: String,
    pub op_count: usize,
    pub last_failed_report: Option<VerifyReport>,
    pub render_epoch: u64,
}

impl TransactionBuffer {
    fn to_status_info(&self) -> ActiveTxStatusInfo {
        let mut dirty_movies: Vec<String> = self
            .dirty
            .dirty_movies
            .iter()
            .filter_map(|mid| self.staged_graph.movies.get(mid).map(|m| m.alias.clone()))
            .collect();
        dirty_movies.sort();
        dirty_movies.dedup();
        ActiveTxStatusInfo {
            tx_id: self.tx_id,
            owner_scope: self.owner_scope,
            status: self.status,
            base_revision: self.base_revision,
            description: self.description.clone(),
            ops_count: self.op_count,
            dirty_movies,
            touched_entity_count: self.touched_entities.len(),
        }
    }
}

/// Resident per-workspace state owning the CoW [`RevisionSnapshot`] DAG, concurrent MVCC
/// [`TransactionBuffer`] drafts, pinned revision set, and [`RetentionPolicy`].
#[derive(Debug)]
pub struct WorkspaceState {
    pub workspace_id: WorkspaceId,
    pub status: WorkspaceStatus,
    pub revisions: FxHashMap<RevisionId, Arc<RevisionSnapshot>>,
    pub head: RevisionId,
    /// Strictly monotonic revision allocator so branching from a checked-out historical revision
    /// creates a sibling DAG branch without ever overwriting forward revisions.
    next_revision_id: u64,
    /// Concurrent MVCC staging transactions keyed by monotonic [`TxId`].
    pub transactions: FxHashMap<TxId, TransactionBuffer>,
    /// Revisions explicitly pinned against retention pruning.
    pub pinned_revisions: BTreeSet<RevisionId>,
    /// Automatic revision count & memory retention budget.
    pub retention_policy: RetentionPolicy,
}

impl WorkspaceState {
    fn new(
        workspace_id: WorkspaceId,
        initial_graph: WorkspaceGraph,
        description: String,
        render_epoch: u64,
    ) -> Self {
        let rev0 = RevisionId(0);
        let snap = Arc::new(RevisionSnapshot {
            revision_id: rev0,
            parent_revision: None,
            timestamp_ms: now_ms(),
            description,
            graph: Arc::new(initial_graph),
            render_epoch,
        });
        let mut revisions = FxHashMap::default();
        revisions.insert(rev0, snap);
        let mut pinned_revisions = BTreeSet::new();
        pinned_revisions.insert(rev0);
        Self {
            workspace_id,
            status: WorkspaceStatus::Committed,
            revisions,
            head: rev0,
            next_revision_id: 1,
            transactions: FxHashMap::default(),
            pinned_revisions,
            retention_policy: RetentionPolicy::default(),
        }
    }

    /// Returns the committed `head` snapshot in $O(1)$.
    #[inline]
    pub fn head_snapshot(&self) -> &Arc<RevisionSnapshot> {
        &self.revisions[&self.head]
    }

    /// Resolves the target [`TxId`] for `ctx` following MVCC routing rules:
    /// 1. Explicit `tx_id: Some(id)` -> binds to `id` (regardless of `scope`), or returns `TxStateConflict` if absent.
    /// 2. `tx_id: None` with `read_committed_only == true` or `scope == None` -> `Ok(None)` (committed `head`).
    /// 3. `tx_id: None` with `scope: Some(s)` -> binds to `s`'s unique active transaction if `s` owns
    ///    exactly 1 transaction, `Ok(None)` if `s` owns 0, or `TxStateConflict` if `s` owns 2+.
    pub fn resolve_tx_id(&self, ctx: &TxContext) -> Result<Option<TxId>, EngineError> {
        if let Some(id) = ctx.tx_id {
            if self.transactions.contains_key(&id) {
                return Ok(Some(id));
            }
            return Err(EngineError::TxStateConflict(format!(
                "transaction `{}` is not active in workspace `{}`",
                id.0, self.workspace_id.0
            )));
        }
        if ctx.read_committed_only {
            return Ok(None);
        }
        let Some(scope) = ctx.scope else {
            return Ok(None);
        };
        let mut matched: Option<TxId> = None;
        let mut count = 0usize;
        for (&tid, tx) in &self.transactions {
            if tx.owner_scope == Some(scope) {
                matched = Some(tid);
                count += 1;
            }
        }
        match count {
            0 => Ok(None),
            1 => Ok(matched),
            _ => Err(EngineError::TxStateConflict(format!(
                "client scope `{}` owns {count} concurrent active transactions in workspace `{}`; specify an explicit `tx_id`",
                scope.0, self.workspace_id.0
            ))),
        }
    }

    /// Returns the effective [`WorkspaceGraph`] visible to `ctx`.
    pub fn effective_graph_for(&self, ctx: &TxContext) -> Result<&WorkspaceGraph, EngineError> {
        match self.resolve_tx_id(ctx)? {
            Some(tid) => Ok(&self.transactions[&tid].staged_graph),
            None => Ok(&self.head_snapshot().graph),
        }
    }

    /// Returns both the effective [`WorkspaceGraph`] and its isolated `render_epoch` for `ctx`.
    pub fn effective_graph_and_epoch_for(
        &self,
        ctx: &TxContext,
    ) -> Result<(&WorkspaceGraph, u64), EngineError> {
        match self.resolve_tx_id(ctx)? {
            Some(tid) => {
                let tx = &self.transactions[&tid];
                Ok((&tx.staged_graph, tx.render_epoch))
            }
            None => {
                let snap = self.head_snapshot();
                Ok((&snap.graph, snap.render_epoch))
            }
        }
    }

    /// Returns the effective [`WorkspaceStatus`] visible to `ctx`.
    pub fn effective_status_for(&self, ctx: &TxContext) -> Result<WorkspaceStatus, EngineError> {
        match self.resolve_tx_id(ctx)? {
            Some(tid) => Ok(self.transactions[&tid].status),
            None => Ok(WorkspaceStatus::Committed),
        }
    }

    /// Legacy convenience accessor returning the active view graph for [`TxContext::default()`]
    /// (falling back to committed `head`).
    #[inline]
    pub fn effective_graph(&self) -> &WorkspaceGraph {
        self.effective_graph_for(&TxContext::default())
            .unwrap_or_else(|_| &self.head_snapshot().graph)
    }

    /// Looks up a specific revision snapshot in $O(1)$.
    #[inline]
    pub fn revision(&self, rev: RevisionId) -> Option<&Arc<RevisionSnapshot>> {
        self.revisions.get(&rev)
    }

    /// Returns `true` if `epoch` belongs to any live revision or active transaction of this workspace.
    pub fn owns_render_epoch(&self, epoch: u64) -> bool {
        self.revisions.values().any(|s| s.render_epoch == epoch)
            || self.transactions.values().any(|tx| tx.render_epoch == epoch)
    }

    /// Resolves a cloned `Arc`-shared [`WorkspaceGraph`] according to [`SnapshotSelector`] and `ctx`.
    pub fn resolve_snapshot_graph(
        &self,
        ctx: &TxContext,
        sel: SnapshotSelector,
    ) -> Result<WorkspaceGraph, EngineError> {
        match sel {
            SnapshotSelector::ActiveContext => Ok(self.effective_graph_for(ctx)?.clone()),
            SnapshotSelector::Head => Ok((*self.head_snapshot().graph).clone()),
            SnapshotSelector::Revision(rev) => self
                .revision(rev)
                .map(|s| (*s.graph).clone())
                .ok_or_else(|| EngineError::UriNotFound {
                    uri: format!("revision://{}", rev.0),
                    suggestions: sorted_revision_suggestions(&self.revisions),
                }),
            SnapshotSelector::Transaction(tid) => self
                .transactions
                .get(&tid)
                .map(|tx| tx.staged_graph.clone())
                .ok_or_else(|| {
                    EngineError::TxStateConflict(format!(
                        "transaction `{}` is not active in workspace `{}`",
                        tid.0, self.workspace_id.0
                    ))
                }),
            SnapshotSelector::BaselineOfContext => {
                if let Some(tid) = self.resolve_tx_id(ctx)? {
                    let base_rev = self.transactions[&tid].base_revision;
                    self.revision(base_rev)
                        .map(|s| (*s.graph).clone())
                        .ok_or_else(|| {
                            EngineError::TxStateConflict(format!(
                                "base revision r{} no longer available for transaction `{}`",
                                base_rev.0, tid.0
                            ))
                        })
                } else {
                    let parent_rev = self.head_snapshot().parent_revision.unwrap_or(self.head);
                    let snap = self
                        .revision(parent_rev)
                        .unwrap_or_else(|| self.head_snapshot());
                    Ok((*snap.graph).clone())
                }
            }
        }
    }

    fn sync_summary_status(&mut self) {
        if self.transactions.is_empty() {
            self.status = WorkspaceStatus::Committed;
            return;
        }
        if let Ok(Some(default_tid)) = self.resolve_tx_id(&TxContext::default()) {
            self.status = self.transactions[&default_tid].status;
            return;
        }
        if self
            .transactions
            .values()
            .any(|tx| tx.status == WorkspaceStatus::TxFailed)
        {
            self.status = WorkspaceStatus::TxFailed;
        } else {
            self.status = WorkspaceStatus::TxPending;
        }
    }

    fn allocate_revision(
        &mut self,
        parent: RevisionId,
        graph: WorkspaceGraph,
        description: String,
        render_epoch: u64,
    ) -> RevisionId {
        let id = RevisionId(self.next_revision_id);
        self.next_revision_id = self.next_revision_id.saturating_add(1);
        let snap = Arc::new(RevisionSnapshot {
            revision_id: id,
            parent_revision: Some(parent),
            timestamp_ms: now_ms(),
            description,
            graph: Arc::new(graph),
            render_epoch,
        });
        self.revisions.insert(id, snap);
        self.head = id;
        id
    }

    /// Computes the set of revisions strictly protected against pruning:
    /// `head`, every active transaction's `base_revision`, and all `pinned_revisions`.
    fn protected_revisions(&self) -> BTreeSet<RevisionId> {
        let mut protected = BTreeSet::new();
        protected.insert(self.head);
        for tx in self.transactions.values() {
            protected.insert(tx.base_revision);
        }
        for &pinned in &self.pinned_revisions {
            if self.revisions.contains_key(&pinned) {
                protected.insert(pinned);
            }
        }
        protected
    }

    /// Prunes historical revisions according to `policy`, strictly protecting `head`,
    /// all active `TransactionBuffer::base_revision`s, and all `pinned_revisions`, while
    /// re-linking surviving child branches' `parent_revision` to their nearest surviving ancestor.
    fn prune_with_policy(&mut self, policy: RetentionPolicy) -> PruneRevisionsResult {
        let memory_bytes_before = compute_workspace_memory_breakdown(self, 0).total_bytes();
        if policy.max_unpinned_revisions.is_none() && policy.max_workspace_memory_bytes.is_none() {
            return PruneRevisionsResult {
                evicted_revisions: Vec::new(),
                remaining_revisions: self.revisions.len(),
                memory_bytes_before,
                memory_bytes_after: memory_bytes_before,
            };
        }

        let protected = self.protected_revisions();
        let mut evicted = Vec::new();

        loop {
            let unpinned_count = self
                .revisions
                .keys()
                .filter(|r| !self.pinned_revisions.contains(r))
                .count();
            let over_count = policy
                .max_unpinned_revisions
                .is_some_and(|max_u| unpinned_count > max_u);
            let over_mem = match policy.max_workspace_memory_bytes {
                Some(max_m) => compute_workspace_memory_breakdown(self, 0).total_bytes() > max_m,
                None => false,
            };
            if !over_count && !over_mem {
                break;
            }

            let Some(victim) = self
                .revisions
                .keys()
                .copied()
                .filter(|r| !protected.contains(r))
                .min_by_key(|r| r.0)
            else {
                break;
            };

            let Some(victim_snap) = self.revisions.remove(&victim) else {
                break;
            };
            let nearest_surviving_ancestor = victim_snap.parent_revision;

            // Re-link any surviving child revision whose parent was `victim` to `victim`'s parent
            // so causal DAG ancestry remains 100% intact with zero dangling RevisionIds.
            for snap_arc in self.revisions.values_mut() {
                if snap_arc.parent_revision == Some(victim) {
                    Arc::make_mut(snap_arc).parent_revision = nearest_surviving_ancestor;
                }
            }
            evicted.push(victim);
        }

        let memory_bytes_after = compute_workspace_memory_breakdown(self, 0).total_bytes();
        PruneRevisionsResult {
            evicted_revisions: evicted,
            remaining_revisions: self.revisions.len(),
            memory_bytes_before,
            memory_bytes_after,
        }
    }

    #[inline]
    fn auto_prune_if_configured(&mut self) {
        if self.retention_policy.max_unpinned_revisions.is_some()
            || self.retention_policy.max_workspace_memory_bytes.is_some()
        {
            let policy = self.retention_policy;
            let _ = self.prune_with_policy(policy);
        }
    }
}

type RendererCacheKey = u64;

/// Pure-synchronous, `Send + Sync` multi-workspace Afdec Engine Kernel (`docs/spec/05` §1).
///
/// Zero async runtime dependency, zero global mutable static state, fine-grained per-workspace
/// `RwLock<WorkspaceState>` isolation, multi-client MVCC draft isolation, and a reusable cached
/// `HeadlessRenderer`.
pub struct Engine {
    workspaces: RwLock<FxHashMap<WorkspaceId, Arc<RwLock<WorkspaceState>>>>,
    next_workspace_id: AtomicU64,
    next_tx_id: AtomicU64,
    next_render_epoch: AtomicU64,
    renderer: Mutex<(HeadlessRenderer, Option<RendererCacheKey>)>,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    /// Creates a new isolated `Engine` instance with zero open workspaces.
    pub fn new() -> Self {
        Self {
            workspaces: RwLock::new(FxHashMap::default()),
            next_workspace_id: AtomicU64::new(1),
            next_tx_id: AtomicU64::new(1),
            next_render_epoch: AtomicU64::new(1),
            renderer: Mutex::new((HeadlessRenderer::new(), None)),
        }
    }

    fn allocate_workspace_id(&self) -> WorkspaceId {
        WorkspaceId(self.next_workspace_id.fetch_add(1, Ordering::Relaxed))
    }

    #[inline]
    fn allocate_tx_id(&self) -> TxId {
        TxId(self.next_tx_id.fetch_add(1, Ordering::Relaxed))
    }

    #[inline]
    fn allocate_render_epoch(&self) -> u64 {
        self.next_render_epoch.fetch_add(1, Ordering::Relaxed)
    }

    fn get_workspace_lock(
        &self,
        ws_id: WorkspaceId,
    ) -> Result<Arc<RwLock<WorkspaceState>>, EngineError> {
        let map = rw_read(&self.workspaces);
        map.get(&ws_id)
            .cloned()
            .ok_or(EngineError::WorkspaceNotFound(ws_id))
    }

    fn register_workspace(
        &self,
        ws_id: WorkspaceId,
        mut graph: WorkspaceGraph,
        description: String,
    ) -> Result<WorkspaceHandleInfo, EngineError> {
        graph.workspace_id = ws_id;
        let overview = graph.overview(None)?;
        let state = WorkspaceState::new(ws_id, graph, description, self.allocate_render_epoch());
        let head = state.head;
        let status = state.status;
        rw_write(&self.workspaces).insert(ws_id, Arc::new(RwLock::new(state)));
        Ok(WorkspaceHandleInfo {
            workspace_id: ws_id,
            head_revision: head,
            status,
            overview,
        })
    }

    // ========================================================================
    // Workspace Lifecycle, Retention, Pruning & Memory Telemetry
    // ========================================================================

    /// Opens a single `.swf` file or recursive directory of `.swf` files into a new workspace.
    pub fn workspace_open(
        &self,
        req: &WorkspaceOpenRequest,
        cancel: Option<&CancellationToken>,
    ) -> Result<WorkspaceHandleInfo, EngineError> {
        if let Some(tok) = cancel {
            tok.check()?;
        }
        let opts = WorkspaceOpenOptions {
            max_depth: req.max_depth,
            alias: req.alias.clone(),
            cancel_flag: cancel.map(CancellationToken::atomic_flag),
        };
        let graph = if req.path.is_dir() {
            WorkspaceGraph::open_dir(&req.path, opts)?
        } else {
            WorkspaceGraph::open_file(&req.path, opts)?
        };
        if let Some(tok) = cancel {
            tok.check()?;
        }
        let ws_id = self.allocate_workspace_id();
        self.register_workspace(ws_id, graph, format!("opened `{}`", req.path.display()))
    }

    /// Mounts an in-memory SWF byte slice into a new workspace.
    pub fn workspace_open_bytes(
        &self,
        alias: impl Into<String>,
        bytes: &[u8],
    ) -> Result<WorkspaceHandleInfo, EngineError> {
        let alias_str = alias.into();
        let graph = WorkspaceGraph::from_swf_bytes(alias_str.clone(), bytes)?;
        let ws_id = self.allocate_workspace_id();
        self.register_workspace(ws_id, graph, format!("mounted `{alias_str}` from bytes"))
    }

    /// Creates a brand-new AVM1 or AVM2 SWF workspace from scratch using [`MovieBuilder`].
    pub fn workspace_create(
        &self,
        spec: &MovieBuildSpec,
    ) -> Result<WorkspaceHandleInfo, EngineError> {
        let ws_id = self.allocate_workspace_id();
        let graph = MovieBuilder::build_workspace(ws_id, spec)?;
        self.register_workspace(
            ws_id,
            graph,
            format!("created {:?} SWF `{}` from scratch", spec.vm, spec.alias),
        )
    }

    /// Closes a resident workspace and frees all its revisions, draft transactions, and cached render paths.
    pub fn workspace_close(&self, ws_id: WorkspaceId) -> Result<(), EngineError> {
        let (removed, remaining_empty) = {
            let mut map = rw_write(&self.workspaces);
            let r = map.remove(&ws_id);
            (r, map.is_empty())
        };
        let Some(removed_lock) = removed else {
            return Err(EngineError::WorkspaceNotFound(ws_id));
        };
        let closed_owned_active_epoch = {
            let active_ep = mtx_lock(&self.renderer).1;
            match active_ep {
                Some(ep) => rw_read(&removed_lock).owns_render_epoch(ep),
                None => false,
            }
        };
        drop(removed_lock);
        if remaining_empty || closed_owned_active_epoch {
            let mut renderer_guard = mtx_lock(&self.renderer);
            renderer_guard.0.clear_caches();
            renderer_guard.1 = None;
        }
        Ok(())
    }

    /// Returns exact resident [`RenderMemoryStats`] across font tables, outlines, glyphs, bitmaps, and shapes (`P0-2`).
    pub fn renderer_memory_stats(&self) -> RenderMemoryStats {
        mtx_lock(&self.renderer).0.memory_stats()
    }

    /// Returns the active [`RenderCacheBudget`] configured on the shared [`HeadlessRenderer`].
    pub fn render_cache_budget(&self) -> RenderCacheBudget {
        mtx_lock(&self.renderer).0.cache_budget()
    }

    /// Updates the [`RenderCacheBudget`] on the shared [`HeadlessRenderer`], immediately evicting surplus entries.
    pub fn set_render_cache_budget(&self, budget: RenderCacheBudget) -> RenderMemoryStats {
        let mut guard = mtx_lock(&self.renderer);
        guard.0.set_cache_budget(budget);
        guard.0.memory_stats()
    }

    /// Reclaims cached render data (`clear_caches()` when `purge_all` is `true`, or unloads unused host
    /// `.ttf`/`.ttc` outline buffers while keeping lightweight metric tables and active glyphs).
    pub fn clear_render_caches(&self, purge_all: bool) -> RenderMemoryStats {
        let mut guard = mtx_lock(&self.renderer);
        if purge_all {
            guard.0.clear_caches();
            guard.1 = None;
        } else {
            guard.0.purge_unused_font_outlines();
            guard.0.enforce_cache_budget();
        }
        guard.0.memory_stats()
    }

    /// Returns the list of currently open workspace IDs.
    pub fn list_workspaces(&self) -> Vec<WorkspaceId> {
        let mut ids: Vec<WorkspaceId> = rw_read(&self.workspaces).keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Returns a compact deterministic snapshot token (`ws<id>:r<rev>` or `ws<id>:tx<tid>:op<n>`)
    /// used to scope pagination cursors to an exact workspace snapshot state.
    pub fn snapshot_cursor_tag_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
    ) -> Result<String, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        match guard.resolve_tx_id(&ctx)? {
            Some(tid) => {
                let ops = guard.transactions[&tid].op_count;
                Ok(format!("ws{}:tx{}:op{ops}", ws_id.0, tid.0))
            }
            None => Ok(format!("ws{}:r{}", ws_id.0, guard.head.0)),
        }
    }

    /// Returns the workspace status and current committed `head` revision for the default client context.
    pub fn workspace_status(
        &self,
        ws_id: WorkspaceId,
    ) -> Result<(WorkspaceStatus, RevisionId), EngineError> {
        self.workspace_status_with_ctx(ws_id, TxContext::default())
    }

    /// Context-aware workspace status and current committed `head` revision (`P0-1`).
    pub fn workspace_status_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
    ) -> Result<(WorkspaceStatus, RevisionId), EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        let st = guard.effective_status_for(&ctx)?;
        Ok((st, guard.head))
    }

    /// Computes the exact pointer-deduplicated [`WorkspaceMemoryBreakdown`] for `ws_id` without
    /// spawning an external `ps` subprocess.
    pub fn workspace_memory_breakdown(
        &self,
        ws_id: WorkspaceId,
    ) -> Result<WorkspaceMemoryBreakdown, EngineError> {
        let (render_stats, active_epoch) = {
            let rg = mtx_lock(&self.renderer);
            (rg.0.memory_stats(), rg.1)
        };
        let sole_workspace = rw_read(&self.workspaces).len() <= 1;
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        let render_bytes = if active_epoch.is_some_and(|ep| guard.owns_render_epoch(ep))
            || (sole_workspace && render_stats.total_bytes > 0)
        {
            render_stats.total_bytes
        } else {
            0
        };
        Ok(compute_workspace_memory_breakdown(&guard, render_bytes))
    }

    /// Returns detailed workspace status, active transaction telemetry, revision history,
    /// pointer-deduplicated memory breakdown, and sampled process RSS (`workspace.status`).
    pub fn workspace_detailed_status(
        &self,
        ws_id: WorkspaceId,
    ) -> Result<WorkspaceDetailedStatus, EngineError> {
        self.workspace_detailed_status_with_ctx(ws_id, TxContext::default())
    }

    /// Context-aware detailed workspace status (`P0-1` & `P0-2`).
    pub fn workspace_detailed_status_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
    ) -> Result<WorkspaceDetailedStatus, EngineError> {
        let (render_stats, active_epoch) = {
            let rg = mtx_lock(&self.renderer);
            (rg.0.memory_stats(), rg.1)
        };
        let sole_workspace = rw_read(&self.workspaces).len() <= 1;
        let lock = self.get_workspace_lock(ws_id)?;
        let status_out = {
            let guard = rw_read(&lock);
            let resolved_tid = guard.resolve_tx_id(&ctx)?;
            let eff_status = match resolved_tid {
                Some(tid) => guard.transactions[&tid].status,
                None => WorkspaceStatus::Committed,
            };
            let active_tx = resolved_tid.map(|tid| guard.transactions[&tid].to_status_info());

            let mut active_transactions: Vec<ActiveTxStatusInfo> = guard
                .transactions
                .values()
                .map(TransactionBuffer::to_status_info)
                .collect();
            active_transactions.sort_by_key(|t| t.tx_id.0);

            let mut revision_history: Vec<RevisionSummary> = guard
                .revisions
                .values()
                .map(|r| {
                    RevisionSummary::from_snapshot(
                        r.as_ref(),
                        guard.pinned_revisions.contains(&r.revision_id),
                    )
                })
                .collect();
            revision_history.sort_by_key(|r| r.revision_id.0);

            let pinned_revisions: Vec<RevisionId> =
                guard.pinned_revisions.iter().copied().collect();
            let retention_policy = guard.retention_policy;
            let render_bytes = if active_epoch.is_some_and(|ep| guard.owns_render_epoch(ep))
                || (sole_workspace && render_stats.total_bytes > 0)
            {
                render_stats.total_bytes
            } else {
                0
            };
            let memory_breakdown = compute_workspace_memory_breakdown(&guard, render_bytes);
            let memory_bytes = memory_breakdown.total_bytes();

            WorkspaceDetailedStatus {
                workspace_id: ws_id,
                status: eff_status,
                head_revision: guard.head,
                active_tx,
                active_transactions,
                pinned_revisions,
                retention_policy,
                revision_history,
                memory_bytes,
                memory_breakdown,
                render_memory: render_stats,
                process_rss_bytes: None,
            }
        };

        // Sample OS process RSS outside the workspace RwLock guard so no reader/writer is ever delayed.
        Ok(WorkspaceDetailedStatus {
            process_rss_bytes: sample_process_rss_bytes(),
            ..status_out
        })
    }

    /// Lists all revisions stored in the workspace's CoW DAG.
    pub fn list_revisions(&self, ws_id: WorkspaceId) -> Result<Vec<RevisionSummary>, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        let mut out: Vec<RevisionSummary> = guard
            .revisions
            .values()
            .map(|r| {
                RevisionSummary::from_snapshot(
                    r.as_ref(),
                    guard.pinned_revisions.contains(&r.revision_id),
                )
            })
            .collect();
        out.sort_by_key(|r| r.revision_id.0);
        Ok(out)
    }

    /// Pins a revision so automatic or manual DAG pruning never evicts it (`P0-2`).
    pub fn pin_revision(&self, ws_id: WorkspaceId, rev: RevisionId) -> Result<(), EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let mut guard = rw_write(&lock);
        if !guard.revisions.contains_key(&rev) {
            return Err(EngineError::UriNotFound {
                uri: format!("revision://{}", rev.0),
                suggestions: sorted_revision_suggestions(&guard.revisions),
            });
        }
        guard.pinned_revisions.insert(rev);
        Ok(())
    }

    /// Unpins a previously pinned revision and triggers automatic pruning if a [`RetentionPolicy`] is active (`P0-2`).
    pub fn unpin_revision(
        &self,
        ws_id: WorkspaceId,
        rev: RevisionId,
    ) -> Result<bool, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let mut guard = rw_write(&lock);
        let removed = guard.pinned_revisions.remove(&rev);
        if removed {
            guard.auto_prune_if_configured();
        }
        Ok(removed)
    }

    /// Returns all currently pinned revision IDs in ascending order.
    pub fn pinned_revisions(
        &self,
        ws_id: WorkspaceId,
    ) -> Result<Vec<RevisionId>, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        Ok(guard.pinned_revisions.iter().copied().collect())
    }

    /// Sets the workspace [`RetentionPolicy`] and immediately prunes unprotected historical revisions
    /// exceeding the new budget (`P0-2`).
    pub fn set_retention_policy(
        &self,
        ws_id: WorkspaceId,
        policy: RetentionPolicy,
    ) -> Result<PruneRevisionsResult, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let mut guard = rw_write(&lock);
        guard.retention_policy = policy;
        Ok(guard.prune_with_policy(policy))
    }

    /// Returns the active [`RetentionPolicy`] configured for `ws_id`.
    pub fn get_retention_policy(
        &self,
        ws_id: WorkspaceId,
    ) -> Result<RetentionPolicy, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        Ok(guard.retention_policy)
    }

    /// Explicitly prunes historical revisions in `ws_id`, strictly protecting `head`, all active
    /// `TransactionBuffer::base_revision`s, and all `pinned_revisions` (`P0-2`).
    ///
    /// If a [`RetentionPolicy`] has limits configured, prunes down to that policy; otherwise performs
    /// an on-demand GC sweep of all unprotected unpinned historical revisions.
    pub fn prune_revisions(
        &self,
        ws_id: WorkspaceId,
    ) -> Result<PruneRevisionsResult, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let mut guard = rw_write(&lock);
        let effective_policy = if guard.retention_policy.max_unpinned_revisions.is_some()
            || guard.retention_policy.max_workspace_memory_bytes.is_some()
        {
            guard.retention_policy
        } else {
            RetentionPolicy {
                max_unpinned_revisions: Some(0),
                max_workspace_memory_bytes: None,
            }
        };
        Ok(guard.prune_with_policy(effective_policy))
    }

    // ========================================================================
    // Non-Blocking Minimal-Differential Disk Saving (`workspace.save`)
    // ========================================================================

    /// Exports the current committed `head` snapshot (or selected movie) to disk using minimal
    /// differential emission (`dirty_tags_reencoded` & `untouched_tags_verbatim`) and computes
    /// FIPS 180-4 SHA-256. Never blocked by other clients' uncommitted draft transactions!
    pub fn workspace_save(
        &self,
        ws_id: WorkspaceId,
        req: &WorkspaceSaveRequest,
    ) -> Result<WorkspaceSaveResult, EngineError> {
        self.workspace_save_with_options(ws_id, req, &WorkspaceSaveOptions::default())
    }

    /// Exports a specific committed [`RevisionId`] snapshot from the workspace's CoW DAG to disk.
    pub fn workspace_save_revision(
        &self,
        ws_id: WorkspaceId,
        req: &WorkspaceSaveRequest,
        target_revision: RevisionId,
    ) -> Result<WorkspaceSaveResult, EngineError> {
        self.workspace_save_with_options(
            ws_id,
            req,
            &WorkspaceSaveOptions {
                target_revision: Some(target_revision),
                ..WorkspaceSaveOptions::default()
            },
        )
    }

    /// Exports a committed revision (defaulting to `head`) with optional caller-scoped active-tx
    /// guard and pre-save static verification (`P0-1`).
    pub fn workspace_save_with_options(
        &self,
        ws_id: WorkspaceId,
        req: &WorkspaceSaveRequest,
        opts: &WorkspaceSaveOptions,
    ) -> Result<WorkspaceSaveResult, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let (save_rev, graph_arc) = {
            let guard = rw_read(&lock);
            if opts.require_no_caller_active_tx {
                let check_ctx = opts.tx_context.unwrap_or_default();
                if let Some(tid) = guard.resolve_tx_id(&check_ctx)? {
                    return Err(EngineError::TxStateConflict(format!(
                        "caller has active uncommitted transaction `{}` in workspace `{}`; commit or rollback first, or pass `target_revision`",
                        tid.0, ws_id.0
                    )));
                }
            }
            let rev = opts.target_revision.unwrap_or(guard.head);
            let snap = guard.revision(rev).ok_or_else(|| EngineError::UriNotFound {
                uri: format!("revision://{}", rev.0),
                suggestions: sorted_revision_suggestions(&guard.revisions),
            })?;
            (rev, Arc::clone(&snap.graph))
        };

        if opts.verify_before_save {
            let report =
                VerifyPipeline::verify_full(&graph_arc, req.movie_alias.as_deref(), None)?;
            if !report.ok {
                return Err(EngineError::VerificationFailed { report });
            }
        }

        let target_ids: Vec<_> = match req.movie_alias.as_deref() {
            Some(alias) => vec![graph_arc.movie_id_by_alias(alias)?],
            None => graph_arc.movie_order.clone(),
        };

        let emit_opts = EmitOptions {
            target_compression: req.compression.map(AuthorCompression::to_swf),
            preserve_trailing_bytes: req.preserve_trailing_bytes,
            ..EmitOptions::default()
        };

        let multi = target_ids.len() > 1;
        let mut saved_files = Vec::with_capacity(target_ids.len());
        let mut prepared = Vec::with_capacity(target_ids.len());

        for mid in target_ids {
            let Some(movie_arc) = graph_arc.movies.get(&mid) else {
                continue;
            };
            let (bytes, stats) = if req.compact_pools && !movie_arc.abcs.is_empty() {
                let mut cloned = (**movie_arc).clone();
                let abc_opts = AbcEmitOptions {
                    compact_pools: true,
                };
                for abc in &cloned.abcs {
                    write_abc_to_swf(&mut cloned.container, abc, &abc_opts)?;
                }
                emit_swf(&cloned.container, &emit_opts)?
            } else {
                emit_swf(&movie_arc.container, &emit_opts)?
            };

            let out_path = if multi {
                let rel = movie_arc
                    .rel_path
                    .as_deref()
                    .unwrap_or(&movie_arc.alias);
                req.output_path.join(rel)
            } else {
                req.output_path.clone()
            };
            let output = afdec_author::output::PreparedOutput::prepare(&out_path, &bytes)
                .map_err(|e| {
                    EngineError::ContainerCorrupt(format!(
                        "failed to prepare `{}`: {e}",
                        out_path.display()
                    ))
                })?;
            prepared.push(output);

            saved_files.push(SavedMovieStats {
                movie_alias: movie_arc.alias.clone(),
                output_path: out_path.display().to_string(),
                size_bytes: bytes.len(),
                sha256: sha256_hex(&bytes),
                dirty_tags_reencoded: stats.dirty_tags_reencoded,
                untouched_tags_verbatim: stats.untouched_tags_verbatim,
            });
        }

        // Encoding, disk space or directory errors during preparation leave all
        // destinations untouched. Each final rename is atomic for that file.
        for (output, stats) in prepared.into_iter().zip(&saved_files) {
            output.publish().map_err(|e| {
                EngineError::ContainerCorrupt(format!(
                    "failed to replace `{}`: {e}",
                    stats.output_path
                ))
            })?;
        }
        Ok(WorkspaceSaveResult {
            revision_id: save_rev,
            saved_files,
        })
    }

    // ========================================================================
    // Multi-Client MVCC Atomic Transactions & CoW DAG (`tx.control`, `apply_batch`)
    // ========================================================================

    /// Executes an explicit transaction or CoW DAG checkout command (`Begin`, `Verify`, `Diff`,
    /// `Commit`, `Rollback`, `Checkout`) for [`TxContext::default()`].
    pub fn tx_control(
        &self,
        ws_id: WorkspaceId,
        action: TxAction,
        cancel: Option<&CancellationToken>,
    ) -> Result<TxControlResult, EngineError> {
        self.tx_control_with_ctx(ws_id, TxContext::default(), action, cancel)
    }

    /// Context-aware MVCC transaction control (`Begin`, `Verify`, `Diff`, `Commit`, `Rollback`, `Checkout`).
    pub fn tx_control_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        action: TxAction,
        cancel: Option<&CancellationToken>,
    ) -> Result<TxControlResult, EngineError> {
        if let TxAction::Commit { description } = action {
            return self.tx_commit_with_options(ws_id, ctx, description, false, cancel);
        }

        let lock = self.get_workspace_lock(ws_id)?;
        let mut guard = rw_write(&lock);

        if let Some(tok) = cancel {
            tok.check()?;
        }

        match action {
            TxAction::Begin { description } => {
                if ctx.tx_id.is_some() {
                    return Err(EngineError::TxStateConflict(
                        "cannot call Begin with an explicit `tx_id`".to_owned(),
                    ));
                }
                if let Some(scope) = ctx.scope {
                    if !ctx.spawn_independent_tx
                        && guard
                            .transactions
                            .values()
                            .any(|tx| tx.owner_scope == Some(scope))
                    {
                        return Err(EngineError::TxStateConflict(format!(
                            "client scope `{}` already owns an active transaction in workspace `{}`",
                            scope.0, ws_id.0
                        )));
                    }
                }

                let tx_id = self.allocate_tx_id();
                let base_rev = guard.head;
                let staged = (*guard.head_snapshot().graph).clone();
                let tx_epoch = self.allocate_render_epoch();
                guard.transactions.insert(
                    tx_id,
                    TransactionBuffer {
                        tx_id,
                        owner_scope: ctx.scope,
                        status: WorkspaceStatus::TxPending,
                        base_revision: base_rev,
                        staged_graph: staged,
                        dirty: DirtyVerifySet::default(),
                        touched_entities: BTreeSet::new(),
                        description: description
                            .unwrap_or_else(|| "explicit transaction".to_owned()),
                        op_count: 0,
                        last_failed_report: None,
                        render_epoch: tx_epoch,
                    },
                );
                guard.sync_summary_status();
                Ok(TxControlResult {
                    tx_id: Some(tx_id),
                    status: WorkspaceStatus::TxPending,
                    head_revision: guard.head,
                    diff: None,
                    verify_report: None,
                    roundtrip_report: None,
                })
            }
            TxAction::Verify => {
                if let Some(tid) = guard.resolve_tx_id(&ctx)? {
                    let tx = &guard.transactions[&tid];
                    let report =
                        VerifyPipeline::verify_incremental(&tx.staged_graph, &tx.dirty, cancel)?;
                    Ok(TxControlResult {
                        tx_id: Some(tid),
                        status: tx.status,
                        head_revision: guard.head,
                        diff: None,
                        verify_report: Some(report),
                        roundtrip_report: None,
                    })
                } else {
                    let graph = Arc::clone(&guard.head_snapshot().graph);
                    let report = VerifyPipeline::verify_full(&graph, None, cancel)?;
                    Ok(TxControlResult {
                        tx_id: None,
                        status: WorkspaceStatus::Committed,
                        head_revision: guard.head,
                        diff: None,
                        verify_report: Some(report),
                        roundtrip_report: None,
                    })
                }
            }
            TxAction::Diff => {
                let Some(tid) = guard.resolve_tx_id(&ctx)? else {
                    return Err(EngineError::TxStateConflict(
                        "no active transaction bound to caller context to diff".to_owned(),
                    ));
                };
                let tx = &guard.transactions[&tid];
                let base_ws = &guard
                    .revisions
                    .get(&tx.base_revision)
                    .ok_or_else(|| {
                        EngineError::TxStateConflict(format!(
                            "base revision r{} missing for transaction `{}`",
                            tx.base_revision.0, tid.0
                        ))
                    })?
                    .graph;
                let diff = compute_semantic_diff(
                    tx.base_revision,
                    base_ws,
                    RevisionId(guard.next_revision_id),
                    &tx.staged_graph,
                );
                Ok(TxControlResult {
                    tx_id: Some(tid),
                    status: tx.status,
                    head_revision: guard.head,
                    diff: Some(diff),
                    verify_report: None,
                    roundtrip_report: None,
                })
            }
            TxAction::Commit { .. } => unreachable!("handled above via tx_commit_with_options"),
            TxAction::Rollback => {
                let Some(tid) = guard.resolve_tx_id(&ctx)? else {
                    return Err(EngineError::TxStateConflict(
                        "no active transaction bound to caller context to rollback".to_owned(),
                    ));
                };
                guard.transactions.remove(&tid);
                guard.sync_summary_status();
                guard.auto_prune_if_configured();
                let eff_status = guard
                    .effective_status_for(&TxContext {
                        tx_id: None,
                        ..ctx
                    })
                    .unwrap_or(WorkspaceStatus::Committed);
                Ok(TxControlResult {
                    tx_id: Some(tid),
                    status: eff_status,
                    head_revision: guard.head,
                    diff: None,
                    verify_report: None,
                    roundtrip_report: None,
                })
            }
            TxAction::Checkout { target_revision } => {
                if guard.resolve_tx_id(&ctx)?.is_some() {
                    return Err(EngineError::TxStateConflict(
                        "cannot checkout while caller has an active transaction; commit or rollback first".to_owned(),
                    ));
                }
                if !guard.revisions.contains_key(&target_revision) {
                    return Err(EngineError::UriNotFound {
                        uri: format!("revision://{}", target_revision.0),
                        suggestions: sorted_revision_suggestions(&guard.revisions),
                    });
                }
                // Strictly O(1) CoW DAG head pointer switch (never evicts forward unpinned branches)!
                guard.head = target_revision;
                guard.sync_summary_status();
                Ok(TxControlResult {
                    tx_id: None,
                    status: WorkspaceStatus::Committed,
                    head_revision: target_revision,
                    diff: None,
                    verify_report: None,
                    roundtrip_report: None,
                })
            }
        }
    }

    /// Commits the transaction resolved by `ctx`, performing MVCC conflict detection & automatic
    /// disjoint-`MovieId` grafting onto latest `head` when `head != tx.base_revision`, plus optional
    /// round-trip emit-and-reparse equivalence checking (`verify_reparse: true`).
    pub fn tx_commit_with_options(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        description: Option<String>,
        verify_reparse: bool,
        cancel: Option<&CancellationToken>,
    ) -> Result<TxControlResult, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let mut guard = rw_write(&lock);

        if let Some(tok) = cancel {
            tok.check()?;
        }

        let Some(tid) = guard.resolve_tx_id(&ctx)? else {
            return Err(EngineError::TxStateConflict(
                "no active transaction bound to caller context to commit".to_owned(),
            ));
        };

        let current_head = guard.head;
        let tx_base_rev = guard.transactions[&tid].base_revision;

        if current_head == tx_base_rev {
            // Fast path: zero intervening commits since `tx.base_revision`.
            let (mut report, rt_opt) = {
                let tx = &guard.transactions[&tid];
                let mut rep =
                    VerifyPipeline::verify_incremental(&tx.staged_graph, &tx.dirty, cancel)?;
                let rt = if rep.ok && verify_reparse {
                    Some(run_reparse_check(&tx.staged_graph, &mut rep)?)
                } else {
                    None
                };
                (rep, rt)
            };

            if !report.ok {
                if let Some(tx_mut) = guard.transactions.get_mut(&tid) {
                    tx_mut.status = WorkspaceStatus::TxFailed;
                    tx_mut.last_failed_report = Some(report.clone());
                }
                guard.sync_summary_status();
                return Err(EngineError::VerificationFailed {
                    report: std::mem::take(&mut report),
                });
            }

            if cancel.is_some_and(CancellationToken::is_cancelled) {
                return Err(EngineError::Cancelled);
            }

            let tx_done = guard.transactions.remove(&tid).unwrap();
            let base_ws = Arc::clone(&guard.revisions[&tx_done.base_revision].graph);
            let commit_desc = description.unwrap_or(tx_done.description);
            let new_rev = guard.allocate_revision(
                tx_done.base_revision,
                tx_done.staged_graph,
                commit_desc,
                self.allocate_render_epoch(),
            );
            let new_ws = Arc::clone(&guard.head_snapshot().graph);
            let diff = compute_semantic_diff(tx_done.base_revision, &base_ws, new_rev, &new_ws);
            guard.sync_summary_status();
            guard.auto_prune_if_configured();

            let post_status = guard
                .effective_status_for(&TxContext {
                    tx_id: None,
                    ..ctx
                })
                .unwrap_or(WorkspaceStatus::Committed);

            return Ok(TxControlResult {
                tx_id: Some(tid),
                status: post_status,
                head_revision: new_rev,
                diff: Some(diff),
                verify_report: Some(report),
                roundtrip_report: rt_opt,
            });
        }

        // MVCC Concurrent Commit Path: `current_head != tx.base_revision`
        let base_ws = Arc::clone(
            &guard
                .revisions
                .get(&tx_base_rev)
                .ok_or_else(|| {
                    EngineError::TxStateConflict(format!(
                        "base revision r{} no longer available for transaction `{}`",
                        tx_base_rev.0, tid.0
                    ))
                })?
                .graph,
        );
        let head_ws = Arc::clone(&guard.head_snapshot().graph);

        let (head_changed_movies, head_changed_entities) =
            collect_head_changes_since_base(&base_ws, &head_ws);

        let overlapping_movies: Vec<MovieId> = {
            let tx = &guard.transactions[&tid];
            let mut ov: Vec<MovieId> = tx
                .dirty
                .dirty_movies
                .iter()
                .copied()
                .filter(|mid| head_changed_movies.contains(mid))
                .collect();
            ov.sort_unstable();
            ov
        };

        if !overlapping_movies.is_empty() {
            // Preserve the draft transaction intact so caller can inspect, rollback, or retry!
            let tx = &guard.transactions[&tid];
            if let Some((uri, expected_hash, actual_hash)) =
                find_best_entity_conflict(&tx.touched_entities, &head_changed_entities)
            {
                return Err(EngineError::OptimisticLockMismatch {
                    uri: uri.to_string(),
                    expected_hash,
                    actual_hash,
                });
            }
            let movie_labels: Vec<String> = overlapping_movies
                .iter()
                .map(|mid| {
                    head_ws
                        .movies
                        .get(mid)
                        .map(|m| m.alias.clone())
                        .unwrap_or_else(|| format!("movie_{}", mid.0))
                })
                .collect();
            return Err(EngineError::TxStateConflict(format!(
                "concurrent commit conflict on movie(s) [{}] modified between base r{} and head r{} while committing transaction `{}`; draft preserved",
                movie_labels.join(", "),
                tx_base_rev.0,
                current_head.0,
                tid.0
            )));
        }

        // Disjoint `MovieId` sets: graft `tx`'s dirty movies onto latest `head_ws`, rebuild
        // cross-SWF indices (`ImportAssets`, `ApplicationDomainIndex`, `XrefGraph`), and run
        // full cross-file `VerifyPipeline`!
        let grafted_graph = {
            let tx = &guard.transactions[&tid];
            let mut merged = (*head_ws).clone();
            if !tx.dirty.dirty_movies.is_empty() {
                for &mid in &tx.dirty.dirty_movies {
                    if let Some(dirty_movie) = tx.staged_graph.movies.get(&mid) {
                        merged.movies.insert(mid, Arc::clone(dirty_movie));
                    }
                }
                merged.rebuild_cross_swf_indices();
            }
            merged
        };

        let mut report = VerifyPipeline::verify_full(&grafted_graph, None, cancel)?;
        let rt_opt = if report.ok && verify_reparse {
            Some(run_reparse_check(&grafted_graph, &mut report)?)
        } else {
            None
        };

        if !report.ok {
            if let Some(tx_mut) = guard.transactions.get_mut(&tid) {
                tx_mut.status = WorkspaceStatus::TxFailed;
                tx_mut.last_failed_report = Some(report.clone());
            }
            guard.sync_summary_status();
            return Err(EngineError::VerificationFailed { report });
        }

        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(EngineError::Cancelled);
        }

        let tx_done = guard.transactions.remove(&tid).unwrap();
        let commit_desc = description.unwrap_or(tx_done.description);
        let new_rev = guard.allocate_revision(
            current_head,
            grafted_graph,
            commit_desc,
            self.allocate_render_epoch(),
        );
        let new_ws = Arc::clone(&guard.head_snapshot().graph);
        let diff = compute_semantic_diff(current_head, &head_ws, new_rev, &new_ws);
        guard.sync_summary_status();
        guard.auto_prune_if_configured();

        let post_status = guard
            .effective_status_for(&TxContext {
                tx_id: None,
                ..ctx
            })
            .unwrap_or(WorkspaceStatus::Committed);

        Ok(TxControlResult {
            tx_id: Some(tid),
            status: post_status,
            head_revision: new_rev,
            diff: Some(diff),
            verify_report: Some(report),
            roundtrip_report: rt_opt,
        })
    }

    /// Executes a single [`MutationOp`] for [`TxContext::default()`].
    pub fn apply_op(
        &self,
        ws_id: WorkspaceId,
        op: MutationOp,
        cancel: Option<&CancellationToken>,
    ) -> Result<BatchMutationResult, EngineError> {
        self.apply_op_with_ctx(ws_id, TxContext::default(), op, cancel)
    }

    /// Context-aware single [`MutationOp`] execution (`P0-1`).
    pub fn apply_op_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        op: MutationOp,
        cancel: Option<&CancellationToken>,
    ) -> Result<BatchMutationResult, EngineError> {
        self.apply_batch_with_ctx(ws_id, ctx, vec![op], false, None, cancel)
    }

    /// Executes a sequence of [`MutationOp`]s atomically for [`TxContext::default()`].
    pub fn apply_batch(
        &self,
        ws_id: WorkspaceId,
        ops: Vec<MutationOp>,
        dry_run: bool,
        description: Option<String>,
        cancel: Option<&CancellationToken>,
    ) -> Result<BatchMutationResult, EngineError> {
        self.apply_batch_with_ctx(
            ws_id,
            TxContext::default(),
            ops,
            dry_run,
            description,
            cancel,
        )
    }

    /// Context-aware atomic batch mutation (`P0-1`).
    pub fn apply_batch_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        ops: Vec<MutationOp>,
        dry_run: bool,
        description: Option<String>,
        cancel: Option<&CancellationToken>,
    ) -> Result<BatchMutationResult, EngineError> {
        self.apply_batch_with_options(
            ws_id,
            ctx,
            ops,
            ApplyBatchOptions {
                dry_run,
                verify_reparse: false,
                description,
            },
            cancel,
        )
    }

    /// Context-aware atomic batch mutation with [`ApplyBatchOptions`] (including `verify_reparse: bool`,
    /// `P0-1` & `P0-3`):
    ///
    /// - **When `ctx` resolves to an active explicit transaction**:
    ///   stages all `ops` on a CoW clone of that transaction's `staged_graph` (never touching other
    ///   transactions or `head`), updates its `dirty` & `touched_entities` sets, and transitions
    ///   `TxFailed -> TxPending` (or discards if `opts.dry_run == true`).
    /// - **When `ctx` resolves to `None` (no transaction bound to caller)**:
    ///   executes all `ops` directly on a CoW clone of current committed `head`, runs
    ///   `VerifyPipeline::verify_incremental` (and `verify_roundtrip_equivalence` when
    ///   `opts.verify_reparse == true`), and atomically commits a new `RevisionId` (`committed: true`)
    ///   — never silently falling into another client's open draft transaction!
    pub fn apply_batch_with_options(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        ops: Vec<MutationOp>,
        opts: ApplyBatchOptions,
        cancel: Option<&CancellationToken>,
    ) -> Result<BatchMutationResult, EngineError> {
        let (res, _) = self.apply_batch_core(ws_id, ctx, ops, opts, false, cancel)?;
        Ok(res)
    }

    fn apply_batch_core(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        ops: Vec<MutationOp>,
        opts: ApplyBatchOptions,
        capture_graphs: bool,
        cancel: Option<&CancellationToken>,
    ) -> Result<(BatchMutationResult, Option<(WorkspaceGraph, WorkspaceGraph)>), EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;

        // Fast zero-contention lock-free MVCC precheck path for `dry_run: true`:
        // snapshots the CoW graph under a brief READ lock, releases the lock immediately,
        // and runs all compilation, structural patching, and bytecode verification with zero
        // side effects and zero write-lock contention!
        if opts.dry_run {
            let (resolved_tid, base_rev, base_ws, before_graph, mut combined_dirty, cur_status, head_rev, next_rev) = {
                let guard = rw_read(&lock);
                let next_rev = RevisionId(guard.next_revision_id);
                if let Some(tid) = guard.resolve_tx_id(&ctx)? {
                    let tx = &guard.transactions[&tid];
                    (
                        Some(tid),
                        tx.base_revision,
                        Arc::clone(&guard.revisions[&tx.base_revision].graph),
                        tx.staged_graph.clone(),
                        tx.dirty.clone(),
                        tx.status,
                        guard.head,
                        next_rev,
                    )
                } else {
                    let head_snap = guard.head_snapshot();
                    let base_ws = Arc::clone(&head_snap.graph);
                    (
                        None,
                        guard.head,
                        Arc::clone(&base_ws),
                        (*base_ws).clone(),
                        DirtyVerifySet::default(),
                        WorkspaceStatus::Committed,
                        guard.head,
                        next_rev,
                    )
                }
            };

            let mut working = before_graph.clone();
            let mut step_dirty = DirtyVerifySet::default();
            let mut outputs = Vec::with_capacity(ops.len());
            for op in &ops {
                if let Some(tok) = cancel {
                    tok.check()?;
                }
                outputs.push(execute_mutation_op(&mut working, &mut step_dirty, op)?);
            }
            combined_dirty.merge_from(&step_dirty);
            let mut report = VerifyPipeline::verify_incremental(&working, &combined_dirty, cancel)?;
            let rt_opt = if report.ok && opts.verify_reparse {
                Some(run_reparse_check(&working, &mut report)?)
            } else {
                None
            };
            if !report.ok {
                return Err(EngineError::VerificationFailed { report });
            }
            let diff = compute_semantic_diff(base_rev, &base_ws, next_rev, &working);
            let graphs_opt = capture_graphs.then_some((before_graph, working));
            return Ok((
                BatchMutationResult {
                    tx_id: resolved_tid,
                    revision_id: head_rev,
                    status: cur_status,
                    dry_run: true,
                    committed: false,
                    step_outputs: outputs,
                    diff: Some(diff),
                    verify_report: Some(report),
                    roundtrip_report: rt_opt,
                    visual_diffs: Vec::new(),
                },
                graphs_opt,
            ));
        }

        let mut guard = rw_write(&lock);

        if let Some(tid) = guard.resolve_tx_id(&ctx)? {
            // Explicit MVCC transaction staging path
            let (base_rev, before_graph, mut working, mut step_dirty) = {
                let tx = &guard.transactions[&tid];
                let before = if capture_graphs {
                    Some(tx.staged_graph.clone())
                } else {
                    None
                };
                (
                    tx.base_revision,
                    before,
                    tx.staged_graph.clone(),
                    DirtyVerifySet::default(),
                )
            };

            let mut outputs = Vec::with_capacity(ops.len());
            for op in &ops {
                if let Some(tok) = cancel {
                    tok.check()?;
                }
                outputs.push(execute_mutation_op(&mut working, &mut step_dirty, op)?);
            }

            let rt_opt = if opts.verify_reparse {
                let mut combined_dirty = guard.transactions[&tid].dirty.clone();
                combined_dirty.merge_from(&step_dirty);
                let mut report =
                    VerifyPipeline::verify_incremental(&working, &combined_dirty, cancel)?;
                let rt = run_reparse_check(&working, &mut report)?;
                if !report.ok {
                    return Err(EngineError::VerificationFailed { report });
                }
                Some(rt)
            } else {
                None
            };

            if let Some(tok) = cancel {
                tok.check()?;
            }

            let graphs_opt = before_graph.map(|bg| (bg, working.clone()));
            let base_ws = Arc::clone(&guard.revisions[&base_rev].graph);
            let new_epoch = self.allocate_render_epoch();
            if let Some(tx) = guard.transactions.get_mut(&tid) {
                for step in &outputs {
                    record_step_output_entity(&working, step, &mut tx.touched_entities);
                }
                tx.dirty.merge_from(&step_dirty);
                refresh_touched_entities_against_base(
                    &base_ws,
                    &working,
                    &step_dirty.dirty_movies,
                    &mut tx.touched_entities,
                );
                tx.staged_graph = working;
                tx.op_count += outputs.len();
                tx.last_failed_report = None;
                tx.status = WorkspaceStatus::TxPending;
                tx.render_epoch = new_epoch;
            }
            guard.sync_summary_status();

            return Ok((
                BatchMutationResult {
                    tx_id: Some(tid),
                    revision_id: guard.head,
                    status: WorkspaceStatus::TxPending,
                    dry_run: false,
                    committed: false,
                    step_outputs: outputs,
                    diff: None,
                    verify_report: None,
                    roundtrip_report: rt_opt,
                    visual_diffs: Vec::new(),
                },
                graphs_opt,
            ));
        }

        // Implicit atomic transaction path on committed `head` (`Committed -> Verifying -> Committed`)
        let base_rev = guard.head;
        let base_ws = Arc::clone(&guard.head_snapshot().graph);
        let mut working = (*base_ws).clone();
        let mut dirty = DirtyVerifySet::default();

        let mut outputs: Vec<MutationStepOutput> = Vec::with_capacity(ops.len());
        for op in &ops {
            if let Some(tok) = cancel {
                tok.check()?;
            }
            outputs.push(execute_mutation_op(&mut working, &mut dirty, op)?);
        }

        let mut report = VerifyPipeline::verify_incremental(&working, &dirty, cancel)?;
        let rt_opt = if report.ok && opts.verify_reparse {
            Some(run_reparse_check(&working, &mut report)?)
        } else {
            None
        };

        if !report.ok {
            return Err(EngineError::VerificationFailed { report });
        }

        if let Some(tok) = cancel {
            tok.check()?;
        }
        let desc = opts
            .description
            .unwrap_or_else(|| format!("batch ({} op(s))", outputs.len()));
        let new_rev =
            guard.allocate_revision(base_rev, working, desc, self.allocate_render_epoch());
        let new_ws = Arc::clone(&guard.head_snapshot().graph);
        let diff = compute_semantic_diff(base_rev, &base_ws, new_rev, &new_ws);
        guard.sync_summary_status();
        guard.auto_prune_if_configured();
        let graphs_opt = capture_graphs.then(|| ((*base_ws).clone(), (*new_ws).clone()));

        Ok((
            BatchMutationResult {
                tx_id: None,
                revision_id: new_rev,
                status: WorkspaceStatus::Committed,
                dry_run: false,
                committed: true,
                step_outputs: outputs,
                diff: Some(diff),
                verify_report: Some(report),
                roundtrip_report: rt_opt,
                visual_diffs: Vec::new(),
            },
            graphs_opt,
        ))
    }

    /// Compound atomic batch execution pairing `apply_batch_with_options` with automatic before/after
    /// [`StructuredVisualDiffReport`] evaluation across `visual_targets` (`P1-3` & `P2-1`).
    pub fn apply_batch_with_visual_diffs(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        ops: Vec<MutationOp>,
        opts: ApplyBatchOptions,
        visual_targets: &[RenderRequest],
        visual_opts: &VisualDiffOptions,
        cancel: Option<&CancellationToken>,
    ) -> Result<BatchMutationResult, EngineError> {
        let capture = !visual_targets.is_empty();
        let (mut res, graphs_opt) =
            self.apply_batch_core(ws_id, ctx, ops, opts, capture, cancel)?;
        if let Some((before_graph, after_graph)) = graphs_opt {
            res.visual_diffs = self.compute_visual_diffs_between(
                &before_graph,
                &after_graph,
                visual_targets,
                visual_opts,
            )?;
        }
        Ok(res)
    }

    // ========================================================================
    // Read, Inspect, Search, Xref, Diff, Verify, Roundtrip, Render & PatchCompiler Views
    // (Default methods use `TxContext::default()`; `*_with_ctx` isolate by `TxContext`!)
    // ========================================================================

    /// Clones a read-only `WorkspaceGraph` handle for `ws_id` using [`TxContext::default()`].
    pub fn snapshot_graph(&self, ws_id: WorkspaceId) -> Result<WorkspaceGraph, EngineError> {
        self.snapshot_graph_with_ctx(ws_id, TxContext::default())
    }

    /// Context-aware `WorkspaceGraph` snapshot clone (`P0-1`).
    pub fn snapshot_graph_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
    ) -> Result<WorkspaceGraph, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        Ok(guard.effective_graph_for(&ctx)?.clone())
    }

    /// Runs `f` with read-only access to the workspace's active [`WorkspaceGraph`] for [`TxContext::default()`].
    pub fn with_workspace_graph<R>(
        &self,
        ws_id: WorkspaceId,
        f: impl FnOnce(&WorkspaceGraph) -> Result<R, EngineError>,
    ) -> Result<R, EngineError> {
        self.with_workspace_graph_ctx(ws_id, TxContext::default(), f)
    }

    /// Runs `f` with read-only access to the [`WorkspaceGraph`] resolved by `ctx` without cloning (`P0-1`).
    pub fn with_workspace_graph_ctx<R>(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        f: impl FnOnce(&WorkspaceGraph) -> Result<R, EngineError>,
    ) -> Result<R, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        let ws = guard.effective_graph_for(&ctx)?;
        f(ws)
    }

    pub fn workspace_overview(
        &self,
        ws_id: WorkspaceId,
        movie_alias: Option<&str>,
    ) -> Result<WorkspaceOverview, EngineError> {
        self.workspace_overview_with_ctx(ws_id, TxContext::default(), movie_alias)
    }

    pub fn workspace_overview_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        movie_alias: Option<&str>,
    ) -> Result<WorkspaceOverview, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| Ok(ws.overview(movie_alias)?))
    }

    pub fn scene_inspect_symbol(
        &self,
        ws_id: WorkspaceId,
        uri: &SymbolUri,
    ) -> Result<SymbolCard, EngineError> {
        self.scene_inspect_symbol_with_ctx(ws_id, TxContext::default(), uri)
    }

    pub fn scene_inspect_symbol_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        uri: &SymbolUri,
    ) -> Result<SymbolCard, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| Ok(ws.symbol_card(uri)?))
    }

    pub fn scene_read_timeline(
        &self,
        ws_id: WorkspaceId,
        uri: &SymbolUri,
    ) -> Result<TimelineModel, EngineError> {
        self.scene_read_timeline_with_ctx(ws_id, TxContext::default(), uri)
    }

    pub fn scene_read_timeline_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        uri: &SymbolUri,
    ) -> Result<TimelineModel, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| Ok(ws.timeline(uri)?.clone()))
    }

    pub fn visual_read_vg(
        &self,
        ws_id: WorkspaceId,
        uri: &SymbolUri,
        format: VgFormat,
    ) -> Result<VisualReadOutput, EngineError> {
        self.visual_read_vg_with_ctx(ws_id, TxContext::default(), uri, format)
    }

    pub fn visual_read_vg_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        uri: &SymbolUri,
        format: VgFormat,
    ) -> Result<VisualReadOutput, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| Ok(ws.read_vg_formatted(uri, format)?))
    }

    /// Headlessly renders any Stage/Symbol/Frame for [`TxContext::default()`].
    pub fn visual_render(
        &self,
        ws_id: WorkspaceId,
        req: &RenderRequest,
    ) -> Result<RenderOutput, EngineError> {
        self.visual_render_with_ctx(ws_id, TxContext::default(), req)
    }

    /// Context-isolated headless rendering with per-revision / per-transaction render-epoch cache keys (`P0-1`).
    pub fn visual_render_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        req: &RenderRequest,
    ) -> Result<RenderOutput, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        let (ws, cache_key) = guard.effective_graph_and_epoch_for(&ctx)?;
        let mut renderer_guard = mtx_lock(&self.renderer);
        if renderer_guard.1 != Some(cache_key) {
            renderer_guard.0.clear_caches();
            renderer_guard.1 = Some(cache_key);
        }
        Ok(renderer_guard.0.render(ws, req)?)
    }

    /// Context-isolated multi-frame registration-locked sprite-sheet rendering sharing the resident renderer cache.
    pub fn visual_render_sheet_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        req: &RenderRequest,
        frames_spec: &str,
        max_side_px: Option<u32>,
        checkerboard: bool,
    ) -> Result<afdec_render::SpriteSheetOutput, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        let (ws, cache_key) = guard.effective_graph_and_epoch_for(&ctx)?;
        let mut renderer_guard = mtx_lock(&self.renderer);
        if renderer_guard.1 != Some(cache_key) {
            renderer_guard.0.clear_caches();
            renderer_guard.1 = Some(cache_key);
        }
        Ok(afdec_render::render_sprite_sheet(
            &mut renderer_guard.0,
            ws,
            req,
            frames_spec,
            max_side_px,
            checkerboard,
        )?)
    }

    /// Deterministic vector/bitmap/font art-style profiler for a mounted workspace movie.
    pub fn measure_art_style_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        movie_alias: Option<&str>,
    ) -> Result<String, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| {
            Ok(afdec_render::measure_workspace_art_style(ws, movie_alias))
        })
    }

    /// Exports a host runtime bundle (live `~fam_*.swf` with optional FDB markers, or standalone `.mod.swf` / pure `.swf`).
    pub fn export_host_bundle_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        req: &afdec_author::HostExportBundleRequest,
    ) -> Result<afdec_author::HostExportBundleOutput, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| {
            Ok(afdec_author::export_host_bundle(ws, req)?)
        })
    }

    /// Exports a standalone dependency-closed `.swf` asset bundle (`asset.manage(export_bundle)`).
    pub fn asset_export_bundle_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        opts: &afdec_author::AssetBundleExportOptions,
    ) -> Result<afdec_author::AssetBundleExportOutput, EngineError> {
        let graph = self.snapshot_graph_with_ctx(ws_id, ctx)?;
        Ok(afdec_author::export_asset_bundle(&graph, opts)?)
    }

    /// Measures exact tight visual bounds & text overflow for [`TxContext::default()`].
    pub fn visual_measure_bounds(
        &self,
        ws_id: WorkspaceId,
        req: &MeasureBoundsRequest,
    ) -> Result<MeasureBoundsOutput, EngineError> {
        self.visual_measure_bounds_with_ctx(ws_id, TxContext::default(), req)
    }

    /// Context-isolated visual bounds measurement (`P0-1`).
    pub fn visual_measure_bounds_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        req: &MeasureBoundsRequest,
    ) -> Result<MeasureBoundsOutput, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        let (ws, cache_key) = guard.effective_graph_and_epoch_for(&ctx)?;
        let mut renderer_guard = mtx_lock(&self.renderer);
        if renderer_guard.1 != Some(cache_key) {
            renderer_guard.0.clear_caches();
            renderer_guard.1 = Some(cache_key);
        }
        Ok(renderer_guard.0.measure_bounds(ws, req)?)
    }

    /// Structured component-level & pixel-level visual comparison (`visual.diff`, `P1-3`)
    /// using [`TxContext::default()`].
    pub fn visual_diff(
        &self,
        ws_id: WorkspaceId,
        before_sel: SnapshotSelector,
        after_sel: SnapshotSelector,
        req: &VisualDiffRequest,
    ) -> Result<StructuredVisualDiffReport, EngineError> {
        self.visual_diff_with_ctx(ws_id, TxContext::default(), before_sel, after_sel, req)
    }

    /// Context-aware structured component-level & pixel-level visual comparison (`P1-3`).
    pub fn visual_diff_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        before_sel: SnapshotSelector,
        after_sel: SnapshotSelector,
        req: &VisualDiffRequest,
    ) -> Result<StructuredVisualDiffReport, EngineError> {
        let (before_graph, after_graph) = {
            let lock = self.get_workspace_lock(ws_id)?;
            let guard = rw_read(&lock);
            (
                guard.resolve_snapshot_graph(&ctx, before_sel)?,
                guard.resolve_snapshot_graph(&ctx, after_sel)?,
            )
        };
        let mut renderer_guard = mtx_lock(&self.renderer);
        let report = renderer_guard.0.diff_request(&before_graph, &after_graph, req)?;
        renderer_guard.1 = None;
        Ok(report)
    }

    fn compute_visual_diffs_between(
        &self,
        before_graph: &WorkspaceGraph,
        after_graph: &WorkspaceGraph,
        targets: &[RenderRequest],
        opts: &VisualDiffOptions,
    ) -> Result<Vec<StructuredVisualDiffReport>, EngineError> {
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let mut renderer_guard = mtx_lock(&self.renderer);
        let mut reports = Vec::with_capacity(targets.len());
        for t in targets {
            let req = VisualDiffRequest {
                before: t.clone(),
                after: t.clone(),
                options: opts.clone(),
            };
            reports.push(renderer_guard.0.diff_request(before_graph, after_graph, &req)?);
        }
        renderer_guard.1 = None;
        Ok(reports)
    }

    /// Cross-code, scene, UI layout, and multi-SWF impact analysis (`graph.impact`, `P1-2`)
    /// using [`TxContext::default()`].
    pub fn graph_impact(
        &self,
        ws_id: WorkspaceId,
        query: &ImpactQuery,
    ) -> Result<ImpactAnalysisReport, EngineError> {
        self.graph_impact_with_ctx(ws_id, TxContext::default(), query)
    }

    /// Context-aware cross-code, scene, UI layout, and multi-SWF impact analysis (`P1-2`).
    pub fn graph_impact_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        query: &ImpactQuery,
    ) -> Result<ImpactAnalysisReport, EngineError> {
        self.graph_impact_on_snapshot(ws_id, ctx, SnapshotSelector::ActiveContext, query)
    }

    /// Runs [`analyze_impact`] against any snapshot selected by [`SnapshotSelector`], dropping the
    /// workspace `RwLock` immediately after cloning the `Arc`-shared [`WorkspaceGraph`].
    pub fn graph_impact_on_snapshot(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        sel: SnapshotSelector,
        query: &ImpactQuery,
    ) -> Result<ImpactAnalysisReport, EngineError> {
        let graph = {
            let lock = self.get_workspace_lock(ws_id)?;
            let guard = rw_read(&lock);
            guard.resolve_snapshot_graph(&ctx, sel)?
        };
        Ok(analyze_impact(&graph, query)?)
    }

    /// Extracts a drift-resistant [`SemanticPatchRecipe`] between two selected snapshots (`P2-2`).
    pub fn recipe_export(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        base_sel: SnapshotSelector,
        modified_sel: SnapshotSelector,
        meta: RecipeMetadata,
    ) -> Result<SemanticPatchRecipe, EngineError> {
        let (base_graph, mod_graph) = {
            let lock = self.get_workspace_lock(ws_id)?;
            let guard = rw_read(&lock);
            (
                guard.resolve_snapshot_graph(&ctx, base_sel)?,
                guard.resolve_snapshot_graph(&ctx, modified_sel)?,
            )
        };
        Ok(extract_recipe(&base_graph, &mod_graph, meta)?)
    }

    /// Relocates a [`SemanticPatchRecipe`] against a target snapshot without mutating workspace state (`P2-2`).
    pub fn recipe_relocate(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        target_sel: SnapshotSelector,
        recipe: &SemanticPatchRecipe,
        opts: &RecipeApplyOptions,
    ) -> Result<RelocatedRecipePlan, EngineError> {
        let target_graph = {
            let lock = self.get_workspace_lock(ws_id)?;
            let guard = rw_read(&lock);
            guard.resolve_snapshot_graph(&ctx, target_sel)?
        };
        Ok(relocate_recipe_with_options(recipe, &target_graph, opts)?)
    }

    /// Relocates, applies, statically verifies (with optional `verify_reparse` and `visual_targets`),
    /// and atomically stages or commits a [`SemanticPatchRecipe`] inside `ws_id` (`P2-1` & `P2-2`).
    pub fn recipe_apply(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        recipe: &SemanticPatchRecipe,
        apply_opts: &RecipeApplyOptions,
        batch_opts: ApplyBatchOptions,
        visual_targets: &[RenderRequest],
        visual_opts: &VisualDiffOptions,
        cancel: Option<&CancellationToken>,
    ) -> Result<RecipeApplyEngineResult, EngineError> {
        if let Some(tok) = cancel {
            tok.check()?;
        }
        let lock = self.get_workspace_lock(ws_id)?;
        let (before_graph, after_graph, mut out_res) = {
            let mut guard = rw_write(&lock);

            if let Some(tid) = guard.resolve_tx_id(&ctx)? {
                let (base_rev, starting_graph, cur_status) = {
                    let tx = &guard.transactions[&tid];
                    (tx.base_revision, tx.staged_graph.clone(), tx.status)
                };
                let (updated_graph, exec_report) =
                    apply_recipe_to_graph(recipe, &starting_graph, apply_opts)?;

                let mut verify_report =
                    VerifyPipeline::verify_full(&updated_graph, None, cancel)?;
                let rt_opt = if verify_report.ok && batch_opts.verify_reparse {
                    Some(run_reparse_check(&updated_graph, &mut verify_report)?)
                } else {
                    None
                };
                if !verify_report.ok {
                    return Err(EngineError::VerificationFailed {
                        report: verify_report,
                    });
                }
                if let Some(tok) = cancel {
                    tok.check()?;
                }

                let base_ws = Arc::clone(&guard.revisions[&base_rev].graph);
                let diff = compute_semantic_diff(
                    base_rev,
                    &base_ws,
                    RevisionId(guard.next_revision_id),
                    &updated_graph,
                );

                if batch_opts.dry_run {
                    let res = RecipeApplyEngineResult {
                        tx_id: Some(tid),
                        revision_id: guard.head,
                        status: cur_status,
                        dry_run: true,
                        committed: false,
                        execution_report: exec_report,
                        diff: Some(diff),
                        verify_report,
                        roundtrip_report: rt_opt,
                        visual_diffs: Vec::new(),
                    };
                    (starting_graph, updated_graph, res)
                } else {
                    let new_epoch = self.allocate_render_epoch();
                    let touched_mids: FxHashSet<MovieId> = exec_report
                        .touched_movies
                        .iter()
                        .filter_map(|alias| updated_graph.movie_id_by_alias(alias).ok())
                        .collect();
                    if let Some(tx) = guard.transactions.get_mut(&tid) {
                        for &mid in &touched_mids {
                            tx.dirty.mark_movie(mid);
                            if let Some(m) = updated_graph.movies.get(&mid) {
                                for abc in &m.abcs {
                                    tx.dirty.mark_abc_structure(mid, abc.abc_id);
                                }
                                tx.dirty.mark_all_avm1_in_movie(m);
                            }
                        }
                        refresh_touched_entities_against_base(
                            &base_ws,
                            &updated_graph,
                            &touched_mids,
                            &mut tx.touched_entities,
                        );
                        tx.staged_graph = updated_graph.clone();
                        tx.op_count += exec_report.executed_steps.len();
                        tx.last_failed_report = None;
                        tx.status = WorkspaceStatus::TxPending;
                        tx.render_epoch = new_epoch;
                    }
                    guard.sync_summary_status();

                    let res = RecipeApplyEngineResult {
                        tx_id: Some(tid),
                        revision_id: guard.head,
                        status: WorkspaceStatus::TxPending,
                        dry_run: false,
                        committed: false,
                        execution_report: exec_report,
                        diff: Some(diff),
                        verify_report,
                        roundtrip_report: rt_opt,
                        visual_diffs: Vec::new(),
                    };
                    (starting_graph, updated_graph, res)
                }
            } else {
                let base_rev = guard.head;
                let base_ws = Arc::clone(&guard.head_snapshot().graph);
                let starting_graph = (*base_ws).clone();
                let (updated_graph, exec_report) =
                    apply_recipe_to_graph(recipe, &starting_graph, apply_opts)?;

                let mut verify_report =
                    VerifyPipeline::verify_full(&updated_graph, None, cancel)?;
                let rt_opt = if verify_report.ok && batch_opts.verify_reparse {
                    Some(run_reparse_check(&updated_graph, &mut verify_report)?)
                } else {
                    None
                };
                if !verify_report.ok {
                    return Err(EngineError::VerificationFailed {
                        report: verify_report,
                    });
                }
                if let Some(tok) = cancel {
                    tok.check()?;
                }

                if batch_opts.dry_run {
                    let diff = compute_semantic_diff(
                        base_rev,
                        &base_ws,
                        RevisionId(guard.next_revision_id),
                        &updated_graph,
                    );
                    let res = RecipeApplyEngineResult {
                        tx_id: None,
                        revision_id: base_rev,
                        status: WorkspaceStatus::Committed,
                        dry_run: true,
                        committed: false,
                        execution_report: exec_report,
                        diff: Some(diff),
                        verify_report,
                        roundtrip_report: rt_opt,
                        visual_diffs: Vec::new(),
                    };
                    (starting_graph, updated_graph, res)
                } else {
                    let desc = batch_opts
                        .description
                        .unwrap_or_else(|| format!("apply recipe `{}`", recipe.metadata.name));
                    let new_rev = guard.allocate_revision(
                        base_rev,
                        updated_graph.clone(),
                        desc,
                        self.allocate_render_epoch(),
                    );
                    let new_ws = Arc::clone(&guard.head_snapshot().graph);
                    let diff = compute_semantic_diff(base_rev, &base_ws, new_rev, &new_ws);
                    guard.sync_summary_status();
                    guard.auto_prune_if_configured();

                    let res = RecipeApplyEngineResult {
                        tx_id: None,
                        revision_id: new_rev,
                        status: WorkspaceStatus::Committed,
                        dry_run: false,
                        committed: true,
                        execution_report: exec_report,
                        diff: Some(diff),
                        verify_report,
                        roundtrip_report: rt_opt,
                        visual_diffs: Vec::new(),
                    };
                    (starting_graph, (*new_ws).clone(), res)
                }
            }
        };

        out_res.visual_diffs = self.compute_visual_diffs_between(
            &before_graph,
            &after_graph,
            visual_targets,
            visual_opts,
        )?;
        Ok(out_res)
    }

    pub fn code_list_units(
        &self,
        ws_id: WorkspaceId,
        movie_filter: Option<&str>,
    ) -> Result<Vec<CodeUnitSummary>, EngineError> {
        self.code_list_units_with_ctx(ws_id, TxContext::default(), movie_filter)
    }

    pub fn code_list_units_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        movie_filter: Option<&str>,
    ) -> Result<Vec<CodeUnitSummary>, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| exec_code_list_units(ws, movie_filter))
    }

    pub fn code_list_units_detailed(
        &self,
        ws_id: WorkspaceId,
        movie_filter: Option<&str>,
    ) -> Result<Vec<CodeUnitDetailedSummary>, EngineError> {
        self.code_list_units_detailed_with_ctx(ws_id, TxContext::default(), movie_filter)
    }

    pub fn code_list_units_detailed_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        movie_filter: Option<&str>,
    ) -> Result<Vec<CodeUnitDetailedSummary>, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| {
            exec_code_list_units_detailed(ws, movie_filter)
        })
    }

    pub fn asset_list(
        &self,
        ws_id: WorkspaceId,
        movie_filter: Option<&str>,
    ) -> Result<Vec<AssetEntryInfo>, EngineError> {
        self.asset_list_with_ctx(ws_id, TxContext::default(), movie_filter)
    }

    pub fn asset_list_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        movie_filter: Option<&str>,
    ) -> Result<Vec<AssetEntryInfo>, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| exec_asset_list(ws, movie_filter))
    }

    pub fn asset_read(
        &self,
        ws_id: WorkspaceId,
        uri: &AfdecUri,
        inflate_zlib: bool,
    ) -> Result<AssetReadOutput, EngineError> {
        self.asset_read_with_ctx(ws_id, TxContext::default(), uri, inflate_zlib)
    }

    pub fn asset_read_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        uri: &AfdecUri,
        inflate_zlib: bool,
    ) -> Result<AssetReadOutput, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| exec_asset_read(ws, uri, inflate_zlib))
    }

    pub fn code_read(
        &self,
        ws_id: WorkspaceId,
        uri: &CodeUri,
        format: CodeReadFormat,
    ) -> Result<CodeReadOutput, EngineError> {
        self.code_read_with_ctx(ws_id, TxContext::default(), uri, format)
    }

    pub fn code_read_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        uri: &CodeUri,
        format: CodeReadFormat,
    ) -> Result<CodeReadOutput, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| exec_code_read(ws, uri, format))
    }

    pub fn graph_search(
        &self,
        ws_id: WorkspaceId,
        query: &str,
        scope: SearchScope,
        movie_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SearchHit>, EngineError> {
        self.graph_search_with_ctx(ws_id, TxContext::default(), query, scope, movie_filter, limit)
    }

    pub fn graph_search_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        query: &str,
        scope: SearchScope,
        movie_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SearchHit>, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| {
            exec_graph_search(ws, query, scope, movie_filter, limit)
        })
    }

    /// Full zero-cap multi-scope search across all 6 scopes (`Code`, `Symbol`, `Text`,
    /// `Constant`, `FrameLabel`, `Asset`) with exact 1-based `(line, column)` anchors.
    pub fn graph_search_full_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        opts: &afdec_graph::GraphSearchOptions,
    ) -> Result<afdec_graph::GraphSearchOutput, EngineError> {
        let graph = self.snapshot_graph_with_ctx(ws_id, ctx)?;
        Ok(afdec_graph::search_workspace(&graph, opts)?)
    }

    pub fn graph_xref(
        &self,
        ws_id: WorkspaceId,
        req: &GraphXrefRequest,
    ) -> Result<GraphXrefOutput, EngineError> {
        self.graph_xref_with_ctx(ws_id, TxContext::default(), req)
    }

    pub fn graph_xref_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        req: &GraphXrefRequest,
    ) -> Result<GraphXrefOutput, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| exec_graph_xref(ws, req))
    }

    /// Computes a [`SemanticDiff`] between two revisions in the workspace's CoW DAG.
    pub fn graph_diff_revisions(
        &self,
        ws_id: WorkspaceId,
        base_revision: RevisionId,
        target_revision: RevisionId,
    ) -> Result<SemanticDiff, EngineError> {
        let lock = self.get_workspace_lock(ws_id)?;
        let guard = rw_read(&lock);
        let base = guard
            .revision(base_revision)
            .ok_or_else(|| EngineError::UriNotFound {
                uri: format!("revision://{}", base_revision.0),
                suggestions: sorted_revision_suggestions(&guard.revisions),
            })?;
        let target = guard
            .revision(target_revision)
            .ok_or_else(|| EngineError::UriNotFound {
                uri: format!("revision://{}", target_revision.0),
                suggestions: sorted_revision_suggestions(&guard.revisions),
            })?;
        Ok(compute_semantic_diff(
            base_revision,
            &base.graph,
            target_revision,
            &target.graph,
        ))
    }

    /// Compares a mounted movie in `ws_id` against an external `.swf` file on disk.
    pub fn graph_diff_external_swf(
        &self,
        ws_id: WorkspaceId,
        movie_alias: &str,
        external_swf_path: impl AsRef<Path>,
    ) -> Result<SnapshotDiffReport, EngineError> {
        self.graph_diff_external_swf_with_ctx(
            ws_id,
            TxContext::default(),
            movie_alias,
            external_swf_path,
        )
    }

    pub fn graph_diff_external_swf_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        movie_alias: &str,
        external_swf_path: impl AsRef<Path>,
    ) -> Result<SnapshotDiffReport, EngineError> {
        let ext_bytes = fs::read(external_swf_path.as_ref()).map_err(|e| {
            EngineError::ContainerCorrupt(format!(
                "failed to read `{}`: {e}",
                external_swf_path.as_ref().display()
            ))
        })?;
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| {
            let movie = ws.movie_by_alias(movie_alias)?;
            Ok(diff_with_external_swf(movie, &ext_bytes)?)
        })
    }

    /// Runs full-workspace (or single-movie) static verification (`VerifyPipeline::verify_full`)
    /// with cooperative cancellation.
    pub fn verify_workspace(
        &self,
        ws_id: WorkspaceId,
        movie_filter: Option<&str>,
        cancel: Option<&CancellationToken>,
    ) -> Result<VerifyReport, EngineError> {
        self.verify_workspace_with_ctx(ws_id, TxContext::default(), movie_filter, cancel)
    }

    pub fn verify_workspace_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        movie_filter: Option<&str>,
        cancel: Option<&CancellationToken>,
    ) -> Result<VerifyReport, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| {
            VerifyPipeline::verify_full(ws, movie_filter, cancel)
        })
    }

    /// Executes an independent in-memory `emit_swf -> re-parse -> semantic graph compare` round-trip
    /// verification on the workspace snapshot resolved by `ctx` (`P0-3`).
    pub fn verify_workspace_roundtrip(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
    ) -> Result<RoundtripEquivalenceReport, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| Ok(verify_roundtrip_equivalence(ws)?))
    }

    /// Variant of [`Self::verify_workspace_roundtrip`] with custom [`EmitOptions`] and optional
    /// AVM2 constant-pool GC compaction (`compact_abc_pools`).
    pub fn verify_workspace_roundtrip_with_options(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        emit_opts: &EmitOptions,
        compact_abc_pools: bool,
    ) -> Result<RoundtripEquivalenceReport, EngineError> {
        self.with_workspace_graph_ctx(ws_id, ctx, |ws| {
            Ok(verify_roundtrip_equivalence_with_options(
                ws,
                emit_opts,
                compact_abc_pools,
            )?)
        })
    }

    /// Targeted static verification (`code.verify`): supports `"all_movies"`, `"dirty"`,
    /// a movie alias, or a specific `swf://...` URI.
    pub fn code_verify_target(
        &self,
        ws_id: WorkspaceId,
        target: Option<&str>,
        cancel: Option<&CancellationToken>,
    ) -> Result<VerifyReport, EngineError> {
        self.code_verify_target_with_ctx(ws_id, TxContext::default(), target, cancel)
    }

    pub fn code_verify_target_with_ctx(
        &self,
        ws_id: WorkspaceId,
        ctx: TxContext,
        target: Option<&str>,
        cancel: Option<&CancellationToken>,
    ) -> Result<VerifyReport, EngineError> {
        let trimmed = target.map(str::trim).filter(|s| !s.is_empty());
        match trimmed {
            None | Some("all_movies") => self.verify_workspace_with_ctx(ws_id, ctx, None, cancel),
            Some("dirty") => {
                let lock = self.get_workspace_lock(ws_id)?;
                let guard = rw_read(&lock);
                if let Some(tid) = guard.resolve_tx_id(&ctx)? {
                    let tx = &guard.transactions[&tid];
                    VerifyPipeline::verify_incremental(&tx.staged_graph, &tx.dirty, cancel)
                } else {
                    Ok(VerifyReport::from_diagnostics(0, 0, Vec::new()))
                }
            }
            Some(uri_str) if uri_str.starts_with("swf://") => {
                let uri: AfdecUri = uri_str.parse().map_err(|_| EngineError::UriNotFound {
                    uri: uri_str.to_owned(),
                    suggestions: Vec::new(),
                })?;
                self.with_workspace_graph_ctx(ws_id, ctx, |ws| {
                    VerifyPipeline::verify_uri_target(ws, &uri, cancel)
                })
            }
            Some(movie_alias) => {
                self.verify_workspace_with_ctx(ws_id, ctx, Some(movie_alias), cancel)
            }
        }
    }

    /// Compiles a standalone `Patch SWF` using [`PatchCompiler`], optionally mounting a resident
    /// host workspace's `ApplicationDomainIndex` zero-copy for millisecond compile-time disambiguation.
    pub fn compile_patch_swf(
        &self,
        host_ws_id: Option<WorkspaceId>,
        req: &PatchCompileRequest,
    ) -> Result<PatchCompileOutput, EngineError> {
        self.compile_patch_swf_with_ctx(host_ws_id, TxContext::default(), req)
    }

    pub fn compile_patch_swf_with_ctx(
        &self,
        host_ws_id: Option<WorkspaceId>,
        ctx: TxContext,
        req: &PatchCompileRequest,
    ) -> Result<PatchCompileOutput, EngineError> {
        match host_ws_id {
            Some(ws_id) => self.with_workspace_graph_ctx(ws_id, ctx, |ws| {
                Ok(PatchCompiler::compile_patch_swf(req, Some(ws))?)
            }),
            None => Ok(PatchCompiler::compile_patch_swf(req, None)?),
        }
    }
}

fn sorted_revision_suggestions(
    revisions: &FxHashMap<RevisionId, Arc<RevisionSnapshot>>,
) -> Vec<String> {
    let mut ids: Vec<u64> = revisions.keys().map(|r| r.0).collect();
    ids.sort_unstable();
    ids.into_iter().map(|n| format!("r{n}")).collect()
}

fn record_step_output_entity(
    ws: &WorkspaceGraph,
    step: &MutationStepOutput,
    out: &mut BTreeSet<(MovieId, AfdecUri)>,
) {
    let afdec_uri: AfdecUri = match step {
        MutationStepOutput::Timeline { uri, .. }
        | MutationStepOutput::Symbol { uri, .. }
        | MutationStepOutput::Asset { uri, .. } => uri.clone().into(),
        MutationStepOutput::Visual(v) => v.uri.clone().into(),
        MutationStepOutput::Code { uri, .. } => uri.clone().into(),
        MutationStepOutput::StructuralPatch { uri, .. } => uri.clone(),
    };
    if let Ok(mid) = ws.movie_id_by_alias(&afdec_uri.movie) {
        out.insert((mid, afdec_uri));
    }
}

fn refresh_touched_entities_against_base(
    base_ws: &WorkspaceGraph,
    staged_ws: &WorkspaceGraph,
    dirty_movies: &FxHashSet<MovieId>,
    out: &mut BTreeSet<(MovieId, AfdecUri)>,
) {
    for &mid in dirty_movies {
        if let (Some(base_m), Some(staged_m)) =
            (base_ws.movies.get(&mid), staged_ws.movies.get(&mid))
        {
            if !Arc::ptr_eq(base_m, staged_m) {
                let d = diff_movies(base_m, staged_m);
                for fp in d.added {
                    out.insert((mid, fp.uri));
                }
                for fp in d.removed {
                    out.insert((mid, fp.uri));
                }
                for m in d.modified {
                    out.insert((mid, m.uri));
                }
            }
        }
    }
}

fn collect_head_changes_since_base(
    base_ws: &WorkspaceGraph,
    head_ws: &WorkspaceGraph,
) -> (
    FxHashSet<MovieId>,
    BTreeMap<(MovieId, AfdecUri), (String, String)>,
) {
    let mut changed_movies = FxHashSet::default();
    let mut changed_entities = BTreeMap::new();

    for (&mid, head_m) in &head_ws.movies {
        match base_ws.movies.get(&mid) {
            Some(base_m) if Arc::ptr_eq(base_m, head_m) => {}
            Some(base_m) => {
                changed_movies.insert(mid);
                let d = diff_movies(base_m, head_m);
                for fp in d.added {
                    changed_entities.insert((mid, fp.uri), (String::new(), fp.content_hash));
                }
                for fp in d.removed {
                    changed_entities.insert((mid, fp.uri), (fp.content_hash, String::new()));
                }
                for m in d.modified {
                    changed_entities.insert((mid, m.uri), (m.old_hash, m.new_hash));
                }
            }
            None => {
                changed_movies.insert(mid);
                for fp in head_m.entity_hashes.values() {
                    changed_entities
                        .insert((mid, fp.uri.clone()), (String::new(), fp.content_hash.clone()));
                }
            }
        }
    }

    for (&mid, base_m) in &base_ws.movies {
        if !head_ws.movies.contains_key(&mid) {
            changed_movies.insert(mid);
            for fp in base_m.entity_hashes.values() {
                changed_entities
                    .insert((mid, fp.uri.clone()), (fp.content_hash.clone(), String::new()));
            }
        }
    }

    (changed_movies, changed_entities)
}

fn find_best_entity_conflict(
    tx_entities: &BTreeSet<(MovieId, AfdecUri)>,
    head_entities: &BTreeMap<(MovieId, AfdecUri), (String, String)>,
) -> Option<(AfdecUri, String, String)> {
    // Pass 1: Prefer specific leaf entities (e.g. `As3 { member: Some(_) }`, `Symbol`, `Stage`, `As2`)
    // before enclosing outer `As3 { member: None }` class rollup fingerprints.
    for (mid, uri) in tx_entities {
        let is_outer_as3_class = matches!(
            uri.entity,
            EntityTarget::As3 {
                member: None,
                ..
            }
        );
        if !is_outer_as3_class {
            if let Some((exp, act)) = head_entities.get(&(*mid, uri.clone())) {
                return Some((uri.clone(), exp.clone(), act.clone()));
            }
        }
    }
    // Pass 2: Outer AS3 class conflicts (e.g. whole-class edit vs method edit or whole-class vs whole-class)
    for (mid, uri) in tx_entities {
        if let Some((exp, act)) = head_entities.get(&(*mid, uri.clone())) {
            return Some((uri.clone(), exp.clone(), act.clone()));
        }
    }
    None
}

fn run_reparse_check(
    ws: &WorkspaceGraph,
    report: &mut VerifyReport,
) -> Result<RoundtripEquivalenceReport, EngineError> {
    let rt = verify_roundtrip_equivalence(ws)?;
    if !rt.ok {
        let fallback_uri = ws
            .movie_order
            .first()
            .and_then(|mid| ws.movies.get(mid))
            .map(|m| AfdecUri::stage(&m.alias))
            .unwrap_or_else(|| AfdecUri::stage("main"));
        let diags: Vec<Diagnostic> = rt
            .mismatches
            .iter()
            .map(|m| {
                let uri = m
                    .uri
                    .parse::<AfdecUri>()
                    .unwrap_or_else(|_| fallback_uri.clone());
                Diagnostic::error(
                    "SWF_ROUNDTRIP_MISMATCH",
                    uri,
                    format!(
                        "round-trip semantic mismatch on `{}` ({:?}): expected {}, actual {}",
                        m.field, m.category, m.expected, m.actual
                    ),
                )
            })
            .collect();
        report.merge(VerifyReport::from_diagnostics(
            rt.checked_movies as u32,
            0,
            diags,
        ));
    }
    Ok(rt)
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[inline]
fn rw_read<T>(lock: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn rw_write<T>(lock: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn mtx_lock<T>(lock: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}
