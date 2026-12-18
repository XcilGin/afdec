//! Layer 4 (Milestone M5 Core): Pure-Synchronous, `Send + Sync` Multi-Workspace Engine,
//! `RevisionId` CoW Snapshot DAG (`O(1)` `checkout`), Multi-Client MVCC Transaction Isolation &
//! Collaborative `TxId` Staging (`P0-1`), Revision Retention Budgets & Pointer-Deduplicated Memory /
//! Process RSS Telemetry (`P0-2`), Round-Trip Reparse Equivalence Verification (`P0-3`),
//! Cooperative Cancellation, and Unified `VerifyPipeline` (`docs/spec/05` §1, §4, §5).
//!
//! Design axioms: `#![forbid(unsafe_code)]`, strictly synchronous `std::sync` (`Send + Sync`),
//! zero async runtime, zero global mutable static state.

#![forbid(unsafe_code)]

pub mod cancel;
pub mod diff;
pub mod engine;
pub mod error;
pub mod memory;
pub mod ops;
pub mod sha256;
pub mod types;
pub mod verify;

pub use afdec_author;
pub use afdec_avm1;
pub use afdec_avm2;
pub use afdec_core;
pub use afdec_graph;
pub use afdec_render;
pub use afdec_swf;
pub use afdec_vg;
pub use serde_json;

pub use cancel::CancellationToken;
pub use diff::{compute_semantic_diff, SemanticDiff};
pub use engine::{Engine, TransactionBuffer, WorkspaceState};
pub use error::EngineError;
pub use memory::sample_process_rss_bytes;
pub use sha256::{sha256_bytes, sha256_hex};
pub use types::{
    ActiveTxStatusInfo, ApplyBatchOptions, AssetEntryInfo, AssetManageOp, AssetReadOutput,
    BatchMutationResult, CodeOutlineMember, CodeReadFormat, CodeReadOutput,
    CodeUnitDetailedSummary, CodeUnitOutline, CodeUnitSummary, GraphXrefEdgeView, GraphXrefOutput,
    GraphXrefRequest, MutationOp, MutationStepOutput, PruneRevisionsResult,
    RecipeApplyEngineResult, RetentionPolicy, RevisionSnapshot, RevisionSummary, SavedMovieStats,
    SceneSymbolOp, SearchHit, SearchScope, SnapshotSelector, SymbolEditTarget, TimelineMutationOp,
    TxAction, TxContext, TxControlResult, WorkspaceDetailedStatus, WorkspaceHandleInfo,
    WorkspaceMemoryBreakdown, WorkspaceOpenRequest, WorkspaceSaveOptions, WorkspaceSaveRequest,
    WorkspaceSaveResult, WorkspaceStatus,
};
pub use verify::{DirtyVerifySet, VerifyPipeline};

// Compile-time `Send + Sync` guarantee across the entire Engine kernel.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Engine>();
    assert_send_sync::<WorkspaceState>();
    assert_send_sync::<RevisionSnapshot>();
    assert_send_sync::<TransactionBuffer>();
    assert_send_sync::<TxContext>();
    assert_send_sync::<SnapshotSelector>();
    assert_send_sync::<RetentionPolicy>();
    assert_send_sync::<PruneRevisionsResult>();
    assert_send_sync::<RecipeApplyEngineResult>();
    assert_send_sync::<WorkspaceMemoryBreakdown>();
    assert_send_sync::<WorkspaceSaveOptions>();
    assert_send_sync::<ApplyBatchOptions>();
    assert_send_sync::<CancellationToken>();
    assert_send_sync::<EngineError>();
    assert_send_sync::<SemanticDiff>();
    assert_send_sync::<DirtyVerifySet>();
    assert_send_sync::<VerifyPipeline>();
};
