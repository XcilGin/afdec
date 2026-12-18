//! Layer 1 (M3): Unified Scene—Timeline—Cross-Reference Semantic Graph, Multi-SWF Workspace,
//! Cross-SWF `ApplicationDomainIndex`, Millisecond `blake3` Snapshot Diff, Static `ProtectionSignal`
//! Detector, and Dual-VM Structural Micro-Patch Orchestrator.
//!
//! Design axioms: `#![forbid(unsafe_code)]`, 100% `Send + Sync`, pure synchronous deterministic
//! core, zero global mutable state, zero external SWF/VM crates.

#![forbid(unsafe_code)]

mod abc_hash;
pub mod canonical;
pub mod diff;
pub mod domain;
pub mod error;
pub mod impact;
pub mod movie;
pub mod overview;
pub mod patch;
pub mod search;
pub mod symbol;
pub mod timeline;
pub mod visual;
pub mod workspace;
pub mod xref;

pub use canonical::{
    canonical_as2_unit_fingerprint, canonical_as3_class_fingerprint,
    canonical_as3_method_fingerprint, canonical_asset_fingerprint,
    canonical_scaling_grid_fingerprint, canonical_stage_fingerprint,
    canonical_symbol_card_fingerprint, canonical_timeline_fingerprint,
    canonical_timeline_track_fingerprint, canonical_visual_fingerprint,
    collect_movie_canonical_fingerprints, collect_workspace_canonical_fingerprints,
    verify_roundtrip_equivalence, verify_roundtrip_equivalence_with_options,
    CanonicalEntityFingerprint, RoundtripEquivalenceReport, RoundtripMismatch,
    RoundtripMismatchCategory,
};
pub use diff::{
    diff_movies, diff_with_external_swf, diff_workspaces, EntityFingerprint, EntityFingerprintKind,
    SnapshotDiffReport, UriDiffSummary, UriFingerprint,
};
pub use domain::{
    ApplicationDomainIndex, DomainClassEntry, DomainMemberKind, DomainMemberSig, DomainUpdateDelta,
};
pub use error::GraphError;
pub use impact::{
    analyze_impact, CoupledBackgroundInfo, CrossSwfBreakageRisk, CrossSwfImpactSummary,
    CrossSwfLinkEdge, CrossSwfRiskKind, GridLayoutCoupling, ImpactAnalysisReport, ImpactAssetRef,
    ImpactCodeHit, ImpactQuery, ImpactRole, ImpactSymbolSlice,
};
pub use movie::{As2UnitEntry, MovieSnapshot, SymbolEntry, VmKind};
pub use overview::{MovieOverview, MultiFileLinkSummary, ProtectionSignal, WorkspaceOverview};
pub use patch::{
    BlockRangeSelector, BlockReplacementPayload, ConstantSelector, ConstantValue,
    FrameInjectPlacement, MethodWrapMode, StructuralPatchOp, StructuralPatchResult,
};
pub use search::{
    index_as3_printed_member_lines, search_workspace, GraphSearchHit, GraphSearchOptions,
    GraphSearchOutput, GraphSearchScope, PrintedMemberSpan,
};
pub use symbol::{
    build_symbol_card, compute_symbol_bounds, compute_symbol_content_hash, AttachedCodeRef,
    AttachedCodeRole, ChildInstanceSummary, ExternalImportRef, ResolvedExternalSymbol,
    SymbolBindings, SymbolCard, SymbolKind, TextSymbolSummary, XrefPeerSummary, XrefSummary,
};
pub use timeline::{
    BlendModeSpec, EffectiveFrameInstance, FilterSpec, FrameLabelEntry, FrameScriptBinding,
    MotionInterpolation, MotionSegment, PassthroughFrameTag, TimelineLifter, TimelineLowerer,
    TimelineModel, TimelineTrack, TrackKeyframe,
};
pub use visual::{VgFormat, VisualReadOutput, VisualWriteOutput};
pub use workspace::{
    ExternalUrlResolution, SidecarFileRef, WorkspaceGraph, WorkspaceOpenOptions,
};
pub use xref::{
    index_movie_xrefs, normalize_url_key, refresh_as2_unit_xrefs, refresh_as3_method_xrefs,
    refresh_symbol_scene_xrefs, XrefDepKey, XrefDirection, XrefEdge, XrefEdgeKind,
    XrefExtractContext, XrefGraph, XrefNodeId, XrefQuery, XrefQueryResult,
};
