//! Static `ProtectionSignal` detector and high-density `WorkspaceOverview` / `MovieOverview`
//! projections (`docs/spec/05` §4.2 tool #7 `graph.overview`).

use crate::movie::VmKind;
use crate::symbol::SymbolKind;
use afdec_core::{MovieId, RectPx};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Statically detected obfuscation, packing, or multi-SWF architectural signals.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ProtectionSignal {
    /// AVM1 cross-tag execution into private `Tag 253` (or unknown opaque code tags).
    Tag253Cluster,
    /// AVM1 jumps spanning across adjacent SWF tag boundaries.
    CrossTagJumps,
    /// Statically folded constant-stack opaque predicates (`Push true; If +N; <junk>`).
    OpaquePredicates,
    /// DoSWF / state-machine control-flow flattening detected in AVM1 clusters.
    ControlFlowFlattening,
    /// Dead/unreachable junk opcodes isolated inside AVM1 code tags.
    UnreachableJunkBytes,
    /// AVM2 class/script defines multiple traits sharing a local name across distinct namespaces.
    NsCollision,
    /// AVM2/AVM1 identifiers contain control bytes, non-UTF-8 sequences, or keyword collisions.
    NonPrintableIdentifiers,
    /// `DefineBinaryData` (Tag 87) embeds a nested `FWS`/`CWS`/`ZWS` SWF payload.
    EmbeddedSwfPayload,
    /// SWF contains the legacy `Protect` (Tag 24) marker.
    SwfProtectTag,
    /// Workspace contains multiple linked SWF files.
    MultiFile,
    /// Movie acts as an entry/loader SWF issuing cross-file `LoadsExternalSwf` or `ImportsFrom` links.
    MultiFileEntry,
}

/// Directed link summary between two movies (or a movie and an external URL) in a multi-SWF workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MultiFileLinkSummary {
    pub from_movie: String,
    pub to_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_movie: Option<String>,
    pub kind: String,
    pub count: usize,
}

/// High-density overview of a single mounted SWF movie.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MovieOverview {
    pub movie_id: MovieId,
    pub alias: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rel_path: Option<String>,
    pub vm: VmKind,
    pub swf_version: u8,
    pub stage_size_px: RectPx,
    pub fps: f32,
    pub frame_count: u16,
    pub size_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document_class: Option<String>,
    pub symbol_counts_by_kind: BTreeMap<SymbolKind, usize>,
    pub as3_class_count: usize,
    pub as2_cluster_count: usize,
    pub as2_unit_count: usize,
    pub top_packages_or_clusters: Vec<String>,
    pub protection_signals: Vec<ProtectionSignal>,
}

/// High-density overview of an entire single- or multi-SWF workspace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorkspaceOverview {
    pub movie_count: usize,
    pub sidecar_file_count: usize,
    pub total_symbols: usize,
    pub total_as3_classes: usize,
    pub total_as2_units: usize,
    pub total_xref_edges: usize,
    pub protection_signals: Vec<ProtectionSignal>,
    pub multi_file_links: Vec<MultiFileLinkSummary>,
    pub movies: Vec<MovieOverview>,
}
