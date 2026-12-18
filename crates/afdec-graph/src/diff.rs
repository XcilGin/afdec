//! Millisecond deterministic `blake3` content fingerprint comparison between snapshots or
//! external SWF files (`docs/spec/02` §4.2, `docs/spec/05` §4.2 tool #10 `graph.diff_revisions`).

use crate::error::GraphError;
use crate::movie::MovieSnapshot;
use crate::workspace::WorkspaceGraph;
use afdec_core::{AfdecUri, MovieId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Category of an addressable entity in content fingerprint maps.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum EntityFingerprintKind {
    Stage,
    Symbol,
    As3Class,
    As3Method,
    As2Unit,
}

/// Deterministic `blake3` fingerprint record for a single entity URI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EntityFingerprint {
    pub uri: AfdecUri,
    pub kind: EntityFingerprintKind,
    pub content_hash: String,
}

/// Added or removed entity entry in [`SnapshotDiffReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct UriFingerprint {
    pub uri: AfdecUri,
    pub kind: EntityFingerprintKind,
    pub content_hash: String,
}

/// Modified entity entry in [`SnapshotDiffReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct UriDiffSummary {
    pub uri: AfdecUri,
    pub kind: EntityFingerprintKind,
    pub old_hash: String,
    pub new_hash: String,
}

/// Structured millisecond content-fingerprint diff (`unchanged` / `added` / `removed` / `modified`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SnapshotDiffReport {
    pub unchanged_count: usize,
    pub added: Vec<UriFingerprint>,
    pub removed: Vec<UriFingerprint>,
    pub modified: Vec<UriDiffSummary>,
}

impl SnapshotDiffReport {
    /// Returns `true` if there are zero added, removed, or modified entities.
    #[inline]
    pub fn is_identical(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty() && self.modified.is_empty()
    }
}

/// Computes a millisecond `blake3` entity diff between two [`MovieSnapshot`]s.
pub fn diff_movies(old: &MovieSnapshot, new: &MovieSnapshot) -> SnapshotDiffReport {
    diff_fingerprint_maps(&old.entity_hashes, &new.entity_hashes)
}

/// Computes a millisecond `blake3` entity diff between a [`MovieSnapshot`] and raw external `.swf` bytes.
pub fn diff_with_external_swf(
    current: &MovieSnapshot,
    external_swf_bytes: &[u8],
) -> Result<SnapshotDiffReport, GraphError> {
    let external = MovieSnapshot::from_swf_bytes(
        MovieId(current.movie_id.0),
        current.alias.clone(),
        None,
        external_swf_bytes,
    )?;
    Ok(diff_movies(current, &external))
}

/// Computes a workspace-wide `blake3` diff across all mounted movies of two [`WorkspaceGraph`] snapshots.
pub fn diff_workspaces(old: &WorkspaceGraph, new: &WorkspaceGraph) -> SnapshotDiffReport {
    let mut old_all = rustc_hash::FxHashMap::default();
    for m in old.movies.values() {
        for (uri, fp) in &*m.entity_hashes {
            old_all.insert(uri.clone(), Arc::clone(fp));
        }
    }
    let mut new_all = rustc_hash::FxHashMap::default();
    for m in new.movies.values() {
        for (uri, fp) in &*m.entity_hashes {
            new_all.insert(uri.clone(), Arc::clone(fp));
        }
    }
    diff_fingerprint_maps(&old_all, &new_all)
}

fn diff_fingerprint_maps(
    old: &rustc_hash::FxHashMap<AfdecUri, Arc<EntityFingerprint>>,
    new: &rustc_hash::FxHashMap<AfdecUri, Arc<EntityFingerprint>>,
) -> SnapshotDiffReport {
    let mut unchanged_count = 0usize;
    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut modified = Vec::new();

    for (uri, new_fp) in new {
        match old.get(uri) {
            None => added.push(UriFingerprint {
                uri: uri.clone(),
                kind: new_fp.kind,
                content_hash: new_fp.content_hash.clone(),
            }),
            Some(old_fp)
                if Arc::ptr_eq(old_fp, new_fp) || old_fp.content_hash == new_fp.content_hash =>
            {
                unchanged_count += 1;
            }
            Some(old_fp) => modified.push(UriDiffSummary {
                uri: uri.clone(),
                kind: new_fp.kind,
                old_hash: old_fp.content_hash.clone(),
                new_hash: new_fp.content_hash.clone(),
            }),
        }
    }

    for (uri, old_fp) in old {
        if !new.contains_key(uri) {
            removed.push(UriFingerprint {
                uri: uri.clone(),
                kind: old_fp.kind,
                content_hash: old_fp.content_hash.clone(),
            });
        }
    }

    added.sort_by(|a, b| a.uri.cmp(&b.uri));
    removed.sort_by(|a, b| a.uri.cmp(&b.uri));
    modified.sort_by(|a, b| a.uri.cmp(&b.uri));

    SnapshotDiffReport {
        unchanged_count,
        added,
        removed,
        modified,
    }
}
