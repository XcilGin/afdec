//! $O(|\Delta|)$ semantic snapshot diffing exploiting `Arc::ptr_eq` across untouched movies.

use afdec_core::RevisionId;
use afdec_graph::{diff_movies, SnapshotDiffReport, WorkspaceGraph};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Semantic revision diff between two workspace snapshots (`base_revision -> target_revision`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SemanticDiff {
    pub base_revision: RevisionId,
    pub target_revision: RevisionId,
    pub touched_movies: Vec<String>,
    pub report: SnapshotDiffReport,
}

impl SemanticDiff {
    /// Returns `true` when zero entities were added, removed, or modified.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.report.is_identical()
    }
}

/// Computes an $O(|\Delta|)$ [`SemanticDiff`] between `base_ws` and `target_ws`.
///
/// Untouched movies sharing the exact same `Arc<MovieSnapshot>` pointer are skipped in $O(1)$
/// without iterating their `entity_hashes` maps!
pub fn compute_semantic_diff(
    base_revision: RevisionId,
    base_ws: &WorkspaceGraph,
    target_revision: RevisionId,
    target_ws: &WorkspaceGraph,
) -> SemanticDiff {
    let mut unchanged_count = 0usize;
    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut modified = Vec::new();
    let mut touched_movies = Vec::new();

    for (&mid, target_movie) in &target_ws.movies {
        match base_ws.movies.get(&mid) {
            Some(base_movie) if Arc::ptr_eq(base_movie, target_movie) => {
                unchanged_count += target_movie.entity_hashes.len();
            }
            Some(base_movie) => {
                let d = diff_movies(base_movie, target_movie);
                unchanged_count += d.unchanged_count;
                if !d.is_identical() {
                    touched_movies.push(target_movie.alias.clone());
                }
                added.extend(d.added);
                removed.extend(d.removed);
                modified.extend(d.modified);
            }
            None => {
                touched_movies.push(target_movie.alias.clone());
                for fp in target_movie.entity_hashes.values() {
                    added.push(afdec_graph::UriFingerprint {
                        uri: fp.uri.clone(),
                        kind: fp.kind,
                        content_hash: fp.content_hash.clone(),
                    });
                }
            }
        }
    }

    for (&mid, base_movie) in &base_ws.movies {
        if !target_ws.movies.contains_key(&mid) {
            touched_movies.push(base_movie.alias.clone());
            for fp in base_movie.entity_hashes.values() {
                removed.push(afdec_graph::UriFingerprint {
                    uri: fp.uri.clone(),
                    kind: fp.kind,
                    content_hash: fp.content_hash.clone(),
                });
            }
        }
    }

    touched_movies.sort();
    touched_movies.dedup();
    added.sort_by(|a, b| a.uri.cmp(&b.uri));
    removed.sort_by(|a, b| a.uri.cmp(&b.uri));
    modified.sort_by(|a, b| a.uri.cmp(&b.uri));

    SemanticDiff {
        base_revision,
        target_revision,
        touched_movies,
        report: SnapshotDiffReport {
            unchanged_count,
            added,
            removed,
            modified,
        },
    }
}
