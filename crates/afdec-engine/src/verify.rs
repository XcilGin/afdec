//! Unified multi-layer `VerifyPipeline`: enforces Layer 0 SWF container topology, Layer 1
//! `SymbolClass` & timeline depth invariants, Layer 2 AVM2 `avmplus` static verification,
//! and Layer 2 AVM1 cluster verification with cooperative cancellation (`docs/spec/05` §1.1).

use crate::cancel::CancellationToken;
use crate::error::EngineError;
use afdec_avm1::verify_cluster;
use afdec_avm2::{verify_abc, verify_method_body};
use afdec_core::{AbcId, AfdecUri, CharacterId, Diagnostic, MovieId, VerifyReport};
use afdec_graph::{MovieSnapshot, WorkspaceGraph};
use afdec_swf::verify_container;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::time::Instant;

/// Tracks the exact minimal set of dirty movies, AVM2 methods/ABCs, and AVM1 clusters modified
/// within a transaction so `VerifyPipeline::verify_incremental` runs in sub-millisecond time.
#[derive(Debug, Clone, Default)]
pub struct DirtyVerifySet {
    pub dirty_movies: FxHashSet<MovieId>,
    /// Movies whose SWF tag stream, `SymbolClass` bindings, or `TimelineModel`s were mutated
    /// and therefore require Layer 0 container + Layer 1 semantic invariant verification.
    pub dirty_containers: FxHashSet<MovieId>,
    /// Surgical AVM2 method edits `(movie_id, abc_id, method_idx)` (structure unchanged).
    pub dirty_as3_methods: FxHashSet<(MovieId, AbcId, u32)>,
    /// Structural AVM2 ABC edits `(movie_id, abc_id)` requiring full ABC trait + body verification.
    pub dirty_abc_structures: FxHashSet<(MovieId, AbcId)>,
    /// Dirty AVM1 cluster indices `(movie_id, cluster_idx)`.
    pub dirty_avm1_clusters: FxHashSet<(MovieId, usize)>,
    /// When `true`, forces full-workspace verification across all movies/ABCs/clusters.
    pub full_workspace: bool,
}

impl DirtyVerifySet {
    pub fn mark_movie(&mut self, mid: MovieId) {
        self.dirty_movies.insert(mid);
        self.dirty_containers.insert(mid);
    }

    pub fn mark_as3_method(&mut self, mid: MovieId, abc_id: AbcId, method_idx: u32) {
        self.dirty_movies.insert(mid);
        self.dirty_as3_methods.insert((mid, abc_id, method_idx));
    }

    pub fn mark_abc_structure(&mut self, mid: MovieId, abc_id: AbcId) {
        self.dirty_movies.insert(mid);
        self.dirty_containers.insert(mid);
        self.dirty_abc_structures.insert((mid, abc_id));
    }

    pub fn mark_avm1_cluster(&mut self, mid: MovieId, cluster_idx: usize) {
        self.dirty_movies.insert(mid);
        self.dirty_containers.insert(mid);
        self.dirty_avm1_clusters.insert((mid, cluster_idx));
    }

    pub fn mark_all_avm1_in_movie(&mut self, movie: &MovieSnapshot) {
        self.dirty_movies.insert(movie.movie_id);
        self.dirty_containers.insert(movie.movie_id);
        for cl_idx in 0..movie.avm1_clusters.len() {
            self.dirty_avm1_clusters.insert((movie.movie_id, cl_idx));
        }
    }

    pub fn is_empty(&self) -> bool {
        !self.full_workspace
            && self.dirty_movies.is_empty()
            && self.dirty_containers.is_empty()
            && self.dirty_as3_methods.is_empty()
            && self.dirty_abc_structures.is_empty()
            && self.dirty_avm1_clusters.is_empty()
    }

    pub fn merge_from(&mut self, other: &Self) {
        self.dirty_movies.extend(other.dirty_movies.iter().copied());
        self.dirty_containers
            .extend(other.dirty_containers.iter().copied());
        self.dirty_as3_methods
            .extend(other.dirty_as3_methods.iter().copied());
        self.dirty_abc_structures
            .extend(other.dirty_abc_structures.iter().copied());
        self.dirty_avm1_clusters
            .extend(other.dirty_avm1_clusters.iter().copied());
        self.full_workspace |= other.full_workspace;
    }
}

/// Unified Layer 0 + Layer 1 + Layer 2 static verification gate.
pub struct VerifyPipeline;

impl VerifyPipeline {
    /// Runs incremental static verification covering all dirty movies, AVM2 methods/ABCs,
    /// and AVM1 clusters recorded in `dirty`.
    pub fn verify_incremental(
        ws: &WorkspaceGraph,
        dirty: &DirtyVerifySet,
        cancel: Option<&CancellationToken>,
    ) -> Result<VerifyReport, EngineError> {
        if dirty.full_workspace {
            return Self::verify_full(ws, None, cancel);
        }
        let started = Instant::now();
        let mut combined = VerifyReport::from_diagnostics(0, 0, Vec::new());

        let mut target_movies: Vec<MovieId> = dirty.dirty_movies.iter().copied().collect();
        target_movies.sort_unstable();

        for mid in target_movies {
            check_cancel(cancel)?;
            let Some(movie) = ws.movies.get(&mid) else {
                continue;
            };

            // 1–2. Layer 0 SWF binary topology & Layer 1 SymbolClass + Timeline invariants
            // Only re-run when container tags, bindings, or timelines were mutated.
            if dirty.dirty_containers.contains(&mid) {
                combined.merge(verify_container(&movie.container, &movie.alias));
                verify_movie_semantic_invariants(ws, movie, &mut combined);
            }

            // 3. Layer 2 AVM2 static verification (full ABC for structural edits, surgical for method-only edits)
            for abc in &movie.abcs {
                check_cancel(cancel)?;
                if dirty.dirty_abc_structures.contains(&(mid, abc.abc_id)) {
                    let rep = verify_abc(abc, Some(ws.app_domains.as_ref()), &movie.alias);
                    combined.merge(rep);
                } else {
                    let mut checked_bodies = 0u32;
                    let mut body_diags = Vec::new();
                    for &(dm, da, method_idx) in &dirty.dirty_as3_methods {
                        if dm == mid && da == abc.abc_id {
                            if let Some((body_idx, _)) = abc.body_for_method(method_idx) {
                                let (diags, _) = verify_method_body(
                                    abc,
                                    body_idx,
                                    ws.app_domains.as_ref(),
                                    &movie.alias,
                                );
                                body_diags.extend(diags);
                                checked_bodies += 1;
                            }
                        }
                    }
                    if checked_bodies > 0 || !body_diags.is_empty() {
                        combined.merge(VerifyReport::from_diagnostics(
                            checked_bodies,
                            0,
                            body_diags,
                        ));
                    }
                }
            }

            // 4. Layer 2 AVM1 static cluster verification
            let mut cl_indices: Vec<usize> = dirty
                .dirty_avm1_clusters
                .iter()
                .filter_map(|&(dm, ci)| (dm == mid).then_some(ci))
                .collect();
            cl_indices.sort_unstable();
            for cl_idx in cl_indices {
                check_cancel(cancel)?;
                if let Some(cluster) = movie.avm1_clusters.get(cl_idx) {
                    let rep = verify_cluster(cluster, &movie.alias, false);
                    combined.merge(rep);
                }
            }
        }

        combined.duration_ms = started.elapsed().as_millis() as u64;
        Ok(combined)
    }

    /// Runs full static verification across the entire workspace (or a single `movie_filter` alias).
    pub fn verify_full(
        ws: &WorkspaceGraph,
        movie_filter: Option<&str>,
        cancel: Option<&CancellationToken>,
    ) -> Result<VerifyReport, EngineError> {
        let started = Instant::now();
        let mut combined = VerifyReport::from_diagnostics(0, 0, Vec::new());

        let target_ids: Vec<MovieId> = match movie_filter {
            Some(alias) => vec![ws.movie_id_by_alias(alias)?],
            None => ws.movie_order.clone(),
        };

        for mid in target_ids {
            check_cancel(cancel)?;
            let Some(movie) = ws.movies.get(&mid) else {
                continue;
            };

            combined.merge(verify_container(&movie.container, &movie.alias));
            verify_movie_semantic_invariants(ws, movie, &mut combined);

            let abc_reports: Result<Vec<VerifyReport>, EngineError> = movie
                .abcs
                .par_iter()
                .map(|abc| {
                    check_cancel(cancel)?;
                    Ok(verify_abc(abc, Some(ws.app_domains.as_ref()), &movie.alias))
                })
                .collect();
            for rep in abc_reports? {
                combined.merge(rep);
            }
            let cl_reports: Result<Vec<VerifyReport>, EngineError> = movie
                .avm1_clusters
                .par_iter()
                .map(|cluster| {
                    check_cancel(cancel)?;
                    Ok(verify_cluster(cluster, &movie.alias, false))
                })
                .collect();
            for rep in cl_reports? {
                combined.merge(rep);
            }
        }

        combined.duration_ms = started.elapsed().as_millis() as u64;
        Ok(combined)
    }

    /// Runs targeted static verification on a single [`AfdecUri`] (AS3 class/method, AS2 unit,
    /// or movie Stage/Symbol).
    pub fn verify_uri_target(
        ws: &WorkspaceGraph,
        target_uri: &AfdecUri,
        cancel: Option<&CancellationToken>,
    ) -> Result<VerifyReport, EngineError> {
        check_cancel(cancel)?;
        let started = Instant::now();
        let movie = ws.movie_by_alias(&target_uri.movie)?;
        let mut combined = VerifyReport::from_diagnostics(0, 0, Vec::new());

        match &target_uri.entity {
            afdec_core::EntityTarget::As3 { class_name, member } => {
                if let Some(anchor) = member.as_deref() {
                    let (abc_idx, _, method_idx) = movie
                        .resolve_as3_method(class_name, Some(anchor))
                        .ok_or_else(|| EngineError::UriNotFound {
                            uri: target_uri.to_string(),
                            suggestions: Vec::new(),
                        })?;
                    let abc = &movie.abcs[abc_idx];
                    if let Some((body_idx, _)) = abc.body_for_method(method_idx) {
                        let (diags, _) = verify_method_body(
                            abc,
                            body_idx,
                            ws.app_domains.as_ref(),
                            &movie.alias,
                        );
                        combined.merge(VerifyReport::from_diagnostics(1, 0, diags));
                    }
                } else {
                    let (abc_idx, _) = movie.find_as3_class(class_name).ok_or_else(|| {
                        EngineError::UriNotFound {
                            uri: target_uri.to_string(),
                            suggestions: Vec::new(),
                        }
                    })?;
                    combined.merge(verify_abc(
                        &movie.abcs[abc_idx],
                        Some(ws.app_domains.as_ref()),
                        &movie.alias,
                    ));
                }
            }
            afdec_core::EntityTarget::As2(target) => {
                let &uid = movie.as2_target_to_unit.get(target).ok_or_else(|| {
                    EngineError::UriNotFound {
                        uri: target_uri.to_string(),
                        suggestions: Vec::new(),
                    }
                })?;
                let cl_idx = movie.as2_units[uid.0 as usize].cluster_idx;
                if let Some(cl) = movie.avm1_clusters.get(cl_idx) {
                    combined.merge(verify_cluster(cl, &movie.alias, false));
                }
            }
            _ => {
                combined.merge(verify_container(&movie.container, &movie.alias));
                verify_movie_semantic_invariants(ws, movie, &mut combined);
            }
        }

        combined.duration_ms = started.elapsed().as_millis() as u64;
        Ok(combined)
    }
}

fn check_cancel(cancel: Option<&CancellationToken>) -> Result<(), EngineError> {
    if let Some(tok) = cancel {
        tok.check()?;
    }
    Ok(())
}

fn verify_movie_semantic_invariants(
    ws: &WorkspaceGraph,
    movie: &MovieSnapshot,
    report: &mut VerifyReport,
) {
    let mut diags = Vec::new();
    let mut checked = 0u32;

    // 1. SymbolClass target symbol + AS3 class existence check
    for (&cid, class_qname) in &movie.as3_symbol_bindings {
        checked += 1;
        let uri = if cid.is_stage() {
            AfdecUri::stage(&movie.alias)
        } else {
            AfdecUri::symbol_id(&movie.alias, cid)
        };
        if !cid.is_stage() && !movie.symbols.contains_key(&cid) {
            diags.push(
                Diagnostic::error(
                    "SWF_DANGLING_SYMBOL_CLASS",
                    uri.clone(),
                    format!(
                        "SymbolClass binds CharacterId({}) -> `{class_qname}`, but symbol {} is not defined",
                        cid.0, cid.0
                    ),
                )
                .with_fix_hint("Define the target symbol or remove the dangling SymbolClass binding."),
            );
        }
        if let Some(insp) = afdec_avm2::inspect_class_binding(
            &movie.abcs,
            class_qname,
            Some(ws.app_domains.as_ref()),
        ) {
            if insp.is_interface {
                diags.push(
                    Diagnostic::error(
                        if cid.is_stage() {
                            "SWF_INVALID_DOCUMENT_CLASS"
                        } else {
                            "SWF_INVALID_SYMBOL_CLASS"
                        },
                        uri,
                        format!(
                            "SymbolClass binds CharacterId({}) -> `{class_qname}`, which is an interface and cannot be instantiated",
                            cid.0
                        ),
                    )
                    .with_fix_hint("Bind SymbolClass to a concrete AS3 class instead of an interface."),
                );
            } else if cid.is_stage() {
                if insp.ctor_min_args > 0 {
                    diags.push(
                        Diagnostic::error(
                            "SWF_INVALID_DOCUMENT_CLASS",
                            uri,
                            format!(
                                "Root SymbolClass(0) document class `{class_qname}` constructor requires {} argument(s), but Flash Player constructs the root instance with 0 arguments (Error #1063)",
                                insp.ctor_min_args
                            ),
                        )
                        .with_fix_hint(
                            "Give the root document class constructor 0 required parameters (or default values).",
                        ),
                    );
                } else if insp.chain_complete_to_object && !insp.inherits_sprite {
                    diags.push(
                        Diagnostic::error(
                            "SWF_INVALID_DOCUMENT_CLASS",
                            uri,
                            format!(
                                "Root SymbolClass(0) document class `{class_qname}` must inherit from `flash.display.Sprite` (or `MovieClip`) to link to the root stage (Flash Player Error #2023)"
                            ),
                        )
                        .with_fix_hint(
                            "Change the root document class to extend `flash.display.Sprite` or `flash.display.MovieClip`.",
                        ),
                    );
                }
            }
        } else {
            diags.push(
                Diagnostic::error(
                    "SWF_DANGLING_SYMBOL_CLASS",
                    uri,
                    format!(
                        "SymbolClass binds CharacterId({}) -> `{class_qname}`, but AS3 class `{class_qname}` does not exist in ApplicationDomain",
                        cid.0
                    ),
                )
                .with_fix_hint(format!(
                    "Define AS3 class `{class_qname}` before binding it via SymbolClass."
                )),
            );
        }
    }

    // 2. Timeline single-frame depth non-overlap & frame-range invariants
    for (&owner_cid, tl) in &*movie.timelines {
        checked += 1;
        if let Err(err) = tl.validate() {
            let uri = if owner_cid == CharacterId::STAGE {
                AfdecUri::stage(&movie.alias)
            } else {
                AfdecUri::symbol_id(&movie.alias, owner_cid)
            };
            diags.push(
                Diagnostic::error("SWF_TIMELINE_INVARIANT", uri, err.to_string())
                    .with_fix_hint("Ensure no two tracks occupy the same depth on overlapping frames."),
            );
        }
    }

    if checked > 0 || !diags.is_empty() {
        report.merge(VerifyReport::from_diagnostics(checked, 0, diags));
    }
}
