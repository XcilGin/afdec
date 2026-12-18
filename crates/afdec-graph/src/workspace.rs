//! Single-file & multi-SWF recursive workspace (`WorkspaceGraph`), normalized external URL
//! resolution, cross-SWF `ImportAssets`/`ImportAssets2` linking, parallel SWF mounting,
//! timeline mutation, Xref queries, and `WorkspaceOverview` generation (`docs/spec/02` §5).

use crate::domain::{ApplicationDomainIndex, DomainUpdateDelta};
use crate::error::GraphError;
use crate::movie::MovieSnapshot;
use crate::overview::{MovieOverview, MultiFileLinkSummary, ProtectionSignal, WorkspaceOverview};
use crate::symbol::{build_symbol_card, ResolvedExternalSymbol, SymbolCard};
use crate::timeline::{TimelineLifter, TimelineLowerer, TimelineModel};
use crate::xref::{
    find_movie_fallback_cpool, index_new_movie_xrefs, norm_lookup_key, normalize_url_key,
    refresh_selected_movie_owners, XrefDepKey, XrefEdgeKind, XrefExtractContext, XrefGraph,
    XrefNodeId, XrefQuery, XrefQueryResult,
};
use afdec_avm1::string::Avm1String;
use afdec_avm2::{AbcFileSnapshot, TraitData};
use afdec_core::{
    AfdecUri, As2Target, As2UnitId, CharacterId, EntityTarget, MethodId, MovieId, SymbolUri,
    WorkspaceId,
};
use afdec_swf::{emit_swf, verify_container, EmitOptions};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Options controlling [`WorkspaceGraph::open_file`] and [`WorkspaceGraph::open_dir`].
#[derive(Debug, Clone)]
pub struct WorkspaceOpenOptions {
    /// Maximum directory recursion depth (default `8`, per `docs/spec/02` §5).
    pub max_depth: u8,
    /// Optional explicit movie alias for single-file mounts.
    pub alias: Option<String>,
    /// Optional cooperative cancellation flag polled during directory walks and parallel indexing.
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

impl Default for WorkspaceOpenOptions {
    fn default() -> Self {
        Self {
            max_depth: 8,
            alias: None,
            cancel_flag: None,
        }
    }
}

/// Non-SWF companion resource discovered alongside mounted SWFs (`.xml`, `.json`, `.txt`, `.csv`, `.ini`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SidecarFileRef {
    pub rel_path: String,
    pub size_bytes: u64,
    pub extension: String,
}

/// Result of resolving an external resource or SWF URL against a [`WorkspaceGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExternalUrlResolution {
    /// Unambiguously resolved to a mounted SWF movie.
    Resolved(MovieId),
    /// Resolved to a mounted sidecar data file (`.xml`, `.json`, `.txt`, etc.).
    Sidecar(String),
    /// Bare filename matched multiple distinct mounted SWFs across subdirectories.
    Ambiguous(Vec<MovieId>),
    /// Could not be matched to any mounted SWF or sidecar file (e.g. remote URL or missing file).
    Unresolved(String),
}

/// Multi-SWF unified semantic workspace holding all mounted [`MovieSnapshot`]s,
/// cross-SWF `ImportAssets` bindings, global [`XrefGraph`], and [`ApplicationDomainIndex`].
#[derive(Debug, Clone)]
pub struct WorkspaceGraph {
    pub workspace_id: WorkspaceId,
    pub root_path: Option<PathBuf>,
    pub movies: FxHashMap<MovieId, Arc<MovieSnapshot>>,
    pub movie_order: Vec<MovieId>,
    pub alias_to_movie: FxHashMap<String, MovieId>,
    /// Lowercased normalized relative paths and unique bare filenames -> `MovieId`.
    pub path_aliases: FxHashMap<String, MovieId>,
    /// Lowercased bare filenames shared by 2+ movies across subdirectories.
    pub ambiguous_bare_names: FxHashMap<String, Vec<MovieId>>,
    /// Resolved cross-SWF `ImportAssets`/`ImportAssets2` bindings.
    pub resolved_imports: FxHashMap<(MovieId, CharacterId), ResolvedExternalSymbol>,
    pub xref: Arc<XrefGraph>,
    pub app_domains: Arc<ApplicationDomainIndex>,
    pub sidecar_files: Vec<SidecarFileRef>,
    sidecar_path_map: FxHashMap<String, String>,
}

impl WorkspaceGraph {
    /// Mounts a single SWF file from disk (read-only).
    pub fn open_file(
        path: impl AsRef<Path>,
        opts: WorkspaceOpenOptions,
    ) -> Result<Self, GraphError> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|e| GraphError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("main.swf")
            .to_owned();
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("main");
        let alias = match opts.alias {
            Some(a) => {
                validate_alias(&a)?;
                a
            }
            None => sanitize_movie_alias(stem, 0),
        };
        let snap = MovieSnapshot::from_swf_bytes(MovieId(0), alias, Some(file_name), &bytes)?;
        let mut ws = Self::assemble(
            Some(path.to_path_buf()),
            vec![snap],
            Vec::new(),
        );
        ws.workspace_id = WorkspaceId(0);
        Ok(ws)
    }

    /// Mounts a single in-memory SWF buffer under `alias` (e.g. `"main"`).
    pub fn from_swf_bytes(alias: impl Into<String>, bytes: &[u8]) -> Result<Self, GraphError> {
        let alias = alias.into();
        validate_alias(&alias)?;
        let rel = format!("{alias}.swf");
        let snap = MovieSnapshot::from_swf_bytes(MovieId(0), alias, Some(rel), bytes)?;
        Ok(Self::assemble(None, vec![snap], Vec::new()))
    }

    /// Assembles a [`WorkspaceGraph`] directly from pre-built [`MovieSnapshot`]s (e.g. from `MovieBuilder`).
    pub fn from_movies(
        workspace_id: WorkspaceId,
        root_path: Option<PathBuf>,
        movies: Vec<MovieSnapshot>,
    ) -> Self {
        Self::assemble_with_id(workspace_id, root_path, movies, Vec::new())
    }

    pub(crate) fn assemble_with_id(
        workspace_id: WorkspaceId,
        root_path: Option<PathBuf>,
        snapshots: Vec<MovieSnapshot>,
        sidecar_files: Vec<SidecarFileRef>,
    ) -> Self {
        let mut ws = Self::assemble(root_path, snapshots, sidecar_files);
        ws.workspace_id = workspace_id;
        ws
    }

    /// Mounts multiple named in-memory SWF buffers (`(rel_path, bytes)`) as a multi-SWF workspace.
    pub fn from_named_swf_bytes<'a>(
        files: impl IntoIterator<Item = (&'a str, &'a [u8])>,
    ) -> Result<Self, GraphError> {
        let mut collected: Vec<(String, &'a [u8])> = files
            .into_iter()
            .map(|(p, b)| (normalize_url_key(p), b))
            .collect();
        collected.sort_by(|a, b| a.0.cmp(&b.0));

        let mut used_aliases = BTreeSet::new();
        let mut snaps = Vec::with_capacity(collected.len());
        for (idx, (rel_path, bytes)) in collected.into_iter().enumerate() {
            let alias = allocate_unique_alias(&rel_path, idx, &mut used_aliases);
            let snap = MovieSnapshot::from_swf_bytes(
                MovieId(idx as u32),
                alias,
                Some(rel_path),
                bytes,
            )?;
            snaps.push(snap);
        }
        Ok(Self::assemble(None, snaps, Vec::new()))
    }

    /// Recursively mounts all `.swf` files (up to `opts.max_depth`, default 8) and indexes sidecar
    /// `.xml`/`.json`/`.txt`/`.csv`/`.ini` files in `dir` strictly read-only, parsing SWFs in parallel.
    pub fn open_dir(
        dir: impl AsRef<Path>,
        opts: WorkspaceOpenOptions,
    ) -> Result<Self, GraphError> {
        let root = dir.as_ref();
        if !root.is_dir() {
            return Err(GraphError::Io {
                path: root.display().to_string(),
                detail: "path is not a directory".to_owned(),
            });
        }

        let cancel_ref = opts.cancel_flag.as_deref();
        check_cancel_flag(cancel_ref)?;
        let mut swf_paths: Vec<(String, PathBuf)> = Vec::new();
        let mut sidecars: Vec<SidecarFileRef> = Vec::new();
        walk_dir_recursive(
            root,
            root,
            0,
            opts.max_depth,
            cancel_ref,
            &mut swf_paths,
            &mut sidecars,
        )?;
        check_cancel_flag(cancel_ref)?;

        swf_paths.sort_by(|a, b| a.0.cmp(&b.0));
        sidecars.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

        let mut used_aliases = BTreeSet::new();
        let jobs: Vec<(MovieId, String, String, PathBuf)> = swf_paths
            .into_iter()
            .enumerate()
            .map(|(idx, (rel, abs))| {
                let alias = allocate_unique_alias(&rel, idx, &mut used_aliases);
                (MovieId(idx as u32), alias, rel, abs)
            })
            .collect();

        // Parse SWF files in parallel using rayon while polling cooperative cancellation
        let snapshots = parse_movies_parallel(&jobs, cancel_ref)?;
        check_cancel_flag(cancel_ref)?;
        Ok(Self::assemble(Some(root.to_path_buf()), snapshots, sidecars))
    }

    fn assemble(
        root_path: Option<PathBuf>,
        snapshots: Vec<MovieSnapshot>,
        sidecar_files: Vec<SidecarFileRef>,
    ) -> Self {
        let mut movies: FxHashMap<MovieId, Arc<MovieSnapshot>> = FxHashMap::default();
        let mut movie_order: Vec<MovieId> = Vec::with_capacity(snapshots.len());
        let mut alias_to_movie: FxHashMap<String, MovieId> = FxHashMap::default();
        let mut path_aliases: FxHashMap<String, MovieId> = FxHashMap::default();
        let mut bare_buckets: FxHashMap<String, Vec<MovieId>> = FxHashMap::default();

        for snap in snapshots {
            let mid = snap.movie_id;
            movie_order.push(mid);
            alias_to_movie.insert(snap.alias.clone(), mid);

            if let Some(ref rel) = snap.rel_path {
                let norm = normalize_url_key(rel).to_ascii_lowercase();
                if !norm.is_empty() {
                    path_aliases.insert(norm.clone(), mid);
                    let bare = norm.rsplit('/').next().unwrap_or(&norm).to_owned();
                    bare_buckets.entry(bare).or_default().push(mid);
                }
            }
            // Also register `<alias>.swf` lowercased as a fallback if not colliding
            let alias_swf = format!("{}.swf", snap.alias.to_ascii_lowercase());
            path_aliases.entry(alias_swf).or_insert(mid);

            movies.insert(mid, Arc::new(snap));
        }

        let mut ambiguous_bare_names: FxHashMap<String, Vec<MovieId>> = FxHashMap::default();
        for (bare, mids) in bare_buckets {
            if mids.len() == 1 {
                path_aliases.entry(bare).or_insert(mids[0]);
            } else if mids.len() > 1 {
                ambiguous_bare_names.insert(bare, mids);
            }
        }

        let mut sidecar_path_map: FxHashMap<String, String> = FxHashMap::default();
        for sc in &sidecar_files {
            let norm = normalize_url_key(&sc.rel_path).to_ascii_lowercase();
            sidecar_path_map.insert(norm, sc.rel_path.clone());
        }

        let mut ws = Self {
            workspace_id: WorkspaceId(0),
            root_path,
            movies,
            movie_order,
            alias_to_movie,
            path_aliases,
            ambiguous_bare_names,
            resolved_imports: FxHashMap::default(),
            xref: Arc::new(XrefGraph::new()),
            app_domains: Arc::new(ApplicationDomainIndex::new()),
            sidecar_files,
            sidecar_path_map,
        };

        ws.rebuild_cross_swf_indices();
        ws
    }

    /// Rebuilds cross-SWF `ImportAssets` bindings, `ApplicationDomainIndex`, and global `XrefGraph`.
    pub fn rebuild_cross_swf_indices(&mut self) {
        // 1. Resolve cross-SWF ImportAssets / ImportAssets2
        let mut resolved_imports: FxHashMap<(MovieId, CharacterId), ResolvedExternalSymbol> =
            FxHashMap::default();

        for &mid in &self.movie_order {
            let Some(movie) = self.movies.get(&mid) else {
                continue;
            };
            for (&cid, (raw_url, export_name)) in &movie.imports {
                if let ExternalUrlResolution::Resolved(target_mid) =
                    self.resolve_external_url(Some(mid), raw_url)
                {
                    if let Some(target_movie) = self.movies.get(&target_mid) {
                        if let Some(target_cid) =
                            find_exported_symbol_in_movie(target_movie, export_name)
                        {
                            resolved_imports.insert(
                                (mid, cid),
                                ResolvedExternalSymbol {
                                    target_movie: target_mid,
                                    target_alias: target_movie.alias.clone(),
                                    target_char_id: target_cid,
                                    export_name: export_name.clone(),
                                },
                            );
                        }
                    }
                }
            }
        }
        self.resolved_imports = resolved_imports;

        // 2. Build ApplicationDomainIndex across all mounted movies
        let mut domain_idx = ApplicationDomainIndex::new();
        for &mid in &self.movie_order {
            if let Some(movie) = self.movies.get(&mid) {
                domain_idx.add_movie_abcs(mid, &movie.abcs);
            }
        }
        self.app_domains = Arc::new(domain_idx);

        // 3. Build global XrefGraph across all mounted movies
        let mut xref = XrefGraph::new();
        let resolve_url = |caller_mid: MovieId, raw: &str| -> Option<MovieId> {
            match self.resolve_external_url(Some(caller_mid), raw) {
                ExternalUrlResolution::Resolved(target) => Some(target),
                _ => None,
            }
        };
        let ctx = XrefExtractContext {
            app_domains: &self.app_domains,
            resolved_imports: &self.resolved_imports,
            resolve_url_to_movie: &resolve_url,
        };
        for &mid in &self.movie_order {
            if let Some(movie) = self.movies.get(&mid) {
                index_new_movie_xrefs(movie, &ctx, &mut xref);
            }
        }
        self.xref = Arc::new(xref);
    }

    /// Resolves a movie alias to its [`MovieId`].
    pub fn movie_id_by_alias(&self, alias: &str) -> Result<MovieId, GraphError> {
        self.alias_to_movie
            .get(alias)
            .copied()
            .ok_or_else(|| {
                let mut suggestions: Vec<String> = self
                    .alias_to_movie
                    .keys()
                    .filter(|k| {
                        k.to_ascii_lowercase()
                            .contains(&alias.to_ascii_lowercase())
                    })
                    .cloned()
                    .collect();
                suggestions.sort();
                suggestions.truncate(5);
                GraphError::UriNotFound {
                    uri: format!("swf://{alias}"),
                    suggestions,
                }
            })
    }

    /// Returns a reference to the [`MovieSnapshot`] for `alias`.
    pub fn movie_by_alias(&self, alias: &str) -> Result<&Arc<MovieSnapshot>, GraphError> {
        let mid = self.movie_id_by_alias(alias)?;
        self.movies.get(&mid).ok_or_else(|| GraphError::UriNotFound {
            uri: format!("swf://{alias}"),
            suggestions: Vec::new(),
        })
    }

    /// Normalizes and resolves an external URL (`ImportAssets`, `loadMovie`, `URLLoader`, etc.)
    /// against mounted SWF files and sidecar data files (`docs/spec/02` §5.1.1).
    pub fn resolve_external_url(
        &self,
        caller: Option<MovieId>,
        raw_url: &str,
    ) -> ExternalUrlResolution {
        let norm = normalize_url_key(raw_url);
        if norm.is_empty() {
            return ExternalUrlResolution::Unresolved(String::new());
        }
        if norm.starts_with("http://") || norm.starts_with("https://") {
            return ExternalUrlResolution::Unresolved(norm);
        }

        // 1. Caller-relative path resolution (handles `../UI.swf`, `./sub/a.swf`)
        if let Some(caller_mid) = caller {
            if let Some(caller_movie) = self.movies.get(&caller_mid) {
                if let Some(ref caller_rel) = caller_movie.rel_path {
                    let caller_norm = normalize_url_key(caller_rel);
                    if let Some((parent_dir, _)) = caller_norm.rsplit_once('/') {
                        let joined = normalize_url_key(&format!("{parent_dir}/{norm}"));
                        let joined_lower = joined.to_ascii_lowercase();
                        if let Some(&mid) = self.path_aliases.get(&joined_lower) {
                            return ExternalUrlResolution::Resolved(mid);
                        }
                        if let Some(sc) = self.sidecar_path_map.get(&joined_lower) {
                            return ExternalUrlResolution::Sidecar(sc.clone());
                        }
                    }
                }
            }
        }

        // 2. Workspace-root-relative exact match (case-insensitive)
        let norm_lower = norm.to_ascii_lowercase();
        if let Some(&mid) = self.path_aliases.get(&norm_lower) {
            return ExternalUrlResolution::Resolved(mid);
        }
        if let Some(sc) = self.sidecar_path_map.get(&norm_lower) {
            return ExternalUrlResolution::Sidecar(sc.clone());
        }

        // 3. Bare filename match (only when unambiguous; otherwise returns Ambiguous)
        let bare = norm_lower.rsplit('/').next().unwrap_or(&norm_lower);
        if !norm_lower.contains('/') {
            if let Some(cands) = self.ambiguous_bare_names.get(bare) {
                return ExternalUrlResolution::Ambiguous(cands.clone());
            }
        } else if let Some(&mid) = self.path_aliases.get(bare) {
            // If path had unmounted prefix (e.g. "assets/UI.swf" vs mounted "UI.swf")
            if !self.ambiguous_bare_names.contains_key(bare) {
                return ExternalUrlResolution::Resolved(mid);
            }
        }

        ExternalUrlResolution::Unresolved(norm)
    }

    /// Builds a unified [`SymbolCard`] for any [`SymbolUri`] (`stage`, `symbol/<id>`, `symbol/<export_or_class>`).
    pub fn symbol_card(&self, uri: &SymbolUri) -> Result<SymbolCard, GraphError> {
        let movie = self.movie_by_alias(&uri.movie)?;
        let char_id = movie.resolve_symbol_target(&uri.target)?;
        let fmt_node = |node: &XrefNodeId| self.format_xref_node(node);
        build_symbol_card(
            movie,
            char_id,
            &self.movies,
            &self.resolved_imports,
            &self.xref,
            &fmt_node,
        )
        .ok_or_else(|| GraphError::UriNotFound {
            uri: uri.to_string(),
            suggestions: Vec::new(),
        })
    }

    /// Returns the lifted [`TimelineModel`] for a `Stage` or `DefineSprite` [`SymbolUri`].
    pub fn timeline(&self, uri: &SymbolUri) -> Result<&TimelineModel, GraphError> {
        let movie = self.movie_by_alias(&uri.movie)?;
        let char_id = movie.resolve_symbol_target(&uri.target)?;
        movie.timelines.get(&char_id).ok_or_else(|| {
            GraphError::InvalidOperation(format!(
                "symbol `{uri}` (char_id={}) does not own a timeline",
                char_id.0
            ))
        })
    }

    /// Mutates a `Stage` or `DefineSprite` timeline atomically:
    /// runs `mutate_fn(&mut TimelineModel)`, lowers via [`TimelineLowerer`] if `dirty`,
    /// verifies the resulting SWF container, updates `MovieSnapshot` & `blake3` fingerprint,
    /// and hot-updates [`XrefGraph`] in `< 1 ms`.
    pub fn mutate_timeline<F>(
        &mut self,
        uri: &SymbolUri,
        mutate_fn: F,
    ) -> Result<TimelineModel, GraphError>
    where
        F: FnOnce(&mut TimelineModel) -> Result<(), GraphError>,
    {
        let mid = self.movie_id_by_alias(&uri.movie)?;
        let movie_arc = self
            .movies
            .get(&mid)
            .ok_or_else(|| GraphError::UriNotFound {
                uri: uri.to_string(),
                suggestions: Vec::new(),
            })?
            .clone();
        let char_id = movie_arc.resolve_symbol_target(&uri.target)?;
        let mut tl = movie_arc
            .timelines
            .get(&char_id)
            .cloned()
            .ok_or_else(|| {
                GraphError::InvalidOperation(format!(
                    "symbol `{uri}` (char_id={}) does not own a timeline",
                    char_id.0
                ))
            })?;

        mutate_fn(&mut tl)?;

        if !tl.dirty {
            return Ok(tl);
        }

        // Work on a CoW clone of the movie snapshot so any failure rolls back cleanly
        let mut working = (*movie_arc).clone();
        TimelineLowerer::lower_into_container(&mut working.container, &tl)?;
        working.ensure_define_before_use(char_id)?;

        let report = verify_container(&working.container, &working.alias);
        if !report.ok {
            return Err(GraphError::VerificationFailed { report });
        }

        // Re-lift clean TimelineModel from lowered tags so TagSlotIds & motion_segments stay exact
        let relifted = if char_id.is_stage() {
            TimelineLifter::lift_stage_with_codepage(
                &working.container,
                &working.alias,
                working.legacy_codepage,
            )
        } else {
            let sp = working.container.sprite(char_id).ok_or_else(|| {
                GraphError::TopologyViolation(format!(
                    "DefineSprite({}) vanished after timeline lowering",
                    char_id.0
                ))
            })?;
            TimelineLifter::lift_sprite_with_codepage(
                sp,
                &working.alias,
                working.container.header.version,
                working.legacy_codepage,
            )
        };
        Arc::make_mut(&mut working.timelines).insert(char_id, relifted.clone());
        working.refresh_symbol_hash(char_id);

        // Compute fine-grained dependency invalidations for changed child `instance_name`s
        // (including mid-track `name_override`s) or placed/removed `DefineEditText` symbols.
        let case_insensitive = working.container.header.version <= 6;
        let mut dep_keys: Vec<XrefDepKey> = Vec::new();
        let collect_tl_names = |tl: &TimelineModel| -> FxHashSet<(CharacterId, String)> {
            let mut set = FxHashSet::default();
            for tr in &tl.tracks {
                if tr.character_id.is_stage() {
                    continue;
                }
                if let Some(n) = tr.instance_name.as_deref().filter(|n| !n.is_empty()) {
                    set.insert((tr.character_id, norm_lookup_key(n, case_insensitive)));
                }
                for kf in &tr.keyframes {
                    if let Some(n) = kf.name_override.as_deref().filter(|n| !n.is_empty()) {
                        set.insert((tr.character_id, norm_lookup_key(n, case_insensitive)));
                    }
                }
            }
            set
        };
        let old_inst_pairs: FxHashSet<(CharacterId, String)> = movie_arc
            .timelines
            .get(&char_id)
            .map(collect_tl_names)
            .unwrap_or_default();
        let new_inst_pairs = collect_tl_names(&relifted);
        for (_, norm_name) in old_inst_pairs.symmetric_difference(&new_inst_pairs) {
            dep_keys.push(XrefDepKey::MovieInstanceName(mid, norm_name.clone()));
        }
        let old_labels_differ = movie_arc
            .timelines
            .get(&char_id)
            .is_none_or(|old_tl| old_tl.labels != relifted.labels);
        if old_labels_differ {
            dep_keys.push(XrefDepKey::MovieFrameLabel(mid, char_id));
        }

        if !working.edit_text_vars.is_empty() {
            let old_placed: FxHashSet<CharacterId> = movie_arc
                .timelines
                .get(&char_id)
                .map(|old_tl| old_tl.tracks.iter().map(|tr| tr.character_id).collect())
                .unwrap_or_default();
            let new_placed: FxHashSet<CharacterId> =
                relifted.tracks.iter().map(|tr| tr.character_id).collect();
            for (ecid, raw_var, leaf) in &working.edit_text_vars {
                if old_placed.contains(ecid) != new_placed.contains(ecid) {
                    dep_keys.push(XrefDepKey::MovieTextVar(
                        mid,
                        norm_lookup_key(raw_var, case_insensitive),
                    ));
                    dep_keys.push(XrefDepKey::MovieTextVar(
                        mid,
                        norm_lookup_key(leaf, case_insensitive),
                    ));
                }
            }
        }

        let updated_arc = Arc::new(working);
        self.movies.insert(mid, updated_arc);
        self.refresh_dependent_xref_owners(
            &dep_keys,
            &[XrefNodeId::Symbol(mid, char_id)],
            &[],
        );

        Ok(relifted)
    }

    /// Returns the movie-wide fallback AVM1 `ConstantPool` for `movie` (used to detect whether an
    /// AVM1 edit shifted fallback constant indices).
    pub fn movie_fallback_cpool(movie: &MovieSnapshot) -> Vec<Avm1String> {
        find_movie_fallback_cpool(movie)
    }

    /// Selectively refreshes ONLY [`XrefGraph`] owners explicitly listed in `explicit_owners` or
    /// subscribed to any fine-grained key in `dep_keys`, while removing `removed_owners`, without
    /// scanning untouched entities or untouched SWFs.
    pub fn refresh_dependent_xref_owners(
        &mut self,
        dep_keys: &[XrefDepKey],
        explicit_owners: &[XrefNodeId],
        removed_owners: &[XrefNodeId],
    ) -> usize {
        if dep_keys.is_empty() && explicit_owners.is_empty() && removed_owners.is_empty() {
            return 0;
        }
        let mut xref = (*self.xref).clone();
        let removed_set: BTreeSet<XrefNodeId> = removed_owners.iter().cloned().collect();
        for ro in &removed_set {
            xref.remove_owner(ro);
        }

        let mut by_movie: BTreeMap<MovieId, BTreeSet<XrefNodeId>> = BTreeMap::new();
        let mut enqueue = |owner: XrefNodeId| {
            if removed_set.contains(&owner) {
                return;
            }
            if let Some(mid) = edge_node_movie_id(&owner) {
                by_movie.entry(mid).or_default().insert(owner);
            }
        };

        for eo in explicit_owners {
            enqueue(eo.clone());
        }
        for key in dep_keys {
            for dep_owner in xref.dependent_owners(key) {
                enqueue(dep_owner);
            }
        }

        let mut refreshed_count = 0usize;
        if !by_movie.is_empty() {
            let resolve_url = |caller_mid: MovieId, raw: &str| -> Option<MovieId> {
                match self.resolve_external_url(Some(caller_mid), raw) {
                    ExternalUrlResolution::Resolved(target) => Some(target),
                    _ => None,
                }
            };
            let ctx = XrefExtractContext {
                app_domains: &self.app_domains,
                resolved_imports: &self.resolved_imports,
                resolve_url_to_movie: &resolve_url,
            };
            for (mid, owners_set) in by_movie {
                if let Some(movie) = self.movies.get(&mid) {
                    let owners_vec: Vec<XrefNodeId> = owners_set.into_iter().collect();
                    refreshed_count += owners_vec.len();
                    refresh_selected_movie_owners(movie, &owners_vec, &ctx, &mut xref);
                } else {
                    for o in owners_set {
                        xref.remove_owner(&o);
                    }
                }
            }
        }

        self.xref = Arc::new(xref);
        refreshed_count + removed_set.len()
    }

    /// Incrementally updates `self.resolved_imports` across all mounted movies for any
    /// `ImportAssets`/`ImportAssets2` entries targeting `target_mid` whose linkage matches
    /// `changed_names`, returning the affected importing `Symbol` and `Movie` owners.
    pub(crate) fn update_resolved_imports_for_names(
        &mut self,
        target_mid: MovieId,
        changed_names: &[String],
    ) -> Vec<XrefNodeId> {
        if changed_names.is_empty() {
            return Vec::new();
        }
        let lower_names: FxHashSet<String> = changed_names
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .collect();
        if lower_names.is_empty() {
            return Vec::new();
        }

        let mut dirty_owners = Vec::new();
        let target_movie_opt = self.movies.get(&target_mid).cloned();

        for &imp_mid in &self.movie_order {
            let Some(imp_movie) = self.movies.get(&imp_mid).cloned() else {
                continue;
            };
            let mut movie_touched = false;
            for (&imp_cid, (raw_url, exp_name)) in &imp_movie.imports {
                if !lower_names.contains(&exp_name.to_ascii_lowercase()) {
                    continue;
                }
                if self.resolve_external_url(Some(imp_mid), raw_url)
                    != ExternalUrlResolution::Resolved(target_mid)
                {
                    continue;
                }
                let resolved_new = target_movie_opt.as_ref().and_then(|tm| {
                    find_exported_symbol_in_movie(tm, exp_name).map(|target_cid| {
                        ResolvedExternalSymbol {
                            target_movie: target_mid,
                            target_alias: tm.alias.clone(),
                            target_char_id: target_cid,
                            export_name: exp_name.clone(),
                        }
                    })
                });
                match resolved_new {
                    Some(entry) => {
                        self.resolved_imports.insert((imp_mid, imp_cid), entry);
                    }
                    None => {
                        self.resolved_imports.remove(&(imp_mid, imp_cid));
                    }
                }
                dirty_owners.push(XrefNodeId::Symbol(imp_mid, imp_cid));
                movie_touched = true;
            }
            if movie_touched {
                dirty_owners.push(XrefNodeId::Movie(imp_mid));
            }
        }

        dirty_owners
    }

    /// Fine-grained incremental sync after creating or configuring a symbol's `SymbolClass`
    /// and/or `ExportAssets` bindings (`CreateSprite`, `BindClass`, `SetExportName`).
    pub fn sync_after_symbol_configured(
        &mut self,
        mid: MovieId,
        cid: CharacterId,
        changed_class_bindings: &[String],
        changed_export_names: &[String],
    ) -> usize {
        let mut linkage_names =
            Vec::with_capacity(changed_class_bindings.len() + changed_export_names.len());
        linkage_names.extend(changed_class_bindings.iter().cloned());
        linkage_names.extend(changed_export_names.iter().cloned());

        let mut explicit = self.update_resolved_imports_for_names(mid, &linkage_names);
        explicit.push(XrefNodeId::Symbol(mid, cid));

        let mut dep_keys = Vec::new();
        for cls in changed_class_bindings {
            if !cls.is_empty() {
                dep_keys.push(XrefDepKey::MovieSymbolBinding(mid, cls.clone()));
                dep_keys.push(XrefDepKey::MovieExportName(mid, cls.to_ascii_lowercase()));
            }
        }
        for exp in changed_export_names {
            if !exp.is_empty() {
                dep_keys.push(XrefDepKey::MovieExportName(mid, exp.to_ascii_lowercase()));
            }
        }

        self.refresh_dependent_xref_owners(&dep_keys, &explicit, &[])
    }

    /// Fine-grained incremental sync after deleting `cid` from `mid`.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_after_symbol_deleted(
        &mut self,
        mid: MovieId,
        cid: CharacterId,
        old_as3_class: Option<&str>,
        old_exports: &[String],
        old_edit_vars: &[(String, String)],
        avm1_reindexed: bool,
        prev_as2_count: usize,
        prev_fallback_cpool: &[Avm1String],
    ) -> usize {
        let mut linkage_names: Vec<String> = old_exports.to_vec();
        if let Some(cls) = old_as3_class {
            linkage_names.push(cls.to_owned());
        }
        let mut explicit = self.update_resolved_imports_for_names(mid, &linkage_names);
        let mut removed = vec![XrefNodeId::Symbol(mid, cid)];
        let mut dep_keys = Vec::new();

        if let Some(cls) = old_as3_class {
            if !cls.is_empty() {
                dep_keys.push(XrefDepKey::MovieSymbolBinding(mid, cls.to_owned()));
                dep_keys.push(XrefDepKey::MovieExportName(mid, cls.to_ascii_lowercase()));
            }
        }
        for exp in old_exports {
            if !exp.is_empty() {
                dep_keys.push(XrefDepKey::MovieExportName(mid, exp.to_ascii_lowercase()));
            }
        }

        let case_insensitive = self
            .movies
            .get(&mid)
            .is_some_and(|m| m.container.header.version <= 6);
        for (raw_var, leaf) in old_edit_vars {
            if !raw_var.is_empty() {
                dep_keys.push(XrefDepKey::MovieTextVar(
                    mid,
                    norm_lookup_key(raw_var, case_insensitive),
                ));
            }
            if !leaf.is_empty() {
                dep_keys.push(XrefDepKey::MovieTextVar(
                    mid,
                    norm_lookup_key(leaf, case_insensitive),
                ));
            }
        }

        if avm1_reindexed {
            if let Some(movie) = self.movies.get(&mid) {
                if find_movie_fallback_cpool(movie) != prev_fallback_cpool {
                    dep_keys.push(XrefDepKey::MovieFallbackCpool(mid));
                }
                let new_len = movie.as2_units.len();
                for u in 0..new_len {
                    explicit.push(XrefNodeId::As2Unit(mid, As2UnitId(u as u32)));
                }
                for u in new_len..prev_as2_count {
                    removed.push(XrefNodeId::As2Unit(mid, As2UnitId(u as u32)));
                }
                for target in movie.as2_target_to_unit.keys() {
                    let owner_sym = as2_target_owner_symbol_id(target);
                    if owner_sym != cid {
                        explicit.push(XrefNodeId::Symbol(mid, owner_sym));
                    }
                }
            }
        }

        self.refresh_dependent_xref_owners(&dep_keys, &explicit, &removed)
    }

    /// Fine-grained incremental sync after editing a single AVM2 method (`method_idx` on `class_idx`).
    pub fn sync_after_as3_method_edit(
        &mut self,
        mid: MovieId,
        abc_idx: usize,
        class_idx: usize,
        method_idx: u32,
        signature_changed: bool,
    ) -> usize {
        let Some(movie) = self.movies.get(&mid).cloned() else {
            return 0;
        };
        let Some(abc) = movie.abcs.get(abc_idx) else {
            return 0;
        };
        let abc_id = abc.abc_id;
        let mut dep_keys = Vec::new();
        if signature_changed {
            let delta =
                Arc::make_mut(&mut self.app_domains).update_single_class(mid, abc, class_idx);
            extend_dep_keys_from_domain_delta(&mut dep_keys, &delta);
        }
        self.refresh_dependent_xref_owners(
            &dep_keys,
            &[XrefNodeId::As3Method(mid, abc_id, MethodId(method_idx))],
            &[],
        )
    }

    /// Fine-grained incremental sync after editing one or more AVM2 classes / traits / ABC structures.
    pub fn sync_after_as3_class_or_abc_edit(
        &mut self,
        mid: MovieId,
        abc_idx: usize,
        touched_classes: &[usize],
        extra_touched_methods: &[u32],
        prev_abc: Option<&AbcFileSnapshot>,
    ) -> usize {
        let Some(movie) = self.movies.get(&mid).cloned() else {
            return 0;
        };
        let Some(new_abc) = movie.abcs.get(abc_idx) else {
            return 0;
        };
        let abc_id = new_abc.abc_id;

        let can_single_class = prev_abc.is_some_and(|p| {
            touched_classes.len() == 1
                && p.instances.len() == new_abc.instances.len()
                && p.classes.len() == new_abc.classes.len()
                && p.scripts == new_abc.scripts
        });
        let delta = if can_single_class {
            Arc::make_mut(&mut self.app_domains).update_single_class(
                mid,
                new_abc,
                touched_classes[0],
            )
        } else {
            let order = self.movie_order.clone();
            Arc::make_mut(&mut self.app_domains).update_movie_abc(mid, new_abc, Some(&order))
        };

        let mut dep_keys = Vec::new();
        extend_dep_keys_from_domain_delta(&mut dep_keys, &delta);

        let mut method_set: FxHashSet<u32> = extra_touched_methods.iter().copied().collect();
        for &cidx in touched_classes {
            collect_abc_class_methods(new_abc, cidx, &mut method_set);
            if let Some(pabc) = prev_abc {
                collect_abc_class_methods(pabc, cidx, &mut method_set);
            }
        }
        let prev_body_count = prev_abc.map_or(0, |p| p.bodies.len());
        if new_abc.bodies.len() > prev_body_count {
            for b in &new_abc.bodies[prev_body_count..] {
                method_set.insert(b.method_idx);
            }
        }

        let mut explicit_owners: Vec<XrefNodeId> =
            Vec::with_capacity(method_set.len() + touched_classes.len() + 2);
        let mut removed_owners: Vec<XrefNodeId> = Vec::new();
        if can_single_class {
            for &cidx in touched_classes {
                explicit_owners.push(XrefNodeId::As3Class(
                    mid,
                    abc_id,
                    afdec_core::ClassIdx(cidx as u32),
                ));
            }
        } else {
            for cidx in 0..new_abc.instances.len() {
                explicit_owners.push(XrefNodeId::As3Class(
                    mid,
                    abc_id,
                    afdec_core::ClassIdx(cidx as u32),
                ));
            }
            let prev_inst_len = prev_abc.map_or(0, |p| p.instances.len());
            if prev_inst_len > new_abc.instances.len() {
                for cidx in new_abc.instances.len()..prev_inst_len {
                    removed_owners.push(XrefNodeId::As3Class(
                        mid,
                        abc_id,
                        afdec_core::ClassIdx(cidx as u32),
                    ));
                }
            }
        }
        for &m in &method_set {
            let node = XrefNodeId::As3Method(mid, abc_id, MethodId(m));
            // Also refresh any direct incoming AS3 callers (e.g. CallStatic or displaced wrapper IDs)
            for inc in self.xref.incoming(&node) {
                if matches!(inc.from, XrefNodeId::As3Method(..)) {
                    explicit_owners.push(inc.from.clone());
                }
            }
            explicit_owners.push(node);
        }

        self.refresh_dependent_xref_owners(&dep_keys, &explicit_owners, &removed_owners)
    }

    /// Fine-grained incremental sync after an AVM1 script edit or frame-script/handler synthesis.
    pub fn sync_after_avm1_edit(
        &mut self,
        mid: MovieId,
        target: Option<&As2Target>,
        prev_fallback_cpool: &[Avm1String],
        structure_reindexed: bool,
        prev_as2_count: usize,
        touched_owner: Option<CharacterId>,
    ) -> usize {
        let Some(movie) = self.movies.get(&mid).cloned() else {
            return 0;
        };
        let mut dep_keys = Vec::new();
        if find_movie_fallback_cpool(&movie) != prev_fallback_cpool {
            dep_keys.push(XrefDepKey::MovieFallbackCpool(mid));
        }

        let mut explicit = Vec::new();
        let mut removed = Vec::new();

        if structure_reindexed {
            if let Some(owner) = touched_owner {
                explicit.push(XrefNodeId::Symbol(mid, owner));
            }
            let new_len = movie.as2_units.len();
            for u in 0..new_len {
                explicit.push(XrefNodeId::As2Unit(mid, As2UnitId(u as u32)));
            }
            for u in new_len..prev_as2_count {
                removed.push(XrefNodeId::As2Unit(mid, As2UnitId(u as u32)));
            }
            for t in movie.as2_target_to_unit.keys() {
                explicit.push(XrefNodeId::Symbol(mid, as2_target_owner_symbol_id(t)));
            }
        } else if let Some(tgt) = target {
            if let Some(&uid) = movie.as2_target_to_unit.get(tgt) {
                explicit.push(XrefNodeId::As2Unit(mid, uid));
            }
        }

        self.refresh_dependent_xref_owners(&dep_keys, &explicit, &removed)
    }

    /// Resolves any [`AfdecUri`] to its corresponding [`XrefNodeId`] for querying [`XrefGraph`].
    pub fn resolve_uri_to_xref_node(&self, uri: &AfdecUri) -> Result<XrefNodeId, GraphError> {
        let mid = self.movie_id_by_alias(&uri.movie)?;
        let movie = self.movies.get(&mid).ok_or_else(|| GraphError::UriNotFound {
            uri: uri.to_string(),
            suggestions: Vec::new(),
        })?;

        match &uri.entity {
            EntityTarget::Stage => Ok(XrefNodeId::Symbol(mid, CharacterId::STAGE)),
            EntityTarget::Symbol(sel) => {
                let cid = movie.resolve_symbol_target(&afdec_core::SymbolTarget::Symbol(sel.clone()))?;
                Ok(XrefNodeId::Symbol(mid, cid))
            }
            EntityTarget::Binary(cid) | EntityTarget::Asset { id: cid, .. } => {
                if movie.symbols.contains_key(cid) {
                    Ok(XrefNodeId::Symbol(mid, *cid))
                } else {
                    Err(GraphError::UriNotFound {
                        uri: uri.to_string(),
                        suggestions: Vec::new(),
                    })
                }
            }
            EntityTarget::As3 { class_name, member } => {
                if let Some((abc_idx, _cidx, midx)) =
                    movie.resolve_as3_method(class_name, member.as_deref())
                {
                    if member.is_some() || movie.find_as3_class(class_name).is_none() {
                        return Ok(XrefNodeId::As3Method(
                            mid,
                            movie.abcs[abc_idx].abc_id,
                            afdec_core::MethodId(midx),
                        ));
                    }
                }
                if let Some(anchor) = member.as_deref() {
                    // Could be a slot/const member
                    if let Some((abc_idx, cidx)) = movie.find_as3_class(class_name) {
                        let (mname, _) = MovieSnapshot::parse_member_anchor(anchor);
                        return Ok(XrefNodeId::As3Slot(
                            mid,
                            movie.abcs[abc_idx].abc_id,
                            afdec_core::ClassIdx(cidx as u32),
                            mname.to_owned(),
                        ));
                    }
                    Err(GraphError::UriNotFound {
                        uri: uri.to_string(),
                        suggestions: Vec::new(),
                    })
                } else if let Some((abc_idx, cidx)) = movie.find_as3_class(class_name) {
                    Ok(XrefNodeId::As3Class(
                        mid,
                        movie.abcs[abc_idx].abc_id,
                        afdec_core::ClassIdx(cidx as u32),
                    ))
                } else {
                    Err(GraphError::UriNotFound {
                        uri: uri.to_string(),
                        suggestions: Vec::new(),
                    })
                }
            }
            EntityTarget::As2(target) => {
                let uid = movie.as2_target_to_unit.get(target).copied().ok_or_else(|| {
                    GraphError::UriNotFound {
                        uri: uri.to_string(),
                        suggestions: Vec::new(),
                    }
                })?;
                Ok(XrefNodeId::As2Unit(mid, uid))
            }
        }
    }

    /// Formats an [`XrefNodeId`] into a human- and AI-readable canonical URI or identifier string.
    pub fn format_xref_node(&self, node: &XrefNodeId) -> String {
        match node {
            XrefNodeId::Movie(mid) => self
                .movies
                .get(mid)
                .map(|m| format!("swf://{}", m.alias))
                .unwrap_or_else(|| format!("swf://movie_{}", mid.0)),
            XrefNodeId::Symbol(mid, cid) => {
                let alias = self
                    .movies
                    .get(mid)
                    .map(|m| m.alias.as_str())
                    .unwrap_or("unknown");
                if cid.is_stage() {
                    format!("swf://{alias}/stage")
                } else {
                    format!("swf://{alias}/symbol/{}", cid.0)
                }
            }
            XrefNodeId::As3Class(mid, abc_id, cidx) => {
                if let Some(movie) = self.movies.get(mid) {
                    if let Some(abc) = movie.abcs.iter().find(|a| a.abc_id == *abc_id) {
                        if let Some(inst) = abc.instances.get(cidx.0 as usize) {
                            let (ns, name, _) =
                                afdec_avm2::lift::extract_qname_parts(abc, inst.name);
                            let qname = if ns.is_empty() {
                                name.as_str().to_owned()
                            } else {
                                format!("{ns}.{name}")
                            };
                            return format!("swf://{}/as3/{qname}", movie.alias);
                        }
                    }
                }
                format!("as3_class({}, {}, {})", mid.0, abc_id.0, cidx.0)
            }
            XrefNodeId::As3Method(mid, abc_id, method_id) => {
                if let Some(movie) = self.movies.get(mid) {
                    if let Some(abc) = movie.abcs.iter().find(|a| a.abc_id == *abc_id) {
                        if let Some((qname, mname)) = describe_abc_method(abc, method_id.0) {
                            return format!("swf://{}/as3/{qname}#{mname}", movie.alias);
                        }
                    }
                    return format!(
                        "swf://{}/as3/<script>#method_{}",
                        movie.alias, method_id.0
                    );
                }
                format!("as3_method({}, {}, {})", mid.0, abc_id.0, method_id.0)
            }
            XrefNodeId::As3Slot(mid, abc_id, cidx, slot_name) => {
                if let Some(movie) = self.movies.get(mid) {
                    if let Some(abc) = movie.abcs.iter().find(|a| a.abc_id == *abc_id) {
                        if let Some(inst) = abc.instances.get(cidx.0 as usize) {
                            let (ns, name, _) =
                                afdec_avm2::lift::extract_qname_parts(abc, inst.name);
                            let qname = if ns.is_empty() {
                                name.as_str().to_owned()
                            } else {
                                format!("{ns}.{name}")
                            };
                            return format!("swf://{}/as3/{qname}#{slot_name}", movie.alias);
                        }
                    }
                }
                format!("as3_slot({}, {}, {}, {slot_name})", mid.0, abc_id.0, cidx.0)
            }
            XrefNodeId::As2Unit(mid, uid) => {
                if let Some(movie) = self.movies.get(mid) {
                    if let Some(unit) = movie.as2_units.get(uid.0 as usize) {
                        return unit.uri.to_string();
                    }
                }
                format!("as2_unit({}, {})", mid.0, uid.0)
            }
            XrefNodeId::As2Identifier(ident) => format!("as2_ident:{ident}"),
            XrefNodeId::TextVariable(mid, cid, var) => {
                let alias = self
                    .movies
                    .get(mid)
                    .map(|m| m.alias.as_str())
                    .unwrap_or("unknown");
                format!("swf://{alias}/symbol/{}#var:{var}", cid.0)
            }
            XrefNodeId::ExternalUrl(url) => format!("url:{url}"),
        }
    }

    /// Resolves any canonical [`AfdecUri`] string OR non-URI Xref peer identifier
    /// (`as2_ident:<name>`, `url:<path>`, `swf://<movie>`, `swf://<movie>/symbol/<id>#var:<var>`)
    /// into an [`XrefNodeId`].
    pub fn resolve_xref_target(&self, raw: &str) -> Result<XrefNodeId, GraphError> {
        let trimmed = raw.trim();
        if let Some(ident) = trimmed.strip_prefix("as2_ident:") {
            return Ok(XrefNodeId::As2Identifier(ident.to_owned()));
        }
        if let Some(url) = trimmed.strip_prefix("url:") {
            return Ok(XrefNodeId::ExternalUrl(crate::xref::normalize_url_key(url)));
        }
        if let Some((sym_part, var_name)) = trimmed.split_once("#var:") {
            let sym_uri: AfdecUri = sym_part.parse()?;
            let mid = self.movie_id_by_alias(&sym_uri.movie)?;
            let movie = self.movies.get(&mid).ok_or_else(|| GraphError::UriNotFound {
                uri: trimmed.to_owned(),
                suggestions: Vec::new(),
            })?;
            let cid = match &sym_uri.entity {
                EntityTarget::Stage => CharacterId::STAGE,
                EntityTarget::Symbol(sel) => {
                    movie.resolve_symbol_target(&afdec_core::SymbolTarget::Symbol(sel.clone()))?
                }
                _ => {
                    return Err(GraphError::UriNotFound {
                        uri: trimmed.to_owned(),
                        suggestions: Vec::new(),
                    });
                }
            };
            return Ok(XrefNodeId::TextVariable(mid, cid, var_name.to_owned()));
        }
        if let Some(rest) = trimmed.strip_prefix("swf://") {
            let clean = rest.trim_end_matches('/');
            if !clean.is_empty() && !clean.contains('/') && !clean.contains('#') {
                let mid = self.movie_id_by_alias(clean)?;
                return Ok(XrefNodeId::Movie(mid));
            }
        }
        if !trimmed.starts_with("swf://") {
            let (base_name, member_opt) = match trimmed.split_once('#') {
                Some((b, m)) if !b.is_empty() && !m.is_empty() => (b, Some(m)),
                _ => (trimmed, None),
            };
            let mut exact_qname_hits: Vec<(String, String)> = Vec::new();
            let mut short_name_hits: Vec<(String, String)> = Vec::new();
            for &mid in &self.movie_order {
                let Some(movie) = self.movies.get(&mid) else {
                    continue;
                };
                for abc in &movie.abcs {
                    for cls in afdec_avm2::list_classes(abc) {
                        if cls.qname == base_name {
                            exact_qname_hits.push((movie.alias.clone(), cls.qname));
                        } else if cls.qname.rsplit('.').next() == Some(base_name) {
                            short_name_hits.push((movie.alias.clone(), cls.qname));
                        }
                    }
                }
            }
            let unique_as3 = if exact_qname_hits.len() == 1 {
                Some(&exact_qname_hits[0])
            } else if exact_qname_hits.is_empty() && short_name_hits.len() == 1 {
                Some(&short_name_hits[0])
            } else {
                None
            };
            if let Some((alias, qname)) = unique_as3 {
                let synth_uri = AfdecUri::as3(alias, qname, member_opt.map(str::to_owned));
                return self.resolve_uri_to_xref_node(&synth_uri);
            }
            if member_opt.is_none() {
                let mut sym_hits: Vec<(MovieId, CharacterId)> = Vec::new();
                for &mid in &self.movie_order {
                    if let Some(movie) = self.movies.get(&mid) {
                        if let Ok(cid) = movie.resolve_symbol_target(
                            &afdec_core::SymbolTarget::Symbol(afdec_core::SymbolSelector::Name(
                                base_name.to_owned(),
                            )),
                        ) {
                            sym_hits.push((mid, cid));
                        }
                    }
                }
                if sym_hits.len() == 1 {
                    let (mid, cid) = sym_hits[0];
                    return Ok(XrefNodeId::Symbol(mid, cid));
                }
                let as2_node = XrefNodeId::As2Identifier(base_name.to_owned());
                if !self.xref.incoming(&as2_node).is_empty()
                    || !self.xref.outgoing(&as2_node).is_empty()
                {
                    return Ok(as2_node);
                }
            }
        }
        let uri: AfdecUri = trimmed.parse()?;
        self.resolve_uri_to_xref_node(&uri)
    }

    /// Expands an [`XrefNodeId`] into all hop-0 seed nodes for a high-SNR `graph.xref` query.
    ///
    /// When `root` is an `As3Class`, rolls up all declared instance/static methods, accessors,
    /// constructors, and fields of that class so callers/callees of any member are returned in one step!
    pub fn expand_xref_seed_nodes(&self, root: &XrefNodeId) -> Vec<XrefNodeId> {
        let mut seeds = vec![root.clone()];
        if let XrefNodeId::As3Class(mid, abc_id, cidx) = root {
            if let Some(movie) = self.movies.get(mid) {
                if let Some(abc) = movie.abcs.iter().find(|a| a.abc_id == *abc_id) {
                    let ci = cidx.0 as usize;
                    let mut methods = FxHashSet::default();
                    collect_abc_class_methods(abc, ci, &mut methods);
                    let mut method_vec: Vec<u32> = methods.into_iter().collect();
                    method_vec.sort_unstable();
                    for m in method_vec {
                        seeds.push(XrefNodeId::As3Method(*mid, *abc_id, MethodId(m)));
                    }
                    if let (Some(inst), Some(cls)) = (abc.instances.get(ci), abc.classes.get(ci)) {
                        let mut slot_names: Vec<String> = Vec::new();
                        for tr in inst.traits.iter().chain(cls.traits.iter()) {
                            if matches!(
                                tr.data,
                                TraitData::Slot { .. } | TraitData::Const { .. }
                            ) {
                                let (_, lname, _) =
                                    afdec_avm2::lift::extract_qname_parts(abc, tr.name);
                                let s = lname.as_str().to_owned();
                                if !slot_names.contains(&s) {
                                    slot_names.push(s);
                                }
                            }
                        }
                        for sname in slot_names {
                            seeds.push(XrefNodeId::As3Slot(*mid, *abc_id, *cidx, sname));
                        }
                    }
                }
            }
        }
        seeds
    }

    /// Executes a structured [`XrefQuery`] against the workspace's [`XrefGraph`].
    #[inline]
    pub fn query_xref(&self, q: &XrefQuery) -> XrefQueryResult {
        self.xref.query(q)
    }

    /// Generates a high-density [`WorkspaceOverview`] (optionally filtered to a single `movie_alias`).
    pub fn overview(&self, movie_alias: Option<&str>) -> Result<WorkspaceOverview, GraphError> {
        let target_ids: Vec<MovieId> = match movie_alias {
            Some(alias) => vec![self.movie_id_by_alias(alias)?],
            None => self.movie_order.clone(),
        };

        // Aggregate multi-file links & detect entry/loader movies
        let mut link_counts: BTreeMap<(String, String, Option<String>, String), usize> =
            BTreeMap::new();
        let mut entry_movies: BTreeSet<MovieId> = BTreeSet::new();

        for edge in self.xref.all_edges() {
            if !matches!(
                edge.kind,
                XrefEdgeKind::LoadsExternalSwf | XrefEdgeKind::ImportsFrom
            ) {
                continue;
            }
            let Some(from_mid) = edge_node_movie_id(&edge.from) else {
                continue;
            };
            let Some(from_movie) = self.movies.get(&from_mid) else {
                continue;
            };
            entry_movies.insert(from_mid);

            let kind_str = match edge.kind {
                XrefEdgeKind::LoadsExternalSwf => "loads_external_swf".to_owned(),
                XrefEdgeKind::ImportsFrom => "imports_from".to_owned(),
                _ => continue,
            };

            let (to_url, resolved_movie) = match &edge.to {
                XrefNodeId::Movie(target_mid) => {
                    let target_alias = self
                        .movies
                        .get(target_mid)
                        .map(|m| m.alias.clone());
                    let url_str = edge
                        .location_hint
                        .clone()
                        .or_else(|| {
                            self.movies
                                .get(target_mid)
                                .and_then(|m| m.rel_path.clone())
                        })
                        .unwrap_or_else(|| target_alias.clone().unwrap_or_default());
                    (url_str, target_alias)
                }
                XrefNodeId::Symbol(target_mid, _) => {
                    let target_alias = self
                        .movies
                        .get(target_mid)
                        .map(|m| m.alias.clone());
                    let url_str = edge
                        .location_hint
                        .clone()
                        .or_else(|| {
                            self.movies
                                .get(target_mid)
                                .and_then(|m| m.rel_path.clone())
                        })
                        .unwrap_or_else(|| target_alias.clone().unwrap_or_default());
                    (url_str, target_alias)
                }
                XrefNodeId::ExternalUrl(u) => (u.clone(), None),
                other => (self.format_xref_node(other), None),
            };

            *link_counts
                .entry((from_movie.alias.clone(), to_url, resolved_movie, kind_str))
                .or_insert(0) += 1;
        }

        let is_multi_file = self.movies.len() > 1;
        let mut ws_signals: BTreeSet<ProtectionSignal> = BTreeSet::new();
        if is_multi_file {
            ws_signals.insert(ProtectionSignal::MultiFile);
        }

        let mut total_symbols = 0usize;
        let mut total_as3_classes = 0usize;
        let mut total_as2_units = 0usize;
        let mut movie_overviews: Vec<MovieOverview> = Vec::with_capacity(target_ids.len());

        for mid in target_ids {
            if let Some(movie) = self.movies.get(&mid) {
                let mut extra = Vec::new();
                if is_multi_file && entry_movies.contains(&mid) {
                    extra.push(ProtectionSignal::MultiFileEntry);
                }
                let ov = movie.build_overview(&extra);
                for &sig in &ov.protection_signals {
                    ws_signals.insert(sig);
                }
                total_symbols += movie.symbols.len();
                total_as3_classes += ov.as3_class_count;
                total_as2_units += ov.as2_unit_count;
                movie_overviews.push(ov);
            }
        }

        let multi_file_links: Vec<MultiFileLinkSummary> = link_counts
            .into_iter()
            .map(
                |((from_movie, to_url, resolved_movie, kind), count)| MultiFileLinkSummary {
                    from_movie,
                    to_url,
                    resolved_movie,
                    kind,
                    count,
                },
            )
            .collect();

        Ok(WorkspaceOverview {
            movie_count: self.movies.len(),
            sidecar_file_count: self.sidecar_files.len(),
            total_symbols,
            total_as3_classes,
            total_as2_units,
            total_xref_edges: self.xref.edge_count(),
            protection_signals: ws_signals.into_iter().collect(),
            multi_file_links,
            movies: movie_overviews,
        })
    }

    /// Emits the binary `.swf` bytes for `movie_alias` using zero-ripple passthrough for untouched tags.
    pub fn emit_movie_swf(
        &self,
        movie_alias: &str,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, GraphError> {
        let movie = self.movie_by_alias(movie_alias)?;
        let report = verify_container(&movie.container, &movie.alias);
        if !report.ok {
            return Err(GraphError::VerificationFailed { report });
        }
        let (bytes, _stats) = emit_swf(&movie.container, opts)?;
        Ok(bytes)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn check_cancel_flag(flag: Option<&AtomicBool>) -> Result<(), GraphError> {
    if flag.is_some_and(|f| f.load(Ordering::Acquire)) {
        Err(GraphError::Cancelled)
    } else {
        Ok(())
    }
}

fn walk_dir_recursive(
    root: &Path,
    current: &Path,
    depth: u8,
    max_depth: u8,
    cancel_flag: Option<&AtomicBool>,
    swf_paths: &mut Vec<(String, PathBuf)>,
    sidecars: &mut Vec<SidecarFileRef>,
) -> Result<(), GraphError> {
    check_cancel_flag(cancel_flag)?;
    let entries = fs::read_dir(current).map_err(|e| GraphError::Io {
        path: current.display().to_string(),
        detail: e.to_string(),
    })?;

    for entry_res in entries {
        check_cancel_flag(cancel_flag)?;
        let entry = entry_res.map_err(|e| GraphError::Io {
            path: current.display().to_string(),
            detail: e.to_string(),
        })?;
        let path = entry.path();
        let ftype = entry.file_type().map_err(|e| GraphError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
        if ftype.is_symlink() {
            continue;
        }
        if ftype.is_dir() {
            if depth < max_depth {
                walk_dir_recursive(
                    root,
                    &path,
                    depth + 1,
                    max_depth,
                    cancel_flag,
                    swf_paths,
                    sidecars,
                )?;
            }
            continue;
        }
        if !ftype.is_file() {
            continue;
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");

        if ext == "swf" {
            swf_paths.push((rel, path));
        } else if matches!(ext.as_str(), "xml" | "json" | "txt" | "csv" | "ini") {
            let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            sidecars.push(SidecarFileRef {
                rel_path: rel,
                size_bytes,
                extension: ext,
            });
        }
    }
    Ok(())
}

fn parse_movies_parallel(
    jobs: &[(MovieId, String, String, PathBuf)],
    cancel_flag: Option<&AtomicBool>,
) -> Result<Vec<MovieSnapshot>, GraphError> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    if jobs.len() == 1 {
        check_cancel_flag(cancel_flag)?;
        let (mid, ref alias, ref rel, ref abs) = jobs[0];
        let bytes = fs::read(abs).map_err(|e| GraphError::Io {
            path: abs.display().to_string(),
            detail: e.to_string(),
        })?;
        let snap = MovieSnapshot::from_swf_bytes(mid, alias.clone(), Some(rel.clone()), &bytes)?;
        return Ok(vec![snap]);
    }

    let results: Vec<Result<MovieSnapshot, GraphError>> = jobs
        .par_iter()
        .map(|(mid, alias, rel, abs)| {
            check_cancel_flag(cancel_flag)?;
            let bytes = fs::read(abs).map_err(|e| GraphError::Io {
                path: abs.display().to_string(),
                detail: e.to_string(),
            })?;
            check_cancel_flag(cancel_flag)?;
            MovieSnapshot::from_swf_bytes(*mid, alias.clone(), Some(rel.clone()), &bytes)
        })
        .collect();

    let mut out = Vec::with_capacity(results.len());
    for res in results {
        out.push(res?);
    }
    Ok(out)
}

fn validate_alias(alias: &str) -> Result<(), GraphError> {
    let probe = format!("swf://{alias}/stage");
    let _: AfdecUri = probe.parse()?;
    Ok(())
}

fn sanitize_movie_alias(raw: &str, fallback_idx: usize) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        format!("movie_{fallback_idx}")
    } else if validate_alias(trimmed).is_ok() {
        trimmed.to_owned()
    } else {
        format!("movie_{fallback_idx}")
    }
}

fn allocate_unique_alias(
    rel_path: &str,
    idx: usize,
    used: &mut BTreeSet<String>,
) -> String {
    let no_ext = rel_path
        .strip_suffix(".swf")
        .or_else(|| rel_path.strip_suffix(".SWF"))
        .unwrap_or(rel_path);
    let base_raw = no_ext.replace('/', "_");
    let base = sanitize_movie_alias(&base_raw, idx);

    if used.insert(base.clone()) {
        return base;
    }
    let mut suffix = 2usize;
    loop {
        let cand = format!("{base}_{suffix}");
        if used.insert(cand.clone()) {
            return cand;
        }
        suffix += 1;
    }
}

fn find_exported_symbol_in_movie(
    target_movie: &MovieSnapshot,
    export_name: &str,
) -> Option<CharacterId> {
    // 1. Exact AS2 ExportAssets match
    for (&cid, exps) in &target_movie.as2_exports {
        if exps.iter().any(|e| e == export_name) {
            return Some(cid);
        }
    }
    // 2. Exact AS3 SymbolClass match (checking all multi-class SymbolClass bindings)
    for (&cid, classes) in &target_movie.as3_all_symbol_bindings {
        if classes.iter().any(|c| c == export_name) {
            return Some(cid);
        }
    }
    for (&cid, cls) in &target_movie.as3_symbol_bindings {
        if cls == export_name {
            return Some(cid);
        }
    }
    // 3. Case-insensitive fallback (SWF <= 6 / legacy authoring quirks)
    let lower = export_name.to_ascii_lowercase();
    for (&cid, exps) in &target_movie.as2_exports {
        if exps.iter().any(|e| e.to_ascii_lowercase() == lower) {
            return Some(cid);
        }
    }
    None
}

fn as2_target_owner_symbol_id(target: &As2Target) -> CharacterId {
    match target {
        As2Target::RootFrameAction { .. } | As2Target::RootClipEvent { .. } => CharacterId::STAGE,
        As2Target::SymbolFrameAction { symbol, .. }
        | As2Target::SymbolClipEvent { symbol, .. }
        | As2Target::SymbolInit { symbol } => *symbol,
        As2Target::ButtonCond { button, .. } => *button,
    }
}

fn describe_abc_method(abc: &afdec_avm2::AbcFileSnapshot, method_idx: u32) -> Option<(String, String)> {
    for (inst, cls) in abc.instances.iter().zip(abc.classes.iter()) {
        let (ns, cname, _) = afdec_avm2::lift::extract_qname_parts(abc, inst.name);
        let qname = if ns.is_empty() {
            cname.as_str().to_owned()
        } else {
            format!("{ns}.{cname}")
        };
        if inst.iinit == method_idx {
            return Some((qname, "constructor".to_owned()));
        }
        if cls.cinit == method_idx {
            return Some((qname, "cinit".to_owned()));
        }
        for tr in inst.traits.iter().chain(cls.traits.iter()) {
            match tr.data {
                afdec_avm2::TraitData::Method { method, .. } if method == method_idx => {
                    let (_, lname, _) = afdec_avm2::lift::extract_qname_parts(abc, tr.name);
                    return Some((qname, lname.as_str().to_owned()));
                }
                afdec_avm2::TraitData::Getter { method, .. } if method == method_idx => {
                    let (_, lname, _) = afdec_avm2::lift::extract_qname_parts(abc, tr.name);
                    return Some((qname, format!("get:{lname}")));
                }
                afdec_avm2::TraitData::Setter { method, .. } if method == method_idx => {
                    let (_, lname, _) = afdec_avm2::lift::extract_qname_parts(abc, tr.name);
                    return Some((qname, format!("set:{lname}")));
                }
                afdec_avm2::TraitData::Function { function, .. } if function == method_idx => {
                    let (_, lname, _) = afdec_avm2::lift::extract_qname_parts(abc, tr.name);
                    return Some((qname, lname.as_str().to_owned()));
                }
                _ => {}
            }
        }
    }
    // Check standalone scripts & top-level package functions!
    for (sidx, script) in abc.scripts.iter().enumerate() {
        let pseudo_cls = format!("__script_{}_{}", abc.abc_id.0, sidx);
        for tr in &script.traits {
            match tr.data {
                afdec_avm2::TraitData::Method { method, .. } if method == method_idx => {
                    let (_, lname, _) = afdec_avm2::lift::extract_qname_parts(abc, tr.name);
                    return Some((pseudo_cls, lname.as_str().to_owned()));
                }
                afdec_avm2::TraitData::Getter { method, .. } if method == method_idx => {
                    let (_, lname, _) = afdec_avm2::lift::extract_qname_parts(abc, tr.name);
                    return Some((pseudo_cls, format!("get:{lname}")));
                }
                afdec_avm2::TraitData::Setter { method, .. } if method == method_idx => {
                    let (_, lname, _) = afdec_avm2::lift::extract_qname_parts(abc, tr.name);
                    return Some((pseudo_cls, format!("set:{lname}")));
                }
                afdec_avm2::TraitData::Function { function, .. } if function == method_idx => {
                    let (_, lname, _) = afdec_avm2::lift::extract_qname_parts(abc, tr.name);
                    return Some((pseudo_cls, lname.as_str().to_owned()));
                }
                _ => {}
            }
        }
        if script.init == method_idx {
            return Some((pseudo_cls, "sinit".to_owned()));
        }
    }
    None
}

fn extend_dep_keys_from_domain_delta(out: &mut Vec<XrefDepKey>, delta: &DomainUpdateDelta) {
    for q in &delta.affected_class_qnames {
        out.push(XrefDepKey::As3ClassQName(q.clone()));
    }
    for m in &delta.affected_member_names {
        out.push(XrefDepKey::As3MemberName(m.clone()));
    }
}

fn collect_abc_class_methods(abc: &AbcFileSnapshot, cidx: usize, out: &mut FxHashSet<u32>) {
    if let Some(inst) = abc.instances.get(cidx) {
        out.insert(inst.iinit);
        for tr in &inst.traits {
            match tr.data {
                TraitData::Method { method, .. }
                | TraitData::Getter { method, .. }
                | TraitData::Setter { method, .. } => {
                    out.insert(method);
                }
                TraitData::Function { function, .. } => {
                    out.insert(function);
                }
                _ => {}
            }
        }
    }
    if let Some(cls) = abc.classes.get(cidx) {
        out.insert(cls.cinit);
        for tr in &cls.traits {
            match tr.data {
                TraitData::Method { method, .. }
                | TraitData::Getter { method, .. }
                | TraitData::Setter { method, .. } => {
                    out.insert(method);
                }
                TraitData::Function { function, .. } => {
                    out.insert(function);
                }
                _ => {}
            }
        }
    }
}

fn edge_node_movie_id(node: &XrefNodeId) -> Option<MovieId> {
    match node {
        XrefNodeId::Movie(m)
        | XrefNodeId::Symbol(m, _)
        | XrefNodeId::As3Class(m, _, _)
        | XrefNodeId::As3Method(m, _, _)
        | XrefNodeId::As3Slot(m, _, _, _)
        | XrefNodeId::As2Unit(m, _)
        | XrefNodeId::TextVariable(m, _, _) => Some(*m),
        XrefNodeId::As2Identifier(_) | XrefNodeId::ExternalUrl(_) => None,
    }
}
