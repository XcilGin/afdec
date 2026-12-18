//! Global Strongly-Typed Cross-Reference Graph (`XrefGraph`) covering all 9 semantic edge kinds,
//! fast bytecode/CFG extraction across AVM1 & AVM2, DisplayList instance-name & `DefineEditText.variable_name`
//! bridging, external SWF URL pattern tracking, and `< 1 ms` incremental adjacency hot-updates
//! (`docs/spec/02` §4).

use crate::domain::ApplicationDomainIndex;
use crate::movie::MovieSnapshot;
use crate::symbol::ResolvedExternalSymbol;
use afdec_avm1::action::{Action, PushValue};
use afdec_avm1::string::Avm1String;
use afdec_avm2::lift::extract_qname_parts;
use afdec_avm2::op::{decode_instructions, Avm2Op};
use afdec_avm2::pool::MultinameInfo;
use afdec_avm2::verify::resolve_multiname_to_class_id;
use afdec_avm2::{AbcFileSnapshot, TraitData};
use afdec_core::{AbcId, As2UnitId, CharacterId, ClassIdx, MethodId, MovieId};
use afdec_swf::{TagPayload, TypedTag};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::Arc;

/// Strongly-typed node identifier in [`XrefGraph`] (`docs/spec/02` §4.1).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
pub enum XrefNodeId {
    Movie(MovieId),
    Symbol(MovieId, CharacterId),
    As3Class(MovieId, AbcId, ClassIdx),
    As3Method(MovieId, AbcId, MethodId),
    As3Slot(MovieId, AbcId, ClassIdx, String),
    As2Unit(MovieId, As2UnitId),
    As2Identifier(String),
    TextVariable(MovieId, CharacterId, String),
    ExternalUrl(String),
}

/// All 9 directed semantic edge kinds (`docs/spec/02` §4.1).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum XrefEdgeKind {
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

/// Directed edge in [`XrefGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct XrefEdge {
    pub from: XrefNodeId,
    pub to: XrefNodeId,
    pub kind: XrefEdgeKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location_hint: Option<String>,
}

/// Query direction for [`XrefGraph::query`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum XrefDirection {
    Incoming,
    Outgoing,
    Both,
}

/// Structured query parameters for [`XrefGraph::query`].
#[derive(Debug, Clone)]
pub struct XrefQuery {
    pub root: XrefNodeId,
    pub direction: XrefDirection,
    pub edge_kinds: Option<Vec<XrefEdgeKind>>,
    pub depth: u8,
    pub limit: usize,
}

/// Result of an [`XrefGraph::query`] traversal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XrefQueryResult {
    pub root: XrefNodeId,
    pub edges: Vec<XrefEdge>,
    pub truncated: bool,
}

/// Fine-grained cross-entity dependency key for `< 1 ms` selective [`XrefGraph`] invalidation.
///
/// Tracks which `(MovieId, OwnerEntity)` nodes read a given class QName, trait/member name,
/// `SymbolClass` binding, DisplayList `instance_name`, `ExportAssets` linkage, or `DefineEditText`
/// `variable_name`, so local edits refresh ONLY genuinely affected owners.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum XrefDepKey {
    /// Dependency on an AVM2 class or interface dotted QName (e.g. `"game.Hero"`).
    As3ClassQName(String),
    /// Dependency on an AVM2 unqualified trait/member identifier (e.g. `"calc"`).
    As3MemberName(String),
    /// Dependency on `SymbolClass` linkage binding `(movie_id, class_qname)`.
    MovieSymbolBinding(MovieId, String),
    /// Dependency on a DisplayList child `instance_name` `(movie_id, normalized_name)`.
    MovieInstanceName(MovieId, String),
    /// Dependency on an exported symbol linkage `(movie_id, lowercased_export_name)`.
    MovieExportName(MovieId, String),
    /// Dependency on a `DefineEditText.variable_name` `(movie_id, normalized_var_or_leaf)`.
    MovieTextVar(MovieId, String),
    /// Dependency on a movie-wide fallback AVM1 `ConstantPool` `(movie_id)`.
    MovieFallbackCpool(MovieId),
    /// Dependency on frame labels of a timeline `(movie_id, owner_char_id)`.
    MovieFrameLabel(MovieId, CharacterId),
}

/// Workspace-wide strongly-typed directed cross-reference graph supporting `< 1 ms` per-owner
/// incremental adjacency updates (`edges_by_owner` + forward `outgoing` + reverse `incoming` +
/// reverse dependency subscriptions `deps_by_owner` / `owners_by_dep`).
///
/// Adjacency vectors are CoW-shared via `Arc<Vec<XrefEdge>>` so cloning an `XrefGraph` for
/// surgical single-owner updates never clones untouched neighbor vectors.
#[derive(Debug, Clone, Default)]
pub struct XrefGraph {
    edges_by_owner: FxHashMap<XrefNodeId, Arc<Vec<XrefEdge>>>,
    outgoing: FxHashMap<XrefNodeId, Arc<Vec<XrefEdge>>>,
    incoming: FxHashMap<XrefNodeId, Arc<Vec<XrefEdge>>>,
    deps_by_owner: FxHashMap<XrefNodeId, Arc<Vec<XrefDepKey>>>,
    owners_by_dep: FxHashMap<XrefDepKey, Arc<FxHashSet<XrefNodeId>>>,
    total_edges: usize,
}

impl XrefGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Total number of directed edges indexed across the workspace.
    #[inline]
    pub fn edge_count(&self) -> usize {
        self.total_edges
    }

    /// Number of owner entities currently owning >= 1 edge in this graph.
    #[inline]
    pub fn owner_count(&self) -> usize {
        self.edges_by_owner.len()
    }

    /// Returns all edges owned directly by `owner`.
    #[inline]
    pub fn owner_edges(&self, owner: &XrefNodeId) -> &[XrefEdge] {
        self.edges_by_owner
            .get(owner)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Returns all owner entities subscribed to fine-grained dependency `key`.
    pub fn dependent_owners(&self, key: &XrefDepKey) -> Vec<XrefNodeId> {
        let Some(set) = self.owners_by_dep.get(key) else {
            return Vec::new();
        };
        let mut out: Vec<XrefNodeId> = set.iter().cloned().collect();
        out.sort();
        out
    }

    /// Returns all outgoing edges from `node`.
    #[inline]
    pub fn outgoing(&self, node: &XrefNodeId) -> &[XrefEdge] {
        self.outgoing.get(node).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Returns all incoming edges targeting `node`.
    #[inline]
    pub fn incoming(&self, node: &XrefNodeId) -> &[XrefEdge] {
        self.incoming.get(node).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Iterates over all edges currently stored in the graph.
    pub fn all_edges(&self) -> impl Iterator<Item = &XrefEdge> {
        self.edges_by_owner.values().flat_map(|v| v.iter())
    }

    /// Removes all edges and reverse dependency subscriptions owned by `owner`.
    #[inline]
    pub fn remove_owner(&mut self, owner: &XrefNodeId) {
        self.replace_owner_edges_with_deps(owner.clone(), Vec::new(), Vec::new());
    }

    /// Atomically replaces all edges owned by `owner` in `O(deg(owner))` time (`< 1 ms` hot update!).
    pub fn replace_owner_edges(&mut self, owner: XrefNodeId, new_edges: Vec<XrefEdge>) {
        let existing_deps = self
            .deps_by_owner
            .get(&owner)
            .map(|d| (**d).clone())
            .unwrap_or_default();
        self.replace_owner_edges_with_deps(owner, new_edges, existing_deps);
    }

    /// Atomically replaces all edges and fine-grained reverse dependency subscriptions owned by `owner`.
    pub fn replace_owner_edges_with_deps(
        &mut self,
        owner: XrefNodeId,
        new_edges: Vec<XrefEdge>,
        mut new_deps: Vec<XrefDepKey>,
    ) {
        // 0. Update reverse dependency subscriptions for `owner`.
        if let Some(old_deps) = self.deps_by_owner.remove(&owner) {
            for dep in old_deps.iter() {
                let mut remove_dep_key = false;
                if let Some(set_arc) = self.owners_by_dep.get_mut(dep) {
                    if set_arc.contains(&owner) {
                        let set_mut = Arc::make_mut(set_arc);
                        set_mut.remove(&owner);
                        remove_dep_key = set_mut.is_empty();
                    }
                }
                if remove_dep_key {
                    self.owners_by_dep.remove(dep);
                }
            }
        }
        if !new_deps.is_empty() {
            new_deps.sort();
            new_deps.dedup();
            for dep in &new_deps {
                let set_arc = self.owners_by_dep.entry(dep.clone()).or_default();
                Arc::make_mut(set_arc).insert(owner.clone());
            }
            self.deps_by_owner.insert(owner.clone(), Arc::new(new_deps));
        }

        // 1. Remove old edges belonging to `owner`.
        if let Some(old_edges) = self.edges_by_owner.remove(&owner) {
            for old in old_edges.iter() {
                let mut clean_out = false;
                if let Some(out_arc) = self.outgoing.get_mut(&old.from) {
                    if let Some(pos) = out_arc.iter().position(|e| e == old) {
                        let vec_mut = Arc::make_mut(out_arc);
                        vec_mut.swap_remove(pos);
                        clean_out = vec_mut.is_empty();
                    }
                }
                if clean_out {
                    self.outgoing.remove(&old.from);
                }

                let mut clean_in = false;
                if let Some(in_arc) = self.incoming.get_mut(&old.to) {
                    if let Some(pos) = in_arc.iter().position(|e| e == old) {
                        let vec_mut = Arc::make_mut(in_arc);
                        vec_mut.swap_remove(pos);
                        clean_in = vec_mut.is_empty();
                    }
                }
                if clean_in {
                    self.incoming.remove(&old.to);
                }
            }
            self.total_edges = self.total_edges.saturating_sub(old_edges.len());
        }

        // 2. Deduplicate `(from, to, kind)` within `new_edges` while preserving deterministic order.
        let mut deduped: Vec<XrefEdge> = Vec::with_capacity(new_edges.len());
        let mut seen: FxHashMap<(XrefNodeId, XrefNodeId, XrefEdgeKind), usize> =
            FxHashMap::default();
        for edge in new_edges {
            let key = (edge.from.clone(), edge.to.clone(), edge.kind);
            if let Some(&pos) = seen.get(&key) {
                // Merge concise location hints when distinct (e.g. "read" + "write" -> "read+write")
                if let (Some(ref mut prev), Some(ref cur)) =
                    (&mut deduped[pos].location_hint, &edge.location_hint)
                {
                    if prev != cur && !prev.contains(cur.as_str()) && prev.len() < 1024 {
                        prev.push('+');
                        prev.push_str(cur);
                    }
                } else if deduped[pos].location_hint.is_none() {
                    deduped[pos].location_hint = edge.location_hint;
                }
            } else {
                let idx = deduped.len();
                seen.insert(key, idx);
                deduped.push(edge);
            }
        }

        if deduped.is_empty() {
            return;
        }

        for edge in &deduped {
            let out_arc = self.outgoing.entry(edge.from.clone()).or_default();
            Arc::make_mut(out_arc).push(edge.clone());
            let in_arc = self.incoming.entry(edge.to.clone()).or_default();
            Arc::make_mut(in_arc).push(edge.clone());
        }
        self.total_edges = self.total_edges.saturating_add(deduped.len());
        self.edges_by_owner.insert(owner, Arc::new(deduped));
    }

    /// Removes all edges and dependency subscriptions owned by nodes belonging to `movie_id`.
    pub fn remove_movie_owners(&mut self, movie_id: MovieId) {
        let mut owners: FxHashSet<XrefNodeId> = self
            .edges_by_owner
            .keys()
            .filter(|k| node_movie_id(k) == Some(movie_id))
            .cloned()
            .collect();
        for k in self.deps_by_owner.keys() {
            if node_movie_id(k) == Some(movie_id) {
                owners.insert(k.clone());
            }
        }
        for owner in owners {
            self.remove_owner(&owner);
        }
    }

    /// Multi-hop BFS cross-reference query supporting direction, edge-kind filtering, and truncation.
    pub fn query(&self, q: &XrefQuery) -> XrefQueryResult {
        let max_depth = q.depth.max(1);
        let limit = q.limit.max(1);
        let mut visited_nodes: FxHashSet<XrefNodeId> = FxHashSet::default();
        let mut seen_edges: FxHashSet<XrefEdge> = FxHashSet::default();
        let mut queue: VecDeque<(XrefNodeId, u8)> = VecDeque::new();
        let mut out_edges = Vec::new();
        let mut truncated = false;

        visited_nodes.insert(q.root.clone());
        queue.push_back((q.root.clone(), 0));

        'bfs: while let Some((node, d)) = queue.pop_front() {
            if d >= max_depth {
                continue;
            }
            let iter_out = matches!(q.direction, XrefDirection::Outgoing | XrefDirection::Both);
            let iter_in = matches!(q.direction, XrefDirection::Incoming | XrefDirection::Both);

            if iter_out {
                for edge in self.outgoing(&node) {
                    if let Some(ref kinds) = q.edge_kinds {
                        if !kinds.contains(&edge.kind) {
                            continue;
                        }
                    }
                    if seen_edges.insert(edge.clone()) {
                        if out_edges.len() >= limit {
                            truncated = true;
                            break 'bfs;
                        }
                        out_edges.push(edge.clone());
                    }
                    if d + 1 < max_depth && visited_nodes.insert(edge.to.clone()) {
                        queue.push_back((edge.to.clone(), d + 1));
                    }
                }
            }
            if iter_in {
                for edge in self.incoming(&node) {
                    if let Some(ref kinds) = q.edge_kinds {
                        if !kinds.contains(&edge.kind) {
                            continue;
                        }
                    }
                    if seen_edges.insert(edge.clone()) {
                        if out_edges.len() >= limit {
                            truncated = true;
                            break 'bfs;
                        }
                        out_edges.push(edge.clone());
                    }
                    if d + 1 < max_depth && visited_nodes.insert(edge.from.clone()) {
                        queue.push_back((edge.from.clone(), d + 1));
                    }
                }
            }
        }

        XrefQueryResult {
            root: q.root.clone(),
            edges: out_edges,
            truncated,
        }
    }
}

fn node_movie_id(node: &XrefNodeId) -> Option<MovieId> {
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

// ============================================================================
// Movie & Single-Owner Extraction Context
// ============================================================================

/// Read-only context needed to resolve cross-file imports, external URLs, and AS3 classes during Xref extraction.
pub struct XrefExtractContext<'a> {
    pub app_domains: &'a ApplicationDomainIndex,
    pub resolved_imports: &'a FxHashMap<(MovieId, CharacterId), ResolvedExternalSymbol>,
    pub resolve_url_to_movie: &'a (dyn Fn(MovieId, &str) -> Option<MovieId> + Sync),
}

/// Extracts and populates ALL semantic edges for `movie` into `xref` (replacing any prior edges for `movie`).
pub fn index_movie_xrefs(
    movie: &MovieSnapshot,
    ctx: &XrefExtractContext<'_>,
    xref: &mut XrefGraph,
) {
    xref.remove_movie_owners(movie.movie_id);
    index_new_movie_xrefs(movie, ctx, xref);
}

/// A fresh workspace graph has no previous owners to remove. Skipping the scan
/// here avoids revisiting every earlier movie for every movie in a directory.
pub(crate) fn index_new_movie_xrefs(
    movie: &MovieSnapshot,
    ctx: &XrefExtractContext<'_>,
    xref: &mut XrefGraph,
) {
    // Build fast lookup tables for this movie:
    // 1. Export name -> CharacterId (respecting SWF <= 6 case-insensitivity for AVM1 attachMovie)
    let case_insensitive = movie.container.header.version <= 6;
    let export_lookup = build_export_lookup(movie, case_insensitive);
    // 2. DisplayList instance_name -> Vec<CharacterId> (per owning timeline + movie-wide fallback)
    let instance_lookup = build_instance_name_lookup(movie, case_insensitive);
    // 3. DefineEditText variable_name -> Vec<(CharacterId, raw_var_name)>
    let text_var_lookup = build_text_var_lookup(movie, case_insensitive);
    // 4. SymbolClass qname -> Vec<CharacterId> (for AVM2 `new MySymbolClass()` -> Instantiates Symbol)
    let as3_class_to_symbols = build_as3_class_to_symbols(movie);

    // A. Scene / Timeline / Button / Linkage / Import / Export / TextVar structural edges
    index_scene_and_linkage_edges(movie, ctx, xref);

    // B. AVM2 bytecode & trait edges (per method & class owner for < 1ms incremental hot-updates)
    for abc in &movie.abcs {
        index_abc_xrefs(
            movie,
            abc,
            &as3_class_to_symbols,
            &instance_lookup,
            ctx,
            xref,
        );
    }

    // C. AVM1 CFG bytecode edges (parallel multi-core extraction, deterministic insertion)
    let movie_fallback_cpool = find_movie_fallback_cpool(movie);
    let as2_batches: Vec<(As2UnitId, Vec<XrefEdge>, Vec<XrefDepKey>)> = movie
        .as2_units
        .par_iter()
        .map(|unit| {
            let (edges, deps) = extract_as2_unit_edges(
                movie,
                unit.unit_id,
                &export_lookup,
                &instance_lookup,
                &text_var_lookup,
                &movie_fallback_cpool,
                ctx,
            );
            (unit.unit_id, edges, deps)
        })
        .collect();
    for (unit_id, edges, deps) in as2_batches {
        xref.replace_owner_edges_with_deps(
            XrefNodeId::As2Unit(movie.movie_id, unit_id),
            edges,
            deps,
        );
    }
}

/// Incrementally refreshes ONLY the edges owned by a single `As3Method` (or class) in `< 1 ms`.
pub fn refresh_as3_method_xrefs(
    movie: &MovieSnapshot,
    abc_id: AbcId,
    method_id: MethodId,
    ctx: &XrefExtractContext<'_>,
    xref: &mut XrefGraph,
) {
    let owner_node = XrefNodeId::As3Method(movie.movie_id, abc_id, method_id);
    let Some(abc) = movie.abcs.iter().find(|a| a.abc_id == abc_id) else {
        xref.remove_owner(&owner_node);
        return;
    };
    let case_insensitive = movie.container.header.version <= 6;
    let instance_lookup = build_instance_name_lookup(movie, case_insensitive);
    let as3_class_to_symbols = build_as3_class_to_symbols(movie);
    let owner_map = build_abc_method_owner_map(abc);
    let class_to_owner_sym = build_class_to_symbol_map(movie);

    if let Some((_, body)) = abc.body_for_method(method_id.0) {
        let owner_cls = owner_map.get(&method_id.0).copied();
        let slot_map = owner_cls
            .map(|(cidx, is_static)| build_single_owner_slot_names(abc, cidx, is_static));
        let (edges, deps) = extract_as3_method_edges(
            movie,
            abc,
            body,
            owner_cls,
            slot_map.as_ref(),
            &as3_class_to_symbols,
            &class_to_owner_sym,
            &instance_lookup,
            ctx,
        );
        xref.replace_owner_edges_with_deps(owner_node, edges, deps);
    } else {
        xref.remove_owner(&owner_node);
    }
}

/// Incrementally refreshes ONLY the edges owned by a single `As2Unit` in `< 1 ms`.
pub fn refresh_as2_unit_xrefs(
    movie: &MovieSnapshot,
    unit_id: As2UnitId,
    ctx: &XrefExtractContext<'_>,
    xref: &mut XrefGraph,
) {
    let owner_node = XrefNodeId::As2Unit(movie.movie_id, unit_id);
    if (unit_id.0 as usize) >= movie.as2_units.len() {
        xref.remove_owner(&owner_node);
        return;
    }
    let case_insensitive = movie.container.header.version <= 6;
    let export_lookup = build_export_lookup(movie, case_insensitive);
    let instance_lookup = build_instance_name_lookup(movie, case_insensitive);
    let text_var_lookup = build_text_var_lookup(movie, case_insensitive);
    let movie_fallback_cpool = find_movie_fallback_cpool(movie);

    let (edges, deps) = extract_as2_unit_edges(
        movie,
        unit_id,
        &export_lookup,
        &instance_lookup,
        &text_var_lookup,
        &movie_fallback_cpool,
        ctx,
    );
    xref.replace_owner_edges_with_deps(owner_node, edges, deps);
}

/// Incrementally refreshes scene/timeline edges owned by a single `Symbol(movie_id, char_id)`.
pub fn refresh_symbol_scene_xrefs(
    movie: &MovieSnapshot,
    char_id: CharacterId,
    ctx: &XrefExtractContext<'_>,
    xref: &mut XrefGraph,
) {
    let owner_node = XrefNodeId::Symbol(movie.movie_id, char_id);
    if !char_id.is_stage() && !movie.symbols.contains_key(&char_id) {
        xref.remove_owner(&owner_node);
        return;
    }
    let (edges, deps) = collect_single_symbol_scene_edges(movie, char_id, ctx);
    xref.replace_owner_edges_with_deps(owner_node, edges, deps);
}

/// Selective batch refresh of an exact slice of `owners` within `movie`, amortizing per-movie
/// lookup tables (`InstanceNameLookup`, `ExportLookup`, `TextVarLookup`, ABC method owner maps)
/// and skipping lookup construction altogether when no code owner is among `owners`.
pub(crate) fn refresh_selected_movie_owners(
    movie: &MovieSnapshot,
    owners: &[XrefNodeId],
    ctx: &XrefExtractContext<'_>,
    xref: &mut XrefGraph,
) {
    if owners.is_empty() {
        return;
    }
    let need_as3 = owners
        .iter()
        .any(|o| matches!(o, XrefNodeId::As3Method(..)));
    let need_as2 = owners.iter().any(|o| matches!(o, XrefNodeId::As2Unit(..)));
    let case_insensitive = movie.container.header.version <= 6;

    let instance_lookup =
        (need_as3 || need_as2).then(|| build_instance_name_lookup(movie, case_insensitive));
    let export_lookup = need_as2.then(|| build_export_lookup(movie, case_insensitive));
    let text_var_lookup = need_as2.then(|| build_text_var_lookup(movie, case_insensitive));
    let fallback_cpool = need_as2.then(|| find_movie_fallback_cpool(movie));

    let as3_class_to_symbols = need_as3.then(|| build_as3_class_to_symbols(movie));
    let class_to_owner_sym = need_as3.then(|| build_class_to_symbol_map(movie));
    let mut abc_owner_maps: FxHashMap<AbcId, FxHashMap<u32, (usize, bool)>> = FxHashMap::default();
    let mut slot_name_cache: FxHashMap<(AbcId, usize, bool), FxHashMap<u32, String>> =
        FxHashMap::default();

    for owner in owners {
        match owner {
            XrefNodeId::Movie(mid) if *mid == movie.movie_id => {
                let (edges, deps) = collect_movie_import_summary_edges(movie, ctx);
                xref.replace_owner_edges_with_deps(owner.clone(), edges, deps);
            }
            XrefNodeId::Symbol(mid, cid) if *mid == movie.movie_id => {
                if !cid.is_stage() && !movie.symbols.contains_key(cid) {
                    xref.remove_owner(owner);
                } else {
                    let (edges, deps) = collect_single_symbol_scene_edges(movie, *cid, ctx);
                    xref.replace_owner_edges_with_deps(owner.clone(), edges, deps);
                }
            }
            XrefNodeId::As3Class(mid, abc_id, cidx) if *mid == movie.movie_id => {
                let Some(abc) = movie.abcs.iter().find(|a| a.abc_id == *abc_id) else {
                    xref.remove_owner(owner);
                    continue;
                };
                if (cidx.0 as usize) >= abc.instances.len() {
                    xref.remove_owner(owner);
                } else {
                    let (edges, deps) =
                        extract_as3_class_edges(movie, abc, cidx.0 as usize, ctx);
                    xref.replace_owner_edges_with_deps(owner.clone(), edges, deps);
                }
            }
            XrefNodeId::As3Method(mid, abc_id, method_id) if *mid == movie.movie_id => {
                let Some(abc) = movie.abcs.iter().find(|a| a.abc_id == *abc_id) else {
                    xref.remove_owner(owner);
                    continue;
                };
                let Some((_, body)) = abc.body_for_method(method_id.0) else {
                    xref.remove_owner(owner);
                    continue;
                };
                let owner_map = abc_owner_maps
                    .entry(*abc_id)
                    .or_insert_with(|| build_abc_method_owner_map(abc));
                let owner_cls = owner_map.get(&method_id.0).copied();
                let slot_map = owner_cls.map(|(cidx, is_static)| {
                    slot_name_cache
                        .entry((*abc_id, cidx, is_static))
                        .or_insert_with(|| build_single_owner_slot_names(abc, cidx, is_static))
                        .clone()
                });
                let (edges, deps) = extract_as3_method_edges(
                    movie,
                    abc,
                    body,
                    owner_cls,
                    slot_map.as_ref(),
                    as3_class_to_symbols.as_ref().unwrap(),
                    class_to_owner_sym.as_ref().unwrap(),
                    instance_lookup.as_ref().unwrap(),
                    ctx,
                );
                xref.replace_owner_edges_with_deps(owner.clone(), edges, deps);
            }
            XrefNodeId::As2Unit(mid, uid) if *mid == movie.movie_id => {
                if (uid.0 as usize) >= movie.as2_units.len() {
                    xref.remove_owner(owner);
                } else {
                    let (edges, deps) = extract_as2_unit_edges(
                        movie,
                        *uid,
                        export_lookup.as_ref().unwrap(),
                        instance_lookup.as_ref().unwrap(),
                        text_var_lookup.as_ref().unwrap(),
                        fallback_cpool.as_ref().unwrap(),
                        ctx,
                    );
                    xref.replace_owner_edges_with_deps(owner.clone(), edges, deps);
                }
            }
            _ => {}
        }
    }
}

// ============================================================================
// Scene & Linkage Structural Edges
// ============================================================================

fn index_scene_and_linkage_edges(
    movie: &MovieSnapshot,
    ctx: &XrefExtractContext<'_>,
    xref: &mut XrefGraph,
) {
    // Stage (CharacterId::STAGE)
    let (stage_edges, stage_deps) = collect_single_symbol_scene_edges(movie, CharacterId::STAGE, ctx);
    xref.replace_owner_edges_with_deps(
        XrefNodeId::Symbol(movie.movie_id, CharacterId::STAGE),
        stage_edges,
        stage_deps,
    );

    // Every defined/imported symbol
    let mut char_ids: Vec<CharacterId> = movie.symbols.keys().copied().collect();
    char_ids.sort_unstable();
    for cid in char_ids {
        let (edges, deps) = collect_single_symbol_scene_edges(movie, cid, ctx);
        xref.replace_owner_edges_with_deps(
            XrefNodeId::Symbol(movie.movie_id, cid),
            edges,
            deps,
        );
    }

    // Movie-level ImportsFrom summary edges
    let (movie_edges, movie_deps) = collect_movie_import_summary_edges(movie, ctx);
    xref.replace_owner_edges_with_deps(XrefNodeId::Movie(movie.movie_id), movie_edges, movie_deps);
}

fn collect_movie_import_summary_edges(
    movie: &MovieSnapshot,
    ctx: &XrefExtractContext<'_>,
) -> (Vec<XrefEdge>, Vec<XrefDepKey>) {
    let mut movie_edges = Vec::new();
    let mut deps = Vec::new();
    for (&cid, (raw_url, exp_name)) in &movie.imports {
        let norm_url = normalize_url_key(raw_url);
        if let Some(resolved) = ctx.resolved_imports.get(&(movie.movie_id, cid)) {
            deps.push(XrefDepKey::MovieExportName(
                resolved.target_movie,
                exp_name.to_ascii_lowercase(),
            ));
            movie_edges.push(XrefEdge {
                from: XrefNodeId::Movie(movie.movie_id),
                to: XrefNodeId::Movie(resolved.target_movie),
                kind: XrefEdgeKind::ImportsFrom,
                location_hint: Some(exp_name.clone()),
            });
        } else if let Some(target_m) = (ctx.resolve_url_to_movie)(movie.movie_id, &norm_url) {
            deps.push(XrefDepKey::MovieExportName(
                target_m,
                exp_name.to_ascii_lowercase(),
            ));
            movie_edges.push(XrefEdge {
                from: XrefNodeId::Movie(movie.movie_id),
                to: XrefNodeId::Movie(target_m),
                kind: XrefEdgeKind::ImportsFrom,
                location_hint: Some(exp_name.clone()),
            });
        }
    }
    (movie_edges, deps)
}

fn collect_single_symbol_scene_edges(
    movie: &MovieSnapshot,
    char_id: CharacterId,
    ctx: &XrefExtractContext<'_>,
) -> (Vec<XrefEdge>, Vec<XrefDepKey>) {
    let mut edges = Vec::new();
    let mut deps = Vec::new();
    let owner_node = XrefNodeId::Symbol(movie.movie_id, char_id);

    // 1. Timeline child instantiations, PlaceObject3/4 class_name, ClipEvents & FrameScripts
    if let Some(tl) = movie.timelines.get(&char_id) {
        for tr in &tl.tracks {
            if !tr.character_id.is_stage() {
                let hint = match &tr.instance_name {
                    Some(n) => format!(
                        "depth={}, frames={}..={}, instance={n}",
                        tr.depth, tr.start_frame, tr.end_frame
                    ),
                    None => format!(
                        "depth={}, frames={}..={}",
                        tr.depth, tr.start_frame, tr.end_frame
                    ),
                };
                edges.push(XrefEdge {
                    from: owner_node.clone(),
                    to: XrefNodeId::Symbol(movie.movie_id, tr.character_id),
                    kind: XrefEdgeKind::Instantiates,
                    location_hint: Some(hint),
                });
            }
            if let Some(ref cls_name) = tr.class_name {
                deps.push(XrefDepKey::As3ClassQName(cls_name.clone()));
                if let Some(cls_entry) = ctx
                    .app_domains
                    .resolve_class_in_movie(cls_name, movie.movie_id)
                {
                    edges.push(XrefEdge {
                        from: owner_node.clone(),
                        to: XrefNodeId::As3Class(
                            cls_entry.movie_id,
                            cls_entry.abc_id,
                            cls_entry.class_idx,
                        ),
                        kind: XrefEdgeKind::BindsClass,
                        location_hint: Some(format!("PlaceObject3 depth={}", tr.depth)),
                    });
                }
            }
            for clip_uri in &tr.clip_actions {
                if let afdec_core::CodeTarget::As2(ref tgt) = clip_uri.target {
                    if let Some(&uid) = movie.as2_target_to_unit.get(tgt) {
                        edges.push(XrefEdge {
                            from: owner_node.clone(),
                            to: XrefNodeId::As2Unit(movie.movie_id, uid),
                            kind: XrefEdgeKind::BindsClass,
                            location_hint: Some(format!("ClipEvent depth={}", tr.depth)),
                        });
                    }
                }
            }
        }
        for fs in &tl.frame_scripts {
            if let afdec_core::CodeTarget::As2(ref tgt) = fs.uri.target {
                if let Some(&uid) = movie.as2_target_to_unit.get(tgt) {
                    edges.push(XrefEdge {
                        from: owner_node.clone(),
                        to: XrefNodeId::As2Unit(movie.movie_id, uid),
                        kind: XrefEdgeKind::BindsClass,
                        location_hint: Some(format!("DoAction frame={}", fs.frame)),
                    });
                }
            }
        }
    }

    // 2. Button child instantiations / conditions / sounds, visual bitmap & font refs, and TextVariable bindings
    if !char_id.is_stage() {
        if let Some(sym_entry) = movie.symbols.get(&char_id) {
            if let Some(slot) = movie.container.tags.get(sym_entry.tag_index) {
                for &bmp_cid in slot.shape_bitmap_refs() {
                    if bmp_cid != CharacterId(0xFFFF) && movie.symbols.contains_key(&bmp_cid) {
                        edges.push(XrefEdge {
                            from: owner_node.clone(),
                            to: XrefNodeId::Symbol(movie.movie_id, bmp_cid),
                            kind: XrefEdgeKind::Instantiates,
                            location_hint: Some("bitmap_fill".to_owned()),
                        });
                    }
                }
                if let TagPayload::Parsed(ref typed) = slot.payload {
                    match &**typed {
                        TypedTag::DefineButton(btn) => {
                            for rec in &btn.characters {
                                edges.push(XrefEdge {
                                    from: owner_node.clone(),
                                    to: XrefNodeId::Symbol(movie.movie_id, rec.character_id),
                                    kind: XrefEdgeKind::Instantiates,
                                    location_hint: Some(format!("button depth={}", rec.depth)),
                                });
                            }
                            if !btn.actions.is_empty() {
                                let tgt = afdec_core::As2Target::ButtonCond {
                                    button: char_id,
                                    cond_index: 0,
                                };
                                if let Some(&uid) = movie.as2_target_to_unit.get(&tgt) {
                                    edges.push(XrefEdge {
                                        from: owner_node.clone(),
                                        to: XrefNodeId::As2Unit(movie.movie_id, uid),
                                        kind: XrefEdgeKind::BindsClass,
                                        location_hint: Some("DefineButton.actions".to_owned()),
                                    });
                                }
                            }
                        }
                        TypedTag::DefineButton2(btn) => {
                            for rec in &btn.characters {
                                edges.push(XrefEdge {
                                    from: owner_node.clone(),
                                    to: XrefNodeId::Symbol(movie.movie_id, rec.character_id),
                                    kind: XrefEdgeKind::Instantiates,
                                    location_hint: Some(format!("button2 depth={}", rec.depth)),
                                });
                            }
                            for ci in 0..btn.actions.len() {
                                let tgt = afdec_core::As2Target::ButtonCond {
                                    button: char_id,
                                    cond_index: ci as u32,
                                };
                                if let Some(&uid) = movie.as2_target_to_unit.get(&tgt) {
                                    edges.push(XrefEdge {
                                        from: owner_node.clone(),
                                        to: XrefNodeId::As2Unit(movie.movie_id, uid),
                                        kind: XrefEdgeKind::BindsClass,
                                        location_hint: Some(format!("ButtonCond #{ci}")),
                                    });
                                }
                            }
                        }
                        TypedTag::DefineEditText(edit) => {
                            if let Some(fid) = edit.font_id {
                                if movie.symbols.contains_key(&fid) {
                                    edges.push(XrefEdge {
                                        from: owner_node.clone(),
                                        to: XrefNodeId::Symbol(movie.movie_id, fid),
                                        kind: XrefEdgeKind::Instantiates,
                                        location_hint: Some("DefineEditText.font_id".to_owned()),
                                    });
                                }
                            }
                            let decoded_var = movie.decode_swf_string(&edit.variable_name);
                            let raw_var = decoded_var.trim();
                            if !raw_var.is_empty() {
                                edges.push(XrefEdge {
                                    from: owner_node.clone(),
                                    to: XrefNodeId::TextVariable(
                                        movie.movie_id,
                                        char_id,
                                        raw_var.to_owned(),
                                    ),
                                    kind: XrefEdgeKind::BindsTextVar,
                                    location_hint: Some("DefineEditText.variable_name".to_owned()),
                                });
                            }
                        }
                        TypedTag::DefineText(text) => {
                            for rec in &text.records {
                                if let Some(fid) = rec.font_id {
                                    if movie.symbols.contains_key(&fid) {
                                        edges.push(XrefEdge {
                                            from: owner_node.clone(),
                                            to: XrefNodeId::Symbol(movie.movie_id, fid),
                                            kind: XrefEdgeKind::Instantiates,
                                            location_hint: Some("DefineText.font_id".to_owned()),
                                        });
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if let Some(sids) = movie.button_sounds.get(&char_id) {
            for &sid in sids {
                if movie.symbols.contains_key(&sid) {
                    edges.push(XrefEdge {
                        from: owner_node.clone(),
                        to: XrefNodeId::Symbol(movie.movie_id, sid),
                        kind: XrefEdgeKind::Instantiates,
                        location_hint: Some("DefineButtonSound".to_owned()),
                    });
                }
            }
        }
    }

    // 3. SymbolClass (BindsClass — across all multi-class SymbolClass entries)
    let mut bound_qnames: Vec<&str> = Vec::new();
    if let Some(list) = movie.as3_all_symbol_bindings.get(&char_id) {
        for q in list {
            bound_qnames.push(q.as_str());
        }
    }
    if let Some(primary) = movie.as3_symbol_bindings.get(&char_id) {
        if !bound_qnames.contains(&primary.as_str()) {
            bound_qnames.push(primary.as_str());
        }
    }
    for qname in bound_qnames {
        deps.push(XrefDepKey::As3ClassQName(qname.to_owned()));
        if let Some(cls_entry) = ctx
            .app_domains
            .resolve_class_in_movie(qname, movie.movie_id)
        {
            edges.push(XrefEdge {
                from: owner_node.clone(),
                to: XrefNodeId::As3Class(cls_entry.movie_id, cls_entry.abc_id, cls_entry.class_idx),
                kind: XrefEdgeKind::BindsClass,
                location_hint: Some(qname.to_owned()),
            });
        }
    }

    // 4. DoInitAction (BindsClass)
    if !char_id.is_stage() {
        let init_target = afdec_core::As2Target::SymbolInit { symbol: char_id };
        if let Some(&uid) = movie.as2_target_to_unit.get(&init_target) {
            edges.push(XrefEdge {
                from: owner_node.clone(),
                to: XrefNodeId::As2Unit(movie.movie_id, uid),
                kind: XrefEdgeKind::BindsClass,
                location_hint: Some("DoInitAction".to_owned()),
            });
        }
    }

    // 5. ExportAssets (ExportsAs)
    if let Some(exports) = movie.as2_exports.get(&char_id) {
        for exp_name in exports {
            edges.push(XrefEdge {
                from: owner_node.clone(),
                to: XrefNodeId::As2Identifier(exp_name.clone()),
                kind: XrefEdgeKind::ExportsAs,
                location_hint: Some("ExportAssets".to_owned()),
            });
        }
    }

    // 6. ImportAssets / ImportAssets2 (ImportsFrom)
    if let Some((raw_url, exp_name)) = movie.imports.get(&char_id) {
        let norm_url = normalize_url_key(raw_url);
        edges.push(XrefEdge {
            from: owner_node.clone(),
            to: XrefNodeId::ExternalUrl(norm_url.clone()),
            kind: XrefEdgeKind::ImportsFrom,
            location_hint: Some(format!("export={exp_name}")),
        });
        if let Some(resolved) = ctx.resolved_imports.get(&(movie.movie_id, char_id)) {
            deps.push(XrefDepKey::MovieExportName(
                resolved.target_movie,
                exp_name.to_ascii_lowercase(),
            ));
            edges.push(XrefEdge {
                from: owner_node.clone(),
                to: XrefNodeId::Symbol(resolved.target_movie, resolved.target_char_id),
                kind: XrefEdgeKind::ImportsFrom,
                location_hint: Some(format!("{raw_url}#{exp_name}")),
            });
        } else if let Some(target_m) = (ctx.resolve_url_to_movie)(movie.movie_id, &norm_url) {
            deps.push(XrefDepKey::MovieExportName(
                target_m,
                exp_name.to_ascii_lowercase(),
            ));
        }
    }

    (edges, deps)
}

// ============================================================================
// AVM2 Bytecode Cross-Reference Extraction
// ============================================================================

fn index_abc_xrefs(
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    as3_class_to_symbols: &FxHashMap<String, Vec<CharacterId>>,
    instance_lookup: &InstanceNameLookup,
    ctx: &XrefExtractContext<'_>,
    xref: &mut XrefGraph,
) {
    // 0. Class-level extends / implements structural hierarchy edges
    for cidx in 0..abc.instances.len() {
        let (cedges, cdeps) = extract_as3_class_edges(movie, abc, cidx, ctx);
        xref.replace_owner_edges_with_deps(
            XrefNodeId::As3Class(movie.movie_id, abc.abc_id, ClassIdx(cidx as u32)),
            cedges,
            cdeps,
        );
    }

    let owner_map = build_abc_method_owner_map(abc);
    let class_to_owner_sym = build_class_to_symbol_map(movie);
    // Precompute per-class slot name tables ONCE (O(T) instead of O(M * T) on giant classes)
    let class_slot_tables: Vec<(FxHashMap<u32, String>, FxHashMap<u32, String>)> = (0..abc
        .instances
        .len())
        .into_par_iter()
        .map(|cidx| {
            (
                build_single_owner_slot_names(abc, cidx, false),
                build_single_owner_slot_names(abc, cidx, true),
            )
        })
        .collect();

    let method_batches: Vec<(u32, Vec<XrefEdge>, Vec<XrefDepKey>)> = abc
        .bodies
        .par_iter()
        .map(|body| {
            let owner_cls = owner_map.get(&body.method_idx).copied();
            let slot_map = owner_cls.and_then(|(cidx, is_static)| {
                class_slot_tables
                    .get(cidx)
                    .map(|(inst_m, stat_m)| if is_static { stat_m } else { inst_m })
            });
            let (edges, deps) = extract_as3_method_edges(
                movie,
                abc,
                body,
                owner_cls,
                slot_map,
                as3_class_to_symbols,
                &class_to_owner_sym,
                instance_lookup,
                ctx,
            );
            (body.method_idx, edges, deps)
        })
        .collect();

    for (method_idx, edges, deps) in method_batches {
        xref.replace_owner_edges_with_deps(
            XrefNodeId::As3Method(movie.movie_id, abc.abc_id, MethodId(method_idx)),
            edges,
            deps,
        );
    }
}

fn extract_as3_class_edges(
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    cidx: usize,
    ctx: &XrefExtractContext<'_>,
) -> (Vec<XrefEdge>, Vec<XrefDepKey>) {
    let mut edges = Vec::new();
    let mut deps = Vec::new();
    let Some(inst) = abc.instances.get(cidx) else {
        return (edges, deps);
    };
    let owner_node = XrefNodeId::As3Class(movie.movie_id, abc.abc_id, ClassIdx(cidx as u32));
    if inst.super_name != 0 {
        for sup_qname in multiname_candidate_qnames(abc, inst.super_name) {
            deps.push(XrefDepKey::As3ClassQName(sup_qname.clone()));
            if let Some(sup_entry) = ctx
                .app_domains
                .resolve_class_in_movie(&sup_qname, movie.movie_id)
            {
                edges.push(XrefEdge {
                    from: owner_node.clone(),
                    to: XrefNodeId::As3Class(
                        sup_entry.movie_id,
                        sup_entry.abc_id,
                        sup_entry.class_idx,
                    ),
                    kind: XrefEdgeKind::BindsClass,
                    location_hint: Some("extends".to_owned()),
                });
                break;
            }
        }
    }
    for &iface_mn in &inst.interfaces {
        if iface_mn == 0 {
            continue;
        }
        for if_qname in multiname_candidate_qnames(abc, iface_mn) {
            deps.push(XrefDepKey::As3ClassQName(if_qname.clone()));
            if let Some(if_entry) = ctx
                .app_domains
                .resolve_class_in_movie(&if_qname, movie.movie_id)
            {
                edges.push(XrefEdge {
                    from: owner_node.clone(),
                    to: XrefNodeId::As3Class(
                        if_entry.movie_id,
                        if_entry.abc_id,
                        if_entry.class_idx,
                    ),
                    kind: XrefEdgeKind::BindsClass,
                    location_hint: Some("implements".to_owned()),
                });
                break;
            }
        }
    }
    (edges, deps)
}

fn build_single_owner_slot_names(
    abc: &AbcFileSnapshot,
    cidx: usize,
    is_static: bool,
) -> FxHashMap<u32, String> {
    let mut owner_slot_names: FxHashMap<u32, String> = FxHashMap::default();
    let traits = if is_static {
        &abc.classes[cidx].traits
    } else {
        &abc.instances[cidx].traits
    };
    let mut used_explicit = rustc_hash::FxHashSet::default();
    for tr in traits {
        match tr.data {
            TraitData::Slot { slot_id, .. }
            | TraitData::Const { slot_id, .. }
            | TraitData::Function { slot_id, .. }
            | TraitData::Class { slot_id, .. }
                if slot_id > 0 =>
            {
                used_explicit.insert(slot_id);
            }
            _ => {}
        }
    }
    let mut next_free = 1u32;
    for tr in traits {
        match tr.data {
            TraitData::Slot { slot_id, .. }
            | TraitData::Const { slot_id, .. }
            | TraitData::Function { slot_id, .. }
            | TraitData::Class { slot_id, .. } => {
                let eff_id = if slot_id > 0 {
                    slot_id
                } else {
                    while used_explicit.contains(&next_free) {
                        next_free = next_free.saturating_add(1);
                    }
                    let assigned = next_free;
                    used_explicit.insert(assigned);
                    next_free = next_free.saturating_add(1);
                    assigned
                };
                let (_, lname, _) = extract_qname_parts(abc, tr.name);
                owner_slot_names.insert(eff_id, lname.as_str().to_owned());
            }
            _ => {}
        }
    }
    owner_slot_names
}

fn build_abc_method_owner_map(abc: &AbcFileSnapshot) -> FxHashMap<u32, (usize, bool)> {
    let mut map = FxHashMap::default();
    for (cidx, (inst, cls)) in abc.instances.iter().zip(abc.classes.iter()).enumerate() {
        map.entry(inst.iinit).or_insert((cidx, false));
        map.entry(cls.cinit).or_insert((cidx, true));
        for tr in &inst.traits {
            match tr.data {
                TraitData::Method { method, .. }
                | TraitData::Getter { method, .. }
                | TraitData::Setter { method, .. } => {
                    map.entry(method).or_insert((cidx, false));
                }
                TraitData::Function { function, .. } => {
                    map.entry(function).or_insert((cidx, false));
                }
                _ => {}
            }
        }
        for tr in &cls.traits {
            match tr.data {
                TraitData::Method { method, .. }
                | TraitData::Getter { method, .. }
                | TraitData::Setter { method, .. } => {
                    map.entry(method).or_insert((cidx, true));
                }
                TraitData::Function { function, .. } => {
                    map.entry(function).or_insert((cidx, true));
                }
                _ => {}
            }
        }
    }
    map
}

fn build_as3_class_to_symbols(movie: &MovieSnapshot) -> FxHashMap<String, Vec<CharacterId>> {
    let mut map: FxHashMap<String, Vec<CharacterId>> = FxHashMap::default();
    let mut insert = |qname: &str, cid: CharacterId| {
        let bucket = map.entry(qname.to_owned()).or_default();
        if !bucket.contains(&cid) {
            bucket.push(cid);
            bucket.sort_unstable();
        }
    };
    for (&cid, list) in &movie.as3_all_symbol_bindings {
        for qname in list {
            insert(qname, cid);
        }
    }
    for (&cid, qname) in &movie.as3_symbol_bindings {
        insert(qname, cid);
    }
    map
}

fn build_class_to_symbol_map(movie: &MovieSnapshot) -> FxHashMap<String, CharacterId> {
    let mut map = FxHashMap::default();
    for (&cid, list) in &movie.as3_all_symbol_bindings {
        for qname in list {
            map.entry(qname.clone()).or_insert(cid);
        }
    }
    for (&cid, qname) in &movie.as3_symbol_bindings {
        map.insert(qname.clone(), cid);
    }
    map
}

#[derive(Clone, Debug)]
enum AbsUrlStr {
    Exact(String),
    Pattern { prefix: String, suffix: String },
    Unknown,
}

impl AbsUrlStr {
    fn concat(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Exact(a), Self::Exact(b)) => {
                if a.len() + b.len() <= 65_536 {
                    Self::Exact(format!("{a}{b}"))
                } else {
                    Self::Unknown
                }
            }
            (Self::Exact(a), Self::Unknown) => Self::Pattern {
                prefix: a.clone(),
                suffix: String::new(),
            },
            (Self::Unknown, Self::Exact(b)) => Self::Pattern {
                prefix: String::new(),
                suffix: b.clone(),
            },
            (Self::Pattern { prefix, suffix }, Self::Exact(b)) => Self::Pattern {
                prefix: prefix.clone(),
                suffix: format!("{suffix}{b}"),
            },
            (Self::Exact(a), Self::Pattern { prefix, suffix }) => Self::Pattern {
                prefix: format!("{a}{prefix}"),
                suffix: suffix.clone(),
            },
            _ => Self::Unknown,
        }
    }

    fn as_url_candidate(&self) -> Option<String> {
        match self {
            Self::Exact(s) => is_resource_url_like(s).then(|| s.clone()),
            Self::Pattern { prefix, suffix } => {
                let s_lo = suffix.to_ascii_lowercase();
                if s_lo.ends_with(".swf")
                    || s_lo.ends_with(".xml")
                    || s_lo.ends_with(".json")
                    || s_lo.ends_with(".txt")
                {
                    Some(format!("{prefix}*{suffix}"))
                } else {
                    None
                }
            }
            Self::Unknown => None,
        }
    }
}

fn format_resolved_class_qname(cid: &afdec_avm2::ResolvedClassId) -> String {
    if cid.ns_uri.is_empty() {
        cid.name.as_ref().to_owned()
    } else {
        format!("{}.{}", cid.ns_uri, cid.name)
    }
}

#[inline]
pub(crate) fn norm_lookup_key(raw: &str, case_insensitive: bool) -> String {
    if case_insensitive {
        raw.to_ascii_lowercase()
    } else {
        raw.to_owned()
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_as3_method_edges(
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    body: &afdec_avm2::MethodBodySlot,
    owner_class: Option<(usize, bool)>,
    owner_slot_names: Option<&FxHashMap<u32, String>>,
    as3_class_to_symbols: &FxHashMap<String, Vec<CharacterId>>,
    class_to_owner_sym: &FxHashMap<String, CharacterId>,
    instance_lookup: &InstanceNameLookup,
    ctx: &XrefExtractContext<'_>,
) -> (Vec<XrefEdge>, Vec<XrefDepKey>) {
    let raw_code = body.code_bytes(&abc.backing_bytes);
    let Ok(decoded) = decode_instructions(raw_code) else {
        return (Vec::new(), Vec::new());
    };

    let from_node = XrefNodeId::As3Method(movie.movie_id, abc.abc_id, MethodId(body.method_idx));
    let mut edges = Vec::new();
    let mut deps = Vec::new();

    // Resolve owning class identity & bound symbol (for DisplayList child instance_name bridging).
    let owner_class_id = owner_class.and_then(|(cidx, _)| {
        abc.instances
            .get(cidx)
            .and_then(|inst| resolve_multiname_to_class_id(abc, inst.name))
    });
    let owner_qname = owner_class_id.as_ref().map(format_resolved_class_qname);
    if let Some(ref q) = owner_qname {
        deps.push(XrefDepKey::As3ClassQName(q.clone()));
        deps.push(XrefDepKey::MovieSymbolBinding(movie.movie_id, q.clone()));
    }
    let owner_symbol_id = owner_qname
        .as_deref()
        .and_then(|q| class_to_owner_sym.get(q).copied());

    // Resolve direct superclass identity (used for `super(...)` / `super.foo()` / `GetSuper` / `SetSuper`).
    let owner_super_class_id = owner_class_id.as_ref().and_then(|ocid| {
        use afdec_avm2::ClassHierarchyProvider;
        ctx.app_domains.superclass_of(ocid)
    });
    if let Some(ref scid) = owner_super_class_id {
        deps.push(XrefDepKey::As3ClassQName(format_resolved_class_qname(scid)));
    }

    // Seed local register declared class types (`reg 0` = receiver, `reg 1..=N` = declared params).
    let mut local_class_types: FxHashMap<u32, afdec_avm2::ResolvedClassId> = FxHashMap::default();
    if let Some(ref ocid) = owner_class_id {
        local_class_types.insert(0, ocid.clone());
    }
    if let Some(minfo) = abc.methods.get(body.method_idx as usize) {
        for (i, &pmn) in minfo.param_types.iter().enumerate() {
            if let Some(cid) =
                resolve_mn_class_in_domain(abc, pmn, movie.movie_id, ctx, &mut deps)
            {
                local_class_types.insert((i + 1) as u32, cid);
            }
        }
    }

    // Operand class-type stack (preserving receiver types across nested argument calls!) + recent strings.
    let mut type_stack: Vec<Option<afdec_avm2::ResolvedClassId>> = Vec::with_capacity(16);
    let mut recent_strs: Vec<AbsUrlStr> = Vec::with_capacity(16);
    let mut last_lex_qname: Option<String> = None;

    let push_ty =
        |st: &mut Vec<Option<afdec_avm2::ResolvedClassId>>, ty: Option<afdec_avm2::ResolvedClassId>| {
            st.push(ty);
            if st.len() > 64 {
                st.remove(0);
            }
        };
    let pop_ty = |st: &mut Vec<Option<afdec_avm2::ResolvedClassId>>| -> Option<afdec_avm2::ResolvedClassId> {
        st.pop().flatten()
    };
    let pop_n = |st: &mut Vec<Option<afdec_avm2::ResolvedClassId>>, n: usize| {
        let new_len = st.len().saturating_sub(n);
        st.truncate(new_len);
    };

    for ins in &decoded {
        match &ins.op {
            Avm2Op::GetLocal0 => push_ty(&mut type_stack, local_class_types.get(&0).cloned()),
            Avm2Op::GetLocal1 => push_ty(&mut type_stack, local_class_types.get(&1).cloned()),
            Avm2Op::GetLocal2 => push_ty(&mut type_stack, local_class_types.get(&2).cloned()),
            Avm2Op::GetLocal3 => push_ty(&mut type_stack, local_class_types.get(&3).cloned()),
            Avm2Op::GetLocal(reg) => push_ty(&mut type_stack, local_class_types.get(reg).cloned()),
            Avm2Op::SetLocal0 => {
                let _ = pop_ty(&mut type_stack);
            }
            Avm2Op::SetLocal1 => {
                if let Some(cid) = pop_ty(&mut type_stack) {
                    local_class_types.insert(1, cid);
                } else {
                    local_class_types.remove(&1);
                }
            }
            Avm2Op::SetLocal2 => {
                if let Some(cid) = pop_ty(&mut type_stack) {
                    local_class_types.insert(2, cid);
                } else {
                    local_class_types.remove(&2);
                }
            }
            Avm2Op::SetLocal3 => {
                if let Some(cid) = pop_ty(&mut type_stack) {
                    local_class_types.insert(3, cid);
                } else {
                    local_class_types.remove(&3);
                }
            }
            Avm2Op::SetLocal(reg) => {
                let popped = pop_ty(&mut type_stack);
                if *reg != 0 {
                    if let Some(cid) = popped {
                        local_class_types.insert(*reg, cid);
                    } else {
                        local_class_types.remove(reg);
                    }
                }
            }
            Avm2Op::Dup => {
                let top = type_stack.last().cloned().unwrap_or(None);
                push_ty(&mut type_stack, top);
            }
            Avm2Op::Swap => {
                let len = type_stack.len();
                if len >= 2 {
                    type_stack.swap(len - 1, len - 2);
                }
            }
            Avm2Op::Pop | Avm2Op::PushScope | Avm2Op::PushWith => {
                let _ = pop_ty(&mut type_stack);
            }
            Avm2Op::PushNull
            | Avm2Op::PushUndefined
            | Avm2Op::PushTrue
            | Avm2Op::PushFalse
            | Avm2Op::PushNan
            | Avm2Op::PushByte(_)
            | Avm2Op::PushShort(_)
            | Avm2Op::PushInt(_)
            | Avm2Op::PushUint(_)
            | Avm2Op::PushDouble(_)
            | Avm2Op::PushNamespace(_)
            | Avm2Op::NewActivation
            | Avm2Op::GetGlobalScope
            | Avm2Op::GetScopeObject(_) => {
                push_ty(&mut type_stack, None);
            }
            Avm2Op::NewFunction(midx) => {
                edges.push(XrefEdge {
                    from: from_node.clone(),
                    to: XrefNodeId::As3Method(movie.movie_id, abc.abc_id, MethodId(*midx)),
                    kind: XrefEdgeKind::CallsMethod,
                    location_hint: Some("closure".to_owned()),
                });
                push_ty(&mut type_stack, None);
            }
            Avm2Op::NewObject(n) => {
                pop_n(&mut type_stack, (*n as usize).saturating_mul(2));
                push_ty(&mut type_stack, None);
            }
            Avm2Op::NewArray(n) => {
                pop_n(&mut type_stack, *n as usize);
                push_ty(&mut type_stack, None);
            }
            Avm2Op::Coerce(mn) | Avm2Op::AsType(mn) => {
                let _ = pop_ty(&mut type_stack);
                let cid = resolve_mn_class_in_domain(abc, *mn, movie.movie_id, ctx, &mut deps);
                push_ty(&mut type_stack, cid);
            }
            Avm2Op::CoerceA
            | Avm2Op::CoerceS
            | Avm2Op::CoerceB
            | Avm2Op::CoerceO
            | Avm2Op::CoerceI
            | Avm2Op::CoerceU
            | Avm2Op::CoerceD
            | Avm2Op::ConvertS
            | Avm2Op::ConvertI
            | Avm2Op::ConvertU
            | Avm2Op::ConvertD
            | Avm2Op::ConvertB
            | Avm2Op::ConvertO
            | Avm2Op::Not
            | Avm2Op::BitNot
            | Avm2Op::Negate
            | Avm2Op::NegateI
            | Avm2Op::Increment
            | Avm2Op::IncrementI
            | Avm2Op::Decrement
            | Avm2Op::DecrementI
            | Avm2Op::TypeOf
            | Avm2Op::CheckFilter
            | Avm2Op::EscXAttr
            | Avm2Op::EscXElem => {
                let _ = pop_ty(&mut type_stack);
                push_ty(&mut type_stack, None);
            }
            Avm2Op::PushString(sidx) => {
                push_ty(&mut type_stack, None);
                if let Ok(Some(s)) = abc.cpool.get_string(*sidx) {
                    let text = s.as_str();
                    recent_strs.push(AbsUrlStr::Exact(text.to_owned()));
                    if recent_strs.len() > 16 {
                        recent_strs.remove(0);
                    }
                    if is_explicit_swf_url(text) {
                        emit_external_load_edges(
                            movie.movie_id,
                            &from_node,
                            text,
                            "as3_swf_literal",
                            ctx,
                            &mut edges,
                        );
                    }
                }
            }
            Avm2Op::Add => {
                pop_n(&mut type_stack, 2);
                push_ty(&mut type_stack, None);
                if recent_strs.len() >= 2 {
                    let rhs = recent_strs.pop().unwrap_or(AbsUrlStr::Unknown);
                    let lhs = recent_strs.pop().unwrap_or(AbsUrlStr::Unknown);
                    recent_strs.push(lhs.concat(&rhs));
                }
            }
            Avm2Op::AddI
            | Avm2Op::Subtract
            | Avm2Op::SubtractI
            | Avm2Op::Multiply
            | Avm2Op::MultiplyI
            | Avm2Op::Divide
            | Avm2Op::Modulo
            | Avm2Op::LShift
            | Avm2Op::RShift
            | Avm2Op::URShift
            | Avm2Op::BitAnd
            | Avm2Op::BitOr
            | Avm2Op::BitXor
            | Avm2Op::Equals
            | Avm2Op::StrictEquals
            | Avm2Op::LessThan
            | Avm2Op::LessEquals
            | Avm2Op::GreaterThan
            | Avm2Op::GreaterEquals
            | Avm2Op::InstanceOf
            | Avm2Op::In
            | Avm2Op::IsTypeLate
            | Avm2Op::AsTypeLate
            | Avm2Op::NextName
            | Avm2Op::NextValue => {
                pop_n(&mut type_stack, 2);
                push_ty(&mut type_stack, None);
            }
            Avm2Op::ApplyType(argc) => {
                pop_n(&mut type_stack, (*argc as usize).saturating_add(1));
                push_ty(&mut type_stack, None);
            }
            Avm2Op::GetLex(mn) | Avm2Op::FindPropStrict(mn) | Avm2Op::FindProperty(mn) => {
                let is_getlex = matches!(ins.op, Avm2Op::GetLex(_));
                if !is_getlex {
                    pop_n(&mut type_stack, rt_multiname_pop_count(abc, *mn));
                }
                if let Some(qname) = multiname_best_qname(abc, *mn) {
                    last_lex_qname = Some(qname);
                }
                let local_name = multiname_local_name(abc, *mn);
                if let Some(ref lname) = local_name {
                    deps.push(XrefDepKey::As3MemberName(lname.clone()));
                }
                let pushed_cls = if let Some(cid) =
                    resolve_mn_class_in_domain(abc, *mn, movie.movie_id, ctx, &mut deps)
                {
                    Some(cid)
                } else if let (Some(ref ocid), Some(ref lname)) = (&owner_class_id, &local_name) {
                    if let Some((_, sig)) = ctx
                        .app_domains
                        .resolve_inherited_member(ocid, lname, false)
                        .or_else(|| ctx.app_domains.resolve_inherited_member(ocid, lname, true))
                    {
                        if is_getlex {
                            verifier_type_class_id(&sig.value_or_return_type)
                        } else {
                            Some(ocid.clone())
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if is_getlex {
                    resolve_as3_prop_access(
                        movie,
                        abc,
                        *mn,
                        owner_class_id.as_ref(),
                        owner_symbol_id,
                        instance_lookup,
                        XrefEdgeKind::ReadsProp,
                        &from_node,
                        ctx,
                        &mut edges,
                        &mut deps,
                    );
                }
                push_ty(&mut type_stack, pushed_cls);
            }
            Avm2Op::GetProperty(mn) | Avm2Op::GetSuper(mn) => {
                let is_super = matches!(ins.op, Avm2Op::GetSuper(_));
                pop_n(&mut type_stack, rt_multiname_pop_count(abc, *mn));
                let recv_cls = pop_ty(&mut type_stack);
                let target_cls = if is_super {
                    owner_super_class_id.as_ref()
                } else {
                    recv_cls.as_ref().or(owner_class_id.as_ref())
                };
                if let Some(tcid) = target_cls {
                    deps.push(XrefDepKey::As3ClassQName(format_resolved_class_qname(tcid)));
                }
                let sym_for_inst = if is_super
                    || (recv_cls.is_some() && recv_cls.as_ref() != owner_class_id.as_ref())
                {
                    None
                } else {
                    owner_symbol_id
                };
                resolve_as3_prop_access(
                    movie,
                    abc,
                    *mn,
                    target_cls,
                    sym_for_inst,
                    instance_lookup,
                    XrefEdgeKind::ReadsProp,
                    &from_node,
                    ctx,
                    &mut edges,
                    &mut deps,
                );
                let res_cls = if let (Some(rcid), Some(lname)) =
                    (target_cls, multiname_local_name(abc, *mn))
                {
                    ctx.app_domains
                        .resolve_inherited_member(rcid, &lname, false)
                        .or_else(|| ctx.app_domains.resolve_inherited_member(rcid, &lname, true))
                        .and_then(|(_, sig)| verifier_type_class_id(&sig.value_or_return_type))
                } else {
                    None
                };
                push_ty(&mut type_stack, res_cls);
            }
            Avm2Op::SetProperty(mn) | Avm2Op::InitProperty(mn) | Avm2Op::SetSuper(mn) => {
                let is_super = matches!(ins.op, Avm2Op::SetSuper(_));
                let _val = pop_ty(&mut type_stack);
                pop_n(&mut type_stack, rt_multiname_pop_count(abc, *mn));
                let recv_cls = pop_ty(&mut type_stack);
                let target_cls = if is_super {
                    owner_super_class_id.as_ref()
                } else {
                    recv_cls.as_ref().or(owner_class_id.as_ref())
                };
                if let Some(tcid) = target_cls {
                    deps.push(XrefDepKey::As3ClassQName(format_resolved_class_qname(tcid)));
                }
                let sym_for_inst = if is_super
                    || (recv_cls.is_some() && recv_cls.as_ref() != owner_class_id.as_ref())
                {
                    None
                } else {
                    owner_symbol_id
                };
                resolve_as3_prop_access(
                    movie,
                    abc,
                    *mn,
                    target_cls,
                    sym_for_inst,
                    instance_lookup,
                    XrefEdgeKind::WritesProp,
                    &from_node,
                    ctx,
                    &mut edges,
                    &mut deps,
                );
            }
            Avm2Op::DeleteProperty(mn) => {
                pop_n(&mut type_stack, rt_multiname_pop_count(abc, *mn));
                let _ = pop_ty(&mut type_stack);
                push_ty(&mut type_stack, None);
            }
            Avm2Op::GetSlot(sid) => {
                let _recv = pop_ty(&mut type_stack);
                let mut slot_ty = None;
                if let (Some((cidx, is_static)), Some(name)) =
                    (owner_class, owner_slot_names.and_then(|m| m.get(sid)))
                {
                    edges.push(XrefEdge {
                        from: from_node.clone(),
                        to: XrefNodeId::As3Slot(
                            movie.movie_id,
                            abc.abc_id,
                            ClassIdx(cidx as u32),
                            name.clone(),
                        ),
                        kind: XrefEdgeKind::ReadsProp,
                        location_hint: Some(format!("getslot {sid}")),
                    });
                    if let Some(ref ocid) = owner_class_id {
                        slot_ty = ctx
                            .app_domains
                            .resolve_inherited_member(ocid, name, is_static)
                            .and_then(|(_, sig)| verifier_type_class_id(&sig.value_or_return_type));
                    }
                }
                push_ty(&mut type_stack, slot_ty);
            }
            Avm2Op::SetSlot(sid) => {
                let _val = pop_ty(&mut type_stack);
                let _recv = pop_ty(&mut type_stack);
                if let (Some((cidx, _)), Some(name)) =
                    (owner_class, owner_slot_names.and_then(|m| m.get(sid)))
                {
                    edges.push(XrefEdge {
                        from: from_node.clone(),
                        to: XrefNodeId::As3Slot(
                            movie.movie_id,
                            abc.abc_id,
                            ClassIdx(cidx as u32),
                            name.clone(),
                        ),
                        kind: XrefEdgeKind::WritesProp,
                        location_hint: Some(format!("setslot {sid}")),
                    });
                }
            }
            Avm2Op::CallProperty {
                multiname,
                arg_count,
            }
            | Avm2Op::CallPropVoid {
                multiname,
                arg_count,
            }
            | Avm2Op::CallPropLex {
                multiname,
                arg_count,
            }
            | Avm2Op::CallSuper {
                multiname,
                arg_count,
            }
            | Avm2Op::CallSuperVoid {
                multiname,
                arg_count,
            } => {
                let is_void =
                    matches!(ins.op, Avm2Op::CallPropVoid { .. } | Avm2Op::CallSuperVoid { .. });
                pop_n(&mut type_stack, *arg_count as usize);
                pop_n(&mut type_stack, rt_multiname_pop_count(abc, *multiname));
                let recv_cls = pop_ty(&mut type_stack);
                let mut ret_cls = None;

                let local_name = multiname_local_name(abc, *multiname);
                if let Some(ref lname) = local_name {
                    deps.push(XrefDepKey::As3MemberName(lname.clone()));
                    if let Some(ref rcid) = recv_cls {
                        deps.push(XrefDepKey::As3ClassQName(format_resolved_class_qname(rcid)));
                    }
                    if let Some(ref qname) = last_lex_qname {
                        deps.push(XrefDepKey::As3ClassQName(qname.clone()));
                    }
                    // Check Loader.load / URLLoader.load / loadMovie / loadClip
                    if matches!(lname.as_str(), "load" | "loadMovie" | "loadClip") {
                        for candidate in &recent_strs {
                            if let Some(url) = candidate.as_url_candidate() {
                                emit_external_load_edges(
                                    movie.movie_id,
                                    &from_node,
                                    &url,
                                    lname,
                                    ctx,
                                    &mut edges,
                                );
                            }
                        }
                    } else if lname == "getDefinitionByName" {
                        if let Some(AbsUrlStr::Exact(ref def_qname)) = recent_strs.last() {
                            deps.push(XrefDepKey::As3ClassQName(def_qname.clone()));
                            deps.push(XrefDepKey::MovieSymbolBinding(
                                movie.movie_id,
                                def_qname.clone(),
                            ));
                            if let Some(cls_entry) = ctx
                                .app_domains
                                .resolve_class_in_movie(def_qname, movie.movie_id)
                            {
                                edges.push(XrefEdge {
                                    from: from_node.clone(),
                                    to: XrefNodeId::As3Class(
                                        cls_entry.movie_id,
                                        cls_entry.abc_id,
                                        cls_entry.class_idx,
                                    ),
                                    kind: XrefEdgeKind::ReadsProp,
                                    location_hint: Some(format!(
                                        "getDefinitionByName(\"{def_qname}\")"
                                    )),
                                });
                            }
                            if let Some(syms) = as3_class_to_symbols.get(def_qname) {
                                for &sym_id in syms {
                                    edges.push(XrefEdge {
                                        from: from_node.clone(),
                                        to: XrefNodeId::Symbol(movie.movie_id, sym_id),
                                        kind: XrefEdgeKind::ReadsProp,
                                        location_hint: Some(format!(
                                            "getDefinitionByName(\"{def_qname}\")"
                                        )),
                                    });
                                }
                            }
                        }
                    } else if lname == "addFrameScript" {
                        if let Some(sym_id) = owner_symbol_id {
                            edges.push(XrefEdge {
                                from: from_node.clone(),
                                to: XrefNodeId::Symbol(movie.movie_id, sym_id),
                                kind: XrefEdgeKind::BindsClass,
                                location_hint: Some("addFrameScript".to_owned()),
                            });
                        }
                    }

                    // Resolve callee method on super / typed receiver / lexical class / owner class hierarchy
                    let is_super_call =
                        matches!(ins.op, Avm2Op::CallSuper { .. } | Avm2Op::CallSuperVoid { .. });
                    let mut resolved_callee = if is_super_call {
                        owner_super_class_id.as_ref().and_then(|scid| {
                            ctx.app_domains
                                .resolve_inherited_member(scid, lname, false)
                                .or_else(|| ctx.app_domains.resolve_inherited_member(scid, lname, true))
                        })
                    } else {
                        recv_cls
                            .as_ref()
                            .and_then(|rcid| {
                                ctx.app_domains
                                    .resolve_inherited_member(rcid, lname, false)
                                    .or_else(|| {
                                        ctx.app_domains.resolve_inherited_member(rcid, lname, true)
                                    })
                            })
                            .or_else(|| {
                                last_lex_qname.as_deref().and_then(|qname| {
                                    ctx.app_domains
                                        .resolve_class_in_movie(qname, movie.movie_id)
                                        .and_then(|cls_entry| {
                                            ctx.app_domains
                                                .resolve_inherited_member(
                                                    &cls_entry.class_id,
                                                    lname,
                                                    true,
                                                )
                                                .or_else(|| {
                                                    ctx.app_domains.resolve_inherited_member(
                                                        &cls_entry.class_id,
                                                        lname,
                                                        false,
                                                    )
                                                })
                                        })
                                })
                            })
                            .or_else(|| {
                                owner_class_id.as_ref().and_then(|ocid| {
                                    ctx.app_domains
                                        .resolve_inherited_member(ocid, lname, false)
                                        .or_else(|| {
                                            ctx.app_domains
                                                .resolve_inherited_member(ocid, lname, true)
                                        })
                                })
                            })
                    };
                    if let Some((_, sig)) = resolved_callee {
                        if !matches!(sig.kind, crate::domain::DomainMemberKind::Method) {
                            resolved_callee = None;
                        }
                    }
                    if let Some((cls_entry, sig)) = resolved_callee {
                        if let Some(mid) = sig.method_id {
                            edges.push(XrefEdge {
                                from: from_node.clone(),
                                to: XrefNodeId::As3Method(
                                    cls_entry.movie_id,
                                    cls_entry.abc_id,
                                    mid,
                                ),
                                kind: XrefEdgeKind::CallsMethod,
                                location_hint: Some(format!("{}#{lname}", cls_entry.qname)),
                            });
                        }
                        ret_cls = verifier_type_class_id(&sig.value_or_return_type);
                    }
                }
                if !is_void {
                    push_ty(&mut type_stack, ret_cls);
                }
            }
            Avm2Op::Call(argc) => {
                pop_n(&mut type_stack, (*argc as usize).saturating_add(2));
                push_ty(&mut type_stack, None);
            }
            Avm2Op::CallMethod { arg_count, .. } => {
                pop_n(&mut type_stack, (*arg_count as usize).saturating_add(1));
                push_ty(&mut type_stack, None);
            }
            Avm2Op::CallStatic { method, arg_count } => {
                pop_n(&mut type_stack, (*arg_count as usize).saturating_add(1));
                edges.push(XrefEdge {
                    from: from_node.clone(),
                    to: XrefNodeId::As3Method(movie.movie_id, abc.abc_id, MethodId(*method)),
                    kind: XrefEdgeKind::CallsMethod,
                    location_hint: Some("callstatic".to_owned()),
                });
                push_ty(&mut type_stack, None);
            }
            Avm2Op::ConstructSuper(argc) => {
                pop_n(&mut type_stack, (*argc as usize).saturating_add(1));
                if let Some(ref scid) = owner_super_class_id {
                    let sqname = format_resolved_class_qname(scid);
                    if let Some(sup_entry) = ctx
                        .app_domains
                        .resolve_class_in_movie(&sqname, movie.movie_id)
                    {
                        edges.push(XrefEdge {
                            from: from_node.clone(),
                            to: XrefNodeId::As3Method(
                                sup_entry.movie_id,
                                sup_entry.abc_id,
                                sup_entry.iinit,
                            ),
                            kind: XrefEdgeKind::CallsMethod,
                            location_hint: Some(format!("{sqname}#constructor")),
                        });
                    }
                }
            }
            Avm2Op::ConstructProp {
                multiname,
                arg_count,
            } => {
                pop_n(&mut type_stack, *arg_count as usize);
                pop_n(&mut type_stack, rt_multiname_pop_count(abc, *multiname));
                let _recv = pop_ty(&mut type_stack);
                let lname = multiname_local_name(abc, *multiname);
                if lname.as_deref() == Some("URLRequest") {
                    for candidate in &recent_strs {
                        if let Some(url) = candidate.as_url_candidate() {
                            emit_external_load_edges(
                                movie.movie_id,
                                &from_node,
                                &url,
                                "URLRequest",
                                ctx,
                                &mut edges,
                            );
                        }
                    }
                }
                emit_as3_construct_edges(
                    movie,
                    abc,
                    *multiname,
                    as3_class_to_symbols,
                    &from_node,
                    ctx,
                    &mut edges,
                    &mut deps,
                );
                let cid =
                    resolve_mn_class_in_domain(abc, *multiname, movie.movie_id, ctx, &mut deps);
                push_ty(&mut type_stack, cid);
            }
            Avm2Op::Construct(argc) => {
                pop_n(&mut type_stack, *argc as usize);
                let ctor_cls = pop_ty(&mut type_stack);
                let target_qname = ctor_cls
                    .as_ref()
                    .map(format_resolved_class_qname)
                    .or_else(|| last_lex_qname.clone());
                let mut res_cid = None;
                if let Some(ref qname) = target_qname {
                    deps.push(XrefDepKey::As3ClassQName(qname.clone()));
                    deps.push(XrefDepKey::MovieSymbolBinding(movie.movie_id, qname.clone()));
                    if qname.ends_with("URLRequest") {
                        for candidate in &recent_strs {
                            if let Some(url) = candidate.as_url_candidate() {
                                emit_external_load_edges(
                                    movie.movie_id,
                                    &from_node,
                                    &url,
                                    "URLRequest",
                                    ctx,
                                    &mut edges,
                                );
                            }
                        }
                    }
                    if let Some(cls_entry) = ctx
                        .app_domains
                        .resolve_class_in_movie(qname, movie.movie_id)
                    {
                        res_cid = Some(cls_entry.class_id.clone());
                        edges.push(XrefEdge {
                            from: from_node.clone(),
                            to: XrefNodeId::As3Class(
                                cls_entry.movie_id,
                                cls_entry.abc_id,
                                cls_entry.class_idx,
                            ),
                            kind: XrefEdgeKind::Instantiates,
                            location_hint: Some(qname.clone()),
                        });
                    }
                    if let Some(syms) = as3_class_to_symbols.get(qname) {
                        for &sym_id in syms {
                            edges.push(XrefEdge {
                                from: from_node.clone(),
                                to: XrefNodeId::Symbol(movie.movie_id, sym_id),
                                kind: XrefEdgeKind::Instantiates,
                                location_hint: Some(format!("new {qname}()")),
                            });
                        }
                    }
                }
                push_ty(&mut type_stack, res_cid);
            }
            Avm2Op::IfTrue(_) | Avm2Op::IfFalse(_) => {
                let _ = pop_ty(&mut type_stack);
            }
            Avm2Op::IfEq(_)
            | Avm2Op::IfNe(_)
            | Avm2Op::IfLt(_)
            | Avm2Op::IfLe(_)
            | Avm2Op::IfGt(_)
            | Avm2Op::IfGe(_)
            | Avm2Op::IfStrictEq(_)
            | Avm2Op::IfStrictNe(_)
            | Avm2Op::IfNlt(_)
            | Avm2Op::IfNle(_)
            | Avm2Op::IfNgt(_)
            | Avm2Op::IfNge(_) => {
                pop_n(&mut type_stack, 2);
            }
            Avm2Op::Jump(_)
            | Avm2Op::LookupSwitch { .. }
            | Avm2Op::ReturnValue
            | Avm2Op::ReturnVoid
            | Avm2Op::Throw => {
                type_stack.clear();
            }
            _ => {}
        }
    }

    (edges, deps)
}

fn rt_multiname_pop_count(abc: &AbcFileSnapshot, mn_idx: u32) -> usize {
    match abc.cpool.get_multiname(mn_idx).ok().flatten() {
        Some(
            MultinameInfo::RTQName { .. }
            | MultinameInfo::RTQNameA { .. }
            | MultinameInfo::MultinameL { .. }
            | MultinameInfo::MultinameLA { .. },
        ) => 1,
        Some(MultinameInfo::RTQNameL | MultinameInfo::RTQNameLA) => 2,
        _ => 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_as3_prop_access(
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    mn_idx: u32,
    owner_class_id: Option<&afdec_avm2::ResolvedClassId>,
    owner_symbol_id: Option<CharacterId>,
    instance_lookup: &InstanceNameLookup,
    kind: XrefEdgeKind,
    from_node: &XrefNodeId,
    ctx: &XrefExtractContext<'_>,
    edges: &mut Vec<XrefEdge>,
    deps: &mut Vec<XrefDepKey>,
) {
    let Some(lname) = multiname_local_name(abc, mn_idx) else {
        return;
    };
    deps.push(XrefDepKey::As3MemberName(lname.clone()));

    let mut resolved_sealed_trait = false;
    // 1. Check owning class / inherited superclass traits (scanning both getter & setter traits!)
    if let Some(ocid) = owner_class_id {
        let mut matched_any = false;
        // First check exact accessor kind when `WritesProp` (Setter) vs `ReadsProp` (Getter / Slot / Const)
        let mut cur_cid_opt = Some(ocid.clone());
        let mut visited = FxHashSet::default();
        while let Some(cur_cid) = cur_cid_opt {
            if visited.len() >= 64 || !visited.insert(cur_cid.clone()) {
                break;
            }
            if let Some(cls_entry) = ctx.app_domains.get_by_id(&cur_cid) {
                for members_map in [&cls_entry.instance_members, &cls_entry.static_members] {
                    if let Some(sigs) = members_map.get(&lname) {
                        for sig in sigs {
                            match (kind, sig.kind) {
                                (
                                    _,
                                    crate::domain::DomainMemberKind::Slot
                                    | crate::domain::DomainMemberKind::Const,
                                ) => {
                                    edges.push(XrefEdge {
                                        from: from_node.clone(),
                                        to: XrefNodeId::As3Slot(
                                            cls_entry.movie_id,
                                            cls_entry.abc_id,
                                            cls_entry.class_idx,
                                            sig.name.clone(),
                                        ),
                                        kind,
                                        location_hint: Some(format!(
                                            "{}#{}",
                                            cls_entry.qname, sig.name
                                        )),
                                    });
                                    matched_any = true;
                                }
                                (
                                    XrefEdgeKind::ReadsProp,
                                    crate::domain::DomainMemberKind::Getter,
                                ) => {
                                    if let Some(mid) = sig.method_id {
                                        edges.push(XrefEdge {
                                            from: from_node.clone(),
                                            to: XrefNodeId::As3Method(
                                                cls_entry.movie_id,
                                                cls_entry.abc_id,
                                                mid,
                                            ),
                                            kind,
                                            location_hint: Some(format!("get {}", sig.name)),
                                        });
                                        matched_any = true;
                                    }
                                }
                                (
                                    XrefEdgeKind::WritesProp,
                                    crate::domain::DomainMemberKind::Setter,
                                ) => {
                                    if let Some(mid) = sig.method_id {
                                        edges.push(XrefEdge {
                                            from: from_node.clone(),
                                            to: XrefNodeId::As3Method(
                                                cls_entry.movie_id,
                                                cls_entry.abc_id,
                                                mid,
                                            ),
                                            kind,
                                            location_hint: Some(format!("set {}", sig.name)),
                                        });
                                        matched_any = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                if matched_any {
                    resolved_sealed_trait = true;
                    break;
                }
                cur_cid_opt = cls_entry.superclass.clone();
            } else {
                break;
            }
        }
    }

    // 2. Bridge DisplayList child `instance_name` on bound Sprite/Stage only when not resolved to a sealed trait!
    if !resolved_sealed_trait {
        if let Some(sym_id) = owner_symbol_id {
            deps.push(XrefDepKey::MovieInstanceName(
                movie.movie_id,
                norm_lookup_key(&lname, instance_lookup.case_insensitive),
            ));
            for child_id in instance_lookup.lookup(Some(sym_id), &lname) {
                edges.push(XrefEdge {
                    from: from_node.clone(),
                    to: XrefNodeId::Symbol(movie.movie_id, child_id),
                    kind,
                    location_hint: Some(format!("instance:{lname}")),
                });
            }
        }
    }
}

fn verifier_type_class_id(ty: &afdec_avm2::VerifierType) -> Option<afdec_avm2::ResolvedClassId> {
    match ty {
        afdec_avm2::VerifierType::Instance(cid) | afdec_avm2::VerifierType::Class(cid) => {
            Some(cid.clone())
        }
        _ => None,
    }
}

fn resolve_mn_class_in_domain(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
    movie_id: MovieId,
    ctx: &XrefExtractContext<'_>,
    deps: &mut Vec<XrefDepKey>,
) -> Option<afdec_avm2::ResolvedClassId> {
    if mn_idx == 0 {
        return None;
    }
    let candidates = multiname_candidate_qnames(abc, mn_idx);
    for q in &candidates {
        deps.push(XrefDepKey::As3ClassQName(q.clone()));
    }
    for qname in candidates {
        if let Some(cls_entry) = ctx.app_domains.resolve_class_in_movie(&qname, movie_id) {
            return Some(cls_entry.class_id.clone());
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn emit_as3_construct_edges(
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    mn_idx: u32,
    as3_class_to_symbols: &FxHashMap<String, Vec<CharacterId>>,
    from_node: &XrefNodeId,
    ctx: &XrefExtractContext<'_>,
    edges: &mut Vec<XrefEdge>,
    deps: &mut Vec<XrefDepKey>,
) {
    let candidates = multiname_candidate_qnames(abc, mn_idx);
    for q in &candidates {
        deps.push(XrefDepKey::As3ClassQName(q.clone()));
        deps.push(XrefDepKey::MovieSymbolBinding(movie.movie_id, q.clone()));
    }
    for qname in candidates {
        if let Some(cls_entry) = ctx
            .app_domains
            .resolve_class_in_movie(&qname, movie.movie_id)
        {
            deps.push(XrefDepKey::MovieSymbolBinding(
                movie.movie_id,
                cls_entry.qname.clone(),
            ));
            edges.push(XrefEdge {
                from: from_node.clone(),
                to: XrefNodeId::As3Class(
                    cls_entry.movie_id,
                    cls_entry.abc_id,
                    cls_entry.class_idx,
                ),
                kind: XrefEdgeKind::Instantiates,
                location_hint: Some(qname.clone()),
            });
            if let Some(syms) = as3_class_to_symbols.get(&cls_entry.qname) {
                for &sym_id in syms {
                    edges.push(XrefEdge {
                        from: from_node.clone(),
                        to: XrefNodeId::Symbol(movie.movie_id, sym_id),
                        kind: XrefEdgeKind::Instantiates,
                        location_hint: Some(format!("new {}()", cls_entry.qname)),
                    });
                }
            }
            return;
        }
        if let Some(syms) = as3_class_to_symbols.get(&qname) {
            for &sym_id in syms {
                edges.push(XrefEdge {
                    from: from_node.clone(),
                    to: XrefNodeId::Symbol(movie.movie_id, sym_id),
                    kind: XrefEdgeKind::Instantiates,
                    location_hint: Some(format!("new {qname}()")),
                });
            }
            return;
        }
    }
}

fn multiname_local_name(abc: &AbcFileSnapshot, mn_idx: u32) -> Option<String> {
    let mn = abc.cpool.get_multiname(mn_idx).ok().flatten()?;
    let name_idx = match mn {
        MultinameInfo::QName { name, .. }
        | MultinameInfo::QNameA { name, .. }
        | MultinameInfo::RTQName { name }
        | MultinameInfo::RTQNameA { name }
        | MultinameInfo::Multiname { name, .. }
        | MultinameInfo::MultinameA { name, .. } => *name,
        _ => return None,
    };
    abc.cpool
        .get_string(name_idx)
        .ok()
        .flatten()
        .filter(|s| !s.is_empty())
        .map(|s| s.as_str().to_owned())
}

fn multiname_best_qname(abc: &AbcFileSnapshot, mn_idx: u32) -> Option<String> {
    multiname_candidate_qnames(abc, mn_idx).into_iter().next()
}

fn multiname_candidate_qnames(abc: &AbcFileSnapshot, mn_idx: u32) -> Vec<String> {
    let Ok(Some(mn)) = abc.cpool.get_multiname(mn_idx) else {
        return Vec::new();
    };
    match mn {
        MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
            let Some(lname) = abc.cpool.get_string(*name).ok().flatten() else {
                return Vec::new();
            };
            let uri = abc
                .cpool
                .get_namespace(*ns)
                .ok()
                .flatten()
                .and_then(|n| abc.cpool.get_string(n.name).ok().flatten())
                .map(|s| s.as_str())
                .unwrap_or("");
            if uri.is_empty() {
                vec![lname.as_str().to_owned()]
            } else {
                vec![format!("{uri}.{}", lname.as_str())]
            }
        }
        MultinameInfo::Multiname { name, ns_set } | MultinameInfo::MultinameA { name, ns_set } => {
            let Some(lname) = abc.cpool.get_string(*name).ok().flatten() else {
                return Vec::new();
            };
            let mut out = Vec::new();
            if let Ok(Some(set)) = abc.cpool.get_ns_set(*ns_set) {
                for &ns_idx in set.as_slice() {
                    if let Ok(Some(ns)) = abc.cpool.get_namespace(ns_idx) {
                        let uri = abc
                            .cpool
                            .get_string(ns.name)
                            .ok()
                            .flatten()
                            .map(|s| s.as_str())
                            .unwrap_or("");
                        if uri.is_empty() {
                            out.push(lname.as_str().to_owned());
                        } else {
                            out.push(format!("{uri}.{}", lname.as_str()));
                        }
                    }
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

// ============================================================================
// AVM1 CFG Bytecode Cross-Reference Extraction
// ============================================================================

#[derive(Clone, Debug)]
enum Avm1StackVal {
    Str(AbsUrlStr),
    Int(i32),
    Closure,
    Other,
}

fn decode_avm1_str_for_movie(movie: &MovieSnapshot, s: &Avm1String) -> String {
    if movie.container.header.version <= 5 {
        movie.legacy_codepage.decode_display(s.raw_bytes())
    } else {
        match std::str::from_utf8(s.raw_bytes()) {
            Ok(utf8) => utf8.to_owned(),
            Err(_) => s.as_str().to_owned(),
        }
    }
}

impl Avm1StackVal {
    fn as_exact_str(&self) -> Option<&str> {
        match self {
            Self::Str(AbsUrlStr::Exact(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_url_candidate(&self) -> Option<String> {
        match self {
            Self::Str(u) => u.as_url_candidate(),
            _ => None,
        }
    }

    fn as_count(&self) -> Option<usize> {
        match self {
            Self::Int(v) if *v >= 0 && *v <= 128 => Some(*v as usize),
            _ => None,
        }
    }
}

pub(crate) fn find_movie_fallback_cpool(movie: &MovieSnapshot) -> Vec<Avm1String> {
    let mut best: Vec<Avm1String> = Vec::new();
    for cl in &movie.avm1_clusters {
        if let Some(ref cfg) = cl.cfg {
            for dec in cfg.instructions.values() {
                if let Action::ConstantPool(ref p) = dec.action {
                    if p.len() > best.len() {
                        best = p.clone();
                    }
                }
            }
        }
    }
    best
}

fn extract_as2_unit_edges(
    movie: &MovieSnapshot,
    unit_id: As2UnitId,
    export_lookup: &ExportLookup,
    instance_lookup: &InstanceNameLookup,
    text_var_lookup: &TextVarLookup,
    movie_fallback_cpool: &[Avm1String],
    ctx: &XrefExtractContext<'_>,
) -> (Vec<XrefEdge>, Vec<XrefDepKey>) {
    let Some(unit) = movie.as2_units.get(unit_id.0 as usize) else {
        return (Vec::new(), Vec::new());
    };
    let Some(cluster) = movie.avm1_clusters.get(unit.cluster_idx) else {
        return (Vec::new(), Vec::new());
    };
    let Some(entry) = cluster.entries.get(unit.entry_idx) else {
        return (Vec::new(), Vec::new());
    };
    let Some(ref cfg) = cluster.cfg else {
        return (Vec::new(), Vec::new());
    };

    let from_node = XrefNodeId::As2Unit(movie.movie_id, unit_id);
    let mut edges = Vec::new();
    let mut deps = Vec::new();

    // Collect reachable instruction offsets for this entry (BFS over `folded_edges` + nested function bodies).
    let reachable_pcs = collect_entry_reachable_pcs(cfg, entry.entry_offset);

    // Seed active ConstantPool from de-flattened trace if present, else movie-wide fallback.
    let de_cpool = cfg
        .deflattened_entries
        .get(&entry.entry_offset)
        .filter(|d| !d.initial_cpool.is_empty())
        .map(|d| d.initial_cpool.clone());
    let mut using_fallback_cpool = de_cpool.is_none();
    let mut active_cpool: Vec<Avm1String> =
        de_cpool.unwrap_or_else(|| movie_fallback_cpool.to_vec());

    let mut stack: Vec<Avm1StackVal> = Vec::with_capacity(16);
    // `(body_end_pc, pushes_closure_on_outer_stack, saved_outer_stack)`
    let mut fn_saved_stacks: Vec<(u32, bool, Vec<Avm1StackVal>)> = Vec::new();

    for pc in reachable_pcs {
        while let Some(&(body_end, pushes_closure, _)) = fn_saved_stacks.last() {
            if pc >= body_end {
                let (_, _, mut outer_stack) = fn_saved_stacks.pop().expect("checked non-empty");
                if pushes_closure {
                    outer_stack.push(Avm1StackVal::Closure);
                }
                stack = outer_stack;
            } else {
                break;
            }
        }
        let Some(dec) = cfg.instructions.get(&pc) else {
            continue;
        };
        match &dec.action {
            Action::DefineFunction {
                name,
                params: _,
                code_size,
            } => {
                let fn_name = decode_avm1_str_for_movie(movie, name);
                let is_anon = fn_name.is_empty();
                if !is_anon {
                    edges.push(XrefEdge {
                        from: from_node.clone(),
                        to: XrefNodeId::As2Identifier(fn_name),
                        kind: XrefEdgeKind::WritesProp,
                        location_hint: Some("DefineFunction".to_owned()),
                    });
                }
                let body_end = dec.end_offset().saturating_add(u32::from(*code_size));
                if *code_size > 0 {
                    let saved = std::mem::take(&mut stack);
                    fn_saved_stacks.push((body_end, is_anon, saved));
                } else if is_anon {
                    stack.push(Avm1StackVal::Closure);
                }
            }
            Action::DefineFunction2(hdr) => {
                let fn_name = decode_avm1_str_for_movie(movie, &hdr.name);
                let is_anon = fn_name.is_empty();
                if !is_anon {
                    edges.push(XrefEdge {
                        from: from_node.clone(),
                        to: XrefNodeId::As2Identifier(fn_name),
                        kind: XrefEdgeKind::WritesProp,
                        location_hint: Some("DefineFunction2".to_owned()),
                    });
                }
                let body_end = dec.end_offset().saturating_add(u32::from(hdr.code_size));
                if hdr.code_size > 0 {
                    let saved = std::mem::take(&mut stack);
                    fn_saved_stacks.push((body_end, is_anon, saved));
                } else if is_anon {
                    stack.push(Avm1StackVal::Closure);
                }
            }
            Action::GotoLabel(lbl) => {
                let lbl_str = decode_avm1_str_for_movie(movie, lbl);
                if !lbl_str.is_empty() {
                    deps.push(XrefDepKey::MovieFrameLabel(
                        movie.movie_id,
                        cluster.timeline_owner,
                    ));
                    if let Some(tl) = movie.timelines.get(&cluster.timeline_owner) {
                        if tl.labels.iter().any(|l| l.name == lbl_str) {
                            edges.push(XrefEdge {
                                from: from_node.clone(),
                                to: XrefNodeId::Symbol(movie.movie_id, cluster.timeline_owner),
                                kind: XrefEdgeKind::ReadsProp,
                                location_hint: Some(format!("GotoLabel:{lbl_str}")),
                            });
                        }
                    }
                }
            }
            Action::ConstantPool(pool) => {
                active_cpool = pool.clone();
                using_fallback_cpool = false;
            }
            Action::Push(vals) => {
                for pv in vals {
                    let sv = match pv {
                        PushValue::String(s) => {
                            let st = decode_avm1_str_for_movie(movie, s);
                            if is_explicit_swf_url(&st) {
                                emit_external_load_edges(
                                    movie.movie_id,
                                    &from_node,
                                    &st,
                                    "as2_swf_literal",
                                    ctx,
                                    &mut edges,
                                );
                            }
                            Avm1StackVal::Str(AbsUrlStr::Exact(st))
                        }
                        PushValue::Constant8(i) => {
                            if using_fallback_cpool {
                                deps.push(XrefDepKey::MovieFallbackCpool(movie.movie_id));
                            }
                            if let Some(s) = active_cpool.get(usize::from(*i)) {
                                let st = decode_avm1_str_for_movie(movie, s);
                                if is_explicit_swf_url(&st) {
                                    emit_external_load_edges(
                                        movie.movie_id,
                                        &from_node,
                                        &st,
                                        "as2_swf_literal",
                                        ctx,
                                        &mut edges,
                                    );
                                }
                                Avm1StackVal::Str(AbsUrlStr::Exact(st))
                            } else {
                                Avm1StackVal::Other
                            }
                        }
                        PushValue::Constant16(i) => {
                            if using_fallback_cpool {
                                deps.push(XrefDepKey::MovieFallbackCpool(movie.movie_id));
                            }
                            if let Some(s) = active_cpool.get(usize::from(*i)) {
                                let st = decode_avm1_str_for_movie(movie, s);
                                if is_explicit_swf_url(&st) {
                                    emit_external_load_edges(
                                        movie.movie_id,
                                        &from_node,
                                        &st,
                                        "as2_swf_literal",
                                        ctx,
                                        &mut edges,
                                    );
                                }
                                Avm1StackVal::Str(AbsUrlStr::Exact(st))
                            } else {
                                Avm1StackVal::Other
                            }
                        }
                        PushValue::Int(v) => Avm1StackVal::Int(*v),
                        PushValue::Double(bits) => {
                            let f = f64::from_bits(*bits);
                            if f.fract() == 0.0 && (0.0..=128.0).contains(&f) {
                                Avm1StackVal::Int(f as i32)
                            } else {
                                Avm1StackVal::Other
                            }
                        }
                        PushValue::Float(bits) => {
                            let f = f32::from_bits(*bits);
                            if f.fract() == 0.0 && (0.0..=128.0).contains(&f) {
                                Avm1StackVal::Int(f as i32)
                            } else {
                                Avm1StackVal::Other
                            }
                        }
                        _ => Avm1StackVal::Other,
                    };
                    stack.push(sv);
                    if stack.len() > 64 {
                        stack.remove(0);
                    }
                }
            }
            Action::Pop => {
                stack.pop();
            }
            Action::PushDuplicate => {
                if let Some(top) = stack.last().cloned() {
                    stack.push(top);
                }
            }
            Action::StackSwap => {
                let len = stack.len();
                if len >= 2 {
                    stack.swap(len - 1, len - 2);
                }
            }
            Action::Add | Action::Add2 | Action::StringAdd => {
                let rhs = stack.pop().unwrap_or(Avm1StackVal::Other);
                let lhs = stack.pop().unwrap_or(Avm1StackVal::Other);
                let res = match (lhs, rhs) {
                    (Avm1StackVal::Str(a), Avm1StackVal::Str(b)) => Avm1StackVal::Str(a.concat(&b)),
                    (Avm1StackVal::Str(a), _) => Avm1StackVal::Str(a.concat(&AbsUrlStr::Unknown)),
                    (_, Avm1StackVal::Str(b)) => Avm1StackVal::Str(AbsUrlStr::Unknown.concat(&b)),
                    _ => Avm1StackVal::Other,
                };
                stack.push(res);
            }
            Action::GetVariable => {
                if let Some(name_v) = stack.pop() {
                    if let Some(var_name) = name_v.as_exact_str() {
                        emit_as2_var_access(
                            movie.movie_id,
                            cluster.timeline_owner,
                            &from_node,
                            var_name,
                            false,
                            instance_lookup,
                            text_var_lookup,
                            &mut edges,
                            &mut deps,
                        );
                    }
                }
                stack.push(Avm1StackVal::Other);
            }
            Action::SetVariable | Action::DefineLocal => {
                let val = stack.pop();
                let is_fn = matches!(val, Some(Avm1StackVal::Closure));
                if let Some(name_v) = stack.pop() {
                    if let Some(var_name) = name_v.as_exact_str() {
                        emit_as2_var_access(
                            movie.movie_id,
                            cluster.timeline_owner,
                            &from_node,
                            var_name,
                            true,
                            instance_lookup,
                            text_var_lookup,
                            &mut edges,
                            &mut deps,
                        );
                        if is_fn && !var_name.is_empty() {
                            edges.push(XrefEdge {
                                from: from_node.clone(),
                                to: XrefNodeId::As2Identifier(var_name.to_owned()),
                                kind: XrefEdgeKind::WritesProp,
                                location_hint: Some("DefineFunction".to_owned()),
                            });
                        }
                    }
                }
            }
            Action::GetMember => {
                let prop_v = stack.pop();
                let _obj_v = stack.pop();
                if let Some(prop_name) = prop_v.as_ref().and_then(Avm1StackVal::as_exact_str) {
                    emit_as2_var_access(
                        movie.movie_id,
                        cluster.timeline_owner,
                        &from_node,
                        prop_name,
                        false,
                        instance_lookup,
                        text_var_lookup,
                        &mut edges,
                        &mut deps,
                    );
                }
                stack.push(Avm1StackVal::Other);
            }
            Action::SetMember => {
                let val = stack.pop();
                let is_fn = matches!(val, Some(Avm1StackVal::Closure));
                let prop_v = stack.pop();
                let _obj = stack.pop();
                if let Some(prop_name) = prop_v.as_ref().and_then(Avm1StackVal::as_exact_str) {
                    emit_as2_var_access(
                        movie.movie_id,
                        cluster.timeline_owner,
                        &from_node,
                        prop_name,
                        true,
                        instance_lookup,
                        text_var_lookup,
                        &mut edges,
                        &mut deps,
                    );
                    if is_fn && !prop_name.is_empty() {
                        edges.push(XrefEdge {
                            from: from_node.clone(),
                            to: XrefNodeId::As2Identifier(prop_name.to_owned()),
                            kind: XrefEdgeKind::WritesProp,
                            location_hint: Some("DefineFunction".to_owned()),
                        });
                    }
                }
            }
            Action::CallFunction => {
                let fn_v = stack.pop();
                let nargs_v = stack.pop();
                let nargs = nargs_v.as_ref().and_then(Avm1StackVal::as_count).unwrap_or(0);
                let mut args = Vec::with_capacity(nargs);
                for _ in 0..nargs {
                    if let Some(a) = stack.pop() {
                        args.push(a);
                    }
                }
                if let Some(fn_name) = fn_v.as_ref().and_then(Avm1StackVal::as_exact_str) {
                    edges.push(XrefEdge {
                        from: from_node.clone(),
                        to: XrefNodeId::As2Identifier(fn_name.to_owned()),
                        kind: XrefEdgeKind::CallsMethod,
                        location_hint: Some("CallFunction".to_owned()),
                    });
                    handle_as2_special_call(
                        movie.movie_id,
                        &from_node,
                        fn_name,
                        &args,
                        export_lookup,
                        ctx,
                        &mut edges,
                        &mut deps,
                    );
                }
                stack.push(Avm1StackVal::Other);
            }
            Action::CallMethod => {
                let mname_v = stack.pop();
                let _obj = stack.pop();
                let nargs_v = stack.pop();
                let nargs = nargs_v.as_ref().and_then(Avm1StackVal::as_count).unwrap_or(0);
                let mut args = Vec::with_capacity(nargs);
                for _ in 0..nargs {
                    if let Some(a) = stack.pop() {
                        args.push(a);
                    }
                }
                if let Some(mname) = mname_v
                    .as_ref()
                    .and_then(Avm1StackVal::as_exact_str)
                    .filter(|s| !s.is_empty())
                {
                    edges.push(XrefEdge {
                        from: from_node.clone(),
                        to: XrefNodeId::As2Identifier(mname.to_owned()),
                        kind: XrefEdgeKind::CallsMethod,
                        location_hint: Some("CallMethod".to_owned()),
                    });
                    handle_as2_special_call(
                        movie.movie_id,
                        &from_node,
                        mname,
                        &args,
                        export_lookup,
                        ctx,
                        &mut edges,
                        &mut deps,
                    );
                }
                stack.push(Avm1StackVal::Other);
            }
            Action::NewObject => {
                let cls_v = stack.pop();
                let nargs_v = stack.pop();
                let nargs = nargs_v.as_ref().and_then(Avm1StackVal::as_count).unwrap_or(0);
                for _ in 0..nargs {
                    stack.pop();
                }
                if let Some(cname) = cls_v.as_ref().and_then(Avm1StackVal::as_exact_str) {
                    edges.push(XrefEdge {
                        from: from_node.clone(),
                        to: XrefNodeId::As2Identifier(cname.to_owned()),
                        kind: XrefEdgeKind::Instantiates,
                        location_hint: Some("NewObject".to_owned()),
                    });
                }
                stack.push(Avm1StackVal::Other);
            }
            Action::NewMethod => {
                let mname_v = stack.pop();
                let _obj = stack.pop();
                let nargs_v = stack.pop();
                let nargs = nargs_v.as_ref().and_then(Avm1StackVal::as_count).unwrap_or(0);
                for _ in 0..nargs {
                    stack.pop();
                }
                if let Some(mname) = mname_v
                    .as_ref()
                    .and_then(Avm1StackVal::as_exact_str)
                    .filter(|s| !s.is_empty())
                {
                    edges.push(XrefEdge {
                        from: from_node.clone(),
                        to: XrefNodeId::As2Identifier(mname.to_owned()),
                        kind: XrefEdgeKind::Instantiates,
                        location_hint: Some("NewMethod".to_owned()),
                    });
                }
                stack.push(Avm1StackVal::Other);
            }
            Action::GetUrl { url, target: _ } => {
                let decoded_u = decode_avm1_str_for_movie(movie, url);
                let u = decoded_u.trim();
                if is_resource_url_like(u) {
                    emit_external_load_edges(
                        movie.movie_id,
                        &from_node,
                        u,
                        "GetUrl",
                        ctx,
                        &mut edges,
                    );
                }
            }
            Action::GetUrl2(flags) => {
                let _target = stack.pop();
                let url_v = stack.pop();
                if let Some(url) = url_v.as_ref().and_then(Avm1StackVal::as_url_candidate) {
                    let hint = if flags.load_variables() {
                        "loadVariables"
                    } else if flags.load_target() {
                        "loadMovie"
                    } else {
                        "GetUrl2"
                    };
                    emit_external_load_edges(
                        movie.movie_id,
                        &from_node,
                        &url,
                        hint,
                        ctx,
                        &mut edges,
                    );
                }
            }
            Action::Jump(_) | Action::If(_) | Action::Return | Action::Throw | Action::End => {
                stack.clear();
            }
            _ => {}
        }
    }

    (edges, deps)
}

pub(crate) fn collect_entry_reachable_pcs(cfg: &afdec_avm1::Avm1Cfg, entry_offset: u32) -> Vec<u32> {
    let mut visited = FxHashSet::default();
    let mut queue = VecDeque::new();
    let mut pcs = Vec::new();

    if cfg.instructions.contains_key(&entry_offset) {
        visited.insert(entry_offset);
        queue.push_back(entry_offset);
    }

    while let Some(pc) = queue.pop_front() {
        pcs.push(pc);
        if let Some(dec) = cfg.instructions.get(&pc) {
            // Also enter nested DefineFunction / DefineFunction2 / With / Try bodies
            if matches!(
                dec.action,
                Action::DefineFunction { .. } | Action::DefineFunction2(_)
            ) {
                let body_start = dec.end_offset();
                if cfg.instructions.contains_key(&body_start) && visited.insert(body_start) {
                    queue.push_back(body_start);
                }
            }
        }
        if let Some(succs) = cfg.folded_edges.get(&pc) {
            for &s in succs {
                if cfg.instructions.contains_key(&s) && visited.insert(s) {
                    queue.push_back(s);
                }
            }
        }
    }

    pcs.sort_unstable();
    pcs
}

#[allow(clippy::too_many_arguments)]
fn emit_as2_var_access(
    movie_id: MovieId,
    timeline_owner: CharacterId,
    from_node: &XrefNodeId,
    var_name: &str,
    is_write: bool,
    instance_lookup: &InstanceNameLookup,
    text_var_lookup: &TextVarLookup,
    edges: &mut Vec<XrefEdge>,
    deps: &mut Vec<XrefDepKey>,
) {
    if var_name.is_empty() {
        return;
    }
    let kind = if is_write {
        XrefEdgeKind::WritesProp
    } else {
        XrefEdgeKind::ReadsProp
    };
    edges.push(XrefEdge {
        from: from_node.clone(),
        to: XrefNodeId::As2Identifier(var_name.to_owned()),
        kind,
        location_hint: None,
    });

    // Bridge DisplayList child instance names (preferring owning timeline, falling back to movie-wide)
    deps.push(XrefDepKey::MovieInstanceName(
        movie_id,
        norm_lookup_key(var_name, instance_lookup.case_insensitive),
    ));
    for child_id in instance_lookup.lookup(Some(timeline_owner), var_name) {
        edges.push(XrefEdge {
            from: from_node.clone(),
            to: XrefNodeId::Symbol(movie_id, child_id),
            kind,
            location_hint: Some(format!("instance:{var_name}")),
        });
    }

    // Bridge `DefineEditText.variable_name` -> `XrefEdgeKind::BindsTextVar`!
    let leaf = extract_var_leaf(var_name);
    if !leaf.is_empty() {
        deps.push(XrefDepKey::MovieTextVar(
            movie_id,
            norm_lookup_key(leaf, text_var_lookup.case_insensitive),
        ));
    }
    let rw_hint = if is_write { "write" } else { "read" };
    for (edit_char_id, raw_var) in text_var_lookup.lookup(timeline_owner, var_name) {
        edges.push(XrefEdge {
            from: from_node.clone(),
            to: XrefNodeId::TextVariable(movie_id, edit_char_id, raw_var.clone()),
            kind: XrefEdgeKind::BindsTextVar,
            location_hint: Some(rw_hint.to_owned()),
        });
        edges.push(XrefEdge {
            from: from_node.clone(),
            to: XrefNodeId::Symbol(movie_id, edit_char_id),
            kind: XrefEdgeKind::BindsTextVar,
            location_hint: Some(format!("{rw_hint} {raw_var}")),
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_as2_special_call(
    movie_id: MovieId,
    from_node: &XrefNodeId,
    fn_name: &str,
    args: &[Avm1StackVal],
    export_lookup: &ExportLookup,
    ctx: &XrefExtractContext<'_>,
    edges: &mut Vec<XrefEdge>,
    deps: &mut Vec<XrefDepKey>,
) {
    let lower = fn_name.to_ascii_lowercase();
    if lower == "attachmovie" || lower == "attachsound" || lower == "loadbitmap" {
        if let Some(linkage) = args.first().and_then(Avm1StackVal::as_exact_str) {
            deps.push(XrefDepKey::MovieExportName(
                movie_id,
                linkage.to_ascii_lowercase(),
            ));
            for char_id in export_lookup.lookup(linkage) {
                edges.push(XrefEdge {
                    from: from_node.clone(),
                    to: XrefNodeId::Symbol(movie_id, *char_id),
                    kind: XrefEdgeKind::Instantiates,
                    location_hint: Some(format!("{fn_name}(\"{linkage}\")")),
                });
            }
        }
    } else if matches!(
        lower.as_str(),
        "loadmovie"
            | "loadmovienum"
            | "loadclip"
            | "loadvariables"
            | "loadvariablesnum"
            | "load"
            | "loadsound"
    ) {
        if let Some(url) = args.first().and_then(Avm1StackVal::as_url_candidate) {
            emit_external_load_edges(movie_id, from_node, &url, fn_name, ctx, edges);
        }
    } else {
        // Also inspect any argument that is an explicit `.swf` URL (covers custom loader wrapper functions!)
        for a in args {
            if let Some(s) = a.as_exact_str() {
                if is_explicit_swf_url(s) {
                    emit_external_load_edges(movie_id, from_node, s, fn_name, ctx, edges);
                }
            }
        }
    }
}

fn emit_external_load_edges(
    caller_movie: MovieId,
    from_node: &XrefNodeId,
    raw_url: &str,
    hint: &str,
    ctx: &XrefExtractContext<'_>,
    edges: &mut Vec<XrefEdge>,
) {
    let norm = normalize_url_key(raw_url);
    if norm.is_empty() {
        return;
    }
    edges.push(XrefEdge {
        from: from_node.clone(),
        to: XrefNodeId::ExternalUrl(norm.clone()),
        kind: XrefEdgeKind::LoadsExternalSwf,
        location_hint: Some(hint.to_owned()),
    });
    if let Some(target_movie) = (ctx.resolve_url_to_movie)(caller_movie, &norm) {
        edges.push(XrefEdge {
            from: from_node.clone(),
            to: XrefNodeId::Movie(target_movie),
            kind: XrefEdgeKind::LoadsExternalSwf,
            location_hint: Some(format!("{hint}:{norm}")),
        });
    }
}

// ============================================================================
// Lookup & URL Normalization Helpers
// ============================================================================

struct ExportLookup {
    case_insensitive: bool,
    map: FxHashMap<String, Vec<CharacterId>>,
}

impl ExportLookup {
    fn lookup(&self, name: &str) -> &[CharacterId] {
        let key = if self.case_insensitive {
            name.to_ascii_lowercase()
        } else {
            name.to_owned()
        };
        self.map.get(&key).map(Vec::as_slice).unwrap_or(&[])
    }
}

fn build_export_lookup(movie: &MovieSnapshot, case_insensitive: bool) -> ExportLookup {
    let mut map: FxHashMap<String, Vec<CharacterId>> = FxHashMap::default();
    let mut insert = |name: &str, id: CharacterId| {
        let key = if case_insensitive {
            name.to_ascii_lowercase()
        } else {
            name.to_owned()
        };
        let v = map.entry(key).or_default();
        if !v.contains(&id) {
            v.push(id);
        }
    };
    for (&cid, names) in &movie.as2_exports {
        for n in names {
            insert(n, cid);
        }
    }
    for (&cid, (_, imp_name)) in &movie.imports {
        insert(imp_name, cid);
    }
    ExportLookup {
        case_insensitive,
        map,
    }
}

struct InstanceNameLookup {
    case_insensitive: bool,
    by_owner: FxHashMap<(CharacterId, String), Vec<CharacterId>>,
    global: FxHashMap<String, Vec<CharacterId>>,
}

impl InstanceNameLookup {
    fn lookup(&self, owner: Option<CharacterId>, name: &str) -> Vec<CharacterId> {
        let key = if self.case_insensitive {
            name.to_ascii_lowercase()
        } else {
            name.to_owned()
        };
        if let Some(o) = owner {
            if let Some(v) = self.by_owner.get(&(o, key.clone())) {
                return v.clone();
            }
        }
        self.global.get(&key).cloned().unwrap_or_default()
    }
}

fn build_instance_name_lookup(movie: &MovieSnapshot, case_insensitive: bool) -> InstanceNameLookup {
    let mut by_owner: FxHashMap<(CharacterId, String), Vec<CharacterId>> = FxHashMap::default();
    let mut global: FxHashMap<String, Vec<CharacterId>> = FxHashMap::default();
    let mut record = |owner: CharacterId, iname: &str, cid: CharacterId| {
        if iname.is_empty() {
            return;
        }
        let key = if case_insensitive {
            iname.to_ascii_lowercase()
        } else {
            iname.to_owned()
        };
        let ob = by_owner.entry((owner, key.clone())).or_default();
        if !ob.contains(&cid) {
            ob.push(cid);
        }
        let gb = global.entry(key).or_default();
        if !gb.contains(&cid) {
            gb.push(cid);
        }
    };
    for (&owner, tl) in &*movie.timelines {
        for tr in &tl.tracks {
            if tr.character_id.is_stage() {
                continue;
            }
            if let Some(ref iname) = tr.instance_name {
                record(owner, iname, tr.character_id);
            }
            for kf in &tr.keyframes {
                if let Some(ref ov) = kf.name_override {
                    record(owner, ov, tr.character_id);
                }
            }
        }
    }
    InstanceNameLookup {
        case_insensitive,
        by_owner,
        global,
    }
}

struct TextVarLookup {
    case_insensitive: bool,
    /// Scoped lookup: `(parent_timeline_owner, var_key) -> Vec<(edit_char_id, raw_var)>`
    by_owner: FxHashMap<(CharacterId, String), Vec<(CharacterId, String)>>,
    /// Movie-wide fallback: `var_key -> Vec<(edit_char_id, raw_var)>`
    global: FxHashMap<String, Vec<(CharacterId, String)>>,
}

impl TextVarLookup {
    fn lookup(&self, timeline_owner: CharacterId, var_name: &str) -> Vec<(CharacterId, String)> {
        let leaf = extract_var_leaf(var_name);
        if leaf.is_empty() {
            return Vec::new();
        }
        let key = if self.case_insensitive {
            leaf.to_ascii_lowercase()
        } else {
            leaf.to_owned()
        };

        // 1. Prefer exact DefineEditText symbols instantiated on the same timeline as the script.
        if let Some(scoped) = self.by_owner.get(&(timeline_owner, key.clone())) {
            return scoped.clone();
        }

        // 2. Movie-wide fallback (e.g. `_root.goldTxt` updated from Stage or sibling script).
        // Avoid Cartesian explosion on 1-character local loop variables (`i`, `a`, `x`) unless
        // the DefineEditText explicitly bound a qualified root/global path.
        let Some(all) = self.global.get(&key) else {
            return Vec::new();
        };
        let is_short_generic =
            leaf.len() == 1 && !var_name.contains('.') && !var_name.contains(':');
        let mut out = Vec::new();
        for (cid, raw_var) in all {
            if is_short_generic && !raw_var.contains('.') && !raw_var.contains(':') {
                continue;
            }
            out.push((*cid, raw_var.clone()));
            if out.len() >= 16 {
                break;
            }
        }
        out
    }
}

fn build_text_var_lookup(movie: &MovieSnapshot, case_insensitive: bool) -> TextVarLookup {
    let mut by_owner: FxHashMap<(CharacterId, String), Vec<(CharacterId, String)>> =
        FxHashMap::default();
    let mut global: FxHashMap<String, Vec<(CharacterId, String)>> = FxHashMap::default();

    let mut char_to_owners: FxHashMap<CharacterId, Vec<CharacterId>> = FxHashMap::default();
    for (&owner, tl) in &*movie.timelines {
        for tr in &tl.tracks {
            let owners = char_to_owners.entry(tr.character_id).or_default();
            if !owners.contains(&owner) {
                owners.push(owner);
            }
        }
    }

    for (cid, raw_var, leaf) in &movie.edit_text_vars {
        for cand in [raw_var.as_str(), leaf.as_str()] {
            if cand.is_empty() {
                continue;
            }
            let key = if case_insensitive {
                cand.to_ascii_lowercase()
            } else {
                cand.to_owned()
            };
            let entry = (*cid, raw_var.clone());
            let g_bucket = global.entry(key.clone()).or_default();
            if !g_bucket.contains(&entry) {
                g_bucket.push(entry.clone());
            }
            if let Some(owners) = char_to_owners.get(cid) {
                for &owner in owners {
                    let s_bucket = by_owner.entry((owner, key.clone())).or_default();
                    if !s_bucket.contains(&entry) {
                        s_bucket.push(entry.clone());
                    }
                }
            }
        }
    }
    TextVarLookup {
        case_insensitive,
        by_owner,
        global,
    }
}

/// Extracts the leaf variable identifier from paths like `"_root.goldTxt"` or `"/:goldTxt"`.
pub(crate) fn extract_var_leaf(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some((_, tail)) = trimmed.rsplit_once(':') {
        return tail.trim();
    }
    if let Some((_, tail)) = trimmed.rsplit_once('.') {
        return tail.trim();
    }
    trimmed
}

/// Normalizes a relative SWF/resource URL (strips `?query` & `#frag`, unifies `/`, cleans `./` and `..`).
pub fn normalize_url_key(raw: &str) -> String {
    let trimmed = raw.trim();
    let without_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    let unified = without_query.replace('\\', "/");

    // Keep scheme prefix if remote HTTP(S) URL
    if unified.starts_with("http://") || unified.starts_with("https://") {
        return unified;
    }

    let mut parts: Vec<&str> = Vec::new();
    for seg in unified.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|&p| p != "..") {
                    parts.pop();
                } else {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

fn is_explicit_swf_url(s: &str) -> bool {
    let norm = normalize_url_key(s);
    if norm.len() < 5 || norm.contains(' ') || norm.contains('\n') || norm.contains('\r') {
        return false;
    }
    let lower = norm.to_ascii_lowercase();
    if lower.starts_with("javascript:") || lower.starts_with("fscommand:") || lower.starts_with("mailto:") {
        return false;
    }
    if let Some(stem) = lower.strip_suffix(".swf") {
        !stem.is_empty() && !stem.ends_with('/') && !stem.ends_with('.')
    } else {
        false
    }
}

fn is_resource_url_like(s: &str) -> bool {
    let norm = normalize_url_key(s);
    if norm.len() < 4 || norm.contains('\n') || norm.contains('\r') {
        return false;
    }
    let lower = norm.to_ascii_lowercase();
    if lower.starts_with("javascript:") || lower.starts_with("fscommand:") || lower.starts_with("mailto:") {
        return false;
    }
    lower.ends_with(".swf")
        || lower.ends_with(".xml")
        || lower.ends_with(".json")
        || lower.ends_with(".txt")
        || lower.ends_with(".mp3")
        || lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
}
