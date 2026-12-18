//! Cross-Code, Scene, UI Layout & Multi-SWF Impact Analysis and Intent Slicing Engine
//! (`crates/afdec-graph/src/impact.rs` — P1-2 & P2-1 Analysis Core).
//!
//! Given any [`AfdecUri`] (AS3 class/member, AS2 script unit, Symbol, Stage, or Asset) and/or
//! intent clues (identifier/field/text-variable keywords + numeric capacity/attribute constants
//! such as `30`), [`analyze_impact`] produces a deterministic, end-to-end semantic slice across:
//! 1. **Dual-VM Code Dataflow & Structural Roles ([`ImpactRole`])**:
//!    - [`ImpactRole::ConstantOrFieldDefinition`]
//!    - [`ImpactRole::CollectionOrSlotAllocation`]
//!    - [`ImpactRole::BoundaryPredicate`]
//!    - [`ImpactRole::LoopIterationBound`]
//!    - [`ImpactRole::SerializationOrPersistence`]
//!    - [`ImpactRole::CallersAndOverrides`] (including subclass/interface polymorphic contract risks)
//! 2. **Scene, UI Grid Regularity & 9-Slice Background Coupling**:
//!    - Bound [`SymbolCard`]s, parent `DefineSprite` containers, automatic 1D/2D repeated-instance
//!      grid detection (`rows`, `cols`, `col_spacing_px`, `row_spacing_px`, capacity correlation),
//!      sibling/container `DefineScalingGrid` 9-slice coupling, and referenced bitmap/vector/font/binary assets.
//! 3. **Cross-SWF Impact Boundary**:
//!    - `ImportAssets`, `LoadsExternalSwf`, and cross-movie `ApplicationDomain` dependencies plus
//!      concrete cross-file breakage risk advisories.

use crate::domain::DomainMemberKind;
use crate::error::GraphError;
use crate::movie::{MovieSnapshot, VmKind};
use crate::symbol::{compute_symbol_bounds, SymbolCard, SymbolKind};
use crate::timeline::{TimelineModel, TimelineTrack};
use crate::workspace::WorkspaceGraph;
use crate::xref::{XrefDirection, XrefEdgeKind, XrefNodeId, XrefQuery};
use afdec_avm1::ast::{
    As2Item, As2Program, BinaryOp as As2BinaryOp, ClassMember as As2ClassMember, Expr as As2Expr,
    FnDecl as As2FnDecl, ForInBinding as As2ForInBinding, ForInit as As2ForInit,
    NumberLit as As2NumberLit, ObjectKey as As2ObjectKey, Stmt as As2Stmt,
};
use afdec_avm1::lift::lift_cluster_entry;
use afdec_avm1::printer::{print_as2_expr, print_as2_stmt};
use afdec_avm2::ast::{
    BinaryOp as As3BinaryOp, ClassDecl as As3ClassDecl, ClassMember as As3ClassMember,
    CompilationUnit, Expr as As3Expr, FieldDecl as As3FieldDecl, ForInBinding as As3ForInBinding,
    MethodDecl as As3MethodDecl, MethodKind as As3MethodKind, ObjectKey as As3ObjectKey,
    PropName as As3PropName, Stmt as As3Stmt, TopLevelDecl, TypeRef as As3TypeRef,
};
use afdec_avm2::lift::{extract_qname_parts, lift_class};
use afdec_avm2::pool::ConstantKind;
use afdec_avm2::printer::{print_class_member_in_unit, print_expr, print_stmt};
use afdec_avm2::{AbcFileSnapshot, ResolvedClassId, TraitData};
use afdec_core::{
    AfdecUri, AssetUriKind, CharacterId, CodeUri, EntityTarget, Matrix2D, MovieId, Rect, RectPx,
    SymbolTarget, SymbolUri,
};
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const fn default_max_hops() -> u8 {
    3
}

const fn default_true() -> bool {
    true
}

/// Semantic role of a code location discovered within an impact/intent slice.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ImpactRole {
    /// Constant or field declaration / initialization defining capacity or key attributes.
    ConstantOrFieldDefinition,
    /// Collection or slot container construction (`new Array(N)`, `new Vector.<T>(N)`, or init loop allocation).
    CollectionOrSlotAllocation,
    /// Capacity-full or bounds-check predicate (`>= 30`, `== MAX_SLOTS`, `< capacity`).
    BoundaryPredicate,
    /// Upper/lower bound of a `for` / `while` / `do-while` loop iterating over slots or sub-components.
    LoopIterationBound,
    /// Persistence, save-data, or wire-protocol coupling (`SharedObject`, `ByteArray`, JSON/XML/socket I/O).
    SerializationOrPersistence,
    /// Upstream caller, downstream callee, or base/subclass/interface method override.
    CallersAndOverrides,
}

/// Input query for [`analyze_impact`].
///
/// Supports seeding from an explicit [`AfdecUri`], intent keywords (field/method/class/export/text-var
/// names), numeric constant clues (e.g. `30`), or any combination thereof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ImpactQuery {
    /// Optional primary target URI (`as3/...`, `as2/...`, `symbol/...`, `stage`, `asset/...`, `binary/...`).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub seed_uri: Option<AfdecUri>,
    /// Optional identifier / text-variable / linkage intent keywords (e.g. `["MAX_SLOTS", "bag", "slot"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keywords: Vec<String>,
    /// Optional integer constant clues associated with the intent (e.g. `[30]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub numeric_clues: Vec<i64>,
    /// Optional movie alias restriction; when `None`, analyzes across all mounted SWFs in the workspace.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub movie_filter: Option<String>,
    /// Multi-hop `XrefGraph` expansion depth from resolved seed nodes (default `3`).
    #[serde(default = "default_max_hops")]
    pub max_hops: u8,
    /// Whether keyword matching is case-insensitive (default `true`).
    #[serde(default = "default_true")]
    pub case_insensitive_keywords: bool,
}

impl Default for ImpactQuery {
    fn default() -> Self {
        Self {
            seed_uri: None,
            keywords: Vec::new(),
            numeric_clues: Vec::new(),
            movie_filter: None,
            max_hops: default_max_hops(),
            case_insensitive_keywords: true,
        }
    }
}

impl ImpactQuery {
    /// Creates an [`ImpactQuery`] seeded from a single [`AfdecUri`].
    pub fn from_uri(uri: AfdecUri) -> Self {
        Self {
            seed_uri: Some(uri),
            ..Self::default()
        }
    }

    /// Creates an [`ImpactQuery`] seeded from intent keywords and numeric constant clues.
    pub fn from_intent<I, S, N>(keywords: I, numeric_clues: N) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
        N: IntoIterator<Item = i64>,
    {
        Self {
            keywords: keywords
                .into_iter()
                .map(Into::into)
                .filter(|s| !s.trim().is_empty())
                .collect(),
            numeric_clues: numeric_clues.into_iter().collect(),
            ..Self::default()
        }
    }

    /// Attaches an explicit seed [`AfdecUri`].
    pub fn with_uri(mut self, uri: AfdecUri) -> Self {
        self.seed_uri = Some(uri);
        self
    }

    /// Appends intent keywords.
    pub fn with_keywords<I, S>(mut self, keywords: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for kw in keywords {
            let s = kw.into();
            if !s.trim().is_empty() {
                self.keywords.push(s);
            }
        }
        self
    }

    /// Appends a single numeric constant clue.
    pub fn with_numeric_clue(mut self, value: i64) -> Self {
        if !self.numeric_clues.contains(&value) {
            self.numeric_clues.push(value);
        }
        self
    }

    /// Restricts analysis to a specific movie alias (while still reporting cross-SWF boundaries).
    pub fn with_movie_filter(mut self, alias: impl Into<String>) -> Self {
        self.movie_filter = Some(alias.into());
        self
    }

    /// Sets the `XrefGraph` BFS expansion hop limit.
    pub fn with_max_hops(mut self, max_hops: u8) -> Self {
        self.max_hops = max_hops.max(1);
        self
    }
}

/// Structured code-level impact hit classified into an [`ImpactRole`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ImpactCodeHit {
    pub uri: CodeUri,
    pub movie: String,
    pub vm: VmKind,
    pub role: ImpactRole,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub member_or_symbol: Option<String>,
    pub snippet: String,
    pub evidence: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matched_clues: Vec<String>,
    /// `true` when changing this method's signature would violate a base-class, subclass override,
    /// interface implementation, or cross-SWF call contract.
    pub polymorphic_contract_risk: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contract_detail: Option<String>,
    /// `true` when this hit lives in a different SWF movie from the primary seed(s).
    pub cross_swf: bool,
}

/// Coupling between a repeated child grid layout and an enclosing/sibling background symbol
/// (particularly 9-slice `DefineScalingGrid` panels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CoupledBackgroundInfo {
    pub background_uri: SymbolUri,
    pub character_id: CharacterId,
    pub kind: SymbolKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scaling_grid_px: Option<RectPx>,
    pub has_nine_slice_grid: bool,
    pub encloses_grid: bool,
    pub coupling_note: String,
}

/// Automatically recognized 1D/2D grid arrangement of repeated child instances inside a container
/// (`Stage` or `DefineSprite`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GridLayoutCoupling {
    pub container_uri: SymbolUri,
    pub cell_symbol_uri: SymbolUri,
    pub cell_character_id: CharacterId,
    pub instance_count: usize,
    pub rows: usize,
    pub cols: usize,
    pub origin_px: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub col_spacing_px: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_spacing_px: Option<f64>,
    pub uniform_pitch: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_bounds_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name_pattern: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matches_capacity_clue: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coupled_backgrounds: Vec<CoupledBackgroundInfo>,
}

/// Scene/UI symbol entry included in the impact slice along with its container hierarchy and grid layouts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ImpactSymbolSlice {
    pub card: SymbolCard,
    pub inclusion_reason: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parent_containers: Vec<SymbolUri>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_text_variables: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub grid_layouts: Vec<GridLayoutCoupling>,
}

/// Leaf multimedia, vector, font, or binary asset referenced by the impact slice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ImpactAssetRef {
    pub uri: AfdecUri,
    pub symbol_uri: SymbolUri,
    pub movie: String,
    pub character_id: CharacterId,
    pub kind: SymbolKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub referenced_by: Vec<SymbolUri>,
}

/// Classification of cross-SWF breakage risks surfaced by [`analyze_impact`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CrossSwfRiskKind {
    /// Exported symbol linkage (`ExportAssets` / `SymbolClass`) imported by another SWF via `ImportAssets`.
    ExportLinkageContract,
    /// Method or property accessed across SWFs through shared `ApplicationDomain`.
    CrossDomainMethodSignature,
    /// Class extended or interface implemented across distinct SWFs.
    CrossDomainInheritanceContract,
    /// `const` value shared or potentially compiler-inlined across multiple SWFs.
    InlinedConstantDesync,
    /// Runtime `Loader.load` / `loadMovie` external `.swf` dependency.
    DynamicSwfLoadCoupling,
}

/// Directed cross-SWF dependency edge involving at least one entity in the impact slice.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct CrossSwfLinkEdge {
    pub from_movie: String,
    pub to_movie: String,
    pub mechanism: String,
    pub from_entity: String,
    pub to_entity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Actionable warning describing how an edit in the slice could break another `.swf` file.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct CrossSwfBreakageRisk {
    pub kind: CrossSwfRiskKind,
    pub provider_movie: String,
    pub consumer_movie: String,
    pub target_entity: String,
    pub message: String,
}

/// Multi-SWF impact boundary summary.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CrossSwfImpactSummary {
    pub primary_movies: Vec<String>,
    pub affected_movies: Vec<String>,
    pub links: Vec<CrossSwfLinkEdge>,
    pub breakage_risks: Vec<CrossSwfBreakageRisk>,
}

/// Complete, deterministic impact analysis & intent slice report returned by [`analyze_impact`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ImpactAnalysisReport {
    pub resolved_seeds: Vec<AfdecUri>,
    pub effective_keywords: Vec<String>,
    pub effective_numeric_clues: Vec<i64>,
    pub code_hits: Vec<ImpactCodeHit>,
    pub symbols: Vec<ImpactSymbolSlice>,
    pub grid_layouts: Vec<GridLayoutCoupling>,
    pub assets: Vec<ImpactAssetRef>,
    pub cross_swf: CrossSwfImpactSummary,
}

impl ImpactAnalysisReport {
    /// Filters `code_hits` matching a specific [`ImpactRole`].
    pub fn hits_by_role(&self, role: ImpactRole) -> Vec<&ImpactCodeHit> {
        self.code_hits.iter().filter(|h| h.role == role).collect()
    }

    /// Returns `true` if at least one hit carries `role`.
    pub fn has_role(&self, role: ImpactRole) -> bool {
        self.code_hits.iter().any(|h| h.role == role)
    }

    /// Returns all affected SWF movie aliases (including primary and cross-SWF peers).
    pub fn affected_movie_aliases(&self) -> &[String] {
        &self.cross_swf.affected_movies
    }
}

// ============================================================================
// Internal Slice Context & Clue Matcher
// ============================================================================

#[derive(Default)]
struct ClueMatcher {
    case_insensitive: bool,
    keywords: Vec<String>,
    keywords_lower: Vec<String>,
    exact_identifiers: FxHashSet<String>,
    exact_identifiers_lower: FxHashSet<String>,
    explicit_numbers: FxHashSet<i64>,
    inferred_numbers: FxHashSet<i64>,
    /// Fields/variables discovered in Pass 1 as holding capacity-allocated collections (`_slots`, `items`).
    tracked_collections: FxHashSet<String>,
    tracked_collections_lower: FxHashSet<String>,
}

impl ClueMatcher {
    fn add_identifier(&mut self, ident: &str) {
        let trimmed = ident.trim();
        if trimmed.is_empty() {
            return;
        }
        self.exact_identifiers.insert(trimmed.to_owned());
        self.exact_identifiers_lower
            .insert(trimmed.to_ascii_lowercase());
    }

    fn add_inferred_number(&mut self, val: i64) {
        if val.unsigned_abs() >= 2 {
            self.inferred_numbers.insert(val);
        }
    }

    fn add_tracked_collection(&mut self, name: &str) {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            self.tracked_collections.insert(trimmed.to_owned());
            self.tracked_collections_lower
                .insert(trimmed.to_ascii_lowercase());
        }
    }

    fn matches_ident(&self, candidate: &str) -> Option<String> {
        let cand = candidate.trim();
        if cand.is_empty() {
            return None;
        }
        if self.exact_identifiers.contains(cand) {
            return Some(format!("ident:{cand}"));
        }
        let cand_lower = cand.to_ascii_lowercase();
        if self.case_insensitive && self.exact_identifiers_lower.contains(&cand_lower) {
            return Some(format!("ident:{cand}"));
        }

        let segments = split_identifier_tokens(cand);
        for (idx, kw) in self.keywords.iter().enumerate() {
            let kw_cmp = if self.case_insensitive {
                &self.keywords_lower[idx]
            } else {
                kw
            };
            let cand_cmp = if self.case_insensitive {
                cand_lower.as_str()
            } else {
                cand
            };
            if cand_cmp == kw_cmp {
                return Some(format!("keyword:{kw}"));
            }
            if segments.iter().any(|seg| {
                if self.case_insensitive {
                    seg.eq_ignore_ascii_case(kw)
                } else {
                    seg == kw
                }
            }) {
                return Some(format!("keyword:{kw}"));
            }
            if kw_cmp.len() >= 3 && cand_cmp.contains(kw_cmp.as_str()) {
                return Some(format!("keyword:{kw}"));
            }
        }
        None
    }

    fn matches_tracked_collection(&self, candidate: &str) -> bool {
        let cand = candidate.trim();
        if cand.is_empty() {
            return false;
        }
        self.tracked_collections.contains(cand)
            || (self.case_insensitive
                && self
                    .tracked_collections_lower
                    .contains(&cand.to_ascii_lowercase()))
    }

    fn matches_number(&self, val: i64, in_slice_cone: bool) -> Option<String> {
        if self.explicit_numbers.contains(&val) {
            return Some(format!("const:{val}"));
        }
        if in_slice_cone && self.inferred_numbers.contains(&val) {
            return Some(format!("inferred_const:{val}"));
        }
        None
    }

    fn all_effective_numbers(&self) -> Vec<i64> {
        let mut set: BTreeSet<i64> = self.explicit_numbers.iter().copied().collect();
        set.extend(self.inferred_numbers.iter().copied());
        set.into_iter().collect()
    }
}

fn split_identifier_tokens(ident: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = ident.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if !ch.is_ascii_alphanumeric() {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            continue;
        }
        if i > 0 && ch.is_ascii_uppercase() {
            let prev = chars[i - 1];
            let next_is_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
            if prev.is_ascii_lowercase()
                || prev.is_ascii_digit()
                || (prev.is_ascii_uppercase() && next_is_lower)
            {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
            }
        }
        current.push(ch);
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

// ============================================================================
// Public Entrypoint: `analyze_impact`
// ============================================================================

/// Executes cross-code, scene/UI, and multi-SWF impact analysis and intent slicing on `graph`.
pub fn analyze_impact(
    graph: &WorkspaceGraph,
    query: &ImpactQuery,
) -> Result<ImpactAnalysisReport, GraphError> {
    if query.seed_uri.is_none() && query.keywords.is_empty() && query.numeric_clues.is_empty() {
        return Err(GraphError::InvalidOperation(
            "ImpactQuery requires at least one of `seed_uri`, `keywords`, or `numeric_clues`"
                .to_owned(),
        ));
    }

    let filter_mid: Option<MovieId> = match query.movie_filter.as_deref() {
        Some(alias) => Some(graph.movie_id_by_alias(alias)?),
        None => None,
    };

    let mut matcher = ClueMatcher {
        case_insensitive: query.case_insensitive_keywords,
        keywords: query.keywords.clone(),
        keywords_lower: query
            .keywords
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect(),
        explicit_numbers: query.numeric_clues.iter().copied().collect(),
        ..ClueMatcher::default()
    };

    let mut seed_nodes: Vec<XrefNodeId> = Vec::new();
    let mut seed_nodes_set: FxHashSet<XrefNodeId> = FxHashSet::default();
    let mut resolved_seeds: BTreeSet<AfdecUri> = BTreeSet::new();
    let mut primary_movies_set: BTreeSet<String> = BTreeSet::new();

    let mut push_seed_node = |node: XrefNodeId, uri_opt: Option<AfdecUri>| {
        if let Some(mid) = xref_node_movie_id(&node) {
            if let Some(m) = graph.movies.get(&mid) {
                primary_movies_set.insert(m.alias.clone());
            }
        }
        if let Some(u) = uri_opt {
            resolved_seeds.insert(u);
        }
        if seed_nodes_set.insert(node.clone()) {
            seed_nodes.push(node);
        }
    };

    // 1. Resolve explicit `seed_uri` if provided.
    if let Some(ref uri) = query.seed_uri {
        let node = graph.resolve_uri_to_xref_node(uri)?;
        let movie = graph.movie_by_alias(&uri.movie)?;
        enrich_matcher_from_seed_uri(movie, uri, &mut matcher);
        push_seed_node(node, Some(uri.clone()));
    }

    // 2. Discover keyword-matched seed entities across movies (AS3 classes/members, AS2 units,
    //    symbols, exports, and DefineEditText variable bindings).
    let candidate_movie_ids: Vec<MovieId> = match filter_mid {
        Some(mid) => vec![mid],
        None => graph.movie_order.clone(),
    };

    if !matcher.keywords.is_empty() || !matcher.exact_identifiers.is_empty() {
        for &mid in &candidate_movie_ids {
            let Some(movie) = graph.movies.get(&mid) else {
                continue;
            };
            discover_keyword_seeds_in_movie(movie, &mut matcher, &mut push_seed_node);
        }
    }

    // 3. Expand multi-hop `XrefGraph` cone around all seed nodes (both incoming and outgoing)
    //    across ALL mounted SWFs so cross-SWF callers/importers are always captured.
    let mut cone_nodes: FxHashSet<XrefNodeId> = seed_nodes_set.clone();
    let mut symbol_reasons: FxHashMap<(MovieId, CharacterId), String> = FxHashMap::default();
    for node in &seed_nodes {
        if let XrefNodeId::Symbol(mid, cid) = node {
            symbol_reasons
                .entry((*mid, *cid))
                .or_insert_with(|| "direct seed symbol".to_owned());
        }
        if let XrefNodeId::TextVariable(mid, cid, ref var_name) = node {
            cone_nodes.insert(XrefNodeId::Symbol(*mid, *cid));
            symbol_reasons
                .entry((*mid, *cid))
                .or_insert_with(|| format!("binds dynamic text variable `{var_name}`"));
        }
    }

    let max_hops = query.max_hops.max(1);
    let mut expanded_seeds: Vec<XrefNodeId> = Vec::with_capacity(seed_nodes.len());
    for seed in &seed_nodes {
        expanded_seeds.push(seed.clone());
        // If seed is an AS3 class, also expand Xref queries from all its declared methods & slots.
        if let XrefNodeId::As3Class(mid, abc_id, cidx) = seed {
            if let Some(movie) = graph.movies.get(mid) {
                if let Some(abc) = movie.abcs.iter().find(|a| a.abc_id == *abc_id) {
                    let mut class_members = FxHashSet::default();
                    enqueue_all_class_member_nodes(*mid, abc, cidx.0 as usize, &mut class_members);
                    for mnode in class_members {
                        cone_nodes.insert(mnode.clone());
                        expanded_seeds.push(mnode);
                    }
                }
            }
        }
    }
    for seed in &expanded_seeds {
        let q = XrefQuery {
            root: seed.clone(),
            direction: XrefDirection::Both,
            edge_kinds: None,
            depth: max_hops,
            limit: usize::MAX,
        };
        let res = graph.query_xref(&q);
        for edge in &res.edges {
            cone_nodes.insert(edge.from.clone());
            cone_nodes.insert(edge.to.clone());
            record_symbol_inclusion_from_edge(graph, edge, &mut symbol_reasons);
        }
    }

    // Bridge `SymbolClass` bindings between cone AS3 classes/methods and symbols.
    let snapshot_cone: Vec<XrefNodeId> = cone_nodes.iter().cloned().collect();
    for node in &snapshot_cone {
        match node {
            XrefNodeId::As3Class(mid, abc_id, cidx) => {
                if let Some(movie) = graph.movies.get(mid) {
                    if let Some(qname) = class_qname_by_id(movie, *abc_id, cidx.0 as usize) {
                        link_symbols_bound_to_class(
                            graph,
                            *mid,
                            &qname,
                            &mut cone_nodes,
                            &mut symbol_reasons,
                        );
                    }
                }
            }
            XrefNodeId::As3Method(mid, abc_id, method_id) => {
                if let Some(movie) = graph.movies.get(mid) {
                    if let Some(abc) = movie.abcs.iter().find(|a| a.abc_id == *abc_id) {
                        if let Some((cidx, qname)) = method_owning_class(abc, method_id.0) {
                            cone_nodes.insert(XrefNodeId::As3Class(
                                *mid,
                                *abc_id,
                                afdec_core::ClassIdx(cidx as u32),
                            ));
                            link_symbols_bound_to_class(
                                graph,
                                *mid,
                                &qname,
                                &mut cone_nodes,
                                &mut symbol_reasons,
                            );
                        }
                    }
                }
            }
            XrefNodeId::As3Slot(mid, abc_id, cidx, _) => {
                cone_nodes.insert(XrefNodeId::As3Class(*mid, *abc_id, *cidx));
                if let Some(movie) = graph.movies.get(mid) {
                    if let Some(qname) = class_qname_by_id(movie, *abc_id, cidx.0 as usize) {
                        link_symbols_bound_to_class(
                            graph,
                            *mid,
                            &qname,
                            &mut cone_nodes,
                            &mut symbol_reasons,
                        );
                    }
                }
            }
            XrefNodeId::As2Unit(mid, uid) => {
                if let Some(movie) = graph.movies.get(mid) {
                    if let Some(unit) = movie.as2_units.get(uid.0 as usize) {
                        let owner_cid = as2_target_owner_symbol(&unit.target);
                        cone_nodes.insert(XrefNodeId::Symbol(*mid, owner_cid));
                        symbol_reasons
                            .entry((*mid, owner_cid))
                            .or_insert_with(|| format!("owns AS2 script `{}`", unit.uri));
                    }
                }
            }
            _ => {}
        }
    }

    // 4. Two-Pass Dual-VM AST & Bytecode Semantic Role Classification:
    //    Pass 1 discovers `ConstantOrFieldDefinition` (enriching `inferred_numbers`) and
    //    `CollectionOrSlotAllocation` (enriching `tracked_collections` such as `_slots` / `items`).
    //    Pass 2 emits the complete deduplicated `ImpactCodeHit` list across all 6 `ImpactRole`s.
    let scan_movies: Vec<MovieId> = match filter_mid {
        Some(mid) => {
            // Include `mid` plus any cross-SWF movie touched by `cone_nodes`!
            let mut set = BTreeSet::new();
            set.insert(mid);
            for n in &cone_nodes {
                if let Some(nm) = xref_node_movie_id(n) {
                    set.insert(nm);
                }
            }
            set.into_iter().collect()
        }
        None => graph.movie_order.clone(),
    };

    // Lift candidate AS3 classes & AS2 units once and reuse across Pass 1 and Pass 2.
    let mut lifted_as3_classes: Vec<(MovieId, usize, usize, String, CompilationUnit)> = Vec::new();
    let mut lifted_as2_units: Vec<(MovieId, usize, CodeUri, As2Program)> = Vec::new();

    for &mid in &scan_movies {
        let Some(movie) = graph.movies.get(&mid) else {
            continue;
        };
        for (abc_idx, abc) in movie.abcs.iter().enumerate() {
            let cls_count = abc.instances.len().min(abc.classes.len());
            for cidx in 0..cls_count {
                let qname = extract_class_qname(abc, cidx);
                let in_cone = is_as3_class_relevant(
                    mid,
                    abc,
                    cidx,
                    &qname,
                    &cone_nodes,
                    &matcher,
                );
                if !in_cone {
                    continue;
                }
                if let Ok((unit, _)) = lift_class(abc, cidx) {
                    lifted_as3_classes.push((mid, abc_idx, cidx, qname, unit));
                }
            }
        }

        for (u_pos, unit_entry) in movie.as2_units.iter().enumerate() {
            let node = XrefNodeId::As2Unit(mid, unit_entry.unit_id);
            let in_cone = cone_nodes.contains(&node)
                || as2_unit_matches_clues(movie, u_pos, &matcher);
            if !in_cone {
                continue;
            }
            if let Some(cl) = movie.avm1_clusters.get(unit_entry.cluster_idx) {
                if let Some(ent) = cl.entries.get(unit_entry.entry_idx) {
                    let prog = lift_cluster_entry(cl, ent);
                    lifted_as2_units.push((mid, u_pos, unit_entry.uri.clone(), prog));
                }
            }
        }
    }

    // Pass 1: Enrich `inferred_numbers` and `tracked_collections` from discovered definitions & allocations.
    for (mid, abc_idx, cidx, qname, unit) in &lifted_as3_classes {
        let movie = &graph.movies[mid];
        let abc = &movie.abcs[*abc_idx];
        let in_cone = cone_nodes.contains(&XrefNodeId::As3Class(
            *mid,
            abc.abc_id,
            afdec_core::ClassIdx(*cidx as u32),
        )) || class_has_member_in_cone(*mid, abc, *cidx, &cone_nodes)
            || matcher.matches_ident(qname).is_some();
        pass1_enrich_from_as3_unit(unit, in_cone, &mut matcher);
    }
    for (mid, u_pos, _, prog) in &lifted_as2_units {
        let movie = &graph.movies[mid];
        let uid = movie.as2_units[*u_pos].unit_id;
        let in_cone = cone_nodes.contains(&XrefNodeId::As2Unit(*mid, uid));
        pass1_enrich_from_as2_program(prog, in_cone, &mut matcher);
    }

    if primary_movies_set.is_empty() {
        for (mid, _, _, _, _) in &lifted_as3_classes {
            if let Some(m) = graph.movies.get(mid) {
                primary_movies_set.insert(m.alias.clone());
            }
        }
        for (mid, _, _, _) in &lifted_as2_units {
            if let Some(m) = graph.movies.get(mid) {
                primary_movies_set.insert(m.alias.clone());
            }
        }
    }

    // Pass 2: Classify all 5 AST/dataflow roles across lifted AS3 classes & AS2 units.
    let mut raw_hits: Vec<ImpactCodeHit> = Vec::new();
    let mut touched_code_nodes: FxHashSet<XrefNodeId> = FxHashSet::default();

    for (mid, abc_idx, cidx, qname, unit) in &lifted_as3_classes {
        let movie = &graph.movies[mid];
        let abc = &movie.abcs[*abc_idx];
        let class_node = XrefNodeId::As3Class(
            *mid,
            abc.abc_id,
            afdec_core::ClassIdx(*cidx as u32),
        );
        let class_in_cone = cone_nodes.contains(&class_node)
            || class_has_member_in_cone(*mid, abc, *cidx, &cone_nodes)
            || matcher.matches_ident(qname).is_some();
        let is_cross_swf = !primary_movies_set.is_empty()
            && !primary_movies_set.contains(&movie.alias);

        let before_len = raw_hits.len();
        classify_as3_unit_roles(
            movie,
            abc,
            *cidx,
            qname,
            unit,
            class_in_cone,
            is_cross_swf,
            &matcher,
            &mut raw_hits,
            &mut touched_code_nodes,
        );
        if raw_hits.len() > before_len {
            touched_code_nodes.insert(class_node);
            resolved_seeds.insert(AfdecUri::as3(&movie.alias, qname, None));
            link_symbols_bound_to_class(
                graph,
                *mid,
                qname,
                &mut cone_nodes,
                &mut symbol_reasons,
            );
        }
    }

    for (mid, u_pos, code_uri, prog) in &lifted_as2_units {
        let movie = &graph.movies[mid];
        let unit_entry = &movie.as2_units[*u_pos];
        let unit_node = XrefNodeId::As2Unit(*mid, unit_entry.unit_id);
        let in_cone = cone_nodes.contains(&unit_node);
        let is_cross_swf = !primary_movies_set.is_empty()
            && !primary_movies_set.contains(&movie.alias);

        let before_len = raw_hits.len();
        classify_as2_program_roles(
            movie,
            code_uri,
            prog,
            in_cone,
            is_cross_swf,
            &matcher,
            &mut raw_hits,
        );
        if raw_hits.len() > before_len {
            touched_code_nodes.insert(unit_node);
            resolved_seeds.insert(code_uri.clone().into());
            let owner_cid = as2_target_owner_symbol(&unit_entry.target);
            cone_nodes.insert(XrefNodeId::Symbol(*mid, owner_cid));
            symbol_reasons
                .entry((*mid, owner_cid))
                .or_insert_with(|| format!("owns impacted AS2 script `{code_uri}`"));
        }
    }

    // 5. Role 6: `CallersAndOverrides` (Xref callers/callees + ApplicationDomain base/interface/subclass overrides).
    collect_callers_and_overrides(
        graph,
        &seed_nodes_set,
        &touched_code_nodes,
        &primary_movies_set,
        &mut raw_hits,
        &mut cone_nodes,
        &mut symbol_reasons,
    );

    // Deduplicate & deterministically sort `code_hits`.
    let code_hits = deduplicate_and_sort_code_hits(raw_hits);

    // 6. Scene, UI Layout, Grid Regularity & Asset Coupling Slice.
    //    Also scan containers for repeated child grid layouts matching `effective_numeric_clues`
    //    or bound to slice symbols/keywords!
    let effective_numeric_clues = matcher.all_effective_numbers();
    discover_ui_symbols_by_clues(
        graph,
        &candidate_movie_ids,
        &matcher,
        &effective_numeric_clues,
        &mut cone_nodes,
        &mut symbol_reasons,
    );

    let (symbols, all_grid_layouts, assets) = build_scene_and_asset_slice(
        graph,
        &cone_nodes,
        &symbol_reasons,
        &effective_numeric_clues,
    )?;

    for sym in &symbols {
        if query.seed_uri.is_none() {
            resolved_seeds.insert(sym.card.uri.clone().into());
        }
    }

    // 7. Cross-SWF Impact Boundary & Breakage Risk Summary.
    let cross_swf = build_cross_swf_summary(
        graph,
        &primary_movies_set,
        &code_hits,
        &symbols,
        &assets,
        &cone_nodes,
        &matcher,
    );

    let mut effective_keywords = matcher.keywords.clone();
    for id in &matcher.exact_identifiers {
        if !effective_keywords.contains(id) {
            effective_keywords.push(id.clone());
        }
    }
    effective_keywords.sort();
    effective_keywords.dedup();

    Ok(ImpactAnalysisReport {
        resolved_seeds: resolved_seeds.into_iter().collect(),
        effective_keywords,
        effective_numeric_clues,
        code_hits,
        symbols,
        grid_layouts: all_grid_layouts,
        assets,
        cross_swf,
    })
}

// ============================================================================
// Seed & Keyword Discovery Helpers
// ============================================================================

fn enrich_matcher_from_seed_uri(
    movie: &MovieSnapshot,
    uri: &AfdecUri,
    matcher: &mut ClueMatcher,
) {
    match &uri.entity {
        EntityTarget::As3 { class_name, member } => {
            if let Some(short_cls) = class_name.rsplit('.').next() {
                matcher.add_identifier(short_cls);
            }
            if let Some(anchor) = member.as_deref() {
                let (mname, _) = MovieSnapshot::parse_member_anchor(anchor);
                let clean = mname
                    .strip_prefix("get:")
                    .or_else(|| mname.strip_prefix("set:"))
                    .unwrap_or(mname);
                matcher.add_identifier(clean);
                if let Some((abc_idx, cidx)) = movie.find_as3_class(class_name) {
                    let abc = &movie.abcs[abc_idx];
                    if let Some(val) = extract_as3_trait_int_const(abc, cidx, clean) {
                        matcher.add_inferred_number(val);
                    }
                }
            } else if let Some((abc_idx, cidx)) = movie.find_as3_class(class_name) {
                // Seeded whole class: extract static const integers if any.
                let abc = &movie.abcs[abc_idx];
                for tr in abc.classes[cidx]
                    .traits
                    .iter()
                    .chain(abc.instances[cidx].traits.iter())
                {
                    if let TraitData::Const {
                        vindex,
                        vkind: Some(vk),
                        ..
                    } = tr.data
                    {
                        if let Some(v) = pool_const_as_i64(abc, vk, vindex) {
                            let (_, lname, _) = extract_qname_parts(abc, tr.name);
                            matcher.add_identifier(lname.as_str());
                            matcher.add_inferred_number(v);
                        }
                    }
                }
            }
        }
        EntityTarget::Symbol(sel) => {
            let sym_target = SymbolTarget::Symbol(sel.clone());
            if let Ok(cid) = movie.resolve_symbol_target(&sym_target) {
                if let Some(cls) = movie.as3_symbol_bindings.get(&cid) {
                    if let Some(short) = cls.rsplit('.').next() {
                        matcher.add_identifier(short);
                    }
                }
                if let Some(exps) = movie.as2_exports.get(&cid) {
                    for e in exps {
                        matcher.add_identifier(e);
                    }
                }
                for (ecid, raw_var, leaf) in &movie.edit_text_vars {
                    if *ecid == cid {
                        matcher.add_identifier(raw_var);
                        matcher.add_identifier(leaf);
                    }
                }
            }
        }
        _ => {}
    }
}

fn discover_keyword_seeds_in_movie(
    movie: &MovieSnapshot,
    matcher: &mut ClueMatcher,
    push_seed: &mut impl FnMut(XrefNodeId, Option<AfdecUri>),
) {
    let mid = movie.movie_id;
    // 1. AS3 Classes, Methods, Slots/Consts
    for abc in &movie.abcs {
        let limit = abc.instances.len().min(abc.classes.len());
        for cidx in 0..limit {
            let qname = extract_class_qname(abc, cidx);
            let short_cls = qname.rsplit('.').next().unwrap_or(&qname);
            if matcher.matches_ident(&qname).is_some()
                || matcher.matches_ident(short_cls).is_some()
            {
                push_seed(
                    XrefNodeId::As3Class(mid, abc.abc_id, afdec_core::ClassIdx(cidx as u32)),
                    Some(AfdecUri::as3(&movie.alias, &qname, None)),
                );
            }
            for tr in abc.instances[cidx]
                .traits
                .iter()
                .chain(abc.classes[cidx].traits.iter())
            {
                let (_, lname, _) = extract_qname_parts(abc, tr.name);
                if matcher.matches_ident(lname.as_str()).is_some() {
                    matcher.add_identifier(lname.as_str());
                    match tr.data {
                        TraitData::Method { method, .. } => push_seed(
                            XrefNodeId::As3Method(mid, abc.abc_id, afdec_core::MethodId(method)),
                            Some(AfdecUri::as3(
                                &movie.alias,
                                &qname,
                                Some(lname.as_str().to_owned()),
                            )),
                        ),
                        TraitData::Getter { method, .. } => push_seed(
                            XrefNodeId::As3Method(mid, abc.abc_id, afdec_core::MethodId(method)),
                            Some(AfdecUri::as3(
                                &movie.alias,
                                &qname,
                                Some(format!("get:{lname}")),
                            )),
                        ),
                        TraitData::Setter { method, .. } => push_seed(
                            XrefNodeId::As3Method(mid, abc.abc_id, afdec_core::MethodId(method)),
                            Some(AfdecUri::as3(
                                &movie.alias,
                                &qname,
                                Some(format!("set:{lname}")),
                            )),
                        ),
                        TraitData::Function { function, .. } => push_seed(
                            XrefNodeId::As3Method(mid, abc.abc_id, afdec_core::MethodId(function)),
                            Some(AfdecUri::as3(
                                &movie.alias,
                                &qname,
                                Some(lname.as_str().to_owned()),
                            )),
                        ),
                        TraitData::Slot {
                            vindex,
                            vkind,
                            ..
                        }
                        | TraitData::Const {
                            vindex,
                            vkind,
                            ..
                        } => {
                            if let Some(vk) = vkind {
                                if let Some(val) = pool_const_as_i64(abc, vk, vindex) {
                                    matcher.add_inferred_number(val);
                                }
                            }
                            push_seed(
                                XrefNodeId::As3Slot(
                                    mid,
                                    abc.abc_id,
                                    afdec_core::ClassIdx(cidx as u32),
                                    lname.as_str().to_owned(),
                                ),
                                Some(AfdecUri::as3(
                                    &movie.alias,
                                    &qname,
                                    Some(lname.as_str().to_owned()),
                                )),
                            );
                        }
                        TraitData::Class { .. } => {}
                    }
                }
            }
        }
    }

    // 2. SymbolClass, ExportAssets, ImportAssets, DefineEditText.variable_name, Timeline instance_names
    for (&cid, cls) in &movie.as3_symbol_bindings {
        if matcher.matches_ident(cls).is_some() {
            let uri = if cid.is_stage() {
                AfdecUri::stage(&movie.alias)
            } else {
                AfdecUri::symbol_id(&movie.alias, cid)
            };
            push_seed(XrefNodeId::Symbol(mid, cid), Some(uri));
        }
    }
    for (&cid, exps) in &movie.as2_exports {
        for exp in exps {
            if matcher.matches_ident(exp).is_some() {
                push_seed(
                    XrefNodeId::Symbol(mid, cid),
                    Some(AfdecUri::symbol_id(&movie.alias, cid)),
                );
                push_seed(XrefNodeId::As2Identifier(exp.clone()), None);
            }
        }
    }
    for (&cid, (_, exp_name)) in &movie.imports {
        if matcher.matches_ident(exp_name).is_some() {
            push_seed(
                XrefNodeId::Symbol(mid, cid),
                Some(AfdecUri::symbol_id(&movie.alias, cid)),
            );
        }
    }
    for (ecid, raw_var, leaf) in &movie.edit_text_vars {
        if matcher.matches_ident(raw_var).is_some() || matcher.matches_ident(leaf).is_some() {
            matcher.add_identifier(raw_var);
            matcher.add_identifier(leaf);
            push_seed(
                XrefNodeId::TextVariable(mid, *ecid, raw_var.clone()),
                Some(AfdecUri::symbol_id(&movie.alias, *ecid)),
            );
            push_seed(
                XrefNodeId::Symbol(mid, *ecid),
                Some(AfdecUri::symbol_id(&movie.alias, *ecid)),
            );
        }
    }
    for (&owner_cid, tl) in &*movie.timelines {
        for tr in &tl.tracks {
            if let Some(ref inst_name) = tr.instance_name {
                if matcher.matches_ident(inst_name).is_some() {
                    let owner_uri = if owner_cid.is_stage() {
                        AfdecUri::stage(&movie.alias)
                    } else {
                        AfdecUri::symbol_id(&movie.alias, owner_cid)
                    };
                    push_seed(XrefNodeId::Symbol(mid, owner_cid), Some(owner_uri));
                    if !tr.character_id.is_stage() {
                        push_seed(
                            XrefNodeId::Symbol(mid, tr.character_id),
                            Some(AfdecUri::symbol_id(&movie.alias, tr.character_id)),
                        );
                    }
                }
            }
        }
    }
}

// ============================================================================
// AVM2 (AS3) AST Semantic Role Analyzer (Pass 1 & Pass 2)
// ============================================================================

fn is_as3_class_relevant(
    mid: MovieId,
    abc: &AbcFileSnapshot,
    cidx: usize,
    qname: &str,
    cone_nodes: &FxHashSet<XrefNodeId>,
    matcher: &ClueMatcher,
) -> bool {
    if cone_nodes.contains(&XrefNodeId::As3Class(
        mid,
        abc.abc_id,
        afdec_core::ClassIdx(cidx as u32),
    )) {
        return true;
    }
    if class_has_member_in_cone(mid, abc, cidx, cone_nodes) {
        return true;
    }
    if matcher.matches_ident(qname).is_some() {
        return true;
    }
    let inst = &abc.instances[cidx];
    let cls = &abc.classes[cidx];
    for tr in inst.traits.iter().chain(cls.traits.iter()) {
        let (_, lname, _) = extract_qname_parts(abc, tr.name);
        if matcher.matches_ident(lname.as_str()).is_some() {
            return true;
        }
        if let TraitData::Slot {
            vindex,
            vkind: Some(vk),
            ..
        }
        | TraitData::Const {
            vindex,
            vkind: Some(vk),
            ..
        } = tr.data
        {
            if let Some(v) = pool_const_as_i64(abc, vk, vindex) {
                if matcher.explicit_numbers.contains(&v) {
                    return true;
                }
            }
        }
    }
    // Check method bodies quickly for explicit numeric clues or string/multiname keywords.
    if !matcher.explicit_numbers.is_empty() || !matcher.keywords.is_empty() {
        let mut method_ids = vec![inst.iinit, cls.cinit];
        for tr in inst.traits.iter().chain(cls.traits.iter()) {
            match tr.data {
                TraitData::Method { method, .. }
                | TraitData::Getter { method, .. }
                | TraitData::Setter { method, .. } => method_ids.push(method),
                TraitData::Function { function, .. } => method_ids.push(function),
                _ => {}
            }
        }
        for midx in method_ids {
            if as3_method_bytecode_mentions_clues(abc, midx, matcher) {
                return true;
            }
        }
    }
    false
}

fn as3_method_bytecode_mentions_clues(
    abc: &AbcFileSnapshot,
    method_idx: u32,
    matcher: &ClueMatcher,
) -> bool {
    let Some((_, body)) = abc.body_for_method(method_idx) else {
        return false;
    };
    let Ok(decoded) = afdec_avm2::op::decode_instructions(body.code_bytes(&abc.backing_bytes))
    else {
        return false;
    };
    use afdec_avm2::op::Avm2Op;
    for ins in &decoded {
        match ins.op {
            Avm2Op::PushByte(b) => {
                if matcher.explicit_numbers.contains(&i64::from(b)) {
                    return true;
                }
            }
            Avm2Op::PushShort(s) => {
                if matcher.explicit_numbers.contains(&i64::from(s)) {
                    return true;
                }
            }
            Avm2Op::PushInt(idx) if idx != 0 => {
                if let Ok(v) = abc.cpool.get_int(idx) {
                    if matcher.explicit_numbers.contains(&i64::from(v)) {
                        return true;
                    }
                }
            }
            Avm2Op::PushUint(idx) if idx != 0 => {
                if let Ok(v) = abc.cpool.get_uint(idx) {
                    if matcher.explicit_numbers.contains(&i64::from(v)) {
                        return true;
                    }
                }
            }
            Avm2Op::PushDouble(idx) if idx != 0 => {
                if let Ok(bits) = abc.cpool.get_double_bits(idx) {
                    let f = f64::from_bits(bits);
                    if f.is_finite() && f.fract() == 0.0 && (i64::MIN as f64..=i64::MAX as f64).contains(&f)
                    {
                        if matcher.explicit_numbers.contains(&(f as i64)) {
                            return true;
                        }
                    }
                }
            }
            Avm2Op::PushString(idx) if idx != 0 => {
                if let Ok(Some(s)) = abc.cpool.get_string(idx) {
                    if matcher.matches_ident(s.as_str()).is_some() {
                        return true;
                    }
                }
            }
            Avm2Op::GetLex(mn)
            | Avm2Op::FindPropStrict(mn)
            | Avm2Op::FindProperty(mn)
            | Avm2Op::GetProperty(mn)
            | Avm2Op::SetProperty(mn)
            | Avm2Op::InitProperty(mn)
            | Avm2Op::CallProperty { multiname: mn, .. }
            | Avm2Op::CallPropVoid { multiname: mn, .. }
            | Avm2Op::ConstructProp { multiname: mn, .. } => {
                if let Some(lname) = abc_multiname_name(abc, mn) {
                    if matcher.matches_ident(&lname).is_some() {
                        return true;
                    }
                }
            }
            _ => {}
        }
    }
    false
}

fn pass1_enrich_from_as3_unit(
    unit: &CompilationUnit,
    in_cone: bool,
    matcher: &mut ClueMatcher,
) {
    for item in unit
        .package
        .items
        .iter()
        .chain(unit.out_of_package_items.iter())
    {
        if let TopLevelDecl::Class(cls) = item {
            for m in &cls.members {
                match m {
                    As3ClassMember::Field(f) => {
                        let name_matched = matcher.matches_ident(f.name.as_str()).is_some();
                        let init_val = f.init.as_ref().and_then(as3_expr_exact_int);
                        let val_matched = init_val
                            .is_some_and(|v| matcher.matches_number(v, in_cone).is_some());
                        if name_matched {
                            matcher.add_identifier(f.name.as_str());
                            if let Some(v) = init_val {
                                matcher.add_inferred_number(v);
                            }
                        } else if val_matched && in_cone {
                            matcher.add_identifier(f.name.as_str());
                        }
                        if let Some(ref init_e) = f.init {
                            if is_as3_collection_alloc_expr(init_e, in_cone, &FxHashSet::default(), matcher)
                                .is_some()
                            {
                                matcher.add_tracked_collection(f.name.as_str());
                            }
                        }
                    }
                    As3ClassMember::Method(md) => {
                        if let Some(ref stmts) = md.body {
                            pass1_scan_as3_stmts(stmts, in_cone, matcher);
                        }
                    }
                    As3ClassMember::StaticInit(stmts) => {
                        pass1_scan_as3_stmts(stmts, in_cone, matcher);
                    }
                    As3ClassMember::Namespace(_) | As3ClassMember::UseNamespace(_) => {}
                }
            }
        }
    }
}

fn pass1_scan_as3_stmts(stmts: &[As3Stmt], in_cone: bool, matcher: &mut ClueMatcher) {
    for st in stmts {
        match st {
            As3Stmt::Block(inner) => pass1_scan_as3_stmts(inner, in_cone, matcher),
            As3Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if let Some(ref init_e) = d.init {
                        if matcher.matches_ident(d.name.as_str()).is_some() {
                            if let Some(v) = as3_expr_exact_int(init_e) {
                                matcher.add_inferred_number(v);
                            }
                        }
                    }
                }
            }
            As3Stmt::Expr(As3Expr::Assign { target, value, .. }) => {
                if let Some(prop) = extract_as3_assigned_member_or_var(target) {
                    if matcher.matches_ident(&prop).is_some() {
                        if let Some(v) = as3_expr_exact_int(value) {
                            matcher.add_inferred_number(v);
                        }
                    }
                    if is_as3_collection_alloc_expr(value, in_cone, &FxHashSet::default(), matcher)
                        .is_some()
                    {
                        matcher.add_tracked_collection(&prop);
                    }
                }
            }
            As3Stmt::If {
                then_branch,
                else_branch,
                ..
            } => {
                pass1_scan_as3_stmts(then_branch, in_cone, matcher);
                if let Some(eb) = else_branch {
                    pass1_scan_as3_stmts(eb, in_cone, matcher);
                }
            }
            As3Stmt::While { body, .. }
            | As3Stmt::DoWhile { body, .. }
            | As3Stmt::ForIn { body, .. }
            | As3Stmt::With { body, .. } => pass1_scan_as3_stmts(body, in_cone, matcher),
            As3Stmt::For { init, body, .. } => {
                if let Some(i) = init {
                    pass1_scan_as3_stmts(std::slice::from_ref(i.as_ref()), in_cone, matcher);
                }
                pass1_scan_as3_stmts(body, in_cone, matcher);
            }
            As3Stmt::Try {
                try_body,
                catches,
                finally_body,
            } => {
                pass1_scan_as3_stmts(try_body, in_cone, matcher);
                for c in catches {
                    pass1_scan_as3_stmts(&c.body, in_cone, matcher);
                }
                if let Some(fb) = finally_body {
                    pass1_scan_as3_stmts(fb, in_cone, matcher);
                }
            }
            As3Stmt::Switch { cases, .. } => {
                for c in cases {
                    pass1_scan_as3_stmts(&c.stmts, in_cone, matcher);
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_as3_unit_roles(
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    cidx: usize,
    qname: &str,
    unit: &CompilationUnit,
    in_cone: bool,
    cross_swf: bool,
    matcher: &ClueMatcher,
    out_hits: &mut Vec<ImpactCodeHit>,
    touched_nodes: &mut FxHashSet<XrefNodeId>,
) {
    for item in unit
        .package
        .items
        .iter()
        .chain(unit.out_of_package_items.iter())
    {
        let TopLevelDecl::Class(cls) = item else {
            continue;
        };
        classify_as3_class_decl(
            movie,
            abc,
            cidx,
            qname,
            unit,
            cls,
            in_cone,
            cross_swf,
            matcher,
            out_hits,
            touched_nodes,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_as3_class_decl(
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    cidx: usize,
    qname: &str,
    unit: &CompilationUnit,
    cls: &As3ClassDecl,
    in_cone: bool,
    cross_swf: bool,
    matcher: &ClueMatcher,
    out_hits: &mut Vec<ImpactCodeHit>,
    touched_nodes: &mut FxHashSet<XrefNodeId>,
) {
    let mid = movie.movie_id;
    for member in &cls.members {
        match member {
            As3ClassMember::Field(f) => {
                classify_as3_field_decl(
                    movie,
                    abc,
                    cidx,
                    qname,
                    unit,
                    member,
                    f,
                    in_cone,
                    cross_swf,
                    matcher,
                    out_hits,
                    touched_nodes,
                );
            }
            As3ClassMember::Method(md) => {
                let anchor = as3_method_uri_anchor(md);
                let code_uri = CodeUri::as3(&movie.alias, qname, Some(anchor.clone()));
                if let Some( body_stmts) = md.body.as_ref() {
                    let before = out_hits.len();
                    classify_as3_method_body(
                        movie,
                        &code_uri,
                        qname,
                        &anchor,
                        md,
                        body_stmts,
                        in_cone,
                        cross_swf,
                        matcher,
                        out_hits,
                    );
                    if out_hits.len() > before {
                        if let Some((_, _, midx)) = movie.resolve_as3_method(qname, Some(&anchor)) {
                            touched_nodes.insert(XrefNodeId::As3Method(
                                mid,
                                abc.abc_id,
                                afdec_core::MethodId(midx),
                            ));
                        }
                    }
                }
            }
            As3ClassMember::StaticInit(stmts) => {
                let code_uri = CodeUri::as3(&movie.alias, qname, Some("cinit".to_owned()));
                let dummy_decl = As3MethodDecl {
                    metadata: Vec::new(),
                    visibility: afdec_avm2::Visibility::Default,
                    ns_anchor: None,
                    is_static: true,
                    is_final: false,
                    is_override: false,
                    is_native: false,
                    kind: As3MethodKind::Normal,
                    name: afdec_avm2::Ident::synthetic("cinit"),
                    params: Vec::new(),
                    rest_param: None,
                    return_type: As3TypeRef::Void,
                    body: None,
                    span: Default::default(),
                };
                let before = out_hits.len();
                classify_as3_method_body(
                    movie,
                    &code_uri,
                    qname,
                    "cinit",
                    &dummy_decl,
                    stmts,
                    in_cone,
                    cross_swf,
                    matcher,
                    out_hits,
                );
                if out_hits.len() > before {
                    touched_nodes.insert(XrefNodeId::As3Method(
                        mid,
                        abc.abc_id,
                        afdec_core::MethodId(abc.classes[cidx].cinit),
                    ));
                }
            }
            As3ClassMember::Namespace(_) | As3ClassMember::UseNamespace(_) => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_as3_field_decl(
    movie: &MovieSnapshot,
    abc: &AbcFileSnapshot,
    cidx: usize,
    qname: &str,
    unit: &CompilationUnit,
    member: &As3ClassMember,
    f: &As3FieldDecl,
    in_cone: bool,
    cross_swf: bool,
    matcher: &ClueMatcher,
    out_hits: &mut Vec<ImpactCodeHit>,
    touched_nodes: &mut FxHashSet<XrefNodeId>,
) {
    let mut clues = Vec::new();
    if let Some(c) = matcher.matches_ident(f.name.as_str()) {
        clues.push(c);
    }
    if let Some(ref init_e) = f.init {
        collect_as3_expr_clues(init_e, in_cone, &FxHashSet::default(), matcher, &mut clues);
    }
    clues.sort();
    clues.dedup();

    let code_uri = CodeUri::as3(&movie.alias, qname, Some(f.name.as_str().to_owned()));
    let snippet = print_class_member_in_unit(unit, member).trim().to_owned();

    if !clues.is_empty() {
        let kind_word = if f.is_const { "const" } else { "field" };
        out_hits.push(ImpactCodeHit {
            uri: code_uri.clone(),
            movie: movie.alias.clone(),
            vm: movie.vm,
            role: ImpactRole::ConstantOrFieldDefinition,
            member_or_symbol: Some(format!("{qname}#{}", f.name.as_str())),
            snippet: snippet.clone(),
            evidence: format!(
                "{} {} `{}` on `{qname}` defines target capacity/property",
                if f.is_static { "static" } else { "instance" },
                kind_word,
                f.name.as_str()
            ),
            matched_clues: clues.clone(),
            polymorphic_contract_risk: false,
            contract_detail: None,
            cross_swf,
        });
        touched_nodes.insert(XrefNodeId::As3Slot(
            movie.movie_id,
            abc.abc_id,
            afdec_core::ClassIdx(cidx as u32),
            f.name.as_str().to_owned(),
        ));
    }

    if let Some(ref init_e) = f.init {
        if let Some(alloc_clues) =
            is_as3_collection_alloc_expr(init_e, in_cone, &FxHashSet::default(), matcher)
        {
            out_hits.push(ImpactCodeHit {
                uri: code_uri,
                movie: movie.alias.clone(),
                vm: movie.vm,
                role: ImpactRole::CollectionOrSlotAllocation,
                member_or_symbol: Some(format!("{qname}#{}", f.name.as_str())),
                snippet,
                evidence: format!(
                    "field `{}` allocates slot collection from target bound",
                    f.name.as_str()
                ),
                matched_clues: alloc_clues,
                polymorphic_contract_risk: false,
                contract_detail: None,
                cross_swf,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_as3_method_body(
    movie: &MovieSnapshot,
    code_uri: &CodeUri,
    qname: &str,
    anchor: &str,
    md: &As3MethodDecl,
    stmts: &[As3Stmt],
    in_cone: bool,
    cross_swf: bool,
    matcher: &ClueMatcher,
    out_hits: &mut Vec<ImpactCodeHit>,
) {
    // Track local variable aliases initialized from target constants/fields (`var limit:int = MAX_SLOTS;`)
    // and local persistence objects (`var so:SharedObject = ...;`, `ba:ByteArray` params).
    let mut local_aliases: FxHashSet<String> = FxHashSet::default();
    let mut persistence_locals: FxHashSet<String> = FxHashSet::default();
    let mut method_has_persistence_type = is_persistence_method_name(md.name.as_str());

    for p in &md.params {
        if typeref_is_persistence(&p.ty) {
            persistence_locals.insert(p.name.as_str().to_owned());
            method_has_persistence_type = true;
        }
    }
    if typeref_is_persistence(&md.return_type) {
        method_has_persistence_type = true;
    }

    let mut ctx = As3MethodScanCtx {
        movie,
        code_uri,
        member_label: format!("{qname}#{anchor}"),
        is_init_method: md.kind == As3MethodKind::Constructor || anchor == "cinit",
        in_cone,
        cross_swf,
        in_capacity_loop: false,
        method_has_persistence_type,
        local_aliases: &mut local_aliases,
        persistence_locals: &mut persistence_locals,
        matcher,
        out_hits,
        method_touched_clues: Vec::new(),
        method_persistence_ops: Vec::new(),
    };

    scan_as3_stmts(stmts, &mut ctx);

    // If the method as a whole performs persistence (`SharedObject` / `ByteArray` / `JSON`) AND
    // touches slice clues across neighboring statements (e.g. `var so = SharedObject.getLocal(...);`
    // followed by `so.data.bag = this._slots; so.flush();`), ensure `SerializationOrPersistence` is recorded.
    if !ctx.method_persistence_ops.is_empty()
        && (!ctx.method_touched_clues.is_empty() || in_cone && ctx.method_has_persistence_type)
    {
        let already_recorded = ctx
            .out_hits
            .iter()
            .any(|h| h.uri == *code_uri && h.role == ImpactRole::SerializationOrPersistence);
        if !already_recorded {
            let (snippet, op_desc) = ctx.method_persistence_ops[0].clone();
            let mut clues = ctx.method_touched_clues.clone();
            clues.sort();
            clues.dedup();
            ctx.out_hits.push(ImpactCodeHit {
                uri: code_uri.clone(),
                movie: movie.alias.clone(),
                vm: movie.vm,
                role: ImpactRole::SerializationOrPersistence,
                member_or_symbol: Some(ctx.member_label.clone()),
                snippet,
                evidence: format!(
                    "persistence/serialization operation ({op_desc}) in `{}` coupled with target slice",
                    ctx.member_label
                ),
                matched_clues: clues,
                polymorphic_contract_risk: false,
                contract_detail: None,
                cross_swf,
            });
        }
    }
}

struct As3MethodScanCtx<'a> {
    movie: &'a MovieSnapshot,
    code_uri: &'a CodeUri,
    member_label: String,
    is_init_method: bool,
    in_cone: bool,
    cross_swf: bool,
    in_capacity_loop: bool,
    method_has_persistence_type: bool,
    local_aliases: &'a mut FxHashSet<String>,
    persistence_locals: &'a mut FxHashSet<String>,
    matcher: &'a ClueMatcher,
    out_hits: &'a mut Vec<ImpactCodeHit>,
    method_touched_clues: Vec<String>,
    method_persistence_ops: Vec<(String, String)>,
}

fn scan_as3_stmts(stmts: &[As3Stmt], ctx: &mut As3MethodScanCtx<'_>) {
    for st in stmts {
        scan_single_as3_stmt(st, ctx);
    }
}

fn scan_single_as3_stmt(st: &As3Stmt, ctx: &mut As3MethodScanCtx<'_>) {
    match st {
        As3Stmt::Block(inner) => scan_as3_stmts(inner, ctx),
        As3Stmt::VarDecl { is_const, decls } => {
            let stmt_snip = compact_snippet(&print_stmt(st));
            for d in decls {
                if typeref_is_persistence(&d.ty) {
                    ctx.persistence_locals.insert(d.name.as_str().to_owned());
                }
                if let Some(ref init_e) = d.init {
                    if as3_expr_is_persistence_op(init_e, ctx.persistence_locals).is_some() {
                        ctx.persistence_locals.insert(d.name.as_str().to_owned());
                    }
                    let mut clues = Vec::new();
                    collect_as3_expr_clues(
                        init_e,
                        ctx.in_cone,
                        ctx.local_aliases,
                        ctx.matcher,
                        &mut clues,
                    );
                    if let Some(c) = ctx.matcher.matches_ident(d.name.as_str()) {
                        clues.push(c);
                    }
                    if !clues.is_empty() {
                        ctx.local_aliases.insert(d.name.as_str().to_owned());
                        ctx.method_touched_clues.extend(clues.iter().cloned());
                    }
                    if *is_const && !clues.is_empty() {
                        clues.sort();
                        clues.dedup();
                        ctx.out_hits.push(ImpactCodeHit {
                            uri: ctx.code_uri.clone(),
                            movie: ctx.movie.alias.clone(),
                            vm: ctx.movie.vm,
                            role: ImpactRole::ConstantOrFieldDefinition,
                            member_or_symbol: Some(ctx.member_label.clone()),
                            snippet: stmt_snip.clone(),
                            evidence: format!(
                                "local const `{}` defines target bound/attribute",
                                d.name.as_str()
                            ),
                            matched_clues: clues,
                            polymorphic_contract_risk: false,
                            contract_detail: None,
                            cross_swf: ctx.cross_swf,
                        });
                    }
                    check_as3_expr_roles(init_e, &stmt_snip, false, ctx);
                }
            }
        }
        As3Stmt::Expr(e) => {
            let stmt_snip = compact_snippet(&print_stmt(st));
            // Check field/constant initialization inside constructor or `cinit`
            if let As3Expr::Assign { target, value, .. } = e {
                if let Some(lhs_name) = extract_as3_assigned_member_or_var(target) {
                    if as3_expr_is_persistence_op(value, ctx.persistence_locals).is_some() {
                        ctx.persistence_locals.insert(lhs_name.clone());
                    }
                    let mut val_clues = Vec::new();
                    collect_as3_expr_clues(
                        value,
                        ctx.in_cone,
                        ctx.local_aliases,
                        ctx.matcher,
                        &mut val_clues,
                    );
                    let lhs_clue = ctx.matcher.matches_ident(&lhs_name);
                    if ctx.is_init_method
                        && (lhs_clue.is_some()
                            || (!val_clues.is_empty() && as3_expr_exact_int(value).is_some()))
                        && !ctx.matcher.matches_tracked_collection(&lhs_name)
                        && is_as3_collection_alloc_expr(
                            value,
                            ctx.in_cone,
                            ctx.local_aliases,
                            ctx.matcher,
                        )
                        .is_none()
                    {
                        let mut all_c = val_clues.clone();
                        if let Some(lc) = lhs_clue {
                            all_c.push(lc);
                        }
                        all_c.sort();
                        all_c.dedup();
                        ctx.out_hits.push(ImpactCodeHit {
                            uri: ctx.code_uri.clone(),
                            movie: ctx.movie.alias.clone(),
                            vm: ctx.movie.vm,
                            role: ImpactRole::ConstantOrFieldDefinition,
                            member_or_symbol: Some(ctx.member_label.clone()),
                            snippet: stmt_snip.clone(),
                            evidence: format!(
                                "initializer in `{}` assigns target property `{lhs_name}`",
                                ctx.member_label
                            ),
                            matched_clues: all_c,
                            polymorphic_contract_risk: false,
                            contract_detail: None,
                            cross_swf: ctx.cross_swf,
                        });
                    } else if !val_clues.is_empty()
                        && matches!(target.as_ref(), As3Expr::Local(_))
                    {
                        ctx.local_aliases.insert(lhs_name);
                    }
                }
            }
            // Check slot initialization inside a capacity-bounded loop (e.g. `slots.push(...)`, `slots[i] = ...`, `addChild(...)`)
            if ctx.in_capacity_loop && is_as3_loop_slot_populate_expr(e) {
                let mut clues = ctx.method_touched_clues.clone();
                clues.sort();
                clues.dedup();
                ctx.out_hits.push(ImpactCodeHit {
                    uri: ctx.code_uri.clone(),
                    movie: ctx.movie.alias.clone(),
                    vm: ctx.movie.vm,
                    role: ImpactRole::CollectionOrSlotAllocation,
                    member_or_symbol: Some(ctx.member_label.clone()),
                    snippet: stmt_snip.clone(),
                    evidence: format!(
                        "slot/child population inside capacity-bounded loop in `{}`",
                        ctx.member_label
                    ),
                    matched_clues: clues,
                    polymorphic_contract_risk: false,
                    contract_detail: None,
                    cross_swf: ctx.cross_swf,
                });
            }
            check_as3_expr_roles(e, &stmt_snip, false, ctx);
        }
        As3Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            let cond_snip = format!("if ({})", compact_snippet(&print_expr(cond)));
            check_as3_expr_roles(cond, &cond_snip, false, ctx);
            scan_as3_stmts(then_branch, ctx);
            if let Some(eb) = else_branch {
                scan_as3_stmts(eb, ctx);
            }
        }
        As3Stmt::For {
            init,
            cond,
            update,
            body,
            ..
        } => {
            let mut loop_clues = Vec::new();
            if let Some(ref c) = cond {
                collect_as3_expr_clues(
                    c,
                    ctx.in_cone,
                    ctx.local_aliases,
                    ctx.matcher,
                    &mut loop_clues,
                );
            }
            if let Some(ref init_st) = init {
                collect_as3_stmt_init_clues(
                    init_st,
                    ctx.in_cone,
                    ctx.local_aliases,
                    ctx.matcher,
                    &mut loop_clues,
                );
            }
            loop_clues.sort();
            loop_clues.dedup();

            let header_snip = format!(
                "for ({}; {}; {})",
                init.as_ref()
                    .map(|s| compact_snippet(print_stmt(s).trim_end_matches(';')))
                    .unwrap_or_default(),
                cond.as_ref()
                    .map(|c| compact_snippet(&print_expr(c)))
                    .unwrap_or_default(),
                update
                    .as_ref()
                    .map(|u| compact_snippet(&print_expr(u)))
                    .unwrap_or_default()
            );

            if !loop_clues.is_empty() {
                ctx.method_touched_clues.extend(loop_clues.iter().cloned());
                ctx.out_hits.push(ImpactCodeHit {
                    uri: ctx.code_uri.clone(),
                    movie: ctx.movie.alias.clone(),
                    vm: ctx.movie.vm,
                    role: ImpactRole::LoopIterationBound,
                    member_or_symbol: Some(ctx.member_label.clone()),
                    snippet: header_snip.clone(),
                    evidence: format!(
                        "`for` loop iteration bound in `{}` depends on target capacity/collection",
                        ctx.member_label
                    ),
                    matched_clues: loop_clues.clone(),
                    polymorphic_contract_risk: false,
                    contract_detail: None,
                    cross_swf: ctx.cross_swf,
                });
            }
            if let Some(ref init_st) = init {
                scan_single_as3_stmt(init_st, ctx);
            }
            if let Some(ref c) = cond {
                check_as3_expr_roles(c, &header_snip, true, ctx);
            }
            if let Some(ref u) = update {
                check_as3_expr_roles(u, &header_snip, true, ctx);
            }
            let prev_loop = ctx.in_capacity_loop;
            ctx.in_capacity_loop |= !loop_clues.is_empty();
            scan_as3_stmts(body, ctx);
            ctx.in_capacity_loop = prev_loop;
        }
        As3Stmt::While { cond, body, .. } | As3Stmt::DoWhile { cond, body, .. } => {
            let is_do = matches!(st, As3Stmt::DoWhile { .. });
            let mut loop_clues = Vec::new();
            collect_as3_expr_clues(
                cond,
                ctx.in_cone,
                ctx.local_aliases,
                ctx.matcher,
                &mut loop_clues,
            );
            loop_clues.sort();
            loop_clues.dedup();
            let header_snip = if is_do {
                format!("do {{ ... }} while ({})", compact_snippet(&print_expr(cond)))
            } else {
                format!("while ({})", compact_snippet(&print_expr(cond)))
            };
            if !loop_clues.is_empty() {
                ctx.method_touched_clues.extend(loop_clues.iter().cloned());
                ctx.out_hits.push(ImpactCodeHit {
                    uri: ctx.code_uri.clone(),
                    movie: ctx.movie.alias.clone(),
                    vm: ctx.movie.vm,
                    role: ImpactRole::LoopIterationBound,
                    member_or_symbol: Some(ctx.member_label.clone()),
                    snippet: header_snip.clone(),
                    evidence: format!(
                        "`{}` loop bound in `{}` depends on target capacity/collection",
                        if is_do { "do-while" } else { "while" },
                        ctx.member_label
                    ),
                    matched_clues: loop_clues.clone(),
                    polymorphic_contract_risk: false,
                    contract_detail: None,
                    cross_swf: ctx.cross_swf,
                });
            }
            check_as3_expr_roles(cond, &header_snip, true, ctx);
            let prev_loop = ctx.in_capacity_loop;
            ctx.in_capacity_loop |= !loop_clues.is_empty();
            scan_as3_stmts(body, ctx);
            ctx.in_capacity_loop = prev_loop;
        }
        As3Stmt::ForIn {
            binding,
            object,
            body,
            ..
        } => {
            let mut loop_clues = Vec::new();
            collect_as3_expr_clues(
                object,
                ctx.in_cone,
                ctx.local_aliases,
                ctx.matcher,
                &mut loop_clues,
            );
            if as3_expr_touches_tracked_collection(object, ctx.matcher) {
                loop_clues.push("tracked_collection".to_owned());
            }
            loop_clues.sort();
            loop_clues.dedup();
            let snip = format!("for (... in {})", compact_snippet(&print_expr(object)));
            if !loop_clues.is_empty() {
                ctx.method_touched_clues.extend(loop_clues.iter().cloned());
                ctx.out_hits.push(ImpactCodeHit {
                    uri: ctx.code_uri.clone(),
                    movie: ctx.movie.alias.clone(),
                    vm: ctx.movie.vm,
                    role: ImpactRole::LoopIterationBound,
                    member_or_symbol: Some(ctx.member_label.clone()),
                    snippet: snip.clone(),
                    evidence: format!(
                        "`for-in` iteration over capacity-coupled collection in `{}`",
                        ctx.member_label
                    ),
                    matched_clues: loop_clues.clone(),
                    polymorphic_contract_risk: false,
                    contract_detail: None,
                    cross_swf: ctx.cross_swf,
                });
            }
            if let As3ForInBinding::Target(ref t) = binding {
                check_as3_expr_roles(t, &snip, true, ctx);
            }
            check_as3_expr_roles(object, &snip, true, ctx);
            let prev_loop = ctx.in_capacity_loop;
            ctx.in_capacity_loop |= !loop_clues.is_empty();
            scan_as3_stmts(body, ctx);
            ctx.in_capacity_loop = prev_loop;
        }
        As3Stmt::Return(Some(e)) | As3Stmt::Throw(e) | As3Stmt::DefaultXmlNamespace(e) => {
            let snip = compact_snippet(&print_stmt(st));
            check_as3_expr_roles(e, &snip, false, ctx);
        }
        As3Stmt::Switch { expr, cases, .. } => {
            let snip = format!("switch ({})", compact_snippet(&print_expr(expr)));
            check_as3_expr_roles(expr, &snip, false, ctx);
            for c in cases {
                for lbl in c.labels.iter().flatten() {
                    let cs = format!("case {}:", compact_snippet(&print_expr(lbl)));
                    check_as3_expr_roles(lbl, &cs, false, ctx);
                }
                scan_as3_stmts(&c.stmts, ctx);
            }
        }
        As3Stmt::Try {
            try_body,
            catches,
            finally_body,
        } => {
            scan_as3_stmts(try_body, ctx);
            for c in catches {
                scan_as3_stmts(&c.body, ctx);
            }
            if let Some(fb) = finally_body {
                scan_as3_stmts(fb, ctx);
            }
        }
        As3Stmt::With { object, body } => {
            let snip = format!("with ({})", compact_snippet(&print_expr(object)));
            check_as3_expr_roles(object, &snip, false, ctx);
            scan_as3_stmts(body, ctx);
        }
        As3Stmt::Labeled { stmt, .. } => scan_single_as3_stmt(stmt, ctx),
        As3Stmt::Return(None)
        | As3Stmt::Break(_)
        | As3Stmt::Continue(_)
        | As3Stmt::UseNamespace(_)
        | As3Stmt::RawBytecode(_)
        | As3Stmt::Empty => {}
    }
}

fn check_as3_expr_roles(
    expr: &As3Expr,
    stmt_snip: &str,
    in_loop_header: bool,
    ctx: &mut As3MethodScanCtx<'_>,
) {
    // Track any slice clues touched anywhere in this expression
    let mut expr_clues = Vec::new();
    collect_as3_expr_clues(
        expr,
        ctx.in_cone,
        ctx.local_aliases,
        ctx.matcher,
        &mut expr_clues,
    );
    if !expr_clues.is_empty() {
        ctx.method_touched_clues.extend(expr_clues.iter().cloned());
    }

    // 1. Collection / Slot Allocation (`new Array(N)`, `new Vector.<T>(N)`, etc.)
    if let Some(alloc_clues) =
        is_as3_collection_alloc_expr(expr, ctx.in_cone, ctx.local_aliases, ctx.matcher)
    {
        ctx.out_hits.push(ImpactCodeHit {
            uri: ctx.code_uri.clone(),
            movie: ctx.movie.alias.clone(),
            vm: ctx.movie.vm,
            role: ImpactRole::CollectionOrSlotAllocation,
            member_or_symbol: Some(ctx.member_label.clone()),
            snippet: stmt_snip.to_owned(),
            evidence: format!(
                "collection/slot container allocation (`{}`) sized by target capacity",
                compact_snippet(&print_expr(expr))
            ),
            matched_clues: alloc_clues,
            polymorphic_contract_risk: false,
            contract_detail: None,
            cross_swf: ctx.cross_swf,
        });
    }

    // 2. Serialization / Persistence (`SharedObject`, `ByteArray`, `JSON`, `URLLoader`, `Socket`)
    if let Some(op_desc) = as3_expr_is_persistence_op(expr, ctx.persistence_locals) {
        ctx.method_persistence_ops
            .push((stmt_snip.to_owned(), op_desc.clone()));
        if !expr_clues.is_empty() || ctx.in_capacity_loop {
            let mut clues = if !expr_clues.is_empty() {
                expr_clues.clone()
            } else {
                ctx.method_touched_clues.clone()
            };
            clues.sort();
            clues.dedup();
            ctx.out_hits.push(ImpactCodeHit {
                uri: ctx.code_uri.clone(),
                movie: ctx.movie.alias.clone(),
                vm: ctx.movie.vm,
                role: ImpactRole::SerializationOrPersistence,
                member_or_symbol: Some(ctx.member_label.clone()),
                snippet: stmt_snip.to_owned(),
                evidence: format!(
                    "serialization/persistence operation ({op_desc}) coupled with target slice"
                ),
                matched_clues: clues,
                polymorphic_contract_risk: false,
                contract_detail: None,
                cross_swf: ctx.cross_swf,
            });
        }
    }

    // 3. Boundary Predicate (`>= 30`, `== MAX_SLOTS`, `< capacity`, `items.length >= ...`)
    if !in_loop_header {
        if let As3Expr::Binary { op, lhs, rhs } = expr {
            if is_as3_comparison_op(*op) {
                let mut pred_clues = Vec::new();
                collect_as3_expr_clues(
                    lhs,
                    ctx.in_cone,
                    ctx.local_aliases,
                    ctx.matcher,
                    &mut pred_clues,
                );
                collect_as3_expr_clues(
                    rhs,
                    ctx.in_cone,
                    ctx.local_aliases,
                    ctx.matcher,
                    &mut pred_clues,
                );
                pred_clues.sort();
                pred_clues.dedup();
                if !pred_clues.is_empty() {
                    ctx.out_hits.push(ImpactCodeHit {
                        uri: ctx.code_uri.clone(),
                        movie: ctx.movie.alias.clone(),
                        vm: ctx.movie.vm,
                        role: ImpactRole::BoundaryPredicate,
                        member_or_symbol: Some(ctx.member_label.clone()),
                        snippet: stmt_snip.to_owned(),
                        evidence: format!(
                            "boundary comparison `{}` against target capacity/bound",
                            compact_snippet(&print_expr(expr))
                        ),
                        matched_clues: pred_clues,
                        polymorphic_contract_risk: false,
                        contract_detail: None,
                        cross_swf: ctx.cross_swf,
                    });
                    // Do not recurse into sub-comparisons of an already-matched comparison leaf
                    return;
                }
            }
        }
    }

    // Recurse into child sub-expressions
    match expr {
        As3Expr::ArrayLit(items)
        | As3Expr::VectorLit { elems: items, .. }
        | As3Expr::SuperCall(items)
        | As3Expr::Comma(items)
        | As3Expr::Intrinsic { args: items, .. } => {
            for e in items {
                check_as3_expr_roles(e, stmt_snip, in_loop_header, ctx);
            }
        }
        As3Expr::ObjectLit(entries) => {
            for (k, v) in entries {
                if let As3ObjectKey::Computed(ke) = k {
                    check_as3_expr_roles(ke, stmt_snip, in_loop_header, ctx);
                }
                check_as3_expr_roles(v, stmt_snip, in_loop_header, ctx);
            }
        }
        As3Expr::Function(closure) => {
            scan_as3_stmts(&closure.body, ctx);
        }
        As3Expr::Member { object, prop } | As3Expr::Descendants { object, prop } => {
            check_as3_expr_roles(object, stmt_snip, in_loop_header, ctx);
            if let As3PropName::Computed { expr: pe, .. } = prop {
                check_as3_expr_roles(pe, stmt_snip, in_loop_header, ctx);
            }
        }
        As3Expr::Call { callee, args } | As3Expr::New { callee, args } => {
            check_as3_expr_roles(callee, stmt_snip, in_loop_header, ctx);
            for a in args {
                check_as3_expr_roles(a, stmt_snip, in_loop_header, ctx);
            }
        }
        As3Expr::SuperMethodCall { args, .. } => {
            for a in args {
                check_as3_expr_roles(a, stmt_snip, in_loop_header, ctx);
            }
        }
        As3Expr::ApplyType { base, .. }
        | As3Expr::Unary { expr: base, .. }
        | As3Expr::Delete(base)
        | As3Expr::IsType { expr: base, .. }
        | As3Expr::AsType { expr: base, .. }
        | As3Expr::Coerce { expr: base, .. } => {
            check_as3_expr_roles(base, stmt_snip, in_loop_header, ctx);
        }
        As3Expr::Binary { lhs, rhs, .. }
        | As3Expr::IsLate { lhs, rhs }
        | As3Expr::AsLate { lhs, rhs }
        | As3Expr::Assign {
            target: lhs,
            value: rhs,
            ..
        } => {
            check_as3_expr_roles(lhs, stmt_snip, in_loop_header, ctx);
            check_as3_expr_roles(rhs, stmt_snip, in_loop_header, ctx);
        }
        As3Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            check_as3_expr_roles(cond, stmt_snip, in_loop_header, ctx);
            check_as3_expr_roles(then_expr, stmt_snip, in_loop_header, ctx);
            check_as3_expr_roles(else_expr, stmt_snip, in_loop_header, ctx);
        }
        _ => {}
    }
}

// ============================================================================
// AVM1 (AS2) AST Semantic Role Analyzer (Pass 1 & Pass 2)
// ============================================================================

fn as2_unit_matches_clues(
    movie: &MovieSnapshot,
    unit_pos: usize,
    matcher: &ClueMatcher,
) -> bool {
    let Some(unit) = movie.as2_units.get(unit_pos) else {
        return false;
    };
    let Some(cl) = movie.avm1_clusters.get(unit.cluster_idx) else {
        return false;
    };
    let Some(ref cfg) = cl.cfg else {
        return false;
    };
    use afdec_avm1::action::{Action, PushValue};
    let mut active_cpool = WorkspaceGraph::movie_fallback_cpool(movie);
    for dec in cfg.instructions.values() {
        match &dec.action {
            Action::ConstantPool(p) => {
                active_cpool = p.clone();
            }
            Action::Push(vals) => {
                for pv in vals {
                    match pv {
                        PushValue::Int(v) => {
                            if matcher.explicit_numbers.contains(&i64::from(*v)) {
                                return true;
                            }
                        }
                        PushValue::Double(bits) => {
                            let f = f64::from_bits(*bits);
                            if f.is_finite()
                                && f.fract() == 0.0
                                && (i64::MIN as f64..=i64::MAX as f64).contains(&f)
                                && matcher.explicit_numbers.contains(&(f as i64))
                            {
                                return true;
                            }
                        }
                        PushValue::Float(bits) => {
                            let f = f32::from_bits(*bits);
                            if f.is_finite()
                                && f.fract() == 0.0
                                && matcher.explicit_numbers.contains(&(f as i64))
                            {
                                return true;
                            }
                        }
                        PushValue::String(s) => {
                            if matcher.matches_ident(s.as_str()).is_some() {
                                return true;
                            }
                        }
                        PushValue::Constant8(i) => {
                            if let Some(s) = active_cpool.get(usize::from(*i)) {
                                if matcher.matches_ident(s.as_str()).is_some() {
                                    return true;
                                }
                            }
                        }
                        PushValue::Constant16(i) => {
                            if let Some(s) = active_cpool.get(usize::from(*i)) {
                                if matcher.matches_ident(s.as_str()).is_some() {
                                    return true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            Action::DefineFunction { name, .. } => {
                if matcher.matches_ident(name.as_str()).is_some() {
                    return true;
                }
            }
            Action::DefineFunction2(hdr) => {
                if matcher.matches_ident(hdr.name.as_str()).is_some() {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn pass1_enrich_from_as2_program(
    prog: &As2Program,
    in_cone: bool,
    matcher: &mut ClueMatcher,
) {
    for item in &prog.items {
        match item {
            As2Item::Stmt(s) => pass1_scan_as2_stmt(s, in_cone, matcher),
            As2Item::EventHandler(ev) => {
                for s in &ev.body {
                    pass1_scan_as2_stmt(s, in_cone, matcher);
                }
            }
            As2Item::Class(cls) => {
                for m in &cls.members {
                    match m {
                        As2ClassMember::Field { name, init, .. } => {
                            if matcher.matches_ident(name.as_str()).is_some() {
                                matcher.add_identifier(name.as_str());
                                if let Some(v) = init.as_ref().and_then(as2_expr_exact_int) {
                                    matcher.add_inferred_number(v);
                                }
                            }
                            if let Some(ref ie) = init {
                                if is_as2_collection_alloc_expr(
                                    ie,
                                    in_cone,
                                    &FxHashSet::default(),
                                    matcher,
                                )
                                .is_some()
                                {
                                    matcher.add_tracked_collection(name.as_str());
                                }
                            }
                        }
                        As2ClassMember::Method { decl, .. } => {
                            for s in &decl.body {
                                pass1_scan_as2_stmt(s, in_cone, matcher);
                            }
                        }
                    }
                }
            }
            As2Item::Interface(_) => {}
        }
    }
}

fn pass1_scan_as2_stmt(st: &As2Stmt, in_cone: bool, matcher: &mut ClueMatcher) {
    match st {
        As2Stmt::Block(inner)
        | As2Stmt::With { body: inner, .. }
        | As2Stmt::TellTarget { body: inner, .. }
        | As2Stmt::IfFrameLoaded { body: inner, .. } => {
            for s in inner {
                pass1_scan_as2_stmt(s, in_cone, matcher);
            }
        }
        As2Stmt::Var(decls) => {
            for d in decls {
                if let Some(ref ie) = d.init {
                    if matcher.matches_ident(d.name.as_str()).is_some() {
                        matcher.add_identifier(d.name.as_str());
                        if let Some(v) = as2_expr_exact_int(ie) {
                            matcher.add_inferred_number(v);
                        }
                    }
                    if is_as2_collection_alloc_expr(ie, in_cone, &FxHashSet::default(), matcher)
                        .is_some()
                    {
                        matcher.add_tracked_collection(d.name.as_str());
                    }
                }
            }
        }
        As2Stmt::Expr(As2Expr::Assign { lhs, rhs, .. }) => {
            if let Some(name) = extract_as2_assigned_name(lhs) {
                if matcher.matches_ident(&name).is_some() {
                    matcher.add_identifier(&name);
                    if let Some(v) = as2_expr_exact_int(rhs) {
                        matcher.add_inferred_number(v);
                    }
                }
                if is_as2_collection_alloc_expr(rhs, in_cone, &FxHashSet::default(), matcher)
                    .is_some()
                {
                    matcher.add_tracked_collection(&name);
                }
            }
        }
        As2Stmt::Function(fn_decl) => {
            for s in &fn_decl.body {
                pass1_scan_as2_stmt(s, in_cone, matcher);
            }
        }
        As2Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            pass1_scan_as2_stmt(then_branch, in_cone, matcher);
            if let Some(eb) = else_branch {
                pass1_scan_as2_stmt(eb, in_cone, matcher);
            }
        }
        As2Stmt::While { body, .. }
        | As2Stmt::DoWhile { body, .. }
        | As2Stmt::For { body, .. }
        | As2Stmt::ForIn { body, .. } => pass1_scan_as2_stmt(body, in_cone, matcher),
        As2Stmt::Try {
            try_body,
            catch_clause,
            finally_body,
        } => {
            for s in try_body {
                pass1_scan_as2_stmt(s, in_cone, matcher);
            }
            if let Some(cc) = catch_clause {
                for s in &cc.body {
                    pass1_scan_as2_stmt(s, in_cone, matcher);
                }
            }
            if let Some(fb) = finally_body {
                for s in fb {
                    pass1_scan_as2_stmt(s, in_cone, matcher);
                }
            }
        }
        As2Stmt::Switch { cases, .. } => {
            for c in cases {
                for s in &c.body {
                    pass1_scan_as2_stmt(s, in_cone, matcher);
                }
            }
        }
        As2Stmt::Labeled { stmt, .. } => pass1_scan_as2_stmt(stmt, in_cone, matcher),
        _ => {}
    }
}

fn classify_as2_program_roles(
    movie: &MovieSnapshot,
    code_uri: &CodeUri,
    prog: &As2Program,
    in_cone: bool,
    cross_swf: bool,
    matcher: &ClueMatcher,
    out_hits: &mut Vec<ImpactCodeHit>,
) {
    let mut local_aliases = FxHashSet::default();
    let mut persistence_locals = FxHashSet::default();
    let mut ctx = As2ScanCtx {
        movie,
        code_uri,
        scope_label: code_uri.to_string(),
        in_cone,
        cross_swf,
        in_capacity_loop: false,
        local_aliases: &mut local_aliases,
        persistence_locals: &mut persistence_locals,
        matcher,
        out_hits,
        touched_clues: Vec::new(),
        persistence_ops: Vec::new(),
    };

    for item in &prog.items {
        match item {
            As2Item::Stmt(s) => scan_as2_stmt(s, &mut ctx),
            As2Item::EventHandler(ev) => {
                for s in &ev.body {
                    scan_as2_stmt(s, &mut ctx);
                }
            }
            As2Item::Class(cls) => {
                let cls_name = cls
                    .name
                    .iter()
                    .map(|i| i.as_str())
                    .collect::<Vec<_>>()
                    .join(".");
                for m in &cls.members {
                    match m {
                        As2ClassMember::Field { name, init, .. } => {
                            let mut clues = Vec::new();
                            if let Some(c) = matcher.matches_ident(name.as_str()) {
                                clues.push(c);
                            }
                            if let Some(ref ie) = init {
                                collect_as2_expr_clues(
                                    ie,
                                    in_cone,
                                    ctx.local_aliases,
                                    matcher,
                                    &mut clues,
                                );
                            }
                            clues.sort();
                            clues.dedup();
                            let snip = match init {
                                Some(ie) => format!(
                                    "var {} = {};",
                                    name.as_str(),
                                    compact_snippet(&print_as2_expr(ie))
                                ),
                                None => format!("var {};", name.as_str()),
                            };
                            if !clues.is_empty() {
                                ctx.out_hits.push(ImpactCodeHit {
                                    uri: code_uri.clone(),
                                    movie: movie.alias.clone(),
                                    vm: movie.vm,
                                    role: ImpactRole::ConstantOrFieldDefinition,
                                    member_or_symbol: Some(format!("{cls_name}#{}", name.as_str())),
                                    snippet: snip.clone(),
                                    evidence: format!(
                                        "AS2 class field `{cls_name}#{}` defines target property",
                                        name.as_str()
                                    ),
                                    matched_clues: clues,
                                    polymorphic_contract_risk: false,
                                    contract_detail: None,
                                    cross_swf,
                                });
                            }
                            if let Some(ref ie) = init {
                                check_as2_expr_roles(ie, &snip, false, &mut ctx);
                            }
                        }
                        As2ClassMember::Method { decl, .. } => {
                            scan_as2_fn_decl(decl, Some(&cls_name), &mut ctx);
                        }
                    }
                }
            }
            As2Item::Interface(_) => {}
        }
    }

    if !ctx.persistence_ops.is_empty() && !ctx.touched_clues.is_empty() {
        let already = ctx
            .out_hits
            .iter()
            .any(|h| h.uri == *code_uri && h.role == ImpactRole::SerializationOrPersistence);
        if !already {
            let (snip, op_desc) = ctx.persistence_ops[0].clone();
            let mut clues = ctx.touched_clues.clone();
            clues.sort();
            clues.dedup();
            ctx.out_hits.push(ImpactCodeHit {
                uri: code_uri.clone(),
                movie: movie.alias.clone(),
                vm: movie.vm,
                role: ImpactRole::SerializationOrPersistence,
                member_or_symbol: Some(ctx.scope_label.clone()),
                snippet: snip,
                evidence: format!(
                    "AS2 persistence/serialization ({op_desc}) coupled with target slice"
                ),
                matched_clues: clues,
                polymorphic_contract_risk: false,
                contract_detail: None,
                cross_swf,
            });
        }
    }
}

struct As2ScanCtx<'a> {
    movie: &'a MovieSnapshot,
    code_uri: &'a CodeUri,
    scope_label: String,
    in_cone: bool,
    cross_swf: bool,
    in_capacity_loop: bool,
    local_aliases: &'a mut FxHashSet<String>,
    persistence_locals: &'a mut FxHashSet<String>,
    matcher: &'a ClueMatcher,
    out_hits: &'a mut Vec<ImpactCodeHit>,
    touched_clues: Vec<String>,
    persistence_ops: Vec<(String, String)>,
}

fn scan_as2_fn_decl(
    decl: &As2FnDecl,
    class_prefix: Option<&str>,
    ctx: &mut As2ScanCtx<'_>,
) {
    let prev_label = ctx.scope_label.clone();
    if let Some(ref fname) = decl.name {
        ctx.scope_label = match class_prefix {
            Some(c) => format!("{c}#{}", fname.as_str()),
            None => fname.as_str().to_owned(),
        };
    }
    for s in &decl.body {
        scan_as2_stmt(s, ctx);
    }
    ctx.scope_label = prev_label;
}

fn scan_as2_stmt(st: &As2Stmt, ctx: &mut As2ScanCtx<'_>) {
    match st {
        As2Stmt::Block(inner)
        | As2Stmt::With { body: inner, .. }
        | As2Stmt::TellTarget { body: inner, .. }
        | As2Stmt::IfFrameLoaded { body: inner, .. } => {
            for s in inner {
                scan_as2_stmt(s, ctx);
            }
        }
        As2Stmt::Function(fn_decl) => scan_as2_fn_decl(fn_decl, None, ctx),
        As2Stmt::Var(decls) => {
            let snip = compact_snippet(&print_as2_stmt(st));
            for d in decls {
                if let Some(ref ie) = d.init {
                    if as2_expr_is_persistence_op(ie, ctx.persistence_locals).is_some() {
                        ctx.persistence_locals.insert(d.name.as_str().to_owned());
                    }
                    let mut clues = Vec::new();
                    collect_as2_expr_clues(
                        ie,
                        ctx.in_cone,
                        ctx.local_aliases,
                        ctx.matcher,
                        &mut clues,
                    );
                    let name_clue = ctx.matcher.matches_ident(d.name.as_str());
                    if name_clue.is_some()
                        || (!clues.is_empty() && as2_expr_exact_int(ie).is_some())
                    {
                        let mut all_c = clues.clone();
                        if let Some(nc) = name_clue {
                            all_c.push(nc);
                        }
                        all_c.sort();
                        all_c.dedup();
                        ctx.local_aliases.insert(d.name.as_str().to_owned());
                        ctx.touched_clues.extend(all_c.iter().cloned());
                        if is_as2_collection_alloc_expr(
                            ie,
                            ctx.in_cone,
                            ctx.local_aliases,
                            ctx.matcher,
                        )
                        .is_none()
                        {
                            ctx.out_hits.push(ImpactCodeHit {
                                uri: ctx.code_uri.clone(),
                                movie: ctx.movie.alias.clone(),
                                vm: ctx.movie.vm,
                                role: ImpactRole::ConstantOrFieldDefinition,
                                member_or_symbol: Some(ctx.scope_label.clone()),
                                snippet: snip.clone(),
                                evidence: format!(
                                    "AS2 variable `{}` initializes target bound/property",
                                    d.name.as_str()
                                ),
                                matched_clues: all_c,
                                polymorphic_contract_risk: false,
                                contract_detail: None,
                                cross_swf: ctx.cross_swf,
                            });
                        }
                    }
                    check_as2_expr_roles(ie, &snip, false, ctx);
                }
            }
        }
        As2Stmt::Expr(e) => {
            let snip = compact_snippet(&print_as2_stmt(st));
            if let As2Expr::Assign { lhs, rhs, .. } = e {
                if let Some(lhs_name) = extract_as2_assigned_name(lhs) {
                    if as2_expr_is_persistence_op(rhs, ctx.persistence_locals).is_some() {
                        ctx.persistence_locals.insert(lhs_name.clone());
                    }
                    let mut clues = Vec::new();
                    collect_as2_expr_clues(
                        rhs,
                        ctx.in_cone,
                        ctx.local_aliases,
                        ctx.matcher,
                        &mut clues,
                    );
                    let lhs_clue = ctx.matcher.matches_ident(&lhs_name);
                    if (lhs_clue.is_some() && as2_expr_exact_int(rhs).is_some())
                        || (lhs_clue.is_some()
                            && is_screaming_const_name(&lhs_name)
                            && is_as2_collection_alloc_expr(
                                rhs,
                                ctx.in_cone,
                                ctx.local_aliases,
                                ctx.matcher,
                            )
                            .is_none())
                    {
                        let mut all_c = clues.clone();
                        if let Some(lc) = lhs_clue {
                            all_c.push(lc);
                        }
                        all_c.sort();
                        all_c.dedup();
                        ctx.local_aliases.insert(lhs_name.clone());
                        ctx.out_hits.push(ImpactCodeHit {
                            uri: ctx.code_uri.clone(),
                            movie: ctx.movie.alias.clone(),
                            vm: ctx.movie.vm,
                            role: ImpactRole::ConstantOrFieldDefinition,
                            member_or_symbol: Some(ctx.scope_label.clone()),
                            snippet: snip.clone(),
                            evidence: format!(
                                "AS2 definition `{lhs_name}` assigns target capacity/constant"
                            ),
                            matched_clues: all_c,
                            polymorphic_contract_risk: false,
                            contract_detail: None,
                            cross_swf: ctx.cross_swf,
                        });
                    }
                }
            }
            if ctx.in_capacity_loop && is_as2_loop_slot_populate_expr(e) {
                let mut clues = ctx.touched_clues.clone();
                clues.sort();
                clues.dedup();
                ctx.out_hits.push(ImpactCodeHit {
                    uri: ctx.code_uri.clone(),
                    movie: ctx.movie.alias.clone(),
                    vm: ctx.movie.vm,
                    role: ImpactRole::CollectionOrSlotAllocation,
                    member_or_symbol: Some(ctx.scope_label.clone()),
                    snippet: snip.clone(),
                    evidence: "AS2 slot/clip population inside capacity-bounded loop".to_owned(),
                    matched_clues: clues,
                    polymorphic_contract_risk: false,
                    contract_detail: None,
                    cross_swf: ctx.cross_swf,
                });
            }
            check_as2_expr_roles(e, &snip, false, ctx);
        }
        As2Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            let snip = format!("if ({})", compact_snippet(&print_as2_expr(cond)));
            check_as2_expr_roles(cond, &snip, false, ctx);
            scan_as2_stmt(then_branch, ctx);
            if let Some(eb) = else_branch {
                scan_as2_stmt(eb, ctx);
            }
        }
        As2Stmt::For {
            init,
            cond,
            update,
            body,
        } => {
            let mut loop_clues = Vec::new();
            if let Some(ref c) = cond {
                collect_as2_expr_clues(
                    c,
                    ctx.in_cone,
                    ctx.local_aliases,
                    ctx.matcher,
                    &mut loop_clues,
                );
            }
            if let Some(ref fi) = init {
                match fi {
                    As2ForInit::Var(decls) => {
                        for d in decls {
                            if let Some(ref ie) = d.init {
                                collect_as2_expr_clues(
                                    ie,
                                    ctx.in_cone,
                                    ctx.local_aliases,
                                    ctx.matcher,
                                    &mut loop_clues,
                                );
                            }
                        }
                    }
                    As2ForInit::Expr(ie) => {
                        collect_as2_expr_clues(
                            ie,
                            ctx.in_cone,
                            ctx.local_aliases,
                            ctx.matcher,
                            &mut loop_clues,
                        );
                    }
                }
            }
            loop_clues.sort();
            loop_clues.dedup();
            let snip = format!(
                "for (...; {}; ...)",
                cond.as_ref()
                    .map(|c| compact_snippet(&print_as2_expr(c)))
                    .unwrap_or_default()
            );
            if !loop_clues.is_empty() {
                ctx.touched_clues.extend(loop_clues.iter().cloned());
                ctx.out_hits.push(ImpactCodeHit {
                    uri: ctx.code_uri.clone(),
                    movie: ctx.movie.alias.clone(),
                    vm: ctx.movie.vm,
                    role: ImpactRole::LoopIterationBound,
                    member_or_symbol: Some(ctx.scope_label.clone()),
                    snippet: snip.clone(),
                    evidence: "AS2 `for` loop bound depends on target capacity/collection"
                        .to_owned(),
                    matched_clues: loop_clues.clone(),
                    polymorphic_contract_risk: false,
                    contract_detail: None,
                    cross_swf: ctx.cross_swf,
                });
            }
            if let Some(ref c) = cond {
                check_as2_expr_roles(c, &snip, true, ctx);
            }
            if let Some(ref u) = update {
                check_as2_expr_roles(u, &snip, true, ctx);
            }
            let prev = ctx.in_capacity_loop;
            ctx.in_capacity_loop |= !loop_clues.is_empty();
            scan_as2_stmt(body, ctx);
            ctx.in_capacity_loop = prev;
        }
        As2Stmt::While { cond, body } | As2Stmt::DoWhile { cond, body } => {
            let mut loop_clues = Vec::new();
            collect_as2_expr_clues(
                cond,
                ctx.in_cone,
                ctx.local_aliases,
                ctx.matcher,
                &mut loop_clues,
            );
            loop_clues.sort();
            loop_clues.dedup();
            let snip = format!("while ({})", compact_snippet(&print_as2_expr(cond)));
            if !loop_clues.is_empty() {
                ctx.touched_clues.extend(loop_clues.iter().cloned());
                ctx.out_hits.push(ImpactCodeHit {
                    uri: ctx.code_uri.clone(),
                    movie: ctx.movie.alias.clone(),
                    vm: ctx.movie.vm,
                    role: ImpactRole::LoopIterationBound,
                    member_or_symbol: Some(ctx.scope_label.clone()),
                    snippet: snip.clone(),
                    evidence: "AS2 loop bound depends on target capacity/collection".to_owned(),
                    matched_clues: loop_clues.clone(),
                    polymorphic_contract_risk: false,
                    contract_detail: None,
                    cross_swf: ctx.cross_swf,
                });
            }
            check_as2_expr_roles(cond, &snip, true, ctx);
            let prev = ctx.in_capacity_loop;
            ctx.in_capacity_loop |= !loop_clues.is_empty();
            scan_as2_stmt(body, ctx);
            ctx.in_capacity_loop = prev;
        }
        As2Stmt::ForIn {
            binding,
            object,
            body,
        } => {
            let mut loop_clues = Vec::new();
            collect_as2_expr_clues(
                object,
                ctx.in_cone,
                ctx.local_aliases,
                ctx.matcher,
                &mut loop_clues,
            );
            if as2_expr_touches_tracked_collection(object, ctx.matcher) {
                loop_clues.push("tracked_collection".to_owned());
            }
            loop_clues.sort();
            loop_clues.dedup();
            let snip = format!("for (... in {})", compact_snippet(&print_as2_expr(object)));
            if !loop_clues.is_empty() {
                ctx.touched_clues.extend(loop_clues.iter().cloned());
                ctx.out_hits.push(ImpactCodeHit {
                    uri: ctx.code_uri.clone(),
                    movie: ctx.movie.alias.clone(),
                    vm: ctx.movie.vm,
                    role: ImpactRole::LoopIterationBound,
                    member_or_symbol: Some(ctx.scope_label.clone()),
                    snippet: snip.clone(),
                    evidence: "AS2 `for-in` loop over capacity-coupled collection".to_owned(),
                    matched_clues: loop_clues.clone(),
                    polymorphic_contract_risk: false,
                    contract_detail: None,
                    cross_swf: ctx.cross_swf,
                });
            }
            if let As2ForInBinding::Target(ref t) = binding {
                check_as2_expr_roles(t, &snip, true, ctx);
            }
            check_as2_expr_roles(object, &snip, true, ctx);
            let prev = ctx.in_capacity_loop;
            ctx.in_capacity_loop |= !loop_clues.is_empty();
            scan_as2_stmt(body, ctx);
            ctx.in_capacity_loop = prev;
        }
        As2Stmt::Return(Some(e)) | As2Stmt::Throw(e) => {
            let snip = compact_snippet(&print_as2_stmt(st));
            check_as2_expr_roles(e, &snip, false, ctx);
        }
        As2Stmt::Switch {
            discriminant,
            cases,
        } => {
            let snip = format!("switch ({})", compact_snippet(&print_as2_expr(discriminant)));
            check_as2_expr_roles(discriminant, &snip, false, ctx);
            for c in cases {
                if let Some(ref t) = c.test {
                    let cs = format!("case {}:", compact_snippet(&print_as2_expr(t)));
                    check_as2_expr_roles(t, &cs, false, ctx);
                }
                for s in &c.body {
                    scan_as2_stmt(s, ctx);
                }
            }
        }
        As2Stmt::Try {
            try_body,
            catch_clause,
            finally_body,
        } => {
            for s in try_body {
                scan_as2_stmt(s, ctx);
            }
            if let Some(cc) = catch_clause {
                for s in &cc.body {
                    scan_as2_stmt(s, ctx);
                }
            }
            if let Some(fb) = finally_body {
                for s in fb {
                    scan_as2_stmt(s, ctx);
                }
            }
        }
        As2Stmt::Labeled { stmt, .. } => scan_as2_stmt(stmt, ctx),
        _ => {}
    }
}

fn check_as2_expr_roles(
    expr: &As2Expr,
    stmt_snip: &str,
    in_loop_header: bool,
    ctx: &mut As2ScanCtx<'_>,
) {
    let mut expr_clues = Vec::new();
    collect_as2_expr_clues(
        expr,
        ctx.in_cone,
        ctx.local_aliases,
        ctx.matcher,
        &mut expr_clues,
    );
    if !expr_clues.is_empty() {
        ctx.touched_clues.extend(expr_clues.iter().cloned());
    }

    if let Some(alloc_clues) =
        is_as2_collection_alloc_expr(expr, ctx.in_cone, ctx.local_aliases, ctx.matcher)
    {
        ctx.out_hits.push(ImpactCodeHit {
            uri: ctx.code_uri.clone(),
            movie: ctx.movie.alias.clone(),
            vm: ctx.movie.vm,
            role: ImpactRole::CollectionOrSlotAllocation,
            member_or_symbol: Some(ctx.scope_label.clone()),
            snippet: stmt_snip.to_owned(),
            evidence: format!(
                "AS2 collection allocation (`{}`) sized by target capacity",
                compact_snippet(&print_as2_expr(expr))
            ),
            matched_clues: alloc_clues,
            polymorphic_contract_risk: false,
            contract_detail: None,
            cross_swf: ctx.cross_swf,
        });
    }

    if let Some(op_desc) = as2_expr_is_persistence_op(expr, ctx.persistence_locals) {
        ctx.persistence_ops
            .push((stmt_snip.to_owned(), op_desc.clone()));
        if !expr_clues.is_empty() || ctx.in_capacity_loop {
            let mut clues = if !expr_clues.is_empty() {
                expr_clues.clone()
            } else {
                ctx.touched_clues.clone()
            };
            clues.sort();
            clues.dedup();
            ctx.out_hits.push(ImpactCodeHit {
                uri: ctx.code_uri.clone(),
                movie: ctx.movie.alias.clone(),
                vm: ctx.movie.vm,
                role: ImpactRole::SerializationOrPersistence,
                member_or_symbol: Some(ctx.scope_label.clone()),
                snippet: stmt_snip.to_owned(),
                evidence: format!(
                    "AS2 persistence/serialization ({op_desc}) coupled with target slice"
                ),
                matched_clues: clues,
                polymorphic_contract_risk: false,
                contract_detail: None,
                cross_swf: ctx.cross_swf,
            });
        }
    }

    if !in_loop_header {
        if let As2Expr::Binary { op, lhs, rhs } = expr {
            if is_as2_comparison_op(*op) {
                let mut pred_clues = Vec::new();
                collect_as2_expr_clues(
                    lhs,
                    ctx.in_cone,
                    ctx.local_aliases,
                    ctx.matcher,
                    &mut pred_clues,
                );
                collect_as2_expr_clues(
                    rhs,
                    ctx.in_cone,
                    ctx.local_aliases,
                    ctx.matcher,
                    &mut pred_clues,
                );
                pred_clues.sort();
                pred_clues.dedup();
                if !pred_clues.is_empty() {
                    ctx.out_hits.push(ImpactCodeHit {
                        uri: ctx.code_uri.clone(),
                        movie: ctx.movie.alias.clone(),
                        vm: ctx.movie.vm,
                        role: ImpactRole::BoundaryPredicate,
                        member_or_symbol: Some(ctx.scope_label.clone()),
                        snippet: stmt_snip.to_owned(),
                        evidence: format!(
                            "AS2 boundary predicate `{}` against target capacity",
                            compact_snippet(&print_as2_expr(expr))
                        ),
                        matched_clues: pred_clues,
                        polymorphic_contract_risk: false,
                        contract_detail: None,
                        cross_swf: ctx.cross_swf,
                    });
                    return;
                }
            }
        }
    }

    match expr {
        As2Expr::Array(items) | As2Expr::Seq(items) => {
            for e in items {
                check_as2_expr_roles(e, stmt_snip, in_loop_header, ctx);
            }
        }
        As2Expr::Object(entries) => {
            for (_, v) in entries {
                check_as2_expr_roles(v, stmt_snip, in_loop_header, ctx);
            }
        }
        As2Expr::Member { object, .. }
        | As2Expr::Unary { expr: object, .. }
        | As2Expr::Update { target: object, .. } => {
            check_as2_expr_roles(object, stmt_snip, in_loop_header, ctx);
        }
        As2Expr::Index { object, index }
        | As2Expr::Binary {
            lhs: object,
            rhs: index,
            ..
        }
        | As2Expr::Assign {
            lhs: object,
            rhs: index,
            ..
        } => {
            check_as2_expr_roles(object, stmt_snip, in_loop_header, ctx);
            check_as2_expr_roles(index, stmt_snip, in_loop_header, ctx);
        }
        As2Expr::Call { callee, args } | As2Expr::New { callee, args } => {
            check_as2_expr_roles(callee, stmt_snip, in_loop_header, ctx);
            for a in args {
                check_as2_expr_roles(a, stmt_snip, in_loop_header, ctx);
            }
        }
        As2Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            check_as2_expr_roles(cond, stmt_snip, in_loop_header, ctx);
            check_as2_expr_roles(then_expr, stmt_snip, in_loop_header, ctx);
            check_as2_expr_roles(else_expr, stmt_snip, in_loop_header, ctx);
        }
        As2Expr::Function(fn_decl) => scan_as2_fn_decl(fn_decl, None, ctx),
        _ => {}
    }
}

// ============================================================================
// Role 6: Callers, Callees & Polymorphic Contract Overrides
// ============================================================================

fn collect_callers_and_overrides(
    graph: &WorkspaceGraph,
    seed_nodes: &FxHashSet<XrefNodeId>,
    touched_code_nodes: &FxHashSet<XrefNodeId>,
    primary_movies: &BTreeSet<String>,
    out_hits: &mut Vec<ImpactCodeHit>,
    cone_nodes: &mut FxHashSet<XrefNodeId>,
    symbol_reasons: &mut FxHashMap<(MovieId, CharacterId), String>,
) {
    let mut focus_nodes: Vec<XrefNodeId> = seed_nodes
        .iter()
        .chain(touched_code_nodes.iter())
        .cloned()
        .collect();
    focus_nodes.sort();
    focus_nodes.dedup();

    let mut focus_methods: BTreeSet<(MovieId, afdec_core::AbcId, u32)> = BTreeSet::new();

    for node in &focus_nodes {
        if let XrefNodeId::As3Method(mid, abc_id, m_id) = node {
            focus_methods.insert((*mid, *abc_id, m_id.0));
        }

        // Incoming callers / property accessors
        for edge in graph.xref.incoming(node) {
            if !matches!(
                edge.kind,
                XrefEdgeKind::CallsMethod
                    | XrefEdgeKind::ReadsProp
                    | XrefEdgeKind::WritesProp
                    | XrefEdgeKind::Instantiates
            ) {
                continue;
            }
            if &edge.from == node {
                continue;
            }
            if let Some((caller_uri, caller_movie, caller_vm, caller_label)) =
                xref_node_to_code_uri(graph, &edge.from)
            {
                let target_desc = graph.format_xref_node(&edge.to);
                let cross_swf = is_edge_cross_swf(&edge.from, &edge.to)
                    || (!primary_movies.is_empty() && !primary_movies.contains(&caller_movie));
                let poly_risk = cross_swf && edge.kind == XrefEdgeKind::CallsMethod;
                let contract_detail = poly_risk.then(|| {
                    format!(
                        "cross-SWF caller `{caller_uri}` invokes `{target_desc}`; changing parameter/return signature breaks cross-SWF ApplicationDomain linkage"
                    )
                });
                out_hits.push(ImpactCodeHit {
                    uri: caller_uri,
                    movie: caller_movie,
                    vm: caller_vm,
                    role: ImpactRole::CallersAndOverrides,
                    member_or_symbol: caller_label,
                    snippet: edge
                        .location_hint
                        .clone()
                        .unwrap_or_else(|| format!("{:?} -> {target_desc}", edge.kind)),
                    evidence: format!(
                        "upstream caller references `{target_desc}` via `{:?}`",
                        edge.kind
                    ),
                    matched_clues: vec![target_desc],
                    polymorphic_contract_risk: poly_risk,
                    contract_detail,
                    cross_swf,
                });
                cone_nodes.insert(edge.from.clone());
            } else if let XrefNodeId::Symbol(smid, scid) = edge.from {
                cone_nodes.insert(edge.from.clone());
                symbol_reasons
                    .entry((smid, scid))
                    .or_insert_with(|| format!("instantiates/binds `{}`", graph.format_xref_node(node)));
            }
        }

        // Direct outgoing `CallsMethod` callees from seed methods
        if seed_nodes.contains(node) {
            for edge in graph.xref.outgoing(node) {
                if edge.kind != XrefEdgeKind::CallsMethod || &edge.to == node {
                    continue;
                }
                if let Some((callee_uri, callee_movie, callee_vm, callee_label)) =
                    xref_node_to_code_uri(graph, &edge.to)
                {
                    let from_desc = graph.format_xref_node(&edge.from);
                    let cross_swf = is_edge_cross_swf(&edge.from, &edge.to)
                        || (!primary_movies.is_empty() && !primary_movies.contains(&callee_movie));
                    out_hits.push(ImpactCodeHit {
                        uri: callee_uri,
                        movie: callee_movie,
                        vm: callee_vm,
                        role: ImpactRole::CallersAndOverrides,
                        member_or_symbol: callee_label,
                        snippet: edge
                            .location_hint
                            .clone()
                            .unwrap_or_else(|| format!("called by {from_desc}")),
                        evidence: format!("downstream callee invoked by `{from_desc}`"),
                        matched_clues: vec![from_desc],
                        polymorphic_contract_risk: cross_swf,
                        contract_detail: cross_swf.then(|| {
                            "cross-SWF callee signature coupled across ApplicationDomain".to_owned()
                        }),
                        cross_swf,
                    });
                }
            }
        }
    }

    // Polymorphic Inheritance & Interface Contract Analysis across all mounted SWFs!
    for (mid, abc_id, method_idx) in focus_methods {
        let Some(movie) = graph.movies.get(&mid) else {
            continue;
        };
        let Some(abc) = movie.abcs.iter().find(|a| a.abc_id == abc_id) else {
            continue;
        };
        let Some((qname, member_name, is_static, anchor)) =
            describe_as3_method_member(abc, method_idx)
        else {
            continue;
        };
        if is_static || member_name == "constructor" || member_name == "cinit" {
            continue;
        }
        let Some(cls_entry) = graph.app_domains.resolve_class_in_movie(&qname, mid) else {
            continue;
        };

        // A. Upward: check superclasses and implemented interfaces for polymorphic base declaration
        let mut ancestor_stack: Vec<ResolvedClassId> = Vec::new();
        if let Some(ref sup) = cls_entry.superclass {
            ancestor_stack.push(sup.clone());
        }
        ancestor_stack.extend(cls_entry.interfaces.iter().cloned());
        let mut visited_anc = FxHashSet::default();
        while let Some(anc_id) = ancestor_stack.pop() {
            if !visited_anc.insert(anc_id.clone()) {
                continue;
            }
            if let Some(anc_entry) = graph.app_domains.get_by_id(&anc_id) {
                if let Some(sigs) = anc_entry.instance_members.get(&member_name) {
                    if let Some(sig) = sigs.first() {
                        if let Some(anc_movie) = graph.movies.get(&anc_entry.movie_id) {
                            let anc_anchor = member_anchor_for_domain_sig(sig);
                            let anc_uri =
                                CodeUri::as3(&anc_movie.alias, &anc_entry.qname, Some(anc_anchor));
                            let cross_swf = anc_entry.movie_id != mid
                                || (!primary_movies.is_empty()
                                    && !primary_movies.contains(&anc_movie.alias));
                            let kind_word = if anc_entry.is_interface {
                                "interface contract"
                            } else {
                                "superclass virtual method"
                            };
                            out_hits.push(ImpactCodeHit {
                                uri: anc_uri,
                                movie: anc_movie.alias.clone(),
                                vm: anc_movie.vm,
                                role: ImpactRole::CallersAndOverrides,
                                member_or_symbol: Some(format!(
                                    "{}#{}",
                                    anc_entry.qname, member_name
                                )),
                                snippet: format!("{}#{}", anc_entry.qname, member_name),
                                evidence: format!(
                                    "`{qname}#{anchor}` overrides/implements {kind_word} `{}#{member_name}`",
                                    anc_entry.qname
                                ),
                                matched_clues: vec![format!("{qname}#{anchor}")],
                                polymorphic_contract_risk: true,
                                contract_detail: Some(format!(
                                    "changing signature of `{qname}#{anchor}` without updating {kind_word} `{}#{member_name}` causes AVM2 VerifyError #1053",
                                    anc_entry.qname
                                )),
                                cross_swf,
                            });
                        }
                    }
                }
                if let Some(ref sup) = anc_entry.superclass {
                    ancestor_stack.push(sup.clone());
                }
                ancestor_stack.extend(anc_entry.interfaces.iter().cloned());
            }
        }

        // B. Downward: check all derived subclasses across the workspace (`derived_class_cone`)
        let derived = graph
            .app_domains
            .derived_class_cone(std::slice::from_ref(&qname));
        for sub_qname in derived {
            if sub_qname == qname {
                continue;
            }
            for sub_entry in graph
                .app_domains
                .all_classes()
                .filter(|e| e.qname == sub_qname)
            {
                if let Some(sigs) = sub_entry.instance_members.get(&member_name) {
                    if let Some(sig) = sigs.first() {
                        if let Some(sub_movie) = graph.movies.get(&sub_entry.movie_id) {
                            let sub_anchor = member_anchor_for_domain_sig(sig);
                            let sub_uri =
                                CodeUri::as3(&sub_movie.alias, &sub_entry.qname, Some(sub_anchor));
                            let cross_swf = sub_entry.movie_id != mid
                                || (!primary_movies.is_empty()
                                    && !primary_movies.contains(&sub_movie.alias));
                            out_hits.push(ImpactCodeHit {
                                uri: sub_uri,
                                movie: sub_movie.alias.clone(),
                                vm: sub_movie.vm,
                                role: ImpactRole::CallersAndOverrides,
                                member_or_symbol: Some(format!(
                                    "{}#{}",
                                    sub_entry.qname, member_name
                                )),
                                snippet: format!("override {}#{}", sub_entry.qname, member_name),
                                evidence: format!(
                                    "subclass `{}` overrides `{qname}#{anchor}`",
                                    sub_entry.qname
                                ),
                                matched_clues: vec![format!("{qname}#{anchor}")],
                                polymorphic_contract_risk: true,
                                contract_detail: Some(format!(
                                    "subclass `{}#{member_name}` overrides `{qname}#{anchor}`; signature change breaks override verification (#1053)",
                                    sub_entry.qname
                                )),
                                cross_swf,
                            });
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Scene, UI Grid Regularity, 9-Slice Background & Asset Coupling
// ============================================================================

fn discover_ui_symbols_by_clues(
    graph: &WorkspaceGraph,
    candidate_movies: &[MovieId],
    matcher: &ClueMatcher,
    numeric_clues: &[i64],
    cone_nodes: &mut FxHashSet<XrefNodeId>,
    symbol_reasons: &mut FxHashMap<(MovieId, CharacterId), String>,
) {
    let clue_counts: FxHashSet<usize> = numeric_clues
        .iter()
        .copied()
        .filter(|&v| (2..=4096).contains(&v))
        .map(|v| v as usize)
        .collect();

    for &mid in candidate_movies {
        let Some(movie) = graph.movies.get(&mid) else {
            continue;
        };
        for (&owner_cid, tl) in &*movie.timelines {
            let grids = detect_timeline_grid_layouts(graph, movie, owner_cid, tl, numeric_clues);
            for g in &grids {
                let count_matches = g.matches_capacity_clue.is_some()
                    && clue_counts.contains(&g.instance_count);
                let name_matches = g
                    .instance_name_pattern
                    .as_deref()
                    .is_some_and(|p| matcher.matches_ident(p).is_some())
                    || movie
                        .as3_symbol_bindings
                        .get(&owner_cid)
                        .is_some_and(|c| matcher.matches_ident(c).is_some())
                    || movie
                        .as2_exports
                        .get(&owner_cid)
                        .is_some_and(|exps| exps.iter().any(|e| matcher.matches_ident(e).is_some()));
                if count_matches || name_matches {
                    cone_nodes.insert(XrefNodeId::Symbol(mid, owner_cid));
                    symbol_reasons.entry((mid, owner_cid)).or_insert_with(|| {
                        format!(
                            "contains {}x{} repeated slot grid ({} instances)",
                            g.cols, g.rows, g.instance_count
                        )
                    });
                    cone_nodes.insert(XrefNodeId::Symbol(mid, g.cell_character_id));
                    symbol_reasons
                        .entry((mid, g.cell_character_id))
                        .or_insert_with(|| "repeated grid slot cell symbol".to_owned());
                }
            }
        }
    }
}

fn build_scene_and_asset_slice(
    graph: &WorkspaceGraph,
    cone_nodes: &FxHashSet<XrefNodeId>,
    initial_reasons: &FxHashMap<(MovieId, CharacterId), String>,
    numeric_clues: &[i64],
) -> Result<
    (
        Vec<ImpactSymbolSlice>,
        Vec<GridLayoutCoupling>,
        Vec<ImpactAssetRef>,
    ),
    GraphError,
> {
    let mut slice_symbols: BTreeMap<(MovieId, CharacterId), String> = BTreeMap::new();
    for (&k, v) in initial_reasons {
        slice_symbols.insert(k, v.clone());
    }
    for node in cone_nodes {
        match node {
            XrefNodeId::Symbol(mid, cid) => {
                slice_symbols
                    .entry((*mid, *cid))
                    .or_insert_with(|| "referenced in cross-reference slice".to_owned());
            }
            XrefNodeId::TextVariable(mid, cid, var) => {
                slice_symbols
                    .entry((*mid, *cid))
                    .or_insert_with(|| format!("binds text variable `{var}`"));
            }
            _ => {}
        }
    }

    // 1. Expand UPWARD to parent `DefineSprite` containers (and `Stage` if direct parent)
    //    and across `ImportAssets` (`resolved_imports`) so container timelines & grids are analyzed!
    let mut upward_queue: VecDeque<(MovieId, CharacterId, u8)> = slice_symbols
        .keys()
        .copied()
        .map(|(m, c)| (m, c, 0))
        .collect();
    while let Some((mid, cid, depth)) = upward_queue.pop_front() {
        let next_depth = depth.saturating_add(1);
        // Check local timeline/button parents via `Instantiates` incoming edges
        let sym_node = XrefNodeId::Symbol(mid, cid);
        for edge in graph.xref.incoming(&sym_node) {
            if matches!(
                edge.kind,
                XrefEdgeKind::Instantiates | XrefEdgeKind::ImportsFrom
            ) {
                if let XrefNodeId::Symbol(pmid, pcid) = edge.from {
                    if !slice_symbols.contains_key(&(pmid, pcid)) {
                        let reason = if edge.kind == XrefEdgeKind::ImportsFrom {
                            format!(
                                "imports external symbol `{}`",
                                format_symbol_uri(graph, mid, cid)
                            )
                        } else {
                            format!(
                                "parent container placing `{}`",
                                format_symbol_uri(graph, mid, cid)
                            )
                        };
                        slice_symbols.insert((pmid, pcid), reason);
                        upward_queue.push_back((pmid, pcid, next_depth));
                    }
                }
            }
        }
        // Follow resolved outbound `ImportAssets` into provider SWF!
        if let Some(resolved) = graph.resolved_imports.get(&(mid, cid)) {
            let key = (resolved.target_movie, resolved.target_char_id);
            if !slice_symbols.contains_key(&key) {
                slice_symbols.insert(
                    key,
                    format!(
                        "exported provider symbol `{}` imported by `{}`",
                        resolved.export_name,
                        format_symbol_uri(graph, mid, cid)
                    ),
                );
                upward_queue.push_back((resolved.target_movie, resolved.target_char_id, next_depth));
            }
        }
    }

    // 2. Expand DOWNWARD from container sprites/buttons in the slice so child cells, 9-slice
    //    backgrounds, dynamic text fields, and leaf assets (bitmaps/shapes/fonts/binaries) are captured.
    let mut asset_referrers: BTreeMap<(MovieId, CharacterId), BTreeSet<SymbolUri>> =
        BTreeMap::new();
    let mut down_queue: VecDeque<(MovieId, CharacterId, u8)> = slice_symbols
        .keys()
        .copied()
        .filter(|&(_m, c)| !c.is_stage() || slice_symbols.len() <= 2)
        .map(|(m, c)| (m, c, 0))
        .collect();
    let mut visited_down: FxHashSet<(MovieId, CharacterId)> = FxHashSet::default();

    while let Some((mid, cid, depth)) = down_queue.pop_front() {
        if !visited_down.insert((mid, cid)) {
            continue;
        }
        let next_depth = depth.saturating_add(1);
        let Some(movie) = graph.movies.get(&mid) else {
            continue;
        };
        let owner_sym_uri = symbol_uri_for(movie, cid);

        // Follow cross-SWF ImportAssets target
        if let Some(resolved) = graph.resolved_imports.get(&(mid, cid)) {
            let target_key = (resolved.target_movie, resolved.target_char_id);
            slice_symbols.entry(target_key).or_insert_with(|| {
                format!(
                    "resolved cross-SWF `ImportAssets` target for `{}`",
                    resolved.export_name
                )
            });
            down_queue.push_back((target_key.0, target_key.1, next_depth));
        }

        // Timeline children
        if let Some(tl) = movie.timelines.get(&cid) {
            for tr in &tl.tracks {
                if tr.character_id.is_stage() {
                    continue;
                }
                let child_key = (mid, tr.character_id);
                if let Some(entry) = movie.symbols.get(&tr.character_id) {
                    if is_leaf_asset_kind(entry.kind) {
                        asset_referrers
                            .entry(child_key)
                            .or_default()
                            .insert(owner_sym_uri.clone());
                    }
                    if !cid.is_stage() {
                        slice_symbols.entry(child_key).or_insert_with(|| {
                            format!("child placed on `{owner_sym_uri}` at depth {}", tr.depth)
                        });
                    }
                    down_queue.push_back((mid, tr.character_id, next_depth));
                }
            }
        }

        // Tag-level referenced IDs & shape bitmap fill references
        if !cid.is_stage() {
            if let Some(entry) = movie.symbols.get(&cid) {
                if is_leaf_asset_kind(entry.kind) {
                    asset_referrers
                        .entry((mid, cid))
                        .or_default()
                        .insert(owner_sym_uri.clone());
                }
                let mut dep_cids: Vec<CharacterId> = Vec::new();
                if let Some(slot) = movie.container.tags.get(entry.tag_index) {
                    dep_cids.extend(slot.referenced_ids());
                    dep_cids.extend(slot.shape_bitmap_refs().iter().copied());
                }
                if matches!(entry.kind, SymbolKind::Shape | SymbolKind::MorphShape) {
                    if let Ok(vg_spec) = graph.read_vg(&owner_sym_uri) {
                        collect_vg_bitmap_deps(&vg_spec, &mut dep_cids);
                    }
                }
                dep_cids.sort_unstable();
                dep_cids.dedup();
                for dep_cid in dep_cids {
                    if dep_cid == CharacterId(0xFFFF) || dep_cid.is_stage() {
                        continue;
                    }
                    if let Some(dep_entry) = movie.symbols.get(&dep_cid) {
                        if is_leaf_asset_kind(dep_entry.kind) {
                            asset_referrers
                                .entry((mid, dep_cid))
                                .or_default()
                                .insert(owner_sym_uri.clone());
                        }
                        down_queue.push_back((mid, dep_cid, next_depth));
                    }
                }
            }
        }
    }

    // 3. Build `ImpactSymbolSlice` cards + `GridLayoutCoupling` summaries
    let mut out_symbols = Vec::new();
    let mut all_grids = Vec::new();

    for (&(mid, cid), reason) in &slice_symbols {
        let Some(movie) = graph.movies.get(&mid) else {
            continue;
        };
        let sym_uri = symbol_uri_for(movie, cid);
        let Ok(card) = graph.symbol_card(&sym_uri) else {
            continue;
        };

        let mut parent_containers = Vec::new();
        for edge in graph.xref.incoming(&XrefNodeId::Symbol(mid, cid)) {
            if edge.kind == XrefEdgeKind::Instantiates {
                if let XrefNodeId::Symbol(pmid, pcid) = edge.from {
                    if let Some(pm) = graph.movies.get(&pmid) {
                        parent_containers.push(symbol_uri_for(pm, pcid));
                    }
                }
            }
        }
        parent_containers.sort();
        parent_containers.dedup();

        let mut bound_text_variables: Vec<String> = movie
            .edit_text_vars
            .iter()
            .filter(|(ecid, _, _)| *ecid == cid)
            .map(|(_, raw, _)| raw.clone())
            .collect();
        // Also collect text variables on direct `EditText` children of this container
        if let Some(tl) = movie.timelines.get(&cid) {
            for tr in &tl.tracks {
                for (ecid, raw, _) in &movie.edit_text_vars {
                    if *ecid == tr.character_id {
                        bound_text_variables.push(raw.clone());
                    }
                }
            }
        }
        bound_text_variables.sort();
        bound_text_variables.dedup();

        let grid_layouts = movie
            .timelines
            .get(&cid)
            .map(|tl| detect_timeline_grid_layouts(graph, movie, cid, tl, numeric_clues))
            .unwrap_or_default();
        all_grids.extend(grid_layouts.iter().cloned());

        out_symbols.push(ImpactSymbolSlice {
            card,
            inclusion_reason: reason.clone(),
            parent_containers,
            bound_text_variables,
            grid_layouts,
        });
    }

    // 4. Build `ImpactAssetRef` list
    let mut out_assets = Vec::new();
    for ((mid, cid), refs) in asset_referrers {
        let Some(movie) = graph.movies.get(&mid) else {
            continue;
        };
        let Some(entry) = movie.symbols.get(&cid) else {
            continue;
        };
        let uri = asset_afdec_uri(&movie.alias, cid, entry.kind);
        let symbol_uri = SymbolUri::from_id(&movie.alias, cid);
        out_assets.push(ImpactAssetRef {
            uri,
            symbol_uri,
            movie: movie.alias.clone(),
            character_id: cid,
            kind: entry.kind,
            referenced_by: refs.into_iter().collect(),
        });
    }

    Ok((out_symbols, all_grids, out_assets))
}

fn detect_timeline_grid_layouts(
    graph: &WorkspaceGraph,
    movie: &MovieSnapshot,
    owner_cid: CharacterId,
    tl: &TimelineModel,
    numeric_clues: &[i64],
) -> Vec<GridLayoutCoupling> {
    if tl.tracks.len() < 2 {
        return Vec::new();
    }
    let container_uri = symbol_uri_for(movie, owner_cid);

    // Group tracks by `character_id` (excluding STAGE); require >= 2 repeated placements.
    let mut by_char: BTreeMap<CharacterId, Vec<&TimelineTrack>> = BTreeMap::new();
    for tr in &tl.tracks {
        if !tr.character_id.is_stage() {
            by_char.entry(tr.character_id).or_default().push(tr);
        }
    }

    let mut out = Vec::new();
    for (cell_cid, tracks) in by_char {
        if tracks.len() < 2 {
            continue;
        }
        let instance_count = tracks.len();
        let mut pts_twips: Vec<(i32, i32)> = Vec::with_capacity(instance_count);
        let mut union_cell_bounds: Option<Rect> = None;
        let mut visited_b = FxHashSet::default();
        let local_cell_bounds = compute_symbol_bounds(
            movie,
            cell_cid,
            &graph.movies,
            &graph.resolved_imports,
            &mut visited_b,
        );

        for tr in &tracks {
            let mat = tr
                .keyframes
                .first()
                .and_then(|k| k.matrix)
                .unwrap_or(Matrix2D::IDENTITY);
            pts_twips.push((mat.tx.0, mat.ty.0));
            if let Some(cb) = local_cell_bounds {
                let tb = transform_rect_bounds(&mat, cb);
                union_cell_bounds = Some(union_cell_bounds.map_or(tb, |a| a.union(tb)));
            }
        }

        // Cluster X columns and Y rows within 1.0 px (20 twips) tolerance.
        let xs = cluster_sorted_coords(pts_twips.iter().map(|p| p.0), 20);
        let ys = cluster_sorted_coords(pts_twips.iter().map(|p| p.1), 20);
        let cols = xs.len().max(1);
        let rows = ys.len().max(1);

        // Must exhibit genuine grid/row/column regularity (`rows * cols` reasonably tight around `N`
        // or >= 3 aligned slots).
        if cols * rows > instance_count * 2 && instance_count < 4 {
            continue;
        }

        let (col_spacing_px, uniform_x) = analyze_axis_pitch(&xs);
        let (row_spacing_px, uniform_y) = analyze_axis_pitch(&ys);
        let uniform_pitch = uniform_x && uniform_y;

        let origin_px = [
            f64::from(*xs.first().unwrap_or(&0)) / 20.0,
            f64::from(*ys.first().unwrap_or(&0)) / 20.0,
        ];
        let grid_bounds_px = union_cell_bounds.map(RectPx::from_rect_twips);
        let instance_name_pattern = summarize_instance_name_pattern(&tracks);

        let matches_capacity_clue = numeric_clues
            .iter()
            .copied()
            .find(|&c| c == instance_count as i64);

        let coupled_backgrounds = find_coupled_backgrounds(
            graph,
            movie,
            owner_cid,
            tl,
            cell_cid,
            union_cell_bounds,
        );

        out.push(GridLayoutCoupling {
            container_uri: container_uri.clone(),
            cell_symbol_uri: SymbolUri::from_id(&movie.alias, cell_cid),
            cell_character_id: cell_cid,
            instance_count,
            rows,
            cols,
            origin_px,
            col_spacing_px,
            row_spacing_px,
            uniform_pitch,
            grid_bounds_px,
            instance_name_pattern,
            matches_capacity_clue,
            coupled_backgrounds,
        });
    }

    out
}

fn find_coupled_backgrounds(
    graph: &WorkspaceGraph,
    movie: &MovieSnapshot,
    owner_cid: CharacterId,
    tl: &TimelineModel,
    cell_cid: CharacterId,
    grid_rect: Option<Rect>,
) -> Vec<CoupledBackgroundInfo> {
    let mut out = Vec::new();
    let mut seen = FxHashSet::default();

    // 1. Check if the container sprite itself carries a `DefineScalingGrid`!
    if !owner_cid.is_stage() {
        if let Some(&sg) = movie.scaling_grids.get(&owner_cid) {
            let mut visited = FxHashSet::default();
            let b_opt = compute_symbol_bounds(
                movie,
                owner_cid,
                &graph.movies,
                &graph.resolved_imports,
                &mut visited,
            );
            seen.insert((movie.movie_id, owner_cid));
            out.push(CoupledBackgroundInfo {
                background_uri: SymbolUri::from_id(&movie.alias, owner_cid),
                character_id: owner_cid,
                kind: SymbolKind::Sprite,
                depth: None,
                bounds_px: b_opt.map(RectPx::from_rect_twips),
                scaling_grid_px: Some(sg.to_px()),
                has_nine_slice_grid: true,
                encloses_grid: true,
                coupling_note: "Container sprite owns a 9-slice DefineScalingGrid coupled with child slot grid bounds".to_owned(),
            });
        }
    }

    // 2. Inspect non-cell sibling tracks in `tl` (especially background shapes/sprites with 9-slice
    //    scaling grids or bounds enclosing the slot grid).
    for tr in &tl.tracks {
        if tr.character_id == cell_cid || tr.character_id.is_stage() {
            continue;
        }
        // Resolve local or cross-SWF imported target symbol for 9-slice grid inspection.
        let (bg_movie, bg_cid) = match graph.resolved_imports.get(&(movie.movie_id, tr.character_id))
        {
            Some(ext) => match graph.movies.get(&ext.target_movie) {
                Some(tm) => (tm.as_ref(), ext.target_char_id),
                None => (movie, tr.character_id),
            },
            None => (movie, tr.character_id),
        };
        if !seen.insert((bg_movie.movie_id, bg_cid)) {
            continue;
        }
        let Some(entry) = bg_movie.symbols.get(&bg_cid) else {
            continue;
        };
        if !matches!(
            entry.kind,
            SymbolKind::Shape | SymbolKind::Sprite | SymbolKind::Bitmap | SymbolKind::MorphShape
        ) {
            continue;
        }

        let scaling_grid = bg_movie
            .scaling_grids
            .get(&bg_cid)
            .copied()
            .or_else(|| movie.scaling_grids.get(&tr.character_id).copied());
        let mut visited = FxHashSet::default();
        let local_b = compute_symbol_bounds(
            bg_movie,
            bg_cid,
            &graph.movies,
            &graph.resolved_imports,
            &mut visited,
        );
        let mat = tr
            .keyframes
            .first()
            .and_then(|k| k.matrix)
            .unwrap_or(Matrix2D::IDENTITY);
        let placed_b = local_b.map(|b| transform_rect_bounds(&mat, b));
        let encloses_grid = match (placed_b, grid_rect) {
            (Some(bg), Some(gr)) => {
                // Allow minor 4px padding slack around edges
                let slack = 80;
                bg.x_min.0 <= gr.x_min.0 + slack
                    && bg.y_min.0 <= gr.y_min.0 + slack
                    && bg.x_max.0 + slack >= gr.x_max.0
                    && bg.y_max.0 + slack >= gr.y_max.0
            }
            _ => false,
        };

        if scaling_grid.is_some() || encloses_grid {
            let has_nine = scaling_grid.is_some();
            let note = match (has_nine, encloses_grid) {
                (true, true) => "9-slice background encloses repeated slot grid; expanding grid count requires resizing background while preserving 9-slice splitter margins".to_owned(),
                (true, false) => "Sibling component carries a 9-slice DefineScalingGrid inside the grid container".to_owned(),
                (false, true) => "Background graphic encloses repeated slot grid; expanding grid count requires resizing or scaling background".to_owned(),
                (false, false) => String::new(),
            };
            out.push(CoupledBackgroundInfo {
                background_uri: SymbolUri::from_id(&bg_movie.alias, bg_cid),
                character_id: bg_cid,
                kind: entry.kind,
                depth: Some(tr.depth),
                bounds_px: placed_b.map(RectPx::from_rect_twips),
                scaling_grid_px: scaling_grid.map(RectPx::from_rect_twips),
                has_nine_slice_grid: has_nine,
                encloses_grid,
                coupling_note: note,
            });
        }
    }

    out
}

// ============================================================================
// Cross-SWF Impact Boundary Builder
// ============================================================================

fn build_cross_swf_summary(
    graph: &WorkspaceGraph,
    primary_movies_set: &BTreeSet<String>,
    code_hits: &[ImpactCodeHit],
    symbols: &[ImpactSymbolSlice],
    assets: &[ImpactAssetRef],
    cone_nodes: &FxHashSet<XrefNodeId>,
    matcher: &ClueMatcher,
) -> CrossSwfImpactSummary {
    let mut primary_movies: Vec<String> = primary_movies_set.iter().cloned().collect();
    primary_movies.sort();

    let mut affected_set: BTreeSet<String> = primary_movies_set.clone();
    for h in code_hits {
        affected_set.insert(h.movie.clone());
    }
    for s in symbols {
        affected_set.insert(s.card.uri.movie.clone());
    }
    for a in assets {
        affected_set.insert(a.movie.clone());
    }

    let mut slice_movie_ids: FxHashSet<MovieId> = FxHashSet::default();
    for alias in &affected_set {
        if let Ok(mid) = graph.movie_id_by_alias(alias) {
            slice_movie_ids.insert(mid);
        }
    }
    let slice_symbol_keys: FxHashSet<(MovieId, CharacterId)> = symbols
        .iter()
        .map(|s| (s.card.movie_id, s.card.character_id))
        .collect();

    let mut links: BTreeSet<CrossSwfLinkEdge> = BTreeSet::new();
    let mut risks: BTreeSet<CrossSwfBreakageRisk> = BTreeSet::new();

    // 1. Scan global `XrefGraph` for cross-SWF edges touching `cone_nodes`, `slice_symbol_keys`,
    //    or movie-level `LoadsExternalSwf` / `ImportsFrom` between slice movies.
    for edge in graph.xref.all_edges() {
        let Some(from_mid) = xref_node_movie_id(&edge.from) else {
            continue;
        };
        let to_mid_opt = xref_node_movie_id(&edge.to);

        if edge.kind == XrefEdgeKind::LoadsExternalSwf {
            if let Some(to_mid) = to_mid_opt {
                if from_mid != to_mid
                    && (slice_movie_ids.contains(&from_mid) || slice_movie_ids.contains(&to_mid))
                {
                    let from_alias = graph.movies[&from_mid].alias.clone();
                    let to_alias = graph.movies[&to_mid].alias.clone();
                    affected_set.insert(from_alias.clone());
                    affected_set.insert(to_alias.clone());
                    links.insert(CrossSwfLinkEdge {
                        from_movie: from_alias.clone(),
                        to_movie: to_alias.clone(),
                        mechanism: "loads_external_swf".to_owned(),
                        from_entity: graph.format_xref_node(&edge.from),
                        to_entity: graph.format_xref_node(&edge.to),
                        detail: edge.location_hint.clone(),
                    });
                    risks.insert(CrossSwfBreakageRisk {
                        kind: CrossSwfRiskKind::DynamicSwfLoadCoupling,
                        provider_movie: to_alias.clone(),
                        consumer_movie: from_alias.clone(),
                        target_entity: format!("swf://{to_alias}"),
                        message: format!(
                            "`{from_alias}` dynamically loads `{to_alias}`; exported linkage names and shared ApplicationDomain types must remain compatible"
                        ),
                    });
                }
            }
            continue;
        }

        let Some(to_mid) = to_mid_opt else {
            continue;
        };
        if from_mid == to_mid {
            continue;
        }

        let touches_slice = cone_nodes.contains(&edge.from)
            || cone_nodes.contains(&edge.to)
            || matches!(edge.from, XrefNodeId::Symbol(m, c) if slice_symbol_keys.contains(&(m, c)))
            || matches!(edge.to, XrefNodeId::Symbol(m, c) if slice_symbol_keys.contains(&(m, c)));
        if !touches_slice {
            continue;
        }

        let from_alias = graph.movies[&from_mid].alias.clone();
        let to_alias = graph.movies[&to_mid].alias.clone();
        affected_set.insert(from_alias.clone());
        affected_set.insert(to_alias.clone());

        let from_ent = graph.format_xref_node(&edge.from);
        let to_ent = graph.format_xref_node(&edge.to);
        let mech = match edge.kind {
            XrefEdgeKind::ImportsFrom => "import_assets",
            XrefEdgeKind::CallsMethod => "application_domain_call",
            XrefEdgeKind::ReadsProp | XrefEdgeKind::WritesProp => "application_domain_prop",
            XrefEdgeKind::Instantiates | XrefEdgeKind::BindsClass => "application_domain_type",
            _ => "cross_swf_xref",
        };
        links.insert(CrossSwfLinkEdge {
            from_movie: from_alias.clone(),
            to_movie: to_alias.clone(),
            mechanism: mech.to_owned(),
            from_entity: from_ent.clone(),
            to_entity: to_ent.clone(),
            detail: edge.location_hint.clone(),
        });

        match edge.kind {
            XrefEdgeKind::ImportsFrom => {
                risks.insert(CrossSwfBreakageRisk {
                    kind: CrossSwfRiskKind::ExportLinkageContract,
                    provider_movie: to_alias.clone(),
                    consumer_movie: from_alias.clone(),
                    target_entity: to_ent.clone(),
                    message: format!(
                        "`{from_alias}` imports `{to_ent}` via ImportAssets ({}); renaming or deleting the export breaks cross-SWF asset resolution",
                        edge.location_hint.as_deref().unwrap_or("linkage")
                    ),
                });
            }
            XrefEdgeKind::CallsMethod => {
                risks.insert(CrossSwfBreakageRisk {
                    kind: CrossSwfRiskKind::CrossDomainMethodSignature,
                    provider_movie: to_alias.clone(),
                    consumer_movie: from_alias.clone(),
                    target_entity: to_ent.clone(),
                    message: format!(
                        "`{from_alias}` (`{from_ent}`) calls `{to_ent}` in `{to_alias}`; modifying parameter/return signature breaks cross-SWF callers"
                    ),
                });
            }
            XrefEdgeKind::ReadsProp | XrefEdgeKind::WritesProp => {
                risks.insert(CrossSwfBreakageRisk {
                    kind: CrossSwfRiskKind::InlinedConstantDesync,
                    provider_movie: to_alias.clone(),
                    consumer_movie: from_alias.clone(),
                    target_entity: to_ent.clone(),
                    message: format!(
                        "`{from_alias}` accesses `{to_ent}` defined in `{to_alias}`; if `{to_ent}` is a constant, also check `{from_alias}` for compiler-inlined literal copies"
                    ),
                });
            }
            _ => {}
        }
    }

    // 2. Check resolved `ImportAssets` bindings touching slice symbols directly.
    for (&(imp_mid, imp_cid), resolved) in &graph.resolved_imports {
        if imp_mid == resolved.target_movie {
            continue;
        }
        let imp_in_slice = slice_symbol_keys.contains(&(imp_mid, imp_cid));
        let tgt_in_slice =
            slice_symbol_keys.contains(&(resolved.target_movie, resolved.target_char_id));
        if !imp_in_slice && !tgt_in_slice {
            continue;
        }
        let from_alias = graph.movies[&imp_mid].alias.clone();
        let to_alias = resolved.target_alias.clone();
        affected_set.insert(from_alias.clone());
        affected_set.insert(to_alias.clone());
        let to_ent = format!("swf://{to_alias}/symbol/{}", resolved.target_char_id.0);
        links.insert(CrossSwfLinkEdge {
            from_movie: from_alias.clone(),
            to_movie: to_alias.clone(),
            mechanism: "import_assets".to_owned(),
            from_entity: format!("swf://{from_alias}/symbol/{}", imp_cid.0),
            to_entity: to_ent.clone(),
            detail: Some(resolved.export_name.clone()),
        });
        risks.insert(CrossSwfBreakageRisk {
            kind: CrossSwfRiskKind::ExportLinkageContract,
            provider_movie: to_alias.clone(),
            consumer_movie: from_alias.clone(),
            target_entity: to_ent,
            message: format!(
                "`{from_alias}` imports linkage `{}` from `{to_alias}`; deleting or renaming export `{}` breaks `{from_alias}`",
                resolved.export_name, resolved.export_name
            ),
        });
    }

    // 3. Check cross-SWF `ApplicationDomainIndex` subclass/interface inheritance touching slice classes.
    for cls_entry in graph.app_domains.all_classes() {
        let cls_node =
            XrefNodeId::As3Class(cls_entry.movie_id, cls_entry.abc_id, cls_entry.class_idx);
        let sub_in_cone = cone_nodes.contains(&cls_node);
        for anc_id in cls_entry
            .superclass
            .iter()
            .chain(cls_entry.interfaces.iter())
        {
            let Some(anc_entry) = graph.app_domains.get_by_id(anc_id) else {
                continue;
            };
            if anc_entry.movie_id == cls_entry.movie_id {
                continue;
            }
            let anc_node =
                XrefNodeId::As3Class(anc_entry.movie_id, anc_entry.abc_id, anc_entry.class_idx);
            if !sub_in_cone && !cone_nodes.contains(&anc_node) {
                continue;
            }
            let sub_alias = graph.movies[&cls_entry.movie_id].alias.clone();
            let anc_alias = graph.movies[&anc_entry.movie_id].alias.clone();
            affected_set.insert(sub_alias.clone());
            affected_set.insert(anc_alias.clone());
            let sub_uri = format!("swf://{sub_alias}/as3/{}", cls_entry.qname);
            let anc_uri = format!("swf://{anc_alias}/as3/{}", anc_entry.qname);
            links.insert(CrossSwfLinkEdge {
                from_movie: sub_alias.clone(),
                to_movie: anc_alias.clone(),
                mechanism: "application_domain_inheritance".to_owned(),
                from_entity: sub_uri.clone(),
                to_entity: anc_uri.clone(),
                detail: Some(format!("{} -> {}", cls_entry.qname, anc_entry.qname)),
            });
            risks.insert(CrossSwfBreakageRisk {
                kind: CrossSwfRiskKind::CrossDomainInheritanceContract,
                provider_movie: anc_alias.clone(),
                consumer_movie: sub_alias.clone(),
                target_entity: anc_uri,
                message: format!(
                    "`{}` (`{sub_alias}`) inherits/implements `{}` (`{anc_alias}`) across SWFs; changing base signatures or sealing base class causes VerifyError",
                    cls_entry.qname, anc_entry.qname
                ),
            });
        }
    }

    // 4. If code hits span 2+ movies and match the same numeric capacity clue, warn about
    //    multi-SWF constant synchronization.
    if !matcher.all_effective_numbers().is_empty() {
        let mut movies_with_const_or_bound: BTreeSet<String> = BTreeSet::new();
        for h in code_hits {
            if matches!(
                h.role,
                ImpactRole::ConstantOrFieldDefinition
                    | ImpactRole::CollectionOrSlotAllocation
                    | ImpactRole::BoundaryPredicate
                    | ImpactRole::LoopIterationBound
            ) {
                movies_with_const_or_bound.insert(h.movie.clone());
            }
        }
        if movies_with_const_or_bound.len() > 1 {
            let first = movies_with_const_or_bound.iter().next().unwrap().clone();
            for other in movies_with_const_or_bound.iter().skip(1) {
                risks.insert(CrossSwfBreakageRisk {
                    kind: CrossSwfRiskKind::InlinedConstantDesync,
                    provider_movie: first.clone(),
                    consumer_movie: other.clone(),
                    target_entity: format!("swf://{other}"),
                    message: format!(
                        "both `{first}` and `{other}` contain capacity/bound logic in this slice; update both SWFs atomically to prevent cross-SWF capacity desynchronization"
                    ),
                });
            }
        }
    }

    CrossSwfImpactSummary {
        primary_movies,
        affected_movies: affected_set.into_iter().collect(),
        links: links.into_iter().collect(),
        breakage_risks: risks.into_iter().collect(),
    }
}

// ============================================================================
// Low-Level AST, Geometry & Xref Utilities
// ============================================================================

fn xref_node_movie_id(node: &XrefNodeId) -> Option<MovieId> {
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

fn is_edge_cross_swf(a: &XrefNodeId, b: &XrefNodeId) -> bool {
    matches!(
        (xref_node_movie_id(a), xref_node_movie_id(b)),
        (Some(ma), Some(mb)) if ma != mb
    )
}

fn enqueue_all_class_member_nodes(
    mid: MovieId,
    abc: &AbcFileSnapshot,
    cidx: usize,
    out: &mut FxHashSet<XrefNodeId>,
) {
    let Some(inst) = abc.instances.get(cidx) else {
        return;
    };
    let Some(cls) = abc.classes.get(cidx) else {
        return;
    };
    out.insert(XrefNodeId::As3Method(
        mid,
        abc.abc_id,
        afdec_core::MethodId(inst.iinit),
    ));
    out.insert(XrefNodeId::As3Method(
        mid,
        abc.abc_id,
        afdec_core::MethodId(cls.cinit),
    ));
    for tr in inst.traits.iter().chain(cls.traits.iter()) {
        let (_, lname, _) = extract_qname_parts(abc, tr.name);
        match tr.data {
            TraitData::Method { method, .. }
            | TraitData::Getter { method, .. }
            | TraitData::Setter { method, .. } => {
                out.insert(XrefNodeId::As3Method(
                    mid,
                    abc.abc_id,
                    afdec_core::MethodId(method),
                ));
            }
            TraitData::Function { function, .. } => {
                out.insert(XrefNodeId::As3Method(
                    mid,
                    abc.abc_id,
                    afdec_core::MethodId(function),
                ));
            }
            TraitData::Slot { .. } | TraitData::Const { .. } => {
                out.insert(XrefNodeId::As3Slot(
                    mid,
                    abc.abc_id,
                    afdec_core::ClassIdx(cidx as u32),
                    lname.as_str().to_owned(),
                ));
            }
            TraitData::Class { .. } => {}
        }
    }
}

fn class_has_member_in_cone(
    mid: MovieId,
    abc: &AbcFileSnapshot,
    cidx: usize,
    cone: &FxHashSet<XrefNodeId>,
) -> bool {
    let inst = &abc.instances[cidx];
    let cls = &abc.classes[cidx];
    if cone.contains(&XrefNodeId::As3Method(
        mid,
        abc.abc_id,
        afdec_core::MethodId(inst.iinit),
    )) || cone.contains(&XrefNodeId::As3Method(
        mid,
        abc.abc_id,
        afdec_core::MethodId(cls.cinit),
    )) {
        return true;
    }
    for tr in inst.traits.iter().chain(cls.traits.iter()) {
        let (_, lname, _) = extract_qname_parts(abc, tr.name);
        let hit = match tr.data {
            TraitData::Method { method, .. }
            | TraitData::Getter { method, .. }
            | TraitData::Setter { method, .. } => cone.contains(&XrefNodeId::As3Method(
                mid,
                abc.abc_id,
                afdec_core::MethodId(method),
            )),
            TraitData::Function { function, .. } => cone.contains(&XrefNodeId::As3Method(
                mid,
                abc.abc_id,
                afdec_core::MethodId(function),
            )),
            TraitData::Slot { .. } | TraitData::Const { .. } => cone.contains(
                &XrefNodeId::As3Slot(
                    mid,
                    abc.abc_id,
                    afdec_core::ClassIdx(cidx as u32),
                    lname.as_str().to_owned(),
                ),
            ),
            TraitData::Class { .. } => false,
        };
        if hit {
            return true;
        }
    }
    false
}

fn record_symbol_inclusion_from_edge(
    graph: &WorkspaceGraph,
    edge: &crate::xref::XrefEdge,
    reasons: &mut FxHashMap<(MovieId, CharacterId), String>,
) {
    if let XrefNodeId::Symbol(mid, cid) = edge.from {
        if !cid.is_stage() || edge.kind == XrefEdgeKind::BindsClass {
            reasons.entry((mid, cid)).or_insert_with(|| {
                format!(
                    "`{:?}` -> `{}`",
                    edge.kind,
                    graph.format_xref_node(&edge.to)
                )
            });
        }
    }
    if let XrefNodeId::Symbol(mid, cid) = edge.to {
        reasons.entry((mid, cid)).or_insert_with(|| {
            format!(
                "referenced via `{:?}` from `{}`",
                edge.kind,
                graph.format_xref_node(&edge.from)
            )
        });
    }
    if let XrefNodeId::TextVariable(mid, cid, ref var) = edge.to {
        reasons
            .entry((mid, cid))
            .or_insert_with(|| format!("bound to dynamic text variable `{var}`"));
    }
}

fn link_symbols_bound_to_class(
    graph: &WorkspaceGraph,
    preferred_mid: MovieId,
    qname: &str,
    cone_nodes: &mut FxHashSet<XrefNodeId>,
    reasons: &mut FxHashMap<(MovieId, CharacterId), String>,
) {
    // Check both `preferred_mid` and all mounted movies (in case another SWF binds or imports it).
    for &mid in &graph.movie_order {
        let Some(movie) = graph.movies.get(&mid) else {
            continue;
        };
        for (&cid, cls) in &movie.as3_symbol_bindings {
            if cls == qname && (mid == preferred_mid || !cid.is_stage()) {
                cone_nodes.insert(XrefNodeId::Symbol(mid, cid));
                reasons
                    .entry((mid, cid))
                    .or_insert_with(|| format!("SymbolClass bound to `{qname}`"));
            }
        }
    }
}

fn class_qname_by_id(
    movie: &MovieSnapshot,
    abc_id: afdec_core::AbcId,
    cidx: usize,
) -> Option<String> {
    let abc = movie.abcs.iter().find(|a| a.abc_id == abc_id)?;
    (cidx < abc.instances.len()).then(|| extract_class_qname(abc, cidx))
}

fn extract_class_qname(abc: &AbcFileSnapshot, cidx: usize) -> String {
    let (ns, name, _) = extract_qname_parts(abc, abc.instances[cidx].name);
    if ns.is_empty() {
        name.as_str().to_owned()
    } else {
        format!("{ns}.{name}")
    }
}

fn method_owning_class(abc: &AbcFileSnapshot, method_idx: u32) -> Option<(usize, String)> {
    let limit = abc.instances.len().min(abc.classes.len());
    for cidx in 0..limit {
        let inst = &abc.instances[cidx];
        let cls = &abc.classes[cidx];
        if inst.iinit == method_idx || cls.cinit == method_idx {
            return Some((cidx, extract_class_qname(abc, cidx)));
        }
        for tr in inst.traits.iter().chain(cls.traits.iter()) {
            let hit = match tr.data {
                TraitData::Method { method, .. }
                | TraitData::Getter { method, .. }
                | TraitData::Setter { method, .. } => method == method_idx,
                TraitData::Function { function, .. } => function == method_idx,
                _ => false,
            };
            if hit {
                return Some((cidx, extract_class_qname(abc, cidx)));
            }
        }
    }
    None
}

fn describe_as3_method_member(
    abc: &AbcFileSnapshot,
    method_idx: u32,
) -> Option<(String, String, bool, String)> {
    let limit = abc.instances.len().min(abc.classes.len());
    for cidx in 0..limit {
        let qname = extract_class_qname(abc, cidx);
        let inst = &abc.instances[cidx];
        let cls = &abc.classes[cidx];
        if inst.iinit == method_idx {
            return Some((qname, "constructor".to_owned(), false, "constructor".to_owned()));
        }
        if cls.cinit == method_idx {
            return Some((qname, "cinit".to_owned(), true, "cinit".to_owned()));
        }
        for (is_static, traits) in [(false, &inst.traits), (true, &cls.traits)] {
            for tr in traits {
                let (_, lname, _) = extract_qname_parts(abc, tr.name);
                let raw = lname.as_str().to_owned();
                match tr.data {
                    TraitData::Method { method, .. } if method == method_idx => {
                        return Some((qname, raw.clone(), is_static, raw));
                    }
                    TraitData::Getter { method, .. } if method == method_idx => {
                        return Some((qname, raw.clone(), is_static, format!("get:{raw}")));
                    }
                    TraitData::Setter { method, .. } if method == method_idx => {
                        return Some((qname, raw.clone(), is_static, format!("set:{raw}")));
                    }
                    TraitData::Function { function, .. } if function == method_idx => {
                        return Some((qname, raw.clone(), is_static, raw));
                    }
                    _ => {}
                }
            }
        }
    }
    None
}

fn member_anchor_for_domain_sig(sig: &crate::domain::DomainMemberSig) -> String {
    match sig.kind {
        DomainMemberKind::Getter => format!("get:{}", sig.name),
        DomainMemberKind::Setter => format!("set:{}", sig.name),
        _ => sig.name.clone(),
    }
}

fn xref_node_to_code_uri(
    graph: &WorkspaceGraph,
    node: &XrefNodeId,
) -> Option<(CodeUri, String, VmKind, Option<String>)> {
    match node {
        XrefNodeId::As3Method(mid, abc_id, method_id) => {
            let movie = graph.movies.get(mid)?;
            let abc = movie.abcs.iter().find(|a| a.abc_id == *abc_id)?;
            let (qname, _, _, anchor) = describe_as3_method_member(abc, method_id.0)?;
            let label = format!("{qname}#{anchor}");
            Some((
                CodeUri::as3(&movie.alias, &qname, Some(anchor)),
                movie.alias.clone(),
                movie.vm,
                Some(label),
            ))
        }
        XrefNodeId::As2Unit(mid, uid) => {
            let movie = graph.movies.get(mid)?;
            let unit = movie.as2_units.get(uid.0 as usize)?;
            Some((
                unit.uri.clone(),
                movie.alias.clone(),
                movie.vm,
                Some(unit.uri.to_string()),
            ))
        }
        _ => None,
    }
}

fn as2_target_owner_symbol(target: &afdec_core::As2Target) -> CharacterId {
    match target {
        afdec_core::As2Target::RootFrameAction { .. }
        | afdec_core::As2Target::RootClipEvent { .. } => CharacterId::STAGE,
        afdec_core::As2Target::SymbolInit { symbol }
        | afdec_core::As2Target::SymbolFrameAction { symbol, .. }
        | afdec_core::As2Target::SymbolClipEvent { symbol, .. } => *symbol,
        afdec_core::As2Target::ButtonCond { button, .. } => *button,
    }
}

fn extract_as3_trait_int_const(
    abc: &AbcFileSnapshot,
    cidx: usize,
    member_name: &str,
) -> Option<i64> {
    for tr in abc.classes[cidx]
        .traits
        .iter()
        .chain(abc.instances[cidx].traits.iter())
    {
        let (_, lname, _) = extract_qname_parts(abc, tr.name);
        if lname.as_str() != member_name {
            continue;
        }
        if let TraitData::Const {
            vindex,
            vkind: Some(vk),
            ..
        }
        | TraitData::Slot {
            vindex,
            vkind: Some(vk),
            ..
        } = tr.data
        {
            if let Some(v) = pool_const_as_i64(abc, vk, vindex) {
                return Some(v);
            }
        }
    }
    None
}

fn pool_const_as_i64(abc: &AbcFileSnapshot, vk: ConstantKind, idx: u32) -> Option<i64> {
    if idx == 0 {
        return None;
    }
    match vk {
        ConstantKind::Int => abc.cpool.get_int(idx).ok().map(i64::from),
        ConstantKind::Uint => abc.cpool.get_uint(idx).ok().map(i64::from),
        ConstantKind::Double => abc.cpool.get_double_bits(idx).ok().and_then(|b| {
            let f = f64::from_bits(b);
            (f.is_finite() && f.fract() == 0.0 && (i64::MIN as f64..=i64::MAX as f64).contains(&f))
                .then(|| f as i64)
        }),
        _ => None,
    }
}

fn abc_multiname_name(abc: &AbcFileSnapshot, mn_idx: u32) -> Option<String> {
    use afdec_avm2::pool::MultinameInfo;
    let mn = abc.cpool.get_multiname(mn_idx).ok().flatten()?;
    let sidx = match mn {
        MultinameInfo::QName { name, .. }
        | MultinameInfo::QNameA { name, .. }
        | MultinameInfo::RTQName { name }
        | MultinameInfo::RTQNameA { name }
        | MultinameInfo::Multiname { name, .. }
        | MultinameInfo::MultinameA { name, .. } => *name,
        _ => return None,
    };
    abc.cpool
        .get_string(sidx)
        .ok()
        .flatten()
        .map(|s| s.as_str().to_owned())
}

fn as3_method_uri_anchor(md: &As3MethodDecl) -> String {
    match md.kind {
        As3MethodKind::Constructor => "constructor".to_owned(),
        As3MethodKind::Getter => format!("get:{}", md.name.as_str()),
        As3MethodKind::Setter => format!("set:{}", md.name.as_str()),
        As3MethodKind::Normal => md.name.as_str().to_owned(),
    }
}

fn as3_expr_exact_int(expr: &As3Expr) -> Option<i64> {
    match expr {
        As3Expr::Int(v) => Some(i64::from(*v)),
        As3Expr::Uint(v) => Some(i64::from(*v)),
        As3Expr::Double(bits) => {
            let f = f64::from_bits(*bits);
            (f.is_finite() && f.fract() == 0.0 && (i64::MIN as f64..=i64::MAX as f64).contains(&f))
                .then(|| f as i64)
        }
        As3Expr::Unary {
            op: afdec_avm2::UnaryOp::Neg,
            expr: inner,
        } => as3_expr_exact_int(inner).and_then(i64::checked_neg),
        As3Expr::Coerce { expr: inner, .. } => as3_expr_exact_int(inner),
        _ => None,
    }
}

fn as2_expr_exact_int(expr: &As2Expr) -> Option<i64> {
    match expr {
        As2Expr::Number(As2NumberLit::Int(v)) => Some(i64::from(*v)),
        As2Expr::Number(As2NumberLit::Float32(bits)) => {
            let f = f32::from_bits(*bits);
            (f.is_finite() && f.fract() == 0.0).then(|| f as i64)
        }
        As2Expr::Number(As2NumberLit::Double(bits)) => {
            let f = f64::from_bits(*bits);
            (f.is_finite() && f.fract() == 0.0 && (i64::MIN as f64..=i64::MAX as f64).contains(&f))
                .then(|| f as i64)
        }
        As2Expr::Unary {
            op: afdec_avm1::UnaryOp::Neg,
            expr: inner,
        } => as2_expr_exact_int(inner).and_then(i64::checked_neg),
        _ => None,
    }
}

fn collect_as3_stmt_init_clues(
    st: &As3Stmt,
    in_cone: bool,
    local_aliases: &FxHashSet<String>,
    matcher: &ClueMatcher,
    out: &mut Vec<String>,
) {
    match st {
        As3Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(ref ie) = d.init {
                    collect_as3_expr_clues(ie, in_cone, local_aliases, matcher, out);
                }
            }
        }
        As3Stmt::Expr(e) => collect_as3_expr_clues(e, in_cone, local_aliases, matcher, out),
        _ => {}
    }
}

fn collect_as3_expr_clues(
    expr: &As3Expr,
    in_cone: bool,
    local_aliases: &FxHashSet<String>,
    matcher: &ClueMatcher,
    out: &mut Vec<String>,
) {
    if let Some(v) = as3_expr_exact_int(expr) {
        if let Some(c) = matcher.matches_number(v, in_cone) {
            out.push(c);
            return;
        }
    }
    match expr {
        As3Expr::Local(id) => {
            if let Some(c) = matcher.matches_ident(id.as_str()) {
                out.push(c);
            } else if local_aliases.contains(id.as_str()) {
                out.push(format!("alias:{}", id.as_str()));
            } else if matcher.matches_tracked_collection(id.as_str()) {
                out.push(format!("collection:{}", id.as_str()));
            }
        }
        As3Expr::Lexical(prop) | As3Expr::SuperMember(prop) => {
            if let Some(name) = as3_prop_ident_str(prop) {
                if let Some(c) = matcher.matches_ident(name) {
                    out.push(c);
                } else if matcher.matches_tracked_collection(name) {
                    out.push(format!("collection:{name}"));
                }
            } else if let As3PropName::Computed { expr: pe, .. } = prop {
                collect_as3_expr_clues(pe, in_cone, local_aliases, matcher, out);
            }
        }
        As3Expr::Member { object, prop } | As3Expr::Descendants { object, prop } => {
            if let Some(name) = as3_prop_ident_str(prop) {
                if let Some(c) = matcher.matches_ident(name) {
                    out.push(c);
                } else if matcher.matches_tracked_collection(name) {
                    out.push(format!("collection:{name}"));
                } else if name == "length" && as3_expr_touches_tracked_collection(object, matcher) {
                    out.push("collection.length".to_owned());
                }
            } else if let As3PropName::Computed { expr: pe, .. } = prop {
                collect_as3_expr_clues(pe, in_cone, local_aliases, matcher, out);
            }
            collect_as3_expr_clues(object, in_cone, local_aliases, matcher, out);
        }
        As3Expr::String(s) => {
            if let Some(c) = matcher.matches_ident(s.as_str()) {
                out.push(c);
            }
        }
        As3Expr::Call { callee, args } | As3Expr::New { callee, args } => {
            collect_as3_expr_clues(callee, in_cone, local_aliases, matcher, out);
            for a in args {
                collect_as3_expr_clues(a, in_cone, local_aliases, matcher, out);
            }
        }
        As3Expr::SuperCall(args)
        | As3Expr::SuperMethodCall { args, .. }
        | As3Expr::ArrayLit(args)
        | As3Expr::VectorLit { elems: args, .. }
        | As3Expr::Comma(args)
        | As3Expr::Intrinsic { args, .. } => {
            for a in args {
                collect_as3_expr_clues(a, in_cone, local_aliases, matcher, out);
            }
        }
        As3Expr::ObjectLit(entries) => {
            for (_, v) in entries {
                collect_as3_expr_clues(v, in_cone, local_aliases, matcher, out);
            }
        }
        As3Expr::ApplyType { base, .. }
        | As3Expr::Unary { expr: base, .. }
        | As3Expr::Delete(base)
        | As3Expr::IsType { expr: base, .. }
        | As3Expr::AsType { expr: base, .. }
        | As3Expr::Coerce { expr: base, .. } => {
            collect_as3_expr_clues(base, in_cone, local_aliases, matcher, out);
        }
        As3Expr::Binary { lhs, rhs, .. }
        | As3Expr::IsLate { lhs, rhs }
        | As3Expr::AsLate { lhs, rhs }
        | As3Expr::Assign {
            target: lhs,
            value: rhs,
            ..
        } => {
            collect_as3_expr_clues(lhs, in_cone, local_aliases, matcher, out);
            collect_as3_expr_clues(rhs, in_cone, local_aliases, matcher, out);
        }
        As3Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_as3_expr_clues(cond, in_cone, local_aliases, matcher, out);
            collect_as3_expr_clues(then_expr, in_cone, local_aliases, matcher, out);
            collect_as3_expr_clues(else_expr, in_cone, local_aliases, matcher, out);
        }
        _ => {}
    }
}

fn collect_as2_expr_clues(
    expr: &As2Expr,
    in_cone: bool,
    local_aliases: &FxHashSet<String>,
    matcher: &ClueMatcher,
    out: &mut Vec<String>,
) {
    if let Some(v) = as2_expr_exact_int(expr) {
        if let Some(c) = matcher.matches_number(v, in_cone) {
            out.push(c);
            return;
        }
    }
    match expr {
        As2Expr::Ident(id) => {
            if let Some(c) = matcher.matches_ident(id.as_str()) {
                out.push(c);
            } else if local_aliases.contains(id.as_str()) {
                out.push(format!("alias:{}", id.as_str()));
            } else if matcher.matches_tracked_collection(id.as_str()) {
                out.push(format!("collection:{}", id.as_str()));
            }
        }
        As2Expr::String(s) => {
            if let Some(c) = matcher.matches_ident(s.as_str()) {
                out.push(c);
            }
        }
        As2Expr::Member { object, property } => {
            if let Some(c) = matcher.matches_ident(property.as_str()) {
                out.push(c);
            } else if matcher.matches_tracked_collection(property.as_str()) {
                out.push(format!("collection:{}", property.as_str()));
            } else if property.as_str() == "length"
                && as2_expr_touches_tracked_collection(object, matcher)
            {
                out.push("collection.length".to_owned());
            }
            collect_as2_expr_clues(object, in_cone, local_aliases, matcher, out);
        }
        As2Expr::Index { object, index }
        | As2Expr::Binary {
            lhs: object,
            rhs: index,
            ..
        }
        | As2Expr::Assign {
            lhs: object,
            rhs: index,
            ..
        } => {
            collect_as2_expr_clues(object, in_cone, local_aliases, matcher, out);
            collect_as2_expr_clues(index, in_cone, local_aliases, matcher, out);
        }
        As2Expr::Call { callee, args } | As2Expr::New { callee, args } => {
            collect_as2_expr_clues(callee, in_cone, local_aliases, matcher, out);
            for a in args {
                collect_as2_expr_clues(a, in_cone, local_aliases, matcher, out);
            }
        }
        As2Expr::Array(items) | As2Expr::Seq(items) => {
            for e in items {
                collect_as2_expr_clues(e, in_cone, local_aliases, matcher, out);
            }
        }
        As2Expr::Object(entries) => {
            for (k, v) in entries {
                if let As2ObjectKey::Ident(id) = k {
                    if let Some(c) = matcher.matches_ident(id.as_str()) {
                        out.push(c);
                    }
                }
                collect_as2_expr_clues(v, in_cone, local_aliases, matcher, out);
            }
        }
        As2Expr::Unary { expr: inner, .. } | As2Expr::Update { target: inner, .. } => {
            collect_as2_expr_clues(inner, in_cone, local_aliases, matcher, out);
        }
        As2Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_as2_expr_clues(cond, in_cone, local_aliases, matcher, out);
            collect_as2_expr_clues(then_expr, in_cone, local_aliases, matcher, out);
            collect_as2_expr_clues(else_expr, in_cone, local_aliases, matcher, out);
        }
        _ => {}
    }
}

fn is_as3_collection_alloc_expr(
    expr: &As3Expr,
    in_cone: bool,
    local_aliases: &FxHashSet<String>,
    matcher: &ClueMatcher,
) -> Option<Vec<String>> {
    match expr {
        As3Expr::New { callee, args } => {
            let is_col_ctor = match callee.as_ref() {
                As3Expr::ApplyType { base, .. } => as3_callee_leaf_name(base)
                    .is_some_and(|n| matches!(n, "Vector")),
                other => as3_callee_leaf_name(other)
                    .is_some_and(|n| matches!(n, "Array" | "Vector")),
            };
            if is_col_ctor && !args.is_empty() {
                let mut clues = Vec::new();
                collect_as3_expr_clues(&args[0], in_cone, local_aliases, matcher, &mut clues);
                clues.sort();
                clues.dedup();
                if !clues.is_empty() {
                    return Some(clues);
                }
            }
            None
        }
        As3Expr::ArrayLit(elems) | As3Expr::VectorLit { elems, .. } if elems.len() >= 2 => {
            matcher
                .matches_number(elems.len() as i64, in_cone)
                .map(|c| vec![c])
        }
        _ => None,
    }
}

fn is_as2_collection_alloc_expr(
    expr: &As2Expr,
    in_cone: bool,
    local_aliases: &FxHashSet<String>,
    matcher: &ClueMatcher,
) -> Option<Vec<String>> {
    match expr {
        As2Expr::New { callee, args } => {
            let is_arr = matches!(callee.as_ref(), As2Expr::Ident(id) if id.as_str() == "Array");
            if is_arr && args.len() == 1 {
                let mut clues = Vec::new();
                collect_as2_expr_clues(&args[0], in_cone, local_aliases, matcher, &mut clues);
                clues.sort();
                clues.dedup();
                if !clues.is_empty() {
                    return Some(clues);
                }
            }
            None
        }
        As2Expr::Array(elems) if elems.len() >= 2 => matcher
            .matches_number(elems.len() as i64, in_cone)
            .map(|c| vec![c]),
        _ => None,
    }
}

fn is_as3_loop_slot_populate_expr(expr: &As3Expr) -> bool {
    match expr {
        As3Expr::Assign { target, value, .. } => {
            matches!(value.as_ref(), As3Expr::New { .. })
                || matches!(
                    target.as_ref(),
                    As3Expr::Member {
                        prop: As3PropName::Computed { .. },
                        ..
                    }
                )
        }
        As3Expr::Call { callee, .. } => as3_callee_leaf_name(callee)
            .is_some_and(|n| matches!(n, "push" | "addChild" | "addChildAt")),
        _ => false,
    }
}

fn is_as2_loop_slot_populate_expr(expr: &As2Expr) -> bool {
    match expr {
        As2Expr::Assign { lhs, rhs, .. } => {
            matches!(rhs.as_ref(), As2Expr::New { .. })
                || matches!(lhs.as_ref(), As2Expr::Index { .. })
        }
        As2Expr::Call { callee, .. } => as2_callee_leaf_name(callee).is_some_and(|n| {
            matches!(
                n,
                "push" | "attachMovie" | "duplicateMovieClip" | "createEmptyMovieClip"
            )
        }),
        _ => false,
    }
}

fn as3_expr_is_persistence_op(
    expr: &As3Expr,
    persistence_locals: &FxHashSet<String>,
) -> Option<String> {
    match expr {
        As3Expr::New { callee, .. } => {
            let leaf = as3_callee_leaf_name(callee)?;
            matches!(
                leaf,
                "ByteArray" | "URLRequest" | "URLLoader" | "URLVariables" | "Socket" | "XMLSocket" | "FileStream"
            )
            .then(|| format!("new {leaf}()"))
        }
        As3Expr::Call { callee, .. } => {
            if let As3Expr::Member { object, prop } = callee.as_ref() {
                let mname = as3_prop_ident_str(prop)?;
                if let Some(obj_name) = as3_callee_leaf_name(object) {
                    if obj_name == "SharedObject" && matches!(mname, "getLocal" | "getRemote") {
                        return Some(format!("SharedObject.{mname}"));
                    }
                    if obj_name == "JSON" && matches!(mname, "stringify" | "parse") {
                        return Some(format!("JSON.{mname}"));
                    }
                    if obj_name == "ExternalInterface" && mname == "call" {
                        return Some("ExternalInterface.call".to_owned());
                    }
                    if persistence_locals.contains(obj_name) {
                        return Some(format!("{obj_name}.{mname}"));
                    }
                }
                if is_bytearray_or_so_method(mname) {
                    return Some(mname.to_owned());
                }
            }
            None
        }
        As3Expr::Assign { target, value, .. } => {
            if as3_expr_mentions_shared_object_data(target, persistence_locals)
                || as3_expr_mentions_shared_object_data(value, persistence_locals)
            {
                return Some("SharedObject.data".to_owned());
            }
            as3_expr_is_persistence_op(value, persistence_locals)
        }
        As3Expr::Member { .. } => {
            as3_expr_mentions_shared_object_data(expr, persistence_locals)
                .then(|| "SharedObject.data".to_owned())
        }
        _ => None,
    }
}

fn as3_expr_mentions_shared_object_data(
    expr: &As3Expr,
    persistence_locals: &FxHashSet<String>,
) -> bool {
    let As3Expr::Member { object, prop } = expr else {
        return false;
    };
    if as3_prop_ident_str(prop) == Some("data") {
        if let Some(base) = as3_callee_leaf_name(object) {
            if persistence_locals.contains(base)
                || base.eq_ignore_ascii_case("so")
                || base.to_ascii_lowercase().contains("shared")
                || base.to_ascii_lowercase().contains("save")
            {
                return true;
            }
        }
    }
    as3_expr_mentions_shared_object_data(object, persistence_locals)
}

fn as2_expr_is_persistence_op(
    expr: &As2Expr,
    persistence_locals: &FxHashSet<String>,
) -> Option<String> {
    match expr {
        As2Expr::New { callee, .. } => {
            let leaf = as2_callee_leaf_name(callee)?;
            matches!(leaf, "LoadVars" | "XML" | "XMLSocket").then(|| format!("new {leaf}()"))
        }
        As2Expr::Call { callee, .. } => {
            if let As2Expr::Member { object, property } = callee.as_ref() {
                let mname = property.as_str();
                if let Some(obj_name) = as2_callee_leaf_name(object) {
                    if obj_name == "SharedObject" && matches!(mname, "getLocal" | "getRemote") {
                        return Some(format!("SharedObject.{mname}"));
                    }
                    if persistence_locals.contains(obj_name) {
                        return Some(format!("{obj_name}.{mname}"));
                    }
                }
                if matches!(mname, "flush" | "sendAndLoad" | "loadVariables")
                    || is_bytearray_or_so_method(mname)
                {
                    return Some(mname.to_owned());
                }
            } else if let Some(fn_name) = as2_callee_leaf_name(callee) {
                if matches!(fn_name, "loadVariables" | "loadVariablesNum") {
                    return Some(fn_name.to_owned());
                }
            }
            None
        }
        As2Expr::Assign { lhs, rhs, .. } => {
            if as2_expr_mentions_shared_object_data(lhs, persistence_locals)
                || as2_expr_mentions_shared_object_data(rhs, persistence_locals)
            {
                return Some("SharedObject.data".to_owned());
            }
            as2_expr_is_persistence_op(rhs, persistence_locals)
        }
        As2Expr::Member { .. } => {
            as2_expr_mentions_shared_object_data(expr, persistence_locals)
                .then(|| "SharedObject.data".to_owned())
        }
        _ => None,
    }
}

fn as2_expr_mentions_shared_object_data(
    expr: &As2Expr,
    persistence_locals: &FxHashSet<String>,
) -> bool {
    let As2Expr::Member { object, property } = expr else {
        return false;
    };
    if property.as_str() == "data" {
        if let Some(base) = as2_callee_leaf_name(object) {
            if persistence_locals.contains(base)
                || base.eq_ignore_ascii_case("so")
                || base.to_ascii_lowercase().contains("save")
            {
                return true;
            }
        }
    }
    as2_expr_mentions_shared_object_data(object, persistence_locals)
}

fn typeref_is_persistence(ty: &As3TypeRef) -> bool {
    let As3TypeRef::Named { parts, .. } = ty else {
        return false;
    };
    let Some(last) = parts.last().map(|i| i.as_str()) else {
        return false;
    };
    matches!(
        last,
        "SharedObject"
            | "ByteArray"
            | "IDataInput"
            | "IDataOutput"
            | "URLLoader"
            | "URLVariables"
            | "Socket"
            | "XMLSocket"
            | "FileStream"
    )
}

fn is_bytearray_or_so_method(name: &str) -> bool {
    matches!(
        name,
        "flush"
            | "writeByte"
            | "writeShort"
            | "writeInt"
            | "writeUnsignedInt"
            | "writeFloat"
            | "writeDouble"
            | "writeBoolean"
            | "writeUTF"
            | "writeUTFBytes"
            | "writeObject"
            | "writeBytes"
            | "readByte"
            | "readUnsignedByte"
            | "readShort"
            | "readUnsignedShort"
            | "readInt"
            | "readUnsignedInt"
            | "readFloat"
            | "readDouble"
            | "readBoolean"
            | "readUTF"
            | "readUTFBytes"
            | "readObject"
            | "readBytes"
    )
}

fn is_persistence_method_name(name: &str) -> bool {
    let lo = name.to_ascii_lowercase();
    lo.contains("save")
        || lo.contains("serialize")
        || lo.contains("deserialize")
        || lo.contains("persist")
        || lo.contains("packet")
        || lo.contains("tobytes")
        || lo.contains("frombytes")
}

fn is_as3_comparison_op(op: As3BinaryOp) -> bool {
    matches!(
        op,
        As3BinaryOp::Lt
            | As3BinaryOp::Le
            | As3BinaryOp::Gt
            | As3BinaryOp::Ge
            | As3BinaryOp::Eq
            | As3BinaryOp::Ne
            | As3BinaryOp::StrictEq
            | As3BinaryOp::StrictNe
    )
}

fn is_as2_comparison_op(op: As2BinaryOp) -> bool {
    matches!(
        op,
        As2BinaryOp::Lt
            | As2BinaryOp::Le
            | As2BinaryOp::Gt
            | As2BinaryOp::Ge
            | As2BinaryOp::Eq
            | As2BinaryOp::Ne
            | As2BinaryOp::StrictEq
            | As2BinaryOp::StrictNe
            | As2BinaryOp::StringEq
            | As2BinaryOp::StringNe
            | As2BinaryOp::StringLt
            | As2BinaryOp::StringGt
    )
}

fn as3_prop_ident_str(prop: &As3PropName) -> Option<&str> {
    match prop {
        As3PropName::Ident { name, .. } => Some(name.as_str()),
        As3PropName::Computed { .. } => None,
    }
}

fn as3_callee_leaf_name(expr: &As3Expr) -> Option<&str> {
    match expr {
        As3Expr::Local(id) => Some(id.as_str()),
        As3Expr::Lexical(prop) | As3Expr::SuperMember(prop) => as3_prop_ident_str(prop),
        As3Expr::Member { prop, .. } => as3_prop_ident_str(prop),
        _ => None,
    }
}

fn as2_callee_leaf_name(expr: &As2Expr) -> Option<&str> {
    match expr {
        As2Expr::Ident(id) => Some(id.as_str()),
        As2Expr::Member { property, .. } => Some(property.as_str()),
        _ => None,
    }
}

fn extract_as3_assigned_member_or_var(target: &As3Expr) -> Option<String> {
    match target {
        As3Expr::Local(id) => Some(id.as_str().to_owned()),
        As3Expr::Lexical(prop) => as3_prop_ident_str(prop).map(str::to_owned),
        As3Expr::Member { object, prop } => {
            if matches!(object.as_ref(), As3Expr::This | As3Expr::Local(_) | As3Expr::Lexical(_)) {
                as3_prop_ident_str(prop).map(str::to_owned)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_as2_assigned_name(target: &As2Expr) -> Option<String> {
    match target {
        As2Expr::Ident(id) => Some(id.as_str().to_owned()),
        As2Expr::Member { property, .. } => Some(property.as_str().to_owned()),
        _ => None,
    }
}

fn as3_expr_touches_tracked_collection(expr: &As3Expr, matcher: &ClueMatcher) -> bool {
    match expr {
        As3Expr::Local(id) => matcher.matches_tracked_collection(id.as_str()),
        As3Expr::Lexical(prop) | As3Expr::Member { prop, .. } => {
            as3_prop_ident_str(prop).is_some_and(|n| matcher.matches_tracked_collection(n))
        }
        _ => false,
    }
}

fn as2_expr_touches_tracked_collection(expr: &As2Expr, matcher: &ClueMatcher) -> bool {
    match expr {
        As2Expr::Ident(id) => matcher.matches_tracked_collection(id.as_str()),
        As2Expr::Member { property, .. } => matcher.matches_tracked_collection(property.as_str()),
        _ => false,
    }
}

fn is_screaming_const_name(s: &str) -> bool {
    s.len() >= 3
        && s.chars().any(|c| c.is_ascii_uppercase())
        && s.chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

fn compact_snippet(raw: &str) -> String {
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= 160 {
        collapsed
    } else {
        let prefix: String = collapsed.chars().take(157).collect();
        format!("{prefix}...")
    }
}

fn deduplicate_and_sort_code_hits(hits: Vec<ImpactCodeHit>) -> Vec<ImpactCodeHit> {
    let mut map: BTreeMap<(String, ImpactRole, String), ImpactCodeHit> = BTreeMap::new();
    for hit in hits {
        let key = (hit.uri.to_string(), hit.role, hit.snippet.clone());
        match map.get_mut(&key) {
            Some(existing) => {
                existing.polymorphic_contract_risk |= hit.polymorphic_contract_risk;
                existing.cross_swf |= hit.cross_swf;
                if existing.contract_detail.is_none() {
                    existing.contract_detail = hit.contract_detail;
                }
                for c in hit.matched_clues {
                    if !existing.matched_clues.contains(&c) {
                        existing.matched_clues.push(c);
                    }
                }
                existing.matched_clues.sort();
            }
            None => {
                map.insert(key, hit);
            }
        }
    }
    map.into_values().collect()
}

fn symbol_uri_for(movie: &MovieSnapshot, cid: CharacterId) -> SymbolUri {
    if cid.is_stage() {
        SymbolUri::stage(&movie.alias)
    } else {
        SymbolUri::from_id(&movie.alias, cid)
    }
}

fn format_symbol_uri(graph: &WorkspaceGraph, mid: MovieId, cid: CharacterId) -> String {
    match graph.movies.get(&mid) {
        Some(m) => symbol_uri_for(m, cid).to_string(),
        None => format!("swf://movie_{}/symbol/{}", mid.0, cid.0),
    }
}

fn is_leaf_asset_kind(kind: SymbolKind) -> bool {
    matches!(
        kind,
        SymbolKind::Bitmap
            | SymbolKind::Shape
            | SymbolKind::MorphShape
            | SymbolKind::Font
            | SymbolKind::Sound
            | SymbolKind::BinaryData
            | SymbolKind::Video
    )
}

fn collect_vg_bitmap_deps(spec: &afdec_vg::VisualAssetSpec, out: &mut Vec<CharacterId>) {
    let mut inspect_layers = |layers: &[afdec_vg::VgLayer]| {
        for layer in layers {
            if let Some(afdec_vg::VgFill::Bitmap { bitmap_char_id, .. }) = layer.fill {
                out.push(bitmap_char_id);
            }
            if let Some(ref stroke) = layer.stroke {
                if let afdec_vg::VgFill::Bitmap { bitmap_char_id, .. } = stroke.fill {
                    out.push(bitmap_char_id);
                }
            }
        }
    };
    match spec {
        afdec_vg::VisualAssetSpec::Shape(s) => inspect_layers(&s.layers),
        afdec_vg::VisualAssetSpec::MorphShape(m) => {
            inspect_layers(&m.start_layers);
            inspect_layers(&m.end_layers);
        }
        _ => {}
    }
}

fn asset_afdec_uri(movie_alias: &str, cid: CharacterId, kind: SymbolKind) -> AfdecUri {
    match kind {
        SymbolKind::Bitmap => AfdecUri {
            movie: movie_alias.to_owned(),
            entity: EntityTarget::Asset {
                kind: AssetUriKind::Bitmap,
                id: cid,
            },
        },
        SymbolKind::Sound => AfdecUri {
            movie: movie_alias.to_owned(),
            entity: EntityTarget::Asset {
                kind: AssetUriKind::Sound,
                id: cid,
            },
        },
        SymbolKind::Font => AfdecUri {
            movie: movie_alias.to_owned(),
            entity: EntityTarget::Asset {
                kind: AssetUriKind::Font,
                id: cid,
            },
        },
        SymbolKind::Video => AfdecUri {
            movie: movie_alias.to_owned(),
            entity: EntityTarget::Asset {
                kind: AssetUriKind::Video,
                id: cid,
            },
        },
        SymbolKind::BinaryData => AfdecUri {
            movie: movie_alias.to_owned(),
            entity: EntityTarget::Binary(cid),
        },
        _ => AfdecUri::symbol_id(movie_alias, cid),
    }
}

fn transform_rect_bounds(m: &Matrix2D, r: Rect) -> Rect {
    let corners = [
        m.transform_point(r.x_min, r.y_min),
        m.transform_point(r.x_max, r.y_min),
        m.transform_point(r.x_min, r.y_max),
        m.transform_point(r.x_max, r.y_max),
    ];
    let x0 = corners.iter().map(|p| p.0.0).min().unwrap_or(0);
    let x1 = corners.iter().map(|p| p.0.0).max().unwrap_or(0);
    let y0 = corners.iter().map(|p| p.1.0).min().unwrap_or(0);
    let y1 = corners.iter().map(|p| p.1.0).max().unwrap_or(0);
    Rect::new(
        afdec_core::Twips(x0),
        afdec_core::Twips(x1),
        afdec_core::Twips(y0),
        afdec_core::Twips(y1),
    )
}

fn cluster_sorted_coords(iter: impl IntoIterator<Item = i32>, tol_twips: i32) -> Vec<i32> {
    let mut vals: Vec<i32> = iter.into_iter().collect();
    vals.sort_unstable();
    let mut clusters: Vec<(i64, usize, i32)> = Vec::new();
    for v in vals {
        if let Some(last) = clusters.last_mut() {
            if (v - last.2).abs() <= tol_twips {
                last.0 += i64::from(v);
                last.1 += 1;
                last.2 = (last.0 / last.1 as i64) as i32;
                continue;
            }
        }
        clusters.push((i64::from(v), 1, v));
    }
    clusters.into_iter().map(|c| c.2).collect()
}

fn analyze_axis_pitch(coords_twips: &[i32]) -> (Option<f64>, bool) {
    if coords_twips.len() < 2 {
        return (None, true);
    }
    let mut diffs: Vec<i32> = coords_twips.windows(2).map(|w| w[1] - w[0]).collect();
    diffs.sort_unstable();
    let median = diffs[diffs.len() / 2];
    let uniform = diffs.iter().all(|&d| (d - median).abs() <= 30); // 1.5 px tolerance
    (Some(f64::from(median) / 20.0), uniform)
}

fn summarize_instance_name_pattern(tracks: &[&TimelineTrack]) -> Option<String> {
    let mut prefixes: FxHashMap<String, Vec<u32>> = FxHashMap::default();
    for tr in tracks {
        let Some(ref name) = tr.instance_name else {
            continue;
        };
        let split_at = name
            .char_indices()
            .rev()
            .find(|&(_, c)| !c.is_ascii_digit())
            .map(|(i, c)| i + c.len_utf8())
            .unwrap_or(0);
        if split_at > 0 && split_at < name.len() {
            if let Ok(idx) = name[split_at..].parse::<u32>() {
                prefixes
                    .entry(name[..split_at].to_owned())
                    .or_default()
                    .push(idx);
            }
        }
    }
    let (best_prefix, mut nums) = prefixes.into_iter().max_by_key(|(_, v)| v.len())?;
    if nums.len() < 2 {
        return None;
    }
    nums.sort_unstable();
    Some(format!(
        "{best_prefix}{{{}..{}}}",
        nums.first().unwrap(),
        nums.last().unwrap()
    ))
}

// Compile-time `Send + Sync` guarantee across all public impact analysis types.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ImpactRole>();
    assert_send_sync::<ImpactQuery>();
    assert_send_sync::<ImpactCodeHit>();
    assert_send_sync::<CoupledBackgroundInfo>();
    assert_send_sync::<GridLayoutCoupling>();
    assert_send_sync::<ImpactSymbolSlice>();
    assert_send_sync::<ImpactAssetRef>();
    assert_send_sync::<CrossSwfRiskKind>();
    assert_send_sync::<CrossSwfLinkEdge>();
    assert_send_sync::<CrossSwfBreakageRisk>();
    assert_send_sync::<CrossSwfImpactSummary>();
    assert_send_sync::<ImpactAnalysisReport>();
};
