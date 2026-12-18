//! Derived `Send + Sync` CoW Semantic Index for [`AbcFileSnapshot`].
//!
//! Eliminates repeated full-table linear scans across `lift`, `compile`, and `verify`:
//! - $O(1)$ `method_idx -> body_idx` mapping;
//! - $O(1)$ `method_idx -> MethodOwnerKind` (unified across `lift_method`, `find_method_owner`,
//!   and static dataflow verification `run_verifier`);
//! - $O(1)$ `class_idx -> ClassStructureLayout` + 100% lossless open-`NsSet` union (zero method/byte
//!   sampling truncation; incremental per-body reuse across untouched `Arc<MethodBodySlot>`s);
//! - Incremental Append-Only `ConstantPool` package & global symbol tables (`[indexed..current]`),
//!   plus shared `Arc<AbcClassHierarchy>`.
//!
//! Freshness & CoW Consistency Guarantee:
//! Every sub-index retains `Arc` handles / watermarks of the exact tables from which it was built.
//! Because keeping those `Arc` handles alive guarantees `Arc::strong_count >= 2`, **any** mutation
//! (including direct public-field `Arc::make_mut` or `Vec::push` on `abc.instances`, `abc.classes`,
//! `abc.scripts`, or `abc.bodies`) strictly alters `Arc::ptr_eq` or watermarks, preventing stale
//! reads while incrementally recomputing only the mutated delta in $O(1)$ / $O(|\Delta|)$.

use crate::ast::MethodKind;
use crate::lift::extract_qname_parts;
use crate::op::scan_bytecode_multinames_and_closures;
use crate::pool::{AbcString, ConstantPool, MultinameInfo, NamespaceKind};
use crate::types::{
    AbcFileSnapshot, ClassInfo, InstanceFlags, InstanceInfo, MethodBodySlot, ScriptInfo, TraitData,
    TraitInfo,
};
use crate::verify::{
    resolve_multiname_to_class_id, AbcClassHierarchy, ResolvedClassId, VerifierType,
};
use afdec_core::AfdecUri;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::fmt;
use std::sync::{Arc, RwLock};

/// Built-in Flash Player / AIR runtime package URIs recognized globally.
pub(crate) const BUILTIN_PACKAGE_URIS: &[&str] = &[
    "__AS3__.vec",
    "flash.display",
    "flash.display3D",
    "flash.display3D.textures",
    "flash.events",
    "flash.geom",
    "flash.utils",
    "flash.text",
    "flash.text.engine",
    "flash.net",
    "flash.media",
    "flash.system",
    "flash.errors",
    "flash.ui",
    "flash.filters",
    "flash.accessibility",
    "flash.external",
    "flash.printing",
    "flash.xml",
    "flash.profiler",
    "flash.sampler",
    "flash.sensors",
    "flash.desktop",
    "flash.filesystem",
    "flash.data",
    "flash.crypto",
    "flash.concurrent",
    "flash.globalization",
    "avm2.intrinsics.memory",
];

/// Member trait namespace entry for symbol disambiguation in `ClassCompileEnv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemberTraitEntry {
    pub ns_idx: u32,
    pub is_static: bool,
    pub is_const: bool,
}

/// CoW-friendly `Send + Sync` semantic index cell embedded inside [`AbcFileSnapshot`].
///
/// Cloning [`AbcIndexCache`] clones only the `Option<Arc<AbcSemanticIndex>>` pointer into a fresh
/// uncontended [`RwLock`], so CoW clones share the existing index zero-copy while mutations on a
/// working clone never contend with or invalidate the original snapshot's cache.
pub struct AbcIndexCache {
    inner: RwLock<Option<Arc<AbcSemanticIndex>>>,
}

impl Default for AbcIndexCache {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for AbcIndexCache {
    #[inline]
    fn clone(&self) -> Self {
        let current = self
            .inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Self {
            inner: RwLock::new(current),
        }
    }
}

impl fmt::Debug for AbcIndexCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let populated = self
            .inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_some();
        f.debug_struct("AbcIndexCache")
            .field("populated", &populated)
            .finish()
    }
}

impl AbcIndexCache {
    #[inline]
    pub const fn new() -> Self {
        Self {
            inner: RwLock::new(None),
        }
    }

    /// Fast $O(1)$ lookup for `AbcFileSnapshot::body_for_method` without $O(B)$ pointer scans.
    #[inline]
    pub(crate) fn try_fast_body_for_method<'a>(
        &self,
        abc: &'a AbcFileSnapshot,
        method_idx: u32,
    ) -> Option<Option<(usize, &'a Arc<MethodBodySlot>)>> {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let idx = guard.as_ref()?;
        if idx.bodies.indexed_bodies.len() != abc.bodies.len() {
            return None;
        }
        let raw_bi = idx
            .bodies
            .method_to_body
            .get(method_idx as usize)
            .copied()
            .unwrap_or(u32::MAX);
        if raw_bi == u32::MAX {
            if (method_idx as usize) < idx.bodies.method_to_body.len() {
                return Some(None);
            }
            return None;
        }
        let bi = raw_bi as usize;
        if let Some(slot) = abc.bodies.get(bi) {
            if slot.method_idx == method_idx {
                return Some(Some((bi, slot)));
            }
        }
        None
    }

    /// Returns an up-to-date [`Arc<AbcSemanticIndex>`] for `abc`, incrementally refreshing only
    /// tables that changed since the cached snapshot.
    pub(crate) fn get_or_refresh(&self, abc: &AbcFileSnapshot) -> Arc<AbcSemanticIndex> {
        let prev_opt = {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            if let Some(ref existing) = *guard {
                if existing.is_exact_for(abc) {
                    return Arc::clone(existing);
                }
            }
            guard.clone()
        };

        let refreshed = Arc::new(AbcSemanticIndex::build_or_update(abc, prev_opt.as_deref()));
        let mut wguard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        *wguard = Some(Arc::clone(&refreshed));
        refreshed
    }
}

/// Canonical ownership record for an ABC method (`0..abc.methods.len()`).
#[derive(Debug, Clone)]
pub enum MethodOwnerKind {
    /// Unattached method or `newfunction` lexical closure.
    Standalone,
    /// `InstanceInfo.iinit` constructor of `class_idx`.
    InstanceCtor { class_idx: usize },
    /// Instance method / getter / setter / function trait on `instances[class_idx].traits[trait_idx]`.
    InstanceTrait {
        class_idx: usize,
        trait_idx: usize,
        method_kind: MethodKind,
        member_label: Arc<str>,
    },
    /// `ClassInfo.cinit` static initializer of `class_idx`.
    ClassCinit { class_idx: usize },
    /// Static method / getter / setter / function trait on `classes[class_idx].traits[trait_idx]`.
    ClassTrait {
        class_idx: usize,
        trait_idx: usize,
        method_kind: MethodKind,
        member_label: Arc<str>,
    },
    /// `ScriptInfo.init` initializer of `script_idx`.
    ScriptInit { script_idx: usize },
    /// Script-level method / getter / setter / function trait on `scripts[script_idx].traits[trait_idx]`.
    ScriptTrait {
        script_idx: usize,
        trait_idx: usize,
        method_kind: MethodKind,
        member_label: Arc<str>,
    },
}

/// Pre-indexed trait, namespace, slot, and collision layout of a single class (`class_idx`).
#[derive(Debug)]
pub struct ClassStructureLayout {
    pub class_idx: usize,
    pub class_id: ResolvedClassId,
    pub uri_class_name: Arc<str>,
    pub pkg_uri: AbcString,
    pub class_name: AbcString,
    pub qname: String,
    pub ns_idx: u32,
    pub is_interface: bool,
    pub is_private_class: bool,
    pub primary_private_ns: Option<u32>,
    pub protected_ns: Option<u32>,
    pub static_protected_ns: Option<u32>,
    pub interface_ns: Option<u32>,
    pub colliding_member_names: Arc<FxHashSet<AbcString>>,
    pub instance_member_names: Arc<FxHashSet<AbcString>>,
    pub class_member_names: Arc<FxHashSet<AbcString>>,
    pub inst_slot_names: Arc<FxHashMap<u32, AbcString>>,
    pub cls_slot_names: Arc<FxHashMap<u32, AbcString>>,
    pub member_traits: Arc<FxHashMap<AbcString, Vec<MemberTraitEntry>>>,
    /// Deterministic list of all methods directly owned by this class (`iinit`, `cinit`, traits).
    pub owned_methods: Vec<u32>,
    /// Location `(script_idx, trait_idx)` of `TraitData::Class { class_idx }` in `abc.scripts`.
    pub script_metadata_loc: Option<(usize, usize)>,
}

/// Sub-index 1: `method_idx -> body_idx` and per-body open-`NsSet` / child-closure extraction.
#[derive(Debug)]
pub struct BodyMapIndex {
    pub(crate) backing_ptr: usize,
    pub(crate) cpool_base_ptr: usize,
    pub(crate) indexed_bodies: Vec<Arc<MethodBodySlot>>,
    /// Dense `method_idx -> body_idx` table (`u32::MAX` = no body).
    pub method_to_body: Vec<u32>,
    /// Direct open-scope namespaces referenced inside `bodies[body_idx]` (100% exact, deterministic).
    pub body_open_ns_direct: Vec<Arc<[u32]>>,
    /// Direct `NewFunction(child_method_idx)` targets inside `bodies[body_idx]`.
    pub body_child_functions: Vec<SmallVec<[u32; 2]>>,
}

/// Candidate `(ns_idx, inst_name_mn_idx, class_idx)` entries sharing a short class name.
pub type ShortNameClassCandidates = SmallVec<[(u32, u32, usize); 2]>;

/// Sub-index 2: Class/Script trait layouts, $O(1)$ method ownership, QName maps, and `AbcClassHierarchy`.
#[derive(Debug)]
pub struct StructureOwnerIndex {
    pub(crate) cpool_base_ptr: usize,
    pub(crate) abc_id_raw: u32,
    pub(crate) abc_fallback_class: String,
    pub(crate) indexed_methods_len: usize,
    pub(crate) indexed_instances: Vec<Arc<InstanceInfo>>,
    pub(crate) indexed_classes: Vec<Arc<ClassInfo>>,
    pub(crate) indexed_scripts: Vec<Arc<ScriptInfo>>,
    pub method_owners: Vec<MethodOwnerKind>,
    pub class_layouts: Vec<Arc<ClassStructureLayout>>,
    pub declared_classes: FxHashSet<ResolvedClassId>,
    pub qname_to_class_idx: FxHashMap<String, usize>,
    /// `short_name -> [(ns_idx, inst_name_mn_idx, class_idx)]`
    pub short_name_to_classes: FxHashMap<AbcString, ShortNameClassCandidates>,
    /// `short_name -> Vec<pkg_uri>`
    pub abc_classes: Arc<FxHashMap<String, Vec<String>>>,
    pub struct_package_uris: FxHashSet<String>,
    pub struct_package_defs: FxHashSet<(String, String)>,
    pub default_hierarchy: Arc<AbcClassHierarchy>,
}

/// Sub-index 3: Incremental Append-Only `ConstantPool` package URI, package QName,
/// and $O(1)$ pre-resolved `ResolvedClassId` / `VerifierType` tables.
#[derive(Debug)]
pub struct PoolSymbolIndex {
    pub(crate) cpool_base_ptr: usize,
    pub(crate) abc_id_raw: u32,
    pub(crate) indexed_ns_len: u32,
    pub(crate) indexed_multiname_len: u32,
    pub builtin_package_uris: Arc<FxHashSet<String>>,
    pub pool_package_uris: Arc<FxHashSet<String>>,
    pub pool_package_defs: Arc<FxHashSet<(String, String)>>,
    /// 1-based (`0..=indexed_multiname_len`) pre-resolved nominal class IDs.
    pub multiname_class_ids: Arc<Vec<Option<ResolvedClassId>>>,
    /// 1-based (`0..=indexed_multiname_len`) pre-resolved verifier lattice types.
    pub multiname_verifier_types: Arc<Vec<VerifierType>>,
}

/// Complete CoW-synchronized derived semantic index of an [`AbcFileSnapshot`].
#[derive(Debug)]
pub struct AbcSemanticIndex {
    pub bodies: Arc<BodyMapIndex>,
    pub structure: Arc<StructureOwnerIndex>,
    pub pool_symbols: Arc<PoolSymbolIndex>,
    /// Per-`class_idx` 100% lossless union of open-scope namespace indices across all class methods
    /// (`iinit`, `cinit`, instance & static methods, and nested `newfunction` closures).
    pub class_open_namespaces: Arc<Vec<Arc<[u32]>>>,
}

impl AbcSemanticIndex {
    /// Checks whether all 4 sub-indices match `abc` with 100% exactness (zero stale reads).
    pub(crate) fn is_exact_for(&self, abc: &AbcFileSnapshot) -> bool {
        let pool_ptr = abc.cpool.base_ptr();
        self.pool_symbols.cpool_base_ptr == pool_ptr
            && self.pool_symbols.abc_id_raw == abc.abc_id.0
            && self.pool_symbols.indexed_ns_len == abc.cpool.namespace_len()
            && self.pool_symbols.indexed_multiname_len == abc.cpool.multiname_len()
            && self.structure.is_exact_for(abc, pool_ptr)
            && self.bodies.is_exact_for(abc, pool_ptr)
    }

    fn build_or_update(abc: &AbcFileSnapshot, prev: Option<&Self>) -> Self {
        let pool_ptr = abc.cpool.base_ptr();

        let (bodies, changed_body_methods) = match prev {
            Some(p) if p.bodies.is_exact_for(abc, pool_ptr) => (Arc::clone(&p.bodies), None),
            Some(p) => BodyMapIndex::update(abc, pool_ptr, Some(&p.bodies)),
            None => BodyMapIndex::update(abc, pool_ptr, None),
        };

        let (structure, structure_rebuilt) = match prev {
            Some(p) if p.structure.is_exact_for(abc, pool_ptr) => (Arc::clone(&p.structure), false),
            Some(p) => (
                Arc::new(StructureOwnerIndex::build(abc, pool_ptr, Some(&p.structure))),
                true,
            ),
            None => (Arc::new(StructureOwnerIndex::build(abc, pool_ptr, None)), true),
        };

        let pool_symbols = match prev {
            Some(p)
                if p.pool_symbols.cpool_base_ptr == pool_ptr
                    && p.pool_symbols.abc_id_raw == abc.abc_id.0
                    && p.pool_symbols.indexed_ns_len == abc.cpool.namespace_len()
                    && p.pool_symbols.indexed_multiname_len == abc.cpool.multiname_len() =>
            {
                Arc::clone(&p.pool_symbols)
            }
            Some(p) => Arc::new(PoolSymbolIndex::build_or_extend(
                abc,
                pool_ptr,
                Some(&p.pool_symbols),
            )),
            None => Arc::new(PoolSymbolIndex::build_or_extend(abc, pool_ptr, None)),
        };

        let class_open_namespaces = match (prev, structure_rebuilt, &changed_body_methods) {
            (Some(p), false, None) => Arc::clone(&p.class_open_namespaces),
            (Some(p), false, Some(dirty_methods))
                if p.class_open_namespaces.len() == structure.class_layouts.len() =>
            {
                // Only recompute classes that own (or transitively reach) one of `dirty_methods`!
                // If closures exist, a closure's dirty method might be referenced by its outer method;
                // when `dirty_methods` only contains direct class methods without closures, only those
                // exact owning classes need union refresh.
                let mut affected_classes: FxHashSet<usize> = FxHashSet::default();
                let mut all_direct_class_methods = true;
                for &m in dirty_methods {
                    match structure.method_owner(m) {
                        MethodOwnerKind::InstanceCtor { class_idx }
                        | MethodOwnerKind::InstanceTrait { class_idx, .. }
                        | MethodOwnerKind::ClassCinit { class_idx }
                        | MethodOwnerKind::ClassTrait { class_idx, .. } => {
                            affected_classes.insert(*class_idx);
                        }
                        _ => {
                            all_direct_class_methods = false;
                            break;
                        }
                    }
                }
                if all_direct_class_methods {
                    let mut next_vec = (*p.class_open_namespaces).clone();
                    for cidx in affected_classes {
                        next_vec[cidx] = compute_class_open_ns(&structure.class_layouts[cidx], &bodies);
                    }
                    Arc::new(next_vec)
                } else {
                    Arc::new(compute_all_class_open_ns(&structure, &bodies))
                }
            }
            _ => Arc::new(compute_all_class_open_ns(&structure, &bodies)),
        };

        Self {
            bodies,
            structure,
            pool_symbols,
            class_open_namespaces,
        }
    }

    /// $O(1)$ lookup of `(body_idx, &Arc<MethodBodySlot>)` for `method_idx`.
    #[inline]
    pub fn body_for_method<'a>(
        &self,
        abc: &'a AbcFileSnapshot,
        method_idx: u32,
    ) -> Option<(usize, &'a Arc<MethodBodySlot>)> {
        let raw_bi = self
            .bodies
            .method_to_body
            .get(method_idx as usize)
            .copied()
            .unwrap_or(u32::MAX);
        if raw_bi == u32::MAX {
            return None;
        }
        let bi = raw_bi as usize;
        abc.bodies
            .get(bi)
            .filter(|slot| slot.method_idx == method_idx)
            .map(|slot| (bi, slot))
    }

    /// $O(1)$ lookup of [`MethodOwnerKind`] for `method_idx`.
    #[inline]
    pub fn method_owner(&self, method_idx: u32) -> &MethodOwnerKind {
        self.structure.method_owner(method_idx)
    }

    /// $O(1)$ lookup of `(owner_class_idx, is_ctor, is_static)` for `compile`.
    #[inline]
    pub fn method_class_owner_flags(&self, method_idx: u32) -> (Option<usize>, bool, bool) {
        match self.method_owner(method_idx) {
            MethodOwnerKind::InstanceCtor { class_idx } => (Some(*class_idx), true, false),
            MethodOwnerKind::InstanceTrait { class_idx, .. } => (Some(*class_idx), false, false),
            MethodOwnerKind::ClassCinit { class_idx }
            | MethodOwnerKind::ClassTrait { class_idx, .. } => (Some(*class_idx), false, true),
            MethodOwnerKind::ScriptInit { .. }
            | MethodOwnerKind::ScriptTrait { .. }
            | MethodOwnerKind::Standalone => (None, false, false),
        }
    }

    /// $O(1)$ construction of canonical `AfdecUri` for `method_idx` under `movie_alias`.
    pub fn method_uri(&self, abc: &AbcFileSnapshot, method_idx: u32, movie_alias: &str) -> AfdecUri {
        match self.method_owner(method_idx) {
            MethodOwnerKind::InstanceCtor { class_idx } => {
                let cl = &self.structure.class_layouts[*class_idx];
                AfdecUri::as3(
                    movie_alias,
                    cl.uri_class_name.as_ref(),
                    Some("constructor".to_owned()),
                )
            }
            MethodOwnerKind::InstanceTrait {
                class_idx,
                member_label,
                ..
            }
            | MethodOwnerKind::ClassTrait {
                class_idx,
                member_label,
                ..
            } => {
                let cl = &self.structure.class_layouts[*class_idx];
                AfdecUri::as3(
                    movie_alias,
                    cl.uri_class_name.as_ref(),
                    Some(member_label.to_string()),
                )
            }
            MethodOwnerKind::ClassCinit { class_idx } => {
                let cl = &self.structure.class_layouts[*class_idx];
                AfdecUri::as3(
                    movie_alias,
                    cl.uri_class_name.as_ref(),
                    Some("cinit".to_owned()),
                )
            }
            MethodOwnerKind::ScriptInit { script_idx } => AfdecUri::as3(
                movie_alias,
                format!("script_{script_idx}"),
                Some("sinit".to_owned()),
            ),
            MethodOwnerKind::ScriptTrait {
                script_idx,
                member_label,
                ..
            } => AfdecUri::as3(
                movie_alias,
                format!("script_{script_idx}"),
                Some(member_label.to_string()),
            ),
            MethodOwnerKind::Standalone => {
                let mname = abc
                    .methods
                    .get(method_idx as usize)
                    .and_then(|m| abc.cpool.get_string(m.name).ok().flatten())
                    .map(|s| s.as_str())
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("method_{method_idx}"));
                AfdecUri::as3(movie_alias, &self.structure.abc_fallback_class, Some(mname))
            }
        }
    }

    /// Returns 100% of open-scope namespaces referenced by `method_idx` and any nested closures
    /// (`newfunction`) reachable from it, in deterministic encounter order.
    pub fn method_open_namespaces(&self, method_idx: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut out_seen = FxHashSet::default();
        let mut visited_methods = FxHashSet::default();
        collect_method_open_ns_transitive(
            &self.bodies,
            method_idx,
            &mut visited_methods,
            &mut out_seen,
            &mut out,
        );
        out
    }

    /// Returns the 100% lossless open-scope namespace union for `class_idx`.
    #[inline]
    pub fn class_open_namespaces(&self, class_idx: usize) -> &[u32] {
        self.class_open_namespaces
            .get(class_idx)
            .map_or(&[], |a| a.as_ref())
    }

    /// $O(1)$ class lookup by dotted qualified name (e.g., `"game.Hero"` or `"Hero"`).
    #[inline]
    pub fn find_class_by_qname(&self, qname: &str) -> Option<usize> {
        self.structure.qname_to_class_idx.get(qname).copied()
    }

    /// $O(1)$ unambiguous class QName multiname lookup for `(target_short_name, ns_set_idx)`.
    pub fn resolve_multiname_class_qname(
        &self,
        abc: &AbcFileSnapshot,
        target_name: &AbcString,
        ns_set_idx: u32,
    ) -> Option<u32> {
        let candidates = self.structure.short_name_to_classes.get(target_name)?;
        let set = abc.cpool.get_ns_set(ns_set_idx).ok().flatten()?;
        let ns_slice = set.as_slice();
        let mut matched: Option<u32> = None;
        for &(ins_idx, qname_mn, _) in candidates {
            if ns_slice.contains(&ins_idx) {
                if matched.is_some() && matched != Some(qname_mn) {
                    return None;
                }
                matched = Some(qname_mn);
            }
        }
        matched
    }

    /// Checks whether `pkg` is a known package URI in `abc` (built-in, pool, instance, or script).
    #[inline]
    pub fn is_known_package_uri(&self, pkg: &str) -> bool {
        self.pool_symbols.pool_package_uris.contains(pkg)
            || self.structure.struct_package_uris.contains(pkg)
    }

    /// Checks whether `(pkg, sym)` is a known package-level symbol or built-in package reference.
    pub fn is_known_package_symbol(&self, pkg: &str, sym: &str) -> bool {
        if self.pool_symbols.builtin_package_uris.contains(pkg) {
            return true;
        }
        if let Some(pkgs) = self.structure.abc_classes.get(sym) {
            if pkgs.iter().any(|p| p == pkg) {
                return true;
            }
        }
        let key = (pkg.to_owned(), sym.to_owned());
        self.pool_symbols.pool_package_defs.contains(&key)
            || self.structure.struct_package_defs.contains(&key)
    }

    /// $O(1)$ pre-resolved [`VerifierType`] lookup for `mn_idx` (zero per-instruction `Arc<str>` allocation).
    #[inline]
    pub fn resolve_verifier_type(&self, abc: &AbcFileSnapshot, mn_idx: u32) -> VerifierType {
        if let Some(ty) = self.pool_symbols.multiname_verifier_types.get(mn_idx as usize) {
            return ty.clone();
        }
        crate::verify::resolve_type_multiname(abc, mn_idx)
    }

    /// $O(1)$ pre-resolved [`ResolvedClassId`] lookup for `mn_idx`.
    #[inline]
    pub fn resolve_class_id(&self, abc: &AbcFileSnapshot, mn_idx: u32) -> Option<ResolvedClassId> {
        if let Some(entry) = self.pool_symbols.multiname_class_ids.get(mn_idx as usize) {
            return entry.clone();
        }
        resolve_multiname_to_class_id(abc, mn_idx)
    }

    /// $O(1)$ lookup returning `Some(class_id)` ONLY when `mn_idx` resolves to a class/interface
    /// declared in `abc.instances` — avoids cloning `Arc<str>` when `mn_idx` is not a declared class!
    #[inline]
    pub fn resolve_declared_class_id(
        &self,
        abc: &AbcFileSnapshot,
        mn_idx: u32,
    ) -> Option<ResolvedClassId> {
        if let Some(entry) = self.pool_symbols.multiname_class_ids.get(mn_idx as usize) {
            let cid = entry.as_ref()?;
            return if self.structure.declared_classes.contains(cid) {
                Some(cid.clone())
            } else {
                None
            };
        }
        resolve_multiname_to_class_id(abc, mn_idx)
            .filter(|cid| self.structure.declared_classes.contains(cid))
    }
}

// ============================================================================
// Sub-Index Builders & Incremental Delta Updaters
// ============================================================================

impl BodyMapIndex {
    fn is_exact_for(&self, abc: &AbcFileSnapshot, pool_ptr: usize) -> bool {
        self.cpool_base_ptr == pool_ptr
            && self.backing_ptr == abc.backing_bytes.as_ptr() as usize
            && self.indexed_bodies.len() == abc.bodies.len()
            && self.method_to_body.len() >= abc.methods.len()
            && self
                .indexed_bodies
                .iter()
                .zip(abc.bodies.iter())
                .all(|(a, b)| Arc::ptr_eq(a, b))
    }

    fn update(
        abc: &AbcFileSnapshot,
        pool_ptr: usize,
        prev: Option<&Self>,
    ) -> (Arc<Self>, Option<Vec<u32>>) {
        let backing_ptr = abc.backing_bytes.as_ptr() as usize;
        let can_reuse_bodies = prev.is_some_and(|p| {
            p.cpool_base_ptr == pool_ptr && p.backing_ptr == backing_ptr
        });

        let nb = abc.bodies.len();
        let mut body_open_ns_direct = Vec::with_capacity(nb);
        let mut body_child_functions = Vec::with_capacity(nb);
        let mut dirty_methods: Vec<u32> = Vec::new();
        let mut max_midx = abc.methods.len();

        for (bi, slot) in abc.bodies.iter().enumerate() {
            let midx = slot.method_idx as usize;
            if midx + 1 > max_midx {
                max_midx = midx + 1;
            }
            if can_reuse_bodies {
                if let Some(p) = prev {
                    if let Some(prev_slot) = p.indexed_bodies.get(bi) {
                        if Arc::ptr_eq(prev_slot, slot) {
                            body_open_ns_direct.push(Arc::clone(&p.body_open_ns_direct[bi]));
                            body_child_functions.push(p.body_child_functions[bi].clone());
                            continue;
                        }
                        if prev_slot.method_idx != slot.method_idx {
                            dirty_methods.push(prev_slot.method_idx);
                        }
                    }
                }
            }
            dirty_methods.push(slot.method_idx);
            let (open_ns, child_fns) = scan_body_open_ns_and_closures(abc, slot);
            body_open_ns_direct.push(open_ns);
            body_child_functions.push(child_fns);
        }

        if let Some(p) = prev {
            if p.indexed_bodies.len() > nb {
                for removed in &p.indexed_bodies[nb..] {
                    dirty_methods.push(removed.method_idx);
                }
            }
        }

        let mut method_to_body = vec![u32::MAX; max_midx];
        for (bi, slot) in abc.bodies.iter().enumerate() {
            let m = slot.method_idx as usize;
            if method_to_body[m] == u32::MAX {
                method_to_body[m] = bi as u32;
            }
        }

        let changed = if can_reuse_bodies && prev.is_some() {
            Some(dirty_methods)
        } else {
            None
        };

        (
            Arc::new(Self {
                backing_ptr,
                cpool_base_ptr: pool_ptr,
                indexed_bodies: abc.bodies.clone(),
                method_to_body,
                body_open_ns_direct,
                body_child_functions,
            }),
            changed,
        )
    }
}

fn scan_body_open_ns_and_closures(
    abc: &AbcFileSnapshot,
    slot: &MethodBodySlot,
) -> (Arc<[u32]>, SmallVec<[u32; 2]>) {
    let mut visited_ns_sets: FxHashSet<u32> = FxHashSet::default();
    let mut open_ns: Vec<u32> = Vec::new();
    let mut child_fns: SmallVec<[u32; 2]> = SmallVec::new();

    let raw_code = slot.code_bytes(&abc.backing_bytes);
    let _ = scan_bytecode_multinames_and_closures(
        raw_code,
        |_, mn_idx| {
            harvest_open_ns_from_multiname(&abc.cpool, mn_idx, 0, &mut visited_ns_sets, &mut open_ns);
        },
        |child_midx| {
            if !child_fns.contains(&child_midx) {
                child_fns.push(child_midx);
            }
        },
    );

    for exc in &slot.exceptions {
        if exc.exc_type != 0 {
            harvest_open_ns_from_multiname(
                &abc.cpool,
                exc.exc_type,
                0,
                &mut visited_ns_sets,
                &mut open_ns,
            );
        }
    }
    for tr in &slot.traits {
        match tr.data {
            TraitData::Slot { type_name, .. } | TraitData::Const { type_name, .. }
                if type_name != 0 =>
            {
                harvest_open_ns_from_multiname(
                    &abc.cpool,
                    type_name,
                    0,
                    &mut visited_ns_sets,
                    &mut open_ns,
                );
            }
            _ => {}
        }
    }

    (open_ns.into(), child_fns)
}

fn harvest_open_ns_from_multiname(
    pool: &ConstantPool,
    mn_idx: u32,
    depth: usize,
    visited_ns_sets: &mut FxHashSet<u32>,
    out_open_ns: &mut Vec<u32>,
) {
    if mn_idx == 0 || depth > 8 {
        return;
    }
    let Some(mn) = pool.get_multiname(mn_idx).ok().flatten() else {
        return;
    };
    let ns_set_idx = match mn {
        MultinameInfo::Multiname { ns_set, .. }
        | MultinameInfo::MultinameA { ns_set, .. }
        | MultinameInfo::MultinameL { ns_set }
        | MultinameInfo::MultinameLA { ns_set } => *ns_set,
        MultinameInfo::TypeName { qname, params } => {
            harvest_open_ns_from_multiname(pool, *qname, depth + 1, visited_ns_sets, out_open_ns);
            for &p in params {
                harvest_open_ns_from_multiname(pool, p, depth + 1, visited_ns_sets, out_open_ns);
            }
            return;
        }
        _ => return,
    };

    if !visited_ns_sets.insert(ns_set_idx) {
        return;
    }
    let Some(set) = pool.get_ns_set(ns_set_idx).ok().flatten() else {
        return;
    };

    // Standard open NsSet invariant: contains root PackageNamespace("") and zero custom Namespaces.
    let mut has_root_pub = false;
    let mut has_custom = false;
    for &ns_id in set.as_slice() {
        if let Ok(Some(ns_info)) = pool.get_namespace(ns_id) {
            match ns_info.kind {
                NamespaceKind::Namespace | NamespaceKind::ExplicitNamespace => {
                    has_custom = true;
                    break;
                }
                NamespaceKind::PackageNamespace
                    if pool
                        .get_string(ns_info.name)
                        .ok()
                        .flatten()
                        .is_some_and(|s| s.is_empty()) =>
                {
                    has_root_pub = true;
                }
                _ => {}
            }
        }
    }

    if has_root_pub && !has_custom {
        for &ns_id in set.as_slice() {
            if let Ok(Some(ns_info)) = pool.get_namespace(ns_id) {
                if matches!(
                    ns_info.kind,
                    NamespaceKind::PackageNamespace
                        | NamespaceKind::PackageInternalNs
                        | NamespaceKind::ProtectedNamespace
                        | NamespaceKind::StaticProtectedNs
                ) && !out_open_ns.contains(&ns_id)
                {
                    out_open_ns.push(ns_id);
                }
            }
        }
    }
}

fn collect_method_open_ns_transitive(
    bodies: &BodyMapIndex,
    root_method_idx: u32,
    visited_methods: &mut FxHashSet<u32>,
    out_seen: &mut FxHashSet<u32>,
    out: &mut Vec<u32>,
) {
    let mut stack = vec![root_method_idx];
    // Preserve exact left-to-right encounter order using an explicit index cursor
    let mut head = 0usize;
    while head < stack.len() {
        let midx = stack[head];
        head += 1;
        if !visited_methods.insert(midx) {
            continue;
        }
        let raw_bi = bodies
            .method_to_body
            .get(midx as usize)
            .copied()
            .unwrap_or(u32::MAX);
        if raw_bi == u32::MAX {
            continue;
        }
        let bi = raw_bi as usize;
        if let Some(ns_slice) = bodies.body_open_ns_direct.get(bi) {
            for &ns_id in ns_slice.iter() {
                if out_seen.insert(ns_id) {
                    out.push(ns_id);
                }
            }
        }
        if let Some(children) = bodies.body_child_functions.get(bi) {
            for &child in children {
                if !visited_methods.contains(&child) {
                    stack.push(child);
                }
            }
        }
    }
}

fn compute_class_open_ns(layout: &ClassStructureLayout, bodies: &BodyMapIndex) -> Arc<[u32]> {
    let mut out = Vec::new();
    let mut out_seen = FxHashSet::default();
    let mut visited_methods = FxHashSet::default();
    for &midx in &layout.owned_methods {
        collect_method_open_ns_transitive(
            bodies,
            midx,
            &mut visited_methods,
            &mut out_seen,
            &mut out,
        );
    }
    out.into()
}

fn compute_all_class_open_ns(
    structure: &StructureOwnerIndex,
    bodies: &BodyMapIndex,
) -> Vec<Arc<[u32]>> {
    structure
        .class_layouts
        .iter()
        .map(|cl| compute_class_open_ns(cl, bodies))
        .collect()
}

impl StructureOwnerIndex {
    fn is_exact_for(&self, abc: &AbcFileSnapshot, pool_ptr: usize) -> bool {
        self.cpool_base_ptr == pool_ptr
            && self.abc_id_raw == abc.abc_id.0
            && self.indexed_methods_len == abc.methods.len()
            && self.indexed_instances.len() == abc.instances.len()
            && self.indexed_classes.len() == abc.classes.len()
            && self.indexed_scripts.len() == abc.scripts.len()
            && self
                .indexed_instances
                .iter()
                .zip(abc.instances.iter())
                .all(|(a, b)| Arc::ptr_eq(a, b))
            && self
                .indexed_classes
                .iter()
                .zip(abc.classes.iter())
                .all(|(a, b)| Arc::ptr_eq(a, b))
            && self
                .indexed_scripts
                .iter()
                .zip(abc.scripts.iter())
                .all(|(a, b)| Arc::ptr_eq(a, b))
    }

    #[inline]
    pub fn method_owner(&self, method_idx: u32) -> &MethodOwnerKind {
        self.method_owners
            .get(method_idx as usize)
            .unwrap_or(&MethodOwnerKind::Standalone)
    }

    fn build(abc: &AbcFileSnapshot, pool_ptr: usize, prev: Option<&Self>) -> Self {
        let abc_fallback_class = format!("abc_{}", abc.abc_id.0);
        let can_reuse_prev = prev.is_some_and(|p| {
            p.cpool_base_ptr == pool_ptr && p.abc_id_raw == abc.abc_id.0
        });

        // Pre-scan scripts once to locate `TraitData::Class { class_idx }` metadata and script symbols
        let num_classes = abc.instances.len();
        let mut class_script_locs: Vec<Option<(usize, usize)>> = vec![None; num_classes];
        let mut struct_package_uris = FxHashSet::default();
        let mut struct_package_defs = FxHashSet::default();

        for (sidx, sc) in abc.scripts.iter().enumerate() {
            for (tidx, tr) in sc.traits.iter().enumerate() {
                if let TraitData::Class { class_idx, .. } = tr.data {
                    let cidx = class_idx as usize;
                    if cidx < num_classes && class_script_locs[cidx].is_none() {
                        class_script_locs[cidx] = Some((sidx, tidx));
                    }
                }
                let (pkg, name, ns_idx) = extract_qname_parts(abc, tr.name);
                if !pkg.is_empty() && !name.is_empty() {
                    if let Ok(Some(ns_info)) = abc.cpool.get_namespace(ns_idx) {
                        if matches!(
                            ns_info.kind,
                            NamespaceKind::PackageNamespace | NamespaceKind::PackageInternalNs
                        ) {
                            struct_package_defs_insert(
                                &mut struct_package_uris,
                                &mut struct_package_defs,
                                pkg.as_str(),
                                name.as_str(),
                            );
                        }
                    }
                }
            }
        }

        // Reuse `default_hierarchy` if `abc.instances` pointers are completely unchanged!
        let instances_unchanged = can_reuse_prev
            && prev.is_some_and(|p| {
                p.indexed_instances.len() == abc.instances.len()
                    && p.indexed_instances
                        .iter()
                        .zip(abc.instances.iter())
                        .all(|(a, b)| Arc::ptr_eq(a, b))
            });
        let default_hierarchy = if instances_unchanged {
            Arc::clone(&prev.unwrap().default_hierarchy)
        } else {
            Arc::new(AbcClassHierarchy::from_abc(abc))
        };

        let mut class_layouts: Vec<Arc<ClassStructureLayout>> = Vec::with_capacity(num_classes);
        let mut declared_classes = FxHashSet::default();
        let mut qname_to_class_idx = FxHashMap::default();
        let mut short_name_to_classes: FxHashMap<AbcString, ShortNameClassCandidates> =
            FxHashMap::default();
        let mut abc_classes_map: FxHashMap<String, Vec<String>> = FxHashMap::default();

        for (cidx, inst) in abc.instances.iter().enumerate() {
            let cls_opt = abc.classes.get(cidx);
            let script_loc = class_script_locs[cidx];

            // Incremental per-class reuse when neither `instances[cidx]`, `classes[cidx]`, nor `script_loc` changed!
            let reused = if can_reuse_prev {
                prev.and_then(|p| {
                    let prev_inst = p.indexed_instances.get(cidx)?;
                    if !Arc::ptr_eq(prev_inst, inst) {
                        return None;
                    }
                    match (p.indexed_classes.get(cidx), cls_opt) {
                        (Some(pc), Some(cc)) if Arc::ptr_eq(pc, cc) => {}
                        (None, None) => {}
                        _ => return None,
                    }
                    let cl = p.class_layouts.get(cidx)?;
                    if cl.script_metadata_loc == script_loc {
                        Some(Arc::clone(cl))
                    } else {
                        None
                    }
                })
            } else {
                None
            };

            let layout = reused.unwrap_or_else(|| {
                Arc::new(build_single_class_layout(
                    abc,
                    cidx,
                    inst,
                    cls_opt.map(|c| c.as_ref()),
                    script_loc,
                    &abc_fallback_class,
                ))
            });

            declared_classes.insert(layout.class_id.clone());
            qname_to_class_idx.entry(layout.qname.clone()).or_insert(cidx);
            short_name_to_classes
                .entry(layout.class_name.clone())
                .or_default()
                .push((layout.ns_idx, inst.name, cidx));
            let pkg_s = layout.pkg_uri.as_str().to_owned();
            if !pkg_s.is_empty() {
                struct_package_uris.insert(pkg_s.clone());
                struct_package_defs.insert((pkg_s.clone(), layout.class_name.as_str().to_owned()));
            }
            abc_classes_map
                .entry(layout.class_name.as_str().to_owned())
                .or_default()
                .push(pkg_s);

            class_layouts.push(layout);
        }

        // Build dense `method_owners` array matching exact priority: instances -> classes -> scripts
        let mut max_m = abc.methods.len();
        let bump_max = |m: u32, cur: &mut usize| {
            let need = m as usize + 1;
            if need > *cur {
                *cur = need;
            }
        };
        for inst in &abc.instances {
            bump_max(inst.iinit, &mut max_m);
            for tr in &inst.traits {
                if let Some((m, _)) = extract_trait_method_and_kind(&tr.data) {
                    bump_max(m, &mut max_m);
                }
            }
        }
        for cls in &abc.classes {
            bump_max(cls.cinit, &mut max_m);
            for tr in &cls.traits {
                if let Some((m, _)) = extract_trait_method_and_kind(&tr.data) {
                    bump_max(m, &mut max_m);
                }
            }
        }
        for sc in &abc.scripts {
            bump_max(sc.init, &mut max_m);
            for tr in &sc.traits {
                if let Some((m, _)) = extract_trait_method_and_kind(&tr.data) {
                    bump_max(m, &mut max_m);
                }
            }
        }

        let mut method_owners = vec![MethodOwnerKind::Standalone; max_m];
        let mut set_owner_if_empty = |m: u32, kind: MethodOwnerKind| {
            let slot = &mut method_owners[m as usize];
            if matches!(slot, MethodOwnerKind::Standalone) {
                *slot = kind;
            }
        };

        for (cidx, inst) in abc.instances.iter().enumerate() {
            set_owner_if_empty(inst.iinit, MethodOwnerKind::InstanceCtor { class_idx: cidx });
            for (tidx, tr) in inst.traits.iter().enumerate() {
                if let Some((m, method_kind)) = extract_trait_method_and_kind(&tr.data) {
                    set_owner_if_empty(
                        m,
                        MethodOwnerKind::InstanceTrait {
                            class_idx: cidx,
                            trait_idx: tidx,
                            method_kind,
                            member_label: trait_member_label(abc, tr.name),
                        },
                    );
                }
            }
        }

        for (cidx, cls) in abc.classes.iter().enumerate() {
            if cidx >= num_classes {
                break;
            }
            set_owner_if_empty(cls.cinit, MethodOwnerKind::ClassCinit { class_idx: cidx });
            for (tidx, tr) in cls.traits.iter().enumerate() {
                if let Some((m, method_kind)) = extract_trait_method_and_kind(&tr.data) {
                    set_owner_if_empty(
                        m,
                        MethodOwnerKind::ClassTrait {
                            class_idx: cidx,
                            trait_idx: tidx,
                            method_kind,
                            member_label: trait_member_label(abc, tr.name),
                        },
                    );
                }
            }
        }

        for (sidx, sc) in abc.scripts.iter().enumerate() {
            set_owner_if_empty(sc.init, MethodOwnerKind::ScriptInit { script_idx: sidx });
            for (tidx, tr) in sc.traits.iter().enumerate() {
                if let Some((m, method_kind)) = extract_trait_method_and_kind(&tr.data) {
                    set_owner_if_empty(
                        m,
                        MethodOwnerKind::ScriptTrait {
                            script_idx: sidx,
                            trait_idx: tidx,
                            method_kind,
                            member_label: trait_member_label(abc, tr.name),
                        },
                    );
                }
            }
        }

        Self {
            cpool_base_ptr: pool_ptr,
            abc_id_raw: abc.abc_id.0,
            abc_fallback_class,
            indexed_methods_len: abc.methods.len(),
            indexed_instances: abc.instances.clone(),
            indexed_classes: abc.classes.clone(),
            indexed_scripts: abc.scripts.clone(),
            method_owners,
            class_layouts,
            declared_classes,
            qname_to_class_idx,
            short_name_to_classes,
            abc_classes: Arc::new(abc_classes_map),
            struct_package_uris,
            struct_package_defs,
            default_hierarchy,
        }
    }
}

#[inline]
fn struct_package_defs_insert(
    uris: &mut FxHashSet<String>,
    defs: &mut FxHashSet<(String, String)>,
    pkg: &str,
    sym: &str,
) {
    uris.insert(pkg.to_owned());
    defs.insert((pkg.to_owned(), sym.to_owned()));
}

fn build_single_class_layout(
    abc: &AbcFileSnapshot,
    class_idx: usize,
    inst: &InstanceInfo,
    cls: Option<&ClassInfo>,
    script_metadata_loc: Option<(usize, usize)>,
    abc_fallback_class: &str,
) -> ClassStructureLayout {
    let (pkg_uri, class_name, ns_idx) = extract_qname_parts(abc, inst.name);
    let qname = if pkg_uri.is_empty() {
        class_name.as_str().to_owned()
    } else {
        format!("{}.{}", pkg_uri.as_str(), class_name.as_str())
    };
    let is_interface = inst.flags.contains(InstanceFlags::CLASS_INTERFACE);
    let ns_kind = abc
        .cpool
        .get_namespace(ns_idx)
        .ok()
        .flatten()
        .map(|n| n.kind);
    let is_private_class = matches!(ns_kind, Some(NamespaceKind::PrivateNs));

    let class_id = resolve_multiname_to_class_id(abc, inst.name)
        .unwrap_or_else(|| ResolvedClassId::new("", format!("anon_class_{}", inst.iinit)));
    let uri_class_name: Arc<str> =
        sanitize_uri_class(&class_id.to_string(), abc_fallback_class).into();

    let mut primary_private_ns: Option<u32> = None;
    let mut static_protected_ns: Option<u32> = None;
    let mut interface_ns: Option<u32> = None;
    let mut name_to_ns: FxHashMap<AbcString, SmallVec<[u32; 2]>> = FxHashMap::default();
    let mut instance_member_names = FxHashSet::default();
    let mut class_member_names = FxHashSet::default();
    let mut inst_slot_names = FxHashMap::default();
    let mut cls_slot_names = FxHashMap::default();
    let mut member_traits: FxHashMap<AbcString, Vec<MemberTraitEntry>> = FxHashMap::default();

    let cls_traits_slice: &[TraitInfo] = cls.map_or(&[], |c| c.traits.as_slice());
    let mut owned_methods = Vec::with_capacity(2 + inst.traits.len() + cls_traits_slice.len());
    owned_methods.push(inst.iinit);
    if let Some(c) = cls {
        owned_methods.push(c.cinit);
    }

    for (traits, is_static) in [(inst.traits.as_slice(), false), (cls_traits_slice, true)] {
        for tr in traits {
            let (_, lname, tr_ns_idx) = extract_qname_parts(abc, tr.name);
            if tr_ns_idx != 0 {
                if let Ok(Some(ns)) = abc.cpool.get_namespace(tr_ns_idx) {
                    if ns.kind == NamespaceKind::PrivateNs && primary_private_ns.is_none() {
                        primary_private_ns = Some(tr_ns_idx);
                    }
                    if ns.kind == NamespaceKind::StaticProtectedNs && static_protected_ns.is_none()
                    {
                        static_protected_ns = Some(tr_ns_idx);
                    }
                    if is_interface
                        && ns.kind == NamespaceKind::Namespace
                        && interface_ns.is_none()
                    {
                        interface_ns = Some(tr_ns_idx);
                    }
                }
            }

            let ns_vec = name_to_ns.entry(lname.clone()).or_default();
            if !ns_vec.contains(&tr_ns_idx) {
                ns_vec.push(tr_ns_idx);
            }

            if is_static {
                class_member_names.insert(lname.clone());
            } else {
                instance_member_names.insert(lname.clone());
            }

            match tr.data {
                TraitData::Slot { slot_id, .. }
                | TraitData::Const { slot_id, .. }
                | TraitData::Class { slot_id, .. }
                | TraitData::Function { slot_id, .. }
                    if slot_id != 0 =>
                {
                    if is_static {
                        cls_slot_names.entry(slot_id).or_insert_with(|| lname.clone());
                    } else {
                        inst_slot_names
                            .entry(slot_id)
                            .or_insert_with(|| lname.clone());
                    }
                }
                _ => {}
            }

            if let Some((m, _)) = extract_trait_method_and_kind(&tr.data) {
                owned_methods.push(m);
            }

            let is_const = matches!(tr.data, TraitData::Const { .. });
            let entry = MemberTraitEntry {
                ns_idx: tr_ns_idx,
                is_static,
                is_const,
            };
            let bucket = member_traits.entry(lname).or_default();
            if !bucket.contains(&entry) {
                bucket.push(entry);
            }
        }
    }

    let mut colliding_member_names = FxHashSet::default();
    for (lname, nss) in name_to_ns {
        if nss.len() > 1 {
            colliding_member_names.insert(lname);
        }
    }

    ClassStructureLayout {
        class_idx,
        class_id,
        uri_class_name,
        pkg_uri,
        class_name,
        qname,
        ns_idx,
        is_interface,
        is_private_class,
        primary_private_ns,
        protected_ns: inst.protected_ns,
        static_protected_ns,
        interface_ns,
        colliding_member_names: Arc::new(colliding_member_names),
        instance_member_names: Arc::new(instance_member_names),
        class_member_names: Arc::new(class_member_names),
        inst_slot_names: Arc::new(inst_slot_names),
        cls_slot_names: Arc::new(cls_slot_names),
        member_traits: Arc::new(member_traits),
        owned_methods,
        script_metadata_loc,
    }
}

#[inline]
fn extract_trait_method_and_kind(data: &TraitData) -> Option<(u32, MethodKind)> {
    match *data {
        TraitData::Method { method, .. } => Some((method, MethodKind::Normal)),
        TraitData::Getter { method, .. } => Some((method, MethodKind::Getter)),
        TraitData::Setter { method, .. } => Some((method, MethodKind::Setter)),
        TraitData::Function { function, .. } => Some((function, MethodKind::Normal)),
        _ => None,
    }
}

fn sanitize_uri_class(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .replace("::", ".")
        .chars()
        .map(|c| {
            if c == '#' || c.is_control() || c.is_whitespace() {
                '_'
            } else {
                c
            }
        })
        .collect();
    if cleaned.is_empty() {
        fallback.to_owned()
    } else {
        cleaned
    }
}

fn trait_member_label(abc: &AbcFileSnapshot, mn_idx: u32) -> Arc<str> {
    if let Some(cid) = resolve_multiname_to_class_id(abc, mn_idx) {
        let s: String = cid
            .name
            .chars()
            .map(|c| if c.is_control() || c.is_whitespace() { '_' } else { c })
            .collect();
        if !s.is_empty() {
            return s.into();
        }
    }
    format!("mn_{mn_idx}").into()
}

impl PoolSymbolIndex {
    /// Builds or incrementally extends `[indexed_len + 1 ..= current_len]` without rescanning
    /// baseline pool entries, avoiding `FxHashSet` / `Vec` clones whenever appended items add no new
    /// package URIs, package QNames, or multinames.
    fn build_or_extend(abc: &AbcFileSnapshot, pool_ptr: usize, prev: Option<&Self>) -> Self {
        let pool = &abc.cpool;
        let cur_ns_len = pool.namespace_len();
        let cur_mn_len = pool.multiname_len();
        let abc_id_raw = abc.abc_id.0;

        if let Some(p) = prev {
            if p.cpool_base_ptr == pool_ptr
                && p.abc_id_raw == abc_id_raw
                && cur_ns_len >= p.indexed_ns_len
                && cur_mn_len >= p.indexed_multiname_len
            {
                let mut new_uris: Vec<String> = Vec::new();
                for (_, ns) in pool.iter_namespaces_from(p.indexed_ns_len + 1) {
                    if matches!(
                        ns.kind,
                        NamespaceKind::PackageNamespace | NamespaceKind::PackageInternalNs
                    ) {
                        if let Ok(Some(uri)) = pool.get_string(ns.name) {
                            let s = uri.as_str();
                            if !s.is_empty() && !p.pool_package_uris.contains(s) {
                                new_uris.push(s.to_owned());
                            }
                        }
                    }
                }

                let mut new_defs: Vec<(String, String)> = Vec::new();
                for (_, mn) in pool.iter_multinames_from(p.indexed_multiname_len + 1) {
                    if let MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } =
                        mn
                    {
                        if let (Ok(Some(ns_info)), Ok(Some(sym))) =
                            (pool.get_namespace(*ns), pool.get_string(*name))
                        {
                            if matches!(
                                ns_info.kind,
                                NamespaceKind::PackageNamespace | NamespaceKind::PackageInternalNs
                            ) {
                                if let Ok(Some(uri)) = pool.get_string(ns_info.name) {
                                    if !uri.is_empty() && !sym.is_empty() {
                                        let pair =
                                            (uri.as_str().to_owned(), sym.as_str().to_owned());
                                        if !p.pool_package_defs.contains(&pair) {
                                            new_defs.push(pair);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let (multiname_class_ids, multiname_verifier_types) =
                    if cur_mn_len == p.indexed_multiname_len {
                        (
                            Arc::clone(&p.multiname_class_ids),
                            Arc::clone(&p.multiname_verifier_types),
                        )
                    } else {
                        let mut cids = (*p.multiname_class_ids).clone();
                        let mut vtys = (*p.multiname_verifier_types).clone();
                        cids.reserve((cur_mn_len - p.indexed_multiname_len) as usize);
                        vtys.reserve((cur_mn_len - p.indexed_multiname_len) as usize);
                        for mn_idx in (p.indexed_multiname_len + 1)..=cur_mn_len {
                            cids.push(resolve_multiname_to_class_id(abc, mn_idx));
                            vtys.push(crate::verify::resolve_type_multiname(abc, mn_idx));
                        }
                        (Arc::new(cids), Arc::new(vtys))
                    };

                let pool_package_uris = if new_uris.is_empty() {
                    Arc::clone(&p.pool_package_uris)
                } else {
                    let mut set = (*p.pool_package_uris).clone();
                    set.extend(new_uris);
                    Arc::new(set)
                };

                let pool_package_defs = if new_defs.is_empty() {
                    Arc::clone(&p.pool_package_defs)
                } else {
                    let mut set = (*p.pool_package_defs).clone();
                    set.extend(new_defs);
                    Arc::new(set)
                };

                return Self {
                    cpool_base_ptr: pool_ptr,
                    abc_id_raw,
                    indexed_ns_len: cur_ns_len,
                    indexed_multiname_len: cur_mn_len,
                    builtin_package_uris: Arc::clone(&p.builtin_package_uris),
                    pool_package_uris,
                    pool_package_defs,
                    multiname_class_ids,
                    multiname_verifier_types,
                };
            }
        }

        // Full initial build over baseline pool
        let mut builtin_package_uris =
            FxHashSet::with_capacity_and_hasher(BUILTIN_PACKAGE_URIS.len(), Default::default());
        let mut pool_package_uris = FxHashSet::default();
        for &b in BUILTIN_PACKAGE_URIS {
            builtin_package_uris.insert(b.to_owned());
            pool_package_uris.insert(b.to_owned());
        }

        for ns in pool.iter_namespaces() {
            if matches!(
                ns.kind,
                NamespaceKind::PackageNamespace | NamespaceKind::PackageInternalNs
            ) {
                if let Ok(Some(uri)) = pool.get_string(ns.name) {
                    if !uri.is_empty() {
                        pool_package_uris.insert(uri.as_str().to_owned());
                    }
                }
            }
        }

        let empty_arc: Arc<str> = Arc::from("");
        let star_arc: Arc<str> = Arc::from("*");
        let mut str_arcs: FxHashMap<u32, Arc<str>> = FxHashMap::default();
        str_arcs.insert(0, Arc::clone(&empty_arc));
        let mut intern_str_idx = |sidx: u32, fallback_empty: bool| -> Arc<str> {
            if sidx == 0 {
                return if fallback_empty {
                    Arc::clone(&empty_arc)
                } else {
                    Arc::clone(&star_arc)
                };
            }
            if let Some(existing) = str_arcs.get(&sidx) {
                return Arc::clone(existing);
            }
            if let Ok(Some(s)) = pool.get_string(sidx) {
                let arc: Arc<str> = if s.is_empty() {
                    Arc::clone(&empty_arc)
                } else {
                    Arc::from(s.as_str())
                };
                str_arcs.insert(sidx, Arc::clone(&arc));
                arc
            } else if fallback_empty {
                Arc::clone(&empty_arc)
            } else {
                Arc::clone(&star_arc)
            }
        };

        let mut pool_package_defs = FxHashSet::default();
        let cap = cur_mn_len as usize + 1;
        let mut class_ids: Vec<Option<ResolvedClassId>> = Vec::with_capacity(cap);
        let mut vtypes: Vec<VerifierType> = Vec::with_capacity(cap);
        class_ids.push(None);
        vtypes.push(VerifierType::Any);

        for (mn_idx, mn) in pool.iter_multinames_from(1) {
            let cid = match mn {
                MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
                    let name_arc = intern_str_idx(*name, false);
                    if *ns == 0 {
                        Some(ResolvedClassId {
                            ns_uri: Arc::clone(&empty_arc),
                            name: name_arc,
                            private_discriminator: None,
                        })
                    } else if let Ok(Some(ns_info)) = pool.get_namespace(*ns) {
                        let uri_arc = intern_str_idx(ns_info.name, true);
                        if matches!(
                            ns_info.kind,
                            NamespaceKind::PackageNamespace | NamespaceKind::PackageInternalNs
                        ) && !uri_arc.is_empty()
                            && *name != 0
                            && !name_arc.is_empty()
                        {
                            pool_package_defs
                                .insert((uri_arc.as_ref().to_owned(), name_arc.as_ref().to_owned()));
                        }
                        let private_discriminator = if ns_info.kind == NamespaceKind::PrivateNs {
                            Some((abc.abc_id, *ns))
                        } else {
                            None
                        };
                        Some(ResolvedClassId {
                            ns_uri: uri_arc,
                            name: name_arc,
                            private_discriminator,
                        })
                    } else {
                        None
                    }
                }
                MultinameInfo::Multiname { name, ns_set }
                | MultinameInfo::MultinameA { name, ns_set } => {
                    let name_arc = intern_str_idx(*name, false);
                    if let Ok(Some(set)) = pool.get_ns_set(*ns_set) {
                        let is_builtin_root_name = matches!(
                            name_arc.as_ref(),
                            "*" | "Object"
                                | "void"
                                | "int"
                                | "uint"
                                | "Number"
                                | "Boolean"
                                | "String"
                                | "Function"
                                | "Array"
                        );
                        let has_root_public = set.as_slice().iter().any(|&ns_idx| {
                            ns_idx == 0
                                || pool.get_namespace(ns_idx).ok().flatten().is_some_and(|ni| {
                                    ni.kind == NamespaceKind::PackageNamespace
                                        && pool
                                            .get_string(ni.name)
                                            .ok()
                                            .flatten()
                                            .map_or(true, |u| u.is_empty())
                                })
                        });
                        if is_builtin_root_name && has_root_public {
                            Some(ResolvedClassId {
                                ns_uri: Arc::clone(&empty_arc),
                                name: name_arc,
                                private_discriminator: None,
                            })
                        } else {
                            let first_ns = set.as_slice().first().copied().unwrap_or(0);
                            if first_ns == 0 {
                                Some(ResolvedClassId {
                                    ns_uri: Arc::clone(&empty_arc),
                                    name: name_arc,
                                    private_discriminator: None,
                                })
                            } else if let Ok(Some(ns_info)) = pool.get_namespace(first_ns) {
                                let uri_arc = intern_str_idx(ns_info.name, true);
                                Some(ResolvedClassId {
                                    ns_uri: uri_arc,
                                    name: name_arc,
                                    private_discriminator: None,
                                })
                            } else {
                                None
                            }
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let vty = if matches!(mn, MultinameInfo::TypeName { .. }) {
                crate::verify::resolve_type_multiname(abc, mn_idx)
            } else if let Some(ref c) = cid {
                if c.private_discriminator.is_none() && c.ns_uri.is_empty() {
                    match c.name.as_ref() {
                        "*" => VerifierType::Any,
                        "Object" => VerifierType::Object,
                        "void" => VerifierType::Void,
                        "int" => VerifierType::Int,
                        "uint" => VerifierType::Uint,
                        "Number" => VerifierType::Number,
                        "Boolean" => VerifierType::Boolean,
                        "String" => VerifierType::String,
                        "Function" => VerifierType::Function,
                        "Array" => VerifierType::Instance(ResolvedClassId::array()),
                        _ => VerifierType::Instance(c.clone()),
                    }
                } else {
                    VerifierType::Instance(c.clone())
                }
            } else {
                VerifierType::Any
            };

            class_ids.push(cid);
            vtypes.push(vty);
        }

        Self {
            cpool_base_ptr: pool_ptr,
            abc_id_raw,
            indexed_ns_len: cur_ns_len,
            indexed_multiname_len: cur_mn_len,
            builtin_package_uris: Arc::new(builtin_package_uris),
            pool_package_uris: Arc::new(pool_package_uris),
            pool_package_defs: Arc::new(pool_package_defs),
            multiname_class_ids: Arc::new(class_ids),
            multiname_verifier_types: Arc::new(vtypes),
        }
    }
}

// Compile-time static proof that `AbcIndexCache`, `AbcSemanticIndex`, and `AbcFileSnapshot`
// remain strictly `Send + Sync`.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AbcIndexCache>();
    assert_send_sync::<AbcSemanticIndex>();
    assert_send_sync::<AbcFileSnapshot>();
};
