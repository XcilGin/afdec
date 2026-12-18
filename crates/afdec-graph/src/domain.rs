//! Multi-SWF AVM2 `ApplicationDomainIndex` implementing `afdec_avm2::ClassHierarchyProvider`
//! (`docs/spec/02` §5.1.3).

use afdec_avm2::verify::{
    resolve_multiname_candidates, resolve_multiname_to_class_id, resolve_type_multiname,
};
use afdec_avm2::{
    AbcClassHierarchy, AbcFileSnapshot, BuiltinCatalog, ClassHierarchyProvider, ExternalMemberKind,
    ExternalMemberSig, InstanceFlags, MethodFlags, NamespaceKind, ResolvedClassId,
    ResolvedPropertyLookup, TraitAttr, TraitData, VerifierType,
};
use afdec_core::{AbcId, ClassIdx, MethodId, MovieId};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::sync::Arc;

const MAX_DOMAIN_TRAVERSAL_DEPTH: usize = 64;

/// Classification of a class/instance member indexed in [`ApplicationDomainIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DomainMemberKind {
    Slot,
    Const,
    Method,
    Getter,
    Setter,
}

/// Signature metadata for a single class trait across any SWF in the workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainMemberSig {
    pub name: String,
    pub ns_uri: String,
    pub ns_kind: NamespaceKind,
    pub ns_idx: u32,
    pub kind: DomainMemberKind,
    pub is_static: bool,
    pub is_final: bool,
    pub value_or_return_type: VerifierType,
    pub param_types: Vec<VerifierType>,
    pub min_args: u32,
    pub has_rest: bool,
    pub method_id: Option<MethodId>,
    pub slot_id: u32,
}

impl DomainMemberSig {
    /// Converts this workspace trait signature into an [`ExternalMemberSig`] for compiler/verifier queries.
    pub fn to_external_sig(&self) -> ExternalMemberSig {
        let kind = match self.kind {
            DomainMemberKind::Slot => ExternalMemberKind::Slot,
            DomainMemberKind::Const => ExternalMemberKind::Const,
            DomainMemberKind::Method => ExternalMemberKind::Method,
            DomainMemberKind::Getter => ExternalMemberKind::Getter,
            DomainMemberKind::Setter => ExternalMemberKind::Setter,
        };
        ExternalMemberSig {
            name: Arc::from(self.name.as_str()),
            ns_uri: Arc::from(self.ns_uri.as_str()),
            ns_kind: self.ns_kind,
            kind,
            is_static: self.is_static,
            is_final: self.is_final,
            value_or_return_type: self.value_or_return_type.clone(),
            param_types: self.param_types.iter().cloned().collect(),
            min_args: self.min_args,
            has_rest: self.has_rest,
        }
    }
}

/// Complete indexed AVM2 class or interface definition inside [`ApplicationDomainIndex`].
#[derive(Debug, Clone)]
pub struct DomainClassEntry {
    pub class_id: ResolvedClassId,
    pub qname: String,
    pub movie_id: MovieId,
    pub abc_id: AbcId,
    pub class_idx: ClassIdx,
    pub is_interface: bool,
    pub is_final: bool,
    pub is_dynamic: bool,
    pub superclass: Option<ResolvedClassId>,
    pub interfaces: Vec<ResolvedClassId>,
    pub iinit: MethodId,
    pub cinit: MethodId,
    pub ctor_min_args: u32,
    pub ctor_max_args: u32,
    pub ctor_has_rest: bool,
    pub instance_members: FxHashMap<String, Vec<DomainMemberSig>>,
    pub static_members: FxHashMap<String, Vec<DomainMemberSig>>,
}

/// Summary of semantic changes produced by a local single-class or single-ABC update on
/// [`ApplicationDomainIndex`], driving minimal downstream `XrefGraph` invalidation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DomainUpdateDelta {
    /// Dotted QNames of classes/interfaces that were added, removed, or changed their inheritance
    /// hierarchy (`superclass`, `interfaces`, `is_interface`, `is_final`, `is_dynamic`), including
    /// transitively derived subclasses when inheritance changed.
    pub affected_class_qnames: Vec<String>,
    /// Unqualified trait/member names whose signature, return/value type, `MethodId`, or existence
    /// changed (including inherited members exposed or hidden when a class changed its superclass).
    pub affected_member_names: Vec<String>,
}

#[derive(Debug, Clone)]
struct ExtractedClassRecord {
    entry: DomainClassEntry,
    super_cands: Vec<ResolvedClassId>,
    iface_cands: Vec<Vec<ResolvedClassId>>,
}

#[derive(Debug, Clone)]
struct AbcDomainRecord {
    movie_id: MovieId,
    abc_id: AbcId,
    classes: Vec<ExtractedClassRecord>,
    script_functions: Vec<(String, String, ExternalMemberSig)>,
    script_slots: Vec<(String, String, VerifierType)>,
}

/// Cross-SWF AVM2 ApplicationDomain class hierarchy and member signature index.
///
/// Implements [`ClassHierarchyProvider`] (`Send + Sync`) so `afdec-avm2` static verification and
/// incremental compilation resolve parent/child SWF inheritance, interfaces, and Flash Player
/// core built-in root `ApplicationDomain` APIs seamlessly in $O(1)$ without mutating user-only
/// `classes_by_id` tables.
#[derive(Debug, Clone)]
pub struct ApplicationDomainIndex {
    hierarchy: AbcClassHierarchy,
    classes_by_id: FxHashMap<ResolvedClassId, DomainClassEntry>,
    classes_by_qname: FxHashMap<String, Vec<ResolvedClassId>>,
    movie_classes: FxHashMap<MovieId, Vec<ResolvedClassId>>,
    pending_links: FxHashMap<ResolvedClassId, (Vec<ResolvedClassId>, Vec<Vec<ResolvedClassId>>)>,
    /// Pre-indexed `short_name -> [pkg_uri]` for $O(1)$ compiler import resolution.
    short_name_to_packages: FxHashMap<String, SmallVec<[Arc<str>; 2]>>,
    /// Pre-indexed non-empty package URIs declared across mounted movies.
    package_uris: FxHashSet<String>,
    /// Pre-indexed package-level script functions `(pkg_uri, name) -> ExternalMemberSig`.
    script_functions: FxHashMap<(String, String), ExternalMemberSig>,
    /// Pre-indexed package-level script slots/consts `(pkg_uri, name) -> VerifierType`.
    script_slots: FxHashMap<(String, String), VerifierType>,
    /// Lightweight per-ABC extracted domain records in load order, enabling $O(\text{1 class})$
    /// fast-path updates and exact cross-SWF shadowing replay without re-reading untouched ABCs.
    abc_records: Vec<AbcDomainRecord>,
    /// Tracks how many `(MovieId, AbcId, ClassIdx)` definitions share a `ResolvedClassId`.
    class_def_counts: FxHashMap<ResolvedClassId, usize>,
}

impl Default for ApplicationDomainIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl ApplicationDomainIndex {
    /// Creates an empty index pre-seeded with Flash Player / AVM2 built-in hierarchies.
    pub fn new() -> Self {
        Self {
            hierarchy: AbcClassHierarchy::with_builtins(),
            classes_by_id: FxHashMap::default(),
            classes_by_qname: FxHashMap::default(),
            movie_classes: FxHashMap::default(),
            pending_links: FxHashMap::default(),
            short_name_to_packages: FxHashMap::default(),
            package_uris: FxHashSet::default(),
            script_functions: FxHashMap::default(),
            script_slots: FxHashMap::default(),
            abc_records: Vec::new(),
            class_def_counts: FxHashMap::default(),
        }
    }

    /// Indexes all classes and interfaces from `abcs` belonging to `movie_id` and relinks
    /// any cross-SWF multi-namespace `Multiname` superclasses/interfaces across load order.
    pub fn add_movie_abcs(&mut self, movie_id: MovieId, abcs: &[AbcFileSnapshot]) {
        for abc in abcs {
            let rec = extract_abc_domain_record(movie_id, abc);
            self.apply_abc_record(&rec);
            self.abc_records.push(rec);
        }
        self.relink_cross_swf_candidates();
    }

    fn apply_abc_record(&mut self, rec: &AbcDomainRecord) {
        let local_defined: FxHashSet<ResolvedClassId> =
            rec.classes.iter().map(|c| c.entry.class_id.clone()).collect();

        for crec in &rec.classes {
            let class_id = &crec.entry.class_id;
            let pick_known = |cands: &[ResolvedClassId], h: &AbcClassHierarchy| -> Option<ResolvedClassId> {
                for c in cands {
                    if local_defined.contains(c)
                        || h.superclass_of(c).is_some()
                        || h.is_interface(c)
                        || c.is_object()
                    {
                        return Some(c.clone());
                    }
                }
                cands.first().cloned()
            };

            let ifaces: Vec<ResolvedClassId> = crec
                .iface_cands
                .iter()
                .filter_map(|c| pick_known(c, &self.hierarchy))
                .collect();
            if crec.entry.is_interface {
                self.hierarchy
                    .register_interface(class_id.clone(), ifaces.clone());
            } else {
                let sup = if !crec.super_cands.is_empty() {
                    pick_known(&crec.super_cands, &self.hierarchy)
                        .unwrap_or_else(|| ResolvedClassId::new("", "Object"))
                } else {
                    crec.entry
                        .superclass
                        .clone()
                        .unwrap_or_else(|| ResolvedClassId::new("", "Object"))
                };
                self.hierarchy
                    .register_class(class_id.clone(), sup.clone(), ifaces.clone());
            }

            if crec.super_cands.len() > 1 || crec.iface_cands.iter().any(|c| c.len() > 1) {
                self.pending_links.insert(
                    class_id.clone(),
                    (crec.super_cands.clone(), crec.iface_cands.clone()),
                );
            } else {
                self.pending_links.remove(class_id);
            }

            if class_id.private_discriminator.is_none() {
                if !class_id.ns_uri.is_empty() {
                    self.package_uris.insert(class_id.ns_uri.as_ref().to_owned());
                }
                let pkgs = self
                    .short_name_to_packages
                    .entry(class_id.name.as_ref().to_owned())
                    .or_default();
                if !pkgs.iter().any(|p| p.as_ref() == class_id.ns_uri.as_ref()) {
                    pkgs.push(class_id.ns_uri.clone());
                }
            }

            let mut entry = crec.entry.clone();
            if !entry.is_interface {
                entry.superclass = self.hierarchy.superclass_of(class_id);
            }
            entry.interfaces = self.hierarchy.interfaces_of(class_id).to_vec();

            *self.class_def_counts.entry(class_id.clone()).or_insert(0) += 1;
            self.classes_by_id.insert(class_id.clone(), entry);
            let bucket = self.classes_by_qname.entry(crec.entry.qname.clone()).or_default();
            if !bucket.contains(class_id) {
                bucket.push(class_id.clone());
            }
            self.movie_classes
                .entry(rec.movie_id)
                .or_default()
                .push(class_id.clone());
        }

        for (pkg, name, sig) in &rec.script_functions {
            if !pkg.is_empty() {
                self.package_uris.insert(pkg.clone());
            }
            let pkgs = self.short_name_to_packages.entry(name.clone()).or_default();
            if !pkgs.iter().any(|p| p.as_ref() == pkg.as_str()) {
                pkgs.push(Arc::from(pkg.as_str()));
            }
            self.script_functions
                .insert((pkg.clone(), name.clone()), sig.clone());
        }

        for (pkg, name, ty) in &rec.script_slots {
            if !pkg.is_empty() {
                self.package_uris.insert(pkg.clone());
            }
            let pkgs = self.short_name_to_packages.entry(name.clone()).or_default();
            if !pkgs.iter().any(|p| p.as_ref() == pkg.as_str()) {
                pkgs.push(Arc::from(pkg.as_str()));
            }
            self.script_slots
                .insert((pkg.clone(), name.clone()), ty.clone());
        }
    }

    fn replay_from_abc_records(&mut self) {
        let records = std::mem::take(&mut self.abc_records);
        *self = Self::new();
        for rec in &records {
            self.apply_abc_record(rec);
        }
        self.abc_records = records;
        self.relink_cross_swf_candidates();
    }

    /// Surgically updates a single modified class `class_idx` in `(movie_id, abc)` in
    /// $O(\text{traits of 1 class})$, avoiding scanning untouched classes or untouched SWFs,
    /// while producing a state strictly equivalent to [`Self::rebuild_all`].
    pub fn update_single_class(
        &mut self,
        movie_id: MovieId,
        abc: &AbcFileSnapshot,
        class_idx: usize,
    ) -> DomainUpdateDelta {
        let Some(new_crec) = extract_single_class_record(movie_id, abc, class_idx) else {
            return self.update_movie_abc(movie_id, abc, None);
        };
        let Some(abc_pos) = self
            .abc_records
            .iter()
            .position(|r| r.movie_id == movie_id && r.abc_id == abc.abc_id)
        else {
            return self.update_movie_abc(movie_id, abc, None);
        };
        let target_cidx = ClassIdx(class_idx as u32);
        let Some(cls_pos) = self.abc_records[abc_pos]
            .classes
            .iter()
            .position(|c| c.entry.class_idx == target_cidx)
        else {
            return self.update_movie_abc(movie_id, abc, None);
        };

        let old_crec = self.abc_records[abc_pos].classes[cls_pos].clone();
        let cid = new_crec.entry.class_id.clone();

        // If the class identity changed or collides across multiple definitions, delegate to ABC update.
        if old_crec.entry.class_id != cid
            || self.class_def_counts.get(&cid).copied().unwrap_or(0) != 1
        {
            return self.update_movie_abc(movie_id, abc, None);
        }

        let old_settled = self
            .classes_by_id
            .get(&cid)
            .cloned()
            .unwrap_or_else(|| old_crec.entry.clone());

        let mut affected_members: FxHashSet<String> = FxHashSet::default();
        collect_member_diffs(
            &old_settled.instance_members,
            &new_crec.entry.instance_members,
            &mut affected_members,
        );
        collect_member_diffs(
            &old_settled.static_members,
            &new_crec.entry.static_members,
            &mut affected_members,
        );

        let raw_hierarchy_changed = old_crec.super_cands != new_crec.super_cands
            || old_crec.iface_cands != new_crec.iface_cands
            || old_settled.is_interface != new_crec.entry.is_interface
            || old_settled.is_final != new_crec.entry.is_final
            || old_settled.is_dynamic != new_crec.entry.is_dynamic;

        let pre_cone = if raw_hierarchy_changed {
            self.derived_class_cone(std::slice::from_ref(&old_settled.qname))
        } else {
            Vec::new()
        };
        if raw_hierarchy_changed {
            // Capture inherited member names along the old hierarchy before mutating it.
            self.collect_ancestor_member_names(&cid, &mut affected_members);
        }

        self.abc_records[abc_pos].classes[cls_pos] = new_crec.clone();

        if !raw_hierarchy_changed {
            // Ultra-fast $O(\text{traits of 1 class})$ path: inheritance & flags unchanged!
            let mut updated_entry = new_crec.entry;
            updated_entry.superclass = old_settled.superclass;
            updated_entry.interfaces = old_settled.interfaces;
            self.classes_by_id.insert(cid, updated_entry);

            let mut members_vec: Vec<String> = affected_members.into_iter().collect();
            members_vec.sort();
            return DomainUpdateDelta {
                affected_class_qnames: if old_settled.ctor_min_args != self.abc_records[abc_pos].classes[cls_pos].entry.ctor_min_args
                    || old_settled.ctor_max_args != self.abc_records[abc_pos].classes[cls_pos].entry.ctor_max_args
                    || old_settled.ctor_has_rest != self.abc_records[abc_pos].classes[cls_pos].entry.ctor_has_rest
                {
                    vec![old_settled.qname]
                } else {
                    Vec::new()
                },
                affected_member_names: members_vec,
            };
        }

        // Hierarchy or class modifier flags changed on this single class: update hierarchy locally.
        self.hierarchy.unregister_class(&cid);
        let pick_known = |cands: &[ResolvedClassId],
                          known: &FxHashMap<ResolvedClassId, DomainClassEntry>,
                          h: &AbcClassHierarchy|
         -> Option<ResolvedClassId> {
            for c in cands {
                if known.contains_key(c)
                    || h.superclass_of(c).is_some()
                    || h.is_interface(c)
                    || c.is_object()
                {
                    return Some(c.clone());
                }
            }
            cands.first().cloned()
        };
        let resolved_ifaces: Vec<ResolvedClassId> = new_crec
            .iface_cands
            .iter()
            .filter_map(|c| pick_known(c, &self.classes_by_id, &self.hierarchy))
            .collect();
        let resolved_sup = if new_crec.entry.is_interface {
            None
        } else if !new_crec.super_cands.is_empty() {
            Some(
                pick_known(&new_crec.super_cands, &self.classes_by_id, &self.hierarchy)
                    .unwrap_or_else(|| ResolvedClassId::new("", "Object")),
            )
        } else {
            Some(ResolvedClassId::new("", "Object"))
        };

        if new_crec.entry.is_interface {
            self.hierarchy
                .register_interface(cid.clone(), resolved_ifaces.clone());
        } else if let Some(ref sup) = resolved_sup {
            self.hierarchy
                .register_class(cid.clone(), sup.clone(), resolved_ifaces.clone());
        }

        if new_crec.super_cands.len() > 1 || new_crec.iface_cands.iter().any(|c| c.len() > 1) {
            self.pending_links
                .insert(cid.clone(), (new_crec.super_cands, new_crec.iface_cands));
        } else {
            self.pending_links.remove(&cid);
        }

        let mut updated_entry = new_crec.entry;
        updated_entry.superclass = resolved_sup;
        updated_entry.interfaces = resolved_ifaces;
        self.classes_by_id.insert(cid.clone(), updated_entry);
        self.relink_cross_swf_candidates();

        // Capture inherited member names along the new hierarchy as well, plus derived subclass cone.
        self.collect_ancestor_member_names(&cid, &mut affected_members);
        let qname = old_settled.qname;
        let mut affected_classes = self.derived_class_cone(std::slice::from_ref(&qname));
        affected_classes.extend(pre_cone);
        affected_classes.sort();
        affected_classes.dedup();
        let mut members_vec: Vec<String> = affected_members.into_iter().collect();
        members_vec.sort();

        DomainUpdateDelta {
            affected_class_qnames: affected_classes,
            affected_member_names: members_vec,
        }
    }

    /// Locally updates or inserts a single `(movie_id, abc)` inside [`ApplicationDomainIndex`]
    /// without re-extracting any other ABC or movie in the workspace.
    ///
    /// `movie_order_hint` (optional) keeps load-order precedence identical to [`Self::rebuild_all`]
    /// when a brand-new `DoABC` tag is synthesized into an earlier movie of a multi-SWF workspace.
    pub fn update_movie_abc(
        &mut self,
        movie_id: MovieId,
        abc: &AbcFileSnapshot,
        movie_order_hint: Option<&[MovieId]>,
    ) -> DomainUpdateDelta {
        let new_rec = extract_abc_domain_record(movie_id, abc);
        let existing_pos = self
            .abc_records
            .iter()
            .position(|r| r.movie_id == movie_id && r.abc_id == abc.abc_id);

        let mut root_changed_qnames: FxHashSet<String> = FxHashSet::default();
        let mut affected_members: FxHashSet<String> = FxHashSet::default();

        if let Some(pos) = existing_pos {
            let old_rec = &self.abc_records[pos];
            let old_by_id: FxHashMap<&ResolvedClassId, &ExtractedClassRecord> = old_rec
                .classes
                .iter()
                .map(|c| (&c.entry.class_id, c))
                .collect();
            let new_by_id: FxHashMap<&ResolvedClassId, &ExtractedClassRecord> = new_rec
                .classes
                .iter()
                .map(|c| (&c.entry.class_id, c))
                .collect();

            // Check if fast in-place update applies (no deleted classes, no deleted script globals,
            // and no duplicate class collisions).
            let any_removed_class = old_rec
                .classes
                .iter()
                .any(|c| !new_by_id.contains_key(&c.entry.class_id));
            let any_removed_script_fn = old_rec
                .script_functions
                .iter()
                .any(|(p, n, _)| !new_rec.script_functions.iter().any(|(np, nn, _)| np == p && nn == n));
            let any_removed_script_slot = old_rec
                .script_slots
                .iter()
                .any(|(p, n, _)| !new_rec.script_slots.iter().any(|(np, nn, _)| np == p && nn == n));

            for old_c in &old_rec.classes {
                if !new_by_id.contains_key(&old_c.entry.class_id) {
                    root_changed_qnames.insert(old_c.entry.qname.clone());
                    for k in old_c.entry.instance_members.keys().chain(old_c.entry.static_members.keys()) {
                        affected_members.insert(k.clone());
                    }
                    self.collect_ancestor_member_names(&old_c.entry.class_id, &mut affected_members);
                }
            }
            for new_c in &new_rec.classes {
                match old_by_id.get(&new_c.entry.class_id) {
                    None => {
                        root_changed_qnames.insert(new_c.entry.qname.clone());
                        for k in new_c.entry.instance_members.keys().chain(new_c.entry.static_members.keys()) {
                            affected_members.insert(k.clone());
                        }
                    }
                    Some(old_c) => {
                        let old_settled = self
                            .classes_by_id
                            .get(&new_c.entry.class_id)
                            .unwrap_or(&old_c.entry);
                        collect_member_diffs(
                            &old_settled.instance_members,
                            &new_c.entry.instance_members,
                            &mut affected_members,
                        );
                        collect_member_diffs(
                            &old_settled.static_members,
                            &new_c.entry.static_members,
                            &mut affected_members,
                        );
                        let hier_diff = old_c.super_cands != new_c.super_cands
                            || old_c.iface_cands != new_c.iface_cands
                            || old_settled.is_interface != new_c.entry.is_interface
                            || old_settled.is_final != new_c.entry.is_final
                            || old_settled.is_dynamic != new_c.entry.is_dynamic;
                        if hier_diff {
                            root_changed_qnames.insert(new_c.entry.qname.clone());
                            self.collect_ancestor_member_names(&new_c.entry.class_id, &mut affected_members);
                        } else if old_settled.ctor_min_args != new_c.entry.ctor_min_args
                            || old_settled.ctor_max_args != new_c.entry.ctor_max_args
                            || old_settled.ctor_has_rest != new_c.entry.ctor_has_rest
                        {
                            root_changed_qnames.insert(new_c.entry.qname.clone());
                        }
                    }
                }
            }

            if !any_removed_class
                && !any_removed_script_fn
                && !any_removed_script_slot
                && old_rec.classes.len() == new_rec.classes.len()
                && old_rec
                    .classes
                    .iter()
                    .zip(new_rec.classes.iter())
                    .all(|(a, b)| {
                        a.entry.class_id == b.entry.class_id
                            && self.class_def_counts.get(&a.entry.class_id).copied().unwrap_or(0) == 1
                    })
                && root_changed_qnames.is_empty()
            {
                // Pure in-place member signature updates across existing classes + additive script globals
                for new_c in &new_rec.classes {
                    if let Some(prev) = self.classes_by_id.get(&new_c.entry.class_id) {
                        let mut updated_e = new_c.entry.clone();
                        updated_e.superclass = prev.superclass.clone();
                        updated_e.interfaces = prev.interfaces.clone();
                        self.classes_by_id.insert(new_c.entry.class_id.clone(), updated_e);
                    }
                }
                for (pkg, name, sig) in &new_rec.script_functions {
                    if !pkg.is_empty() {
                        self.package_uris.insert(pkg.clone());
                    }
                    let pkgs = self.short_name_to_packages.entry(name.clone()).or_default();
                    if !pkgs.iter().any(|p| p.as_ref() == pkg.as_str()) {
                        pkgs.push(Arc::from(pkg.as_str()));
                    }
                    self.script_functions
                        .insert((pkg.clone(), name.clone()), sig.clone());
                }
                for (pkg, name, ty) in &new_rec.script_slots {
                    if !pkg.is_empty() {
                        self.package_uris.insert(pkg.clone());
                    }
                    let pkgs = self.short_name_to_packages.entry(name.clone()).or_default();
                    if !pkgs.iter().any(|p| p.as_ref() == pkg.as_str()) {
                        pkgs.push(Arc::from(pkg.as_str()));
                    }
                    self.script_slots
                        .insert((pkg.clone(), name.clone()), ty.clone());
                }
                self.abc_records[pos] = new_rec;

                let mut members_vec: Vec<String> = affected_members.into_iter().collect();
                members_vec.sort();
                return DomainUpdateDelta {
                    affected_class_qnames: Vec::new(),
                    affected_member_names: members_vec,
                };
            }

            let pre_seeds: Vec<String> = root_changed_qnames.iter().cloned().collect();
            for q in & self.derived_class_cone(&pre_seeds) {
                root_changed_qnames.insert(q.clone());
            }
            self.abc_records[pos] = new_rec;
            self.replay_from_abc_records();
        } else {
            for new_c in &new_rec.classes {
                root_changed_qnames.insert(new_c.entry.qname.clone());
                for k in new_c.entry.instance_members.keys().chain(new_c.entry.static_members.keys()) {
                    affected_members.insert(k.clone());
                }
            }
            let insert_idx = find_abc_record_insert_pos(
                &self.abc_records,
                movie_id,
                abc.abc_id,
                movie_order_hint,
            );
            if insert_idx == self.abc_records.len() {
                self.apply_abc_record(&new_rec);
                self.abc_records.push(new_rec);
                self.relink_cross_swf_candidates();
            } else {
                self.abc_records.insert(insert_idx, new_rec);
                self.replay_from_abc_records();
            }
        }

        for q in &root_changed_qnames {
            if let Some(entry) = self.resolve_class(q) {
                self.collect_ancestor_member_names(&entry.class_id, &mut affected_members);
            }
        }
        let seeds: Vec<String> = root_changed_qnames.into_iter().collect();
        let affected_classes = self.derived_class_cone(&seeds);
        let mut members_vec: Vec<String> = affected_members.into_iter().collect();
        members_vec.sort();

        DomainUpdateDelta {
            affected_class_qnames: affected_classes,
            affected_member_names: members_vec,
        }
    }

    /// Removes all ABC domain entries owned by `movie_id` without re-parsing remaining movies.
    pub fn remove_movie(&mut self, movie_id: MovieId) -> DomainUpdateDelta {
        let mut removed_qnames = Vec::new();
        let mut removed_members = FxHashSet::default();
        for rec in &self.abc_records {
            if rec.movie_id == movie_id {
                for c in &rec.classes {
                    removed_qnames.push(c.entry.qname.clone());
                    for k in c.entry.instance_members.keys().chain(c.entry.static_members.keys()) {
                        removed_members.insert(k.clone());
                    }
                }
            }
        }
        if removed_qnames.is_empty()
            && !self.abc_records.iter().any(|r| r.movie_id == movie_id)
        {
            return DomainUpdateDelta::default();
        }
        let cone = self.derived_class_cone(&removed_qnames);
        self.abc_records.retain(|r| r.movie_id != movie_id);
        self.replay_from_abc_records();

        let mut members_vec: Vec<String> = removed_members.into_iter().collect();
        members_vec.sort();
        DomainUpdateDelta {
            affected_class_qnames: cone,
            affected_member_names: members_vec,
        }
    }

    /// Computes the transitive downward subclass/subinterface QName closure seeded from `root_qnames`.
    pub fn derived_class_cone(&self, root_qnames: &[String]) -> Vec<String> {
        if root_qnames.is_empty() {
            return Vec::new();
        }
        let mut cone_qnames: FxHashSet<String> = root_qnames.iter().cloned().collect();
        let mut cone_ids: FxHashSet<ResolvedClassId> = FxHashSet::default();
        for q in root_qnames {
            if let Some(ids) = self.classes_by_qname.get(q) {
                for id in ids {
                    cone_ids.insert(id.clone());
                }
            }
        }

        // Fixed-point propagation across user classes (depth bounded by MAX_DOMAIN_TRAVERSAL_DEPTH)
        for _ in 0..MAX_DOMAIN_TRAVERSAL_DEPTH {
            let mut grew = false;
            for entry in self.classes_by_id.values() {
                if cone_ids.contains(&entry.class_id) {
                    continue;
                }
                let extends_cone = entry
                    .superclass
                    .as_ref()
                    .is_some_and(|s| cone_ids.contains(s))
                    || entry.interfaces.iter().any(|i| cone_ids.contains(i));
                if extends_cone {
                    cone_ids.insert(entry.class_id.clone());
                    cone_qnames.insert(entry.qname.clone());
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }

        let mut out: Vec<String> = cone_qnames.into_iter().collect();
        out.sort();
        out
    }

    fn collect_ancestor_member_names(
        &self,
        start_id: &ResolvedClassId,
        out: &mut FxHashSet<String>,
    ) {
        let mut visited = FxHashSet::default();
        let mut stack = vec![start_id.clone()];
        while let Some(cid) = stack.pop() {
            if visited.len() >= MAX_DOMAIN_TRAVERSAL_DEPTH * 2 || !visited.insert(cid.clone()) {
                continue;
            }
            if let Some(entry) = self.classes_by_id.get(&cid) {
                for k in entry.instance_members.keys().chain(entry.static_members.keys()) {
                    out.insert(k.clone());
                }
                if let Some(ref sup) = entry.superclass {
                    stack.push(sup.clone());
                }
                for iface in &entry.interfaces {
                    stack.push(iface.clone());
                }
            } else if let Some(bdef) = BuiltinCatalog::global().get_class(&cid) {
                for k in bdef.instance_members.keys().chain(bdef.static_members.keys()) {
                    out.insert(k.as_ref().to_owned());
                }
                if let Some(ref sup) = bdef.superclass {
                    stack.push(sup.clone());
                }
                for iface in &bdef.interfaces {
                    stack.push(iface.clone());
                }
            }
        }
    }

    fn relink_cross_swf_candidates(&mut self) {
        if self.pending_links.is_empty() {
            return;
        }
        let known_ids: FxHashSet<ResolvedClassId> = self.classes_by_id.keys().cloned().collect();
        let pick_best = |cands: &[ResolvedClassId], hierarchy: &AbcClassHierarchy| -> Option<ResolvedClassId> {
            for c in cands {
                if known_ids.contains(c)
                    || hierarchy.superclass_of(c).is_some()
                    || hierarchy.is_interface(c)
                    || c.is_object()
                {
                    return Some(c.clone());
                }
            }
            cands.first().cloned()
        };

        let keys: Vec<ResolvedClassId> = self.pending_links.keys().cloned().collect();
        for cid in keys {
            let Some((ref sup_cands, ref iface_cands)) = self.pending_links.get(&cid) else {
                continue;
            };
            let Some(entry) = self.classes_by_id.get(&cid) else {
                continue;
            };
            let is_iface = entry.is_interface;
            let new_sup = if is_iface {
                None
            } else if !sup_cands.is_empty() {
                Some(
                    pick_best(sup_cands, &self.hierarchy)
                        .unwrap_or_else(|| ResolvedClassId::new("", "Object")),
                )
            } else {
                entry.superclass.clone()
            };
            let new_ifaces: Vec<ResolvedClassId> = iface_cands
                .iter()
                .filter_map(|c| pick_best(c, &self.hierarchy))
                .collect();

            if let Some(e_mut) = self.classes_by_id.get_mut(&cid) {
                e_mut.superclass = new_sup.clone();
                e_mut.interfaces = new_ifaces.clone();
            }
            if is_iface {
                self.hierarchy.register_interface(cid, new_ifaces);
            } else if let Some(sup) = new_sup {
                self.hierarchy.register_class(cid, sup, new_ifaces);
            }
        }
    }

    /// Rebuilds the entire index cleanly from an ordered iterator of `(MovieId, &[AbcFileSnapshot])`.
    pub fn rebuild_all<'a>(
        movies: impl IntoIterator<Item = (MovieId, &'a [AbcFileSnapshot])>,
    ) -> Self {
        let mut idx = Self::new();
        for (mid, abcs) in movies {
            idx.add_movie_abcs(mid, abcs);
        }
        idx
    }

    /// Returns total number of user-defined AVM2 classes/interfaces across all mounted movies.
    #[inline]
    pub fn class_count(&self) -> usize {
        self.classes_by_id.len()
    }

    /// Looks up a class/interface by exact [`ResolvedClassId`].
    #[inline]
    pub fn get_by_id(&self, class_id: &ResolvedClassId) -> Option<&DomainClassEntry> {
        self.classes_by_id.get(class_id)
    }

    /// Looks up the primary class/interface by dotted QName (e.g. `"game.Hero"` or `"Hero"`).
    /// Prefers public/package definitions over private classes.
    pub fn resolve_class(&self, qname: &str) -> Option<&DomainClassEntry> {
        let ids = self.classes_by_qname.get(qname)?;
        if let Some(pub_id) = ids.iter().find(|id| id.private_discriminator.is_none()) {
            return self.classes_by_id.get(pub_id);
        }
        ids.first().and_then(|id| self.classes_by_id.get(id))
    }

    /// Looks up a class preferring `preferred_movie` when multiple SWFs declare the same QName.
    pub fn resolve_class_in_movie(
        &self,
        qname: &str,
        preferred_movie: MovieId,
    ) -> Option<&DomainClassEntry> {
        let ids = self.classes_by_qname.get(qname)?;
        for id in ids {
            if let Some(entry) = self.classes_by_id.get(id) {
                if entry.movie_id == preferred_movie {
                    return Some(entry);
                }
            }
        }
        self.resolve_class(qname)
    }

    /// Resolves a member (`name`) on `class_id` or any cross-SWF superclass along its inheritance chain.
    pub fn resolve_inherited_member(
        &self,
        class_id: &ResolvedClassId,
        member_name: &str,
        is_static: bool,
    ) -> Option<(&DomainClassEntry, &DomainMemberSig)> {
        let mut visited = FxHashSet::default();
        let mut cur = Some(class_id.clone());
        let mut depth = 0usize;

        while let Some(cid) = cur {
            if depth >= MAX_DOMAIN_TRAVERSAL_DEPTH || !visited.insert(cid.clone()) {
                break;
            }
            depth += 1;
            if let Some(entry) = self.classes_by_id.get(&cid) {
                let table = if is_static {
                    &entry.static_members
                } else {
                    &entry.instance_members
                };
                if let Some(sigs) = table.get(member_name) {
                    if let Some(sig) = sigs.first() {
                        return Some((entry, sig));
                    }
                }
            }
            if is_static {
                // Static members are not inherited via prototype in AS3
                break;
            }
            cur = self.superclass_of(&cid);
        }
        None
    }

    /// Returns `true` if `sub` is equal to `sup`, extends `sup`, or implements `sup` across SWFs.
    pub fn is_subtype_of(&self, sub: &ResolvedClassId, sup: &ResolvedClassId) -> bool {
        if sub == sup || sup.is_object() {
            return true;
        }
        let mut visited = FxHashSet::default();
        let mut stack = vec![sub.clone()];
        let mut steps = 0usize;
        while let Some(cur) = stack.pop() {
            if steps >= MAX_DOMAIN_TRAVERSAL_DEPTH * 2 || !visited.insert(cur.clone()) {
                continue;
            }
            steps += 1;
            if &cur == sup {
                return true;
            }
            if let Some(parent) = self.superclass_of(&cur) {
                stack.push(parent);
            }
            for iface in self.interfaces_of(&cur) {
                stack.push(iface.clone());
            }
        }
        false
    }

    /// Iterates over all indexed [`DomainClassEntry`] values.
    pub fn all_classes(&self) -> impl Iterator<Item = &DomainClassEntry> {
        self.classes_by_id.values()
    }

    /// Resolves a dotted QName against mounted user SWFs first, then the Flash Player built-in catalog.
    pub fn resolve_any_class_id(&self, qname: &str) -> Option<ResolvedClassId> {
        if let Some(entry) = self.resolve_class(qname) {
            return Some(entry.class_id.clone());
        }
        BuiltinCatalog::global().resolve_qname(qname).cloned()
    }

    /// Resolves a member on `class_id` across mounted movies and Flash Player built-in superclasses.
    #[inline]
    pub fn resolve_domain_or_builtin_member(
        &self,
        class_id: &ResolvedClassId,
        member_name: &str,
        is_static: bool,
    ) -> Option<ResolvedPropertyLookup> {
        <Self as ClassHierarchyProvider>::resolve_member(self, class_id, member_name, is_static)
    }
}

impl ClassHierarchyProvider for ApplicationDomainIndex {
    fn superclass_of(&self, class_id: &ResolvedClassId) -> Option<ResolvedClassId> {
        self.hierarchy.superclass_of(class_id)
    }

    fn interfaces_of(&self, class_id: &ResolvedClassId) -> &[ResolvedClassId] {
        self.hierarchy.interfaces_of(class_id)
    }

    fn is_interface(&self, class_id: &ResolvedClassId) -> bool {
        self.hierarchy.is_interface(class_id)
    }

    fn has_class(&self, class_id: &ResolvedClassId) -> bool {
        self.classes_by_id.contains_key(class_id)
            || class_id.is_object()
            || BuiltinCatalog::global().has_class(class_id)
    }

    fn is_final_class(&self, class_id: &ResolvedClassId) -> bool {
        if let Some(entry) = self.classes_by_id.get(class_id) {
            return entry.is_final;
        }
        BuiltinCatalog::global()
            .get_class(class_id)
            .is_some_and(|d| d.is_final)
    }

    fn is_dynamic_class(&self, class_id: &ResolvedClassId) -> bool {
        if let Some(entry) = self.classes_by_id.get(class_id) {
            return entry.is_dynamic;
        }
        if class_id.is_object() {
            return true;
        }
        BuiltinCatalog::global()
            .get_class(class_id)
            .is_some_and(|d| d.is_dynamic)
    }

    fn has_complete_members(&self, class_id: &ResolvedClassId) -> bool {
        if self.classes_by_id.contains_key(class_id) {
            return true;
        }
        BuiltinCatalog::global()
            .get_class(class_id)
            .is_some_and(|d| d.has_complete_members)
    }

    fn has_package(&self, pkg_uri: &str) -> bool {
        self.package_uris.contains(pkg_uri) || BuiltinCatalog::global().has_package(pkg_uri)
    }

    fn has_package_symbol(&self, pkg_uri: &str, sym_name: &str) -> bool {
        let qname = if pkg_uri.is_empty() {
            sym_name.to_owned()
        } else {
            format!("{pkg_uri}.{sym_name}")
        };
        if self.classes_by_qname.contains_key(&qname) {
            return true;
        }
        let pair = (pkg_uri.to_owned(), sym_name.to_owned());
        if self.script_functions.contains_key(&pair) || self.script_slots.contains_key(&pair) {
            return true;
        }
        BuiltinCatalog::global().has_package_symbol(pkg_uri, sym_name)
    }

    fn packages_for_short_name(&self, short_name: &str) -> SmallVec<[Arc<str>; 2]> {
        let mut out = SmallVec::new();
        if let Some(pkgs) = self.short_name_to_packages.get(short_name) {
            for p in pkgs {
                if !out.iter().any(|e: &Arc<str>| e.as_ref() == p.as_ref()) {
                    out.push(p.clone());
                }
            }
        }
        for p in BuiltinCatalog::global().packages_for_short_name(short_name) {
            if !out.iter().any(|e| e.as_ref() == p.as_ref()) {
                out.push(p);
            }
        }
        out
    }

    fn resolve_member(
        &self,
        class_id: &ResolvedClassId,
        member_name: &str,
        is_static: bool,
    ) -> Option<ResolvedPropertyLookup> {
        let mut visited = FxHashSet::default();
        let mut cur = Some(class_id.clone());
        let mut depth = 0usize;
        let mut merged_sigs: Vec<ExternalMemberSig> = Vec::new();
        let mut declaring: Option<ResolvedClassId> = None;

        while let Some(cid) = cur {
            if depth >= MAX_DOMAIN_TRAVERSAL_DEPTH || !visited.insert(cid.clone()) {
                break;
            }
            depth += 1;

            if let Some(entry) = self.classes_by_id.get(&cid) {
                let table = if is_static {
                    &entry.static_members
                } else {
                    &entry.instance_members
                };
                if let Some(sigs) = table.get(member_name) {
                    if declaring.is_none() {
                        declaring = Some(cid.clone());
                    }
                    for s in sigs {
                        let ext = s.to_external_sig();
                        if !merged_sigs.iter().any(|e| e.kind == ext.kind) {
                            merged_sigs.push(ext);
                        }
                    }
                    let has_read = merged_sigs.iter().any(|s| {
                        matches!(
                            s.kind,
                            ExternalMemberKind::Slot
                                | ExternalMemberKind::Const
                                | ExternalMemberKind::Getter
                                | ExternalMemberKind::Method
                        )
                    });
                    let has_write = merged_sigs.iter().any(|s| {
                        matches!(s.kind, ExternalMemberKind::Slot | ExternalMemberKind::Setter)
                    });
                    if is_static
                        || (has_read && has_write)
                        || merged_sigs
                            .iter()
                            .any(|s| s.kind == ExternalMemberKind::Method)
                    {
                        break;
                    }
                }
                if is_static {
                    // Static members are not inherited; fall back to Class/Object meta-properties
                    if merged_sigs.is_empty() {
                        if let Some(meta) = BuiltinCatalog::global().resolve_member(
                            &ResolvedClassId::new("", "Class"),
                            member_name,
                            false,
                        ) {
                            return Some(meta);
                        }
                    }
                    break;
                }
                cur = entry.superclass.clone();
            } else {
                // Transition into Flash Player built-in catalog chain
                if let Some(builtin_found) =
                    BuiltinCatalog::global().resolve_member(&cid, member_name, is_static)
                {
                    if merged_sigs.is_empty() {
                        return Some(builtin_found);
                    }
                    // Merge inherited built-in getter/setter with user-overridden half
                    if declaring.is_none() {
                        declaring = Some(builtin_found.declaring_class.clone());
                    }
                    if !merged_sigs
                        .iter()
                        .any(|e| e.kind == builtin_found.primary_sig.kind)
                    {
                        merged_sigs.push(builtin_found.primary_sig);
                    }
                }
                break;
            }
        }

        if let Some(decl) = declaring {
            return ResolvedPropertyLookup::from_sigs(decl, &merged_sigs);
        }

        // Check directly implemented interfaces (including interface inheritance chains)
        if !is_static {
            if let Some(entry) = self.classes_by_id.get(class_id) {
                for iface in &entry.interfaces {
                    if let Some(found) = self.resolve_member(iface, member_name, false) {
                        return Some(found);
                    }
                }
            }
        }
        None
    }

    fn resolve_package_function(
        &self,
        pkg_uri: &str,
        fn_name: &str,
    ) -> Option<ExternalMemberSig> {
        let pair = (pkg_uri.to_owned(), fn_name.to_owned());
        if let Some(sig) = self.script_functions.get(&pair) {
            return Some(sig.clone());
        }
        BuiltinCatalog::global()
            .resolve_package_function(pkg_uri, fn_name)
            .cloned()
    }

    fn resolve_package_const(&self, pkg_uri: &str, const_name: &str) -> Option<VerifierType> {
        let pair = (pkg_uri.to_owned(), const_name.to_owned());
        if let Some(ty) = self.script_slots.get(&pair) {
            return Some(ty.clone());
        }
        BuiltinCatalog::global().resolve_package_const(pkg_uri, const_name)
    }

    fn ctor_arity(&self, class_id: &ResolvedClassId) -> Option<(u32, u32, bool)> {
        if let Some(entry) = self.classes_by_id.get(class_id) {
            return Some((entry.ctor_min_args, entry.ctor_max_args, entry.ctor_has_rest));
        }
        BuiltinCatalog::global()
            .get_class(class_id)
            .map(|d| (d.ctor_min_args, d.ctor_max_args, d.ctor_has_rest))
    }
}

fn extract_member_sig(
    abc: &AbcFileSnapshot,
    tr: &afdec_avm2::TraitInfo,
    is_static: bool,
) -> Option<DomainMemberSig> {
    let (ns_uri, name, ns_idx) = afdec_avm2::lift::extract_qname_parts(abc, tr.name);
    let ns_kind = abc
        .cpool
        .get_namespace(ns_idx)
        .ok()
        .flatten()
        .map(|n| n.kind)
        .unwrap_or(NamespaceKind::PackageNamespace);

    let is_final = tr.attr.contains(TraitAttr::FINAL);
    let (kind, value_or_return_type, param_types, min_args, has_rest, method_id, slot_id) =
        match tr.data {
            TraitData::Slot {
                slot_id, type_name, ..
            } => (
                DomainMemberKind::Slot,
                resolve_type_multiname(abc, type_name),
                Vec::new(),
                0,
                false,
                None,
                slot_id,
            ),
            TraitData::Const {
                slot_id, type_name, ..
            } => (
                DomainMemberKind::Const,
                resolve_type_multiname(abc, type_name),
                Vec::new(),
                0,
                false,
                None,
                slot_id,
            ),
            TraitData::Method { method, .. } => {
                let (ret, params, min_a, rest) = extract_method_sig_types(abc, method);
                (
                    DomainMemberKind::Method,
                    ret,
                    params,
                    min_a,
                    rest,
                    Some(MethodId(method)),
                    0,
                )
            }
            TraitData::Getter { method, .. } => {
                let (ret, params, min_a, rest) = extract_method_sig_types(abc, method);
                (
                    DomainMemberKind::Getter,
                    ret,
                    params,
                    min_a,
                    rest,
                    Some(MethodId(method)),
                    0,
                )
            }
            TraitData::Setter { method, .. } => {
                let (ret, params, min_a, rest) = extract_method_sig_types(abc, method);
                (
                    DomainMemberKind::Setter,
                    ret,
                    params,
                    min_a,
                    rest,
                    Some(MethodId(method)),
                    0,
                )
            }
            TraitData::Function { slot_id, function } => {
                let (ret, params, min_a, rest) = extract_method_sig_types(abc, function);
                (
                    DomainMemberKind::Method,
                    ret,
                    params,
                    min_a,
                    rest,
                    Some(MethodId(function)),
                    slot_id,
                )
            }
            TraitData::Class { .. } => return None,
        };

    Some(DomainMemberSig {
        name: name.as_str().to_owned(),
        ns_uri: ns_uri.as_str().to_owned(),
        ns_kind,
        ns_idx,
        kind,
        is_static,
        is_final,
        value_or_return_type,
        param_types,
        min_args,
        has_rest,
        method_id,
        slot_id,
    })
}

fn extract_method_sig_types(
    abc: &AbcFileSnapshot,
    method_idx: u32,
) -> (VerifierType, Vec<VerifierType>, u32, bool) {
    let Some(m) = abc.methods.get(method_idx as usize) else {
        return (VerifierType::Any, Vec::new(), 0, true);
    };
    let ret = resolve_type_multiname(abc, m.return_type);
    let params: Vec<VerifierType> = m
        .param_types
        .iter()
        .map(|&pt| resolve_type_multiname(abc, pt))
        .collect();
    let opt_count = m.options.as_ref().map_or(0, Vec::len);
    let min_args = params.len().saturating_sub(opt_count) as u32;
    let has_rest = m
        .flags
        .contains(MethodFlags::NEED_REST)
        || m.flags.contains(MethodFlags::NEED_ARGUMENTS);
    (ret, params, min_args, has_rest)
}

fn extract_single_class_record(
    movie_id: MovieId,
    abc: &AbcFileSnapshot,
    cidx: usize,
) -> Option<ExtractedClassRecord> {
    let inst = abc.instances.get(cidx)?;
    let cls = abc.classes.get(cidx)?;
    let class_id = resolve_multiname_to_class_id(abc, inst.name)?;
    let is_interface = inst.flags.contains(InstanceFlags::CLASS_INTERFACE);
    let super_cands = if is_interface || inst.super_name == 0 {
        Vec::new()
    } else {
        resolve_multiname_candidates(abc, inst.super_name)
    };
    let superclass = if is_interface {
        None
    } else if inst.super_name != 0 {
        Some(
            super_cands
                .first()
                .cloned()
                .unwrap_or_else(|| ResolvedClassId::new("", "Object")),
        )
    } else {
        Some(ResolvedClassId::new("", "Object"))
    };
    let iface_cands: Vec<Vec<ResolvedClassId>> = inst
        .interfaces
        .iter()
        .map(|&idx| resolve_multiname_candidates(abc, idx))
        .collect();
    let interfaces: Vec<ResolvedClassId> = iface_cands
        .iter()
        .filter_map(|c| c.first().cloned())
        .collect();

    let qname = if class_id.ns_uri.is_empty() {
        class_id.name.as_ref().to_owned()
    } else {
        format!("{}.{}", class_id.ns_uri, class_id.name)
    };

    let mut instance_members: FxHashMap<String, Vec<DomainMemberSig>> = FxHashMap::default();
    for tr in &inst.traits {
        if let Some(sig) = extract_member_sig(abc, tr, false) {
            instance_members
                .entry(sig.name.clone())
                .or_default()
                .push(sig);
        }
    }
    let mut static_members: FxHashMap<String, Vec<DomainMemberSig>> = FxHashMap::default();
    for tr in &cls.traits {
        if let Some(sig) = extract_member_sig(abc, tr, true) {
            static_members
                .entry(sig.name.clone())
                .or_default()
                .push(sig);
        }
    }

    let (_, ctor_params, ctor_min_args, ctor_has_rest) = extract_method_sig_types(abc, inst.iinit);
    let ctor_max_args = if ctor_has_rest {
        u32::MAX
    } else {
        ctor_params.len() as u32
    };

    Some(ExtractedClassRecord {
        entry: DomainClassEntry {
            class_id,
            qname,
            movie_id,
            abc_id: abc.abc_id,
            class_idx: ClassIdx(cidx as u32),
            is_interface,
            is_final: inst.flags.contains(InstanceFlags::CLASS_FINAL),
            is_dynamic: !inst.flags.contains(InstanceFlags::CLASS_SEALED),
            superclass,
            interfaces,
            iinit: MethodId(inst.iinit),
            cinit: MethodId(cls.cinit),
            ctor_min_args,
            ctor_max_args,
            ctor_has_rest,
            instance_members,
            static_members,
        },
        super_cands,
        iface_cands,
    })
}

fn extract_abc_domain_record(movie_id: MovieId, abc: &AbcFileSnapshot) -> AbcDomainRecord {
    let count = abc.instances.len().min(abc.classes.len());
    let mut classes = Vec::with_capacity(count);
    for cidx in 0..count {
        if let Some(rec) = extract_single_class_record(movie_id, abc, cidx) {
            classes.push(rec);
        }
    }

    let mut script_functions = Vec::new();
    let mut script_slots = Vec::new();
    for script in &abc.scripts {
        for tr in &script.traits {
            if matches!(tr.data, TraitData::Class { .. }) {
                continue;
            }
            let Some(sig) = extract_member_sig(abc, tr, true) else {
                continue;
            };
            if sig.ns_kind == NamespaceKind::PrivateNs {
                continue;
            }
            match sig.kind {
                DomainMemberKind::Method => {
                    script_functions.push((sig.ns_uri.clone(), sig.name.clone(), sig.to_external_sig()));
                }
                DomainMemberKind::Slot | DomainMemberKind::Const | DomainMemberKind::Getter => {
                    script_slots.push((sig.ns_uri, sig.name, sig.value_or_return_type));
                }
                DomainMemberKind::Setter => {}
            }
        }
    }

    AbcDomainRecord {
        movie_id,
        abc_id: abc.abc_id,
        classes,
        script_functions,
        script_slots,
    }
}

fn collect_member_diffs(
    old_map: &FxHashMap<String, Vec<DomainMemberSig>>,
    new_map: &FxHashMap<String, Vec<DomainMemberSig>>,
    out: &mut FxHashSet<String>,
) {
    for (name, old_sigs) in old_map {
        match new_map.get(name) {
            None => {
                out.insert(name.clone());
            }
            Some(new_sigs) if !member_sig_slices_semantically_eq(old_sigs, new_sigs) => {
                out.insert(name.clone());
            }
            Some(_) => {}
        }
    }
    for name in new_map.keys() {
        if !old_map.contains_key(name) {
            out.insert(name.clone());
        }
    }
}

fn member_sig_slices_semantically_eq(a: &[DomainMemberSig], b: &[DomainMemberSig]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x.name == y.name
                && x.ns_uri == y.ns_uri
                && x.ns_kind == y.ns_kind
                && x.kind == y.kind
                && x.is_static == y.is_static
                && x.is_final == y.is_final
                && x.value_or_return_type == y.value_or_return_type
                && x.param_types == y.param_types
                && x.min_args == y.min_args
                && x.has_rest == y.has_rest
                && x.method_id == y.method_id
                && x.slot_id == y.slot_id
        })
}

fn find_abc_record_insert_pos(
    records: &[AbcDomainRecord],
    movie_id: MovieId,
    abc_id: AbcId,
    movie_order_hint: Option<&[MovieId]>,
) -> usize {
    if let Some(order) = movie_order_hint {
        let rank = |mid: MovieId| -> usize {
            order
                .iter()
                .position(|&m| m == mid)
                .unwrap_or(usize::MAX)
        };
        let target_key = (rank(movie_id), movie_id.0, abc_id.0);
        for (i, rec) in records.iter().enumerate() {
            let cur_key = (rank(rec.movie_id), rec.movie_id.0, rec.abc_id.0);
            if cur_key > target_key {
                return i;
            }
        }
    } else {
        for (i, rec) in records.iter().enumerate() {
            if rec.movie_id == movie_id && rec.abc_id.0 > abc_id.0 {
                return i;
            }
        }
    }
    records.len()
}
