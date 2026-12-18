//! AS3 Type Lattice (`VerifierType`, `VerifierFrameState`, `ScopeEntry`), `ResolvedClassId`,
//! external `ClassHierarchyProvider` trait, and built-in + ABC-derived `AbcClassHierarchy`.
//!
//! Strictly implements the `VerifierFrameState` and `VerifierType` definitions from
//! `docs/spec/03-dual-vm-ir-dialect-and-verifier.md` §1.3.

use crate::builtins::{BuiltinCatalog, ExternalMemberSig, ResolvedPropertyLookup};
use crate::pool::{MultinameInfo, NamespaceKind};
use crate::types::{AbcFileSnapshot, InstanceFlags};
use afdec_core::AbcId;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::fmt;
use std::sync::{Arc, OnceLock};

/// Maximum superclass/interface traversal depth to prevent non-termination on cyclic malformed ABCs.
const MAX_HIERARCHY_DEPTH: usize = 64;

/// Maximum nesting depth when recursively resolving `TypeName` (`Vector.<Vector.<...>>`).
const MAX_TYPENAME_DEPTH: usize = 32;

/// Canonical nominal class/interface identifier shared across single-ABC and multi-SWF
/// `ApplicationDomain` verification.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResolvedClassId {
    /// Package or namespace URI (e.g. `""` for top-level `Array`, `"flash.display"` for `Sprite`).
    pub ns_uri: Arc<str>,
    /// Unqualified class or interface name (e.g. `"Sprite"`).
    pub name: Arc<str>,
    /// Disambiguator for `PrivateNs` classes so distinct private classes sharing `(ns_uri, name)` never collide.
    pub private_discriminator: Option<(AbcId, u32)>,
}

impl ResolvedClassId {
    /// Creates a public/package nominal class identifier.
    pub fn new(ns_uri: impl Into<Arc<str>>, name: impl Into<Arc<str>>) -> Self {
        Self {
            ns_uri: ns_uri.into(),
            name: name.into(),
            private_discriminator: None,
        }
    }

    /// Creates a private-namespace nominal class identifier scoped to `(abc_id, ns_idx)`.
    pub fn new_private(
        ns_uri: impl Into<Arc<str>>,
        name: impl Into<Arc<str>>,
        abc_id: AbcId,
        ns_idx: u32,
    ) -> Self {
        Self {
            ns_uri: ns_uri.into(),
            name: name.into(),
            private_discriminator: Some((abc_id, ns_idx)),
        }
    }

    /// Returns `true` if this identifier represents top-level `Object`.
    #[inline]
    pub fn is_object(&self) -> bool {
        self.private_discriminator.is_none()
            && self.ns_uri.is_empty()
            && self.name.as_ref() == "Object"
    }

    /// Canonical `Array` class identifier (cached process-wide to avoid per-instruction `Arc<str>` allocation).
    pub fn array() -> Self {
        static ARRAY_CLASS_ID: std::sync::OnceLock<ResolvedClassId> = std::sync::OnceLock::new();
        ARRAY_CLASS_ID
            .get_or_init(|| Self::new("", "Array"))
            .clone()
    }
}

impl fmt::Display for ResolvedClassId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.ns_uri.is_empty() {
            write!(f, "{}::{}", self.ns_uri, self.name)?;
        } else {
            f.write_str(&self.name)?;
        }
        if let Some((abc_id, ns_idx)) = self.private_discriminator {
            write!(f, "@abc#{}#ns#{}", abc_id.0, ns_idx)?;
        }
        Ok(())
    }
}

/// Externalizable AS3 class/interface inheritance query interface.
///
/// Implemented by [`AbcClassHierarchy`] for single-ABC verification and designed for unified
/// cross-SWF `ApplicationDomain` integration in Layer 1 (`afdec-graph`) and `PatchCompiler`.
pub trait ClassHierarchyProvider: Send + Sync {
    /// Returns the direct superclass of `class_id`, or `None` if `class_id` is `Object`,
    /// an interface without superclass, or an unknown external class.
    fn superclass_of(&self, class_id: &ResolvedClassId) -> Option<ResolvedClassId>;

    /// Returns direct implemented (or extended, for interfaces) interfaces of `class_id`.
    fn interfaces_of(&self, class_id: &ResolvedClassId) -> &[ResolvedClassId];

    /// Returns `true` if `class_id` is known to be an `interface`.
    fn is_interface(&self, class_id: &ResolvedClassId) -> bool;

    /// Returns `true` if `class_id` is known in this domain or the Flash Player built-in catalog.
    fn has_class(&self, class_id: &ResolvedClassId) -> bool {
        class_id.is_object()
            || self.is_interface(class_id)
            || self.superclass_of(class_id).is_some()
            || BuiltinCatalog::global().has_class(class_id)
    }

    /// Returns `true` if `class_id` is marked `final` and cannot be subclassed.
    fn is_final_class(&self, class_id: &ResolvedClassId) -> bool {
        BuiltinCatalog::global()
            .get_class(class_id)
            .is_some_and(|d| d.is_final)
    }

    /// Returns `true` if `class_id` is `dynamic` (allows undeclared dynamic property access).
    fn is_dynamic_class(&self, class_id: &ResolvedClassId) -> bool {
        if class_id.is_object() {
            return true;
        }
        BuiltinCatalog::global()
            .get_class(class_id)
            .is_some_and(|d| d.is_dynamic)
    }

    /// Returns `true` if all legal public/protected traits of `class_id` are known (sealed user
    /// class or fully-modeled built-in class) so missing-member diagnostics are sound.
    fn has_complete_members(&self, class_id: &ResolvedClassId) -> bool {
        BuiltinCatalog::global()
            .get_class(class_id)
            .is_some_and(|d| d.has_complete_members)
    }

    /// Returns `true` if `pkg_uri` is a known package URI in this domain or built-in root domain.
    fn has_package(&self, pkg_uri: &str) -> bool {
        BuiltinCatalog::global().has_package(pkg_uri)
    }

    /// Returns `true` if `(pkg_uri, sym_name)` is a known class, interface, function, or const.
    fn has_package_symbol(&self, pkg_uri: &str, sym_name: &str) -> bool {
        BuiltinCatalog::global().has_package_symbol(pkg_uri, sym_name)
    }

    /// Returns all known package URIs that define a public symbol named `short_name`.
    fn packages_for_short_name(&self, short_name: &str) -> SmallVec<[Arc<str>; 2]> {
        BuiltinCatalog::global().packages_for_short_name(short_name)
    }

    /// Resolves an instance or static member (`member_name`) along `class_id`'s inheritance chain.
    fn resolve_member(
        &self,
        class_id: &ResolvedClassId,
        member_name: &str,
        is_static: bool,
    ) -> Option<ResolvedPropertyLookup> {
        let mut cur = Some(class_id.clone());
        let mut visited = FxHashSet::default();
        let mut depth = 0usize;
        while let Some(cid) = cur {
            if depth >= MAX_HIERARCHY_DEPTH || !visited.insert(cid.clone()) {
                break;
            }
            depth += 1;
            if let Some(found) = BuiltinCatalog::global().resolve_member(&cid, member_name, is_static) {
                return Some(found);
            }
            if is_static {
                break;
            }
            cur = self.superclass_of(&cid);
        }
        None
    }

    /// Resolves a package-level function (e.g. `flash.utils.getTimer`, top-level `trace`).
    fn resolve_package_function(
        &self,
        pkg_uri: &str,
        fn_name: &str,
    ) -> Option<ExternalMemberSig> {
        BuiltinCatalog::global()
            .resolve_package_function(pkg_uri, fn_name)
            .cloned()
    }

    /// Resolves a package-level constant/variable (e.g. top-level `NaN`, `Infinity`).
    fn resolve_package_const(&self, pkg_uri: &str, const_name: &str) -> Option<VerifierType> {
        BuiltinCatalog::global().resolve_package_const(pkg_uri, const_name)
    }

    /// Returns constructor arity `(min_args, max_args, has_rest)` if known.
    fn ctor_arity(&self, class_id: &ResolvedClassId) -> Option<(u32, u32, bool)> {
        BuiltinCatalog::global()
            .get_class(class_id)
            .map(|d| (d.ctor_min_args, d.ctor_max_args, d.ctor_has_rest))
    }
}

/// Entry on the method-local AVM2 scope stack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeEntry {
    pub ty: VerifierType,
    /// `true` for `pushwith (0x1C)`, `false` for `pushscope (0x30)`.
    pub is_with: bool,
}

impl fmt::Display for ScopeEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_with {
            write!(f, "with({})", self.ty)
        } else {
            write!(f, "{}", self.ty)
        }
    }
}

/// Abstract interpreter frame state at a bytecode point (`docs/spec/03` §1.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifierFrameState {
    pub operand_stack: Vec<VerifierType>,
    pub scope_stack: Vec<ScopeEntry>,
    pub locals: Vec<VerifierType>,
    pub has_activation: bool,
}

/// AS3 static verification type lattice (`docs/spec/03` §1.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifierType {
    Uninit,
    Any, // *
    Object,
    Null,
    Void,
    Int,
    Uint,
    Number,
    Boolean,
    String,
    Class(ResolvedClassId),
    Instance(ResolvedClassId),
    Vector(Box<VerifierType>),
    Function,
    Activation,
}

impl VerifierType {
    /// Returns `true` if this type is a non-nullable AVM2 primitive (`int`, `uint`, `Number`, `Boolean`).
    #[inline]
    pub const fn is_primitive(&self) -> bool {
        matches!(self, Self::Int | Self::Uint | Self::Number | Self::Boolean)
    }

    /// Returns `true` if this type is numeric (`int`, `uint`, `Number`).
    #[inline]
    pub const fn is_numeric(&self) -> bool {
        matches!(self, Self::Int | Self::Uint | Self::Number)
    }

    /// Returns `true` if `null` is a valid inhabitant of this type.
    #[inline]
    pub const fn is_nullable(&self) -> bool {
        matches!(
            self,
            Self::Any
                | Self::Object
                | Self::Null
                | Self::String
                | Self::Class(_)
                | Self::Instance(_)
                | Self::Vector(_)
                | Self::Function
                | Self::Activation
        )
    }

    /// Computes the Least Upper Bound (LUB) of `self` and `other` in the AS3 type lattice.
    ///
    /// Guarantees monotonicity and finite lattice height (cycle-guarded to `MAX_HIERARCHY_DEPTH`),
    /// ensuring fixed-point convergence on any control-flow graph.
    pub fn lub(&self, other: &Self, hierarchy: &dyn ClassHierarchyProvider) -> Self {
        if self == other {
            return self.clone();
        }
        // Top of definite-initialization lattice for locals
        if matches!(self, Self::Uninit) || matches!(other, Self::Uninit) {
            return Self::Uninit;
        }
        // `*` is supertype of every initialized value including `undefined`
        if matches!(self, Self::Any) || matches!(other, Self::Any) {
            return Self::Any;
        }
        // `undefined` (`Void`) joined with any distinct type requires `*` (`Any`)
        if matches!(self, Self::Void) || matches!(other, Self::Void) {
            return Self::Any;
        }
        // `null` joined with any nullable reference type stays that reference type;
        // joined with a non-nullable primitive boxes to `Object`.
        if matches!(self, Self::Null) {
            return if other.is_nullable() {
                other.clone()
            } else {
                Self::Object
            };
        }
        if matches!(other, Self::Null) {
            return if self.is_nullable() {
                self.clone()
            } else {
                Self::Object
            };
        }
        // Distinct numeric types merge to `Number`
        if self.is_numeric() && other.is_numeric() {
            return Self::Number;
        }
        // Nominal class / interface instance LUB
        if let (Self::Instance(c1), Self::Instance(c2)) = (self, other) {
            return lub_instances(c1, c2, hierarchy);
        }
        // `Vector.<T>` is invariant in AS3; distinct element types merge to `Object`.
        // `Class(C1)` vs `Class(C2)` (C1 != C2), primitives vs references, and other distinct
        // non-`Void` types all share `Object` as their AS3 supertype.
        Self::Object
    }
}

impl fmt::Display for VerifierType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Uninit => f.write_str("<uninit>"),
            Self::Any => f.write_str("*"),
            Self::Object => f.write_str("Object"),
            Self::Null => f.write_str("null"),
            Self::Void => f.write_str("void"),
            Self::Int => f.write_str("int"),
            Self::Uint => f.write_str("uint"),
            Self::Number => f.write_str("Number"),
            Self::Boolean => f.write_str("Boolean"),
            Self::String => f.write_str("String"),
            Self::Class(id) => write!(f, "Class<{id}>"),
            Self::Instance(id) => write!(f, "{id}"),
            Self::Vector(elem) => write!(f, "Vector.<{elem}>"),
            Self::Function => f.write_str("Function"),
            Self::Activation => f.write_str("<activation>"),
        }
    }
}

/// Computes the nominal class/interface LCA of two distinct `ResolvedClassId`s.
fn lub_instances(
    c1: &ResolvedClassId,
    c2: &ResolvedClassId,
    hierarchy: &dyn ClassHierarchyProvider,
) -> VerifierType {
    // 1. Collect ancestor chain of c1 (including c1 itself)
    let chain1 = ancestor_chain(c1, hierarchy);
    let chain1_set: FxHashSet<&ResolvedClassId> = chain1.iter().collect();

    // 2. Walk ancestor chain of c2 to find first common superclass
    let chain2 = ancestor_chain(c2, hierarchy);
    let mut class_lca: Option<ResolvedClassId> = None;
    for anc in &chain2 {
        if chain1_set.contains(anc) {
            if !anc.is_object() {
                class_lca = Some(anc.clone());
            }
            break;
        }
    }

    // Check direct interface subtyping (e.g. class implementing interface, or sub-interface extending super-interface)
    let ifaces1 = transitive_interfaces(&chain1, hierarchy);
    let ifaces2 = transitive_interfaces(&chain2, hierarchy);

    if hierarchy.is_interface(c1) && ifaces2.contains(c1) {
        return VerifierType::Instance(c1.clone());
    }
    if hierarchy.is_interface(c2) && ifaces1.contains(c2) {
        return VerifierType::Instance(c2.clone());
    }

    if let Some(lca) = class_lca {
        return VerifierType::Instance(lca);
    }

    // 3. Unique most-specific common interface if no concrete non-Object common superclass exists
    let common_ifaces: Vec<&ResolvedClassId> = ifaces1
        .iter()
        .filter(|iface| ifaces2.contains(*iface))
        .collect();
    if common_ifaces.len() == 1 {
        return VerifierType::Instance(common_ifaces[0].clone());
    }
    if common_ifaces.len() > 1 {
        // Filter out any interface that is a strict super-interface of another common interface
        let mut most_specific: Vec<&ResolvedClassId> = Vec::new();
        for &cand in &common_ifaces {
            let is_strict_super_of_another = common_ifaces.iter().any(|&other| {
                other != cand && transitive_interfaces(std::slice::from_ref(other), hierarchy).contains(cand)
            });
            if !is_strict_super_of_another {
                most_specific.push(cand);
            }
        }
        if most_specific.len() == 1 {
            return VerifierType::Instance(most_specific[0].clone());
        }
    }

    VerifierType::Object
}

fn ancestor_chain(
    start: &ResolvedClassId,
    hierarchy: &dyn ClassHierarchyProvider,
) -> Vec<ResolvedClassId> {
    let mut chain = Vec::with_capacity(8);
    let mut visited = FxHashSet::default();
    let mut current = Some(start.clone());
    while let Some(cur) = current {
        if chain.len() >= MAX_HIERARCHY_DEPTH || !visited.insert(cur.clone()) {
            break;
        }
        let next = if cur.is_object() {
            None
        } else {
            hierarchy.superclass_of(&cur)
        };
        chain.push(cur);
        current = next;
    }
    chain
}

fn transitive_interfaces(
    seeds: &[ResolvedClassId],
    hierarchy: &dyn ClassHierarchyProvider,
) -> FxHashSet<ResolvedClassId> {
    let mut result = FxHashSet::default();
    let mut stack: Vec<ResolvedClassId> = Vec::new();
    for s in seeds {
        for iface in hierarchy.interfaces_of(s) {
            if result.len() < MAX_HIERARCHY_DEPTH && result.insert(iface.clone()) {
                stack.push(iface.clone());
            }
        }
    }
    while let Some(cur) = stack.pop() {
        for parent_iface in hierarchy.interfaces_of(&cur) {
            if result.len() < MAX_HIERARCHY_DEPTH && result.insert(parent_iface.clone()) {
                stack.push(parent_iface.clone());
            }
        }
    }
    result
}

// ============================================================================
// Single-ABC + Flash Player Core Built-In ClassHierarchyProvider
// ============================================================================

/// Default [`ClassHierarchyProvider`] seeded with standard Flash Player / AVM2 built-in class
/// hierarchies and populated from one or more [`AbcFileSnapshot`]s.
#[derive(Debug, Clone)]
pub struct AbcClassHierarchy {
    superclasses: FxHashMap<ResolvedClassId, ResolvedClassId>,
    interfaces: FxHashMap<ResolvedClassId, Vec<ResolvedClassId>>,
    interface_set: FxHashSet<ResolvedClassId>,
    final_classes: FxHashSet<ResolvedClassId>,
    dynamic_classes: FxHashSet<ResolvedClassId>,
}

impl Default for AbcClassHierarchy {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl AbcClassHierarchy {
    /// Creates a hierarchy pre-seeded with the full Flash Player / AVM2 built-in class catalog.
    /// Backed by a `OnceLock` template so repeated instantiation is a cheap map clone.
    pub fn with_builtins() -> Self {
        static TEMPLATE: OnceLock<AbcClassHierarchy> = OnceLock::new();
        TEMPLATE
            .get_or_init(|| {
                let catalog = BuiltinCatalog::global();
                let mut h = Self {
                    superclasses: FxHashMap::with_capacity_and_hasher(
                        catalog.classes_by_id.len(),
                        Default::default(),
                    ),
                    interfaces: FxHashMap::default(),
                    interface_set: FxHashSet::default(),
                    final_classes: FxHashSet::default(),
                    dynamic_classes: FxHashSet::default(),
                };
                for def in catalog.classes_by_id.values() {
                    if def.is_interface {
                        h.register_interface(def.class_id.clone(), def.interfaces.clone());
                    } else if let Some(ref sup) = def.superclass {
                        h.register_class(def.class_id.clone(), sup.clone(), def.interfaces.clone());
                    }
                    if def.is_final {
                        h.final_classes.insert(def.class_id.clone());
                    }
                    if def.is_dynamic {
                        h.dynamic_classes.insert(def.class_id.clone());
                    }
                }
                h
            })
            .clone()
    }

    /// Builds a hierarchy seeded with built-ins plus all classes/interfaces declared in `abc`.
    pub fn from_abc(abc: &AbcFileSnapshot) -> Self {
        let mut h = Self::with_builtins();
        h.add_abc(abc);
        h
    }

    /// Registers a class and its superclass + directly implemented interfaces.
    pub fn register_class(
        &mut self,
        class_id: ResolvedClassId,
        superclass: ResolvedClassId,
        interfaces: Vec<ResolvedClassId>,
    ) {
        self.interface_set.remove(&class_id);
        self.superclasses.insert(class_id.clone(), superclass);
        if !interfaces.is_empty() {
            self.interfaces.insert(class_id, interfaces);
        } else {
            self.interfaces.remove(&class_id);
        }
    }

    /// Registers an interface and its directly extended super-interfaces.
    pub fn register_interface(
        &mut self,
        iface_id: ResolvedClassId,
        super_interfaces: Vec<ResolvedClassId>,
    ) {
        self.superclasses.remove(&iface_id);
        self.interface_set.insert(iface_id.clone());
        if !super_interfaces.is_empty() {
            self.interfaces.insert(iface_id, super_interfaces);
        } else {
            self.interfaces.remove(&iface_id);
        }
    }

    /// Removes a user-defined class or interface from this hierarchy, restoring any shadowed
    /// Flash Player built-in definition if `class_id` collided with a built-in QName.
    pub fn unregister_class(&mut self, class_id: &ResolvedClassId) {
        self.superclasses.remove(class_id);
        self.interfaces.remove(class_id);
        self.interface_set.remove(class_id);
        self.final_classes.remove(class_id);
        self.dynamic_classes.remove(class_id);
        if let Some(def) = BuiltinCatalog::global().get_class(class_id) {
            if def.is_interface {
                self.register_interface(def.class_id.clone(), def.interfaces.clone());
            } else if let Some(ref sup) = def.superclass {
                self.register_class(def.class_id.clone(), sup.clone(), def.interfaces.clone());
            }
            if def.is_final {
                self.final_classes.insert(def.class_id.clone());
            }
            if def.is_dynamic {
                self.dynamic_classes.insert(def.class_id.clone());
            }
        }
    }

    /// Registers all classes and interfaces defined in `abc`.
    pub fn add_abc(&mut self, abc: &AbcFileSnapshot) {
        let mut local_defined: FxHashSet<ResolvedClassId> = FxHashSet::default();
        for inst in &abc.instances {
            if let Some(cid) = resolve_multiname_to_class_id(abc, inst.name) {
                local_defined.insert(cid);
            }
        }
        let pick_known = |h: &Self, cands: Vec<ResolvedClassId>| -> Option<ResolvedClassId> {
            for c in &cands {
                if local_defined.contains(c)
                    || h.superclasses.contains_key(c)
                    || h.interface_set.contains(c)
                    || c.is_object()
                {
                    return Some(c.clone());
                }
            }
            cands.into_iter().next()
        };

        for inst in &abc.instances {
            let Some(class_id) = resolve_multiname_to_class_id(abc, inst.name) else {
                continue;
            };
            let ifaces: Vec<ResolvedClassId> = inst
                .interfaces
                .iter()
                .filter_map(|&idx| pick_known(self, resolve_multiname_candidates(abc, idx)))
                .collect();
            if inst.flags.contains(InstanceFlags::CLASS_FINAL) {
                self.final_classes.insert(class_id.clone());
            }
            if !inst.flags.contains(InstanceFlags::CLASS_SEALED) {
                self.dynamic_classes.insert(class_id.clone());
            }
            if inst.flags.contains(InstanceFlags::CLASS_INTERFACE) {
                self.register_interface(class_id, ifaces);
            } else {
                let super_id = if inst.super_name != 0 {
                    pick_known(self, resolve_multiname_candidates(abc, inst.super_name))
                        .unwrap_or_else(|| ResolvedClassId::new("", "Object"))
                } else {
                    ResolvedClassId::new("", "Object")
                };
                self.register_class(class_id, super_id, ifaces);
            }
        }
    }
}

impl ClassHierarchyProvider for AbcClassHierarchy {
    fn superclass_of(&self, class_id: &ResolvedClassId) -> Option<ResolvedClassId> {
        self.superclasses.get(class_id).cloned()
    }

    fn interfaces_of(&self, class_id: &ResolvedClassId) -> &[ResolvedClassId] {
        self.interfaces
            .get(class_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn is_interface(&self, class_id: &ResolvedClassId) -> bool {
        self.interface_set.contains(class_id)
    }

    fn is_final_class(&self, class_id: &ResolvedClassId) -> bool {
        self.final_classes.contains(class_id)
            || BuiltinCatalog::global()
                .get_class(class_id)
                .is_some_and(|d| d.is_final)
    }

    fn is_dynamic_class(&self, class_id: &ResolvedClassId) -> bool {
        class_id.is_object()
            || self.dynamic_classes.contains(class_id)
            || BuiltinCatalog::global()
                .get_class(class_id)
                .is_some_and(|d| d.is_dynamic)
    }
}

// ============================================================================
// Multiname -> ResolvedClassId / VerifierType Resolution Helpers
// ============================================================================

/// Enumerates all candidate [`ResolvedClassId`]s for a `QName` or multi-namespace `Multiname`
/// (e.g. `super_name`, `interfaces[i]`, or type annotation compiled with open package imports).
///
/// For non-builtin names in a `Multiname` `ns_set`, non-empty package/explicit namespaces are
/// ordered ahead of the empty root package `""` so same-package & imported classes resolve first.
pub fn resolve_multiname_candidates(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
) -> Vec<ResolvedClassId> {
    if mn_idx == 0 {
        return Vec::new();
    }
    let Some(mn) = abc.cpool.get_multiname(mn_idx).ok().flatten() else {
        return Vec::new();
    };
    match mn {
        MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
            let name_str = abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .map(|s| s.as_str())
                .unwrap_or("*");
            if *ns == 0 {
                return vec![ResolvedClassId::new("", name_str)];
            }
            let Some(ns_info) = abc.cpool.get_namespace(*ns).ok().flatten() else {
                return Vec::new();
            };
            let uri_str = abc
                .cpool
                .get_string(ns_info.name)
                .ok()
                .flatten()
                .map(|s| s.as_str())
                .unwrap_or("");
            if ns_info.kind == NamespaceKind::PrivateNs {
                vec![ResolvedClassId::new_private(
                    uri_str,
                    name_str,
                    abc.abc_id,
                    *ns,
                )]
            } else {
                vec![ResolvedClassId::new(uri_str, name_str)]
            }
        }
        MultinameInfo::Multiname { name, ns_set } | MultinameInfo::MultinameA { name, ns_set } => {
            let name_str = abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .map(|s| s.as_str())
                .unwrap_or("*");
            let Some(set) = abc.cpool.get_ns_set(*ns_set).ok().flatten() else {
                return Vec::new();
            };
            let is_root_builtin = matches!(
                name_str,
                "Object"
                    | "Array"
                    | "String"
                    | "Number"
                    | "int"
                    | "uint"
                    | "Boolean"
                    | "Function"
                    | "Class"
                    | "XML"
                    | "XMLList"
                    | "RegExp"
                    | "Date"
                    | "Math"
                    | "Error"
                    | "ArgumentError"
                    | "DefinitionError"
                    | "EvalError"
                    | "RangeError"
                    | "ReferenceError"
                    | "SecurityError"
                    | "SyntaxError"
                    | "TypeError"
                    | "URIError"
                    | "VerifyError"
            );
            let mut non_empty = Vec::new();
            let mut root_cands = Vec::new();
            for &ns_idx in set.as_slice() {
                let cid = if ns_idx == 0 {
                    ResolvedClassId::new("", name_str)
                } else if let Some(ns_info) = abc.cpool.get_namespace(ns_idx).ok().flatten() {
                    let uri_str = abc
                        .cpool
                        .get_string(ns_info.name)
                        .ok()
                        .flatten()
                        .map(|s| s.as_str())
                        .unwrap_or("");
                    if ns_info.kind == NamespaceKind::PrivateNs {
                        ResolvedClassId::new_private(uri_str, name_str, abc.abc_id, ns_idx)
                    } else {
                        ResolvedClassId::new(uri_str, name_str)
                    }
                } else {
                    continue;
                };
                if cid.ns_uri.is_empty() && cid.private_discriminator.is_none() {
                    if !root_cands.contains(&cid) {
                        root_cands.push(cid);
                    }
                } else if !non_empty.contains(&cid) {
                    non_empty.push(cid);
                }
            }
            if is_root_builtin {
                root_cands.extend(non_empty);
                root_cands
            } else {
                non_empty.extend(root_cands);
                non_empty
            }
        }
        _ => Vec::new(),
    }
}

/// Resolves a `QName` or `Multiname` constant pool index into its best single-ABC [`ResolvedClassId`].
pub fn resolve_multiname_to_class_id(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
) -> Option<ResolvedClassId> {
    resolve_multiname_candidates(abc, mn_idx).into_iter().next()
}

/// Resolves an AVM2 type multiname index (`0` = `*`) to its canonical [`VerifierType`],
/// including primitive types, `Object`, `Function`, `Vector.<T>` (nested `TypeName`), and nominal classes.
pub fn resolve_type_multiname(abc: &AbcFileSnapshot, mn_idx: u32) -> VerifierType {
    resolve_type_multiname_depth(abc, mn_idx, 0)
}

fn resolve_type_multiname_depth(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
    depth: usize,
) -> VerifierType {
    if mn_idx == 0 || depth >= MAX_TYPENAME_DEPTH {
        return VerifierType::Any;
    }
    let Ok(Some(mn)) = abc.cpool.get_multiname(mn_idx) else {
        return VerifierType::Any;
    };
    if let MultinameInfo::TypeName { qname, params } = mn {
        if let Some(base) = resolve_multiname_to_class_id(abc, *qname) {
            if base.name.as_ref() == "Vector" && params.len() == 1 {
                let elem = resolve_type_multiname_depth(abc, params[0], depth + 1);
                return VerifierType::Vector(Box::new(elem));
            }
            return VerifierType::Instance(base);
        }
        return VerifierType::Object;
    }

    // Zero-allocation fast path for unattributed public/builtin primitives & `Object`/`String`/`Array`
    match mn {
        MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
            let is_root_non_private = if *ns == 0 {
                true
            } else if let Ok(Some(ns_info)) = abc.cpool.get_namespace(*ns) {
                ns_info.kind != NamespaceKind::PrivateNs
                    && abc
                        .cpool
                        .get_string(ns_info.name)
                        .ok()
                        .flatten()
                        .map_or(true, |u| u.is_empty())
            } else {
                false
            };
            if is_root_non_private {
                let name_str = abc
                    .cpool
                    .get_string(*name)
                    .ok()
                    .flatten()
                    .map(|s| s.as_str())
                    .unwrap_or("*");
                match name_str {
                    "*" => return VerifierType::Any,
                    "Object" => return VerifierType::Object,
                    "void" => return VerifierType::Void,
                    "int" => return VerifierType::Int,
                    "uint" => return VerifierType::Uint,
                    "Number" => return VerifierType::Number,
                    "Boolean" => return VerifierType::Boolean,
                    "String" => return VerifierType::String,
                    "Function" => return VerifierType::Function,
                    "Array" => return VerifierType::Instance(ResolvedClassId::array()),
                    _ => {}
                }
            }
        }
        MultinameInfo::Multiname { name, ns_set } | MultinameInfo::MultinameA { name, ns_set } => {
            let has_root_public = abc
                .cpool
                .get_ns_set(*ns_set)
                .ok()
                .flatten()
                .is_some_and(|set| {
                    set.as_slice().iter().any(|&ns_idx| {
                        ns_idx == 0
                            || abc
                                .cpool
                                .get_namespace(ns_idx)
                                .ok()
                                .flatten()
                                .is_some_and(|ns_info| {
                                    ns_info.kind == NamespaceKind::PackageNamespace
                                        && abc
                                            .cpool
                                            .get_string(ns_info.name)
                                            .ok()
                                            .flatten()
                                            .map_or(true, |u| u.is_empty())
                                })
                    })
                });
            if has_root_public {
                let name_str = abc
                    .cpool
                    .get_string(*name)
                    .ok()
                    .flatten()
                    .map(|s| s.as_str())
                    .unwrap_or("*");
                match name_str {
                    "*" => return VerifierType::Any,
                    "Object" => return VerifierType::Object,
                    "void" => return VerifierType::Void,
                    "int" => return VerifierType::Int,
                    "uint" => return VerifierType::Uint,
                    "Number" => return VerifierType::Number,
                    "Boolean" => return VerifierType::Boolean,
                    "String" => return VerifierType::String,
                    "Function" => return VerifierType::Function,
                    "Array" => return VerifierType::Instance(ResolvedClassId::array()),
                    _ => {}
                }
            }
        }
        _ => {}
    }

    let Some(class_id) = resolve_multiname_to_class_id(abc, mn_idx) else {
        return VerifierType::Any;
    };
    VerifierType::Instance(class_id)
}
