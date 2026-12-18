//! Flash Player / AVM2 Core Built-In API Standard Library Stub Catalog (`OnceLock`-cached).
//!
//! Provides $O(1)$, zero-allocation read-only access to the standard Flash Player root
//! `ApplicationDomain` type hierarchy, constructors, properties, constants, methods, and
//! package-level functions across top-level (`""`), `__AS3__.vec`, `flash.display`,
//! `flash.events`, `flash.utils`, `flash.net`, `flash.text`, `flash.geom`, `flash.system`,
//! `flash.ui`, `flash.media`, `flash.filters`, `flash.errors`, and `flash.external`.

use crate::pool::NamespaceKind;
use crate::verify::hierarchy::{ResolvedClassId, VerifierType};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::{smallvec, SmallVec};
use std::sync::{Arc, OnceLock};

/// Classification of an external / built-in class or script member.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExternalMemberKind {
    Slot,
    Const,
    Method,
    Getter,
    Setter,
}

/// Canonical signature of a class trait or package-level function in an external `ApplicationDomain`
/// or the Flash Player built-in root domain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalMemberSig {
    pub name: Arc<str>,
    pub ns_uri: Arc<str>,
    pub ns_kind: NamespaceKind,
    pub kind: ExternalMemberKind,
    pub is_static: bool,
    pub is_final: bool,
    pub value_or_return_type: VerifierType,
    pub param_types: SmallVec<[VerifierType; 4]>,
    /// Minimum required arguments (accounting for optional defaults).
    pub min_args: u32,
    /// `true` when the method accepts `...rest` / `arguments`.
    pub has_rest: bool,
}

impl ExternalMemberSig {
    /// Maximum formal arguments (`u32::MAX` when `has_rest` is `true`).
    #[inline]
    pub fn max_args(&self) -> u32 {
        if self.has_rest {
            u32::MAX
        } else {
            self.param_types.len() as u32
        }
    }

    /// Returns `true` if `arg_count` is legally accepted by this method signature.
    #[inline]
    pub fn accepts_arg_count(&self, arg_count: u32) -> bool {
        arg_count >= self.min_args && (self.has_rest || (arg_count as usize) <= self.param_types.len())
    }
}

/// Aggregated property/method resolution across dual `Getter`/`Setter` traits and inheritance chains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedPropertyLookup {
    /// Primary signature (prefers `Slot | Const | Getter | Method` over `Setter`).
    pub primary_sig: ExternalMemberSig,
    /// Value type produced when reading this property (`Function` for a method tear-off).
    pub read_type: VerifierType,
    pub is_readable: bool,
    pub is_writable: bool,
    pub is_callable_method: bool,
    pub declaring_class: ResolvedClassId,
}

impl ResolvedPropertyLookup {
    /// Aggregates a slice of same-name trait signatures on `declaring_class` (solving AS3
    /// Getter+Setter pair ordering).
    pub fn from_sigs(
        declaring_class: ResolvedClassId,
        sigs: &[ExternalMemberSig],
    ) -> Option<Self> {
        if sigs.is_empty() {
            return None;
        }
        let mut read_sig: Option<&ExternalMemberSig> = None;
        let mut write_sig: Option<&ExternalMemberSig> = None;
        let mut method_sig: Option<&ExternalMemberSig> = None;

        for s in sigs {
            match s.kind {
                ExternalMemberKind::Slot => {
                    read_sig.get_or_insert(s);
                    write_sig.get_or_insert(s);
                }
                ExternalMemberKind::Const => {
                    read_sig.get_or_insert(s);
                }
                ExternalMemberKind::Getter => {
                    read_sig.get_or_insert(s);
                }
                ExternalMemberKind::Setter => {
                    write_sig.get_or_insert(s);
                }
                ExternalMemberKind::Method => {
                    method_sig.get_or_insert(s);
                    read_sig.get_or_insert(s);
                }
            }
        }

        let primary = method_sig.or(read_sig).or(write_sig)?.clone();
        let is_readable = read_sig.is_some() || method_sig.is_some();
        let is_writable = write_sig.is_some();
        let read_type = if method_sig.is_some() {
            VerifierType::Function
        } else if let Some(rs) = read_sig {
            rs.value_or_return_type.clone()
        } else if let Some(ws) = write_sig {
            ws.param_types.first().cloned().unwrap_or(VerifierType::Any)
        } else {
            VerifierType::Any
        };
        let is_callable_method = method_sig.is_some()
            || matches!(
                read_type,
                VerifierType::Function | VerifierType::Any | VerifierType::Object | VerifierType::Class(_)
            );

        Some(Self {
            primary_sig: primary,
            read_type,
            is_readable,
            is_writable,
            is_callable_method,
            declaring_class,
        })
    }
}

/// Standard Flash Player built-in class or interface definition.
#[derive(Debug, Clone)]
pub struct BuiltinClassDef {
    pub class_id: ResolvedClassId,
    pub qname: Arc<str>,
    pub superclass: Option<ResolvedClassId>,
    pub interfaces: Vec<ResolvedClassId>,
    pub is_interface: bool,
    pub is_final: bool,
    pub is_dynamic: bool,
    /// `true` when the class's full public API surface is modeled in `BuiltinCatalog`;
    /// `false` for thin stub classes (prevents false positives on rarely used Flash APIs).
    pub has_complete_members: bool,
    pub ctor_min_args: u32,
    pub ctor_max_args: u32,
    pub ctor_has_rest: bool,
    pub instance_members: FxHashMap<Arc<str>, Vec<ExternalMemberSig>>,
    pub static_members: FxHashMap<Arc<str>, Vec<ExternalMemberSig>>,
}

/// Process-wide immutable Flash Player / AVM2 built-in root `ApplicationDomain` catalog.
#[derive(Debug)]
pub struct BuiltinCatalog {
    pub classes_by_id: FxHashMap<ResolvedClassId, BuiltinClassDef>,
    pub classes_by_qname: FxHashMap<Arc<str>, ResolvedClassId>,
    pub short_name_to_packages: FxHashMap<Arc<str>, SmallVec<[Arc<str>; 2]>>,
    pub package_functions: FxHashMap<(Arc<str>, Arc<str>), ExternalMemberSig>,
    pub package_consts: FxHashMap<(Arc<str>, Arc<str>), VerifierType>,
    pub package_uris: FxHashSet<Arc<str>>,
}

impl BuiltinCatalog {
    /// Returns the process-wide `OnceLock`-cached immutable [`BuiltinCatalog`] in $O(1)$.
    #[inline]
    pub fn global() -> &'static Self {
        static CATALOG: OnceLock<BuiltinCatalog> = OnceLock::new();
        CATALOG.get_or_init(build_flash_player_builtin_catalog)
    }

    #[inline]
    pub fn get_class(&self, class_id: &ResolvedClassId) -> Option<&BuiltinClassDef> {
        if class_id.private_discriminator.is_some() {
            return None;
        }
        self.classes_by_id.get(class_id)
    }

    #[inline]
    pub fn resolve_qname(&self, qname: &str) -> Option<&ResolvedClassId> {
        self.classes_by_qname.get(qname)
    }

    #[inline]
    pub fn has_class(&self, class_id: &ResolvedClassId) -> bool {
        self.get_class(class_id).is_some()
    }

    #[inline]
    pub fn has_package(&self, pkg_uri: &str) -> bool {
        self.package_uris.contains(pkg_uri)
    }

    pub fn has_package_symbol(&self, pkg_uri: &str, sym_name: &str) -> bool {
        let qname_key = if pkg_uri.is_empty() {
            sym_name.to_owned()
        } else {
            format!("{pkg_uri}.{sym_name}")
        };
        if self.classes_by_qname.contains_key(qname_key.as_str()) {
            return true;
        }
        let pair = (Arc::from(pkg_uri), Arc::from(sym_name));
        self.package_functions.contains_key(&pair) || self.package_consts.contains_key(&pair)
    }

    pub fn packages_for_short_name(&self, short_name: &str) -> SmallVec<[Arc<str>; 2]> {
        self.short_name_to_packages
            .get(short_name)
            .cloned()
            .unwrap_or_default()
    }

    pub fn resolve_package_function(&self, pkg_uri: &str, fn_name: &str) -> Option<&ExternalMemberSig> {
        let pair = (Arc::from(pkg_uri), Arc::from(fn_name));
        self.package_functions.get(&pair)
    }

    pub fn resolve_package_const(&self, pkg_uri: &str, const_name: &str) -> Option<VerifierType> {
        let pair = (Arc::from(pkg_uri), Arc::from(const_name));
        self.package_consts.get(&pair).cloned()
    }

    /// Resolves a member (`member_name`, `is_static`) on `class_id` by walking the built-in
    /// superclass & interface chain.
    pub fn resolve_member(
        &self,
        class_id: &ResolvedClassId,
        member_name: &str,
        is_static: bool,
    ) -> Option<ResolvedPropertyLookup> {
        if class_id.private_discriminator.is_some() {
            return None;
        }
        let mut cur = Some(class_id.clone());
        let mut visited = FxHashSet::default();
        let mut depth = 0usize;
        let mut merged_sigs: Vec<ExternalMemberSig> = Vec::new();
        let mut declaring: Option<ResolvedClassId> = None;

        while let Some(cid) = cur {
            if depth >= 32 || !visited.insert(cid.clone()) {
                break;
            }
            depth += 1;
            let Some(def) = self.classes_by_id.get(&cid) else {
                break;
            };
            let table = if is_static {
                &def.static_members
            } else {
                &def.instance_members
            };
            if let Some(sigs) = table.get(member_name) {
                if declaring.is_none() {
                    declaring = Some(cid.clone());
                }
                for s in sigs {
                    if !merged_sigs.iter().any(|e| e.kind == s.kind) {
                        merged_sigs.push(s.clone());
                    }
                }
                // Stop once we have both read & write (or a method / static member)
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
                if is_static || (has_read && has_write) || merged_sigs.iter().any(|s| s.kind == ExternalMemberKind::Method) {
                    break;
                }
            }
            if is_static {
                // Static members are not inherited in AS3; check Class/Object meta-properties
                if merged_sigs.is_empty() {
                    if let Some(cls_def) = self.classes_by_id.get(&ResolvedClassId::new("", "Class")) {
                        if let Some(sigs) = cls_def.instance_members.get(member_name) {
                            return ResolvedPropertyLookup::from_sigs(cls_def.class_id.clone(), sigs);
                        }
                    }
                    if let Some(obj_def) = self.classes_by_id.get(&ResolvedClassId::new("", "Object")) {
                        if let Some(sigs) = obj_def.instance_members.get(member_name) {
                            return ResolvedPropertyLookup::from_sigs(obj_def.class_id.clone(), sigs);
                        }
                    }
                }
                break;
            }
            cur = def.superclass.clone();
        }

        if let Some(decl) = declaring {
            return ResolvedPropertyLookup::from_sigs(decl, &merged_sigs);
        }

        // Check implemented interfaces for interface-typed receivers
        if !is_static {
            if let Some(def) = self.classes_by_id.get(class_id) {
                for iface in &def.interfaces {
                    if let Some(found) = self.resolve_member(iface, member_name, false) {
                        return Some(found);
                    }
                }
            }
        }
        None
    }
}

// Compile-time `Send + Sync` guarantee
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BuiltinCatalog>();
    assert_send_sync::<BuiltinClassDef>();
    assert_send_sync::<ExternalMemberSig>();
    assert_send_sync::<ResolvedPropertyLookup>();
};

// ============================================================================
// Declarative Catalog Builder Helpers
// ============================================================================

fn inst(pkg: &str, name: &str) -> VerifierType {
    if pkg.is_empty() {
        match name {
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
    VerifierType::Instance(ResolvedClassId::new(pkg, name))
}

struct ClassBuilder {
    def: BuiltinClassDef,
}

impl ClassBuilder {
    fn class(pkg: &str, name: &str, super_pkg: &str, super_name: &str) -> Self {
        let class_id = ResolvedClassId::new(pkg, name);
        let qname: Arc<str> = if pkg.is_empty() {
            Arc::from(name)
        } else {
            Arc::from(format!("{pkg}.{name}"))
        };
        let superclass = if pkg.is_empty() && name == "Object" {
            None
        } else {
            Some(ResolvedClassId::new(super_pkg, super_name))
        };
        Self {
            def: BuiltinClassDef {
                class_id,
                qname,
                superclass,
                interfaces: Vec::new(),
                is_interface: false,
                is_final: false,
                is_dynamic: false,
                has_complete_members: false,
                ctor_min_args: 0,
                ctor_max_args: 0,
                ctor_has_rest: false,
                instance_members: FxHashMap::default(),
                static_members: FxHashMap::default(),
            },
        }
    }

    fn interface(pkg: &str, name: &str) -> Self {
        let mut b = Self::class(pkg, name, "", "Object");
        b.def.superclass = None;
        b.def.is_interface = true;
        b
    }

    fn final_cls(mut self) -> Self {
        self.def.is_final = true;
        self
    }

    fn dynamic_cls(mut self) -> Self {
        self.def.is_dynamic = true;
        self
    }

    fn complete(mut self) -> Self {
        self.def.has_complete_members = true;
        self
    }

    fn implements(mut self, pkg: &str, name: &str) -> Self {
        self.def.interfaces.push(ResolvedClassId::new(pkg, name));
        self
    }

    fn ctor(mut self, min_args: u32, max_args: u32) -> Self {
        self.def.ctor_min_args = min_args;
        self.def.ctor_max_args = max_args;
        self.def.ctor_has_rest = false;
        self
    }

    fn ctor_rest(mut self, min_args: u32) -> Self {
        self.def.ctor_min_args = min_args;
        self.def.ctor_max_args = u32::MAX;
        self.def.ctor_has_rest = true;
        self
    }

    /// Read-write property (getter + setter).
    fn prop(mut self, name: &str, ty: VerifierType) -> Self {
        let k: Arc<str> = Arc::from(name);
        let bucket = self.def.instance_members.entry(k.clone()).or_default();
        bucket.push(ExternalMemberSig {
            name: k.clone(),
            ns_uri: Arc::from(""),
            ns_kind: NamespaceKind::PackageNamespace,
            kind: ExternalMemberKind::Getter,
            is_static: false,
            is_final: false,
            value_or_return_type: ty.clone(),
            param_types: SmallVec::new(),
            min_args: 0,
            has_rest: false,
        });
        bucket.push(ExternalMemberSig {
            name: k,
            ns_uri: Arc::from(""),
            ns_kind: NamespaceKind::PackageNamespace,
            kind: ExternalMemberKind::Setter,
            is_static: false,
            is_final: false,
            value_or_return_type: VerifierType::Void,
            param_types: smallvec![ty],
            min_args: 1,
            has_rest: false,
        });
        self
    }

    /// Read-only getter property.
    fn ro(mut self, name: &str, ty: VerifierType) -> Self {
        let k: Arc<str> = Arc::from(name);
        self.def
            .instance_members
            .entry(k.clone())
            .or_default()
            .push(ExternalMemberSig {
                name: k,
                ns_uri: Arc::from(""),
                ns_kind: NamespaceKind::PackageNamespace,
                kind: ExternalMemberKind::Getter,
                is_static: false,
                is_final: false,
                value_or_return_type: ty,
                param_types: SmallVec::new(),
                min_args: 0,
                has_rest: false,
            });
        self
    }

    /// Public mutable slot field.
    fn field(mut self, name: &str, ty: VerifierType) -> Self {
        let k: Arc<str> = Arc::from(name);
        self.def
            .instance_members
            .entry(k.clone())
            .or_default()
            .push(ExternalMemberSig {
                name: k,
                ns_uri: Arc::from(""),
                ns_kind: NamespaceKind::PackageNamespace,
                kind: ExternalMemberKind::Slot,
                is_static: false,
                is_final: false,
                value_or_return_type: ty,
                param_types: SmallVec::new(),
                min_args: 0,
                has_rest: false,
            });
        self
    }

    fn method(
        mut self,
        name: &str,
        params: &[VerifierType],
        min_args: u32,
        ret: VerifierType,
    ) -> Self {
        let k: Arc<str> = Arc::from(name);
        self.def
            .instance_members
            .entry(k.clone())
            .or_default()
            .push(ExternalMemberSig {
                name: k,
                ns_uri: Arc::from(""),
                ns_kind: NamespaceKind::PackageNamespace,
                kind: ExternalMemberKind::Method,
                is_static: false,
                is_final: false,
                value_or_return_type: ret,
                param_types: params.iter().cloned().collect(),
                min_args,
                has_rest: false,
            });
        self
    }

    fn method_rest(mut self, name: &str, min_args: u32, ret: VerifierType) -> Self {
        let k: Arc<str> = Arc::from(name);
        self.def
            .instance_members
            .entry(k.clone())
            .or_default()
            .push(ExternalMemberSig {
                name: k,
                ns_uri: Arc::from(""),
                ns_kind: NamespaceKind::PackageNamespace,
                kind: ExternalMemberKind::Method,
                is_static: false,
                is_final: false,
                value_or_return_type: ret,
                param_types: SmallVec::new(),
                min_args,
                has_rest: true,
            });
        self
    }

    fn sconst(mut self, name: &str, ty: VerifierType) -> Self {
        let k: Arc<str> = Arc::from(name);
        self.def
            .static_members
            .entry(k.clone())
            .or_default()
            .push(ExternalMemberSig {
                name: k,
                ns_uri: Arc::from(""),
                ns_kind: NamespaceKind::PackageNamespace,
                kind: ExternalMemberKind::Const,
                is_static: true,
                is_final: false,
                value_or_return_type: ty,
                param_types: SmallVec::new(),
                min_args: 0,
                has_rest: false,
            });
        self
    }

    fn sconsts(mut self, names: &[&str], ty: VerifierType) -> Self {
        for &n in names {
            self = self.sconst(n, ty.clone());
        }
        self
    }

    fn sprop(mut self, name: &str, ty: VerifierType) -> Self {
        let k: Arc<str> = Arc::from(name);
        let bucket = self.def.static_members.entry(k.clone()).or_default();
        bucket.push(ExternalMemberSig {
            name: k.clone(),
            ns_uri: Arc::from(""),
            ns_kind: NamespaceKind::PackageNamespace,
            kind: ExternalMemberKind::Getter,
            is_static: true,
            is_final: false,
            value_or_return_type: ty.clone(),
            param_types: SmallVec::new(),
            min_args: 0,
            has_rest: false,
        });
        bucket.push(ExternalMemberSig {
            name: k,
            ns_uri: Arc::from(""),
            ns_kind: NamespaceKind::PackageNamespace,
            kind: ExternalMemberKind::Setter,
            is_static: true,
            is_final: false,
            value_or_return_type: VerifierType::Void,
            param_types: smallvec![ty],
            min_args: 1,
            has_rest: false,
        });
        self
    }

    fn sro(mut self, name: &str, ty: VerifierType) -> Self {
        let k: Arc<str> = Arc::from(name);
        self.def
            .static_members
            .entry(k.clone())
            .or_default()
            .push(ExternalMemberSig {
                name: k,
                ns_uri: Arc::from(""),
                ns_kind: NamespaceKind::PackageNamespace,
                kind: ExternalMemberKind::Getter,
                is_static: true,
                is_final: false,
                value_or_return_type: ty,
                param_types: SmallVec::new(),
                min_args: 0,
                has_rest: false,
            });
        self
    }

    fn smethod(
        mut self,
        name: &str,
        params: &[VerifierType],
        min_args: u32,
        ret: VerifierType,
    ) -> Self {
        let k: Arc<str> = Arc::from(name);
        self.def
            .static_members
            .entry(k.clone())
            .or_default()
            .push(ExternalMemberSig {
                name: k,
                ns_uri: Arc::from(""),
                ns_kind: NamespaceKind::PackageNamespace,
                kind: ExternalMemberKind::Method,
                is_static: true,
                is_final: false,
                value_or_return_type: ret,
                param_types: params.iter().cloned().collect(),
                min_args,
                has_rest: false,
            });
        self
    }

    fn smethod_rest(mut self, name: &str, min_args: u32, ret: VerifierType) -> Self {
        let k: Arc<str> = Arc::from(name);
        self.def
            .static_members
            .entry(k.clone())
            .or_default()
            .push(ExternalMemberSig {
                name: k,
                ns_uri: Arc::from(""),
                ns_kind: NamespaceKind::PackageNamespace,
                kind: ExternalMemberKind::Method,
                is_static: true,
                is_final: false,
                value_or_return_type: ret,
                param_types: SmallVec::new(),
                min_args,
                has_rest: true,
            });
        self
    }

    fn build(self) -> BuiltinClassDef {
        self.def
    }
}

struct CatalogBuilder {
    classes_by_id: FxHashMap<ResolvedClassId, BuiltinClassDef>,
    classes_by_qname: FxHashMap<Arc<str>, ResolvedClassId>,
    short_name_to_packages: FxHashMap<Arc<str>, SmallVec<[Arc<str>; 2]>>,
    package_functions: FxHashMap<(Arc<str>, Arc<str>), ExternalMemberSig>,
    package_consts: FxHashMap<(Arc<str>, Arc<str>), VerifierType>,
    package_uris: FxHashSet<Arc<str>>,
}

impl CatalogBuilder {
    fn new() -> Self {
        let mut package_uris = FxHashSet::default();
        for &pkg in crate::index::BUILTIN_PACKAGE_URIS {
            package_uris.insert(Arc::from(pkg));
        }
        package_uris.insert(Arc::from(""));
        Self {
            classes_by_id: FxHashMap::default(),
            classes_by_qname: FxHashMap::default(),
            short_name_to_packages: FxHashMap::default(),
            package_functions: FxHashMap::default(),
            package_consts: FxHashMap::default(),
            package_uris,
        }
    }

    fn add(&mut self, b: ClassBuilder) {
        let def = b.build();
        let cid = def.class_id.clone();
        self.package_uris.insert(Arc::clone(&cid.ns_uri));
        self.classes_by_qname.insert(Arc::clone(&def.qname), cid.clone());
        let pkgs = self
            .short_name_to_packages
            .entry(Arc::clone(&cid.name))
            .or_default();
        if !pkgs.contains(&cid.ns_uri) {
            pkgs.push(Arc::clone(&cid.ns_uri));
        }
        self.classes_by_id.insert(cid, def);
    }

    fn add_pkg_fn(
        &mut self,
        pkg: &str,
        name: &str,
        params: &[VerifierType],
        min_args: u32,
        has_rest: bool,
        ret: VerifierType,
    ) {
        let p: Arc<str> = Arc::from(pkg);
        let n: Arc<str> = Arc::from(name);
        self.package_uris.insert(Arc::clone(&p));
        let pkgs = self.short_name_to_packages.entry(Arc::clone(&n)).or_default();
        if !pkgs.contains(&p) {
            pkgs.push(Arc::clone(&p));
        }
        self.package_functions.insert(
            (Arc::clone(&p), Arc::clone(&n)),
            ExternalMemberSig {
                name: n,
                ns_uri: p,
                ns_kind: NamespaceKind::PackageNamespace,
                kind: ExternalMemberKind::Method,
                is_static: true,
                is_final: true,
                value_or_return_type: ret,
                param_types: params.iter().cloned().collect(),
                min_args,
                has_rest,
            },
        );
    }

    fn add_pkg_const(&mut self, pkg: &str, name: &str, ty: VerifierType) {
        let p: Arc<str> = Arc::from(pkg);
        let n: Arc<str> = Arc::from(name);
        self.package_uris.insert(Arc::clone(&p));
        self.package_consts.insert((p, n), ty);
    }

    fn finish(self) -> BuiltinCatalog {
        BuiltinCatalog {
            classes_by_id: self.classes_by_id,
            classes_by_qname: self.classes_by_qname,
            short_name_to_packages: self.short_name_to_packages,
            package_functions: self.package_functions,
            package_consts: self.package_consts,
            package_uris: self.package_uris,
        }
    }
}

#[allow(clippy::cloned_ref_to_slice_refs)]
fn build_flash_player_builtin_catalog() -> BuiltinCatalog {
    use VerifierType as T;
    let mut c = CatalogBuilder::new();

    // ========================================================================
    // 1. Top-level ("") & __AS3__.vec
    // ========================================================================
    c.add(
        ClassBuilder::class("", "Object", "", "Object")
            .dynamic_cls()
            .ctor(0, 1)
            .method("toString", &[], 0, T::String)
            .method("toLocaleString", &[], 0, T::String)
            .method("valueOf", &[], 0, T::Object)
            .method("hasOwnProperty", &[T::String], 1, T::Boolean)
            .method("isPrototypeOf", &[T::Object], 1, T::Boolean)
            .method("propertyIsEnumerable", &[T::String], 1, T::Boolean)
            .method("setPropertyIsEnumerable", &[T::String, T::Boolean], 1, T::Void)
            .field("constructor", T::Any)
            .sro("prototype", T::Object)
            .sro("length", T::Int),
    );
    c.add(
        ClassBuilder::class("", "Class", "", "Object")
            .dynamic_cls()
            .ro("prototype", T::Any),
    );
    c.add(
        ClassBuilder::class("", "Function", "", "Object")
            .dynamic_cls()
            .ro("length", T::Int)
            .prop("prototype", T::Any)
            .method_rest("call", 0, T::Any)
            .method("apply", &[T::Any, T::Any], 0, T::Any),
    );
    c.add(
        ClassBuilder::class("", "Array", "", "Object")
            .dynamic_cls()
            .ctor_rest(0)
            .prop("length", T::Uint)
            .method_rest("push", 0, T::Uint)
            .method("pop", &[], 0, T::Any)
            .method("shift", &[], 0, T::Any)
            .method_rest("unshift", 0, T::Uint)
            .method_rest("splice", 1, inst("", "Array"))
            .method("slice", &[T::Int, T::Int], 0, inst("", "Array"))
            .method_rest("concat", 0, inst("", "Array"))
            .method("indexOf", &[T::Any, T::Int], 1, T::Int)
            .method("lastIndexOf", &[T::Any, T::Int], 1, T::Int)
            .method("join", &[T::Any], 0, T::String)
            .method("reverse", &[], 0, inst("", "Array"))
            .method_rest("sort", 0, inst("", "Array"))
            .method("sortOn", &[T::Any, T::Any], 1, inst("", "Array"))
            .method("forEach", &[T::Function, T::Any], 1, T::Void)
            .method("map", &[T::Function, T::Any], 1, inst("", "Array"))
            .method("filter", &[T::Function, T::Any], 1, inst("", "Array"))
            .method("every", &[T::Function, T::Any], 1, T::Boolean)
            .method("some", &[T::Function, T::Any], 1, T::Boolean)
            .sconsts(
                &["CASEINSENSITIVE", "DESCENDING", "UNIQUESORT", "RETURNINDEXEDARRAY", "NUMERIC"],
                T::Uint,
            ),
    );
    c.add(
        ClassBuilder::class("", "String", "", "Object")
            .final_cls()
            .complete()
            .ctor(0, 1)
            .ro("length", T::Int)
            .method("charAt", &[T::Number], 0, T::String)
            .method("charCodeAt", &[T::Number], 0, T::Number)
            .method("indexOf", &[T::String, T::Number], 1, T::Int)
            .method("lastIndexOf", &[T::String, T::Number], 1, T::Int)
            .method("slice", &[T::Number, T::Number], 0, T::String)
            .method("substring", &[T::Number, T::Number], 0, T::String)
            .method("substr", &[T::Number, T::Number], 0, T::String)
            .method("split", &[T::Any, T::Any], 1, inst("", "Array"))
            .method("replace", &[T::Any, T::Any], 2, T::String)
            .method("match", &[T::Any], 1, inst("", "Array"))
            .method("search", &[T::Any], 1, T::Int)
            .method("toLowerCase", &[], 0, T::String)
            .method("toUpperCase", &[], 0, T::String)
            .method("toLocaleLowerCase", &[], 0, T::String)
            .method("toLocaleUpperCase", &[], 0, T::String)
            .method_rest("concat", 0, T::String)
            .method("localeCompare", &[T::String], 1, T::Int)
            .smethod_rest("fromCharCode", 0, T::String),
    );
    c.add(
        ClassBuilder::class("", "Boolean", "", "Object")
            .final_cls()
            .complete()
            .ctor(0, 1),
    );
    for num_cls in ["Number", "int", "uint"] {
        let mut b = ClassBuilder::class("", num_cls, "", "Object")
            .final_cls()
            .complete()
            .ctor(0, 1)
            .method("toFixed", &[T::Uint], 0, T::String)
            .method("toExponential", &[T::Uint], 0, T::String)
            .method("toPrecision", &[T::Uint], 1, T::String)
            .method("toString", &[T::Uint], 0, T::String);
        let const_ty = match num_cls {
            "int" => T::Int,
            "uint" => T::Uint,
            _ => T::Number,
        };
        b = b.sconst("MIN_VALUE", const_ty.clone()).sconst("MAX_VALUE", const_ty);
        if num_cls == "Number" {
            b = b.sconsts(&["NaN", "NEGATIVE_INFINITY", "POSITIVE_INFINITY"], T::Number);
        }
        c.add(b);
    }
    c.add(
        ClassBuilder::class("", "Math", "", "Object")
            .final_cls()
            .complete()
            .sconsts(&["PI", "E", "LN10", "LN2", "LOG10E", "LOG2E", "SQRT1_2", "SQRT2"], T::Number)
            .smethod("abs", &[T::Number], 1, T::Number)
            .smethod("acos", &[T::Number], 1, T::Number)
            .smethod("asin", &[T::Number], 1, T::Number)
            .smethod("atan", &[T::Number], 1, T::Number)
            .smethod("atan2", &[T::Number, T::Number], 2, T::Number)
            .smethod("ceil", &[T::Number], 1, T::Number)
            .smethod("cos", &[T::Number], 1, T::Number)
            .smethod("exp", &[T::Number], 1, T::Number)
            .smethod("floor", &[T::Number], 1, T::Number)
            .smethod("log", &[T::Number], 1, T::Number)
            .smethod_rest("max", 0, T::Number)
            .smethod_rest("min", 0, T::Number)
            .smethod("pow", &[T::Number, T::Number], 2, T::Number)
            .smethod("random", &[], 0, T::Number)
            .smethod("round", &[T::Number], 1, T::Number)
            .smethod("sin", &[T::Number], 1, T::Number)
            .smethod("sqrt", &[T::Number], 1, T::Number)
            .smethod("tan", &[T::Number], 1, T::Number),
    );
    c.add(ClassBuilder::class("", "Date", "", "Object").dynamic_cls().ctor_rest(0));
    c.add(
        ClassBuilder::class("", "RegExp", "", "Object")
            .dynamic_cls()
            .ctor(1, 2)
            .ro("source", T::String)
            .ro("global", T::Boolean)
            .ro("ignoreCase", T::Boolean)
            .ro("multiline", T::Boolean)
            .ro("dotall", T::Boolean)
            .ro("extended", T::Boolean)
            .prop("lastIndex", T::Number)
            .method("exec", &[T::String], 1, T::Object)
            .method("test", &[T::String], 1, T::Boolean),
    );
    c.add(ClassBuilder::class("", "XML", "", "Object").dynamic_cls().ctor(0, 1));
    c.add(ClassBuilder::class("", "XMLList", "", "Object").dynamic_cls().ctor(0, 1));
    c.add(
        ClassBuilder::class("", "QName", "", "Object")
            .final_cls()
            .ctor(0, 2)
            .ro("localName", T::String)
            .ro("uri", T::Any),
    );
    c.add(
        ClassBuilder::class("", "Namespace", "", "Object")
            .final_cls()
            .ctor(0, 2)
            .ro("prefix", T::Any)
            .ro("uri", T::String),
    );
    c.add(
        ClassBuilder::class("", "Error", "", "Object")
            .dynamic_cls()
            .ctor(0, 2)
            .field("message", T::Any)
            .field("name", T::Any)
            .ro("errorID", T::Int)
            .method("getStackTrace", &[], 0, T::String)
            .smethod("getErrorMessage", &[T::Int], 1, T::String),
    );
    for err_name in [
        "ArgumentError",
        "DefinitionError",
        "EvalError",
        "RangeError",
        "ReferenceError",
        "SecurityError",
        "SyntaxError",
        "TypeError",
        "URIError",
        "VerifyError",
    ] {
        c.add(ClassBuilder::class("", err_name, "", "Error").dynamic_cls().ctor(0, 2));
    }
    for ferr in ["EOFError", "IOError", "IllegalOperationError", "MemoryError", "ScriptTimeoutError", "StackOverflowError"] {
        c.add(ClassBuilder::class("flash.errors", ferr, "", "Error").dynamic_cls().ctor(0, 2));
    }
    c.add(
        ClassBuilder::class("__AS3__.vec", "Vector", "", "Object")
            .final_cls()
            .ctor(0, 2)
            .prop("length", T::Uint)
            .prop("fixed", T::Boolean)
            .method_rest("push", 0, T::Uint)
            .method("pop", &[], 0, T::Any)
            .method("shift", &[], 0, T::Any)
            .method_rest("unshift", 0, T::Uint)
            .method_rest("splice", 1, T::Object)
            .method("slice", &[T::Int, T::Int], 0, T::Object)
            .method_rest("concat", 0, T::Object)
            .method("indexOf", &[T::Any, T::Int], 1, T::Int)
            .method("lastIndexOf", &[T::Any, T::Int], 1, T::Int)
            .method("join", &[T::String], 0, T::String)
            .method("reverse", &[], 0, T::Object)
            .method("sort", &[T::Any], 1, T::Object)
            .method("forEach", &[T::Function, T::Object], 1, T::Void)
            .method("map", &[T::Function, T::Object], 1, T::Object)
            .method("filter", &[T::Function, T::Object], 1, T::Object)
            .method("every", &[T::Function, T::Object], 1, T::Boolean)
            .method("some", &[T::Function, T::Object], 1, T::Boolean),
    );

    c.add(
        ClassBuilder::class("", "JSON", "", "Object")
            .final_cls()
            .complete()
            .smethod("parse", &[T::String, T::Function], 1, T::Object)
            .smethod("stringify", &[T::Object, T::Any, T::Any], 1, T::String),
    );

    // Top-level global functions & constants
    c.add_pkg_fn("", "trace", &[], 0, true, T::Void);
    c.add_pkg_fn("", "parseInt", &[T::String, T::Uint], 1, false, T::Number);
    c.add_pkg_fn("", "parseFloat", &[T::String], 1, false, T::Number);
    c.add_pkg_fn("", "isNaN", &[T::Number], 1, false, T::Boolean);
    c.add_pkg_fn("", "isFinite", &[T::Number], 1, false, T::Boolean);
    c.add_pkg_fn("", "escape", &[T::String], 1, false, T::String);
    c.add_pkg_fn("", "unescape", &[T::String], 1, false, T::String);
    c.add_pkg_fn("", "encodeURI", &[T::String], 1, false, T::String);
    c.add_pkg_fn("", "decodeURI", &[T::String], 1, false, T::String);
    c.add_pkg_fn("", "encodeURIComponent", &[T::String], 1, false, T::String);
    c.add_pkg_fn("", "decodeURIComponent", &[T::String], 1, false, T::String);
    c.add_pkg_fn("", "isXMLName", &[T::Any], 1, false, T::Boolean);
    c.add_pkg_const("", "undefined", T::Void);
    c.add_pkg_const("", "NaN", T::Number);
    c.add_pkg_const("", "Infinity", T::Number);

    // ========================================================================
    // 2. flash.events.*
    // ========================================================================
    let evt_ty = inst("flash.events", "Event");
    c.add(
        ClassBuilder::interface("flash.events", "IEventDispatcher")
            .complete()
            .method("addEventListener", &[T::String, T::Function, T::Boolean, T::Int, T::Boolean], 2, T::Void)
            .method("removeEventListener", &[T::String, T::Function, T::Boolean], 2, T::Void)
            .method("dispatchEvent", &[evt_ty.clone()], 1, T::Boolean)
            .method("hasEventListener", &[T::String], 1, T::Boolean)
            .method("willTrigger", &[T::String], 1, T::Boolean),
    );
    c.add(
        ClassBuilder::class("flash.events", "EventDispatcher", "", "Object")
            .implements("flash.events", "IEventDispatcher")
            .complete()
            .ctor(0, 1)
            .method("addEventListener", &[T::String, T::Function, T::Boolean, T::Int, T::Boolean], 2, T::Void)
            .method("removeEventListener", &[T::String, T::Function, T::Boolean], 2, T::Void)
            .method("dispatchEvent", &[evt_ty.clone()], 1, T::Boolean)
            .method("hasEventListener", &[T::String], 1, T::Boolean)
            .method("willTrigger", &[T::String], 1, T::Boolean)
            .method("toString", &[], 0, T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "EventPhase", "", "Object")
            .final_cls()
            .complete()
            .sconsts(&["CAPTURING_PHASE", "AT_TARGET", "BUBBLING_PHASE"], T::Uint),
    );
    c.add(
        ClassBuilder::class("flash.events", "Event", "", "Object")
            .complete()
            .ctor(1, 3)
            .ro("type", T::String)
            .ro("target", T::Object)
            .ro("currentTarget", T::Object)
            .ro("bubbles", T::Boolean)
            .ro("cancelable", T::Boolean)
            .ro("eventPhase", T::Uint)
            .method("clone", &[], 0, evt_ty.clone())
            .method("stopPropagation", &[], 0, T::Void)
            .method("stopImmediatePropagation", &[], 0, T::Void)
            .method("preventDefault", &[], 0, T::Void)
            .method("isDefaultPrevented", &[], 0, T::Boolean)
            .method_rest("formatToString", 1, T::String)
            .method("toString", &[], 0, T::String)
            .sconsts(
                &[
                    "ACTIVATE", "ADDED", "ADDED_TO_STAGE", "CANCEL", "CHANGE", "CLEAR", "CLOSE",
                    "COMPLETE", "CONNECT", "CONTEXT3D_CREATE", "COPY", "CUT", "DEACTIVATE",
                    "ENTER_FRAME", "EXIT_FRAME", "FRAME_CONSTRUCTED", "FULLSCREEN", "ID3", "INIT",
                    "MOUSE_LEAVE", "OPEN", "PASTE", "REMOVED", "REMOVED_FROM_STAGE", "RENDER",
                    "RESIZE", "SCROLL", "SELECT", "SELECT_ALL", "SOUND_COMPLETE",
                    "SUSPEND", "TAB_CHILDREN_CHANGE", "TAB_ENABLED_CHANGE", "TAB_INDEX_CHANGE",
                    "TEXTURE_READY", "UNLOAD", "VIDEO_FRAME", "WORKER_STATE",
                    "CHANNEL_MESSAGE", "CHANNEL_STATE",
                ],
                T::String,
            ),
    );
    c.add(
        ClassBuilder::class("flash.events", "KeyboardEvent", "flash.events", "Event")
            .complete()
            .ctor(1, 7)
            .prop("keyCode", T::Uint)
            .prop("charCode", T::Uint)
            .prop("keyLocation", T::Uint)
            .prop("ctrlKey", T::Boolean)
            .prop("altKey", T::Boolean)
            .prop("shiftKey", T::Boolean)
            .method("updateAfterEvent", &[], 0, T::Void)
            .sconsts(&["KEY_DOWN", "KEY_UP"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "MouseEvent", "flash.events", "Event")
            .complete()
            .ctor(1, 14)
            .prop("localX", T::Number)
            .prop("localY", T::Number)
            .ro("stageX", T::Number)
            .ro("stageY", T::Number)
            .prop("relatedObject", inst("flash.display", "InteractiveObject"))
            .prop("ctrlKey", T::Boolean)
            .prop("altKey", T::Boolean)
            .prop("shiftKey", T::Boolean)
            .prop("controlKey", T::Boolean)
            .prop("commandKey", T::Boolean)
            .prop("buttonDown", T::Boolean)
            .prop("delta", T::Int)
            .prop("movementX", T::Number)
            .prop("movementY", T::Number)
            .ro("clickCount", T::Int)
            .ro("isRelatedObjectInaccessible", T::Boolean)
            .method("updateAfterEvent", &[], 0, T::Void)
            .sconsts(
                &[
                    "CLICK", "CONTEXT_MENU", "DOUBLE_CLICK", "MIDDLE_CLICK", "MIDDLE_MOUSE_DOWN",
                    "MIDDLE_MOUSE_UP", "MOUSE_DOWN", "MOUSE_MOVE", "MOUSE_OUT", "MOUSE_OVER",
                    "MOUSE_UP", "MOUSE_WHEEL", "RELEASE_OUTSIDE", "RIGHT_CLICK",
                    "RIGHT_MOUSE_DOWN", "RIGHT_MOUSE_UP", "ROLL_OUT", "ROLL_OVER",
                ],
                T::String,
            ),
    );
    c.add(
        ClassBuilder::class("flash.events", "TimerEvent", "flash.events", "Event")
            .complete()
            .ctor(1, 3)
            .method("updateAfterEvent", &[], 0, T::Void)
            .sconsts(&["TIMER", "TIMER_COMPLETE"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "ProgressEvent", "flash.events", "Event")
            .complete()
            .ctor(1, 5)
            .prop("bytesLoaded", T::Number)
            .prop("bytesTotal", T::Number)
            .sconsts(&["PROGRESS", "SOCKET_DATA"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "FocusEvent", "flash.events", "Event")
            .ctor(1, 6)
            .prop("relatedObject", inst("flash.display", "InteractiveObject"))
            .prop("shiftKey", T::Boolean)
            .prop("keyCode", T::Uint)
            .prop("isRelatedObjectInaccessible", T::Boolean)
            .sconsts(&["FOCUS_IN", "FOCUS_OUT", "KEY_FOCUS_CHANGE", "MOUSE_FOCUS_CHANGE"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "TextEvent", "flash.events", "Event")
            .ctor(1, 4)
            .prop("text", T::String)
            .sconsts(&["LINK", "TEXT_INPUT"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "ErrorEvent", "flash.events", "TextEvent")
            .ctor(1, 5)
            .ro("errorID", T::Int)
            .sconst("ERROR", T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "IOErrorEvent", "flash.events", "ErrorEvent")
            .ctor(1, 5)
            .sconsts(&["IO_ERROR", "DISK_ERROR", "NETWORK_ERROR", "VERIFY_ERROR"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "SecurityErrorEvent", "flash.events", "ErrorEvent")
            .ctor(1, 5)
            .sconst("SECURITY_ERROR", T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "AsyncErrorEvent", "flash.events", "ErrorEvent")
            .ctor(1, 5)
            .field("error", inst("", "Error"))
            .sconst("ASYNC_ERROR", T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "HTTPStatusEvent", "flash.events", "Event")
            .ctor(1, 4)
            .ro("status", T::Int)
            .sconsts(&["HTTP_STATUS", "HTTP_RESPONSE_STATUS"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "NetStatusEvent", "flash.events", "Event")
            .ctor(1, 4)
            .prop("info", T::Object)
            .sconst("NET_STATUS", T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "DataEvent", "flash.events", "TextEvent")
            .ctor(1, 4)
            .prop("data", T::String)
            .sconsts(&["DATA", "UPLOAD_COMPLETE_DATA"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.events", "UncaughtErrorEvent", "flash.events", "ErrorEvent")
            .ro("error", T::Any)
            .sconst("UNCAUGHT_ERROR", T::String),
    );
    c.add(ClassBuilder::class("flash.events", "UncaughtErrorEvents", "flash.events", "EventDispatcher"));

    // ========================================================================
    // 3. flash.display.*
    // ========================================================================
    let disp_obj = inst("flash.display", "DisplayObject");
    let disp_cont = inst("flash.display", "DisplayObjectContainer");
    let inter_obj = inst("flash.display", "InteractiveObject");
    let pt_ty = inst("flash.geom", "Point");
    let rect_ty = inst("flash.geom", "Rectangle");
    let gfx_ty = inst("flash.display", "Graphics");
    let bmpd_ty = inst("flash.display", "BitmapData");
    let ba_ty = inst("flash.utils", "ByteArray");

    c.add(ClassBuilder::interface("flash.display", "IBitmapDrawable").complete());
    c.add(
        ClassBuilder::class("flash.display", "DisplayObject", "flash.events", "EventDispatcher")
            .implements("flash.display", "IBitmapDrawable")
            .complete()
            .prop("x", T::Number)
            .prop("y", T::Number)
            .prop("z", T::Number)
            .prop("width", T::Number)
            .prop("height", T::Number)
            .prop("scaleX", T::Number)
            .prop("scaleY", T::Number)
            .prop("scaleZ", T::Number)
            .prop("rotation", T::Number)
            .prop("rotationX", T::Number)
            .prop("rotationY", T::Number)
            .prop("rotationZ", T::Number)
            .prop("alpha", T::Number)
            .prop("visible", T::Boolean)
            .prop("name", T::String)
            .ro("parent", disp_cont.clone())
            .ro("root", disp_obj.clone())
            .ro("stage", inst("flash.display", "Stage"))
            .prop("mask", disp_obj.clone())
            .ro("mouseX", T::Number)
            .ro("mouseY", T::Number)
            .prop("filters", inst("", "Array"))
            .prop("blendMode", T::String)
            .prop("cacheAsBitmap", T::Boolean)
            .prop("opaqueBackground", T::Object)
            .prop("scrollRect", rect_ty.clone())
            .prop("scale9Grid", rect_ty.clone())
            .prop("transform", inst("flash.geom", "Transform"))
            .ro("loaderInfo", inst("flash.display", "LoaderInfo"))
            .prop("accessibilityProperties", T::Object)
            .prop("blendShader", T::Object)
            .prop("cacheAsBitmapMatrix", inst("flash.geom", "Matrix"))
            .prop("metaData", T::Object)
            .method("getBounds", &[disp_obj.clone()], 1, rect_ty.clone())
            .method("getRect", &[disp_obj.clone()], 1, rect_ty.clone())
            .method("globalToLocal", &[pt_ty.clone()], 1, pt_ty.clone())
            .method("localToGlobal", &[pt_ty.clone()], 1, pt_ty.clone())
            .method("globalToLocal3D", &[pt_ty.clone()], 1, inst("flash.geom", "Vector3D"))
            .method("local3DToGlobal", &[inst("flash.geom", "Vector3D")], 1, pt_ty.clone())
            .method("hitTestObject", &[disp_obj.clone()], 1, T::Boolean)
            .method("hitTestPoint", &[T::Number, T::Number, T::Boolean], 2, T::Boolean),
    );
    c.add(
        ClassBuilder::class("flash.display", "InteractiveObject", "flash.display", "DisplayObject")
            .complete()
            .prop("mouseEnabled", T::Boolean)
            .prop("doubleClickEnabled", T::Boolean)
            .prop("tabEnabled", T::Boolean)
            .prop("tabIndex", T::Int)
            .prop("focusRect", T::Object)
            .prop("contextMenu", T::Object)
            .prop("needsSoftKeyboard", T::Boolean)
            .prop("softKeyboardInputAreaOfInterest", rect_ty.clone()),
    );
    c.add(
        ClassBuilder::class("flash.display", "DisplayObjectContainer", "flash.display", "InteractiveObject")
            .complete()
            .ro("numChildren", T::Int)
            .prop("mouseChildren", T::Boolean)
            .prop("tabChildren", T::Boolean)
            .ro("textSnapshot", inst("flash.text", "TextSnapshot"))
            .method("addChild", &[disp_obj.clone()], 1, disp_obj.clone())
            .method("addChildAt", &[disp_obj.clone(), T::Int], 2, disp_obj.clone())
            .method("removeChild", &[disp_obj.clone()], 1, disp_obj.clone())
            .method("removeChildAt", &[T::Int], 1, disp_obj.clone())
            .method("removeChildren", &[T::Int, T::Int], 0, T::Void)
            .method("getChildAt", &[T::Int], 1, disp_obj.clone())
            .method("getChildByName", &[T::String], 1, disp_obj.clone())
            .method("getChildIndex", &[disp_obj.clone()], 1, T::Int)
            .method("setChildIndex", &[disp_obj.clone(), T::Int], 2, T::Void)
            .method("swapChildren", &[disp_obj.clone(), disp_obj.clone()], 2, T::Void)
            .method("swapChildrenAt", &[T::Int, T::Int], 2, T::Void)
            .method("contains", &[disp_obj.clone()], 1, T::Boolean)
            .method("getObjectsUnderPoint", &[pt_ty.clone()], 1, inst("", "Array"))
            .method("areInaccessibleObjectsUnderPoint", &[pt_ty.clone()], 1, T::Boolean)
            .method("stopAllMovieClips", &[], 0, T::Void),
    );
    c.add(
        ClassBuilder::class("flash.display", "Graphics", "", "Object")
            .final_cls()
            .complete()
            .method("clear", &[], 0, T::Void)
            .method("beginFill", &[T::Uint, T::Number], 1, T::Void)
            .method("beginGradientFill", &[T::String, inst("", "Array"), inst("", "Array"), inst("", "Array"), inst("flash.geom", "Matrix"), T::String, T::String, T::Number], 4, T::Void)
            .method("beginBitmapFill", &[bmpd_ty.clone(), inst("flash.geom", "Matrix"), T::Boolean, T::Boolean], 1, T::Void)
            .method("beginShaderFill", &[inst("flash.display", "Shader"), inst("flash.geom", "Matrix")], 1, T::Void)
            .method("endFill", &[], 0, T::Void)
            .method("lineStyle", &[T::Number, T::Uint, T::Number, T::Boolean, T::String, T::String, T::String, T::Number], 0, T::Void)
            .method("lineGradientStyle", &[T::String, inst("", "Array"), inst("", "Array"), inst("", "Array"), inst("flash.geom", "Matrix"), T::String, T::String, T::Number], 4, T::Void)
            .method("lineBitmapStyle", &[bmpd_ty.clone(), inst("flash.geom", "Matrix"), T::Boolean, T::Boolean], 1, T::Void)
            .method("lineShaderStyle", &[inst("flash.display", "Shader"), inst("flash.geom", "Matrix")], 1, T::Void)
            .method("drawRect", &[T::Number, T::Number, T::Number, T::Number], 4, T::Void)
            .method("drawRoundRect", &[T::Number, T::Number, T::Number, T::Number, T::Number, T::Number], 5, T::Void)
            .method("drawRoundRectComplex", &[T::Number, T::Number, T::Number, T::Number, T::Number, T::Number, T::Number, T::Number], 8, T::Void)
            .method("drawCircle", &[T::Number, T::Number, T::Number], 3, T::Void)
            .method("drawEllipse", &[T::Number, T::Number, T::Number, T::Number], 4, T::Void)
            .method("moveTo", &[T::Number, T::Number], 2, T::Void)
            .method("lineTo", &[T::Number, T::Number], 2, T::Void)
            .method("curveTo", &[T::Number, T::Number, T::Number, T::Number], 4, T::Void)
            .method("cubicCurveTo", &[T::Number, T::Number, T::Number, T::Number, T::Number, T::Number], 6, T::Void)
            .method("drawPath", &[T::Object, T::Object, T::String], 2, T::Void)
            .method("drawTriangles", &[T::Object, T::Object, T::Object, T::String], 1, T::Void)
            .method("drawGraphicsData", &[T::Object], 1, T::Void)
            .method("readGraphicsData", &[T::Boolean], 0, T::Object)
            .method("copyFrom", &[gfx_ty.clone()], 1, T::Void),
    );
    c.add(
        ClassBuilder::class("flash.display", "Sprite", "flash.display", "DisplayObjectContainer")
            .complete()
            .ctor(0, 0)
            .ro("graphics", gfx_ty.clone())
            .prop("buttonMode", T::Boolean)
            .prop("useHandCursor", T::Boolean)
            .ro("dropTarget", disp_obj.clone())
            .prop("hitArea", inst("flash.display", "Sprite"))
            .prop("soundTransform", inst("flash.media", "SoundTransform"))
            .method("startDrag", &[T::Boolean, rect_ty.clone()], 0, T::Void)
            .method("stopDrag", &[], 0, T::Void)
            .method("startTouchDrag", &[T::Int, T::Boolean, rect_ty.clone()], 1, T::Void)
            .method("stopTouchDrag", &[T::Int], 1, T::Void),
    );
    c.add(
        ClassBuilder::class("flash.display", "MovieClip", "flash.display", "Sprite")
            .dynamic_cls()
            .complete()
            .ctor(0, 0)
            .ro("currentFrame", T::Int)
            .ro("currentFrameLabel", T::String)
            .ro("currentLabel", T::String)
            .ro("currentLabels", inst("", "Array"))
            .ro("currentScene", inst("flash.display", "Scene"))
            .ro("scenes", inst("", "Array"))
            .ro("framesLoaded", T::Int)
            .ro("totalFrames", T::Int)
            .prop("enabled", T::Boolean)
            .prop("trackAsMenu", T::Boolean)
            .ro("isPlaying", T::Boolean)
            .method("play", &[], 0, T::Void)
            .method("stop", &[], 0, T::Void)
            .method("nextFrame", &[], 0, T::Void)
            .method("prevFrame", &[], 0, T::Void)
            .method("nextScene", &[], 0, T::Void)
            .method("prevScene", &[], 0, T::Void)
            .method("gotoAndPlay", &[T::Object, T::String], 1, T::Void)
            .method("gotoAndStop", &[T::Object, T::String], 1, T::Void)
            .method_rest("addFrameScript", 0, T::Void),
    );
    c.add(
        ClassBuilder::class("flash.display", "Stage", "flash.display", "DisplayObjectContainer")
            .complete()
            .prop("stageWidth", T::Int)
            .prop("stageHeight", T::Int)
            .prop("frameRate", T::Number)
            .prop("quality", T::String)
            .prop("scaleMode", T::String)
            .prop("align", T::String)
            .prop("displayState", T::String)
            .prop("focus", inter_obj.clone())
            .prop("color", T::Uint)
            .ro("fullScreenWidth", T::Uint)
            .ro("fullScreenHeight", T::Uint)
            .prop("fullScreenSourceRect", rect_ty.clone())
            .prop("showDefaultContextMenu", T::Boolean)
            .prop("stageFocusRect", T::Boolean)
            .prop("mouseLock", T::Boolean)
            .ro("allowsFullScreen", T::Boolean)
            .ro("allowsFullScreenInteractive", T::Boolean)
            .ro("stage3Ds", T::Vector(Box::new(T::Object)))
            .ro("stageVideos", T::Vector(Box::new(T::Object)))
            .ro("contentsScaleFactor", T::Number)
            .ro("browserZoomFactor", T::Number)
            .ro("wmodeGPU", T::Boolean)
            .prop("colorCorrection", T::String)
            .ro("colorCorrectionSupport", T::String)
            .ro("displayContextInfo", T::String)
            .ro("softKeyboardRect", rect_ty.clone())
            .method("invalidate", &[], 0, T::Void)
            .method("isFocusInaccessible", &[], 0, T::Boolean),
    );
    c.add(
        ClassBuilder::class("flash.display", "Shape", "flash.display", "DisplayObject")
            .complete()
            .ctor(0, 0)
            .ro("graphics", gfx_ty),
    );
    c.add(
        ClassBuilder::class("flash.display", "SimpleButton", "flash.display", "InteractiveObject")
            .complete()
            .ctor(0, 4)
            .prop("upState", disp_obj.clone())
            .prop("overState", disp_obj.clone())
            .prop("downState", disp_obj.clone())
            .prop("hitTestState", disp_obj.clone())
            .prop("enabled", T::Boolean)
            .prop("trackAsMenu", T::Boolean)
            .prop("useHandCursor", T::Boolean)
            .prop("soundTransform", inst("flash.media", "SoundTransform")),
    );
    c.add(
        ClassBuilder::class("flash.display", "Bitmap", "flash.display", "DisplayObject")
            .complete()
            .ctor(0, 3)
            .prop("bitmapData", bmpd_ty.clone())
            .prop("pixelSnapping", T::String)
            .prop("smoothing", T::Boolean),
    );
    c.add(
        ClassBuilder::class("flash.display", "BitmapData", "", "Object")
            .implements("flash.display", "IBitmapDrawable")
            .ctor(2, 4)
            .ro("width", T::Int)
            .ro("height", T::Int)
            .ro("transparent", T::Boolean)
            .ro("rect", rect_ty.clone())
            .method("draw", &[T::Object, inst("flash.geom", "Matrix"), inst("flash.geom", "ColorTransform"), T::String, rect_ty.clone(), T::Boolean], 1, T::Void)
            .method("fillRect", &[rect_ty.clone(), T::Uint], 2, T::Void)
            .method("getPixel", &[T::Int, T::Int], 2, T::Uint)
            .method("getPixel32", &[T::Int, T::Int], 2, T::Uint)
            .method("setPixel", &[T::Int, T::Int, T::Uint], 3, T::Void)
            .method("setPixel32", &[T::Int, T::Int, T::Uint], 3, T::Void)
            .method("copyPixels", &[bmpd_ty.clone(), rect_ty.clone(), pt_ty.clone(), bmpd_ty.clone(), pt_ty.clone(), T::Boolean], 3, T::Void)
            .method("copyChannel", &[bmpd_ty.clone(), rect_ty.clone(), pt_ty.clone(), T::Uint, T::Uint], 5, T::Void)
            .method("clone", &[], 0, bmpd_ty.clone())
            .method("dispose", &[], 0, T::Void)
            .method("lock", &[], 0, T::Void)
            .method("unlock", &[rect_ty.clone()], 0, T::Void)
            .method("hitTest", &[pt_ty.clone(), T::Uint, T::Object, pt_ty.clone(), T::Uint], 3, T::Boolean)
            .method("applyFilter", &[bmpd_ty.clone(), rect_ty.clone(), pt_ty.clone(), inst("flash.filters", "BitmapFilter")], 4, T::Void)
            .method("colorTransform", &[rect_ty.clone(), inst("flash.geom", "ColorTransform")], 2, T::Void)
            .method("getPixels", &[rect_ty.clone()], 1, ba_ty.clone())
            .method("setPixels", &[rect_ty.clone(), ba_ty.clone()], 2, T::Void)
            .method("floodFill", &[T::Int, T::Int, T::Uint], 3, T::Void)
            .method("noise", &[T::Int, T::Uint, T::Uint, T::Uint, T::Boolean], 1, T::Void)
            .method("perlinNoise", &[T::Number, T::Number, T::Uint, T::Int, T::Boolean, T::Boolean, T::Uint, T::Boolean, inst("", "Array")], 6, T::Void)
            .method("scroll", &[T::Int, T::Int], 2, T::Void)
            .method("threshold", &[bmpd_ty.clone(), rect_ty.clone(), pt_ty.clone(), T::String, T::Uint, T::Uint, T::Uint, T::Boolean], 5, T::Uint)
            .method("getColorBoundsRect", &[T::Uint, T::Uint, T::Boolean], 2, rect_ty.clone()),
    );
    c.add(
        ClassBuilder::class("flash.display", "Loader", "flash.display", "DisplayObjectContainer")
            .complete()
            .ctor(0, 0)
            .ro("content", disp_obj.clone())
            .ro("contentLoaderInfo", inst("flash.display", "LoaderInfo"))
            .ro("uncaughtErrorEvents", inst("flash.events", "UncaughtErrorEvents"))
            .method("load", &[inst("flash.net", "URLRequest"), inst("flash.system", "LoaderContext")], 1, T::Void)
            .method("loadBytes", &[ba_ty.clone(), inst("flash.system", "LoaderContext")], 1, T::Void)
            .method("close", &[], 0, T::Void)
            .method("unload", &[], 0, T::Void)
            .method("unloadAndStop", &[T::Boolean], 0, T::Void),
    );
    c.add(
        ClassBuilder::class("flash.display", "LoaderInfo", "flash.events", "EventDispatcher")
            .ro("applicationDomain", inst("flash.system", "ApplicationDomain"))
            .ro("bytes", ba_ty.clone())
            .ro("bytesLoaded", T::Uint)
            .ro("bytesTotal", T::Uint)
            .ro("content", disp_obj.clone())
            .ro("contentType", T::String)
            .ro("frameRate", T::Number)
            .ro("height", T::Int)
            .ro("width", T::Int)
            .ro("loader", inst("flash.display", "Loader"))
            .ro("loaderURL", T::String)
            .ro("parameters", T::Object)
            .ro("sameDomain", T::Boolean)
            .ro("sharedEvents", inst("flash.events", "EventDispatcher"))
            .ro("swfVersion", T::Uint)
            .ro("actionScriptVersion", T::Uint)
            .ro("url", T::String)
            .ro("uncaughtErrorEvents", inst("flash.events", "UncaughtErrorEvents")),
    );
    for disp_leaf in ["MorphShape", "StaticText", "AVM1Movie"] {
        c.add(ClassBuilder::class("flash.display", disp_leaf, "flash.display", "DisplayObject"));
    }
    c.add(
        ClassBuilder::class("flash.display", "FrameLabel", "flash.events", "EventDispatcher")
            .final_cls()
            .ro("name", T::String)
            .ro("frame", T::Int),
    );
    c.add(
        ClassBuilder::class("flash.display", "Scene", "", "Object")
            .final_cls()
            .ro("name", T::String)
            .ro("labels", inst("", "Array"))
            .ro("numFrames", T::Int),
    );
    c.add(
        ClassBuilder::class("flash.display", "BlendMode", "", "Object")
            .final_cls()
            .sconsts(
                &[
                    "ADD", "ALPHA", "DARKEN", "DIFFERENCE", "ERASE", "HARDLIGHT", "INVERT",
                    "LAYER", "LIGHTEN", "MULTIPLY", "NORMAL", "OVERLAY", "SCREEN", "SHADER",
                    "SUBTRACT",
                ],
                T::String,
            ),
    );
    c.add(
        ClassBuilder::class("flash.display", "StageScaleMode", "", "Object")
            .final_cls()
            .sconsts(&["EXACT_FIT", "NO_BORDER", "NO_SCALE", "SHOW_ALL"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "StageAlign", "", "Object")
            .final_cls()
            .sconsts(&["BOTTOM", "BOTTOM_LEFT", "BOTTOM_RIGHT", "LEFT", "RIGHT", "TOP", "TOP_LEFT", "TOP_RIGHT"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "StageQuality", "", "Object")
            .final_cls()
            .sconsts(&["BEST", "HIGH", "LOW", "MEDIUM"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "StageDisplayState", "", "Object")
            .final_cls()
            .sconsts(&["FULL_SCREEN", "FULL_SCREEN_INTERACTIVE", "NORMAL"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "CapsStyle", "", "Object")
            .final_cls()
            .sconsts(&["NONE", "ROUND", "SQUARE"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "JointStyle", "", "Object")
            .final_cls()
            .sconsts(&["BEVEL", "MITER", "ROUND"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "LineScaleMode", "", "Object")
            .final_cls()
            .sconsts(&["HORIZONTAL", "NONE", "NORMAL", "VERTICAL"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "GradientType", "", "Object")
            .final_cls()
            .sconsts(&["LINEAR", "RADIAL"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "SpreadMethod", "", "Object")
            .final_cls()
            .sconsts(&["PAD", "REFLECT", "REPEAT"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "InterpolationMethod", "", "Object")
            .final_cls()
            .sconsts(&["LINEAR_RGB", "RGB"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "PixelSnapping", "", "Object")
            .final_cls()
            .sconsts(&["ALWAYS", "AUTO", "NEVER"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.display", "BitmapDataChannel", "", "Object")
            .final_cls()
            .sconsts(&["ALPHA", "BLUE", "GREEN", "RED"], T::Uint),
    );
    c.add(
        ClassBuilder::class("flash.display", "ActionScriptVersion", "", "Object")
            .final_cls()
            .sconsts(&["ACTIONSCRIPT2", "ACTIONSCRIPT3"], T::Uint),
    );
    c.add(
        ClassBuilder::class("flash.display", "SWFVersion", "", "Object")
            .final_cls()
            .sconsts(
                &[
                    "FLASH1", "FLASH2", "FLASH3", "FLASH4", "FLASH5", "FLASH6", "FLASH7",
                    "FLASH8", "FLASH9", "FLASH10", "FLASH11", "FLASH12",
                ],
                T::Uint,
            ),
    );

    // ========================================================================
    // 4. flash.utils.*
    // ========================================================================
    c.add(ClassBuilder::interface("flash.utils", "IDataInput"));
    c.add(ClassBuilder::interface("flash.utils", "IDataOutput"));
    c.add(ClassBuilder::interface("flash.utils", "IExternalizable"));
    c.add(
        ClassBuilder::class("flash.utils", "ByteArray", "", "Object")
            .implements("flash.utils", "IDataInput")
            .implements("flash.utils", "IDataOutput")
            .complete()
            .ctor(0, 0)
            .prop("length", T::Uint)
            .ro("bytesAvailable", T::Uint)
            .prop("position", T::Uint)
            .prop("endian", T::String)
            .prop("objectEncoding", T::Uint)
            .prop("shareable", T::Boolean)
            .sprop("defaultObjectEncoding", T::Uint)
            .method("clear", &[], 0, T::Void)
            .method("compress", &[T::String], 0, T::Void)
            .method("uncompress", &[T::String], 0, T::Void)
            .method("deflate", &[], 0, T::Void)
            .method("inflate", &[], 0, T::Void)
            .method("readBoolean", &[], 0, T::Boolean)
            .method("readByte", &[], 0, T::Int)
            .method("readUnsignedByte", &[], 0, T::Uint)
            .method("readShort", &[], 0, T::Int)
            .method("readUnsignedShort", &[], 0, T::Uint)
            .method("readInt", &[], 0, T::Int)
            .method("readUnsignedInt", &[], 0, T::Uint)
            .method("readFloat", &[], 0, T::Number)
            .method("readDouble", &[], 0, T::Number)
            .method("readUTF", &[], 0, T::String)
            .method("readUTFBytes", &[T::Uint], 1, T::String)
            .method("readMultiByte", &[T::Uint, T::String], 2, T::String)
            .method("readBytes", &[ba_ty.clone(), T::Uint, T::Uint], 1, T::Void)
            .method("readObject", &[], 0, T::Any)
            .method("writeBoolean", &[T::Boolean], 1, T::Void)
            .method("writeByte", &[T::Int], 1, T::Void)
            .method("writeShort", &[T::Int], 1, T::Void)
            .method("writeInt", &[T::Int], 1, T::Void)
            .method("writeUnsignedInt", &[T::Uint], 1, T::Void)
            .method("writeFloat", &[T::Number], 1, T::Void)
            .method("writeDouble", &[T::Number], 1, T::Void)
            .method("writeUTF", &[T::String], 1, T::Void)
            .method("writeUTFBytes", &[T::String], 1, T::Void)
            .method("writeMultiByte", &[T::String, T::String], 2, T::Void)
            .method("writeBytes", &[ba_ty.clone(), T::Uint, T::Uint], 1, T::Void)
            .method("writeObject", &[T::Any], 1, T::Void)
            .method("atomicCompareAndSwapIntAt", &[T::Int, T::Int, T::Int], 3, T::Int)
            .method("atomicCompareAndSwapLength", &[T::Int, T::Int], 2, T::Int)
            .method("toString", &[], 0, T::String),
    );
    c.add(
        ClassBuilder::class("flash.utils", "Dictionary", "", "Object")
            .dynamic_cls()
            .ctor(0, 1),
    );
    c.add(
        ClassBuilder::class("flash.utils", "Timer", "flash.events", "EventDispatcher")
            .complete()
            .ctor(1, 2)
            .ro("currentCount", T::Int)
            .prop("delay", T::Number)
            .prop("repeatCount", T::Int)
            .ro("running", T::Boolean)
            .method("start", &[], 0, T::Void)
            .method("stop", &[], 0, T::Void)
            .method("reset", &[], 0, T::Void),
    );
    c.add(ClassBuilder::class("flash.utils", "Proxy", "", "Object").dynamic_cls());
    c.add(
        ClassBuilder::class("flash.utils", "Endian", "", "Object")
            .final_cls()
            .sconsts(&["BIG_ENDIAN", "LITTLE_ENDIAN"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.utils", "CompressionAlgorithm", "", "Object")
            .final_cls()
            .sconsts(&["DEFLATE", "LZMA", "ZLIB"], T::String),
    );
    c.add_pkg_fn("flash.utils", "getTimer", &[], 0, false, T::Int);
    c.add_pkg_fn("flash.utils", "setTimeout", &[T::Function, T::Number], 2, true, T::Uint);
    c.add_pkg_fn("flash.utils", "clearTimeout", &[T::Uint], 1, false, T::Void);
    c.add_pkg_fn("flash.utils", "setInterval", &[T::Function, T::Number], 2, true, T::Uint);
    c.add_pkg_fn("flash.utils", "clearInterval", &[T::Uint], 1, false, T::Void);
    c.add_pkg_fn("flash.utils", "getDefinitionByName", &[T::String], 1, false, T::Object);
    c.add_pkg_fn("flash.utils", "getQualifiedClassName", &[T::Any], 1, false, T::String);
    c.add_pkg_fn("flash.utils", "getQualifiedSuperclassName", &[T::Any], 1, false, T::String);
    c.add_pkg_fn("flash.utils", "describeType", &[T::Any], 1, false, inst("", "XML"));
    c.add_pkg_fn("flash.utils", "escapeMultiByte", &[T::String], 1, false, T::String);
    c.add_pkg_fn("flash.utils", "unescapeMultiByte", &[T::String], 1, false, T::String);

    // ========================================================================
    // 5. flash.net.*
    // ========================================================================
    let url_req = inst("flash.net", "URLRequest");
    c.add(
        ClassBuilder::class("flash.net", "URLRequest", "", "Object")
            .final_cls()
            .complete()
            .ctor(0, 1)
            .prop("url", T::String)
            .prop("method", T::String)
            .prop("data", T::Object)
            .prop("contentType", T::String)
            .prop("requestHeaders", inst("", "Array"))
            .prop("digest", T::String),
    );
    c.add(
        ClassBuilder::class("flash.net", "URLRequestMethod", "", "Object")
            .final_cls()
            .sconsts(&["DELETE", "GET", "HEAD", "OPTIONS", "POST", "PUT"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.net", "URLRequestHeader", "", "Object")
            .final_cls()
            .ctor(0, 2)
            .field("name", T::String)
            .field("value", T::String),
    );
    c.add(
        ClassBuilder::class("flash.net", "URLVariables", "", "Object")
            .dynamic_cls()
            .ctor(0, 1)
            .method("decode", &[T::String], 1, T::Void)
            .method("toString", &[], 0, T::String),
    );
    c.add(
        ClassBuilder::class("flash.net", "URLLoader", "flash.events", "EventDispatcher")
            .complete()
            .ctor(0, 1)
            .field("data", T::Any)
            .field("dataFormat", T::String)
            .field("bytesLoaded", T::Uint)
            .field("bytesTotal", T::Uint)
            .method("load", &[url_req.clone()], 1, T::Void)
            .method("close", &[], 0, T::Void),
    );
    c.add(
        ClassBuilder::class("flash.net", "URLLoaderDataFormat", "", "Object")
            .final_cls()
            .sconsts(&["BINARY", "TEXT", "VARIABLES"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.net", "URLStream", "flash.events", "EventDispatcher")
            .implements("flash.utils", "IDataInput")
            .method("load", &[url_req.clone()], 1, T::Void)
            .method("close", &[], 0, T::Void),
    );
    let so_ty = inst("flash.net", "SharedObject");
    c.add(
        ClassBuilder::class("flash.net", "SharedObject", "flash.events", "EventDispatcher")
            .ro("data", T::Object)
            .ro("size", T::Uint)
            .prop("client", T::Object)
            .prop("objectEncoding", T::Uint)
            .method("flush", &[T::Int], 0, T::String)
            .method("clear", &[], 0, T::Void)
            .method("close", &[], 0, T::Void)
            .method("setDirty", &[T::String], 1, T::Void)
            .method("setProperty", &[T::String, T::Object], 1, T::Void)
            .smethod("getLocal", &[T::String, T::String, T::Boolean], 1, so_ty.clone())
            .smethod("getRemote", &[T::String, T::String, T::Object, T::Boolean], 1, so_ty),
    );
    c.add(
        ClassBuilder::class("flash.net", "Socket", "flash.events", "EventDispatcher")
            .implements("flash.utils", "IDataInput")
            .implements("flash.utils", "IDataOutput")
            .ctor(0, 2)
            .ro("connected", T::Boolean)
            .ro("bytesAvailable", T::Uint)
            .prop("endian", T::String)
            .prop("timeout", T::Uint)
            .method("connect", &[T::String, T::Int], 2, T::Void)
            .method("close", &[], 0, T::Void)
            .method("flush", &[], 0, T::Void),
    );
    c.add(
        ClassBuilder::class("flash.net", "XMLSocket", "flash.events", "EventDispatcher")
            .ctor(0, 2)
            .ro("connected", T::Boolean)
            .prop("timeout", T::Int)
            .method("connect", &[T::String, T::Int], 2, T::Void)
            .method("send", &[T::Any], 1, T::Void)
            .method("close", &[], 0, T::Void),
    );
    c.add(
        ClassBuilder::class("flash.net", "LocalConnection", "flash.events", "EventDispatcher")
            .prop("client", T::Object)
            .ro("domain", T::String)
            .method("connect", &[T::String], 1, T::Void)
            .method_rest("send", 2, T::Void)
            .method("close", &[], 0, T::Void)
            .method_rest("allowDomain", 0, T::Void)
            .method_rest("allowInsecureDomain", 0, T::Void),
    );
    for net_ev in ["NetConnection", "NetStream", "FileReference", "FileReferenceList"] {
        c.add(ClassBuilder::class("flash.net", net_ev, "flash.events", "EventDispatcher"));
    }
    c.add(ClassBuilder::class("flash.net", "FileFilter", "", "Object").final_cls().ctor(2, 3));
    c.add(ClassBuilder::class("flash.net", "Responder", "", "Object").ctor(1, 2));
    c.add(
        ClassBuilder::class("flash.net", "ObjectEncoding", "", "Object")
            .final_cls()
            .sconsts(&["AMF0", "AMF3", "DEFAULT"], T::Uint),
    );
    c.add_pkg_fn("flash.net", "navigateToURL", &[url_req.clone(), T::String], 1, false, T::Void);
    c.add_pkg_fn("flash.net", "sendToURL", &[url_req], 1, false, T::Void);
    c.add_pkg_fn("flash.net", "registerClassAlias", &[T::String, T::Object], 2, false, T::Void);
    c.add_pkg_fn("flash.net", "getClassByAlias", &[T::String], 1, false, T::Object);

    // ========================================================================
    // 6. flash.text.*
    // ========================================================================
    let tf_fmt = inst("flash.text", "TextFormat");
    c.add(
        ClassBuilder::class("flash.text", "TextField", "flash.display", "InteractiveObject")
            .complete()
            .ctor(0, 0)
            .prop("text", T::String)
            .prop("htmlText", T::String)
            .prop("defaultTextFormat", tf_fmt.clone())
            .prop("type", T::String)
            .prop("autoSize", T::String)
            .prop("antiAliasType", T::String)
            .prop("gridFitType", T::String)
            .prop("sharpness", T::Number)
            .prop("thickness", T::Number)
            .prop("textColor", T::Uint)
            .ro("textWidth", T::Number)
            .ro("textHeight", T::Number)
            .ro("length", T::Int)
            .ro("numLines", T::Int)
            .prop("maxChars", T::Int)
            .prop("multiline", T::Boolean)
            .prop("wordWrap", T::Boolean)
            .prop("selectable", T::Boolean)
            .prop("border", T::Boolean)
            .prop("borderColor", T::Uint)
            .prop("background", T::Boolean)
            .prop("backgroundColor", T::Uint)
            .prop("embedFonts", T::Boolean)
            .prop("displayAsPassword", T::Boolean)
            .prop("condenseWhite", T::Boolean)
            .prop("mouseWheelEnabled", T::Boolean)
            .prop("restrict", T::String)
            .prop("scrollH", T::Int)
            .prop("scrollV", T::Int)
            .ro("maxScrollH", T::Int)
            .ro("maxScrollV", T::Int)
            .ro("bottomScrollV", T::Int)
            .ro("caretIndex", T::Int)
            .ro("selectionBeginIndex", T::Int)
            .ro("selectionEndIndex", T::Int)
            .prop("styleSheet", inst("flash.text", "StyleSheet"))
            .prop("alwaysShowSelection", T::Boolean)
            .prop("useRichTextClipboard", T::Boolean)
            .prop("textInteractionMode", T::String)
            .smethod("isFontCompatible", &[T::String, T::String], 2, T::Boolean)
            .method("appendText", &[T::String], 1, T::Void)
            .method("getTextFormat", &[T::Int, T::Int], 0, tf_fmt.clone())
            .method("setTextFormat", &[tf_fmt, T::Int, T::Int], 1, T::Void)
            .method("replaceSelectedText", &[T::String], 1, T::Void)
            .method("replaceText", &[T::Int, T::Int, T::String], 3, T::Void)
            .method("setSelection", &[T::Int, T::Int], 2, T::Void)
            .method("getLineText", &[T::Int], 1, T::String)
            .method("getLineLength", &[T::Int], 1, T::Int)
            .method("getLineOffset", &[T::Int], 1, T::Int)
            .method("getLineMetrics", &[T::Int], 1, inst("flash.text", "TextLineMetrics"))
            .method("getCharBoundaries", &[T::Int], 1, rect_ty.clone())
            .method("getCharIndexAtPoint", &[T::Number, T::Number], 2, T::Int)
            .method("getLineIndexAtPoint", &[T::Number, T::Number], 2, T::Int)
            .method("getFirstCharInParagraph", &[T::Int], 1, T::Int)
            .method("getParagraphLength", &[T::Int], 1, T::Int)
            .method("getImageReference", &[T::String], 1, disp_obj.clone()),
    );
    c.add(
        ClassBuilder::class("flash.text", "TextFormat", "", "Object")
            .complete()
            .ctor(0, 13)
            .prop("font", T::String)
            .prop("size", T::Object)
            .prop("color", T::Object)
            .prop("bold", T::Object)
            .prop("italic", T::Object)
            .prop("underline", T::Object)
            .prop("url", T::String)
            .prop("target", T::String)
            .prop("align", T::String)
            .prop("leftMargin", T::Object)
            .prop("rightMargin", T::Object)
            .prop("indent", T::Object)
            .prop("leading", T::Object)
            .prop("letterSpacing", T::Object)
            .prop("blockIndent", T::Object)
            .prop("bullet", T::Object)
            .prop("kerning", T::Object)
            .prop("tabStops", inst("", "Array")),
    );
    c.add(
        ClassBuilder::class("flash.text", "TextFieldType", "", "Object")
            .final_cls()
            .sconsts(&["DYNAMIC", "INPUT"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.text", "TextFieldAutoSize", "", "Object")
            .final_cls()
            .sconsts(&["CENTER", "LEFT", "NONE", "RIGHT"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.text", "TextFormatAlign", "", "Object")
            .final_cls()
            .sconsts(&["CENTER", "END", "JUSTIFY", "LEFT", "RIGHT", "START"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.text", "AntiAliasType", "", "Object")
            .final_cls()
            .sconsts(&["ADVANCED", "NORMAL"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.text", "GridFitType", "", "Object")
            .final_cls()
            .sconsts(&["NONE", "PIXEL", "SUBPIXEL"], T::String),
    );
    c.add(
        ClassBuilder::class("flash.text", "Font", "", "Object")
            .ro("fontName", T::String)
            .ro("fontStyle", T::String)
            .ro("fontType", T::String)
            .method("hasGlyphs", &[T::String], 1, T::Boolean)
            .smethod("enumerateFonts", &[T::Boolean], 0, inst("", "Array"))
            .smethod("registerFont", &[T::Object], 1, T::Void),
    );
    c.add(ClassBuilder::class("flash.text", "StyleSheet", "flash.events", "EventDispatcher").dynamic_cls());
    c.add(ClassBuilder::class("flash.text", "TextLineMetrics", "", "Object"));
    c.add(ClassBuilder::class("flash.text", "TextSnapshot", "", "Object"));

    // ========================================================================
    // 7. flash.geom.*
    // ========================================================================
    let mat_ty = inst("flash.geom", "Matrix");
    let cx_ty = inst("flash.geom", "ColorTransform");
    c.add(
        ClassBuilder::class("flash.geom", "Point", "", "Object")
            .complete()
            .ctor(0, 2)
            .field("x", T::Number)
            .field("y", T::Number)
            .ro("length", T::Number)
            .method("add", &[pt_ty.clone()], 1, pt_ty.clone())
            .method("subtract", &[pt_ty.clone()], 1, pt_ty.clone())
            .method("clone", &[], 0, pt_ty.clone())
            .method("copyFrom", &[pt_ty.clone()], 1, T::Void)
            .method("equals", &[pt_ty.clone()], 1, T::Boolean)
            .method("normalize", &[T::Number], 1, T::Void)
            .method("offset", &[T::Number, T::Number], 2, T::Void)
            .method("setTo", &[T::Number, T::Number], 2, T::Void)
            .method("toString", &[], 0, T::String)
            .smethod("distance", &[pt_ty.clone(), pt_ty.clone()], 2, T::Number)
            .smethod("interpolate", &[pt_ty.clone(), pt_ty.clone(), T::Number], 3, pt_ty.clone())
            .smethod("polar", &[T::Number, T::Number], 2, pt_ty.clone()),
    );
    c.add(
        ClassBuilder::class("flash.geom", "Rectangle", "", "Object")
            .complete()
            .ctor(0, 4)
            .field("x", T::Number)
            .field("y", T::Number)
            .field("width", T::Number)
            .field("height", T::Number)
            .prop("left", T::Number)
            .prop("right", T::Number)
            .prop("top", T::Number)
            .prop("bottom", T::Number)
            .prop("topLeft", pt_ty.clone())
            .prop("bottomRight", pt_ty.clone())
            .prop("size", pt_ty.clone())
            .method("clone", &[], 0, rect_ty.clone())
            .method("copyFrom", &[rect_ty.clone()], 1, T::Void)
            .method("contains", &[T::Number, T::Number], 2, T::Boolean)
            .method("containsPoint", &[pt_ty.clone()], 1, T::Boolean)
            .method("containsRect", &[rect_ty.clone()], 1, T::Boolean)
            .method("equals", &[rect_ty.clone()], 1, T::Boolean)
            .method("inflate", &[T::Number, T::Number], 2, T::Void)
            .method("inflatePoint", &[pt_ty.clone()], 1, T::Void)
            .method("intersection", &[rect_ty.clone()], 1, rect_ty.clone())
            .method("intersects", &[rect_ty.clone()], 1, T::Boolean)
            .method("isEmpty", &[], 0, T::Boolean)
            .method("offset", &[T::Number, T::Number], 2, T::Void)
            .method("offsetPoint", &[pt_ty.clone()], 1, T::Void)
            .method("setEmpty", &[], 0, T::Void)
            .method("setTo", &[T::Number, T::Number, T::Number, T::Number], 4, T::Void)
            .method("union", &[rect_ty.clone()], 1, rect_ty.clone())
            .method("toString", &[], 0, T::String),
    );
    c.add(
        ClassBuilder::class("flash.geom", "Matrix", "", "Object")
            .complete()
            .ctor(0, 6)
            .field("a", T::Number)
            .field("b", T::Number)
            .field("c", T::Number)
            .field("d", T::Number)
            .field("tx", T::Number)
            .field("ty", T::Number)
            .method("clone", &[], 0, mat_ty.clone())
            .method("concat", &[mat_ty.clone()], 1, T::Void)
            .method("copyColumnFrom", &[T::Uint, inst("flash.geom", "Vector3D")], 2, T::Void)
            .method("copyColumnTo", &[T::Uint, inst("flash.geom", "Vector3D")], 2, T::Void)
            .method("copyFrom", &[mat_ty.clone()], 1, T::Void)
            .method("copyRowFrom", &[T::Uint, inst("flash.geom", "Vector3D")], 2, T::Void)
            .method("copyRowTo", &[T::Uint, inst("flash.geom", "Vector3D")], 2, T::Void)
            .method("createBox", &[T::Number, T::Number, T::Number, T::Number, T::Number], 2, T::Void)
            .method("createGradientBox", &[T::Number, T::Number, T::Number, T::Number, T::Number], 2, T::Void)
            .method("deltaTransformPoint", &[pt_ty.clone()], 1, pt_ty.clone())
            .method("identity", &[], 0, T::Void)
            .method("invert", &[], 0, T::Void)
            .method("rotate", &[T::Number], 1, T::Void)
            .method("scale", &[T::Number, T::Number], 2, T::Void)
            .method("setTo", &[T::Number, T::Number, T::Number, T::Number, T::Number, T::Number], 6, T::Void)
            .method("transformPoint", &[pt_ty.clone()], 1, pt_ty)
            .method("translate", &[T::Number, T::Number], 2, T::Void)
            .method("toString", &[], 0, T::String),
    );
    c.add(
        ClassBuilder::class("flash.geom", "ColorTransform", "", "Object")
            .complete()
            .ctor(0, 8)
            .field("redMultiplier", T::Number)
            .field("greenMultiplier", T::Number)
            .field("blueMultiplier", T::Number)
            .field("alphaMultiplier", T::Number)
            .field("redOffset", T::Number)
            .field("greenOffset", T::Number)
            .field("blueOffset", T::Number)
            .field("alphaOffset", T::Number)
            .prop("color", T::Uint)
            .method("concat", &[cx_ty.clone()], 1, T::Void)
            .method("toString", &[], 0, T::String),
    );
    c.add(
        ClassBuilder::class("flash.geom", "Transform", "", "Object")
            .prop("matrix", mat_ty.clone())
            .prop("colorTransform", cx_ty.clone())
            .ro("concatenatedMatrix", mat_ty)
            .ro("concatenatedColorTransform", cx_ty)
            .ro("pixelBounds", rect_ty)
            .prop("matrix3D", inst("flash.geom", "Matrix3D")),
    );
    c.add(ClassBuilder::class("flash.geom", "Vector3D", "", "Object").ctor(0, 4));
    c.add(ClassBuilder::class("flash.geom", "Matrix3D", "", "Object").ctor(0, 1));
    c.add(ClassBuilder::class("flash.geom", "PerspectiveProjection", "", "Object"));

    // ========================================================================
    // 8. Companion Packages (flash.system, flash.ui, flash.media, flash.filters, flash.external)
    // ========================================================================
    let app_dom = inst("flash.system", "ApplicationDomain");
    c.add(
        ClassBuilder::class("flash.system", "ApplicationDomain", "", "Object")
            .final_cls()
            .ctor(0, 1)
            .sro("currentDomain", app_dom.clone())
            .ro("parentDomain", app_dom.clone())
            .prop("domainMemory", ba_ty)
            .method("getDefinition", &[T::String], 1, T::Object)
            .method("hasDefinition", &[T::String], 1, T::Boolean)
            .method("getQualifiedDefinitionNames", &[], 0, T::Vector(Box::new(T::String))),
    );
    c.add(
        ClassBuilder::class("flash.system", "LoaderContext", "", "Object")
            .ctor(0, 3)
            .field("checkPolicyFile", T::Boolean)
            .field("applicationDomain", app_dom)
            .field("securityDomain", inst("flash.system", "SecurityDomain"))
            .field("allowCodeImport", T::Boolean)
            .field("allowLoadBytesCodeExecution", T::Boolean)
            .field("parameters", T::Object),
    );
    c.add(
        ClassBuilder::class("flash.system", "SecurityDomain", "", "Object")
            .sro("currentDomain", inst("flash.system", "SecurityDomain")),
    );
    c.add(
        ClassBuilder::class("flash.system", "Security", "", "Object")
            .final_cls()
            .sconsts(
                &[
                    "APPLICATION",
                    "LOCAL_TRUSTED",
                    "LOCAL_WITH_FILE",
                    "LOCAL_WITH_NETWORK",
                    "REMOTE",
                ],
                T::String,
            )
            .sro("sandboxType", T::String)
            .smethod_rest("allowDomain", 0, T::Void)
            .smethod_rest("allowInsecureDomain", 0, T::Void)
            .smethod("loadPolicyFile", &[T::String], 1, T::Void),
    );
    c.add(ClassBuilder::class("flash.system", "Capabilities", "", "Object").final_cls());
    c.add(
        ClassBuilder::class("flash.system", "System", "", "Object")
            .final_cls()
            .sro("totalMemory", T::Uint)
            .sro("totalMemoryNumber", T::Number)
            .sro("freeMemory", T::Number)
            .sro("privateMemory", T::Number)
            .smethod("gc", &[], 0, T::Void)
            .smethod("setClipboard", &[T::String], 1, T::Void)
            .smethod("exit", &[T::Uint], 1, T::Void),
    );
    c.add(
        ClassBuilder::class("flash.ui", "Keyboard", "", "Object")
            .final_cls()
            .complete()
            .sconsts(
                &[
                    "BACKSPACE", "CAPS_LOCK", "CONTROL", "DELETE", "DOWN", "END", "ENTER",
                    "ESCAPE", "HOME", "INSERT", "LEFT", "PAGE_DOWN", "PAGE_UP", "RIGHT", "SHIFT",
                    "SPACE", "TAB", "UP", "ALTERNATE", "COMMAND", "EQUAL", "MINUS", "COMMA",
                    "PERIOD", "SLASH", "BACKQUOTE", "LEFTBRACKET", "BACKSLASH", "RIGHTBRACKET",
                    "QUOTE", "SEMICOLON", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K",
                    "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
                    "NUMBER_0", "NUMBER_1", "NUMBER_2", "NUMBER_3", "NUMBER_4", "NUMBER_5",
                    "NUMBER_6", "NUMBER_7", "NUMBER_8", "NUMBER_9", "NUMPAD_0", "NUMPAD_1",
                    "NUMPAD_2", "NUMPAD_3", "NUMPAD_4", "NUMPAD_5", "NUMPAD_6", "NUMPAD_7",
                    "NUMPAD_8", "NUMPAD_9", "NUMPAD_ADD", "NUMPAD_DECIMAL", "NUMPAD_DIVIDE",
                    "NUMPAD_ENTER", "NUMPAD_MULTIPLY", "NUMPAD_SUBTRACT", "F1", "F2", "F3", "F4",
                    "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12", "F13", "F14", "F15",
                ],
                T::Uint,
            )
            .sro("capsLock", T::Boolean)
            .sro("numLock", T::Boolean)
            .smethod("isAccessible", &[], 0, T::Boolean),
    );
    c.add(
        ClassBuilder::class("flash.ui", "Mouse", "", "Object")
            .final_cls()
            .sprop("cursor", T::String)
            .smethod("hide", &[], 0, T::Void)
            .smethod("show", &[], 0, T::Void),
    );
    c.add(
        ClassBuilder::class("flash.ui", "KeyLocation", "", "Object")
            .final_cls()
            .sconsts(&["D_PAD", "LEFT", "NUM_PAD", "RIGHT", "STANDARD"], T::Uint),
    );
    c.add(
        ClassBuilder::class("flash.ui", "MouseCursor", "", "Object")
            .final_cls()
            .sconsts(&["ARROW", "AUTO", "BUTTON", "HAND", "IBEAM"], T::String),
    );
    c.add(ClassBuilder::class("flash.ui", "ContextMenu", "flash.events", "EventDispatcher"));
    c.add(ClassBuilder::class("flash.ui", "ContextMenuItem", "flash.events", "EventDispatcher"));
    c.add(ClassBuilder::class("flash.media", "Sound", "flash.events", "EventDispatcher").ctor(0, 2));
    c.add(ClassBuilder::class("flash.media", "SoundChannel", "flash.events", "EventDispatcher"));
    c.add(
        ClassBuilder::class("flash.media", "SoundTransform", "", "Object")
            .final_cls()
            .ctor(0, 2)
            .prop("volume", T::Number)
            .prop("pan", T::Number)
            .prop("leftToLeft", T::Number)
            .prop("leftToRight", T::Number)
            .prop("rightToLeft", T::Number)
            .prop("rightToRight", T::Number),
    );
    c.add(
        ClassBuilder::class("flash.media", "SoundMixer", "", "Object")
            .final_cls()
            .sprop("soundTransform", inst("flash.media", "SoundTransform"))
            .smethod("stopAll", &[], 0, T::Void),
    );
    c.add(ClassBuilder::class("flash.filters", "BitmapFilter", "", "Object"));
    c.add(
        ClassBuilder::class("flash.filters", "BitmapFilterQuality", "", "Object")
            .final_cls()
            .sconsts(&["HIGH", "LOW", "MEDIUM"], T::Int),
    );
    c.add(
        ClassBuilder::class("flash.filters", "BitmapFilterType", "", "Object")
            .final_cls()
            .sconsts(&["FULL", "INNER", "OUTER"], T::String),
    );
    for flt in [
        "DropShadowFilter",
        "BlurFilter",
        "GlowFilter",
        "BevelFilter",
        "ColorMatrixFilter",
        "ConvolutionFilter",
        "GradientGlowFilter",
        "GradientBevelFilter",
    ] {
        c.add(ClassBuilder::class("flash.filters", flt, "flash.filters", "BitmapFilter").final_cls().ctor_rest(0));
    }
    c.add(
        ClassBuilder::class("flash.external", "ExternalInterface", "", "Object")
            .final_cls()
            .sro("available", T::Boolean)
            .sro("objectID", T::String)
            .smethod("addCallback", &[T::String, T::Function], 2, T::Void)
            .smethod_rest("call", 1, T::Any),
    );
    c.add_pkg_fn("flash.system", "fscommand", &[T::String, T::String], 1, false, T::Void);
    c.add(ClassBuilder::class("flash.media", "Video", "flash.display", "DisplayObject").ctor(0, 2));
    c.add(ClassBuilder::class("flash.media", "SoundLoaderContext", "", "Object").ctor(0, 2));
    c.add(ClassBuilder::class("flash.media", "Camera", "flash.events", "EventDispatcher"));
    c.add(ClassBuilder::class("flash.media", "Microphone", "flash.events", "EventDispatcher"));
    c.add(ClassBuilder::class("flash.display", "PNGEncoderOptions", "", "Object").final_cls().ctor(0, 1));
    c.add(ClassBuilder::class("flash.display", "JPEGEncoderOptions", "", "Object").final_cls().ctor(0, 1));
    c.add(ClassBuilder::class("flash.display", "Shader", "", "Object").ctor(0, 1));
    c.add(ClassBuilder::class("flash.xml", "XMLNode", "", "Object").ctor(2, 2));
    c.add(ClassBuilder::class("flash.xml", "XMLDocument", "flash.xml", "XMLNode").ctor(0, 1));

    c.finish()
}
