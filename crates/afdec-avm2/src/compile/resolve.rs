//! Symbol, Package, Namespace, and Append-Only CoW `ConstantPool` Resolver for `Afdec-AS3`.
//!
//! Resolves:
//! - `@ns#<id>` declaration anchors & `ns#<id>::` accesses directly to stable pool indices;
//! - `mn#<id>::` explicit multiname anchors;
//! - `rtqname(nsExpr)::` runtime namespace qualifiers;
//! - Dotted package-qualified class names (`flash.events.Event`) directly to `QName`s
//!   (never mistakenly treating packages as runtime objects on the global scope!);
//! - Class-member namespace collision detection (emitting `DialectError::SymbolResolution`
//!   with `candidate_namespaces` if a colliding member is accessed without `ns#<id>::`).

use crate::ast::{
    ClassDecl, ClassMember, CompilationUnit, ConstLiteral, Expr, Ident, ImportDecl, PropName,
    PropQualifier, TopLevelDecl, TypeRef, Visibility,
};
use crate::builtins::BuiltinCatalog;
use crate::error::DialectError;
pub use crate::index::MemberTraitEntry;
use crate::index::{PoolSymbolIndex, StructureOwnerIndex};
use crate::pool::{
    AbcString, ConstantKind, ConstantPool, MultinameInfo, NamespaceInfo, NamespaceKind, NsSet,
};
use crate::types::{AbcFileSnapshot, OptionDetail};
use crate::verify::ClassHierarchyProvider;
use afdec_core::SourceSpan;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::sync::Arc;

/// Property lookup context for accurate static vs instance member disambiguation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropLookupMode {
    /// Explicit `this.prop` access (strictly instance traits in instance methods, strictly static traits in static methods).
    ExplicitThis,
    /// Unqualified lexical `prop` access (scope chain lookup across own traits, imports, and open namespaces).
    Lexical,
    /// Property access on an arbitrary receiver `obj.prop`.
    Member,
}

/// Compilation environment for a class, interface, or script unit.
#[derive(Debug, Clone)]
pub struct ClassCompileEnv {
    pub pkg_uri: String,
    pub class_idx: Option<usize>,
    pub class_name: Option<AbcString>,
    pub is_interface: bool,
    pub primary_private_ns: Option<u32>,
    pub protected_ns: Option<u32>,
    pub static_protected_ns: Option<u32>,
    pub interface_ns: Option<u32>,
    /// Short class name -> package URI (from explicit `import pkg.Name;`).
    pub imported_classes: FxHashMap<String, String>,
    /// Wildcard imported package URIs (`import pkg.*;`).
    pub wildcard_pkgs: Vec<String>,
    /// Shared zero-copy baseline constant-pool package/symbol index from `AbcSemanticIndex`.
    pub(crate) base_pool_symbols: Arc<PoolSymbolIndex>,
    /// Shared zero-copy baseline class/script structure index from `AbcSemanticIndex`.
    pub(crate) base_structure: Arc<StructureOwnerIndex>,
    /// Unit-local package URIs introduced by imports or package declarations.
    pub(crate) extra_package_uris: FxHashSet<String>,
    /// Unit-local `(package_uri, symbol_name)` definitions introduced by imports or declarations.
    pub(crate) extra_package_defs: FxHashSet<(String, String)>,
    /// Unit-local `short_name -> Vec<pkg_uri>` class definitions.
    pub(crate) extra_classes: FxHashMap<String, Vec<String>>,
    /// 100% lossless open-scope namespace indices (`PackageNamespace`, `PackageInternalNs`,
    /// `ProtectedNamespace`, `StaticProtectedNs`) harvested across all methods of the owning class
    /// and/or target method body without any heuristic truncation.
    pub inherited_open_namespaces: Vec<u32>,
    /// Enclosing class traits grouped by local name (CoW `Arc`-shared for $O(1)$ single-method compile).
    pub member_traits: Arc<FxHashMap<AbcString, Vec<MemberTraitEntry>>>,
    /// Declared custom `namespace foo = "uri";` -> `ns_idx`.
    pub custom_ns_decls: FxHashMap<AbcString, u32>,
    /// Own script-level `const` variable names (for `OP_initproperty` in `sinit`).
    pub own_script_consts: FxHashSet<AbcString>,
    /// File-private (`PrivateNs`) out-of-package companion class/interface/function/var definitions.
    pub unit_private_defs: FxHashMap<AbcString, u32>,
}

impl ClassCompileEnv {
    /// Builds a compilation environment from an existing class (`class_idx`) inside `abc` in $O(1)$
    /// using `abc`'s exact CoW semantic index (100% lossless open-`NsSet` union, zero truncation).
    pub fn from_existing_class(
        abc: &AbcFileSnapshot,
        class_idx: Option<usize>,
        imports: &[ImportDecl],
    ) -> Self {
        Self::for_class_and_method(abc, class_idx, None, imports)
    }

    /// Builds a single-method compilation environment deterministically merging 100% of open
    /// `NsSet` namespaces from `target_method_idx`'s own original `MethodBodySlot` (and closures)
    /// with 100% of open `NsSet` namespaces across all methods of `class_idx`.
    pub fn for_method(
        abc: &AbcFileSnapshot,
        class_idx: Option<usize>,
        target_method_idx: u32,
        imports: &[ImportDecl],
    ) -> Self {
        Self::for_class_and_method(abc, class_idx, Some(target_method_idx), imports)
    }

    fn for_class_and_method(
        abc: &AbcFileSnapshot,
        class_idx: Option<usize>,
        target_method_idx: Option<u32>,
        imports: &[ImportDecl],
    ) -> Self {
        let sem = abc.semantic_index();
        let mut env = Self::base_from_semantic_index(&sem, imports);

        if let Some(cidx) = class_idx {
            if let Some(layout) = sem.structure.class_layouts.get(cidx) {
                env.pkg_uri = layout.pkg_uri.as_str().to_owned();
                env.class_idx = Some(cidx);
                env.class_name = Some(layout.class_name.clone());
                env.is_interface = layout.is_interface;
                env.primary_private_ns = layout.primary_private_ns;
                env.protected_ns = layout.protected_ns;
                env.static_protected_ns = layout.static_protected_ns;
                env.interface_ns = layout.interface_ns;
                env.member_traits = Arc::clone(&layout.member_traits);

                if !env.pkg_uri.is_empty() && !sem.is_known_package_uri(&env.pkg_uri) {
                    env.extra_package_uris.insert(env.pkg_uri.clone());
                }

                let cls_open = sem.class_open_namespaces(cidx);
                env.inherited_open_namespaces.extend_from_slice(cls_open);
            }
        }

        if let Some(midx) = target_method_idx {
            for ns_id in sem.method_open_namespaces(midx) {
                if !env.inherited_open_namespaces.contains(&ns_id) {
                    env.inherited_open_namespaces.push(ns_id);
                }
            }
        }

        env
    }

    /// Builds a base environment seeded zero-copy from `abc.semantic_index()` + `imports`.
    pub fn base_from_abc(abc: &AbcFileSnapshot, imports: &[ImportDecl]) -> Self {
        let sem = abc.semantic_index();
        Self::base_from_semantic_index(&sem, imports)
    }

    fn base_from_semantic_index(
        sem: &crate::index::AbcSemanticIndex,
        imports: &[ImportDecl],
    ) -> Self {
        let mut imported_classes = FxHashMap::default();
        let mut wildcard_pkgs = Vec::new();
        let mut extra_package_uris = FxHashSet::default();
        let mut extra_package_defs = FxHashSet::default();

        for imp in imports {
            let pkg = imp.package_uri();
            if !pkg.is_empty() && !sem.is_known_package_uri(&pkg) {
                extra_package_uris.insert(pkg.clone());
            }
            if imp.wildcard {
                if !pkg.is_empty() && !wildcard_pkgs.contains(&pkg) {
                    wildcard_pkgs.push(pkg);
                }
            } else if let Some(name) = imp.imported_name() {
                if !pkg.is_empty() && !sem.is_known_package_symbol(&pkg, name) {
                    extra_package_defs.insert((pkg.clone(), name.to_owned()));
                }
                imported_classes.insert(name.to_owned(), pkg);
            }
        }

        Self {
            pkg_uri: String::new(),
            class_idx: None,
            class_name: None,
            is_interface: false,
            primary_private_ns: None,
            protected_ns: None,
            static_protected_ns: None,
            interface_ns: None,
            imported_classes,
            wildcard_pkgs,
            base_pool_symbols: Arc::clone(&sem.pool_symbols),
            base_structure: Arc::clone(&sem.structure),
            extra_package_uris,
            extra_package_defs,
            extra_classes: FxHashMap::default(),
            inherited_open_namespaces: Vec::new(),
            member_traits: Arc::new(FxHashMap::default()),
            custom_ns_decls: FxHashMap::default(),
            own_script_consts: FxHashSet::default(),
            unit_private_defs: FxHashMap::default(),
        }
    }

    /// Inserts `entry` for `name` into `self.member_traits`, triggering `Arc::make_mut` only if
    /// `entry` is not already present (preserving zero-clone CoW on unchanged whole-class compiles).
    pub fn register_member_trait(&mut self, name: AbcString, entry: MemberTraitEntry) {
        if self
            .member_traits
            .get(&name)
            .is_some_and(|bucket| bucket.contains(&entry))
        {
            return;
        }
        let bucket = Arc::make_mut(&mut self.member_traits)
            .entry(name)
            .or_default();
        if !bucket.contains(&entry) {
            bucket.push(entry);
        }
    }

    fn class_packages_for_short_name<'a>(&'a self, short_name: &str) -> SmallVec<[&'a str; 2]> {
        let mut out: SmallVec<[&'a str; 2]> = SmallVec::new();
        if let Some(pkgs) = self.base_structure.abc_classes.get(short_name) {
            for p in pkgs {
                if !out.contains(&p.as_str()) {
                    out.push(p.as_str());
                }
            }
        }
        if let Some(pkgs) = self.extra_classes.get(short_name) {
            for p in pkgs {
                if !out.contains(&p.as_str()) {
                    out.push(p.as_str());
                }
            }
        }
        out
    }

    /// Returns all known package URIs defining `short_name` across local ABC, unit, optional
    /// external `ClassHierarchyProvider` (host `ApplicationDomainIndex`), and Flash Player built-ins.
    pub fn class_packages_for_short_name_with(
        &self,
        short_name: &str,
        hierarchy: Option<&dyn ClassHierarchyProvider>,
    ) -> SmallVec<[Arc<str>; 2]> {
        let mut out: SmallVec<[Arc<str>; 2]> = SmallVec::new();
        for p in self.class_packages_for_short_name(short_name) {
            if !out.iter().any(|e| e.as_ref() == p) {
                out.push(Arc::from(p));
            }
        }
        if let Some(h) = hierarchy {
            for p in h.packages_for_short_name(short_name) {
                if !out.iter().any(|e| e.as_ref() == p.as_ref()) {
                    out.push(p);
                }
            }
        } else {
            for p in BuiltinCatalog::global().packages_for_short_name(short_name) {
                if !out.iter().any(|e| e.as_ref() == p.as_ref()) {
                    out.push(p);
                }
            }
        }
        out
    }

    fn is_known_pkg_uri(&self, pkg: &str) -> bool {
        self.is_known_pkg_uri_with(pkg, None)
    }

    pub fn is_known_pkg_uri_with(
        &self,
        pkg: &str,
        hierarchy: Option<&dyn ClassHierarchyProvider>,
    ) -> bool {
        self.base_pool_symbols.pool_package_uris.contains(pkg)
            || self.base_structure.struct_package_uris.contains(pkg)
            || self.extra_package_uris.contains(pkg)
            || hierarchy.is_some_and(|h| h.has_package(pkg))
            || BuiltinCatalog::global().has_package(pkg)
    }

    fn is_known_pkg_qualified_def(&self, pkg: &str, sym: &str) -> bool {
        self.is_known_pkg_qualified_def_with(pkg, sym, None)
    }

    pub fn is_known_pkg_qualified_def_with(
        &self,
        pkg: &str,
        sym: &str,
        hierarchy: Option<&dyn ClassHierarchyProvider>,
    ) -> bool {
        if self.base_pool_symbols.builtin_package_uris.contains(pkg) {
            return true;
        }
        if self.class_packages_for_short_name(sym).contains(&pkg) {
            return true;
        }
        let pair = (pkg.to_owned(), sym.to_owned());
        if self.base_pool_symbols.pool_package_defs.contains(&pair)
            || self.base_structure.struct_package_defs.contains(&pair)
            || self.extra_package_defs.contains(&pair)
        {
            return true;
        }
        if let Some(h) = hierarchy {
            if h.has_package_symbol(pkg, sym) {
                return true;
            }
        }
        BuiltinCatalog::global().has_package_symbol(pkg, sym)
    }

    /// Registers declared members from a parsed `ClassDecl` (including newly added fields/methods/anchors)
    /// into `self.member_traits` and `self.custom_ns_decls` before compiling method bodies.
    pub fn register_class_decl_members(
        &mut self,
        pool: &mut ConstantPool,
        cls: &ClassDecl,
    ) -> Result<(), DialectError> {
        // Pass 1: custom `namespace` declarations first so forward-referenced visibilities resolve to real URIs
        for m in &cls.members {
            if let ClassMember::Namespace(nd) = m {
                let ns_idx = if let Some(id) = nd.ns_anchor {
                    check_ns_bound(pool, id, nd.span)?;
                    id
                } else {
                    let uri = nd.uri.clone().unwrap_or_else(|| {
                        if self.pkg_uri.is_empty() {
                            nd.name.raw.clone()
                        } else {
                            AbcString::from_utf8(&format!("{}:{}", self.pkg_uri, nd.name.as_str()))
                        }
                    });
                    let uri_idx = pool.intern_string(uri)?;
                    pool.intern_namespace(NamespaceInfo {
                        kind: NamespaceKind::Namespace,
                        name: uri_idx,
                    })?
                };
                self.custom_ns_decls.insert(nd.name.raw.clone(), ns_idx);
            }
        }
        // Pass 2: `use namespace` directives and fields/methods
        for m in &cls.members {
            match m {
                ClassMember::UseNamespace(ns_id) => {
                    self.activate_use_namespace(pool, ns_id)?;
                }
                ClassMember::Field(f) => {
                    let ns_idx = self.resolve_decl_namespace(
                        pool,
                        &f.visibility,
                        f.ns_anchor,
                        f.is_static,
                        false,
                        f.span,
                    )?;
                    let entry = MemberTraitEntry {
                        ns_idx,
                        is_static: f.is_static,
                        is_const: f.is_const,
                    };
                    self.register_member_trait(f.name.raw.clone(), entry);
                }
                ClassMember::Method(md) => {
                    if md.kind == crate::ast::MethodKind::Constructor {
                        continue;
                    }
                    let ns_idx = self.resolve_decl_namespace(
                        pool,
                        &md.visibility,
                        md.ns_anchor,
                        md.is_static,
                        false,
                        md.span,
                    )?;
                    let entry = MemberTraitEntry {
                        ns_idx,
                        is_static: md.is_static,
                        is_const: false,
                    };
                    self.register_member_trait(md.name.raw.clone(), entry);
                }
                ClassMember::Namespace(_) | ClassMember::StaticInit(_) => {}
            }
        }
        Ok(())
    }

    /// Registers top-level `namespace` declarations from a slice of `TopLevelDecl` into `self.custom_ns_decls`.
    pub fn register_top_level_namespaces(
        &mut self,
        pool: &mut ConstantPool,
        decls: &[TopLevelDecl],
    ) -> Result<(), DialectError> {
        for d in decls {
            if let TopLevelDecl::Namespace(nd) = d {
                let ns_idx = if let Some(id) = nd.ns_anchor {
                    check_ns_bound(pool, id, nd.span)?;
                    id
                } else {
                    let uri = nd.uri.clone().unwrap_or_else(|| {
                        if self.pkg_uri.is_empty() {
                            nd.name.raw.clone()
                        } else {
                            AbcString::from_utf8(&format!("{}:{}", self.pkg_uri, nd.name.as_str()))
                        }
                    });
                    let uri_idx = pool.intern_string(uri)?;
                    pool.intern_namespace(NamespaceInfo {
                        kind: NamespaceKind::Namespace,
                        name: uri_idx,
                    })?
                };
                self.custom_ns_decls.insert(nd.name.raw.clone(), ns_idx);
            }
        }
        Ok(())
    }

    /// Activates a `use namespace <ident>;` directive by adding its namespace index to `inherited_open_namespaces`.
    pub fn activate_use_namespace(
        &mut self,
        pool: &mut ConstantPool,
        ns_ident: &Ident,
    ) -> Result<(), DialectError> {
        let ns_idx = if let Some(&id) = self.custom_ns_decls.get(&ns_ident.raw) {
            id
        } else if ns_ident.as_str() == "AS3" {
            let uri_idx = pool.intern_string("http://adobe.com/AS3/2006/builtin")?;
            pool.intern_namespace(NamespaceInfo {
                kind: NamespaceKind::Namespace,
                name: uri_idx,
            })?
        } else {
            let uri_idx = pool.intern_string(ns_ident.raw.clone())?;
            pool.intern_namespace(NamespaceInfo {
                kind: NamespaceKind::Namespace,
                name: uri_idx,
            })?
        };
        if !self.inherited_open_namespaces.contains(&ns_idx) {
            self.inherited_open_namespaces.push(ns_idx);
        }
        Ok(())
    }

    /// Registers a slice of `ImportDecl`s (used for both package imports and out-of-package helper imports).
    pub fn add_import_decls(&mut self, imports: &[ImportDecl]) {
        for imp in imports {
            let pkg = imp.package_uri();
            if !pkg.is_empty() && !self.is_known_pkg_uri(&pkg) {
                self.extra_package_uris.insert(pkg.clone());
            }
            if imp.wildcard {
                if !pkg.is_empty() && !self.wildcard_pkgs.contains(&pkg) {
                    self.wildcard_pkgs.push(pkg);
                }
            } else if let Some(name) = imp.imported_name() {
                if !pkg.is_empty() && !self.is_known_pkg_qualified_def(&pkg, name) {
                    self.extra_package_defs
                        .insert((pkg.clone(), name.to_owned()));
                }
                self.imported_classes.insert(name.to_owned(), pkg);
            }
        }
    }

    /// Checks whether `name` is an own `const` trait on the enclosing class matching `want_static`.
    pub fn is_own_class_const(&self, name: &AbcString, want_static: bool) -> bool {
        self.member_traits
            .get(name)
            .is_some_and(|entries| entries.iter().any(|e| e.is_const && e.is_static == want_static))
    }

    /// Registers pre-indexed file-private (`PrivateNs`) out-of-package definitions for forward
    /// and mutual companion class/interface/helper references within the same compilation unit.
    pub fn add_unit_private_defs(
        &mut self,
        defs: &FxHashMap<AbcString, u32>,
        file_private_ns: Option<u32>,
    ) {
        for (k, &ns) in defs {
            self.unit_private_defs.insert(k.clone(), ns);
            if !self.inherited_open_namespaces.contains(&ns) {
                self.inherited_open_namespaces.push(ns);
            }
        }
        if let Some(priv_ns) = file_private_ns {
            if self.primary_private_ns.is_none() {
                self.primary_private_ns = Some(priv_ns);
            }
            if !self.inherited_open_namespaces.contains(&priv_ns) {
                self.inherited_open_namespaces.push(priv_ns);
            }
        }
    }

    /// Registers imports from a `CompilationUnit`.
    pub fn add_unit_imports(&mut self, unit: &CompilationUnit) {
        if let Some(ref pkg) = unit.package.name {
            if !pkg.is_empty() {
                self.pkg_uri = pkg.as_str().to_owned();
                if !self.is_known_pkg_uri(&self.pkg_uri) {
                    self.extra_package_uris.insert(self.pkg_uri.clone());
                }
            }
        }
        for imp in &unit.package.imports {
            let pkg = imp.package_uri();
            if !pkg.is_empty() && !self.is_known_pkg_uri(&pkg) {
                self.extra_package_uris.insert(pkg.clone());
            }
            if imp.wildcard {
                if !pkg.is_empty() && !self.wildcard_pkgs.contains(&pkg) {
                    self.wildcard_pkgs.push(pkg);
                }
            } else if let Some(name) = imp.imported_name() {
                if !pkg.is_empty() && !self.is_known_pkg_qualified_def(&pkg, name) {
                    self.extra_package_defs
                        .insert((pkg.clone(), name.to_owned()));
                }
                self.imported_classes.insert(name.to_owned(), pkg);
            }
        }
        for item in &unit.package.items {
            match item {
                TopLevelDecl::Class(c) => {
                    let cname = c.name.as_str();
                    if !self.pkg_uri.is_empty() && !self.is_known_pkg_qualified_def(&self.pkg_uri, cname)
                    {
                        self.extra_package_defs
                            .insert((self.pkg_uri.clone(), cname.to_owned()));
                    }
                    if !self
                        .class_packages_for_short_name(cname)
                        .contains(&self.pkg_uri.as_str())
                    {
                        self.extra_classes
                            .entry(cname.to_owned())
                            .or_default()
                            .push(self.pkg_uri.clone());
                    }
                }
                TopLevelDecl::Interface(i) => {
                    let iname = i.name.as_str();
                    if !self.pkg_uri.is_empty() && !self.is_known_pkg_qualified_def(&self.pkg_uri, iname)
                    {
                        self.extra_package_defs
                            .insert((self.pkg_uri.clone(), iname.to_owned()));
                    }
                    if !self
                        .class_packages_for_short_name(iname)
                        .contains(&self.pkg_uri.as_str())
                    {
                        self.extra_classes
                            .entry(iname.to_owned())
                            .or_default()
                            .push(self.pkg_uri.clone());
                    }
                }
                TopLevelDecl::Function(f)
                    if !self.pkg_uri.is_empty()
                        && !self.is_known_pkg_qualified_def(&self.pkg_uri, f.name.as_str()) =>
                {
                    self.extra_package_defs
                        .insert((self.pkg_uri.clone(), f.name.as_str().to_owned()));
                }
                TopLevelDecl::Var(v)
                    if !self.pkg_uri.is_empty()
                        && !self.is_known_pkg_qualified_def(&self.pkg_uri, v.name.as_str()) =>
                {
                    self.extra_package_defs
                        .insert((self.pkg_uri.clone(), v.name.as_str().to_owned()));
                }
                TopLevelDecl::Namespace(n)
                    if !self.pkg_uri.is_empty()
                        && !self.is_known_pkg_qualified_def(&self.pkg_uri, n.name.as_str()) =>
                {
                    self.extra_package_defs
                        .insert((self.pkg_uri.clone(), n.name.as_str().to_owned()));
                }
                _ => {}
            }
        }
    }

    /// Read-only fast path resolving an already-interned declaration namespace without mutating `pool`.
    pub fn try_resolve_existing_decl_namespace(
        &self,
        pool: &ConstantPool,
        vis: &Visibility,
        ns_anchor: Option<u32>,
        is_static: bool,
        is_top_level: bool,
    ) -> Option<u32> {
        if let Some(id) = ns_anchor {
            return (id != 0 && id <= pool.namespace_len()).then_some(id);
        }
        let lookup_ns = |kind: NamespaceKind, uri: &str| -> Option<u32> {
            let uri_idx = pool.lookup_string_str(uri)?;
            pool.lookup_namespace(NamespaceInfo {
                kind,
                name: uri_idx,
            })
        };
        match vis {
            Visibility::Public => {
                let uri = if is_top_level {
                    self.pkg_uri.as_str()
                } else {
                    ""
                };
                lookup_ns(NamespaceKind::PackageNamespace, uri)
            }
            Visibility::Internal => {
                lookup_ns(NamespaceKind::PackageInternalNs, self.pkg_uri.as_str())
            }
            Visibility::Private => self.primary_private_ns,
            Visibility::Protected => {
                if is_static {
                    self.static_protected_ns.or_else(|| {
                        lookup_ns(NamespaceKind::StaticProtectedNs, &self.protected_uri())
                    })
                } else {
                    self.protected_ns.or_else(|| {
                        lookup_ns(NamespaceKind::ProtectedNamespace, &self.protected_uri())
                    })
                }
            }
            Visibility::Default => {
                if self.is_interface && !is_top_level {
                    self.interface_ns
                        .or_else(|| lookup_ns(NamespaceKind::Namespace, &self.protected_uri()))
                } else if is_top_level {
                    lookup_ns(NamespaceKind::PackageInternalNs, self.pkg_uri.as_str())
                } else {
                    lookup_ns(NamespaceKind::PackageNamespace, "")
                }
            }
            Visibility::Custom(id) => self
                .custom_ns_decls
                .get(&id.raw)
                .copied()
                .or_else(|| lookup_ns(NamespaceKind::Namespace, id.as_str())),
        }
    }

    /// Resolves a declaration's visibility + optional `@ns#<id>` anchor into a 1-based namespace index.
    pub fn resolve_decl_namespace(
        &mut self,
        pool: &mut ConstantPool,
        vis: &Visibility,
        ns_anchor: Option<u32>,
        is_static: bool,
        is_top_level: bool,
        span: SourceSpan,
    ) -> Result<u32, DialectError> {
        if let Some(id) = ns_anchor {
            check_ns_bound(pool, id, span)?;
            return Ok(id);
        }
        match vis {
            Visibility::Public => {
                let uri = if is_top_level { self.pkg_uri.as_str() } else { "" };
                let uri_idx = pool.intern_string(uri)?;
                Ok(pool.intern_namespace(NamespaceInfo {
                    kind: NamespaceKind::PackageNamespace,
                    name: uri_idx,
                })?)
            }
            Visibility::Internal => {
                let uri_idx = pool.intern_string(self.pkg_uri.as_str())?;
                Ok(pool.intern_namespace(NamespaceInfo {
                    kind: NamespaceKind::PackageInternalNs,
                    name: uri_idx,
                })?)
            }
            Visibility::Private => {
                if let Some(pns) = self.primary_private_ns {
                    return Ok(pns);
                }
                let uri = match &self.class_name {
                    Some(cn) if !self.pkg_uri.is_empty() => {
                        format!("{}:{}", self.pkg_uri, cn.as_str())
                    }
                    Some(cn) => cn.as_str().to_owned(),
                    None => self.pkg_uri.clone(),
                };
                let uri_idx = pool.intern_string(uri)?;
                let pns = pool.alloc_private_namespace(uri_idx)?;
                self.primary_private_ns = Some(pns);
                Ok(pns)
            }
            Visibility::Protected => {
                if is_static {
                    if let Some(sp) = self.static_protected_ns {
                        return Ok(sp);
                    }
                    let uri = self.protected_uri();
                    let uri_idx = pool.intern_string(uri)?;
                    let sp = pool.intern_namespace(NamespaceInfo {
                        kind: NamespaceKind::StaticProtectedNs,
                        name: uri_idx,
                    })?;
                    self.static_protected_ns = Some(sp);
                    Ok(sp)
                } else {
                    if let Some(p) = self.protected_ns {
                        return Ok(p);
                    }
                    let uri = self.protected_uri();
                    let uri_idx = pool.intern_string(uri)?;
                    let p = pool.intern_namespace(NamespaceInfo {
                        kind: NamespaceKind::ProtectedNamespace,
                        name: uri_idx,
                    })?;
                    self.protected_ns = Some(p);
                    Ok(p)
                }
            }
            Visibility::Default => {
                if self.is_interface && !is_top_level {
                    if let Some(ins) = self.interface_ns {
                        return Ok(ins);
                    }
                    let uri = self.protected_uri();
                    let uri_idx = pool.intern_string(uri)?;
                    let ins = pool.intern_namespace(NamespaceInfo {
                        kind: NamespaceKind::Namespace,
                        name: uri_idx,
                    })?;
                    self.interface_ns = Some(ins);
                    Ok(ins)
                } else if is_top_level {
                    let uri_idx = pool.intern_string(self.pkg_uri.as_str())?;
                    Ok(pool.intern_namespace(NamespaceInfo {
                        kind: NamespaceKind::PackageInternalNs,
                        name: uri_idx,
                    })?)
                } else {
                    let uri_idx = pool.intern_string("")?;
                    Ok(pool.intern_namespace(NamespaceInfo {
                        kind: NamespaceKind::PackageNamespace,
                        name: uri_idx,
                    })?)
                }
            }
            Visibility::Custom(id) => {
                if let Some(&ns_idx) = self.custom_ns_decls.get(&id.raw) {
                    return Ok(ns_idx);
                }
                let uri_idx = pool.intern_string(id.raw.clone())?;
                Ok(pool.intern_namespace(NamespaceInfo {
                    kind: NamespaceKind::Namespace,
                    name: uri_idx,
                })?)
            }
        }
    }

    fn protected_uri(&self) -> String {
        match &self.class_name {
            Some(cn) if !self.pkg_uri.is_empty() => format!("{}:{}", self.pkg_uri, cn.as_str()),
            Some(cn) => cn.as_str().to_owned(),
            None => self.pkg_uri.clone(),
        }
    }

    /// Interns a `TypeRef` into a `ConstantPool` multiname index (`0` for `*`).
    pub fn intern_type_ref(
        &self,
        pool: &mut ConstantPool,
        ty: &TypeRef,
    ) -> Result<u32, DialectError> {
        self.intern_type_ref_with(pool, ty, None)
    }

    /// Interns a `TypeRef` into a `ConstantPool` multiname index (`0` for `*`), resolving
    /// single-segment names against `hierarchy` (host `ApplicationDomainIndex`) and Flash built-ins.
    pub fn intern_type_ref_with(
        &self,
        pool: &mut ConstantPool,
        ty: &TypeRef,
        hierarchy: Option<&dyn ClassHierarchyProvider>,
    ) -> Result<u32, DialectError> {
        match ty {
            TypeRef::Any => Ok(0),
            TypeRef::Void => Ok(pool.intern_qname(NamespaceKind::PackageNamespace, "", "void")?),
            TypeRef::Parameterized { base, params } => {
                let qname = if base.simple_name() == Some("Vector") {
                    pool.intern_qname(NamespaceKind::PackageNamespace, "__AS3__.vec", "Vector")?
                } else {
                    self.intern_type_ref_with(pool, base, hierarchy)?
                };
                let mut p_indices = SmallVec::with_capacity(params.len());
                for p in params {
                    p_indices.push(self.intern_type_ref_with(pool, p, hierarchy)?);
                }
                Ok(pool.intern_multiname(MultinameInfo::TypeName {
                    qname,
                    params: p_indices,
                })?)
            }
            TypeRef::Named {
                parts,
                ns_anchor,
                mn_anchor,
            } => {
                let span = parts.first().map(|p| p.span).unwrap_or_default();
                if let Some(mn_id) = mn_anchor {
                    check_mn_bound(pool, *mn_id, span)?;
                    return Ok(*mn_id);
                }
                let last = parts.last().ok_or_else(|| DialectError::Compile {
                    span: Some(span),
                    message: "empty type name".to_owned(),
                })?;
                if let Some(ns_id) = ns_anchor {
                    check_ns_bound(pool, *ns_id, span)?;
                    let name_idx = pool.intern_string(last.raw.clone())?;
                    return Ok(pool.intern_multiname(MultinameInfo::QName {
                        ns: *ns_id,
                        name: name_idx,
                    })?);
                }
                if parts.len() >= 2 {
                    let pkg = parts[..parts.len() - 1]
                        .iter()
                        .map(Ident::as_str)
                        .collect::<Vec<_>>()
                        .join(".");
                    let uri_idx = pool.intern_string(pkg)?;
                    let ns_idx = pool.intern_namespace(NamespaceInfo {
                        kind: NamespaceKind::PackageNamespace,
                        name: uri_idx,
                    })?;
                    let name_idx = pool.intern_string(last.raw.clone())?;
                    return Ok(pool.intern_multiname(MultinameInfo::QName {
                        ns: ns_idx,
                        name: name_idx,
                    })?);
                }

                // Single-segment type name resolution
                let name_str = last.as_str();
                if name_str == "*" {
                    return Ok(0);
                }
                if name_str == "Vector" {
                    return Ok(pool.intern_qname(
                        NamespaceKind::PackageNamespace,
                        "__AS3__.vec",
                        "Vector",
                    )?);
                }
                if is_top_level_builtin_type(name_str) {
                    let uri_idx = pool.intern_string("")?;
                    let ns_idx = pool.intern_namespace(NamespaceInfo {
                        kind: NamespaceKind::PackageNamespace,
                        name: uri_idx,
                    })?;
                    let name_idx = pool.intern_string(last.raw.clone())?;
                    return Ok(pool.intern_multiname(MultinameInfo::QName {
                        ns: ns_idx,
                        name: name_idx,
                    })?);
                }
                if let Some(&priv_ns) = self.unit_private_defs.get(&last.raw) {
                    let name_idx = pool.intern_string(last.raw.clone())?;
                    return Ok(pool.intern_multiname(MultinameInfo::QName {
                        ns: priv_ns,
                        name: name_idx,
                    })?);
                }
                if let Some(imp_pkg) = self.imported_classes.get(name_str) {
                    let uri_idx = pool.intern_string(imp_pkg.as_str())?;
                    let ns_idx = pool.intern_namespace(NamespaceInfo {
                        kind: NamespaceKind::PackageNamespace,
                        name: uri_idx,
                    })?;
                    let name_idx = pool.intern_string(last.raw.clone())?;
                    return Ok(pool.intern_multiname(MultinameInfo::QName {
                        ns: ns_idx,
                        name: name_idx,
                    })?);
                }
                let pkgs = self.class_packages_for_short_name_with(name_str, hierarchy);
                if !pkgs.is_empty() {
                    if pkgs.iter().any(|p| p.as_ref() == self.pkg_uri.as_str()) {
                        let uri_idx = pool.intern_string_str(self.pkg_uri.as_str())?;
                        let ns_idx = pool.intern_namespace(NamespaceInfo {
                            kind: NamespaceKind::PackageNamespace,
                            name: uri_idx,
                        })?;
                        let name_idx = pool.intern_string(last.raw.clone())?;
                        return Ok(pool.intern_multiname(MultinameInfo::QName {
                            ns: ns_idx,
                            name: name_idx,
                        })?);
                    }
                    for wp in &self.wildcard_pkgs {
                        if pkgs.iter().any(|p| p.as_ref() == wp.as_str()) {
                            let uri_idx = pool.intern_string_str(wp.as_str())?;
                            let ns_idx = pool.intern_namespace(NamespaceInfo {
                                kind: NamespaceKind::PackageNamespace,
                                name: uri_idx,
                            })?;
                            let name_idx = pool.intern_string(last.raw.clone())?;
                            return Ok(pool.intern_multiname(MultinameInfo::QName {
                                ns: ns_idx,
                                name: name_idx,
                            })?);
                        }
                    }
                    if pkgs.len() == 1 {
                        let uri_idx = pool.intern_string_str(pkgs[0].as_ref())?;
                        let ns_idx = pool.intern_namespace(NamespaceInfo {
                            kind: NamespaceKind::PackageNamespace,
                            name: uri_idx,
                        })?;
                        let name_idx = pool.intern_string(last.raw.clone())?;
                        return Ok(pool.intern_multiname(MultinameInfo::QName {
                            ns: ns_idx,
                            name: name_idx,
                        })?);
                    }
                }

                // Fallback for external/cross-SWF type names not present in the local ABC:
                // if we have open non-root packages (`self.pkg_uri` and/or `import pkg.*`),
                // emit a compile-time `Multiname` across `[pkg_uri, wildcard_pkgs..., ""]`
                // so `avmplus` and `ApplicationDomainIndex` resolve cross-SWF superclasses/types!
                if !self.pkg_uri.is_empty() || !self.wildcard_pkgs.is_empty() {
                    let mut ns_indices: SmallVec<[u32; 4]> = SmallVec::new();
                    let mut push_pkg_ns = |pkg: &str| -> Result<(), DialectError> {
                        let u = pool.intern_string_str(pkg)?;
                        let n = pool.intern_namespace(NamespaceInfo {
                            kind: NamespaceKind::PackageNamespace,
                            name: u,
                        })?;
                        if !ns_indices.contains(&n) {
                            ns_indices.push(n);
                        }
                        Ok(())
                    };
                    if !self.pkg_uri.is_empty() {
                        push_pkg_ns(self.pkg_uri.as_str())?;
                    }
                    for wp in &self.wildcard_pkgs {
                        if !wp.is_empty() {
                            push_pkg_ns(wp.as_str())?;
                        }
                    }
                    push_pkg_ns("")?;
                    let name_idx = pool.intern_string(last.raw.clone())?;
                    if ns_indices.len() == 1 {
                        return Ok(pool.intern_multiname(MultinameInfo::QName {
                            ns: ns_indices[0],
                            name: name_idx,
                        })?);
                    }
                    let ns_set = pool.intern_ns_set(NsSet::new(ns_indices.into_vec()))?;
                    return Ok(pool.intern_multiname(MultinameInfo::Multiname {
                        name: name_idx,
                        ns_set,
                    })?);
                }

                // Root package with no wildcard imports: top-level package QName
                let uri_idx = pool.intern_string("")?;
                let ns_idx = pool.intern_namespace(NamespaceInfo {
                    kind: NamespaceKind::PackageNamespace,
                    name: uri_idx,
                })?;
                let name_idx = pool.intern_string(last.raw.clone())?;
                Ok(pool.intern_multiname(MultinameInfo::QName {
                    ns: ns_idx,
                    name: name_idx,
                })?)
            }
        }
    }

    /// Interns a `PropName` for property/lexical access.
    pub fn intern_prop_name(
        &self,
        pool: &mut ConstantPool,
        prop: &PropName,
        is_this_or_lexical: bool,
        is_static_ctx: bool,
    ) -> Result<u32, DialectError> {
        let mode = if is_this_or_lexical {
            PropLookupMode::Lexical
        } else {
            PropLookupMode::Member
        };
        self.intern_prop_name_with_mode(pool, prop, mode, is_static_ctx)
    }

    /// Interns a `PropName` with explicit lookup mode (`ExplicitThis` vs `Lexical` vs `Member`).
    /// Enforces namespace disambiguation for same-staticness collisions without false errors
    /// when a class declares both a static and an instance member of the same name.
    pub fn intern_prop_name_with_mode(
        &self,
        pool: &mut ConstantPool,
        prop: &PropName,
        mode: PropLookupMode,
        is_static_ctx: bool,
    ) -> Result<u32, DialectError> {
        match prop {
            PropName::Ident { ns, is_attr, name } => match ns {
                PropQualifier::MnId(mn_id) => {
                    check_mn_bound(pool, *mn_id, name.span)?;
                    Ok(*mn_id)
                }
                PropQualifier::NsId(ns_id) => {
                    check_ns_bound(pool, *ns_id, name.span)?;
                    let name_idx = pool.intern_string(name.raw.clone())?;
                    let mn = if *is_attr {
                        MultinameInfo::QNameA {
                            ns: *ns_id,
                            name: name_idx,
                        }
                    } else {
                        MultinameInfo::QName {
                            ns: *ns_id,
                            name: name_idx,
                        }
                    };
                    Ok(pool.intern_multiname(mn)?)
                }
                PropQualifier::Rtqname(_) => {
                    let name_idx = pool.intern_string(name.raw.clone())?;
                    let mn = if *is_attr {
                        MultinameInfo::RTQNameA { name: name_idx }
                    } else {
                        MultinameInfo::RTQName { name: name_idx }
                    };
                    Ok(pool.intern_multiname(mn)?)
                }
                PropQualifier::StaticNs(ns_ident) => {
                    let ns_idx = if let Some(&idx) = self.custom_ns_decls.get(&ns_ident.raw) {
                        idx
                    } else if ns_ident.as_str() == "AS3" {
                        let uri_idx = pool.intern_string("http://adobe.com/AS3/2006/builtin")?;
                        pool.intern_namespace(NamespaceInfo {
                            kind: NamespaceKind::Namespace,
                            name: uri_idx,
                        })?
                    } else {
                        let uri_idx = pool.intern_string(ns_ident.raw.clone())?;
                        pool.intern_namespace(NamespaceInfo {
                            kind: NamespaceKind::Namespace,
                            name: uri_idx,
                        })?
                    };
                    let name_idx = pool.intern_string(name.raw.clone())?;
                    let mn = if *is_attr {
                        MultinameInfo::QNameA {
                            ns: ns_idx,
                            name: name_idx,
                        }
                    } else {
                        MultinameInfo::QName {
                            ns: ns_idx,
                            name: name_idx,
                        }
                    };
                    Ok(pool.intern_multiname(mn)?)
                }
                PropQualifier::None => {
                    if mode != PropLookupMode::Member && !*is_attr {
                        // 1. Check enclosing class member traits (with static vs instance disambiguation!)
                        if let Some(entries) = self.member_traits.get(&name.raw) {
                            let same_kind_ns: Vec<u32> = {
                                let mut v = Vec::new();
                                for e in entries.iter().filter(|e| e.is_static == is_static_ctx) {
                                    if !v.contains(&e.ns_idx) {
                                        v.push(e.ns_idx);
                                    }
                                }
                                v
                            };
                            if same_kind_ns.len() > 1 {
                                let candidates: Vec<String> =
                                    same_kind_ns.iter().map(|id| format!("ns#{id}")).collect();
                                return Err(DialectError::SymbolResolution {
                                    line: name.span.start_line,
                                    column: name.span.start_column,
                                    span: name.span,
                                    symbol: name.as_str().to_owned(),
                                    candidate_namespaces: candidates.clone(),
                                    message: format!(
                                        "ambiguous member `{}` matches multiple namespaces ({}); qualify with `ns#<id>::{}`",
                                        name.as_str(),
                                        candidates.join(", "),
                                        name.as_str()
                                    ),
                                });
                            }
                            if same_kind_ns.len() == 1 {
                                let name_idx = pool.intern_string(name.raw.clone())?;
                                return Ok(pool.intern_multiname(MultinameInfo::QName {
                                    ns: same_kind_ns[0],
                                    name: name_idx,
                                })?);
                            }
                            // Only in unqualified Lexical access inside an instance method may we
                            // fall back to static traits of the enclosing class (NEVER on `this.x`!).
                            if mode == PropLookupMode::Lexical && !is_static_ctx {
                                let static_ns: Vec<u32> = {
                                    let mut v = Vec::new();
                                    for e in entries.iter().filter(|e| e.is_static) {
                                        if !v.contains(&e.ns_idx) {
                                            v.push(e.ns_idx);
                                        }
                                    }
                                    v
                                };
                                if static_ns.len() > 1 {
                                    let candidates: Vec<String> =
                                        static_ns.iter().map(|id| format!("ns#{id}")).collect();
                                    return Err(DialectError::SymbolResolution {
                                        line: name.span.start_line,
                                        column: name.span.start_column,
                                        span: name.span,
                                        symbol: name.as_str().to_owned(),
                                        candidate_namespaces: candidates.clone(),
                                        message: format!(
                                            "ambiguous member `{}` matches multiple namespaces ({}); qualify with `ns#<id>::{}`",
                                            name.as_str(),
                                            candidates.join(", "),
                                            name.as_str()
                                        ),
                                    });
                                }
                                if static_ns.len() == 1 {
                                    // Emit QName ONLY if no inherited instance member can shadow it;
                                    // using open_ns_set Multiname (which contains private/protected/public)
                                    // lets AVM2 scope walk find inherited instance members on `this` first
                                    // and static members on `Class` next!
                                    let ns_set = self.intern_open_ns_set(pool)?;
                                    let name_idx = pool.intern_string(name.raw.clone())?;
                                    return Ok(pool.intern_multiname(MultinameInfo::Multiname {
                                        name: name_idx,
                                        ns_set,
                                    })?);
                                }
                            }
                        }

                        if mode == PropLookupMode::Lexical {
                            // 2. Check `Vector` built-in
                            if name.as_str() == "Vector" {
                                return Ok(pool.intern_qname(
                                    NamespaceKind::PackageNamespace,
                                    "__AS3__.vec",
                                    "Vector",
                                )?);
                            }

                            // 3. Check file-private companion definitions (`PrivateNs`)
                            if let Some(&priv_ns) = self.unit_private_defs.get(&name.raw) {
                                let name_idx = pool.intern_string(name.raw.clone())?;
                                return Ok(pool.intern_multiname(MultinameInfo::QName {
                                    ns: priv_ns,
                                    name: name_idx,
                                })?);
                            }

                            // 4. Check explicit imports
                            if let Some(imp_pkg) = self.imported_classes.get(name.as_str()) {
                                let uri_idx = pool.intern_string(imp_pkg.as_str())?;
                                let ns_idx = pool.intern_namespace(NamespaceInfo {
                                    kind: NamespaceKind::PackageNamespace,
                                    name: uri_idx,
                                })?;
                                let name_idx = pool.intern_string(name.raw.clone())?;
                                return Ok(pool.intern_multiname(MultinameInfo::QName {
                                    ns: ns_idx,
                                    name: name_idx,
                                })?);
                            }
                        }
                    }

                    // 4. Open namespace set `Multiname` (works for public, inherited, dynamic, package-local)
                    let ns_set = self.intern_open_ns_set(pool)?;
                    let name_idx = pool.intern_string(name.raw.clone())?;
                    let mn = if *is_attr {
                        MultinameInfo::MultinameA {
                            name: name_idx,
                            ns_set,
                        }
                    } else {
                        MultinameInfo::Multiname {
                            name: name_idx,
                            ns_set,
                        }
                    };
                    Ok(pool.intern_multiname(mn)?)
                }
            },
            PropName::Computed { ns, is_attr, .. } => match ns {
                PropQualifier::MnId(mn_id) => {
                    check_mn_bound(pool, *mn_id, SourceSpan::default())?;
                    Ok(*mn_id)
                }
                PropQualifier::Rtqname(_) => {
                    let mn = if *is_attr {
                        MultinameInfo::RTQNameLA
                    } else {
                        MultinameInfo::RTQNameL
                    };
                    Ok(pool.intern_multiname(mn)?)
                }
                PropQualifier::NsId(ns_id) => {
                    check_ns_bound(pool, *ns_id, SourceSpan::default())?;
                    let set = pool.intern_ns_set(NsSet::new(vec![*ns_id]))?;
                    let mn = if *is_attr {
                        MultinameInfo::MultinameLA { ns_set: set }
                    } else {
                        MultinameInfo::MultinameL { ns_set: set }
                    };
                    Ok(pool.intern_multiname(mn)?)
                }
                PropQualifier::StaticNs(ns_ident) => {
                    let ns_idx = if let Some(&idx) = self.custom_ns_decls.get(&ns_ident.raw) {
                        idx
                    } else {
                        let uri_idx = pool.intern_string(ns_ident.raw.clone())?;
                        pool.intern_namespace(NamespaceInfo {
                            kind: NamespaceKind::Namespace,
                            name: uri_idx,
                        })?
                    };
                    let set = pool.intern_ns_set(NsSet::new(vec![ns_idx]))?;
                    let mn = if *is_attr {
                        MultinameInfo::MultinameLA { ns_set: set }
                    } else {
                        MultinameInfo::MultinameL { ns_set: set }
                    };
                    Ok(pool.intern_multiname(mn)?)
                }
                PropQualifier::None => {
                    let ns_set = self.intern_open_ns_set(pool)?;
                    let mn = if *is_attr {
                        MultinameInfo::MultinameLA { ns_set }
                    } else {
                        MultinameInfo::MultinameL { ns_set }
                    };
                    Ok(pool.intern_multiname(mn)?)
                }
            },
        }
    }

    /// Pure read-only check whether a dotted member expression (`flash.events.Event`) denotes a
    /// package-qualified class/symbol reference, returning `(pkg_uri, symbol_ident)` without mutating
    /// any constant pool.
    pub fn match_pkg_qualified_qname<'a>(&self, expr: &'a Expr) -> Option<(String, &'a Ident)> {
        self.match_pkg_qualified_qname_with(expr, None)
    }

    /// Pure read-only package-qualified QName matcher consulting optional external `hierarchy`.
    pub fn match_pkg_qualified_qname_with<'a>(
        &self,
        expr: &'a Expr,
        hierarchy: Option<&dyn ClassHierarchyProvider>,
    ) -> Option<(String, &'a Ident)> {
        let mut parts: SmallVec<[&'a Ident; 6]> = SmallVec::new();
        let mut cur = expr;
        loop {
            match cur {
                Expr::Member {
                    object,
                    prop:
                        PropName::Ident {
                            ns: PropQualifier::None,
                            is_attr: false,
                            name,
                        },
                } => {
                    parts.push(name);
                    cur = object;
                }
                Expr::Lexical(PropName::Ident {
                    ns: PropQualifier::None,
                    is_attr: false,
                    name,
                }) => {
                    parts.push(name);
                    break;
                }
                _ => return None,
            }
        }
        if parts.len() < 2 {
            return None;
        }
        parts.reverse();
        let pkg = parts[..parts.len() - 1]
            .iter()
            .map(|id| id.as_str())
            .collect::<Vec<_>>()
            .join(".");
        let last = *parts.last().unwrap();
        if !self.is_known_pkg_qualified_def_with(&pkg, last.as_str(), hierarchy) {
            return None;
        }
        Some((pkg, last))
    }

    /// Checks whether a dotted member expression (`flash.events.Event`) denotes a package-qualified
    /// class reference (packages are namespaces in AVM2, NOT runtime objects!).
    pub fn try_resolve_pkg_qualified_qname(
        &self,
        expr: &Expr,
        pool: &mut ConstantPool,
    ) -> Option<Result<u32, DialectError>> {
        let (pkg, last) = self.match_pkg_qualified_qname(expr)?;
        Some((|| {
            let uri_idx = pool.intern_string_str(&pkg)?;
            let ns_idx = pool.intern_namespace(NamespaceInfo {
                kind: NamespaceKind::PackageNamespace,
                name: uri_idx,
            })?;
            let name_idx = pool.intern_string(last.raw.clone())?;
            Ok(pool.intern_multiname(MultinameInfo::QName {
                ns: ns_idx,
                name: name_idx,
            })?)
        })())
    }

    /// Interns the standard open `NsSet` for the current class/package/imports.
    pub fn intern_open_ns_set(&self, pool: &mut ConstantPool) -> Result<u32, DialectError> {
        let mut nss: SmallVec<[u32; 16]> = SmallVec::new();
        fn push_ns(
            nss: &mut SmallVec<[u32; 16]>,
            pool: &mut ConstantPool,
            kind: NamespaceKind,
            uri: &str,
        ) -> Result<(), DialectError> {
            let uri_idx = pool.intern_string_str(uri)?;
            let ns_idx = pool.intern_namespace(NamespaceInfo {
                kind,
                name: uri_idx,
            })?;
            if !nss.contains(&ns_idx) {
                nss.push(ns_idx);
            }
            Ok(())
        }

        push_ns(&mut nss, pool, NamespaceKind::PackageNamespace, "")?;
        if !self.pkg_uri.is_empty() {
            push_ns(&mut nss, pool, NamespaceKind::PackageNamespace, &self.pkg_uri)?;
            push_ns(&mut nss, pool, NamespaceKind::PackageInternalNs, &self.pkg_uri)?;
        } else {
            push_ns(&mut nss, pool, NamespaceKind::PackageInternalNs, "")?;
        }
        if let Some(p) = self.protected_ns {
            if !nss.contains(&p) {
                nss.push(p);
            }
        }
        if let Some(sp) = self.static_protected_ns {
            if !nss.contains(&sp) {
                nss.push(sp);
            }
        }
        if let Some(priv_ns) = self.primary_private_ns {
            if !nss.contains(&priv_ns) {
                nss.push(priv_ns);
            }
        }
        for wp in &self.wildcard_pkgs {
            push_ns(&mut nss, pool, NamespaceKind::PackageNamespace, wp)?;
        }
        let ns_len = pool.namespace_len();
        for &inh_ns in &self.inherited_open_namespaces {
            if inh_ns != 0 && inh_ns <= ns_len && !nss.contains(&inh_ns) {
                nss.push(inh_ns);
            }
        }
        Ok(pool.intern_ns_set_slice(&nss)?)
    }
}

/// Extracts the root identifier of a dotted `a.b.c` member expression chain (if any).
pub fn extract_dotted_chain_root(expr: &Expr) -> Option<&Ident> {
    let mut cur = expr;
    let mut depth = 0usize;
    loop {
        match cur {
            Expr::Member {
                object,
                prop:
                    PropName::Ident {
                        ns: PropQualifier::None,
                        is_attr: false,
                        ..
                    },
            } => {
                depth += 1;
                cur = object;
            }
            Expr::Lexical(PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name,
            }) if depth >= 1 => return Some(name),
            _ => return None,
        }
    }
}

/// Converts a `ConstLiteral` into an AVM2 `OptionDetail` (for optional method parameters),
/// honoring parameter declared type (e.g. `uint`) and preserving exact namespace `ConstantKind`.
pub fn intern_option_detail_typed(
    pool: &mut ConstantPool,
    lit: &ConstLiteral,
    param_ty: &TypeRef,
) -> Result<OptionDetail, DialectError> {
    match lit {
        ConstLiteral::Int(v) => {
            if param_ty.simple_name() == Some("uint") && *v >= 0 {
                Ok(OptionDetail {
                    val: pool.intern_uint(*v as u32)?,
                    kind: ConstantKind::Uint,
                })
            } else if param_ty.simple_name() == Some("Number") {
                Ok(OptionDetail {
                    val: pool.intern_double(f64::from(*v))?,
                    kind: ConstantKind::Double,
                })
            } else {
                Ok(OptionDetail {
                    val: pool.intern_int(*v)?,
                    kind: ConstantKind::Int,
                })
            }
        }
        ConstLiteral::Uint(v) => Ok(OptionDetail {
            val: pool.intern_uint(*v)?,
            kind: ConstantKind::Uint,
        }),
        ConstLiteral::Double(bits) => Ok(OptionDetail {
            val: pool.intern_double_bits(*bits)?,
            kind: ConstantKind::Double,
        }),
        ConstLiteral::String(s) => Ok(OptionDetail {
            val: pool.intern_string(s.clone())?,
            kind: ConstantKind::Utf8,
        }),
        ConstLiteral::Bool(true) => Ok(OptionDetail::true_val()),
        ConstLiteral::Bool(false) => Ok(OptionDetail::false_val()),
        ConstLiteral::Null => Ok(OptionDetail::null_val()),
        ConstLiteral::Undefined => Ok(OptionDetail::undefined_val()),
        ConstLiteral::Namespace(ns_id) => {
            check_ns_bound(pool, *ns_id, SourceSpan::default())?;
            let kind = pool
                .get_namespace(*ns_id)
                .ok()
                .flatten()
                .map(|ni| match ni.kind {
                    NamespaceKind::Namespace => ConstantKind::Namespace,
                    NamespaceKind::PackageNamespace => ConstantKind::PackageNamespace,
                    NamespaceKind::PackageInternalNs => ConstantKind::PackageInternalNs,
                    NamespaceKind::ProtectedNamespace => ConstantKind::ProtectedNamespace,
                    NamespaceKind::ExplicitNamespace => ConstantKind::ExplicitNamespace,
                    NamespaceKind::StaticProtectedNs => ConstantKind::StaticProtectedNs,
                    NamespaceKind::PrivateNs => ConstantKind::PrivateNs,
                })
                .unwrap_or(ConstantKind::Namespace);
            Ok(OptionDetail { val: *ns_id, kind })
        }
    }
}

/// Converts a `ConstLiteral` into an AVM2 `OptionDetail` (untyped convenience wrapper).
pub fn intern_option_detail(
    pool: &mut ConstantPool,
    lit: &ConstLiteral,
) -> Result<OptionDetail, DialectError> {
    intern_option_detail_typed(pool, lit, &TypeRef::Any)
}

/// Converts a constant field initializer `Expr` into `(vindex, vkind)` for `TraitData::Slot`/`Const`,
/// returning `None` if the initializer requires runtime execution in `iinit` / `cinit`.
///
/// Enforces AVM2 wire rule: `vindex == 0` ALWAYS pairs with `vkind == None`!
pub fn try_intern_trait_const_init(
    pool: &mut ConstantPool,
    expr: &Expr,
    declared_ty: &TypeRef,
) -> Result<Option<(u32, Option<ConstantKind>)>, DialectError> {
    match expr {
        Expr::Int(v) => {
            if declared_ty.simple_name() == Some("uint") && *v >= 0 {
                let idx = pool.intern_uint(*v as u32)?;
                Ok(Some((idx, Some(ConstantKind::Uint))))
            } else if declared_ty.simple_name() == Some("Number") {
                let idx = pool.intern_double(f64::from(*v))?;
                Ok(Some((idx, Some(ConstantKind::Double))))
            } else {
                let idx = pool.intern_int(*v)?;
                Ok(Some((idx, Some(ConstantKind::Int))))
            }
        }
        Expr::Uint(v) => {
            let idx = pool.intern_uint(*v)?;
            Ok(Some((idx, Some(ConstantKind::Uint))))
        }
        Expr::Double(bits) => {
            let idx = pool.intern_double_bits(*bits)?;
            Ok(Some((idx, Some(ConstantKind::Double))))
        }
        Expr::Nan => {
            let idx = pool.intern_double(f64::NAN)?;
            Ok(Some((idx, Some(ConstantKind::Double))))
        }
        Expr::String(s) => {
            let idx = pool.intern_string(s.clone())?;
            Ok(Some((idx, Some(ConstantKind::Utf8))))
        }
        Expr::Bool(true) => Ok(Some((
            ConstantKind::True.to_u8() as u32,
            Some(ConstantKind::True),
        ))),
        Expr::Bool(false) => Ok(Some((
            ConstantKind::False.to_u8() as u32,
            Some(ConstantKind::False),
        ))),
        Expr::Null => Ok(Some((
            ConstantKind::Null.to_u8() as u32,
            Some(ConstantKind::Null),
        ))),
        Expr::Undefined => Ok(Some((0, None))),
        Expr::NamespaceRef(ns_id) => {
            check_ns_bound(pool, *ns_id, SourceSpan::default())?;
            Ok(Some((*ns_id, Some(ConstantKind::Namespace))))
        }
        _ => Ok(None),
    }
}

pub fn check_ns_bound(
    pool: &ConstantPool,
    ns_id: u32,
    span: SourceSpan,
) -> Result<(), DialectError> {
    if ns_id == 0 || ns_id > pool.namespace_len() {
        return Err(DialectError::SymbolResolution {
            line: span.start_line,
            column: span.start_column,
            span,
            symbol: format!("ns#{ns_id}"),
            candidate_namespaces: Vec::new(),
            message: format!(
                "namespace anchor `ns#{ns_id}` out of bounds (pool has {} namespaces)",
                pool.namespace_len()
            ),
        });
    }
    Ok(())
}

pub fn check_mn_bound(
    pool: &ConstantPool,
    mn_id: u32,
    span: SourceSpan,
) -> Result<(), DialectError> {
    if mn_id == 0 || mn_id > pool.multiname_len() {
        return Err(DialectError::SymbolResolution {
            line: span.start_line,
            column: span.start_column,
            span,
            symbol: format!("mn#{mn_id}"),
            candidate_namespaces: Vec::new(),
            message: format!(
                "multiname anchor `mn#{mn_id}` out of bounds (pool has {} multinames)",
                pool.multiname_len()
            ),
        });
    }
    Ok(())
}

fn is_top_level_builtin_type(name: &str) -> bool {
    matches!(
        name,
        "int"
            | "uint"
            | "Number"
            | "Boolean"
            | "String"
            | "Object"
            | "Array"
            | "Function"
            | "Class"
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
            | "RegExp"
            | "XML"
            | "XMLList"
            | "QName"
            | "Namespace"
            | "Math"
            | "Date"
            | "void"
    )
}
