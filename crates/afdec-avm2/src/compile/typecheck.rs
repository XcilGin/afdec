//! Strict-domain static symbol & type checker for `Afdec-AS3` (`strict_domain: true`).
//!
//! Used by `PatchCompiler` and `Engine::code_write` to statically disambiguate and validate:
//! - `extends` / `implements` legality (unknown base, `final` class, interface vs class);
//! - Type annotations (`TypeRef::Named`, `Vector.<T>`);
//! - Unshadowed lexical identifiers, imports, package-qualified references, and class/inherited members;
//! - Sealed class property reads, read-only `const`/getter-only writes, method existence & arity,
//!   and constructor existence & arity across local ABC classes, host `ApplicationDomainIndex`,
//!   and the Flash Player built-in root `BuiltinCatalog`.

use crate::ast::{
    BinaryOp, ClassDecl, ClassMember, CompilationUnit, Expr, ForInBinding, Ident, InterfaceDecl,
    IntrinsicKind, MethodDecl, MethodKind, ObjectKey, PropName, PropQualifier, Stmt, TopLevelDecl,
    TypeRef, UnaryOp,
};
use crate::builtins::{
    BuiltinCatalog, ExternalMemberKind, ExternalMemberSig, ResolvedPropertyLookup,
};
use crate::compile::resolve::ClassCompileEnv;
use crate::error::DialectError;
use crate::lift::extract_qname_parts;
use crate::pool::NamespaceKind;
use crate::types::{AbcFileSnapshot, InstanceFlags, MethodFlags, TraitAttr, TraitData};
use crate::verify::{
    resolve_multiname_candidates, resolve_multiname_to_class_id, resolve_type_multiname,
    ClassHierarchyProvider, ResolvedClassId, VerifierType,
};
use afdec_core::SourceSpan;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

const MAX_CHAIN_DEPTH: usize = 64;

/// Validates a full [`CompilationUnit`] (class headers, inheritance, fields, and all method bodies)
/// against `abc` + `hierarchy` + `BuiltinCatalog::global()`.
pub fn check_compilation_unit(
    abc: &AbcFileSnapshot,
    unit: &CompilationUnit,
    pkg_uri: &str,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    orig_string_len: u32,
) -> Result<(), DialectError> {
    let mut checker = StrictDomainChecker::new(abc, hierarchy, orig_string_len);
    checker.seed_unit_declarations(unit, pkg_uri);

    for (is_oop, decl) in unit
        .package
        .items
        .iter()
        .map(|d| (false, d))
        .chain(unit.out_of_package_items.iter().map(|d| (true, d)))
    {
        let eff_pkg = if is_oop { "" } else { pkg_uri };
        match decl {
            TopLevelDecl::Class(cls) => {
                let mut env = ClassCompileEnv::from_existing_class(
                    abc,
                    checker.find_local_class_idx(eff_pkg, cls.name.as_str()),
                    &unit.package.imports,
                );
                env.add_unit_imports(unit);
                if is_oop {
                    env.add_import_decls(&unit.out_of_package_imports);
                }
                env.pkg_uri = eff_pkg.to_owned();
                env.class_name = Some(cls.name.raw.clone());
                env.is_interface = false;
                checker.check_class_decl(&env, cls, eff_pkg)?;
            }
            TopLevelDecl::Interface(iface) => {
                let mut env = ClassCompileEnv::from_existing_class(
                    abc,
                    checker.find_local_class_idx(eff_pkg, iface.name.as_str()),
                    &unit.package.imports,
                );
                env.add_unit_imports(unit);
                if is_oop {
                    env.add_import_decls(&unit.out_of_package_imports);
                }
                env.pkg_uri = eff_pkg.to_owned();
                env.class_name = Some(iface.name.raw.clone());
                env.is_interface = true;
                checker.check_interface_decl(&env, iface)?;
            }
            TopLevelDecl::Function(md) => {
                let mut env = ClassCompileEnv::base_from_abc(abc, &unit.package.imports);
                env.add_unit_imports(unit);
                if is_oop {
                    env.add_import_decls(&unit.out_of_package_imports);
                }
                env.pkg_uri = eff_pkg.to_owned();
                checker.check_method_decl(&env, md, None, None, false)?;
            }
            TopLevelDecl::Var(fd) => {
                let mut env = ClassCompileEnv::base_from_abc(abc, &unit.package.imports);
                env.add_unit_imports(unit);
                if is_oop {
                    env.add_import_decls(&unit.out_of_package_imports);
                }
                env.pkg_uri = eff_pkg.to_owned();
                checker.check_type_ref(&env, &fd.ty)?;
                if let Some(ref init) = fd.init {
                    let locals = FxHashMap::default();
                    checker.infer_expr(&env, init, &locals, None, None, false, 0)?;
                }
            }
            TopLevelDecl::ScriptInit(stmts) => {
                let mut env = ClassCompileEnv::base_from_abc(abc, &unit.package.imports);
                env.add_unit_imports(unit);
                env.pkg_uri = eff_pkg.to_owned();
                let mut locals = FxHashMap::default();
                let prev_role = checker.init_role.replace(MethodInitRole::ScriptSinit);
                let res = checker.check_stmts(&env, stmts, &mut locals, None, None, false, 0);
                checker.init_role.set(prev_role);
                res?;
            }
            TopLevelDecl::Namespace(_) => {}
        }
    }

    Ok(())
}

/// Validates a single [`MethodDecl`] edited surgically into `abc` against `env` + `hierarchy` + built-ins.
pub fn check_single_method_decl(
    abc: &AbcFileSnapshot,
    env: &ClassCompileEnv,
    decl: &MethodDecl,
    owner_class_idx: Option<usize>,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    orig_string_len: u32,
) -> Result<(), DialectError> {
    let checker = StrictDomainChecker::new(abc, hierarchy, orig_string_len);
    let (cur_cls, cur_sup) = owner_class_idx
        .and_then(|cidx| abc.instances.get(cidx))
        .map(|inst| {
            let cid = resolve_multiname_to_class_id(abc, inst.name);
            let sup = if inst.super_name != 0 {
                checker.resolve_best_class_id_from_mn(inst.super_name)
            } else {
                Some(ResolvedClassId::new("", "Object"))
            };
            (cid, sup)
        })
        .unwrap_or((None, None));
    checker.check_method_decl(env, decl, cur_cls.as_ref(), cur_sup.as_ref(), decl.is_static)
}

// ============================================================================
// Core Checker Implementation
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MethodInitRole {
    None,
    InstanceCtor,
    ClassCinit,
    ScriptSinit,
}

struct StrictDomainChecker<'a> {
    abc: &'a AbcFileSnapshot,
    hierarchy: Option<&'a dyn ClassHierarchyProvider>,
    orig_string_len: u32,
    local_class_map: FxHashMap<ResolvedClassId, usize>,
    unit_classes: FxHashSet<ResolvedClassId>,
    unit_top_level_syms: FxHashMap<String, VerifierType>,
    class_custom_ns_names: std::cell::RefCell<FxHashSet<String>>,
    in_closure: std::cell::Cell<bool>,
    init_role: std::cell::Cell<MethodInitRole>,
}

impl<'a> StrictDomainChecker<'a> {
    fn new(
        abc: &'a AbcFileSnapshot,
        hierarchy: Option<&'a dyn ClassHierarchyProvider>,
        orig_string_len: u32,
    ) -> Self {
        let mut local_class_map = FxHashMap::default();
        for (cidx, inst) in abc.instances.iter().enumerate() {
            if let Some(cid) = resolve_multiname_to_class_id(abc, inst.name) {
                local_class_map.insert(cid, cidx);
            }
        }
        Self {
            abc,
            hierarchy,
            orig_string_len,
            local_class_map,
            unit_classes: FxHashSet::default(),
            unit_top_level_syms: FxHashMap::default(),
            class_custom_ns_names: std::cell::RefCell::new(FxHashSet::default()),
            in_closure: std::cell::Cell::new(false),
            init_role: std::cell::Cell::new(MethodInitRole::None),
        }
    }

    fn seed_unit_declarations(&mut self, unit: &CompilationUnit, pkg_uri: &str) {
        for (is_oop, decl) in unit
            .package
            .items
            .iter()
            .map(|d| (false, d))
            .chain(unit.out_of_package_items.iter().map(|d| (true, d)))
        {
            let eff_pkg = if is_oop { "" } else { pkg_uri };
            match decl {
                TopLevelDecl::Class(c) => {
                    let cid = ResolvedClassId::new(eff_pkg, c.name.as_str());
                    self.unit_classes.insert(cid.clone());
                    self.unit_top_level_syms
                        .insert(c.name.as_str().to_owned(), VerifierType::Class(cid));
                }
                TopLevelDecl::Interface(i) => {
                    let cid = ResolvedClassId::new(eff_pkg, i.name.as_str());
                    self.unit_classes.insert(cid.clone());
                    self.unit_top_level_syms
                        .insert(i.name.as_str().to_owned(), VerifierType::Class(cid));
                }
                TopLevelDecl::Function(f) => {
                    self.unit_top_level_syms
                        .insert(f.name.as_str().to_owned(), VerifierType::Function);
                }
                TopLevelDecl::Var(v) => {
                    self.unit_top_level_syms
                        .insert(v.name.as_str().to_owned(), VerifierType::Any);
                }
                TopLevelDecl::Namespace(n) => {
                    self.unit_top_level_syms
                        .insert(n.name.as_str().to_owned(), VerifierType::Object);
                }
                TopLevelDecl::ScriptInit(_) => {}
            }
        }
    }

    fn find_local_class_idx(&self, pkg_uri: &str, name: &str) -> Option<usize> {
        let cid = ResolvedClassId::new(pkg_uri, name);
        self.local_class_map.get(&cid).copied()
    }

    fn resolve_best_class_id_from_mn(&self, mn_idx: u32) -> Option<ResolvedClassId> {
        let cands = resolve_multiname_candidates(self.abc, mn_idx);
        for c in &cands {
            if self.has_class(c) {
                return Some(c.clone());
            }
        }
        cands.into_iter().next()
    }

    // ------------------------------------------------------------------------
    // Domain Queries (Local ABC -> Unit -> External Hierarchy -> BuiltinCatalog)
    // ------------------------------------------------------------------------

    fn has_class(&self, cid: &ResolvedClassId) -> bool {
        cid.is_object()
            || self.local_class_map.contains_key(cid)
            || self.unit_classes.contains(cid)
            || self.hierarchy.is_some_and(|h| h.has_class(cid))
            || BuiltinCatalog::global().has_class(cid)
    }

    fn is_interface(&self, cid: &ResolvedClassId) -> bool {
        if let Some(&cidx) = self.local_class_map.get(cid) {
            return self.abc.instances[cidx]
                .flags
                .contains(InstanceFlags::CLASS_INTERFACE);
        }
        if let Some(h) = self.hierarchy {
            if h.is_interface(cid) {
                return true;
            }
        }
        BuiltinCatalog::global()
            .get_class(cid)
            .is_some_and(|d| d.is_interface)
    }

    fn is_final_class(&self, cid: &ResolvedClassId) -> bool {
        if let Some(&cidx) = self.local_class_map.get(cid) {
            return self.abc.instances[cidx]
                .flags
                .contains(InstanceFlags::CLASS_FINAL);
        }
        if let Some(h) = self.hierarchy {
            if h.is_final_class(cid) {
                return true;
            }
        }
        BuiltinCatalog::global()
            .get_class(cid)
            .is_some_and(|d| d.is_final)
    }

    fn is_dynamic_class(&self, cid: &ResolvedClassId) -> bool {
        if cid.is_object() {
            return true;
        }
        if let Some(&cidx) = self.local_class_map.get(cid) {
            return !self.abc.instances[cidx]
                .flags
                .contains(InstanceFlags::CLASS_SEALED);
        }
        if let Some(h) = self.hierarchy {
            if h.is_dynamic_class(cid) {
                return true;
            }
        }
        BuiltinCatalog::global()
            .get_class(cid)
            .is_some_and(|d| d.is_dynamic)
    }

    fn has_complete_members(&self, cid: &ResolvedClassId) -> bool {
        if self.local_class_map.contains_key(cid) {
            return true;
        }
        if let Some(h) = self.hierarchy {
            if h.has_complete_members(cid) {
                return true;
            }
        }
        BuiltinCatalog::global()
            .get_class(cid)
            .is_some_and(|d| d.has_complete_members)
    }

    fn superclass_of(&self, cid: &ResolvedClassId) -> Option<ResolvedClassId> {
        if cid.is_object() {
            return None;
        }
        if let Some(&cidx) = self.local_class_map.get(cid) {
            let inst = &self.abc.instances[cidx];
            if inst.flags.contains(InstanceFlags::CLASS_INTERFACE) {
                return None;
            }
            if inst.super_name == 0 {
                return Some(ResolvedClassId::new("", "Object"));
            }
            return self.resolve_best_class_id_from_mn(inst.super_name);
        }
        if let Some(h) = self.hierarchy {
            if let Some(sup) = h.superclass_of(cid) {
                return Some(sup);
            }
        }
        BuiltinCatalog::global()
            .get_class(cid)
            .and_then(|d| d.superclass.clone())
    }

    fn ctor_arity(&self, cid: &ResolvedClassId) -> Option<(u32, u32, bool)> {
        if let Some(&cidx) = self.local_class_map.get(cid) {
            let iinit = self.abc.instances[cidx].iinit;
            if let Some(m) = self.abc.methods.get(iinit as usize) {
                let total = m.param_types.len() as u32;
                let opt = m.options.as_ref().map_or(0, Vec::len) as u32;
                let has_rest = m.flags.contains(MethodFlags::NEED_REST)
                    || m.flags.contains(MethodFlags::NEED_ARGUMENTS);
                let max = if has_rest { u32::MAX } else { total };
                return Some((total.saturating_sub(opt), max, has_rest));
            }
        }
        if let Some(h) = self.hierarchy {
            if let Some(a) = h.ctor_arity(cid) {
                return Some(a);
            }
        }
        BuiltinCatalog::global()
            .get_class(cid)
            .map(|d| (d.ctor_min_args, d.ctor_max_args, d.ctor_has_rest))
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
        let mut partial_accessor: Option<ResolvedPropertyLookup> = None;

        let merge_or_return = |partial: &mut Option<ResolvedPropertyLookup>,
                               found: ResolvedPropertyLookup|
         -> Option<ResolvedPropertyLookup> {
            let is_getter_only =
                found.primary_sig.kind == ExternalMemberKind::Getter && !found.is_writable;
            let is_setter_only = found.primary_sig.kind == ExternalMemberKind::Setter;
            if let Some(prev) = partial.take() {
                let prev_is_getter = prev.primary_sig.kind == ExternalMemberKind::Getter;
                let prev_is_setter = prev.primary_sig.kind == ExternalMemberKind::Setter;
                if (prev_is_getter && (is_setter_only || found.is_writable))
                    || (prev_is_setter && (is_getter_only || found.primary_sig.kind == ExternalMemberKind::Getter))
                {
                    let mut merged = if prev_is_getter { prev } else { found };
                    merged.is_writable = true;
                    return Some(merged);
                }
                return Some(prev);
            }
            if !is_static && (is_getter_only || is_setter_only) {
                *partial = Some(found);
                None
            } else {
                Some(found)
            }
        };

        while let Some(cid) = cur {
            if depth >= MAX_CHAIN_DEPTH || !visited.insert(cid.clone()) {
                break;
            }
            depth += 1;

            if let Some(&cidx) = self.local_class_map.get(&cid) {
                let inst = &self.abc.instances[cidx];
                let traits = if is_static {
                    &self.abc.classes[cidx].traits
                } else {
                    &inst.traits
                };
                let sigs = extract_local_traits_named(self.abc, traits, member_name, is_static);
                if !sigs.is_empty() {
                    if let Some(found) = ResolvedPropertyLookup::from_sigs(cid.clone(), &sigs) {
                        if let Some(done) = merge_or_return(&mut partial_accessor, found) {
                            return Some(done);
                        }
                    }
                }
                if is_static {
                    return BuiltinCatalog::global().resolve_member(
                        &ResolvedClassId::new("", "Class"),
                        member_name,
                        false,
                    );
                }
                if inst.flags.contains(InstanceFlags::CLASS_INTERFACE) {
                    let mut iq: std::collections::VecDeque<ResolvedClassId> =
                        std::collections::VecDeque::new();
                    for &iface_mn in &inst.interfaces {
                        if let Some(icid) = self.resolve_best_class_id_from_mn(iface_mn) {
                            iq.push_back(icid);
                        }
                    }
                    while let Some(icid) = iq.pop_front() {
                        if !visited.insert(icid.clone()) {
                            continue;
                        }
                        if let Some(&icidx) = self.local_class_map.get(&icid) {
                            let i_inst = &self.abc.instances[icidx];
                            let isigs = extract_local_traits_named(
                                self.abc,
                                &i_inst.traits,
                                member_name,
                                false,
                            );
                            if !isigs.is_empty() {
                                if let Some(found) =
                                    ResolvedPropertyLookup::from_sigs(icid.clone(), &isigs)
                                {
                                    if let Some(done) =
                                        merge_or_return(&mut partial_accessor, found)
                                    {
                                        return Some(done);
                                    }
                                }
                            }
                            for &super_mn in &i_inst.interfaces {
                                if let Some(sid) = self.resolve_best_class_id_from_mn(super_mn) {
                                    iq.push_back(sid);
                                }
                            }
                        } else if let Some(found) = self
                            .hierarchy
                            .and_then(|h| h.resolve_member(&icid, member_name, false))
                            .or_else(|| {
                                BuiltinCatalog::global().resolve_member(&icid, member_name, false)
                            })
                        {
                            if let Some(done) = merge_or_return(&mut partial_accessor, found) {
                                return Some(done);
                            }
                        }
                    }
                    if let Some(obj_found) = BuiltinCatalog::global().resolve_member(
                        &ResolvedClassId::new("", "Object"),
                        member_name,
                        false,
                    ) {
                        if let Some(done) = merge_or_return(&mut partial_accessor, obj_found) {
                            return Some(done);
                        }
                    }
                    break;
                }
                cur = self.superclass_of(&cid);
                continue;
            }

            if let Some(h) = self.hierarchy {
                if let Some(found) = h.resolve_member(&cid, member_name, is_static) {
                    if let Some(done) = merge_or_return(&mut partial_accessor, found) {
                        return Some(done);
                    }
                }
            }
            if let Some(found) =
                BuiltinCatalog::global().resolve_member(&cid, member_name, is_static)
            {
                if let Some(done) = merge_or_return(&mut partial_accessor, found) {
                    return Some(done);
                }
            }
            if is_static {
                break;
            }
            cur = self.superclass_of(&cid);
        }
        partial_accessor
    }

    fn resolve_package_function(
        &self,
        pkg_uri: &str,
        fn_name: &str,
    ) -> Option<ExternalMemberSig> {
        if let Some(h) = self.hierarchy {
            if let Some(sig) = h.resolve_package_function(pkg_uri, fn_name) {
                return Some(sig);
            }
        }
        BuiltinCatalog::global()
            .resolve_package_function(pkg_uri, fn_name)
            .cloned()
    }

    fn resolve_package_const(&self, pkg_uri: &str, const_name: &str) -> Option<VerifierType> {
        if let Some(h) = self.hierarchy {
            if let Some(ty) = h.resolve_package_const(pkg_uri, const_name) {
                return Some(ty);
            }
        }
        BuiltinCatalog::global().resolve_package_const(pkg_uri, const_name)
    }

    // ------------------------------------------------------------------------
    // TypeRef Resolution & Validation
    // ------------------------------------------------------------------------

    fn resolve_named_class(
        &self,
        env: &ClassCompileEnv,
        parts: &[Ident],
    ) -> Option<ResolvedClassId> {
        if parts.is_empty() {
            return None;
        }
        let last = parts.last().unwrap().as_str();
        if parts.len() >= 2 {
            let pkg = parts[..parts.len() - 1]
                .iter()
                .map(Ident::as_str)
                .collect::<Vec<_>>()
                .join(".");
            let cid = ResolvedClassId::new(pkg.as_str(), last);
            return self.has_class(&cid).then_some(cid);
        }

        if last == "Vector" {
            return Some(ResolvedClassId::new("__AS3__.vec", "Vector"));
        }
        // 1. Explicit import
        if let Some(imp_pkg) = env.imported_classes.get(last) {
            let cid = ResolvedClassId::new(imp_pkg.as_str(), last);
            if self.has_class(&cid) {
                return Some(cid);
            }
        }
        // 2. Same package
        let same_pkg = ResolvedClassId::new(env.pkg_uri.as_str(), last);
        if self.has_class(&same_pkg) {
            return Some(same_pkg);
        }
        // 3. Wildcard imports
        for wp in &env.wildcard_pkgs {
            let cid = ResolvedClassId::new(wp.as_str(), last);
            if self.has_class(&cid) {
                return Some(cid);
            }
        }
        // 4. Top-level root package (`""`)
        let root_cid = ResolvedClassId::new("", last);
        if self.has_class(&root_cid) {
            return Some(root_cid);
        }
        // 5. Unique short-name match in ABC / external domain
        let pkgs = env.class_packages_for_short_name_with(last, self.hierarchy);
        if pkgs.len() == 1 {
            let cid = ResolvedClassId::new(pkgs[0].as_ref(), last);
            if self.has_class(&cid) {
                return Some(cid);
            }
        }
        None
    }

    fn check_and_resolve_type_ref(
        &self,
        env: &ClassCompileEnv,
        ty: &TypeRef,
    ) -> Result<VerifierType, DialectError> {
        match ty {
            TypeRef::Any => Ok(VerifierType::Any),
            TypeRef::Void => Ok(VerifierType::Void),
            TypeRef::Parameterized { base, params } => {
                if base.simple_name() == Some("Vector") && params.len() == 1 {
                    let elem = self.check_and_resolve_type_ref(env, &params[0])?;
                    return Ok(VerifierType::Vector(Box::new(elem)));
                }
                let base_ty = self.check_and_resolve_type_ref(env, base)?;
                for p in params {
                    self.check_and_resolve_type_ref(env, p)?;
                }
                Ok(base_ty)
            }
            TypeRef::Named {
                parts,
                ns_anchor,
                mn_anchor,
            } => {
                if ns_anchor.is_some() || mn_anchor.is_some() {
                    return Ok(VerifierType::Any);
                }
                let Some(last) = parts.last() else {
                    return Ok(VerifierType::Any);
                };
                if parts.len() == 1 {
                    match last.as_str() {
                        "*" => return Ok(VerifierType::Any),
                        "void" => return Ok(VerifierType::Void),
                        "Object" => return Ok(VerifierType::Object),
                        "int" => return Ok(VerifierType::Int),
                        "uint" => return Ok(VerifierType::Uint),
                        "Number" => return Ok(VerifierType::Number),
                        "Boolean" => return Ok(VerifierType::Boolean),
                        "String" => return Ok(VerifierType::String),
                        "Function" => return Ok(VerifierType::Function),
                        "Array" => return Ok(VerifierType::Instance(ResolvedClassId::array())),
                        "Vector" => {
                            return Ok(VerifierType::Vector(Box::new(VerifierType::Any)));
                        }
                        _ => {}
                    }
                }
                if let Some(cid) = self.resolve_named_class(env, parts) {
                    if cid.is_object() {
                        return Ok(VerifierType::Object);
                    }
                    return Ok(VerifierType::Instance(cid));
                }
                // Tolerate pre-existing constant-pool symbols when editing a partially mounted commercial SWF
                if self
                    .abc
                    .cpool
                    .has_nonempty_string_within(last.as_str(), self.orig_string_len)
                {
                    return Ok(VerifierType::Any);
                }
                let full_name = parts
                    .iter()
                    .map(Ident::as_str)
                    .collect::<Vec<_>>()
                    .join(".");
                let cands: Vec<String> = env
                    .class_packages_for_short_name_with(last.as_str(), self.hierarchy)
                    .into_iter()
                    .map(|p| {
                        if p.is_empty() {
                            last.as_str().to_owned()
                        } else {
                            format!("{p}.{}", last.as_str())
                        }
                    })
                    .collect();
                Err(sym_err(
                    last.span,
                    full_name.clone(),
                    cands,
                    format!("unknown type `{full_name}` in current ApplicationDomain"),
                ))
            }
        }
    }

    fn check_type_ref(&self, env: &ClassCompileEnv, ty: &TypeRef) -> Result<(), DialectError> {
        self.check_and_resolve_type_ref(env, ty).map(|_| ())
    }

    // ------------------------------------------------------------------------
    // Class / Interface / Method Validation
    // ------------------------------------------------------------------------

    fn check_class_decl(
        &self,
        env: &ClassCompileEnv,
        cls: &ClassDecl,
        pkg_uri: &str,
    ) -> Result<(), DialectError> {
        let cur_cid = ResolvedClassId::new(pkg_uri, cls.name.as_str());
        let mut super_cid = Some(ResolvedClassId::new("", "Object"));

        if let Some(ref sup_ty) = cls.super_name {
            let resolved = self.check_and_resolve_type_ref(env, sup_ty)?;
            if let VerifierType::Instance(ref scid) = resolved {
                if self.is_final_class(scid) {
                    return Err(sym_err(
                        cls.span,
                        scid.to_string(),
                        Vec::new(),
                        format!(
                            "class `{cur_cid}` cannot extend final class `{scid}` (VerifyError #1016)"
                        ),
                    ));
                }
                if self.is_interface(scid) {
                    return Err(sym_err(
                        cls.span,
                        scid.to_string(),
                        Vec::new(),
                        format!(
                            "class `{cur_cid}` cannot extend interface `{scid}` (use `implements`)"
                        ),
                    ));
                }
                super_cid = Some(scid.clone());
            } else if matches!(
                resolved,
                VerifierType::Int
                    | VerifierType::Uint
                    | VerifierType::Number
                    | VerifierType::Boolean
                    | VerifierType::String
                    | VerifierType::Vector(_)
            ) {
                return Err(sym_err(
                    cls.span,
                    resolved.to_string(),
                    Vec::new(),
                    format!(
                        "class `{cur_cid}` cannot extend final built-in `{resolved}` (VerifyError #1016)"
                    ),
                ));
            }
        }

        for intf_ty in &cls.interfaces {
            let resolved = self.check_and_resolve_type_ref(env, intf_ty)?;
            if let VerifierType::Instance(ref icid) = resolved {
                if self.has_class(icid) && !self.is_interface(icid) {
                    return Err(sym_err(
                        cls.span,
                        icid.to_string(),
                        Vec::new(),
                        format!(
                            "class `{cur_cid}` cannot implement concrete class `{icid}` (not an interface)"
                        ),
                    ));
                }
            }
        }

        let mut cls_ns = self.class_custom_ns_names.borrow_mut();
        cls_ns.clear();
        for member in &cls.members {
            if let ClassMember::Namespace(nd) = member {
                cls_ns.insert(nd.name.as_str().to_owned());
            }
        }
        drop(cls_ns);

        for member in &cls.members {
            match member {
                ClassMember::Field(f) => {
                    self.check_type_ref(env, &f.ty)?;
                    if let Some(ref init) = f.init {
                        let locals = FxHashMap::default();
                        self.infer_expr(
                            env,
                            init,
                            &locals,
                            Some(&cur_cid),
                            super_cid.as_ref(),
                            f.is_static,
                            0,
                        )?;
                    }
                }
                ClassMember::Method(md) => {
                    self.check_method_decl(
                        env,
                        md,
                        Some(&cur_cid),
                        super_cid.as_ref(),
                        md.is_static,
                    )?;
                }
                ClassMember::StaticInit(stmts) => {
                    let mut locals = FxHashMap::default();
                    let prev_role = self.init_role.replace(MethodInitRole::ClassCinit);
                    let res = self.check_stmts(
                        env,
                        stmts,
                        &mut locals,
                        Some(&cur_cid),
                        super_cid.as_ref(),
                        true,
                        0,
                    );
                    self.init_role.set(prev_role);
                    res?;
                }
                ClassMember::Namespace(_) | ClassMember::UseNamespace(_) => {}
            }
        }
        self.class_custom_ns_names.borrow_mut().clear();

        Ok(())
    }

    fn check_interface_decl(
        &self,
        env: &ClassCompileEnv,
        iface: &InterfaceDecl,
    ) -> Result<(), DialectError> {
        for ext in &iface.extends {
            let resolved = self.check_and_resolve_type_ref(env, ext)?;
            if let VerifierType::Instance(ref icid) = resolved {
                if self.has_class(icid) && !self.is_interface(icid) {
                    return Err(sym_err(
                        iface.span,
                        icid.to_string(),
                        Vec::new(),
                        format!(
                            "interface `{}` cannot extend concrete class `{icid}`",
                            iface.name.as_str()
                        ),
                    ));
                }
            }
        }
        for member in &iface.members {
            if let ClassMember::Method(md) = member {
                self.check_type_ref(env, &md.return_type)?;
                for p in &md.params {
                    self.check_type_ref(env, &p.ty)?;
                }
            }
        }
        Ok(())
    }

    fn check_method_decl(
        &self,
        env: &ClassCompileEnv,
        decl: &MethodDecl,
        cur_cls: Option<&ResolvedClassId>,
        cur_sup: Option<&ResolvedClassId>,
        is_static_ctx: bool,
    ) -> Result<(), DialectError> {
        if decl.kind != MethodKind::Constructor {
            self.check_type_ref(env, &decl.return_type)?;
        }
        let mut locals: FxHashMap<String, VerifierType> = FxHashMap::default();
        locals.insert(
            "arguments".to_owned(),
            VerifierType::Instance(ResolvedClassId::array()),
        );
        for p in &decl.params {
            let pty = self.check_and_resolve_type_ref(env, &p.ty)?;
            locals.insert(p.name.as_str().to_owned(), pty);
        }
        if let Some(ref rest) = decl.rest_param {
            locals.insert(
                rest.as_str().to_owned(),
                VerifierType::Instance(ResolvedClassId::array()),
            );
        }
        if let Some(ref stmts) = decl.body {
            // Hoist all `var`/`const` declarations in this method body (AS3 function-level scoping)
            self.hoist_locals(env, stmts, &mut locals)?;
            let prev_role = self.init_role.replace(if decl.kind == MethodKind::Constructor {
                MethodInitRole::InstanceCtor
            } else {
                MethodInitRole::None
            });
            let res = self.check_stmts(env, stmts, &mut locals, cur_cls, cur_sup, is_static_ctx, 0);
            self.init_role.set(prev_role);
            res?;
        }
        Ok(())
    }

    fn hoist_locals(
        &self,
        env: &ClassCompileEnv,
        stmts: &[Stmt],
        locals: &mut FxHashMap<String, VerifierType>,
    ) -> Result<(), DialectError> {
        for stmt in stmts {
            match stmt {
                Stmt::VarDecl { decls, .. } => {
                    for d in decls {
                        let ty = self.check_and_resolve_type_ref(env, &d.ty)?;
                        locals.insert(d.name.as_str().to_owned(), ty);
                    }
                }
                Stmt::Block(s) => self.hoist_locals(env, s, locals)?,
                Stmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    self.hoist_locals(env, then_branch, locals)?;
                    if let Some(eb) = else_branch {
                        self.hoist_locals(env, eb, locals)?;
                    }
                }
                Stmt::While { body, .. }
                | Stmt::DoWhile { body, .. }
                | Stmt::With { body, .. } => {
                    self.hoist_locals(env, body, locals)?;
                }
                Stmt::For { init, body, .. } => {
                    if let Some(i) = init {
                        self.hoist_locals(env, std::slice::from_ref(i.as_ref()), locals)?;
                    }
                    self.hoist_locals(env, body, locals)?;
                }
                Stmt::ForIn { binding, body, .. } => {
                    if let ForInBinding::Var { name, ty } = binding {
                        let vty = self.check_and_resolve_type_ref(env, ty)?;
                        locals.insert(name.as_str().to_owned(), vty);
                    }
                    self.hoist_locals(env, body, locals)?;
                }
                Stmt::Switch { cases, .. } => {
                    for c in cases {
                        self.hoist_locals(env, &c.stmts, locals)?;
                    }
                }
                Stmt::Try {
                    try_body,
                    catches,
                    finally_body,
                } => {
                    self.hoist_locals(env, try_body, locals)?;
                    for c in catches {
                        self.hoist_locals(env, &c.body, locals)?;
                    }
                    if let Some(fb) = finally_body {
                        self.hoist_locals(env, fb, locals)?;
                    }
                }
                Stmt::Labeled { stmt, .. } => {
                    self.hoist_locals(env, std::slice::from_ref(stmt.as_ref()), locals)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn check_stmts(
        &self,
        env: &ClassCompileEnv,
        stmts: &[Stmt],
        locals: &mut FxHashMap<String, VerifierType>,
        cur_cls: Option<&ResolvedClassId>,
        cur_sup: Option<&ResolvedClassId>,
        is_static_ctx: bool,
        with_depth: usize,
    ) -> Result<(), DialectError> {
        for stmt in stmts {
            self.check_stmt(
                env,
                stmt,
                locals,
                cur_cls,
                cur_sup,
                is_static_ctx,
                with_depth,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn check_stmt(
        &self,
        env: &ClassCompileEnv,
        stmt: &Stmt,
        locals: &mut FxHashMap<String, VerifierType>,
        cur_cls: Option<&ResolvedClassId>,
        cur_sup: Option<&ResolvedClassId>,
        is_static_ctx: bool,
        with_depth: usize,
    ) -> Result<(), DialectError> {
        match stmt {
            Stmt::Block(s) => {
                self.check_stmts(env, s, locals, cur_cls, cur_sup, is_static_ctx, with_depth)
            }
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    let decl_ty = self.check_and_resolve_type_ref(env, &d.ty)?;
                    let inferred = if let Some(ref init) = d.init {
                        Some(self.infer_expr(
                            env,
                            init,
                            locals,
                            cur_cls,
                            cur_sup,
                            is_static_ctx,
                            with_depth,
                        )?)
                    } else {
                        None
                    };
                    // If declared as untyped (`*`), refine local type from initializer for downstream checks
                    if matches!(decl_ty, VerifierType::Any) {
                        if let Some(ity) = inferred {
                            locals.insert(d.name.as_str().to_owned(), ity);
                        }
                    }
                }
                Ok(())
            }
            Stmt::Expr(e) => self
                .infer_expr(env, e, locals, cur_cls, cur_sup, is_static_ctx, with_depth)
                .map(|_| ()),
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.infer_expr(env, cond, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                self.check_stmts(
                    env,
                    then_branch,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                if let Some(eb) = else_branch {
                    self.check_stmts(env, eb, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                Ok(())
            }
            Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
                self.infer_expr(env, cond, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                self.check_stmts(env, body, locals, cur_cls, cur_sup, is_static_ctx, with_depth)
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
                ..
            } => {
                if let Some(i) = init {
                    self.check_stmt(env, i, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                if let Some(c) = cond {
                    self.infer_expr(env, c, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                if let Some(u) = update {
                    self.infer_expr(env, u, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                self.check_stmts(env, body, locals, cur_cls, cur_sup, is_static_ctx, with_depth)
            }
            Stmt::ForIn {
                binding,
                object,
                body,
                ..
            } => {
                self.infer_expr(env, object, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                if let ForInBinding::Target(t) = binding {
                    self.infer_expr(env, t, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                self.check_stmts(env, body, locals, cur_cls, cur_sup, is_static_ctx, with_depth)
            }
            Stmt::Switch { expr, cases, .. } => {
                self.infer_expr(env, expr, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                for c in cases {
                    for le in c.labels.iter().flatten() {
                        self.infer_expr(
                            env,
                            le,
                            locals,
                            cur_cls,
                            cur_sup,
                            is_static_ctx,
                            with_depth,
                        )?;
                    }
                    self.check_stmts(
                        env,
                        &c.stmts,
                        locals,
                        cur_cls,
                        cur_sup,
                        is_static_ctx,
                        with_depth,
                    )?;
                }
                Ok(())
            }
            Stmt::Try {
                try_body,
                catches,
                finally_body,
            } => {
                self.check_stmts(
                    env,
                    try_body,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                for c in catches {
                    let cty = self.check_and_resolve_type_ref(env, &c.ty)?;
                    let prev = locals.insert(c.name.as_str().to_owned(), cty);
                    let res = self.check_stmts(
                        env,
                        &c.body,
                        locals,
                        cur_cls,
                        cur_sup,
                        is_static_ctx,
                        with_depth,
                    );
                    if let Some(old) = prev {
                        locals.insert(c.name.as_str().to_owned(), old);
                    } else {
                        locals.remove(c.name.as_str());
                    }
                    res?;
                }
                if let Some(fb) = finally_body {
                    self.check_stmts(env, fb, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                Ok(())
            }
            Stmt::With { object, body } => {
                self.infer_expr(env, object, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                self.check_stmts(
                    env,
                    body,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth + 1,
                )
            }
            Stmt::Return(Some(e)) | Stmt::Throw(e) | Stmt::DefaultXmlNamespace(e) => self
                .infer_expr(env, e, locals, cur_cls, cur_sup, is_static_ctx, with_depth)
                .map(|_| ()),
            Stmt::Labeled { stmt, .. } => {
                self.check_stmt(env, stmt, locals, cur_cls, cur_sup, is_static_ctx, with_depth)
            }
            Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::UseNamespace(_)
            | Stmt::RawBytecode(_)
            | Stmt::Empty => Ok(()),
        }
    }

    // ------------------------------------------------------------------------
    // Expression Inference & Validation
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn infer_expr(
        &self,
        env: &ClassCompileEnv,
        expr: &Expr,
        locals: &FxHashMap<String, VerifierType>,
        cur_cls: Option<&ResolvedClassId>,
        cur_sup: Option<&ResolvedClassId>,
        is_static_ctx: bool,
        with_depth: usize,
    ) -> Result<VerifierType, DialectError> {
        match expr {
            Expr::Int(_) => Ok(VerifierType::Int),
            Expr::Uint(_) => Ok(VerifierType::Uint),
            Expr::Double(_) | Expr::Nan => Ok(VerifierType::Number),
            Expr::String(_) => Ok(VerifierType::String),
            Expr::Bool(_) => Ok(VerifierType::Boolean),
            Expr::Null => Ok(VerifierType::Null),
            Expr::Undefined => Ok(VerifierType::Void),
            Expr::NamespaceRef(_) => Ok(VerifierType::Object),
            Expr::This => Ok(match cur_cls {
                Some(cid) if is_static_ctx => VerifierType::Class(cid.clone()),
                Some(cid) => VerifierType::Instance(cid.clone()),
                None => VerifierType::Object,
            }),
            Expr::Local(ident) => Ok(locals
                .get(ident.as_str())
                .cloned()
                .unwrap_or(VerifierType::Any)),
            Expr::Lexical(prop) => self.check_lexical_access(
                env,
                prop,
                locals,
                cur_cls,
                is_static_ctx,
                with_depth,
                false,
            ),
            Expr::ArrayLit(elems) => {
                for e in elems {
                    self.infer_expr(env, e, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                Ok(VerifierType::Instance(ResolvedClassId::array()))
            }
            Expr::ObjectLit(pairs) => {
                for (k, v) in pairs {
                    if let ObjectKey::Computed(ke) = k {
                        self.infer_expr(
                            env,
                            ke,
                            locals,
                            cur_cls,
                            cur_sup,
                            is_static_ctx,
                            with_depth,
                        )?;
                    }
                    self.infer_expr(env, v, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                Ok(VerifierType::Object)
            }
            Expr::VectorLit { elem_ty, elems } => {
                let et = self.check_and_resolve_type_ref(env, elem_ty)?;
                for e in elems {
                    self.infer_expr(env, e, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                Ok(VerifierType::Vector(Box::new(et)))
            }
            Expr::Function(cl) => {
                self.check_type_ref(env, &cl.return_type)?;
                let mut child_locals = locals.clone();
                if let Some(ref cname) = cl.name {
                    child_locals.insert(cname.as_str().to_owned(), VerifierType::Function);
                }
                for p in &cl.params {
                    let pty = self.check_and_resolve_type_ref(env, &p.ty)?;
                    child_locals.insert(p.name.as_str().to_owned(), pty);
                }
                if let Some(ref rest) = cl.rest_param {
                    child_locals.insert(
                        rest.as_str().to_owned(),
                        VerifierType::Instance(ResolvedClassId::array()),
                    );
                }
                self.hoist_locals(env, &cl.body, &mut child_locals)?;
                let prev_in_closure = self.in_closure.replace(true);
                let prev_role = self.init_role.replace(MethodInitRole::None);
                let res = self.check_stmts(
                    env,
                    &cl.body,
                    &mut child_locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                );
                self.in_closure.set(prev_in_closure);
                self.init_role.set(prev_role);
                res?;
                Ok(VerifierType::Function)
            }
            Expr::Member { object, prop } => {
                // Check package-qualified class/function/const first (`flash.display.Sprite`)
                if let Some((pkg, last)) =
                    env.match_pkg_qualified_qname_with(expr, self.hierarchy)
                {
                    let cid = ResolvedClassId::new(pkg.as_str(), last.as_str());
                    if self.has_class(&cid) {
                        return Ok(VerifierType::Class(cid));
                    }
                    if self.resolve_package_function(&pkg, last.as_str()).is_some() {
                        return Ok(VerifierType::Function);
                    }
                    if let Some(cty) = self.resolve_package_const(&pkg, last.as_str()) {
                        return Ok(cty);
                    }
                    return Ok(VerifierType::Any);
                }
                let obj_ty = self.infer_expr(
                    env,
                    object,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                self.check_member_access(
                    env,
                    &obj_ty,
                    prop,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                    false,
                )
            }
            Expr::Descendants { object, prop } => {
                self.infer_expr(env, object, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                self.check_prop_subexprs(
                    env,
                    prop,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                Ok(VerifierType::Instance(ResolvedClassId::new("", "XMLList")))
            }
            Expr::SuperMember(prop) => {
                if self.in_closure.get() {
                    return Err(DialectError::Compile {
                        span: None,
                        message: "`super` property access is illegal inside a nested function closure in AVM2".to_owned(),
                    });
                }
                self.check_prop_subexprs(
                    env,
                    prop,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                if let (
                    Some(sup_cid),
                    PropName::Ident {
                        ns: PropQualifier::None,
                        is_attr: false,
                        name,
                    },
                ) = (cur_sup, prop)
                {
                    if let Some(found) = self.resolve_member(sup_cid, name.as_str(), false) {
                        return Ok(found.read_type);
                    }
                }
                Ok(VerifierType::Any)
            }
            Expr::Call { callee, args } => {
                for a in args {
                    self.infer_expr(env, a, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                self.check_call_expr(
                    env,
                    callee,
                    args.len() as u32,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )
            }
            Expr::SuperCall(args) => {
                if self.in_closure.get() {
                    return Err(DialectError::Compile {
                        span: None,
                        message: "`super(...)` is illegal inside a nested function closure in AVM2".to_owned(),
                    });
                }
                for a in args {
                    self.infer_expr(env, a, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                Ok(VerifierType::Void)
            }
            Expr::SuperMethodCall { prop, args } => {
                if self.in_closure.get() {
                    return Err(DialectError::Compile {
                        span: None,
                        message: "`super` method call is illegal inside a nested function closure in AVM2".to_owned(),
                    });
                }
                self.check_prop_subexprs(
                    env,
                    prop,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                for a in args {
                    self.infer_expr(env, a, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                if let (
                    Some(sup_cid),
                    PropName::Ident {
                        ns: PropQualifier::None,
                        is_attr: false,
                        name,
                    },
                ) = (cur_sup, prop)
                {
                    if let Some(found) = self.resolve_member(sup_cid, name.as_str(), false) {
                        if found.primary_sig.kind == ExternalMemberKind::Method {
                            check_arity(
                                name.span,
                                &format!("{sup_cid}.{}", name.as_str()),
                                &found.primary_sig,
                                args.len() as u32,
                            )?;
                            return Ok(found.primary_sig.value_or_return_type);
                        }
                    }
                }
                Ok(VerifierType::Any)
            }
            Expr::New { callee, args } => {
                for a in args {
                    self.infer_expr(env, a, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                }
                if let Expr::ApplyType { base, params } = callee.as_ref() {
                    let mut elem_ty = VerifierType::Any;
                    for (i, p) in params.iter().enumerate() {
                        let resolved = self.check_and_resolve_type_ref(env, p)?;
                        if i == 0 {
                            elem_ty = resolved;
                        }
                    }
                    if matches!(
                        base.as_ref(),
                        Expr::Lexical(PropName::Ident { name, .. }) if name.as_str() == "Vector"
                    ) {
                        return Ok(VerifierType::Vector(Box::new(elem_ty)));
                    }
                    self.infer_expr(env, base, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                    return Ok(VerifierType::Object);
                }
                let callee_ty = self.infer_expr(
                    env,
                    callee,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                if let VerifierType::Class(cid) = callee_ty {
                    let span = expr_span(callee);
                    if self.is_interface(&cid) {
                        return Err(sym_err(
                            span,
                            cid.to_string(),
                            Vec::new(),
                            format!("cannot instantiate interface `{cid}`"),
                        ));
                    }
                    if let Some((min_a, max_a, has_rest)) = self.ctor_arity(&cid) {
                        let argc = args.len() as u32;
                        if argc < min_a || (!has_rest && argc > max_a) {
                            return Err(sym_err(
                                span,
                                cid.to_string(),
                                Vec::new(),
                                format!(
                                    "constructor `{cid}` expects {min_a}..={} arguments, got {argc}",
                                    if has_rest {
                                        "∞".to_owned()
                                    } else {
                                        max_a.to_string()
                                    }
                                ),
                            ));
                        }
                    }
                    if cid.is_object() {
                        return Ok(VerifierType::Object);
                    }
                    return Ok(VerifierType::Instance(cid));
                }
                Ok(VerifierType::Object)
            }
            Expr::ApplyType { base, params } => {
                self.infer_expr(env, base, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                for p in params {
                    self.check_type_ref(env, p)?;
                }
                Ok(VerifierType::Object)
            }
            Expr::Unary { op, expr: inner } => {
                let ity = self.infer_expr(
                    env,
                    inner,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                match op {
                    UnaryOp::Not => Ok(VerifierType::Boolean),
                    UnaryOp::TypeOf => Ok(VerifierType::String),
                    UnaryOp::Void => Ok(VerifierType::Void),
                    UnaryOp::BitNot => Ok(VerifierType::Int),
                    UnaryOp::Neg | UnaryOp::Pos => {
                        if matches!(ity, VerifierType::Int) {
                            Ok(VerifierType::Int)
                        } else {
                            Ok(VerifierType::Number)
                        }
                    }
                    UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec => {
                        // Validate target is writable if it's a member/lexical
                        self.check_assign_target(
                            env,
                            inner,
                            locals,
                            cur_cls,
                            cur_sup,
                            is_static_ctx,
                            with_depth,
                        )?;
                        Ok(VerifierType::Number)
                    }
                }
            }
            Expr::Delete(inner) => {
                self.infer_expr(env, inner, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                Ok(VerifierType::Boolean)
            }
            Expr::Binary { op, lhs, rhs } => {
                let lt = self.infer_expr(env, lhs, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                let rt = self.infer_expr(env, rhs, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                match op {
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::StrictEq
                    | BinaryOp::StrictNe
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::In
                    | BinaryOp::InstanceOf => Ok(VerifierType::Boolean),
                    BinaryOp::Shl | BinaryOp::Shr | BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                        Ok(VerifierType::Int)
                    }
                    BinaryOp::UShr => Ok(VerifierType::Uint),
                    BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => {
                        Ok(VerifierType::Number)
                    }
                    BinaryOp::Add => {
                        if matches!(lt, VerifierType::String) || matches!(rt, VerifierType::String) {
                            Ok(VerifierType::String)
                        } else if lt.is_numeric() && rt.is_numeric() {
                            Ok(VerifierType::Number)
                        } else {
                            Ok(VerifierType::Any)
                        }
                    }
                    BinaryOp::LogicalAnd | BinaryOp::LogicalOr => Ok(VerifierType::Any),
                }
            }
            Expr::IsType { expr: inner, ty } => {
                self.infer_expr(env, inner, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                self.check_type_ref(env, ty)?;
                Ok(VerifierType::Boolean)
            }
            Expr::AsType { expr: inner, ty } => {
                self.infer_expr(env, inner, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                self.check_and_resolve_type_ref(env, ty)
            }
            Expr::IsLate { lhs, rhs } => {
                self.infer_expr(env, lhs, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                self.infer_expr(env, rhs, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                Ok(VerifierType::Boolean)
            }
            Expr::AsLate { lhs, rhs } => {
                self.infer_expr(env, lhs, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                self.infer_expr(env, rhs, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                Ok(VerifierType::Any)
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                self.infer_expr(env, cond, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                let tt = self.infer_expr(
                    env,
                    then_expr,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                let et = self.infer_expr(
                    env,
                    else_expr,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                if tt == et {
                    Ok(tt)
                } else {
                    Ok(VerifierType::Any)
                }
            }
            Expr::Assign { target, value, .. } => {
                let vty = self.infer_expr(
                    env,
                    value,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                self.check_assign_target(
                    env,
                    target,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                Ok(vty)
            }
            Expr::Comma(list) => {
                let mut last_ty = VerifierType::Any;
                for e in list {
                    last_ty = self.infer_expr(
                        env,
                        e,
                        locals,
                        cur_cls,
                        cur_sup,
                        is_static_ctx,
                        with_depth,
                    )?;
                }
                Ok(last_ty)
            }
            Expr::Intrinsic { kind, args } => match kind {
                IntrinsicKind::FindPropStrict | IntrinsicKind::FindProperty => {
                    Ok(VerifierType::Any)
                }
                IntrinsicKind::CoerceS => {
                    for a in args {
                        self.infer_expr(env, a, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                    }
                    Ok(VerifierType::String)
                }
                IntrinsicKind::HasNext2 => {
                    for a in args {
                        self.infer_expr(env, a, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                    }
                    Ok(VerifierType::Boolean)
                }
                IntrinsicKind::NextName => {
                    for a in args {
                        self.infer_expr(env, a, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                    }
                    Ok(VerifierType::String)
                }
                IntrinsicKind::HasNext => {
                    for a in args {
                        self.infer_expr(env, a, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                    }
                    Ok(VerifierType::Int)
                }
                _ => {
                    for a in args {
                        self.infer_expr(env, a, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                    }
                    Ok(VerifierType::Any)
                }
            },
            Expr::Coerce { ty, expr: inner } => {
                self.infer_expr(env, inner, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
                self.check_and_resolve_type_ref(env, ty)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_assign_target(
        &self,
        env: &ClassCompileEnv,
        target: &Expr,
        locals: &FxHashMap<String, VerifierType>,
        cur_cls: Option<&ResolvedClassId>,
        cur_sup: Option<&ResolvedClassId>,
        is_static_ctx: bool,
        with_depth: usize,
    ) -> Result<(), DialectError> {
        match target {
            Expr::Lexical(prop) => self
                .check_lexical_access(
                    env,
                    prop,
                    locals,
                    cur_cls,
                    is_static_ctx,
                    with_depth,
                    true,
                )
                .map(|_| ()),
            Expr::Member { object, prop } => {
                let obj_ty = self.infer_expr(
                    env,
                    object,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )?;
                self.check_member_access(
                    env,
                    &obj_ty,
                    prop,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                    true,
                )
                .map(|_| ())
            }
            _ => self
                .infer_expr(
                    env,
                    target,
                    locals,
                    cur_cls,
                    cur_sup,
                    is_static_ctx,
                    with_depth,
                )
                .map(|_| ()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_lexical_access(
        &self,
        env: &ClassCompileEnv,
        prop: &PropName,
        locals: &FxHashMap<String, VerifierType>,
        cur_cls: Option<&ResolvedClassId>,
        is_static_ctx: bool,
        with_depth: usize,
        is_write: bool,
    ) -> Result<VerifierType, DialectError> {
        let PropName::Ident {
            ns: PropQualifier::None,
            is_attr: false,
            name,
        } = prop
        else {
            return Ok(VerifierType::Any);
        };
        let s = name.as_str();
        // 1. Local variable / parameter / closure binding
        if let Some(lty) = locals.get(s) {
            return Ok(lty.clone());
        }
        // 2. Member on enclosing class or its superclass chain
        if let Some(cid) = cur_cls {
            if let Some(found) = self.resolve_member(cid, s, is_static_ctx) {
                let allow_const_init = found.primary_sig.kind == ExternalMemberKind::Const
                    && ((self.init_role.get() == MethodInitRole::InstanceCtor && !is_static_ctx)
                        || (self.init_role.get() == MethodInitRole::ClassCinit && is_static_ctx));
                if is_write && !found.is_writable && !allow_const_init {
                    return Err(sym_err(
                        name.span,
                        s.to_owned(),
                        Vec::new(),
                        format!("property `{s}` on `{cid}` is read-only"),
                    ));
                }
                return Ok(found.read_type);
            }
            if !is_static_ctx {
                // Instance methods may access static members of the enclosing class unqualified
                if let Some(found) = self.resolve_member(cid, s, true) {
                    if is_write && !found.is_writable {
                        return Err(sym_err(
                            name.span,
                            s.to_owned(),
                            Vec::new(),
                            format!("static property `{s}` on `{cid}` is read-only"),
                        ));
                    }
                    return Ok(found.read_type);
                }
            }
            if env.member_traits.contains_key(&name.raw) {
                return Ok(VerifierType::Any);
            }
        }
        // 3. Unit top-level symbols
        if let Some(uty) = self.unit_top_level_syms.get(s) {
            return Ok(uty.clone());
        }
        // 4. Class / interface name in scope (imported, same-package, wildcard, built-in)
        if let Some(cid) = self.resolve_named_class(env, std::slice::from_ref(name)) {
            return Ok(VerifierType::Class(cid));
        }
        // 5. Package-level functions & constants (top-level `""`, current package, wildcard, explicit imports)
        if let Some(imp_pkg) = env.imported_classes.get(s) {
            if self.resolve_package_function(imp_pkg, s).is_some() {
                return Ok(VerifierType::Function);
            }
            if let Some(cty) = self.resolve_package_const(imp_pkg, s) {
                return Ok(cty);
            }
        }
        for pkg in std::iter::once("")
            .chain(std::iter::once(env.pkg_uri.as_str()))
            .chain(env.wildcard_pkgs.iter().map(String::as_str))
        {
            if self.resolve_package_function(pkg, s).is_some() {
                return Ok(VerifierType::Function);
            }
            if let Some(cty) = self.resolve_package_const(pkg, s) {
                return Ok(cty);
            }
        }
        // 6. Custom declared namespace identifier
        if env.custom_ns_decls.contains_key(&name.raw)
            || self.class_custom_ns_names.borrow().contains(s)
        {
            return Ok(VerifierType::Object);
        }
        // 7. Inside `with (...)` scope or pre-existing pool symbol in commercial SWF
        if with_depth > 0
            || self
                .abc
                .cpool
                .has_nonempty_string_within(s, self.orig_string_len)
        {
            return Ok(VerifierType::Any);
        }
        // 8. Undefined lexical identifier!
        let cands: Vec<String> = env
            .class_packages_for_short_name_with(s, self.hierarchy)
            .into_iter()
            .map(|p| {
                if p.is_empty() {
                    s.to_owned()
                } else {
                    format!("{p}.{s}")
                }
            })
            .collect();
        Err(sym_err(
            name.span,
            s.to_owned(),
            cands,
            format!("undefined identifier `{s}`"),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn check_member_access(
        &self,
        env: &ClassCompileEnv,
        obj_ty: &VerifierType,
        prop: &PropName,
        locals: &FxHashMap<String, VerifierType>,
        cur_cls: Option<&ResolvedClassId>,
        cur_sup: Option<&ResolvedClassId>,
        is_static_ctx: bool,
        with_depth: usize,
        is_write: bool,
    ) -> Result<VerifierType, DialectError> {
        self.check_prop_subexprs(
            env,
            prop,
            locals,
            cur_cls,
            cur_sup,
            is_static_ctx,
            with_depth,
        )?;
        match prop {
            PropName::Computed { .. } => {
                if let VerifierType::Vector(elem) = obj_ty {
                    return Ok((**elem).clone());
                }
                Ok(VerifierType::Any)
            }
            PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name,
            } => {
                let Some((cid, is_static)) = receiver_class_id(obj_ty) else {
                    return Ok(VerifierType::Any);
                };
                let s = name.as_str();
                if let Some(found) = self.resolve_member(&cid, s, is_static) {
                    let allow_const_init = found.primary_sig.kind == ExternalMemberKind::Const
                        && cur_cls == Some(&cid)
                        && ((self.init_role.get() == MethodInitRole::InstanceCtor && !is_static)
                            || (self.init_role.get() == MethodInitRole::ClassCinit && is_static));
                    if is_write && !found.is_writable && !allow_const_init {
                        return Err(sym_err(
                            name.span,
                            s.to_owned(),
                            Vec::new(),
                            format!("property `{s}` on `{cid}` is read-only"),
                        ));
                    }
                    return Ok(found.read_type);
                }
                // Check sealed class completeness before rejecting
                if self.has_complete_members(&cid) {
                    if is_static {
                        return Err(sym_err(
                            name.span,
                            s.to_owned(),
                            Vec::new(),
                            format!("static property `{s}` does not exist on class `{cid}`"),
                        ));
                    } else if !self.is_dynamic_class(&cid) {
                        return Err(sym_err(
                            name.span,
                            s.to_owned(),
                            Vec::new(),
                            format!("property `{s}` does not exist on sealed class `{cid}`"),
                        ));
                    }
                }
                Ok(VerifierType::Any)
            }
            _ => Ok(VerifierType::Any),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_call_expr(
        &self,
        env: &ClassCompileEnv,
        callee: &Expr,
        arg_count: u32,
        locals: &FxHashMap<String, VerifierType>,
        cur_cls: Option<&ResolvedClassId>,
        cur_sup: Option<&ResolvedClassId>,
        is_static_ctx: bool,
        with_depth: usize,
    ) -> Result<VerifierType, DialectError> {
        // Case 1: Method call `obj.method(args)` or package-qualified `flash.utils.getTimer()`
        if let Expr::Member { object, prop } = callee {
            if let Some((pkg, last)) = env.match_pkg_qualified_qname_with(callee, self.hierarchy) {
                let cid = ResolvedClassId::new(pkg.as_str(), last.as_str());
                if self.has_class(&cid) {
                    // Type coercion `pkg.Cls(x)`
                    return Ok(VerifierType::Instance(cid));
                }
                if let Some(sig) = self.resolve_package_function(&pkg, last.as_str()) {
                    check_arity(
                        last.span,
                        &format!("{pkg}.{}", last.as_str()),
                        &sig,
                        arg_count,
                    )?;
                    return Ok(sig.value_or_return_type);
                }
                return Ok(VerifierType::Any);
            }

            let obj_ty = self.infer_expr(
                env,
                object,
                locals,
                cur_cls,
                cur_sup,
                is_static_ctx,
                with_depth,
            )?;
            self.check_prop_subexprs(
                env,
                prop,
                locals,
                cur_cls,
                cur_sup,
                is_static_ctx,
                with_depth,
            )?;

            if let PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name,
            } = prop
            {
                if let Some((cid, is_static)) = receiver_class_id(&obj_ty) {
                    let s = name.as_str();
                    if let Some(found) = self.resolve_member(&cid, s, is_static) {
                        if found.primary_sig.kind == ExternalMemberKind::Method {
                            check_arity(
                                name.span,
                                &format!("{cid}.{s}"),
                                &found.primary_sig,
                                arg_count,
                            )?;
                            return Ok(found.primary_sig.value_or_return_type);
                        }
                        if !found.is_callable_method {
                            return Err(sym_err(
                                name.span,
                                s.to_owned(),
                                Vec::new(),
                                format!("property `{s}` on `{cid}` is not callable"),
                            ));
                        }
                        return Ok(VerifierType::Any);
                    }
                    if self.has_complete_members(&cid)
                        && (is_static || !self.is_dynamic_class(&cid))
                    {
                        return Err(sym_err(
                            name.span,
                            s.to_owned(),
                            Vec::new(),
                            format!("method `{s}` does not exist on class `{cid}`"),
                        ));
                    }
                }
            }
            return Ok(VerifierType::Any);
        }

        // Case 2: Lexical call `foo(args)` (local function, class/inherited method, cast, package fn)
        if let Expr::Lexical(PropName::Ident {
            ns: PropQualifier::None,
            is_attr: false,
            name,
        }) = callee
        {
            let s = name.as_str();
            if locals.contains_key(s) {
                return Ok(VerifierType::Any);
            }
            if let Some(cid) = cur_cls {
                if let Some(found) = self
                    .resolve_member(cid, s, is_static_ctx)
                    .or_else(|| {
                        if !is_static_ctx {
                            self.resolve_member(cid, s, true)
                        } else {
                            None
                        }
                    })
                {
                    if found.primary_sig.kind == ExternalMemberKind::Method {
                        check_arity(
                            name.span,
                            &format!("{cid}.{s}"),
                            &found.primary_sig,
                            arg_count,
                        )?;
                        return Ok(found.primary_sig.value_or_return_type);
                    }
                    return Ok(VerifierType::Any);
                }
            }
            // Class cast `Sprite(x)` / `int(x)`
            if let Some(cid) = self.resolve_named_class(env, std::slice::from_ref(name)) {
                return Ok(class_id_to_instance_type(cid));
            }
            // Package-level function
            if let Some(imp_pkg) = env.imported_classes.get(s) {
                if let Some(sig) = self.resolve_package_function(imp_pkg, s) {
                    check_arity(name.span, s, &sig, arg_count)?;
                    return Ok(sig.value_or_return_type);
                }
            }
            for pkg in std::iter::once("")
                .chain(std::iter::once(env.pkg_uri.as_str()))
                .chain(env.wildcard_pkgs.iter().map(String::as_str))
            {
                if let Some(sig) = self.resolve_package_function(pkg, s) {
                    check_arity(name.span, s, &sig, arg_count)?;
                    return Ok(sig.value_or_return_type);
                }
            }
            // Fall through to lexical check (will accept unit functions / `with` / `orig_pool` or fail undefined)
            self.check_lexical_access(
                env,
                &PropName::Ident {
                    ns: PropQualifier::None,
                    is_attr: false,
                    name: name.clone(),
                },
                locals,
                cur_cls,
                is_static_ctx,
                with_depth,
                false,
            )?;
            return Ok(VerifierType::Any);
        }

        // General callable expression
        self.infer_expr(
            env,
            callee,
            locals,
            cur_cls,
            cur_sup,
            is_static_ctx,
            with_depth,
        )?;
        Ok(VerifierType::Any)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_prop_subexprs(
        &self,
        env: &ClassCompileEnv,
        prop: &PropName,
        locals: &FxHashMap<String, VerifierType>,
        cur_cls: Option<&ResolvedClassId>,
        cur_sup: Option<&ResolvedClassId>,
        is_static_ctx: bool,
        with_depth: usize,
    ) -> Result<(), DialectError> {
        match prop {
            PropName::Ident {
                ns: PropQualifier::Rtqname(ns_e),
                ..
            } => {
                self.infer_expr(env, ns_e, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
            }
            PropName::Computed { ns, expr, .. } => {
                if let PropQualifier::Rtqname(ns_e) = ns {
                    self.infer_expr(
                        env,
                        ns_e,
                        locals,
                        cur_cls,
                        cur_sup,
                        is_static_ctx,
                        with_depth,
                    )?;
                }
                self.infer_expr(env, expr, locals, cur_cls, cur_sup, is_static_ctx, with_depth)?;
            }
            _ => {}
        }
        Ok(())
    }
}

// ============================================================================
// Pure Helpers
// ============================================================================

fn receiver_class_id(ty: &VerifierType) -> Option<(ResolvedClassId, bool)> {
    match ty {
        VerifierType::Instance(cid) => Some((cid.clone(), false)),
        VerifierType::Class(cid) => Some((cid.clone(), true)),
        VerifierType::Vector(_) => Some((ResolvedClassId::new("__AS3__.vec", "Vector"), false)),
        VerifierType::String => Some((ResolvedClassId::new("", "String"), false)),
        VerifierType::Int => Some((ResolvedClassId::new("", "int"), false)),
        VerifierType::Uint => Some((ResolvedClassId::new("", "uint"), false)),
        VerifierType::Number => Some((ResolvedClassId::new("", "Number"), false)),
        VerifierType::Boolean => Some((ResolvedClassId::new("", "Boolean"), false)),
        VerifierType::Function => Some((ResolvedClassId::new("", "Function"), false)),
        VerifierType::Any
        | VerifierType::Object
        | VerifierType::Null
        | VerifierType::Void
        | VerifierType::Uninit
        | VerifierType::Activation => None,
    }
}

fn class_id_to_instance_type(cid: ResolvedClassId) -> VerifierType {
    if cid.ns_uri.is_empty() && cid.private_discriminator.is_none() {
        match cid.name.as_ref() {
            "Object" => return VerifierType::Object,
            "int" => return VerifierType::Int,
            "uint" => return VerifierType::Uint,
            "Number" => return VerifierType::Number,
            "Boolean" => return VerifierType::Boolean,
            "String" => return VerifierType::String,
            "Function" => return VerifierType::Function,
            _ => {}
        }
    }
    VerifierType::Instance(cid)
}

fn extract_local_traits_named(
    abc: &AbcFileSnapshot,
    traits: &[crate::types::TraitInfo],
    member_name: &str,
    is_static: bool,
) -> Vec<ExternalMemberSig> {
    let mut out = Vec::new();
    for tr in traits {
        let (ns_uri, lname, ns_idx) = extract_qname_parts(abc, tr.name);
        if lname.as_str() != member_name {
            continue;
        }
        let ns_kind = abc
            .cpool
            .get_namespace(ns_idx)
            .ok()
            .flatten()
            .map(|n| n.kind)
            .unwrap_or(NamespaceKind::PackageNamespace);
        let is_final = tr.attr.contains(TraitAttr::FINAL);
        let sig = match tr.data {
            TraitData::Slot { type_name, .. } => ExternalMemberSig {
                name: Arc::from(lname.as_str()),
                ns_uri: Arc::from(ns_uri.as_str()),
                ns_kind,
                kind: ExternalMemberKind::Slot,
                is_static,
                is_final,
                value_or_return_type: resolve_type_multiname(abc, type_name),
                param_types: Default::default(),
                min_args: 0,
                has_rest: false,
            },
            TraitData::Const { type_name, .. } => ExternalMemberSig {
                name: Arc::from(lname.as_str()),
                ns_uri: Arc::from(ns_uri.as_str()),
                ns_kind,
                kind: ExternalMemberKind::Const,
                is_static,
                is_final,
                value_or_return_type: resolve_type_multiname(abc, type_name),
                param_types: Default::default(),
                min_args: 0,
                has_rest: false,
            },
            TraitData::Method { method, .. } | TraitData::Function { function: method, .. } => {
                local_method_to_ext_sig(
                    abc,
                    method,
                    lname.as_str(),
                    ns_uri.as_str(),
                    ns_kind,
                    ExternalMemberKind::Method,
                    is_static,
                    is_final,
                )
            }
            TraitData::Getter { method, .. } => local_method_to_ext_sig(
                abc,
                method,
                lname.as_str(),
                ns_uri.as_str(),
                ns_kind,
                ExternalMemberKind::Getter,
                is_static,
                is_final,
            ),
            TraitData::Setter { method, .. } => local_method_to_ext_sig(
                abc,
                method,
                lname.as_str(),
                ns_uri.as_str(),
                ns_kind,
                ExternalMemberKind::Setter,
                is_static,
                is_final,
            ),
            TraitData::Class { .. } => continue,
        };
        out.push(sig);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn local_method_to_ext_sig(
    abc: &AbcFileSnapshot,
    method_idx: u32,
    name: &str,
    ns_uri: &str,
    ns_kind: NamespaceKind,
    kind: ExternalMemberKind,
    is_static: bool,
    is_final: bool,
) -> ExternalMemberSig {
    let Some(m) = abc.methods.get(method_idx as usize) else {
        return ExternalMemberSig {
            name: Arc::from(name),
            ns_uri: Arc::from(ns_uri),
            ns_kind,
            kind,
            is_static,
            is_final,
            value_or_return_type: VerifierType::Any,
            param_types: Default::default(),
            min_args: 0,
            has_rest: true,
        };
    };
    let ret = resolve_type_multiname(abc, m.return_type);
    let params = m
        .param_types
        .iter()
        .map(|&pt| resolve_type_multiname(abc, pt))
        .collect();
    let opt = m.options.as_ref().map_or(0, Vec::len);
    let min_args = m.param_types.len().saturating_sub(opt) as u32;
    let has_rest = m.flags.contains(MethodFlags::NEED_REST)
        || m.flags.contains(MethodFlags::NEED_ARGUMENTS);
    ExternalMemberSig {
        name: Arc::from(name),
        ns_uri: Arc::from(ns_uri),
        ns_kind,
        kind,
        is_static,
        is_final,
        value_or_return_type: ret,
        param_types: params,
        min_args,
        has_rest,
    }
}

fn check_arity(
    span: SourceSpan,
    label: &str,
    sig: &ExternalMemberSig,
    arg_count: u32,
) -> Result<(), DialectError> {
    if !sig.accepts_arg_count(arg_count) {
        let max_str = if sig.has_rest {
            "∞".to_owned()
        } else {
            sig.param_types.len().to_string()
        };
        return Err(sym_err(
            span,
            label.to_owned(),
            Vec::new(),
            format!(
                "method `{label}` expects {}..={max_str} arguments, got {arg_count}",
                sig.min_args
            ),
        ));
    }
    Ok(())
}

fn expr_span(expr: &Expr) -> SourceSpan {
    match expr {
        Expr::Lexical(PropName::Ident { name, .. }) | Expr::Local(name) => name.span,
        Expr::Member {
            prop: PropName::Ident { name, .. },
            ..
        } => name.span,
        _ => SourceSpan::default(),
    }
}

fn sym_err(
    span: SourceSpan,
    symbol: String,
    candidate_namespaces: Vec<String>,
    message: String,
) -> DialectError {
    DialectError::SymbolResolution {
        line: span.start_line,
        column: span.start_column,
        span,
        symbol,
        candidate_namespaces,
        message,
    }
}
