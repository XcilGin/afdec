//! `Afdec-AS3` Symbol/Scope Resolver and Incremental Surgical Compiler (`afdec-avm2::compile`).
//!
//! Entrypoints:
//! - [`compile_method_into_abc`]: single-method surgical replacement leaving all sibling
//!   `MethodBodySlot`s 100% verbatim untouched;
//! - [`compile_class_into_abc`] / [`compile_unit_into_abc`]: whole-class / interface replacement
//!   with automatic untouched-method preservation, new member addition, and new class creation.
//!
//! All mutations run on an $O(1)$ CoW clone of [`AbcFileSnapshot`] and MUST pass mandatory
//! `avmplus` static verification (`verify_and_autofill_body`) before committing.

pub mod codegen;
pub mod resolve;
pub mod typecheck;

use crate::ast::{
    AssignOp, ClassDecl, ClassMember, CompilationUnit, Expr, FieldDecl, InterfaceDecl, MetadataTag,
    MethodDecl, MethodKind, PropName, PropQualifier, Stmt, TopLevelDecl, TypeRef, Visibility,
};
use crate::compile::codegen::{compile_init_stmts, compile_method_decl};
use crate::compile::resolve::{try_intern_trait_const_init, ClassCompileEnv};
use crate::error::DialectError;
use crate::lift::{extract_qname_parts, lift_class};
use crate::op::{encode_ops, Avm2Op};
use crate::pool::{AbcString, MultinameInfo, NamespaceInfo, NamespaceKind};
use crate::printer::UnitPrintContext;
use crate::syntax::{parse_compilation_unit, parse_method_decl};
use crate::types::{
    AbcFileSnapshot, ClassInfo, InstanceFlags, InstanceInfo, MetadataInfo, MetadataItem,
    MethodBodySlot, MethodCodeStorage, MethodFlags, MethodInfo, ScriptInfo, TraitAttr, TraitData,
    TraitInfo,
};
use crate::builtins::BuiltinCatalog;
use crate::verify::{
    resolve_multiname_candidates, verify_and_autofill_body, ClassHierarchyProvider, ResolvedClassId,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

/// Options controlling `Afdec-AS3` compilation strictness.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Avm2CompileOptions {
    /// When `true`, enforces strict `ApplicationDomain` static checking (undefined types,
    /// undefined lexical identifiers, sealed class property reads/writes, read-only `const`/getter
    /// writes, method/constructor arity, and illegal `final`/interface inheritance).
    pub strict_domain: bool,
}

/// Telemetry returned by [`compile_method_into_abc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileMethodResult {
    pub method_idx: u32,
    pub body_idx: usize,
    pub compiled_code_len: usize,
    pub max_stack: u32,
    pub local_count: u32,
    pub init_scope_depth: u32,
    pub max_scope_depth: u32,
    /// `true` only if this edit changed the method's externally observable call signature
    /// (`return_type`, `param_types`, optional-parameter count, or `NEED_REST`) or appended a new
    /// body slot (not merely metadata flags like `HAS_PARAM_NAMES` or cumulative `structure_dirty`).
    pub signature_changed: bool,
}

/// Telemetry returned by [`compile_class_into_abc`] and [`compile_unit_into_abc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileUnitResult {
    pub class_indices: Vec<usize>,
    pub recompiled_methods: usize,
    pub preserved_methods: usize,
    pub added_methods: usize,
    pub added_fields: usize,
}

/// Surgically compiles a single `Afdec-AS3` method declaration into `abc` at `target_method_idx`.
///
/// - Uses Append-Only CoW constant pool interning (existing pool indices `[1..=orig_len]` never shift).
/// - Leaves all other `MethodBodySlot`s 100% untouched (`Original(ByteSpan)`, `dirty: false`).
/// - Runs `verify_and_autofill_body` on the compiled body and any inner closures; rolls back
///   `abc` atomically on any syntax, symbol-resolution, or verification error.
pub fn compile_method_into_abc(
    abc: &mut AbcFileSnapshot,
    target_method_idx: u32,
    method_source: &str,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<CompileMethodResult, DialectError> {
    compile_method_with_options(
        abc,
        target_method_idx,
        method_source,
        hierarchy,
        movie_alias,
        Avm2CompileOptions::default(),
    )
}

/// Surgically compiles a single `Afdec-AS3` method declaration into `abc` with explicit [`Avm2CompileOptions`].
pub fn compile_method_with_options(
    abc: &mut AbcFileSnapshot,
    target_method_idx: u32,
    method_source: &str,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    options: Avm2CompileOptions,
) -> Result<CompileMethodResult, DialectError> {
    compile_parsed_method_with_options(
        abc,
        target_method_idx,
        parse_method_decl(method_source)?,
        hierarchy,
        movie_alias,
        options,
    )
}

/// Compiles a declaration that the caller has already parsed and matched to its target.
pub fn compile_parsed_method_with_options(
    abc: &mut AbcFileSnapshot,
    target_method_idx: u32,
    mut decl: MethodDecl,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    options: Avm2CompileOptions,
) -> Result<CompileMethodResult, DialectError> {
    let orig_string_len = if options.strict_domain {
        abc.cpool.string_len()
    } else {
        0
    };
    let mut working = abc.clone();

    let (owner_class_idx, is_ctor, is_static) = find_method_owner(&working, target_method_idx);
    if is_ctor {
        decl.kind = MethodKind::Constructor;
    }
    if is_static {
        decl.is_static = true;
    }

    let mut env = ClassCompileEnv::for_method(&working, owner_class_idx, target_method_idx, &[]);
    if let Some(cidx) = owner_class_idx {
        register_existing_class_protected_chain(&mut working, cidx, &mut env, hierarchy)?;
    }
    if options.strict_domain {
        typecheck::check_single_method_decl(
            &working,
            &env,
            &decl,
            owner_class_idx,
            hierarchy,
            orig_string_len,
        )?;
    }
    let (body_idx, orig_init_scope) = match working.body_for_method(target_method_idx) {
        Some((bi, slot)) => (Some(bi), slot.init_scope_depth),
        None => (None, default_init_scope_for_class(&working, owner_class_idx, is_static)),
    };

    let orig_method_info = working.methods.get(target_method_idx as usize).cloned();
    let compiled = compile_method_decl(
        &mut working,
        target_method_idx,
        &decl,
        &env,
        orig_init_scope,
        &[],
        hierarchy,
        movie_alias,
    )?;

    let mut signature_changed = match orig_method_info.as_deref() {
        Some(orig) => {
            orig.return_type != compiled.method_info.return_type
                || orig.param_types != compiled.method_info.param_types
                || orig.options.as_ref().map(Vec::len)
                    != compiled.method_info.options.as_ref().map(Vec::len)
                || orig.flags.contains(MethodFlags::NEED_REST)
                    != compiled.method_info.flags.contains(MethodFlags::NEED_REST)
        }
        None => true,
    };

    if orig_method_info.as_deref() != Some(&compiled.method_info) {
        working.methods[target_method_idx as usize] = Arc::new(compiled.method_info);
        working.structure_dirty = true;
    }

    let code_len = compiled.body_slot.code_bytes(&working.backing_bytes).len();
    let max_stack = compiled.body_slot.max_stack;
    let local_count = compiled.body_slot.local_count;
    let init_scope_depth = compiled.body_slot.init_scope_depth;
    let max_scope_depth = compiled.body_slot.max_scope_depth;

    let final_body_idx = if let Some(bi) = body_idx {
        working.replace_method_body(bi, compiled.body_slot)?;
        bi
    } else {
        working.bodies.push(Arc::new(compiled.body_slot));
        working.structure_dirty = true;
        signature_changed = true;
        working.bodies.len() - 1
    };

    *abc = working;
    Ok(CompileMethodResult {
        method_idx: target_method_idx,
        body_idx: final_body_idx,
        compiled_code_len: code_len,
        max_stack,
        local_count,
        init_scope_depth,
        max_scope_depth,
        signature_changed,
    })
}

/// Incrementally compiles an `Afdec-AS3` class (or compilation unit containing a class/interface)
/// into `abc`, preserving untouched sibling methods verbatim and supporting new members/classes.
pub fn compile_class_into_abc(
    abc: &mut AbcFileSnapshot,
    source: &str,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<CompileUnitResult, DialectError> {
    compile_unit_into_abc(abc, source, hierarchy, movie_alias)
}

/// Incrementally compiles a full `Afdec-AS3` [`CompilationUnit`] (`package { ... }` + optional
/// out-of-package declarations) into `abc`.
pub fn compile_unit_into_abc(
    abc: &mut AbcFileSnapshot,
    source: &str,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<CompileUnitResult, DialectError> {
    compile_unit_with_options(
        abc,
        source,
        hierarchy,
        movie_alias,
        Avm2CompileOptions::default(),
    )
}

/// Incrementally compiles a full `Afdec-AS3` [`CompilationUnit`] into `abc` with explicit [`Avm2CompileOptions`].
pub fn compile_unit_with_options(
    abc: &mut AbcFileSnapshot,
    source: &str,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    options: Avm2CompileOptions,
) -> Result<CompileUnitResult, DialectError> {
    let unit = parse_compilation_unit(source)?;
    compile_parsed_unit_with_options(abc, &unit, hierarchy, movie_alias, options)
}

/// Incrementally compiles an already-parsed [`CompilationUnit`] into `abc` without re-parsing AST.
pub fn compile_parsed_unit_with_options(
    abc: &mut AbcFileSnapshot,
    unit: &CompilationUnit,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    options: Avm2CompileOptions,
) -> Result<CompileUnitResult, DialectError> {
    let orig_string_len = if options.strict_domain {
        abc.cpool.string_len()
    } else {
        0
    };
    let mut working = abc.clone();

    let mut result = CompileUnitResult {
        class_indices: Vec::new(),
        recompiled_methods: 0,
        preserved_methods: 0,
        added_methods: 0,
        added_fields: 0,
    };

    let pkg_uri = unit
        .package
        .name
        .as_ref()
        .map(|s| s.as_str().to_owned())
        .unwrap_or_default();

    let mut primary_script_idx: Option<usize> = None;
    let mut file_private_ns: Option<u32> = None;
    let mut primary_name_for_priv: Option<String> = None;
    let mut pending_script_init_stmts: Vec<Stmt> = Vec::new();

    // Pass 0: Pre-discover primary package class/interface, existing script index, shared file
    // `PrivateNs`, and all out-of-package companion declarations so forward & mutual companion
    // references (`Main -> Helper`, `HelperA <-> HelperB`, companion `interface`) resolve to exact
    // `PrivateNs` QNames on Pass 1!
    for decl in &unit.package.items {
        match decl {
            TopLevelDecl::Class(c) => {
                if primary_name_for_priv.is_none() {
                    primary_name_for_priv = Some(c.name.as_str().to_owned());
                }
                if primary_script_idx.is_none() {
                    if let Some(cidx) =
                        find_matching_class_index(&working, &pkg_uri, &c.name.raw, c.ns_anchor)
                    {
                        primary_script_idx = working.scripts.iter().position(|sc| {
                            sc.traits.iter().any(|tr| {
                                matches!(tr.data, TraitData::Class { class_idx, .. } if class_idx as usize == cidx)
                            })
                        });
                        if file_private_ns.is_none() {
                            file_private_ns = working
                                .semantic_index()
                                .structure
                                .class_layouts
                                .get(cidx)
                                .and_then(|l| l.primary_private_ns);
                        }
                    }
                }
            }
            TopLevelDecl::Interface(i) => {
                if primary_name_for_priv.is_none() {
                    primary_name_for_priv = Some(i.name.as_str().to_owned());
                }
                if primary_script_idx.is_none() {
                    if let Some(cidx) =
                        find_matching_class_index(&working, &pkg_uri, &i.name.raw, i.ns_anchor)
                    {
                        primary_script_idx = working.scripts.iter().position(|sc| {
                            sc.traits.iter().any(|tr| {
                                matches!(tr.data, TraitData::Class { class_idx, .. } if class_idx as usize == cidx)
                            })
                        });
                    }
                }
            }
            _ => {}
        }
    }

    if file_private_ns.is_none() {
        for decl in &unit.out_of_package_items {
            let (name_raw, anchor) = match decl {
                TopLevelDecl::Class(c) => (&c.name.raw, c.ns_anchor),
                TopLevelDecl::Interface(i) => (&i.name.raw, i.ns_anchor),
                TopLevelDecl::Function(f) => (&f.name.raw, f.ns_anchor),
                TopLevelDecl::Var(v) => (&v.name.raw, v.ns_anchor),
                _ => continue,
            };
            if let Some(ns_id) = anchor {
                if let Ok(Some(ns_info)) = working.cpool.get_namespace(ns_id) {
                    if ns_info.kind == NamespaceKind::PrivateNs {
                        file_private_ns = Some(ns_id);
                        break;
                    }
                }
            }
            if let Some(cidx) = find_private_class_by_short_name(&working, name_raw) {
                let (_, _, ns_id) = extract_qname_parts(&working, working.instances[cidx].name);
                if ns_id != 0 {
                    file_private_ns = Some(ns_id);
                    break;
                }
            }
        }
    }

    if !unit.out_of_package_items.is_empty() && file_private_ns.is_none() {
        let fallback_oop_name = unit.out_of_package_items.iter().find_map(|d| match d {
            TopLevelDecl::Class(c) => Some(c.name.as_str()),
            TopLevelDecl::Interface(i) => Some(i.name.as_str()),
            TopLevelDecl::Function(f) => Some(f.name.as_str()),
            TopLevelDecl::Var(v) => Some(v.name.as_str()),
            _ => None,
        });
        let base_name = primary_name_for_priv
            .as_deref()
            .or(fallback_oop_name)
            .unwrap_or("Unit");
        let priv_uri = if pkg_uri.is_empty() {
            format!("{base_name}.as$0")
        } else {
            format!("{pkg_uri}:{base_name}.as$0")
        };
        let uri_idx = working.cpool_mut().intern_string(priv_uri)?;
        let ns = working.cpool_mut().alloc_private_namespace(uri_idx)?;
        file_private_ns = Some(ns);
    }

    let mut unit_private_defs: FxHashMap<AbcString, u32> = FxHashMap::default();
    if let Some(default_priv_ns) = file_private_ns {
        for decl in &unit.out_of_package_items {
            match decl {
                TopLevelDecl::Class(c) => {
                    let ns = c
                        .ns_anchor
                        .or_else(|| {
                            find_private_class_by_short_name(&working, &c.name.raw)
                                .map(|ci| extract_qname_parts(&working, working.instances[ci].name).2)
                                .filter(|&n| n != 0)
                        })
                        .unwrap_or(default_priv_ns);
                    unit_private_defs.insert(c.name.raw.clone(), ns);
                }
                TopLevelDecl::Interface(i) => {
                    let ns = i
                        .ns_anchor
                        .or_else(|| {
                            find_private_class_by_short_name(&working, &i.name.raw)
                                .map(|ci| extract_qname_parts(&working, working.instances[ci].name).2)
                                .filter(|&n| n != 0)
                        })
                        .unwrap_or(default_priv_ns);
                    unit_private_defs.insert(i.name.raw.clone(), ns);
                }
                TopLevelDecl::Function(f) => {
                    let ns = f.ns_anchor.unwrap_or(default_priv_ns);
                    unit_private_defs.insert(f.name.raw.clone(), ns);
                }
                TopLevelDecl::Var(v) => {
                    let ns = v.ns_anchor.unwrap_or(default_priv_ns);
                    unit_private_defs.insert(v.name.raw.clone(), ns);
                }
                _ => {}
            }
        }
    }

    for (is_oop, decl) in unit
        .package
        .items
        .iter()
        .map(|d| (false, d))
        .chain(unit.out_of_package_items.iter().map(|d| (true, d)))
    {
        let eff_pkg = if is_oop { "" } else { pkg_uri.as_str() };
        match decl {
            TopLevelDecl::Class(cls_decl) => {
                if !is_oop && primary_name_for_priv.is_none() {
                    primary_name_for_priv = Some(cls_decl.name.as_str().to_owned());
                }
                let oop_priv_ns = if is_oop {
                    unit_private_defs
                        .get(&cls_decl.name.raw)
                        .copied()
                        .or(file_private_ns)
                } else {
                    file_private_ns
                };
                let cidx = compile_or_update_class(
                    &mut working,
                    unit,
                    eff_pkg,
                    cls_decl,
                    is_oop,
                    oop_priv_ns,
                    if is_oop { primary_script_idx } else { None },
                    &unit_private_defs,
                    hierarchy,
                    movie_alias,
                    &mut result,
                )?;
                if !is_oop && primary_script_idx.is_none() {
                    primary_script_idx = working.scripts.iter().position(|sc| {
                        sc.traits.iter().any(|tr| {
                            matches!(tr.data, TraitData::Class { class_idx, .. } if class_idx as usize == cidx)
                        })
                    });
                    if file_private_ns.is_none() {
                        file_private_ns = working.semantic_index().structure.class_layouts
                            .get(cidx)
                            .and_then(|l| l.primary_private_ns);
                    }
                }
                result.class_indices.push(cidx);
            }
            TopLevelDecl::Interface(iface_decl) => {
                let oop_priv_ns = if is_oop {
                    unit_private_defs
                        .get(&iface_decl.name.raw)
                        .copied()
                        .or(file_private_ns)
                } else {
                    file_private_ns
                };
                let cidx = compile_or_update_interface(
                    &mut working,
                    unit,
                    eff_pkg,
                    iface_decl,
                    is_oop,
                    oop_priv_ns,
                    if is_oop { primary_script_idx } else { None },
                    &unit_private_defs,
                    hierarchy,
                    movie_alias,
                    &mut result,
                )?;
                if !is_oop && primary_script_idx.is_none() {
                    primary_script_idx = working.scripts.iter().position(|sc| {
                        sc.traits.iter().any(|tr| {
                            matches!(tr.data, TraitData::Class { class_idx, .. } if class_idx as usize == cidx)
                        })
                    });
                }
                result.class_indices.push(cidx);
            }
            TopLevelDecl::Function(mdecl) => {
                compile_top_level_function(
                    &mut working,
                    unit,
                    eff_pkg,
                    mdecl,
                    is_oop,
                    file_private_ns,
                    if is_oop { primary_script_idx } else { None },
                    &unit_private_defs,
                    hierarchy,
                    movie_alias,
                    &mut result,
                )?;
            }
            TopLevelDecl::Var(fdecl) => {
                compile_top_level_var(
                    &mut working,
                    unit,
                    eff_pkg,
                    fdecl,
                    is_oop,
                    file_private_ns,
                    if is_oop { primary_script_idx } else { None },
                    &unit_private_defs,
                    hierarchy,
                    movie_alias,
                    &mut result,
                )?;
            }
            TopLevelDecl::Namespace(ndecl) => {
                compile_top_level_namespace(&mut working, unit, eff_pkg, ndecl, &mut result)?;
            }
            TopLevelDecl::ScriptInit(stmts) => {
                pending_script_init_stmts.extend(stmts.iter().cloned());
            }
        }
    }

    if !pending_script_init_stmts.is_empty() {
        compile_script_init_stmts(
            &mut working,
            unit,
            &pkg_uri,
            primary_script_idx,
            file_private_ns,
            &unit_private_defs,
            &pending_script_init_stmts,
            hierarchy,
            movie_alias,
        )?;
    }

    if options.strict_domain {
        typecheck::check_compilation_unit(&working, unit, &pkg_uri, hierarchy, orig_string_len)?;
    }

    *abc = working;
    Ok(result)
}

// ============================================================================
// Class / Interface Update & Creation
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum TraitKeyKind {
    Field,
    Method,
    Getter,
    Setter,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TraitMatchKey {
    ns_idx: u32,
    name: AbcString,
    is_static: bool,
    kind: TraitKeyKind,
}

#[allow(clippy::too_many_arguments)]
fn compile_or_update_class(
    abc: &mut AbcFileSnapshot,
    unit: &CompilationUnit,
    pkg_uri: &str,
    cls_decl: &ClassDecl,
    is_out_of_package: bool,
    oop_private_ns: Option<u32>,
    attach_to_script: Option<usize>,
    unit_private_defs: &FxHashMap<AbcString, u32>,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    stats: &mut CompileUnitResult,
) -> Result<usize, DialectError> {
    // Look up existing class matching `(pkg_uri, cls_decl.name)` (or `ns_anchor` / PrivateNs for out-of-package classes)
    let existing_idx = find_matching_class_index(abc, pkg_uri, &cls_decl.name.raw, cls_decl.ns_anchor)
        .or_else(|| {
            if is_out_of_package {
                find_private_class_by_short_name(abc, &cls_decl.name.raw)
            } else {
                None
            }
        });

    let mut env = ClassCompileEnv::from_existing_class(abc, existing_idx, &unit.package.imports);
    env.add_unit_imports(unit);
    if is_out_of_package {
        env.add_import_decls(&unit.out_of_package_imports);
    }
    env.add_unit_private_defs(unit_private_defs, oop_private_ns);
    env.pkg_uri = pkg_uri.to_owned();
    env.class_name = Some(cls_decl.name.raw.clone());
    env.is_interface = false;

    // Register top-level custom namespaces and `use namespace` directives first
    env.register_top_level_namespaces(abc.cpool_mut(), &unit.package.items)?;
    env.register_top_level_namespaces(abc.cpool_mut(), &unit.out_of_package_items)?;
    for ns_id in &unit.package.use_namespaces {
        env.activate_use_namespace(abc.cpool_mut(), ns_id)?;
    }
    if is_out_of_package {
        for ns_id in &unit.out_of_package_use_namespaces {
            env.activate_use_namespace(abc.cpool_mut(), ns_id)?;
        }
    }

    // Register all declared members & namespace anchors first so methods can resolve newly added fields/methods!
    env.register_class_decl_members(abc.cpool_mut(), cls_decl)?;

    if let Some(cidx) = existing_idx {
        update_existing_class(
            abc,
            unit,
            cidx,
            cls_decl,
            &mut env,
            hierarchy,
            movie_alias,
            stats,
        )?;
        Ok(cidx)
    } else {
        create_new_class(
            abc,
            unit,
            cls_decl,
            &mut env,
            is_out_of_package,
            oop_private_ns,
            attach_to_script,
            hierarchy,
            movie_alias,
            stats,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn update_existing_class(
    abc: &mut AbcFileSnapshot,
    unit: &CompilationUnit,
    cidx: usize,
    cls_decl: &ClassDecl,
    env: &mut ClassCompileEnv,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    stats: &mut CompileUnitResult,
) -> Result<(), DialectError> {
    let orig_inst = abc.instances[cidx].clone();
    let orig_cls = abc.classes[cidx].clone();

    // Pre-build unit print context ONCE for `unit` (O(M) instead of O(M^2)!)
    let edited_print_ctx = UnitPrintContext::for_unit(unit);

    // Lift the existing class ONCE in its full CompilationUnit context (exact imports,
    // visibility, modifiers, metadata, and `@ns#<id>` anchors) and share a single
    // `UnitPrintContext` across all original members so untouched sibling methods,
    // constructor `iinit`, and static initializer `cinit` are preserved 100% verbatim in O(M)!
    let mut orig_method_printed: FxHashMap<TraitMatchKey, String> = FxHashMap::default();
    let mut orig_field_printed: FxHashMap<TraitMatchKey, String> = FxHashMap::default();
    let mut orig_ctor_printed: Option<String> = None;
    let mut orig_static_init_sig: Vec<String> = Vec::new();
    if let Ok((orig_unit, _)) = lift_class(abc, cidx) {
        let orig_print_ctx = UnitPrintContext::for_unit(&orig_unit);
        let orig_cls_decl = orig_unit
            .package
            .items
            .iter()
            .chain(orig_unit.out_of_package_items.iter())
            .find_map(|item| match item {
                TopLevelDecl::Class(c) => Some(c),
                _ => None,
            });
        if let Some(ocd) = orig_cls_decl {
            for m in &ocd.members {
                match m {
                    ClassMember::Method(omd) => {
                        let printed = orig_print_ctx.print_method_decl(omd);
                        if omd.kind == MethodKind::Constructor {
                            orig_ctor_printed = Some(printed);
                        } else {
                            let ns_opt = env
                                .try_resolve_existing_decl_namespace(
                                    &abc.cpool,
                                    &omd.visibility,
                                    omd.ns_anchor,
                                    omd.is_static,
                                    false,
                                )
                                .or_else(|| {
                                    env.resolve_decl_namespace(
                                        abc.cpool_mut(),
                                        &omd.visibility,
                                        omd.ns_anchor,
                                        omd.is_static,
                                        false,
                                        omd.span,
                                    )
                                    .ok()
                                });
                            if let Some(ns_idx) = ns_opt {
                                let tkind = match omd.kind {
                                    MethodKind::Getter => TraitKeyKind::Getter,
                                    MethodKind::Setter => TraitKeyKind::Setter,
                                    _ => TraitKeyKind::Method,
                                };
                                let key = TraitMatchKey {
                                    ns_idx,
                                    name: omd.name.raw.clone(),
                                    is_static: omd.is_static,
                                    kind: tkind,
                                };
                                orig_method_printed.insert(key, printed);
                            }
                        }
                    }
                    ClassMember::Field(f) => {
                        let printed = orig_print_ctx.print_class_member(m);
                        if f.is_static {
                            orig_static_init_sig.push(printed.clone());
                        }
                        let ns_opt = env
                            .try_resolve_existing_decl_namespace(
                                &abc.cpool,
                                &f.visibility,
                                f.ns_anchor,
                                f.is_static,
                                false,
                            )
                            .or_else(|| {
                                env.resolve_decl_namespace(
                                    abc.cpool_mut(),
                                    &f.visibility,
                                    f.ns_anchor,
                                    f.is_static,
                                    false,
                                    f.span,
                                )
                                .ok()
                            });
                        if let Some(ns_idx) = ns_opt {
                            let key = TraitMatchKey {
                                ns_idx,
                                name: f.name.raw.clone(),
                                is_static: f.is_static,
                                kind: TraitKeyKind::Field,
                            };
                            orig_field_printed.insert(key, printed);
                        }
                    }
                    ClassMember::StaticInit(_) => {
                        orig_static_init_sig.push(orig_print_ctx.print_class_member(m));
                    }
                    _ => {}
                }
            }
        }
    }

    let mut new_static_init_sig: Vec<String> = Vec::new();
    for m in &cls_decl.members {
        match m {
            ClassMember::Field(f) if f.is_static => {
                new_static_init_sig.push(edited_print_ctx.print_class_member(m));
            }
            ClassMember::StaticInit(_) => {
                new_static_init_sig.push(edited_print_ctx.print_class_member(m));
            }
            _ => {}
        }
    }

    // Snapshot original traits for surgical slot/disp_id/method preservation
    let mut orig_trait_map: FxHashMap<TraitMatchKey, TraitInfo> = FxHashMap::default();
    for tr in &orig_inst.traits {
        if let Some(key) = trait_match_key(abc, tr, false) {
            orig_trait_map.insert(key, tr.clone());
        }
    }
    for tr in &orig_cls.traits {
        if let Some(key) = trait_match_key(abc, tr, true) {
            orig_trait_map.insert(key, tr.clone());
        }
    }

    let orig_inst_init_scope = abc
        .body_for_method(orig_inst.iinit)
        .map_or(4, |(_, b)| b.init_scope_depth);
    let orig_static_init_scope = abc
        .body_for_method(orig_cls.cinit)
        .map_or(orig_inst_init_scope.saturating_sub(1), |(_, b)| {
            b.init_scope_depth
        });

    let desired_super_mn = if let Some(ref sup) = cls_decl.super_name {
        env.intern_type_ref_with(abc.cpool_mut(), sup, hierarchy)?
    } else if orig_inst.super_name == 0 {
        0
    } else {
        abc.cpool_mut()
            .intern_qname(NamespaceKind::PackageNamespace, "", "Object")?
    };
    let mut desired_iface_mns = Vec::with_capacity(cls_decl.interfaces.len());
    for intf in &cls_decl.interfaces {
        desired_iface_mns.push(env.intern_type_ref_with(abc.cpool_mut(), intf, hierarchy)?);
    }

    let orig_super_id = resolve_best_super_class_id(abc, orig_inst.super_name, hierarchy);
    let desired_super_id = resolve_best_super_class_id(abc, desired_super_mn, hierarchy);
    let super_changed =
        orig_inst.super_name != 0 && desired_super_mn != 0 && orig_super_id != desired_super_id;

    let mut updated_super_chain: Option<(u32, Vec<u32>)> = None;
    let (inst_init_scope, static_init_scope) = if super_changed {
        let (chain_mns, chain_ids) =
            collect_superclass_chain_multinames(abc, desired_super_mn, hierarchy)?;
        register_inherited_protected_namespaces(abc, env, &chain_ids)?;
        let super_depth = chain_mns.len() as u32;
        let c_scope = 2 + super_depth;
        let i_scope = c_scope + 1;
        let resolved_super_mn = chain_mns.last().copied().unwrap_or(desired_super_mn);
        updated_super_chain = Some((resolved_super_mn, chain_mns));
        (i_scope, c_scope)
    } else {
        if orig_inst.super_name != 0 {
            let (_, chain_ids) =
                collect_superclass_chain_multinames(abc, orig_inst.super_name, hierarchy)?;
            register_inherited_protected_namespaces(abc, env, &chain_ids)?;
        }
        (orig_inst_init_scope, orig_static_init_scope)
    };

    let member_len = cls_decl.members.len();
    let mut inst_traits_by_member: Vec<Option<TraitInfo>> = vec![None; member_len];
    let mut cls_traits_by_member: Vec<Option<TraitInfo>> = vec![None; member_len];
    let mut preserved_inst_methods: Vec<u32> = Vec::new();
    let mut preserved_cls_methods: Vec<u32> = Vec::new();
    let mut runtime_static_inits: Vec<Stmt> = Vec::new();
    let mut runtime_inst_inits: Vec<Stmt> = Vec::new();
    let mut ctor_decl: Option<&MethodDecl> = None;

    // Pass A: Build & compact all instance/static slot & const traits, collect runtime field/static
    // initializers, and stage any slot/inheritance changes onto `abc.instances[cidx]` / `abc.classes[cidx]`
    // BEFORE compiling method bodies so `AbcSemanticIndex` and `verify_and_autofill_body` see the
    // exact up-to-date slot table and inheritance chain while preserving declaration order.
    for (m_idx, member) in cls_decl.members.iter().enumerate() {
        match member {
            ClassMember::Field(f) => {
                let ns_idx = match env.try_resolve_existing_decl_namespace(
                    &abc.cpool,
                    &f.visibility,
                    f.ns_anchor,
                    f.is_static,
                    false,
                ) {
                    Some(id) => id,
                    None => env.resolve_decl_namespace(
                        abc.cpool_mut(),
                        &f.visibility,
                        f.ns_anchor,
                        f.is_static,
                        false,
                        f.span,
                    )?,
                };
                let key = TraitMatchKey {
                    ns_idx,
                    name: f.name.raw.clone(),
                    is_static: f.is_static,
                    kind: TraitKeyKind::Field,
                };
                let orig_tr = orig_trait_map.get(&key);
                if let Some(otr) = orig_tr {
                    let static_inits_unchanged = new_static_init_sig == orig_static_init_sig;
                    if !f.is_static || static_inits_unchanged {
                        let edited_field = edited_print_ctx.print_class_member(member);
                        if orig_field_printed
                            .get(&key)
                            .is_some_and(|orig_s| orig_s == &edited_field)
                        {
                            if f.is_static {
                                cls_traits_by_member[m_idx] = Some(otr.clone());
                            } else {
                                inst_traits_by_member[m_idx] = Some(otr.clone());
                            }
                            continue;
                        }
                    }
                }
                let slot_id = orig_tr.map_or(0, |t| match t.data {
                    TraitData::Slot { slot_id, .. } | TraitData::Const { slot_id, .. } => slot_id,
                    _ => 0,
                });
                if orig_tr.is_none() {
                    stats.added_fields += 1;
                }

                let name_mn = {
                    let pool = abc.cpool_mut();
                    let sidx = pool.intern_string(f.name.raw.clone())?;
                    pool.intern_multiname(MultinameInfo::QName {
                        ns: ns_idx,
                        name: sidx,
                    })?
                };
                let type_mn = env.intern_type_ref_with(abc.cpool_mut(), &f.ty, hierarchy)?;

                let (vindex, vkind) = if let Some(ref init_e) = f.init {
                    match try_intern_trait_const_init(abc.cpool_mut(), init_e, &f.ty)? {
                        Some(pair) => pair,
                        None => {
                            let assign_stmt = build_field_runtime_init_stmt(f, ns_idx, init_e);
                            if f.is_static {
                                runtime_static_inits.push(assign_stmt);
                            } else {
                                runtime_inst_inits.push(assign_stmt);
                            }
                            (0, None)
                        }
                    }
                } else {
                    (0, None)
                };

                let md_indices = intern_metadata_tags(abc, &f.metadata)?;
                let mut attr = TraitAttr::empty();
                if md_indices.is_some() {
                    attr.insert(TraitAttr::METADATA);
                }
                let data = if f.is_const {
                    TraitData::Const {
                        slot_id,
                        type_name: type_mn,
                        vindex,
                        vkind,
                    }
                } else {
                    TraitData::Slot {
                        slot_id,
                        type_name: type_mn,
                        vindex,
                        vkind,
                    }
                };
                let tr = TraitInfo {
                    name: name_mn,
                    attr,
                    data,
                    metadata: md_indices,
                };
                if f.is_static {
                    cls_traits_by_member[m_idx] = Some(tr);
                } else {
                    inst_traits_by_member[m_idx] = Some(tr);
                }
            }
            ClassMember::Method(md) if md.kind == MethodKind::Constructor => {
                ctor_decl = Some(md);
            }
            ClassMember::StaticInit(stmts) => {
                runtime_static_inits.extend(stmts.iter().cloned());
            }
            ClassMember::Method(_) | ClassMember::Namespace(_) | ClassMember::UseNamespace(_) => {}
        }
    }

    let is_slot_trait = |tr: &TraitInfo| {
        matches!(
            tr.data,
            TraitData::Slot { .. }
                | TraitData::Const { .. }
                | TraitData::Class { .. }
                | TraitData::Function { .. }
        )
    };
    let mut staged_inst_fields: Vec<TraitInfo> = inst_traits_by_member
        .iter()
        .filter_map(Clone::clone)
        .collect();
    let mut staged_cls_fields: Vec<TraitInfo> = cls_traits_by_member
        .iter()
        .filter_map(Clone::clone)
        .collect();
    let inst_slot_remap =
        compact_trait_slots_if_invalid(&orig_inst.traits, &mut staged_inst_fields);
    let cls_slot_remap =
        compact_trait_slots_if_invalid(&orig_cls.traits, &mut staged_cls_fields);

    {
        let mut it = staged_inst_fields.iter().cloned();
        for slot in &mut inst_traits_by_member {
            if slot.is_some() {
                *slot = it.next();
            }
        }
    }
    {
        let mut it = staged_cls_fields.iter().cloned();
        for slot in &mut cls_traits_by_member {
            if slot.is_some() {
                *slot = it.next();
            }
        }
    }

    let orig_inst_fields: Vec<TraitInfo> = orig_inst
        .traits
        .iter()
        .filter(|t| is_slot_trait(t))
        .cloned()
        .collect();
    let orig_cls_fields: Vec<TraitInfo> = orig_cls
        .traits
        .iter()
        .filter(|t| is_slot_trait(t))
        .cloned()
        .collect();

    if staged_inst_fields != orig_inst_fields
        || updated_super_chain.is_some()
        || orig_inst.interfaces != desired_iface_mns
    {
        let mut tmp_inst_traits = staged_inst_fields;
        tmp_inst_traits.extend(
            orig_inst
                .traits
                .iter()
                .filter(|t| !is_slot_trait(t))
                .cloned(),
        );
        let inst_mut = Arc::make_mut(&mut abc.instances[cidx]);
        inst_mut.traits = tmp_inst_traits;
        if let Some((resolved_super_mn, _)) = updated_super_chain.as_ref() {
            inst_mut.super_name = *resolved_super_mn;
        }
        if inst_mut.interfaces != desired_iface_mns {
            inst_mut.interfaces = desired_iface_mns.clone();
        }
        abc.structure_dirty = true;
    }
    if staged_cls_fields != orig_cls_fields {
        let mut tmp_cls_traits = staged_cls_fields;
        tmp_cls_traits.extend(
            orig_cls
                .traits
                .iter()
                .filter(|t| !is_slot_trait(t))
                .cloned(),
        );
        let cls_mut = Arc::make_mut(&mut abc.classes[cidx]);
        cls_mut.traits = tmp_cls_traits;
        abc.structure_dirty = true;
    }

    // Pass B: Compile / preserve non-constructor method declarations against the staged slot & super layout.
    for (m_idx, member) in cls_decl.members.iter().enumerate() {
        let ClassMember::Method(md) = member else {
            continue;
        };
        if md.kind == MethodKind::Constructor {
            continue;
        }
        let ns_idx = match env.try_resolve_existing_decl_namespace(
            &abc.cpool,
            &md.visibility,
            md.ns_anchor,
            md.is_static,
            false,
        ) {
            Some(id) => id,
            None => env.resolve_decl_namespace(
                abc.cpool_mut(),
                &md.visibility,
                md.ns_anchor,
                md.is_static,
                false,
                md.span,
            )?,
        };
        let tkind = match md.kind {
            MethodKind::Getter => TraitKeyKind::Getter,
            MethodKind::Setter => TraitKeyKind::Setter,
            _ => TraitKeyKind::Method,
        };
        let key = TraitMatchKey {
            ns_idx,
            name: md.name.raw.clone(),
            is_static: md.is_static,
            kind: tkind,
        };

        let (disp_id, method_idx) = if let Some(orig_tr) = orig_trait_map.get(&key) {
            let (d, midx) = match orig_tr.data {
                TraitData::Method { disp_id, method }
                | TraitData::Getter { disp_id, method }
                | TraitData::Setter { disp_id, method } => (disp_id, method),
                TraitData::Function { function, .. } => (0, function),
                _ => (0, 0),
            };
            // Check surgical equality against lifted original method in full unit context in O(|method|)!
            let edited_printed = edited_print_ctx.print_method_decl(md);
            let unchanged = orig_method_printed
                .get(&key)
                .is_some_and(|orig_s| orig_s == &edited_printed);
            if unchanged {
                stats.preserved_methods += 1;
                if md.is_static {
                    preserved_cls_methods.push(midx);
                    cls_traits_by_member[m_idx] = Some(orig_tr.clone());
                } else {
                    preserved_inst_methods.push(midx);
                    inst_traits_by_member[m_idx] = Some(orig_tr.clone());
                }
                continue;
            } else if md.body.is_some() {
                let scope_d = if md.is_static {
                    static_init_scope
                } else {
                    inst_init_scope
                };
                let compiled = compile_method_decl(
                    abc,
                    midx,
                    md,
                    env,
                    scope_d,
                    &[],
                    hierarchy,
                    movie_alias,
                )?;
                if abc.methods[midx as usize].as_ref() != &compiled.method_info {
                    abc.methods[midx as usize] = Arc::new(compiled.method_info);
                    abc.structure_dirty = true;
                }
                if let Some((bi, _)) = abc.body_for_method(midx) {
                    abc.replace_method_body(bi, compiled.body_slot)?;
                } else {
                    abc.bodies.push(Arc::new(compiled.body_slot));
                    abc.structure_dirty = true;
                }
                stats.recompiled_methods += 1;
            }
            (d, midx)
        } else {
            // Brand-new method added to existing class!
            let new_midx = abc.methods.len() as u32;
            let scope_d = if md.is_static {
                static_init_scope
            } else {
                inst_init_scope
            };
            let compiled = compile_method_decl(
                abc,
                new_midx,
                md,
                env,
                scope_d,
                &[],
                hierarchy,
                movie_alias,
            )?;
            abc.methods[new_midx as usize] = Arc::new(compiled.method_info);
            if md.body.is_some() && !md.is_native {
                abc.bodies.push(Arc::new(compiled.body_slot));
            }
            abc.structure_dirty = true;
            stats.added_methods += 1;
            (0, new_midx)
        };

        let name_mn = {
            let pool = abc.cpool_mut();
            let sidx = pool.intern_string(md.name.raw.clone())?;
            pool.intern_multiname(MultinameInfo::QName {
                ns: ns_idx,
                name: sidx,
            })?
        };
        let md_indices = intern_metadata_tags(abc, &md.metadata)?;
        let mut attr = TraitAttr::empty();
        if md.is_final {
            attr.insert(TraitAttr::FINAL);
        }
        if md.is_override {
            attr.insert(TraitAttr::OVERRIDE);
        }
        if md_indices.is_some() {
            attr.insert(TraitAttr::METADATA);
        }
        let data = match md.kind {
            MethodKind::Getter => TraitData::Getter {
                disp_id,
                method: method_idx,
            },
            MethodKind::Setter => TraitData::Setter {
                disp_id,
                method: method_idx,
            },
            _ => TraitData::Method {
                disp_id,
                method: method_idx,
            },
        };
        let tr = TraitInfo {
            name: name_mn,
            attr,
            data,
            metadata: md_indices,
        };
        if md.is_static {
            cls_traits_by_member[m_idx] = Some(tr);
        } else {
            inst_traits_by_member[m_idx] = Some(tr);
        }
    }

    let new_inst_traits: Vec<TraitInfo> = inst_traits_by_member.into_iter().flatten().collect();
    let new_cls_traits: Vec<TraitInfo> = cls_traits_by_member.into_iter().flatten().collect();

    // Handle constructor (`iinit`) surgically — synthesize default constructor whenever
    // `ctor_decl.is_none() && !runtime_inst_inits.is_empty()` so instance field runtime
    // initializers are NEVER silently dropped!
    if let Some(cdecl) = ctor_decl {
        let edited_ctor_printed = edited_print_ctx.print_method_decl(cdecl);
        let unchanged = runtime_inst_inits.is_empty()
            && orig_ctor_printed.as_deref() == Some(edited_ctor_printed.as_str());
        if unchanged {
            stats.preserved_methods += 1;
            preserved_inst_methods.push(orig_inst.iinit);
        } else {
            let compiled = compile_method_decl(
                abc,
                orig_inst.iinit,
                cdecl,
                env,
                inst_init_scope,
                &runtime_inst_inits,
                hierarchy,
                movie_alias,
            )?;
            if abc.methods[orig_inst.iinit as usize].as_ref() != &compiled.method_info {
                abc.methods[orig_inst.iinit as usize] = Arc::new(compiled.method_info);
                abc.structure_dirty = true;
            }
            if let Some((bi, _)) = abc.body_for_method(orig_inst.iinit) {
                abc.replace_method_body(bi, compiled.body_slot)?;
            } else {
                abc.bodies.push(Arc::new(compiled.body_slot));
                abc.structure_dirty = true;
            }
            stats.recompiled_methods += 1;
        }
    } else if !runtime_inst_inits.is_empty() {
        let synthetic_ctor = MethodDecl {
            metadata: Vec::new(),
            visibility: Visibility::Public,
            ns_anchor: None,
            is_static: false,
            is_final: false,
            is_override: false,
            is_native: false,
            kind: MethodKind::Constructor,
            name: cls_decl.name.clone(),
            params: Vec::new(),
            rest_param: None,
            return_type: TypeRef::Void,
            body: Some(Vec::new()),
            span: cls_decl.span,
        };
        let compiled = compile_method_decl(
            abc,
            orig_inst.iinit,
            &synthetic_ctor,
            env,
            inst_init_scope,
            &runtime_inst_inits,
            hierarchy,
            movie_alias,
        )?;
        if abc.methods[orig_inst.iinit as usize].as_ref() != &compiled.method_info {
            abc.methods[orig_inst.iinit as usize] = Arc::new(compiled.method_info);
            abc.structure_dirty = true;
        }
        if let Some((bi, _)) = abc.body_for_method(orig_inst.iinit) {
            abc.replace_method_body(bi, compiled.body_slot)?;
        } else {
            abc.bodies.push(Arc::new(compiled.body_slot));
            abc.structure_dirty = true;
        }
        stats.recompiled_methods += 1;
    } else {
        preserved_inst_methods.push(orig_inst.iinit);
    }

    // Handle `cinit` whenever runtime static initializers changed (including when deleted -> empty cinit!)
    if new_static_init_sig != orig_static_init_sig {
        let compiled = compile_init_stmts(
            abc,
            orig_cls.cinit,
            &runtime_static_inits,
            env,
            static_init_scope,
            true,
            hierarchy,
            movie_alias,
        )?;
        if abc.methods[orig_cls.cinit as usize].as_ref() != &compiled.method_info {
            abc.methods[orig_cls.cinit as usize] = Arc::new(compiled.method_info);
            abc.structure_dirty = true;
        }
        if let Some((bi, _)) = abc.body_for_method(orig_cls.cinit) {
            abc.replace_method_body(bi, compiled.body_slot)?;
        } else {
            abc.bodies.push(Arc::new(compiled.body_slot));
            abc.structure_dirty = true;
        }
    }

    // Update class-level metadata on ScriptInfo only if changed
    if !cls_decl.metadata.is_empty() {
        if let Some(md_indices) = intern_metadata_tags(abc, &cls_decl.metadata)? {
            for sc in &mut abc.scripts {
                let needs_update = sc.traits.iter().any(|tr| {
                    matches!(tr.data, TraitData::Class { class_idx, .. } if class_idx as usize == cidx)
                        && (!tr.attr.contains(TraitAttr::METADATA)
                            || tr.metadata.as_ref() != Some(&md_indices))
                });
                if needs_update {
                    let sc_mut = Arc::make_mut(sc);
                    for tr in &mut sc_mut.traits {
                        if let TraitData::Class { class_idx, .. } = tr.data {
                            if class_idx as usize == cidx {
                                tr.attr.insert(TraitAttr::METADATA);
                                tr.metadata = Some(md_indices.clone());
                                abc.structure_dirty = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // If superclass or implemented interfaces changed, synchronize InstanceInfo, preserved
    // method body scope depths, and dedicated class `ScriptInfo.init` (`sinit`).
    if let Some((resolved_super_mn, new_chain_mns)) = updated_super_chain {
        // Shift `init_scope_depth` & `max_scope_depth` on any preserved bodies of this class
        shift_method_body_init_scope(abc, orig_cls.cinit, orig_static_init_scope, static_init_scope);
        shift_method_body_init_scope(abc, orig_inst.iinit, orig_inst_init_scope, inst_init_scope);
        for tr in &new_cls_traits {
            if let Some(midx) = trait_method_idx(tr) {
                shift_method_body_init_scope(abc, midx, orig_static_init_scope, static_init_scope);
            }
        }
        for tr in &new_inst_traits {
            if let Some(midx) = trait_method_idx(tr) {
                shift_method_body_init_scope(abc, midx, orig_inst_init_scope, inst_init_scope);
            }
        }
        let inst_mut = Arc::make_mut(&mut abc.instances[cidx]);
        inst_mut.super_name = resolved_super_mn;
        abc.structure_dirty = true;

        // Rebuild single-class `ScriptInfo.init` ancestor scope stack if owned dedicatedly by `cidx`
        let dedicated_sinit = abc.scripts.iter().find_map(|sc| {
            if sc.traits.len() == 1 {
                if let TraitData::Class { class_idx, .. } = sc.traits[0].data {
                    if class_idx as usize == cidx {
                        return Some((sc.init, sc.traits[0].name));
                    }
                }
            }
            None
        });
        if let Some((sinit_midx, cls_trait_mn)) = dedicated_sinit {
            let mut sinit_ops = Vec::with_capacity(6 + new_chain_mns.len() * 3);
            sinit_ops.push(Avm2Op::GetLocal0);
            sinit_ops.push(Avm2Op::PushScope);
            sinit_ops.push(Avm2Op::GetScopeObject(0));
            for &anc_mn in &new_chain_mns {
                sinit_ops.push(Avm2Op::GetLex(anc_mn));
                sinit_ops.push(Avm2Op::PushScope);
            }
            sinit_ops.push(Avm2Op::GetLex(resolved_super_mn));
            sinit_ops.push(Avm2Op::NewClass(cidx as u32));
            for _ in 0..new_chain_mns.len() {
                sinit_ops.push(Avm2Op::PopScope);
            }
            sinit_ops.push(Avm2Op::InitProperty(cls_trait_mn));
            sinit_ops.push(Avm2Op::ReturnVoid);
            let sinit_bytes = encode_ops(&sinit_ops)?;
            let mut sinit_body = MethodBodySlot {
                method_idx: sinit_midx,
                max_stack: 0,
                local_count: 0,
                init_scope_depth: 1,
                max_scope_depth: 1,
                code: MethodCodeStorage::Compiled(Arc::from(sinit_bytes)),
                exceptions: Vec::new(),
                traits: Vec::new(),
                dirty: true,
            };
            let sinit_rep = verify_and_autofill_body(abc, &mut sinit_body, hierarchy, movie_alias);
            if !sinit_rep.ok {
                return Err(DialectError::VerificationFailed { report: sinit_rep });
            }
            if let Some((bi, _)) = abc.body_for_method(sinit_midx) {
                abc.replace_method_body(bi, sinit_body)?;
            } else {
                abc.bodies.push(Arc::new(sinit_body));
            }
        }
    }

    if abc.instances[cidx].interfaces != desired_iface_mns {
        let inst_mut = Arc::make_mut(&mut abc.instances[cidx]);
        inst_mut.interfaces = desired_iface_mns;
        abc.structure_dirty = true;
    }

    // Commit trait table updates only if changed from current staged/original table
    if abc.instances[cidx].traits != new_inst_traits {
        let inst_mut = Arc::make_mut(&mut abc.instances[cidx]);
        inst_mut.traits = new_inst_traits;
        abc.structure_dirty = true;
    }
    if abc.classes[cidx].traits != new_cls_traits {
        let cls_mut = Arc::make_mut(&mut abc.classes[cidx]);
        cls_mut.traits = new_cls_traits;
        abc.structure_dirty = true;
    }

    if let Some((ref remap, ref removed)) = inst_slot_remap {
        remap_preserved_receiver_slots(
            abc,
            &preserved_inst_methods,
            remap,
            removed,
            hierarchy,
            movie_alias,
        )?;
    }
    if new_static_init_sig == orig_static_init_sig {
        preserved_cls_methods.push(orig_cls.cinit);
    }
    if let Some((ref remap, ref removed)) = cls_slot_remap {
        remap_preserved_receiver_slots(
            abc,
            &preserved_cls_methods,
            remap,
            removed,
            hierarchy,
            movie_alias,
        )?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn create_new_class(
    abc: &mut AbcFileSnapshot,
    unit: &CompilationUnit,
    cls_decl: &ClassDecl,
    env: &mut ClassCompileEnv,
    is_out_of_package: bool,
    oop_private_ns: Option<u32>,
    attach_to_script: Option<usize>,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    stats: &mut CompileUnitResult,
) -> Result<usize, DialectError> {
    let cls_ns = if is_out_of_package {
        if let Some(id) = cls_decl.ns_anchor {
            id
        } else if let Some(priv_ns) = oop_private_ns {
            priv_ns
        } else {
            env.resolve_decl_namespace(
                abc.cpool_mut(),
                &Visibility::Private,
                None,
                false,
                true,
                cls_decl.span,
            )?
        }
    } else {
        env.resolve_decl_namespace(
            abc.cpool_mut(),
            &cls_decl.visibility,
            cls_decl.ns_anchor,
            false,
            true,
            cls_decl.span,
        )?
    };
    let cls_name_mn = {
        let pool = abc.cpool_mut();
        let sidx = pool.intern_string(cls_decl.name.raw.clone())?;
        pool.intern_multiname(MultinameInfo::QName {
            ns: cls_ns,
            name: sidx,
        })?
    };

    let super_mn = if let Some(ref sup) = cls_decl.super_name {
        env.intern_type_ref_with(abc.cpool_mut(), sup, hierarchy)?
    } else {
        abc.cpool_mut()
            .intern_qname(NamespaceKind::PackageNamespace, "", "Object")?
    };

    let mut iface_mns = Vec::with_capacity(cls_decl.interfaces.len());
    for intf in &cls_decl.interfaces {
        iface_mns.push(env.intern_type_ref_with(abc.cpool_mut(), intf, hierarchy)?);
    }

    let protected_ns = env.resolve_decl_namespace(
        abc.cpool_mut(),
        &Visibility::Protected,
        None,
        false,
        false,
        cls_decl.span,
    )?;

    let (super_chain_mns, super_chain_ids) =
        collect_superclass_chain_multinames(abc, super_mn, hierarchy)?;
    let super_mn = super_chain_mns.last().copied().unwrap_or(super_mn);
    register_inherited_protected_namespaces(abc, env, &super_chain_ids)?;
    // Canonical Adobe `mxmlc` / `avmplus` scope chain depths:
    //   `sinit`: init_scope_depth = 1, pushes `global` (+1) + `super_depth` ancestors -> max_scope_depth = 2 + super_depth
    //   `cinit` & static methods: init_scope_depth = 2 + super_depth (outer = [global, Object, ..., SuperClass])
    //   `iinit` & instance methods: init_scope_depth = 3 + super_depth (outer = [global, Object, ..., SuperClass, Class])
    let super_depth = super_chain_mns.len() as u32;
    let cinit_scope_depth = 2 + super_depth;
    let iinit_scope_depth = cinit_scope_depth + 1;

    // Reserve iinit & cinit method indices
    let iinit_idx = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    let cinit_idx = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));

    let mut iflags = InstanceFlags::empty();
    if !cls_decl.is_dynamic {
        iflags.insert(InstanceFlags::CLASS_SEALED);
    }
    if cls_decl.is_final {
        iflags.insert(InstanceFlags::CLASS_FINAL);
    }
    iflags.insert(InstanceFlags::CLASS_PROTECTED_NS);

    let new_cidx = abc.instances.len();
    abc.instances.push(Arc::new(InstanceInfo {
        name: cls_name_mn,
        super_name: super_mn,
        flags: iflags,
        protected_ns: Some(protected_ns),
        interfaces: iface_mns,
        iinit: iinit_idx,
        traits: Vec::new(),
    }));
    abc.classes.push(Arc::new(ClassInfo {
        cinit: cinit_idx,
        traits: Vec::new(),
    }));
    abc.structure_dirty = true;
    env.class_idx = Some(new_cidx);

    // Compile empty default iinit and cinit first, then update via `update_existing_class`
    let empty_ctor = MethodDecl {
        metadata: Vec::new(),
        visibility: Visibility::Public,
        ns_anchor: None,
        is_static: false,
        is_final: false,
        is_override: false,
        is_native: false,
        kind: MethodKind::Constructor,
        name: cls_decl.name.clone(),
        params: Vec::new(),
        rest_param: None,
        return_type: TypeRef::Void,
        body: Some(Vec::new()),
        span: cls_decl.span,
    };
    let ctor_out = compile_method_decl(
        abc,
        iinit_idx,
        &empty_ctor,
        env,
        iinit_scope_depth,
        &[],
        hierarchy,
        movie_alias,
    )?;
    abc.methods[iinit_idx as usize] = Arc::new(ctor_out.method_info);
    abc.bodies.push(Arc::new(ctor_out.body_slot));

    let cinit_out = compile_init_stmts(
        abc,
        cinit_idx,
        &[],
        env,
        cinit_scope_depth,
        true,
        hierarchy,
        movie_alias,
    )?;
    abc.methods[cinit_idx as usize] = Arc::new(cinit_out.method_info);
    abc.bodies.push(Arc::new(cinit_out.body_slot));

    // Register class in existing primary `ScriptInfo` (for out-of-package helpers) or a new `ScriptInfo`
    let md_indices = intern_metadata_tags(abc, &cls_decl.metadata)?;
    let mut sc_attr = TraitAttr::empty();
    if md_indices.is_some() {
        sc_attr.insert(TraitAttr::METADATA);
    }
    let mut class_init_ops = Vec::with_capacity(4 + super_chain_mns.len() * 3);
    class_init_ops.push(Avm2Op::GetScopeObject(0));
    for &anc_mn in &super_chain_mns {
        class_init_ops.push(Avm2Op::GetLex(anc_mn));
        class_init_ops.push(Avm2Op::PushScope);
    }
    class_init_ops.push(Avm2Op::GetLex(super_mn));
    class_init_ops.push(Avm2Op::NewClass(new_cidx as u32));
    for _ in 0..super_chain_mns.len() {
        class_init_ops.push(Avm2Op::PopScope);
    }
    class_init_ops.push(Avm2Op::InitProperty(cls_name_mn));

    if let Some(target_sc_idx) = attach_to_script.filter(|&i| i < abc.scripts.len()) {
        let next_slot = abc.scripts[target_sc_idx]
            .traits
            .iter()
            .filter_map(|tr| match tr.data {
                TraitData::Slot { slot_id, .. }
                | TraitData::Const { slot_id, .. }
                | TraitData::Class { slot_id, .. }
                | TraitData::Function { slot_id, .. } => Some(slot_id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        Arc::make_mut(&mut abc.scripts[target_sc_idx]).traits.push(TraitInfo {
            name: cls_name_mn,
            attr: sc_attr,
            data: TraitData::Class {
                slot_id: next_slot,
                class_idx: new_cidx as u32,
            },
            metadata: md_indices,
        });
        let sinit_idx = abc.scripts[target_sc_idx].init;
        if let Some((bi, slot)) = abc.body_for_method(sinit_idx) {
            let raw = slot.code_bytes(&abc.backing_bytes);
            if let Ok(decoded) = crate::op::decode_instructions(raw) {
                let mut ops: Vec<Avm2Op> = decoded.into_iter().map(|d| d.op).collect();
                let had_ret = matches!(ops.last(), Some(Avm2Op::ReturnVoid));
                if had_ret {
                    ops.pop();
                }
                ops.extend(class_init_ops);
                ops.push(Avm2Op::ReturnVoid);
                let sinit_bytes = encode_ops(&ops)?;
                let mut sinit_body = (**slot).clone();
                sinit_body.code = MethodCodeStorage::Compiled(Arc::from(sinit_bytes));
                sinit_body.dirty = true;
                let sinit_rep = verify_and_autofill_body(abc, &mut sinit_body, hierarchy, movie_alias);
                if !sinit_rep.ok {
                    return Err(DialectError::VerificationFailed { report: sinit_rep });
                }
                abc.replace_method_body(bi, sinit_body)?;
            }
        }
        abc.structure_dirty = true;
    } else {
        let sinit_idx = abc.methods.len() as u32;
        abc.methods.push(Arc::new(MethodInfo {
            param_types: Vec::new(),
            return_type: 0,
            name: 0,
            flags: MethodFlags::empty(),
            options: None,
            param_names: None,
        }));
        abc.scripts.push(Arc::new(ScriptInfo {
            init: sinit_idx,
            traits: vec![TraitInfo {
                name: cls_name_mn,
                attr: sc_attr,
                data: TraitData::Class {
                    slot_id: 1,
                    class_idx: new_cidx as u32,
                },
                metadata: md_indices,
            }],
        }));

        let mut sinit_ops = Vec::with_capacity(3 + class_init_ops.len());
        sinit_ops.push(Avm2Op::GetLocal0);
        sinit_ops.push(Avm2Op::PushScope);
        sinit_ops.extend(class_init_ops);
        sinit_ops.push(Avm2Op::ReturnVoid);
        let sinit_bytes = encode_ops(&sinit_ops)?;
        let mut sinit_body = MethodBodySlot {
            method_idx: sinit_idx,
            max_stack: 0,
            local_count: 0,
            init_scope_depth: 1,
            max_scope_depth: 1,
            code: MethodCodeStorage::Compiled(Arc::from(sinit_bytes)),
            exceptions: Vec::new(),
            traits: Vec::new(),
            dirty: true,
        };
        let sinit_rep = verify_and_autofill_body(abc, &mut sinit_body, hierarchy, movie_alias);
        if !sinit_rep.ok {
            return Err(DialectError::VerificationFailed { report: sinit_rep });
        }
        abc.bodies.push(Arc::new(sinit_body));
    }

    // Populate all members & methods onto the newly created class
    env.class_idx = Some(new_cidx);
    update_existing_class(
        abc,
        unit,
        new_cidx,
        cls_decl,
        env,
        hierarchy,
        movie_alias,
        stats,
    )?;
    Ok(new_cidx)
}

#[allow(clippy::too_many_arguments)]
fn compile_or_update_interface(
    abc: &mut AbcFileSnapshot,
    unit: &CompilationUnit,
    pkg_uri: &str,
    iface_decl: &InterfaceDecl,
    is_out_of_package: bool,
    oop_private_ns: Option<u32>,
    attach_to_script: Option<usize>,
    unit_private_defs: &FxHashMap<AbcString, u32>,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    stats: &mut CompileUnitResult,
) -> Result<usize, DialectError> {
    let existing_idx =
        find_matching_class_index(abc, pkg_uri, &iface_decl.name.raw, iface_decl.ns_anchor)
            .or_else(|| {
                if is_out_of_package {
                    find_private_class_by_short_name(abc, &iface_decl.name.raw)
                } else {
                    None
                }
            });
    let mut env = ClassCompileEnv::from_existing_class(abc, existing_idx, &unit.package.imports);
    env.add_unit_imports(unit);
    if is_out_of_package {
        env.add_import_decls(&unit.out_of_package_imports);
    }
    env.add_unit_private_defs(unit_private_defs, oop_private_ns);
    env.pkg_uri = pkg_uri.to_owned();
    env.class_name = Some(iface_decl.name.raw.clone());
    env.is_interface = true;

    let mut ext_mns = Vec::with_capacity(iface_decl.extends.len());
    for e in &iface_decl.extends {
        ext_mns.push(env.intern_type_ref_with(abc.cpool_mut(), e, hierarchy)?);
    }

    let existing_traits_snapshot: Vec<TraitInfo> = existing_idx
        .map(|ci| abc.instances[ci].traits.clone())
        .unwrap_or_default();

    let mut traits = Vec::new();
    for member in &iface_decl.members {
        if let ClassMember::Method(md) = member {
            let ns_idx = env.resolve_decl_namespace(
                abc.cpool_mut(),
                &md.visibility,
                md.ns_anchor,
                false,
                false,
                md.span,
            )?;
            let name_mn = {
                let pool = abc.cpool_mut();
                let sidx = pool.intern_string(md.name.raw.clone())?;
                pool.intern_multiname(MultinameInfo::QName {
                    ns: ns_idx,
                    name: sidx,
                })?
            };
            let existing_m_opt = existing_traits_snapshot.iter().find_map(|tr| {
                if tr.name != name_mn {
                    return None;
                }
                match (md.kind, &tr.data) {
                    (MethodKind::Getter, TraitData::Getter { method, disp_id })
                    | (MethodKind::Setter, TraitData::Setter { method, disp_id })
                    | (MethodKind::Normal, TraitData::Method { method, disp_id }) => {
                        Some((*disp_id, *method))
                    }
                    _ => None,
                }
            });
            let (disp_id, method_idx) = if let Some((orig_disp, orig_midx)) = existing_m_opt {
                let compiled =
                    compile_method_decl(abc, orig_midx, md, &env, 2, &[], hierarchy, movie_alias)?;
                if abc.methods[orig_midx as usize].as_ref() == &compiled.method_info {
                    stats.preserved_methods += 1;
                } else {
                    abc.methods[orig_midx as usize] = Arc::new(compiled.method_info);
                    stats.recompiled_methods += 1;
                }
                (orig_disp, orig_midx)
            } else {
                let new_midx = abc.methods.len() as u32;
                let compiled =
                    compile_method_decl(abc, new_midx, md, &env, 2, &[], hierarchy, movie_alias)?;
                abc.methods[new_midx as usize] = Arc::new(compiled.method_info);
                stats.added_methods += 1;
                (0, new_midx)
            };
            let md_indices = intern_metadata_tags(abc, &md.metadata)?;
            let mut attr = TraitAttr::empty();
            if md_indices.is_some() {
                attr.insert(TraitAttr::METADATA);
            }
            let data = match md.kind {
                MethodKind::Getter => TraitData::Getter {
                    disp_id,
                    method: method_idx,
                },
                MethodKind::Setter => TraitData::Setter {
                    disp_id,
                    method: method_idx,
                },
                _ => TraitData::Method {
                    disp_id,
                    method: method_idx,
                },
            };
            traits.push(TraitInfo {
                name: name_mn,
                attr,
                data,
                metadata: md_indices,
            });
        }
    }

    if let Some(cidx) = existing_idx {
        let inst_mut = Arc::make_mut(&mut abc.instances[cidx]);
        inst_mut.interfaces = ext_mns;
        inst_mut.traits = traits;
        abc.structure_dirty = true;
        return Ok(cidx);
    }

    let iface_ns = if is_out_of_package {
        if let Some(id) = iface_decl.ns_anchor {
            id
        } else if let Some(priv_ns) = oop_private_ns {
            priv_ns
        } else {
            env.resolve_decl_namespace(
                abc.cpool_mut(),
                &Visibility::Private,
                None,
                false,
                true,
                iface_decl.span,
            )?
        }
    } else {
        env.resolve_decl_namespace(
            abc.cpool_mut(),
            &iface_decl.visibility,
            iface_decl.ns_anchor,
            false,
            true,
            iface_decl.span,
        )?
    };
    let iface_mn = {
        let pool = abc.cpool_mut();
        let sidx = pool.intern_string(iface_decl.name.raw.clone())?;
        pool.intern_multiname(MultinameInfo::QName {
            ns: iface_ns,
            name: sidx,
        })?
    };
    let dummy_m = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    let cinit_m = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    let cinit_out = compile_init_stmts(abc, cinit_m, &[], &env, 2, true, hierarchy, movie_alias)?;
    abc.methods[cinit_m as usize] = Arc::new(cinit_out.method_info);
    abc.bodies.push(Arc::new(cinit_out.body_slot));

    let new_cidx = abc.instances.len();
    abc.instances.push(Arc::new(InstanceInfo {
        name: iface_mn,
        super_name: 0,
        flags: InstanceFlags(InstanceFlags::CLASS_INTERFACE),
        protected_ns: None,
        interfaces: ext_mns,
        iinit: dummy_m,
        traits,
    }));
    abc.classes.push(Arc::new(ClassInfo {
        cinit: cinit_m,
        traits: Vec::new(),
    }));

    let md_indices = intern_metadata_tags(abc, &iface_decl.metadata)?;
    let mut sc_attr = TraitAttr::empty();
    if md_indices.is_some() {
        sc_attr.insert(TraitAttr::METADATA);
    }
    if let Some(sc_idx) = attach_to_script.filter(|&i| i < abc.scripts.len()) {
        let next_slot = abc.scripts[sc_idx]
            .traits
            .iter()
            .filter_map(|tr| match tr.data {
                TraitData::Slot { slot_id, .. }
                | TraitData::Const { slot_id, .. }
                | TraitData::Class { slot_id, .. }
                | TraitData::Function { slot_id, .. } => Some(slot_id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        Arc::make_mut(&mut abc.scripts[sc_idx]).traits.push(TraitInfo {
            name: iface_mn,
            attr: sc_attr,
            data: TraitData::Class {
                slot_id: next_slot,
                class_idx: new_cidx as u32,
            },
            metadata: md_indices.clone(),
        });
        let sinit_m = abc.scripts[sc_idx].init;
        if let Some((bi, orig_slot)) = abc.body_for_method(sinit_m) {
            let orig_raw = orig_slot.code_bytes(&abc.backing_bytes);
            if let Ok(orig_dec) = crate::op::decode_instructions(orig_raw) {
                let mut ops: Vec<Avm2Op> = orig_dec.into_iter().map(|d| d.op).collect();
                if matches!(ops.last(), Some(Avm2Op::ReturnVoid)) {
                    ops.pop();
                }
                if ops.is_empty() {
                    ops.push(Avm2Op::GetLocal0);
                    ops.push(Avm2Op::PushScope);
                }
                ops.push(Avm2Op::GetScopeObject(0));
                ops.push(Avm2Op::PushNull);
                ops.push(Avm2Op::NewClass(new_cidx as u32));
                ops.push(Avm2Op::InitProperty(iface_mn));
                ops.push(Avm2Op::ReturnVoid);
                let bytes = encode_ops(&ops)?;
                let mut merged = (**orig_slot).clone();
                merged.code = MethodCodeStorage::Compiled(Arc::from(bytes));
                merged.dirty = true;
                let sinit_rep = verify_and_autofill_body(abc, &mut merged, hierarchy, movie_alias);
                if !sinit_rep.ok {
                    return Err(DialectError::VerificationFailed { report: sinit_rep });
                }
                abc.replace_method_body(bi, merged)?;
                abc.structure_dirty = true;
                return Ok(new_cidx);
            }
        }
    }

    // Register interface in a dedicated `ScriptInfo` with canonical `pushnull; newclass` `sinit`
    let sinit_m = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    abc.scripts.push(Arc::new(ScriptInfo {
        init: sinit_m,
        traits: vec![TraitInfo {
            name: iface_mn,
            attr: sc_attr,
            data: TraitData::Class {
                slot_id: 1,
                class_idx: new_cidx as u32,
            },
            metadata: md_indices,
        }],
    }));
    let iface_sinit_ops = [
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetScopeObject(0),
        Avm2Op::PushNull,
        Avm2Op::NewClass(new_cidx as u32),
        Avm2Op::InitProperty(iface_mn),
        Avm2Op::ReturnVoid,
    ];
    let iface_sinit_bytes = encode_ops(&iface_sinit_ops)?;
    let mut iface_sinit_body = MethodBodySlot {
        method_idx: sinit_m,
        max_stack: 0,
        local_count: 0,
        init_scope_depth: 1,
        max_scope_depth: 1,
        code: MethodCodeStorage::Compiled(Arc::from(iface_sinit_bytes)),
        exceptions: Vec::new(),
        traits: Vec::new(),
        dirty: true,
    };
    let sinit_rep =
        verify_and_autofill_body(abc, &mut iface_sinit_body, hierarchy, movie_alias);
    if !sinit_rep.ok {
        return Err(DialectError::VerificationFailed { report: sinit_rep });
    }
    abc.bodies.push(Arc::new(iface_sinit_body));

    abc.structure_dirty = true;
    Ok(new_cidx)
}

#[allow(clippy::too_many_arguments)]
fn compile_top_level_function(
    abc: &mut AbcFileSnapshot,
    unit: &CompilationUnit,
    pkg_uri: &str,
    mdecl: &MethodDecl,
    is_out_of_package: bool,
    oop_private_ns: Option<u32>,
    attach_to_script: Option<usize>,
    unit_private_defs: &FxHashMap<AbcString, u32>,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    stats: &mut CompileUnitResult,
) -> Result<(), DialectError> {
    let mut env = ClassCompileEnv::base_from_abc(abc, &unit.package.imports);
    env.add_unit_imports(unit);
    if is_out_of_package {
        env.add_import_decls(&unit.out_of_package_imports);
    }
    env.add_unit_private_defs(unit_private_defs, oop_private_ns);
    env.pkg_uri = pkg_uri.to_owned();
    let ns_idx = if is_out_of_package {
        if let Some(id) = mdecl.ns_anchor {
            id
        } else if let Some(&priv_ns) = unit_private_defs.get(&mdecl.name.raw) {
            priv_ns
        } else if let Some(priv_ns) = oop_private_ns {
            priv_ns
        } else {
            env.resolve_decl_namespace(
                abc.cpool_mut(),
                &Visibility::Private,
                None,
                false,
                true,
                mdecl.span,
            )?
        }
    } else {
        env.resolve_decl_namespace(
            abc.cpool_mut(),
            &mdecl.visibility,
            mdecl.ns_anchor,
            false,
            true,
            mdecl.span,
        )?
    };

    // Check if matching script method already exists
    for sc in &abc.scripts {
        for tr in &sc.traits {
            let (_, lname, tr_ns) = extract_qname_parts(abc, tr.name);
            if tr_ns == ns_idx && lname == mdecl.name.raw {
                if let TraitData::Method { method, .. } | TraitData::Function { function: method, .. } =
                    tr.data
                {
                    let compiled =
                        compile_method_decl(abc, method, mdecl, &env, 1, &[], hierarchy, movie_alias)?;
                    abc.methods[method as usize] = Arc::new(compiled.method_info);
                    if let Some((bi, _)) = abc.body_for_method(method) {
                        abc.replace_method_body(bi, compiled.body_slot)?;
                    } else {
                        abc.bodies.push(Arc::new(compiled.body_slot));
                    }
                    stats.recompiled_methods += 1;
                    return Ok(());
                }
            }
        }
    }

    // Synthesize a new top-level `ScriptInfo` + verified minimal `sinit` for brand-new package function
    let fn_name_mn = {
        let pool = abc.cpool_mut();
        let sidx = pool.intern_string(mdecl.name.raw.clone())?;
        pool.intern_multiname(MultinameInfo::QName {
            ns: ns_idx,
            name: sidx,
        })?
    };
    let new_midx = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    let compiled = compile_method_decl(abc, new_midx, mdecl, &env, 1, &[], hierarchy, movie_alias)?;
    abc.methods[new_midx as usize] = Arc::new(compiled.method_info);
    abc.bodies.push(Arc::new(compiled.body_slot));

    let md_indices = intern_metadata_tags(abc, &mdecl.metadata)?;
    let mut tr_attr = TraitAttr::empty();
    if md_indices.is_some() {
        tr_attr.insert(TraitAttr::METADATA);
    }
    if let Some(sc_idx) = attach_to_script.filter(|&i| i < abc.scripts.len()) {
        Arc::make_mut(&mut abc.scripts[sc_idx]).traits.push(TraitInfo {
            name: fn_name_mn,
            attr: tr_attr,
            data: TraitData::Method {
                disp_id: 0,
                method: new_midx,
            },
            metadata: md_indices,
        });
        abc.structure_dirty = true;
        stats.added_methods += 1;
        return Ok(());
    }
    let sinit_idx = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    abc.scripts.push(Arc::new(ScriptInfo {
        init: sinit_idx,
        traits: vec![TraitInfo {
            name: fn_name_mn,
            attr: tr_attr,
            data: TraitData::Method {
                disp_id: 0,
                method: new_midx,
            },
            metadata: md_indices,
        }],
    }));
    let sinit_out = compile_init_stmts(abc, sinit_idx, &[], &env, 1, false, hierarchy, movie_alias)?;
    abc.methods[sinit_idx as usize] = Arc::new(sinit_out.method_info);
    abc.bodies.push(Arc::new(sinit_out.body_slot));
    abc.structure_dirty = true;
    stats.added_methods += 1;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compile_top_level_var(
    abc: &mut AbcFileSnapshot,
    unit: &CompilationUnit,
    pkg_uri: &str,
    fdecl: &FieldDecl,
    is_out_of_package: bool,
    oop_private_ns: Option<u32>,
    attach_to_script: Option<usize>,
    unit_private_defs: &FxHashMap<AbcString, u32>,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    stats: &mut CompileUnitResult,
) -> Result<(), DialectError> {
    let mut env = ClassCompileEnv::base_from_abc(abc, &unit.package.imports);
    env.add_unit_imports(unit);
    if is_out_of_package {
        env.add_import_decls(&unit.out_of_package_imports);
    }
    env.add_unit_private_defs(unit_private_defs, oop_private_ns);
    env.pkg_uri = pkg_uri.to_owned();
    let ns_idx = if is_out_of_package {
        if let Some(id) = fdecl.ns_anchor {
            id
        } else if let Some(&priv_ns) = unit_private_defs.get(&fdecl.name.raw) {
            priv_ns
        } else if let Some(priv_ns) = oop_private_ns {
            priv_ns
        } else {
            env.resolve_decl_namespace(
                abc.cpool_mut(),
                &Visibility::Private,
                None,
                false,
                true,
                fdecl.span,
            )?
        }
    } else {
        env.resolve_decl_namespace(
            abc.cpool_mut(),
            &fdecl.visibility,
            fdecl.ns_anchor,
            false,
            true,
            fdecl.span,
        )?
    };
    if fdecl.is_const {
        env.own_script_consts.insert(fdecl.name.raw.clone());
    }
    let var_name_mn = {
        let pool = abc.cpool_mut();
        let sidx = pool.intern_string(fdecl.name.raw.clone())?;
        pool.intern_multiname(MultinameInfo::QName {
            ns: ns_idx,
            name: sidx,
        })?
    };
    let type_mn = env.intern_type_ref_with(abc.cpool_mut(), &fdecl.ty, hierarchy)?;
    let mut runtime_stmts = Vec::new();
    let (vindex, vkind) = if let Some(ref init_e) = fdecl.init {
        if let Some((vi, vk)) = try_intern_trait_const_init(abc.cpool_mut(), init_e, &fdecl.ty)? {
            (vi, vk)
        } else {
            runtime_stmts.push(build_field_runtime_init_stmt(fdecl, ns_idx, init_e));
            (0, None)
        }
    } else {
        (0, None)
    };
    let md_indices = intern_metadata_tags(abc, &fdecl.metadata)?;
    let mut tr_attr = TraitAttr::empty();
    if md_indices.is_some() {
        tr_attr.insert(TraitAttr::METADATA);
    }

    // Check if an existing ScriptInfo already defines this top-level var/const -> update in-place (no duplicate ScriptInfo!)
    let existing_script_trait = abc.scripts.iter().enumerate().find_map(|(si, sc)| {
        sc.traits.iter().enumerate().find_map(|(ti, tr)| {
            if matches!(tr.data, TraitData::Slot { .. } | TraitData::Const { .. }) {
                let (_, lname, tr_ns) = extract_qname_parts(abc, tr.name);
                if lname == fdecl.name.raw && tr_ns == ns_idx {
                    return Some((si, ti));
                }
            }
            None
        })
    });

    if let Some((sc_idx, tr_idx)) = existing_script_trait {
        let orig_slot_id = match abc.scripts[sc_idx].traits[tr_idx].data {
            TraitData::Slot { slot_id, .. } | TraitData::Const { slot_id, .. } => slot_id,
            _ => 1,
        };
        let data = if fdecl.is_const {
            TraitData::Const {
                slot_id: orig_slot_id,
                type_name: type_mn,
                vindex,
                vkind,
            }
        } else {
            TraitData::Slot {
                slot_id: orig_slot_id,
                type_name: type_mn,
                vindex,
                vkind,
            }
        };
        {
            let sc_mut = Arc::make_mut(&mut abc.scripts[sc_idx]);
            sc_mut.traits[tr_idx] = TraitInfo {
                name: var_name_mn,
                attr: tr_attr,
                data,
                metadata: md_indices,
            };
        }
        if !runtime_stmts.is_empty() {
            let sinit_idx = abc.scripts[sc_idx].init;
            let sinit_out = compile_init_stmts(
                abc,
                sinit_idx,
                &runtime_stmts,
                &env,
                1,
                false,
                hierarchy,
                movie_alias,
            )?;
            abc.methods[sinit_idx as usize] = Arc::new(sinit_out.method_info);
            if let Some((bi, _)) = abc.body_for_method(sinit_idx) {
                abc.replace_method_body(bi, sinit_out.body_slot)?;
            } else {
                abc.bodies.push(Arc::new(sinit_out.body_slot));
            }
        }
        abc.structure_dirty = true;
        return Ok(());
    }

    let data = if fdecl.is_const {
        TraitData::Const {
            slot_id: 1,
            type_name: type_mn,
            vindex,
            vkind,
        }
    } else {
        TraitData::Slot {
            slot_id: 1,
            type_name: type_mn,
            vindex,
            vkind,
        }
    };
    if let Some(sc_idx) = attach_to_script.filter(|&i| i < abc.scripts.len()) {
        let next_slot = abc.scripts[sc_idx]
            .traits
            .iter()
            .filter_map(|tr| match tr.data {
                TraitData::Slot { slot_id, .. }
                | TraitData::Const { slot_id, .. }
                | TraitData::Class { slot_id, .. }
                | TraitData::Function { slot_id, .. } => Some(slot_id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        let attached_data = if fdecl.is_const {
            TraitData::Const {
                slot_id: next_slot,
                type_name: type_mn,
                vindex,
                vkind,
            }
        } else {
            TraitData::Slot {
                slot_id: next_slot,
                type_name: type_mn,
                vindex,
                vkind,
            }
        };
        Arc::make_mut(&mut abc.scripts[sc_idx]).traits.push(TraitInfo {
            name: var_name_mn,
            attr: tr_attr,
            data: attached_data,
            metadata: md_indices,
        });
        if !runtime_stmts.is_empty() {
            compile_script_init_stmts(
                abc,
                unit,
                pkg_uri,
                Some(sc_idx),
                oop_private_ns,
                unit_private_defs,
                &runtime_stmts,
                hierarchy,
                movie_alias,
            )?;
        }
        abc.structure_dirty = true;
        stats.added_fields += 1;
        return Ok(());
    }
    let sinit_idx = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    abc.scripts.push(Arc::new(ScriptInfo {
        init: sinit_idx,
        traits: vec![TraitInfo {
            name: var_name_mn,
            attr: tr_attr,
            data,
            metadata: md_indices,
        }],
    }));
    let sinit_out = compile_init_stmts(
        abc,
        sinit_idx,
        &runtime_stmts,
        &env,
        1,
        false,
        hierarchy,
        movie_alias,
    )?;
    abc.methods[sinit_idx as usize] = Arc::new(sinit_out.method_info);
    abc.bodies.push(Arc::new(sinit_out.body_slot));
    abc.structure_dirty = true;
    stats.added_fields += 1;
    Ok(())
}

fn compile_top_level_namespace(
    abc: &mut AbcFileSnapshot,
    unit: &CompilationUnit,
    pkg_uri: &str,
    ndecl: &crate::ast::NamespaceDecl,
    stats: &mut CompileUnitResult,
) -> Result<(), DialectError> {
    let mut env = ClassCompileEnv::base_from_abc(abc, &unit.package.imports);
    env.add_unit_imports(unit);
    env.pkg_uri = pkg_uri.to_owned();
    let decl_ns_idx = env.resolve_decl_namespace(
        abc.cpool_mut(),
        &ndecl.visibility,
        ndecl.ns_anchor,
        false,
        true,
        ndecl.span,
    )?;
    let val_ns_idx = {
        let uri = ndecl.uri.clone().unwrap_or_else(|| {
            if pkg_uri.is_empty() {
                ndecl.name.raw.clone()
            } else {
                AbcString::from_utf8(&format!("{pkg_uri}:{}", ndecl.name.as_str()))
            }
        });
        let uri_idx = abc.cpool_mut().intern_string(uri)?;
        abc.cpool_mut().intern_namespace(NamespaceInfo {
            kind: NamespaceKind::Namespace,
            name: uri_idx,
        })?
    };
    let name_mn = {
        let pool = abc.cpool_mut();
        let sidx = pool.intern_string(ndecl.name.raw.clone())?;
        pool.intern_multiname(MultinameInfo::QName {
            ns: decl_ns_idx,
            name: sidx,
        })?
    };
    let ns_type_mn = abc
        .cpool_mut()
        .intern_qname(NamespaceKind::PackageNamespace, "", "Namespace")?;
    let md_indices = intern_metadata_tags(abc, &ndecl.metadata)?;
    let mut tr_attr = TraitAttr::empty();
    if md_indices.is_some() {
        tr_attr.insert(TraitAttr::METADATA);
    }

    let existing = abc.scripts.iter().enumerate().find_map(|(si, sc)| {
        sc.traits.iter().enumerate().find_map(|(ti, tr)| {
            if matches!(tr.data, TraitData::Const { .. }) {
                let (_, lname, tr_ns) = extract_qname_parts(abc, tr.name);
                if lname == ndecl.name.raw && tr_ns == decl_ns_idx {
                    return Some((si, ti));
                }
            }
            None
        })
    });
    if let Some((si, ti)) = existing {
        let orig_slot_id = match abc.scripts[si].traits[ti].data {
            TraitData::Const { slot_id, .. } => slot_id,
            _ => 1,
        };
        Arc::make_mut(&mut abc.scripts[si]).traits[ti] = TraitInfo {
            name: name_mn,
            attr: tr_attr,
            data: TraitData::Const {
                slot_id: orig_slot_id,
                type_name: ns_type_mn,
                vindex: val_ns_idx,
                vkind: Some(crate::pool::ConstantKind::Namespace),
            },
            metadata: md_indices,
        };
        abc.structure_dirty = true;
        return Ok(());
    }

    let sinit_idx = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    abc.scripts.push(Arc::new(ScriptInfo {
        init: sinit_idx,
        traits: vec![TraitInfo {
            name: name_mn,
            attr: tr_attr,
            data: TraitData::Const {
                slot_id: 1,
                type_name: ns_type_mn,
                vindex: val_ns_idx,
                vkind: Some(crate::pool::ConstantKind::Namespace),
            },
            metadata: md_indices,
        }],
    }));
    let sinit_out = compile_init_stmts(abc, sinit_idx, &[], &env, 1, false, None, "")?;
    abc.methods[sinit_idx as usize] = Arc::new(sinit_out.method_info);
    abc.bodies.push(Arc::new(sinit_out.body_slot));
    abc.structure_dirty = true;
    stats.added_fields += 1;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compile_script_init_stmts(
    abc: &mut AbcFileSnapshot,
    unit: &CompilationUnit,
    pkg_uri: &str,
    primary_script_idx: Option<usize>,
    file_private_ns: Option<u32>,
    unit_private_defs: &FxHashMap<AbcString, u32>,
    stmts: &[Stmt],
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<(), DialectError> {
    let mut env = ClassCompileEnv::base_from_abc(abc, &unit.package.imports);
    env.add_unit_imports(unit);
    env.add_import_decls(&unit.out_of_package_imports);
    env.add_unit_private_defs(unit_private_defs, file_private_ns);
    env.pkg_uri = pkg_uri.to_owned();
    env.register_top_level_namespaces(abc.cpool_mut(), &unit.package.items)?;
    env.register_top_level_namespaces(abc.cpool_mut(), &unit.out_of_package_items)?;
    for d in unit.package.items.iter().chain(unit.out_of_package_items.iter()) {
        if let TopLevelDecl::Var(v) = d {
            if v.is_const {
                env.own_script_consts.insert(v.name.raw.clone());
            }
        }
    }
    if let Some(sc_idx) = primary_script_idx.filter(|&i| i < abc.scripts.len()) {
        let sinit_idx = abc.scripts[sc_idx].init;
        let extra = compile_init_stmts(abc, sinit_idx, stmts, &env, 1, false, hierarchy, movie_alias)?;
        // Append extra init statements before trailing ReturnVoid of existing class sinit if present
        if let Some((bi, orig_slot)) = abc.body_for_method(sinit_idx) {
            let orig_raw = orig_slot.code_bytes(&abc.backing_bytes);
            let extra_raw = extra.body_slot.code_bytes(&abc.backing_bytes);
            if let (Ok(orig_dec), Ok(extra_dec)) = (
                crate::op::decode_instructions(orig_raw),
                crate::op::decode_instructions(extra_raw),
            ) {
                let mut ops: Vec<Avm2Op> = orig_dec.into_iter().map(|d| d.op).collect();
                if matches!(ops.last(), Some(Avm2Op::ReturnVoid)) {
                    ops.pop();
                }
                let extra_ops: Vec<Avm2Op> = extra_dec.into_iter().map(|d| d.op).collect();
                // Skip redundant `GetLocal0; PushScope` prologue of `extra_ops`
                let skip = if matches!(
                    extra_ops.get(..2),
                    Some([Avm2Op::GetLocal0, Avm2Op::PushScope])
                ) {
                    2
                } else {
                    0
                };
                ops.extend_from_slice(&extra_ops[skip..]);
                if !matches!(ops.last(), Some(Avm2Op::ReturnVoid)) {
                    ops.push(Avm2Op::ReturnVoid);
                }
                let merged_bytes = encode_ops(&ops)?;
                let mut merged = (**orig_slot).clone();
                merged.code = MethodCodeStorage::Compiled(Arc::from(merged_bytes));
                merged.dirty = true;
                let rep = verify_and_autofill_body(abc, &mut merged, hierarchy, movie_alias);
                if rep.ok {
                    abc.replace_method_body(bi, merged)?;
                    return Ok(());
                }
            }
        }
    }
    let sinit_idx = abc.methods.len() as u32;
    abc.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    abc.scripts.push(Arc::new(ScriptInfo {
        init: sinit_idx,
        traits: Vec::new(),
    }));
    let out = compile_init_stmts(abc, sinit_idx, stmts, &env, 1, false, hierarchy, movie_alias)?;
    abc.methods[sinit_idx as usize] = Arc::new(out.method_info);
    abc.bodies.push(Arc::new(out.body_slot));
    abc.structure_dirty = true;
    Ok(())
}

fn find_private_class_by_short_name(abc: &AbcFileSnapshot, name: &AbcString) -> Option<usize> {
    for (cidx, inst) in abc.instances.iter().enumerate() {
        let (_, lname, ns_idx) = extract_qname_parts(abc, inst.name);
        if lname == *name {
            if let Ok(Some(ns)) = abc.cpool.get_namespace(ns_idx) {
                if ns.kind == NamespaceKind::PrivateNs {
                    return Some(cidx);
                }
            }
        }
    }
    None
}

/// Registers the full inherited `ProtectedNamespace` chain for an existing class `class_idx`
/// into `env` so single-method recompiles and structural patches resolve ancestor `protected` members.
pub(crate) fn register_existing_class_protected_chain(
    abc: &mut AbcFileSnapshot,
    class_idx: usize,
    env: &mut ClassCompileEnv,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
) -> Result<(), DialectError> {
    let super_mn = match abc.instances.get(class_idx) {
        Some(inst) => inst.super_name,
        None => return Ok(()),
    };
    if super_mn != 0 {
        let (_, chain_ids) = collect_superclass_chain_multinames(abc, super_mn, hierarchy)?;
        register_inherited_protected_namespaces(abc, env, &chain_ids)?;
    }
    Ok(())
}

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
pub(crate) fn find_method_owner(abc: &AbcFileSnapshot, method_idx: u32) -> (Option<usize>, bool, bool) {
    abc.semantic_index().method_class_owner_flags(method_idx)
}

pub(crate) fn default_init_scope_for_class(
    abc: &AbcFileSnapshot,
    class_idx: Option<usize>,
    is_static: bool,
) -> u32 {
    if let Some(cidx) = class_idx {
        if is_static {
            if let Some(cls) = abc.classes.get(cidx) {
                if let Some((_, b)) = abc.body_for_method(cls.cinit) {
                    return b.init_scope_depth;
                }
            }
            return 3;
        }
        if let Some(inst) = abc.instances.get(cidx) {
            if let Some((_, b)) = abc.body_for_method(inst.iinit) {
                return b.init_scope_depth;
            }
        }
        return 4;
    }
    1
}

fn find_matching_class_index(
    abc: &AbcFileSnapshot,
    pkg_uri: &str,
    name: &AbcString,
    ns_anchor: Option<u32>,
) -> Option<usize> {
    let sem = abc.semantic_index();
    let candidates = sem.structure.short_name_to_classes.get(name)?;
    for &(inst_ns, _, idx) in candidates {
        if let Some(anchor) = ns_anchor {
            if inst_ns == anchor {
                return Some(idx);
            }
        } else if sem.structure.class_layouts[idx].pkg_uri.as_str() == pkg_uri {
            return Some(idx);
        }
    }
    None
}

fn trait_match_key(abc: &AbcFileSnapshot, tr: &TraitInfo, is_static: bool) -> Option<TraitMatchKey> {
    let (_, lname, ns_idx) = extract_qname_parts(abc, tr.name);
    let kind = match tr.data {
        TraitData::Slot { .. } | TraitData::Const { .. } => TraitKeyKind::Field,
        TraitData::Method { .. } | TraitData::Function { .. } => TraitKeyKind::Method,
        TraitData::Getter { .. } => TraitKeyKind::Getter,
        TraitData::Setter { .. } => TraitKeyKind::Setter,
        TraitData::Class { .. } => return None,
    };
    Some(TraitMatchKey {
        ns_idx,
        name: lname,
        is_static,
        kind,
    })
}

pub(crate) fn build_field_runtime_init_stmt(f: &FieldDecl, ns_idx: u32, init_e: &Expr) -> Stmt {
    let qualifier = if f.ns_anchor.is_some() {
        PropQualifier::NsId(ns_idx)
    } else {
        PropQualifier::None
    };
    let target = Expr::Member {
        object: Box::new(Expr::This),
        prop: PropName::Ident {
            ns: qualifier,
            is_attr: false,
            name: f.name.clone(),
        },
    };
    Stmt::Expr(Expr::Assign {
        op: AssignOp::Assign,
        target: Box::new(target),
        value: Box::new(init_e.clone()),
    })
}

pub(crate) fn intern_metadata_tags(
    abc: &mut AbcFileSnapshot,
    tags: &[MetadataTag],
) -> Result<Option<Vec<u32>>, DialectError> {
    if tags.is_empty() {
        return Ok(None);
    }
    let mut indices = Vec::with_capacity(tags.len());
    for tag in tags {
        let name_idx = abc.cpool_mut().intern_string(tag.name.raw.clone())?;
        let mut items = Vec::with_capacity(tag.items.len());
        for it in &tag.items {
            let key = if let Some(ref k) = it.key {
                abc.cpool_mut().intern_string(k.raw.clone())?
            } else {
                0
            };
            let value = abc.cpool_mut().intern_string(it.value.clone())?;
            items.push(MetadataItem { key, value });
        }
        let info = MetadataInfo {
            name: name_idx,
            items,
        };
        if let Some(existing) = abc.metadata.iter().position(|m| m.as_ref() == &info) {
            indices.push(existing as u32);
        } else {
            let idx = abc.metadata.len() as u32;
            abc.metadata.push(Arc::new(info));
            abc.structure_dirty = true;
            indices.push(idx);
        }
    }
    Ok(Some(indices))
}

fn trait_method_idx(tr: &TraitInfo) -> Option<u32> {
    match tr.data {
        TraitData::Method { method, .. }
        | TraitData::Getter { method, .. }
        | TraitData::Setter { method, .. } => Some(method),
        TraitData::Function { function, .. } => Some(function),
        _ => None,
    }
}

fn shift_method_body_init_scope(
    abc: &mut AbcFileSnapshot,
    method_idx: u32,
    expected_old_init: u32,
    new_init: u32,
) {
    if expected_old_init == new_init {
        return;
    }
    if let Some((bi, slot_arc)) = abc.body_for_method(method_idx) {
        if slot_arc.init_scope_depth == expected_old_init {
            let mut updated = (**slot_arc).clone();
            let local_extra = updated
                .max_scope_depth
                .saturating_sub(updated.init_scope_depth);
            updated.init_scope_depth = new_init;
            updated.max_scope_depth = new_init.saturating_add(local_extra);
            updated.dirty = true;
            abc.bodies[bi] = Arc::new(updated);
        }
    }
}

fn register_inherited_protected_namespaces(
    abc: &mut AbcFileSnapshot,
    env: &mut ClassCompileEnv,
    super_chain_ids: &[ResolvedClassId],
) -> Result<(), DialectError> {
    for anc in super_chain_ids {
        if anc.is_object() {
            continue;
        }
        let prot_uri = if anc.ns_uri.is_empty() {
            anc.name.as_ref().to_owned()
        } else {
            format!("{}:{}", anc.ns_uri, anc.name)
        };
        let uri_idx = abc.cpool_mut().intern_string(prot_uri)?;
        let p_ns = abc.cpool_mut().intern_namespace(NamespaceInfo {
            kind: NamespaceKind::ProtectedNamespace,
            name: uri_idx,
        })?;
        let sp_ns = abc.cpool_mut().intern_namespace(NamespaceInfo {
            kind: NamespaceKind::StaticProtectedNs,
            name: uri_idx,
        })?;
        if !env.inherited_open_namespaces.contains(&p_ns) {
            env.inherited_open_namespaces.push(p_ns);
        }
        if !env.inherited_open_namespaces.contains(&sp_ns) {
            env.inherited_open_namespaces.push(sp_ns);
        }
    }
    Ok(())
}

fn build_local_super_map(abc: &AbcFileSnapshot) -> FxHashMap<ResolvedClassId, u32> {
    let mut map = FxHashMap::default();
    for inst in &abc.instances {
        let (ns_uri, cname, _) = extract_qname_parts(abc, inst.name);
        let cid = ResolvedClassId::new(ns_uri.as_str(), cname.as_str());
        map.entry(cid).or_insert(inst.super_name);
    }
    map
}

fn resolve_best_super_class_id(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
) -> Option<ResolvedClassId> {
    if mn_idx == 0 {
        return None;
    }
    let local_map = build_local_super_map(abc);
    let builtins = BuiltinCatalog::global();
    let cands = resolve_multiname_candidates(abc, mn_idx);
    cands
        .iter()
        .find(|c| {
            local_map.contains_key(*c)
                || hierarchy.is_some_and(|h| h.has_class(c))
                || builtins.has_class(c)
        })
        .or_else(|| cands.first())
        .cloned()
}

fn collect_superclass_chain_multinames(
    abc: &mut AbcFileSnapshot,
    super_mn: u32,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
) -> Result<(Vec<u32>, Vec<ResolvedClassId>), DialectError> {
    let local_map = build_local_super_map(abc);
    let builtins = BuiltinCatalog::global();
    let sem;
    let h: &dyn ClassHierarchyProvider = match hierarchy {
        Some(p) => p,
        None => {
            sem = abc.semantic_index();
            &*sem.structure.default_hierarchy
        }
    };

    let cands = resolve_multiname_candidates(abc, super_mn);
    let Some(mut cur) = cands
        .iter()
        .find(|c| local_map.contains_key(*c) || h.has_class(c) || builtins.has_class(c))
        .or_else(|| cands.first())
        .cloned()
    else {
        return Ok((vec![super_mn], Vec::new()));
    };

    let mut chain_ids = Vec::with_capacity(8);
    let obj = ResolvedClassId::new("", "Object");
    let mut visited = rustc_hash::FxHashSet::default();
    while chain_ids.len() < 32 && visited.insert(cur.clone()) {
        chain_ids.push(cur.clone());
        if cur == obj {
            break;
        }
        let next_opt = if let Some(&local_sup_mn) = local_map.get(&cur) {
            if local_sup_mn == 0 {
                None
            } else {
                let scands = resolve_multiname_candidates(abc, local_sup_mn);
                scands
                    .iter()
                    .find(|c| {
                        local_map.contains_key(*c) || h.has_class(c) || builtins.has_class(c)
                    })
                    .or_else(|| scands.first())
                    .cloned()
            }
        } else {
            h.superclass_of(&cur)
                .or_else(|| builtins.get_class(&cur).and_then(|b| b.superclass.clone()))
        };

        match next_opt {
            Some(next) => cur = next,
            None => {
                if cur != obj {
                    chain_ids.push(obj.clone());
                }
                break;
            }
        }
    }
    chain_ids.reverse(); // [Object, ..., super_class]

    let super_is_qname = matches!(
        abc.cpool.get_multiname(super_mn),
        Ok(Some(MultinameInfo::QName { .. } | MultinameInfo::QNameA { .. }))
    );
    let mut mns = Vec::with_capacity(chain_ids.len());
    let last_idx = chain_ids.len().saturating_sub(1);
    for (i, cid) in chain_ids.iter().enumerate() {
        if i == last_idx && (super_is_qname || (!local_map.contains_key(cid) && !h.has_class(cid) && !builtins.has_class(cid))) {
            mns.push(super_mn);
        } else {
            let mn = abc.cpool_mut().intern_qname(
                NamespaceKind::PackageNamespace,
                cid.ns_uri.as_ref(),
                cid.name.as_ref(),
            )?;
            mns.push(mn);
        }
    }
    Ok((mns, chain_ids))
}

/// Computes `avmplus` effective 1-based `slot_id`s for every slot-bearing trait (`trait_name_mn -> slot_id`).
fn effective_slot_ids_by_qname(traits: &[TraitInfo]) -> (FxHashMap<u32, u32>, u32) {
    let mut explicit_used = FxHashSet::default();
    let mut count = 0u32;
    for tr in traits {
        match tr.data {
            TraitData::Slot { slot_id, .. }
            | TraitData::Const { slot_id, .. }
            | TraitData::Class { slot_id, .. }
            | TraitData::Function { slot_id, .. } => {
                count += 1;
                if slot_id > 0 {
                    explicit_used.insert(slot_id);
                }
            }
            _ => {}
        }
    }
    let mut map = FxHashMap::default();
    let mut next_auto = 1u32;
    for tr in traits {
        let raw_sid = match tr.data {
            TraitData::Slot { slot_id, .. }
            | TraitData::Const { slot_id, .. }
            | TraitData::Class { slot_id, .. }
            | TraitData::Function { slot_id, .. } => slot_id,
            _ => continue,
        };
        let eff = if raw_sid == 0 {
            while explicit_used.contains(&next_auto) {
                next_auto += 1;
            }
            let assigned = next_auto;
            next_auto += 1;
            assigned
        } else {
            raw_sid
        };
        map.insert(tr.name, eff);
    }
    (map, count)
}

/// Checks whether `new_traits` satisfies `avmplus`'s `1 <= slot_id <= slot_count` uniqueness rule
/// AND preserves effective `slot_id`s for all traits surviving from `orig_traits`.
/// Whenever a field deletion or reordering makes explicit `slot_id`s out-of-range or shifted,
/// compacts `new_traits` to `1..=new_slot_count` and returns `(old_slot -> new_slot, removed_old_slots)`.
fn compact_trait_slots_if_invalid(
    orig_traits: &[TraitInfo],
    new_traits: &mut [TraitInfo],
) -> Option<(FxHashMap<u32, u32>, FxHashSet<u32>)> {
    let (orig_eff, orig_count) = effective_slot_ids_by_qname(orig_traits);
    if orig_count == 0 {
        return None;
    }

    let mut new_slot_count = 0u32;
    let mut seen_explicit = FxHashSet::default();
    let mut has_invalid_explicit = false;
    for tr in new_traits.iter() {
        let raw_sid = match tr.data {
            TraitData::Slot { slot_id, .. }
            | TraitData::Const { slot_id, .. }
            | TraitData::Class { slot_id, .. }
            | TraitData::Function { slot_id, .. } => slot_id,
            _ => continue,
        };
        new_slot_count += 1;
        if raw_sid > 0 && !seen_explicit.insert(raw_sid) {
            has_invalid_explicit = true;
        }
    }
    if seen_explicit.iter().any(|&sid| sid > new_slot_count) {
        has_invalid_explicit = true;
    }
    let (cur_new_eff, _) = effective_slot_ids_by_qname(new_traits);
    let any_shifted = cur_new_eff
        .iter()
        .any(|(mn, &new_sid)| orig_eff.get(mn).is_some_and(|&old_sid| old_sid != new_sid));
    let any_removed = orig_eff.keys().any(|mn| !cur_new_eff.contains_key(mn));

    if !has_invalid_explicit && !any_shifted && !any_removed {
        return None;
    }

    let mut remap = FxHashMap::default();
    let mut surviving_mns = FxHashSet::default();
    if has_invalid_explicit {
        let mut next_sid = 1u32;
        for tr in new_traits.iter_mut() {
            let sid_mut = match &mut tr.data {
                TraitData::Slot { slot_id, .. }
                | TraitData::Const { slot_id, .. }
                | TraitData::Class { slot_id, .. }
                | TraitData::Function { slot_id, .. } => slot_id,
                _ => continue,
            };
            let assigned = next_sid;
            next_sid += 1;
            *sid_mut = assigned;
            surviving_mns.insert(tr.name);
            if let Some(&old_sid) = orig_eff.get(&tr.name) {
                if old_sid != assigned {
                    remap.insert(old_sid, assigned);
                }
            }
        }
    } else {
        for (mn, &new_sid) in &cur_new_eff {
            surviving_mns.insert(*mn);
            if let Some(&old_sid) = orig_eff.get(mn) {
                if old_sid != new_sid {
                    remap.insert(old_sid, new_sid);
                }
            }
        }
    }

    let mut removed = FxHashSet::default();
    for (mn, &old_sid) in &orig_eff {
        if !surviving_mns.contains(mn) {
            removed.insert(old_sid);
        }
    }

    if remap.is_empty() && removed.is_empty() {
        None
    } else {
        Some((remap, removed))
    }
}

/// Remaps receiver `GetSlot`/`SetSlot` indices inside preserved (untouched) `MethodBodySlot`s
/// while leaving inner `NewActivation` slot accesses completely untouched.
fn remap_preserved_receiver_slots(
    abc: &mut AbcFileSnapshot,
    preserved_methods: &[u32],
    remap: &FxHashMap<u32, u32>,
    removed: &FxHashSet<u32>,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<(), DialectError> {
    let mut visited = FxHashSet::default();
    for &midx in preserved_methods {
        if !visited.insert(midx) {
            continue;
        }
        let Some((body_idx, body_arc)) = abc.body_for_method(midx) else {
            continue;
        };
        let raw_code = body_arc.code_bytes(&abc.backing_bytes);
        let Ok(decoded) = crate::op::decode_instructions(raw_code) else {
            continue;
        };
        let mut reloc =
            crate::op::RelocCode::from_decoded(&decoded, raw_code.len() as u32, &body_arc.exceptions);
        // Track activation registers & activation scope depths so `getscopeobject 1; getslot K`
        // or `getlocal act_reg; setslot K` on a method's own activation object is NEVER shifted!
        let mut act_regs = FxHashSet::default();
        let mut act_scopes: Vec<bool> = Vec::new();
        let mut stack_is_act: Vec<bool> = Vec::new();
        let mut changed = false;

        for ins in &mut reloc.instrs {
            match ins {
                crate::op::RelocInstr::Branch { .. }
                | crate::op::RelocInstr::LookupSwitch { .. } => {
                    stack_is_act.clear();
                }
                crate::op::RelocInstr::Op(op) => match op {
                    Avm2Op::NewActivation => {
                        stack_is_act.push(true);
                    }
                    Avm2Op::Dup => {
                        let top = stack_is_act.last().copied().unwrap_or(false);
                        stack_is_act.push(top);
                    }
                    Avm2Op::Swap => {
                        let len = stack_is_act.len();
                        if len >= 2 {
                            stack_is_act.swap(len - 1, len - 2);
                        }
                    }
                    Avm2Op::Pop => {
                        stack_is_act.pop();
                    }
                    Avm2Op::SetLocal0 => {
                        if stack_is_act.pop().unwrap_or(false) {
                            act_regs.insert(0);
                        } else {
                            act_regs.remove(&0);
                        }
                    }
                    Avm2Op::SetLocal1 => {
                        if stack_is_act.pop().unwrap_or(false) {
                            act_regs.insert(1);
                        } else {
                            act_regs.remove(&1);
                        }
                    }
                    Avm2Op::SetLocal2 => {
                        if stack_is_act.pop().unwrap_or(false) {
                            act_regs.insert(2);
                        } else {
                            act_regs.remove(&2);
                        }
                    }
                    Avm2Op::SetLocal3 => {
                        if stack_is_act.pop().unwrap_or(false) {
                            act_regs.insert(3);
                        } else {
                            act_regs.remove(&3);
                        }
                    }
                    Avm2Op::SetLocal(r) => {
                        if stack_is_act.pop().unwrap_or(false) {
                            act_regs.insert(*r);
                        } else {
                            act_regs.remove(r);
                        }
                    }
                    Avm2Op::GetLocal0 => stack_is_act.push(act_regs.contains(&0)),
                    Avm2Op::GetLocal1 => stack_is_act.push(act_regs.contains(&1)),
                    Avm2Op::GetLocal2 => stack_is_act.push(act_regs.contains(&2)),
                    Avm2Op::GetLocal3 => stack_is_act.push(act_regs.contains(&3)),
                    Avm2Op::GetLocal(r) => stack_is_act.push(act_regs.contains(r)),
                    Avm2Op::PushScope | Avm2Op::PushWith => {
                        let is_a = stack_is_act.pop().unwrap_or(false);
                        act_scopes.push(is_a);
                    }
                    Avm2Op::PopScope => {
                        act_scopes.pop();
                    }
                    Avm2Op::GetScopeObject(idx) => {
                        let is_a = act_scopes
                            .get(usize::from(*idx))
                            .copied()
                            .unwrap_or(usize::from(*idx) > 0 && !body_arc.traits.is_empty());
                        stack_is_act.push(is_a);
                    }
                    Avm2Op::GetSlot(sid) => {
                        let recv_is_act = stack_is_act.pop().unwrap_or(false);
                        if !recv_is_act {
                            if removed.contains(sid) {
                                return Err(DialectError::Compile {
                                    span: None,
                                    message: format!(
                                        "cannot delete field at slot_id {sid}: preserved method #{midx} still accesses it via `getslot`"
                                    ),
                                });
                            }
                            if let Some(&new_sid) = remap.get(sid) {
                                *sid = new_sid;
                                changed = true;
                            }
                        }
                        stack_is_act.push(false);
                    }
                    Avm2Op::SetSlot(sid) => {
                        let _val_is_act = stack_is_act.pop().unwrap_or(false);
                        let recv_is_act = stack_is_act.pop().unwrap_or(false);
                        if !recv_is_act {
                            if removed.contains(sid) {
                                return Err(DialectError::Compile {
                                    span: None,
                                    message: format!(
                                        "cannot delete field at slot_id {sid}: preserved method #{midx} still writes it via `setslot`"
                                    ),
                                });
                            }
                            if let Some(&new_sid) = remap.get(sid) {
                                *sid = new_sid;
                                changed = true;
                            }
                        }
                    }
                    _ => {
                        // Conservative stack adjustment for non-activation instructions
                        stack_is_act.push(false);
                    }
                },
            }
        }

        if changed {
            let (new_bytes, new_excs) = reloc.encode().map_err(DialectError::Abc)?;
            let mut new_body = (**body_arc).clone();
            new_body.replace_compiled_code(new_bytes);
            new_body.exceptions = new_excs;
            let rep = verify_and_autofill_body(abc, &mut new_body, hierarchy, movie_alias);
            if !rep.ok {
                return Err(DialectError::VerificationFailed { report: rep });
            }
            abc.replace_method_body(body_idx, new_body)?;
        }
    }
    Ok(())
}
