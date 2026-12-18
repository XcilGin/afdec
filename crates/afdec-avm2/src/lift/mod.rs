//! AVM2 Bytecode -> Structured `Afdec-AS3` AST Lifter.
//!
//! Combines:
//! - [`dom::CfgAnalysis`]: Dominator Tree, Post-Dominator Tree, Natural Loops, and Minimal SESE
//!   Irreducible / Malformed-Exception Isolation;
//! - [`stack::lift_method_blocks`]: Abstract pre-pass, full ~160-opcode symbolic stack folding,
//!   short-circuit `&&`/`||`, ternary `?:`, ASC two-stage `switch`, and SSA Stack-Phi elimination;
//! - [`structure::structure_method`]: Structured control-flow recovery and local `raw_bytecode`
//!   fallback synthesis.

pub mod dom;
pub mod stack;
pub mod structure;

use crate::ast::{
    ClassDecl, ClassMember, CompilationUnit, Expr, FieldDecl, Ident, InterfaceDecl, MetadataArg,
    MetadataTag, MethodDecl, MethodKind, NamespaceDecl, PackageDecl, PropName, Stmt, TopLevelDecl,
    TypeRef, Visibility,
};
use crate::cfg::build_cfg;
use crate::error::AbcError;
use crate::lift::dom::CfgAnalysis;
use crate::lift::stack::{
    build_method_params, const_literal_to_expr, lift_method_blocks, multiname_to_typeref,
    pool_const_to_literal, LiftClassContext,
};
use crate::lift::structure::structure_method;
use crate::op::decode_instructions;
use crate::pool::{AbcString, MultinameInfo, NamespaceKind};
use crate::printer::{print_compilation_unit, print_method_decl};
use crate::types::{
    AbcFileSnapshot, InstanceFlags, MethodBodySlot, MethodFlags, MethodInfo, TraitAttr, TraitData,
    TraitInfo,
};
use crate::index::MethodOwnerKind;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

/// Output of decompiling a class, script, or method into `Afdec-AS3` source text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecompileResult {
    pub source: String,
    pub raw_block_count: usize,
}

/// Summary descriptor for a class or interface defined in an [`AbcFileSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassDescriptor {
    pub class_idx: usize,
    pub package: String,
    pub name: String,
    pub qname: String,
    pub is_interface: bool,
    pub ns_idx: u32,
}

/// Lists all classes and interfaces declared in `abc`.
pub fn list_classes(abc: &AbcFileSnapshot) -> Vec<ClassDescriptor> {
    let sem = abc.semantic_index();
    sem.structure
        .class_layouts
        .iter()
        .map(|cl| ClassDescriptor {
            class_idx: cl.class_idx,
            package: cl.pkg_uri.as_str().to_owned(),
            name: cl.class_name.as_str().to_owned(),
            qname: cl.qname.clone(),
            is_interface: cl.is_interface,
            ns_idx: cl.ns_idx,
        })
        .collect()
}

/// Finds a class index in `abc` by dotted qualified name (e.g. `"game.Hero"` or `"Hero"`) in $O(1)$.
pub fn find_class_by_qname(abc: &AbcFileSnapshot, qname: &str) -> Option<usize> {
    abc.semantic_index().find_class_by_qname(qname)
}

/// Decompiles class or interface `class_idx` in `abc` into formatted `Afdec-AS3` source code.
pub fn decompile_class(
    abc: &AbcFileSnapshot,
    class_idx: usize,
) -> Result<DecompileResult, AbcError> {
    let (unit, raw_block_count) = lift_class(abc, class_idx)?;
    let source = print_compilation_unit(&unit);
    Ok(DecompileResult {
        source,
        raw_block_count,
    })
}

/// Decompiles script unit `script_idx` in `abc` into formatted `Afdec-AS3` source code.
pub fn decompile_script(
    abc: &AbcFileSnapshot,
    script_idx: usize,
) -> Result<DecompileResult, AbcError> {
    let (unit, raw_block_count) = lift_script(abc, script_idx)?;
    let source = print_compilation_unit(&unit);
    Ok(DecompileResult {
        source,
        raw_block_count,
    })
}

/// Decompiles a single method `method_idx` in `abc` into a standalone `Afdec-AS3` method declaration.
pub fn decompile_method(
    abc: &AbcFileSnapshot,
    method_idx: u32,
) -> Result<DecompileResult, AbcError> {
    let (decl, raw_block_count) = lift_method(abc, method_idx)?;
    let source = print_method_decl(&decl);
    Ok(DecompileResult {
        source,
        raw_block_count,
    })
}

/// Lifts a single class or interface (`class_idx`) into a complete `CompilationUnit` AST.
pub fn lift_class(
    abc: &AbcFileSnapshot,
    class_idx: usize,
) -> Result<(CompilationUnit, usize), AbcError> {
    let inst = abc
        .instances
        .get(class_idx)
        .ok_or(AbcError::EntityIndexOutOfBounds {
            entity: "instances",
            index: class_idx as u32,
            len: abc.instances.len() as u32,
        })?;
    let cls = abc
        .classes
        .get(class_idx)
        .ok_or(AbcError::EntityIndexOutOfBounds {
            entity: "classes",
            index: class_idx as u32,
            len: abc.classes.len() as u32,
        })?;

    let (pkg, _name, ns_idx) = extract_qname_parts(abc, inst.name);
    let ns_kind = abc
        .cpool
        .get_namespace(ns_idx)
        .ok()
        .flatten()
        .map(|n| n.kind);
    let is_private_class = matches!(ns_kind, Some(NamespaceKind::PrivateNs));

    let class_metadata = find_class_metadata(abc, class_idx);
    let (top_decl, raw_count) = lift_class_or_interface_decl(abc, class_idx, inst, cls, class_metadata)?;

    let unit = if is_private_class {
        CompilationUnit {
            package: PackageDecl {
                name: None,
                imports: Vec::new(),
                use_namespaces: Vec::new(),
                items: Vec::new(),
                span: Default::default(),
            },
            out_of_package_imports: Vec::new(),
            out_of_package_use_namespaces: Vec::new(),
            out_of_package_items: vec![top_decl],
        }
    } else {
        CompilationUnit {
            package: PackageDecl {
                name: if pkg.is_empty() { None } else { Some(pkg) },
                imports: Vec::new(),
                use_namespaces: Vec::new(),
                items: vec![top_decl],
                span: Default::default(),
            },
            out_of_package_imports: Vec::new(),
            out_of_package_use_namespaces: Vec::new(),
            out_of_package_items: Vec::new(),
        }
    };

    Ok((unit, raw_count))
}

/// Lifts an entire `ScriptInfo` unit (`script_idx`) into a `CompilationUnit` AST.
pub fn lift_script(
    abc: &AbcFileSnapshot,
    script_idx: usize,
) -> Result<(CompilationUnit, usize), AbcError> {
    let script = abc
        .scripts
        .get(script_idx)
        .ok_or(AbcError::EntityIndexOutOfBounds {
            entity: "scripts",
            index: script_idx as u32,
            len: abc.scripts.len() as u32,
        })?;

    let mut pkg_name: Option<AbcString> = None;
    let mut pkg_items: Vec<TopLevelDecl> = Vec::new();
    let mut out_items: Vec<TopLevelDecl> = Vec::new();
    let mut total_raw = 0usize;

    let mut script_ctx = LiftClassContext {
        is_script_init: true,
        ..Default::default()
    };

    // Detect colliding names, script member names, and script slot names across script traits
    let mut name_to_ns: FxHashMap<AbcString, FxHashSet<u32>> = FxHashMap::default();
    let mut script_member_names: FxHashSet<AbcString> = FxHashSet::default();
    let mut script_slot_names: FxHashMap<u32, AbcString> = FxHashMap::default();
    for tr in &script.traits {
        let (_, lname, ns_id) = extract_qname_parts(abc, tr.name);
        script_member_names.insert(lname.clone());
        match tr.data {
            TraitData::Slot { slot_id, .. }
            | TraitData::Const { slot_id, .. }
            | TraitData::Class { slot_id, .. }
            | TraitData::Function { slot_id, .. }
                if slot_id != 0 =>
            {
                script_slot_names
                    .entry(slot_id)
                    .or_insert_with(|| lname.clone());
            }
            _ => {}
        }
        name_to_ns.entry(lname).or_default().insert(ns_id);
    }
    let mut colliding_set = FxHashSet::default();
    for (lname, nss) in name_to_ns {
        if nss.len() > 1 {
            colliding_set.insert(lname);
        }
    }
    script_ctx.colliding_member_names = Arc::new(colliding_set);
    script_ctx.script_member_names = Arc::new(script_member_names);
    script_ctx.script_slot_names = Arc::new(script_slot_names);

    for tr in &script.traits {
        let (tr_pkg, tr_name, ns_idx) = extract_qname_parts(abc, tr.name);
        let ns_kind = abc
            .cpool
            .get_namespace(ns_idx)
            .ok()
            .flatten()
            .map(|n| n.kind);
        let is_priv = matches!(ns_kind, Some(NamespaceKind::PrivateNs));
        if !is_priv && pkg_name.is_none() && !tr_pkg.is_empty() {
            pkg_name = Some(tr_pkg.clone());
            script_ctx.pkg_uri = tr_pkg.as_str().to_owned();
        }
        let metadata = extract_trait_metadata(abc, tr);

        match &tr.data {
            TraitData::Class { class_idx, .. } => {
                if let (Some(inst), Some(cls)) = (
                    abc.instances.get(*class_idx as usize),
                    abc.classes.get(*class_idx as usize),
                ) {
                    let (decl, rc) =
                        lift_class_or_interface_decl(abc, *class_idx as usize, inst, cls, metadata)?;
                    total_raw += rc;
                    if is_priv {
                        out_items.push(decl);
                    } else {
                        pkg_items.push(decl);
                    }
                }
            }
            TraitData::Method { method, .. }
            | TraitData::Getter { method, .. }
            | TraitData::Setter { method, .. }
            | TraitData::Function {
                function: method, ..
            } => {
                let kind = match tr.data {
                    TraitData::Getter { .. } => MethodKind::Getter,
                    TraitData::Setter { .. } => MethodKind::Setter,
                    _ => MethodKind::Normal,
                };
                let (vis, anchor) =
                    classify_top_level_visibility(abc, ns_idx, &tr_name, &script_ctx);
                let (mdecl, rc) = lift_method_with_context(
                    abc,
                    *method,
                    Ident::synthetic(tr_name),
                    kind,
                    vis,
                    anchor,
                    false,
                    tr.attr,
                    metadata,
                    &script_ctx,
                )?;
                total_raw += rc;
                if is_priv {
                    out_items.push(TopLevelDecl::Function(mdecl));
                } else {
                    pkg_items.push(TopLevelDecl::Function(mdecl));
                }
            }
            TraitData::Slot {
                type_name,
                vindex,
                vkind,
                ..
            }
            | TraitData::Const {
                type_name,
                vindex,
                vkind,
                ..
            } => {
                let is_const = matches!(tr.data, TraitData::Const { .. });
                let (vis, anchor) =
                    classify_top_level_visibility(abc, ns_idx, &tr_name, &script_ctx);
                let ty = multiname_to_typeref(abc, *type_name);
                if ty.simple_name() == Some("Namespace") {
                    let uri = vkind.and_then(|k| {
                        if matches!(
                            k,
                            crate::pool::ConstantKind::Namespace
                                | crate::pool::ConstantKind::PackageNamespace
                                | crate::pool::ConstantKind::ExplicitNamespace
                        ) {
                            abc.cpool
                                .get_namespace(*vindex)
                                .ok()
                                .flatten()
                                .and_then(|n| abc.cpool.get_string(n.name).ok().flatten().cloned())
                        } else {
                            None
                        }
                    });
                    let nd = NamespaceDecl {
                        metadata,
                        visibility: vis,
                        ns_anchor: anchor,
                        is_static: false,
                        name: Ident::synthetic(tr_name),
                        uri,
                        span: Default::default(),
                    };
                    if is_priv {
                        out_items.push(TopLevelDecl::Namespace(nd));
                    } else {
                        pkg_items.push(TopLevelDecl::Namespace(nd));
                    }
                } else {
                    let init = vkind.map(|k| const_literal_to_expr(&pool_const_to_literal(abc, *vindex, k)));
                    let fd = FieldDecl {
                        metadata,
                        visibility: vis,
                        ns_anchor: anchor,
                        is_static: false,
                        is_const,
                        name: Ident::synthetic(tr_name),
                        ty,
                        init,
                        span: Default::default(),
                    };
                    if is_priv {
                        out_items.push(TopLevelDecl::Var(fd));
                    } else {
                        pkg_items.push(TopLevelDecl::Var(fd));
                    }
                }
            }
        }
    }

    // Lift non-boilerplate executable statements from `script.init` (`sinit`)
    if abc.body_for_method(script.init).is_some() {
        let mut sinit_ctx = script_ctx.clone();
        sinit_ctx.is_script_init = true;
        if let Ok((sinit_decl, rc)) = lift_method_with_context(
            abc,
            script.init,
            Ident::synthetic(""),
            MethodKind::Normal,
            Visibility::Default,
            None,
            false,
            TraitAttr::empty(),
            Vec::new(),
            &sinit_ctx,
        ) {
            total_raw += rc;
            if let Some(stmts) = sinit_decl.body {
                let mut extra_stmts = Vec::new();
                for st in stmts {
                    // Skip class-registration boilerplate & empty returns
                    if matches!(st, Stmt::Empty | Stmt::Return(None)) {
                        continue;
                    }
                    let folded = extra_stmts.is_empty()
                        && (try_fold_script_var_init(&st, &mut pkg_items)
                            || try_fold_script_var_init(&st, &mut out_items));
                    if !folded {
                        extra_stmts.push(st);
                    }
                }
                if !extra_stmts.is_empty() {
                    pkg_items.push(TopLevelDecl::ScriptInit(extra_stmts));
                }
            }
        }
    }

    Ok((
        CompilationUnit {
            package: PackageDecl {
                name: pkg_name,
                imports: Vec::new(),
                use_namespaces: Vec::new(),
                items: pkg_items,
                span: Default::default(),
            },
            out_of_package_imports: Vec::new(),
            out_of_package_use_namespaces: Vec::new(),
            out_of_package_items: out_items,
        },
        total_raw,
    ))
}

/// Lifts a single method by `method_idx`, auto-discovering its owning class/script context in $O(1)$.
pub fn lift_method(
    abc: &AbcFileSnapshot,
    method_idx: u32,
) -> Result<(MethodDecl, usize), AbcError> {
    let sem = abc.semantic_index();
    match sem.method_owner(method_idx) {
        MethodOwnerKind::InstanceCtor { class_idx } => {
            let cidx = *class_idx;
            if let (Some(inst), Some(cls)) = (abc.instances.get(cidx), abc.classes.get(cidx)) {
                let mut ctx = build_class_lift_context_from_sem(&sem, abc, cidx, inst, cls);
                let cls_name = sem.structure.class_layouts[cidx].class_name.clone();
                ctx.is_ctor = true;
                return lift_method_with_context(
                    abc,
                    method_idx,
                    Ident::synthetic(cls_name),
                    MethodKind::Constructor,
                    Visibility::Public,
                    None,
                    false,
                    TraitAttr::empty(),
                    Vec::new(),
                    &ctx,
                );
            }
        }
        MethodOwnerKind::ClassCinit { class_idx } => {
            let cidx = *class_idx;
            if let (Some(inst), Some(cls)) = (abc.instances.get(cidx), abc.classes.get(cidx)) {
                let mut ctx = build_class_lift_context_from_sem(&sem, abc, cidx, inst, cls);
                ctx.is_static = true;
                return lift_method_with_context(
                    abc,
                    method_idx,
                    Ident::synthetic("cinit"),
                    MethodKind::Normal,
                    Visibility::Default,
                    None,
                    true,
                    TraitAttr::empty(),
                    Vec::new(),
                    &ctx,
                );
            }
        }
        MethodOwnerKind::InstanceTrait {
            class_idx,
            trait_idx,
            method_kind,
            ..
        } => {
            let cidx = *class_idx;
            if let (Some(inst), Some(cls)) = (abc.instances.get(cidx), abc.classes.get(cidx)) {
                if let Some(tr) = inst.traits.get(*trait_idx) {
                    let ctx = build_class_lift_context_from_sem(&sem, abc, cidx, inst, cls);
                    let layout = &sem.structure.class_layouts[cidx];
                    let (_, mname, ns_idx) = extract_qname_parts(abc, tr.name);
                    let (vis, anchor) = classify_member_visibility(
                        abc,
                        ns_idx,
                        &mname,
                        layout.is_interface,
                        &ctx,
                        &layout.class_name,
                    );
                    let metadata = extract_trait_metadata(abc, tr);
                    return lift_method_with_context(
                        abc,
                        method_idx,
                        Ident::synthetic(mname),
                        *method_kind,
                        vis,
                        anchor,
                        false,
                        tr.attr,
                        metadata,
                        &ctx,
                    );
                }
            }
        }
        MethodOwnerKind::ClassTrait {
            class_idx,
            trait_idx,
            method_kind,
            ..
        } => {
            let cidx = *class_idx;
            if let (Some(inst), Some(cls)) = (abc.instances.get(cidx), abc.classes.get(cidx)) {
                if let Some(tr) = cls.traits.get(*trait_idx) {
                    let mut ctx = build_class_lift_context_from_sem(&sem, abc, cidx, inst, cls);
                    ctx.is_static = true;
                    let layout = &sem.structure.class_layouts[cidx];
                    let (_, mname, ns_idx) = extract_qname_parts(abc, tr.name);
                    let (vis, anchor) = classify_member_visibility(
                        abc,
                        ns_idx,
                        &mname,
                        layout.is_interface,
                        &ctx,
                        &layout.class_name,
                    );
                    let metadata = extract_trait_metadata(abc, tr);
                    return lift_method_with_context(
                        abc,
                        method_idx,
                        Ident::synthetic(mname),
                        *method_kind,
                        vis,
                        anchor,
                        true,
                        tr.attr,
                        metadata,
                        &ctx,
                    );
                }
            }
        }
        MethodOwnerKind::ScriptInit { .. }
        | MethodOwnerKind::ScriptTrait { .. }
        | MethodOwnerKind::Standalone => {}
    }

    // Fallback: standalone / script / closure method
    let m = abc
        .methods
        .get(method_idx as usize)
        .ok_or(AbcError::EntityIndexOutOfBounds {
            entity: "methods",
            index: method_idx,
            len: abc.methods.len() as u32,
        })?;
    let name = abc
        .cpool
        .get_string(m.name)
        .ok()
        .flatten()
        .filter(|s| !s.is_empty())
        .cloned()
        .unwrap_or_else(|| AbcString::from_utf8(&format!("method_{method_idx}")));
    let ctx = LiftClassContext::default();
    lift_method_with_context(
        abc,
        method_idx,
        Ident::synthetic(name),
        MethodKind::Normal,
        Visibility::Public,
        None,
        false,
        TraitAttr::empty(),
        Vec::new(),
        &ctx,
    )
}

/// Internal helper used by `stack.rs` when recursively lifting inline closures (`newfunction`).
pub(crate) fn lift_method_body_stmts(
    abc: &AbcFileSnapshot,
    method_idx: u32,
    method: &MethodInfo,
    body: &MethodBodySlot,
    ctx: &LiftClassContext,
) -> Vec<Stmt> {
    let raw_code = body.code_bytes(&abc.backing_bytes);
    let Ok(instrs) = decode_instructions(raw_code) else {
        return Vec::new();
    };
    let cfg = build_cfg(instrs, raw_code.len() as u32, &body.exceptions);
    let analysis = CfgAnalysis::analyze(&cfg, &body.exceptions);
    let ir = lift_method_blocks(abc, method_idx, method, body, &cfg, &analysis, ctx);
    let is_void = multiname_to_typeref(abc, method.return_type).is_void();
    let (stmts, _) = structure_method(abc, body, &cfg, &analysis, &ir, is_void);
    stmts
}

// ============================================================================
// Internal Class / Trait / Visibility Lifting Helpers
// ============================================================================

fn build_class_lift_context(
    abc: &AbcFileSnapshot,
    class_idx: usize,
    inst: &crate::types::InstanceInfo,
    cls: &crate::types::ClassInfo,
) -> LiftClassContext {
    let sem = abc.semantic_index();
    build_class_lift_context_from_sem(&sem, abc, class_idx, inst, cls)
}

fn build_class_lift_context_from_sem(
    sem: &crate::index::AbcSemanticIndex,
    _abc: &AbcFileSnapshot,
    class_idx: usize,
    inst: &crate::types::InstanceInfo,
    _cls: &crate::types::ClassInfo,
) -> LiftClassContext {
    if let Some(layout) = sem.structure.class_layouts.get(class_idx) {
        return LiftClassContext {
            class_idx: Some(class_idx),
            pkg_uri: layout.pkg_uri.as_str().to_owned(),
            primary_private_ns: layout.primary_private_ns,
            protected_ns: inst.protected_ns,
            static_protected_ns: layout.static_protected_ns,
            is_static: false,
            is_ctor: false,
            is_script_init: false,
            colliding_member_names: Arc::clone(&layout.colliding_member_names),
            instance_member_names: Arc::clone(&layout.instance_member_names),
            class_member_names: Arc::clone(&layout.class_member_names),
            script_member_names: Arc::new(FxHashSet::default()),
            inst_slot_names: Arc::clone(&layout.inst_slot_names),
            cls_slot_names: Arc::clone(&layout.cls_slot_names),
            script_slot_names: Arc::new(FxHashMap::default()),
            outer_scopes: Vec::new(),
            visited_methods: FxHashSet::default(),
        };
    }
    LiftClassContext::default()
}

fn lift_class_or_interface_decl(
    abc: &AbcFileSnapshot,
    class_idx: usize,
    inst: &crate::types::InstanceInfo,
    cls: &crate::types::ClassInfo,
    metadata: Vec<MetadataTag>,
) -> Result<(TopLevelDecl, usize), AbcError> {
    let (_, cls_name, ns_idx) = extract_qname_parts(abc, inst.name);
    let is_iface = inst.flags.contains(InstanceFlags::CLASS_INTERFACE);
    let base_ctx = build_class_lift_context(abc, class_idx, inst, cls);
    let (cls_vis, cls_anchor) = classify_class_visibility(abc, ns_idx);

    let mut members: Vec<ClassMember> = Vec::new();
    let mut total_raw = 0usize;

    // 1. Static fields / constants / namespaces / methods from `ClassInfo.traits`
    let mut static_ctx = base_ctx.clone();
    static_ctx.is_static = true;
    for tr in &cls.traits {
        let (member, rc) = lift_trait_member(abc, tr, true, is_iface, &static_ctx, &cls_name)?;
        total_raw += rc;
        if let Some(m) = member {
            members.push(m);
        }
    }

    // 2. Static initializer `ClassInfo.cinit` (fold simple field inits or emit `static { ... }`)
    if !is_iface {
        if let Some((_, cinit_body)) = abc.body_for_method(cls.cinit) {
            if let Some(cinit_method) = abc.methods.get(cls.cinit as usize) {
                let raw_code = cinit_body.code_bytes(&abc.backing_bytes);
                let instrs = decode_instructions(raw_code)?;
                let cfg = build_cfg(instrs, raw_code.len() as u32, &cinit_body.exceptions);
                let analysis = CfgAnalysis::analyze(&cfg, &cinit_body.exceptions);
                let ir = lift_method_blocks(
                    abc,
                    cls.cinit,
                    cinit_method,
                    cinit_body,
                    &cfg,
                    &analysis,
                    &static_ctx,
                );
                let (mut cinit_stmts, rc) =
                    structure_method(abc, cinit_body, &cfg, &analysis, &ir, true);
                total_raw += rc;

                // Fold strictly leading `staticField = expr;` into uninitialized static `FieldDecl.init`
                // without reordering statements that follow non-trivial `cinit` side effects!
                let mut remaining = Vec::new();
                for st in cinit_stmts.drain(..) {
                    let folded = remaining.is_empty() && try_fold_static_field_init(&st, &mut members);
                    if !folded {
                        remaining.push(st);
                    }
                }
                if !remaining.is_empty() {
                    members.push(ClassMember::StaticInit(remaining));
                }
            }
        }
    }

    // 3. Instance fields / constants / namespaces
    let mut inst_methods = Vec::new();
    for tr in &inst.traits {
        let is_field = matches!(tr.data, TraitData::Slot { .. } | TraitData::Const { .. });
        let (member, rc) = lift_trait_member(abc, tr, false, is_iface, &base_ctx, &cls_name)?;
        total_raw += rc;
        if let Some(m) = member {
            if is_field {
                members.push(m);
            } else {
                inst_methods.push(m);
            }
        }
    }

    // 4. Instance constructor (`iinit`) for concrete classes
    if !is_iface {
        let mut ctor_ctx = base_ctx.clone();
        ctor_ctx.is_ctor = true;
        let (mut ctor_decl, rc) = lift_method_with_context(
            abc,
            inst.iinit,
            Ident::synthetic(cls_name.clone()),
            MethodKind::Constructor,
            Visibility::Public,
            None,
            false,
            TraitAttr::empty(),
            Vec::new(),
            &ctor_ctx,
        )?;
        total_raw += rc;
        // Fold redundant leading compile-time literal assignments to own instance `const` fields
        // (matching `mxmlc` pattern where `TraitConst` has `vkind` AND `iinit` repeats `initproperty`)
        if let Some(ref mut ctor_stmts) = ctor_decl.body {
            let mut remaining = Vec::with_capacity(ctor_stmts.len());
            let mut prefix_open = true;
            for st in ctor_stmts.drain(..) {
                if prefix_open && try_fold_inst_const_literal_init(&st, &mut members) {
                    continue;
                }
                prefix_open = false;
                remaining.push(st);
            }
            *ctor_stmts = remaining;
        }
        // Always keeping the explicit constructor guarantees bijective visibility of `iinit`!
        members.push(ClassMember::Method(ctor_decl));
    }

    // 5. Instance methods / getters / setters
    members.extend(inst_methods);

    let interfaces: Vec<TypeRef> = inst
        .interfaces
        .iter()
        .map(|&idx| multiname_to_typeref(abc, idx))
        .collect();

    if is_iface {
        Ok((
            TopLevelDecl::Interface(InterfaceDecl {
                metadata,
                visibility: cls_vis,
                ns_anchor: cls_anchor,
                name: Ident::synthetic(cls_name),
                extends: interfaces,
                members,
                span: Default::default(),
            }),
            total_raw,
        ))
    } else {
        let super_name = if inst.super_name == 0 {
            None
        } else {
            let st = multiname_to_typeref(abc, inst.super_name);
            if st.simple_name() == Some("Object") {
                None
            } else {
                Some(st)
            }
        };
        Ok((
            TopLevelDecl::Class(ClassDecl {
                metadata,
                visibility: cls_vis,
                ns_anchor: cls_anchor,
                is_final: inst.flags.contains(InstanceFlags::CLASS_FINAL),
                is_dynamic: !inst.flags.contains(InstanceFlags::CLASS_SEALED),
                name: Ident::synthetic(cls_name),
                super_name,
                interfaces,
                members,
                span: Default::default(),
            }),
            total_raw,
        ))
    }
}

fn try_fold_static_field_init(st: &Stmt, members: &mut [ClassMember]) -> bool {
    let Stmt::Expr(Expr::Assign {
        op: crate::ast::AssignOp::Assign,
        target,
        value,
    }) = st
    else {
        return false;
    };
    let (field_name, target_ns) = match target.as_ref() {
        Expr::Lexical(PropName::Ident {
            ns: crate::ast::PropQualifier::None,
            is_attr: false,
            name,
        }) => (&name.raw, None),
        Expr::Lexical(PropName::Ident {
            ns: crate::ast::PropQualifier::NsId(ns_id),
            is_attr: false,
            name,
        }) => (&name.raw, Some(*ns_id)),
        Expr::Member {
            object,
            prop:
                PropName::Ident {
                    ns: crate::ast::PropQualifier::None,
                    is_attr: false,
                    name,
                },
        } if matches!(object.as_ref(), Expr::This) => (&name.raw, None),
        Expr::Member {
            object,
            prop:
                PropName::Ident {
                    ns: crate::ast::PropQualifier::NsId(ns_id),
                    is_attr: false,
                    name,
                },
        } if matches!(object.as_ref(), Expr::This) => (&name.raw, Some(*ns_id)),
        _ => return false,
    };

    for m in members.iter_mut() {
        if let ClassMember::Field(f) = m {
            if f.is_static
                && &f.name.raw == field_name
                && (target_ns.is_none() || f.ns_anchor == target_ns)
            {
                if f.init.is_none() {
                    f.init = Some((**value).clone());
                    return true;
                }
                if f.init.as_ref() == Some(value.as_ref()) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_compile_time_const_expr(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Int(_)
            | Expr::Uint(_)
            | Expr::Double(_)
            | Expr::String(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::Nan
            | Expr::NamespaceRef(_)
    )
}

fn try_fold_inst_const_literal_init(st: &Stmt, members: &mut [ClassMember]) -> bool {
    let Stmt::Expr(Expr::Assign {
        op: crate::ast::AssignOp::Assign,
        target,
        value,
    }) = st
    else {
        return false;
    };
    if !is_compile_time_const_expr(value) {
        return false;
    }
    let (field_name, target_ns) = match target.as_ref() {
        Expr::Member {
            object,
            prop:
                PropName::Ident {
                    ns: crate::ast::PropQualifier::None,
                    is_attr: false,
                    name,
                },
        } if matches!(object.as_ref(), Expr::This) => (&name.raw, None),
        Expr::Member {
            object,
            prop:
                PropName::Ident {
                    ns: crate::ast::PropQualifier::NsId(ns_id),
                    is_attr: false,
                    name,
                },
        } if matches!(object.as_ref(), Expr::This) => (&name.raw, Some(*ns_id)),
        _ => return false,
    };
    for m in members.iter_mut() {
        if let ClassMember::Field(f) = m {
            if !f.is_static
                && f.is_const
                && &f.name.raw == field_name
                && (target_ns.is_none() || f.ns_anchor == target_ns)
            {
                if f.init.is_none() {
                    f.init = Some((**value).clone());
                    return true;
                }
                if f.init.as_ref() == Some(value.as_ref()) {
                    return true;
                }
            }
        }
    }
    false
}

fn try_fold_script_var_init(st: &Stmt, items: &mut [TopLevelDecl]) -> bool {
    let Stmt::Expr(Expr::Assign {
        op: crate::ast::AssignOp::Assign,
        target,
        value,
    }) = st
    else {
        return false;
    };
    let field_name = match target.as_ref() {
        Expr::Lexical(PropName::Ident {
            ns: crate::ast::PropQualifier::None,
            is_attr: false,
            name,
        }) => &name.raw,
        Expr::Member {
            object,
            prop:
                PropName::Ident {
                    ns: crate::ast::PropQualifier::None,
                    is_attr: false,
                    name,
                },
        } if matches!(object.as_ref(), Expr::This) => &name.raw,
        _ => return false,
    };
    for decl in items.iter_mut() {
        if let TopLevelDecl::Var(f) = decl {
            if &f.name.raw == field_name {
                if f.init.is_none() {
                    f.init = Some((**value).clone());
                    return true;
                }
                if f.init.as_ref() == Some(value.as_ref()) {
                    return true;
                }
            }
        }
    }
    false
}

fn lift_trait_member(
    abc: &AbcFileSnapshot,
    tr: &TraitInfo,
    is_static: bool,
    is_iface: bool,
    ctx: &LiftClassContext,
    cls_name: &AbcString,
) -> Result<(Option<ClassMember>, usize), AbcError> {
    let (_, mname, ns_idx) = extract_qname_parts(abc, tr.name);
    let (vis, anchor) = classify_member_visibility(abc, ns_idx, &mname, is_iface, ctx, cls_name);
    let metadata = extract_trait_metadata(abc, tr);

    match &tr.data {
        TraitData::Slot {
            type_name,
            vindex,
            vkind,
            ..
        }
        | TraitData::Const {
            type_name,
            vindex,
            vkind,
            ..
        } => {
            let is_const = matches!(tr.data, TraitData::Const { .. });
            let ty = multiname_to_typeref(abc, *type_name);
            let init = vkind.map(|k| const_literal_to_expr(&pool_const_to_literal(abc, *vindex, k)));
            Ok((
                Some(ClassMember::Field(FieldDecl {
                    metadata,
                    visibility: vis,
                    ns_anchor: anchor,
                    is_static,
                    is_const,
                    name: Ident::synthetic(mname),
                    ty,
                    init,
                    span: Default::default(),
                })),
                0,
            ))
        }
        TraitData::Method { method, .. }
        | TraitData::Getter { method, .. }
        | TraitData::Setter { method, .. }
        | TraitData::Function {
            function: method, ..
        } => {
            let kind = match tr.data {
                TraitData::Getter { .. } => MethodKind::Getter,
                TraitData::Setter { .. } => MethodKind::Setter,
                _ => MethodKind::Normal,
            };
            let (mdecl, rc) = lift_method_with_context(
                abc,
                *method,
                Ident::synthetic(mname),
                kind,
                vis,
                anchor,
                is_static,
                tr.attr,
                metadata,
                ctx,
            )?;
            Ok((Some(ClassMember::Method(mdecl)), rc))
        }
        TraitData::Class { .. } => Ok((None, 0)),
    }
}

#[allow(clippy::too_many_arguments)]
fn lift_method_with_context(
    abc: &AbcFileSnapshot,
    method_idx: u32,
    name: Ident,
    kind: MethodKind,
    visibility: Visibility,
    ns_anchor: Option<u32>,
    is_static: bool,
    attr: TraitAttr,
    metadata: Vec<MetadataTag>,
    ctx: &LiftClassContext,
) -> Result<(MethodDecl, usize), AbcError> {
    let m = abc
        .methods
        .get(method_idx as usize)
        .ok_or(AbcError::EntityIndexOutOfBounds {
            entity: "methods",
            index: method_idx,
            len: abc.methods.len() as u32,
        })?;
    let (params, rest_param) = build_method_params(abc, m);
    let return_type = if kind == MethodKind::Constructor {
        TypeRef::Void
    } else {
        multiname_to_typeref(abc, m.return_type)
    };
    let is_native = m.flags.contains(MethodFlags::NATIVE);

    let (body, raw_count) = if is_native {
        (None, 0)
    } else if let Some((_, slot)) = abc.body_for_method(method_idx) {
        let raw_code = slot.code_bytes(&abc.backing_bytes);
        let instrs = decode_instructions(raw_code)?;
        let cfg = build_cfg(instrs, raw_code.len() as u32, &slot.exceptions);
        let analysis = CfgAnalysis::analyze(&cfg, &slot.exceptions);
        let ir = lift_method_blocks(abc, method_idx, m, slot, &cfg, &analysis, ctx);
        let is_void = return_type.is_void();
        let (stmts, rc) = structure_method(abc, slot, &cfg, &analysis, &ir, is_void);
        (Some(stmts), rc)
    } else {
        (None, 0)
    };

    Ok((
        MethodDecl {
            metadata,
            visibility,
            ns_anchor,
            is_static,
            is_final: attr.contains(TraitAttr::FINAL),
            is_override: attr.contains(TraitAttr::OVERRIDE),
            is_native,
            kind,
            name,
            params,
            rest_param,
            return_type,
            body,
            span: Default::default(),
        },
        raw_count,
    ))
}

fn classify_class_visibility(abc: &AbcFileSnapshot, ns_idx: u32) -> (Visibility, Option<u32>) {
    let Some(ns) = abc.cpool.get_namespace(ns_idx).ok().flatten() else {
        return (Visibility::Public, None);
    };
    match ns.kind {
        NamespaceKind::PackageNamespace => (Visibility::Public, None),
        NamespaceKind::PackageInternalNs => (Visibility::Internal, None),
        NamespaceKind::PrivateNs => (Visibility::Private, Some(ns_idx)),
        NamespaceKind::ProtectedNamespace | NamespaceKind::StaticProtectedNs => {
            (Visibility::Protected, Some(ns_idx))
        }
        NamespaceKind::Namespace | NamespaceKind::ExplicitNamespace => {
            (Visibility::Default, Some(ns_idx))
        }
    }
}

fn classify_top_level_visibility(
    abc: &AbcFileSnapshot,
    ns_idx: u32,
    name: &AbcString,
    ctx: &LiftClassContext,
) -> (Visibility, Option<u32>) {
    let is_colliding = ctx.colliding_member_names.contains(name);
    let Some(ns) = abc.cpool.get_namespace(ns_idx).ok().flatten() else {
        return (Visibility::Public, None);
    };
    match ns.kind {
        NamespaceKind::PackageNamespace => (
            Visibility::Public,
            if is_colliding { Some(ns_idx) } else { None },
        ),
        NamespaceKind::PackageInternalNs => (
            Visibility::Internal,
            if is_colliding { Some(ns_idx) } else { None },
        ),
        NamespaceKind::PrivateNs => (Visibility::Private, Some(ns_idx)),
        NamespaceKind::ProtectedNamespace | NamespaceKind::StaticProtectedNs => {
            (Visibility::Protected, Some(ns_idx))
        }
        NamespaceKind::Namespace | NamespaceKind::ExplicitNamespace => {
            (Visibility::Default, Some(ns_idx))
        }
    }
}

fn classify_member_visibility(
    abc: &AbcFileSnapshot,
    ns_idx: u32,
    name: &AbcString,
    is_iface: bool,
    ctx: &LiftClassContext,
    cls_name: &AbcString,
) -> (Visibility, Option<u32>) {
    let is_colliding = ctx.colliding_member_names.contains(name);
    let Some(ns) = abc.cpool.get_namespace(ns_idx).ok().flatten() else {
        return if is_iface {
            (Visibility::Default, None)
        } else {
            (Visibility::Public, None)
        };
    };
    let uri = abc
        .cpool
        .get_string(ns.name)
        .ok()
        .flatten()
        .map(|s| s.as_str())
        .unwrap_or("");

    if is_iface {
        // Standard interface method namespace is `Namespace("pkg:IFoo")` or `Namespace("IFoo")` or `PackageNamespace("")`
        let expected_iface_uri = if ctx.pkg_uri.is_empty() {
            cls_name.as_str().to_owned()
        } else {
            format!("{}:{}", ctx.pkg_uri, cls_name.as_str())
        };
        if !is_colliding
            && ((ns.kind == NamespaceKind::Namespace && uri == expected_iface_uri)
                || (ns.kind == NamespaceKind::PackageNamespace && uri.is_empty()))
        {
            return (Visibility::Default, None);
        }
    }

    match ns.kind {
        NamespaceKind::PackageNamespace => {
            let needs_anchor = is_colliding || !uri.is_empty();
            (
                Visibility::Public,
                if needs_anchor { Some(ns_idx) } else { None },
            )
        }
        NamespaceKind::PrivateNs => {
            let needs_anchor = is_colliding || ctx.primary_private_ns != Some(ns_idx);
            (
                Visibility::Private,
                if needs_anchor { Some(ns_idx) } else { None },
            )
        }
        NamespaceKind::ProtectedNamespace => {
            let needs_anchor = is_colliding || ctx.protected_ns != Some(ns_idx);
            (
                Visibility::Protected,
                if needs_anchor { Some(ns_idx) } else { None },
            )
        }
        NamespaceKind::StaticProtectedNs => {
            let needs_anchor = is_colliding || ctx.static_protected_ns != Some(ns_idx);
            (
                Visibility::Protected,
                if needs_anchor { Some(ns_idx) } else { None },
            )
        }
        NamespaceKind::PackageInternalNs => {
            let needs_anchor = is_colliding || uri != ctx.pkg_uri;
            (
                Visibility::Internal,
                if needs_anchor { Some(ns_idx) } else { None },
            )
        }
        NamespaceKind::Namespace | NamespaceKind::ExplicitNamespace => {
            (Visibility::Default, Some(ns_idx))
        }
    }
}

fn find_class_metadata(abc: &AbcFileSnapshot, target_class_idx: usize) -> Vec<MetadataTag> {
    let sem = abc.semantic_index();
    if let Some((sidx, tidx)) = sem
        .structure
        .class_layouts
        .get(target_class_idx)
        .and_then(|cl| cl.script_metadata_loc)
    {
        if let Some(tr) = abc.scripts.get(sidx).and_then(|sc| sc.traits.get(tidx)) {
            return extract_trait_metadata(abc, tr);
        }
    }
    Vec::new()
}

fn extract_trait_metadata(abc: &AbcFileSnapshot, tr: &TraitInfo) -> Vec<MetadataTag> {
    let Some(ref md_indices) = tr.metadata else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(md_indices.len());
    for &md_idx in md_indices {
        let Some(md) = abc.metadata.get(md_idx as usize) else {
            continue;
        };
        let name = abc
            .cpool
            .get_string(md.name)
            .ok()
            .flatten()
            .cloned()
            .unwrap_or_else(|| AbcString::from_utf8("Metadata"));
        let items = md
            .items
            .iter()
            .map(|it| {
                let key = if it.key == 0 {
                    None
                } else {
                    abc.cpool
                        .get_string(it.key)
                        .ok()
                        .flatten()
                        .cloned()
                        .map(Ident::synthetic)
                };
                let value = abc
                    .cpool
                    .get_string(it.value)
                    .ok()
                    .flatten()
                    .cloned()
                    .unwrap_or_else(|| AbcString::from_utf8(""));
                MetadataArg { key, value }
            })
            .collect();
        out.push(MetadataTag {
            name: Ident::synthetic(name),
            items,
            span: Default::default(),
        });
    }
    out
}

pub fn extract_qname_parts(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
) -> (AbcString, AbcString, u32) {
    let Some(mn) = abc.cpool.get_multiname(mn_idx).ok().flatten() else {
        return (
            AbcString::from_utf8(""),
            AbcString::from_utf8(&format!("mn_{mn_idx}")),
            0,
        );
    };
    match mn {
        MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
            let lname = abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .cloned()
                .unwrap_or_else(|| AbcString::from_utf8(""));
            let pkg = abc
                .cpool
                .get_namespace(*ns)
                .ok()
                .flatten()
                .and_then(|ns_info| abc.cpool.get_string(ns_info.name).ok().flatten().cloned())
                .unwrap_or_else(|| AbcString::from_utf8(""));
            (pkg, lname, *ns)
        }
        MultinameInfo::Multiname { name, .. } | MultinameInfo::MultinameA { name, .. } => {
            let lname = abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .cloned()
                .unwrap_or_else(|| AbcString::from_utf8(""));
            (AbcString::from_utf8(""), lname, 0)
        }
        _ => (
            AbcString::from_utf8(""),
            AbcString::from_utf8(&format!("mn_{mn_idx}")),
            0,
        ),
    }
}

/// Fast zero-decompile bytecode weight and structural metrics for an AVM2 class, interface, or script unit.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Avm2UnitMetrics {
    pub bytecode_bytes: u32,
    pub instruction_count: u32,
    pub method_count: u32,
    pub field_count: u32,
    pub super_class: Option<String>,
    pub interfaces: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Avm2OutlineMember {
    pub kind: &'static str,
    pub name: String,
    pub signature: String,
    pub is_static: bool,
    pub visibility: &'static str,
    pub ns_anchor: Option<u32>,
    pub bytecode_bytes: u32,
    pub instruction_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Avm2UnitOutline {
    pub unit_kind: &'static str,
    pub package: String,
    pub name: String,
    pub qname: String,
    pub metrics: Avm2UnitMetrics,
    pub members: Vec<Avm2OutlineMember>,
}

fn fast_body_stats(abc: &AbcFileSnapshot, method_idx: u32) -> (u32, u32) {
    let Some((_, body)) = abc.body_for_method(method_idx) else {
        return (0, 0);
    };
    let bytes = body.code_bytes(&abc.backing_bytes);
    let instr_cnt = decode_instructions(bytes)
        .map(|v| v.len() as u32)
        .unwrap_or(0);
    (bytes.len() as u32, instr_cnt)
}

fn format_multiname_qname(abc: &AbcFileSnapshot, mn_idx: u32) -> String {
    if mn_idx == 0 {
        return "*".to_owned();
    }
    let ty = multiname_to_typeref(abc, mn_idx);
    crate::printer::print_typeref_standalone(&ty)
}

fn namespace_visibility_label(abc: &AbcFileSnapshot, ns_idx: u32, is_iface: bool) -> &'static str {
    if is_iface {
        return "public";
    }
    match abc.cpool.get_namespace(ns_idx).ok().flatten().map(|n| n.kind) {
        Some(NamespaceKind::PackageNamespace) => "public",
        Some(NamespaceKind::PackageInternalNs) => "internal",
        Some(NamespaceKind::ProtectedNamespace | NamespaceKind::StaticProtectedNs) => "protected",
        Some(NamespaceKind::PrivateNs) => "private",
        _ => "custom",
    }
}

fn format_fast_method_sig(
    abc: &AbcFileSnapshot,
    name: &str,
    prefix: &str,
    minfo: &MethodInfo,
) -> String {
    let (params, rest) = build_method_params(abc, minfo);
    let mut out = String::new();
    if !prefix.is_empty() {
        out.push_str(prefix);
        out.push(' ');
    }
    out.push_str("function ");
    out.push_str(name);
    out.push('(');
    for (i, p) in params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(p.name.as_str());
        out.push(':');
        out.push_str(&crate::printer::print_typeref_standalone(&p.ty));
    }
    if let Some(rp) = rest {
        if !params.is_empty() {
            out.push_str(", ");
        }
        out.push_str("...");
        out.push_str(rp.as_str());
    }
    out.push_str("):");
    let ret_ty = multiname_to_typeref(abc, minfo.return_type);
    out.push_str(&crate::printer::print_typeref_standalone(&ret_ty));
    out
}

/// Computes exact bytecode size, instruction count, method/field counts, `super_class`, and
/// `interfaces` for `class_idx` without running CFG/AST decompilation.
pub fn compute_class_unit_metrics(abc: &AbcFileSnapshot, class_idx: usize) -> Avm2UnitMetrics {
    let Some(inst) = abc.instances.get(class_idx) else {
        return Avm2UnitMetrics::default();
    };
    let Some(cls) = abc.classes.get(class_idx) else {
        return Avm2UnitMetrics::default();
    };
    let is_iface = inst.flags.contains(InstanceFlags::CLASS_INTERFACE);
    let mut bytecode_bytes = 0u32;
    let mut instruction_count = 0u32;
    let mut method_count = 0u32;
    let mut field_count = 0u32;

    // Accumulate body sizes including nested `NewFunction` closures owned by class methods
    let sem = abc.semantic_index();
    let mut visited_methods = FxHashSet::default();
    let mut queue = std::collections::VecDeque::new();
    if !is_iface {
        queue.push_back(inst.iinit);
        method_count += 1; // constructor
    }
    queue.push_back(cls.cinit);

    for tr in inst.traits.iter().chain(cls.traits.iter()) {
        match tr.data {
            TraitData::Slot { .. } | TraitData::Const { .. } => {
                field_count += 1;
            }
            TraitData::Method { method, .. }
            | TraitData::Getter { method, .. }
            | TraitData::Setter { method, .. }
            | TraitData::Function { function: method, .. } => {
                method_count += 1;
                queue.push_back(method);
            }
            TraitData::Class { .. } => {}
        }
    }

    while let Some(midx) = queue.pop_front() {
        if !visited_methods.insert(midx) {
            continue;
        }
        let (b_len, i_cnt) = fast_body_stats(abc, midx);
        bytecode_bytes = bytecode_bytes.saturating_add(b_len);
        instruction_count = instruction_count.saturating_add(i_cnt);
        if let Some(&bidx) = sem.bodies.method_to_body.get(midx as usize) {
            if bidx != u32::MAX {
                if let Some(children) = sem.bodies.body_child_functions.get(bidx as usize) {
                    for &child_m in children {
                        queue.push_back(child_m);
                    }
                }
            }
        }
    }

    let super_class = if inst.super_name != 0 {
        let s = format_multiname_qname(abc, inst.super_name);
        (!s.is_empty() && s != "*").then_some(s)
    } else {
        None
    };
    let interfaces = inst
        .interfaces
        .iter()
        .map(|&mn| format_multiname_qname(abc, mn))
        .filter(|s| !s.is_empty() && s != "*")
        .collect();

    Avm2UnitMetrics {
        bytecode_bytes,
        instruction_count,
        method_count,
        field_count,
        super_class,
        interfaces,
    }
}

/// Computes exact bytecode size, instruction count, and top-level function/var counts for `script_idx`.
pub fn compute_script_unit_metrics(abc: &AbcFileSnapshot, script_idx: usize) -> Avm2UnitMetrics {
    let Some(sc) = abc.scripts.get(script_idx) else {
        return Avm2UnitMetrics::default();
    };
    let sem = abc.semantic_index();
    let mut visited_methods = FxHashSet::default();
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(sc.init);
    let mut method_count = 0u32;
    let mut field_count = 0u32;
    for tr in &sc.traits {
        match tr.data {
            TraitData::Slot { .. } | TraitData::Const { .. } => field_count += 1,
            TraitData::Method { method, .. }
            | TraitData::Getter { method, .. }
            | TraitData::Setter { method, .. }
            | TraitData::Function { function: method, .. } => {
                method_count += 1;
                queue.push_back(method);
            }
            TraitData::Class { .. } => {}
        }
    }
    let mut bytecode_bytes = 0u32;
    let mut instruction_count = 0u32;
    while let Some(midx) = queue.pop_front() {
        if !visited_methods.insert(midx) {
            continue;
        }
        let (b_len, i_cnt) = fast_body_stats(abc, midx);
        bytecode_bytes = bytecode_bytes.saturating_add(b_len);
        instruction_count = instruction_count.saturating_add(i_cnt);
        if let Some(&bidx) = sem.bodies.method_to_body.get(midx as usize) {
            if bidx != u32::MAX {
                if let Some(children) = sem.bodies.body_child_functions.get(bidx as usize) {
                    for &child_m in children {
                        queue.push_back(child_m);
                    }
                }
            }
        }
    }
    Avm2UnitMetrics {
        bytecode_bytes,
        instruction_count,
        method_count,
        field_count,
        super_class: None,
        interfaces: Vec::new(),
    }
}

/// Builds a structural outline of `class_idx` in $O(\text{traits})$ without running AST lifting.
pub fn inspect_class_outline_fast(
    abc: &AbcFileSnapshot,
    class_idx: usize,
) -> Option<Avm2UnitOutline> {
    let sem = abc.semantic_index();
    let layout = sem.structure.class_layouts.get(class_idx)?;
    let inst = abc.instances.get(class_idx)?;
    let cls = abc.classes.get(class_idx)?;
    let is_iface = layout.is_interface;
    let metrics = compute_class_unit_metrics(abc, class_idx);
    let mut members = Vec::with_capacity(inst.traits.len() + cls.traits.len() + 2);

    if !is_iface {
        let (b_len, i_cnt) = fast_body_stats(abc, inst.iinit);
        let sig = abc
            .methods
            .get(inst.iinit as usize)
            .map(|mi| format_fast_method_sig(abc, layout.class_name.as_str(), "public", mi))
            .unwrap_or_else(|| format!("public function {}()", layout.class_name.as_str()));
        members.push(Avm2OutlineMember {
            kind: "constructor",
            name: "constructor".to_owned(),
            signature: sig,
            is_static: false,
            visibility: "public",
            ns_anchor: None,
            bytecode_bytes: b_len,
            instruction_count: i_cnt,
        });
    }
    let (cb_len, ci_cnt) = fast_body_stats(abc, cls.cinit);
    if ci_cnt > 3 {
        members.push(Avm2OutlineMember {
            kind: "cinit",
            name: "cinit".to_owned(),
            signature: "static { ... }".to_owned(),
            is_static: true,
            visibility: "static",
            ns_anchor: None,
            bytecode_bytes: cb_len,
            instruction_count: ci_cnt,
        });
    }

    for (is_static, tr) in inst
        .traits
        .iter()
        .map(|t| (false, t))
        .chain(cls.traits.iter().map(|t| (true, t)))
    {
        let (_, lname, ns_idx) = extract_qname_parts(abc, tr.name);
        let vis = namespace_visibility_label(abc, ns_idx, is_iface);
        let needs_anchor = layout.colliding_member_names.contains(&lname);
        let ns_anchor = needs_anchor.then_some(ns_idx);
        let stat_kw = if is_static { " static" } else { "" };
        match tr.data {
            TraitData::Slot { type_name, .. } => {
                let ty_s = format_multiname_qname(abc, type_name);
                members.push(Avm2OutlineMember {
                    kind: "var",
                    name: lname.as_str().to_owned(),
                    signature: format!("{vis}{stat_kw} var {}:{ty_s}", lname.as_str()),
                    is_static,
                    visibility: vis,
                    ns_anchor,
                    bytecode_bytes: 0,
                    instruction_count: 0,
                });
            }
            TraitData::Const { type_name, .. } => {
                let ty_s = format_multiname_qname(abc, type_name);
                members.push(Avm2OutlineMember {
                    kind: "const",
                    name: lname.as_str().to_owned(),
                    signature: format!("{vis}{stat_kw} const {}:{ty_s}", lname.as_str()),
                    is_static,
                    visibility: vis,
                    ns_anchor,
                    bytecode_bytes: 0,
                    instruction_count: 0,
                });
            }
            TraitData::Method { method, .. } | TraitData::Function { function: method, .. } => {
                let (b_len, i_cnt) = fast_body_stats(abc, method);
                let prefix = format!("{vis}{stat_kw}");
                let sig = abc
                    .methods
                    .get(method as usize)
                    .map(|mi| format_fast_method_sig(abc, lname.as_str(), &prefix, mi))
                    .unwrap_or_else(|| format!("{prefix} function {}()", lname.as_str()));
                members.push(Avm2OutlineMember {
                    kind: "method",
                    name: lname.as_str().to_owned(),
                    signature: sig,
                    is_static,
                    visibility: vis,
                    ns_anchor,
                    bytecode_bytes: b_len,
                    instruction_count: i_cnt,
                });
            }
            TraitData::Getter { method, .. } => {
                let (b_len, i_cnt) = fast_body_stats(abc, method);
                let prefix = format!("{vis}{stat_kw}");
                let sig = abc
                    .methods
                    .get(method as usize)
                    .map(|mi| {
                        format_fast_method_sig(
                            abc,
                            &format!("get {}", lname.as_str()),
                            &prefix,
                            mi,
                        )
                    })
                    .unwrap_or_else(|| format!("{prefix} function get {}()", lname.as_str()));
                members.push(Avm2OutlineMember {
                    kind: "getter",
                    name: format!("get:{}", lname.as_str()),
                    signature: sig,
                    is_static,
                    visibility: vis,
                    ns_anchor,
                    bytecode_bytes: b_len,
                    instruction_count: i_cnt,
                });
            }
            TraitData::Setter { method, .. } => {
                let (b_len, i_cnt) = fast_body_stats(abc, method);
                let prefix = format!("{vis}{stat_kw}");
                let sig = abc
                    .methods
                    .get(method as usize)
                    .map(|mi| {
                        format_fast_method_sig(
                            abc,
                            &format!("set {}", lname.as_str()),
                            &prefix,
                            mi,
                        )
                    })
                    .unwrap_or_else(|| format!("{prefix} function set {}()", lname.as_str()));
                members.push(Avm2OutlineMember {
                    kind: "setter",
                    name: format!("set:{}", lname.as_str()),
                    signature: sig,
                    is_static,
                    visibility: vis,
                    ns_anchor,
                    bytecode_bytes: b_len,
                    instruction_count: i_cnt,
                });
            }
            TraitData::Class { .. } => {}
        }
    }

    Some(Avm2UnitOutline {
        unit_kind: if is_iface { "interface" } else { "class" },
        package: layout.pkg_uri.as_str().to_owned(),
        name: layout.class_name.as_str().to_owned(),
        qname: layout.qname.clone(),
        metrics,
        members,
    })
}

/// Builds a structural outline of `script_idx` in $O(\text{traits})$ without running AST lifting.
pub fn inspect_script_outline_fast(
    abc: &AbcFileSnapshot,
    script_idx: usize,
) -> Option<Avm2UnitOutline> {
    let sc = abc.scripts.get(script_idx)?;
    let metrics = compute_script_unit_metrics(abc, script_idx);
    let mut members = Vec::with_capacity(sc.traits.len() + 1);
    let (sb_len, si_cnt) = fast_body_stats(abc, sc.init);
    members.push(Avm2OutlineMember {
        kind: "sinit",
        name: "sinit".to_owned(),
        signature: format!("script#{} init()", script_idx),
        is_static: true,
        visibility: "internal",
        ns_anchor: None,
        bytecode_bytes: sb_len,
        instruction_count: si_cnt,
    });
    for tr in &sc.traits {
        let (pkg, lname, ns_idx) = extract_qname_parts(abc, tr.name);
        let vis = namespace_visibility_label(abc, ns_idx, false);
        let qn = if pkg.is_empty() {
            lname.as_str().to_owned()
        } else {
            format!("{}.{}", pkg.as_str(), lname.as_str())
        };
        match tr.data {
            TraitData::Slot { type_name, .. } => {
                let ty_s = format_multiname_qname(abc, type_name);
                members.push(Avm2OutlineMember {
                    kind: "var",
                    name: qn,
                    signature: format!("{vis} var {}:{ty_s}", lname.as_str()),
                    is_static: true,
                    visibility: vis,
                    ns_anchor: None,
                    bytecode_bytes: 0,
                    instruction_count: 0,
                });
            }
            TraitData::Const { type_name, .. } => {
                let ty_s = format_multiname_qname(abc, type_name);
                members.push(Avm2OutlineMember {
                    kind: "const",
                    name: qn,
                    signature: format!("{vis} const {}:{ty_s}", lname.as_str()),
                    is_static: true,
                    visibility: vis,
                    ns_anchor: None,
                    bytecode_bytes: 0,
                    instruction_count: 0,
                });
            }
            TraitData::Method { method, .. }
            | TraitData::Getter { method, .. }
            | TraitData::Setter { method, .. }
            | TraitData::Function { function: method, .. } => {
                let (b_len, i_cnt) = fast_body_stats(abc, method);
                let sig = abc
                    .methods
                    .get(method as usize)
                    .map(|mi| format_fast_method_sig(abc, lname.as_str(), vis, mi))
                    .unwrap_or_else(|| format!("{vis} function {}()", lname.as_str()));
                members.push(Avm2OutlineMember {
                    kind: "function",
                    name: qn,
                    signature: sig,
                    is_static: true,
                    visibility: vis,
                    ns_anchor: None,
                    bytecode_bytes: b_len,
                    instruction_count: i_cnt,
                });
            }
            TraitData::Class { class_idx, .. } => {
                members.push(Avm2OutlineMember {
                    kind: "class",
                    name: qn,
                    signature: format!("{vis} class {} (class#{class_idx})", lname.as_str()),
                    is_static: true,
                    visibility: vis,
                    ns_anchor: None,
                    bytecode_bytes: 0,
                    instruction_count: 0,
                });
            }
        }
    }
    let name = format!("__script_{}_{}", abc.abc_id.0, script_idx);
    Some(Avm2UnitOutline {
        unit_kind: "script",
        package: String::new(),
        name: name.clone(),
        qname: name,
        metrics,
        members,
    })
}
