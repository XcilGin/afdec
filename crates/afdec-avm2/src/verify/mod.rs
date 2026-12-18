//! `avmplus`-aligned AVM2 static dataflow & structural trait verifier (`afdec-avm2::verify`).
//!
//! Exports [`VerifierFrameState`], [`ScopeEntry`], [`VerifierType`], [`ResolvedClassId`],
//! [`ClassHierarchyProvider`], [`AbcClassHierarchy`], [`ComputedBodyLimits`], and entrypoints
//! [`verify_method_body`], [`verify_abc`], and [`verify_and_autofill_body`].

pub mod engine;
pub mod hierarchy;

pub use engine::ComputedBodyLimits;
pub use hierarchy::{
    resolve_multiname_candidates, resolve_multiname_to_class_id, resolve_type_multiname,
    AbcClassHierarchy, ClassHierarchyProvider, ResolvedClassId, ScopeEntry, VerifierFrameState,
    VerifierType,
};

use crate::lift::extract_qname_parts;
use crate::pool::NamespaceKind;
use crate::types::{
    AbcFileSnapshot, InstanceFlags, MethodBodySlot, MethodFlags, TraitAttr, TraitData, TraitInfo,
};
use crate::verify::engine::{run_verifier, LimitMode};
use afdec_core::{AfdecUri, Diagnostic, VerifyReport};
use rustc_hash::{FxHashMap, FxHashSet};
use std::time::Instant;

/// Verifies a single `MethodBodySlot` (by index into `abc.bodies`) against `hierarchy` using
/// strict header bounds (`max_stack`, `local_count`, `init_scope_depth`, `max_scope_depth`).
///
/// Returns `(diagnostics, Some(computed_limits))` if verification passed, or `(diagnostics, None)`
/// on error.
pub fn verify_method_body(
    abc: &AbcFileSnapshot,
    body_idx: usize,
    hierarchy: &dyn ClassHierarchyProvider,
    movie_alias: &str,
) -> (Vec<Diagnostic>, Option<ComputedBodyLimits>) {
    let Some(body) = abc.bodies.get(body_idx) else {
        let diag = Diagnostic::error(
            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
            AfdecUri::as3(movie_alias, format!("abc_{}", abc.abc_id.0), None),
            format!(
                "body_idx {body_idx} out of bounds (abc.bodies.len() = {})",
                abc.bodies.len()
            ),
        );
        return (vec![diag], None);
    };
    let sem = abc.semantic_index();
    run_verifier(abc, body, hierarchy, &sem, movie_alias, LimitMode::Strict, None)
}

/// Verifies structural `MethodInfo` / `TraitInfo` invariants (`slot_id` bounds, `ATTR_Override`
/// legality, `NEED_ARGUMENTS`/`NEED_REST` mutual exclusion) and all `MethodBodySlot`s in `abc`
/// against `hierarchy` (or `abc`'s cached [`AbcClassHierarchy`] when `hierarchy` is `None`).
pub fn verify_abc(
    abc: &AbcFileSnapshot,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> VerifyReport {
    let started = Instant::now();
    let sem = abc.semantic_index();
    let provider: &dyn ClassHierarchyProvider = match hierarchy {
        Some(h) => h,
        None => &*sem.structure.default_hierarchy,
    };

    let mut diagnostics = Vec::new();
    verify_abc_structure_and_traits(abc, provider, movie_alias, &mut diagnostics);

    for body in &abc.bodies {
        let (body_diags, _limits) =
            run_verifier(abc, body, provider, &sem, movie_alias, LimitMode::Strict, None);
        diagnostics.extend(body_diags);
    }

    let duration_ms = started.elapsed().as_millis() as u64;
    VerifyReport::from_diagnostics(abc.bodies.len() as u32, duration_ms, diagnostics)
}

/// Verifies a newly compiled or patched [`MethodBodySlot`] in autofill mode (unbounded header
/// limits during dataflow) and, when verification succeeds, backfills the derived minimal legal
/// `max_stack`, `local_count`, `init_scope_depth`, and `max_scope_depth` directly into `body`.
pub fn verify_and_autofill_body(
    abc: &AbcFileSnapshot,
    body: &mut MethodBodySlot,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> VerifyReport {
    verify_and_autofill_body_with_owner(abc, body, hierarchy, movie_alias, None)
}

pub(crate) fn verify_and_autofill_body_with_owner(
    abc: &AbcFileSnapshot,
    body: &mut MethodBodySlot,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
    owner_override: Option<crate::verify::engine::MethodOwner>,
) -> VerifyReport {
    let started = Instant::now();
    let sem = abc.semantic_index();
    let provider: &dyn ClassHierarchyProvider = match hierarchy {
        Some(h) => h,
        None => &*sem.structure.default_hierarchy,
    };

    let (diagnostics, limits) = run_verifier(
        abc,
        body,
        provider,
        &sem,
        movie_alias,
        LimitMode::Autofill,
        owner_override,
    );
    if let Some(computed) = limits {
        computed.apply_to(body);
    }
    let duration_ms = started.elapsed().as_millis() as u64;
    VerifyReport::from_diagnostics(1, duration_ms, diagnostics)
}

/// Validates `avmplus` load-time `MethodInfo` flags, `slot_id` bounds/uniqueness (`VerifyError #1107`),
/// and `TraitAttr::OVERRIDE` legality (`VerifyError #1053`).
fn verify_abc_structure_and_traits(
    abc: &AbcFileSnapshot,
    provider: &dyn ClassHierarchyProvider,
    movie_alias: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let abc_fallback_uri = || AfdecUri::as3(movie_alias, format!("abc_{}", abc.abc_id.0), None);

    // 1. MethodFlags: NEED_ARGUMENTS (0x01) and NEED_REST (0x04) are mutually exclusive in avmplus.
    for (midx, m) in abc.methods.iter().enumerate() {
        if m.flags.contains(MethodFlags::NEED_ARGUMENTS) && m.flags.contains(MethodFlags::NEED_REST)
        {
            diagnostics.push(
                Diagnostic::error(
                    "AVM2_ILLEGAL_METHOD_FLAGS",
                    abc_fallback_uri(),
                    format!(
                        "method #{midx} sets both NEED_ARGUMENTS and NEED_REST (VerifyError #1054)"
                    ),
                )
                .with_fix_hint("Clear NEED_ARGUMENTS when NEED_REST is active, or vice versa."),
            );
        }
    }

    // Build local class lookup `ResolvedClassId -> usize` for intra-ABC override verification.
    let mut local_classes: FxHashMap<ResolvedClassId, usize> = FxHashMap::default();
    for (cidx, inst) in abc.instances.iter().enumerate() {
        if let Some(cid) = resolve_multiname_to_class_id(abc, inst.name) {
            local_classes.insert(cid, cidx);
        }
    }

    // 2. Class & Instance trait tables
    for (inst, cls) in abc.instances.iter().zip(abc.classes.iter()) {
        let (ns_uri, cname, _) = extract_qname_parts(abc, inst.name);
        let qname = if ns_uri.is_empty() {
            cname.as_str().to_owned()
        } else {
            format!("{ns_uri}.{cname}")
        };
        let cls_uri = AfdecUri::as3(movie_alias, &qname, None);
        let is_interface = inst.flags.contains(InstanceFlags::CLASS_INTERFACE);

        verify_slot_id_table(abc, &inst.traits, &cls_uri, "instance", diagnostics);
        verify_slot_id_table(abc, &cls.traits, &cls_uri, "static", diagnostics);

        // Class inheritance legality: cannot extend a `final` class or an `interface` (VerifyError #1016/#1017),
        // and cannot implement a non-interface class.
        if !is_interface && inst.super_name != 0 {
            let sup_cands = resolve_multiname_candidates(abc, inst.super_name);
            let sup_id = sup_cands
                .iter()
                .find(|c| local_classes.contains_key(*c) || provider.has_class(c))
                .or_else(|| sup_cands.first());
            if let Some(sid) = sup_id {
                let local_flags = local_classes.get(sid).map(|&ci| abc.instances[ci].flags);
                let sup_is_final = local_flags
                    .is_some_and(|fl| fl.contains(InstanceFlags::CLASS_FINAL))
                    || provider.is_final_class(sid);
                let sup_is_iface = local_flags
                    .is_some_and(|fl| fl.contains(InstanceFlags::CLASS_INTERFACE))
                    || provider.is_interface(sid);
                if sup_is_final {
                    diagnostics.push(
                        Diagnostic::error(
                            "AVM2_CANNOT_EXTEND_FINAL",
                            cls_uri.clone(),
                            format!(
                                "class `{qname}` cannot extend final class `{sid}` (VerifyError #1016)"
                            ),
                        )
                        .with_fix_hint("Remove `final` from the superclass or change the superclass."),
                    );
                }
                if sup_is_iface {
                    diagnostics.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_INTERFACE",
                            cls_uri.clone(),
                            format!(
                                "class `{qname}` cannot extend interface `{sid}` (VerifyError #1017)"
                            ),
                        )
                        .with_fix_hint("Use `implements` instead of `extends` for interfaces."),
                    );
                }
            }
        }
        for &iface_mn in &inst.interfaces {
            let icands = resolve_multiname_candidates(abc, iface_mn);
            if let Some(iid) = icands
                .iter()
                .find(|c| local_classes.contains_key(*c) || provider.has_class(c))
            {
                let local_is_iface = local_classes.get(iid).is_some_and(|&ci| {
                    abc.instances[ci]
                        .flags
                        .contains(InstanceFlags::CLASS_INTERFACE)
                });
                if !local_is_iface && !provider.is_interface(iid) {
                    diagnostics.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_INTERFACE",
                            cls_uri.clone(),
                            format!(
                                "class `{qname}` cannot implement non-interface `{iid}` (VerifyError #1017)"
                            ),
                        )
                        .with_fix_hint("Implement an interface instead of a concrete class."),
                    );
                }
            }
        }

        // Static traits can NEVER carry TraitAttr::OVERRIDE (VerifyError #1053).
        for tr in &cls.traits {
            if tr.attr.contains(TraitAttr::OVERRIDE) {
                let (_, lname, _) = extract_qname_parts(abc, tr.name);
                diagnostics.push(
                    Diagnostic::error(
                        "AVM2_ILLEGAL_OVERRIDE",
                        AfdecUri::as3(movie_alias, &qname, Some(lname.as_str().to_owned())),
                        format!(
                            "static trait `{qname}#{lname}` cannot carry ATTR_Override (VerifyError #1053)"
                        ),
                    )
                    .with_fix_hint("Remove ATTR_Override from static traits."),
                );
            }
        }

        // Collect ancestor virtual method names when the full superclass chain up to Object is local.
        let class_id_opt = resolve_multiname_to_class_id(abc, inst.name);
        let (super_is_direct_object, known_full_ancestor_methods) = if is_interface {
            (false, None)
        } else {
            inspect_local_ancestor_methods(abc, &local_classes, provider, class_id_opt.as_ref())
        };

        for tr in &inst.traits {
            if !tr.attr.contains(TraitAttr::OVERRIDE) {
                continue;
            }
            let (_, lname, ns_idx) = extract_qname_parts(abc, tr.name);
            let member_uri = AfdecUri::as3(movie_alias, &qname, Some(lname.as_str().to_owned()));

            if is_interface {
                diagnostics.push(
                    Diagnostic::error(
                        "AVM2_ILLEGAL_OVERRIDE",
                        member_uri,
                        format!(
                            "interface `{qname}` trait `{lname}` cannot carry ATTR_Override (VerifyError #1053)"
                        ),
                    )
                    .with_fix_hint("Remove ATTR_Override from interface methods."),
                );
                continue;
            }

            // Only Method / Getter / Setter traits can override a base trait in avmplus.
            if !matches!(
                tr.data,
                TraitData::Method { .. } | TraitData::Getter { .. } | TraitData::Setter { .. }
            ) {
                diagnostics.push(
                    Diagnostic::error(
                        "AVM2_ILLEGAL_OVERRIDE",
                        member_uri,
                        format!(
                            "non-method trait `{qname}#{lname}` cannot carry ATTR_Override (VerifyError #1053)"
                        ),
                    )
                    .with_fix_hint("Remove ATTR_Override from slot/const/class/function traits."),
                );
                continue;
            }

            // PrivateNamespace traits are strictly class-private and can NEVER override a base method!
            let ns_kind = abc
                .cpool
                .get_namespace(ns_idx)
                .ok()
                .flatten()
                .map(|n| n.kind);
            if ns_kind == Some(NamespaceKind::PrivateNs) {
                diagnostics.push(
                    Diagnostic::error(
                        "AVM2_ILLEGAL_OVERRIDE",
                        member_uri,
                        format!(
                            "private-namespace trait `{qname}#{lname}` (ns#{ns_idx}) carries ATTR_Override (VerifyError #1053)"
                        ),
                    )
                    .with_fix_hint("Clear ATTR_Override when moving or renaming a method into a PrivateNamespace."),
                );
                continue;
            }

            if super_is_direct_object {
                diagnostics.push(
                    Diagnostic::error(
                        "AVM2_ILLEGAL_OVERRIDE",
                        member_uri,
                        format!(
                            "trait `{qname}#{lname}` carries ATTR_Override, but `{qname}` directly extends `Object` which defines no virtual traits (VerifyError #1053)"
                        ),
                    )
                    .with_fix_hint("Remove ATTR_Override or declare the appropriate superclass."),
                );
                continue;
            }

            if let Some(ref anc_names) = known_full_ancestor_methods {
                if !anc_names.contains(lname.as_str()) {
                    diagnostics.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OVERRIDE",
                            member_uri,
                            format!(
                                "trait `{qname}#{lname}` carries ATTR_Override, but no ancestor class defines `{lname}` (VerifyError #1053)"
                            ),
                        )
                        .with_fix_hint("Remove ATTR_Override if the method does not override a superclass method."),
                    );
                }
            }
        }
    }

    // 3. Script & MethodBody activation trait tables
    for (sidx, script) in abc.scripts.iter().enumerate() {
        let s_uri = AfdecUri::as3(movie_alias, format!("script_{sidx}"), None);
        verify_slot_id_table(abc, &script.traits, &s_uri, "script", diagnostics);
        for tr in &script.traits {
            if tr.attr.contains(TraitAttr::OVERRIDE) {
                let (_, lname, _) = extract_qname_parts(abc, tr.name);
                diagnostics.push(Diagnostic::error(
                    "AVM2_ILLEGAL_OVERRIDE",
                    s_uri.clone(),
                    format!(
                        "script #{sidx} trait `{lname}` cannot carry ATTR_Override (VerifyError #1053)"
                    ),
                ));
            }
        }
    }

    for body in &abc.bodies {
        if !body.traits.is_empty() {
            let b_uri = AfdecUri::as3(
                movie_alias,
                format!("abc_{}", abc.abc_id.0),
                Some(format!("method_{}", body.method_idx)),
            );
            verify_slot_id_table(abc, &body.traits, &b_uri, "activation", diagnostics);
        }
    }
}

fn verify_slot_id_table(
    abc: &AbcFileSnapshot,
    traits: &[TraitInfo],
    owner_uri: &AfdecUri,
    table_kind: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let total_slots = traits
        .iter()
        .filter(|tr| {
            matches!(
                tr.data,
                TraitData::Slot { .. }
                    | TraitData::Const { .. }
                    | TraitData::Class { .. }
                    | TraitData::Function { .. }
            )
        })
        .count() as u32;

    let mut seen_explicit = FxHashSet::default();
    for tr in traits {
        let explicit_sid = match tr.data {
            TraitData::Slot { slot_id, .. }
            | TraitData::Const { slot_id, .. }
            | TraitData::Class { slot_id, .. }
            | TraitData::Function { slot_id, .. }
                if slot_id > 0 =>
            {
                Some(slot_id)
            }
            _ => None,
        };
        if let Some(sid) = explicit_sid {
            let (_, lname, _) = extract_qname_parts(abc, tr.name);
            if sid > total_slots {
                diagnostics.push(
                    Diagnostic::error(
                        "AVM2_ILLEGAL_SLOT_ID",
                        owner_uri.clone(),
                        format!(
                            "{table_kind} trait `{lname}` has explicit slot_id={sid} exceeding total slot count {total_slots} (VerifyError #1107)"
                        ),
                    )
                    .with_fix_hint(format!(
                        "Assign slot_id in 1..={total_slots} (or 0 for automatic assignment)."
                    )),
                );
            } else if !seen_explicit.insert(sid) {
                diagnostics.push(
                    Diagnostic::error(
                        "AVM2_ILLEGAL_SLOT_ID",
                        owner_uri.clone(),
                        format!(
                            "{table_kind} trait `{lname}` duplicates explicit slot_id={sid} (VerifyError #1107)"
                        ),
                    )
                    .with_fix_hint("Ensure every explicit non-zero slot_id in a trait table is unique."),
                );
            }
        }
    }
}

fn inspect_local_ancestor_methods(
    abc: &AbcFileSnapshot,
    local_classes: &FxHashMap<ResolvedClassId, usize>,
    provider: &dyn ClassHierarchyProvider,
    class_id: Option<&ResolvedClassId>,
) -> (bool, Option<FxHashSet<String>>) {
    let Some(cid) = class_id else {
        return (false, None);
    };
    let Some(first_super) = provider.superclass_of(cid) else {
        return (false, None);
    };
    if first_super.is_object() {
        return (true, Some(FxHashSet::default()));
    }

    let mut methods = FxHashSet::default();
    let mut visited = FxHashSet::default();
    visited.insert(cid.clone());
    let mut cur = Some(first_super);
    let mut steps = 0usize;

    while let Some(anc) = cur {
        if steps >= 64 || !visited.insert(anc.clone()) {
            return (false, None);
        }
        steps += 1;
        if anc.is_object() {
            return (false, Some(methods));
        }
        let Some(&anc_cidx) = local_classes.get(&anc) else {
            // Superclass lives in an external SWF or Flash Player built-in runtime
            return (false, None);
        };
        for tr in &abc.instances[anc_cidx].traits {
            if matches!(
                tr.data,
                TraitData::Method { .. } | TraitData::Getter { .. } | TraitData::Setter { .. }
            ) {
                let (_, lname, _) = extract_qname_parts(abc, tr.name);
                methods.insert(lname.as_str().to_owned());
            }
        }
        cur = provider.superclass_of(&anc);
    }
    (false, None)
}

/// Result of statically inspecting an AS3 class for `SymbolClass`, `document_class`, or `entry_class` binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassBindingInspection {
    pub class_id: ResolvedClassId,
    pub is_interface: bool,
    pub ctor_min_args: usize,
    /// `true` if `flash.display::Sprite` appears anywhere in the class's ancestor chain.
    pub inherits_sprite: bool,
    /// `true` if `flash.display::DisplayObject` appears anywhere in the class's ancestor chain.
    pub inherits_display_object: bool,
    /// `true` if the superclass walk reached `Object` without hitting an unloaded external class.
    pub chain_complete_to_object: bool,
}

/// Resolves `qname` (e.g. `"app.MainStage"` or `"Main"`) across `abcs`, optional external `provider`,
/// and [`crate::builtins::BuiltinCatalog`], returning its interface flag, required constructor
/// argument count, and `Sprite` / `DisplayObject` inheritance facts.
pub fn inspect_class_binding(
    abcs: &[AbcFileSnapshot],
    qname: &str,
    provider: Option<&dyn ClassHierarchyProvider>,
) -> Option<ClassBindingInspection> {
    let trimmed = qname.trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized = trimmed.replace("::", ".");
    let (pkg, short) = match normalized.rfind('.') {
        Some(pos) => (&normalized[..pos], &normalized[pos + 1..]),
        None => ("", normalized.as_str()),
    };
    let target_id = ResolvedClassId::new(pkg, short);
    let builtins = crate::builtins::BuiltinCatalog::global();

    // Index all local classes across `abcs` (first definition wins, matching Flash ApplicationDomain)
    let mut local_map: FxHashMap<ResolvedClassId, (&AbcFileSnapshot, usize)> = FxHashMap::default();
    for abc in abcs {
        for (cidx, inst) in abc.instances.iter().enumerate() {
            let (ns_uri, cname, _) = extract_qname_parts(abc, inst.name);
            let cid = ResolvedClassId::new(ns_uri.as_str(), cname.as_str());
            local_map.entry(cid).or_insert((abc, cidx));
        }
    }

    let (is_interface, ctor_min_args) = if let Some(&(abc, cidx)) = local_map.get(&target_id) {
        let inst = &abc.instances[cidx];
        let iface = inst.flags.contains(InstanceFlags::CLASS_INTERFACE);
        let min_args = if iface {
            0
        } else {
            abc.methods.get(inst.iinit as usize).map_or(0, |m| {
                let opt_cnt = m.options.as_ref().map_or(0, Vec::len);
                m.param_types.len().saturating_sub(opt_cnt)
            })
        };
        (iface, min_args)
    } else if provider.is_some_and(|p| p.has_class(&target_id)) {
        let iface = provider.is_some_and(|p| p.is_interface(&target_id));
        let min_args = builtins
            .get_class(&target_id)
            .map_or(0, |b| b.ctor_min_args as usize);
        (iface, min_args)
    } else {
        let bdef = builtins.get_class(&target_id)?;
        (bdef.is_interface, bdef.ctor_min_args as usize)
    };

    if is_interface {
        return Some(ClassBindingInspection {
            class_id: target_id,
            is_interface: true,
            ctor_min_args: 0,
            inherits_sprite: false,
            inherits_display_object: false,
            chain_complete_to_object: true,
        });
    }

    let sprite_id = ResolvedClassId::new("flash.display", "Sprite");
    let disp_obj_id = ResolvedClassId::new("flash.display", "DisplayObject");
    let mut inherits_sprite = false;
    let mut inherits_display_object = false;
    let mut chain_complete_to_object = false;
    let mut visited: FxHashSet<ResolvedClassId> = FxHashSet::default();
    let mut cur = target_id.clone();

    while visited.len() < 64 && visited.insert(cur.clone()) {
        if cur == sprite_id {
            inherits_sprite = true;
            inherits_display_object = true;
        } else if cur == disp_obj_id {
            inherits_display_object = true;
        }
        if cur.is_object() {
            chain_complete_to_object = true;
            break;
        }

        if let Some(&(abc, cidx)) = local_map.get(&cur) {
            let inst = &abc.instances[cidx];
            if inst.super_name == 0 {
                chain_complete_to_object = true;
                break;
            }
            let cands = resolve_multiname_candidates(abc, inst.super_name);
            let next_opt = cands
                .iter()
                .find(|c| {
                    local_map.contains_key(*c)
                        || provider.is_some_and(|p| p.has_class(c))
                        || builtins.has_class(c)
                })
                .or_else(|| cands.first())
                .cloned();
            match next_opt {
                Some(next) => cur = next,
                None => break,
            }
        } else if let Some(next) = provider
            .and_then(|p| p.superclass_of(&cur))
            .or_else(|| builtins.get_class(&cur).and_then(|b| b.superclass.clone()))
        {
            cur = next;
        } else {
            // If `cur` itself is a known class with no superclass, it reached root `Object`.
            // Otherwise `cur` is an unloaded external SWF base class (open-world incomplete chain).
            if provider.is_some_and(|p| p.has_class(&cur)) || builtins.has_class(&cur) {
                chain_complete_to_object = true;
            }
            break;
        }
    }

    Some(ClassBindingInspection {
        class_id: target_id,
        is_interface,
        ctor_min_args,
        inherits_sprite,
        inherits_display_object,
        chain_complete_to_object,
    })
}
