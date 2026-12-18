//! AVM2 `RelocCode` Bytecode Generator for `Afdec-AS3` methods and closures.
//!
//! Guarantees zero `VerifyError` by construction:
//! - Default-initializes all hoisted local registers & activation slots in Block 0 prologue
//!   (eliminating `AVM2_UNINIT_LOCAL`);
//! - Tracks the exact compile-time `active_scopes` stack (`[this, (Activation), (with...)]`)
//!   and automatically emits full scope-stack restoration at EVERY `catch` and `finally` entry
//!   (eliminating `AVM2_CATCH_SCOPE_UNBALANCED` / Flash `#1030`);
//! - Unwinds `with` scopes (`popscope`) and inlines enclosing `finally` blocks on every `return`,
//!   `break`, and `continue`;
//! - Supports `raw_bytecode(...) { ... }` inline assembly with symbolic local variable binding,
//!   symbolic labels (`L_x:`, `@exit`), `.try` exception directives, and all ~160 `Avm2Op`s;
//! - Automatically runs `verify_and_autofill_body` on every compiled method and inner closure.

use crate::ast::{
    AssignOp, BinaryOp, ClosureExpr, Expr, ForInBinding, Ident, IntrinsicKind, MethodDecl,
    MethodKind, ObjectKey, ParamDecl, PropName, PropQualifier, RawAsmItem, RawBytecodeBlock,
    RawInstr, RawLocalRef, RawOperand, RawPoolRef, Stmt, TypeRef, UnaryOp,
};
use crate::compile::resolve::{
    check_mn_bound, check_ns_bound, extract_dotted_chain_root, intern_option_detail_typed,
    ClassCompileEnv, PropLookupMode,
};
use crate::compile::typecheck::MethodInitRole;
use crate::error::DialectError;
use crate::op::{Avm2Op, RelocCode, RelocException, RelocInstr, RelocLabel, RelocTarget};
use crate::pool::{AbcString, MultinameInfo, NamespaceInfo, NamespaceKind};
use crate::types::{
    AbcFileSnapshot, MethodBodySlot, MethodCodeStorage, MethodFlags, MethodInfo, TraitAttr,
    TraitData, TraitInfo,
};
use crate::verify::{
    engine::MethodOwner, verify_and_autofill_body_with_owner, ClassHierarchyProvider,
};
use afdec_core::SourceSpan;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SymLabel(u32);

#[derive(Debug, Clone)]
enum BuilderInstr {
    Op(Avm2Op),
    Branch { opcode: u8, target: SymLabel },
    LookupSwitch {
        default_target: SymLabel,
        case_targets: Vec<SymLabel>,
    },
}

#[derive(Debug, Clone)]
struct BuilderException {
    from: SymLabel,
    to: SymLabel,
    target: SymLabel,
    exc_type: u32,
    var_name: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveScope {
    ReceiverThis,
    Activation(u32),
    With(u32),
}

#[derive(Debug, Clone)]
struct LoopTargets {
    label: Option<AbcString>,
    break_label: SymLabel,
    continue_label: Option<SymLabel>,
    with_depth: usize,
    finally_depth: usize,
}

#[derive(Debug, Clone)]
enum UnwindTerminalAction {
    ReturnVoid,
    ReturnReg(u32),
    ReturnDefault,
    Jump(SymLabel),
}

#[derive(Debug, Clone)]
struct PendingFinallyExit {
    entry_label: SymLabel,
    saved_scopes: Vec<ActiveScope>,
    target_with_depth: usize,
    target_finally_depth: usize,
    action: UnwindTerminalAction,
}

#[derive(Debug, Clone)]
struct FinallyFrame {
    body: Vec<Stmt>,
    with_depth: usize,
    pending_exits: Vec<PendingFinallyExit>,
}

#[derive(Debug, Clone)]
enum VarStorage {
    LocalReg { reg: u32, ty: TypeRef },
    ActivationSlot { slot_id: u32, ty: TypeRef },
}

/// Output of compiling a single method body (verified & autofilled).
pub struct CompiledMethodOutput {
    pub method_info: MethodInfo,
    pub body_slot: MethodBodySlot,
}

/// Compiles a [`MethodDecl`] into a verified, autofilled [`MethodBodySlot`] and updated [`MethodInfo`],
/// appending any newly interned constants and inner closure methods directly onto `abc`.
#[allow(clippy::too_many_arguments)]
pub fn compile_method_decl(
    abc: &mut AbcFileSnapshot,
    method_idx: u32,
    decl: &MethodDecl,
    env: &ClassCompileEnv,
    init_scope_depth: u32,
    extra_ctor_init_stmts: &[Stmt],
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<CompiledMethodOutput, DialectError> {
    let body_stmts = decl.body.as_deref().unwrap_or(&[]);
    let is_ctor = decl.kind == MethodKind::Constructor;
    let is_void = is_ctor || decl.return_type.is_void();

    let (flags, method_info) = build_method_info(
        abc,
        decl.name.raw.clone(),
        &decl.params,
        decl.rest_param.as_ref(),
        &decl.return_type,
        body_stmts,
        decl.is_native,
        env,
        hierarchy,
    )?;

    let init_role = if is_ctor {
        MethodInitRole::InstanceCtor
    } else {
        MethodInitRole::None
    };
    let empty_outer = FxHashSet::default();
    compile_body_common(
        abc,
        method_idx,
        method_info,
        flags,
        &decl.params,
        decl.rest_param.as_ref(),
        &decl.return_type,
        body_stmts,
        extra_ctor_init_stmts,
        is_ctor,
        init_role,
        is_void,
        decl.is_static,
        false,
        env,
        init_scope_depth,
        &empty_outer,
        hierarchy,
        movie_alias,
    )
}

/// Compiles a static class initializer (`ClassInfo.cinit`) or script initializer (`ScriptInfo.init`).
#[allow(clippy::too_many_arguments)]
pub fn compile_init_stmts(
    abc: &mut AbcFileSnapshot,
    method_idx: u32,
    stmts: &[Stmt],
    env: &ClassCompileEnv,
    init_scope_depth: u32,
    is_static: bool,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<CompiledMethodOutput, DialectError> {
    let (flags, method_info) = build_method_info(
        abc,
        AbcString::from_utf8(""),
        &[],
        None,
        &TypeRef::Void,
        stmts,
        false,
        env,
        hierarchy,
    )?;

    let init_role = if is_static {
        MethodInitRole::ClassCinit
    } else {
        MethodInitRole::ScriptSinit
    };
    let empty_outer = FxHashSet::default();
    compile_body_common(
        abc,
        method_idx,
        method_info,
        flags,
        &[],
        None,
        &TypeRef::Void,
        stmts,
        &[],
        false,
        init_role,
        true,
        is_static,
        false,
        env,
        init_scope_depth,
        &empty_outer,
        hierarchy,
        movie_alias,
    )
}

/// Output of compiling a replacement basic-block fragment for [`crate::patch::avm2_replace_basic_block`].
///
/// Branch/exception targets may reference either internal fragment instruction indices (`Local`)
/// or external CFG block labels (`External`, e.g. `"@bb3"`, `"@next"`).
#[derive(Debug, Clone)]
pub(crate) enum FragmentTarget {
    Local(u32),
    External(String),
}

#[derive(Debug, Clone)]
pub(crate) enum FragmentInstr {
    Op(Avm2Op),
    Branch {
        opcode: u8,
        target: FragmentTarget,
    },
    LookupSwitch {
        default_target: FragmentTarget,
        case_targets: Vec<FragmentTarget>,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct FragmentException {
    pub from: FragmentTarget,
    pub to: FragmentTarget,
    pub target: FragmentTarget,
    pub exc_type: u32,
    pub var_name: u32,
}

/// Compiles either a `RawBytecodeBlock` (`Asm`) or `Vec<Stmt>` (`Statements`) into fragment
/// instructions + exceptions for surgical basic-block replacement.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_block_fragment(
    abc: &mut AbcFileSnapshot,
    env: &ClassCompileEnv,
    is_static: bool,
    is_void: bool,
    return_type: &TypeRef,
    init_scope_depth: u32,
    existing_local_count: u32,
    param_names: &[(AbcString, u32, TypeRef)],
    external_label_names: &[String],
    raw_block: Option<&RawBytecodeBlock>,
    stmts: Option<&[Stmt]>,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<(Vec<FragmentInstr>, Vec<FragmentException>), DialectError> {
    let mut cg = Codegen {
        abc,
        env: env.clone(),
        hierarchy,
        movie_alias,
        is_static,
        is_ctor: false,
        super_constructed: true,
        init_role: MethodInitRole::None,
        is_void,
        return_type: return_type.clone(),
        init_scope_depth,
        instrs: Vec::with_capacity(32),
        exceptions: Vec::new(),
        label_targets: Vec::new(),
        next_reg: existing_local_count.max(1),
        vars: FxHashMap::default(),
        outer_activation_vars: FxHashSet::default(),
        raw_reg_map: FxHashMap::default(),
        activation_reg: None,
        activation_traits: Vec::new(),
        active_scopes: vec![ActiveScope::ReceiverThis],
        loops: Vec::new(),
        finallies: Vec::new(),
        ret_tmp_reg: None,
        prologue_init_regs: Vec::new(),
        free_any_temps: Vec::new(),
        free_int_temps: Vec::new(),
        cached_max_act_slot_id: 0,
        active_local_consts: FxHashSet::default(),
    };

    for (name, reg, ty) in param_names {
        cg.vars.insert(
            name.clone(),
            VarStorage::LocalReg {
                reg: *reg,
                ty: ty.clone(),
            },
        );
        cg.raw_reg_map.insert(name.clone(), *reg);
    }

    let mut ext_sym_to_name: FxHashMap<SymLabel, String> = FxHashMap::default();
    let mut raw_labels: FxHashMap<String, SymLabel> = FxHashMap::default();
    for ext in external_label_names {
        let sym = cg.new_label();
        ext_sym_to_name.insert(sym, ext.clone());
        raw_labels.insert(ext.clone(), sym);
    }

    if let Some(rb) = raw_block {
        let l_exit = if let Some(&next_sym) = raw_labels.get("@next") {
            next_sym
        } else {
            let s = cg.new_label();
            raw_labels.insert("@exit".to_owned(), s);
            s
        };
        raw_labels.entry("@exit".to_owned()).or_insert(l_exit);

        for item in &rb.items {
            if let RawAsmItem::Label(lbl) = item {
                if !raw_labels.contains_key(lbl) {
                    let s = cg.new_label();
                    raw_labels.insert(lbl.clone(), s);
                }
            }
        }
        for item in &rb.items {
            match item {
                RawAsmItem::Label(lbl) => {
                    if let Some(&sym) = raw_labels.get(lbl) {
                        if !ext_sym_to_name.contains_key(&sym) {
                            cg.bind_label(sym);
                        }
                    }
                }
                RawAsmItem::TryDirective(dir) => {
                    let from = *raw_labels.get(&dir.from_label).ok_or_else(|| DialectError::Compile {
                        span: Some(rb.span),
                        message: format!("unknown label `{}` in `.try` directive", dir.from_label),
                    })?;
                    let to = *raw_labels.get(&dir.to_label).ok_or_else(|| DialectError::Compile {
                        span: Some(rb.span),
                        message: format!("unknown label `{}` in `.try` directive", dir.to_label),
                    })?;
                    let target = *raw_labels.get(&dir.target_label).ok_or_else(|| {
                        DialectError::Compile {
                            span: Some(rb.span),
                            message: format!("unknown label `{}` in `.try` directive", dir.target_label),
                        }
                    })?;
                    let exc_mn = cg.resolve_raw_multiname(&dir.exc_type, true, rb.span)?;
                    let var_mn = cg.resolve_raw_multiname(&dir.var_name, true, rb.span)?;
                    cg.exceptions.push(BuilderException {
                        from,
                        to,
                        target,
                        exc_type: exc_mn,
                        var_name: var_mn,
                    });
                }
                RawAsmItem::Instr(ins) => {
                    cg.emit_raw_instr(ins, &raw_labels, 0, 0)?;
                }
            }
        }
        if !ext_sym_to_name.contains_key(&l_exit) {
            cg.bind_label(l_exit);
        }
    } else if let Some(stmt_list) = stmts {
        let mut pre_decls: Vec<(AbcString, TypeRef)> = Vec::new();
        let mut raw_var_names: FxHashSet<AbcString> = FxHashSet::default();
        collect_method_vars(stmt_list, &mut pre_decls, &mut raw_var_names);
        for (vname, vty) in merge_pre_decl_types(pre_decls) {
            if !cg.vars.contains_key(&vname) {
                let reg = cg.alloc_temp_reg_untracked();
                cg.vars.insert(vname.clone(), VarStorage::LocalReg { reg, ty: vty.clone() });
                cg.raw_reg_map.insert(vname, reg);
                cg.emit_type_default(&vty)?;
                cg.emit_set_local(reg);
            }
        }
        let dynamic_temp_pos = cg.instrs.len();
        for st in stmt_list {
            cg.emit_stmt(st)?;
        }
        if !cg.prologue_init_regs.is_empty() {
            let mut init_ops: Vec<BuilderInstr> =
                Vec::with_capacity(cg.prologue_init_regs.len() * 3);
            for (reg, is_int) in cg.prologue_init_regs.clone() {
                if is_int {
                    init_ops.push(BuilderInstr::Op(Avm2Op::PushByte(0)));
                } else {
                    init_ops.push(BuilderInstr::Op(Avm2Op::PushUndefined));
                    init_ops.push(BuilderInstr::Op(Avm2Op::CoerceA));
                }
                init_ops.push(BuilderInstr::Op(make_set_local_op(reg)));
            }
            let shift = init_ops.len() as u32;
            for pos in cg.label_targets.iter_mut().flatten() {
                if *pos >= dynamic_temp_pos as u32 {
                    *pos += shift;
                }
            }
            cg.instrs
                .splice(dynamic_temp_pos..dynamic_temp_pos, init_ops);
        }
    }

    let resolve_target = |lbl: SymLabel| -> Result<FragmentTarget, DialectError> {
        if let Some(ext_name) = ext_sym_to_name.get(&lbl) {
            return Ok(FragmentTarget::External(ext_name.clone()));
        }
        let pos = cg
            .label_targets
            .get(lbl.0 as usize)
            .copied()
            .flatten()
            .ok_or_else(|| DialectError::Compile {
                span: None,
                message: format!("unbound internal label #{} in block replacement", lbl.0),
            })?;
        Ok(FragmentTarget::Local(pos))
    };

    let mut out_instrs = Vec::with_capacity(cg.instrs.len());
    for ins in &cg.instrs {
        match ins {
            BuilderInstr::Op(op) => out_instrs.push(FragmentInstr::Op(op.clone())),
            BuilderInstr::Branch { opcode, target } => out_instrs.push(FragmentInstr::Branch {
                opcode: *opcode,
                target: resolve_target(*target)?,
            }),
            BuilderInstr::LookupSwitch {
                default_target,
                case_targets,
            } => out_instrs.push(FragmentInstr::LookupSwitch {
                default_target: resolve_target(*default_target)?,
                case_targets: case_targets
                    .iter()
                    .map(|t| resolve_target(*t))
                    .collect::<Result<Vec<_>, _>>()?,
            }),
        }
    }

    let mut out_excs = Vec::with_capacity(cg.exceptions.len());
    for exc in &cg.exceptions {
        out_excs.push(FragmentException {
            from: resolve_target(exc.from)?,
            to: resolve_target(exc.to)?,
            target: resolve_target(exc.target)?,
            exc_type: exc.exc_type,
            var_name: exc.var_name,
        });
    }

    Ok((out_instrs, out_excs))
}

#[allow(clippy::too_many_arguments)]
fn build_method_info(
    abc: &mut AbcFileSnapshot,
    name: AbcString,
    params: &[ParamDecl],
    rest_param: Option<&Ident>,
    return_type: &TypeRef,
    body_stmts: &[Stmt],
    is_native: bool,
    env: &ClassCompileEnv,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
) -> Result<(MethodFlags, MethodInfo), DialectError> {
    let pool = abc.cpool_mut();
    let return_type_mn = env.intern_type_ref_with(pool, return_type, hierarchy)?;
    let mut param_types = Vec::with_capacity(params.len());
    let mut param_names = Vec::with_capacity(params.len());
    for p in params {
        param_types.push(env.intern_type_ref_with(pool, &p.ty, hierarchy)?);
        param_names.push(pool.intern_string(p.name.raw.clone())?);
    }

    // Collect trailing optional parameter defaults
    let first_opt = params.iter().position(|p| p.default_val.is_some());
    let options = if let Some(start) = first_opt {
        let mut opts = Vec::with_capacity(params.len() - start);
        for p in &params[start..] {
            if let Some(ref lit) = p.default_val {
                opts.push(intern_option_detail_typed(pool, lit, &p.ty)?);
            } else {
                opts.push(crate::types::OptionDetail::undefined_val());
            }
        }
        Some(opts)
    } else {
        None
    };

    let name_idx = if name.is_empty() {
        0
    } else {
        pool.intern_string(name)?
    };

    let mut flags = MethodFlags::empty();
    if is_native {
        flags.insert(MethodFlags::NATIVE);
    }
    if options.is_some() {
        flags.insert(MethodFlags::HAS_OPTIONAL);
    }
    if !params.is_empty() {
        flags.insert(MethodFlags::HAS_PARAM_NAMES);
    }
    if rest_param.is_some() {
        flags.insert(MethodFlags::NEED_REST);
    } else if stmts_use_arguments(body_stmts) {
        flags.insert(MethodFlags::NEED_ARGUMENTS);
    }
    if stmts_need_activation(body_stmts) {
        flags.insert(MethodFlags::NEED_ACTIVATION);
    }
    if stmts_use_dxns(body_stmts) {
        flags.insert(MethodFlags::SET_DXNS);
    }

    let info = MethodInfo {
        param_types,
        return_type: return_type_mn,
        name: name_idx,
        flags,
        options,
        param_names: if params.is_empty() {
            None
        } else {
            Some(param_names)
        },
    };
    Ok((flags, info))
}

#[allow(clippy::too_many_arguments)]
fn compile_body_common(
    abc: &mut AbcFileSnapshot,
    method_idx: u32,
    method_info: MethodInfo,
    flags: MethodFlags,
    params: &[ParamDecl],
    rest_param: Option<&Ident>,
    return_type: &TypeRef,
    body_stmts: &[Stmt],
    extra_ctor_init_stmts: &[Stmt],
    is_ctor: bool,
    init_role: MethodInitRole,
    is_void: bool,
    is_static: bool,
    is_closure: bool,
    env: &ClassCompileEnv,
    init_scope_depth: u32,
    outer_activation_vars: &FxHashSet<AbcString>,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<CompiledMethodOutput, DialectError> {
    // Temporarily ensure `abc.methods[method_idx]` reflects the new `MethodInfo` so verifier sees exact flags/params!
    if (method_idx as usize) < abc.methods.len() {
        abc.methods[method_idx as usize] = Arc::new(method_info.clone());
    } else {
        while abc.methods.len() < method_idx as usize {
            abc.methods.push(Arc::new(MethodInfo {
                param_types: Vec::new(),
                return_type: 0,
                name: 0,
                flags: MethodFlags::empty(),
                options: None,
                param_names: None,
            }));
        }
        abc.methods.push(Arc::new(method_info.clone()));
    }

    // Snapshot any existing activation traits on `method_idx` so partial `raw_bytecode` blocks
    // referencing `getscopeobject 1` + `getslot K` / `setslot K` retain 1-for-1 slot layout!
    let existing_act_traits: Vec<TraitInfo> = abc
        .body_for_method(method_idx)
        .map(|(_, b)| b.traits.clone())
        .unwrap_or_default();

    let has_closure = stmts_have_closure(body_stmts) || stmts_have_closure(extra_ctor_init_stmts);
    let raw_prologue_act = raw_expects_prologue_activation(body_stmts)
        || raw_expects_prologue_activation(extra_ctor_init_stmts);
    let needs_activation =
        flags.contains(MethodFlags::NEED_ACTIVATION) && (has_closure || raw_prologue_act);
    let mut cg = Codegen {
        abc,
        env: env.clone(),
        hierarchy,
        movie_alias,
        is_static,
        is_ctor,
        super_constructed: !is_ctor,
        init_role,
        is_void,
        return_type: return_type.clone(),
        init_scope_depth,
        instrs: Vec::with_capacity(64),
        exceptions: Vec::new(),
        label_targets: Vec::new(),
        next_reg: method_info.required_entry_locals(),
        vars: FxHashMap::default(),
        outer_activation_vars: outer_activation_vars.clone(),
        raw_reg_map: FxHashMap::default(),
        activation_reg: None,
        activation_traits: Vec::new(),
        active_scopes: Vec::new(),
        loops: Vec::new(),
        finallies: Vec::new(),
        ret_tmp_reg: None,
        prologue_init_regs: Vec::new(),
        free_any_temps: Vec::new(),
        free_int_temps: Vec::new(),
        cached_max_act_slot_id: 0,
        active_local_consts: FxHashSet::default(),
    };

    // 1. Pre-collect all declared variables (`var`/`const`, `catch`, `for-in`, `raw_bytecode` vars),
    //    widening any multi-declared variable name with distinct types (e.g. `catch (e:SecurityError)`
    //    and `catch (e:IOError)`) to `TypeRef::Any` (`*`) so shared storage never triggers `#1034`!
    let mut raw_pre_decls: Vec<(AbcString, TypeRef)> = Vec::new();
    let mut raw_var_names: FxHashSet<AbcString> = FxHashSet::default();
    collect_method_vars(extra_ctor_init_stmts, &mut raw_pre_decls, &mut raw_var_names);
    collect_method_vars(body_stmts, &mut raw_pre_decls, &mut raw_var_names);
    let pre_decls = merge_pre_decl_types(raw_pre_decls);

    // 2. Emit Block 0 method scope prologue (`getlocal_0; pushscope`)
    cg.emit_op(Avm2Op::GetLocal0);
    cg.emit_op(Avm2Op::PushScope);
    cg.active_scopes.push(ActiveScope::ReceiverThis);

    // 3. Set up parameter storage & optional `newactivation`
    if needs_activation {
        let act_reg = cg.alloc_temp_reg_untracked();
        cg.activation_reg = Some(act_reg);
        cg.emit_op(Avm2Op::NewActivation);
        cg.emit_op(Avm2Op::Dup);
        cg.emit_set_local(act_reg);
        cg.emit_op(Avm2Op::PushScope);
        cg.active_scopes.push(ActiveScope::Activation(act_reg));

        let act_var_name = AbcString::from_utf8("__activation");
        cg.raw_reg_map.insert(act_var_name.clone(), act_reg);
        cg.vars.insert(
            act_var_name,
            VarStorage::LocalReg {
                reg: act_reg,
                ty: TypeRef::simple("Object"),
            },
        );

        if raw_prologue_act && !existing_act_traits.is_empty() {
            // Preserve exact original activation slot indices & types so partial `raw_bytecode`
            // `getslot K` / `setslot K` instructions and outer high-level AS3 share slots 1-for-1!
            cg.activation_traits = existing_act_traits.clone();
            let mut next_auto_slot = 1u32;
            let mut max_sid = 0u32;
            for tr in &existing_act_traits {
                if let TraitData::Slot {
                    slot_id,
                    type_name,
                    ..
                }
                | TraitData::Const {
                    slot_id,
                    type_name,
                    ..
                } = tr.data
                {
                    let sid = if slot_id == 0 {
                        next_auto_slot
                    } else {
                        slot_id
                    };
                    next_auto_slot = sid.saturating_add(1);
                    max_sid = max_sid.max(sid);
                    let (_, lname, _) = crate::lift::extract_qname_parts(cg.abc, tr.name);
                    let ty = crate::lift::stack::multiname_to_typeref(cg.abc, type_name);
                    if !lname.is_empty() {
                        cg.vars.insert(
                            lname,
                            VarStorage::ActivationSlot {
                                slot_id: sid,
                                ty: ty.clone(),
                            },
                        );
                    }
                    cg.emit_get_local(act_reg);
                    cg.emit_type_default(&ty)?;
                    cg.emit_op(Avm2Op::SetSlot(sid));
                }
            }
            cg.cached_max_act_slot_id = max_sid.max(cg.activation_traits.len() as u32);

            for (i, p) in params.iter().enumerate() {
                let p_reg = 1 + i as u32;
                cg.raw_reg_map.insert(p.name.raw.clone(), p_reg);
                if let Some(VarStorage::ActivationSlot { slot_id, .. }) =
                    cg.vars.get(&p.name.raw).cloned()
                {
                    cg.emit_get_local(act_reg);
                    cg.emit_get_local(p_reg);
                    cg.emit_op(Avm2Op::SetSlot(slot_id));
                } else {
                    cg.vars.insert(
                        p.name.raw.clone(),
                        VarStorage::LocalReg {
                            reg: p_reg,
                            ty: p.ty.clone(),
                        },
                    );
                }
            }
            if let Some(rp) = rest_param {
                let r_reg = 1 + params.len() as u32;
                cg.raw_reg_map.insert(rp.raw.clone(), r_reg);
                if let Some(VarStorage::ActivationSlot { slot_id, .. }) =
                    cg.vars.get(&rp.raw).cloned()
                {
                    cg.emit_get_local(act_reg);
                    cg.emit_get_local(r_reg);
                    cg.emit_op(Avm2Op::SetSlot(slot_id));
                } else {
                    cg.vars.insert(
                        rp.raw.clone(),
                        VarStorage::LocalReg {
                            reg: r_reg,
                            ty: TypeRef::simple("Array"),
                        },
                    );
                }
            } else if flags.contains(MethodFlags::NEED_ARGUMENTS) {
                let a_reg = 1 + params.len() as u32;
                let name = AbcString::from_utf8("arguments");
                cg.vars.insert(
                    name.clone(),
                    VarStorage::LocalReg {
                        reg: a_reg,
                        ty: TypeRef::simple("Array"),
                    },
                );
                cg.raw_reg_map.insert(name, a_reg);
            }

            for (vname, vty) in pre_decls {
                if cg.vars.contains_key(&vname) {
                    continue;
                }
                if !has_closure || raw_var_names.contains(&vname) {
                    let r = cg.alloc_temp_reg_untracked();
                    cg.vars.insert(
                        vname.clone(),
                        VarStorage::LocalReg {
                            reg: r,
                            ty: vty.clone(),
                        },
                    );
                    cg.raw_reg_map.insert(vname, r);
                    cg.emit_default_init_local(r, &vty)?;
                } else {
                    let slot_id = cg.alloc_activation_slot(&vname, &vty)?;
                    cg.vars.insert(
                        vname,
                        VarStorage::ActivationSlot {
                            slot_id,
                            ty: vty.clone(),
                        },
                    );
                    cg.emit_get_local(act_reg);
                    cg.emit_type_default(&vty)?;
                    cg.emit_op(Avm2Op::SetSlot(slot_id));
                }
            }
        } else {
            // Standard closure activation layout
            for (i, p) in params.iter().enumerate() {
                let p_reg = 1 + i as u32;
                let slot_id = cg.alloc_activation_slot(&p.name.raw, &p.ty)?;
                cg.vars.insert(
                    p.name.raw.clone(),
                    VarStorage::ActivationSlot {
                        slot_id,
                        ty: p.ty.clone(),
                    },
                );
                // Also keep param register mapped if referenced directly in `raw_bytecode`
                cg.raw_reg_map.insert(p.name.raw.clone(), p_reg);
                cg.emit_get_local(act_reg);
                cg.emit_get_local(p_reg);
                cg.emit_op(Avm2Op::SetSlot(slot_id));
            }
            if let Some(rp) = rest_param {
                let r_reg = 1 + params.len() as u32;
                let slot_id = cg.alloc_activation_slot(&rp.raw, &TypeRef::simple("Array"))?;
                cg.vars.insert(
                    rp.raw.clone(),
                    VarStorage::ActivationSlot {
                        slot_id,
                        ty: TypeRef::simple("Array"),
                    },
                );
                cg.raw_reg_map.insert(rp.raw.clone(), r_reg);
                cg.emit_get_local(act_reg);
                cg.emit_get_local(r_reg);
                cg.emit_op(Avm2Op::SetSlot(slot_id));
            } else if flags.contains(MethodFlags::NEED_ARGUMENTS) {
                let a_reg = 1 + params.len() as u32;
                let name = AbcString::from_utf8("arguments");
                cg.vars.insert(
                    name.clone(),
                    VarStorage::LocalReg {
                        reg: a_reg,
                        ty: TypeRef::simple("Array"),
                    },
                );
                cg.raw_reg_map.insert(name, a_reg);
            }

            // Register all declared local variables into activation slots & default-initialize them
            for (vname, vty) in pre_decls {
                if cg.vars.contains_key(&vname) {
                    continue;
                }
                if raw_var_names.contains(&vname) {
                    // Keep variables touched by `raw_bytecode` in fast local regs so `getlocal name` works directly
                    let r = cg.alloc_temp_reg_untracked();
                    cg.vars.insert(
                        vname.clone(),
                        VarStorage::LocalReg {
                            reg: r,
                            ty: vty.clone(),
                        },
                    );
                    cg.raw_reg_map.insert(vname, r);
                    cg.emit_default_init_local(r, &vty)?;
                } else {
                    let slot_id = cg.alloc_activation_slot(&vname, &vty)?;
                    cg.vars.insert(
                        vname,
                        VarStorage::ActivationSlot {
                            slot_id,
                            ty: vty.clone(),
                        },
                    );
                    cg.emit_get_local(act_reg);
                    cg.emit_type_default(&vty)?;
                    cg.emit_op(Avm2Op::SetSlot(slot_id));
                }
            }
        }

        // Ensure any raw `getslot K` / `setslot K` inside `raw_bytecode` has a valid slot trait
        if raw_prologue_act {
            let max_raw_slot = max_raw_slot_referenced(body_stmts)
                .max(max_raw_slot_referenced(extra_ctor_init_stmts));
            while cg.max_activation_slot_id() < max_raw_slot {
                let next_id = cg.max_activation_slot_id() + 1;
                let pad_name = AbcString::from_utf8(&format!("__raw_slot_{next_id}"));
                let _ = cg.alloc_activation_slot(&pad_name, &TypeRef::Any)?;
            }
        }
    } else {
        // Fast local-register allocation (no activation object)
        for (i, p) in params.iter().enumerate() {
            let p_reg = 1 + i as u32;
            cg.vars.insert(
                p.name.raw.clone(),
                VarStorage::LocalReg {
                    reg: p_reg,
                    ty: p.ty.clone(),
                },
            );
            cg.raw_reg_map.insert(p.name.raw.clone(), p_reg);
        }
        if let Some(rp) = rest_param {
            let r_reg = 1 + params.len() as u32;
            cg.vars.insert(
                rp.raw.clone(),
                VarStorage::LocalReg {
                    reg: r_reg,
                    ty: TypeRef::simple("Array"),
                },
            );
            cg.raw_reg_map.insert(rp.raw.clone(), r_reg);
        } else if flags.contains(MethodFlags::NEED_ARGUMENTS) {
            let a_reg = 1 + params.len() as u32;
            let name = AbcString::from_utf8("arguments");
            cg.vars.insert(
                name.clone(),
                VarStorage::LocalReg {
                    reg: a_reg,
                    ty: TypeRef::simple("Array"),
                },
            );
            cg.raw_reg_map.insert(name, a_reg);
        }

        // Allocate & default-initialize EVERY hoisted local register in Block 0 prologue!
        for (vname, vty) in pre_decls {
            if cg.vars.contains_key(&vname) {
                continue;
            }
            let r = cg.alloc_temp_reg_untracked();
            cg.vars.insert(
                vname.clone(),
                VarStorage::LocalReg {
                    reg: r,
                    ty: vty.clone(),
                },
            );
            cg.raw_reg_map.insert(vname, r);
            cg.emit_default_init_local(r, &vty)?;
        }
    }

    // Reserve prologue insertion slot for any compiler temps allocated dynamically during codegen
    let dynamic_temp_init_pos = cg.instrs.len();

    // 4. Constructor implicit `super()` & extra field initializers
    for st in extra_ctor_init_stmts {
        cg.emit_stmt(st)?;
    }
    if is_ctor && !stmts_contain_super_call(body_stmts) {
        cg.emit_op(Avm2Op::GetLocal0);
        cg.emit_op(Avm2Op::ConstructSuper(0));
        cg.super_constructed = true;
    }

    // 5. Emit method body statements
    for st in body_stmts {
        cg.emit_stmt(st)?;
    }

    // 6. Emit safe fallthrough epilogue (prevents `AVM2_FALL_OFF_END` and any branch/label
    //    bound at `cg.instrs.len()` after an inner `return`/`throw` from landing at `code_len`!)
    let end_pos = cg.instrs.len() as u32;
    let has_label_at_end = cg.label_targets.contains(&Some(end_pos));
    let ends_with_term = !has_label_at_end
        && matches!(
            cg.instrs.last(),
            Some(BuilderInstr::Op(
                Avm2Op::ReturnVoid | Avm2Op::ReturnValue | Avm2Op::Throw
            ))
        );
    if !ends_with_term {
        if is_void {
            cg.emit_op(Avm2Op::ReturnVoid);
        } else {
            let ret_ty = cg.return_type.clone();
            cg.emit_type_default(&ret_ty)?;
            cg.emit_op(Avm2Op::ReturnValue);
        }
    }

    // 7. Splice default-initializations for any dynamically allocated temp locals at Block 0 prologue
    if !cg.prologue_init_regs.is_empty() {
        let mut init_ops: Vec<BuilderInstr> = Vec::with_capacity(cg.prologue_init_regs.len() * 3);
        for (reg, is_int) in cg.prologue_init_regs.clone() {
            if is_int {
                init_ops.push(BuilderInstr::Op(Avm2Op::PushByte(0)));
            } else {
                init_ops.push(BuilderInstr::Op(Avm2Op::PushUndefined));
                init_ops.push(BuilderInstr::Op(Avm2Op::CoerceA));
            }
            init_ops.push(BuilderInstr::Op(make_set_local_op(reg)));
        }
        let shift = init_ops.len() as u32;
        for pos in cg.label_targets.iter_mut().flatten() {
            if *pos >= dynamic_temp_init_pos as u32 {
                *pos += shift;
            }
        }
        cg.instrs
            .splice(dynamic_temp_init_pos..dynamic_temp_init_pos, init_ops);
    }

    // 8. Finalize into `RelocCode` and encode exact wire bytes + `ExceptionInfo` offsets
    let activation_traits = std::mem::take(&mut cg.activation_traits);
    let reloc = cg.finish_reloc()?;
    let (code_bytes, exceptions) = reloc.encode()?;

    let mut body_slot = MethodBodySlot {
        method_idx,
        max_stack: 0,
        local_count: 0,
        init_scope_depth,
        max_scope_depth: init_scope_depth,
        code: MethodCodeStorage::Compiled(Arc::from(code_bytes)),
        exceptions,
        traits: activation_traits,
        dirty: true,
    };

    // 9. Mandatory `avmplus` static dataflow verification & exact limit autofill!
    let explicit_owner = if is_closure {
        Some(MethodOwner::Closure)
    } else if matches!(init_role, MethodInitRole::ScriptSinit) {
        Some(MethodOwner::Script)
    } else if let Some(cidx) = env.class_idx {
        abc.semantic_index()
            .structure
            .class_layouts
            .get(cidx)
            .map(|layout| {
                let cid = layout.class_id.clone();
                if is_ctor {
                    MethodOwner::InstanceCtor(cid)
                } else if is_static {
                    MethodOwner::ClassStatic(cid)
                } else {
                    MethodOwner::InstanceMember(cid)
                }
            })
    } else {
        Some(MethodOwner::Script)
    };
    let report = verify_and_autofill_body_with_owner(
        abc,
        &mut body_slot,
        hierarchy,
        movie_alias,
        explicit_owner,
    );
    if !report.ok {
        return Err(DialectError::VerificationFailed { report });
    }

    Ok(CompiledMethodOutput {
        method_info,
        body_slot,
    })
}

struct Codegen<'a> {
    abc: &'a mut AbcFileSnapshot,
    env: ClassCompileEnv,
    hierarchy: Option<&'a dyn ClassHierarchyProvider>,
    movie_alias: &'a str,
    is_static: bool,
    is_ctor: bool,
    super_constructed: bool,
    init_role: MethodInitRole,
    is_void: bool,
    return_type: TypeRef,
    init_scope_depth: u32,
    instrs: Vec<BuilderInstr>,
    exceptions: Vec<BuilderException>,
    label_targets: Vec<Option<u32>>,
    next_reg: u32,
    vars: FxHashMap<AbcString, VarStorage>,
    outer_activation_vars: FxHashSet<AbcString>,
    raw_reg_map: FxHashMap<AbcString, u32>,
    activation_reg: Option<u32>,
    activation_traits: Vec<TraitInfo>,
    active_scopes: Vec<ActiveScope>,
    loops: Vec<LoopTargets>,
    finallies: Vec<FinallyFrame>,
    ret_tmp_reg: Option<u32>,
    /// Dynamically allocated temp registers `(reg, is_int)` spliced into Block 0 prologue.
    prologue_init_regs: Vec<(u32, bool)>,
    /// Reusable temporary `*`-typed registers (`VerifierType::Any`).
    free_any_temps: Vec<u32>,
    /// Reusable temporary `int`-typed registers (`VerifierType::Int`, exclusively for `hasnext2` index).
    free_int_temps: Vec<u32>,
    /// Running $O(1)$ maximum activation `slot_id` assigned so far.
    cached_max_act_slot_id: u32,
    /// Local `const` variable names whose declaration initializer has already been emitted.
    active_local_consts: FxHashSet<AbcString>,
}

impl<'a> Codegen<'a> {
    fn new_label(&mut self) -> SymLabel {
        let id = SymLabel(self.label_targets.len() as u32);
        self.label_targets.push(None);
        id
    }

    fn bind_label(&mut self, lbl: SymLabel) {
        self.label_targets[lbl.0 as usize] = Some(self.instrs.len() as u32);
    }

    fn emit_op(&mut self, op: Avm2Op) {
        self.instrs.push(BuilderInstr::Op(op));
    }

    fn emit_branch(&mut self, opcode: u8, target: SymLabel) {
        self.instrs.push(BuilderInstr::Branch { opcode, target });
    }

    fn emit_jump(&mut self, target: SymLabel) {
        self.emit_branch(0x10, target);
    }

    fn emit_if_true(&mut self, target: SymLabel) {
        self.emit_branch(0x11, target);
    }

    fn emit_if_false(&mut self, target: SymLabel) {
        self.emit_branch(0x12, target);
    }

    fn emit_get_local(&mut self, reg: u32) {
        self.emit_op(make_get_local_op(reg));
    }

    fn emit_set_local(&mut self, reg: u32) {
        self.emit_op(make_set_local_op(reg));
    }

    fn alloc_temp_reg_untracked(&mut self) -> u32 {
        let r = self.next_reg;
        self.next_reg += 1;
        r
    }

    fn alloc_temp_reg(&mut self, is_int: bool) -> u32 {
        let r = self.next_reg;
        self.next_reg += 1;
        self.prologue_init_regs.push((r, is_int));
        r
    }

    #[inline]
    fn acquire_temp_reg(&mut self, is_int: bool) -> u32 {
        let pool = if is_int {
            &mut self.free_int_temps
        } else {
            &mut self.free_any_temps
        };
        pool.pop().unwrap_or_else(|| self.alloc_temp_reg(is_int))
    }

    #[inline]
    fn release_temp_reg(&mut self, reg: u32, is_int: bool) {
        if is_int {
            self.free_int_temps.push(reg);
        } else {
            self.free_any_temps.push(reg);
        }
    }

    #[inline]
    fn release_opt_temp(&mut self, opt_reg: Option<u32>) {
        if let Some(r) = opt_reg {
            self.free_any_temps.push(r);
        }
    }

    #[inline]
    fn max_activation_slot_id(&self) -> u32 {
        self.cached_max_act_slot_id
            .max(self.activation_traits.len() as u32)
    }

    fn alloc_activation_slot(&mut self, name: &AbcString, ty: &TypeRef) -> Result<u32, DialectError> {
        let slot_id = self.max_activation_slot_id() + 1;
        self.cached_max_act_slot_id = slot_id;
        let pool = self.abc.cpool_mut();
        let uri_idx = pool.intern_string("")?;
        let ns_idx = pool.intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: uri_idx,
        })?;
        let name_idx = pool.intern_string(name.clone())?;
        let qname = pool.intern_multiname(MultinameInfo::QName {
            ns: ns_idx,
            name: name_idx,
        })?;
        let type_name = self.env.intern_type_ref_with(pool, ty, self.hierarchy)?;
        self.activation_traits.push(TraitInfo {
            name: qname,
            attr: TraitAttr::empty(),
            data: TraitData::Slot {
                slot_id,
                type_name,
                vindex: 0,
                vkind: None,
            },
            metadata: None,
        });
        Ok(slot_id)
    }

    fn emit_push_int(&mut self, val: i32) -> Result<(), DialectError> {
        if (-128..=127).contains(&val) {
            self.emit_op(Avm2Op::PushByte(val as i8));
        } else if (-16384..=16383).contains(&val) {
            self.emit_op(Avm2Op::PushShort(val));
        } else {
            let idx = self.abc.cpool_mut().intern_int(val)?;
            self.emit_op(Avm2Op::PushInt(idx));
        }
        Ok(())
    }

    fn emit_type_default(&mut self, ty: &TypeRef) -> Result<(), DialectError> {
        match ty.simple_name() {
            Some("int") => self.emit_op(Avm2Op::PushByte(0)),
            Some("uint") => {
                self.emit_op(Avm2Op::PushByte(0));
                self.emit_op(Avm2Op::ConvertU);
            }
            Some("Number") => self.emit_op(Avm2Op::PushNan),
            Some("Boolean") => self.emit_op(Avm2Op::PushFalse),
            Some("String") => {
                self.emit_op(Avm2Op::PushNull);
                self.emit_op(Avm2Op::CoerceS);
            }
            Some("Object") => {
                self.emit_op(Avm2Op::PushNull);
                self.emit_op(Avm2Op::CoerceO);
            }
            _ if ty.is_any() || ty.is_void() => {
                self.emit_op(Avm2Op::PushUndefined);
                self.emit_op(Avm2Op::CoerceA);
            }
            _ => {
                let mn = self
                    .env
                    .intern_type_ref_with(self.abc.cpool_mut(), ty, self.hierarchy)?;
                self.emit_op(Avm2Op::PushNull);
                if mn != 0 {
                    self.emit_op(Avm2Op::Coerce(mn));
                }
            }
        }
        Ok(())
    }

    fn emit_default_init_local(&mut self, reg: u32, ty: &TypeRef) -> Result<(), DialectError> {
        self.emit_type_default(ty)?;
        self.emit_set_local(reg);
        Ok(())
    }

    fn emit_coerce_for_type(&mut self, ty: &TypeRef) -> Result<(), DialectError> {
        match ty.simple_name() {
            Some("int") => self.emit_op(Avm2Op::ConvertI),
            Some("uint") => self.emit_op(Avm2Op::ConvertU),
            Some("Number") => self.emit_op(Avm2Op::ConvertD),
            Some("Boolean") => self.emit_op(Avm2Op::ConvertB),
            Some("String") => self.emit_op(Avm2Op::CoerceS),
            Some("Object") => self.emit_op(Avm2Op::CoerceO),
            _ if ty.is_any() || ty.is_void() => self.emit_op(Avm2Op::CoerceA),
            _ => {
                let mn = self
                    .env
                    .intern_type_ref_with(self.abc.cpool_mut(), ty, self.hierarchy)?;
                if mn != 0 {
                    self.emit_op(Avm2Op::Coerce(mn));
                } else {
                    self.emit_op(Avm2Op::CoerceA);
                }
            }
        }
        Ok(())
    }

    /// Restores the exact enclosing scope stack at `catch` / `finally` handler entry!
    /// (Matches `avmplus` ExceptionInfo.target Iron Law where VM resets `scope_stack = []`.)
    fn emit_restore_active_scopes(&mut self) {
        let scopes = self.active_scopes.clone();
        for sc in scopes {
            match sc {
                ActiveScope::ReceiverThis => {
                    self.emit_op(Avm2Op::GetLocal0);
                    self.emit_op(Avm2Op::PushScope);
                }
                ActiveScope::Activation(act_reg) => {
                    self.emit_get_local(act_reg);
                    self.emit_op(Avm2Op::PushScope);
                }
                ActiveScope::With(with_reg) => {
                    self.emit_get_local(with_reg);
                    self.emit_op(Avm2Op::PushWith);
                }
            }
        }
    }

    fn current_with_depth(&self) -> usize {
        self.active_scopes
            .iter()
            .filter(|s| matches!(s, ActiveScope::With(_)))
            .count()
    }

    /// Unwinds `with` scopes and inlines active `finally` bodies down to `(target_with_depth, target_finally_depth)`,
    /// updating `self.active_scopes` and `self.finallies` in lockstep during emission so nested
    /// `return` / `break` / `continue` / `with` inside `finally` never recurse infinitely or miscount `popscope`!
    fn emit_unwind_to(
        &mut self,
        target_with_depth: usize,
        target_finally_depth: usize,
    ) -> Result<(), DialectError> {
        let saved_scopes = self.active_scopes.clone();
        let saved_finallies = self.finallies.clone();

        let res = (|| -> Result<(), DialectError> {
            for idx in (target_finally_depth..self.finallies.len()).rev() {
                let ff = self.finallies[idx].clone();
                while self.current_with_depth() > ff.with_depth {
                    self.pop_one_active_with_scope();
                    self.emit_op(Avm2Op::PopScope);
                }
                self.finallies.truncate(idx);
                for st in &ff.body {
                    self.emit_stmt(st)?;
                }
            }
            while self.current_with_depth() > target_with_depth {
                self.pop_one_active_with_scope();
                self.emit_op(Avm2Op::PopScope);
            }
            Ok(())
        })();

        self.active_scopes = saved_scopes;
        self.finallies = saved_finallies;
        res
    }

    fn pop_one_active_with_scope(&mut self) {
        if let Some(pos) = self
            .active_scopes
            .iter()
            .rposition(|s| matches!(s, ActiveScope::With(_)))
        {
            self.active_scopes.remove(pos);
        }
    }

    // ------------------------------------------------------------------------
    // Statement Emission (Explicit Heap Work-Stack for Block/If -> $O(1)$ Call Stack)
    // ------------------------------------------------------------------------

    fn emit_stmt(&mut self, root_stmt: &Stmt) -> Result<(), DialectError> {
        enum EmitTask<'a> {
            Stmt(&'a Stmt),
            StmtSlice {
                slice: &'a [Stmt],
                idx: usize,
            },
            IfArm {
                cond: &'a Expr,
                then_branch: &'a [Stmt],
                else_branch: Option<&'a [Stmt]>,
                l_end: SymLabel,
                used_end: bool,
            },
            IfAfterThen {
                else_branch: Option<&'a [Stmt]>,
                l_next: SymLabel,
                l_end: SymLabel,
                used_end: bool,
            },
            PopLoopAndBindEnd(SymLabel),
            BindLabel(SymLabel),
            RestoreOpenNsLen(usize),
        }

        let mut stack: Vec<EmitTask<'_>> = vec![EmitTask::Stmt(root_stmt)];
        while let Some(task) = stack.pop() {
            match task {
                EmitTask::RestoreOpenNsLen(saved_len) => {
                    self.env.inherited_open_namespaces.truncate(saved_len);
                }
                EmitTask::StmtSlice { slice, idx } => {
                    if idx < slice.len() {
                        stack.push(EmitTask::StmtSlice {
                            slice,
                            idx: idx + 1,
                        });
                        stack.push(EmitTask::Stmt(&slice[idx]));
                    }
                }
                EmitTask::BindLabel(lbl) => {
                    self.bind_label(lbl);
                }
                EmitTask::PopLoopAndBindEnd(l_end) => {
                    self.loops.pop();
                    self.bind_label(l_end);
                }
                EmitTask::IfArm {
                    cond,
                    then_branch,
                    else_branch,
                    l_end,
                    used_end,
                } => {
                    let l_next = self.new_label();
                    self.emit_jump_if_false(cond, l_next)?;
                    stack.push(EmitTask::IfAfterThen {
                        else_branch,
                        l_next,
                        l_end,
                        used_end,
                    });
                    stack.push(EmitTask::StmtSlice {
                        slice: then_branch,
                        idx: 0,
                    });
                }
                EmitTask::IfAfterThen {
                    else_branch,
                    l_next,
                    l_end,
                    used_end,
                } => {
                    if let Some(eb) = else_branch {
                        self.emit_jump(l_end);
                        self.bind_label(l_next);
                        if let Some(Stmt::If {
                            cond: c2,
                            then_branch: t2,
                            else_branch: e2,
                        }) = eb.last()
                        {
                            stack.push(EmitTask::IfArm {
                                cond: c2,
                                then_branch: t2.as_slice(),
                                else_branch: e2.as_deref(),
                                l_end,
                                used_end: true,
                            });
                            stack.push(EmitTask::StmtSlice {
                                slice: &eb[..eb.len() - 1],
                                idx: 0,
                            });
                        } else {
                            stack.push(EmitTask::BindLabel(l_end));
                            stack.push(EmitTask::StmtSlice { slice: eb, idx: 0 });
                        }
                    } else {
                        self.bind_label(l_next);
                        if used_end {
                            self.bind_label(l_end);
                        }
                    }
                }
                EmitTask::Stmt(s) => match s {
                    Stmt::Empty => {}
                    Stmt::Block(stmts) => {
                        let saved_len = self.env.inherited_open_namespaces.len();
                        stack.push(EmitTask::RestoreOpenNsLen(saved_len));
                        stack.push(EmitTask::StmtSlice {
                            slice: stmts,
                            idx: 0,
                        });
                    }
                    Stmt::If {
                        cond,
                        then_branch,
                        else_branch,
                    } => {
                        let l_end = self.new_label();
                        stack.push(EmitTask::IfArm {
                            cond,
                            then_branch: then_branch.as_slice(),
                            else_branch: else_branch.as_deref(),
                            l_end,
                            used_end: false,
                        });
                    }
                    Stmt::Labeled { label, stmt } => {
                        let l_end = self.new_label();
                        self.loops.push(LoopTargets {
                            label: Some(label.raw.clone()),
                            break_label: l_end,
                            continue_label: None,
                            with_depth: self.current_with_depth(),
                            finally_depth: self.finallies.len(),
                        });
                        stack.push(EmitTask::PopLoopAndBindEnd(l_end));
                        stack.push(EmitTask::Stmt(stmt));
                    }
                    other => self.emit_non_if_block_stmt(other)?,
                },
            }
        }
        Ok(())
    }

    fn emit_non_if_block_stmt(&mut self, stmt: &Stmt) -> Result<(), DialectError> {
        match stmt {
            Stmt::Empty | Stmt::Block(_) | Stmt::If { .. } | Stmt::Labeled { .. } => {
                unreachable!()
            }
            Stmt::VarDecl { is_const, decls } => {
                for d in decls {
                    if self.active_local_consts.contains(&d.name.raw) {
                        return Err(DialectError::Compile {
                            span: Some(d.span),
                            message: format!(
                                "cannot redeclare or reassign local `const` variable `{}`",
                                d.name.as_str()
                            ),
                        });
                    }
                    if let Some(ref init) = d.init {
                        self.emit_expr(init)?;
                        self.emit_store_var(&d.name.raw, &d.ty)?;
                    }
                    if *is_const {
                        self.active_local_consts.insert(d.name.raw.clone());
                    }
                }
                Ok(())
            }
            Stmt::Expr(e) => self.emit_expr_stmt(e),
            Stmt::While { label, cond, body } => {
                let l_cond = self.new_label();
                let l_body = self.new_label();
                let l_end = self.new_label();
                self.emit_jump(l_cond);
                self.bind_label(l_body);
                self.emit_op(Avm2Op::Label);
                self.loops.push(LoopTargets {
                    label: label.as_ref().map(|l| l.raw.clone()),
                    break_label: l_end,
                    continue_label: Some(l_cond),
                    with_depth: self.current_with_depth(),
                    finally_depth: self.finallies.len(),
                });
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.loops.pop();
                self.bind_label(l_cond);
                self.emit_jump_if_true(cond, l_body)?;
                self.bind_label(l_end);
                Ok(())
            }
            Stmt::DoWhile { label, body, cond } => {
                let l_body = self.new_label();
                let l_cond = self.new_label();
                let l_end = self.new_label();
                self.bind_label(l_body);
                self.emit_op(Avm2Op::Label);
                self.loops.push(LoopTargets {
                    label: label.as_ref().map(|l| l.raw.clone()),
                    break_label: l_end,
                    continue_label: Some(l_cond),
                    with_depth: self.current_with_depth(),
                    finally_depth: self.finallies.len(),
                });
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.loops.pop();
                self.bind_label(l_cond);
                self.emit_jump_if_true(cond, l_body)?;
                self.bind_label(l_end);
                Ok(())
            }
            Stmt::For {
                label,
                init,
                cond,
                update,
                body,
            } => {
                if let Some(init_s) = init {
                    self.emit_stmt(init_s)?;
                }
                let l_cond = self.new_label();
                let l_body = self.new_label();
                let l_update = self.new_label();
                let l_end = self.new_label();
                self.emit_jump(l_cond);
                self.bind_label(l_body);
                self.emit_op(Avm2Op::Label);
                self.loops.push(LoopTargets {
                    label: label.as_ref().map(|l| l.raw.clone()),
                    break_label: l_end,
                    continue_label: Some(l_update),
                    with_depth: self.current_with_depth(),
                    finally_depth: self.finallies.len(),
                });
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.loops.pop();
                self.bind_label(l_update);
                if let Some(u) = update {
                    self.emit_expr_stmt(u)?;
                }
                self.bind_label(l_cond);
                if let Some(c) = cond {
                    self.emit_jump_if_true(c, l_body)?;
                } else {
                    self.emit_jump(l_body);
                }
                self.bind_label(l_end);
                Ok(())
            }
            Stmt::ForIn {
                label,
                is_each,
                binding,
                object,
                body,
            } => {
                // Allocate two strictly distinct hidden registers (`obj_reg != idx_reg`!)
                let obj_reg = self.acquire_temp_reg(false);
                let idx_reg = self.acquire_temp_reg(true);
                self.emit_op(Avm2Op::PushByte(0));
                self.emit_set_local(idx_reg);
                self.emit_expr(object)?;
                self.emit_op(Avm2Op::CoerceA);
                self.emit_set_local(obj_reg);

                let l_cond = self.new_label();
                let l_body = self.new_label();
                let l_end = self.new_label();
                self.emit_jump(l_cond);
                self.bind_label(l_body);
                self.emit_op(Avm2Op::Label);

                self.emit_get_local(obj_reg);
                self.emit_get_local(idx_reg);
                self.emit_op(if *is_each {
                    Avm2Op::NextValue
                } else {
                    Avm2Op::NextName
                });
                match binding {
                    ForInBinding::Var { name, ty } => {
                        self.emit_store_var(&name.raw, ty)?;
                    }
                    ForInBinding::Target(target_expr) => {
                        let tmp = self.acquire_temp_reg(false);
                        self.emit_set_local(tmp);
                        self.emit_assign_from_local(target_expr, tmp)?;
                        self.release_temp_reg(tmp, false);
                    }
                }

                self.loops.push(LoopTargets {
                    label: label.as_ref().map(|l| l.raw.clone()),
                    break_label: l_end,
                    continue_label: Some(l_cond),
                    with_depth: self.current_with_depth(),
                    finally_depth: self.finallies.len(),
                });
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.loops.pop();

                self.bind_label(l_cond);
                self.emit_op(Avm2Op::HasNext2 {
                    object_reg: obj_reg,
                    index_reg: idx_reg,
                });
                self.emit_if_true(l_body);
                self.bind_label(l_end);
                self.release_temp_reg(idx_reg, true);
                self.release_temp_reg(obj_reg, false);
                Ok(())
            }
            Stmt::Switch { label, expr, cases } => {
                let subj_reg = self.acquire_temp_reg(false);
                self.emit_expr(expr)?;
                self.emit_op(Avm2Op::CoerceA);
                self.emit_set_local(subj_reg);

                let case_labels: Vec<SymLabel> = (0..cases.len()).map(|_| self.new_label()).collect();
                let l_end = self.new_label();
                let mut default_lbl: Option<SymLabel> = None;

                // Stage 1: Exact AS3 `===` (`ifstricteq`) case comparisons
                for (ci, c) in cases.iter().enumerate() {
                    for lbl_opt in &c.labels {
                        if let Some(val_expr) = lbl_opt {
                            self.emit_expr(val_expr)?;
                            self.emit_get_local(subj_reg);
                            self.emit_branch(0x19, case_labels[ci]); // ifstricteq
                        } else {
                            default_lbl = Some(case_labels[ci]);
                        }
                    }
                }
                self.emit_jump(default_lbl.unwrap_or(l_end));
                // `subj_reg` is dead across all Stage 2 case bodies; recycle immediately!
                self.release_temp_reg(subj_reg, false);

                // Stage 2: Sequential case bodies (natural fallthrough unless `break;`)
                self.loops.push(LoopTargets {
                    label: label.as_ref().map(|l| l.raw.clone()),
                    break_label: l_end,
                    continue_label: None,
                    with_depth: self.current_with_depth(),
                    finally_depth: self.finallies.len(),
                });
                for (ci, c) in cases.iter().enumerate() {
                    self.bind_label(case_labels[ci]);
                    for s in &c.stmts {
                        self.emit_stmt(s)?;
                    }
                }
                self.loops.pop();
                self.bind_label(l_end);
                Ok(())
            }
            Stmt::Try {
                try_body,
                catches,
                finally_body,
            } => self.emit_try_stmt(try_body, catches, finally_body.as_deref()),
            Stmt::With { object, body } => {
                let with_reg = self.acquire_temp_reg(false);
                self.emit_expr(object)?;
                self.emit_op(Avm2Op::ConvertO);
                self.emit_op(Avm2Op::Dup);
                self.emit_set_local(with_reg);
                self.emit_op(Avm2Op::PushWith);
                self.active_scopes.push(ActiveScope::With(with_reg));
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.active_scopes.pop();
                self.emit_op(Avm2Op::PopScope);
                self.release_temp_reg(with_reg, false);
                Ok(())
            }
            Stmt::Return(opt_expr) => {
                if self.is_ctor && !self.super_constructed {
                    self.emit_op(Avm2Op::GetLocal0);
                    self.emit_op(Avm2Op::ConstructSuper(0));
                }
                if !self.finallies.is_empty() {
                    let action = if let Some(e) = opt_expr {
                        self.emit_expr(e)?;
                        let ret_ty = self.return_type.clone();
                        if !self.is_void {
                            self.emit_coerce_for_type(&ret_ty)?;
                        }
                        if self.is_void {
                            self.emit_op(Avm2Op::Pop);
                            UnwindTerminalAction::ReturnVoid
                        } else {
                            let tmp = match self.ret_tmp_reg {
                                Some(r) => r,
                                None => {
                                    let r = self.alloc_temp_reg(false);
                                    self.ret_tmp_reg = Some(r);
                                    r
                                }
                            };
                            self.emit_set_local(tmp);
                            UnwindTerminalAction::ReturnReg(tmp)
                        }
                    } else if self.is_void {
                        UnwindTerminalAction::ReturnVoid
                    } else {
                        UnwindTerminalAction::ReturnDefault
                    };
                    let entry_label = self.new_label();
                    let saved_scopes = self.active_scopes.clone();
                    self.finallies
                        .last_mut()
                        .unwrap()
                        .pending_exits
                        .push(PendingFinallyExit {
                            entry_label,
                            saved_scopes,
                            target_with_depth: 0,
                            target_finally_depth: 0,
                            action,
                        });
                    self.emit_jump(entry_label);
                    return Ok(());
                }

                let need_with_unwind = self.current_with_depth() > 0;
                if let Some(e) = opt_expr {
                    self.emit_expr(e)?;
                    let ret_ty = self.return_type.clone();
                    if !self.is_void {
                        self.emit_coerce_for_type(&ret_ty)?;
                    }
                    if need_with_unwind {
                        let tmp = match self.ret_tmp_reg {
                            Some(r) => r,
                            None => {
                                let r = self.alloc_temp_reg(false);
                                self.ret_tmp_reg = Some(r);
                                r
                            }
                        };
                        self.emit_set_local(tmp);
                        self.emit_unwind_to(0, 0)?;
                        if self.is_void {
                            self.emit_op(Avm2Op::ReturnVoid);
                        } else {
                            self.emit_get_local(tmp);
                            self.emit_coerce_for_type(&ret_ty)?;
                            self.emit_op(Avm2Op::ReturnValue);
                        }
                    } else if self.is_void {
                        self.emit_op(Avm2Op::Pop);
                        self.emit_op(Avm2Op::ReturnVoid);
                    } else {
                        self.emit_op(Avm2Op::ReturnValue);
                    }
                } else {
                    if need_with_unwind {
                        self.emit_unwind_to(0, 0)?;
                    }
                    if self.is_void {
                        self.emit_op(Avm2Op::ReturnVoid);
                    } else {
                        let ret_ty = self.return_type.clone();
                        self.emit_type_default(&ret_ty)?;
                        self.emit_op(Avm2Op::ReturnValue);
                    }
                }
                Ok(())
            }
            Stmt::Throw(e) => {
                self.emit_expr(e)?;
                self.emit_op(Avm2Op::Throw);
                Ok(())
            }
            Stmt::Break(lbl) => {
                let target_frame = self
                    .loops
                    .iter()
                    .rev()
                    .find(|f| match lbl {
                        None => true,
                        Some(l) => f.label.as_ref() == Some(&l.raw),
                    })
                    .cloned()
                    .ok_or_else(|| DialectError::Compile {
                        span: lbl.as_ref().map(|l| l.span),
                        message: "illegal `break` outside loop or switch".to_owned(),
                    })?;
                if target_frame.finally_depth < self.finallies.len() {
                    let entry_label = self.new_label();
                    let saved_scopes = self.active_scopes.clone();
                    self.finallies
                        .last_mut()
                        .unwrap()
                        .pending_exits
                        .push(PendingFinallyExit {
                            entry_label,
                            saved_scopes,
                            target_with_depth: target_frame.with_depth,
                            target_finally_depth: target_frame.finally_depth,
                            action: UnwindTerminalAction::Jump(target_frame.break_label),
                        });
                    self.emit_jump(entry_label);
                } else {
                    self.emit_unwind_to(target_frame.with_depth, target_frame.finally_depth)?;
                    self.emit_jump(target_frame.break_label);
                }
                Ok(())
            }
            Stmt::Continue(lbl) => {
                let target_frame = self
                    .loops
                    .iter()
                    .rev()
                    .find(|f| {
                        f.continue_label.is_some()
                            && match lbl {
                                None => true,
                                Some(l) => f.label.as_ref() == Some(&l.raw),
                            }
                    })
                    .cloned()
                    .ok_or_else(|| DialectError::Compile {
                        span: lbl.as_ref().map(|l| l.span),
                        message: "illegal `continue` outside loop".to_owned(),
                    })?;
                let cont_label = target_frame.continue_label.unwrap();
                if target_frame.finally_depth < self.finallies.len() {
                    let entry_label = self.new_label();
                    let saved_scopes = self.active_scopes.clone();
                    self.finallies
                        .last_mut()
                        .unwrap()
                        .pending_exits
                        .push(PendingFinallyExit {
                            entry_label,
                            saved_scopes,
                            target_with_depth: target_frame.with_depth,
                            target_finally_depth: target_frame.finally_depth,
                            action: UnwindTerminalAction::Jump(cont_label),
                        });
                    self.emit_jump(entry_label);
                } else {
                    self.emit_unwind_to(target_frame.with_depth, target_frame.finally_depth)?;
                    self.emit_jump(cont_label);
                }
                Ok(())
            }
            Stmt::DefaultXmlNamespace(e) => {
                if let Expr::String(s) = e {
                    let sidx = self.abc.cpool_mut().intern_string(s.clone())?;
                    self.emit_op(Avm2Op::Dxns(sidx));
                } else {
                    self.emit_expr(e)?;
                    self.emit_op(Avm2Op::DxnsLate);
                }
                Ok(())
            }
            Stmt::UseNamespace(ns_id) => {
                self.env
                    .activate_use_namespace(self.abc.cpool_mut(), ns_id)
            }
            Stmt::RawBytecode(rb) => self.emit_raw_bytecode(rb),
        }
    }

    fn emit_try_stmt(
        &mut self,
        try_body: &[Stmt],
        catches: &[crate::ast::CatchClause],
        finally_body: Option<&[Stmt]>,
    ) -> Result<(), DialectError> {
        let l_try_start = self.new_label();
        let l_try_end = self.new_label();
        let l_normal_finally = self.new_label();
        let l_after_try = self.new_label();
        let catch_labels: Vec<SymLabel> = (0..catches.len()).map(|_| self.new_label()).collect();

        if let Some(fb) = finally_body {
            self.finallies.push(FinallyFrame {
                body: fb.to_vec(),
                with_depth: self.current_with_depth(),
                pending_exits: Vec::new(),
            });
        }

        // 1. Emit protected `try` body (ensure >= 1 instruction so `from < to`!)
        self.bind_label(l_try_start);
        let try_start_pos = self.instrs.len();
        for s in try_body {
            self.emit_stmt(s)?;
        }
        if self.instrs.len() == try_start_pos {
            self.emit_op(Avm2Op::Nop);
        }
        self.bind_label(l_try_end);
        self.emit_jump(l_normal_finally);

        // 2. Emit `catch` clauses with AUTOMATIC scope-stack restoration!
        for (i, c) in catches.iter().enumerate() {
            self.bind_label(catch_labels[i]);
            // CRITICAL: Restore `[this, (Activation), (with...)]` at catch entry!
            self.emit_restore_active_scopes();

            // Pop caught exception from operand_stack into catch variable (emit single Coerce, never duplicate!)
            let storage_matches_catch_ty = match self.vars.get(&c.name.raw) {
                Some(VarStorage::LocalReg { ty, .. } | VarStorage::ActivationSlot { ty, .. }) => {
                    ty == &c.ty
                }
                None => true,
            };
            if !storage_matches_catch_ty {
                self.emit_coerce_for_type(&c.ty)?;
            }
            self.emit_store_var(&c.name.raw, &c.ty)?;

            for s in &c.body {
                self.emit_stmt(s)?;
            }
            self.emit_jump(l_normal_finally);
        }

        let l_catches_end = self.new_label();
        self.bind_label(l_catches_end);

        // Register inner `catch` exception handlers FIRST (AVM2 linear handler priority!)
        for (i, c) in catches.iter().enumerate() {
            let exc_type =
                self.env
                    .intern_type_ref_with(self.abc.cpool_mut(), &c.ty, self.hierarchy)?;
            let var_name = {
                let pool = self.abc.cpool_mut();
                let uri_idx = pool.intern_string("")?;
                let ns_idx = pool.intern_namespace(NamespaceInfo {
                    kind: NamespaceKind::PackageNamespace,
                    name: uri_idx,
                })?;
                let name_idx = pool.intern_string(c.name.raw.clone())?;
                pool.intern_multiname(MultinameInfo::QName {
                    ns: ns_idx,
                    name: name_idx,
                })?
            };
            self.exceptions.push(BuilderException {
                from: l_try_start,
                to: l_try_end,
                target: catch_labels[i],
                exc_type,
                var_name,
            });
        }

        // 3. Emit `finally` (exception rethrow handler + normal-path `finally` + deferred unprotected exit trampolines)
        if let Some(fb) = finally_body {
            let frame = self.finallies.pop().unwrap();

            let l_finally_rethrow = self.new_label();
            let finally_exc_reg = self.acquire_temp_reg(false);
            self.bind_label(l_finally_rethrow);
            // CRITICAL: Restore `[this, (Activation), (with...)]` at finally rethrow entry!
            self.emit_restore_active_scopes();
            self.emit_op(Avm2Op::CoerceA);
            self.emit_set_local(finally_exc_reg);
            for s in fb {
                self.emit_stmt(s)?;
            }
            self.emit_get_local(finally_exc_reg);
            self.emit_op(Avm2Op::Throw);
            self.release_temp_reg(finally_exc_reg, false);

            // Outer catch-all covering `[l_try_start, l_catches_end)` (strictly EXCLUDING normal & trampoline `finally`!)
            self.exceptions.push(BuilderException {
                from: l_try_start,
                to: l_catches_end,
                target: l_finally_rethrow,
                exc_type: 0,
                var_name: 0,
            });

            self.bind_label(l_normal_finally);
            for s in fb {
                self.emit_stmt(s)?;
            }

            if !frame.pending_exits.is_empty() {
                self.emit_jump(l_after_try);
                let saved_outer_scopes = self.active_scopes.clone();
                for exit in frame.pending_exits {
                    self.bind_label(exit.entry_label);
                    self.active_scopes = exit.saved_scopes;
                    while self.current_with_depth() > frame.with_depth {
                        self.pop_one_active_with_scope();
                        self.emit_op(Avm2Op::PopScope);
                    }
                    for s in fb {
                        self.emit_stmt(s)?;
                    }
                    if exit.target_finally_depth < self.finallies.len() {
                        let next_lbl = self.new_label();
                        let cur_scopes = self.active_scopes.clone();
                        self.finallies
                            .last_mut()
                            .unwrap()
                            .pending_exits
                            .push(PendingFinallyExit {
                                entry_label: next_lbl,
                                saved_scopes: cur_scopes,
                                target_with_depth: exit.target_with_depth,
                                target_finally_depth: exit.target_finally_depth,
                                action: exit.action,
                            });
                        self.emit_jump(next_lbl);
                    } else {
                        while self.current_with_depth() > exit.target_with_depth {
                            self.pop_one_active_with_scope();
                            self.emit_op(Avm2Op::PopScope);
                        }
                        match exit.action {
                            UnwindTerminalAction::ReturnVoid => {
                                self.emit_op(Avm2Op::ReturnVoid);
                            }
                            UnwindTerminalAction::ReturnReg(tmp) => {
                                let ret_ty = self.return_type.clone();
                                self.emit_get_local(tmp);
                                self.emit_coerce_for_type(&ret_ty)?;
                                self.emit_op(Avm2Op::ReturnValue);
                            }
                            UnwindTerminalAction::ReturnDefault => {
                                let ret_ty = self.return_type.clone();
                                self.emit_type_default(&ret_ty)?;
                                self.emit_op(Avm2Op::ReturnValue);
                            }
                            UnwindTerminalAction::Jump(lbl) => {
                                self.emit_jump(lbl);
                            }
                        }
                    }
                }
                self.active_scopes = saved_outer_scopes;
            }
        } else {
            self.bind_label(l_normal_finally);
        }

        self.bind_label(l_after_try);
        Ok(())
    }

    // ------------------------------------------------------------------------
    // `raw_bytecode(...) { ... }` Inline Assembly Codegen
    // ------------------------------------------------------------------------

    fn emit_raw_bytecode(&mut self, rb: &RawBytecodeBlock) -> Result<(), DialectError> {
        let l_exit = self.new_label();

        // Pre-allocate labels for all labels inside `rb`
        let mut raw_labels: FxHashMap<String, SymLabel> = FxHashMap::default();
        raw_labels.insert("@exit".to_owned(), l_exit);
        for item in &rb.items {
            if let RawAsmItem::Label(lbl) = item {
                if lbl != "@exit" {
                    raw_labels
                        .entry(lbl.clone())
                        .or_insert_with(|| self.new_label());
                }
            }
        }

        // Sync any `in` variables currently stored in activation slots into fast local regs
        // and enforce declared input types on local registers entering `raw_bytecode`.
        let mut synced_out: Vec<(u32, u32)> = Vec::new();
        for b in &rb.inputs {
            match self.vars.get(&b.name.raw).cloned() {
                Some(VarStorage::ActivationSlot { slot_id, .. }) => {
                    let reg = self.resolve_or_alloc_raw_local(&b.name.raw);
                    if let Some(act_reg) = self.activation_reg {
                        self.emit_get_local(act_reg);
                        self.emit_op(Avm2Op::GetSlot(slot_id));
                        if !b.ty.is_any() && !b.ty.is_void() {
                            self.emit_coerce_for_type(&b.ty)?;
                        }
                        self.emit_set_local(reg);
                    }
                }
                Some(VarStorage::LocalReg { reg, ty }) => {
                    let _ = self.resolve_or_alloc_raw_local(&b.name.raw);
                    if !b.ty.is_any() && !b.ty.is_void() && ty != b.ty {
                        self.emit_get_local(reg);
                        self.emit_coerce_for_type(&b.ty)?;
                        self.emit_set_local(reg);
                    }
                }
                None => {
                    let reg = self.resolve_or_alloc_raw_local(&b.name.raw);
                    if !b.ty.is_any() && !b.ty.is_void() {
                        self.emit_get_local(reg);
                        self.emit_coerce_for_type(&b.ty)?;
                        self.emit_set_local(reg);
                    }
                }
            }
        }
        for b in &rb.outputs {
            if let Some(VarStorage::ActivationSlot { slot_id, .. }) = self.vars.get(&b.name.raw).cloned()
            {
                let reg = self.resolve_or_alloc_raw_local(&b.name.raw);
                synced_out.push((slot_id, reg));
            }
        }

        let base_exc_idx = self.exceptions.len() as u32;
        let try_count = rb
            .items
            .iter()
            .filter(|it| matches!(it, RawAsmItem::TryDirective(_)))
            .count() as u32;

        for item in &rb.items {
            match item {
                RawAsmItem::Label(lbl) => {
                    if let Some(&sym) = raw_labels.get(lbl) {
                        if lbl != "@exit" {
                            self.bind_label(sym);
                        }
                    }
                }
                RawAsmItem::TryDirective(dir) => {
                    let from = *raw_labels.get(&dir.from_label).ok_or_else(|| DialectError::Compile {
                        span: Some(rb.span),
                        message: format!("unknown label `{}` in `.try` directive", dir.from_label),
                    })?;
                    let to = *raw_labels.get(&dir.to_label).ok_or_else(|| DialectError::Compile {
                        span: Some(rb.span),
                        message: format!("unknown label `{}` in `.try` directive", dir.to_label),
                    })?;
                    let target = *raw_labels.get(&dir.target_label).ok_or_else(|| {
                        DialectError::Compile {
                            span: Some(rb.span),
                            message: format!(
                                "unknown label `{}` in `.try` directive",
                                dir.target_label
                            ),
                        }
                    })?;
                    let exc_mn = self.resolve_raw_multiname(&dir.exc_type, true, rb.span)?;
                    let var_mn = self.resolve_raw_multiname(&dir.var_name, true, rb.span)?;
                    self.exceptions.push(BuilderException {
                        from,
                        to,
                        target,
                        exc_type: exc_mn,
                        var_name: var_mn,
                    });
                }
                RawAsmItem::Instr(ins) => {
                    self.emit_raw_instr(ins, &raw_labels, base_exc_idx, try_count)?;
                }
            }
        }

        self.bind_label(l_exit);

        // Sync any `out` activation variables back to their activation slots
        if let Some(act_reg) = self.activation_reg {
            for (slot_id, reg) in synced_out {
                self.emit_get_local(act_reg);
                self.emit_get_local(reg);
                self.emit_op(Avm2Op::SetSlot(slot_id));
            }
        }

        Ok(())
    }

    fn resolve_or_alloc_raw_local(&mut self, name: &AbcString) -> u32 {
        if let Some(&reg) = self.raw_reg_map.get(name) {
            return reg;
        }
        if let Some(VarStorage::LocalReg { reg, .. }) = self.vars.get(name) {
            self.raw_reg_map.insert(name.clone(), *reg);
            return *reg;
        }
        let r = self.alloc_temp_reg(false);
        self.raw_reg_map.insert(name.clone(), r);
        self.vars.insert(
            name.clone(),
            VarStorage::LocalReg {
                reg: r,
                ty: TypeRef::Any,
            },
        );
        r
    }

    fn resolve_raw_local_operand(&mut self, op: &RawOperand, span: SourceSpan) -> Result<u32, DialectError> {
        match op {
            RawOperand::Local(RawLocalRef::Reg(r)) => Ok(*r),
            RawOperand::Local(RawLocalRef::Name(id)) => Ok(self.resolve_or_alloc_raw_local(&id.raw)),
            RawOperand::U32(r) => Ok(*r),
            RawOperand::Int(r) if *r >= 0 => Ok(*r as u32),
            _ => Err(DialectError::Compile {
                span: Some(span),
                message: "expected local variable name or register index".to_owned(),
            }),
        }
    }

    fn resolve_raw_multiname(
        &mut self,
        pref: &RawPoolRef,
        allow_zero: bool,
        span: SourceSpan,
    ) -> Result<u32, DialectError> {
        match pref {
            RawPoolRef::PoolIndex(idx) => {
                if *idx == 0 && allow_zero {
                    return Ok(0);
                }
                check_mn_bound(&self.abc.cpool, *idx, span)?;
                Ok(*idx)
            }
            RawPoolRef::SymbolicName(prop) => {
                self.env
                    .intern_prop_name(self.abc.cpool_mut(), prop, true, self.is_static)
            }
            _ => Err(DialectError::Compile {
                span: Some(span),
                message: "expected multiname pool index `mn#<id>` or symbolic name".to_owned(),
            }),
        }
    }

    fn emit_raw_instr(
        &mut self,
        ins: &RawInstr,
        labels: &FxHashMap<String, SymLabel>,
        base_exc_idx: u32,
        try_count: u32,
    ) -> Result<(), DialectError> {
        let span = ins.span;
        let need_op = |idx: usize| -> Result<&RawOperand, DialectError> {
            ins.operands.get(idx).ok_or_else(|| DialectError::Compile {
                span: Some(span),
                message: format!("missing operand #{idx} for raw opcode `{}`", ins.mnemonic),
            })
        };
        let get_label = |op: &RawOperand| -> Result<SymLabel, DialectError> {
            match op {
                RawOperand::Label(lbl) => labels.get(lbl).copied().ok_or_else(|| {
                    DialectError::Compile {
                        span: Some(span),
                        message: format!("undefined label `{lbl}` in `raw_bytecode`"),
                    }
                }),
                _ => Err(DialectError::Compile {
                    span: Some(span),
                    message: format!("expected label operand for `{}`", ins.mnemonic),
                }),
            }
        };
        let get_u32 = |op: &RawOperand| -> Result<u32, DialectError> {
            match op {
                RawOperand::U32(v) => Ok(*v),
                RawOperand::Int(v) if *v >= 0 => Ok(*v as u32),
                RawOperand::Pool(RawPoolRef::PoolIndex(v)) => Ok(*v),
                RawOperand::Pool(RawPoolRef::IntLit(v)) if *v >= 0 => Ok(*v as u32),
                RawOperand::Pool(RawPoolRef::UintLit(v)) => Ok(*v),
                _ => Err(DialectError::Compile {
                    span: Some(span),
                    message: format!("expected u32 operand for `{}`", ins.mnemonic),
                }),
            }
        };
        let get_i32 = |op: &RawOperand| -> Result<i32, DialectError> {
            match op {
                RawOperand::Int(v) => Ok(*v),
                RawOperand::U32(v) => Ok(*v as i32),
                RawOperand::Pool(RawPoolRef::IntLit(v)) => Ok(*v),
                _ => Err(DialectError::Compile {
                    span: Some(span),
                    message: format!("expected i32 operand for `{}`", ins.mnemonic),
                }),
            }
        };

        // Branch opcodes
        let branch_opcode = match ins.mnemonic.as_str() {
            "ifnlt" => Some(0x0C),
            "ifnle" => Some(0x0D),
            "ifngt" => Some(0x0E),
            "ifnge" => Some(0x0F),
            "jump" => Some(0x10),
            "iftrue" => Some(0x11),
            "iffalse" => Some(0x12),
            "ifeq" => Some(0x13),
            "ifne" => Some(0x14),
            "iflt" => Some(0x15),
            "ifle" => Some(0x16),
            "ifgt" => Some(0x17),
            "ifge" => Some(0x18),
            "ifstricteq" => Some(0x19),
            "ifstrictne" => Some(0x1A),
            _ => None,
        };
        if let Some(opcode) = branch_opcode {
            let target = get_label(need_op(0)?)?;
            self.emit_branch(opcode, target);
            return Ok(());
        }

        if ins.mnemonic == "lookupswitch" {
            let default_target = get_label(need_op(0)?)?;
            let case_targets = match need_op(1)? {
                RawOperand::LabelList(list) => list
                    .iter()
                    .map(|l| {
                        labels.get(l).copied().ok_or_else(|| DialectError::Compile {
                            span: Some(span),
                            message: format!("undefined switch case label `{l}`"),
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                _ => {
                    return Err(DialectError::Compile {
                        span: Some(span),
                        message: "expected `[L0, L1, ...]` case label list for `lookupswitch`"
                            .to_owned(),
                    });
                }
            };
            if !matches!(
                self.instrs.last(),
                Some(BuilderInstr::Op(
                    Avm2Op::ConvertI
                        | Avm2Op::CoerceI
                        | Avm2Op::PushByte(_)
                        | Avm2Op::PushShort(_)
                        | Avm2Op::PushInt(_)
                ))
            ) {
                self.emit_op(Avm2Op::ConvertI);
            }
            self.instrs.push(BuilderInstr::LookupSwitch {
                default_target,
                case_targets,
            });
            return Ok(());
        }

        let op = match ins.mnemonic.as_str() {
            "bkpt" => Avm2Op::Bkpt,
            "nop" => Avm2Op::Nop,
            "throw" => Avm2Op::Throw,
            "dxnslate" => Avm2Op::DxnsLate,
            "label" => Avm2Op::Label,
            "lf32x4" => Avm2Op::Lf32x4,
            "sf32x4" => Avm2Op::Sf32x4,
            "pushwith" => Avm2Op::PushWith,
            "popscope" => Avm2Op::PopScope,
            "nextname" => Avm2Op::NextName,
            "hasnext" => Avm2Op::HasNext,
            "pushnull" => Avm2Op::PushNull,
            "pushundefined" => Avm2Op::PushUndefined,
            "nextvalue" => Avm2Op::NextValue,
            "pushtrue" => Avm2Op::PushTrue,
            "pushfalse" => Avm2Op::PushFalse,
            "pushnan" => Avm2Op::PushNan,
            "pop" => Avm2Op::Pop,
            "dup" => Avm2Op::Dup,
            "swap" => Avm2Op::Swap,
            "pushscope" => Avm2Op::PushScope,
            "li8" => Avm2Op::Li8,
            "li16" => Avm2Op::Li16,
            "li32" => Avm2Op::Li32,
            "lf32" => Avm2Op::Lf32,
            "lf64" => Avm2Op::Lf64,
            "si8" => Avm2Op::Si8,
            "si16" => Avm2Op::Si16,
            "si32" => Avm2Op::Si32,
            "sf32" => Avm2Op::Sf32,
            "sf64" => Avm2Op::Sf64,
            "returnvoid" => Avm2Op::ReturnVoid,
            "returnvalue" => Avm2Op::ReturnValue,
            "callsuperid" => Avm2Op::CallSuperId,
            "sxi1" => Avm2Op::Sxi1,
            "sxi8" => Avm2Op::Sxi8,
            "sxi16" => Avm2Op::Sxi16,
            "newactivation" => Avm2Op::NewActivation,
            "getglobalscope" => Avm2Op::GetGlobalScope,
            "convert_s" => Avm2Op::ConvertS,
            "esc_xelem" => Avm2Op::EscXElem,
            "esc_xattr" => Avm2Op::EscXAttr,
            "convert_i" => Avm2Op::ConvertI,
            "convert_u" => Avm2Op::ConvertU,
            "convert_d" => Avm2Op::ConvertD,
            "convert_b" => Avm2Op::ConvertB,
            "convert_o" => Avm2Op::ConvertO,
            "checkfilter" => Avm2Op::CheckFilter,
            "convert_f" => Avm2Op::ConvertF,
            "unplus" => Avm2Op::Unplus,
            "convert_f4" => Avm2Op::ConvertF4,
            "coerce_b" => Avm2Op::CoerceB,
            "coerce_a" => Avm2Op::CoerceA,
            "coerce_i" => Avm2Op::CoerceI,
            "coerce_d" => Avm2Op::CoerceD,
            "coerce_s" => Avm2Op::CoerceS,
            "astypelate" => Avm2Op::AsTypeLate,
            "coerce_u" => Avm2Op::CoerceU,
            "coerce_o" => Avm2Op::CoerceO,
            "negate" => Avm2Op::Negate,
            "increment" => Avm2Op::Increment,
            "decrement" => Avm2Op::Decrement,
            "typeof" => Avm2Op::TypeOf,
            "not" => Avm2Op::Not,
            "bitnot" => Avm2Op::BitNot,
            "add" => Avm2Op::Add,
            "subtract" => Avm2Op::Subtract,
            "multiply" => Avm2Op::Multiply,
            "divide" => Avm2Op::Divide,
            "modulo" => Avm2Op::Modulo,
            "lshift" => Avm2Op::LShift,
            "rshift" => Avm2Op::RShift,
            "urshift" => Avm2Op::URShift,
            "bitand" => Avm2Op::BitAnd,
            "bitor" => Avm2Op::BitOr,
            "bitxor" => Avm2Op::BitXor,
            "equals" => Avm2Op::Equals,
            "strictequals" => Avm2Op::StrictEquals,
            "lessthan" => Avm2Op::LessThan,
            "lessequals" => Avm2Op::LessEquals,
            "greaterthan" => Avm2Op::GreaterThan,
            "greaterequals" => Avm2Op::GreaterEquals,
            "instanceof" => Avm2Op::InstanceOf,
            "istypelate" => Avm2Op::IsTypeLate,
            "in" => Avm2Op::In,
            "increment_i" => Avm2Op::IncrementI,
            "decrement_i" => Avm2Op::DecrementI,
            "negate_i" => Avm2Op::NegateI,
            "add_i" => Avm2Op::AddI,
            "subtract_i" => Avm2Op::SubtractI,
            "multiply_i" => Avm2Op::MultiplyI,
            "getlocal_0" => Avm2Op::GetLocal0,
            "getlocal_1" => Avm2Op::GetLocal1,
            "getlocal_2" => Avm2Op::GetLocal2,
            "getlocal_3" => Avm2Op::GetLocal3,
            "setlocal_0" => Avm2Op::SetLocal0,
            "setlocal_1" => Avm2Op::SetLocal1,
            "setlocal_2" => Avm2Op::SetLocal2,
            "setlocal_3" => Avm2Op::SetLocal3,
            "timestamp" => Avm2Op::Timestamp,

            "pushbyte" => Avm2Op::PushByte(get_i32(need_op(0)?)? as i8),
            "pushshort" => Avm2Op::PushShort(get_i32(need_op(0)?)?),
            "getlocal" => make_get_local_op(self.resolve_raw_local_operand(need_op(0)?, span)?),
            "setlocal" => make_set_local_op(self.resolve_raw_local_operand(need_op(0)?, span)?),
            "kill" => Avm2Op::Kill(self.resolve_raw_local_operand(need_op(0)?, span)?),
            "inclocal" => Avm2Op::IncLocal(self.resolve_raw_local_operand(need_op(0)?, span)?),
            "declocal" => Avm2Op::DecLocal(self.resolve_raw_local_operand(need_op(0)?, span)?),
            "inclocal_i" => Avm2Op::IncLocalI(self.resolve_raw_local_operand(need_op(0)?, span)?),
            "declocal_i" => Avm2Op::DecLocalI(self.resolve_raw_local_operand(need_op(0)?, span)?),
            "hasnext2" => {
                let object_reg = self.resolve_raw_local_operand(need_op(0)?, span)?;
                let index_reg = self.resolve_raw_local_operand(need_op(1)?, span)?;
                self.emit_get_local(index_reg);
                self.emit_op(Avm2Op::ConvertI);
                self.emit_set_local(index_reg);
                Avm2Op::HasNext2 {
                    object_reg,
                    index_reg,
                }
            }

            "pushstring" | "dxns" | "debugfile" => {
                let idx = match need_op(0)? {
                    RawOperand::Pool(RawPoolRef::PoolIndex(i)) => *i,
                    RawOperand::Pool(RawPoolRef::StringLit(s)) => {
                        self.abc.cpool_mut().intern_string(s.clone())?
                    }
                    _ => {
                        return Err(DialectError::Compile {
                            span: Some(span),
                            message: format!("expected string or str#<id> for `{}`", ins.mnemonic),
                        });
                    }
                };
                match ins.mnemonic.as_str() {
                    "pushstring" => Avm2Op::PushString(idx),
                    "dxns" => Avm2Op::Dxns(idx),
                    _ => Avm2Op::DebugFile(idx),
                }
            }
            "pushint" => {
                let idx = match need_op(0)? {
                    RawOperand::Pool(RawPoolRef::PoolIndex(i)) => *i,
                    RawOperand::Pool(RawPoolRef::IntLit(v)) => self.abc.cpool_mut().intern_int(*v)?,
                    RawOperand::Int(v) => self.abc.cpool_mut().intern_int(*v)?,
                    _ => {
                        return Err(DialectError::Compile {
                            span: Some(span),
                            message: "expected int literal or int#<id> for `pushint`".to_owned(),
                        });
                    }
                };
                Avm2Op::PushInt(idx)
            }
            "pushuint" => {
                let idx = match need_op(0)? {
                    RawOperand::Pool(RawPoolRef::PoolIndex(i)) => *i,
                    RawOperand::Pool(RawPoolRef::UintLit(v)) => {
                        self.abc.cpool_mut().intern_uint(*v)?
                    }
                    RawOperand::Pool(RawPoolRef::IntLit(v)) => {
                        self.abc.cpool_mut().intern_uint(*v as u32)?
                    }
                    RawOperand::U32(v) => self.abc.cpool_mut().intern_uint(*v)?,
                    _ => {
                        return Err(DialectError::Compile {
                            span: Some(span),
                            message: "expected uint literal or uint#<id> for `pushuint`".to_owned(),
                        });
                    }
                };
                Avm2Op::PushUint(idx)
            }
            "pushdouble" => {
                let idx = match need_op(0)? {
                    RawOperand::Pool(RawPoolRef::PoolIndex(i)) => *i,
                    RawOperand::Pool(RawPoolRef::DoubleBits(bits)) => {
                        self.abc.cpool_mut().intern_double_bits(*bits)?
                    }
                    RawOperand::Pool(RawPoolRef::IntLit(v)) => {
                        self.abc.cpool_mut().intern_double(f64::from(*v))?
                    }
                    _ => {
                        return Err(DialectError::Compile {
                            span: Some(span),
                            message: "expected float/bits# or double#<id> for `pushdouble`"
                                .to_owned(),
                        });
                    }
                };
                Avm2Op::PushDouble(idx)
            }
            "pushfloat" => Avm2Op::PushFloat(get_u32(need_op(0)?)?),
            "pushnamespace" => {
                let ns_id = get_u32(need_op(0)?)?;
                check_ns_bound(&self.abc.cpool, ns_id, span)?;
                Avm2Op::PushNamespace(ns_id)
            }

            "getsuper" | "setsuper" | "getdescendants" | "findpropglobalstrict"
            | "findpropglobal" | "findpropstrict" | "findproperty" | "finddef" | "getlex"
            | "setproperty" | "getproperty" | "initproperty" | "deleteproperty" | "coerce"
            | "astype" | "istype" => {
                let mn = match need_op(0)? {
                    RawOperand::Pool(pref) => self.resolve_raw_multiname(pref, false, span)?,
                    _ => {
                        return Err(DialectError::Compile {
                            span: Some(span),
                            message: format!("expected multiname operand for `{}`", ins.mnemonic),
                        });
                    }
                };
                match ins.mnemonic.as_str() {
                    "getsuper" => Avm2Op::GetSuper(mn),
                    "setsuper" => Avm2Op::SetSuper(mn),
                    "getdescendants" => Avm2Op::GetDescendants(mn),
                    "findpropglobalstrict" => Avm2Op::FindPropGlobalStrict(mn),
                    "findpropglobal" => Avm2Op::FindPropGlobal(mn),
                    "findpropstrict" => Avm2Op::FindPropStrict(mn),
                    "findproperty" => Avm2Op::FindProperty(mn),
                    "finddef" => Avm2Op::FindDef(mn),
                    "getlex" => Avm2Op::GetLex(mn),
                    "setproperty" => Avm2Op::SetProperty(mn),
                    "getproperty" => Avm2Op::GetProperty(mn),
                    "initproperty" => Avm2Op::InitProperty(mn),
                    "deleteproperty" => Avm2Op::DeleteProperty(mn),
                    "coerce" => Avm2Op::Coerce(mn),
                    "astype" => Avm2Op::AsType(mn),
                    _ => Avm2Op::IsType(mn),
                }
            }

            "callproperty" | "callpropvoid" | "callproplex" | "constructprop" | "callsuper"
            | "callsupervoid" => {
                let mn = match need_op(0)? {
                    RawOperand::Pool(pref) => self.resolve_raw_multiname(pref, false, span)?,
                    _ => {
                        return Err(DialectError::Compile {
                            span: Some(span),
                            message: format!("expected multiname operand for `{}`", ins.mnemonic),
                        });
                    }
                };
                let arg_count = get_u32(need_op(1)?)?;
                match ins.mnemonic.as_str() {
                    "callproperty" => Avm2Op::CallProperty {
                        multiname: mn,
                        arg_count,
                    },
                    "callpropvoid" => Avm2Op::CallPropVoid {
                        multiname: mn,
                        arg_count,
                    },
                    "callproplex" => Avm2Op::CallPropLex {
                        multiname: mn,
                        arg_count,
                    },
                    "constructprop" => Avm2Op::ConstructProp {
                        multiname: mn,
                        arg_count,
                    },
                    "callsuper" => Avm2Op::CallSuper {
                        multiname: mn,
                        arg_count,
                    },
                    _ => Avm2Op::CallSuperVoid {
                        multiname: mn,
                        arg_count,
                    },
                }
            }

            "newfunction" => Avm2Op::NewFunction(get_u32(need_op(0)?)?),
            "newclass" => Avm2Op::NewClass(get_u32(need_op(0)?)?),
            "newcatch" => {
                let raw_idx = get_u32(need_op(0)?)?;
                let mapped = if try_count > 0 && raw_idx < try_count {
                    base_exc_idx + raw_idx
                } else {
                    raw_idx
                };
                Avm2Op::NewCatch(mapped)
            }
            "call" => Avm2Op::Call(get_u32(need_op(0)?)?),
            "construct" => Avm2Op::Construct(get_u32(need_op(0)?)?),
            "constructsuper" => Avm2Op::ConstructSuper(get_u32(need_op(0)?)?),
            "applytype" => Avm2Op::ApplyType(get_u32(need_op(0)?)?),
            "newobject" => Avm2Op::NewObject(get_u32(need_op(0)?)?),
            "newarray" => Avm2Op::NewArray(get_u32(need_op(0)?)?),
            "callmethod" => Avm2Op::CallMethod {
                disp_id: get_u32(need_op(0)?)?,
                arg_count: get_u32(need_op(1)?)?,
            },
            "callstatic" => Avm2Op::CallStatic {
                method: get_u32(need_op(0)?)?,
                arg_count: get_u32(need_op(1)?)?,
            },
            "callinterface" => Avm2Op::CallInterface {
                method: get_u32(need_op(0)?)?,
                arg_count: get_u32(need_op(1)?)?,
            },
            "getscopeobject" => Avm2Op::GetScopeObject(get_u32(need_op(0)?)? as u8),
            "getouterscope" => Avm2Op::GetOuterScope(get_u32(need_op(0)?)?),
            "getslot" => Avm2Op::GetSlot(get_u32(need_op(0)?)?),
            "setslot" => Avm2Op::SetSlot(get_u32(need_op(0)?)?),
            "getglobalslot" => Avm2Op::GetGlobalSlot(get_u32(need_op(0)?)?),
            "setglobalslot" => Avm2Op::SetGlobalSlot(get_u32(need_op(0)?)?),
            "debugline" => Avm2Op::DebugLine(get_u32(need_op(0)?)?),
            "bkptline" => Avm2Op::BkptLine(get_u32(need_op(0)?)?),
            "debug" => {
                let debug_type = get_u32(need_op(0)?)? as u8;
                let name = match need_op(1)? {
                    RawOperand::Pool(RawPoolRef::PoolIndex(i)) => *i,
                    RawOperand::Pool(RawPoolRef::StringLit(s)) => {
                        self.abc.cpool_mut().intern_string(s.clone())?
                    }
                    _ => get_u32(need_op(1)?)?,
                };
                let reg = get_u32(need_op(2)?)? as u8;
                let extra = get_u32(need_op(3)?)?;
                Avm2Op::Debug {
                    debug_type,
                    name,
                    reg,
                    extra,
                }
            }
            other => {
                return Err(DialectError::Compile {
                    span: Some(span),
                    message: format!("unknown AVM2 mnemonic `{other}` in `raw_bytecode`"),
                });
            }
        };

        self.emit_op(op);
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Expression Emission
    // ------------------------------------------------------------------------

    fn emit_expr_stmt(&mut self, expr: &Expr) -> Result<(), DialectError> {
        match expr {
            Expr::SuperCall(args) => {
                self.emit_op(Avm2Op::GetLocal0);
                for a in args {
                    self.emit_expr(a)?;
                }
                self.emit_op(Avm2Op::ConstructSuper(args.len() as u32));
                self.super_constructed = true;
                Ok(())
            }
            Expr::SuperMethodCall { prop, args } => {
                self.emit_op(Avm2Op::GetLocal0);
                let mn = self.emit_prop_runtime_args_and_intern(prop, false)?;
                for a in args {
                    self.emit_expr(a)?;
                }
                self.emit_op(Avm2Op::CallSuperVoid {
                    multiname: mn,
                    arg_count: args.len() as u32,
                });
                Ok(())
            }
            Expr::Call { callee, args } => {
                // Use `callpropvoid` for clean package-qualified, member, or lexical void calls
                match callee.as_ref() {
                    Expr::Member { object, prop } => {
                        if let Some(res) = self.try_resolve_unshadowed_pkg_qname(callee) {
                            let mn = res?;
                            self.emit_op(Avm2Op::FindPropStrict(mn));
                            for a in args {
                                self.emit_expr(a)?;
                            }
                            self.emit_op(Avm2Op::CallPropVoid {
                                multiname: mn,
                                arg_count: args.len() as u32,
                            });
                            return Ok(());
                        }
                        let is_this = matches!(object.as_ref(), Expr::This);
                        self.emit_expr(object)?;
                        let mn = self.emit_prop_runtime_args_and_intern(prop, is_this)?;
                        for a in args {
                            self.emit_expr(a)?;
                        }
                        self.emit_op(Avm2Op::CallPropVoid {
                            multiname: mn,
                            arg_count: args.len() as u32,
                        });
                        Ok(())
                    }
                    Expr::Lexical(prop)
                        if !self.is_local_or_activation_var(prop) =>
                    {
                        let mn = self.emit_findprop_and_intern(prop, true)?;
                        for a in args {
                            self.emit_expr(a)?;
                        }
                        if self.is_outer_activation_ident(prop) {
                            self.emit_op(Avm2Op::CallPropLex {
                                multiname: mn,
                                arg_count: args.len() as u32,
                            });
                            self.emit_op(Avm2Op::Pop);
                        } else {
                            self.emit_op(Avm2Op::CallPropVoid {
                                multiname: mn,
                                arg_count: args.len() as u32,
                            });
                        }
                        Ok(())
                    }
                    _ => {
                        self.emit_expr(expr)?;
                        self.emit_op(Avm2Op::Pop);
                        Ok(())
                    }
                }
            }
            Expr::Assign { op, target, value } => {
                self.emit_assign(*op, target, value, false)?;
                Ok(())
            }
            Expr::Unary {
                op: UnaryOp::PreInc | UnaryOp::PostInc | UnaryOp::PreDec | UnaryOp::PostDec,
                expr: target,
            } => {
                let is_inc = matches!(expr, Expr::Unary { op: UnaryOp::PreInc | UnaryOp::PostInc, .. });
                self.emit_inc_dec(target, is_inc, true, false)?;
                Ok(())
            }
            Expr::Intrinsic {
                kind:
                    kind @ (IntrinsicKind::Si8
                    | IntrinsicKind::Si16
                    | IntrinsicKind::Si32
                    | IntrinsicKind::Sf32
                    | IntrinsicKind::Sf64
                    | IntrinsicKind::Sf32x4),
                args,
            } => {
                self.emit_alchemy_store(*kind, args)?;
                Ok(())
            }
            _ => {
                self.emit_expr(expr)?;
                self.emit_op(Avm2Op::Pop);
                Ok(())
            }
        }
    }

    fn emit_expr(&mut self, expr: &Expr) -> Result<(), DialectError> {
        match expr {
            Expr::Int(v) => self.emit_push_int(*v),
            Expr::Uint(v) => {
                let idx = self.abc.cpool_mut().intern_uint(*v)?;
                self.emit_op(Avm2Op::PushUint(idx));
                Ok(())
            }
            Expr::Double(bits) => {
                let idx = self.abc.cpool_mut().intern_double_bits(*bits)?;
                self.emit_op(Avm2Op::PushDouble(idx));
                Ok(())
            }
            Expr::String(s) => {
                let idx = self.abc.cpool_mut().intern_string(s.clone())?;
                self.emit_op(Avm2Op::PushString(idx));
                Ok(())
            }
            Expr::Bool(true) => {
                self.emit_op(Avm2Op::PushTrue);
                Ok(())
            }
            Expr::Bool(false) => {
                self.emit_op(Avm2Op::PushFalse);
                Ok(())
            }
            Expr::Null => {
                self.emit_op(Avm2Op::PushNull);
                Ok(())
            }
            Expr::Undefined => {
                self.emit_op(Avm2Op::PushUndefined);
                Ok(())
            }
            Expr::Nan => {
                self.emit_op(Avm2Op::PushNan);
                Ok(())
            }
            Expr::NamespaceRef(ns_id) => {
                check_ns_bound(&self.abc.cpool, *ns_id, SourceSpan::default())?;
                self.emit_op(Avm2Op::PushNamespace(*ns_id));
                Ok(())
            }
            Expr::This => {
                self.emit_op(Avm2Op::GetLocal0);
                Ok(())
            }
            Expr::Local(id) => self.emit_load_ident(&id.raw, id.span),
            Expr::Lexical(prop) => {
                if let PropName::Ident {
                    ns: PropQualifier::None,
                    is_attr: false,
                    name,
                } = prop
                {
                    if self.vars.contains_key(&name.raw) {
                        return self.emit_load_ident(&name.raw, name.span);
                    }
                }
                let has_rt = prop_has_runtime_args(prop);
                if has_rt {
                    let mn = self.emit_findprop_and_intern(prop, true)?;
                    self.emit_op(Avm2Op::GetProperty(mn));
                } else {
                    let mn = self.intern_lexical_prop_name(prop)?;
                    self.emit_op(Avm2Op::GetLex(mn));
                }
                Ok(())
            }
            Expr::ArrayLit(elems) => {
                for el in elems {
                    self.emit_expr(el)?;
                }
                self.emit_op(Avm2Op::NewArray(elems.len() as u32));
                Ok(())
            }
            Expr::ObjectLit(pairs) => {
                for (k, v) in pairs {
                    match k {
                        ObjectKey::Ident(id) => {
                            let sidx = self.abc.cpool_mut().intern_string(id.raw.clone())?;
                            self.emit_op(Avm2Op::PushString(sidx));
                        }
                        ObjectKey::String(s) => {
                            let sidx = self.abc.cpool_mut().intern_string(s.clone())?;
                            self.emit_op(Avm2Op::PushString(sidx));
                        }
                        ObjectKey::Int(n) => {
                            let sidx = self.abc.cpool_mut().intern_string(n.to_string())?;
                            self.emit_op(Avm2Op::PushString(sidx));
                        }
                        ObjectKey::Double(bits) => {
                            let sidx = self
                                .abc
                                .cpool_mut()
                                .intern_string(f64::from_bits(*bits).to_string())?;
                            self.emit_op(Avm2Op::PushString(sidx));
                        }
                        ObjectKey::Computed(ke) => {
                            self.emit_expr(ke)?;
                            self.emit_op(Avm2Op::ConvertS);
                        }
                    }
                    self.emit_expr(v)?;
                }
                self.emit_op(Avm2Op::NewObject(pairs.len() as u32));
                Ok(())
            }
            Expr::VectorLit { elem_ty, elems } => {
                let vec_mn = self.abc.cpool_mut().intern_qname(
                    NamespaceKind::PackageNamespace,
                    "__AS3__.vec",
                    "Vector",
                )?;
                self.emit_op(Avm2Op::GetLex(vec_mn));
                self.emit_runtime_type_arg(elem_ty)?;
                self.emit_op(Avm2Op::ApplyType(1));
                self.emit_push_int(elems.len() as i32)?;
                self.emit_op(Avm2Op::Construct(1));
                let ns_set = self.env.intern_open_ns_set(self.abc.cpool_mut())?;
                let idx_mn = self
                    .abc
                    .cpool_mut()
                    .intern_multiname(MultinameInfo::MultinameL { ns_set })?;
                for (i, el) in elems.iter().enumerate() {
                    self.emit_op(Avm2Op::Dup);
                    self.emit_push_int(i as i32)?;
                    self.emit_expr(el)?;
                    self.emit_op(Avm2Op::SetProperty(idx_mn));
                }
                Ok(())
            }
            Expr::Function(closure) => self.emit_closure(closure),
            Expr::Member { object, prop } => {
                // Check unshadowed package-qualified class ref (`flash.events.Event`) FIRST!
                if let Some(res) = self.try_resolve_unshadowed_pkg_qname(expr) {
                    let mn = res?;
                    self.emit_op(Avm2Op::GetLex(mn));
                    return Ok(());
                }
                let is_this = matches!(object.as_ref(), Expr::This);
                self.emit_expr(object)?;
                let mn = self.emit_prop_runtime_args_and_intern(prop, is_this)?;
                self.emit_op(Avm2Op::GetProperty(mn));
                Ok(())
            }
            Expr::Descendants { object, prop } => {
                self.emit_expr(object)?;
                let mn = self.emit_prop_runtime_args_and_intern(prop, false)?;
                self.emit_op(Avm2Op::GetDescendants(mn));
                Ok(())
            }
            Expr::SuperMember(prop) => {
                self.emit_op(Avm2Op::GetLocal0);
                let mn = self.emit_prop_runtime_args_and_intern(prop, false)?;
                self.emit_op(Avm2Op::GetSuper(mn));
                Ok(())
            }
            Expr::SuperCall(args) => {
                self.emit_op(Avm2Op::GetLocal0);
                for a in args {
                    self.emit_expr(a)?;
                }
                self.emit_op(Avm2Op::ConstructSuper(args.len() as u32));
                self.super_constructed = true;
                self.emit_op(Avm2Op::PushUndefined);
                Ok(())
            }
            Expr::SuperMethodCall { prop, args } => {
                self.emit_op(Avm2Op::GetLocal0);
                let mn = self.emit_prop_runtime_args_and_intern(prop, false)?;
                for a in args {
                    self.emit_expr(a)?;
                }
                self.emit_op(Avm2Op::CallSuper {
                    multiname: mn,
                    arg_count: args.len() as u32,
                });
                Ok(())
            }
            Expr::Call { callee, args } => {
                match callee.as_ref() {
                    Expr::Member { object, prop } => {
                        if let Some(res) = self.try_resolve_unshadowed_pkg_qname(callee) {
                            let mn = res?;
                            self.emit_op(Avm2Op::FindPropStrict(mn));
                            for a in args {
                                self.emit_expr(a)?;
                            }
                            self.emit_op(Avm2Op::CallProperty {
                                multiname: mn,
                                arg_count: args.len() as u32,
                            });
                            return Ok(());
                        }
                        let is_this = matches!(object.as_ref(), Expr::This);
                        self.emit_expr(object)?;
                        let mn = self.emit_prop_runtime_args_and_intern(prop, is_this)?;
                        for a in args {
                            self.emit_expr(a)?;
                        }
                        self.emit_op(Avm2Op::CallProperty {
                            multiname: mn,
                            arg_count: args.len() as u32,
                        });
                    }
                    Expr::Lexical(prop) if !self.is_local_or_activation_var(prop) => {
                        if args.len() == 1
                            && matches!(
                                prop,
                                PropName::Ident {
                                    ns: PropQualifier::None,
                                    is_attr: false,
                                    name,
                                } if name.as_str() == "Object" && !self.is_root_ident_shadowed(name)
                            )
                        {
                            let mn = self.abc.cpool_mut().intern_qname(
                                NamespaceKind::PackageNamespace,
                                "",
                                "Object",
                            )?;
                            self.emit_op(Avm2Op::FindPropStrict(mn));
                            self.emit_expr(&args[0])?;
                            self.emit_op(Avm2Op::CallPropLex {
                                multiname: mn,
                                arg_count: 1,
                            });
                        } else {
                            let mn = self.emit_findprop_and_intern(prop, true)?;
                            for a in args {
                                self.emit_expr(a)?;
                            }
                            if self.is_outer_activation_ident(prop) {
                                self.emit_op(Avm2Op::CallPropLex {
                                    multiname: mn,
                                    arg_count: args.len() as u32,
                                });
                            } else {
                                self.emit_op(Avm2Op::CallProperty {
                                    multiname: mn,
                                    arg_count: args.len() as u32,
                                });
                            }
                        }
                    }
                    _ => {
                        self.emit_expr(callee)?;
                        self.emit_op(Avm2Op::PushNull);
                        for a in args {
                            self.emit_expr(a)?;
                        }
                        self.emit_op(Avm2Op::Call(args.len() as u32));
                    }
                }
                Ok(())
            }
            Expr::New { callee, args } => {
                if let Some(res) = self.try_resolve_unshadowed_pkg_qname(callee) {
                    let mn = res?;
                    self.emit_op(Avm2Op::FindPropStrict(mn));
                    for a in args {
                        self.emit_expr(a)?;
                    }
                    self.emit_op(Avm2Op::ConstructProp {
                        multiname: mn,
                        arg_count: args.len() as u32,
                    });
                    return Ok(());
                }
                match callee.as_ref() {
                    Expr::Lexical(prop) if !self.is_local_or_activation_var(prop) => {
                        let mn = self.emit_findprop_and_intern(prop, true)?;
                        for a in args {
                            self.emit_expr(a)?;
                        }
                        self.emit_op(Avm2Op::ConstructProp {
                            multiname: mn,
                            arg_count: args.len() as u32,
                        });
                    }
                    Expr::Member { object, prop } => {
                        let is_this = matches!(object.as_ref(), Expr::This);
                        self.emit_expr(object)?;
                        let mn = self.emit_prop_runtime_args_and_intern(prop, is_this)?;
                        for a in args {
                            self.emit_expr(a)?;
                        }
                        self.emit_op(Avm2Op::ConstructProp {
                            multiname: mn,
                            arg_count: args.len() as u32,
                        });
                    }
                    _ => {
                        self.emit_expr(callee)?;
                        for a in args {
                            self.emit_expr(a)?;
                        }
                        self.emit_op(Avm2Op::Construct(args.len() as u32));
                    }
                }
                Ok(())
            }
            Expr::ApplyType { base, params } => {
                self.emit_expr(base)?;
                for p in params {
                    self.emit_runtime_type_arg(p)?;
                }
                self.emit_op(Avm2Op::ApplyType(params.len() as u32));
                Ok(())
            }
            Expr::Unary { op, expr } => match op {
                UnaryOp::Neg => {
                    self.emit_expr(expr)?;
                    self.emit_op(Avm2Op::Negate);
                    Ok(())
                }
                UnaryOp::Pos => {
                    self.emit_expr(expr)?;
                    self.emit_op(Avm2Op::ConvertD);
                    Ok(())
                }
                UnaryOp::Not => {
                    self.emit_expr(expr)?;
                    self.emit_op(Avm2Op::Not);
                    Ok(())
                }
                UnaryOp::BitNot => {
                    self.emit_expr(expr)?;
                    self.emit_op(Avm2Op::BitNot);
                    Ok(())
                }
                UnaryOp::TypeOf => {
                    self.emit_expr(expr)?;
                    self.emit_op(Avm2Op::TypeOf);
                    Ok(())
                }
                UnaryOp::Void => {
                    self.emit_expr(expr)?;
                    self.emit_op(Avm2Op::Pop);
                    self.emit_op(Avm2Op::PushUndefined);
                    Ok(())
                }
                UnaryOp::PreInc => self.emit_inc_dec(expr, true, true, true),
                UnaryOp::PreDec => self.emit_inc_dec(expr, false, true, true),
                UnaryOp::PostInc => self.emit_inc_dec(expr, true, false, true),
                UnaryOp::PostDec => self.emit_inc_dec(expr, false, false, true),
            },
            Expr::Delete(target) => match target.as_ref() {
                Expr::Member { object, prop } => {
                    let is_this = matches!(object.as_ref(), Expr::This);
                    self.emit_expr(object)?;
                    let mn = self.emit_prop_runtime_args_and_intern(prop, is_this)?;
                    self.emit_op(Avm2Op::DeleteProperty(mn));
                    Ok(())
                }
                Expr::Lexical(prop) => {
                    let mn = self.emit_findprop_and_intern(prop, false)?;
                    self.emit_op(Avm2Op::DeleteProperty(mn));
                    Ok(())
                }
                _ => {
                    self.emit_expr(target)?;
                    self.emit_op(Avm2Op::Pop);
                    self.emit_op(Avm2Op::PushTrue);
                    Ok(())
                }
            },
            Expr::Binary {
                op: BinaryOp::LogicalAnd,
                lhs,
                rhs,
            } => {
                // Flatten left-associative `&&` spine iteratively for O(1) call-stack depth
                let mut rhs_terms: Vec<&Expr> = vec![rhs.as_ref()];
                let mut cur_lhs = lhs.as_ref();
                while let Expr::Binary {
                    op: BinaryOp::LogicalAnd,
                    lhs: l2,
                    rhs: r2,
                } = cur_lhs
                {
                    rhs_terms.push(r2.as_ref());
                    cur_lhs = l2.as_ref();
                }
                let l_end = self.new_label();
                self.emit_expr(cur_lhs)?;
                for term in rhs_terms.into_iter().rev() {
                    self.emit_op(Avm2Op::Dup);
                    self.emit_op(Avm2Op::ConvertB);
                    self.emit_if_false(l_end);
                    self.emit_op(Avm2Op::Pop);
                    self.emit_expr(term)?;
                }
                self.bind_label(l_end);
                Ok(())
            }
            Expr::Binary {
                op: BinaryOp::LogicalOr,
                lhs,
                rhs,
            } => {
                // Flatten left-associative `||` spine iteratively for O(1) call-stack depth
                let mut rhs_terms: Vec<&Expr> = vec![rhs.as_ref()];
                let mut cur_lhs = lhs.as_ref();
                while let Expr::Binary {
                    op: BinaryOp::LogicalOr,
                    lhs: l2,
                    rhs: r2,
                } = cur_lhs
                {
                    rhs_terms.push(r2.as_ref());
                    cur_lhs = l2.as_ref();
                }
                let l_end = self.new_label();
                self.emit_expr(cur_lhs)?;
                for term in rhs_terms.into_iter().rev() {
                    self.emit_op(Avm2Op::Dup);
                    self.emit_op(Avm2Op::ConvertB);
                    self.emit_if_true(l_end);
                    self.emit_op(Avm2Op::Pop);
                    self.emit_expr(term)?;
                }
                self.bind_label(l_end);
                Ok(())
            }
            Expr::Binary { op, lhs, rhs } => {
                // Flatten left-associative non-short-circuit binary spine (e.g. 1,000-term string `+`)
                let mut spine: Vec<(BinaryOp, &Expr)> = vec![(*op, rhs.as_ref())];
                let mut cur_lhs = lhs.as_ref();
                while let Expr::Binary {
                    op: child_op,
                    lhs: l2,
                    rhs: r2,
                } = cur_lhs
                {
                    if matches!(child_op, BinaryOp::LogicalAnd | BinaryOp::LogicalOr) {
                        break;
                    }
                    spine.push((*child_op, r2.as_ref()));
                    cur_lhs = l2.as_ref();
                }
                self.emit_expr(cur_lhs)?;
                for (bin_op, r_expr) in spine.into_iter().rev() {
                    self.emit_expr(r_expr)?;
                    match bin_op {
                        BinaryOp::Add => self.emit_op(Avm2Op::Add),
                        BinaryOp::Sub => self.emit_op(Avm2Op::Subtract),
                        BinaryOp::Mul => self.emit_op(Avm2Op::Multiply),
                        BinaryOp::Div => self.emit_op(Avm2Op::Divide),
                        BinaryOp::Mod => self.emit_op(Avm2Op::Modulo),
                        BinaryOp::Shl => self.emit_op(Avm2Op::LShift),
                        BinaryOp::Shr => self.emit_op(Avm2Op::RShift),
                        BinaryOp::UShr => self.emit_op(Avm2Op::URShift),
                        BinaryOp::BitAnd => self.emit_op(Avm2Op::BitAnd),
                        BinaryOp::BitOr => self.emit_op(Avm2Op::BitOr),
                        BinaryOp::BitXor => self.emit_op(Avm2Op::BitXor),
                        BinaryOp::Eq => self.emit_op(Avm2Op::Equals),
                        BinaryOp::Ne => {
                            self.emit_op(Avm2Op::Equals);
                            self.emit_op(Avm2Op::Not);
                        }
                        BinaryOp::StrictEq => self.emit_op(Avm2Op::StrictEquals),
                        BinaryOp::StrictNe => {
                            self.emit_op(Avm2Op::StrictEquals);
                            self.emit_op(Avm2Op::Not);
                        }
                        BinaryOp::Lt => self.emit_op(Avm2Op::LessThan),
                        BinaryOp::Le => self.emit_op(Avm2Op::LessEquals),
                        BinaryOp::Gt => self.emit_op(Avm2Op::GreaterThan),
                        BinaryOp::Ge => self.emit_op(Avm2Op::GreaterEquals),
                        BinaryOp::In => self.emit_op(Avm2Op::In),
                        BinaryOp::InstanceOf => self.emit_op(Avm2Op::InstanceOf),
                        BinaryOp::LogicalAnd | BinaryOp::LogicalOr => unreachable!(),
                    }
                }
                Ok(())
            }
            Expr::IsType { expr, ty } => {
                self.emit_expr(expr)?;
                if matches!(ty, TypeRef::Parameterized { .. }) {
                    self.emit_runtime_type_arg(ty)?;
                    self.emit_op(Avm2Op::IsTypeLate);
                } else if self.try_emit_shadowed_runtime_type_ref(ty)? {
                    self.emit_op(Avm2Op::IsTypeLate);
                } else {
                    let mn = self
                        .env
                        .intern_type_ref_with(self.abc.cpool_mut(), ty, self.hierarchy)?;
                    if mn == 0 {
                        self.emit_op(Avm2Op::Pop);
                        self.emit_op(Avm2Op::PushTrue);
                    } else {
                        self.emit_op(Avm2Op::IsType(mn));
                    }
                }
                Ok(())
            }
            Expr::AsType { expr, ty } => {
                self.emit_expr(expr)?;
                if matches!(ty, TypeRef::Parameterized { .. }) {
                    self.emit_runtime_type_arg(ty)?;
                    self.emit_op(Avm2Op::AsTypeLate);
                } else if self.try_emit_shadowed_runtime_type_ref(ty)? {
                    self.emit_op(Avm2Op::AsTypeLate);
                } else {
                    let mn = self
                        .env
                        .intern_type_ref_with(self.abc.cpool_mut(), ty, self.hierarchy)?;
                    if mn != 0 {
                        self.emit_op(Avm2Op::AsType(mn));
                    }
                }
                Ok(())
            }
            Expr::IsLate { lhs, rhs } => {
                self.emit_expr(lhs)?;
                self.emit_expr(rhs)?;
                self.emit_op(Avm2Op::IsTypeLate);
                Ok(())
            }
            Expr::AsLate { lhs, rhs } => {
                self.emit_expr(lhs)?;
                self.emit_expr(rhs)?;
                self.emit_op(Avm2Op::AsTypeLate);
                Ok(())
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                let l_else = self.new_label();
                let l_end = self.new_label();
                self.emit_jump_if_false(cond, l_else)?;
                self.emit_expr(then_expr)?;
                self.emit_jump(l_end);
                self.bind_label(l_else);
                self.emit_expr(else_expr)?;
                self.bind_label(l_end);
                Ok(())
            }
            Expr::Assign { op, target, value } => self.emit_assign(*op, target, value, true),
            Expr::Comma(es) => {
                if es.is_empty() {
                    self.emit_op(Avm2Op::PushUndefined);
                    return Ok(());
                }
                for e in &es[..es.len() - 1] {
                    self.emit_expr_stmt(e)?;
                }
                self.emit_expr(es.last().unwrap())
            }
            Expr::Coerce { ty, expr } => self.emit_explicit_convert(ty, expr),
            Expr::Intrinsic { kind, args } => self.emit_intrinsic_expr(*kind, args),
        }
    }

    fn emit_runtime_type_arg(&mut self, ty: &TypeRef) -> Result<(), DialectError> {
        match ty {
            TypeRef::Any => {
                self.emit_op(Avm2Op::PushNull);
                Ok(())
            }
            TypeRef::Parameterized { base, params } => {
                self.emit_runtime_type_arg(base)?;
                for p in params {
                    self.emit_runtime_type_arg(p)?;
                }
                self.emit_op(Avm2Op::ApplyType(params.len() as u32));
                Ok(())
            }
            _ => {
                let mn = self
                    .env
                    .intern_type_ref_with(self.abc.cpool_mut(), ty, self.hierarchy)?;
                if mn == 0 {
                    self.emit_op(Avm2Op::PushNull);
                } else {
                    self.emit_op(Avm2Op::GetLex(mn));
                }
                Ok(())
            }
        }
    }

    fn try_emit_shadowed_runtime_type_ref(&mut self, ty: &TypeRef) -> Result<bool, DialectError> {
        let TypeRef::Named {
            parts,
            ns_anchor: None,
            mn_anchor: None,
        } = ty
        else {
            return Ok(false);
        };
        let Some(first) = parts.first() else {
            return Ok(false);
        };
        let is_shadowed = self.vars.contains_key(&first.raw)
            || self.outer_activation_vars.contains(&first.raw)
            || self.env.member_traits.contains_key(&first.raw);
        if !is_shadowed {
            return Ok(false);
        }
        if self.vars.contains_key(&first.raw) {
            self.emit_load_ident(&first.raw, first.span)?;
        } else {
            let prop = PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name: first.clone(),
            };
            let mn = self.intern_lexical_prop_name(&prop)?;
            self.emit_op(Avm2Op::GetLex(mn));
        }
        for seg in &parts[1..] {
            let prop = PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name: seg.clone(),
            };
            let mn = self.emit_prop_runtime_args_and_intern(&prop, false)?;
            self.emit_op(Avm2Op::GetProperty(mn));
        }
        Ok(true)
    }

    fn emit_intrinsic_expr(
        &mut self,
        kind: IntrinsicKind,
        args: &[Expr],
    ) -> Result<(), DialectError> {
        match kind {
            IntrinsicKind::Si8
            | IntrinsicKind::Si16
            | IntrinsicKind::Si32
            | IntrinsicKind::Sf32
            | IntrinsicKind::Sf64
            | IntrinsicKind::Sf32x4 => {
                self.emit_alchemy_store(kind, args)?;
                self.emit_op(Avm2Op::PushUndefined);
                Ok(())
            }
            IntrinsicKind::Li8
            | IntrinsicKind::Li16
            | IntrinsicKind::Li32
            | IntrinsicKind::Lf32
            | IntrinsicKind::Lf64
            | IntrinsicKind::Lf32x4
            | IntrinsicKind::Sxi1
            | IntrinsicKind::Sxi8
            | IntrinsicKind::Sxi16 => {
                if let Some(a0) = args.first() {
                    self.emit_expr(a0)?;
                    self.emit_op(Avm2Op::ConvertI);
                } else {
                    self.emit_op(Avm2Op::PushByte(0));
                }
                let op = match kind {
                    IntrinsicKind::Li8 => Avm2Op::Li8,
                    IntrinsicKind::Li16 => Avm2Op::Li16,
                    IntrinsicKind::Li32 => Avm2Op::Li32,
                    IntrinsicKind::Lf32 => Avm2Op::Lf32,
                    IntrinsicKind::Lf64 => Avm2Op::Lf64,
                    IntrinsicKind::Lf32x4 => Avm2Op::Lf32x4,
                    IntrinsicKind::Sxi1 => Avm2Op::Sxi1,
                    IntrinsicKind::Sxi8 => Avm2Op::Sxi8,
                    _ => Avm2Op::Sxi16,
                };
                self.emit_op(op);
                Ok(())
            }
            IntrinsicKind::EscXElem | IntrinsicKind::EscXAttr | IntrinsicKind::CheckFilter => {
                if let Some(a0) = args.first() {
                    self.emit_expr(a0)?;
                } else {
                    self.emit_op(Avm2Op::PushUndefined);
                }
                self.emit_op(match kind {
                    IntrinsicKind::EscXElem => Avm2Op::EscXElem,
                    IntrinsicKind::EscXAttr => Avm2Op::EscXAttr,
                    _ => Avm2Op::CheckFilter,
                });
                Ok(())
            }
            IntrinsicKind::GetOuterScope => {
                let d = match args.first() {
                    Some(Expr::Int(v)) => (*v).max(0) as u32,
                    _ => 0,
                };
                self.emit_op(Avm2Op::GetOuterScope(d));
                Ok(())
            }
            IntrinsicKind::FindPropStrict | IntrinsicKind::FindProperty => {
                let is_strict = kind == IntrinsicKind::FindPropStrict;
                if let Some(a0) = args.first() {
                    if let Some(res) = self.try_resolve_unshadowed_pkg_qname(a0) {
                        let mn = res?;
                        self.emit_op(if is_strict {
                            Avm2Op::FindPropStrict(mn)
                        } else {
                            Avm2Op::FindProperty(mn)
                        });
                        return Ok(());
                    }
                    match a0 {
                        Expr::Lexical(prop) => {
                            let _ = self.emit_findprop_and_intern(prop, is_strict)?;
                            return Ok(());
                        }
                        Expr::String(s) => {
                            let prop = PropName::simple(s.clone());
                            let _ = self.emit_findprop_and_intern(&prop, is_strict)?;
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                self.emit_op(Avm2Op::GetGlobalScope);
                Ok(())
            }
            IntrinsicKind::CoerceS => {
                if let Some(a0) = args.first() {
                    self.emit_expr(a0)?;
                } else {
                    self.emit_op(Avm2Op::PushNull);
                }
                self.emit_op(Avm2Op::CoerceS);
                Ok(())
            }
            IntrinsicKind::HasNext2 => {
                let obj_arg = args.first().ok_or_else(|| DialectError::Compile {
                    span: None,
                    message: "__hasnext2 requires (obj, idx) arguments".to_owned(),
                })?;
                let idx_arg = args.get(1).ok_or_else(|| DialectError::Compile {
                    span: None,
                    message: "__hasnext2 requires (obj, idx) arguments".to_owned(),
                })?;
                fn extract_local_ident(e: &Expr) -> Option<&AbcString> {
                    match e {
                        Expr::Local(id) => Some(&id.raw),
                        Expr::Lexical(PropName::Ident {
                            ns: PropQualifier::None,
                            is_attr: false,
                            name,
                        }) => Some(&name.raw),
                        _ => None,
                    }
                }
                if let (Some(obj_name), Some(idx_name)) =
                    (extract_local_ident(obj_arg), extract_local_ident(idx_arg))
                {
                    if let (
                        Some(VarStorage::LocalReg {
                            reg: obj_reg,
                            ty: obj_ty,
                        }),
                        Some(VarStorage::LocalReg { reg: idx_reg, .. }),
                    ) = (self.vars.get(obj_name).cloned(), self.vars.get(idx_name).cloned())
                    {
                        if obj_reg != idx_reg
                            && (obj_ty.is_any() || obj_ty.simple_name() == Some("Object"))
                        {
                            self.emit_get_local(idx_reg);
                            self.emit_op(Avm2Op::ConvertI);
                            self.emit_set_local(idx_reg);
                            self.emit_op(Avm2Op::HasNext2 {
                                object_reg: obj_reg,
                                index_reg: idx_reg,
                            });
                            return Ok(());
                        }
                    }
                }
                let tmp_obj = self.acquire_temp_reg(false);
                let tmp_idx = self.acquire_temp_reg(true);
                self.emit_expr(obj_arg)?;
                self.emit_op(Avm2Op::CoerceA);
                self.emit_set_local(tmp_obj);
                self.emit_expr(idx_arg)?;
                self.emit_op(Avm2Op::ConvertI);
                self.emit_set_local(tmp_idx);
                self.emit_op(Avm2Op::HasNext2 {
                    object_reg: tmp_obj,
                    index_reg: tmp_idx,
                });
                let res_reg = self.acquire_temp_reg(false);
                self.emit_set_local(res_reg);
                self.emit_assign_from_local(obj_arg, tmp_obj)?;
                self.emit_assign_from_local(idx_arg, tmp_idx)?;
                self.emit_get_local(res_reg);
                self.emit_op(Avm2Op::ConvertB);
                self.release_temp_reg(res_reg, false);
                self.release_temp_reg(tmp_idx, true);
                self.release_temp_reg(tmp_obj, false);
                Ok(())
            }
            IntrinsicKind::NextName | IntrinsicKind::NextValue | IntrinsicKind::HasNext => {
                if let Some(a0) = args.first() {
                    self.emit_expr(a0)?;
                } else {
                    self.emit_op(Avm2Op::PushNull);
                }
                if let Some(a1) = args.get(1) {
                    self.emit_expr(a1)?;
                    self.emit_op(Avm2Op::ConvertI);
                } else {
                    self.emit_op(Avm2Op::PushByte(0));
                }
                self.emit_op(match kind {
                    IntrinsicKind::NextName => Avm2Op::NextName,
                    IntrinsicKind::NextValue => Avm2Op::NextValue,
                    _ => Avm2Op::HasNext,
                });
                Ok(())
            }
        }
    }

    fn emit_alchemy_store(&mut self, kind: IntrinsicKind, args: &[Expr]) -> Result<(), DialectError> {
        // AVM2 stack order: [..., value, addr] (`addr` on top!)
        let val = args.first().ok_or_else(|| DialectError::Compile {
            span: None,
            message: format!("{} requires (val, addr)", kind.as_name()),
        })?;
        let addr = args.get(1).ok_or_else(|| DialectError::Compile {
            span: None,
            message: format!("{} requires (val, addr)", kind.as_name()),
        })?;
        self.emit_expr(val)?;
        match kind {
            IntrinsicKind::Si8 | IntrinsicKind::Si16 | IntrinsicKind::Si32 => {
                self.emit_op(Avm2Op::ConvertI);
            }
            IntrinsicKind::Sf32 | IntrinsicKind::Sf64 => {
                self.emit_op(Avm2Op::ConvertD);
            }
            _ => {}
        }
        self.emit_expr(addr)?;
        self.emit_op(Avm2Op::ConvertI);
        self.emit_op(match kind {
            IntrinsicKind::Si8 => Avm2Op::Si8,
            IntrinsicKind::Si16 => Avm2Op::Si16,
            IntrinsicKind::Si32 => Avm2Op::Si32,
            IntrinsicKind::Sf32 => Avm2Op::Sf32,
            IntrinsicKind::Sf64 => Avm2Op::Sf64,
            _ => Avm2Op::Sf32x4,
        });
        Ok(())
    }

    fn emit_closure(&mut self, c: &ClosureExpr) -> Result<(), DialectError> {
        let child_method_idx = self.abc.methods.len() as u32;
        let child_init_scope_depth = self
            .init_scope_depth
            .saturating_add(self.active_scopes.len() as u32);
        let cname = c
            .name
            .as_ref()
            .map(|id| id.raw.clone())
            .unwrap_or_else(|| AbcString::from_utf8(""));
        let is_void = c.return_type.is_void();

        let (flags, method_info) = build_method_info(
            self.abc,
            cname,
            &c.params,
            c.rest_param.as_ref(),
            &c.return_type,
            &c.body,
            false,
            &self.env,
            self.hierarchy,
        )?;

        let mut child_outer = self.outer_activation_vars.clone();
        for (vname, storage) in &self.vars {
            if matches!(storage, VarStorage::ActivationSlot { .. }) {
                child_outer.insert(vname.clone());
            }
        }
        let mut named_closure_bind: Option<(u32, u32)> = None;
        if let Some(ref self_id) = c.name {
            let shadowed_by_param = c.params.iter().any(|p| p.name.raw == self_id.raw)
                || c.rest_param
                    .as_ref()
                    .is_some_and(|rp| rp.raw == self_id.raw);
            if !self_id.as_str().is_empty()
                && !shadowed_by_param
                && !self.vars.contains_key(&self_id.raw)
                && !self.outer_activation_vars.contains(&self_id.raw)
            {
                if let Some(act_reg) = self.activation_reg {
                    let slot_id =
                        self.alloc_activation_slot(&self_id.raw, &TypeRef::simple("Function"))?;
                    child_outer.insert(self_id.raw.clone());
                    named_closure_bind = Some((act_reg, slot_id));
                }
            }
        }

        let out = compile_body_common(
            self.abc,
            child_method_idx,
            method_info,
            flags,
            &c.params,
            c.rest_param.as_ref(),
            &c.return_type,
            &c.body,
            &[],
            false,
            MethodInitRole::None,
            is_void,
            self.is_static,
            true,
            &self.env,
            child_init_scope_depth,
            &child_outer,
            self.hierarchy,
            self.movie_alias,
        )?;

        self.abc.methods[child_method_idx as usize] = Arc::new(out.method_info);
        self.abc.bodies.push(Arc::new(out.body_slot));
        self.abc.structure_dirty = true;
        self.emit_op(Avm2Op::NewFunction(child_method_idx));
        if let Some((act_reg, slot_id)) = named_closure_bind {
            self.emit_op(Avm2Op::Dup);
            self.emit_get_local(act_reg);
            self.emit_op(Avm2Op::Swap);
            self.emit_op(Avm2Op::SetSlot(slot_id));
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Variable, Property, Assignment, Increment & Branch Helpers
    // ------------------------------------------------------------------------

    fn is_outer_activation_ident(&self, prop: &PropName) -> bool {
        matches!(
            prop,
            PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name,
            } if self.outer_activation_vars.contains(&name.raw)
        )
    }

    fn emit_explicit_convert(&mut self, ty: &TypeRef, expr: &Expr) -> Result<(), DialectError> {
        match ty.simple_name() {
            Some("String") => {
                self.emit_expr(expr)?;
                self.emit_op(Avm2Op::ConvertS);
                Ok(())
            }
            _ => {
                self.emit_expr(expr)?;
                self.emit_coerce_for_type(ty)
            }
        }
    }

    fn should_emit_init_property_for_member(&self, object: &Expr, prop: &PropName) -> bool {
        let PropName::Ident { name, .. } = prop else {
            return false;
        };
        match self.init_role {
            MethodInitRole::InstanceCtor => {
                matches!(object, Expr::This) && self.env.is_own_class_const(&name.raw, false)
            }
            MethodInitRole::ClassCinit => {
                let is_own_cls = matches!(object, Expr::This)
                    || matches!(
                        object,
                        Expr::Lexical(PropName::Ident { name: oname, .. })
                            if self.env.class_name.as_ref() == Some(&oname.raw)
                    );
                is_own_cls && self.env.is_own_class_const(&name.raw, true)
            }
            MethodInitRole::ScriptSinit => {
                matches!(object, Expr::This) && self.env.own_script_consts.contains(&name.raw)
            }
            MethodInitRole::None => false,
        }
    }

    fn should_emit_init_property_for_lexical(&self, prop: &PropName) -> bool {
        let PropName::Ident { name, .. } = prop else {
            return false;
        };
        match self.init_role {
            MethodInitRole::InstanceCtor => self.env.is_own_class_const(&name.raw, false),
            MethodInitRole::ClassCinit => self.env.is_own_class_const(&name.raw, true),
            MethodInitRole::ScriptSinit => self.env.own_script_consts.contains(&name.raw),
            MethodInitRole::None => false,
        }
    }

    fn is_local_or_activation_var(&self, prop: &PropName) -> bool {
        matches!(
            prop,
            PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name,
            } if self.vars.contains_key(&name.raw)
        )
    }

    fn is_root_ident_shadowed(&self, root: &Ident) -> bool {
        if self.vars.contains_key(&root.raw)
            || self.outer_activation_vars.contains(&root.raw)
            || self.env.imported_classes.contains_key(root.as_str())
            || self.env.unit_private_defs.contains_key(&root.raw)
        {
            return true;
        }
        self.env
            .member_traits
            .get(&root.raw)
            .is_some_and(|entries| entries.iter().any(|e| !self.is_static || e.is_static))
    }

    fn try_resolve_unshadowed_pkg_qname(
        &mut self,
        expr: &Expr,
    ) -> Option<Result<u32, DialectError>> {
        let root = extract_dotted_chain_root(expr)?;
        if self.is_root_ident_shadowed(root) {
            return None;
        }
        let (pkg, last) = self
            .env
            .match_pkg_qualified_qname_with(expr, self.hierarchy)?;
        let last_raw = last.raw.clone();
        let pool = self.abc.cpool_mut();
        Some((|| {
            let uri_idx = pool.intern_string_str(&pkg)?;
            let ns_idx = pool.intern_namespace(NamespaceInfo {
                kind: NamespaceKind::PackageNamespace,
                name: uri_idx,
            })?;
            let name_idx = pool.intern_string(last_raw)?;
            Ok(pool.intern_multiname(MultinameInfo::QName {
                ns: ns_idx,
                name: name_idx,
            })?)
        })())
    }

    fn intern_lexical_prop_name(&mut self, prop: &PropName) -> Result<u32, DialectError> {
        if let PropName::Ident {
            ns: PropQualifier::None,
            is_attr: false,
            name,
        } = prop
        {
            if !self.vars.contains_key(&name.raw)
                && self.outer_activation_vars.contains(&name.raw)
            {
                return Ok(self.abc.cpool_mut().intern_qname(
                    NamespaceKind::PackageNamespace,
                    "",
                    name.as_str(),
                )?);
            }
        }
        self.env.intern_prop_name_with_mode(
            self.abc.cpool_mut(),
            prop,
            PropLookupMode::Lexical,
            self.is_static,
        )
    }

    fn emit_load_ident(&mut self, name: &AbcString, span: SourceSpan) -> Result<(), DialectError> {
        match self.vars.get(name).cloned() {
            Some(VarStorage::LocalReg { reg, .. }) => {
                self.emit_get_local(reg);
                Ok(())
            }
            Some(VarStorage::ActivationSlot { slot_id, .. }) => {
                if let Some(act_reg) = self.activation_reg {
                    self.emit_get_local(act_reg);
                    self.emit_op(Avm2Op::GetSlot(slot_id));
                    Ok(())
                } else {
                    Err(DialectError::Compile {
                        span: Some(span),
                        message: "internal error: missing activation register".to_owned(),
                    })
                }
            }
            None => {
                let prop = PropName::Ident {
                    ns: PropQualifier::None,
                    is_attr: false,
                    name: Ident::new(name.clone(), span),
                };
                let mn = self.intern_lexical_prop_name(&prop)?;
                self.emit_op(Avm2Op::GetLex(mn));
                Ok(())
            }
        }
    }

    fn emit_store_var(&mut self, name: &AbcString, fallback_ty: &TypeRef) -> Result<(), DialectError> {
        match self.vars.get(name).cloned() {
            Some(VarStorage::LocalReg { reg, ty }) => {
                self.emit_coerce_for_type(&ty)?;
                self.emit_set_local(reg);
                Ok(())
            }
            Some(VarStorage::ActivationSlot { slot_id, ty }) => {
                self.emit_coerce_for_type(&ty)?;
                if let Some(act_reg) = self.activation_reg {
                    self.emit_get_local(act_reg);
                    self.emit_op(Avm2Op::Swap);
                    self.emit_op(Avm2Op::SetSlot(slot_id));
                }
                Ok(())
            }
            None => {
                let r = self.alloc_temp_reg(fallback_ty.simple_name() == Some("int"));
                self.vars.insert(
                    name.clone(),
                    VarStorage::LocalReg {
                        reg: r,
                        ty: fallback_ty.clone(),
                    },
                );
                self.raw_reg_map.insert(name.clone(), r);
                self.emit_coerce_for_type(fallback_ty)?;
                self.emit_set_local(r);
                Ok(())
            }
        }
    }

    fn emit_assign_from_local(&mut self, target: &Expr, val_reg: u32) -> Result<(), DialectError> {
        match target {
            Expr::Local(id) => {
                if self.active_local_consts.contains(&id.raw) {
                    return Err(DialectError::Compile {
                        span: Some(id.span),
                        message: format!(
                            "cannot reassign local `const` variable `{}`",
                            id.as_str()
                        ),
                    });
                }
                self.emit_get_local(val_reg);
                self.emit_store_var(&id.raw, &TypeRef::Any)
            }
            Expr::Lexical(prop) if self.is_local_or_activation_var(prop) => {
                if let PropName::Ident { name, .. } = prop {
                    if self.active_local_consts.contains(&name.raw) {
                        return Err(DialectError::Compile {
                            span: Some(name.span),
                            message: format!(
                                "cannot reassign local `const` variable `{}`",
                                name.as_str()
                            ),
                        });
                    }
                    self.emit_get_local(val_reg);
                    self.emit_store_var(&name.raw, &TypeRef::Any)
                } else {
                    Ok(())
                }
            }
            Expr::Lexical(prop) => {
                let mn = self.emit_findprop_and_intern(prop, false)?;
                self.emit_get_local(val_reg);
                self.emit_op(Avm2Op::SetProperty(mn));
                Ok(())
            }
            Expr::Member { object, prop } => {
                let is_this = matches!(object.as_ref(), Expr::This);
                self.emit_expr(object)?;
                let mn = self.emit_prop_runtime_args_and_intern(prop, is_this)?;
                self.emit_get_local(val_reg);
                self.emit_op(Avm2Op::SetProperty(mn));
                Ok(())
            }
            Expr::SuperMember(prop) => {
                self.emit_op(Avm2Op::GetLocal0);
                let mn = self.emit_prop_runtime_args_and_intern(prop, false)?;
                self.emit_get_local(val_reg);
                self.emit_op(Avm2Op::SetSuper(mn));
                Ok(())
            }
            _ => Err(DialectError::Compile {
                span: None,
                message: "invalid assignment target".to_owned(),
            }),
        }
    }

    fn emit_assign(
        &mut self,
        op: AssignOp,
        target: &Expr,
        value: &Expr,
        leave_value: bool,
    ) -> Result<(), DialectError> {
        // Fast path: local / activation variable target
        let local_name = match target {
            Expr::Local(id) => Some(&id.raw),
            Expr::Lexical(PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name,
            }) if self.vars.contains_key(&name.raw) => Some(&name.raw),
            _ => None,
        };
        if let Some(name) = local_name {
            if self.active_local_consts.contains(name) {
                return Err(DialectError::Compile {
                    span: None,
                    message: format!(
                        "cannot reassign local `const` variable `{}`",
                        name.as_str()
                    ),
                });
            }
            if matches!(op, AssignOp::LogicalAndAssign | AssignOp::LogicalOrAssign) {
                let l_skip = self.new_label();
                self.emit_load_ident(name, SourceSpan::default())?;
                self.emit_op(Avm2Op::Dup);
                self.emit_op(Avm2Op::ConvertB);
                if op == AssignOp::LogicalAndAssign {
                    self.emit_if_false(l_skip);
                } else {
                    self.emit_if_true(l_skip);
                }
                self.emit_op(Avm2Op::Pop);
                let ty = match self.vars.get(name) {
                    Some(VarStorage::LocalReg { ty, .. } | VarStorage::ActivationSlot { ty, .. }) => {
                        ty.clone()
                    }
                    None => TypeRef::Any,
                };
                self.emit_expr(value)?;
                self.emit_coerce_for_type(&ty)?;
                self.emit_op(Avm2Op::Dup);
                self.emit_store_var(name, &TypeRef::Any)?;
                self.bind_label(l_skip);
                if !leave_value {
                    self.emit_op(Avm2Op::Pop);
                }
                return Ok(());
            }

            if op == AssignOp::Assign {
                self.emit_expr(value)?;
            } else {
                self.emit_load_ident(name, SourceSpan::default())?;
                self.emit_expr(value)?;
                self.emit_compound_binop(op);
            }
            if leave_value {
                let ty = match self.vars.get(name) {
                    Some(VarStorage::LocalReg { ty, .. } | VarStorage::ActivationSlot { ty, .. }) => {
                        ty.clone()
                    }
                    None => TypeRef::Any,
                };
                self.emit_coerce_for_type(&ty)?;
                self.emit_op(Avm2Op::Dup);
            }
            self.emit_store_var(name, &TypeRef::Any)?;
            return Ok(());
        }

        // Property / Super / Lexical target (strictly SINGLE evaluation of receiver & runtime key/ns!)
        match target {
            Expr::Member { object, prop } => {
                let is_this = matches!(object.as_ref(), Expr::This);
                if op == AssignOp::Assign {
                    let use_init = self.should_emit_init_property_for_member(object, prop);
                    self.emit_expr(object)?;
                    let mn = self.emit_prop_runtime_args_and_intern(prop, is_this)?;
                    self.emit_expr(value)?;
                    let store_op = if use_init {
                        Avm2Op::InitProperty(mn)
                    } else {
                        Avm2Op::SetProperty(mn)
                    };
                    if leave_value {
                        let tmp = self.acquire_temp_reg(false);
                        self.emit_op(Avm2Op::Dup);
                        self.emit_set_local(tmp);
                        self.emit_op(store_op);
                        self.emit_get_local(tmp);
                        self.release_temp_reg(tmp, false);
                    } else {
                        self.emit_op(store_op);
                    }
                } else {
                    let obj_reg = self.acquire_temp_reg(false);
                    self.emit_expr(object)?;
                    self.emit_set_local(obj_reg);
                    let (ns_tmp, key_tmp) = self.eval_prop_rt_into_temps(prop)?;
                    let mode = if is_this {
                        PropLookupMode::ExplicitThis
                    } else {
                        PropLookupMode::Member
                    };
                    let mn = self.env.intern_prop_name_with_mode(
                        self.abc.cpool_mut(),
                        prop,
                        mode,
                        self.is_static,
                    )?;
                    self.emit_get_local(obj_reg);
                    self.push_rt_temps(ns_tmp, key_tmp);
                    self.emit_op(Avm2Op::GetProperty(mn));
                    if matches!(op, AssignOp::LogicalAndAssign | AssignOp::LogicalOrAssign) {
                        let l_skip = self.new_label();
                        self.emit_op(Avm2Op::Dup);
                        self.emit_op(Avm2Op::ConvertB);
                        if op == AssignOp::LogicalAndAssign {
                            self.emit_if_false(l_skip);
                        } else {
                            self.emit_if_true(l_skip);
                        }
                        self.emit_op(Avm2Op::Pop);
                        let res_reg = self.acquire_temp_reg(false);
                        self.emit_expr(value)?;
                        self.emit_set_local(res_reg);
                        self.emit_get_local(obj_reg);
                        self.push_rt_temps(ns_tmp, key_tmp);
                        self.emit_get_local(res_reg);
                        self.emit_op(Avm2Op::SetProperty(mn));
                        self.emit_get_local(res_reg);
                        self.release_temp_reg(res_reg, false);
                        self.bind_label(l_skip);
                        if !leave_value {
                            self.emit_op(Avm2Op::Pop);
                        }
                    } else {
                        self.emit_expr(value)?;
                        self.emit_compound_binop(op);
                        let res_reg = self.acquire_temp_reg(false);
                        self.emit_set_local(res_reg);
                        self.emit_get_local(obj_reg);
                        self.push_rt_temps(ns_tmp, key_tmp);
                        self.emit_get_local(res_reg);
                        self.emit_op(Avm2Op::SetProperty(mn));
                        if leave_value {
                            self.emit_get_local(res_reg);
                        }
                        self.release_temp_reg(res_reg, false);
                    }
                    self.release_opt_temp(key_tmp);
                    self.release_opt_temp(ns_tmp);
                    self.release_temp_reg(obj_reg, false);
                }
                Ok(())
            }
            Expr::Lexical(prop) => {
                if op == AssignOp::Assign {
                    let use_init = self.should_emit_init_property_for_lexical(prop);
                    let mn = self.emit_findprop_and_intern(prop, false)?;
                    self.emit_expr(value)?;
                    let store_op = if use_init {
                        Avm2Op::InitProperty(mn)
                    } else {
                        Avm2Op::SetProperty(mn)
                    };
                    if leave_value {
                        let tmp = self.acquire_temp_reg(false);
                        self.emit_op(Avm2Op::Dup);
                        self.emit_set_local(tmp);
                        self.emit_op(store_op);
                        self.emit_get_local(tmp);
                        self.release_temp_reg(tmp, false);
                    } else {
                        self.emit_op(store_op);
                    }
                } else {
                    let obj_reg = self.acquire_temp_reg(false);
                    let (ns_tmp, key_tmp) = self.eval_prop_rt_into_temps(prop)?;
                    let mn = self.intern_lexical_prop_name(prop)?;
                    self.push_rt_temps(ns_tmp, key_tmp);
                    self.emit_op(Avm2Op::FindProperty(mn));
                    self.emit_set_local(obj_reg);
                    self.emit_get_local(obj_reg);
                    self.push_rt_temps(ns_tmp, key_tmp);
                    self.emit_op(Avm2Op::GetProperty(mn));
                    if matches!(op, AssignOp::LogicalAndAssign | AssignOp::LogicalOrAssign) {
                        let l_skip = self.new_label();
                        self.emit_op(Avm2Op::Dup);
                        self.emit_op(Avm2Op::ConvertB);
                        if op == AssignOp::LogicalAndAssign {
                            self.emit_if_false(l_skip);
                        } else {
                            self.emit_if_true(l_skip);
                        }
                        self.emit_op(Avm2Op::Pop);
                        let res_reg = self.acquire_temp_reg(false);
                        self.emit_expr(value)?;
                        self.emit_set_local(res_reg);
                        self.emit_get_local(obj_reg);
                        self.push_rt_temps(ns_tmp, key_tmp);
                        self.emit_get_local(res_reg);
                        self.emit_op(Avm2Op::SetProperty(mn));
                        self.emit_get_local(res_reg);
                        self.release_temp_reg(res_reg, false);
                        self.bind_label(l_skip);
                        if !leave_value {
                            self.emit_op(Avm2Op::Pop);
                        }
                    } else {
                        self.emit_expr(value)?;
                        self.emit_compound_binop(op);
                        let res_reg = self.acquire_temp_reg(false);
                        self.emit_set_local(res_reg);
                        self.emit_get_local(obj_reg);
                        self.push_rt_temps(ns_tmp, key_tmp);
                        self.emit_get_local(res_reg);
                        self.emit_op(Avm2Op::SetProperty(mn));
                        if leave_value {
                            self.emit_get_local(res_reg);
                        }
                        self.release_temp_reg(res_reg, false);
                    }
                    self.release_opt_temp(key_tmp);
                    self.release_opt_temp(ns_tmp);
                    self.release_temp_reg(obj_reg, false);
                }
                Ok(())
            }
            Expr::SuperMember(prop) => {
                if op == AssignOp::Assign {
                    self.emit_op(Avm2Op::GetLocal0);
                    let mn = self.emit_prop_runtime_args_and_intern(prop, false)?;
                    self.emit_expr(value)?;
                    if leave_value {
                        let tmp = self.acquire_temp_reg(false);
                        self.emit_op(Avm2Op::Dup);
                        self.emit_set_local(tmp);
                        self.emit_op(Avm2Op::SetSuper(mn));
                        self.emit_get_local(tmp);
                        self.release_temp_reg(tmp, false);
                    } else {
                        self.emit_op(Avm2Op::SetSuper(mn));
                    }
                } else {
                    let (ns_tmp, key_tmp) = self.eval_prop_rt_into_temps(prop)?;
                    let mn = self.env.intern_prop_name(
                        self.abc.cpool_mut(),
                        prop,
                        false,
                        self.is_static,
                    )?;
                    self.emit_op(Avm2Op::GetLocal0);
                    self.push_rt_temps(ns_tmp, key_tmp);
                    self.emit_op(Avm2Op::GetSuper(mn));
                    if matches!(op, AssignOp::LogicalAndAssign | AssignOp::LogicalOrAssign) {
                        let l_skip = self.new_label();
                        self.emit_op(Avm2Op::Dup);
                        self.emit_op(Avm2Op::ConvertB);
                        if op == AssignOp::LogicalAndAssign {
                            self.emit_if_false(l_skip);
                        } else {
                            self.emit_if_true(l_skip);
                        }
                        self.emit_op(Avm2Op::Pop);
                        let res_reg = self.acquire_temp_reg(false);
                        self.emit_expr(value)?;
                        self.emit_set_local(res_reg);
                        self.emit_op(Avm2Op::GetLocal0);
                        self.push_rt_temps(ns_tmp, key_tmp);
                        self.emit_get_local(res_reg);
                        self.emit_op(Avm2Op::SetSuper(mn));
                        self.emit_get_local(res_reg);
                        self.release_temp_reg(res_reg, false);
                        self.bind_label(l_skip);
                        if !leave_value {
                            self.emit_op(Avm2Op::Pop);
                        }
                    } else {
                        self.emit_expr(value)?;
                        self.emit_compound_binop(op);
                        let res_reg = self.acquire_temp_reg(false);
                        self.emit_set_local(res_reg);
                        self.emit_op(Avm2Op::GetLocal0);
                        self.push_rt_temps(ns_tmp, key_tmp);
                        self.emit_get_local(res_reg);
                        self.emit_op(Avm2Op::SetSuper(mn));
                        if leave_value {
                            self.emit_get_local(res_reg);
                        }
                        self.release_temp_reg(res_reg, false);
                    }
                    self.release_opt_temp(key_tmp);
                    self.release_opt_temp(ns_tmp);
                }
                Ok(())
            }
            _ => Err(DialectError::Compile {
                span: None,
                message: "invalid assignment target expression".to_owned(),
            }),
        }
    }

    fn emit_compound_binop(&mut self, op: AssignOp) {
        match op {
            AssignOp::AddAssign => self.emit_op(Avm2Op::Add),
            AssignOp::SubAssign => self.emit_op(Avm2Op::Subtract),
            AssignOp::MulAssign => self.emit_op(Avm2Op::Multiply),
            AssignOp::DivAssign => self.emit_op(Avm2Op::Divide),
            AssignOp::ModAssign => self.emit_op(Avm2Op::Modulo),
            AssignOp::ShlAssign => self.emit_op(Avm2Op::LShift),
            AssignOp::ShrAssign => self.emit_op(Avm2Op::RShift),
            AssignOp::UShrAssign => self.emit_op(Avm2Op::URShift),
            AssignOp::BitAndAssign => self.emit_op(Avm2Op::BitAnd),
            AssignOp::BitOrAssign => self.emit_op(Avm2Op::BitOr),
            AssignOp::BitXorAssign => self.emit_op(Avm2Op::BitXor),
            AssignOp::Assign | AssignOp::LogicalAndAssign | AssignOp::LogicalOrAssign => {}
        }
    }

    fn emit_inc_dec(
        &mut self,
        target: &Expr,
        is_inc: bool,
        is_prefix: bool,
        leave_value: bool,
    ) -> Result<(), DialectError> {
        let local_name = match target {
            Expr::Local(id) => Some(&id.raw),
            Expr::Lexical(PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name,
            }) if self.vars.contains_key(&name.raw) => Some(&name.raw),
            _ => None,
        };
        if let Some(name) = local_name {
            if self.active_local_consts.contains(name) {
                return Err(DialectError::Compile {
                    span: None,
                    message: format!(
                        "cannot increment/decrement local `const` variable `{}`",
                        name.as_str()
                    ),
                });
            }
            if let Some(VarStorage::LocalReg { reg, ty }) = self.vars.get(name).cloned() {
                let is_int = ty.simple_name() == Some("int");
                if !leave_value {
                    self.emit_op(match (is_inc, is_int) {
                        (true, true) => Avm2Op::IncLocalI(reg),
                        (true, false) => Avm2Op::IncLocal(reg),
                        (false, true) => Avm2Op::DecLocalI(reg),
                        (false, false) => Avm2Op::DecLocal(reg),
                    });
                    return Ok(());
                }
                if is_prefix {
                    self.emit_op(match (is_inc, is_int) {
                        (true, true) => Avm2Op::IncLocalI(reg),
                        (true, false) => Avm2Op::IncLocal(reg),
                        (false, true) => Avm2Op::DecLocalI(reg),
                        (false, false) => Avm2Op::DecLocal(reg),
                    });
                    self.emit_get_local(reg);
                } else {
                    self.emit_get_local(reg);
                    if !is_int {
                        self.emit_op(Avm2Op::ConvertD);
                    }
                    self.emit_op(match (is_inc, is_int) {
                        (true, true) => Avm2Op::IncLocalI(reg),
                        (true, false) => Avm2Op::IncLocal(reg),
                        (false, true) => Avm2Op::DecLocalI(reg),
                        (false, false) => Avm2Op::DecLocal(reg),
                    });
                }
                return Ok(());
            }
        }

        // General target (activation slot, property, indexed element, super):
        // Strictly SINGLE evaluation of receiver & runtime key/ns, using numeric `ConvertD` +
        // `Increment`/`Decrement` (never `Add`, which would concatenate strings!).
        let delta_op = if is_inc {
            Avm2Op::Increment
        } else {
            Avm2Op::Decrement
        };

        if let Some(name) = local_name {
            if let Some(VarStorage::ActivationSlot { slot_id, ty }) = self.vars.get(name).cloned() {
                self.emit_load_ident(name, SourceSpan::default())?;
                self.emit_op(Avm2Op::ConvertD);
                let mut post_old_reg = None;
                if leave_value && !is_prefix {
                    let r = self.acquire_temp_reg(false);
                    self.emit_op(Avm2Op::Dup);
                    self.emit_set_local(r);
                    post_old_reg = Some(r);
                }
                self.emit_op(delta_op);
                self.emit_coerce_for_type(&ty)?;
                let mut pre_new_reg = None;
                if leave_value && is_prefix {
                    let r = self.acquire_temp_reg(false);
                    self.emit_op(Avm2Op::Dup);
                    self.emit_set_local(r);
                    pre_new_reg = Some(r);
                }
                if let Some(act_reg) = self.activation_reg {
                    self.emit_get_local(act_reg);
                    self.emit_op(Avm2Op::Swap);
                    self.emit_op(Avm2Op::SetSlot(slot_id));
                }
                if let Some(r) = post_old_reg.or(pre_new_reg) {
                    self.emit_get_local(r);
                    self.release_temp_reg(r, false);
                }
                return Ok(());
            }
        }

        match target {
            Expr::Member { object, prop } => {
                let is_this = matches!(object.as_ref(), Expr::This);
                let obj_reg = self.acquire_temp_reg(false);
                self.emit_expr(object)?;
                self.emit_set_local(obj_reg);
                let (ns_tmp, key_tmp) = self.eval_prop_rt_into_temps(prop)?;
                let mode = if is_this {
                    PropLookupMode::ExplicitThis
                } else {
                    PropLookupMode::Member
                };
                let mn = self.env.intern_prop_name_with_mode(
                    self.abc.cpool_mut(),
                    prop,
                    mode,
                    self.is_static,
                )?;
                self.emit_get_local(obj_reg);
                self.push_rt_temps(ns_tmp, key_tmp);
                self.emit_op(Avm2Op::GetProperty(mn));
                self.emit_op(Avm2Op::ConvertD);
                let mut post_old_reg = None;
                if leave_value && !is_prefix {
                    let r = self.acquire_temp_reg(false);
                    self.emit_op(Avm2Op::Dup);
                    self.emit_set_local(r);
                    post_old_reg = Some(r);
                }
                self.emit_op(delta_op);
                let new_reg = self.acquire_temp_reg(false);
                self.emit_set_local(new_reg);
                self.emit_get_local(obj_reg);
                self.push_rt_temps(ns_tmp, key_tmp);
                self.emit_get_local(new_reg);
                self.emit_op(Avm2Op::SetProperty(mn));
                if leave_value {
                    self.emit_get_local(post_old_reg.unwrap_or(new_reg));
                }
                self.release_temp_reg(new_reg, false);
                self.release_opt_temp(post_old_reg);
                self.release_opt_temp(key_tmp);
                self.release_opt_temp(ns_tmp);
                self.release_temp_reg(obj_reg, false);
                Ok(())
            }
            Expr::Lexical(prop) => {
                let obj_reg = self.acquire_temp_reg(false);
                let (ns_tmp, key_tmp) = self.eval_prop_rt_into_temps(prop)?;
                let mn = self.intern_lexical_prop_name(prop)?;
                self.push_rt_temps(ns_tmp, key_tmp);
                self.emit_op(Avm2Op::FindProperty(mn));
                self.emit_set_local(obj_reg);
                self.emit_get_local(obj_reg);
                self.push_rt_temps(ns_tmp, key_tmp);
                self.emit_op(Avm2Op::GetProperty(mn));
                self.emit_op(Avm2Op::ConvertD);
                let mut post_old_reg = None;
                if leave_value && !is_prefix {
                    let r = self.acquire_temp_reg(false);
                    self.emit_op(Avm2Op::Dup);
                    self.emit_set_local(r);
                    post_old_reg = Some(r);
                }
                self.emit_op(delta_op);
                let new_reg = self.acquire_temp_reg(false);
                self.emit_set_local(new_reg);
                self.emit_get_local(obj_reg);
                self.push_rt_temps(ns_tmp, key_tmp);
                self.emit_get_local(new_reg);
                self.emit_op(Avm2Op::SetProperty(mn));
                if leave_value {
                    self.emit_get_local(post_old_reg.unwrap_or(new_reg));
                }
                self.release_temp_reg(new_reg, false);
                self.release_opt_temp(post_old_reg);
                self.release_opt_temp(key_tmp);
                self.release_opt_temp(ns_tmp);
                self.release_temp_reg(obj_reg, false);
                Ok(())
            }
            Expr::SuperMember(prop) => {
                let (ns_tmp, key_tmp) = self.eval_prop_rt_into_temps(prop)?;
                let mn =
                    self.env
                        .intern_prop_name(self.abc.cpool_mut(), prop, false, self.is_static)?;
                self.emit_op(Avm2Op::GetLocal0);
                self.push_rt_temps(ns_tmp, key_tmp);
                self.emit_op(Avm2Op::GetSuper(mn));
                self.emit_op(Avm2Op::ConvertD);
                let mut post_old_reg = None;
                if leave_value && !is_prefix {
                    let r = self.acquire_temp_reg(false);
                    self.emit_op(Avm2Op::Dup);
                    self.emit_set_local(r);
                    post_old_reg = Some(r);
                }
                self.emit_op(delta_op);
                let new_reg = self.acquire_temp_reg(false);
                self.emit_set_local(new_reg);
                self.emit_op(Avm2Op::GetLocal0);
                self.push_rt_temps(ns_tmp, key_tmp);
                self.emit_get_local(new_reg);
                self.emit_op(Avm2Op::SetSuper(mn));
                if leave_value {
                    self.emit_get_local(post_old_reg.unwrap_or(new_reg));
                }
                self.release_temp_reg(new_reg, false);
                self.release_opt_temp(post_old_reg);
                self.release_opt_temp(key_tmp);
                self.release_opt_temp(ns_tmp);
                Ok(())
            }
            _ => Err(DialectError::Compile {
                span: None,
                message: "invalid increment/decrement target expression".to_owned(),
            }),
        }
    }

    fn emit_prop_runtime_args_and_intern(
        &mut self,
        prop: &PropName,
        is_this: bool,
    ) -> Result<u32, DialectError> {
        // AVM2 stack order: [..., obj, (ns_expr), (key_expr)]
        match prop {
            PropName::Ident {
                ns: PropQualifier::Rtqname(ns_e),
                ..
            } => {
                self.emit_expr(ns_e)?;
            }
            PropName::Computed { ns, expr, .. } => {
                if let PropQualifier::Rtqname(ns_e) = ns {
                    self.emit_expr(ns_e)?;
                }
                self.emit_expr(expr)?;
            }
            _ => {}
        }
        let mode = if is_this {
            PropLookupMode::ExplicitThis
        } else {
            PropLookupMode::Member
        };
        self.env
            .intern_prop_name_with_mode(self.abc.cpool_mut(), prop, mode, self.is_static)
    }

    fn emit_findprop_and_intern(
        &mut self,
        prop: &PropName,
        strict: bool,
    ) -> Result<u32, DialectError> {
        match prop {
            PropName::Ident {
                ns: PropQualifier::Rtqname(ns_e),
                ..
            } => {
                self.emit_expr(ns_e)?;
            }
            PropName::Computed { ns, expr, .. } => {
                if let PropQualifier::Rtqname(ns_e) = ns {
                    self.emit_expr(ns_e)?;
                }
                self.emit_expr(expr)?;
            }
            _ => {}
        }
        let mn = self.intern_lexical_prop_name(prop)?;
        if strict {
            self.emit_op(Avm2Op::FindPropStrict(mn));
        } else {
            self.emit_op(Avm2Op::FindProperty(mn));
        }
        Ok(mn)
    }

    fn eval_prop_rt_into_temps(
        &mut self,
        prop: &PropName,
    ) -> Result<(Option<u32>, Option<u32>), DialectError> {
        let mut ns_tmp = None;
        let mut key_tmp = None;
        match prop {
            PropName::Ident {
                ns: PropQualifier::Rtqname(ns_e),
                ..
            } => {
                let r = self.acquire_temp_reg(false);
                self.emit_expr(ns_e)?;
                self.emit_set_local(r);
                ns_tmp = Some(r);
            }
            PropName::Computed { ns, expr, .. } => {
                if let PropQualifier::Rtqname(ns_e) = ns {
                    let r = self.acquire_temp_reg(false);
                    self.emit_expr(ns_e)?;
                    self.emit_set_local(r);
                    ns_tmp = Some(r);
                }
                let kr = self.acquire_temp_reg(false);
                self.emit_expr(expr)?;
                self.emit_set_local(kr);
                key_tmp = Some(kr);
            }
            _ => {}
        }
        Ok((ns_tmp, key_tmp))
    }

    fn push_rt_temps(&mut self, ns_tmp: Option<u32>, key_tmp: Option<u32>) {
        if let Some(r) = ns_tmp {
            self.emit_get_local(r);
        }
        if let Some(r) = key_tmp {
            self.emit_get_local(r);
        }
    }

    fn emit_jump_if_false(&mut self, cond: &Expr, target: SymLabel) -> Result<(), DialectError> {
        match cond {
            Expr::Unary {
                op: UnaryOp::Not,
                expr,
            } => self.emit_jump_if_true(expr, target),
            Expr::Binary { op, lhs, rhs } => match op {
                BinaryOp::Eq => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x14, target); // ifne
                    Ok(())
                }
                BinaryOp::Ne => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x13, target); // ifeq
                    Ok(())
                }
                BinaryOp::StrictEq => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x1A, target); // ifstrictne
                    Ok(())
                }
                BinaryOp::StrictNe => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x19, target); // ifstricteq
                    Ok(())
                }
                // NaN-exact ASC relational negation (`ifnlt`, `ifnle`, `ifngt`, `ifnge`)!
                BinaryOp::Lt => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x0C, target); // ifnlt
                    Ok(())
                }
                BinaryOp::Le => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x0D, target); // ifnle
                    Ok(())
                }
                BinaryOp::Gt => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x0E, target); // ifngt
                    Ok(())
                }
                BinaryOp::Ge => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x0F, target); // ifnge
                    Ok(())
                }
                _ => {
                    self.emit_expr(cond)?;
                    self.emit_if_false(target);
                    Ok(())
                }
            },
            _ => {
                self.emit_expr(cond)?;
                self.emit_if_false(target);
                Ok(())
            }
        }
    }

    fn emit_jump_if_true(&mut self, cond: &Expr, target: SymLabel) -> Result<(), DialectError> {
        match cond {
            Expr::Unary {
                op: UnaryOp::Not,
                expr,
            } => self.emit_jump_if_false(expr, target),
            Expr::Binary { op, lhs, rhs } => match op {
                BinaryOp::Eq => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x13, target); // ifeq
                    Ok(())
                }
                BinaryOp::Ne => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x14, target); // ifne
                    Ok(())
                }
                BinaryOp::StrictEq => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x19, target); // ifstricteq
                    Ok(())
                }
                BinaryOp::StrictNe => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x1A, target); // ifstrictne
                    Ok(())
                }
                BinaryOp::Lt => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x15, target); // iflt
                    Ok(())
                }
                BinaryOp::Le => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x16, target); // ifle
                    Ok(())
                }
                BinaryOp::Gt => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x17, target); // ifgt
                    Ok(())
                }
                BinaryOp::Ge => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    self.emit_branch(0x18, target); // ifge
                    Ok(())
                }
                _ => {
                    self.emit_expr(cond)?;
                    self.emit_if_true(target);
                    Ok(())
                }
            },
            _ => {
                self.emit_expr(cond)?;
                self.emit_if_true(target);
                Ok(())
            }
        }
    }

    fn finish_reloc(self) -> Result<RelocCode, DialectError> {
        let resolve = |lbl: SymLabel| -> Result<RelocTarget, DialectError> {
            let pos = self
                .label_targets
                .get(lbl.0 as usize)
                .copied()
                .flatten()
                .ok_or_else(|| DialectError::Compile {
                    span: None,
                    message: format!("unbound internal label #{}", lbl.0),
                })?;
            Ok(RelocTarget::Label(RelocLabel(pos)))
        };

        let mut instrs = Vec::with_capacity(self.instrs.len());
        for ins in &self.instrs {
            match ins {
                BuilderInstr::Op(op) => instrs.push(RelocInstr::Op(op.clone())),
                BuilderInstr::Branch { opcode, target } => instrs.push(RelocInstr::Branch {
                    opcode: *opcode,
                    target: resolve(*target)?,
                }),
                BuilderInstr::LookupSwitch {
                    default_target,
                    case_targets,
                } => {
                    let dt = resolve(*default_target)?;
                    let cts = case_targets
                        .iter()
                        .map(|t| resolve(*t))
                        .collect::<Result<Vec<_>, _>>()?;
                    instrs.push(RelocInstr::LookupSwitch {
                        default_target: dt,
                        case_targets: cts,
                    });
                }
            }
        }

        let mut exceptions = Vec::with_capacity(self.exceptions.len());
        for exc in &self.exceptions {
            exceptions.push(RelocException {
                from: resolve(exc.from)?,
                to: resolve(exc.to)?,
                target: resolve(exc.target)?,
                exc_type: exc.exc_type,
                var_name: exc.var_name,
            });
        }

        Ok(RelocCode { instrs, exceptions })
    }
}

// ============================================================================
// Pre-Scan AST Analyzers
// ============================================================================

#[inline]
fn make_get_local_op(reg: u32) -> Avm2Op {
    match reg {
        0 => Avm2Op::GetLocal0,
        1 => Avm2Op::GetLocal1,
        2 => Avm2Op::GetLocal2,
        3 => Avm2Op::GetLocal3,
        r => Avm2Op::GetLocal(r),
    }
}

#[inline]
fn make_set_local_op(reg: u32) -> Avm2Op {
    match reg {
        0 => Avm2Op::SetLocal0,
        1 => Avm2Op::SetLocal1,
        2 => Avm2Op::SetLocal2,
        3 => Avm2Op::SetLocal3,
        r => Avm2Op::SetLocal(r),
    }
}

fn prop_has_runtime_args(prop: &PropName) -> bool {
    matches!(
        prop,
        PropName::Computed { .. }
            | PropName::Ident {
                ns: PropQualifier::Rtqname(_),
                ..
            }
    )
}

fn collect_method_vars(
    stmts: &[Stmt],
    out: &mut Vec<(AbcString, TypeRef)>,
    raw_names: &mut FxHashSet<AbcString>,
) {
    let mut stack: Vec<&[Stmt]> = vec![stmts];
    while let Some(slice) = stack.pop() {
        for st in slice {
            match st {
                Stmt::VarDecl { decls, .. } => {
                    for d in decls {
                        out.push((d.name.raw.clone(), d.ty.clone()));
                    }
                }
                Stmt::ForIn { binding, body, .. } => {
                    if let ForInBinding::Var { name, ty } = binding {
                        out.push((name.raw.clone(), ty.clone()));
                    }
                    stack.push(body);
                }
                Stmt::Try {
                    try_body,
                    catches,
                    finally_body,
                } => {
                    if let Some(fb) = finally_body {
                        stack.push(fb);
                    }
                    for c in catches.iter().rev() {
                        out.push((c.name.raw.clone(), c.ty.clone()));
                        stack.push(&c.body);
                    }
                    stack.push(try_body);
                }
                Stmt::Block(ss) | Stmt::With { body: ss, .. } => stack.push(ss),
                Stmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    if let Some(eb) = else_branch {
                        stack.push(eb);
                    }
                    stack.push(then_branch);
                }
                Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => stack.push(body),
                Stmt::For { init, body, .. } => {
                    stack.push(body);
                    if let Some(i) = init {
                        stack.push(std::slice::from_ref(i.as_ref()));
                    }
                }
                Stmt::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.stmts);
                    }
                }
                Stmt::Labeled { stmt, .. } => stack.push(std::slice::from_ref(stmt.as_ref())),
                Stmt::RawBytecode(rb) => {
                    for v in rb.inputs.iter().chain(rb.outputs.iter()) {
                        out.push((v.name.raw.clone(), v.ty.clone()));
                        raw_names.insert(v.name.raw.clone());
                    }
                    for item in &rb.items {
                        if let RawAsmItem::Instr(ins) = item {
                            for op in &ins.operands {
                                if let RawOperand::Local(RawLocalRef::Name(id)) = op {
                                    out.push((id.raw.clone(), TypeRef::Any));
                                    raw_names.insert(id.raw.clone());
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn merge_pre_decl_types(raw: Vec<(AbcString, TypeRef)>) -> Vec<(AbcString, TypeRef)> {
    let mut order: Vec<AbcString> = Vec::with_capacity(raw.len());
    let mut types: FxHashMap<AbcString, TypeRef> = FxHashMap::default();
    for (name, ty) in raw {
        match types.get_mut(&name) {
            None => {
                order.push(name.clone());
                types.insert(name, ty);
            }
            Some(existing) => {
                if *existing != ty {
                    *existing = TypeRef::Any;
                }
            }
        }
    }
    order
        .into_iter()
        .filter_map(|n| types.remove(&n).map(|t| (n, t)))
        .collect()
}

fn stmts_have_closure(stmts: &[Stmt]) -> bool {
    stmts_scan_activation(stmts, false)
}

fn stmts_need_activation(stmts: &[Stmt]) -> bool {
    stmts_scan_activation(stmts, true) || raw_expects_prologue_activation(stmts)
}

/// Returns `true` when `stmts` contains a partial `raw_bytecode` block that does NOT emit its
/// own `newactivation`, yet references local `__activation` or `getscopeobject >= 1`.
fn raw_expects_prologue_activation(stmts: &[Stmt]) -> bool {
    let mut has_explicit_newactivation = false;
    let mut uses_prologue_activation = false;
    visit_raw_blocks(stmts, &mut |rb| {
        for item in &rb.items {
            if let RawAsmItem::Instr(ins) = item {
                if ins.mnemonic == "newactivation" {
                    has_explicit_newactivation = true;
                }
                if ins.mnemonic == "getscopeobject" {
                    if let Some(RawOperand::U32(idx) | RawOperand::Local(RawLocalRef::Reg(idx))) =
                        ins.operands.first()
                    {
                        if *idx >= 1 {
                            uses_prologue_activation = true;
                        }
                    }
                }
                for op in &ins.operands {
                    if let RawOperand::Local(RawLocalRef::Name(id)) = op {
                        if id.as_str() == "__activation" {
                            uses_prologue_activation = true;
                        }
                    }
                }
            }
        }
    });
    !has_explicit_newactivation && uses_prologue_activation
}

fn max_raw_slot_referenced(stmts: &[Stmt]) -> u32 {
    let mut max_slot = 0u32;
    visit_raw_blocks(stmts, &mut |rb| {
        for item in &rb.items {
            if let RawAsmItem::Instr(ins) = item {
                if ins.mnemonic == "getslot" || ins.mnemonic == "setslot" {
                    if let Some(RawOperand::U32(s) | RawOperand::Local(RawLocalRef::Reg(s))) =
                        ins.operands.first()
                    {
                        max_slot = max_slot.max(*s);
                    }
                }
            }
        }
    });
    max_slot
}

fn visit_raw_blocks<F: FnMut(&RawBytecodeBlock)>(stmts: &[Stmt], f: &mut F) {
    let mut stack: Vec<&[Stmt]> = vec![stmts];
    while let Some(slice) = stack.pop() {
        for s in slice {
            match s {
                Stmt::RawBytecode(rb) => f(rb),
                Stmt::Block(ss) | Stmt::With { body: ss, .. } => stack.push(ss),
                Stmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    stack.push(then_branch);
                    if let Some(eb) = else_branch {
                        stack.push(eb);
                    }
                }
                Stmt::While { body, .. }
                | Stmt::DoWhile { body, .. }
                | Stmt::For { body, .. }
                | Stmt::ForIn { body, .. } => stack.push(body),
                Stmt::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.stmts);
                    }
                }
                Stmt::Try {
                    try_body,
                    catches,
                    finally_body,
                } => {
                    stack.push(try_body);
                    for c in catches {
                        stack.push(&c.body);
                    }
                    if let Some(fb) = finally_body {
                        stack.push(fb);
                    }
                }
                Stmt::Labeled { stmt, .. } => stack.push(std::slice::from_ref(stmt.as_ref())),
                _ => {}
            }
        }
    }
}

fn stmts_scan_activation(stmts: &[Stmt], include_raw_newactivation: bool) -> bool {
    let mut stack: Vec<&[Stmt]> = vec![stmts];
    while let Some(slice) = stack.pop() {
        for s in slice {
            match s {
                Stmt::Expr(e) | Stmt::Throw(e) | Stmt::DefaultXmlNamespace(e) => {
                    if expr_has_closure(e) {
                        return true;
                    }
                }
                Stmt::Return(Some(e)) => {
                    if expr_has_closure(e) {
                        return true;
                    }
                }
                Stmt::VarDecl { decls, .. } => {
                    if decls
                        .iter()
                        .any(|d| d.init.as_ref().is_some_and(expr_has_closure))
                    {
                        return true;
                    }
                }
                Stmt::Block(ss) => stack.push(ss),
                Stmt::With { object, body } => {
                    if expr_has_closure(object) {
                        return true;
                    }
                    stack.push(body);
                }
                Stmt::If {
                    cond,
                    then_branch,
                    else_branch,
                } => {
                    if expr_has_closure(cond) {
                        return true;
                    }
                    stack.push(then_branch);
                    if let Some(eb) = else_branch {
                        stack.push(eb);
                    }
                }
                Stmt::While { cond, body, .. } | Stmt::DoWhile { cond, body, .. } => {
                    if expr_has_closure(cond) {
                        return true;
                    }
                    stack.push(body);
                }
                Stmt::For {
                    init,
                    cond,
                    update,
                    body,
                    ..
                } => {
                    if cond.as_ref().is_some_and(expr_has_closure)
                        || update.as_ref().is_some_and(expr_has_closure)
                    {
                        return true;
                    }
                    if let Some(i) = init {
                        stack.push(std::slice::from_ref(i.as_ref()));
                    }
                    stack.push(body);
                }
                Stmt::ForIn { object, body, .. } => {
                    if expr_has_closure(object) {
                        return true;
                    }
                    stack.push(body);
                }
                Stmt::Switch { expr, cases, .. } => {
                    if expr_has_closure(expr) {
                        return true;
                    }
                    for c in cases {
                        stack.push(&c.stmts);
                    }
                }
                Stmt::Try {
                    try_body,
                    catches,
                    finally_body,
                } => {
                    stack.push(try_body);
                    for c in catches {
                        stack.push(&c.body);
                    }
                    if let Some(fb) = finally_body {
                        stack.push(fb);
                    }
                }
                Stmt::Labeled { stmt, .. } => stack.push(std::slice::from_ref(stmt.as_ref())),
                Stmt::RawBytecode(rb)
                    if include_raw_newactivation
                        && rb.items.iter().any(|it| {
                            matches!(it, RawAsmItem::Instr(ins) if ins.mnemonic == "newactivation")
                        }) =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

fn expr_has_closure(root: &Expr) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(e) = stack.pop() {
        match e {
            Expr::Function(_) => return true,
            Expr::ArrayLit(es)
            | Expr::SuperCall(es)
            | Expr::Comma(es)
            | Expr::VectorLit { elems: es, .. } => stack.extend(es.iter()),
            Expr::ObjectLit(pairs) => {
                for (_, v) in pairs {
                    stack.push(v);
                }
            }
            Expr::Member { object, .. }
            | Expr::Descendants { object, .. }
            | Expr::ApplyType { base: object, .. }
            | Expr::Unary { expr: object, .. }
            | Expr::Delete(object)
            | Expr::IsType { expr: object, .. }
            | Expr::AsType { expr: object, .. }
            | Expr::Coerce { expr: object, .. } => stack.push(object),
            Expr::Call { callee, args } | Expr::New { callee, args } => {
                stack.push(callee);
                stack.extend(args.iter());
            }
            Expr::SuperMethodCall { args, .. } | Expr::Intrinsic { args, .. } => {
                stack.extend(args.iter());
            }
            Expr::Binary { lhs, rhs, .. }
            | Expr::IsLate { lhs, rhs }
            | Expr::AsLate { lhs, rhs }
            | Expr::Assign {
                target: lhs,
                value: rhs,
                ..
            } => {
                stack.push(lhs);
                stack.push(rhs);
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                stack.push(cond);
                stack.push(then_expr);
                stack.push(else_expr);
            }
            _ => {}
        }
    }
    false
}

fn stmts_use_dxns(stmts: &[Stmt]) -> bool {
    let mut stack: Vec<&[Stmt]> = vec![stmts];
    while let Some(slice) = stack.pop() {
        for s in slice {
            match s {
                Stmt::DefaultXmlNamespace(_) => return true,
                Stmt::RawBytecode(rb) => {
                    if rb.items.iter().any(|it| {
                        matches!(it, RawAsmItem::Instr(ins) if ins.mnemonic == "dxns" || ins.mnemonic == "dxnslate")
                    }) {
                        return true;
                    }
                }
                Stmt::Block(ss) | Stmt::With { body: ss, .. } => stack.push(ss),
                Stmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    stack.push(then_branch);
                    if let Some(eb) = else_branch {
                        stack.push(eb);
                    }
                }
                Stmt::While { body, .. }
                | Stmt::DoWhile { body, .. }
                | Stmt::For { body, .. }
                | Stmt::ForIn { body, .. } => stack.push(body),
                Stmt::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.stmts);
                    }
                }
                Stmt::Try {
                    try_body,
                    catches,
                    finally_body,
                } => {
                    stack.push(try_body);
                    for c in catches {
                        stack.push(&c.body);
                    }
                    if let Some(fb) = finally_body {
                        stack.push(fb);
                    }
                }
                Stmt::Labeled { stmt, .. } => stack.push(std::slice::from_ref(stmt.as_ref())),
                _ => {}
            }
        }
    }
    false
}

fn stmts_use_arguments(stmts: &[Stmt]) -> bool {
    let mut stack: Vec<&[Stmt]> = vec![stmts];
    while let Some(slice) = stack.pop() {
        for s in slice {
            match s {
                Stmt::Expr(e) | Stmt::Throw(e) | Stmt::DefaultXmlNamespace(e) => {
                    if expr_uses_arguments(e) {
                        return true;
                    }
                }
                Stmt::Return(Some(e)) => {
                    if expr_uses_arguments(e) {
                        return true;
                    }
                }
                Stmt::VarDecl { decls, .. } => {
                    if decls
                        .iter()
                        .any(|d| d.init.as_ref().is_some_and(expr_uses_arguments))
                    {
                        return true;
                    }
                }
                Stmt::Block(ss) | Stmt::With { body: ss, .. } => stack.push(ss),
                Stmt::If {
                    cond,
                    then_branch,
                    else_branch,
                } => {
                    if expr_uses_arguments(cond) {
                        return true;
                    }
                    stack.push(then_branch);
                    if let Some(eb) = else_branch {
                        stack.push(eb);
                    }
                }
                Stmt::While { cond, body, .. } | Stmt::DoWhile { cond, body, .. } => {
                    if expr_uses_arguments(cond) {
                        return true;
                    }
                    stack.push(body);
                }
                Stmt::For {
                    init,
                    cond,
                    update,
                    body,
                    ..
                } => {
                    if cond.as_ref().is_some_and(expr_uses_arguments)
                        || update.as_ref().is_some_and(expr_uses_arguments)
                    {
                        return true;
                    }
                    if let Some(i) = init {
                        stack.push(std::slice::from_ref(i.as_ref()));
                    }
                    stack.push(body);
                }
                Stmt::ForIn {
                    binding,
                    object,
                    body,
                    ..
                } => {
                    if expr_uses_arguments(object)
                        || matches!(binding, ForInBinding::Target(te) if expr_uses_arguments(te))
                    {
                        return true;
                    }
                    stack.push(body);
                }
                Stmt::Switch { expr, cases, .. } => {
                    if expr_uses_arguments(expr) {
                        return true;
                    }
                    for c in cases {
                        if c.labels
                            .iter()
                            .flatten()
                            .any(expr_uses_arguments)
                        {
                            return true;
                        }
                        stack.push(&c.stmts);
                    }
                }
                Stmt::Try {
                    try_body,
                    catches,
                    finally_body,
                } => {
                    stack.push(try_body);
                    for c in catches {
                        stack.push(&c.body);
                    }
                    if let Some(fb) = finally_body {
                        stack.push(fb);
                    }
                }
                Stmt::Labeled { stmt, .. } => stack.push(std::slice::from_ref(stmt.as_ref())),
                Stmt::RawBytecode(rb) => {
                    if rb
                        .inputs
                        .iter()
                        .chain(rb.outputs.iter())
                        .any(|b| b.name.as_str() == "arguments")
                    {
                        return true;
                    }
                    for item in &rb.items {
                        if let RawAsmItem::Instr(ins) = item {
                            if ins.operands.iter().any(|op| {
                                matches!(
                                    op,
                                    RawOperand::Local(RawLocalRef::Name(id))
                                        if id.as_str() == "arguments"
                                )
                            }) {
                                return true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn expr_uses_arguments(root: &Expr) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(e) = stack.pop() {
        match e {
            Expr::Local(id) if id.as_str() == "arguments" => return true,
            Expr::Lexical(PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name,
            }) if name.as_str() == "arguments" => return true,
            Expr::Function(_) => {} // inner closure has its own `arguments`!
            Expr::ArrayLit(es)
            | Expr::SuperCall(es)
            | Expr::Comma(es)
            | Expr::VectorLit { elems: es, .. } => stack.extend(es.iter()),
            Expr::ObjectLit(pairs) => {
                for (_, v) in pairs {
                    stack.push(v);
                }
            }
            Expr::Member { object, prop } | Expr::Descendants { object, prop } => {
                stack.push(object);
                if let PropName::Computed { expr, .. } = prop {
                    stack.push(expr);
                }
            }
            Expr::Call { callee, args } | Expr::New { callee, args } => {
                stack.push(callee);
                stack.extend(args.iter());
            }
            Expr::SuperMethodCall { args, .. } | Expr::Intrinsic { args, .. } => {
                stack.extend(args.iter());
            }
            Expr::Unary { expr, .. }
            | Expr::Delete(expr)
            | Expr::IsType { expr, .. }
            | Expr::AsType { expr, .. }
            | Expr::Coerce { expr, .. }
            | Expr::ApplyType { base: expr, .. } => stack.push(expr),
            Expr::Binary { lhs, rhs, .. }
            | Expr::IsLate { lhs, rhs }
            | Expr::AsLate { lhs, rhs }
            | Expr::Assign {
                target: lhs,
                value: rhs,
                ..
            } => {
                stack.push(lhs);
                stack.push(rhs);
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                stack.push(cond);
                stack.push(then_expr);
                stack.push(else_expr);
            }
            _ => {}
        }
    }
    false
}

fn stmts_contain_super_call(stmts: &[Stmt]) -> bool {
    let mut stack: Vec<&[Stmt]> = vec![stmts];
    while let Some(slice) = stack.pop() {
        for s in slice {
            match s {
                Stmt::Expr(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                    if expr_has_super_call(e) {
                        return true;
                    }
                }
                Stmt::VarDecl { decls, .. } => {
                    if decls
                        .iter()
                        .any(|d| d.init.as_ref().is_some_and(expr_has_super_call))
                    {
                        return true;
                    }
                }
                Stmt::Block(ss) | Stmt::With { body: ss, .. } => stack.push(ss),
                Stmt::If {
                    cond,
                    then_branch,
                    else_branch,
                } => {
                    if expr_has_super_call(cond) {
                        return true;
                    }
                    stack.push(then_branch);
                    if let Some(eb) = else_branch {
                        stack.push(eb);
                    }
                }
                Stmt::While { cond, body, .. } | Stmt::DoWhile { cond, body, .. } => {
                    if expr_has_super_call(cond) {
                        return true;
                    }
                    stack.push(body);
                }
                Stmt::For {
                    init,
                    cond,
                    update,
                    body,
                    ..
                } => {
                    if cond.as_ref().is_some_and(expr_has_super_call)
                        || update.as_ref().is_some_and(expr_has_super_call)
                    {
                        return true;
                    }
                    if let Some(i) = init {
                        stack.push(std::slice::from_ref(i.as_ref()));
                    }
                    stack.push(body);
                }
                Stmt::ForIn { body, .. } => stack.push(body),
                Stmt::Switch { expr, cases, .. } => {
                    if expr_has_super_call(expr) {
                        return true;
                    }
                    for c in cases {
                        stack.push(&c.stmts);
                    }
                }
                Stmt::Try {
                    try_body,
                    catches,
                    finally_body,
                } => {
                    stack.push(try_body);
                    for c in catches {
                        stack.push(&c.body);
                    }
                    if let Some(fb) = finally_body {
                        stack.push(fb);
                    }
                }
                Stmt::Labeled { stmt, .. } => stack.push(std::slice::from_ref(stmt.as_ref())),
                Stmt::RawBytecode(rb)
                    if rb.items.iter().any(|it| {
                        matches!(it, RawAsmItem::Instr(ins) if ins.mnemonic == "constructsuper")
                    }) =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

fn expr_has_super_call(root: &Expr) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(e) = stack.pop() {
        match e {
            Expr::SuperCall(_) => return true,
            Expr::Function(_) => {}
            Expr::ArrayLit(es) | Expr::Comma(es) | Expr::VectorLit { elems: es, .. } => {
                stack.extend(es.iter());
            }
            Expr::ObjectLit(pairs) => {
                for (_, v) in pairs {
                    stack.push(v);
                }
            }
            Expr::Member { object, .. }
            | Expr::Descendants { object, .. }
            | Expr::Unary { expr: object, .. }
            | Expr::Delete(object)
            | Expr::IsType { expr: object, .. }
            | Expr::AsType { expr: object, .. }
            | Expr::Coerce { expr: object, .. } => stack.push(object),
            Expr::Call { callee, args } | Expr::New { callee, args } => {
                stack.push(callee);
                stack.extend(args.iter());
            }
            Expr::SuperMethodCall { args, .. } | Expr::Intrinsic { args, .. } => {
                stack.extend(args.iter());
            }
            Expr::Binary { lhs, rhs, .. }
            | Expr::IsLate { lhs, rhs }
            | Expr::AsLate { lhs, rhs }
            | Expr::Assign {
                target: lhs,
                value: rhs,
                ..
            } => {
                stack.push(lhs);
                stack.push(rhs);
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                stack.push(cond);
                stack.push(then_expr);
                stack.push(else_expr);
            }
            _ => {}
        }
    }
    false
}
