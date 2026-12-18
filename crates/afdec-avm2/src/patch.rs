//! AVM2 structural micro-patch primitives (`docs/spec/03-dual-vm-ir-dialect-and-verifier.md` §3):
//! - [`avm2_wrap_method`]: preserves original `MethodBodySlot` verbatim under a private bridge trait
//!   `__afdec_orig_<name>_<n>` and wraps the original entrypoint with `Before` / `After` / `Around` logic;
//! - [`avm2_add_trait`] / [`avm2_remove_trait`]: atomic trait addition/removal with `avmplus`-legal
//!   `slot_id` management and `GetSlot`/`SetSlot` consistency checks;
//! - [`avm2_patch_constant`]: in-place literal/pool constant replacement via `RelocCode` + Append-Only CoW pool;
//! - [`avm2_inject_frame_script`]: attaches/prepends/appends/replaces AS3 `MovieClip.addFrameScript`
//!   (auto-synthesizing a `SymbolClass`-bound `MovieClip` subclass when unbound);
//! - [`avm2_replace_basic_block`]: replaces a single-entry CFG basic-block range with verified
//!   `raw_bytecode` assembly or `Afdec-AS3` statements, strictly enforcing predecessor/successor
//!   stack-height and scope invariants via `verify_and_autofill_body`.
//!
//! Every operation executes on an $O(1)$ CoW clone and rolls back atomically if static verification fails.

use crate::ast::{
    ClassMember, Expr, Ident, MethodDecl, MethodKind, ParamDecl, PropName, PropQualifier, Stmt,
    TopLevelDecl, TypeRef, VarDeclarator, Visibility,
};
use crate::cfg::{build_cfg, BasicBlockId};
use crate::codec::{write_abc_to_swf, AbcEmitOptions};
use crate::compile::codegen::{
    compile_block_fragment, compile_init_stmts, compile_method_decl, FragmentInstr, FragmentTarget,
};
use crate::compile::resolve::{try_intern_trait_const_init, ClassCompileEnv};
use crate::compile::{
    build_field_runtime_init_stmt, compile_unit_into_abc, default_init_scope_for_class,
    find_method_owner, intern_metadata_tags, register_existing_class_protected_chain,
};
use crate::error::DialectError;
use crate::lift::stack::{multiname_to_typeref, pool_const_to_literal};
use crate::lift::{extract_qname_parts, find_class_by_qname, lift_method};
use crate::op::{decode_instructions, Avm2Op, RelocCode, RelocException, RelocInstr, RelocLabel, RelocTarget};
use crate::pool::{AbcString, ConstantKind, MultinameInfo};
use crate::syntax::{parse_compilation_unit, parse_stmts};
use crate::types::{
    AbcFileSnapshot, MethodCodeStorage, MethodFlags, TraitAttr, TraitData, TraitInfo,
};
use crate::verify::{
    verify_abc, verify_and_autofill_body, ClassHierarchyProvider,
};
use afdec_core::{AbcId, CharacterId, SourceSpan, VerifyReport};
use afdec_swf::tag::{AssetExport, DoAbc2Tag, SymbolClassTag};
use afdec_swf::{tag_code, verify_container, PayloadSlice, SwfContainer, SwfString, TagPayload, TagSlot, TypedTag};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

/// Wrapping mode for [`avm2_wrap_method`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avm2WrapMode {
    /// Execute `before_stmts` before calling the preserved original method and returning its value.
    Before { before_stmts: String },
    /// Call the preserved original method, bind its result to `result_var` (default `"__ret"` for
    /// non-void), execute `after_stmts`, and return the bound result.
    After {
        result_var: Option<String>,
        after_stmts: String,
    },
    /// Full custom wrapper body where `orig_alias` (default `"__orig"`) invokes the preserved original method.
    Around {
        orig_alias: Option<String>,
        wrapper_body: String,
    },
}

/// Typed scalar/string constant value for [`avm2_patch_constant`].
#[derive(Debug, Clone, PartialEq)]
pub enum Avm2ConstantValue {
    Int(i32),
    Uint(u32),
    Number(f64),
    String(String),
    Bool(bool),
}

/// Selector locating which constant(s) to patch in [`avm2_patch_constant`].
#[derive(Debug, Clone, PartialEq)]
pub enum Avm2ConstantSelector {
    /// Exact bytecode byte offset of a push instruction inside the target method body.
    BytecodeOffset(u32),
    /// Match push instruction(s) carrying `expected` (`occurrence == None` replaces all matches).
    MatchValue {
        expected: Avm2ConstantValue,
        occurrence: Option<usize>,
    },
}

/// Target entity for [`avm2_patch_constant`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avm2ConstantTarget {
    Method(u32),
    ClassMember {
        class_qname: String,
        member_name: String,
        ns_anchor: Option<u32>,
    },
}

/// Injection position for [`avm2_inject_frame_script`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Avm2FrameInjectPlacement {
    Prepend,
    Append,
    Replace,
}

/// Basic-block range selector for [`avm2_replace_basic_block`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avm2BlockRange {
    BlockIds { start_block: u32, end_block: u32 },
    BytecodeSpan { start_offset: u32, end_offset: u32 },
}

/// Replacement payload for [`avm2_replace_basic_block`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avm2BlockPayload {
    /// `raw_bytecode` inline assembly instructions (supports `@bb<id>` and `@next` targets).
    Asm(String),
    /// High-level `Afdec-AS3` statements (valid at stack-height 0 block boundaries).
    Statements(String),
}

/// Telemetry & verification report returned by all AVM2 structural micro-patch operations.
#[derive(Debug, Clone)]
pub struct Avm2PatchOutcome {
    pub touched_class_idx: Option<usize>,
    pub touched_method_indices: Vec<u32>,
    /// When `avm2_wrap_method` rebinds a trait from `orig_method_idx` to `wrapper_method_idx`,
    /// records `Some(orig_method_idx)` so workspace Xref graphs can hot-refresh callers.
    pub replaced_method_idx: Option<u32>,
    pub created_bridge_name: Option<String>,
    pub verify_report: VerifyReport,
    pub detail: String,
}

// ============================================================================
// 1. wrap_method
// ============================================================================

/// Surgically wraps an AVM2 instance or static method (`Method` / `Getter` / `Setter`) while keeping
/// the original `MethodBodySlot` 100% verbatim untouched under a fresh private bridge trait
/// `__afdec_orig_<name>_<n>`.
pub fn avm2_wrap_method(
    abc: &mut AbcFileSnapshot,
    class_qname: &str,
    member_name: &str,
    ns_anchor: Option<u32>,
    mode: &Avm2WrapMode,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<Avm2PatchOutcome, DialectError> {
    let mut working = abc.clone();
    let cidx = find_class_by_qname(&working, class_qname).ok_or_else(|| DialectError::Compile {
        span: None,
        message: format!("AVM2 class `{class_qname}` not found"),
    })?;

    // Locate target trait on instance or static class table.
    let (is_static, trait_pos, orig_method_idx, method_kind) =
        find_method_trait(&working, cidx, member_name, ns_anchor).ok_or_else(|| {
            DialectError::Compile {
                span: None,
                message: format!(
                    "method trait `{member_name}` not found on AVM2 class `{class_qname}`"
                ),
            }
        })?;

    let orig_info = working
        .methods
        .get(orig_method_idx as usize)
        .cloned()
        .ok_or_else(|| DialectError::Compile {
            span: None,
            message: format!("method index {orig_method_idx} out of bounds"),
        })?;

    // Choose or allocate a private namespace on this class for the preserved bridge trait.
    let mut env = ClassCompileEnv::from_existing_class(&working, Some(cidx), &[]);
    let priv_ns = match env.primary_private_ns {
        Some(ns) => ns,
        None => {
            let ns_str = working.cpool_mut().intern_string(AbcString::from_utf8(class_qname))?;
            let ns = working.cpool_mut().alloc_private_namespace(ns_str)?;
            env.primary_private_ns = Some(ns);
            ns
        }
    };

    // Allocate unique bridge name `__afdec_orig_<sanitized>_<n>`.
    let sanitized = sanitize_ident_fragment(member_name);
    let existing_names: FxHashSet<String> = working.instances[cidx]
        .traits
        .iter()
        .chain(working.classes[cidx].traits.iter())
        .map(|t| extract_qname_parts(&working, t.name).1.as_str().to_owned())
        .collect();
    let mut seq = 0u32;
    let bridge_name = loop {
        let cand = format!("__afdec_orig_{sanitized}_{seq}");
        if !existing_names.contains(&cand) {
            break cand;
        }
        seq = seq.saturating_add(1);
    };

    let bridge_mn = {
        let pool = working.cpool_mut();
        let sidx = pool.intern_string(AbcString::from_utf8(&bridge_name))?;
        pool.intern_multiname(MultinameInfo::QName {
            ns: priv_ns,
            name: sidx,
        })?
    };

    // Capture original trait attributes so `target_trait` retains `OVERRIDE` / `FINAL`,
    // while `bridge_trait` strictly clears `OVERRIDE` / `FINAL` / `METADATA` (preventing VerifyError #1053).
    let orig_trait_attr = if is_static {
        working.classes[cidx].traits[trait_pos].attr
    } else {
        working.instances[cidx].traits[trait_pos].attr
    };

    // Add private bridge trait pointing to the UNTOUCHED `orig_method_idx` with cleared OVERRIDE/FINAL.
    let bridge_trait = TraitInfo {
        name: bridge_mn,
        attr: TraitAttr::empty(),
        data: TraitData::Method {
            disp_id: 0,
            method: orig_method_idx,
        },
        metadata: None,
    };
    if is_static {
        Arc::make_mut(&mut working.classes[cidx])
            .traits
            .push(bridge_trait);
    } else {
        Arc::make_mut(&mut working.instances[cidx])
            .traits
            .push(bridge_trait);
    }

    // Rebuild compile env so the wrapper can resolve `this.ns#<priv_ns>::<bridge_name>` and inherited protected members.
    let mut env = ClassCompileEnv::from_existing_class(&working, Some(cidx), &[]);
    register_existing_class_protected_chain(&mut working, cidx, &mut env, hierarchy)?;

    // Reconstruct formal parameters and return type from `orig_info`, distinguishing NEED_REST vs NEED_ARGUMENTS
    // (NEED_REST and NEED_ARGUMENTS are mutually exclusive in avmplus; NEED_ARGUMENTS can coexist with HAS_OPTIONAL).
    let has_rest = orig_info.flags.contains(MethodFlags::NEED_REST);
    let has_arguments = !has_rest && orig_info.flags.contains(MethodFlags::NEED_ARGUMENTS);
    let mut params = Vec::with_capacity(orig_info.param_types.len());
    let opt_start = orig_info
        .options
        .as_ref()
        .map(|o| orig_info.param_types.len().saturating_sub(o.len()));

    for (i, &pt_mn) in orig_info.param_types.iter().enumerate() {
        let pname = orig_info
            .param_names
            .as_ref()
            .and_then(|ns| ns.get(i).copied())
            .and_then(|sidx| working.cpool.get_string(sidx).ok().flatten())
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| AbcString::from_utf8(&format!("param{}", i + 1)));
        let default_val = opt_start.and_then(|start| {
            if i >= start {
                orig_info
                    .options
                    .as_ref()
                    .and_then(|opts| opts.get(i - start))
                    .map(|opt| pool_const_to_literal(&working, opt.val, opt.kind))
            } else {
                None
            }
        });
        params.push(ParamDecl {
            name: Ident::synthetic(pname),
            ty: multiname_to_typeref(&working, pt_mn),
            default_val,
            span: SourceSpan::default(),
        });
    }

    let rest_param = if has_rest {
        Some(Ident::synthetic("__afdec_rest"))
    } else {
        None
    };

    let return_type = multiname_to_typeref(&working, orig_info.return_type);
    let is_void = return_type.is_void();

    let bridge_prop = PropName::ns_ident(priv_ns, false, bridge_name.as_str());
    let bridge_callee_expr = Expr::Member {
        object: Box::new(Expr::This),
        prop: bridge_prop.clone(),
    };

    let make_orig_call = |call_args: Vec<Expr>| -> Expr {
        Expr::Call {
            callee: Box::new(bridge_callee_expr.clone()),
            args: call_args,
        }
    };

    let default_forward_call = if has_rest {
        // `this.ns#<priv_ns>::__afdec_orig_...apply(this, [p0, p1].concat(__afdec_rest))`
        let fixed_arr = Expr::ArrayLit(
            params
                .iter()
                .map(|p| Expr::Local(p.name.clone()))
                .collect(),
        );
        let all_args_expr = if params.is_empty() {
            Expr::Local(Ident::synthetic("__afdec_rest"))
        } else {
            Expr::Call {
                callee: Box::new(Expr::Member {
                    object: Box::new(fixed_arr),
                    prop: PropName::simple("concat"),
                }),
                args: vec![Expr::Local(Ident::synthetic("__afdec_rest"))],
            }
        };
        Expr::Call {
            callee: Box::new(Expr::Member {
                object: Box::new(bridge_callee_expr.clone()),
                prop: PropName::simple("apply"),
            }),
            args: vec![Expr::This, all_args_expr],
        }
    } else if has_arguments {
        // `this.ns#<priv_ns>::__afdec_orig_...apply(this, arguments)` (preserves exact caller arg count & HAS_OPTIONAL!)
        Expr::Call {
            callee: Box::new(Expr::Member {
                object: Box::new(bridge_callee_expr.clone()),
                prop: PropName::simple("apply"),
            }),
            args: vec![Expr::This, Expr::Local(Ident::synthetic("arguments"))],
        }
    } else {
        let arg_exprs: Vec<Expr> = params
            .iter()
            .map(|p| Expr::Local(p.name.clone()))
            .collect();
        make_orig_call(arg_exprs)
    };

    let wrapper_stmts: Vec<Stmt> = match mode {
        Avm2WrapMode::Before { before_stmts } => {
            let mut stmts = parse_stmts(before_stmts)?;
            if is_void {
                stmts.push(Stmt::Expr(default_forward_call));
            } else {
                stmts.push(Stmt::Return(Some(default_forward_call)));
            }
            stmts
        }
        Avm2WrapMode::After {
            result_var,
            after_stmts,
        } => {
            let after = parse_stmts(after_stmts)?;
            let mut stmts = Vec::with_capacity(after.len() + 2);
            if is_void {
                stmts.push(Stmt::Expr(default_forward_call));
                stmts.extend(after);
            } else {
                let rname = result_var.as_deref().unwrap_or("__ret");
                stmts.push(Stmt::VarDecl {
                    is_const: false,
                    decls: vec![VarDeclarator {
                        name: Ident::synthetic(rname),
                        ty: return_type.clone(),
                        init: Some(default_forward_call),
                        span: SourceSpan::default(),
                    }],
                });
                stmts.extend(after);
                stmts.push(Stmt::Return(Some(Expr::Local(Ident::synthetic(rname)))));
            }
            stmts
        }
        Avm2WrapMode::Around {
            orig_alias,
            wrapper_body,
        } => {
            let alias = orig_alias.as_deref().unwrap_or("__orig");
            let mut stmts = parse_stmts(wrapper_body)?;
            let uses_as_value = rewrite_orig_alias_in_stmts(&mut stmts, alias, &bridge_callee_expr);
            if uses_as_value {
                stmts.insert(
                    0,
                    Stmt::VarDecl {
                        is_const: false,
                        decls: vec![VarDeclarator {
                            name: Ident::synthetic(alias),
                            ty: TypeRef::simple("Function"),
                            init: Some(bridge_callee_expr.clone()),
                            span: SourceSpan::default(),
                        }],
                    },
                );
            }
            stmts
        }
    };

    let wrapper_method_idx = working.methods.len() as u32;
    let init_scope_depth = working
        .body_for_method(orig_method_idx)
        .map(|(_, b)| b.init_scope_depth)
        .unwrap_or_else(|| default_init_scope_for_class(&working, Some(cidx), is_static));

    let (_, raw_member_name) = split_accessor_prefix(member_name);
    let wrapper_decl = MethodDecl {
        metadata: Vec::new(),
        visibility: Visibility::Public,
        ns_anchor: None,
        is_static,
        is_final: orig_trait_attr.contains(TraitAttr::FINAL),
        is_override: orig_trait_attr.contains(TraitAttr::OVERRIDE),
        is_native: false,
        kind: method_kind,
        name: Ident::synthetic(raw_member_name),
        params,
        rest_param,
        return_type,
        body: Some(wrapper_stmts),
        span: SourceSpan::default(),
    };

    let compiled = compile_method_decl(
        &mut working,
        wrapper_method_idx,
        &wrapper_decl,
        &env,
        init_scope_depth,
        &[],
        hierarchy,
        movie_alias,
    )?;

    working.methods[wrapper_method_idx as usize] = Arc::new(compiled.method_info);
    working.bodies.push(Arc::new(compiled.body_slot));

    // Rebind original trait to `wrapper_method_idx`, preserving disp_id/name/attr/metadata.
    let target_trait = if is_static {
        &mut Arc::make_mut(&mut working.classes[cidx]).traits[trait_pos]
    } else {
        &mut Arc::make_mut(&mut working.instances[cidx]).traits[trait_pos]
    };
    match &mut target_trait.data {
        TraitData::Method { method, .. }
        | TraitData::Getter { method, .. }
        | TraitData::Setter { method, .. } => *method = wrapper_method_idx,
        TraitData::Function { function, .. } => *function = wrapper_method_idx,
        _ => {}
    }
    working.structure_dirty = true;

    let report = verify_abc(&working, hierarchy, movie_alias);
    if !report.ok {
        return Err(DialectError::VerificationFailed { report });
    }

    *abc = working;
    Ok(Avm2PatchOutcome {
        touched_class_idx: Some(cidx),
        touched_method_indices: vec![wrapper_method_idx],
        replaced_method_idx: Some(orig_method_idx),
        created_bridge_name: Some(bridge_name.clone()),
        verify_report: report,
        detail: format!(
            "wrapped AVM2 `{class_qname}#{member_name}` (original preserved as `ns#{priv_ns}::{bridge_name}`, method #{orig_method_idx} untouched)"
        ),
    })
}

// ============================================================================
// 2. add_trait / remove_trait
// ============================================================================

/// Atomically adds a field, constant, getter, setter, or method trait to an existing AVM2 class,
/// allocating a legal `avmplus` `slot_id` (`1 <= slot_id <= new_slot_count`) and verifying the ABC.
pub fn avm2_add_trait(
    abc: &mut AbcFileSnapshot,
    class_qname: &str,
    member_source: &str,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<Avm2PatchOutcome, DialectError> {
    // Parse member declaration (plus any leading `import ...;` lines) inside a lightweight package/class shell.
    let mut import_lines = String::new();
    let mut member_lines = String::new();
    for line in member_source.lines() {
        if line.trim_start().starts_with("import ") {
            import_lines.push_str(line);
            import_lines.push('\n');
        } else {
            member_lines.push_str(line);
            member_lines.push('\n');
        }
    }
    let shell_src = format!(
        "package {{\n{import_lines} public class __AfdecMemberShell {{\n{member_lines}\n}} }}"
    );
    let unit = parse_compilation_unit(&shell_src)?;
    let parsed_imports = unit.package.imports.clone();
    let member = unit
        .package
        .items
        .into_iter()
        .find_map(|item| match item {
            TopLevelDecl::Class(mut c) if c.members.len() == 1 => c.members.pop(),
            _ => None,
        })
        .ok_or_else(|| DialectError::Compile {
            span: None,
            message: "expected exactly one valid Afdec-AS3 class member declaration for add_trait"
                .to_owned(),
        })?;

    let mut working = abc.clone();
    let cidx = find_class_by_qname(&working, class_qname).ok_or_else(|| DialectError::Compile {
        span: None,
        message: format!("AVM2 class `{class_qname}` not found"),
    })?;

    let mut env = ClassCompileEnv::from_existing_class(&working, Some(cidx), &parsed_imports);
    register_existing_class_protected_chain(&mut working, cidx, &mut env, hierarchy)?;
    let mut touched_methods = Vec::new();

    let detail: String = match member {
        ClassMember::Field(f) => {
            let ns_idx = env.resolve_decl_namespace(
                working.cpool_mut(),
                &f.visibility,
                f.ns_anchor,
                f.is_static,
                false,
                f.span,
            )?;
            check_no_trait_collision(&working, cidx, f.is_static, ns_idx, &f.name.raw, TraitGroup::Value)?;

            let existing_traits = if f.is_static {
                &working.classes[cidx].traits
            } else {
                &working.instances[cidx].traits
            };
            let slot_id = allocate_avmplus_slot_id(existing_traits);

            let name_mn = {
                let pool = working.cpool_mut();
                let sidx = pool.intern_string(f.name.raw.clone())?;
                pool.intern_multiname(MultinameInfo::QName {
                    ns: ns_idx,
                    name: sidx,
                })?
            };
            let type_mn = env.intern_type_ref_with(working.cpool_mut(), &f.ty, hierarchy)?;

            let mut runtime_init_stmt: Option<Stmt> = None;
            let (vindex, vkind) = if let Some(ref init_e) = f.init {
                match try_intern_trait_const_init(working.cpool_mut(), init_e, &f.ty)? {
                    Some(pair) => pair,
                    None => {
                        runtime_init_stmt = Some(build_field_runtime_init_stmt(&f, ns_idx, init_e));
                        (0, None)
                    }
                }
            } else {
                (0, None)
            };

            let md_indices = intern_metadata_tags(&mut working, &f.metadata)?;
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
                Arc::make_mut(&mut working.classes[cidx]).traits.push(tr);
            } else {
                Arc::make_mut(&mut working.instances[cidx]).traits.push(tr);
            }
            working.structure_dirty = true;

            if let Some(init_stmt) = runtime_init_stmt {
                let mut updated_env =
                    ClassCompileEnv::from_existing_class(&working, Some(cidx), &parsed_imports);
                register_existing_class_protected_chain(&mut working, cidx, &mut updated_env, hierarchy)?;
                if f.is_static {
                    let cinit_idx = working.classes[cidx].cinit;
                    let (mut decl, _) = lift_method(&working, cinit_idx).map_err(DialectError::Abc)?;
                    let mut body = decl.body.take().unwrap_or_default();
                    body.push(init_stmt);
                    let scope_d = default_init_scope_for_class(&working, Some(cidx), true);
                    let compiled = compile_init_stmts(
                        &mut working,
                        cinit_idx,
                        &body,
                        &updated_env,
                        scope_d,
                        true,
                        hierarchy,
                        movie_alias,
                    )?;
                    working.methods[cinit_idx as usize] = Arc::new(compiled.method_info);
                    if let Some((bi, _)) = working.body_for_method(cinit_idx) {
                        working.replace_method_body(bi, compiled.body_slot)?;
                    } else {
                        working.bodies.push(Arc::new(compiled.body_slot));
                    }
                    touched_methods.push(cinit_idx);
                } else {
                    let iinit_idx = working.instances[cidx].iinit;
                    let (mut decl, _) = lift_method(&working, iinit_idx).map_err(DialectError::Abc)?;
                    decl.kind = MethodKind::Constructor;
                    let scope_d = default_init_scope_for_class(&working, Some(cidx), false);
                    let compiled = compile_method_decl(
                        &mut working,
                        iinit_idx,
                        &decl,
                        &updated_env,
                        scope_d,
                        &[init_stmt],
                        hierarchy,
                        movie_alias,
                    )?;
                    working.methods[iinit_idx as usize] = Arc::new(compiled.method_info);
                    if let Some((bi, _)) = working.body_for_method(iinit_idx) {
                        working.replace_method_body(bi, compiled.body_slot)?;
                    } else {
                        working.bodies.push(Arc::new(compiled.body_slot));
                    }
                    touched_methods.push(iinit_idx);
                }
            }

            format!(
                "added {} {} `{}` (slot_id={slot_id}) to `{class_qname}`",
                if f.is_static { "static" } else { "instance" },
                if f.is_const { "const" } else { "var" },
                f.name.as_str()
            )
        }
        ClassMember::Method(md) => {
            if md.kind == MethodKind::Constructor {
                return Err(DialectError::Compile {
                    span: Some(md.span),
                    message: "cannot add a second constructor via add_trait".to_owned(),
                });
            }
            let ns_idx = env.resolve_decl_namespace(
                working.cpool_mut(),
                &md.visibility,
                md.ns_anchor,
                md.is_static,
                false,
                md.span,
            )?;
            let group = match md.kind {
                MethodKind::Getter => TraitGroup::Getter,
                MethodKind::Setter => TraitGroup::Setter,
                _ => TraitGroup::Value,
            };
            check_no_trait_collision(&working, cidx, md.is_static, ns_idx, &md.name.raw, group)?;

            // Register new member in env before compiling so self-recursion resolves cleanly.
            let entry = crate::compile::resolve::MemberTraitEntry {
                ns_idx,
                is_static: md.is_static,
                is_const: false,
            };
            env.register_member_trait(md.name.raw.clone(), entry);

            let new_midx = working.methods.len() as u32;
            let scope_d = default_init_scope_for_class(&working, Some(cidx), md.is_static);
            let compiled = compile_method_decl(
                &mut working,
                new_midx,
                &md,
                &env,
                scope_d,
                &[],
                hierarchy,
                movie_alias,
            )?;
            working.methods[new_midx as usize] = Arc::new(compiled.method_info);
            if md.body.is_some() && !md.is_native {
                working.bodies.push(Arc::new(compiled.body_slot));
            }
            touched_methods.push(new_midx);

            let name_mn = {
                let pool = working.cpool_mut();
                let sidx = pool.intern_string(md.name.raw.clone())?;
                pool.intern_multiname(MultinameInfo::QName {
                    ns: ns_idx,
                    name: sidx,
                })?
            };
            let md_indices = intern_metadata_tags(&mut working, &md.metadata)?;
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
                    disp_id: 0,
                    method: new_midx,
                },
                MethodKind::Setter => TraitData::Setter {
                    disp_id: 0,
                    method: new_midx,
                },
                _ => TraitData::Method {
                    disp_id: 0,
                    method: new_midx,
                },
            };
            let tr = TraitInfo {
                name: name_mn,
                attr,
                data,
                metadata: md_indices,
            };
            if md.is_static {
                Arc::make_mut(&mut working.classes[cidx]).traits.push(tr);
            } else {
                Arc::make_mut(&mut working.instances[cidx]).traits.push(tr);
            }
            working.structure_dirty = true;
            format!(
                "added {} method `{}` (method_idx={new_midx}) to `{class_qname}`",
                if md.is_static { "static" } else { "instance" },
                md.name.as_str()
            )
        }
        _ => {
            return Err(DialectError::Compile {
                span: None,
                message: "add_trait supports field, const, getter, setter, or method declarations"
                    .to_owned(),
            });
        }
    };

    let report = verify_abc(&working, hierarchy, movie_alias);
    if !report.ok {
        return Err(DialectError::VerificationFailed { report });
    }

    *abc = working;
    Ok(Avm2PatchOutcome {
        touched_class_idx: Some(cidx),
        touched_method_indices: touched_methods,
        replaced_method_idx: None,
        created_bridge_name: None,
        verify_report: report,
        detail,
    })
}

/// Atomically removes a trait from an existing AVM2 class, maintaining `avmplus` `slot_id`
/// compactness and checking/remapping any class `GetSlot`/`SetSlot` instructions.
pub fn avm2_remove_trait(
    abc: &mut AbcFileSnapshot,
    class_qname: &str,
    member_name: &str,
    ns_anchor: Option<u32>,
    is_static: Option<bool>,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<Avm2PatchOutcome, DialectError> {
    let mut working = abc.clone();
    let cidx = find_class_by_qname(&working, class_qname).ok_or_else(|| DialectError::Compile {
        span: None,
        message: format!("AVM2 class `{class_qname}` not found"),
    })?;

    let check_static_modes: &[bool] = match is_static {
        Some(true) => &[true],
        Some(false) => &[false],
        None => &[false, true],
    };

    let mut removed_any = false;
    let mut touched_methods = Vec::new();

    for &stat in check_static_modes {
        let orig_traits: Vec<TraitInfo> = if stat {
            working.classes[cidx].traits.clone()
        } else {
            working.instances[cidx].traits.clone()
        };

        // Pre-compute exact effective avmplus 1-based slot_ids for every slot-bearing trait
        // (including auto-assigned `slot_id == 0` traits!) so removing a `slot_id == 0` trait
        // still shifts subsequent explicit `slot_id > 0` traits and `GetSlot`/`SetSlot` operands!
        let (acc_filter, raw_member_name) = split_accessor_prefix(member_name);
        let eff_slots = compute_effective_avmplus_slot_ids(&orig_traits);
        let mut removed_slot_ids = Vec::new();
        let mut keep = Vec::with_capacity(orig_traits.len());
        for (t_pos, tr) in orig_traits.into_iter().enumerate() {
            let (_, lname, tr_ns) = extract_qname_parts(&working, tr.name);
            let name_match = lname.as_str() == raw_member_name;
            let ns_match = ns_anchor.map_or(true, |a| a == tr_ns);
            let kind_match = match acc_filter {
                Some(MethodKind::Getter) => matches!(tr.data, TraitData::Getter { .. }),
                Some(MethodKind::Setter) => matches!(tr.data, TraitData::Setter { .. }),
                _ => true,
            };
            if name_match && ns_match && kind_match {
                removed_any = true;
                if let Some(&eff_sid) = eff_slots.get(&t_pos) {
                    removed_slot_ids.push(eff_sid);
                }
            } else {
                keep.push(tr);
            }
        }
        if stat {
            Arc::make_mut(&mut working.classes[cidx]).traits = keep;
        } else {
            Arc::make_mut(&mut working.instances[cidx]).traits = keep;
        }

        // Compact explicit slot_ids > removed_slot_id so `1 <= slot_id <= new_slot_count` stays legal.
        if !removed_slot_ids.is_empty() {
            removed_slot_ids.sort_unstable();
            removed_slot_ids.dedup();
            let traits_mut = if stat {
                &mut Arc::make_mut(&mut working.classes[cidx]).traits
            } else {
                &mut Arc::make_mut(&mut working.instances[cidx]).traits
            };
            for tr in traits_mut.iter_mut() {
                let slot_ref = match &mut tr.data {
                    TraitData::Slot { slot_id, .. }
                    | TraitData::Const { slot_id, .. }
                    | TraitData::Class { slot_id, .. }
                    | TraitData::Function { slot_id, .. } => Some(slot_id),
                    _ => None,
                };
                if let Some(sid) = slot_ref {
                    if *sid > 0 {
                        let shift = removed_slot_ids.iter().filter(|&&r| r < *sid).count() as u32;
                        *sid = sid.saturating_sub(shift);
                    }
                }
            }

            // Remap any `GetSlot`/`SetSlot` inside the class's own methods targeting shifted slots.
            let own_methods = collect_class_method_indices(&working, cidx, stat);
            for midx in own_methods {
                let Some((body_idx, body_arc)) = working.body_for_method(midx) else {
                    continue;
                };
                let raw_code = body_arc.code_bytes(&working.backing_bytes);
                let Ok(decoded) = decode_instructions(raw_code) else {
                    continue;
                };
                let mut reloc =
                    RelocCode::from_decoded(&decoded, raw_code.len() as u32, &body_arc.exceptions);
                let mut changed = false;
                for ins in &mut reloc.instrs {
                    if let RelocInstr::Op(Avm2Op::GetSlot(s) | Avm2Op::SetSlot(s)) = ins {
                        if removed_slot_ids.contains(s) {
                            return Err(DialectError::Compile {
                                span: None,
                                message: format!(
                                    "cannot remove trait `{member_name}`: method #{midx} still accesses slot_id {s}"
                                ),
                            });
                        }
                        let shift = removed_slot_ids.iter().filter(|&&r| r < *s).count() as u32;
                        if shift > 0 {
                            *s -= shift;
                            changed = true;
                        }
                    }
                }
                if changed {
                    let (new_bytes, new_excs) = reloc.encode().map_err(DialectError::Abc)?;
                    let mut new_body = (**body_arc).clone();
                    new_body.replace_compiled_code(new_bytes);
                    new_body.exceptions = new_excs;
                    let rep = verify_and_autofill_body(
                        &working,
                        &mut new_body,
                        hierarchy,
                        movie_alias,
                    );
                    if !rep.ok {
                        return Err(DialectError::VerificationFailed { report: rep });
                    }
                    working.replace_method_body(body_idx, new_body)?;
                    touched_methods.push(midx);
                }
            }
        }
    }

    if !removed_any {
        return Err(DialectError::Compile {
            span: None,
            message: format!("trait `{member_name}` not found on AVM2 class `{class_qname}`"),
        });
    }

    working.structure_dirty = true;
    let report = verify_abc(&working, hierarchy, movie_alias);
    if !report.ok {
        return Err(DialectError::VerificationFailed { report });
    }

    *abc = working;
    Ok(Avm2PatchOutcome {
        touched_class_idx: Some(cidx),
        touched_method_indices: touched_methods,
        replaced_method_idx: None,
        created_bridge_name: None,
        verify_report: report,
        detail: format!("removed trait `{member_name}` from `{class_qname}`"),
    })
}

// ============================================================================
// 3. patch_constant
// ============================================================================

/// Patches scalar or string constants in-place inside an AVM2 method body (relocating all
/// branches, `lookupswitch`, and `ExceptionInfo` offsets via `RelocCode`) or on a class `Slot`/`Const` trait.
pub fn avm2_patch_constant(
    abc: &mut AbcFileSnapshot,
    target: Avm2ConstantTarget,
    selector: &Avm2ConstantSelector,
    new_val: &Avm2ConstantValue,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<Avm2PatchOutcome, DialectError> {
    let mut working = abc.clone();

    let (target_method_idx, touched_class_idx) = match target {
        Avm2ConstantTarget::Method(midx) => (midx, find_method_owner(&working, midx).0),
        Avm2ConstantTarget::ClassMember {
            class_qname,
            member_name,
            ns_anchor,
        } => {
            let cidx = find_class_by_qname(&working, &class_qname).ok_or_else(|| {
                DialectError::Compile {
                    span: None,
                    message: format!("AVM2 class `{class_qname}` not found"),
                }
            })?;
            // First check if this is a method trait (or constructor/cinit).
            if member_name == "constructor" {
                (working.instances[cidx].iinit, Some(cidx))
            } else if member_name == "cinit" {
                (working.classes[cidx].cinit, Some(cidx))
            } else if let Some((_, _, midx, _)) =
                find_method_trait(&working, cidx, &member_name, ns_anchor)
            {
                (midx, Some(cidx))
            } else {
                // Otherwise check if it is a Slot/Const trait and patch its initializer/default constant!
                let (patched, touched_methods) = patch_trait_field_constant(
                    &mut working,
                    cidx,
                    &member_name,
                    ns_anchor,
                    selector,
                    new_val,
                    hierarchy,
                    movie_alias,
                )?;
                if patched {
                    working.structure_dirty = true;
                    let report = verify_abc(&working, hierarchy, movie_alias);
                    if !report.ok {
                        return Err(DialectError::VerificationFailed { report });
                    }
                    *abc = working;
                    return Ok(Avm2PatchOutcome {
                        touched_class_idx: Some(cidx),
                        touched_method_indices: touched_methods,
                        replaced_method_idx: None,
                        created_bridge_name: None,
                        verify_report: report,
                        detail: format!(
                            "patched constant on field trait `{class_qname}#{member_name}`"
                        ),
                    });
                }
                return Err(DialectError::Compile {
                    span: None,
                    message: format!(
                        "member `{member_name}` not found on AVM2 class `{class_qname}`"
                    ),
                });
            }
        }
    };

    let (body_idx, body_arc) = working.body_for_method(target_method_idx).ok_or_else(|| {
        DialectError::Compile {
            span: None,
            message: format!("AVM2 method #{target_method_idx} has no method body"),
        }
    })?;
    let body_snapshot = (**body_arc).clone();
    let (decoded, raw_code_len) = {
        let raw_code = body_snapshot.code_bytes(&working.backing_bytes);
        (decode_instructions(raw_code).map_err(DialectError::Abc)?, raw_code.len() as u32)
    };

    // Determine which instruction indices to replace.
    let mut replace_indices = Vec::new();
    match selector {
        Avm2ConstantSelector::BytecodeOffset(off) => {
            let pos = decoded
                .iter()
                .position(|d| d.offset == *off)
                .ok_or_else(|| DialectError::Compile {
                    span: None,
                    message: format!(
                        "no AVM2 instruction starts at bytecode offset {off} in method #{target_method_idx}"
                    ),
                })?;
            if extract_avm2_push_constant(&working, &decoded[pos].op).is_none() {
                return Err(DialectError::Compile {
                    span: None,
                    message: format!(
                        "instruction at offset {off} ({:?}) is not a scalar/string constant push",
                        decoded[pos].op
                    ),
                });
            }
            replace_indices.push(pos);
        }
        Avm2ConstantSelector::MatchValue {
            expected,
            occurrence,
        } => {
            let mut matched_idx = 0usize;
            for (i, d) in decoded.iter().enumerate() {
                if let Some(found) = extract_avm2_push_constant(&working, &d.op) {
                    if avm2_const_matches(&found, expected) {
                        if occurrence.map_or(true, |want| want == matched_idx) {
                            replace_indices.push(i);
                        }
                        matched_idx += 1;
                    }
                }
            }
            if replace_indices.is_empty() {
                return Err(DialectError::Compile {
                    span: None,
                    message: format!(
                        "constant value {expected:?} (occurrence={occurrence:?}) not found in AVM2 method #{target_method_idx}"
                    ),
                });
            }
        }
    }

    let new_op = build_avm2_push_op(working.cpool_mut(), new_val)?;
    let mut reloc = RelocCode::from_decoded(&decoded, raw_code_len, &body_snapshot.exceptions);
    for &idx in &replace_indices {
        reloc.instrs[idx] = RelocInstr::Op(new_op.clone());
    }
    let (new_bytes, new_excs) = reloc.encode().map_err(DialectError::Abc)?;

    let mut new_body = body_snapshot;
    new_body.replace_compiled_code(new_bytes);
    new_body.exceptions = new_excs;

    let report = verify_and_autofill_body(&working, &mut new_body, hierarchy, movie_alias);
    if !report.ok {
        return Err(DialectError::VerificationFailed { report });
    }
    working.replace_method_body(body_idx, new_body)?;

    *abc = working;
    Ok(Avm2PatchOutcome {
        touched_class_idx,
        touched_method_indices: vec![target_method_idx],
        replaced_method_idx: None,
        created_bridge_name: None,
        verify_report: report,
        detail: format!(
            "patched {} constant occurrence(s) in AVM2 method #{target_method_idx}",
            replace_indices.len()
        ),
    })
}

// ============================================================================
// 4. inject_frame_script
// ============================================================================

/// Injects AS3 frame script statements onto `target_symbol` (`CharacterId::STAGE` or a `DefineSprite`)
/// at 1-based `frame_1based`.
///
/// - If `target_symbol` is already bound via `SymbolClass` to an AS3 class, locates/extends
///   `addFrameScript(frame_1based - 1, ...)` (or mutates the bound frame method in-place);
/// - If `target_symbol` has no `SymbolClass` binding, synthesizes a `MovieClip` subclass
///   `afdec.timeline.AutoTimeline_<id>`, binds it via `SymbolClass`, and verifies both ABC and SWF.
#[allow(clippy::too_many_arguments)]
pub fn avm2_inject_frame_script(
    container: &mut SwfContainer,
    abcs: &mut Vec<AbcFileSnapshot>,
    target_symbol: CharacterId,
    frame_1based: u16,
    placement: Avm2FrameInjectPlacement,
    stmts_source: &str,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<Avm2PatchOutcome, DialectError> {
    // 1. Validate symbol and frame range.
    let frame_count = if target_symbol.is_stage() {
        container.header.frame_count
    } else {
        container
            .sprite(target_symbol)
            .map(|sp| sp.frame_count)
            .ok_or_else(|| DialectError::Compile {
                span: None,
                message: format!("DefineSprite({}) not found in SWF container", target_symbol.0),
            })?
    };
    if frame_1based == 0 || frame_1based > frame_count.max(1) {
        return Err(DialectError::Compile {
            span: None,
            message: format!(
                "frame {frame_1based} out of range (1..={}) for symbol {}",
                frame_count.max(1),
                target_symbol.0
            ),
        });
    }

    let injected_stmts = parse_stmts(stmts_source)?;
    let frame0 = i32::from(frame_1based - 1);

    let mut working_container = container.clone();
    let mut working_abcs = abcs.clone();

    // Ensure at least one AbcFileSnapshot exists in the movie.
    if working_abcs.is_empty() {
        let new_slot_id = working_container.next_root_slot_id();
        let empty_abc = AbcFileSnapshot::new_empty(AbcId(0), new_slot_id, "afdec_timeline");
        let new_slot = TagSlot::new_parsed(
            new_slot_id,
            TypedTag::DoAbc2(DoAbc2Tag {
                flags: 1,
                name: SwfString::from_utf8("afdec_timeline"),
                abc_data: PayloadSlice::empty_owned(),
            }),
        );
        let insert_pos = working_container
            .tags
            .iter()
            .position(|t| t.code == tag_code::SHOW_FRAME)
            .unwrap_or_else(|| working_container.tags.len().saturating_sub(1));
        working_container.insert_tag_respecting_clusters(insert_pos, new_slot);
        working_abcs.push(empty_abc);
    }

    // 2. Check existing SymbolClass binding for `target_symbol`.
    let existing_class_qname = find_symbol_class_binding(&working_container, target_symbol);

    let outcome = if let Some(qname) = existing_class_qname {
        let (abc_pos, cidx) = working_abcs
            .iter()
            .enumerate()
            .find_map(|(ai, a)| find_class_by_qname(a, &qname).map(|ci| (ai, ci)))
            .ok_or_else(|| DialectError::Compile {
                span: None,
                message: format!(
                    "SymbolClass binds symbol {} to `{qname}`, but class was not found in movie ABCs",
                    target_symbol.0
                ),
            })?;

        let abc = &mut working_abcs[abc_pos];
        let iinit_idx = abc.instances[cidx].iinit;
        let (mut ctor_decl, _) = lift_method(abc, iinit_idx).map_err(DialectError::Abc)?;
        ctor_decl.kind = MethodKind::Constructor;

        // Inspect constructor for an existing `addFrameScript(..., frame0, fn_name, ...)`.
        let existing_frame_fn = ctor_decl
            .body
            .as_deref()
            .and_then(|stmts| find_bound_frame_script_fn(stmts, frame0));

        if let Some(fn_name) = existing_frame_fn {
            // Mutate existing frame script method in place.
            let (_, _, midx, _) =
                find_method_trait(abc, cidx, &fn_name, None).ok_or_else(|| {
                    DialectError::Compile {
                        span: None,
                        message: format!(
                            "bound frame script method `{fn_name}` not found on class `{qname}`"
                        ),
                    }
                })?;
            let (mut mdecl, _) = lift_method(abc, midx).map_err(DialectError::Abc)?;
            let mut body = mdecl.body.take().unwrap_or_default();
            match placement {
                Avm2FrameInjectPlacement::Prepend => {
                    let mut combined = injected_stmts;
                    combined.extend(body);
                    body = combined;
                }
                Avm2FrameInjectPlacement::Append => {
                    body.extend(injected_stmts);
                }
                Avm2FrameInjectPlacement::Replace => {
                    body = injected_stmts;
                }
            }
            mdecl.body = Some(body);
            let mut env = ClassCompileEnv::from_existing_class(abc, Some(cidx), &[]);
            register_existing_class_protected_chain(abc, cidx, &mut env, hierarchy)?;
            let scope_d = default_init_scope_for_class(abc, Some(cidx), false);
            let compiled = compile_method_decl(
                abc,
                midx,
                &mdecl,
                &env,
                scope_d,
                &[],
                hierarchy,
                movie_alias,
            )?;
            abc.methods[midx as usize] = Arc::new(compiled.method_info);
            if let Some((bi, _)) = abc.body_for_method(midx) {
                abc.replace_method_body(bi, compiled.body_slot)?;
            } else {
                abc.bodies.push(Arc::new(compiled.body_slot));
            }
            let report = verify_abc(abc, hierarchy, movie_alias);
            if !report.ok {
                return Err(DialectError::VerificationFailed { report });
            }
            write_abc_to_swf(&mut working_container, abc, &AbcEmitOptions::default())?;
            Avm2PatchOutcome {
                touched_class_idx: Some(cidx),
                touched_method_indices: vec![midx],
                replaced_method_idx: None,
                created_bridge_name: Some(fn_name),
                verify_report: report,
                detail: format!(
                    "updated existing AS3 frame script for symbol {} frame {frame_1based} on `{qname}`",
                    target_symbol.0
                ),
            }
        } else {
            // Add a fresh frame method `__afdec_frame_<frame>` and register it in `iinit` via `addFrameScript`.
            let fn_name = allocate_unique_frame_method_name(abc, cidx, frame_1based);
            let member_src = format!("public function {fn_name}():void {{ {stmts_source} }}");
            let add_out = avm2_add_trait(abc, &qname, &member_src, hierarchy, movie_alias)?;

            // Append `this.addFrameScript(frame0, this.<fn_name>);` to constructor `iinit`.
            let add_call = Stmt::Expr(Expr::Call {
                callee: Box::new(Expr::Member {
                    object: Box::new(Expr::This),
                    prop: PropName::simple("addFrameScript"),
                }),
                args: vec![
                    Expr::Int(frame0),
                    Expr::Member {
                        object: Box::new(Expr::This),
                        prop: PropName::simple(fn_name.as_str()),
                    },
                ],
            });
            let mut ctor_body = ctor_decl.body.take().unwrap_or_default();
            ctor_body.push(add_call);
            ctor_decl.body = Some(ctor_body);

            let mut env = ClassCompileEnv::from_existing_class(abc, Some(cidx), &[]);
            register_existing_class_protected_chain(abc, cidx, &mut env, hierarchy)?;
            let scope_d = default_init_scope_for_class(abc, Some(cidx), false);
            let compiled_ctor = compile_method_decl(
                abc,
                iinit_idx,
                &ctor_decl,
                &env,
                scope_d,
                &[],
                hierarchy,
                movie_alias,
            )?;
            abc.methods[iinit_idx as usize] = Arc::new(compiled_ctor.method_info);
            if let Some((bi, _)) = abc.body_for_method(iinit_idx) {
                abc.replace_method_body(bi, compiled_ctor.body_slot)?;
            } else {
                abc.bodies.push(Arc::new(compiled_ctor.body_slot));
            }

            let report = verify_abc(abc, hierarchy, movie_alias);
            if !report.ok {
                return Err(DialectError::VerificationFailed { report });
            }
            write_abc_to_swf(&mut working_container, abc, &AbcEmitOptions::default())?;
            let mut touched = add_out.touched_method_indices;
            touched.push(iinit_idx);
            Avm2PatchOutcome {
                touched_class_idx: Some(cidx),
                touched_method_indices: touched,
                replaced_method_idx: None,
                created_bridge_name: Some(fn_name),
                verify_report: report,
                detail: format!(
                    "injected AS3 addFrameScript({frame0}) on `{qname}` for symbol {} frame {frame_1based}",
                    target_symbol.0
                ),
            }
        }
    } else {
        // Unbound symbol: synthesize `afdec.timeline.AutoTimeline_<id> extends flash.display.MovieClip`.
        let abc = &mut working_abcs[0];
        let mut seq = 0u32;
        let (cls_short, cls_qname) = loop {
            let short = if seq == 0 {
                format!("AutoTimeline_{}", target_symbol.0)
            } else {
                format!("AutoTimeline_{}_{seq}", target_symbol.0)
            };
            let q = format!("afdec.timeline.{short}");
            if find_class_by_qname(abc, &q).is_none() {
                break (short, q);
            }
            seq = seq.saturating_add(1);
        };
        let fn_name = format!("__afdec_frame_{frame_1based}");
        let unit_src = format!(
            "package afdec.timeline {{\n\
             import flash.display.MovieClip;\n\
             public dynamic class {cls_short} extends MovieClip {{\n\
                 public function {cls_short}() {{\n\
                     super();\n\
                     this.addFrameScript({frame0}, this.{fn_name});\n\
                 }}\n\
                 public function {fn_name}():void {{\n\
                     {stmts_source}\n\
                 }}\n\
             }}\n\
             }}\n"
        );
        let comp_res = compile_unit_into_abc(abc, &unit_src, hierarchy, movie_alias)?;
        let cidx = comp_res.class_indices.first().copied();
        let report = verify_abc(abc, hierarchy, movie_alias);
        if !report.ok {
            return Err(DialectError::VerificationFailed { report });
        }
        write_abc_to_swf(&mut working_container, abc, &AbcEmitOptions::default())?;
        upsert_symbol_class_binding(&mut working_container, target_symbol, &cls_qname);

        let touched = cidx
            .map(|ci| {
                let mut m = vec![abc.instances[ci].iinit];
                for tr in &abc.instances[ci].traits {
                    if let TraitData::Method { method, .. } = tr.data {
                        m.push(method);
                    }
                }
                m
            })
            .unwrap_or_default();

        Avm2PatchOutcome {
            touched_class_idx: cidx,
            touched_method_indices: touched,
            replaced_method_idx: None,
            created_bridge_name: Some(fn_name),
            verify_report: report,
            detail: format!(
                "synthesized `{cls_qname}` with addFrameScript({frame0}) and bound SymbolClass({})",
                target_symbol.0
            ),
        }
    };

    // Verify SWF container structural invariants (Define-Before-Use for SymbolClass, ShowFrame, End).
    let swf_rep = verify_container(&working_container, movie_alias);
    if !swf_rep.ok {
        return Err(DialectError::VerificationFailed { report: swf_rep });
    }

    *container = working_container;
    *abcs = working_abcs;
    Ok(outcome)
}

// ============================================================================
// 5. replace_basic_block
// ============================================================================

/// Surgically replaces a single-entry CFG basic-block range `[start_block..=end_block]` in
/// `method_idx` with either `raw_bytecode` assembly (`Asm`) or `Afdec-AS3` statements (`Statements`),
/// relocating all branches/`lookupswitch`/`ExceptionInfo`s and enforcing predecessor/successor
/// stack-height and scope-depth contracts via `verify_and_autofill_body`.
pub fn avm2_replace_basic_block(
    abc: &mut AbcFileSnapshot,
    method_idx: u32,
    range: &Avm2BlockRange,
    payload: &Avm2BlockPayload,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<Avm2PatchOutcome, DialectError> {
    let mut working = abc.clone();
    let (owner_cidx, _is_ctor, is_static) = find_method_owner(&working, method_idx);

    let (body_idx, body_arc) = working.body_for_method(method_idx).ok_or_else(|| {
        DialectError::Compile {
            span: None,
            message: format!("AVM2 method #{method_idx} has no method body"),
        }
    })?;
    let body_snapshot = (**body_arc).clone();
    let (decoded, raw_code_len) = {
        let raw_code = body_snapshot.code_bytes(&working.backing_bytes);
        (decode_instructions(raw_code).map_err(DialectError::Abc)?, raw_code.len() as u32)
    };
    let cfg = build_cfg(decoded.clone(), raw_code_len, &body_snapshot.exceptions);

    let (start_bid, end_bid) = match range {
        Avm2BlockRange::BlockIds {
            start_block,
            end_block,
        } => {
            if *start_block > *end_block || (*end_block as usize) >= cfg.blocks.len() {
                return Err(DialectError::Compile {
                    span: None,
                    message: format!(
                        "invalid AVM2 basic block range {}..={} (method has {} blocks)",
                        start_block,
                        end_block,
                        cfg.blocks.len()
                    ),
                });
            }
            (BasicBlockId(*start_block), BasicBlockId(*end_block))
        }
        Avm2BlockRange::BytecodeSpan {
            start_offset,
            end_offset,
        } => {
            let sb = cfg.block_by_offset(*start_offset).ok_or_else(|| DialectError::Compile {
                span: None,
                message: format!(
                    "start_offset {start_offset} does not align to any AVM2 basic block start"
                ),
            })?;
            let eb = cfg
                .blocks
                .iter()
                .find(|b| b.end_offset == *end_offset)
                .map(|b| b.id)
                .ok_or_else(|| DialectError::Compile {
                    span: None,
                    message: format!(
                        "end_offset {end_offset} does not align to any AVM2 basic block end"
                    ),
                })?;
            if sb.0 > eb.0 {
                return Err(DialectError::Compile {
                    span: None,
                    message: format!(
                        "bytecode span [{start_offset}..{end_offset}) resolves to inverted blocks {}..{}",
                        sb.0, eb.0
                    ),
                });
            }
            (sb, eb)
        }
    };

    let instr_start = cfg.blocks[start_bid.0 as usize].instr_range.start;
    let instr_end = cfg.blocks[end_bid.0 as usize].instr_range.end;

    // Lift full method body to symbolic RelocCode.
    let reloc = RelocCode::from_decoded(&decoded, raw_code_len, &body_snapshot.exceptions);

    // Single-entry check: reject if any instruction outside [instr_start..instr_end) or any
    // exception target jumps strictly INSIDE (instr_start..instr_end).
    for (idx, ins) in reloc.instrs.iter().enumerate() {
        if idx >= instr_start && idx < instr_end {
            continue;
        }
        let check_tgt = |t: RelocTarget| -> Result<(), DialectError> {
            if let RelocTarget::Label(RelocLabel(lbl)) = t {
                let li = lbl as usize;
                if li > instr_start && li < instr_end {
                    return Err(DialectError::Compile {
                        span: None,
                        message: format!(
                            "external instruction #{idx} branches into interior of replaced basic block range ({}..={})",
                            start_bid.0, end_bid.0
                        ),
                    });
                }
            }
            Ok(())
        };
        match ins {
            RelocInstr::Branch { target, .. } => check_tgt(*target)?,
            RelocInstr::LookupSwitch {
                default_target,
                case_targets,
            } => {
                check_tgt(*default_target)?;
                for &ct in case_targets {
                    check_tgt(ct)?;
                }
            }
            RelocInstr::Op(_) => {}
        }
    }
    for exc in &reloc.exceptions {
        if let RelocTarget::Label(RelocLabel(lbl)) = exc.target {
            let li = lbl as usize;
            if li > instr_start && li < instr_end {
                return Err(DialectError::Compile {
                    span: None,
                    message: format!(
                        "exception handler target lands inside interior of replaced block range ({}..={})",
                        start_bid.0, end_bid.0
                    ),
                });
            }
        }
    }

    // Build external label map (`@bb<k>` -> original block start instruction index, `@next` -> instr_end).
    let mut ext_name_to_orig_idx: FxHashMap<String, usize> = FxHashMap::default();
    let mut ext_names: Vec<String> = Vec::with_capacity(cfg.blocks.len() + 1);
    for blk in &cfg.blocks {
        let name = format!("@bb{}", blk.id.0);
        ext_name_to_orig_idx.insert(name.clone(), blk.instr_range.start);
        ext_names.push(name);
    }
    ext_name_to_orig_idx.insert("@next".to_owned(), instr_end);
    ext_names.push("@next".to_owned());

    // Build parameter register mapping from MethodInfo so Statements/Asm can reference params by name.
    let m_info = working.methods[method_idx as usize].clone();
    let return_type = multiname_to_typeref(&working, m_info.return_type);
    let is_void = return_type.is_void();
    let mut param_names = Vec::with_capacity(m_info.param_types.len());
    for (i, &pt) in m_info.param_types.iter().enumerate() {
        let pname = m_info
            .param_names
            .as_ref()
            .and_then(|ns| ns.get(i).copied())
            .and_then(|sidx| working.cpool.get_string(sidx).ok().flatten())
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| AbcString::from_utf8(&format!("arg{i}")));
        param_names.push((pname, 1 + i as u32, multiname_to_typeref(&working, pt)));
    }
    // Also bind existing debug-named local registers (`1 + param_count .. local_count`) so
    // `Avm2BlockPayload::Statements` and `Asm` can read/write existing local variables directly!
    {
        let min_local_reg = m_info.required_entry_locals();
        let mut seen_regs: FxHashSet<u32> = param_names.iter().map(|(_, r, _)| *r).collect();
        let mut seen_names: FxHashSet<AbcString> =
            param_names.iter().map(|(n, _, _)| n.clone()).collect();
        if m_info.flags.contains(MethodFlags::NEED_ARGUMENTS)
            && !m_info.flags.contains(MethodFlags::NEED_REST)
        {
            let areg = 1 + m_info.param_types.len() as u32;
            let aname = AbcString::from_utf8("arguments");
            if seen_regs.insert(areg) && seen_names.insert(aname.clone()) {
                param_names.push((aname, areg, TypeRef::simple("Array")));
            }
        }
        for ins in &decoded {
            if let Avm2Op::Debug {
                debug_type: 1,
                name,
                reg,
                ..
            } = ins.op
            {
                let actual_reg = u32::from(reg) + 1;
                if actual_reg >= min_local_reg
                    && actual_reg < body_snapshot.local_count
                    && seen_regs.insert(actual_reg)
                {
                    if let Ok(Some(lname)) = working.cpool.get_string(name) {
                        if !lname.is_empty() && seen_names.insert(lname.clone()) {
                            param_names.push((lname.clone(), actual_reg, TypeRef::Any));
                        }
                    }
                }
            }
        }
    }

    let mut env = ClassCompileEnv::from_existing_class(&working, owner_cidx, &[]);
    if let Some(cidx) = owner_cidx {
        register_existing_class_protected_chain(&mut working, cidx, &mut env, hierarchy)?;
    }
    let (frag_instrs, frag_excs) = match payload {
        Avm2BlockPayload::Asm(asm_src) => {
            let wrapped = format!(
                "raw_bytecode(in: [], out: [], stack_delta: 0) {{\n{asm_src}\n}}"
            );
            let mut stmts = parse_stmts(&wrapped)?;
            let rb = match stmts.first_mut() {
                Some(Stmt::RawBytecode(rb)) => std::mem::replace(
                    rb,
                    crate::ast::RawBytecodeBlock {
                        inputs: Vec::new(),
                        outputs: Vec::new(),
                        stack_delta: 0,
                        items: Vec::new(),
                        span: afdec_core::SourceSpan::default(),
                    },
                ),
                _ => {
                    return Err(DialectError::Compile {
                        span: None,
                        message: "failed to parse raw_bytecode block replacement".to_owned(),
                    });
                }
            };
            compile_block_fragment(
                &mut working,
                &env,
                is_static,
                is_void,
                &return_type,
                body_snapshot.init_scope_depth,
                body_snapshot.local_count.max(m_info.required_entry_locals()),
                &param_names,
                &ext_names,
                Some(&rb),
                None,
                hierarchy,
                movie_alias,
            )?
        }
        Avm2BlockPayload::Statements(stmt_src) => {
            let stmts = parse_stmts(stmt_src)?;
            compile_block_fragment(
                &mut working,
                &env,
                is_static,
                is_void,
                &return_type,
                body_snapshot.init_scope_depth,
                body_snapshot.local_count.max(m_info.required_entry_locals()),
                &param_names,
                &ext_names,
                None,
                Some(&stmts),
                hierarchy,
                movie_alias,
            )?
        }
    };

    let old_span_len = instr_end - instr_start;
    let new_span_len = frag_instrs.len();
    let shift_delta: i64 = new_span_len as i64 - old_span_len as i64;

    let remap_orig_idx = |orig: usize| -> RelocLabel {
        if orig <= instr_start {
            RelocLabel(orig as u32)
        } else if orig >= instr_end {
            RelocLabel((orig as i64 + shift_delta) as u32)
        } else {
            // Interior boundary clamped to start of replacement block
            RelocLabel(instr_start as u32)
        }
    };

    let remap_orig_target = |t: RelocTarget| -> RelocTarget {
        match t {
            RelocTarget::Label(RelocLabel(idx)) => RelocTarget::Label(remap_orig_idx(idx as usize)),
            RelocTarget::RawDelta(d) => RelocTarget::RawDelta(d),
        }
    };

    let resolve_frag_target = |t: &FragmentTarget| -> Result<RelocTarget, DialectError> {
        match t {
            FragmentTarget::Local(local_pos) => {
                Ok(RelocTarget::Label(RelocLabel(instr_start as u32 + *local_pos)))
            }
            FragmentTarget::External(name) => {
                let orig = *ext_name_to_orig_idx.get(name).ok_or_else(|| DialectError::Compile {
                    span: None,
                    message: format!("unknown external block label `{name}`"),
                })?;
                Ok(RelocTarget::Label(remap_orig_idx(orig)))
            }
        }
    };

    // Assemble spliced `RelocCode`.
    let mut spliced_instrs = Vec::with_capacity(reloc.instrs.len() - old_span_len + new_span_len);
    for ins in &reloc.instrs[..instr_start] {
        spliced_instrs.push(remap_reloc_instr(ins, &remap_orig_target));
    }
    for fins in &frag_instrs {
        match fins {
            FragmentInstr::Op(op) => spliced_instrs.push(RelocInstr::Op(op.clone())),
            FragmentInstr::Branch { opcode, target } => spliced_instrs.push(RelocInstr::Branch {
                opcode: *opcode,
                target: resolve_frag_target(target)?,
            }),
            FragmentInstr::LookupSwitch {
                default_target,
                case_targets,
            } => spliced_instrs.push(RelocInstr::LookupSwitch {
                default_target: resolve_frag_target(default_target)?,
                case_targets: case_targets
                    .iter()
                    .map(resolve_frag_target)
                    .collect::<Result<Vec<_>, _>>()?,
            }),
        }
    }
    for ins in &reloc.instrs[instr_end..] {
        spliced_instrs.push(remap_reloc_instr(ins, &remap_orig_target));
    }

    let mut spliced_excs: Vec<RelocException> = reloc
        .exceptions
        .iter()
        .map(|e| RelocException {
            from: remap_orig_target(e.from),
            to: remap_orig_target(e.to),
            target: remap_orig_target(e.target),
            exc_type: e.exc_type,
            var_name: e.var_name,
        })
        .collect();
    for fe in &frag_excs {
        spliced_excs.push(RelocException {
            from: resolve_frag_target(&fe.from)?,
            to: resolve_frag_target(&fe.to)?,
            target: resolve_frag_target(&fe.target)?,
            exc_type: fe.exc_type,
            var_name: fe.var_name,
        });
    }

    let spliced = RelocCode {
        instrs: spliced_instrs,
        exceptions: spliced_excs,
    };
    let (new_bytes, new_excs) = spliced.encode().map_err(DialectError::Abc)?;

    let mut new_body = body_snapshot;
    new_body.replace_compiled_code(new_bytes);
    new_body.exceptions = new_excs;

    let report = verify_and_autofill_body(&working, &mut new_body, hierarchy, movie_alias);
    if !report.ok {
        return Err(DialectError::VerificationFailed { report });
    }
    working.replace_method_body(body_idx, new_body)?;

    *abc = working;
    Ok(Avm2PatchOutcome {
        touched_class_idx: owner_cidx,
        touched_method_indices: vec![method_idx],
        replaced_method_idx: None,
        created_bridge_name: None,
        verify_report: report,
        detail: format!(
            "replaced AVM2 basic blocks {}..={} in method #{method_idx} ({old_span_len} -> {new_span_len} instrs)",
            start_bid.0, end_bid.0
        ),
    })
}

// ============================================================================
// Internal Helpers
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraitGroup {
    Value,
    Getter,
    Setter,
}

fn check_no_trait_collision(
    abc: &AbcFileSnapshot,
    cidx: usize,
    is_static: bool,
    ns_idx: u32,
    name: &AbcString,
    new_group: TraitGroup,
) -> Result<(), DialectError> {
    let traits = if is_static {
        &abc.classes[cidx].traits
    } else {
        &abc.instances[cidx].traits
    };
    for tr in traits {
        let (_, lname, tr_ns) = extract_qname_parts(abc, tr.name);
        if &lname != name || tr_ns != ns_idx {
            continue;
        }
        let existing_group = match tr.data {
            TraitData::Getter { .. } => TraitGroup::Getter,
            TraitData::Setter { .. } => TraitGroup::Setter,
            _ => TraitGroup::Value,
        };
        let allowed_pair = matches!(
            (existing_group, new_group),
            (TraitGroup::Getter, TraitGroup::Setter) | (TraitGroup::Setter, TraitGroup::Getter)
        );
        if !allowed_pair {
            return Err(DialectError::Compile {
                span: None,
                message: format!(
                    "duplicate trait `{}` in namespace ns#{ns_idx} on class #{cidx}",
                    name.as_str()
                ),
            });
        }
    }
    Ok(())
}

/// Simulates `avmplus` `Traits::buildBindings` sequential slot allocation, returning a map
/// `trait_index -> effective_1based_slot_id` for every slot-bearing trait (`Slot`, `Const`, `Class`, `Function`).
fn compute_effective_avmplus_slot_ids(traits: &[TraitInfo]) -> FxHashMap<usize, u32> {
    let mut used_explicit = FxHashSet::default();
    for tr in traits {
        match tr.data {
            TraitData::Slot { slot_id, .. }
            | TraitData::Const { slot_id, .. }
            | TraitData::Class { slot_id, .. }
            | TraitData::Function { slot_id, .. }
                if slot_id > 0 =>
            {
                used_explicit.insert(slot_id);
            }
            _ => {}
        }
    }

    let mut assigned = used_explicit;
    let mut next_free = 1u32;
    let mut out = FxHashMap::default();

    for (idx, tr) in traits.iter().enumerate() {
        let raw_sid = match tr.data {
            TraitData::Slot { slot_id, .. }
            | TraitData::Const { slot_id, .. }
            | TraitData::Class { slot_id, .. }
            | TraitData::Function { slot_id, .. } => Some(slot_id),
            _ => None,
        };
        if let Some(sid) = raw_sid {
            let eff = if sid > 0 {
                sid
            } else {
                while assigned.contains(&next_free) {
                    next_free += 1;
                }
                let chosen = next_free;
                assigned.insert(chosen);
                next_free += 1;
                chosen
            };
            out.insert(idx, eff);
        }
    }
    out
}

/// Allocates a strictly `avmplus`-legal `slot_id` (`1 <= slot_id <= new_slot_count`) for a newly
/// appended `Slot`/`Const` trait, avoiding collision with both explicit `slot_id > 0` and
/// auto-assigned `slot_id == 0` traits.
fn allocate_avmplus_slot_id(existing_traits: &[TraitInfo]) -> u32 {
    let eff = compute_effective_avmplus_slot_ids(existing_traits);
    let new_total = eff.len() as u32 + 1;
    let used: FxHashSet<u32> = eff.values().copied().collect();
    if !used.contains(&new_total) {
        return new_total;
    }
    for cand in (1..=new_total).rev() {
        if !used.contains(&cand) {
            return cand;
        }
    }
    0
}

fn split_accessor_prefix(member_name: &str) -> (Option<MethodKind>, &str) {
    if let Some(rest) = member_name.strip_prefix("get:") {
        (Some(MethodKind::Getter), rest)
    } else if let Some(rest) = member_name.strip_prefix("set:") {
        (Some(MethodKind::Setter), rest)
    } else {
        (None, member_name)
    }
}

fn find_method_trait(
    abc: &AbcFileSnapshot,
    cidx: usize,
    member_name: &str,
    ns_anchor: Option<u32>,
) -> Option<(bool, usize, u32, MethodKind)> {
    let (acc_filter, raw_name) = split_accessor_prefix(member_name);
    for (is_static, traits) in [
        (false, &abc.instances[cidx].traits),
        (true, &abc.classes[cidx].traits),
    ] {
        for (pos, tr) in traits.iter().enumerate() {
            let (_, lname, tr_ns) = extract_qname_parts(abc, tr.name);
            if lname.as_str() != raw_name {
                continue;
            }
            if let Some(anchor) = ns_anchor {
                if tr_ns != anchor {
                    continue;
                }
            }
            match (acc_filter, &tr.data) {
                (None, TraitData::Method { method, .. }) => {
                    return Some((is_static, pos, *method, MethodKind::Normal));
                }
                (None | Some(MethodKind::Getter), TraitData::Getter { method, .. }) => {
                    return Some((is_static, pos, *method, MethodKind::Getter));
                }
                (None | Some(MethodKind::Setter), TraitData::Setter { method, .. }) => {
                    return Some((is_static, pos, *method, MethodKind::Setter));
                }
                (None, TraitData::Function { function, .. }) => {
                    return Some((is_static, pos, *function, MethodKind::Normal));
                }
                _ => {}
            }
        }
    }
    None
}

fn collect_class_method_indices(abc: &AbcFileSnapshot, cidx: usize, is_static: bool) -> Vec<u32> {
    let mut out = Vec::new();
    if is_static {
        out.push(abc.classes[cidx].cinit);
        for tr in &abc.classes[cidx].traits {
            match tr.data {
                TraitData::Method { method, .. }
                | TraitData::Getter { method, .. }
                | TraitData::Setter { method, .. } => out.push(method),
                TraitData::Function { function, .. } => out.push(function),
                _ => {}
            }
        }
    } else {
        out.push(abc.instances[cidx].iinit);
        for tr in &abc.instances[cidx].traits {
            match tr.data {
                TraitData::Method { method, .. }
                | TraitData::Getter { method, .. }
                | TraitData::Setter { method, .. } => out.push(method),
                TraitData::Function { function, .. } => out.push(function),
                _ => {}
            }
        }
    }
    out
}

fn sanitize_ident_fragment(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "fn".to_owned()
    } else {
        s
    }
}

/// Rewrites direct calls `<alias>(args...)` in `stmts` to `<bridge_callee>(args...)`.
/// Returns `true` if `<alias>` is also referenced as a first-class value (requiring a local binding).
fn rewrite_orig_alias_in_stmts(stmts: &mut [Stmt], alias: &str, bridge_callee: &Expr) -> bool {
    let mut used_as_value = false;
    for st in stmts {
        used_as_value |= rewrite_orig_alias_in_stmt(st, alias, bridge_callee);
    }
    used_as_value
}

fn rewrite_orig_alias_in_stmt(stmt: &mut Stmt, alias: &str, bridge_callee: &Expr) -> bool {
    match stmt {
        Stmt::Block(v) => rewrite_orig_alias_in_stmts(v, alias, bridge_callee),
        Stmt::VarDecl { decls, .. } => {
            let mut u = false;
            for d in decls {
                if let Some(ref mut e) = d.init {
                    u |= rewrite_orig_alias_in_expr(e, alias, bridge_callee);
                }
            }
            u
        }
        Stmt::Expr(e) | Stmt::Throw(e) | Stmt::DefaultXmlNamespace(e) => {
            rewrite_orig_alias_in_expr(e, alias, bridge_callee)
        }
        Stmt::Return(Some(e)) => rewrite_orig_alias_in_expr(e, alias, bridge_callee),
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            let mut u = rewrite_orig_alias_in_expr(cond, alias, bridge_callee);
            u |= rewrite_orig_alias_in_stmts(then_branch, alias, bridge_callee);
            if let Some(eb) = else_branch {
                u |= rewrite_orig_alias_in_stmts(eb, alias, bridge_callee);
            }
            u
        }
        Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
            let mut u = rewrite_orig_alias_in_expr(cond, alias, bridge_callee);
            u |= rewrite_orig_alias_in_stmts(body, alias, bridge_callee);
            u
        }
        Stmt::For {
            init,
            cond,
            update,
            body,
            ..
        } => {
            let mut u = false;
            if let Some(i) = init {
                u |= rewrite_orig_alias_in_stmt(i, alias, bridge_callee);
            }
            if let Some(c) = cond {
                u |= rewrite_orig_alias_in_expr(c, alias, bridge_callee);
            }
            if let Some(up) = update {
                u |= rewrite_orig_alias_in_expr(up, alias, bridge_callee);
            }
            u |= rewrite_orig_alias_in_stmts(body, alias, bridge_callee);
            u
        }
        Stmt::ForIn { object, body, .. } | Stmt::With { object, body } => {
            let mut u = rewrite_orig_alias_in_expr(object, alias, bridge_callee);
            u |= rewrite_orig_alias_in_stmts(body, alias, bridge_callee);
            u
        }
        Stmt::Switch { expr, cases, .. } => {
            let mut u = rewrite_orig_alias_in_expr(expr, alias, bridge_callee);
            for c in cases {
                for l in c.labels.iter_mut().flatten() {
                    u |= rewrite_orig_alias_in_expr(l, alias, bridge_callee);
                }
                u |= rewrite_orig_alias_in_stmts(&mut c.stmts, alias, bridge_callee);
            }
            u
        }
        Stmt::Try {
            try_body,
            catches,
            finally_body,
        } => {
            let mut u = rewrite_orig_alias_in_stmts(try_body, alias, bridge_callee);
            for c in catches {
                u |= rewrite_orig_alias_in_stmts(&mut c.body, alias, bridge_callee);
            }
            if let Some(fb) = finally_body {
                u |= rewrite_orig_alias_in_stmts(fb, alias, bridge_callee);
            }
            u
        }
        Stmt::Labeled { stmt, .. } => rewrite_orig_alias_in_stmt(stmt, alias, bridge_callee),
        _ => false,
    }
}

fn is_alias_expr(expr: &Expr, alias: &str) -> bool {
    match expr {
        Expr::Local(id) => id.as_str() == alias,
        Expr::Lexical(PropName::Ident {
            ns: PropQualifier::None,
            is_attr: false,
            name,
        }) => name.as_str() == alias,
        _ => false,
    }
}

fn rewrite_orig_alias_in_expr(expr: &mut Expr, alias: &str, bridge_callee: &Expr) -> bool {
    match expr {
        Expr::Call { callee, args } => {
            let mut u = false;
            for a in args {
                u |= rewrite_orig_alias_in_expr(a, alias, bridge_callee);
            }
            if is_alias_expr(callee, alias) {
                **callee = bridge_callee.clone();
            } else {
                u |= rewrite_orig_alias_in_expr(callee, alias, bridge_callee);
            }
            u
        }
        Expr::Local(id) if id.as_str() == alias => true,
        Expr::Lexical(PropName::Ident {
            ns: PropQualifier::None,
            is_attr: false,
            name,
        }) if name.as_str() == alias => true,
        Expr::Member { object, prop } | Expr::Descendants { object, prop } => {
            let mut u = rewrite_orig_alias_in_expr(object, alias, bridge_callee);
            if let PropName::Computed { expr: pe, .. } = prop {
                u |= rewrite_orig_alias_in_expr(pe, alias, bridge_callee);
            }
            u
        }
        Expr::Binary { lhs, rhs, .. }
        | Expr::Assign {
            target: lhs,
            value: rhs,
            ..
        }
        | Expr::IsLate { lhs, rhs }
        | Expr::AsLate { lhs, rhs } => {
            let mut u = rewrite_orig_alias_in_expr(lhs, alias, bridge_callee);
            u |= rewrite_orig_alias_in_expr(rhs, alias, bridge_callee);
            u
        }
        Expr::Unary { expr: e, .. }
        | Expr::Delete(e)
        | Expr::IsType { expr: e, .. }
        | Expr::AsType { expr: e, .. }
        | Expr::Coerce { expr: e, .. } => rewrite_orig_alias_in_expr(e, alias, bridge_callee),
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            let mut u = rewrite_orig_alias_in_expr(cond, alias, bridge_callee);
            u |= rewrite_orig_alias_in_expr(then_expr, alias, bridge_callee);
            u |= rewrite_orig_alias_in_expr(else_expr, alias, bridge_callee);
            u
        }
        Expr::ArrayLit(es) | Expr::VectorLit { elems: es, .. } | Expr::Comma(es) => {
            let mut u = false;
            for e in es {
                u |= rewrite_orig_alias_in_expr(e, alias, bridge_callee);
            }
            u
        }
        Expr::ObjectLit(pairs) => {
            let mut u = false;
            for (_, v) in pairs {
                u |= rewrite_orig_alias_in_expr(v, alias, bridge_callee);
            }
            u
        }
        Expr::New { callee, args } => {
            let mut u = rewrite_orig_alias_in_expr(callee, alias, bridge_callee);
            for a in args {
                u |= rewrite_orig_alias_in_expr(a, alias, bridge_callee);
            }
            u
        }
        Expr::SuperCall(args) | Expr::SuperMethodCall { args, .. } | Expr::Intrinsic { args, .. } => {
            let mut u = false;
            for a in args {
                u |= rewrite_orig_alias_in_expr(a, alias, bridge_callee);
            }
            u
        }
        Expr::Function(cl) => rewrite_orig_alias_in_stmts(&mut cl.body, alias, bridge_callee),
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn patch_trait_field_constant(
    abc: &mut AbcFileSnapshot,
    cidx: usize,
    member_name: &str,
    ns_anchor: Option<u32>,
    selector: &Avm2ConstantSelector,
    new_val: &Avm2ConstantValue,
    hierarchy: Option<&dyn ClassHierarchyProvider>,
    movie_alias: &str,
) -> Result<(bool, Vec<u32>), DialectError> {
    let mut found_trait: Option<(bool, usize, u32, Option<ConstantKind>)> = None;
    for is_static in [false, true] {
        let traits = if is_static {
            &abc.classes[cidx].traits
        } else {
            &abc.instances[cidx].traits
        };
        for (pos, tr) in traits.iter().enumerate() {
            let (_, lname, tr_ns) = extract_qname_parts(abc, tr.name);
            if lname.as_str() == member_name && ns_anchor.map_or(true, |a| a == tr_ns) {
                if let TraitData::Slot { vindex, vkind, .. } | TraitData::Const { vindex, vkind, .. } =
                    tr.data
                {
                    found_trait = Some((is_static, pos, vindex, vkind));
                    break;
                }
            }
        }
        if found_trait.is_some() {
            break;
        }
    }
    let Some((is_static, pos, cur_vindex, cur_vkind)) = found_trait else {
        return Ok((false, Vec::new()));
    };

    // 1. Check `iinit` (instance) or `cinit` (static) for runtime initialization `<push const>; initproperty/setproperty <field>`
    //    because Adobe `mxmlc` initializes `var` fields inside `iinit`/`cinit` (overwriting `TraitSlot` default!).
    let init_method_idx = if is_static {
        abc.classes[cidx].cinit
    } else {
        abc.instances[cidx].iinit
    };
    let mut patched_init_method = false;
    let init_body_info = abc
        .body_for_method(init_method_idx)
        .map(|(bi, b)| (bi, Arc::clone(b)));
    if let Some((body_idx, body_arc)) = init_body_info {
        let raw_code_len = body_arc.code_bytes(&abc.backing_bytes).len() as u32;
        if let Ok(decoded) = decode_instructions(body_arc.code_bytes(&abc.backing_bytes)) {
            let mut matched_push_indices: Vec<usize> = Vec::new();
            for i in 1..decoded.len() {
                let target_mn = match decoded[i].op {
                    Avm2Op::InitProperty(mn) | Avm2Op::SetProperty(mn) => mn,
                    _ => continue,
                };
                if !multiname_matches_field(abc, target_mn, member_name, ns_anchor) {
                    continue;
                }
                let Some(cur_val) = extract_avm2_push_constant(abc, &decoded[i - 1].op) else {
                    continue;
                };
                let sel_ok = match selector {
                    Avm2ConstantSelector::MatchValue { expected, .. } => {
                        avm2_const_matches(&cur_val, expected)
                    }
                    Avm2ConstantSelector::BytecodeOffset(offset) => {
                        decoded[i - 1].offset == *offset
                    }
                };
                if sel_ok {
                    matched_push_indices.push(i - 1);
                }
            }
            if !matched_push_indices.is_empty() {
                let target_indices: Vec<usize> = match selector {
                    Avm2ConstantSelector::MatchValue {
                        occurrence: Some(occ),
                        ..
                    } => matched_push_indices.get(*occ).copied().into_iter().collect(),
                    _ => matched_push_indices,
                };
                if !target_indices.is_empty() {
                    let new_op = build_avm2_push_op(abc.cpool_mut(), new_val)?;
                    let mut reloc =
                        RelocCode::from_decoded(&decoded, raw_code_len, &body_arc.exceptions);
                    for &pidx in &target_indices {
                        if let Some(RelocInstr::Op(ref mut op)) = reloc.instrs.get_mut(pidx) {
                            *op = new_op.clone();
                        }
                    }
                    let (new_code, new_excs) = reloc.encode()?;
                    let mut new_body = (*body_arc).clone();
                    new_body.code = MethodCodeStorage::Compiled(Arc::from(new_code));
                    new_body.exceptions = new_excs;
                    new_body.dirty = true;
                    let rep = verify_and_autofill_body(abc, &mut new_body, hierarchy, movie_alias);
                    if !rep.ok {
                        return Err(DialectError::VerificationFailed { report: rep });
                    }
                    abc.replace_method_body(body_idx, new_body)?;
                    patched_init_method = true;
                }
            }
        }
    }

    // 2. Validate `selector` against trait default value when `iinit`/`cinit` did not carry the constant
    let trait_cur_val = cur_vkind.and_then(|k| extract_trait_constant_value(abc, cur_vindex, k));
    let trait_matches_selector = match selector {
        Avm2ConstantSelector::MatchValue { expected, .. } => trait_cur_val
            .as_ref()
            .is_some_and(|v| avm2_const_matches(v, expected)),
        Avm2ConstantSelector::BytecodeOffset(_) => false,
    };

    if !patched_init_method && !trait_matches_selector {
        return Err(DialectError::Compile {
            span: None,
            message: format!(
                "constant selector did not match field `{member_name}` default ({trait_cur_val:?}) or initializer in {}",
                if is_static { "cinit" } else { "iinit" }
            ),
        });
    }

    // Update trait default value whenever the trait itself held a default constant (or matched directly)
    if cur_vkind.is_some() || !patched_init_method {
        let (vindex, vkind) = intern_trait_constant_value(abc.cpool_mut(), new_val)?;
        let tr = if is_static {
            &mut Arc::make_mut(&mut abc.classes[cidx]).traits[pos]
        } else {
            &mut Arc::make_mut(&mut abc.instances[cidx]).traits[pos]
        };
        match &mut tr.data {
            TraitData::Slot {
                vindex: vi,
                vkind: vk,
                ..
            }
            | TraitData::Const {
                vindex: vi,
                vkind: vk,
                ..
            } => {
                *vi = vindex;
                *vk = Some(vkind);
            }
            _ => {}
        }
    }

    let touched = if patched_init_method {
        vec![init_method_idx]
    } else {
        Vec::new()
    };
    Ok((true, touched))
}

fn multiname_matches_field(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
    member_name: &str,
    ns_anchor: Option<u32>,
) -> bool {
    let Ok(Some(mn)) = abc.cpool.get_multiname(mn_idx) else {
        return false;
    };
    match mn {
        MultinameInfo::QName { ns, name } => {
            abc.cpool
                .get_string(*name)
                .ok()
                .flatten()
                .map(|s| s.as_str())
                == Some(member_name)
                && ns_anchor.map_or(true, |a| a == *ns)
        }
        MultinameInfo::Multiname { name, ns_set } => {
            if abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .map(|s| s.as_str())
                != Some(member_name)
            {
                return false;
            }
            if let Some(a) = ns_anchor {
                abc.cpool
                    .get_ns_set(*ns_set)
                    .ok()
                    .flatten()
                    .is_some_and(|set| set.as_slice().contains(&a))
            } else {
                true
            }
        }
        _ => false,
    }
}

fn extract_trait_constant_value(
    abc: &AbcFileSnapshot,
    vindex: u32,
    vkind: ConstantKind,
) -> Option<Avm2ConstantValue> {
    match vkind {
        ConstantKind::Int => abc.cpool.get_int(vindex).ok().map(Avm2ConstantValue::Int),
        ConstantKind::Uint => abc.cpool.get_uint(vindex).ok().map(Avm2ConstantValue::Uint),
        ConstantKind::Double => abc
            .cpool
            .get_double(vindex)
            .ok()
            .map(Avm2ConstantValue::Number),
        ConstantKind::Utf8 => abc
            .cpool
            .get_string(vindex)
            .ok()
            .flatten()
            .map(|s| Avm2ConstantValue::String(s.as_str().to_owned())),
        ConstantKind::True => Some(Avm2ConstantValue::Bool(true)),
        ConstantKind::False => Some(Avm2ConstantValue::Bool(false)),
        _ => None,
    }
}

fn intern_trait_constant_value(
    pool: &mut crate::pool::ConstantPool,
    val: &Avm2ConstantValue,
) -> Result<(u32, ConstantKind), DialectError> {
    match val {
        Avm2ConstantValue::Int(v) => Ok((pool.intern_int(*v)?, ConstantKind::Int)),
        Avm2ConstantValue::Uint(v) => Ok((pool.intern_uint(*v)?, ConstantKind::Uint)),
        Avm2ConstantValue::Number(v) => Ok((pool.intern_double(*v)?, ConstantKind::Double)),
        Avm2ConstantValue::String(s) => {
            Ok((pool.intern_string(AbcString::from_utf8(s))?, ConstantKind::Utf8))
        }
        Avm2ConstantValue::Bool(true) => Ok((ConstantKind::True.to_u8() as u32, ConstantKind::True)),
        Avm2ConstantValue::Bool(false) => {
            Ok((ConstantKind::False.to_u8() as u32, ConstantKind::False))
        }
    }
}

fn extract_avm2_push_constant(abc: &AbcFileSnapshot, op: &Avm2Op) -> Option<Avm2ConstantValue> {
    match op {
        Avm2Op::PushByte(b) => Some(Avm2ConstantValue::Int(i32::from(*b))),
        Avm2Op::PushShort(v) => Some(Avm2ConstantValue::Int(*v)),
        Avm2Op::PushInt(idx) => abc.cpool.get_int(*idx).ok().map(Avm2ConstantValue::Int),
        Avm2Op::PushUint(idx) => abc.cpool.get_uint(*idx).ok().map(Avm2ConstantValue::Uint),
        Avm2Op::PushDouble(idx) => abc
            .cpool
            .get_double(*idx)
            .ok()
            .map(Avm2ConstantValue::Number),
        Avm2Op::PushString(idx) => abc
            .cpool
            .get_string(*idx)
            .ok()
            .flatten()
            .map(|s| Avm2ConstantValue::String(s.as_str().to_owned())),
        Avm2Op::PushTrue => Some(Avm2ConstantValue::Bool(true)),
        Avm2Op::PushFalse => Some(Avm2ConstantValue::Bool(false)),
        _ => None,
    }
}

fn avm2_const_matches(found: &Avm2ConstantValue, expected: &Avm2ConstantValue) -> bool {
    match (found, expected) {
        (Avm2ConstantValue::Int(a), Avm2ConstantValue::Int(b)) => a == b,
        (Avm2ConstantValue::Uint(a), Avm2ConstantValue::Uint(b)) => a == b,
        (Avm2ConstantValue::Int(a), Avm2ConstantValue::Uint(b)) => {
            *a >= 0 && (*a as u32) == *b
        }
        (Avm2ConstantValue::Uint(a), Avm2ConstantValue::Int(b)) => {
            *b >= 0 && *a == (*b as u32)
        }
        (Avm2ConstantValue::Number(a), Avm2ConstantValue::Number(b)) => {
            (a - b).abs() <= 1e-12 || (a.is_nan() && b.is_nan())
        }
        (Avm2ConstantValue::Int(a), Avm2ConstantValue::Number(b)) => {
            (f64::from(*a) - b).abs() <= 1e-12
        }
        (Avm2ConstantValue::Number(a), Avm2ConstantValue::Int(b)) => {
            (a - f64::from(*b)).abs() <= 1e-12
        }
        (Avm2ConstantValue::String(a), Avm2ConstantValue::String(b)) => a == b,
        (Avm2ConstantValue::Bool(a), Avm2ConstantValue::Bool(b)) => a == b,
        _ => false,
    }
}

fn build_avm2_push_op(
    pool: &mut crate::pool::ConstantPool,
    val: &Avm2ConstantValue,
) -> Result<Avm2Op, DialectError> {
    match val {
        Avm2ConstantValue::Int(v) => {
            if let Ok(b) = i8::try_from(*v) {
                Ok(Avm2Op::PushByte(b))
            } else if i16::try_from(*v).is_ok() {
                Ok(Avm2Op::PushShort(*v))
            } else {
                Ok(Avm2Op::PushInt(pool.intern_int(*v)?))
            }
        }
        Avm2ConstantValue::Uint(v) => Ok(Avm2Op::PushUint(pool.intern_uint(*v)?)),
        Avm2ConstantValue::Number(v) => Ok(Avm2Op::PushDouble(pool.intern_double(*v)?)),
        Avm2ConstantValue::String(s) => {
            Ok(Avm2Op::PushString(pool.intern_string(AbcString::from_utf8(s))?))
        }
        Avm2ConstantValue::Bool(true) => Ok(Avm2Op::PushTrue),
        Avm2ConstantValue::Bool(false) => Ok(Avm2Op::PushFalse),
    }
}

fn find_symbol_class_binding(container: &SwfContainer, target_symbol: CharacterId) -> Option<String> {
    for slot in &container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::SymbolClass(ref sc) = **typed {
                for entry in &sc.symbols {
                    if entry.id == target_symbol {
                        return Some(entry.name.as_str().to_owned());
                    }
                }
            }
        }
    }
    None
}

fn upsert_symbol_class_binding(
    container: &mut SwfContainer,
    target_symbol: CharacterId,
    class_qname: &str,
) {
    // Find the defining slot index for `target_symbol` (if not Stage) and last DoABC* slot so
    // `SymbolClass` strictly satisfies Define-Before-Use!
    let def_pos = if target_symbol.is_stage() {
        0usize
    } else {
        container
            .tags
            .iter()
            .position(|s| s.defined_ids().contains(&target_symbol))
            .unwrap_or(0)
    };

    // Try updating an existing SymbolClass that appears strictly after `def_pos`.
    for (idx, slot) in container.tags.iter_mut().enumerate() {
        if !target_symbol.is_stage() && idx <= def_pos {
            continue;
        }
        if let TagPayload::Parsed(ref mut typed) = slot.payload {
            if matches!(&**typed, TypedTag::SymbolClass(_)) {
                if let TypedTag::SymbolClass(ref mut sc) = *std::sync::Arc::make_mut(typed) {
                    if let Some(existing) = sc.symbols.iter_mut().find(|e| e.id == target_symbol) {
                        existing.name = SwfString::from_utf8(class_qname);
                    } else {
                        sc.symbols.push(AssetExport {
                            id: target_symbol,
                            name: SwfString::from_utf8(class_qname),
                        });
                    }
                    slot.dirty = true;
                    return;
                }
            }
        }
    }

    // Otherwise insert a brand-new SymbolClass tag after both `def_pos` and the latest DoABC* tag.
    let abc_pos = container
        .tags
        .iter()
        .rposition(|s| matches!(s.code, tag_code::DO_ABC | tag_code::DO_ABC2))
        .unwrap_or(0);
    let min_pos = def_pos.max(abc_pos) + 1;
    let first_show = container
        .tags
        .iter()
        .position(|s| s.code == tag_code::SHOW_FRAME)
        .unwrap_or_else(|| container.tags.len().saturating_sub(1));
    let insert_idx = min_pos.max(first_show.min(min_pos));
    let new_slot_id = container.next_root_slot_id();
    let sc_slot = TagSlot::new_parsed(
        new_slot_id,
        TypedTag::SymbolClass(SymbolClassTag {
            symbols: vec![AssetExport {
                id: target_symbol,
                name: SwfString::from_utf8(class_qname),
            }],
        }),
    );
    container.insert_tag_respecting_clusters(insert_idx, sc_slot);
}

fn find_bound_frame_script_fn(stmts: &[Stmt], frame0: i32) -> Option<String> {
    for st in stmts {
        if let Stmt::Expr(Expr::Call { callee, args }) = st {
            let is_add_frame_script = match callee.as_ref() {
                Expr::Lexical(PropName::Ident { name, .. }) => {
                    name.as_str() == "addFrameScript"
                }
                Expr::Member {
                    prop: PropName::Ident { name, .. },
                    ..
                } => name.as_str() == "addFrameScript",
                _ => false,
            };
            if is_add_frame_script {
                let mut i = 0;
                while i + 1 < args.len() {
                    let frame_match = match &args[i] {
                        Expr::Int(v) => *v == frame0,
                        Expr::Uint(v) => i32::try_from(*v).ok() == Some(frame0),
                        _ => false,
                    };
                    if frame_match {
                        match &args[i + 1] {
                            Expr::Lexical(PropName::Ident { name, .. })
                            | Expr::Member {
                                prop: PropName::Ident { name, .. },
                                ..
                            } => return Some(name.as_str().to_owned()),
                            _ => {}
                        }
                    }
                    i += 2;
                }
            }
        }
    }
    None
}

fn allocate_unique_frame_method_name(
    abc: &AbcFileSnapshot,
    cidx: usize,
    frame_1based: u16,
) -> String {
    let existing: FxHashSet<String> = abc.instances[cidx]
        .traits
        .iter()
        .map(|t| extract_qname_parts(abc, t.name).1.as_str().to_owned())
        .collect();
    let base = format!("__afdec_frame_{frame_1based}");
    if !existing.contains(&base) {
        return base;
    }
    for seq in 1u32.. {
        let cand = format!("{base}_{seq}");
        if !existing.contains(&cand) {
            return cand;
        }
    }
    base
}

fn remap_reloc_instr(
    ins: &RelocInstr,
    remap: &impl Fn(RelocTarget) -> RelocTarget,
) -> RelocInstr {
    match ins {
        RelocInstr::Op(op) => RelocInstr::Op(op.clone()),
        RelocInstr::Branch { opcode, target } => RelocInstr::Branch {
            opcode: *opcode,
            target: remap(*target),
        },
        RelocInstr::LookupSwitch {
            default_target,
            case_targets,
        } => RelocInstr::LookupSwitch {
            default_target: remap(*default_target),
            case_targets: case_targets.iter().map(|&t| remap(t)).collect(),
        },
    }
}
