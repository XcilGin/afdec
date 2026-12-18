//! Per-block abstract stack/scope/type pre-pass and symbolic expression stack folder.
//!
//! Covers all ~160 `Avm2Op` variants with:
//! - Clobber-aware stack pinning to preserve exact left-to-right evaluation semantics;
//! - Pure-vs-impure `dup` / `swap` handling (zero temp noise on `this.hp += 10`);
//! - `findpropstrict` / `findproperty` receiver folding into clean lexical calls/assignments;
//! - `applytype` (`Vector.<T>`) and `newfunction` recursive closure lifting;
//! - Cross-block short-circuit `&&` / `||` and ternary `?:` expression folding;
//! - ASC two-stage `ifstricteq -> pushbyte idx -> lookupswitch` dispatch recognition;
//! - Universal SSA Stack-Phi `__stk_<B>_<i>` local materialization so every non-isolated block
//!   enters and exits cleanly at operand stack height 0.

use crate::ast::{
    AssignOp, BinaryOp, ClosureExpr, Expr, Ident, IntrinsicKind, ObjectKey, ParamDecl, PropName,
    PropQualifier, Stmt, TypeRef, UnaryOp,
};
use crate::cfg::{Avm2Cfg, BasicBlockId, BranchEdgeTarget, Terminator};
use crate::lift::dom::CfgAnalysis;
use crate::op::Avm2Op;
use crate::pool::{AbcString, ConstantKind, MultinameInfo, NamespaceKind};
use crate::types::{
    AbcFileSnapshot, MethodBodySlot, MethodFlags, MethodInfo, OptionDetail, TraitData, TraitInfo,
};
use crate::verify::{
    AbcClassHierarchy, ClassHierarchyProvider, ResolvedClassId, ScopeEntry, VerifierType,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

/// Describes an enclosing lexical/activation scope for resolving `getouterscope` + `getslot`.
#[derive(Debug, Clone)]
pub struct OuterScopeInfo {
    /// Exact absolute scope-stack index in the child closure's outer scope chain (`0..init_scope_depth`).
    pub scope_depth: u32,
    pub traits: Vec<TraitInfo>,
}

/// Class/package context passed into method lifting so namespace collisions and member traits
/// are disambiguated cleanly with zero noise on clean classes and $O(1)$ `Arc`-shared cloning.
#[derive(Debug, Clone, Default)]
pub struct LiftClassContext {
    pub class_idx: Option<usize>,
    pub pkg_uri: String,
    pub primary_private_ns: Option<u32>,
    pub protected_ns: Option<u32>,
    pub static_protected_ns: Option<u32>,
    pub is_static: bool,
    pub is_ctor: bool,
    pub is_script_init: bool,
    /// Local member names that collide across >= 2 distinct namespaces in the enclosing class.
    pub colliding_member_names: Arc<FxHashSet<AbcString>>,
    /// Enclosing class instance member local names ($O(1)$ lookup, shared zero-copy).
    pub instance_member_names: Arc<FxHashSet<AbcString>>,
    /// Enclosing class static member local names ($O(1)$ lookup, shared zero-copy).
    pub class_member_names: Arc<FxHashSet<AbcString>>,
    /// Enclosing script member local names ($O(1)$ lookup, shared zero-copy).
    pub script_member_names: Arc<FxHashSet<AbcString>>,
    /// Enclosing class instance `slot_id -> local_name` ($O(1)$ lookup, shared zero-copy).
    pub inst_slot_names: Arc<FxHashMap<u32, AbcString>>,
    /// Enclosing class static `slot_id -> local_name` ($O(1)$ lookup, shared zero-copy).
    pub cls_slot_names: Arc<FxHashMap<u32, AbcString>>,
    /// Enclosing script `slot_id -> local_name` ($O(1)$ lookup, shared zero-copy).
    pub script_slot_names: Arc<FxHashMap<u32, AbcString>>,
    /// Enclosing outer activation/class scopes (for `getouterscope` inside closures).
    pub outer_scopes: Vec<OuterScopeInfo>,
    /// Recursion guard against pathological self-referential `newfunction`.
    pub visited_methods: FxHashSet<u32>,
}

/// Condition expression pair for a `CondBranch` terminator.
#[derive(Debug, Clone)]
pub struct BranchCond {
    /// Expression that is truthy when the `taken` edge is followed.
    pub taken_cond: Expr,
    /// Clean negated expression that is truthy when `fallthrough` is followed.
    pub fallthrough_cond: Expr,
    /// If produced by `hasnext2(object_reg, index_reg)`, records `(object_reg, index_reg)`.
    pub hasnext2: Option<(u32, u32)>,
}

/// Effective terminator of a lifted basic block (after expression folding).
#[derive(Debug, Clone)]
pub enum LiftedTerminator {
    Fallthrough(Option<BasicBlockId>),
    Jump(Option<BasicBlockId>),
    CondBranch {
        cond: BranchCond,
        taken: Option<BasicBlockId>,
        fallthrough: Option<BasicBlockId>,
    },
    LookupSwitch {
        expr: Expr,
        default_target: Option<BasicBlockId>,
        case_targets: Vec<Option<BasicBlockId>>,
        /// When ASC two-stage switch dispatch is recognized, maps each case body target
        /// to its list of case constant/value expressions.
        two_stage_cases: Option<Vec<(Vec<Expr>, BasicBlockId)>>,
        two_stage_default: Option<BasicBlockId>,
    },
    ReturnVoid,
    ReturnValue(Expr),
    Throw(Expr),
}

/// Lifted representation of a single CFG basic block.
#[derive(Debug, Clone)]
pub struct LiftedBlock {
    pub id: BasicBlockId,
    pub stmts: Vec<Stmt>,
    pub terminator: LiftedTerminator,
    pub entry_stack_len: usize,
    pub exit_stack_len: usize,
    /// Outgoing symbolic expressions left on stack at block exit (before Phi lowering).
    pub exit_stack: Vec<Expr>,
    /// `true` if this block was folded into an expression (`&&`/`||`/`?:`) or switch dispatch.
    pub folded_away: bool,
    /// For `IsolatedRawRegion` entry blocks with `!entry_has_internal_pred`: index into `cfg.instrs`
    /// where the raw tail begins (all instructions before this were lifted cleanly into `stmts`).
    pub raw_tail_start_instr: Option<usize>,
    /// If this block is a `catch` handler entry, its recovered catch variable `(name, ty)`.
    pub catch_var: Option<(Ident, TypeRef)>,
    /// Register holding a `newcatch` scope object (if ASC emitted `newcatch`), for epilogue cleanup.
    pub catch_scope_reg: Option<u32>,
    /// `with (obj)` opened in this block (at `stmts` position).
    pub with_opens: Vec<(usize, Expr)>,
    /// Count of `popscope` closing `with` scopes at end of this block.
    pub with_closes: usize,
}

/// Complete lifted method IR produced by `lift_method_blocks` and consumed by `structure.rs`.
#[derive(Debug, Clone)]
pub struct LiftedMethodIr {
    pub blocks: Vec<LiftedBlock>,
    pub local_names: Vec<Ident>,
    pub local_types: Vec<TypeRef>,
    /// Local registers that should be declared with `var` at function scope (excluding params,
    /// `this`, `arguments`, `rest`, activation reg, catch vars, and `for-in` temps).
    pub user_local_regs: Vec<u32>,
    /// Extra synthetic locals created during stack pinning or Phi elimination.
    pub synthetic_locals: Vec<(Ident, TypeRef)>,
    pub activation_reg: Option<u32>,
    /// Registers that were used as `hasnext2` hidden `(obj_reg, idx_reg)` pairs.
    pub hidden_iter_regs: FxHashSet<u32>,
    /// Registers that were used as `catch` variable bindings (declared in `catch (e:T)`).
    pub catch_var_regs: FxHashSet<u32>,
    /// Local names bound by the method signature (`this`, params, `rest`, `arguments`) that must NOT get `var` declarations.
    pub excluded_decl_names: FxHashSet<AbcString>,
}

// ============================================================================
// Lightweight Abstract Stack/Type Pre-Pass
// ============================================================================

#[derive(Debug, Clone)]
struct BlockPreState {
    entry_stack: Vec<VerifierType>,
    entry_scopes: Vec<ScopeEntry>,
    locals: Vec<VerifierType>,
}

struct PrePassResult {
    block_states: Vec<Option<BlockPreState>>,
    local_lubs: Vec<VerifierType>,
}

fn run_abstract_prepass(
    abc: &AbcFileSnapshot,
    method: &MethodInfo,
    body: &MethodBodySlot,
    cfg: &Avm2Cfg,
    ctx: &LiftClassContext,
) -> PrePassResult {
    let sem = abc.semantic_index();
    let hierarchy: &AbcClassHierarchy = &sem.structure.default_hierarchy;
    let n = cfg.blocks.len();
    let max_reg = cfg
        .instrs
        .iter()
        .filter_map(|ins| match ins.op {
            Avm2Op::GetLocal0 | Avm2Op::SetLocal0 => Some(0),
            Avm2Op::GetLocal1 | Avm2Op::SetLocal1 => Some(1),
            Avm2Op::GetLocal2 | Avm2Op::SetLocal2 => Some(2),
            Avm2Op::GetLocal3 | Avm2Op::SetLocal3 => Some(3),
            Avm2Op::GetLocal(r)
            | Avm2Op::SetLocal(r)
            | Avm2Op::Kill(r)
            | Avm2Op::IncLocal(r)
            | Avm2Op::DecLocal(r)
            | Avm2Op::IncLocalI(r)
            | Avm2Op::DecLocalI(r) => Some(r),
            Avm2Op::HasNext2 {
                object_reg,
                index_reg,
            } => Some(object_reg.max(index_reg)),
            _ => None,
        })
        .max()
        .map_or(0, |r| r + 1);
    let local_count = body
        .local_count
        .max(method.required_entry_locals())
        .max(max_reg) as usize;

    let mut entry_locals = vec![VerifierType::Uninit; local_count];
    if local_count > 0 {
        entry_locals[0] = if ctx.is_script_init {
            VerifierType::Object
        } else if let Some(cidx) = ctx.class_idx {
            abc.instances
                .get(cidx)
                .and_then(|inst| sem.resolve_class_id(abc, inst.name))
                .map(|cid| {
                    if ctx.is_static {
                        VerifierType::Class(cid)
                    } else {
                        VerifierType::Instance(cid)
                    }
                })
                .unwrap_or(VerifierType::Object)
        } else {
            VerifierType::Any
        };
    }
    for (i, &pt) in method.param_types.iter().enumerate() {
        if 1 + i < local_count {
            entry_locals[1 + i] = sem.resolve_verifier_type(abc, pt);
        }
    }
    if method.flags.has_arguments_or_rest() {
        let idx = 1 + method.param_types.len();
        if idx < local_count {
            entry_locals[idx] = VerifierType::Instance(ResolvedClassId::array());
        }
    }

    let mut local_lubs = entry_locals.clone();
    let mut block_states: Vec<Option<BlockPreState>> = vec![None; n];
    if n == 0 {
        return PrePassResult {
            block_states,
            local_lubs,
        };
    }

    block_states[0] = Some(BlockPreState {
        entry_stack: Vec::new(),
        entry_scopes: Vec::new(),
        locals: entry_locals,
    });
    let mut in_q = vec![false; n];
    let mut visits = vec![0u32; n];
    let mut q: std::collections::BinaryHeap<std::cmp::Reverse<usize>> =
        std::collections::BinaryHeap::new();
    in_q[0] = true;
    q.push(std::cmp::Reverse(0usize));

    let merge_into_existing = |tidx: usize,
                               incoming: &BlockPreState,
                               block_states: &mut [Option<BlockPreState>],
                               in_q: &mut [bool],
                               q: &mut std::collections::BinaryHeap<std::cmp::Reverse<usize>>,
                               hierarchy: &dyn ClassHierarchyProvider| {
        let Some(existing) = &mut block_states[tidx] else {
            return;
        };
        if existing.entry_stack.len() != incoming.entry_stack.len()
            || existing.entry_scopes.len() != incoming.entry_scopes.len()
        {
            return;
        }
        let mut changed = false;
        for (a, b) in existing
            .entry_stack
            .iter_mut()
            .zip(incoming.entry_stack.iter())
        {
            let j = a.lub(b, hierarchy);
            if j != *a {
                *a = j;
                changed = true;
            }
        }
        for (a, b) in existing
            .entry_scopes
            .iter_mut()
            .zip(incoming.entry_scopes.iter())
        {
            let j = a.ty.lub(&b.ty, hierarchy);
            let w = a.is_with || b.is_with;
            if j != a.ty || w != a.is_with {
                a.ty = j;
                a.is_with = w;
                changed = true;
            }
        }
        for (a, b) in existing.locals.iter_mut().zip(incoming.locals.iter()) {
            let j = a.lub(b, hierarchy);
            if j != *a {
                *a = j;
                changed = true;
            }
        }
        if changed && !in_q[tidx] {
            in_q[tidx] = true;
            q.push(std::cmp::Reverse(tidx));
        }
    };

    let merge_into_owned = |target: BranchEdgeTarget,
                            incoming: BlockPreState,
                            block_states: &mut [Option<BlockPreState>],
                            in_q: &mut [bool],
                            q: &mut std::collections::BinaryHeap<std::cmp::Reverse<usize>>,
                            hierarchy: &dyn ClassHierarchyProvider| {
        let BranchEdgeTarget::Block(bid) = target else {
            return;
        };
        let tidx = bid.0 as usize;
        if tidx >= block_states.len() {
            return;
        }
        if block_states[tidx].is_none() {
            block_states[tidx] = Some(incoming);
            if !in_q[tidx] {
                in_q[tidx] = true;
                q.push(std::cmp::Reverse(tidx));
            }
        } else {
            merge_into_existing(tidx, &incoming, block_states, in_q, q, hierarchy);
        }
    };

    let merge_into_ref = |target: BranchEdgeTarget,
                          incoming: &BlockPreState,
                          block_states: &mut [Option<BlockPreState>],
                          in_q: &mut [bool],
                          q: &mut std::collections::BinaryHeap<std::cmp::Reverse<usize>>,
                          hierarchy: &dyn ClassHierarchyProvider| {
        let BranchEdgeTarget::Block(bid) = target else {
            return;
        };
        let tidx = bid.0 as usize;
        if tidx >= block_states.len() {
            return;
        }
        if block_states[tidx].is_none() {
            block_states[tidx] = Some(incoming.clone());
            if !in_q[tidx] {
                in_q[tidx] = true;
                q.push(std::cmp::Reverse(tidx));
            }
        } else {
            merge_into_existing(tidx, incoming, block_states, in_q, q, hierarchy);
        }
    };

    let merge_catch_into = |target: BranchEdgeTarget,
                            exc_ty: VerifierType,
                            locals: &[VerifierType],
                            block_states: &mut [Option<BlockPreState>],
                            in_q: &mut [bool],
                            q: &mut std::collections::BinaryHeap<std::cmp::Reverse<usize>>,
                            hierarchy: &dyn ClassHierarchyProvider| {
        let BranchEdgeTarget::Block(bid) = target else {
            return;
        };
        let tidx = bid.0 as usize;
        if tidx >= block_states.len() {
            return;
        }
        match &mut block_states[tidx] {
            None => {
                block_states[tidx] = Some(BlockPreState {
                    entry_stack: vec![exc_ty],
                    entry_scopes: Vec::new(),
                    locals: locals.to_vec(),
                });
                if !in_q[tidx] {
                    in_q[tidx] = true;
                    q.push(std::cmp::Reverse(tidx));
                }
            }
            Some(existing)
                if existing.entry_stack.len() == 1 && existing.entry_scopes.is_empty() =>
            {
                let mut changed = false;
                let jt = existing.entry_stack[0].lub(&exc_ty, hierarchy);
                if jt != existing.entry_stack[0] {
                    existing.entry_stack[0] = jt;
                    changed = true;
                }
                for (a, b) in existing.locals.iter_mut().zip(locals.iter()) {
                    let j = a.lub(b, hierarchy);
                    if j != *a {
                        *a = j;
                        changed = true;
                    }
                }
                if changed && !in_q[tidx] {
                    in_q[tidx] = true;
                    q.push(std::cmp::Reverse(tidx));
                }
            }
            Some(_) => {}
        }
    };

    while let Some(std::cmp::Reverse(bidx)) = q.pop() {
        in_q[bidx] = false;
        visits[bidx] = visits[bidx].saturating_add(1);
        if visits[bidx] > 2000 {
            continue;
        }
        let Some(mut st) = block_states[bidx].clone() else {
            continue;
        };
        let blk = &cfg.blocks[bidx];
        let mut locals_dirty_since_throw = true;
        for ins in cfg.block_instrs(blk) {
            if !blk.active_exceptions.is_empty() && locals_dirty_since_throw && ins.op.can_throw() {
                for &exc_idx in &blk.active_exceptions {
                    if let Some(exc) = body.exceptions.get(exc_idx as usize) {
                        let exc_ty = sem.resolve_verifier_type(abc, exc.exc_type);
                        if let Some(&tgt) = cfg.exception_targets.get(exc_idx as usize) {
                            merge_catch_into(
                                tgt,
                                exc_ty,
                                &st.locals,
                                &mut block_states,
                                &mut in_q,
                                &mut q,
                                hierarchy,
                            );
                        }
                    }
                }
                locals_dirty_since_throw = false;
            }
            if matches!(
                ins.op,
                Avm2Op::SetLocal0
                    | Avm2Op::SetLocal1
                    | Avm2Op::SetLocal2
                    | Avm2Op::SetLocal3
                    | Avm2Op::SetLocal(_)
                    | Avm2Op::Kill(_)
                    | Avm2Op::IncLocal(_)
                    | Avm2Op::DecLocal(_)
                    | Avm2Op::IncLocalI(_)
                    | Avm2Op::DecLocalI(_)
                    | Avm2Op::HasNext2 { .. }
            ) {
                locals_dirty_since_throw = true;
            }
            step_prepass(abc, &sem, &ins.op, &mut st, &mut local_lubs, hierarchy);
        }

        match &blk.terminator {
            Terminator::ReturnVoid | Terminator::ReturnValue | Terminator::Throw => {}
            Terminator::Fallthrough(t) | Terminator::Jump(t) => {
                merge_into_owned(*t, st, &mut block_states, &mut in_q, &mut q, hierarchy);
            }
            Terminator::CondBranch { taken, fallthrough } => {
                merge_into_ref(
                    *taken,
                    &st,
                    &mut block_states,
                    &mut in_q,
                    &mut q,
                    hierarchy,
                );
                merge_into_owned(
                    *fallthrough,
                    st,
                    &mut block_states,
                    &mut in_q,
                    &mut q,
                    hierarchy,
                );
            }
            Terminator::LookupSwitch {
                default_target,
                case_targets,
            } => {
                let mut seen: smallvec::SmallVec<[BasicBlockId; 16]> = smallvec::SmallVec::new();
                let mut seen_large: Option<FxHashSet<BasicBlockId>> = if case_targets.len() > 16 {
                    Some(FxHashSet::default())
                } else {
                    None
                };
                let mut is_new = |t: BranchEdgeTarget| -> bool {
                    let BranchEdgeTarget::Block(b) = t else {
                        return false;
                    };
                    if let Some(ref mut set) = seen_large {
                        set.insert(b)
                    } else if seen.contains(&b) {
                        false
                    } else {
                        seen.push(b);
                        true
                    }
                };
                if is_new(*default_target) {
                    merge_into_ref(
                        *default_target,
                        &st,
                        &mut block_states,
                        &mut in_q,
                        &mut q,
                        hierarchy,
                    );
                }
                for &ct in case_targets {
                    if is_new(ct) {
                        merge_into_ref(
                            ct,
                            &st,
                            &mut block_states,
                            &mut in_q,
                            &mut q,
                            hierarchy,
                        );
                    }
                }
            }
        }
    }

    PrePassResult {
        block_states,
        local_lubs,
    }
}

fn step_prepass(
    abc: &AbcFileSnapshot,
    sem: &crate::index::AbcSemanticIndex,
    op: &Avm2Op,
    st: &mut BlockPreState,
    local_lubs: &mut [VerifierType],
    hierarchy: &dyn ClassHierarchyProvider,
) {
    let pop_n = |st: &mut BlockPreState, n: usize| {
        let new_len = st.entry_stack.len().saturating_sub(n);
        st.entry_stack.truncate(new_len);
    };
    let mn_rt = |mn: u32| -> usize {
        abc.cpool
            .get_multiname(mn)
            .ok()
            .flatten()
            .map_or(0, |m| m.runtime_stack_args() as usize)
    };
    let set_loc = |st: &mut BlockPreState,
                   local_lubs: &mut [VerifierType],
                   r: u32,
                   ty: VerifierType| {
        let idx = r as usize;
        if idx < st.locals.len() {
            st.locals[idx] = ty.clone();
        }
        if idx < local_lubs.len() {
            local_lubs[idx] = if matches!(local_lubs[idx], VerifierType::Uninit) {
                ty
            } else {
                local_lubs[idx].lub(&ty, hierarchy)
            };
        }
    };

    match *op {
        Avm2Op::Bkpt
        | Avm2Op::Nop
        | Avm2Op::Label
        | Avm2Op::Jump(_)
        | Avm2Op::ReturnVoid
        | Avm2Op::Dxns(_)
        | Avm2Op::CallSuperId
        | Avm2Op::Debug { .. }
        | Avm2Op::DebugLine(_)
        | Avm2Op::DebugFile(_)
        | Avm2Op::BkptLine(_)
        | Avm2Op::Timestamp => {}

        Avm2Op::Throw
        | Avm2Op::ReturnValue
        | Avm2Op::Pop
        | Avm2Op::DxnsLate
        | Avm2Op::IfTrue(_)
        | Avm2Op::IfFalse(_)
        | Avm2Op::LookupSwitch { .. }
        | Avm2Op::SetGlobalSlot(_) => pop_n(st, 1),

        Avm2Op::IfNlt(_)
        | Avm2Op::IfNle(_)
        | Avm2Op::IfNgt(_)
        | Avm2Op::IfNge(_)
        | Avm2Op::IfEq(_)
        | Avm2Op::IfNe(_)
        | Avm2Op::IfLt(_)
        | Avm2Op::IfLe(_)
        | Avm2Op::IfGt(_)
        | Avm2Op::IfGe(_)
        | Avm2Op::IfStrictEq(_)
        | Avm2Op::IfStrictNe(_)
        | Avm2Op::Si8
        | Avm2Op::Si16
        | Avm2Op::Si32
        | Avm2Op::Sf32
        | Avm2Op::Sf64
        | Avm2Op::Sf32x4
        | Avm2Op::SetSlot(_) => pop_n(st, 2),

        Avm2Op::Dup => {
            let top = st.entry_stack.last().cloned().unwrap_or(VerifierType::Any);
            st.entry_stack.push(top);
        }
        Avm2Op::Swap => {
            let len = st.entry_stack.len();
            if len >= 2 {
                st.entry_stack.swap(len - 1, len - 2);
            }
        }
        Avm2Op::PushScope => {
            let ty = st.entry_stack.pop().unwrap_or(VerifierType::Object);
            st.entry_scopes.push(ScopeEntry { ty, is_with: false });
        }
        Avm2Op::PushWith => {
            let ty = st.entry_stack.pop().unwrap_or(VerifierType::Object);
            st.entry_scopes.push(ScopeEntry { ty, is_with: true });
        }
        Avm2Op::PopScope => {
            st.entry_scopes.pop();
        }
        Avm2Op::GetGlobalScope | Avm2Op::GetOuterScope(_) => {
            st.entry_stack.push(VerifierType::Object);
        }
        Avm2Op::GetScopeObject(i) => {
            let ty = st
                .entry_scopes
                .get(usize::from(i))
                .map(|s| s.ty.clone())
                .unwrap_or(VerifierType::Object);
            st.entry_stack.push(ty);
        }

        Avm2Op::PushNull => st.entry_stack.push(VerifierType::Null),
        Avm2Op::PushUndefined => st.entry_stack.push(VerifierType::Void),
        Avm2Op::PushByte(_) | Avm2Op::PushShort(_) | Avm2Op::PushInt(_) => {
            st.entry_stack.push(VerifierType::Int);
        }
        Avm2Op::PushUint(_) => st.entry_stack.push(VerifierType::Uint),
        Avm2Op::PushDouble(_) | Avm2Op::PushNan | Avm2Op::PushFloat(_) => {
            st.entry_stack.push(VerifierType::Number);
        }
        Avm2Op::PushTrue | Avm2Op::PushFalse => st.entry_stack.push(VerifierType::Boolean),
        Avm2Op::PushString(_) => st.entry_stack.push(VerifierType::String),
        Avm2Op::PushNamespace(_) => st.entry_stack.push(VerifierType::Object),

        Avm2Op::GetLocal0 => {
            let ty = st.locals.first().cloned().unwrap_or(VerifierType::Any);
            st.entry_stack.push(ty);
        }
        Avm2Op::GetLocal1 => {
            let ty = st.locals.get(1).cloned().unwrap_or(VerifierType::Any);
            st.entry_stack.push(ty);
        }
        Avm2Op::GetLocal2 => {
            let ty = st.locals.get(2).cloned().unwrap_or(VerifierType::Any);
            st.entry_stack.push(ty);
        }
        Avm2Op::GetLocal3 => {
            let ty = st.locals.get(3).cloned().unwrap_or(VerifierType::Any);
            st.entry_stack.push(ty);
        }
        Avm2Op::GetLocal(r) => {
            let ty = st
                .locals
                .get(r as usize)
                .cloned()
                .unwrap_or(VerifierType::Any);
            st.entry_stack.push(ty);
        }
        Avm2Op::SetLocal0 => {
            let v = st.entry_stack.pop().unwrap_or(VerifierType::Any);
            set_loc(st, local_lubs, 0, v);
        }
        Avm2Op::SetLocal1 => {
            let v = st.entry_stack.pop().unwrap_or(VerifierType::Any);
            set_loc(st, local_lubs, 1, v);
        }
        Avm2Op::SetLocal2 => {
            let v = st.entry_stack.pop().unwrap_or(VerifierType::Any);
            set_loc(st, local_lubs, 2, v);
        }
        Avm2Op::SetLocal3 => {
            let v = st.entry_stack.pop().unwrap_or(VerifierType::Any);
            set_loc(st, local_lubs, 3, v);
        }
        Avm2Op::SetLocal(r) => {
            let v = st.entry_stack.pop().unwrap_or(VerifierType::Any);
            set_loc(st, local_lubs, r, v);
        }
        Avm2Op::Kill(r) => {
            if (r as usize) < st.locals.len() {
                st.locals[r as usize] = VerifierType::Uninit;
            }
        }
        Avm2Op::IncLocal(r) | Avm2Op::DecLocal(r) => {
            set_loc(st, local_lubs, r, VerifierType::Number);
        }
        Avm2Op::IncLocalI(r) | Avm2Op::DecLocalI(r) => {
            set_loc(st, local_lubs, r, VerifierType::Int);
        }

        Avm2Op::NextName | Avm2Op::NextValue => {
            pop_n(st, 2);
            st.entry_stack.push(VerifierType::Any);
        }
        Avm2Op::HasNext => {
            pop_n(st, 2);
            st.entry_stack.push(VerifierType::Int);
        }
        Avm2Op::HasNext2 {
            object_reg,
            index_reg,
        } => {
            set_loc(st, local_lubs, object_reg, VerifierType::Any);
            set_loc(st, local_lubs, index_reg, VerifierType::Int);
            st.entry_stack.push(VerifierType::Boolean);
        }

        Avm2Op::Li8 | Avm2Op::Li16 | Avm2Op::Li32 | Avm2Op::Sxi1 | Avm2Op::Sxi8 | Avm2Op::Sxi16 => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Int);
        }
        Avm2Op::Lf32 | Avm2Op::Lf64 => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Number);
        }
        Avm2Op::Lf32x4 => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Object);
        }

        Avm2Op::NewFunction(_) => st.entry_stack.push(VerifierType::Function),
        Avm2Op::Call(argc) => {
            pop_n(st, argc as usize + 2);
            st.entry_stack.push(VerifierType::Any);
        }
        Avm2Op::Construct(argc) => {
            pop_n(st, argc as usize + 1);
            st.entry_stack.push(VerifierType::Object);
        }
        Avm2Op::CallMethod { arg_count, .. }
        | Avm2Op::CallStatic { arg_count, .. }
        | Avm2Op::CallInterface { arg_count, .. } => {
            pop_n(st, arg_count as usize + 1);
            st.entry_stack.push(VerifierType::Any);
        }
        Avm2Op::ConstructSuper(argc) => pop_n(st, argc as usize + 1),
        Avm2Op::CallSuper {
            multiname,
            arg_count,
        }
        | Avm2Op::CallProperty {
            multiname,
            arg_count,
        }
        | Avm2Op::CallPropLex {
            multiname,
            arg_count,
        } => {
            pop_n(st, 1 + mn_rt(multiname) + arg_count as usize);
            st.entry_stack.push(VerifierType::Any);
        }
        Avm2Op::ConstructProp {
            multiname,
            arg_count,
        } => {
            pop_n(st, 1 + mn_rt(multiname) + arg_count as usize);
            st.entry_stack.push(VerifierType::Object);
        }
        Avm2Op::CallSuperVoid {
            multiname,
            arg_count,
        }
        | Avm2Op::CallPropVoid {
            multiname,
            arg_count,
        } => {
            pop_n(st, 1 + mn_rt(multiname) + arg_count as usize);
        }
        Avm2Op::ApplyType(argc) => {
            pop_n(st, 1 + argc as usize);
            st.entry_stack.push(VerifierType::Object);
        }
        Avm2Op::NewObject(pairs) => {
            pop_n(st, pairs as usize * 2);
            st.entry_stack.push(VerifierType::Object);
        }
        Avm2Op::NewArray(n) => {
            pop_n(st, n as usize);
            st.entry_stack
                .push(VerifierType::Instance(ResolvedClassId::array()));
        }
        Avm2Op::NewActivation => st.entry_stack.push(VerifierType::Activation),
        Avm2Op::NewClass(_) => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Object);
        }
        Avm2Op::NewCatch(_) => st.entry_stack.push(VerifierType::Object),

        Avm2Op::FindPropGlobalStrict(mn)
        | Avm2Op::FindPropGlobal(mn)
        | Avm2Op::FindPropStrict(mn)
        | Avm2Op::FindProperty(mn) => {
            pop_n(st, mn_rt(mn));
            st.entry_stack.push(VerifierType::Object);
        }
        Avm2Op::FindDef(_) => st.entry_stack.push(VerifierType::Object),
        Avm2Op::GetLex(_) => st.entry_stack.push(VerifierType::Any),
        Avm2Op::GetSuper(mn) | Avm2Op::GetProperty(mn) | Avm2Op::GetDescendants(mn) => {
            pop_n(st, 1 + mn_rt(mn));
            st.entry_stack.push(VerifierType::Any);
        }
        Avm2Op::SetSuper(mn) | Avm2Op::SetProperty(mn) | Avm2Op::InitProperty(mn) => {
            pop_n(st, 2 + mn_rt(mn));
        }
        Avm2Op::DeleteProperty(mn) => {
            pop_n(st, 1 + mn_rt(mn));
            st.entry_stack.push(VerifierType::Boolean);
        }
        Avm2Op::GetSlot(_) => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Any);
        }
        Avm2Op::GetGlobalSlot(_) => st.entry_stack.push(VerifierType::Any),

        Avm2Op::ConvertS | Avm2Op::EscXElem | Avm2Op::EscXAttr | Avm2Op::CoerceS | Avm2Op::TypeOf => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::String);
        }
        Avm2Op::ConvertI
        | Avm2Op::CoerceI
        | Avm2Op::BitNot
        | Avm2Op::IncrementI
        | Avm2Op::DecrementI
        | Avm2Op::NegateI => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Int);
        }
        Avm2Op::ConvertU | Avm2Op::CoerceU => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Uint);
        }
        Avm2Op::ConvertD
        | Avm2Op::CoerceD
        | Avm2Op::ConvertF
        | Avm2Op::Unplus
        | Avm2Op::Negate
        | Avm2Op::Increment
        | Avm2Op::Decrement => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Number);
        }
        Avm2Op::ConvertB | Avm2Op::CoerceB | Avm2Op::Not => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Boolean);
        }
        Avm2Op::ConvertO | Avm2Op::CoerceO | Avm2Op::ConvertF4 => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Object);
        }
        Avm2Op::CheckFilter => {}
        Avm2Op::CoerceA => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Any);
        }
        Avm2Op::Coerce(mn) => {
            pop_n(st, 1);
            st.entry_stack.push(sem.resolve_verifier_type(abc, mn));
        }
        Avm2Op::AsType(mn) => {
            pop_n(st, 1);
            let t = sem.resolve_verifier_type(abc, mn);
            st.entry_stack.push(if t.is_nullable() {
                t
            } else {
                VerifierType::Object
            });
        }
        Avm2Op::AsTypeLate => {
            pop_n(st, 2);
            st.entry_stack.push(VerifierType::Any);
        }
        Avm2Op::IsType(_) => {
            pop_n(st, 1);
            st.entry_stack.push(VerifierType::Boolean);
        }
        Avm2Op::Add => {
            let rhs = st.entry_stack.pop().unwrap_or(VerifierType::Any);
            let lhs = st.entry_stack.pop().unwrap_or(VerifierType::Any);
            let res = if lhs == VerifierType::String && rhs == VerifierType::String {
                VerifierType::String
            } else if lhs.is_numeric() && rhs.is_numeric() {
                VerifierType::Number
            } else {
                VerifierType::Any
            };
            st.entry_stack.push(res);
        }
        Avm2Op::Subtract | Avm2Op::Multiply | Avm2Op::Divide | Avm2Op::Modulo => {
            pop_n(st, 2);
            st.entry_stack.push(VerifierType::Number);
        }
        Avm2Op::LShift
        | Avm2Op::RShift
        | Avm2Op::BitAnd
        | Avm2Op::BitOr
        | Avm2Op::BitXor
        | Avm2Op::AddI
        | Avm2Op::SubtractI
        | Avm2Op::MultiplyI => {
            pop_n(st, 2);
            st.entry_stack.push(VerifierType::Int);
        }
        Avm2Op::URShift => {
            pop_n(st, 2);
            st.entry_stack.push(VerifierType::Uint);
        }
        Avm2Op::Equals
        | Avm2Op::StrictEquals
        | Avm2Op::LessThan
        | Avm2Op::LessEquals
        | Avm2Op::GreaterThan
        | Avm2Op::GreaterEquals
        | Avm2Op::InstanceOf
        | Avm2Op::IsTypeLate
        | Avm2Op::In => {
            pop_n(st, 2);
            st.entry_stack.push(VerifierType::Boolean);
        }
    }
}

// ============================================================================
// TypeRef / PropName Resolution Helpers from ConstantPool
// ============================================================================

/// Converts a `VerifierType` into a clean `TypeRef`.
pub fn verifier_type_to_typeref(ty: &VerifierType) -> TypeRef {
    match ty {
        VerifierType::Uninit | VerifierType::Any | VerifierType::Null | VerifierType::Activation => {
            TypeRef::Any
        }
        VerifierType::Object => TypeRef::simple("Object"),
        VerifierType::Void => TypeRef::Void,
        VerifierType::Int => TypeRef::simple("int"),
        VerifierType::Uint => TypeRef::simple("uint"),
        VerifierType::Number => TypeRef::simple("Number"),
        VerifierType::Boolean => TypeRef::simple("Boolean"),
        VerifierType::String => TypeRef::simple("String"),
        VerifierType::Function => TypeRef::simple("Function"),
        VerifierType::Class(_) => TypeRef::simple("Class"),
        VerifierType::Instance(cid) => {
            if let Some((_, ns_id)) = cid.private_discriminator {
                return TypeRef::Named {
                    parts: vec![Ident::synthetic(cid.name.as_ref())],
                    ns_anchor: Some(ns_id),
                    mn_anchor: None,
                };
            }
            let mut parts: Vec<Ident> = if cid.ns_uri.is_empty() {
                Vec::new()
            } else {
                cid.ns_uri.split('.').map(Ident::synthetic).collect()
            };
            parts.push(Ident::synthetic(cid.name.as_ref()));
            TypeRef::Named {
                parts,
                ns_anchor: None,
                mn_anchor: None,
            }
        }
        VerifierType::Vector(elem) => TypeRef::Parameterized {
            base: Box::new(TypeRef::simple("Vector")),
            params: vec![verifier_type_to_typeref(elem)],
        },
    }
}

/// Converts a constant-pool `multiname` index into an `Afdec-AS3` [`TypeRef`].
pub fn multiname_to_typeref(abc: &AbcFileSnapshot, mn_idx: u32) -> TypeRef {
    multiname_to_typeref_depth(abc, mn_idx, 0)
}

fn multiname_to_typeref_depth(abc: &AbcFileSnapshot, mn_idx: u32, depth: usize) -> TypeRef {
    if mn_idx == 0 || depth > 24 {
        return TypeRef::Any;
    }
    let Ok(Some(mn)) = abc.cpool.get_multiname(mn_idx) else {
        return TypeRef::Any;
    };
    match mn {
        MultinameInfo::TypeName { qname, params } => {
            let base = multiname_to_typeref_depth(abc, *qname, depth + 1);
            let p_refs = params
                .iter()
                .map(|&p| multiname_to_typeref_depth(abc, p, depth + 1))
                .collect();
            TypeRef::Parameterized {
                base: Box::new(base),
                params: p_refs,
            }
        }
        MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
            let name_s = abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .cloned()
                .unwrap_or_else(|| AbcString::from_utf8("*"));
            if *ns == 0 {
                if name_s.as_str() == "*" {
                    return TypeRef::Any;
                }
                if name_s.as_str() == "void" {
                    return TypeRef::Void;
                }
                return TypeRef::Named {
                    parts: vec![Ident::synthetic(name_s)],
                    ns_anchor: None,
                    mn_anchor: None,
                };
            }
            let Ok(Some(ns_info)) = abc.cpool.get_namespace(*ns) else {
                return TypeRef::Named {
                    parts: vec![Ident::synthetic(name_s)],
                    ns_anchor: Some(*ns),
                    mn_anchor: None,
                };
            };
            let uri_s = abc
                .cpool
                .get_string(ns_info.name)
                .ok()
                .flatten()
                .map(|s| s.as_str())
                .unwrap_or("");
            match ns_info.kind {
                NamespaceKind::PackageNamespace => {
                    if uri_s.is_empty() {
                        if name_s.as_str() == "*" {
                            return TypeRef::Any;
                        }
                        if name_s.as_str() == "void" {
                            return TypeRef::Void;
                        }
                        return TypeRef::Named {
                            parts: vec![Ident::synthetic(name_s)],
                            ns_anchor: None,
                            mn_anchor: None,
                        };
                    }
                    if uri_s == "__AS3__.vec" && name_s.as_str() == "Vector" {
                        return TypeRef::simple("Vector");
                    }
                    let mut parts: Vec<Ident> = uri_s.split('.').map(Ident::synthetic).collect();
                    parts.push(Ident::synthetic(name_s));
                    TypeRef::Named {
                        parts,
                        ns_anchor: None,
                        mn_anchor: None,
                    }
                }
                NamespaceKind::PackageInternalNs => {
                    if uri_s.is_empty() {
                        TypeRef::Named {
                            parts: vec![Ident::synthetic(name_s)],
                            ns_anchor: None,
                            mn_anchor: None,
                        }
                    } else {
                        let mut parts: Vec<Ident> =
                            uri_s.split('.').map(Ident::synthetic).collect();
                        parts.push(Ident::synthetic(name_s));
                        TypeRef::Named {
                            parts,
                            ns_anchor: None,
                            mn_anchor: None,
                        }
                    }
                }
                NamespaceKind::PrivateNs
                | NamespaceKind::Namespace
                | NamespaceKind::ProtectedNamespace
                | NamespaceKind::ExplicitNamespace
                | NamespaceKind::StaticProtectedNs => TypeRef::Named {
                    parts: vec![Ident::synthetic(name_s)],
                    ns_anchor: Some(*ns),
                    mn_anchor: None,
                },
            }
        }
        MultinameInfo::Multiname { name, ns_set } | MultinameInfo::MultinameA { name, ns_set } => {
            let name_s = abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .cloned()
                .unwrap_or_else(|| AbcString::from_utf8("*"));
            let st = name_s.as_str();
            if st == "*" {
                TypeRef::Any
            } else if st == "void" {
                TypeRef::Void
            } else if st == "Vector" || is_top_level_builtin_type_name(st) {
                TypeRef::Named {
                    parts: vec![Ident::synthetic(name_s)],
                    ns_anchor: None,
                    mn_anchor: None,
                }
            } else if let Some(resolved_ty) = resolve_multiname_type_in_abc(abc, &name_s, *ns_set) {
                resolved_ty
            } else {
                TypeRef::Named {
                    parts: vec![Ident::synthetic(name_s)],
                    ns_anchor: None,
                    mn_anchor: Some(mn_idx),
                }
            }
        }
        _ => TypeRef::Any,
    }
}

/// Converts a constant-pool `OptionDetail` / `Trait` default into an `Option<ConstLiteral>`.
pub fn pool_const_to_literal(
    abc: &AbcFileSnapshot,
    val: u32,
    kind: ConstantKind,
) -> crate::ast::ConstLiteral {
    use crate::ast::ConstLiteral;
    match kind {
        ConstantKind::Int => ConstLiteral::Int(abc.cpool.get_int(val).unwrap_or(0)),
        ConstantKind::Uint => ConstLiteral::Uint(abc.cpool.get_uint(val).unwrap_or(0)),
        ConstantKind::Double => {
            ConstLiteral::Double(abc.cpool.get_double_bits(val).unwrap_or(f64::NAN.to_bits()))
        }
        ConstantKind::Utf8 => ConstLiteral::String(
            abc.cpool
                .get_string(val)
                .ok()
                .flatten()
                .cloned()
                .unwrap_or_else(|| AbcString::from_utf8("")),
        ),
        ConstantKind::True => ConstLiteral::Bool(true),
        ConstantKind::False => ConstLiteral::Bool(false),
        ConstantKind::Null => ConstLiteral::Null,
        ConstantKind::Undefined | ConstantKind::Float => ConstLiteral::Undefined,
        ConstantKind::Namespace
        | ConstantKind::PackageNamespace
        | ConstantKind::PackageInternalNs
        | ConstantKind::ProtectedNamespace
        | ConstantKind::ExplicitNamespace
        | ConstantKind::StaticProtectedNs
        | ConstantKind::PrivateNs => {
            if val == 0 || val > abc.cpool.namespace_len() {
                ConstLiteral::Null
            } else {
                ConstLiteral::Namespace(val)
            }
        }
    }
}

pub fn const_literal_to_expr(lit: &crate::ast::ConstLiteral) -> Expr {
    use crate::ast::ConstLiteral;
    match lit {
        ConstLiteral::Int(v) => Expr::Int(*v),
        ConstLiteral::Uint(v) => Expr::Uint(*v),
        ConstLiteral::Double(bits) => Expr::Double(*bits),
        ConstLiteral::String(s) => Expr::String(s.clone()),
        ConstLiteral::Bool(b) => Expr::Bool(*b),
        ConstLiteral::Null => Expr::Null,
        ConstLiteral::Undefined => Expr::Undefined,
        ConstLiteral::Namespace(id) => Expr::NamespaceRef(*id),
    }
}

/// Resolves a constant-pool `multiname` into `(PropName, optional_pkg_prefix)` popping any
/// runtime multiname operands (`RTQName`, `RTQNameL`, `MultinameL`) from `stack`.
fn pop_prop_name(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
    stack: &mut Vec<SymVal>,
    ctx: &LiftClassContext,
    is_lexical_ref: bool,
) -> (PropName, Option<String>) {
    let Some(mn) = abc.cpool.get_multiname(mn_idx).ok().flatten() else {
        return (PropName::simple(format!("_mn_{mn_idx}")), None);
    };
    let is_attr = mn.is_attribute();
    match mn {
        MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
            let name_s = abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .cloned()
                .unwrap_or_else(|| AbcString::from_utf8("*"));
            if *ns == 0 {
                return (
                    PropName::Ident {
                        ns: PropQualifier::None,
                        is_attr,
                        name: Ident::synthetic(name_s),
                    },
                    None,
                );
            }
            let Some(ns_info) = abc.cpool.get_namespace(*ns).ok().flatten() else {
                return (
                    PropName::Ident {
                        ns: PropQualifier::NsId(*ns),
                        is_attr,
                        name: Ident::synthetic(name_s),
                    },
                    None,
                );
            };
            let uri_s = abc
                .cpool
                .get_string(ns_info.name)
                .ok()
                .flatten()
                .map(|s| s.as_str())
                .unwrap_or("");
            let is_colliding = ctx.colliding_member_names.contains(&name_s);

            match ns_info.kind {
                NamespaceKind::PackageNamespace => {
                    if uri_s.is_empty() {
                        if is_colliding {
                            (
                                PropName::Ident {
                                    ns: PropQualifier::NsId(*ns),
                                    is_attr,
                                    name: Ident::synthetic(name_s),
                                },
                                None,
                            )
                        } else {
                            (
                                PropName::Ident {
                                    ns: PropQualifier::None,
                                    is_attr,
                                    name: Ident::synthetic(name_s),
                                },
                                None,
                            )
                        }
                    } else if uri_s == "__AS3__.vec" && name_s.as_str() == "Vector" {
                        (
                            PropName::Ident {
                                ns: PropQualifier::None,
                                is_attr,
                                name: Ident::synthetic("Vector"),
                            },
                            None,
                        )
                    } else if is_lexical_ref && !is_attr {
                        (
                            PropName::Ident {
                                ns: PropQualifier::None,
                                is_attr: false,
                                name: Ident::synthetic(name_s),
                            },
                            Some(uri_s.to_owned()),
                        )
                    } else {
                        (
                            PropName::Ident {
                                ns: PropQualifier::NsId(*ns),
                                is_attr,
                                name: Ident::synthetic(name_s),
                            },
                            None,
                        )
                    }
                }
                NamespaceKind::PrivateNs => {
                    let is_primary = ctx.primary_private_ns == Some(*ns);
                    let qual = if !is_colliding && is_primary {
                        PropQualifier::None
                    } else {
                        PropQualifier::NsId(*ns)
                    };
                    (
                        PropName::Ident {
                            ns: qual,
                            is_attr,
                            name: Ident::synthetic(name_s),
                        },
                        None,
                    )
                }
                NamespaceKind::ProtectedNamespace => {
                    let is_own = ctx.protected_ns == Some(*ns);
                    let qual = if !is_colliding && is_own {
                        PropQualifier::None
                    } else {
                        PropQualifier::NsId(*ns)
                    };
                    (
                        PropName::Ident {
                            ns: qual,
                            is_attr,
                            name: Ident::synthetic(name_s),
                        },
                        None,
                    )
                }
                NamespaceKind::StaticProtectedNs => {
                    let is_own = ctx.static_protected_ns == Some(*ns)
                        || ctx.protected_ns.is_some();
                    let qual = if !is_colliding && is_own {
                        PropQualifier::None
                    } else {
                        PropQualifier::NsId(*ns)
                    };
                    (
                        PropName::Ident {
                            ns: qual,
                            is_attr,
                            name: Ident::synthetic(name_s),
                        },
                        None,
                    )
                }
                NamespaceKind::PackageInternalNs => {
                    let is_own_pkg = uri_s == ctx.pkg_uri;
                    let qual = if !is_colliding && is_own_pkg {
                        PropQualifier::None
                    } else {
                        PropQualifier::NsId(*ns)
                    };
                    (
                        PropName::Ident {
                            ns: qual,
                            is_attr,
                            name: Ident::synthetic(name_s),
                        },
                        None,
                    )
                }
                NamespaceKind::Namespace | NamespaceKind::ExplicitNamespace => (
                    PropName::Ident {
                        ns: PropQualifier::NsId(*ns),
                        is_attr,
                        name: Ident::synthetic(name_s),
                    },
                    None,
                ),
            }
        }
        MultinameInfo::Multiname { name, ns_set } | MultinameInfo::MultinameA { name, ns_set } => {
            let name_s = abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .cloned()
                .unwrap_or_else(|| AbcString::from_utf8("*"));
            let is_open = is_standard_open_ns_set(abc, *ns_set, ctx);
            let is_colliding = ctx.colliding_member_names.contains(&name_s);
            let qual = if is_open && !is_colliding {
                PropQualifier::None
            } else {
                PropQualifier::MnId(mn_idx)
            };
            (
                PropName::Ident {
                    ns: qual,
                    is_attr,
                    name: Ident::synthetic(name_s),
                },
                None,
            )
        }
        MultinameInfo::MultinameL { ns_set } | MultinameInfo::MultinameLA { ns_set } => {
            let key_expr = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
            let is_open = is_standard_open_ns_set(abc, *ns_set, ctx);
            let qual = if is_open {
                PropQualifier::None
            } else {
                PropQualifier::MnId(mn_idx)
            };
            (
                PropName::Computed {
                    ns: qual,
                    is_attr,
                    expr: Box::new(key_expr),
                },
                None,
            )
        }
        MultinameInfo::RTQName { name } | MultinameInfo::RTQNameA { name } => {
            let ns_expr = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
            let name_s = abc
                .cpool
                .get_string(*name)
                .ok()
                .flatten()
                .cloned()
                .unwrap_or_else(|| AbcString::from_utf8("*"));
            (
                PropName::Ident {
                    ns: PropQualifier::Rtqname(Box::new(ns_expr)),
                    is_attr,
                    name: Ident::synthetic(name_s),
                },
                None,
            )
        }
        MultinameInfo::RTQNameL | MultinameInfo::RTQNameLA => {
            // AVM2 stack order: [..., obj, ns, name] -> pop name first, then ns!
            let name_expr = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
            let ns_expr = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
            (
                PropName::Computed {
                    ns: PropQualifier::Rtqname(Box::new(ns_expr)),
                    is_attr,
                    expr: Box::new(name_expr),
                },
                None,
            )
        }
        MultinameInfo::TypeName { .. } => (
            PropName::Ident {
                ns: PropQualifier::MnId(mn_idx),
                is_attr: false,
                name: Ident::synthetic("Vector"),
            },
            None,
        ),
    }
}

fn is_standard_open_ns_set(abc: &AbcFileSnapshot, ns_set_idx: u32, ctx: &LiftClassContext) -> bool {
    let Ok(Some(set)) = abc.cpool.get_ns_set(ns_set_idx) else {
        return false;
    };
    let mut has_root_public = false;
    for &ns_idx in set.as_slice() {
        let Some(ns) = abc.cpool.get_namespace(ns_idx).ok().flatten() else {
            return false;
        };
        match ns.kind {
            NamespaceKind::Namespace | NamespaceKind::ExplicitNamespace => {
                // Custom or AS3 builtin namespace (`http://adobe.com/AS3/2006/builtin`) -> must preserve `mn#<id>::`!
                return false;
            }
            NamespaceKind::PackageNamespace => {
                let uri = abc
                    .cpool
                    .get_string(ns.name)
                    .ok()
                    .flatten()
                    .map(|s| s.as_str())
                    .unwrap_or("");
                if uri.is_empty() {
                    has_root_public = true;
                }
            }
            NamespaceKind::PackageInternalNs
            | NamespaceKind::ProtectedNamespace
            | NamespaceKind::StaticProtectedNs
            | NamespaceKind::PrivateNs => {}
        }
    }
    let _ = ctx;
    has_root_public
}

fn is_top_level_builtin_type_name(name: &str) -> bool {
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
            | "JSON"
            | "void"
    )
}

fn resolve_multiname_type_in_abc(
    abc: &AbcFileSnapshot,
    target_name: &AbcString,
    ns_set_idx: u32,
) -> Option<TypeRef> {
    abc.semantic_index()
        .resolve_multiname_class_qname(abc, target_name, ns_set_idx)
        .map(|qname_idx| multiname_to_typeref_depth(abc, qname_idx, 1))
}

fn make_pkg_qualified_expr(pkg: Option<String>, prop: PropName) -> Expr {
    if let (Some(pkg_uri), PropName::Ident { name, .. }) = (pkg, &prop) {
        if !pkg_uri.is_empty() {
            let mut parts = pkg_uri.split('.');
            if let Some(first) = parts.next() {
                let mut cur = Expr::Lexical(PropName::simple(first));
                for seg in parts {
                    cur = Expr::Member {
                        object: Box::new(cur),
                        prop: PropName::simple(seg),
                    };
                }
                return Expr::Member {
                    object: Box::new(cur),
                    prop: PropName::simple(name.raw.clone()),
                };
            }
        }
    }
    Expr::Lexical(prop)
}

// ============================================================================
// Symbolic Stack Values & Clobber Detection
// ============================================================================

#[derive(Debug, Clone)]
enum SymVal {
    Expr(Expr),
    /// Placeholder produced by `findpropstrict(mn)` / `findproperty(mn)` so immediate
    /// `getproperty(mn)` / `setproperty(mn)` / `callproperty(mn)` / `constructprop(mn)`
    /// folds cleanly into an unqualified lexical access.
    FindProp {
        mn: u32,
        prop: PropName,
        pkg: Option<String>,
        strict: bool,
    },
    /// Receiver representing `getscopeobject(idx)` / `getglobalscope` / `getouterscope(idx)`
    /// so `getslot` / `setslot` can resolve to actual trait names.
    ScopeObj {
        kind: ScopeObjKind,
    },
    /// Caught exception value sitting at stack[0] on entry to a `catch` block.
    CaughtException(u32),
    /// Newly created catch scope object from `newcatch(exc_idx)`.
    NewCatchScope,
    /// Newly created activation object from `newactivation`.
    NewActivationObj,
    /// Cross-block SSA stack Phi input `(block, slot_index)`.
    Phi(BasicBlockId, usize),
}

#[derive(Debug, Clone, Copy)]
enum ScopeObjKind {
    LocalScope(u8),
    GlobalScope,
    OuterScope(u32),
    Activation,
}

impl SymVal {
    fn into_expr(self) -> Expr {
        match self {
            Self::Expr(e) => e,
            Self::FindProp {
                prop, pkg, strict, ..
            } => Expr::Intrinsic {
                kind: if strict {
                    IntrinsicKind::FindPropStrict
                } else {
                    IntrinsicKind::FindProperty
                },
                args: vec![make_pkg_qualified_expr(pkg, prop)],
            },
            Self::ScopeObj {
                kind: ScopeObjKind::OuterScope(d),
            } => Expr::Intrinsic {
                kind: IntrinsicKind::GetOuterScope,
                args: vec![Expr::Int(d as i32)],
            },
            Self::ScopeObj { .. } => Expr::This,
            Self::CaughtException(i) => Expr::Local(Ident::synthetic(format!("_exc_{i}"))),
            Self::NewCatchScope | Self::NewActivationObj => Expr::This,
            Self::Phi(bid, slot) => {
                Expr::Local(Ident::synthetic(format!("__stk_{}_{}", bid.0, slot)))
            }
        }
    }

    fn is_pure_cheap(&self) -> bool {
        match self {
            Self::Expr(e) => matches!(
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
                    | Expr::This
                    | Expr::Local(_)
            ),
            Self::FindProp { .. }
            | Self::ScopeObj { .. }
            | Self::CaughtException(_)
            | Self::NewCatchScope
            | Self::NewActivationObj
            | Self::Phi(_, _) => true,
        }
    }

    fn depends_on_local(&self, name: &AbcString) -> bool {
        match self {
            Self::Expr(e) => expr_reads_local(e, name),
            _ => false,
        }
    }

    fn has_impure_or_heap_read(&self) -> bool {
        match self {
            Self::Expr(e) => expr_is_impure_or_heap(e),
            _ => false,
        }
    }
}

fn expr_reads_local(root: &Expr, name: &AbcString) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(e) = stack.pop() {
        match e {
            Expr::Local(id) => {
                if &id.raw == name {
                    return true;
                }
            }
            Expr::Lexical(p) | Expr::SuperMember(p) => push_prop_exprs(p, &mut stack),
            Expr::Member { object, prop } | Expr::Descendants { object, prop } => {
                stack.push(object);
                push_prop_exprs(prop, &mut stack);
            }
            Expr::ArrayLit(es) | Expr::SuperCall(es) | Expr::Comma(es) => {
                stack.extend(es.iter());
            }
            Expr::VectorLit { elems, .. } => stack.extend(elems.iter()),
            Expr::ObjectLit(pairs) => {
                for (k, v) in pairs {
                    stack.push(v);
                    if let ObjectKey::Computed(ke) = k {
                        stack.push(ke);
                    }
                }
            }
            Expr::Call { callee, args } | Expr::New { callee, args } => {
                stack.push(callee);
                stack.extend(args.iter());
            }
            Expr::SuperMethodCall { prop, args } => {
                push_prop_exprs(prop, &mut stack);
                stack.extend(args.iter());
            }
            Expr::ApplyType { base, .. }
            | Expr::Unary { expr: base, .. }
            | Expr::Delete(base)
            | Expr::IsType { expr: base, .. }
            | Expr::AsType { expr: base, .. }
            | Expr::Coerce { expr: base, .. } => stack.push(base),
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
            Expr::Intrinsic { args, .. } => stack.extend(args.iter()),
            Expr::Int(_)
            | Expr::Uint(_)
            | Expr::Double(_)
            | Expr::String(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::Nan
            | Expr::NamespaceRef(_)
            | Expr::This
            | Expr::Function(_) => {}
        }
    }
    false
}

fn push_prop_exprs<'a>(p: &'a PropName, stack: &mut Vec<&'a Expr>) {
    match p {
        PropName::Ident {
            ns: PropQualifier::Rtqname(e),
            ..
        } => stack.push(e),
        PropName::Ident { .. } => {}
        PropName::Computed { ns, expr, .. } => {
            stack.push(expr);
            if let PropQualifier::Rtqname(ne) = ns {
                stack.push(ne);
            }
        }
    }
}

fn expr_is_impure_or_heap(root: &Expr) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(e) = stack.pop() {
        match e {
            Expr::Int(_)
            | Expr::Uint(_)
            | Expr::Double(_)
            | Expr::String(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::Nan
            | Expr::NamespaceRef(_)
            | Expr::This
            | Expr::Local(_)
            | Expr::Function(_) => {}
            Expr::Unary {
                op: UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec,
                ..
            }
            | Expr::Call { .. }
            | Expr::SuperCall(_)
            | Expr::SuperMethodCall { .. }
            | Expr::New { .. }
            | Expr::Delete(_)
            | Expr::Assign { .. }
            | Expr::Member { .. }
            | Expr::Descendants { .. }
            | Expr::SuperMember(_)
            | Expr::Lexical(_)
            | Expr::Intrinsic { .. } => return true,
            Expr::Unary { expr, .. }
            | Expr::IsType { expr, .. }
            | Expr::AsType { expr, .. }
            | Expr::Coerce { expr, .. }
            | Expr::ApplyType { base: expr, .. } => stack.push(expr),
            Expr::Binary { lhs, rhs, .. }
            | Expr::IsLate { lhs, rhs }
            | Expr::AsLate { lhs, rhs } => {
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
            Expr::ArrayLit(es) | Expr::Comma(es) | Expr::VectorLit { elems: es, .. } => {
                stack.extend(es.iter());
            }
            Expr::ObjectLit(pairs) => {
                for (_, v) in pairs {
                    stack.push(v);
                }
            }
        }
    }
    false
}

// ============================================================================
// Main Entrypoint: Lift All Basic Blocks of a MethodBodySlot
// ============================================================================

/// Lifts all reachable basic blocks of `body` into `LiftedMethodIr` (ready for `structure.rs`).
pub fn lift_method_blocks(
    abc: &AbcFileSnapshot,
    method_idx: u32,
    method: &MethodInfo,
    body: &MethodBodySlot,
    cfg: &Avm2Cfg,
    analysis: &CfgAnalysis,
    ctx: &LiftClassContext,
) -> LiftedMethodIr {
    let prepass = run_abstract_prepass(abc, method, body, cfg, ctx);
    let local_count = prepass.local_lubs.len().max(1);

    // 1. Collect debug local names and detect activation register + catch targets
    let mut debug_names: FxHashMap<u32, AbcString> = FxHashMap::default();
    for ins in &cfg.instrs {
        if let Avm2Op::Debug {
            debug_type: 1,
            name,
            reg,
            ..
        } = ins.op
        {
            if let Ok(Some(s)) = abc.cpool.get_string(name) {
                if !s.is_empty() {
                    debug_names.entry(u32::from(reg) + 1).or_insert_with(|| s.clone());
                }
            }
        }
    }

    let mut activation_reg: Option<u32> = None;
    if let Some(b0) = cfg.blocks.first() {
        let b0_ins = cfg.block_instrs(b0);
        for w in b0_ins.windows(3) {
            if matches!(w[0].op, Avm2Op::NewActivation) && matches!(w[1].op, Avm2Op::Dup) {
                if let Some(r) = set_local_reg(&w[2].op) {
                    activation_reg = Some(r);
                    break;
                }
            }
        }
        if activation_reg.is_none() {
            for w in b0_ins.windows(2) {
                if matches!(w[0].op, Avm2Op::NewActivation) {
                    if let Some(r) = set_local_reg(&w[1].op) {
                        activation_reg = Some(r);
                        break;
                    }
                }
            }
        }
    }

    // Check if reg 0 is ever written via SetLocal0 / SetLocal(0)
    let reg0_mutated = cfg
        .instrs
        .iter()
        .any(|ins| matches!(ins.op, Avm2Op::SetLocal0 | Avm2Op::SetLocal(0)));

    // Build unique local names for `0..local_count`, keeping formal parameter & rest names
    // 100% identical to `build_method_params(abc, method)` so signature & body never desync!
    let (formal_params, formal_rest) = build_method_params(abc, method);
    let mut used_names: FxHashSet<AbcString> = FxHashSet::default();
    let mut excluded_decl_names: FxHashSet<AbcString> = FxHashSet::default();
    for reserved_sig in ["this", "_this_reg", "arguments", "__activation"] {
        let s = AbcString::from_utf8(reserved_sig);
        used_names.insert(s.clone());
        excluded_decl_names.insert(s);
    }
    for fp in &formal_params {
        used_names.insert(fp.name.raw.clone());
        excluded_decl_names.insert(fp.name.raw.clone());
    }
    if let Some(ref rp) = formal_rest {
        used_names.insert(rp.raw.clone());
        excluded_decl_names.insert(rp.raw.clone());
    }
    for tr in &body.traits {
        if let Some(n) = trait_local_name(abc, tr.name) {
            used_names.insert(n);
        }
    }

    let mut local_names: Vec<Ident> = Vec::with_capacity(local_count);
    let mut local_types: Vec<TypeRef> = Vec::with_capacity(local_count);
    let param_count = method.param_types.len();

    for r in 0..local_count {
        let ty = if r == 0 {
            verifier_type_to_typeref(&prepass.local_lubs[0])
        } else if r <= param_count {
            formal_params[r - 1].ty.clone()
        } else if r == param_count + 1 && method.flags.has_arguments_or_rest() {
            TypeRef::simple("Array")
        } else {
            verifier_type_to_typeref(&prepass.local_lubs[r])
        };
        local_types.push(ty);

        let raw_name = if r == 0 {
            if reg0_mutated {
                let s = AbcString::from_utf8("_this_reg");
                excluded_decl_names.remove(&s); // `_this_reg` is mutated local reg 0 -> needs `var _this_reg`
                s
            } else {
                AbcString::from_utf8("this")
            }
        } else if r <= param_count {
            formal_params[r - 1].name.raw.clone()
        } else if r == param_count + 1 && method.flags.contains(MethodFlags::NEED_ARGUMENTS) {
            AbcString::from_utf8("arguments")
        } else if r == param_count + 1 && method.flags.contains(MethodFlags::NEED_REST) {
            formal_rest
                .as_ref()
                .map(|id| id.raw.clone())
                .unwrap_or_else(|| AbcString::from_utf8("rest"))
        } else if Some(r as u32) == activation_reg {
            AbcString::from_utf8("__activation")
        } else {
            let base = debug_names
                .get(&(r as u32))
                .cloned()
                .unwrap_or_else(|| AbcString::from_utf8(&format!("loc{}", r - param_count)));
            dedup_local_name_against_ctx(base, &mut used_names, ctx)
        };
        local_names.push(Ident::synthetic(raw_name));
    }

    // Track all local/parameter/activation names in this method so unqualified `GetLex`/`FindProp*`
    // of a shadowed class/package symbol gets disambiguated automatically (`this.x` or `ns#N::x`).
    let mut active_local_shadow_names: FxHashSet<AbcString> = local_names
        .iter()
        .skip(1)
        .map(|id| id.raw.clone())
        .collect();
    for tr in &body.traits {
        if let Some(n) = trait_local_name(abc, tr.name) {
            active_local_shadow_names.insert(n);
        }
    }

    // Map catch target block -> primary exception index
    let mut catch_target_to_exc: FxHashMap<BasicBlockId, u32> = FxHashMap::default();
    for (ei, tgt) in cfg.exception_targets.iter().enumerate() {
        if let BranchEdgeTarget::Block(bid) = tgt {
            catch_target_to_exc.entry(*bid).or_insert(ei as u32);
        }
    }

    let mut synthetic_locals: Vec<(Ident, TypeRef)> = Vec::new();
    // Register non-parameter activation trait slots (`body.traits`) so `insert_var_declarations`
    // emits explicit `var name:Type;` declarations for activation-backed locals!
    for tr in &body.traits {
        if let TraitData::Slot { type_name, .. } | TraitData::Const { type_name, .. } = tr.data {
            if let Some(aname) = trait_local_name(abc, tr.name) {
                if !excluded_decl_names.contains(&aname) {
                    synthetic_locals
                        .push((Ident::synthetic(aname), multiname_to_typeref(abc, type_name)));
                }
            }
        }
    }
    let mut next_tmp_id: u32 = 0;
    let mut hidden_iter_regs: FxHashSet<u32> = FxHashSet::default();
    let mut catch_var_regs: FxHashSet<u32> = FxHashSet::default();
    let mut written_regs: FxHashSet<u32> = FxHashSet::default();
    let mut blocks: Vec<LiftedBlock> = Vec::with_capacity(cfg.blocks.len());

    // Build nested context for any inner closures (`newfunction`) with exact outer scope depth!
    let mut inner_ctx = ctx.clone();
    inner_ctx.visited_methods.insert(method_idx);
    if !body.traits.is_empty() {
        let mut act_local_offset: u32 = 1;
        if let Some(blk0) = cfg.blocks.first() {
            let mut scopes_pushed: u32 = 0;
            for ins in &cfg.instrs[blk0.instr_range.clone()] {
                match ins.op {
                    Avm2Op::PushScope | Avm2Op::PushWith => {
                        scopes_pushed = scopes_pushed.saturating_add(1);
                    }
                    Avm2Op::PopScope => {
                        scopes_pushed = scopes_pushed.saturating_sub(1);
                    }
                    Avm2Op::NewActivation => {
                        act_local_offset = scopes_pushed;
                        break;
                    }
                    _ => {}
                }
            }
        }
        inner_ctx.outer_scopes.push(OuterScopeInfo {
            scope_depth: body.init_scope_depth.saturating_add(act_local_offset),
            traits: body.traits.clone(),
        });
    }

    for (bidx, blk) in cfg.blocks.iter().enumerate() {
        let bid = BasicBlockId(bidx as u32);
        if !analysis.reachable[bidx] {
            blocks.push(LiftedBlock {
                id: bid,
                stmts: Vec::new(),
                terminator: LiftedTerminator::ReturnVoid,
                entry_stack_len: 0,
                exit_stack_len: 0,
                exit_stack: Vec::new(),
                folded_away: true,
                raw_tail_start_instr: None,
                catch_var: None,
                catch_scope_reg: None,
                with_opens: Vec::new(),
                with_closes: 0,
            });
            continue;
        }

        let entry_stack_len = prepass.block_states[bidx]
            .as_ref()
            .map_or(0, |s| s.entry_stack.len());
        let is_catch_entry = catch_target_to_exc.get(&bid).copied();

        let mut stack: Vec<SymVal> = Vec::new();
        if let Some(exc_idx) = is_catch_entry {
            stack.push(SymVal::CaughtException(exc_idx));
        } else {
            for slot in 0..entry_stack_len {
                stack.push(SymVal::Phi(bid, slot));
            }
        }

        let mut stmts: Vec<Stmt> = Vec::new();
        let mut with_opens: Vec<(usize, Expr)> = Vec::new();
        let mut with_closes: usize = 0;
        let mut catch_var: Option<(Ident, TypeRef)> = None;
        let mut catch_scope_reg: Option<u32> = None;
        let mut raw_tail_start_instr: Option<usize> = None;

        // If this block is the entry of an IsolatedRawRegion with `!entry_has_internal_pred`,
        // we record instruction index of the last clean statement boundary (when `stack.is_empty()`)
        // so straight-line prefix statements stay high-level AS3 outside `raw_bytecode`!
        let is_split_isolated_entry = analysis
            .isolated_regions
            .get(&bid)
            .is_some_and(|r| !r.entry_has_internal_pred);
        let mut last_clean_boundary_instr = blk.instr_range.start;
        let mut last_clean_stmt_count = 0usize;

        let instrs = cfg.block_instrs(blk);
        let mut ii = 0usize;
        let mut branch_cond: Option<BranchCond> = None;
        let mut switch_expr: Option<Expr> = None;
        let mut ret_val_expr: Option<Expr> = None;
        let mut throw_expr: Option<Expr> = None;

        // Skip boilerplate method prologue at Block 0 (`getlocal_0; pushscope` & `newactivation; dup; setlocal r; pushscope`)
        if bidx == 0 {
            if instrs.len() >= 2
                && matches!(instrs[0].op, Avm2Op::GetLocal0 | Avm2Op::GetLocal(0))
                && matches!(instrs[1].op, Avm2Op::PushScope)
            {
                ii = 2;
            }
            if ii + 4 <= instrs.len()
                && matches!(instrs[ii].op, Avm2Op::NewActivation)
                && matches!(instrs[ii + 1].op, Avm2Op::Dup)
                && set_local_reg(&instrs[ii + 2].op) == activation_reg
                && matches!(instrs[ii + 3].op, Avm2Op::PushScope)
            {
                ii += 4;
            }
            if is_split_isolated_entry {
                last_clean_boundary_instr = blk.instr_range.start + ii;
            }
        }

        // Strip catch-entry scope restoration & `newcatch` / `setlocal` catch-var binding
        if let Some(exc_idx) = is_catch_entry {
            let exc = body.exceptions.get(exc_idx as usize);
            let exc_type_ref = exc.map_or(TypeRef::Any, |e| multiname_to_typeref(abc, e.exc_type));
            let exc_var_ident = exc
                .and_then(|e| {
                    if e.var_name == 0 {
                        None
                    } else {
                        trait_local_name(abc, e.var_name).map(Ident::synthetic)
                    }
                })
                .unwrap_or_else(|| Ident::synthetic(format!("err_{exc_idx}")));

            // Skip restored scopes (`getlocal_0; pushscope`, `getlocal act; pushscope`, `getlocal w; pushwith`)
            while ii + 2 <= instrs.len() {
                if get_local_reg(&instrs[ii].op).is_some()
                    && matches!(instrs[ii + 1].op, Avm2Op::PushScope | Avm2Op::PushWith)
                {
                    ii += 2;
                } else {
                    break;
                }
            }

            // Pattern A (ASC `newcatch`): `newcatch exc_idx; dup; setlocal r; dup; pushscope; swap; setslot 1`
            if ii + 7 <= instrs.len()
                && matches!(instrs[ii].op, Avm2Op::NewCatch(_))
                && matches!(instrs[ii + 1].op, Avm2Op::Dup)
                && set_local_reg(&instrs[ii + 2].op).is_some()
                && matches!(instrs[ii + 3].op, Avm2Op::Dup)
                && matches!(instrs[ii + 4].op, Avm2Op::PushScope)
                && matches!(instrs[ii + 5].op, Avm2Op::Swap)
                && matches!(instrs[ii + 6].op, Avm2Op::SetSlot(1))
            {
                catch_scope_reg = set_local_reg(&instrs[ii + 2].op);
                catch_var = Some((exc_var_ident, exc_type_ref));
                stack.pop(); // consumed CaughtException
                ii += 7;
            } else {
                // Pattern B (Direct local catch): optional `coerce*` chain, then `setlocal r`
                let mut probe = ii;
                while probe < instrs.len() && is_coerce_op(&instrs[probe].op) {
                    probe += 1;
                }
                if probe < instrs.len() {
                    if let Some(r) = set_local_reg(&instrs[probe].op) {
                        catch_var_regs.insert(r);
                        let cname = local_names
                            .get(r as usize)
                            .cloned()
                            .unwrap_or(exc_var_ident);
                        catch_var = Some((cname, exc_type_ref));
                        stack.pop();
                        ii = probe + 1;
                    } else if matches!(instrs[probe].op, Avm2Op::Pop) {
                        catch_var = Some((exc_var_ident, exc_type_ref));
                        stack.pop();
                        ii = probe + 1;
                    }
                }
            }
        }

        fn pin_stack_items(
            stack: &mut [SymVal],
            stmts: &mut Vec<Stmt>,
            next_tmp_id: &mut u32,
            synthetic_locals: &mut Vec<(Ident, TypeRef)>,
            pred: &dyn Fn(&SymVal) -> bool,
        ) {
            for sv in stack.iter_mut() {
                if pred(sv) {
                    let expr = std::mem::replace(sv, SymVal::Expr(Expr::Undefined)).into_expr();
                    let tname = Ident::synthetic(format!("_tmp{}", *next_tmp_id));
                    *next_tmp_id += 1;
                    synthetic_locals.push((tname.clone(), TypeRef::Any));
                    stmts.push(Stmt::Expr(Expr::Assign {
                        op: AssignOp::Assign,
                        target: Box::new(Expr::Local(tname.clone())),
                        value: Box::new(expr),
                    }));
                    *sv = SymVal::Expr(Expr::Local(tname));
                }
            }
        }
        macro_rules! pin_stack {
            ($stack:expr, $stmts:expr, $pred:expr) => {
                pin_stack_items($stack, $stmts, &mut next_tmp_id, &mut synthetic_locals, $pred)
            };
        }

        while ii < instrs.len() {
            let op = &instrs[ii].op;
            let is_last = ii + 1 == instrs.len();

            match op {
                // No-ops & Debug metadata
                Avm2Op::Bkpt
                | Avm2Op::Nop
                | Avm2Op::Label
                | Avm2Op::Debug { .. }
                | Avm2Op::DebugLine(_)
                | Avm2Op::DebugFile(_)
                | Avm2Op::BkptLine(_)
                | Avm2Op::Timestamp
                | Avm2Op::Kill(_)
                | Avm2Op::CallSuperId => {}

                // Terminators
                Avm2Op::Jump(_) | Avm2Op::ReturnVoid => {}
                Avm2Op::ReturnValue => {
                    ret_val_expr = Some(stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined));
                }
                Avm2Op::Throw => {
                    throw_expr = Some(stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined));
                }
                Avm2Op::LookupSwitch { .. } => {
                    switch_expr = Some(stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Int(0)));
                }
                Avm2Op::IfNlt(_)
                | Avm2Op::IfNle(_)
                | Avm2Op::IfNgt(_)
                | Avm2Op::IfNge(_)
                | Avm2Op::IfTrue(_)
                | Avm2Op::IfFalse(_)
                | Avm2Op::IfEq(_)
                | Avm2Op::IfNe(_)
                | Avm2Op::IfLt(_)
                | Avm2Op::IfLe(_)
                | Avm2Op::IfGt(_)
                | Avm2Op::IfGe(_)
                | Avm2Op::IfStrictEq(_)
                | Avm2Op::IfStrictNe(_) => {
                    branch_cond = Some(lift_cond_branch(op, &mut stack));
                }

                // Scope ops
                Avm2Op::PushWith => {
                    let obj = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::This);
                    with_opens.push((stmts.len(), obj));
                }
                Avm2Op::PushScope => {
                    // Non-prologue scope push (e.g. `sinit` class setup or catch scope): drop value
                    let _ = stack.pop();
                }
                Avm2Op::PopScope => {
                    // If matching a `with` scope, record close; otherwise (catch/sinit) ignore
                    if !with_opens.is_empty()
                        || prepass.block_states[bidx]
                            .as_ref()
                            .is_some_and(|s| s.entry_scopes.iter().any(|e| e.is_with))
                    {
                        with_closes += 1;
                    }
                }
                Avm2Op::GetGlobalScope => {
                    stack.push(SymVal::ScopeObj {
                        kind: ScopeObjKind::GlobalScope,
                    });
                }
                Avm2Op::GetScopeObject(idx) => {
                    let kind = if *idx == 1 && activation_reg.is_some() {
                        ScopeObjKind::Activation
                    } else {
                        ScopeObjKind::LocalScope(*idx)
                    };
                    stack.push(SymVal::ScopeObj { kind });
                }
                Avm2Op::GetOuterScope(idx) => {
                    stack.push(SymVal::ScopeObj {
                        kind: ScopeObjKind::OuterScope(*idx),
                    });
                }

                // Literals
                Avm2Op::PushNull => stack.push(SymVal::Expr(Expr::Null)),
                Avm2Op::PushUndefined => stack.push(SymVal::Expr(Expr::Undefined)),
                Avm2Op::PushTrue => stack.push(SymVal::Expr(Expr::Bool(true))),
                Avm2Op::PushFalse => stack.push(SymVal::Expr(Expr::Bool(false))),
                Avm2Op::PushNan => stack.push(SymVal::Expr(Expr::Nan)),
                Avm2Op::PushByte(b) => stack.push(SymVal::Expr(Expr::Int(i32::from(*b)))),
                Avm2Op::PushShort(v) => stack.push(SymVal::Expr(Expr::Int(*v))),
                Avm2Op::PushInt(idx) => {
                    let v = abc.cpool.get_int(*idx).unwrap_or(0);
                    stack.push(SymVal::Expr(Expr::Int(v)));
                }
                Avm2Op::PushUint(idx) => {
                    let v = abc.cpool.get_uint(*idx).unwrap_or(0);
                    stack.push(SymVal::Expr(Expr::Uint(v)));
                }
                Avm2Op::PushDouble(idx) => {
                    let bits = abc
                        .cpool
                        .get_double_bits(*idx)
                        .unwrap_or(f64::NAN.to_bits());
                    stack.push(SymVal::Expr(Expr::Double(bits)));
                }
                Avm2Op::PushFloat(_) => {
                    stack.push(SymVal::Expr(Expr::Double(0.0f64.to_bits())));
                }
                Avm2Op::PushString(idx) => {
                    let s = abc
                        .cpool
                        .get_string(*idx)
                        .ok()
                        .flatten()
                        .cloned()
                        .unwrap_or_else(|| AbcString::from_utf8(""));
                    stack.push(SymVal::Expr(Expr::String(s)));
                }
                Avm2Op::PushNamespace(idx) => {
                    if *idx == 0 || *idx > abc.cpool.namespace_len() {
                        stack.push(SymVal::Expr(Expr::Null));
                    } else {
                        stack.push(SymVal::Expr(Expr::NamespaceRef(*idx)));
                    }
                }

                // Stack manipulation
                Avm2Op::Pop => {
                    if let Some(val) = stack.pop() {
                        let e = val.into_expr();
                        if expr_is_impure_or_heap(&e) {
                            stmts.push(Stmt::Expr(e));
                        }
                    }
                }
                Avm2Op::Dup => {
                    let next_is_short_circuit = !is_last
                        && matches!(
                            instrs[ii + 1].op,
                            Avm2Op::IfTrue(_) | Avm2Op::IfFalse(_)
                        );
                    let next_set_local = if !is_last {
                        if let Some(r) = set_local_reg(&instrs[ii + 1].op) {
                            Some((1usize, r))
                        } else if ii + 2 < instrs.len()
                            && is_coerce_op(&instrs[ii + 1].op)
                            && set_local_reg(&instrs[ii + 2].op).is_some()
                        {
                            Some((2usize, set_local_reg(&instrs[ii + 2].op).unwrap_or(0)))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Some((skip, reg)) = next_set_local {
                        if Some(reg) != activation_reg && Some(reg) != catch_scope_reg {
                            let val = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
                            let rname = local_names
                                .get(reg as usize)
                                .cloned()
                                .unwrap_or_else(|| Ident::synthetic(format!("loc{reg}")));
                            written_regs.insert(reg);
                            // If we're evaluating a condition (followed closely by branch) and stack is empty,
                            // keep `(r = val)` inline as an assignment expression!
                            let inline_assign = stack.is_empty()
                                && instrs[ii + skip + 1..]
                                    .iter()
                                    .any(|ins| ins.op.is_conditional_branch());
                            if inline_assign {
                                stack.push(SymVal::Expr(Expr::Assign {
                                    op: AssignOp::Assign,
                                    target: Box::new(Expr::Local(rname)),
                                    value: Box::new(val),
                                }));
                            } else {
                                pin_stack!(&mut stack, &mut stmts, &|sv| {
                                    sv.depends_on_local(&rname.raw)
                                });
                                stmts.push(Stmt::Expr(Expr::Assign {
                                    op: AssignOp::Assign,
                                    target: Box::new(Expr::Local(rname.clone())),
                                    value: Box::new(val),
                                }));
                                stack.push(SymVal::Expr(Expr::Local(rname)));
                            }
                            ii += skip + 1;
                            continue;
                        }
                    }

                    if let Some(top) = stack.last().cloned() {
                        if next_is_short_circuit || top.is_pure_cheap() {
                            stack.push(top);
                        } else {
                            let expr = stack.pop().unwrap().into_expr();
                            let tname = Ident::synthetic(format!("_tmp{next_tmp_id}"));
                            next_tmp_id += 1;
                            synthetic_locals.push((tname.clone(), TypeRef::Any));
                            stmts.push(Stmt::Expr(Expr::Assign {
                                op: AssignOp::Assign,
                                target: Box::new(Expr::Local(tname.clone())),
                                value: Box::new(expr),
                            }));
                            stack.push(SymVal::Expr(Expr::Local(tname.clone())));
                            stack.push(SymVal::Expr(Expr::Local(tname)));
                        }
                    } else {
                        stack.push(SymVal::Expr(Expr::Undefined));
                    }
                }
                Avm2Op::Swap => {
                    let len = stack.len();
                    if len >= 2 {
                        let a_impure = stack[len - 2].has_impure_or_heap_read();
                        let b_impure = stack[len - 1].has_impure_or_heap_read();
                        if a_impure && b_impure {
                            let b = stack.pop().unwrap();
                            let a = stack.pop().unwrap().into_expr();
                            let tname = Ident::synthetic(format!("_tmp{next_tmp_id}"));
                            next_tmp_id += 1;
                            synthetic_locals.push((tname.clone(), TypeRef::Any));
                            stmts.push(Stmt::Expr(Expr::Assign {
                                op: AssignOp::Assign,
                                target: Box::new(Expr::Local(tname.clone())),
                                value: Box::new(a),
                            }));
                            stack.push(b);
                            stack.push(SymVal::Expr(Expr::Local(tname)));
                        } else {
                            stack.swap(len - 1, len - 2);
                        }
                    }
                }

                // Local variable reads/writes/increments
                Avm2Op::GetLocal0
                | Avm2Op::GetLocal1
                | Avm2Op::GetLocal2
                | Avm2Op::GetLocal3
                | Avm2Op::GetLocal(_) => {
                    let r = get_local_reg(op).unwrap_or(0);
                    if Some(r) == activation_reg {
                        stack.push(SymVal::ScopeObj {
                            kind: ScopeObjKind::Activation,
                        });
                    } else if r == 0 && !reg0_mutated {
                        stack.push(SymVal::Expr(Expr::This));
                    } else {
                        let name = local_names
                            .get(r as usize)
                            .cloned()
                            .unwrap_or_else(|| Ident::synthetic(format!("loc{r}")));
                        stack.push(SymVal::Expr(Expr::Local(name)));
                    }
                }
                Avm2Op::SetLocal0
                | Avm2Op::SetLocal1
                | Avm2Op::SetLocal2
                | Avm2Op::SetLocal3
                | Avm2Op::SetLocal(_) => {
                    let r = set_local_reg(op).unwrap_or(0);
                    let val = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
                    if Some(r) != activation_reg && Some(r) != catch_scope_reg {
                        written_regs.insert(r);
                        let name = local_names
                            .get(r as usize)
                            .cloned()
                            .unwrap_or_else(|| Ident::synthetic(format!("loc{r}")));
                        pin_stack!(&mut stack, &mut stmts, &|sv| {
                            sv.depends_on_local(&name.raw)
                        });
                        stmts.push(Stmt::Expr(Expr::Assign {
                            op: AssignOp::Assign,
                            target: Box::new(Expr::Local(name)),
                            value: Box::new(val),
                        }));
                    }
                }
                Avm2Op::IncLocal(r) | Avm2Op::IncLocalI(r) => {
                    written_regs.insert(*r);
                    let name = local_names
                        .get(*r as usize)
                        .cloned()
                        .unwrap_or_else(|| Ident::synthetic(format!("loc{r}")));
                    pin_stack!(&mut stack, &mut stmts, &|sv| {
                        sv.depends_on_local(&name.raw)
                    });
                    stmts.push(Stmt::Expr(Expr::Unary {
                        op: UnaryOp::PostInc,
                        expr: Box::new(Expr::Local(name)),
                    }));
                }
                Avm2Op::DecLocal(r) | Avm2Op::DecLocalI(r) => {
                    written_regs.insert(*r);
                    let name = local_names
                        .get(*r as usize)
                        .cloned()
                        .unwrap_or_else(|| Ident::synthetic(format!("loc{r}")));
                    pin_stack!(&mut stack, &mut stmts, &|sv| {
                        sv.depends_on_local(&name.raw)
                    });
                    stmts.push(Stmt::Expr(Expr::Unary {
                        op: UnaryOp::PostDec,
                        expr: Box::new(Expr::Local(name)),
                    }));
                }

                // Iteration opcodes (`hasnext2`, `nextname`, `nextvalue`, `hasnext`)
                Avm2Op::HasNext2 {
                    object_reg,
                    index_reg,
                } => {
                    hidden_iter_regs.insert(*object_reg);
                    hidden_iter_regs.insert(*index_reg);
                    let obj_name = local_names
                        .get(*object_reg as usize)
                        .cloned()
                        .unwrap_or_else(|| Ident::synthetic(format!("loc{object_reg}")));
                    let idx_name = local_names
                        .get(*index_reg as usize)
                        .cloned()
                        .unwrap_or_else(|| Ident::synthetic(format!("loc{index_reg}")));
                    // Push marker expression so `IfTrue`/`IfFalse` detects `hasnext2` cleanly
                    stack.push(SymVal::Expr(Expr::Call {
                        callee: Box::new(Expr::Lexical(PropName::simple("__hasnext2"))),
                        args: vec![
                            Expr::Local(obj_name),
                            Expr::Local(idx_name),
                            Expr::Int(*object_reg as i32),
                            Expr::Int(*index_reg as i32),
                        ],
                    }));
                }
                Avm2Op::NextName => {
                    let idx = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Int(0));
                    let obj = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    stack.push(SymVal::Expr(Expr::Call {
                        callee: Box::new(Expr::Lexical(PropName::simple("__nextname"))),
                        args: vec![obj, idx],
                    }));
                }
                Avm2Op::NextValue => {
                    let idx = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Int(0));
                    let obj = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    stack.push(SymVal::Expr(Expr::Call {
                        callee: Box::new(Expr::Lexical(PropName::simple("__nextvalue"))),
                        args: vec![obj, idx],
                    }));
                }
                Avm2Op::HasNext => {
                    let idx = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Int(0));
                    let obj = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    stack.push(SymVal::Expr(Expr::Call {
                        callee: Box::new(Expr::Lexical(PropName::simple("__hasnext"))),
                        args: vec![obj, idx],
                    }));
                }

                // Alchemy fast domain memory loads/stores & sign extensions
                Avm2Op::Li8 => push_unary_intrinsic(&mut stack, IntrinsicKind::Li8),
                Avm2Op::Li16 => push_unary_intrinsic(&mut stack, IntrinsicKind::Li16),
                Avm2Op::Li32 => push_unary_intrinsic(&mut stack, IntrinsicKind::Li32),
                Avm2Op::Lf32 => push_unary_intrinsic(&mut stack, IntrinsicKind::Lf32),
                Avm2Op::Lf64 => push_unary_intrinsic(&mut stack, IntrinsicKind::Lf64),
                Avm2Op::Lf32x4 => push_unary_intrinsic(&mut stack, IntrinsicKind::Lf32x4),
                Avm2Op::Sxi1 => push_unary_intrinsic(&mut stack, IntrinsicKind::Sxi1),
                Avm2Op::Sxi8 => push_unary_intrinsic(&mut stack, IntrinsicKind::Sxi8),
                Avm2Op::Sxi16 => push_unary_intrinsic(&mut stack, IntrinsicKind::Sxi16),
                Avm2Op::Si8
                | Avm2Op::Si16
                | Avm2Op::Si32
                | Avm2Op::Sf32
                | Avm2Op::Sf64
                | Avm2Op::Sf32x4 => {
                    // CRITICAL AVM2 operand order: top of stack is `addr`, second is `val`!
                    let addr = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Int(0));
                    let val = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Int(0));
                    let kind = match op {
                        Avm2Op::Si8 => IntrinsicKind::Si8,
                        Avm2Op::Si16 => IntrinsicKind::Si16,
                        Avm2Op::Si32 => IntrinsicKind::Si32,
                        Avm2Op::Sf32 => IntrinsicKind::Sf32,
                        Avm2Op::Sf64 => IntrinsicKind::Sf64,
                        _ => IntrinsicKind::Sf32x4,
                    };
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stmts.push(Stmt::Expr(Expr::Intrinsic {
                        kind,
                        args: vec![val, addr],
                    }));
                }

                // Closures (`newfunction`), calls, construction, arrays, objects, applytype
                Avm2Op::NewFunction(child_midx) => {
                    let closure = lift_inline_closure(abc, *child_midx, &inner_ctx);
                    stack.push(SymVal::Expr(Expr::Function(Box::new(closure))));
                }
                Avm2Op::NewActivation => {
                    stack.push(SymVal::NewActivationObj);
                }
                Avm2Op::NewCatch(exc_idx) => {
                    let _ = exc_idx;
                    stack.push(SymVal::NewCatchScope);
                }
                Avm2Op::NewClass(cidx) => {
                    let _super_cls = stack.pop();
                    let cls_name = abc
                        .instances
                        .get(*cidx as usize)
                        .map(|inst| multiname_to_typeref(abc, inst.name))
                        .and_then(|t| t.simple_name().map(ToOwned::to_owned))
                        .unwrap_or_else(|| format!("_class_{cidx}"));
                    stack.push(SymVal::Expr(Expr::Lexical(PropName::simple(cls_name))));
                }
                Avm2Op::NewArray(n) => {
                    let elems = pop_args(&mut stack, *n as usize);
                    stack.push(SymVal::Expr(Expr::ArrayLit(elems)));
                }
                Avm2Op::NewObject(pairs) => {
                    let n = *pairs as usize;
                    let mut items = Vec::with_capacity(n);
                    for _ in 0..n {
                        let val = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
                        let key_expr = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::String(
                            AbcString::from_utf8(""),
                        ));
                        let key = match &key_expr {
                            Expr::String(s) => ObjectKey::String(s.clone()),
                            Expr::Int(i) => ObjectKey::Int(*i),
                            Expr::Double(bits) => ObjectKey::Double(*bits),
                            _ => ObjectKey::Computed(key_expr),
                        };
                        items.push((key, val));
                    }
                    items.reverse();
                    stack.push(SymVal::Expr(Expr::ObjectLit(items)));
                }
                Avm2Op::ApplyType(n) => {
                    let arg_exprs = pop_args(&mut stack, *n as usize);
                    let base = stack.pop().map(SymVal::into_expr).unwrap_or_else(|| {
                        Expr::Lexical(PropName::simple("Vector"))
                    });
                    let params = arg_exprs.into_iter().map(expr_to_typeref).collect();
                    stack.push(SymVal::Expr(Expr::ApplyType {
                        base: Box::new(base),
                        params,
                    }));
                }
                Avm2Op::Call(argc) => {
                    let args = pop_args(&mut stack, *argc as usize);
                    let recv = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    let callee = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    let call_expr = if matches!(recv, Expr::Null | Expr::This | Expr::Undefined) {
                        Expr::Call {
                            callee: Box::new(callee),
                            args,
                        }
                    } else {
                        let mut call_args = Vec::with_capacity(args.len() + 1);
                        call_args.push(recv);
                        call_args.extend(args);
                        Expr::Call {
                            callee: Box::new(Expr::Member {
                                object: Box::new(callee),
                                prop: PropName::simple("call"),
                            }),
                            args: call_args,
                        }
                    };
                    stack.push(SymVal::Expr(call_expr));
                }
                Avm2Op::Construct(argc) => {
                    let args = pop_args(&mut stack, *argc as usize);
                    let ctor = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stack.push(SymVal::Expr(Expr::New {
                        callee: Box::new(ctor),
                        args,
                    }));
                }
                Avm2Op::ConstructSuper(argc) => {
                    let args = pop_args(&mut stack, *argc as usize);
                    let _recv = stack.pop();
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stmts.push(Stmt::Expr(Expr::SuperCall(args)));
                }
                Avm2Op::CallProperty {
                    multiname,
                    arg_count,
                }
                | Avm2Op::CallPropLex {
                    multiname,
                    arg_count,
                } => {
                    let args = pop_args(&mut stack, *arg_count as usize);
                    let (prop, pkg) = pop_prop_name(abc, *multiname, &mut stack, ctx, true);
                    let recv = stack.pop().unwrap_or(SymVal::Expr(Expr::This));
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    let callee = fold_member_or_lexical(recv, *multiname, prop, pkg);
                    stack.push(SymVal::Expr(Expr::Call {
                        callee: Box::new(callee),
                        args,
                    }));
                }
                Avm2Op::CallPropVoid {
                    multiname,
                    arg_count,
                } => {
                    let args = pop_args(&mut stack, *arg_count as usize);
                    let (prop, pkg) = pop_prop_name(abc, *multiname, &mut stack, ctx, true);
                    let recv = stack.pop().unwrap_or(SymVal::Expr(Expr::This));
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    let callee = fold_member_or_lexical(recv, *multiname, prop, pkg);
                    stmts.push(Stmt::Expr(Expr::Call {
                        callee: Box::new(callee),
                        args,
                    }));
                }
                Avm2Op::ConstructProp {
                    multiname,
                    arg_count,
                } => {
                    let args = pop_args(&mut stack, *arg_count as usize);
                    let (prop, pkg) = pop_prop_name(abc, *multiname, &mut stack, ctx, true);
                    let recv = stack.pop().unwrap_or(SymVal::Expr(Expr::This));
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    let callee = fold_member_or_lexical(recv, *multiname, prop, pkg);
                    stack.push(SymVal::Expr(Expr::New {
                        callee: Box::new(callee),
                        args,
                    }));
                }
                Avm2Op::CallSuper {
                    multiname,
                    arg_count,
                } => {
                    let args = pop_args(&mut stack, *arg_count as usize);
                    let (prop, _) = pop_prop_name(abc, *multiname, &mut stack, ctx, false);
                    let _recv = stack.pop();
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stack.push(SymVal::Expr(Expr::SuperMethodCall { prop, args }));
                }
                Avm2Op::CallSuperVoid {
                    multiname,
                    arg_count,
                } => {
                    let args = pop_args(&mut stack, *arg_count as usize);
                    let (prop, _) = pop_prop_name(abc, *multiname, &mut stack, ctx, false);
                    let _recv = stack.pop();
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stmts.push(Stmt::Expr(Expr::SuperMethodCall { prop, args }));
                }
                Avm2Op::CallStatic { method: m, arg_count }
                | Avm2Op::CallInterface { method: m, arg_count } => {
                    let args = pop_args(&mut stack, *arg_count as usize);
                    let recv = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::This);
                    let mname = abc
                        .methods
                        .get(*m as usize)
                        .and_then(|mi| abc.cpool.get_string(mi.name).ok().flatten())
                        .filter(|s| !s.is_empty())
                        .cloned()
                        .unwrap_or_else(|| AbcString::from_utf8(&format!("method_{m}")));
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stack.push(SymVal::Expr(Expr::Call {
                        callee: Box::new(Expr::Member {
                            object: Box::new(recv),
                            prop: PropName::simple(mname),
                        }),
                        args,
                    }));
                }
                Avm2Op::CallMethod { disp_id, arg_count } => {
                    let args = pop_args(&mut stack, *arg_count as usize);
                    let recv = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::This);
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stack.push(SymVal::Expr(Expr::Call {
                        callee: Box::new(Expr::Member {
                            object: Box::new(recv),
                            prop: PropName::simple(format!("_disp_{disp_id}")),
                        }),
                        args,
                    }));
                }

                // Lexical & property access
                Avm2Op::FindPropStrict(mn) | Avm2Op::FindPropGlobalStrict(mn) => {
                    let (mut prop, pkg) = pop_prop_name(abc, *mn, &mut stack, ctx, true);
                    disambiguate_shadowed_lexical_prop(
                        abc,
                        *mn,
                        &mut prop,
                        &pkg,
                        &active_local_shadow_names,
                    );
                    stack.push(SymVal::FindProp {
                        mn: *mn,
                        prop,
                        pkg,
                        strict: true,
                    });
                }
                Avm2Op::FindProperty(mn) | Avm2Op::FindPropGlobal(mn) | Avm2Op::FindDef(mn) => {
                    let (mut prop, pkg) = pop_prop_name(abc, *mn, &mut stack, ctx, true);
                    disambiguate_shadowed_lexical_prop(
                        abc,
                        *mn,
                        &mut prop,
                        &pkg,
                        &active_local_shadow_names,
                    );
                    stack.push(SymVal::FindProp {
                        mn: *mn,
                        prop,
                        pkg,
                        strict: false,
                    });
                }
                Avm2Op::GetLex(mn) => {
                    let (mut prop, pkg) = pop_prop_name(abc, *mn, &mut stack, ctx, true);
                    if pkg.is_none()
                        && matches!(
                            &prop,
                            PropName::Ident {
                                ns: PropQualifier::None,
                                is_attr: false,
                                name,
                            } if active_local_shadow_names.contains(&name.raw)
                        )
                    {
                        if !ctx.is_static
                            && matches!(&prop, PropName::Ident { name, .. } if ctx.instance_member_names.contains(&name.raw))
                        {
                            stack.push(SymVal::Expr(Expr::Member {
                                object: Box::new(Expr::This),
                                prop,
                            }));
                        } else {
                            disambiguate_shadowed_lexical_prop(
                                abc,
                                *mn,
                                &mut prop,
                                &pkg,
                                &active_local_shadow_names,
                            );
                            stack.push(SymVal::Expr(make_pkg_qualified_expr(pkg, prop)));
                        }
                    } else {
                        stack.push(SymVal::Expr(make_pkg_qualified_expr(pkg, prop)));
                    }
                }
                Avm2Op::GetProperty(mn) => {
                    let (prop, pkg) = pop_prop_name(abc, *mn, &mut stack, ctx, false);
                    let recv = stack.pop().unwrap_or(SymVal::Expr(Expr::This));
                    let expr = fold_member_or_lexical(recv, *mn, prop, pkg);
                    stack.push(SymVal::Expr(expr));
                }
                Avm2Op::GetDescendants(mn) => {
                    let (prop, _) = pop_prop_name(abc, *mn, &mut stack, ctx, false);
                    let recv = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::This);
                    stack.push(SymVal::Expr(Expr::Descendants {
                        object: Box::new(recv),
                        prop,
                    }));
                }
                Avm2Op::GetSuper(mn) => {
                    let (prop, _) = pop_prop_name(abc, *mn, &mut stack, ctx, false);
                    let _recv = stack.pop();
                    stack.push(SymVal::Expr(Expr::SuperMember(prop)));
                }
                Avm2Op::SetProperty(mn) | Avm2Op::InitProperty(mn) => {
                    let val = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
                    let (prop, pkg) = pop_prop_name(abc, *mn, &mut stack, ctx, false);
                    let recv = stack.pop().unwrap_or(SymVal::Expr(Expr::This));
                    let target = fold_member_or_lexical(recv, *mn, prop, pkg);
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stmts.push(Stmt::Expr(fold_compound_assign(target, val)));
                }
                Avm2Op::SetSuper(mn) => {
                    let val = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
                    let (prop, _) = pop_prop_name(abc, *mn, &mut stack, ctx, false);
                    let _recv = stack.pop();
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stmts.push(Stmt::Expr(fold_compound_assign(
                        Expr::SuperMember(prop),
                        val,
                    )));
                }
                Avm2Op::DeleteProperty(mn) => {
                    let (prop, pkg) = pop_prop_name(abc, *mn, &mut stack, ctx, false);
                    let recv = stack.pop().unwrap_or(SymVal::Expr(Expr::This));
                    let target = fold_member_or_lexical(recv, *mn, prop, pkg);
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stack.push(SymVal::Expr(Expr::Delete(Box::new(target))));
                }
                Avm2Op::GetSlot(slot_id) => {
                    let recv = stack.pop().unwrap_or(SymVal::Expr(Expr::This));
                    let expr = resolve_slot_access(abc, recv, *slot_id, body, ctx, catch_var.as_ref());
                    stack.push(SymVal::Expr(expr));
                }
                Avm2Op::SetSlot(slot_id) => {
                    let val = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
                    let recv = stack.pop().unwrap_or(SymVal::Expr(Expr::This));
                    let target =
                        resolve_slot_access(abc, recv, *slot_id, body, ctx, catch_var.as_ref());
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stmts.push(Stmt::Expr(fold_compound_assign(target, val)));
                }
                Avm2Op::GetGlobalSlot(slot_id) => {
                    let expr = resolve_slot_access(
                        abc,
                        SymVal::ScopeObj {
                            kind: ScopeObjKind::GlobalScope,
                        },
                        *slot_id,
                        body,
                        ctx,
                        None,
                    );
                    stack.push(SymVal::Expr(expr));
                }
                Avm2Op::SetGlobalSlot(slot_id) => {
                    let val = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
                    let target = resolve_slot_access(
                        abc,
                        SymVal::ScopeObj {
                            kind: ScopeObjKind::GlobalScope,
                        },
                        *slot_id,
                        body,
                        ctx,
                        None,
                    );
                    pin_stack!(&mut stack, &mut stmts, &SymVal::has_impure_or_heap_read);
                    stmts.push(Stmt::Expr(fold_compound_assign(target, val)));
                }

                // XML default namespace
                Avm2Op::Dxns(str_idx) => {
                    let s = abc
                        .cpool
                        .get_string(*str_idx)
                        .ok()
                        .flatten()
                        .cloned()
                        .unwrap_or_else(|| AbcString::from_utf8(""));
                    stmts.push(Stmt::DefaultXmlNamespace(Expr::String(s)));
                }
                Avm2Op::DxnsLate => {
                    let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::String(
                        AbcString::from_utf8(""),
                    ));
                    stmts.push(Stmt::DefaultXmlNamespace(e));
                }

                // Conversions, Coercions & Type Tests
                Avm2Op::CoerceA | Avm2Op::ConvertO | Avm2Op::CoerceO | Avm2Op::ConvertF4 => {
                    // Transparent boxing/any coercions
                }
                Avm2Op::Coerce(mn) => {
                    // Strip redundant coerce ONLY when the destination static type matches `ty`!
                    let ty = multiname_to_typeref(abc, *mn);
                    let next_is_matching_store = is_redundant_typed_coerce(
                        abc,
                        instrs,
                        ii,
                        &ty,
                        &local_types,
                        &multiname_to_typeref(abc, method.return_type),
                        body,
                        ctx,
                    );
                    if !next_is_matching_store {
                        let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                        if !ty.is_any() {
                            stack.push(SymVal::Expr(Expr::Coerce {
                                expr: Box::new(e),
                                ty,
                            }));
                        } else {
                            stack.push(SymVal::Expr(e));
                        }
                    }
                }
                Avm2Op::ConvertI | Avm2Op::CoerceI => {
                    let target_ty = TypeRef::simple("int");
                    let next_is_store = is_redundant_typed_coerce(
                        abc,
                        instrs,
                        ii,
                        &target_ty,
                        &local_types,
                        &multiname_to_typeref(abc, method.return_type),
                        body,
                        ctx,
                    );
                    if !next_is_store {
                        let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Int(0));
                        if !matches!(e, Expr::Int(_)) {
                            stack.push(SymVal::Expr(Expr::Coerce {
                                ty: target_ty,
                                expr: Box::new(e),
                            }));
                        } else {
                            stack.push(SymVal::Expr(e));
                        }
                    }
                }
                Avm2Op::ConvertU | Avm2Op::CoerceU => {
                    let target_ty = TypeRef::simple("uint");
                    let next_is_store = is_redundant_typed_coerce(
                        abc,
                        instrs,
                        ii,
                        &target_ty,
                        &local_types,
                        &multiname_to_typeref(abc, method.return_type),
                        body,
                        ctx,
                    );
                    if !next_is_store {
                        let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Uint(0));
                        if !matches!(e, Expr::Uint(_)) {
                            stack.push(SymVal::Expr(Expr::Coerce {
                                ty: target_ty,
                                expr: Box::new(e),
                            }));
                        } else {
                            stack.push(SymVal::Expr(e));
                        }
                    }
                }
                Avm2Op::ConvertD | Avm2Op::CoerceD | Avm2Op::ConvertF => {
                    let target_ty = TypeRef::simple("Number");
                    let next_is_store = is_redundant_typed_coerce(
                        abc,
                        instrs,
                        ii,
                        &target_ty,
                        &local_types,
                        &multiname_to_typeref(abc, method.return_type),
                        body,
                        ctx,
                    );
                    if !next_is_store {
                        let e = stack
                            .pop()
                            .map(SymVal::into_expr)
                            .unwrap_or(Expr::Double(0.0f64.to_bits()));
                        if !matches!(e, Expr::Double(_) | Expr::Int(_) | Expr::Uint(_)) {
                            stack.push(SymVal::Expr(Expr::Coerce {
                                ty: target_ty,
                                expr: Box::new(e),
                            }));
                        } else {
                            stack.push(SymVal::Expr(e));
                        }
                    }
                }
                Avm2Op::ConvertB | Avm2Op::CoerceB => {
                    let target_ty = TypeRef::simple("Boolean");
                    let next_is_branch_or_store = is_redundant_typed_coerce(
                        abc,
                        instrs,
                        ii,
                        &target_ty,
                        &local_types,
                        &multiname_to_typeref(abc, method.return_type),
                        body,
                        ctx,
                    ) || (!is_last
                        && matches!(instrs[ii + 1].op, Avm2Op::IfTrue(_) | Avm2Op::IfFalse(_)));
                    if !next_is_branch_or_store {
                        let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Bool(false));
                        if !matches!(e, Expr::Bool(_)) {
                            stack.push(SymVal::Expr(Expr::Coerce {
                                ty: target_ty,
                                expr: Box::new(e),
                            }));
                        } else {
                            stack.push(SymVal::Expr(e));
                        }
                    }
                }
                Avm2Op::ConvertS => {
                    // `ConvertS` turns `null -> "null"` & `undefined -> "undefined"`, so NEVER strip before `:String` store or on `Expr::Null`!
                    let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    if !matches!(e, Expr::String(_)) {
                        stack.push(SymVal::Expr(Expr::Coerce {
                            ty: TypeRef::simple("String"),
                            expr: Box::new(e),
                        }));
                    } else {
                        stack.push(SymVal::Expr(e));
                    }
                }
                Avm2Op::CoerceS => {
                    let target_ty = TypeRef::simple("String");
                    let next_is_store = is_redundant_typed_coerce(
                        abc,
                        instrs,
                        ii,
                        &target_ty,
                        &local_types,
                        &multiname_to_typeref(abc, method.return_type),
                        body,
                        ctx,
                    );
                    if !next_is_store {
                        let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                        if !matches!(e, Expr::String(_) | Expr::Null) {
                            stack.push(SymVal::Expr(Expr::Intrinsic {
                                kind: IntrinsicKind::CoerceS,
                                args: vec![e],
                            }));
                        } else {
                            stack.push(SymVal::Expr(e));
                        }
                    }
                }
                Avm2Op::EscXElem => push_unary_intrinsic(&mut stack, IntrinsicKind::EscXElem),
                Avm2Op::EscXAttr => push_unary_intrinsic(&mut stack, IntrinsicKind::EscXAttr),
                Avm2Op::CheckFilter => push_unary_intrinsic(&mut stack, IntrinsicKind::CheckFilter),
                Avm2Op::AsType(mn) => {
                    let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    let ty = multiname_to_typeref(abc, *mn);
                    stack.push(SymVal::Expr(Expr::AsType {
                        expr: Box::new(e),
                        ty,
                    }));
                }
                Avm2Op::AsTypeLate => {
                    let rhs = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    let lhs = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    if let Some(ty) = lift_expr_as_static_typeref(abc, &rhs, ctx) {
                        stack.push(SymVal::Expr(Expr::AsType {
                            expr: Box::new(lhs),
                            ty,
                        }));
                    } else {
                        stack.push(SymVal::Expr(Expr::AsLate {
                            lhs: Box::new(lhs),
                            rhs: Box::new(rhs),
                        }));
                    }
                }
                Avm2Op::IsType(mn) => {
                    let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    let ty = multiname_to_typeref(abc, *mn);
                    stack.push(SymVal::Expr(Expr::IsType {
                        expr: Box::new(e),
                        ty,
                    }));
                }
                Avm2Op::IsTypeLate => {
                    let rhs = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    let lhs = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Null);
                    if let Some(ty) = lift_expr_as_static_typeref(abc, &rhs, ctx) {
                        stack.push(SymVal::Expr(Expr::IsType {
                            expr: Box::new(lhs),
                            ty,
                        }));
                    } else {
                        stack.push(SymVal::Expr(Expr::IsLate {
                            lhs: Box::new(lhs),
                            rhs: Box::new(rhs),
                        }));
                    }
                }

                // Unary ops
                Avm2Op::Negate | Avm2Op::NegateI => push_unary(&mut stack, UnaryOp::Neg),
                Avm2Op::Unplus => push_unary(&mut stack, UnaryOp::Pos),
                Avm2Op::Not => push_unary(&mut stack, UnaryOp::Not),
                Avm2Op::BitNot => push_unary(&mut stack, UnaryOp::BitNot),
                Avm2Op::TypeOf => push_unary(&mut stack, UnaryOp::TypeOf),
                Avm2Op::Increment | Avm2Op::IncrementI => {
                    let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Int(0));
                    stack.push(SymVal::Expr(Expr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(e),
                        rhs: Box::new(Expr::Int(1)),
                    }));
                }
                Avm2Op::Decrement | Avm2Op::DecrementI => {
                    let e = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Int(0));
                    stack.push(SymVal::Expr(Expr::Binary {
                        op: BinaryOp::Sub,
                        lhs: Box::new(e),
                        rhs: Box::new(Expr::Int(1)),
                    }));
                }

                // Binary ops
                Avm2Op::Add | Avm2Op::AddI => push_binary(&mut stack, BinaryOp::Add),
                Avm2Op::Subtract | Avm2Op::SubtractI => push_binary(&mut stack, BinaryOp::Sub),
                Avm2Op::Multiply | Avm2Op::MultiplyI => push_binary(&mut stack, BinaryOp::Mul),
                Avm2Op::Divide => push_binary(&mut stack, BinaryOp::Div),
                Avm2Op::Modulo => push_binary(&mut stack, BinaryOp::Mod),
                Avm2Op::LShift => push_binary(&mut stack, BinaryOp::Shl),
                Avm2Op::RShift => push_binary(&mut stack, BinaryOp::Shr),
                Avm2Op::URShift => push_binary(&mut stack, BinaryOp::UShr),
                Avm2Op::BitAnd => push_binary(&mut stack, BinaryOp::BitAnd),
                Avm2Op::BitOr => push_binary(&mut stack, BinaryOp::BitOr),
                Avm2Op::BitXor => push_binary(&mut stack, BinaryOp::BitXor),
                Avm2Op::Equals => push_binary(&mut stack, BinaryOp::Eq),
                Avm2Op::StrictEquals => push_binary(&mut stack, BinaryOp::StrictEq),
                Avm2Op::LessThan => push_binary(&mut stack, BinaryOp::Lt),
                Avm2Op::LessEquals => push_binary(&mut stack, BinaryOp::Le),
                Avm2Op::GreaterThan => push_binary(&mut stack, BinaryOp::Gt),
                Avm2Op::GreaterEquals => push_binary(&mut stack, BinaryOp::Ge),
                Avm2Op::InstanceOf => push_binary(&mut stack, BinaryOp::InstanceOf),
                Avm2Op::In => push_binary(&mut stack, BinaryOp::In),
            }

            ii += 1;

            // Track clean prefix boundary for split isolated entry blocks (before the terminator!)
            if is_split_isolated_entry && ii < instrs.len() && stack.is_empty() {
                last_clean_boundary_instr = blk.instr_range.start + ii;
                last_clean_stmt_count = stmts.len();
            }
        }

        if is_split_isolated_entry {
            stmts.truncate(last_clean_stmt_count);
            raw_tail_start_instr = Some(last_clean_boundary_instr);
        }

        let map_edge = |t: BranchEdgeTarget| -> Option<BasicBlockId> {
            match t {
                BranchEdgeTarget::Block(b) => Some(b),
                BranchEdgeTarget::InvalidOffset(_) => None,
            }
        };

        let terminator = match &blk.terminator {
            Terminator::Fallthrough(t) => LiftedTerminator::Fallthrough(map_edge(*t)),
            Terminator::Jump(t) => LiftedTerminator::Jump(map_edge(*t)),
            Terminator::CondBranch { taken, fallthrough } => LiftedTerminator::CondBranch {
                cond: branch_cond.unwrap_or(BranchCond {
                    taken_cond: Expr::Bool(true),
                    fallthrough_cond: Expr::Bool(false),
                    hasnext2: None,
                }),
                taken: map_edge(*taken),
                fallthrough: map_edge(*fallthrough),
            },
            Terminator::LookupSwitch {
                default_target,
                case_targets,
            } => LiftedTerminator::LookupSwitch {
                expr: switch_expr.unwrap_or(Expr::Int(0)),
                default_target: map_edge(*default_target),
                case_targets: case_targets.iter().copied().map(map_edge).collect(),
                two_stage_cases: None,
                two_stage_default: None,
            },
            Terminator::ReturnVoid => LiftedTerminator::ReturnVoid,
            Terminator::ReturnValue => {
                LiftedTerminator::ReturnValue(ret_val_expr.unwrap_or(Expr::Undefined))
            }
            Terminator::Throw => LiftedTerminator::Throw(throw_expr.unwrap_or(Expr::Null)),
        };

        let exit_stack: Vec<Expr> = stack.into_iter().map(SymVal::into_expr).collect();
        let exit_stack_len = exit_stack.len();

        blocks.push(LiftedBlock {
            id: bid,
            stmts,
            terminator,
            entry_stack_len,
            exit_stack_len,
            exit_stack,
            folded_away: false,
            raw_tail_start_instr,
            catch_var,
            catch_scope_reg,
            with_opens,
            with_closes,
        });
    }

    // 2. Fold ASC two-stage `switch` dispatch chains BEFORE Phi lowering!
    fold_two_stage_switches(&mut blocks, cfg, analysis);

    // 3. Fold short-circuit `&&` / `||` and ternary `?:` cross-block expressions
    fold_cross_block_expressions(&mut blocks, cfg, body, analysis);

    // 4. Universal Out-of-SSA Stack-Phi Lowering for any remaining non-zero stack joins
    materialize_remaining_stack_phis(&mut blocks, analysis, &mut synthetic_locals);

    // 5. Determine user-declared local registers (written in body, not param / this / args / rest / act / catch / iter)
    let first_user_reg = method.required_entry_locals();
    let mut user_local_regs: Vec<u32> = written_regs
        .into_iter()
        .filter(|&r| {
            (r >= first_user_reg || (r == 0 && reg0_mutated))
                && Some(r) != activation_reg
                && !catch_var_regs.contains(&r)
                && !hidden_iter_regs.contains(&r)
        })
        .collect();
    user_local_regs.sort_unstable();

    LiftedMethodIr {
        blocks,
        local_names,
        local_types,
        user_local_regs,
        synthetic_locals,
        activation_reg,
        hidden_iter_regs,
        catch_var_regs,
        excluded_decl_names,
    }
}

fn disambiguate_shadowed_lexical_prop(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
    prop: &mut PropName,
    pkg: &Option<String>,
    shadow_names: &FxHashSet<AbcString>,
) {
    if pkg.is_some() {
        return;
    }
    if let PropName::Ident {
        ns: ns @ PropQualifier::None,
        is_attr: false,
        name,
    } = prop
    {
        if shadow_names.contains(&name.raw) {
            if let Ok(Some(MultinameInfo::QName { ns: ns_id, .. })) = abc.cpool.get_multiname(mn_idx)
            {
                if *ns_id != 0 {
                    *ns = PropQualifier::NsId(*ns_id);
                    return;
                }
            }
            if mn_idx != 0 {
                *ns = PropQualifier::MnId(mn_idx);
            }
        }
    }
}

// ============================================================================
// Instruction & Expression Folding Helpers
// ============================================================================

#[inline]
fn get_local_reg(op: &Avm2Op) -> Option<u32> {
    match *op {
        Avm2Op::GetLocal0 => Some(0),
        Avm2Op::GetLocal1 => Some(1),
        Avm2Op::GetLocal2 => Some(2),
        Avm2Op::GetLocal3 => Some(3),
        Avm2Op::GetLocal(r) => Some(r),
        _ => None,
    }
}

#[inline]
fn set_local_reg(op: &Avm2Op) -> Option<u32> {
    match *op {
        Avm2Op::SetLocal0 => Some(0),
        Avm2Op::SetLocal1 => Some(1),
        Avm2Op::SetLocal2 => Some(2),
        Avm2Op::SetLocal3 => Some(3),
        Avm2Op::SetLocal(r) => Some(r),
        _ => None,
    }
}

#[inline]
fn is_coerce_op(op: &Avm2Op) -> bool {
    matches!(
        op,
        Avm2Op::Coerce(_)
            | Avm2Op::CoerceA
            | Avm2Op::CoerceB
            | Avm2Op::CoerceD
            | Avm2Op::CoerceI
            | Avm2Op::CoerceO
            | Avm2Op::CoerceS
            | Avm2Op::CoerceU
            | Avm2Op::ConvertI
            | Avm2Op::ConvertU
            | Avm2Op::ConvertD
            | Avm2Op::ConvertB
            | Avm2Op::ConvertS
            | Avm2Op::ConvertO
    )
}

#[allow(clippy::too_many_arguments)]
fn is_redundant_typed_coerce(
    abc: &AbcFileSnapshot,
    instrs: &[crate::op::DecodedInstr],
    ii: usize,
    expected_ty: &TypeRef,
    local_types: &[TypeRef],
    return_type: &TypeRef,
    body: &MethodBodySlot,
    ctx: &LiftClassContext,
) -> bool {
    if ii + 1 >= instrs.len() {
        return false;
    }
    match instrs[ii + 1].op {
        Avm2Op::SetLocal0 => local_types.first() == Some(expected_ty),
        Avm2Op::SetLocal1 => local_types.get(1) == Some(expected_ty),
        Avm2Op::SetLocal2 => local_types.get(2) == Some(expected_ty),
        Avm2Op::SetLocal3 => local_types.get(3) == Some(expected_ty),
        Avm2Op::SetLocal(r) => local_types.get(r as usize) == Some(expected_ty),
        Avm2Op::ReturnValue => return_type == expected_ty,
        Avm2Op::SetSlot(slot_id) => {
            for tr in &body.traits {
                let (sid, tmn) = match tr.data {
                    TraitData::Slot {
                        slot_id: s,
                        type_name,
                        ..
                    }
                    | TraitData::Const {
                        slot_id: s,
                        type_name,
                        ..
                    } => (s, type_name),
                    _ => continue,
                };
                if sid == slot_id {
                    return multiname_to_typeref(abc, tmn) == *expected_ty;
                }
            }
            false
        }
        Avm2Op::SetProperty(mn) | Avm2Op::InitProperty(mn) => {
            let Some(cidx) = ctx.class_idx else {
                return false;
            };
            let prop_name = match abc.cpool.get_multiname(mn).ok().flatten() {
                Some(MultinameInfo::QName { name, .. } | MultinameInfo::Multiname { name, .. }) => {
                    abc.cpool.get_string(*name).ok().flatten()
                }
                _ => None,
            };
            let Some(prop_name) = prop_name else {
                return false;
            };
            let traits = if ctx.is_static {
                &abc.classes[cidx].traits
            } else {
                &abc.instances[cidx].traits
            };
            for tr in traits {
                if trait_local_name(abc, tr.name).as_ref() != Some(prop_name) {
                    continue;
                }
                match tr.data {
                    TraitData::Slot { type_name, .. } | TraitData::Const { type_name, .. } => {
                        return multiname_to_typeref(abc, type_name) == *expected_ty;
                    }
                    TraitData::Setter { method, .. } => {
                        if let Some(mi) = abc.methods.get(method as usize) {
                            if let Some(&pt) = mi.param_types.first() {
                                return multiname_to_typeref(abc, pt) == *expected_ty;
                            }
                        }
                    }
                    _ => {}
                }
            }
            false
        }
        _ => false,
    }
}

fn pop_args(stack: &mut Vec<SymVal>, n: usize) -> Vec<Expr> {
    let mut args = Vec::with_capacity(n);
    for _ in 0..n {
        args.push(stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined));
    }
    args.reverse();
    args
}

fn push_unary(stack: &mut Vec<SymVal>, op: UnaryOp) {
    let expr = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
    stack.push(SymVal::Expr(Expr::Unary {
        op,
        expr: Box::new(expr),
    }));
}

fn push_unary_intrinsic(stack: &mut Vec<SymVal>, kind: IntrinsicKind) {
    let expr = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Int(0));
    stack.push(SymVal::Expr(Expr::Intrinsic {
        kind,
        args: vec![expr],
    }));
}

fn push_binary(stack: &mut Vec<SymVal>, op: BinaryOp) {
    let rhs = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
    let lhs = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
    stack.push(SymVal::Expr(Expr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }));
}

fn collapse_findprop_member(mut obj_expr: Expr, prop: PropName) -> Expr {
    if let Expr::Intrinsic {
        kind: IntrinsicKind::FindPropStrict | IntrinsicKind::FindProperty,
        ref mut args,
    } = obj_expr
    {
        if args.len() == 1 {
            if let PropName::Ident {
                name: ref want_name,
                ..
            } = prop
            {
                let matches_target = match &args[0] {
                    Expr::Lexical(PropName::Ident { name, .. }) => name.raw == want_name.raw,
                    Expr::Member {
                        prop: PropName::Ident { name, .. },
                        ..
                    } => name.raw == want_name.raw,
                    _ => false,
                };
                if matches_target {
                    return args.pop().unwrap();
                }
            }
        }
    }
    Expr::Member {
        object: Box::new(obj_expr),
        prop,
    }
}

fn fold_member_or_lexical(
    recv: SymVal,
    mn_idx: u32,
    prop: PropName,
    pkg: Option<String>,
) -> Expr {
    match recv {
        SymVal::FindProp { mn, .. } if mn == mn_idx => make_pkg_qualified_expr(pkg, prop),
        SymVal::ScopeObj {
            kind: ScopeObjKind::GlobalScope | ScopeObjKind::Activation,
        } => make_pkg_qualified_expr(pkg, prop),
        other => collapse_findprop_member(other.into_expr(), prop),
    }
}

fn fold_compound_assign(target: Expr, val: Expr) -> Expr {
    if let Expr::Binary { op, lhs, rhs } = &val {
        if **lhs == target {
            let assign_op = match op {
                BinaryOp::Add => Some(AssignOp::AddAssign),
                BinaryOp::Sub => Some(AssignOp::SubAssign),
                BinaryOp::Mul => Some(AssignOp::MulAssign),
                BinaryOp::Div => Some(AssignOp::DivAssign),
                BinaryOp::Mod => Some(AssignOp::ModAssign),
                BinaryOp::Shl => Some(AssignOp::ShlAssign),
                BinaryOp::Shr => Some(AssignOp::ShrAssign),
                BinaryOp::UShr => Some(AssignOp::UShrAssign),
                BinaryOp::BitAnd => Some(AssignOp::BitAndAssign),
                BinaryOp::BitOr => Some(AssignOp::BitOrAssign),
                BinaryOp::BitXor => Some(AssignOp::BitXorAssign),
                _ => None,
            };
            if let Some(aop) = assign_op {
                return Expr::Assign {
                    op: aop,
                    target: Box::new(target),
                    value: rhs.clone(),
                };
            }
        }
    }
    Expr::Assign {
        op: AssignOp::Assign,
        target: Box::new(target),
        value: Box::new(val),
    }
}

fn resolve_slot_access(
    abc: &AbcFileSnapshot,
    recv: SymVal,
    slot_id: u32,
    body: &MethodBodySlot,
    ctx: &LiftClassContext,
    catch_var: Option<&(Ident, TypeRef)>,
) -> Expr {
    let find_in_traits = |traits: &[TraitInfo]| -> Option<AbcString> {
        traits.iter().find_map(|tr| {
            let sid = match tr.data {
                TraitData::Slot { slot_id: s, .. }
                | TraitData::Const { slot_id: s, .. }
                | TraitData::Class { slot_id: s, .. }
                | TraitData::Function { slot_id: s, .. } => s,
                _ => 0,
            };
            if sid == slot_id {
                trait_local_name(abc, tr.name)
            } else {
                None
            }
        })
    };

    match recv {
        SymVal::ScopeObj {
            kind: ScopeObjKind::Activation,
        }
        | SymVal::NewActivationObj => {
            if let Some(name) = find_in_traits(&body.traits) {
                return Expr::Local(Ident::synthetic(name));
            }
            Expr::Local(Ident::synthetic(format!("_act_slot_{slot_id}")))
        }
        SymVal::NewCatchScope => {
            if let Some((cname, _)) = catch_var {
                return Expr::Local(cname.clone());
            }
            Expr::Local(Ident::synthetic(format!("_catch_slot_{slot_id}")))
        }
        SymVal::ScopeObj {
            kind: ScopeObjKind::GlobalScope,
        } => {
            if let Some(name) = ctx.script_slot_names.get(&slot_id).cloned() {
                return Expr::Lexical(PropName::simple(name));
            }
            Expr::Lexical(PropName::simple(format!("_global_slot_{slot_id}")))
        }
        SymVal::ScopeObj {
            kind: ScopeObjKind::OuterScope(depth),
        } => {
            if let Some(scope_info) = ctx.outer_scopes.iter().find(|s| s.scope_depth == depth) {
                if let Some(name) = find_in_traits(&scope_info.traits) {
                    return Expr::Lexical(PropName::simple(name));
                }
            }
            if let Some(scope_info) = ctx.outer_scopes.get(depth as usize) {
                if let Some(name) = find_in_traits(&scope_info.traits) {
                    return Expr::Lexical(PropName::simple(name));
                }
            }
            // Also check from inner-to-outer as last resort
            for scope_info in ctx.outer_scopes.iter().rev() {
                if let Some(name) = find_in_traits(&scope_info.traits) {
                    return Expr::Lexical(PropName::simple(name));
                }
            }
            Expr::Lexical(PropName::simple(format!("_outer_slot_{slot_id}")))
        }
        SymVal::ScopeObj {
            kind: ScopeObjKind::LocalScope(idx),
        } => {
            if slot_id == 1 {
                if let Some((cname, _)) = catch_var {
                    if idx >= 1 {
                        return Expr::Local(cname.clone());
                    }
                }
            }
            if let Some(name) = find_in_traits(&body.traits) {
                return Expr::Local(Ident::synthetic(name));
            }
            if let Some(name) = ctx
                .inst_slot_names
                .get(&slot_id)
                .or_else(|| ctx.cls_slot_names.get(&slot_id))
                .or_else(|| ctx.script_slot_names.get(&slot_id))
                .cloned()
            {
                return Expr::Lexical(PropName::simple(name));
            }
            Expr::Lexical(PropName::simple(format!("_scope_{idx}_slot_{slot_id}")))
        }
        other => {
            let obj = other.into_expr();
            let found = if matches!(obj, Expr::This) {
                if ctx.is_static {
                    ctx.cls_slot_names.get(&slot_id).cloned()
                } else {
                    ctx.inst_slot_names.get(&slot_id).cloned()
                }
            } else {
                None
            };
            let prop_name = found.unwrap_or_else(|| AbcString::from_utf8(&format!("_slot_{slot_id}")));
            Expr::Member {
                object: Box::new(obj),
                prop: PropName::simple(prop_name),
            }
        }
    }
}

fn lift_cond_branch(op: &Avm2Op, stack: &mut Vec<SymVal>) -> BranchCond {
    match op {
        Avm2Op::IfTrue(_) => {
            let c = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Bool(false));
            let hasnext2 = extract_hasnext2_marker(&c);
            let neg = negate_expr(&c);
            BranchCond {
                taken_cond: c,
                fallthrough_cond: neg,
                hasnext2,
            }
        }
        Avm2Op::IfFalse(_) => {
            let c = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Bool(false));
            let hasnext2 = extract_hasnext2_marker(&c);
            let neg = negate_expr(&c);
            BranchCond {
                taken_cond: neg,
                fallthrough_cond: c,
                hasnext2,
            }
        }
        _ => {
            let rhs = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
            let lhs = stack.pop().map(SymVal::into_expr).unwrap_or(Expr::Undefined);
            let bin = |bop: BinaryOp| Expr::Binary {
                op: bop,
                lhs: Box::new(lhs.clone()),
                rhs: Box::new(rhs.clone()),
            };
            let (taken_cond, fallthrough_cond) = match op {
                Avm2Op::IfEq(_) => (bin(BinaryOp::Eq), bin(BinaryOp::Ne)),
                Avm2Op::IfNe(_) => (bin(BinaryOp::Ne), bin(BinaryOp::Eq)),
                Avm2Op::IfStrictEq(_) => (bin(BinaryOp::StrictEq), bin(BinaryOp::StrictNe)),
                Avm2Op::IfStrictNe(_) => (bin(BinaryOp::StrictNe), bin(BinaryOp::StrictEq)),
                Avm2Op::IfLt(_) => (bin(BinaryOp::Lt), bin(BinaryOp::Ge)),
                Avm2Op::IfLe(_) => (bin(BinaryOp::Le), bin(BinaryOp::Gt)),
                Avm2Op::IfGt(_) => (bin(BinaryOp::Gt), bin(BinaryOp::Le)),
                Avm2Op::IfGe(_) => (bin(BinaryOp::Ge), bin(BinaryOp::Lt)),
                // NaN-exact negated float comparisons: negation of `ifnlt` is cleanly `a < b`!
                Avm2Op::IfNlt(_) => (
                    Expr::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(bin(BinaryOp::Lt)),
                    },
                    bin(BinaryOp::Lt),
                ),
                Avm2Op::IfNle(_) => (
                    Expr::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(bin(BinaryOp::Le)),
                    },
                    bin(BinaryOp::Le),
                ),
                Avm2Op::IfNgt(_) => (
                    Expr::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(bin(BinaryOp::Gt)),
                    },
                    bin(BinaryOp::Gt),
                ),
                Avm2Op::IfNge(_) => (
                    Expr::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(bin(BinaryOp::Ge)),
                    },
                    bin(BinaryOp::Ge),
                ),
                _ => (Expr::Bool(true), Expr::Bool(false)),
            };
            BranchCond {
                taken_cond,
                fallthrough_cond,
                hasnext2: None,
            }
        }
    }
}

pub fn negate_expr(e: &Expr) -> Expr {
    match e {
        Expr::Bool(b) => Expr::Bool(!b),
        Expr::Unary {
            op: UnaryOp::Not,
            expr,
        } => (**expr).clone(),
        Expr::Binary { op, lhs, rhs } => {
            let inv = match op {
                BinaryOp::Eq => Some(BinaryOp::Ne),
                BinaryOp::Ne => Some(BinaryOp::Eq),
                BinaryOp::StrictEq => Some(BinaryOp::StrictNe),
                BinaryOp::StrictNe => Some(BinaryOp::StrictEq),
                BinaryOp::Lt => Some(BinaryOp::Ge),
                BinaryOp::Le => Some(BinaryOp::Gt),
                BinaryOp::Gt => Some(BinaryOp::Le),
                BinaryOp::Ge => Some(BinaryOp::Lt),
                _ => None,
            };
            if let Some(iop) = inv {
                Expr::Binary {
                    op: iop,
                    lhs: lhs.clone(),
                    rhs: rhs.clone(),
                }
            } else {
                Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(e.clone()),
                }
            }
        }
        _ => Expr::Unary {
            op: UnaryOp::Not,
            expr: Box::new(e.clone()),
        },
    }
}

fn extract_hasnext2_marker(e: &Expr) -> Option<(u32, u32)> {
    if let Expr::Call { callee, args } = e {
        if let Expr::Lexical(PropName::Ident { name, .. }) = callee.as_ref() {
            if name.as_str() == "__hasnext2" && args.len() == 4 {
                if let (Expr::Int(o), Expr::Int(i)) = (&args[2], &args[3]) {
                    return Some((*o as u32, *i as u32));
                }
            }
        }
    }
    None
}

fn expr_to_typeref(e: Expr) -> TypeRef {
    expr_ref_to_typeref(&e)
}

fn expr_ref_to_typeref(e: &Expr) -> TypeRef {
    match e {
        Expr::Null | Expr::Undefined => TypeRef::Any,
        Expr::Lexical(PropName::Ident {
            ns: PropQualifier::NsId(id),
            name,
            ..
        }) => TypeRef::Named {
            parts: vec![name.clone()],
            ns_anchor: Some(*id),
            mn_anchor: None,
        },
        Expr::Lexical(PropName::Ident { name, .. }) => TypeRef::Named {
            parts: vec![name.clone()],
            ns_anchor: None,
            mn_anchor: None,
        },
        Expr::Member { .. } => {
            let mut parts = Vec::new();
            let mut cur = e;
            loop {
                match cur {
                    Expr::Member {
                        object,
                        prop: PropName::Ident { name, .. },
                    } => {
                        parts.push(name.clone());
                        cur = object;
                    }
                    Expr::Lexical(PropName::Ident { name, .. }) => {
                        parts.push(name.clone());
                        break;
                    }
                    _ => return TypeRef::Any,
                }
            }
            parts.reverse();
            TypeRef::Named {
                parts,
                ns_anchor: None,
                mn_anchor: None,
            }
        }
        Expr::ApplyType { base, params } => TypeRef::Parameterized {
            base: Box::new(expr_ref_to_typeref(base)),
            params: params.clone(),
        },
        _ => TypeRef::Any,
    }
}

fn lift_inline_closure(
    abc: &AbcFileSnapshot,
    child_midx: u32,
    outer_ctx: &LiftClassContext,
) -> ClosureExpr {
    let Some(m) = abc.methods.get(child_midx as usize) else {
        return ClosureExpr {
            name: None,
            params: Vec::new(),
            rest_param: None,
            return_type: TypeRef::Any,
            body: Vec::new(),
            span: Default::default(),
        };
    };

    let (params, rest_param) = build_method_params(abc, m);
    let return_type = multiname_to_typeref(abc, m.return_type);
    let name = abc
        .cpool
        .get_string(m.name)
        .ok()
        .flatten()
        .filter(|s| !s.is_empty() && is_simple_closure_name(s))
        .cloned()
        .map(Ident::synthetic);

    if outer_ctx.visited_methods.contains(&child_midx) {
        return ClosureExpr {
            name,
            params,
            rest_param,
            return_type,
            body: Vec::new(),
            span: Default::default(),
        };
    }

    let mut closure_ctx = outer_ctx.clone();
    closure_ctx.is_ctor = false;
    closure_ctx.is_script_init = false;
    closure_ctx.visited_methods.insert(child_midx);

    let body_stmts = if let Some((_, slot)) = abc.body_for_method(child_midx) {
        crate::lift::lift_method_body_stmts(abc, child_midx, m, slot, &closure_ctx)
    } else {
        Vec::new()
    };

    ClosureExpr {
        name,
        params,
        rest_param,
        return_type,
        body: body_stmts,
        span: Default::default(),
    }
}

fn is_simple_closure_name(s: &AbcString) -> bool {
    let st = s.as_str();
    !st.contains('/') && !st.contains(':') && !st.contains('.') && !st.contains('$')
}

/// Builds formal `ParamDecl` list (handling trailing `MethodInfo.options` alignment) and optional `...rest`.
pub fn build_method_params(
    abc: &AbcFileSnapshot,
    m: &MethodInfo,
) -> (Vec<ParamDecl>, Option<Ident>) {
    let pcount = m.param_types.len();
    let opt_count = m.options.as_ref().map_or(0, Vec::len);
    let opt_start = pcount.saturating_sub(opt_count);

    let mut used = FxHashSet::default();
    let mut params = Vec::with_capacity(pcount);
    for (i, &pt) in m.param_types.iter().enumerate() {
        let raw_name = m
            .param_names
            .as_ref()
            .and_then(|ns| ns.get(i))
            .and_then(|&idx| abc.cpool.get_string(idx).ok().flatten())
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| AbcString::from_utf8(&format!("param{}", i + 1)));
        let unique = dedup_local_name(raw_name, &mut used);
        let default_val = if i >= opt_start {
            m.options
                .as_ref()
                .and_then(|opts| opts.get(i - opt_start))
                .map(|od: &OptionDetail| pool_const_to_literal(abc, od.val, od.kind))
        } else {
            None
        };
        params.push(ParamDecl {
            name: Ident::synthetic(unique),
            ty: multiname_to_typeref(abc, pt),
            default_val,
            span: Default::default(),
        });
    }

    let rest_param = if m.flags.contains(MethodFlags::NEED_REST) {
        Some(Ident::synthetic(dedup_local_name(
            AbcString::from_utf8("rest"),
            &mut used,
        )))
    } else {
        None
    };

    (params, rest_param)
}

fn dedup_local_name(base: AbcString, used: &mut FxHashSet<AbcString>) -> AbcString {
    if used.insert(base.clone()) {
        return base;
    }
    for n in 2..10_000 {
        let cand = AbcString::from_utf8(&format!("{}_{n}", base.as_str()));
        if used.insert(cand.clone()) {
            return cand;
        }
    }
    base
}

fn dedup_local_name_against_ctx(
    base: AbcString,
    used: &mut FxHashSet<AbcString>,
    ctx: &LiftClassContext,
) -> AbcString {
    if !ctx.instance_member_names.contains(&base)
        && !ctx.class_member_names.contains(&base)
        && used.insert(base.clone())
    {
        return base;
    }
    for n in 2..10_000 {
        let cand = AbcString::from_utf8(&format!("{}_{n}", base.as_str()));
        if !ctx.instance_member_names.contains(&cand)
            && !ctx.class_member_names.contains(&cand)
            && used.insert(cand.clone())
        {
            return cand;
        }
    }
    base
}

fn trait_local_name(abc: &AbcFileSnapshot, mn_idx: u32) -> Option<AbcString> {
    let mn = abc.cpool.get_multiname(mn_idx).ok().flatten()?;
    let name_idx = match mn {
        MultinameInfo::QName { name, .. }
        | MultinameInfo::QNameA { name, .. }
        | MultinameInfo::Multiname { name, .. }
        | MultinameInfo::MultinameA { name, .. }
        | MultinameInfo::RTQName { name }
        | MultinameInfo::RTQNameA { name } => *name,
        _ => return None,
    };
    abc.cpool.get_string(name_idx).ok().flatten().cloned()
}

// ============================================================================
// Cross-Block Folding: ASC Two-Stage `switch`, `&&` / `||`, `?:`, & Stack Phis
// ============================================================================

/// Recognizes Adobe ASC's two-stage `switch` dispatch:
/// `subj_block -> [case_cmp_i: if (val === subj) goto idx_block_k] -> default_idx_block -> switch_op_block(lookupswitch)`
/// where each `idx_block_k` pushes integer `k` onto stack and jumps to `switch_op_block`.
fn fold_two_stage_switches(blocks: &mut [LiftedBlock], cfg: &Avm2Cfg, analysis: &CfgAnalysis) {
    let n = blocks.len();
    for sw_idx in 0..n {
        if blocks[sw_idx].folded_away || analysis.is_isolated(BasicBlockId(sw_idx as u32)) {
            continue;
        }
        let (default_t, case_ts) = match &blocks[sw_idx].terminator {
            LiftedTerminator::LookupSwitch {
                default_target: Some(dt),
                case_targets,
                ..
            } if blocks[sw_idx].entry_stack_len == 1 => {
                let Some(ts) = case_targets.iter().copied().collect::<Option<Vec<_>>>() else {
                    continue;
                };
                (*dt, ts)
            }
            _ => continue,
        };

        // Check every predecessor of `sw_idx`: each must be a tiny pure index-push block pushing `Int(k)`
        let sw_bid = BasicBlockId(sw_idx as u32);
        let preds = &analysis.normal_preds[sw_idx];
        if preds.is_empty() {
            continue;
        }
        let mut idx_blocks: FxHashMap<BasicBlockId, i32> = FxHashMap::default();
        let mut all_idx_pushes = true;
        for &p in preds {
            let pidx = p.0 as usize;
            let pb = &blocks[pidx];
            if !pb.stmts.is_empty()
                || pb.exit_stack.len() != 1
                || pb.entry_stack_len != 0
                || analysis.normal_preds[pidx].len() != 1
                || analysis.catch_targets.contains(&p)
                || cfg.blocks[pidx].active_exceptions != cfg.blocks[sw_idx].active_exceptions
            {
                all_idx_pushes = false;
                break;
            }
            if let Expr::Int(k) = pb.exit_stack[0] {
                idx_blocks.insert(p, k);
            } else {
                all_idx_pushes = false;
                break;
            }
        }
        if !all_idx_pushes {
            continue;
        }

        // Walk backward from the `idx_blocks` to find the comparison chain sharing the same switch subject!
        let mut chain_preds: FxHashSet<BasicBlockId> = FxHashSet::default();
        for &ib in idx_blocks.keys() {
            for &cp in &analysis.normal_preds[ib.0 as usize] {
                chain_preds.insert(cp);
            }
        }
        // Find the earliest RPO block in the comparison chain
        let Some(&head_bid) = chain_preds
            .iter()
            .min_by_key(|b| analysis.rpo_idx[b.0 as usize])
        else {
            continue;
        };

        // Walk forward from `head_bid` collecting `(case_expr, case_idx)` pairs
        let mut cur = head_bid;
        let mut subj_expr: Option<Expr> = None;
        let mut cases_by_target: Vec<(Vec<Expr>, BasicBlockId)> = Vec::new();
        let mut chain_blocks: Vec<BasicBlockId> = Vec::new();
        let mut valid_chain = true;
        let mut guard = 0usize;

        while guard < n {
            guard += 1;
            if idx_blocks.contains_key(&cur) {
                break;
            }
            let cidx = cur.0 as usize;
            if !chain_blocks.is_empty()
                && (analysis.normal_preds[cidx].len() != 1
                    || !blocks[cidx].stmts.is_empty()
                    || analysis.catch_targets.contains(&cur)
                    || cfg.blocks[cidx].active_exceptions
                        != cfg.blocks[head_bid.0 as usize].active_exceptions)
            {
                valid_chain = false;
                break;
            }
            let b = &blocks[cidx];
            let route_k = |k: i32| -> BasicBlockId {
                if k >= 0 {
                    case_ts.get(k as usize).copied().unwrap_or(default_t)
                } else {
                    default_t
                }
            };
            match &b.terminator {
                LiftedTerminator::CondBranch {
                    cond,
                    taken: Some(t),
                    fallthrough: Some(f),
                } if idx_blocks.contains_key(t) => {
                    // Expect `val === subj` or `subj === val`
                    let Some((val_e, s_e)) = extract_strict_eq(&cond.taken_cond) else {
                        valid_chain = false;
                        break;
                    };
                    if let Some(ref existing_subj) = subj_expr {
                        if *existing_subj != s_e {
                            if *existing_subj == val_e {
                                // Swapped operands: use other side
                                let target = route_k(idx_blocks[t]);
                                push_case_val(&mut cases_by_target, target, s_e);
                            } else {
                                valid_chain = false;
                                break;
                            }
                        } else {
                            let target = route_k(idx_blocks[t]);
                            push_case_val(&mut cases_by_target, target, val_e);
                        }
                    } else {
                        subj_expr = Some(s_e);
                        let target = route_k(idx_blocks[t]);
                        push_case_val(&mut cases_by_target, target, val_e);
                    }
                    chain_blocks.push(cur);
                    cur = *f;
                }
                LiftedTerminator::Jump(Some(t)) if idx_blocks.contains_key(t) => {
                    chain_blocks.push(cur);
                    break;
                }
                _ => {
                    valid_chain = false;
                    break;
                }
            }
        }

        if !valid_chain || cases_by_target.is_empty() {
            continue;
        }
        let Some(mut subject) = subj_expr else {
            continue;
        };

        // If `head_bid`'s last statement assigned `subject = <orig_expr>`, inline `<orig_expr>` cleanly
        if let Expr::Local(ref subj_id) = subject {
            if let Some(Stmt::Expr(Expr::Assign {
                op: AssignOp::Assign,
                target,
                value,
            })) = blocks[head_bid.0 as usize].stmts.last()
            {
                if matches!(target.as_ref(), Expr::Local(id) if id.raw == subj_id.raw) {
                    subject = (**value).clone();
                    blocks[head_bid.0 as usize].stmts.pop();
                }
            }
        }

        // Collapse comparison chain + index blocks + `sw_bid` directly into `head_bid`!
        let _ = sw_bid;
        blocks[head_bid.0 as usize].terminator = LiftedTerminator::LookupSwitch {
            expr: subject,
            default_target: Some(default_t),
            case_targets: case_ts.into_iter().map(Some).collect(),
            two_stage_cases: Some(cases_by_target),
            two_stage_default: Some(default_t),
        };
        blocks[head_bid.0 as usize].exit_stack.clear();
        blocks[head_bid.0 as usize].exit_stack_len = 0;

        for &cb in chain_blocks.iter().skip(1) {
            blocks[cb.0 as usize].folded_away = true;
        }
        for &ib in idx_blocks.keys() {
            blocks[ib.0 as usize].folded_away = true;
        }
        blocks[sw_idx].folded_away = true;
    }
}

fn extract_strict_eq(e: &Expr) -> Option<(Expr, Expr)> {
    if let Expr::Binary {
        op: BinaryOp::StrictEq,
        lhs,
        rhs,
    } = e
    {
        // ASC conventionally pushes `<case_val>`, then `getlocal <subj>`, then `ifstricteq`
        Some(((**lhs).clone(), (**rhs).clone()))
    } else {
        None
    }
}

fn push_case_val(cases: &mut Vec<(Vec<Expr>, BasicBlockId)>, target: BasicBlockId, val: Expr) {
    if let Some((vals, _)) = cases.iter_mut().find(|(_, t)| *t == target) {
        vals.push(val);
    } else {
        cases.push((vec![val], target));
    }
}

/// Folds cross-block short-circuit `&&` / `||` and ternary `?:` expressions when joining
/// onto a non-empty operand stack (`entry_stack_len >= 1`).
fn can_absorb_cross_block(
    parent_idx: usize,
    child_idx: usize,
    cfg: &Avm2Cfg,
    body: &MethodBodySlot,
    analysis: &CfgAnalysis,
) -> bool {
    let child_bid = BasicBlockId(child_idx as u32);
    if cfg.blocks[parent_idx].active_exceptions != cfg.blocks[child_idx].active_exceptions {
        return false;
    }
    if analysis.catch_targets.contains(&child_bid) || analysis.natural_loops.contains_key(&child_bid) {
        return false;
    }
    let child_start = cfg.blocks[child_idx].start_offset;
    if body.exceptions.iter().any(|e| e.from == child_start) {
        return false;
    }
    true
}

fn fold_cross_block_expressions(
    blocks: &mut [LiftedBlock],
    cfg: &Avm2Cfg,
    body: &MethodBodySlot,
    analysis: &CfgAnalysis,
) {
    let n = blocks.len();
    for _pass in 0..8 {
        let mut changed = false;
        for bidx in 0..n {
            if blocks[bidx].folded_away || analysis.is_isolated(BasicBlockId(bidx as u32)) {
                continue;
            }
            let (cond, taken, fallthrough) = match &blocks[bidx].terminator {
                LiftedTerminator::CondBranch {
                    cond,
                    taken: Some(t),
                    fallthrough: Some(f),
                } => (cond.clone(), *t, *f),
                _ => continue,
            };

            // Pattern 1: Short-circuit `&&` / `||` triangle:
            // `bidx` ends with `dup; iffalse/iftrue join` (so `exit_stack.len() == k >= 1`),
            // `fallthrough` has single pred `bidx`, `stmts.is_empty()`, jumps/falls to `taken` (`join`)
            // with `exit_stack.len() == k`!
            let f_idx = fallthrough.0 as usize;
            let t_idx = taken.0 as usize;
            if blocks[bidx].exit_stack_len >= 1
                && !blocks[f_idx].folded_away
                && !analysis.is_isolated(fallthrough)
                && !analysis.is_isolated(taken)
                && can_absorb_cross_block(bidx, f_idx, cfg, body, analysis)
                && can_absorb_cross_block(bidx, t_idx, cfg, body, analysis)
                && analysis.normal_preds[f_idx].len() == 1
                && blocks[f_idx].stmts.is_empty()
                && blocks[f_idx].exit_stack_len == blocks[bidx].exit_stack_len
            {
                let f_target = match &blocks[f_idx].terminator {
                    LiftedTerminator::Fallthrough(Some(x)) | LiftedTerminator::Jump(Some(x)) => {
                        Some(*x)
                    }
                    _ => None,
                };
                if f_target == Some(taken) && analysis.normal_preds[t_idx].len() == 2 {
                    let top_slot = blocks[bidx].exit_stack_len - 1;
                    let lhs = blocks[bidx].exit_stack[top_slot].clone();
                    let rhs = blocks[f_idx].exit_stack[top_slot].clone();
                    // Determine whether `taken` was `iffalse` (`&&`) or `iftrue` (`||`)
                    let is_or = cond.taken_cond == lhs;
                    let combined = Expr::Binary {
                        op: if is_or {
                            BinaryOp::LogicalOr
                        } else {
                            BinaryOp::LogicalAnd
                        },
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                    // Substitute `Phi(taken, top_slot)` -> `combined` and any lower slots `0..top_slot` -> `bidx.exit_stack[s]`
                    let mut subs: Vec<(AbcString, Expr)> = Vec::new();
                    for (s, exit_expr) in blocks[bidx].exit_stack.iter().enumerate().take(top_slot) {
                        subs.push((
                            AbcString::from_utf8(&format!("__stk_{}_{}", taken.0, s)),
                            exit_expr.clone(),
                        ));
                    }
                    subs.push((
                        AbcString::from_utf8(&format!("__stk_{}_{}", taken.0, top_slot)),
                        combined,
                    ));
                    substitute_in_block(&mut blocks[t_idx], &subs);
                    // Merge `taken` directly into `bidx`
                    let t_block = blocks[t_idx].clone();
                    blocks[bidx].stmts.extend(t_block.stmts);
                    blocks[bidx].terminator = t_block.terminator;
                    blocks[bidx].exit_stack = t_block.exit_stack;
                    blocks[bidx].exit_stack_len = t_block.exit_stack_len;
                    blocks[f_idx].folded_away = true;
                    blocks[t_idx].folded_away = true;
                    changed = true;
                    continue;
                }
            }

            // Pattern 2: Ternary `cond ? then_expr : else_expr` diamond:
            // Both `fallthrough` (`then`) and `taken` (`else`) have single pred `bidx`, empty `stmts`,
            // same single successor `join` with `exit_stack_len == k >= 1`!
            if !blocks[f_idx].folded_away
                && !blocks[t_idx].folded_away
                && !analysis.is_isolated(fallthrough)
                && !analysis.is_isolated(taken)
                && can_absorb_cross_block(bidx, f_idx, cfg, body, analysis)
                && can_absorb_cross_block(bidx, t_idx, cfg, body, analysis)
                && analysis.normal_preds[f_idx].len() == 1
                && analysis.normal_preds[t_idx].len() == 1
                && blocks[f_idx].stmts.is_empty()
                && blocks[t_idx].stmts.is_empty()
                && blocks[f_idx].exit_stack_len >= 1
                && blocks[f_idx].exit_stack_len == blocks[t_idx].exit_stack_len
            {
                let f_next = match &blocks[f_idx].terminator {
                    LiftedTerminator::Fallthrough(Some(x)) | LiftedTerminator::Jump(Some(x)) => {
                        Some(*x)
                    }
                    _ => None,
                };
                let t_next = match &blocks[t_idx].terminator {
                    LiftedTerminator::Fallthrough(Some(x)) | LiftedTerminator::Jump(Some(x)) => {
                        Some(*x)
                    }
                    _ => None,
                };
                if let (Some(j1), Some(j2)) = (f_next, t_next) {
                    let j_idx = j1.0 as usize;
                    if j1 == j2
                        && !analysis.is_isolated(j1)
                        && can_absorb_cross_block(bidx, j_idx, cfg, body, analysis)
                        && analysis.normal_preds[j_idx].len() == 2
                    {
                        let top_slot = blocks[f_idx].exit_stack_len - 1;
                        let then_expr = blocks[f_idx].exit_stack[top_slot].clone();
                        let else_expr = blocks[t_idx].exit_stack[top_slot].clone();
                        let ternary = Expr::Ternary {
                            cond: Box::new(cond.fallthrough_cond),
                            then_expr: Box::new(then_expr),
                            else_expr: Box::new(else_expr),
                        };
                        let mut subs: Vec<(AbcString, Expr)> = Vec::new();
                        for s in 0..top_slot {
                            subs.push((
                                AbcString::from_utf8(&format!("__stk_{}_{}", j1.0, s)),
                                blocks[bidx]
                                    .exit_stack
                                    .get(s)
                                    .cloned()
                                    .unwrap_or_else(|| blocks[f_idx].exit_stack[s].clone()),
                            ));
                        }
                        subs.push((
                            AbcString::from_utf8(&format!("__stk_{}_{}", j1.0, top_slot)),
                            ternary,
                        ));
                        substitute_in_block(&mut blocks[j_idx], &subs);
                        let j_block = blocks[j_idx].clone();
                        blocks[bidx].stmts.extend(j_block.stmts);
                        blocks[bidx].terminator = j_block.terminator;
                        blocks[bidx].exit_stack = j_block.exit_stack;
                        blocks[bidx].exit_stack_len = j_block.exit_stack_len;
                        blocks[f_idx].folded_away = true;
                        blocks[t_idx].folded_away = true;
                        blocks[j_idx].folded_away = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// For any remaining non-folded, non-catch block `B` with `entry_stack_len > 0`, materializes
/// synthetic locals `__stk_<B>_<i>` and emits assignments at the end of every normal predecessor.
fn materialize_remaining_stack_phis(
    blocks: &mut [LiftedBlock],
    analysis: &CfgAnalysis,
    synthetic_locals: &mut Vec<(Ident, TypeRef)>,
) {
    let mut phi_targets: FxHashMap<BasicBlockId, usize> = FxHashMap::default();
    for (bidx, blk) in blocks.iter().enumerate() {
        let bid = BasicBlockId(bidx as u32);
        if blk.folded_away
            || analysis.is_isolated(bid)
            || analysis.catch_targets.contains(&bid)
        {
            continue;
        }
        if blk.entry_stack_len > 0 {
            let k = blk.entry_stack_len;
            phi_targets.insert(bid, k);
            for slot in 0..k {
                synthetic_locals.push((
                    Ident::synthetic(format!("__stk_{}_{}", bid.0, slot)),
                    TypeRef::Any,
                ));
            }
        }
    }
    if phi_targets.is_empty() {
        return;
    }

    for (bidx, blk) in blocks.iter_mut().enumerate() {
        if blk.folded_away || analysis.is_isolated(BasicBlockId(bidx as u32)) {
            continue;
        }
        if blk.exit_stack.is_empty() {
            continue;
        }
        let succs = lifted_succs(&blk.terminator);
        let mut target_phi: Option<(BasicBlockId, usize)> = None;
        for s in succs {
            if let Some(&k) = phi_targets.get(&s) {
                target_phi = Some((s, k));
                break;
            }
        }
        if let Some((tbid, k)) = target_phi {
            let out_vals = std::mem::take(&mut blk.exit_stack);
            for (slot, val) in out_vals.into_iter().take(k).enumerate() {
                let target_name = Ident::synthetic(format!("__stk_{}_{}", tbid.0, slot));
                if !matches!(&val, Expr::Local(id) if id.raw == target_name.raw) {
                    blk.stmts.push(Stmt::Expr(Expr::Assign {
                        op: AssignOp::Assign,
                        target: Box::new(Expr::Local(target_name)),
                        value: Box::new(val),
                    }));
                }
            }
            blk.exit_stack_len = 0;
        }
    }
}

fn lifted_succs(term: &LiftedTerminator) -> Vec<BasicBlockId> {
    let mut out = Vec::new();
    match term {
        LiftedTerminator::Fallthrough(Some(b)) | LiftedTerminator::Jump(Some(b)) => out.push(*b),
        LiftedTerminator::CondBranch {
            taken, fallthrough, ..
        } => {
            if let Some(f) = fallthrough {
                out.push(*f);
            }
            if let Some(t) = taken {
                out.push(*t);
            }
        }
        LiftedTerminator::LookupSwitch {
            default_target,
            case_targets,
            ..
        } => {
            for ct in case_targets.iter().flatten() {
                out.push(*ct);
            }
            if let Some(dt) = default_target {
                out.push(*dt);
            }
        }
        _ => {}
    }
    out
}

fn substitute_in_block(blk: &mut LiftedBlock, subs: &[(AbcString, Expr)]) {
    for st in &mut blk.stmts {
        substitute_in_stmt(st, subs);
    }
    for e in &mut blk.exit_stack {
        substitute_in_expr(e, subs);
    }
    match &mut blk.terminator {
        LiftedTerminator::CondBranch { cond, .. } => {
            substitute_in_expr(&mut cond.taken_cond, subs);
            substitute_in_expr(&mut cond.fallthrough_cond, subs);
        }
        LiftedTerminator::LookupSwitch { expr, .. }
        | LiftedTerminator::ReturnValue(expr)
        | LiftedTerminator::Throw(expr) => {
            substitute_in_expr(expr, subs);
        }
        _ => {}
    }
}

fn substitute_in_stmt(st: &mut Stmt, subs: &[(AbcString, Expr)]) {
    match st {
        Stmt::Expr(e) | Stmt::Throw(e) | Stmt::DefaultXmlNamespace(e) => {
            substitute_in_expr(e, subs);
        }
        Stmt::Return(Some(e)) => substitute_in_expr(e, subs),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(init) = &mut d.init {
                    substitute_in_expr(init, subs);
                }
            }
        }
        Stmt::Block(ss) => {
            for s in ss {
                substitute_in_stmt(s, subs);
            }
        }
        _ => {}
    }
}

fn substitute_in_expr(root: &mut Expr, subs: &[(AbcString, Expr)]) {
    let mut stack: Vec<&mut Expr> = vec![root];
    while let Some(e) = stack.pop() {
        if let Expr::Local(id) = e {
            if let Some((_, rep)) = subs.iter().find(|(k, _)| *k == id.raw) {
                *e = rep.clone();
                continue;
            }
        }
        match e {
            Expr::ArrayLit(es)
            | Expr::SuperCall(es)
            | Expr::Comma(es)
            | Expr::VectorLit { elems: es, .. } => {
                stack.extend(es.iter_mut());
            }
            Expr::ObjectLit(pairs) => {
                for (k, v) in pairs {
                    if let ObjectKey::Computed(ke) = k {
                        stack.push(ke);
                    }
                    stack.push(v);
                }
            }
            Expr::Member { .. } => {
                // If substituting a Phi slot replaced `object` with `__avm2_findpropstrict(X)`
                // matching `prop == X`, collapse immediately into clean `X`!
                let collapsed = if let Expr::Member { object, prop } = e {
                    if let Expr::Local(id) = object.as_ref() {
                        subs.iter()
                            .find(|(k, _)| *k == id.raw)
                            .filter(|(_, rep)| {
                                matches!(
                                    rep,
                                    Expr::Intrinsic {
                                        kind: IntrinsicKind::FindPropStrict
                                            | IntrinsicKind::FindProperty,
                                        ..
                                    }
                                )
                            })
                            .map(|(_, rep)| {
                                let mut prop_owned = std::mem::replace(prop, PropName::simple(""));
                                substitute_in_prop(&mut prop_owned, subs);
                                collapse_findprop_member(rep.clone(), prop_owned)
                            })
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(new_expr) = collapsed {
                    *e = new_expr;
                    continue;
                }
                if let Expr::Member { object, prop } = e {
                    stack.push(object);
                    push_prop_exprs_mut(prop, &mut stack);
                }
            }
            Expr::Descendants { object, prop } => {
                stack.push(object);
                push_prop_exprs_mut(prop, &mut stack);
            }
            Expr::Lexical(prop) | Expr::SuperMember(prop) => {
                push_prop_exprs_mut(prop, &mut stack);
            }
            Expr::Call { callee, args } | Expr::New { callee, args } => {
                stack.push(callee);
                stack.extend(args.iter_mut());
            }
            Expr::SuperMethodCall { prop, args } => {
                push_prop_exprs_mut(prop, &mut stack);
                stack.extend(args.iter_mut());
            }
            Expr::ApplyType { base, .. }
            | Expr::Unary { expr: base, .. }
            | Expr::Delete(base)
            | Expr::IsType { expr: base, .. }
            | Expr::AsType { expr: base, .. }
            | Expr::Coerce { expr: base, .. } => stack.push(base),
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
            Expr::Intrinsic { args, .. } => stack.extend(args.iter_mut()),
            _ => {}
        }
    }
}

fn push_prop_exprs_mut<'a>(p: &'a mut PropName, stack: &mut Vec<&'a mut Expr>) {
    match p {
        PropName::Ident {
            ns: PropQualifier::Rtqname(ne),
            ..
        } => stack.push(ne),
        PropName::Computed { ns, expr, .. } => {
            if let PropQualifier::Rtqname(ne) = ns {
                stack.push(ne);
            }
            stack.push(expr);
        }
        _ => {}
    }
}

fn substitute_in_prop(p: &mut PropName, subs: &[(AbcString, Expr)]) {
    match p {
        PropName::Ident {
            ns: PropQualifier::Rtqname(ne),
            ..
        } => substitute_in_expr(ne, subs),
        PropName::Computed { ns, expr, .. } => {
            if let PropQualifier::Rtqname(ne) = ns {
                substitute_in_expr(ne, subs);
            }
            substitute_in_expr(expr, subs);
        }
        _ => {}
    }
}

fn ctx_has_own_member(_abc: &AbcFileSnapshot, ctx: &LiftClassContext, target: &AbcString) -> bool {
    ctx.instance_member_names.contains(target)
        || ctx.class_member_names.contains(target)
        || ctx.script_member_names.contains(target)
}

fn lift_expr_as_static_typeref(
    abc: &AbcFileSnapshot,
    e: &Expr,
    ctx: &LiftClassContext,
) -> Option<TypeRef> {
    match e {
        Expr::ApplyType { base, params } => Some(TypeRef::Parameterized {
            base: Box::new(lift_expr_as_static_typeref(abc, base, ctx)?),
            params: params.clone(),
        }),
        Expr::Lexical(PropName::Ident {
            ns: PropQualifier::None,
            is_attr: false,
            name,
        }) if !ctx_has_own_member(abc, ctx, &name.raw) => Some(TypeRef::Named {
            parts: vec![name.clone()],
            ns_anchor: None,
            mn_anchor: None,
        }),
        Expr::Lexical(PropName::Ident {
            ns: PropQualifier::NsId(id),
            is_attr: false,
            name,
        }) => Some(TypeRef::Named {
            parts: vec![name.clone()],
            ns_anchor: Some(*id),
            mn_anchor: None,
        }),
        Expr::Lexical(PropName::Ident {
            ns: PropQualifier::MnId(id),
            is_attr: false,
            name,
        }) => Some(TypeRef::Named {
            parts: vec![name.clone()],
            ns_anchor: None,
            mn_anchor: Some(*id),
        }),
        Expr::Member { .. } => {
            let mut parts = Vec::new();
            let mut cur = e;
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
                        parts.push(name.clone());
                        cur = object;
                    }
                    Expr::Lexical(PropName::Ident {
                        ns: PropQualifier::None,
                        is_attr: false,
                        name,
                    }) if !ctx_has_own_member(abc, ctx, &name.raw) => {
                        parts.push(name.clone());
                        break;
                    }
                    _ => return None,
                }
            }
            parts.reverse();
            Some(TypeRef::Named {
                parts,
                ns_anchor: None,
                mn_anchor: None,
            })
        }
        _ => None,
    }
}
