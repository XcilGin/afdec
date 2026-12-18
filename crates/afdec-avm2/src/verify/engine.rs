//! Fixed-point abstract interpretation engine for `avmplus`-aligned AVM2 static verification.
//!
//! Enforces all invariants from `docs/spec/03-dual-vm-ir-dialect-and-verifier.md` §1.3:
//! - Strict operand stack & scope stack depth equality at CFG join points (`AVM2_STACK_MISMATCH`,
//!   `AVM2_CATCH_SCOPE_UNBALANCED`, `AVM2_SCOPE_MISMATCH`);
//! - `ExceptionInfo.target` iron law: `operand_stack = [resolve(exc_type)]`, `scope_stack = []`,
//!   `locals = LUB` across all reachable potentially-throwing instructions in `[from, to)`;
//! - Uninitialized local register read rejection (`AVM2_UNINIT_LOCAL`) & `getlocal_0` checks (`AVM2_INVALID_THIS`);
//! - Exact minimal legal `max_stack`, `local_count`, `init_scope_depth`, `max_scope_depth` derivation;
//! - Rich causal diagnostics (`causal_context` predecessor A/B snapshots + actionable `fix_hint`).

use crate::cfg::{build_cfg, Avm2Cfg, BasicBlockId, BranchEdgeTarget, Terminator};
use crate::index::{AbcSemanticIndex, MethodOwnerKind};
use crate::op::{decode_instructions, Avm2Op};
use crate::pool::MultinameInfo;
use crate::types::{AbcFileSnapshot, MethodBodySlot, MethodFlags, MethodInfo, TraitData, TraitInfo};
use crate::verify::hierarchy::{
    ClassHierarchyProvider, ResolvedClassId, ScopeEntry, VerifierFrameState, VerifierType,
};
use afdec_core::{AfdecUri, Diagnostic, JsonMap, JsonValue};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Generous safety bound per basic block against pathological non-convergence.
const MAX_BLOCK_VISITS: u32 = 10_000;

/// Minimal legal `MethodBodyInfo` header limits derived by the static dataflow verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputedBodyLimits {
    pub max_stack: u32,
    pub local_count: u32,
    pub init_scope_depth: u32,
    pub max_scope_depth: u32,
}

impl ComputedBodyLimits {
    /// Applies the derived minimal legal limits to `body` and marks it dirty.
    pub fn apply_to(&self, body: &mut MethodBodySlot) {
        body.max_stack = self.max_stack;
        body.local_count = self.local_count;
        body.init_scope_depth = self.init_scope_depth;
        body.max_scope_depth = self.max_scope_depth;
        body.dirty = true;
    }
}

/// Verification header-limit checking mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LimitMode {
    /// Enforces existing `body.max_stack`, `body.local_count`, and `body.max_scope_depth`.
    Strict,
    /// Computes minimal legal limits without rejecting undersized header fields (`autofill` mode).
    Autofill,
}

/// Ownership context of an ABC method, determining `local[0]` (`this`) type and canonical URI.
#[derive(Debug, Clone)]
pub(crate) enum MethodOwner {
    InstanceCtor(ResolvedClassId),
    InstanceMember(ResolvedClassId),
    ClassStatic(ResolvedClassId),
    Script,
    Closure,
}

impl MethodOwner {
    fn from_semantic_index(sem: &AbcSemanticIndex, method_idx: u32) -> Self {
        match sem.method_owner(method_idx) {
            MethodOwnerKind::InstanceCtor { class_idx } => {
                Self::InstanceCtor(sem.structure.class_layouts[*class_idx].class_id.clone())
            }
            MethodOwnerKind::InstanceTrait { class_idx, .. } => {
                Self::InstanceMember(sem.structure.class_layouts[*class_idx].class_id.clone())
            }
            MethodOwnerKind::ClassCinit { class_idx }
            | MethodOwnerKind::ClassTrait { class_idx, .. } => {
                Self::ClassStatic(sem.structure.class_layouts[*class_idx].class_id.clone())
            }
            MethodOwnerKind::ScriptInit { .. } | MethodOwnerKind::ScriptTrait { .. } => {
                Self::Script
            }
            MethodOwnerKind::Standalone => Self::Closure,
        }
    }

    fn receiver_type(&self) -> VerifierType {
        match self {
            Self::InstanceCtor(id) | Self::InstanceMember(id) => {
                if id.is_object() {
                    VerifierType::Object
                } else {
                    VerifierType::Instance(id.clone())
                }
            }
            Self::ClassStatic(id) => VerifierType::Class(id.clone()),
            Self::Script => VerifierType::Object,
            Self::Closure => VerifierType::Any,
        }
    }
}

/// Zero-allocation lazy edge provenance descriptor (materialized into [`BlockProvenance`] strings
/// only on a block's first visit or when emitting a join-mismatch diagnostic).
#[derive(Debug, Clone, Copy)]
enum ProvenanceSpec {
    Catch {
        exc_idx: u32,
        bid: BasicBlockId,
        off: u32,
    },
    Fallthrough {
        bid: BasicBlockId,
        end_off: u32,
        from_catch: bool,
    },
    Jump {
        bid: BasicBlockId,
        last_off: u32,
        from_catch: bool,
    },
    CondTaken {
        bid: BasicBlockId,
        last_off: u32,
        from_catch: bool,
    },
    CondFallthrough {
        bid: BasicBlockId,
        last_off: u32,
        from_catch: bool,
    },
    SwitchDefault {
        bid: BasicBlockId,
        last_off: u32,
        from_catch: bool,
    },
    SwitchCase {
        bid: BasicBlockId,
        last_off: u32,
        case_idx: usize,
        from_catch: bool,
    },
}

impl ProvenanceSpec {
    fn materialize(self, state: &VerifierFrameState) -> BlockProvenance {
        match self {
            Self::Catch { exc_idx, bid, off } => BlockProvenance::from_state(
                format!("catch#{exc_idx}@block#{}@{off}", bid.0),
                true,
                state,
            ),
            Self::Fallthrough {
                bid,
                end_off,
                from_catch,
            } => BlockProvenance::from_state(format!("block#{}@{end_off}", bid.0), from_catch, state),
            Self::Jump {
                bid,
                last_off,
                from_catch,
            } => {
                BlockProvenance::from_state(format!("block#{}@{last_off}", bid.0), from_catch, state)
            }
            Self::CondTaken {
                bid,
                last_off,
                from_catch,
            } => BlockProvenance::from_state(
                format!("block#{}@{last_off}(taken)", bid.0),
                from_catch,
                state,
            ),
            Self::CondFallthrough {
                bid,
                last_off,
                from_catch,
            } => BlockProvenance::from_state(
                format!("block#{}@{last_off}(fallthrough)", bid.0),
                from_catch,
                state,
            ),
            Self::SwitchDefault {
                bid,
                last_off,
                from_catch,
            } => BlockProvenance::from_state(
                format!("block#{}@{last_off}(switch-default)", bid.0),
                from_catch,
                state,
            ),
            Self::SwitchCase {
                bid,
                last_off,
                case_idx,
                from_catch,
            } => BlockProvenance::from_state(
                format!("block#{}@{last_off}(switch-case#{case_idx})", bid.0),
                from_catch,
                state,
            ),
        }
    }
}

/// Snapshot of the predecessor path that first established a block's entry state (for causal diagnostics).
#[derive(Debug, Clone)]
struct BlockProvenance {
    source: String,
    from_catch: bool,
    operand_stack: Vec<String>,
    scope_stack: Vec<String>,
}

impl BlockProvenance {
    fn from_state(source: String, from_catch: bool, state: &VerifierFrameState) -> Self {
        Self {
            source,
            from_catch,
            operand_stack: state.operand_stack.iter().map(ToString::to_string).collect(),
            scope_stack: state.scope_stack.iter().map(ToString::to_string).collect(),
        }
    }

    fn to_json(&self) -> JsonValue {
        let mut map = JsonMap::new();
        map.insert("source".to_owned(), JsonValue::from(self.source.clone()));
        map.insert("from_catch".to_owned(), JsonValue::from(self.from_catch));
        map.insert(
            "operand_stack_depth".to_owned(),
            JsonValue::from(self.operand_stack.len() as u64),
        );
        map.insert(
            "operand_stack".to_owned(),
            JsonValue::Array(
                self.operand_stack
                    .iter()
                    .map(|s| JsonValue::from(s.clone()))
                    .collect(),
            ),
        );
        map.insert(
            "scope_stack_depth".to_owned(),
            JsonValue::from(self.scope_stack.len() as u64),
        );
        map.insert(
            "scope_stack".to_owned(),
            JsonValue::Array(
                self.scope_stack
                    .iter()
                    .map(|s| JsonValue::from(s.clone()))
                    .collect(),
            ),
        );
        JsonValue::Object(map)
    }
}

fn build_join_causal_context(
    join_block: BasicBlockId,
    join_offset: u32,
    pred_a: &BlockProvenance,
    pred_b: &BlockProvenance,
) -> JsonValue {
    let mut map = JsonMap::new();
    map.insert(
        "join_block".to_owned(),
        JsonValue::from(u64::from(join_block.0)),
    );
    map.insert(
        "join_bytecode_offset".to_owned(),
        JsonValue::from(u64::from(join_offset)),
    );
    map.insert("predecessor_a".to_owned(), pred_a.to_json());
    map.insert("predecessor_b".to_owned(), pred_b.to_json());
    JsonValue::Object(map)
}

#[derive(Debug, Clone, Copy)]
struct InstrCtx {
    bid: BasicBlockId,
    offset: u32,
    opcode: u8,
    from_catch: bool,
}

fn build_instr_causal_context(ctx: InstrCtx, state: &VerifierFrameState) -> JsonValue {
    let mut map = JsonMap::new();
    map.insert("block".to_owned(), JsonValue::from(u64::from(ctx.bid.0)));
    map.insert(
        "bytecode_offset".to_owned(),
        JsonValue::from(u64::from(ctx.offset)),
    );
    map.insert(
        "opcode".to_owned(),
        JsonValue::from(format!("{:#04x}", ctx.opcode)),
    );
    map.insert("from_catch".to_owned(), JsonValue::from(ctx.from_catch));
    map.insert(
        "operand_stack_depth".to_owned(),
        JsonValue::from(state.operand_stack.len() as u64),
    );
    map.insert(
        "operand_stack".to_owned(),
        JsonValue::Array(
            state
                .operand_stack
                .iter()
                .map(|t| JsonValue::from(t.to_string()))
                .collect(),
        ),
    );
    map.insert(
        "scope_stack_depth".to_owned(),
        JsonValue::from(state.scope_stack.len() as u64),
    );
    map.insert(
        "scope_stack".to_owned(),
        JsonValue::Array(
            state
                .scope_stack
                .iter()
                .map(|s| JsonValue::from(s.to_string()))
                .collect(),
        ),
    );
    JsonValue::Object(map)
}

/// Core method-body static verifier used by `verify_method_body`, `verify_abc`, and `verify_and_autofill_body`.
pub(crate) fn run_verifier(
    abc: &AbcFileSnapshot,
    body: &MethodBodySlot,
    hierarchy: &dyn ClassHierarchyProvider,
    sem: &AbcSemanticIndex,
    movie_alias: &str,
    mode: LimitMode,
    owner_override: Option<MethodOwner>,
) -> (Vec<Diagnostic>, Option<ComputedBodyLimits>) {
    let owner =
        owner_override.unwrap_or_else(|| MethodOwner::from_semantic_index(sem, body.method_idx));
    let uri = sem.method_uri(abc, body.method_idx, movie_alias);
    let mut diags = Vec::new();

    let Some(method) = abc.methods.get(body.method_idx as usize) else {
        diags.push(Diagnostic::error(
            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
            uri,
            format!(
                "MethodBody references out-of-bounds method_idx {} (methods.len() = {})",
                body.method_idx,
                abc.methods.len()
            ),
        ));
        return (diags, None);
    };

    // Flag & signature consistency checks
    if method.flags.contains(MethodFlags::NEED_ARGUMENTS)
        && method.flags.contains(MethodFlags::NEED_REST)
    {
        diags.push(
            Diagnostic::error(
                "AVM2_ILLEGAL_METHOD_FLAGS",
                uri.clone(),
                "MethodInfo cannot set both NEED_ARGUMENTS (0x01) and NEED_REST (0x04)",
            )
            .with_fix_hint("Clear either NEED_ARGUMENTS or NEED_REST on MethodInfo.flags."),
        );
    }
    if let Some(ref opts) = method.options {
        if opts.is_empty() || opts.len() > method.param_types.len() {
            diags.push(
                Diagnostic::error(
                    "AVM2_ILLEGAL_METHOD_FLAGS",
                    uri.clone(),
                    format!(
                        "MethodInfo optional defaults count ({}) must be in 1..=param_types.len() ({})",
                        opts.len(),
                        method.param_types.len()
                    ),
                )
                .with_fix_hint("Ensure optional defaults are non-empty and do not exceed formal parameter count."),
            );
        }
        for (oi, opt) in opts.iter().enumerate() {
            use crate::pool::ConstantKind;
            let (pool_name, pool_len) = match opt.kind {
                ConstantKind::Undefined
                | ConstantKind::True
                | ConstantKind::False
                | ConstantKind::Null
                | ConstantKind::Float => continue,
                ConstantKind::Int => ("int", abc.cpool.int_len()),
                ConstantKind::Uint => ("uint", abc.cpool.uint_len()),
                ConstantKind::Double => ("double", abc.cpool.double_len()),
                ConstantKind::Utf8 => ("string", abc.cpool.string_len()),
                ConstantKind::Namespace
                | ConstantKind::PackageNamespace
                | ConstantKind::PackageInternalNs
                | ConstantKind::ProtectedNamespace
                | ConstantKind::ExplicitNamespace
                | ConstantKind::StaticProtectedNs
                | ConstantKind::PrivateNs => ("namespace", abc.cpool.namespace_len()),
            };
            if opt.val == 0 || opt.val > pool_len {
                diags.push(
                    Diagnostic::error(
                        "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                        uri.clone(),
                        format!(
                            "MethodInfo.options[{oi}] references out-of-bounds {pool_name} pool index {} (valid 1..={pool_len})",
                            opt.val
                        ),
                    )
                    .with_fix_hint("OptionDetail pool indices for Int/Uint/Double/Utf8/Namespace must be 1-based and within constant pool bounds."),
                );
            }
        }
    }
    validate_signature_type_multiname(abc, method.return_type, "MethodInfo.return_type", &uri, &mut diags);
    for (pi, &pt) in method.param_types.iter().enumerate() {
        validate_signature_type_multiname(
            abc,
            pt,
            &format!("MethodInfo.param_types[{pi}]"),
            &uri,
            &mut diags,
        );
    }
    for (ei, exc) in body.exceptions.iter().enumerate() {
        validate_signature_type_multiname(
            abc,
            exc.exc_type,
            &format!("ExceptionInfo[{ei}].exc_type"),
            &uri,
            &mut diags,
        );
        validate_signature_type_multiname(
            abc,
            exc.var_name,
            &format!("ExceptionInfo[{ei}].var_name"),
            &uri,
            &mut diags,
        );
    }

    if mode == LimitMode::Strict && body.max_scope_depth < body.init_scope_depth {
        diags.push(
            Diagnostic::error(
                "AVM2_SCOPE_OVERFLOW",
                uri.clone(),
                format!(
                    "MethodBody max_scope_depth ({}) < init_scope_depth ({})",
                    body.max_scope_depth, body.init_scope_depth
                ),
            )
            .with_fix_hint("Set max_scope_depth >= init_scope_depth + max local scope depth."),
        );
    }

    let raw_code = body.code_bytes(&abc.backing_bytes);
    let instrs = match decode_instructions(raw_code) {
        Ok(i) => i,
        Err(err) => {
            diags.push(
                Diagnostic::error(
                    "AVM2_DECODE_ERROR",
                    uri,
                    format!("failed to decode method bytecode: {err}"),
                )
                .with_bytecode_offset(0),
            );
            return (diags, None);
        }
    };

    let cfg = build_cfg(instrs, raw_code.len() as u32, &body.exceptions);

    // Validate exception handler boundaries
    for inv in &cfg.invalid_exceptions {
        diags.push(
            Diagnostic::error(
                "AVM2_INVALID_EXCEPTION_HANDLER",
                uri.clone(),
                inv.detail.clone(),
            )
            .with_fix_hint(
                "Ensure every ExceptionInfo has from <= to <= code_len, target < code_len, and exact instruction-boundary offsets.",
            ),
        );
    }

    if cfg.blocks.is_empty() {
        diags.push(
            Diagnostic::error(
                "AVM2_FALL_OFF_END",
                uri,
                "MethodBody contains zero bytecode instructions (missing returnvoid/returnvalue/throw)",
            )
            .with_bytecode_offset(0)
            .with_fix_hint("Emit at least a terminating `returnvoid` or `returnvalue` instruction."),
        );
        return (diags, None);
    }

    // Determine working register count and header limits
    let required_entry_locals = method.required_entry_locals();
    let working_local_count = match mode {
        LimitMode::Strict => {
            if body.local_count == 0 {
                diags.push(
                    Diagnostic::error(
                        "AVM2_INVALID_THIS",
                        uri.clone(),
                        format!(
                            "MethodBody local_count is 0; at least {required_entry_locals} local(s) required for `this` and parameters"
                        ),
                    )
                    .with_bytecode_offset(0)
                    .with_fix_hint(format!("Set local_count >= {required_entry_locals}.")),
                );
                return (diags, None);
            }
            if body.local_count < required_entry_locals {
                diags.push(
                    Diagnostic::error(
                        "AVM2_LOCAL_OUT_OF_BOUNDS",
                        uri.clone(),
                        format!(
                            "MethodBody local_count ({}) is smaller than required entry locals ({required_entry_locals})",
                            body.local_count
                        ),
                    )
                    .with_bytecode_offset(0)
                    .with_fix_hint(format!("Increase local_count to at least {required_entry_locals}.")),
                );
                return (diags, None);
            }
            body.local_count
        }
        LimitMode::Autofill => {
            let max_ref = scan_max_local_register(&cfg);
            required_entry_locals.max(max_ref.map_or(0, |r| r.saturating_add(1)))
        }
    };

    let max_stack_limit = match mode {
        LimitMode::Strict => body.max_stack,
        LimitMode::Autofill => u32::MAX,
    };
    let max_local_scope_limit = match mode {
        LimitMode::Strict => body.max_scope_depth.saturating_sub(body.init_scope_depth),
        LimitMode::Autofill => u32::MAX,
    };

    // Build initial entry frame state at Block 0
    let mut entry_locals = vec![VerifierType::Uninit; working_local_count as usize];
    entry_locals[0] = owner.receiver_type();
    for (i, &pt) in method.param_types.iter().enumerate() {
        entry_locals[1 + i] = sem.resolve_verifier_type(abc, pt);
    }
    if method.flags.has_arguments_or_rest() {
        entry_locals[1 + method.param_types.len()] =
            VerifierType::Instance(ResolvedClassId::array());
    }

    let entry_state = VerifierFrameState {
        operand_stack: Vec::new(),
        scope_stack: Vec::new(),
        locals: entry_locals,
        has_activation: false,
    };

    let num_blocks = cfg.blocks.len();
    let mut block_states: Vec<Option<VerifierFrameState>> = vec![None; num_blocks];
    let mut block_from_catch: Vec<bool> = vec![false; num_blocks];
    let mut block_provenance: Vec<Option<BlockProvenance>> = vec![None; num_blocks];
    let mut visit_counts: Vec<u32> = vec![0; num_blocks];
    let mut in_worklist: Vec<bool> = vec![false; num_blocks];
    let mut worklist: BinaryHeap<Reverse<BasicBlockId>> = BinaryHeap::new();

    block_states[0] = Some(entry_state.clone());
    block_from_catch[0] = false;
    block_provenance[0] = Some(BlockProvenance::from_state(
        "entry@0".to_owned(),
        false,
        &entry_state,
    ));
    in_worklist[0] = true;
    worklist.push(Reverse(BasicBlockId(0)));

    let activation_slots = resolve_activation_slots(abc, sem, &body.traits);
    let mut max_observed_stack: u32 = 0;
    let mut max_observed_local_scope: u32 = 0;
    let mut max_observed_local_reg: Option<u32> = None;

    let mut runner = VerifierRunner {
        abc,
        body,
        method,
        owner: &owner,
        mode,
        activation_slots: &activation_slots,
        cfg: &cfg,
        hierarchy,
        sem,
        uri: &uri,
        max_stack_limit,
        max_local_scope_limit,
        diags: &mut diags,
        block_states: &mut block_states,
        block_from_catch: &mut block_from_catch,
        block_provenance: &mut block_provenance,
        in_worklist: &mut in_worklist,
        worklist: &mut worklist,
        max_observed_stack: &mut max_observed_stack,
        max_observed_local_scope: &mut max_observed_local_scope,
        max_observed_local_reg: &mut max_observed_local_reg,
    };

    while let Some(Reverse(bid)) = runner.worklist.pop() {
        let bidx = bid.0 as usize;
        runner.in_worklist[bidx] = false;
        visit_counts[bidx] = visit_counts[bidx].saturating_add(1);
        if visit_counts[bidx] > MAX_BLOCK_VISITS {
            runner.diags.push(
                Diagnostic::error(
                    "AVM2_VERIFIER_NON_CONVERGENCE",
                    runner.uri.clone(),
                    format!(
                        "abstract interpretation exceeded {MAX_BLOCK_VISITS} iterations at block #{}",
                        bid.0
                    ),
                )
                .with_bytecode_offset(runner.cfg.blocks[bidx].start_offset),
            );
            break;
        }
        let Some(start_state) = runner.block_states[bidx].clone() else {
            continue;
        };
        let from_catch = runner.block_from_catch[bidx];
        runner.verify_block(bid, start_state, from_catch);
    }

    dedup_diagnostics(&mut diags);

    let ok = diags.is_empty();
    let limits = if ok {
        let min_local_count =
            required_entry_locals.max(max_observed_local_reg.map_or(0, |r| r.saturating_add(1)));
        Some(ComputedBodyLimits {
            max_stack: max_observed_stack,
            local_count: min_local_count,
            init_scope_depth: body.init_scope_depth,
            max_scope_depth: body.init_scope_depth.saturating_add(max_observed_local_scope),
        })
    } else {
        None
    };

    (diags, limits)
}

fn scan_max_local_register(cfg: &Avm2Cfg) -> Option<u32> {
    let mut max_reg: Option<u32> = None;
    let mut note = |r: u32| {
        max_reg = Some(max_reg.map_or(r, |m| m.max(r)));
    };
    for ins in &cfg.instrs {
        match ins.op {
            Avm2Op::GetLocal0 | Avm2Op::SetLocal0 => note(0),
            Avm2Op::GetLocal1 | Avm2Op::SetLocal1 => note(1),
            Avm2Op::GetLocal2 | Avm2Op::SetLocal2 => note(2),
            Avm2Op::GetLocal3 | Avm2Op::SetLocal3 => note(3),
            Avm2Op::GetLocal(r)
            | Avm2Op::SetLocal(r)
            | Avm2Op::Kill(r)
            | Avm2Op::IncLocal(r)
            | Avm2Op::DecLocal(r)
            | Avm2Op::IncLocalI(r)
            | Avm2Op::DecLocalI(r) => note(r),
            Avm2Op::HasNext2 {
                object_reg,
                index_reg,
            } => {
                note(object_reg);
                note(index_reg);
            }
            _ => {}
        }
    }
    max_reg
}

struct VerifierRunner<'a> {
    abc: &'a AbcFileSnapshot,
    body: &'a MethodBodySlot,
    method: &'a MethodInfo,
    owner: &'a MethodOwner,
    mode: LimitMode,
    activation_slots: &'a FxHashMap<u32, (VerifierType, bool)>,
    cfg: &'a Avm2Cfg,
    hierarchy: &'a dyn ClassHierarchyProvider,
    sem: &'a AbcSemanticIndex,
    uri: &'a AfdecUri,
    max_stack_limit: u32,
    max_local_scope_limit: u32,
    diags: &'a mut Vec<Diagnostic>,
    block_states: &'a mut [Option<VerifierFrameState>],
    block_from_catch: &'a mut [bool],
    block_provenance: &'a mut [Option<BlockProvenance>],
    in_worklist: &'a mut [bool],
    worklist: &'a mut BinaryHeap<Reverse<BasicBlockId>>,
    max_observed_stack: &'a mut u32,
    max_observed_local_scope: &'a mut u32,
    max_observed_local_reg: &'a mut Option<u32>,
}

#[derive(Debug, Clone, Copy)]
struct CheckedMultiname {
    has_rt_ns: bool,
    has_rt_name: bool,
    is_multiname_l: bool,
}

fn dedup_diagnostics(diags: &mut Vec<Diagnostic>) {
    let mut seen: FxHashSet<(String, Option<u32>)> = FxHashSet::default();
    diags.retain(|d| seen.insert((d.code.clone(), d.bytecode_offset)));
}

fn is_valid_compile_time_type_multiname(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
    allow_zero: bool,
    depth: usize,
) -> Result<bool, ()> {
    if mn_idx == 0 {
        return Ok(allow_zero);
    }
    if depth >= 32 {
        return Ok(true);
    }
    let Some(mn) = abc.cpool.get_multiname(mn_idx).map_err(|_| ())? else {
        return Err(());
    };
    if mn.runtime_stack_args() > 0 || mn.is_attribute() {
        return Ok(false);
    }
    if let MultinameInfo::TypeName { qname, params } = mn {
        if !is_valid_compile_time_type_multiname(abc, *qname, false, depth + 1)? {
            return Ok(false);
        }
        for &p in params {
            if !is_valid_compile_time_type_multiname(abc, p, true, depth + 1)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn validate_signature_type_multiname(
    abc: &AbcFileSnapshot,
    mn_idx: u32,
    field_label: &str,
    uri: &AfdecUri,
    diags: &mut Vec<Diagnostic>,
) {
    match is_valid_compile_time_type_multiname(abc, mn_idx, true, 0) {
        Ok(true) => {}
        Ok(false) => {
            diags.push(
                Diagnostic::error(
                    "AVM2_ILLEGAL_OPCODE_CONTEXT",
                    uri.clone(),
                    format!(
                        "{field_label} references runtime or attribute multiname #{mn_idx}; type slots require compile-time multinames"
                    ),
                )
                .with_fix_hint("Use a compile-time QName, Multiname, or TypeName (or 0 for `*`)."),
            );
        }
        Err(()) => {
            diags.push(Diagnostic::error(
                "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                uri.clone(),
                format!(
                    "{field_label} references out-of-bounds multiname #{mn_idx} (pool len {})",
                    abc.cpool.multiname_len()
                ),
            ));
        }
    }
}

fn resolve_activation_slots(
    abc: &AbcFileSnapshot,
    sem: &AbcSemanticIndex,
    traits: &[TraitInfo],
) -> FxHashMap<u32, (VerifierType, bool)> {
    let mut slots = FxHashMap::default();
    let mut auto_types = Vec::new();
    for tr in traits {
        let (slot_id, ty, is_const) = match tr.data {
            TraitData::Slot {
                slot_id, type_name, ..
            } => (slot_id, sem.resolve_verifier_type(abc, type_name), false),
            TraitData::Const {
                slot_id, type_name, ..
            } => (slot_id, sem.resolve_verifier_type(abc, type_name), true),
            TraitData::Class { slot_id, .. } => (slot_id, VerifierType::Object, false),
            TraitData::Function { slot_id, .. } => (slot_id, VerifierType::Function, false),
            TraitData::Method { .. } | TraitData::Getter { .. } | TraitData::Setter { .. } => {
                continue;
            }
        };
        if slot_id != 0 {
            slots.insert(slot_id, (ty, is_const));
        } else {
            auto_types.push((ty, is_const));
        }
    }
    let mut next_auto = 1u32;
    for (ty, is_const) in auto_types {
        while slots.contains_key(&next_auto) {
            next_auto = next_auto.saturating_add(1);
        }
        slots.insert(next_auto, (ty, is_const));
        next_auto = next_auto.saturating_add(1);
    }
    slots
}

fn method_accepts_arg_count(method: &MethodInfo, arg_count: u32) -> bool {
    let max_params = method.param_types.len();
    let opt_count = method.options.as_ref().map_or(0, Vec::len);
    let min_args = max_params.saturating_sub(opt_count);
    let allows_extra = method.flags.contains(MethodFlags::NEED_REST)
        || method.flags.contains(MethodFlags::NEED_ARGUMENTS)
        || method.flags.contains(MethodFlags::IGNORE_REST);
    let argc = arg_count as usize;
    argc >= min_args && (allows_extra || argc <= max_params)
}

impl<'a> VerifierRunner<'a> {
    fn note_local(&mut self, reg: u32) {
        *self.max_observed_local_reg =
            Some(self.max_observed_local_reg.map_or(reg, |m| m.max(reg)));
    }

    fn push_operand(&mut self, state: &mut VerifierFrameState, ty: VerifierType, ctx: InstrCtx) -> bool {
        state.operand_stack.push(ty);
        let depth = state.operand_stack.len() as u32;
        if depth > *self.max_observed_stack {
            *self.max_observed_stack = depth;
        }
        if depth > self.max_stack_limit {
            self.diags.push(
                Diagnostic::error(
                    "AVM2_STACK_OVERFLOW",
                    self.uri.clone(),
                    format!(
                        "operand stack depth {depth} exceeds declared max_stack ({}) at offset {}",
                        self.max_stack_limit, ctx.offset
                    ),
                )
                .with_bytecode_offset(ctx.offset)
                .with_causal_context(build_instr_causal_context(ctx, state))
                .with_fix_hint(format!("Increase MethodBody.max_stack to at least {depth}.")),
            );
            return false;
        }
        true
    }

    fn pop_operand(&mut self, state: &mut VerifierFrameState, ctx: InstrCtx) -> Option<VerifierType> {
        match state.operand_stack.pop() {
            Some(v) => Some(v),
            None => {
                self.diags.push(
                    Diagnostic::error(
                        "AVM2_STACK_UNDERFLOW",
                        self.uri.clone(),
                        format!(
                            "operand stack underflow on opcode {:#04x} at offset {}",
                            ctx.opcode, ctx.offset
                        ),
                    )
                    .with_bytecode_offset(ctx.offset)
                    .with_causal_context(build_instr_causal_context(ctx, state))
                    .with_fix_hint("Ensure required operands are pushed before this instruction."),
                );
                None
            }
        }
    }

    fn pop_n(&mut self, state: &mut VerifierFrameState, n: u32, ctx: InstrCtx) -> bool {
        let need = n as usize;
        if state.operand_stack.len() < need {
            self.diags.push(
                Diagnostic::error(
                    "AVM2_STACK_UNDERFLOW",
                    self.uri.clone(),
                    format!(
                        "operand stack underflow on opcode {:#04x} at offset {}: needed {need} operand(s), have {}",
                        ctx.opcode,
                        ctx.offset,
                        state.operand_stack.len()
                    ),
                )
                .with_bytecode_offset(ctx.offset)
                .with_causal_context(build_instr_causal_context(ctx, state))
                .with_fix_hint(format!(
                    "Push {need} operand(s) (including any runtime multiname parts) before opcode {:#04x}.",
                    ctx.opcode
                )),
            );
            return false;
        }
        let new_len = state.operand_stack.len() - need;
        state.operand_stack.truncate(new_len);
        true
    }

    fn check_multiname_op(
        &mut self,
        mn_idx: u32,
        offset: u32,
        forbid_runtime: bool,
        forbid_attr: bool,
    ) -> Option<CheckedMultiname> {
        if mn_idx == 0 {
            self.diags.push(
                Diagnostic::error(
                    "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                    self.uri.clone(),
                    format!("multiname index 0 is illegal for this instruction at offset {offset}"),
                )
                .with_bytecode_offset(offset),
            );
            return None;
        }
        match self.abc.cpool.get_multiname(mn_idx) {
            Ok(Some(mn)) => {
                let rt = mn.runtime_stack_args();
                if forbid_runtime && rt > 0 {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OPCODE_CONTEXT",
                            self.uri.clone(),
                            format!(
                                "instruction at offset {offset} forbids runtime multiname #{mn_idx} (requires {rt} runtime stack arg(s))"
                            ),
                        )
                        .with_bytecode_offset(offset)
                        .with_fix_hint("Use a compile-time QName or Multiname instead of RTQName/MultinameL."),
                    );
                    return None;
                }
                if forbid_attr && mn.is_attribute() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OPCODE_CONTEXT",
                            self.uri.clone(),
                            format!(
                                "instruction at offset {offset} forbids XML attribute multiname #{mn_idx}"
                            ),
                        )
                        .with_bytecode_offset(offset)
                        .with_fix_hint("Use a non-attribute QName or Multiname."),
                    );
                    return None;
                }
                Some(CheckedMultiname {
                    has_rt_ns: mn.has_runtime_ns(),
                    has_rt_name: mn.has_runtime_name(),
                    is_multiname_l: matches!(mn, MultinameInfo::MultinameL { .. }),
                })
            }
            _ => {
                self.diags.push(
                    Diagnostic::error(
                        "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                        self.uri.clone(),
                        format!(
                            "multiname index {mn_idx} out of bounds (pool len {}) at offset {offset}",
                            self.abc.cpool.multiname_len()
                        ),
                    )
                    .with_bytecode_offset(offset),
                );
                None
            }
        }
    }

    /// Validates a non-zero compile-time type multiname operand (`coerce`, `astype`, `istype`).
    fn check_type_multiname_op(&mut self, mn_idx: u32, op_name: &str, offset: u32) -> bool {
        if mn_idx == 0 || mn_idx > self.abc.cpool.multiname_len() {
            self.diags.push(
                Diagnostic::error(
                    "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                    self.uri.clone(),
                    format!(
                        "`{op_name}` multiname index {mn_idx} out of bounds (valid 1..={}) at offset {offset}",
                        self.abc.cpool.multiname_len()
                    ),
                )
                .with_bytecode_offset(offset)
                .with_fix_hint(if op_name == "coerce" && mn_idx == 0 {
                    "Use `coerce_a` (0x82) to coerce to `*`, or a 1-based compile-time type multiname."
                } else {
                    "Use a 1-based compile-time type multiname index."
                }),
            );
            return false;
        }
        match is_valid_compile_time_type_multiname(self.abc, mn_idx, false, 0) {
            Ok(true) => true,
            Ok(false) => {
                self.diags.push(
                    Diagnostic::error(
                        "AVM2_ILLEGAL_OPCODE_CONTEXT",
                        self.uri.clone(),
                        format!(
                            "`{op_name}` at offset {offset} forbids runtime or attribute multiname #{mn_idx}"
                        ),
                    )
                    .with_bytecode_offset(offset)
                    .with_fix_hint(
                        "Use a compile-time QName/Multiname/TypeName, or `istypelate`/`astypelate` for runtime types.",
                    ),
                );
                false
            }
            Err(()) => {
                self.diags.push(
                    Diagnostic::error(
                        "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                        self.uri.clone(),
                        format!("`{op_name}` multiname index {mn_idx} out of bounds at offset {offset}"),
                    )
                    .with_bytecode_offset(offset),
                );
                false
            }
        }
    }

    /// Pops runtime multiname parts in exact AVM2 operand stack order:
    /// stack layout is `[..., (rt_ns?), (rt_name?)]`, so `rt_name` is popped first (from top),
    /// followed by `rt_ns`. Returns the popped `rt_name` type when present.
    fn pop_runtime_multiname_parts(
        &mut self,
        state: &mut VerifierFrameState,
        cm: CheckedMultiname,
        ctx: InstrCtx,
    ) -> Result<Option<VerifierType>, ()> {
        let rt_name_ty = if cm.has_rt_name {
            Some(self.pop_operand(state, ctx).ok_or(())?)
        } else {
            None
        };
        if cm.has_rt_ns && self.pop_operand(state, ctx).is_none() {
            return Err(());
        }
        Ok(rt_name_ty)
    }

    /// Checks whether `super` instructions (`constructsuper` vs `getsuper`/`setsuper`/`callsuper*`)
    /// are legal in the enclosing method context.
    fn check_super_context(&mut self, op_name: &str, ctor_only: bool, offset: u32) -> bool {
        let allowed = if ctor_only {
            match (self.owner, self.mode) {
                (MethodOwner::InstanceCtor(cid), _) => !self.hierarchy.is_interface(cid),
                _ => false,
            }
        } else {
            match (self.owner, self.mode) {
                (MethodOwner::InstanceCtor(cid) | MethodOwner::InstanceMember(cid), _) => {
                    !self.hierarchy.is_interface(cid)
                }
                _ => false,
            }
        };
        if !allowed {
            self.diags.push(
                Diagnostic::error(
                    "AVM2_ILLEGAL_OPCODE_CONTEXT",
                    self.uri.clone(),
                    format!(
                        "`{op_name}` at offset {offset} is illegal in {} context",
                        if ctor_only {
                            "non-constructor"
                        } else {
                            "non-instance method"
                        }
                    ),
                )
                .with_bytecode_offset(offset)
                .with_fix_hint(if ctor_only {
                    "`constructsuper` may only appear inside a class instance constructor (`iinit`)."
                } else {
                    "`super` property/method operations may only appear inside class instance methods or constructors."
                }),
            );
            return false;
        }
        true
    }

    fn emit_illegal_internal_opcode(&mut self, op_name: &str, opcode: u8, offset: u32) -> bool {
        self.diags.push(
            Diagnostic::error(
                "AVM2_ILLEGAL_OPCODE_CONTEXT",
                self.uri.clone(),
                format!(
                    "internal VM opcode `{op_name}` ({opcode:#04x}) is illegal in ABC bytecode at offset {offset}"
                ),
            )
            .with_bytecode_offset(offset)
            .with_fix_hint("Replace internal VM opcodes with standard ABC instructions (`callproperty`, `callsuper`, `findpropstrict`, etc.)."),
        );
        false
    }

    fn find_local_class_idx(&self, cid: &ResolvedClassId) -> Option<usize> {
        let dotted = if cid.ns_uri.is_empty() {
            cid.name.to_string()
        } else {
            format!("{}.{}", cid.ns_uri, cid.name)
        };
        if let Some(cidx) = self.sem.find_class_by_qname(&dotted) {
            if cid.private_discriminator.is_none()
                || self
                    .sem
                    .resolve_class_id(self.abc, self.abc.instances[cidx].name)
                    .as_ref()
                    == Some(cid)
            {
                return Some(cidx);
            }
        }
        None
    }

    fn lookup_local_class_slot(
        &self,
        cid: &ResolvedClassId,
        is_static: bool,
        slot_idx: u32,
    ) -> Option<Result<(VerifierType, bool), u32>> {
        let cidx = self.find_local_class_idx(cid)?;
        let traits = if is_static {
            &self.abc.classes.get(cidx)?.traits
        } else {
            &self.abc.instances.get(cidx)?.traits
        };
        let resolved = resolve_activation_slots(self.abc, self.sem, traits);
        if let Some(entry) = resolved.get(&slot_idx) {
            Some(Ok(entry.clone()))
        } else {
            Some(Err(resolved.len() as u32))
        }
    }

    fn lookup_local_instance_slot_full_chain(
        &self,
        cid: &ResolvedClassId,
        slot_idx: u32,
    ) -> Option<Result<(VerifierType, bool), u32>> {
        // Build the complete ancestor chain `[RootLocal .. cid]` only when EVERY superclass up to
        // top-level `Object` is defined inside `self.abc`. If any ancestor is external (e.g.
        // `flash.display.Sprite` or a cross-SWF base class), return `None` so external base slot
        // offsets are never falsely rejected.
        let mut chain: Vec<usize> = Vec::new();
        let mut cur_cidx = self.find_local_class_idx(cid)?;
        let mut seen = FxHashSet::default();
        loop {
            if !seen.insert(cur_cidx) {
                return None;
            }
            let inst = self.abc.instances.get(cur_cidx)?;
            if inst
                .flags
                .contains(crate::types::InstanceFlags::CLASS_INTERFACE)
            {
                return None;
            }
            chain.push(cur_cidx);
            if inst.super_name == 0 {
                break;
            }
            let super_cid = self.sem.resolve_class_id(self.abc, inst.super_name)?;
            if super_cid.is_object() {
                break;
            }
            cur_cidx = self.find_local_class_idx(&super_cid)?;
        }
        chain.reverse();

        let mut slots: FxHashMap<u32, (VerifierType, bool)> = FxHashMap::default();
        let mut base_slot_offset = 0u32;
        for cidx in chain {
            let local_slots =
                resolve_activation_slots(self.abc, self.sem, &self.abc.instances[cidx].traits);
            let local_max = local_slots.keys().copied().max().unwrap_or(0);
            for (local_sid, val) in local_slots {
                slots.insert(base_slot_offset.saturating_add(local_sid), val);
            }
            base_slot_offset = base_slot_offset.saturating_add(local_max);
        }
        if let Some(entry) = slots.get(&slot_idx) {
            Some(Ok(entry.clone()))
        } else {
            let max_slot = slots.keys().copied().max().unwrap_or(0);
            Some(Err(max_slot))
        }
    }

    fn is_early_bound_local_const_property(&self, obj_ty: &VerifierType, mn_idx: u32) -> bool {
        let (cid, is_static) = match obj_ty {
            VerifierType::Instance(cid) => (cid, false),
            VerifierType::Class(cid) => (cid, true),
            _ => return false,
        };
        let Some(cidx) = self.find_local_class_idx(cid) else {
            return false;
        };
        let Ok(Some(mn)) = self.abc.cpool.get_multiname(mn_idx) else {
            return false;
        };
        let (target_name_idx, single_ns, ns_set_idx) = match mn {
            MultinameInfo::QName { ns, name } => (*name, Some(*ns), None),
            MultinameInfo::Multiname { name, ns_set } => (*name, None, Some(*ns_set)),
            _ => return false,
        };
        let Some(target_name) = self.abc.cpool.get_string(target_name_idx).ok().flatten() else {
            return false;
        };
        let ns_set_slice: Option<&[u32]> = ns_set_idx
            .and_then(|id| self.abc.cpool.get_ns_set(id).ok().flatten())
            .map(|s| s.as_slice());

        let traits = if is_static {
            &self.abc.classes[cidx].traits
        } else {
            &self.abc.instances[cidx].traits
        };
        for tr in traits {
            let Ok(Some(MultinameInfo::QName { ns, name })) = self.abc.cpool.get_multiname(tr.name)
            else {
                continue;
            };
            let Some(tr_name) = self.abc.cpool.get_string(*name).ok().flatten() else {
                continue;
            };
            if tr_name != target_name {
                continue;
            }
            let ns_matches = if let Some(want_ns) = single_ns {
                *ns == want_ns
            } else if let Some(set) = ns_set_slice {
                set.contains(ns)
            } else {
                false
            };
            if ns_matches {
                return matches!(tr.data, TraitData::Const { .. });
            }
        }
        false
    }

    fn read_local(&mut self, state: &VerifierFrameState, reg: u32, ctx: InstrCtx) -> Option<VerifierType> {
        self.note_local(reg);
        let idx = reg as usize;
        if idx >= state.locals.len() {
            let code = if reg == 0 {
                "AVM2_INVALID_THIS"
            } else {
                "AVM2_LOCAL_OUT_OF_BOUNDS"
            };
            self.diags.push(
                Diagnostic::error(
                    code,
                    self.uri.clone(),
                    format!(
                        "local register r{reg} out of bounds (local_count = {}) at offset {}",
                        state.locals.len(),
                        ctx.offset
                    ),
                )
                .with_bytecode_offset(ctx.offset)
                .with_causal_context(build_instr_causal_context(ctx, state))
                .with_fix_hint(format!("Increase local_count to at least {}.", reg + 1)),
            );
            return None;
        }
        let ty = &state.locals[idx];
        if matches!(ty, VerifierType::Uninit) {
            let (code, msg, hint) = if reg == 0 {
                (
                    "AVM2_INVALID_THIS",
                    format!(
                        "illegal read of uninitialized `this` (local register r0) at offset {}",
                        ctx.offset
                    ),
                    "Do not `kill 0` before reading `this` via `getlocal_0`.",
                )
            } else {
                (
                    "AVM2_UNINIT_LOCAL",
                    format!(
                        "read of uninitialized local register r{reg} at offset {}",
                        ctx.offset
                    ),
                    "Initialize local register on all predecessor paths before reading it.",
                )
            };
            self.diags.push(
                Diagnostic::error(code, self.uri.clone(), msg)
                    .with_bytecode_offset(ctx.offset)
                    .with_causal_context(build_instr_causal_context(ctx, state))
                    .with_fix_hint(hint),
            );
            return None;
        }
        Some(ty.clone())
    }

    fn write_local(
        &mut self,
        state: &mut VerifierFrameState,
        reg: u32,
        val: VerifierType,
        ctx: InstrCtx,
    ) -> bool {
        self.note_local(reg);
        let idx = reg as usize;
        if idx >= state.locals.len() {
            self.diags.push(
                Diagnostic::error(
                    "AVM2_LOCAL_OUT_OF_BOUNDS",
                    self.uri.clone(),
                    format!(
                        "write to local register r{reg} out of bounds (local_count = {}) at offset {}",
                        state.locals.len(),
                        ctx.offset
                    ),
                )
                .with_bytecode_offset(ctx.offset)
                .with_causal_context(build_instr_causal_context(ctx, state))
                .with_fix_hint(format!("Increase local_count to at least {}.", reg + 1)),
            );
            return false;
        }
        state.locals[idx] = val;
        true
    }

    fn resolve_branch_target_or_report(
        &mut self,
        target: BranchEdgeTarget,
        src_offset: u32,
        is_fallthrough: bool,
    ) -> Option<BasicBlockId> {
        match target {
            BranchEdgeTarget::Block(bid) => Some(bid),
            BranchEdgeTarget::InvalidOffset(raw) => {
                if is_fallthrough && raw == i64::from(self.cfg.code_len) {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_FALL_OFF_END",
                            self.uri.clone(),
                            format!(
                                "control flow falls off the end of method bytecode after offset {src_offset}"
                            ),
                        )
                        .with_bytecode_offset(src_offset)
                        .with_fix_hint("Terminate the path with `returnvoid`, `returnvalue`, `throw`, or `jump`."),
                    );
                } else {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_INVALID_BRANCH_TARGET",
                            self.uri.clone(),
                            format!(
                                "reachable branch at offset {src_offset} targets invalid bytecode offset {raw} (code_len = {})",
                                self.cfg.code_len
                            ),
                        )
                        .with_bytecode_offset(src_offset)
                        .with_fix_hint("Ensure branch targets land on valid instruction boundaries inside [0, code_len)."),
                    );
                }
                None
            }
        }
    }

    fn merge_into_target_owned(
        &mut self,
        target: BranchEdgeTarget,
        incoming: VerifierFrameState,
        incoming_from_catch: bool,
        incoming_prov_spec: ProvenanceSpec,
        src_offset: u32,
        is_fallthrough: bool,
    ) {
        let Some(target_bid) =
            self.resolve_branch_target_or_report(target, src_offset, is_fallthrough)
        else {
            return;
        };
        let tidx = target_bid.0 as usize;
        if self.block_states[tidx].is_none() {
            let prov = incoming_prov_spec.materialize(&incoming);
            self.block_states[tidx] = Some(incoming);
            self.block_from_catch[tidx] = incoming_from_catch;
            self.block_provenance[tidx] = Some(prov);
            if !self.in_worklist[tidx] {
                self.in_worklist[tidx] = true;
                self.worklist.push(Reverse(target_bid));
            }
        } else {
            self.merge_into_existing_block(
                target_bid,
                &incoming,
                incoming_from_catch,
                incoming_prov_spec,
            );
        }
    }

    fn merge_into_target_ref(
        &mut self,
        target: BranchEdgeTarget,
        incoming: &VerifierFrameState,
        incoming_from_catch: bool,
        incoming_prov_spec: ProvenanceSpec,
        src_offset: u32,
        is_fallthrough: bool,
    ) {
        let Some(target_bid) =
            self.resolve_branch_target_or_report(target, src_offset, is_fallthrough)
        else {
            return;
        };
        let tidx = target_bid.0 as usize;
        if self.block_states[tidx].is_none() {
            let prov = incoming_prov_spec.materialize(incoming);
            self.block_states[tidx] = Some(incoming.clone());
            self.block_from_catch[tidx] = incoming_from_catch;
            self.block_provenance[tidx] = Some(prov);
            if !self.in_worklist[tidx] {
                self.in_worklist[tidx] = true;
                self.worklist.push(Reverse(target_bid));
            }
        } else {
            self.merge_into_existing_block(
                target_bid,
                incoming,
                incoming_from_catch,
                incoming_prov_spec,
            );
        }
    }

    fn merge_catch_into_target(
        &mut self,
        target: BranchEdgeTarget,
        exc_ty: VerifierType,
        locals: &[VerifierType],
        has_activation: bool,
        incoming_prov_spec: ProvenanceSpec,
        src_offset: u32,
    ) {
        let Some(target_bid) = self.resolve_branch_target_or_report(target, src_offset, false)
        else {
            return;
        };
        let tidx = target_bid.0 as usize;
        match &mut self.block_states[tidx] {
            None => {
                let catch_state = VerifierFrameState {
                    operand_stack: vec![exc_ty],
                    scope_stack: Vec::new(),
                    locals: locals.to_vec(),
                    has_activation,
                };
                let prov = incoming_prov_spec.materialize(&catch_state);
                self.block_states[tidx] = Some(catch_state);
                self.block_from_catch[tidx] = true;
                self.block_provenance[tidx] = Some(prov);
                if !self.in_worklist[tidx] {
                    self.in_worklist[tidx] = true;
                    self.worklist.push(Reverse(target_bid));
                }
            }
            Some(existing)
                if existing.operand_stack.len() == 1 && existing.scope_stack.is_empty() =>
            {
                // Zero-allocation fast path for catch handler LUB across throwing instructions!
                let mut changed = false;
                let joined_top = existing.operand_stack[0].lub(&exc_ty, self.hierarchy);
                if joined_top != existing.operand_stack[0] {
                    existing.operand_stack[0] = joined_top;
                    changed = true;
                }
                for (slot, inc) in existing.locals.iter_mut().zip(locals.iter()) {
                    let joined = slot.lub(inc, self.hierarchy);
                    if joined != *slot {
                        *slot = joined;
                        changed = true;
                    }
                }
                if has_activation && !existing.has_activation {
                    existing.has_activation = true;
                    changed = true;
                }
                if !self.block_from_catch[tidx] {
                    self.block_from_catch[tidx] = true;
                    changed = true;
                }
                if changed && !self.in_worklist[tidx] {
                    self.in_worklist[tidx] = true;
                    self.worklist.push(Reverse(target_bid));
                }
            }
            Some(_) => {
                let catch_state = VerifierFrameState {
                    operand_stack: vec![exc_ty],
                    scope_stack: Vec::new(),
                    locals: locals.to_vec(),
                    has_activation,
                };
                self.merge_into_existing_block(target_bid, &catch_state, true, incoming_prov_spec);
            }
        }
    }

    fn merge_into_existing_block(
        &mut self,
        target_bid: BasicBlockId,
        incoming: &VerifierFrameState,
        incoming_from_catch: bool,
        incoming_prov_spec: ProvenanceSpec,
    ) {
        let tidx = target_bid.0 as usize;
        let join_offset = self.cfg.blocks[tidx].start_offset;
        let Some(existing) = &mut self.block_states[tidx] else {
            return;
        };
        let existing_from_catch = self.block_from_catch[tidx];
        if existing.operand_stack.len() != incoming.operand_stack.len() {
            let incoming_prov = incoming_prov_spec.materialize(incoming);
            let pred_a = self.block_provenance[tidx]
                .clone()
                .unwrap_or_else(|| {
                    BlockProvenance::from_state(
                        format!("block#{}@{join_offset}", target_bid.0),
                        existing_from_catch,
                        existing,
                    )
                });
            self.diags.push(
                Diagnostic::error(
                    "AVM2_STACK_MISMATCH",
                    self.uri.clone(),
                    format!(
                        "operand stack depth mismatch at block #{} (offset {join_offset}): {} ({}) vs {} ({})",
                        target_bid.0,
                        pred_a.source,
                        existing.operand_stack.len(),
                        incoming_prov.source,
                        incoming.operand_stack.len()
                    ),
                )
                .with_bytecode_offset(join_offset)
                .with_causal_context(build_join_causal_context(
                    target_bid,
                    join_offset,
                    &pred_a,
                    &incoming_prov,
                ))
                .with_fix_hint(
                    "Ensure all incoming branches push/pop to the exact same operand stack depth before joining.",
                ),
            );
            return;
        }

        if existing.scope_stack.len() != incoming.scope_stack.len() {
            let incoming_prov = incoming_prov_spec.materialize(incoming);
            let pred_a = self.block_provenance[tidx]
                .clone()
                .unwrap_or_else(|| {
                    BlockProvenance::from_state(
                        format!("block#{}@{join_offset}", target_bid.0),
                        existing_from_catch,
                        existing,
                    )
                });
            let catch_involved = existing_from_catch || incoming_from_catch;
            let (code, hint) = if catch_involved {
                (
                    "AVM2_CATCH_SCOPE_UNBALANCED",
                    "Exception handler entry resets scope_stack to empty; restore outer scopes (e.g. `getlocal_0; pushscope` and any activation/with scopes) inside the catch block before merging with normal control flow.",
                )
            } else {
                (
                    "AVM2_SCOPE_MISMATCH",
                    "Ensure every incoming branch leaves the exact same scope_stack depth before joining.",
                )
            };
            self.diags.push(
                Diagnostic::error(
                    code,
                    self.uri.clone(),
                    format!(
                        "scope stack depth mismatch at block #{} (offset {join_offset}): {} (depth {}) vs {} (depth {})",
                        target_bid.0,
                        pred_a.source,
                        existing.scope_stack.len(),
                        incoming_prov.source,
                        incoming.scope_stack.len()
                    ),
                )
                .with_bytecode_offset(join_offset)
                .with_causal_context(build_join_causal_context(
                    target_bid,
                    join_offset,
                    &pred_a,
                    &incoming_prov,
                ))
                .with_fix_hint(hint),
            );
            return;
        }

        // Element-wise LUB merge
        let mut changed = false;
        for (slot, inc) in existing
            .operand_stack
            .iter_mut()
            .zip(incoming.operand_stack.iter())
        {
            let joined = slot.lub(inc, self.hierarchy);
            if joined != *slot {
                *slot = joined;
                changed = true;
            }
        }
        for (idx, (slot, inc)) in existing
            .scope_stack
            .iter_mut()
            .zip(incoming.scope_stack.iter())
            .enumerate()
        {
            if slot.is_with != inc.is_with {
                let target_off = self.cfg.blocks[tidx].start_offset;
                self.diags.push(
                    Diagnostic::error(
                        "AVM2_SCOPE_TYPE_MISMATCH",
                        self.uri.clone(),
                        format!(
                            "scope stack slot #{idx} `is_with` mismatch ({} vs {}) at block #{} (offset {target_off})",
                            slot.is_with, inc.is_with, target_bid.0
                        ),
                    )
                    .with_bytecode_offset(target_off)
                    .with_fix_hint("Do not merge a `pushscope` branch with a `pushwith` branch at the same scope depth."),
                );
                return;
            }
            let joined_ty = slot.ty.lub(&inc.ty, self.hierarchy);
            if joined_ty != slot.ty {
                slot.ty = joined_ty;
                changed = true;
            }
        }
        for (slot, inc) in existing.locals.iter_mut().zip(incoming.locals.iter()) {
            let joined = slot.lub(inc, self.hierarchy);
            if joined != *slot {
                *slot = joined;
                changed = true;
            }
        }
        if incoming.has_activation && !existing.has_activation {
            existing.has_activation = true;
            changed = true;
        }
        if incoming_from_catch && !existing_from_catch {
            self.block_from_catch[tidx] = true;
            changed = true;
        }

        if changed && !self.in_worklist[tidx] {
            self.in_worklist[tidx] = true;
            self.worklist.push(Reverse(target_bid));
        }
    }

    fn verify_block(&mut self, bid: BasicBlockId, mut state: VerifierFrameState, from_catch: bool) {
        let bidx = bid.0 as usize;
        let instr_range = self.cfg.blocks[bidx].instr_range.clone();
        let active_excs = self.cfg.blocks[bidx].active_exceptions.clone();
        let terminator = self.cfg.blocks[bidx].terminator.clone();
        let mut locals_dirty_since_throw = true;

        for instr_idx in instr_range {
            let ins = &self.cfg.instrs[instr_idx];
            let off = ins.offset;
            let op_byte = ins.op.opcode_byte();

            // ExceptionInfo.target Iron Law: before any reachable potentially-throwing instruction
            // in [from, to), propagate to each active exception handler with:
            // - operand_stack = [resolve(exc_type)]
            // - scope_stack = [] (all try-pushed scopes popped!)
            // - locals = current locals (merged via LUB across all throwing points)
            if !active_excs.is_empty() && locals_dirty_since_throw && ins.op.can_throw() {
                for &exc_idx in &active_excs {
                    let exc = &self.body.exceptions[exc_idx as usize];
                    let exc_ty = self.sem.resolve_verifier_type(self.abc, exc.exc_type);
                    if 1 > *self.max_observed_stack {
                        *self.max_observed_stack = 1;
                    }
                    if 1 > self.max_stack_limit {
                        self.diags.push(
                            Diagnostic::error(
                                "AVM2_STACK_OVERFLOW",
                                self.uri.clone(),
                                format!(
                                    "exception handler #{exc_idx} pushes caught exception onto stack but max_stack is 0"
                                ),
                            )
                            .with_bytecode_offset(exc.target)
                            .with_fix_hint("Set MethodBody.max_stack >= 1 when exception handlers exist."),
                        );
                        continue;
                    }
                    let prov = ProvenanceSpec::Catch { exc_idx, bid, off };
                    let target = self.cfg.exception_targets[exc_idx as usize];
                    self.merge_catch_into_target(
                        target,
                        exc_ty,
                        &state.locals,
                        state.has_activation,
                        prov,
                        off,
                    );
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
                    | Avm2Op::NewActivation
            ) {
                locals_dirty_since_throw = true;
            }

            // Execute abstract transfer function for `ins.op`
            let ctx = InstrCtx {
                bid,
                offset: off,
                opcode: op_byte,
                from_catch,
            };
            if !self.step_instruction(&mut state, &ins.op, ctx) {
                return;
            }
        }

        // Propagate exit state along normal CFG terminator edges
        let end_off = self.cfg.blocks[bidx].end_offset;
        let last_off = self.cfg.instrs[self.cfg.blocks[bidx].instr_range.end - 1].offset;
        match terminator {
            Terminator::ReturnVoid | Terminator::ReturnValue | Terminator::Throw => {}
            Terminator::Fallthrough(next) => {
                let prov = ProvenanceSpec::Fallthrough {
                    bid,
                    end_off,
                    from_catch,
                };
                self.merge_into_target_owned(next, state, from_catch, prov, last_off, true);
            }
            Terminator::Jump(tgt) => {
                let prov = ProvenanceSpec::Jump {
                    bid,
                    last_off,
                    from_catch,
                };
                self.merge_into_target_owned(tgt, state, from_catch, prov, last_off, false);
            }
            Terminator::CondBranch { taken, fallthrough } => {
                let prov1 = ProvenanceSpec::CondTaken {
                    bid,
                    last_off,
                    from_catch,
                };
                let prov2 = ProvenanceSpec::CondFallthrough {
                    bid,
                    last_off,
                    from_catch,
                };
                self.merge_into_target_ref(taken, &state, from_catch, prov1, last_off, false);
                self.merge_into_target_owned(fallthrough, state, from_catch, prov2, last_off, true);
            }
            Terminator::LookupSwitch {
                default_target,
                case_targets,
            } => {
                // Deduplicate repeated `BasicBlockId` targets (common in sparse 1,000+ entry switches)
                // while still checking every `InvalidOffset` entry!
                let mut seen_blocks: SmallVec<[BasicBlockId; 16]> = SmallVec::new();
                let mut seen_large: Option<FxHashSet<BasicBlockId>> = if case_targets.len() > 16 {
                    Some(FxHashSet::default())
                } else {
                    None
                };
                let mut is_new_target = |t: BranchEdgeTarget| -> bool {
                    match t {
                        BranchEdgeTarget::InvalidOffset(_) => true,
                        BranchEdgeTarget::Block(b) => {
                            if let Some(ref mut set) = seen_large {
                                set.insert(b)
                            } else if seen_blocks.contains(&b) {
                                false
                            } else {
                                seen_blocks.push(b);
                                true
                            }
                        }
                    }
                };
                if is_new_target(default_target) {
                    let def_prov = ProvenanceSpec::SwitchDefault {
                        bid,
                        last_off,
                        from_catch,
                    };
                    self.merge_into_target_ref(
                        default_target,
                        &state,
                        from_catch,
                        def_prov,
                        last_off,
                        false,
                    );
                }
                for (ci, ct) in case_targets.into_iter().enumerate() {
                    if is_new_target(ct) {
                        let c_prov = ProvenanceSpec::SwitchCase {
                            bid,
                            last_off,
                            case_idx: ci,
                            from_catch,
                        };
                        self.merge_into_target_ref(ct, &state, from_catch, c_prov, last_off, false);
                    }
                }
            }
        }
    }

    fn step_instruction(
        &mut self,
        state: &mut VerifierFrameState,
        op: &Avm2Op,
        ctx: InstrCtx,
    ) -> bool {
        let off = ctx.offset;
        let from_catch = ctx.from_catch;
        match *op {
            // No-op / debug / label
            Avm2Op::Bkpt
            | Avm2Op::Nop
            | Avm2Op::Label
            | Avm2Op::Jump(_)
            | Avm2Op::ReturnVoid
            | Avm2Op::DebugLine(_)
            | Avm2Op::BkptLine(_)
            | Avm2Op::Timestamp => true,

            Avm2Op::Debug { name, .. } => {
                if name > self.abc.cpool.string_len() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("debug string index {name} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                true
            }
            Avm2Op::DebugFile(name) => {
                if name == 0 || name > self.abc.cpool.string_len() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("debugfile string index {name} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                true
            }

            Avm2Op::Dxns(str_idx) => {
                if !self.method.flags.contains(MethodFlags::SET_DXNS) {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OPCODE_CONTEXT",
                            self.uri.clone(),
                            format!("`dxns` at offset {off} requires MethodFlags::SET_DXNS (0x40)"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                if str_idx == 0 || str_idx > self.abc.cpool.string_len() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("dxns string index {str_idx} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                true
            }

            Avm2Op::DxnsLate => {
                if !self.method.flags.contains(MethodFlags::SET_DXNS) {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OPCODE_CONTEXT",
                            self.uri.clone(),
                            format!("`dxnslate` at offset {off} requires MethodFlags::SET_DXNS (0x40)"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.pop_operand(state, ctx).is_some()
            }

            Avm2Op::Throw | Avm2Op::ReturnValue | Avm2Op::Pop => {
                self.pop_operand(state, ctx).is_some()
            }

            // Conditional branches & lookupswitch
            Avm2Op::IfTrue(_) | Avm2Op::IfFalse(_) => {
                self.pop_operand(state, ctx).is_some()
            }
            Avm2Op::LookupSwitch { .. } => {
                let Some(sel_ty) = self.pop_operand(state, ctx) else {
                    return false;
                };
                if sel_ty != VerifierType::Int {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OPERAND_TYPE",
                            self.uri.clone(),
                            format!(
                                "`lookupswitch` at offset {off} requires `int` selector on stack, got {sel_ty:?}"
                            ),
                        )
                        .with_bytecode_offset(off)
                        .with_fix_hint("Insert `convert_i` before `lookupswitch`."),
                    );
                    return false;
                }
                true
            }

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
            | Avm2Op::IfStrictNe(_) => self.pop_n(state, 2, ctx),

            // Stack manipulation
            Avm2Op::Dup => {
                let Some(top) = self.pop_operand(state, ctx) else {
                    return false;
                };
                self.push_operand(state, top.clone(), ctx) && self.push_operand(state, top, ctx)
            }
            Avm2Op::Swap => {
                let Some(b) = self.pop_operand(state, ctx) else {
                    return false;
                };
                let Some(a) = self.pop_operand(state, ctx) else {
                    return false;
                };
                self.push_operand(state, b, ctx) && self.push_operand(state, a, ctx)
            }

            // Scope stack operations
            Avm2Op::PushScope | Avm2Op::PushWith => {
                let is_with = matches!(op, Avm2Op::PushWith);
                let Some(val) = self.pop_operand(state, ctx) else {
                    return false;
                };
                if matches!(
                    val,
                    VerifierType::Null | VerifierType::Void | VerifierType::Uninit
                ) {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_INVALID_SCOPE_VALUE",
                            self.uri.clone(),
                            format!("cannot push static `{val}` onto scope stack at offset {off}"),
                        )
                        .with_bytecode_offset(off)
                        .with_causal_context(build_instr_causal_context(ctx, state))
                        .with_fix_hint("Push a non-null object/activation onto the scope stack."),
                    );
                    return false;
                }
                state.scope_stack.push(ScopeEntry { ty: val, is_with });
                let depth = state.scope_stack.len() as u32;
                if depth > *self.max_observed_local_scope {
                    *self.max_observed_local_scope = depth;
                }
                if depth > self.max_local_scope_limit {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_SCOPE_OVERFLOW",
                            self.uri.clone(),
                            format!(
                                "scope depth {} (init {} + local {depth}) exceeds max_scope_depth ({}) at offset {off}",
                                self.body.init_scope_depth + depth,
                                self.body.init_scope_depth,
                                self.body.max_scope_depth
                            ),
                        )
                        .with_bytecode_offset(off)
                        .with_causal_context(build_instr_causal_context(ctx, state))
                        .with_fix_hint(format!(
                            "Increase MethodBody.max_scope_depth to at least {}.",
                            self.body.init_scope_depth + depth
                        )),
                    );
                    return false;
                }
                true
            }
            Avm2Op::PopScope => {
                if state.scope_stack.pop().is_none() {
                    let (code, hint) = if from_catch {
                        (
                            "AVM2_CATCH_SCOPE_UNBALANCED",
                            "Exception handler entry resets scope_stack to empty; restore outer scopes at catch entry before executing `popscope`.",
                        )
                    } else {
                        (
                            "AVM2_SCOPE_UNDERFLOW",
                            "Match every `popscope` with a prior `pushscope` or `pushwith`.",
                        )
                    };
                    self.diags.push(
                        Diagnostic::error(
                            code,
                            self.uri.clone(),
                            format!("scope stack underflow on `popscope` at offset {off}"),
                        )
                        .with_bytecode_offset(off)
                        .with_causal_context(build_instr_causal_context(ctx, state))
                        .with_fix_hint(hint),
                    );
                    return false;
                }
                true
            }
            Avm2Op::GetGlobalScope => {
                let ty = if self.body.init_scope_depth > 0 {
                    VerifierType::Object
                } else if let Some(first) = state.scope_stack.first() {
                    first.ty.clone()
                } else {
                    let (code, hint) = if from_catch {
                        (
                            "AVM2_CATCH_SCOPE_UNBALANCED",
                            "Exception handler entry resets scope_stack to empty; restore outer scopes before `getglobalscope` when init_scope_depth is 0.",
                        )
                    } else {
                        (
                            "AVM2_SCOPE_UNDERFLOW",
                            "Push at least one scope object before `getglobalscope` when init_scope_depth is 0.",
                        )
                    };
                    self.diags.push(
                        Diagnostic::error(
                            code,
                            self.uri.clone(),
                            format!(
                                "`getglobalscope` with empty scope chain (init_scope_depth = 0, local scope_stack = 0) at offset {off}"
                            ),
                        )
                        .with_bytecode_offset(off)
                        .with_causal_context(build_instr_causal_context(ctx, state))
                        .with_fix_hint(hint),
                    );
                    return false;
                };
                self.push_operand(state, ty, ctx)
            }
            Avm2Op::GetScopeObject(scope_idx) => {
                let sidx = usize::from(scope_idx);
                if sidx >= state.scope_stack.len() {
                    let (code, hint) = if from_catch {
                        (
                            "AVM2_CATCH_SCOPE_UNBALANCED",
                            "Exception handler entry resets scope_stack to empty; restore outer scopes (e.g. `getlocal_0; pushscope`) before accessing local scope slots via `getscopeobject`.",
                        )
                    } else {
                        (
                            "AVM2_SCOPE_UNDERFLOW",
                            "Ensure at least `index + 1` local scopes have been pushed before `getscopeobject`.",
                        )
                    };
                    self.diags.push(
                        Diagnostic::error(
                            code,
                            self.uri.clone(),
                            format!(
                                "`getscopeobject {scope_idx}` out of bounds (current local scope_stack depth is {}) at offset {off}",
                                state.scope_stack.len()
                            ),
                        )
                        .with_bytecode_offset(off)
                        .with_causal_context(build_instr_causal_context(ctx, state))
                        .with_fix_hint(hint),
                    );
                    return false;
                }
                let ty = state.scope_stack[sidx].ty.clone();
                self.push_operand(state, ty, ctx)
            }
            Avm2Op::GetOuterScope(scope_idx) => {
                if scope_idx >= self.body.init_scope_depth {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_SCOPE_UNDERFLOW",
                            self.uri.clone(),
                            format!(
                                "`getouterscope {scope_idx}` out of bounds (init_scope_depth = {}) at offset {off}",
                                self.body.init_scope_depth
                            ),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.push_operand(state, VerifierType::Object, ctx)
            }

            // Literal / constant pushes
            Avm2Op::PushNull => self.push_operand(state, VerifierType::Null, ctx),
            Avm2Op::PushUndefined => self.push_operand(state, VerifierType::Void, ctx),
            Avm2Op::PushByte(_) | Avm2Op::PushShort(_) => {
                self.push_operand(state, VerifierType::Int, ctx)
            }
            Avm2Op::PushTrue | Avm2Op::PushFalse => {
                self.push_operand(state, VerifierType::Boolean, ctx)
            }
            Avm2Op::PushNan => self.push_operand(state, VerifierType::Number, ctx),
            Avm2Op::PushFloat(_) => {
                if self.abc.major_version < 47 {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OPCODE_CONTEXT",
                            self.uri.clone(),
                            format!(
                                "`pushfloat` (0x22) is illegal in ABC {}.{} (no float pool) at offset {off}",
                                self.abc.major_version, self.abc.minor_version
                            ),
                        )
                        .with_bytecode_offset(off)
                        .with_fix_hint("Use `pushdouble` in standard AVM2 ABC 46.16."),
                    );
                    return false;
                }
                self.push_operand(state, VerifierType::Number, ctx)
            }
            Avm2Op::PushString(idx) => {
                if idx == 0 || idx > self.abc.cpool.string_len() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("pushstring index {idx} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.push_operand(state, VerifierType::String, ctx)
            }
            Avm2Op::PushInt(idx) => {
                if idx == 0 || idx > self.abc.cpool.int_len() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("pushint index {idx} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.push_operand(state, VerifierType::Int, ctx)
            }
            Avm2Op::PushUint(idx) => {
                if idx == 0 || idx > self.abc.cpool.uint_len() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("pushuint index {idx} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.push_operand(state, VerifierType::Uint, ctx)
            }
            Avm2Op::PushDouble(idx) => {
                if idx == 0 || idx > self.abc.cpool.double_len() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("pushdouble index {idx} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.push_operand(state, VerifierType::Number, ctx)
            }
            Avm2Op::PushNamespace(idx) => {
                if idx == 0 || idx > self.abc.cpool.namespace_len() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("pushnamespace index {idx} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.push_operand(state, VerifierType::Object, ctx)
            }

            // Local register instructions
            Avm2Op::GetLocal0 => {
                let Some(ty) = self.read_local(state, 0, ctx) else {
                    return false;
                };
                self.push_operand(state, ty, ctx)
            }
            Avm2Op::GetLocal1 => {
                let Some(ty) = self.read_local(state, 1, ctx) else {
                    return false;
                };
                self.push_operand(state, ty, ctx)
            }
            Avm2Op::GetLocal2 => {
                let Some(ty) = self.read_local(state, 2, ctx) else {
                    return false;
                };
                self.push_operand(state, ty, ctx)
            }
            Avm2Op::GetLocal3 => {
                let Some(ty) = self.read_local(state, 3, ctx) else {
                    return false;
                };
                self.push_operand(state, ty, ctx)
            }
            Avm2Op::GetLocal(r) => {
                let Some(ty) = self.read_local(state, r, ctx) else {
                    return false;
                };
                self.push_operand(state, ty, ctx)
            }
            Avm2Op::SetLocal0 => {
                let Some(v) = self.pop_operand(state, ctx) else {
                    return false;
                };
                self.write_local(state, 0, v, ctx)
            }
            Avm2Op::SetLocal1 => {
                let Some(v) = self.pop_operand(state, ctx) else {
                    return false;
                };
                self.write_local(state, 1, v, ctx)
            }
            Avm2Op::SetLocal2 => {
                let Some(v) = self.pop_operand(state, ctx) else {
                    return false;
                };
                self.write_local(state, 2, v, ctx)
            }
            Avm2Op::SetLocal3 => {
                let Some(v) = self.pop_operand(state, ctx) else {
                    return false;
                };
                self.write_local(state, 3, v, ctx)
            }
            Avm2Op::SetLocal(r) => {
                let Some(v) = self.pop_operand(state, ctx) else {
                    return false;
                };
                self.write_local(state, r, v, ctx)
            }
            Avm2Op::Kill(r) => self.write_local(state, r, VerifierType::Uninit, ctx),
            Avm2Op::IncLocal(r) | Avm2Op::DecLocal(r) => {
                if self.read_local(state, r, ctx).is_none() {
                    return false;
                }
                self.write_local(state, r, VerifierType::Number, ctx)
            }
            Avm2Op::IncLocalI(r) | Avm2Op::DecLocalI(r) => {
                if self.read_local(state, r, ctx).is_none() {
                    return false;
                }
                self.write_local(state, r, VerifierType::Int, ctx)
            }

            // Iteration instructions
            Avm2Op::NextName | Avm2Op::NextValue => {
                self.pop_n(state, 2, ctx) && self.push_operand(state, VerifierType::Any, ctx)
            }
            Avm2Op::HasNext => {
                self.pop_n(state, 2, ctx) && self.push_operand(state, VerifierType::Int, ctx)
            }
            Avm2Op::HasNext2 {
                object_reg,
                index_reg,
            } => {
                if self.read_local(state, object_reg, ctx).is_none() {
                    return false;
                }
                let Some(idx_ty) = self.read_local(state, index_reg, ctx) else {
                    return false;
                };
                if idx_ty != VerifierType::Int {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OPERAND_TYPE",
                            self.uri.clone(),
                            format!(
                                "`hasnext2` at offset {off} requires index_reg r{index_reg} to be `int`, got {idx_ty:?}"
                            ),
                        )
                        .with_bytecode_offset(off)
                        .with_fix_hint("Initialize/coerce the `hasnext2` index register to `int` (`pushbyte 0; setlocal` or `convert_i`)."),
                    );
                    return false;
                }
                if object_reg == index_reg {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OPCODE_CONTEXT",
                            self.uri.clone(),
                            format!(
                                "`hasnext2` at offset {off} requires distinct object_reg and index_reg (both are r{object_reg})"
                            ),
                        )
                        .with_bytecode_offset(off)
                        .with_fix_hint("Use two distinct local registers for `hasnext2`."),
                    );
                    return false;
                }
                self.write_local(state, object_reg, VerifierType::Any, ctx)
                    && self.write_local(state, index_reg, VerifierType::Int, ctx)
                    && self.push_operand(state, VerifierType::Boolean, ctx)
            }

            // Alchemy fast memory loads/stores & sign extensions
            Avm2Op::Li8 | Avm2Op::Li16 | Avm2Op::Li32 | Avm2Op::Sxi1 | Avm2Op::Sxi8 | Avm2Op::Sxi16 => {
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Int, ctx)
            }
            Avm2Op::Lf32 | Avm2Op::Lf64 => {
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Number, ctx)
            }
            Avm2Op::Lf32x4 => {
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Object, ctx)
            }
            Avm2Op::Si8 | Avm2Op::Si16 | Avm2Op::Si32 | Avm2Op::Sf32 | Avm2Op::Sf64 | Avm2Op::Sf32x4 => {
                self.pop_n(state, 2, ctx)
            }

            // Closures, calls, and object/class construction
            Avm2Op::NewFunction(method_idx) => {
                if method_idx as usize >= self.abc.methods.len() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("newfunction method_idx {method_idx} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.push_operand(state, VerifierType::Function, ctx)
            }
            Avm2Op::Call(arg_count) => {
                let Some(pop_cnt) = arg_count.checked_add(2) else {
                    return false;
                };
                self.pop_n(state, pop_cnt, ctx)
                    && self.push_operand(state, VerifierType::Any, ctx)
            }
            Avm2Op::Construct(arg_count) => {
                if !self.pop_n(state, arg_count, ctx) {
                    return false;
                }
                let Some(ctor) = self.pop_operand(state, ctx) else {
                    return false;
                };
                let res = match ctor {
                    VerifierType::Class(id) if !id.is_object() => VerifierType::Instance(id),
                    _ => VerifierType::Object,
                };
                self.push_operand(state, res, ctx)
            }
            Avm2Op::CallMethod { .. } => {
                self.emit_illegal_internal_opcode("callmethod", ctx.opcode, off)
            }
            Avm2Op::CallInterface { .. } => {
                self.emit_illegal_internal_opcode("callinterface", ctx.opcode, off)
            }
            Avm2Op::CallSuperId => {
                self.emit_illegal_internal_opcode("callsuperid", ctx.opcode, off)
            }
            Avm2Op::FindPropGlobalStrict(_) => {
                self.emit_illegal_internal_opcode("findpropglobalstrict", ctx.opcode, off)
            }
            Avm2Op::FindPropGlobal(_) => {
                self.emit_illegal_internal_opcode("findpropglobal", ctx.opcode, off)
            }
            Avm2Op::CallStatic { method, arg_count } => {
                let Some(target_m) = self.abc.methods.get(method as usize) else {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("callstatic method {method} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                };
                if !method_accepts_arg_count(target_m, arg_count) {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OPCODE_CONTEXT",
                            self.uri.clone(),
                            format!(
                                "callstatic method #{method} does not accept {arg_count} argument(s) at offset {off}"
                            ),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                let Some(pop_cnt) = arg_count.checked_add(1) else {
                    return false;
                };
                let ret_ty = self.sem.resolve_verifier_type(self.abc, target_m.return_type);
                self.pop_n(state, pop_cnt, ctx) && self.push_operand(state, ret_ty, ctx)
            }
            Avm2Op::ConstructSuper(arg_count) => {
                if !self.check_super_context("constructsuper", true, off) {
                    return false;
                }
                let Some(pop_cnt) = arg_count.checked_add(1) else {
                    return false;
                };
                self.pop_n(state, pop_cnt, ctx)
            }
            Avm2Op::CallSuper {
                multiname,
                arg_count,
            } => {
                if !self.check_super_context("callsuper", false, off) {
                    return false;
                }
                let Some(cm) = self.check_multiname_op(multiname, off, false, true) else {
                    return false;
                };
                // Stack layout: [..., receiver, (rt_ns?), (rt_name?), arg_1..arg_N]
                if !self.pop_n(state, arg_count, ctx)
                    || self.pop_runtime_multiname_parts(state, cm, ctx).is_err()
                    || self.pop_operand(state, ctx).is_none()
                {
                    return false;
                }
                self.push_operand(state, VerifierType::Any, ctx)
            }
            Avm2Op::CallProperty {
                multiname,
                arg_count,
            }
            | Avm2Op::CallPropLex {
                multiname,
                arg_count,
            } => {
                let Some(cm) = self.check_multiname_op(multiname, off, false, true) else {
                    return false;
                };
                // Stack layout: [..., receiver, (rt_ns?), (rt_name?), arg_1..arg_N]
                if !self.pop_n(state, arg_count, ctx)
                    || self.pop_runtime_multiname_parts(state, cm, ctx).is_err()
                {
                    return false;
                }
                let Some(recv_ty) = self.pop_operand(state, ctx) else {
                    return false;
                };
                let ret_ty = self
                    .refine_external_call_return_type(&recv_ty, multiname, cm)
                    .unwrap_or(VerifierType::Any);
                self.push_operand(state, ret_ty, ctx)
            }
            Avm2Op::ConstructProp {
                multiname,
                arg_count,
            } => {
                let Some(cm) = self.check_multiname_op(multiname, off, false, true) else {
                    return false;
                };
                // Stack layout: [..., receiver, (rt_ns?), (rt_name?), arg_1..arg_N]
                if !self.pop_n(state, arg_count, ctx)
                    || self.pop_runtime_multiname_parts(state, cm, ctx).is_err()
                    || self.pop_operand(state, ctx).is_none()
                {
                    return false;
                }
                let res_ty = self
                    .sem
                    .resolve_declared_class_id(self.abc, multiname)
                    .or_else(|| {
                        crate::verify::hierarchy::resolve_multiname_candidates(self.abc, multiname)
                            .into_iter()
                            .find(|cid| self.hierarchy.has_class(cid))
                    })
                    .filter(|cid| !cid.is_object())
                    .map(VerifierType::Instance)
                    .unwrap_or(VerifierType::Object);
                self.push_operand(state, res_ty, ctx)
            }
            Avm2Op::CallSuperVoid {
                multiname,
                arg_count,
            } => {
                if !self.check_super_context("callsupervoid", false, off) {
                    return false;
                }
                let Some(cm) = self.check_multiname_op(multiname, off, false, true) else {
                    return false;
                };
                // Stack layout: [..., receiver, (rt_ns?), (rt_name?), arg_1..arg_N]
                self.pop_n(state, arg_count, ctx)
                    && self.pop_runtime_multiname_parts(state, cm, ctx).is_ok()
                    && self.pop_operand(state, ctx).is_some()
            }
            Avm2Op::CallPropVoid {
                multiname,
                arg_count,
            } => {
                let Some(cm) = self.check_multiname_op(multiname, off, false, true) else {
                    return false;
                };
                // Stack layout: [..., receiver, (rt_ns?), (rt_name?), arg_1..arg_N]
                self.pop_n(state, arg_count, ctx)
                    && self.pop_runtime_multiname_parts(state, cm, ctx).is_ok()
                    && self.pop_operand(state, ctx).is_some()
            }
            Avm2Op::ApplyType(arg_count) => {
                let Some(pop_cnt) = arg_count.checked_add(1) else {
                    return false;
                };
                self.pop_n(state, pop_cnt, ctx)
                    && self.push_operand(state, VerifierType::Object, ctx)
            }
            Avm2Op::NewObject(pair_count) => {
                let Some(pop_cnt) = pair_count.checked_mul(2) else {
                    return false;
                };
                self.pop_n(state, pop_cnt, ctx)
                    && self.push_operand(state, VerifierType::Object, ctx)
            }
            Avm2Op::NewArray(arg_count) => {
                self.pop_n(state, arg_count, ctx)
                    && self.push_operand(
                        state,
                        VerifierType::Instance(ResolvedClassId::array()),
                        ctx,
                    )
            }
            Avm2Op::NewActivation => {
                if !self.method.flags.contains(MethodFlags::NEED_ACTIVATION) {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_OPCODE_CONTEXT",
                            self.uri.clone(),
                            format!(
                                "`newactivation` at offset {off} requires MethodFlags::NEED_ACTIVATION (0x02)"
                            ),
                        )
                        .with_bytecode_offset(off)
                        .with_fix_hint("Set NEED_ACTIVATION on MethodInfo.flags."),
                    );
                    return false;
                }
                state.has_activation = true;
                self.push_operand(state, VerifierType::Activation, ctx)
            }
            Avm2Op::NewClass(class_idx) => {
                let Some(inst) = self.abc.instances.get(class_idx as usize) else {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("newclass index {class_idx} out of bounds at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                };
                let is_interface = inst
                    .flags
                    .contains(crate::types::InstanceFlags::CLASS_INTERFACE);
                let captured_depth = self
                    .body
                    .init_scope_depth
                    .saturating_add(state.scope_stack.len() as u32);
                if state.scope_stack.is_empty()
                    || (!is_interface && inst.super_name != 0 && captured_depth < 2)
                {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_SCOPE_UNDERFLOW",
                            self.uri.clone(),
                            format!(
                                "`newclass {class_idx}` at offset {off} requires active outer/ancestor scope stack (local_scope={}, total_captured={captured_depth})",
                                state.scope_stack.len()
                            ),
                        )
                        .with_bytecode_offset(off)
                        .with_causal_context(build_instr_causal_context(ctx, state))
                        .with_fix_hint(
                            "Push global scope (`getlocal_0; pushscope`) and all ancestor classes onto the scope stack before `newclass`.",
                        ),
                    );
                    return false;
                }
                if self.mode == LimitMode::Strict && !is_interface {
                    if let Some(cls_info) = self.abc.classes.get(class_idx as usize) {
                        if let (Some((_, cbody)), Some((_, ibody))) = (
                            self.abc.body_for_method(cls_info.cinit),
                            self.abc.body_for_method(inst.iinit),
                        ) {
                            if ibody.init_scope_depth <= cbody.init_scope_depth {
                                self.diags.push(
                                    Diagnostic::error(
                                        "AVM2_SCOPE_MISMATCH",
                                        self.uri.clone(),
                                        format!(
                                            "`newclass {class_idx}` at offset {off}: instance iinit init_scope_depth ({}) must exceed class cinit init_scope_depth ({})",
                                            ibody.init_scope_depth, cbody.init_scope_depth
                                        ),
                                    )
                                    .with_bytecode_offset(off)
                                    .with_fix_hint(
                                        "Set cinit.init_scope_depth = 2 + super_depth and iinit.init_scope_depth = 3 + super_depth.",
                                    ),
                                );
                                return false;
                            }
                        }
                    }
                }
                if self.pop_operand(state, ctx).is_none() {
                    return false;
                }
                let ty = self
                    .sem
                    .resolve_class_id(self.abc, inst.name)
                    .map(VerifierType::Class)
                    .unwrap_or(VerifierType::Object);
                self.push_operand(state, ty, ctx)
            }
            Avm2Op::NewCatch(exc_idx) => {
                if exc_idx as usize >= self.body.exceptions.len() {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!(
                                "newcatch exception index {exc_idx} out of bounds (exceptions.len() = {}) at offset {off}",
                                self.body.exceptions.len()
                            ),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.push_operand(state, VerifierType::Object, ctx)
            }

            // Lexical & property access
            Avm2Op::FindPropStrict(mn) | Avm2Op::FindProperty(mn) => {
                let Some(cm) = self.check_multiname_op(mn, off, false, false) else {
                    return false;
                };
                // Stack layout: [..., (rt_ns?), (rt_name?)]
                self.pop_runtime_multiname_parts(state, cm, ctx).is_ok()
                    && self.push_operand(state, VerifierType::Object, ctx)
            }
            Avm2Op::FindDef(mn) => {
                if self.check_multiname_op(mn, off, true, true).is_none() {
                    return false;
                }
                self.push_operand(state, VerifierType::Object, ctx)
            }
            Avm2Op::GetLex(mn) => {
                if self.check_multiname_op(mn, off, true, false).is_none() {
                    return false;
                }
                let ty = self
                    .sem
                    .resolve_declared_class_id(self.abc, mn)
                    .or_else(|| {
                        crate::verify::hierarchy::resolve_multiname_candidates(self.abc, mn)
                            .into_iter()
                            .find(|cid| self.hierarchy.has_class(cid))
                    })
                    .map(VerifierType::Class)
                    .unwrap_or(VerifierType::Any);
                self.push_operand(state, ty, ctx)
            }
            Avm2Op::GetSuper(mn) => {
                if !self.check_super_context("getsuper", false, off) {
                    return false;
                }
                let Some(cm) = self.check_multiname_op(mn, off, false, true) else {
                    return false;
                };
                // Stack layout: [..., receiver, (rt_ns?), (rt_name?)]
                self.pop_runtime_multiname_parts(state, cm, ctx).is_ok()
                    && self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Any, ctx)
            }
            Avm2Op::GetProperty(mn) => {
                let Some(cm) = self.check_multiname_op(mn, off, false, false) else {
                    return false;
                };
                // Stack layout: [..., object, (rt_ns?), (rt_name?)]
                let Ok(rt_name_ty) = self.pop_runtime_multiname_parts(state, cm, ctx) else {
                    return false;
                };
                let Some(obj_ty) = self.pop_operand(state, ctx) else {
                    return false;
                };
                let res_ty = match &obj_ty {
                    VerifierType::Vector(elem)
                        if cm.is_multiname_l
                            && matches!(rt_name_ty, Some(VerifierType::Int | VerifierType::Uint)) =>
                    {
                        (**elem).clone()
                    }
                    _ => self
                        .refine_external_property_type(&obj_ty, mn, cm)
                        .unwrap_or(VerifierType::Any),
                };
                self.push_operand(state, res_ty, ctx)
            }
            Avm2Op::GetDescendants(mn) => {
                let Some(cm) = self.check_multiname_op(mn, off, false, false) else {
                    return false;
                };
                // Stack layout: [..., object, (rt_ns?), (rt_name?)]
                self.pop_runtime_multiname_parts(state, cm, ctx).is_ok()
                    && self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Any, ctx)
            }
            Avm2Op::SetSuper(mn) => {
                if !self.check_super_context("setsuper", false, off) {
                    return false;
                }
                let Some(cm) = self.check_multiname_op(mn, off, false, true) else {
                    return false;
                };
                // Exact AVM2 stack layout: [..., receiver, (rt_ns?), (rt_name?), value]
                self.pop_operand(state, ctx).is_some()
                    && self.pop_runtime_multiname_parts(state, cm, ctx).is_ok()
                    && self.pop_operand(state, ctx).is_some()
            }
            Avm2Op::SetProperty(mn) => {
                let Some(cm) = self.check_multiname_op(mn, off, false, false) else {
                    return false;
                };
                // Exact AVM2 stack layout: [..., object, (rt_ns?), (rt_name?), value]
                if self.pop_operand(state, ctx).is_none()
                    || self.pop_runtime_multiname_parts(state, cm, ctx).is_err()
                {
                    return false;
                }
                let Some(obj_ty) = self.pop_operand(state, ctx) else {
                    return false;
                };
                if !cm.has_rt_ns
                    && !cm.has_rt_name
                    && self.is_early_bound_local_const_property(&obj_ty, mn)
                {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_ILLEGAL_CONST_WRITE",
                            self.uri.clone(),
                            format!(
                                "`setproperty` on read-only `Trait_Const` (multiname #{mn}) at offset {off} throws ReferenceError #1074 in avmplus"
                            ),
                        )
                        .with_bytecode_offset(off)
                        .with_fix_hint("Use `initproperty` (0x68) inside `iinit`/`cinit`/`sinit` to initialize a `const` slot."),
                    );
                    return false;
                }
                true
            }
            Avm2Op::InitProperty(mn) => {
                let Some(cm) = self.check_multiname_op(mn, off, false, false) else {
                    return false;
                };
                // Exact AVM2 stack layout: [..., object, (rt_ns?), (rt_name?), value]
                self.pop_operand(state, ctx).is_some()
                    && self.pop_runtime_multiname_parts(state, cm, ctx).is_ok()
                    && self.pop_operand(state, ctx).is_some()
            }
            Avm2Op::DeleteProperty(mn) => {
                let Some(cm) = self.check_multiname_op(mn, off, false, false) else {
                    return false;
                };
                // Stack layout: [..., object, (rt_ns?), (rt_name?)]
                self.pop_runtime_multiname_parts(state, cm, ctx).is_ok()
                    && self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Boolean, ctx)
            }
            Avm2Op::GetSlot(slot_idx) => {
                if slot_idx == 0 {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("getslot index 0 is invalid (slots are 1-based) at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                let Some(obj_ty) = self.pop_operand(state, ctx) else {
                    return false;
                };
                let res_ty = match &obj_ty {
                    VerifierType::Activation => {
                        let Some((slot_ty, _)) = self.activation_slots.get(&slot_idx) else {
                            self.diags.push(
                                Diagnostic::error(
                                    "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                                    self.uri.clone(),
                                    format!(
                                        "getslot index {slot_idx} out of bounds on activation object (slot_count={}) at offset {off}",
                                        self.activation_slots.len()
                                    ),
                                )
                                .with_bytecode_offset(off),
                            );
                            return false;
                        };
                        slot_ty.clone()
                    }
                    VerifierType::Any
                    | VerifierType::Null
                    | VerifierType::Void
                    | VerifierType::Uninit
                    | VerifierType::Int
                    | VerifierType::Uint
                    | VerifierType::Number
                    | VerifierType::Boolean
                    | VerifierType::String
                    | VerifierType::Function
                    | VerifierType::Vector(_) => {
                        self.diags.push(
                            Diagnostic::error(
                                "AVM2_ILLEGAL_EARLY_BINDING",
                                self.uri.clone(),
                                format!(
                                    "`getslot {slot_idx}` on non-slot receiver {obj_ty:?} at offset {off} triggers VerifyError #1051 in avmplus"
                                ),
                            )
                            .with_bytecode_offset(off),
                        );
                        return false;
                    }
                    VerifierType::Class(cid) => {
                        match self.lookup_local_class_slot(cid, true, slot_idx) {
                            Some(Ok((ty, _))) => ty,
                            Some(Err(max_slots)) => {
                                self.diags.push(
                                    Diagnostic::error(
                                        "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                                        self.uri.clone(),
                                        format!(
                                            "getslot index {slot_idx} exceeds static slot count ({max_slots}) on class `{cid}` at offset {off}"
                                        ),
                                    )
                                    .with_bytecode_offset(off),
                                );
                                return false;
                            }
                            None => VerifierType::Any,
                        }
                    }
                    VerifierType::Instance(cid) => {
                        match self.lookup_local_instance_slot_full_chain(cid, slot_idx) {
                            Some(Ok((ty, _))) => ty,
                            Some(Err(max_slots)) => {
                                self.diags.push(
                                    Diagnostic::error(
                                        "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                                        self.uri.clone(),
                                        format!(
                                            "getslot index {slot_idx} exceeds instance slot count ({max_slots}) on class `{cid}` at offset {off}"
                                        ),
                                    )
                                    .with_bytecode_offset(off),
                                );
                                return false;
                            }
                            None => VerifierType::Any,
                        }
                    }
                    VerifierType::Object => VerifierType::Any,
                };
                self.push_operand(state, res_ty, ctx)
            }
            Avm2Op::SetSlot(slot_idx) => {
                if slot_idx == 0 {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("setslot index 0 is invalid (slots are 1-based) at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                let Some(_val_ty) = self.pop_operand(state, ctx) else {
                    return false;
                };
                let Some(obj_ty) = self.pop_operand(state, ctx) else {
                    return false;
                };
                match &obj_ty {
                    VerifierType::Activation => {
                        let Some((_, is_const)) = self.activation_slots.get(&slot_idx) else {
                            self.diags.push(
                                Diagnostic::error(
                                    "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                                    self.uri.clone(),
                                    format!(
                                        "setslot index {slot_idx} out of bounds on activation object (slot_count={}) at offset {off}",
                                        self.activation_slots.len()
                                    ),
                                )
                                .with_bytecode_offset(off),
                            );
                            return false;
                        };
                        if *is_const {
                            self.diags.push(
                                Diagnostic::error(
                                    "AVM2_ILLEGAL_CONST_WRITE",
                                    self.uri.clone(),
                                    format!(
                                        "`setslot {slot_idx}` writes to read-only `const` activation slot at offset {off}"
                                    ),
                                )
                                .with_bytecode_offset(off),
                            );
                            return false;
                        }
                    }
                    VerifierType::Any
                    | VerifierType::Null
                    | VerifierType::Void
                    | VerifierType::Uninit
                    | VerifierType::Int
                    | VerifierType::Uint
                    | VerifierType::Number
                    | VerifierType::Boolean
                    | VerifierType::String
                    | VerifierType::Function
                    | VerifierType::Vector(_) => {
                        self.diags.push(
                            Diagnostic::error(
                                "AVM2_ILLEGAL_EARLY_BINDING",
                                self.uri.clone(),
                                format!(
                                    "`setslot {slot_idx}` on non-slot receiver {obj_ty:?} at offset {off} triggers VerifyError #1051 in avmplus"
                                ),
                            )
                            .with_bytecode_offset(off),
                        );
                        return false;
                    }
                    VerifierType::Class(cid) => {
                        match self.lookup_local_class_slot(cid, true, slot_idx) {
                            Some(Ok((_, true))) => {
                                self.diags.push(
                                    Diagnostic::error(
                                        "AVM2_ILLEGAL_CONST_WRITE",
                                        self.uri.clone(),
                                        format!(
                                            "`setslot {slot_idx}` writes to read-only static `const` slot on `{cid}` at offset {off}"
                                        ),
                                    )
                                    .with_bytecode_offset(off),
                                );
                                return false;
                            }
                            Some(Err(max_slots)) => {
                                self.diags.push(
                                    Diagnostic::error(
                                        "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                                        self.uri.clone(),
                                        format!(
                                            "setslot index {slot_idx} exceeds static slot count ({max_slots}) on class `{cid}` at offset {off}"
                                        ),
                                    )
                                    .with_bytecode_offset(off),
                                );
                                return false;
                            }
                            _ => {}
                        }
                    }
                    VerifierType::Instance(cid) => {
                        match self.lookup_local_instance_slot_full_chain(cid, slot_idx) {
                            Some(Ok((_, true))) => {
                                if !matches!(self.owner, MethodOwner::InstanceCtor(ref oc) if oc == cid) {
                                    self.diags.push(
                                        Diagnostic::error(
                                            "AVM2_ILLEGAL_CONST_WRITE",
                                            self.uri.clone(),
                                            format!(
                                                "`setslot {slot_idx}` writes to read-only instance `const` slot on `{cid}` at offset {off}"
                                            ),
                                        )
                                        .with_bytecode_offset(off),
                                    );
                                    return false;
                                }
                            }
                            Some(Err(max_slots)) => {
                                self.diags.push(
                                    Diagnostic::error(
                                        "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                                        self.uri.clone(),
                                        format!(
                                            "setslot index {slot_idx} exceeds instance slot count ({max_slots}) on class `{cid}` at offset {off}"
                                        ),
                                    )
                                    .with_bytecode_offset(off),
                                );
                                return false;
                            }
                            _ => {}
                        }
                    }
                    VerifierType::Object => {}
                }
                true
            }
            Avm2Op::GetGlobalSlot(slot_idx) => {
                if slot_idx == 0 {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("getglobalslot index 0 is invalid at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.push_operand(state, VerifierType::Any, ctx)
            }
            Avm2Op::SetGlobalSlot(slot_idx) => {
                if slot_idx == 0 {
                    self.diags.push(
                        Diagnostic::error(
                            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
                            self.uri.clone(),
                            format!("setglobalslot index 0 is invalid at offset {off}"),
                        )
                        .with_bytecode_offset(off),
                    );
                    return false;
                }
                self.pop_operand(state, ctx).is_some()
            }

            // Conversions & coercions
            Avm2Op::ConvertS | Avm2Op::EscXElem | Avm2Op::EscXAttr | Avm2Op::CoerceS | Avm2Op::TypeOf => {
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::String, ctx)
            }
            Avm2Op::ConvertI | Avm2Op::CoerceI | Avm2Op::BitNot | Avm2Op::IncrementI | Avm2Op::DecrementI | Avm2Op::NegateI => {
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Int, ctx)
            }
            Avm2Op::ConvertU | Avm2Op::CoerceU => {
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Uint, ctx)
            }
            Avm2Op::ConvertD | Avm2Op::CoerceD | Avm2Op::ConvertF | Avm2Op::Unplus | Avm2Op::Negate | Avm2Op::Increment | Avm2Op::Decrement => {
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Number, ctx)
            }
            Avm2Op::ConvertB | Avm2Op::CoerceB | Avm2Op::Not => {
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Boolean, ctx)
            }
            Avm2Op::ConvertO | Avm2Op::CoerceO | Avm2Op::ConvertF4 => {
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Object, ctx)
            }
            Avm2Op::CheckFilter => {
                let Some(v) = self.pop_operand(state, ctx) else {
                    return false;
                };
                self.push_operand(state, v, ctx)
            }
            Avm2Op::CoerceA => {
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Any, ctx)
            }
            Avm2Op::Coerce(mn) => {
                if !self.check_type_multiname_op(mn, "coerce", off) {
                    return false;
                }
                let ty = self.sem.resolve_verifier_type(self.abc, mn);
                self.pop_operand(state, ctx).is_some() && self.push_operand(state, ty, ctx)
            }
            Avm2Op::AsType(mn) => {
                if !self.check_type_multiname_op(mn, "astype", off) {
                    return false;
                }
                let target = self.sem.resolve_verifier_type(self.abc, mn);
                // `astype` yields `null` on failure, so non-nullable primitives widen to `Object`
                let res = if target.is_nullable() {
                    target
                } else {
                    VerifierType::Object
                };
                self.pop_operand(state, ctx).is_some() && self.push_operand(state, res, ctx)
            }
            Avm2Op::AsTypeLate => {
                let Some(class_val) = self.pop_operand(state, ctx) else {
                    return false;
                };
                if self.pop_operand(state, ctx).is_none() {
                    return false;
                }
                let res = match class_val {
                    VerifierType::Class(id) if !id.is_object() => VerifierType::Instance(id),
                    _ => VerifierType::Any,
                };
                self.push_operand(state, res, ctx)
            }
            Avm2Op::IsType(mn) => {
                if !self.check_type_multiname_op(mn, "istype", off) {
                    return false;
                }
                self.pop_operand(state, ctx).is_some()
                    && self.push_operand(state, VerifierType::Boolean, ctx)
            }

            // Binary arithmetic, bitwise, relational, type tests
            Avm2Op::Add => {
                let Some(rhs) = self.pop_operand(state, ctx) else {
                    return false;
                };
                let Some(lhs) = self.pop_operand(state, ctx) else {
                    return false;
                };
                let res = if lhs == VerifierType::String && rhs == VerifierType::String {
                    VerifierType::String
                } else if lhs.is_numeric() && rhs.is_numeric() {
                    VerifierType::Number
                } else {
                    VerifierType::Any
                };
                self.push_operand(state, res, ctx)
            }
            Avm2Op::Subtract | Avm2Op::Multiply | Avm2Op::Divide | Avm2Op::Modulo => {
                self.pop_n(state, 2, ctx) && self.push_operand(state, VerifierType::Number, ctx)
            }
            Avm2Op::LShift
            | Avm2Op::RShift
            | Avm2Op::BitAnd
            | Avm2Op::BitOr
            | Avm2Op::BitXor
            | Avm2Op::AddI
            | Avm2Op::SubtractI
            | Avm2Op::MultiplyI => {
                self.pop_n(state, 2, ctx) && self.push_operand(state, VerifierType::Int, ctx)
            }
            Avm2Op::URShift => {
                self.pop_n(state, 2, ctx) && self.push_operand(state, VerifierType::Uint, ctx)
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
                self.pop_n(state, 2, ctx) && self.push_operand(state, VerifierType::Boolean, ctx)
            }
        }
    }

    fn multiname_static_prop_name(&self, mn_idx: u32, cm: CheckedMultiname) -> Option<&str> {
        if cm.has_rt_ns || cm.has_rt_name || cm.is_multiname_l || mn_idx == 0 {
            return None;
        }
        let mn = self.abc.cpool.get_multiname(mn_idx).ok()??;
        let name_idx = match mn {
            MultinameInfo::QName { name, .. } | MultinameInfo::Multiname { name, .. } => *name,
            _ => return None,
        };
        self.abc
            .cpool
            .get_string(name_idx)
            .ok()?
            .map(|s| s.as_str())
    }

    fn refine_external_property_type(
        &self,
        recv_ty: &VerifierType,
        mn_idx: u32,
        cm: CheckedMultiname,
    ) -> Option<VerifierType> {
        let name = self.multiname_static_prop_name(mn_idx, cm)?;
        let (cid, is_static) = match recv_ty {
            VerifierType::Instance(id) => (id, false),
            VerifierType::Class(id) => (id, true),
            _ => return None,
        };
        let lookup = self.hierarchy.resolve_member(cid, name, is_static)?;
        if matches!(lookup.read_type, VerifierType::Void | VerifierType::Uninit) {
            None
        } else {
            Some(lookup.read_type)
        }
    }

    fn refine_external_call_return_type(
        &self,
        recv_ty: &VerifierType,
        mn_idx: u32,
        cm: CheckedMultiname,
    ) -> Option<VerifierType> {
        let name = self.multiname_static_prop_name(mn_idx, cm)?;
        let (cid, is_static) = match recv_ty {
            VerifierType::Instance(id) => (id, false),
            VerifierType::Class(id) => (id, true),
            _ => return None,
        };
        let lookup = self.hierarchy.resolve_member(cid, name, is_static)?;
        if lookup.primary_sig.kind != crate::builtins::ExternalMemberKind::Method {
            return None;
        }
        let ret = lookup.primary_sig.value_or_return_type;
        if matches!(ret, VerifierType::Void | VerifierType::Uninit) {
            None
        } else {
            Some(ret)
        }
    }
}
