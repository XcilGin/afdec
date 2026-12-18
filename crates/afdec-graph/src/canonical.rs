//! Constant-Pool-Index-Insensitive Canonical Semantic Fingerprints & Independent
//! `edit -> emit_swf -> re-parse -> semantic graph compare` Round-Trip Verification Channel
//! (`docs/review-2026-12-13.md` P0-3).
//!
//! While `abc_hash` / `MovieSnapshot::entity_hashes` intentionally preserve raw constant-pool
//! indices as fast per-revision optimistic-lock fingerprints (`expected_hash`), [`canonical`](self)
//! provides semantic fingerprints that are **100% invariant to constant-pool `u30` index reordering
//! and pool compaction** (retaining intra-pool equivalence-class distinction solely for
//! `NamespaceKind::PrivateNs`), along with [`verify_roundtrip_equivalence`] to verify end-to-end
//! persistence fidelity across symbols, timelines, visuals, assets, code units, and `XrefGraph`.

use crate::diff::EntityFingerprintKind;
use crate::error::GraphError;
use crate::movie::MovieSnapshot;
use crate::symbol::SymbolKind;
use crate::timeline::{TimelineModel, TimelineTrack};
use crate::visual::VgFormat;
use crate::workspace::{ExternalUrlResolution, WorkspaceGraph};
use crate::xref::{collect_entry_reachable_pcs, find_movie_fallback_cpool, XrefEdge, XrefNodeId};
use afdec_avm1::action::{Action, opcode as avm1_op, PushValue, TryCatchTarget};
use afdec_avm1::cfg::ClusterEntryKind;
use afdec_avm1::string::Avm1String;
use afdec_avm2::codec::{write_abc_to_swf, AbcEmitOptions};
use afdec_avm2::lift::extract_qname_parts;
use afdec_avm2::op::{
    decode_instructions, Avm2Op, RelocCode, RelocInstr, RelocLabel, RelocTarget,
};
use afdec_avm2::{
    AbcFileSnapshot, ConstantKind, ConstantPool, InstanceFlags, MethodInfo, MultinameInfo,
    NamespaceKind, TraitData, TraitInfo,
};
use afdec_core::{AfdecUri, As2UnitId, CharacterId, MovieId, Rect, SymbolUri};
use afdec_swf::{
    decompress_zlib_payload, emit_swf, verify_container, EmitOptions, TagPayload, TypedTag,
};
use blake3::Hasher;
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Canonical semantic fingerprint of a single URI-addressable entity in a [`WorkspaceGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CanonicalEntityFingerprint {
    pub uri: AfdecUri,
    pub kind: EntityFingerprintKind,
    pub canonical_hash: String,
}

/// High-level semantic category of a round-trip verification mismatch.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RoundtripMismatchCategory {
    MovieHeader,
    SymbolTable,
    Timeline,
    VisualOrAsset,
    CodeFingerprint,
    XrefEdgeSet,
}

/// Pinpointed semantic discrepancy between an in-memory [`WorkspaceGraph`] and its freshly
/// emitted-and-reparsed `.swf` counterpart.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RoundtripMismatch {
    pub uri: String,
    pub field: String,
    pub category: RoundtripMismatchCategory,
    pub expected: String,
    pub actual: String,
}

/// Structured report produced by [`verify_roundtrip_equivalence`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RoundtripEquivalenceReport {
    pub ok: bool,
    pub checked_movies: usize,
    pub checked_symbols: usize,
    pub checked_timelines: usize,
    pub checked_code_units: usize,
    pub checked_xref_edges: usize,
    pub mismatches: Vec<RoundtripMismatch>,
}

// ============================================================================
// 1. AVM2 Constant-Pool-Order-Insensitive Canonical Fingerprints
// ============================================================================

/// Assigns deterministic 0-based equivalence-class ordinals to distinct `NamespaceKind::PrivateNs`
/// constant-pool slots encountered in canonical traversal order, keeping `PrivateNs` collisions
/// distinct while eliminating sensitivity to raw `u30` pool positions.
#[derive(Default)]
struct PrivateNsNormalizer {
    seen: FxHashMap<u32, u32>,
}

impl PrivateNsNormalizer {
    #[inline]
    fn ordinal(&mut self, ns_idx: u32) -> u32 {
        let next = self.seen.len() as u32;
        *self.seen.entry(ns_idx).or_insert(next)
    }
}

/// Computes a 64-hex `blake3` canonical semantic fingerprint of an AVM2 method that is 100%
/// invariant to constant-pool `u30` index reordering and pool compaction (`compact_pools: true`).
pub fn canonical_as3_method_fingerprint(abc: &AbcFileSnapshot, method_idx: u32) -> String {
    let mut h = Hasher::new();
    h.update(b"afdec.canon.as3.method.v1:");
    let mut pns = PrivateNsNormalizer::default();
    let mut visited = FxHashSet::default();
    visited.insert(method_idx);
    hash_canon_as3_method_inner(&mut h, abc, method_idx, &mut pns, &mut visited);
    h.finalize().to_hex().to_string()
}

/// Computes a 64-hex `blake3` canonical semantic fingerprint of an AVM2 class/interface (`class_idx`)
/// that is 100% invariant to constant-pool `u30` index reordering while preserving intra-class
/// `NamespaceKind::PrivateNs` slot equivalence classes.
pub fn canonical_as3_class_fingerprint(
    abc: &AbcFileSnapshot,
    class_idx: usize,
) -> Option<String> {
    if class_idx >= abc.instances.len() || class_idx >= abc.classes.len() {
        return None;
    }
    let inst = &abc.instances[class_idx];
    let cls = &abc.classes[class_idx];
    let pool = &abc.cpool;

    let mut h = Hasher::new();
    h.update(b"afdec.canon.as3.class.v1:");
    let mut pns = PrivateNsNormalizer::default();

    hash_canon_multiname(&mut h, pool, inst.name, &mut pns, 0);
    h.update(&[inst.flags.0]);
    if inst.flags.contains(InstanceFlags::CLASS_PROTECTED_NS) {
        if let Some(pns_idx) = inst.protected_ns {
            h.update(&[1]);
            hash_canon_namespace(&mut h, pool, pns_idx, &mut pns);
        } else {
            h.update(&[0]);
        }
    } else {
        h.update(&[0]);
    }
    hash_canon_multiname(&mut h, pool, inst.super_name, &mut pns, 0);
    h.update(&(inst.interfaces.len() as u64).to_le_bytes());
    for &iface in &inst.interfaces {
        hash_canon_multiname(&mut h, pool, iface, &mut pns, 0);
    }

    h.update(b"iinit:");
    let mut visited_iinit = FxHashSet::default();
    visited_iinit.insert(inst.iinit);
    hash_canon_as3_method_inner(&mut h, abc, inst.iinit, &mut pns, &mut visited_iinit);

    h.update(b"cinit:");
    let mut visited_cinit = FxHashSet::default();
    visited_cinit.insert(cls.cinit);
    hash_canon_as3_method_inner(&mut h, abc, cls.cinit, &mut pns, &mut visited_cinit);

    h.update(&(inst.traits.len() as u64).to_le_bytes());
    for tr in &inst.traits {
        hash_canon_trait(&mut h, abc, false, tr, &mut pns);
    }
    h.update(&(cls.traits.len() as u64).to_le_bytes());
    for tr in &cls.traits {
        hash_canon_trait(&mut h, abc, true, tr, &mut pns);
    }

    Some(h.finalize().to_hex().to_string())
}

fn canonical_as3_script_fingerprint(abc: &AbcFileSnapshot, script_idx: usize) -> Option<String> {
    let scr = abc.scripts.get(script_idx)?;
    let mut h = Hasher::new();
    h.update(b"afdec.canon.as3.script.v1:");
    let mut pns = PrivateNsNormalizer::default();
    let mut visited = FxHashSet::default();
    visited.insert(scr.init);
    hash_canon_as3_method_inner(&mut h, abc, scr.init, &mut pns, &mut visited);
    h.update(&(scr.traits.len() as u64).to_le_bytes());
    for tr in &scr.traits {
        hash_canon_trait(&mut h, abc, true, tr, &mut pns);
    }
    Some(h.finalize().to_hex().to_string())
}

fn hash_canon_string(h: &mut Hasher, pool: &ConstantPool, id: u32) {
    if id == 0 {
        h.update(&[0]);
        return;
    }
    match pool.get_string(id) {
        Ok(Some(s)) => {
            h.update(&[1]);
            h.update(&(s.byte_len() as u64).to_le_bytes());
            h.update(s.raw_bytes());
        }
        _ => {
            h.update(&[0xFF]);
            h.update(&id.to_le_bytes());
        }
    }
}

fn hash_canon_namespace(
    h: &mut Hasher,
    pool: &ConstantPool,
    id: u32,
    pns: &mut PrivateNsNormalizer,
) {
    if id == 0 {
        h.update(&[0]);
        return;
    }
    match pool.get_namespace(id) {
        Ok(Some(ns)) => {
            if ns.kind == NamespaceKind::PrivateNs {
                let ord = pns.ordinal(id);
                h.update(&[1, ns.kind as u8]);
                hash_canon_string(h, pool, ns.name);
                h.update(&ord.to_le_bytes());
            } else {
                h.update(&[2, ns.kind as u8]);
                hash_canon_string(h, pool, ns.name);
            }
        }
        _ => {
            h.update(&[0xFF]);
            h.update(&id.to_le_bytes());
        }
    }
}

fn hash_canon_constant(
    h: &mut Hasher,
    pool: &ConstantPool,
    kind: ConstantKind,
    id: u32,
    pns: &mut PrivateNsNormalizer,
) {
    h.update(&[kind as u8]);
    match kind {
        ConstantKind::Int => {
            let v = if id == 0 {
                0
            } else {
                pool.get_int(id).unwrap_or(0)
            };
            h.update(&v.to_le_bytes());
        }
        ConstantKind::Uint => {
            let v = if id == 0 {
                0
            } else {
                pool.get_uint(id).unwrap_or(0)
            };
            h.update(&v.to_le_bytes());
        }
        ConstantKind::Double => {
            let bits = if id == 0 {
                0
            } else {
                pool.get_double_bits(id).unwrap_or(0)
            };
            h.update(&bits.to_le_bytes());
        }
        ConstantKind::Utf8 => hash_canon_string(h, pool, id),
        ConstantKind::PrivateNs
        | ConstantKind::Namespace
        | ConstantKind::PackageNamespace
        | ConstantKind::PackageInternalNs
        | ConstantKind::ProtectedNamespace
        | ConstantKind::ExplicitNamespace
        | ConstantKind::StaticProtectedNs => hash_canon_namespace(h, pool, id, pns),
        ConstantKind::Float => {
            h.update(&id.to_le_bytes());
        }
        ConstantKind::Undefined | ConstantKind::False | ConstantKind::True | ConstantKind::Null => {
        }
    }
}

fn hash_canon_multiname(
    h: &mut Hasher,
    pool: &ConstantPool,
    id: u32,
    pns: &mut PrivateNsNormalizer,
    depth: u8,
) {
    if id == 0 {
        h.update(&[0]);
        return;
    }
    if depth > 16 {
        h.update(&[0xFE]);
        return;
    }
    let Ok(Some(mn)) = pool.get_multiname(id) else {
        h.update(&[0xFF]);
        h.update(&id.to_le_bytes());
        return;
    };
    h.update(&[1, mn.kind_byte()]);
    match mn {
        MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } => {
            hash_canon_namespace(h, pool, *ns, pns);
            hash_canon_string(h, pool, *name);
        }
        MultinameInfo::RTQName { name } | MultinameInfo::RTQNameA { name } => {
            hash_canon_string(h, pool, *name);
        }
        MultinameInfo::RTQNameL | MultinameInfo::RTQNameLA => {}
        MultinameInfo::Multiname { name, ns_set } | MultinameInfo::MultinameA { name, ns_set } => {
            hash_canon_string(h, pool, *name);
            if let Ok(Some(set)) = pool.get_ns_set(*ns_set) {
                h.update(&[1]);
                h.update(&(set.as_slice().len() as u64).to_le_bytes());
                for &ns in set.as_slice() {
                    hash_canon_namespace(h, pool, ns, pns);
                }
            } else {
                h.update(&[0]);
            }
        }
        MultinameInfo::MultinameL { ns_set } | MultinameInfo::MultinameLA { ns_set } => {
            if let Ok(Some(set)) = pool.get_ns_set(*ns_set) {
                h.update(&[1]);
                h.update(&(set.as_slice().len() as u64).to_le_bytes());
                for &ns in set.as_slice() {
                    hash_canon_namespace(h, pool, ns, pns);
                }
            } else {
                h.update(&[0]);
            }
        }
        MultinameInfo::TypeName { qname, params } => {
            hash_canon_multiname(h, pool, *qname, pns, depth + 1);
            h.update(&(params.len() as u64).to_le_bytes());
            for &p in params {
                hash_canon_multiname(h, pool, p, pns, depth + 1);
            }
        }
    }
}

fn hash_canon_method_sig(
    h: &mut Hasher,
    pool: &ConstantPool,
    m: &MethodInfo,
    pns: &mut PrivateNsNormalizer,
) {
    hash_canon_multiname(h, pool, m.return_type, pns, 0);
    h.update(&[m.flags.0]);
    h.update(&(m.param_types.len() as u64).to_le_bytes());
    for &pt in &m.param_types {
        hash_canon_multiname(h, pool, pt, pns, 0);
    }
    match &m.options {
        Some(opts) => {
            h.update(&[1]);
            h.update(&(opts.len() as u64).to_le_bytes());
            for opt in opts {
                hash_canon_constant(h, pool, opt.kind, opt.val, pns);
            }
        }
        None => {
            h.update(&[0]);
        }
    }
    match &m.param_names {
        Some(names) => {
            h.update(&[1]);
            h.update(&(names.len() as u64).to_le_bytes());
            for &nid in names {
                hash_canon_string(h, pool, nid);
            }
        }
        None => {
            h.update(&[0]);
        }
    }
}

fn hash_canon_trait(
    h: &mut Hasher,
    abc: &AbcFileSnapshot,
    is_static: bool,
    tr: &TraitInfo,
    pns: &mut PrivateNsNormalizer,
) {
    let pool = &abc.cpool;
    h.update(&[u8::from(is_static), tr.data.kind_nibble(), tr.attr.0]);
    hash_canon_multiname(h, pool, tr.name, pns, 0);
    match &tr.data {
        TraitData::Slot {
            slot_id,
            type_name,
            vindex,
            vkind,
        }
        | TraitData::Const {
            slot_id,
            type_name,
            vindex,
            vkind,
        } => {
            h.update(&slot_id.to_le_bytes());
            hash_canon_multiname(h, pool, *type_name, pns, 0);
            match (*vindex, *vkind) {
                (0, _) | (_, None) => {
                    h.update(&[0]);
                }
                (vi, Some(vk)) => {
                    h.update(&[1]);
                    hash_canon_constant(h, pool, vk, vi, pns);
                }
            }
        }
        TraitData::Method { disp_id, method }
        | TraitData::Getter { disp_id, method }
        | TraitData::Setter { disp_id, method } => {
            h.update(&disp_id.to_le_bytes());
            let mut visited = FxHashSet::default();
            visited.insert(*method);
            hash_canon_as3_method_inner(h, abc, *method, pns, &mut visited);
        }
        TraitData::Function { slot_id, function } => {
            h.update(&slot_id.to_le_bytes());
            let mut visited = FxHashSet::default();
            visited.insert(*function);
            hash_canon_as3_method_inner(h, abc, *function, pns, &mut visited);
        }
        TraitData::Class { slot_id, class_idx } => {
            h.update(&slot_id.to_le_bytes());
            if let Some(inst) = abc.instances.get(*class_idx as usize) {
                h.update(&[1]);
                hash_canon_multiname(h, pool, inst.name, pns, 0);
            } else {
                h.update(&[0]);
                h.update(&class_idx.to_le_bytes());
            }
        }
    }
    if let Some(ref meta_indices) = tr.metadata {
        h.update(&[1]);
        h.update(&(meta_indices.len() as u64).to_le_bytes());
        for &mi in meta_indices {
            if let Some(meta) = abc.metadata.get(mi as usize) {
                hash_canon_string(h, pool, meta.name);
                h.update(&(meta.items.len() as u64).to_le_bytes());
                for item in &meta.items {
                    hash_canon_string(h, pool, item.key);
                    hash_canon_string(h, pool, item.value);
                }
            }
        }
    } else {
        h.update(&[0]);
    }
}

fn hash_reloc_target(h: &mut Hasher, target: RelocTarget) {
    match target {
        RelocTarget::Label(RelocLabel(ord)) => {
            h.update(&[1]);
            h.update(&ord.to_le_bytes());
        }
        RelocTarget::RawDelta(delta) => {
            h.update(&[2]);
            h.update(&delta.to_le_bytes());
        }
    }
}

fn hash_canon_as3_method_inner(
    h: &mut Hasher,
    abc: &AbcFileSnapshot,
    method_idx: u32,
    pns: &mut PrivateNsNormalizer,
    visited: &mut FxHashSet<u32>,
) {
    let pool = &abc.cpool;
    if let Some(m) = abc.methods.get(method_idx as usize) {
        h.update(&[1]);
        hash_canon_method_sig(h, pool, m, pns);
    } else {
        h.update(&[0]);
        h.update(&method_idx.to_le_bytes());
    }

    let Some((_, body)) = abc.body_for_method(method_idx) else {
        h.update(&[0]);
        return;
    };
    h.update(&[1]);
    h.update(&body.max_stack.to_le_bytes());
    h.update(&body.local_count.to_le_bytes());
    h.update(&body.init_scope_depth.to_le_bytes());
    h.update(&body.max_scope_depth.to_le_bytes());

    let code = body.code_bytes(&abc.backing_bytes);
    match decode_instructions(code) {
        Ok(decoded) => {
            h.update(&[1]);
            let reloc = RelocCode::from_decoded(&decoded, code.len() as u32, &body.exceptions);
            h.update(&(reloc.instrs.len() as u64).to_le_bytes());
            for ins in &reloc.instrs {
                match ins {
                    RelocInstr::Branch { opcode, target } => {
                        h.update(&[0xB1, *opcode]);
                        hash_reloc_target(h, *target);
                    }
                    RelocInstr::LookupSwitch {
                        default_target,
                        case_targets,
                    } => {
                        h.update(&[0xB2]);
                        hash_reloc_target(h, *default_target);
                        h.update(&(case_targets.len() as u64).to_le_bytes());
                        for &ct in case_targets {
                            hash_reloc_target(h, ct);
                        }
                    }
                    RelocInstr::Op(op) => {
                        h.update(&[0xB0, op.opcode_byte()]);
                        hash_canon_avm2_op(h, abc, op, pns, visited);
                    }
                }
            }
            h.update(&(reloc.exceptions.len() as u64).to_le_bytes());
            for exc in &reloc.exceptions {
                hash_reloc_target(h, exc.from);
                hash_reloc_target(h, exc.to);
                hash_reloc_target(h, exc.target);
                hash_canon_multiname(h, pool, exc.exc_type, pns, 0);
                hash_canon_multiname(h, pool, exc.var_name, pns, 0);
            }
        }
        Err(_) => {
            h.update(&[0]);
            h.update(&(code.len() as u64).to_le_bytes());
            h.update(code);
            h.update(&(body.exceptions.len() as u64).to_le_bytes());
            for exc in &body.exceptions {
                h.update(&exc.from.to_le_bytes());
                h.update(&exc.to.to_le_bytes());
                h.update(&exc.target.to_le_bytes());
                hash_canon_multiname(h, pool, exc.exc_type, pns, 0);
                hash_canon_multiname(h, pool, exc.var_name, pns, 0);
            }
        }
    }

    h.update(&(body.traits.len() as u64).to_le_bytes());
    for tr in &body.traits {
        hash_canon_trait(h, abc, false, tr, pns);
    }
}

fn hash_canon_avm2_op(
    h: &mut Hasher,
    abc: &AbcFileSnapshot,
    op: &Avm2Op,
    pns: &mut PrivateNsNormalizer,
    visited: &mut FxHashSet<u32>,
) {
    let pool = &abc.cpool;
    match op {
        // 0-operand instructions (uniquely identified by `op.opcode_byte()`)
        Avm2Op::Bkpt
        | Avm2Op::Nop
        | Avm2Op::Throw
        | Avm2Op::DxnsLate
        | Avm2Op::Label
        | Avm2Op::Lf32x4
        | Avm2Op::Sf32x4
        | Avm2Op::PushWith
        | Avm2Op::PopScope
        | Avm2Op::NextName
        | Avm2Op::HasNext
        | Avm2Op::PushNull
        | Avm2Op::PushUndefined
        | Avm2Op::NextValue
        | Avm2Op::PushTrue
        | Avm2Op::PushFalse
        | Avm2Op::PushNan
        | Avm2Op::Pop
        | Avm2Op::Dup
        | Avm2Op::Swap
        | Avm2Op::PushScope
        | Avm2Op::Li8
        | Avm2Op::Li16
        | Avm2Op::Li32
        | Avm2Op::Lf32
        | Avm2Op::Lf64
        | Avm2Op::Si8
        | Avm2Op::Si16
        | Avm2Op::Si32
        | Avm2Op::Sf32
        | Avm2Op::Sf64
        | Avm2Op::ReturnVoid
        | Avm2Op::ReturnValue
        | Avm2Op::CallSuperId
        | Avm2Op::Sxi1
        | Avm2Op::Sxi8
        | Avm2Op::Sxi16
        | Avm2Op::NewActivation
        | Avm2Op::GetGlobalScope
        | Avm2Op::ConvertS
        | Avm2Op::EscXElem
        | Avm2Op::EscXAttr
        | Avm2Op::ConvertI
        | Avm2Op::ConvertU
        | Avm2Op::ConvertD
        | Avm2Op::ConvertB
        | Avm2Op::ConvertO
        | Avm2Op::CheckFilter
        | Avm2Op::ConvertF
        | Avm2Op::Unplus
        | Avm2Op::ConvertF4
        | Avm2Op::CoerceB
        | Avm2Op::CoerceA
        | Avm2Op::CoerceI
        | Avm2Op::CoerceD
        | Avm2Op::CoerceS
        | Avm2Op::AsTypeLate
        | Avm2Op::CoerceU
        | Avm2Op::CoerceO
        | Avm2Op::Negate
        | Avm2Op::Increment
        | Avm2Op::Decrement
        | Avm2Op::TypeOf
        | Avm2Op::Not
        | Avm2Op::BitNot
        | Avm2Op::Add
        | Avm2Op::Subtract
        | Avm2Op::Multiply
        | Avm2Op::Divide
        | Avm2Op::Modulo
        | Avm2Op::LShift
        | Avm2Op::RShift
        | Avm2Op::URShift
        | Avm2Op::BitAnd
        | Avm2Op::BitOr
        | Avm2Op::BitXor
        | Avm2Op::Equals
        | Avm2Op::StrictEquals
        | Avm2Op::LessThan
        | Avm2Op::LessEquals
        | Avm2Op::GreaterThan
        | Avm2Op::GreaterEquals
        | Avm2Op::InstanceOf
        | Avm2Op::IsTypeLate
        | Avm2Op::In
        | Avm2Op::IncrementI
        | Avm2Op::DecrementI
        | Avm2Op::NegateI
        | Avm2Op::AddI
        | Avm2Op::SubtractI
        | Avm2Op::MultiplyI
        | Avm2Op::GetLocal0
        | Avm2Op::GetLocal1
        | Avm2Op::GetLocal2
        | Avm2Op::GetLocal3
        | Avm2Op::SetLocal0
        | Avm2Op::SetLocal1
        | Avm2Op::SetLocal2
        | Avm2Op::SetLocal3
        | Avm2Op::Timestamp => {}

        // Branch variants (normally lifted to RelocInstr::Branch / RelocInstr::LookupSwitch)
        Avm2Op::IfNlt(d)
        | Avm2Op::IfNle(d)
        | Avm2Op::IfNgt(d)
        | Avm2Op::IfNge(d)
        | Avm2Op::Jump(d)
        | Avm2Op::IfTrue(d)
        | Avm2Op::IfFalse(d)
        | Avm2Op::IfEq(d)
        | Avm2Op::IfNe(d)
        | Avm2Op::IfLt(d)
        | Avm2Op::IfLe(d)
        | Avm2Op::IfGt(d)
        | Avm2Op::IfGe(d)
        | Avm2Op::IfStrictEq(d)
        | Avm2Op::IfStrictNe(d) => {
            h.update(&d.to_le_bytes());
        }
        Avm2Op::LookupSwitch {
            default_offset,
            case_offsets,
        } => {
            h.update(&default_offset.to_le_bytes());
            h.update(&(case_offsets.len() as u64).to_le_bytes());
            for c in case_offsets {
                h.update(&c.to_le_bytes());
            }
        }

        // Direct non-pool immediates, registers, slots, and arg counts
        Avm2Op::PushByte(v) => {
            h.update(&[*v as u8]);
        }
        Avm2Op::PushShort(v) => {
            h.update(&v.to_le_bytes());
        }
        Avm2Op::GetScopeObject(s) => {
            h.update(&[*s]);
        }
        Avm2Op::Kill(u)
        | Avm2Op::PushFloat(u)
        | Avm2Op::Call(u)
        | Avm2Op::Construct(u)
        | Avm2Op::ConstructSuper(u)
        | Avm2Op::ApplyType(u)
        | Avm2Op::NewObject(u)
        | Avm2Op::NewArray(u)
        | Avm2Op::NewCatch(u)
        | Avm2Op::GetLocal(u)
        | Avm2Op::SetLocal(u)
        | Avm2Op::GetOuterScope(u)
        | Avm2Op::GetSlot(u)
        | Avm2Op::SetSlot(u)
        | Avm2Op::GetGlobalSlot(u)
        | Avm2Op::SetGlobalSlot(u)
        | Avm2Op::IncLocal(u)
        | Avm2Op::DecLocal(u)
        | Avm2Op::IncLocalI(u)
        | Avm2Op::DecLocalI(u)
        | Avm2Op::DebugLine(u)
        | Avm2Op::BkptLine(u) => {
            h.update(&u.to_le_bytes());
        }
        Avm2Op::HasNext2 {
            object_reg,
            index_reg,
        } => {
            h.update(&object_reg.to_le_bytes());
            h.update(&index_reg.to_le_bytes());
        }
        Avm2Op::CallMethod { disp_id, arg_count } => {
            h.update(&disp_id.to_le_bytes());
            h.update(&arg_count.to_le_bytes());
        }

        // Constant-pool-backed literal operands -> expanded to semantic values!
        Avm2Op::Dxns(sidx) | Avm2Op::PushString(sidx) | Avm2Op::DebugFile(sidx) => {
            hash_canon_string(h, pool, *sidx);
        }
        Avm2Op::PushInt(idx) => {
            let v = if *idx == 0 {
                0
            } else {
                pool.get_int(*idx).unwrap_or(0)
            };
            h.update(&v.to_le_bytes());
        }
        Avm2Op::PushUint(idx) => {
            let v = if *idx == 0 {
                0
            } else {
                pool.get_uint(*idx).unwrap_or(0)
            };
            h.update(&v.to_le_bytes());
        }
        Avm2Op::PushDouble(idx) => {
            let bits = if *idx == 0 {
                0
            } else {
                pool.get_double_bits(*idx).unwrap_or(0)
            };
            h.update(&bits.to_le_bytes());
        }
        Avm2Op::PushNamespace(ns_idx) => {
            hash_canon_namespace(h, pool, *ns_idx, pns);
        }
        Avm2Op::Debug {
            debug_type,
            name,
            reg,
            extra,
        } => {
            h.update(&[*debug_type]);
            hash_canon_string(h, pool, *name);
            h.update(&[*reg]);
            h.update(&extra.to_le_bytes());
        }

        // Multiname operands -> expanded to semantic Multiname structures!
        Avm2Op::GetSuper(mn)
        | Avm2Op::SetSuper(mn)
        | Avm2Op::GetDescendants(mn)
        | Avm2Op::FindPropGlobalStrict(mn)
        | Avm2Op::FindPropGlobal(mn)
        | Avm2Op::FindPropStrict(mn)
        | Avm2Op::FindProperty(mn)
        | Avm2Op::FindDef(mn)
        | Avm2Op::GetLex(mn)
        | Avm2Op::SetProperty(mn)
        | Avm2Op::GetProperty(mn)
        | Avm2Op::InitProperty(mn)
        | Avm2Op::DeleteProperty(mn)
        | Avm2Op::Coerce(mn)
        | Avm2Op::AsType(mn)
        | Avm2Op::IsType(mn) => {
            hash_canon_multiname(h, pool, *mn, pns, 0);
        }
        Avm2Op::CallSuper {
            multiname,
            arg_count,
        }
        | Avm2Op::CallProperty {
            multiname,
            arg_count,
        }
        | Avm2Op::ConstructProp {
            multiname,
            arg_count,
        }
        | Avm2Op::CallPropLex {
            multiname,
            arg_count,
        }
        | Avm2Op::CallSuperVoid {
            multiname,
            arg_count,
        }
        | Avm2Op::CallPropVoid {
            multiname,
            arg_count,
        } => {
            hash_canon_multiname(h, pool, *multiname, pns, 0);
            h.update(&arg_count.to_le_bytes());
        }

        // Cross-table index operands
        Avm2Op::NewFunction(child) => {
            if visited.insert(*child) {
                h.update(&[1]);
                hash_canon_as3_method_inner(h, abc, *child, pns, visited);
            } else {
                h.update(&[0]);
                h.update(&child.to_le_bytes());
            }
        }
        Avm2Op::CallStatic { method, arg_count } | Avm2Op::CallInterface { method, arg_count } => {
            h.update(&arg_count.to_le_bytes());
            if let Some(tm) = abc.methods.get(*method as usize) {
                h.update(&[1]);
                hash_canon_method_sig(h, pool, tm, pns);
            } else {
                h.update(&[0]);
                h.update(&method.to_le_bytes());
            }
        }
        Avm2Op::NewClass(cidx) => {
            if let Some(inst) = abc.instances.get(*cidx as usize) {
                h.update(&[1]);
                hash_canon_multiname(h, pool, inst.name, pns, 0);
            } else {
                h.update(&[0]);
                h.update(&cidx.to_le_bytes());
            }
        }
    }
}

// ============================================================================
// 2. AVM1 Constant-Pool- & Tag-Offset-Insensitive Canonical Fingerprint
// ============================================================================

/// Computes a 64-hex `blake3` canonical semantic fingerprint of an AVM1 code unit (`unit_id`)
/// that is invariant to `ActionConstantPool` ordering, `Constant8`/`Constant16`/inline `String`
/// encoding choices, and timeline tag byte-offset shifts.
pub fn canonical_as2_unit_fingerprint(
    movie: &MovieSnapshot,
    unit_id: As2UnitId,
) -> Option<String> {
    let unit = movie.as2_units.get(unit_id.0 as usize)?;
    let cluster = movie.avm1_clusters.get(unit.cluster_idx)?;
    let entry = cluster.entries.get(unit.entry_idx)?;

    let mut h = Hasher::new();
    h.update(b"afdec.canon.as2.unit.v1:");
    h.update(unit.target.to_string().as_bytes());
    h.update(&[0]);

    match entry.kind {
        ClusterEntryKind::DoAction {
            frame,
            action_index,
        } => {
            h.update(&[1]);
            h.update(&frame.to_le_bytes());
            h.update(&action_index.to_le_bytes());
        }
        ClusterEntryKind::DoInitAction { sprite_id } => {
            h.update(&[2]);
            h.update(&sprite_id.0.to_le_bytes());
        }
        ClusterEntryKind::ClipAction {
            depth,
            record_index,
            event_flags,
            key_code,
        } => {
            h.update(&[3]);
            h.update(&depth.to_le_bytes());
            h.update(&(record_index as u32).to_le_bytes());
            h.update(&event_flags.to_le_bytes());
            h.update(&[u8::from(key_code.is_some()), key_code.unwrap_or(0)]);
        }
        ClusterEntryKind::ButtonAction {
            button_id,
            cond_index,
            conditions,
            is_button2,
        } => {
            h.update(&[4, u8::from(is_button2)]);
            h.update(&button_id.0.to_le_bytes());
            h.update(&(cond_index as u32).to_le_bytes());
            h.update(&conditions.to_le_bytes());
        }
    }

    let Some(ref cfg) = cluster.cfg else {
        h.update(&[0]);
        h.update(&cluster.content_hash(&movie.container));
        return Some(h.finalize().to_hex().to_string());
    };

    h.update(&[1]);
    let reachable_pcs = collect_entry_reachable_pcs(cfg, entry.entry_offset);

    // Map every non-ConstantPool instruction PC to a 0-based semantic ordinal so branch deltas
    // and DefineFunction / With / Try byte sizes normalize cleanly across pool rearrangements.
    let mut non_cpool_ordinals: BTreeMap<u32, u32> = BTreeMap::new();
    let mut ord_counter = 0u32;
    for &pc in &reachable_pcs {
        if let Some(dec) = cfg.instructions.get(&pc) {
            if !matches!(dec.action, Action::ConstantPool(_)) {
                non_cpool_ordinals.insert(pc, ord_counter);
                ord_counter += 1;
            }
        }
    }
    let total_non_cpool = ord_counter;
    let resolve_ord = |target_pc: u32| -> u32 {
        non_cpool_ordinals
            .range(target_pc..)
            .next()
            .map_or(total_non_cpool, |(_, &o)| o)
    };

    h.update(&resolve_ord(entry.entry_offset).to_le_bytes());
    h.update(&total_non_cpool.to_le_bytes());

    let fallback_cpool = find_movie_fallback_cpool(movie);
    let mut active_cpool: Vec<Avm1String> = cfg
        .deflattened_entries
        .get(&entry.entry_offset)
        .filter(|d| !d.initial_cpool.is_empty())
        .map(|d| d.initial_cpool.clone())
        .unwrap_or(fallback_cpool);

    for pc in reachable_pcs {
        let Some(dec) = cfg.instructions.get(&pc) else {
            continue;
        };
        if let Action::ConstantPool(ref pool) = dec.action {
            active_cpool = pool.clone();
            continue;
        }
        hash_canon_avm1_action(
            &mut h,
            &dec.action,
            dec.end_offset(),
            &active_cpool,
            &resolve_ord,
        );
    }

    Some(h.finalize().to_hex().to_string())
}

fn hash_avm1_str(h: &mut Hasher, s: &Avm1String) {
    h.update(&(s.byte_len() as u64).to_le_bytes());
    h.update(s.raw_bytes());
}

#[inline]
fn put_op(h: &mut Hasher, b: u8) {
    h.update(&[b]);
}

fn hash_canon_avm1_action(
    h: &mut Hasher,
    action: &Action,
    end_offset: u32,
    active_cpool: &[Avm1String],
    resolve_ord: &impl Fn(u32) -> u32,
) {
    match action {
        Action::ConstantPool(_) => {}
        Action::End => put_op(h, avm1_op::END),
        Action::NextFrame => put_op(h, avm1_op::NEXT_FRAME),
        Action::PrevFrame => put_op(h, avm1_op::PREV_FRAME),
        Action::Play => put_op(h, avm1_op::PLAY),
        Action::Stop => put_op(h, avm1_op::STOP),
        Action::ToggleQuality => put_op(h, avm1_op::TOGGLE_QUALITY),
        Action::StopSounds => put_op(h, avm1_op::STOP_SOUNDS),
        Action::GotoFrame(f) => {
            h.update(&[avm1_op::GOTO_FRAME]);
            h.update(&f.to_le_bytes());
        }
        Action::GetUrl { url, target } => {
            h.update(&[avm1_op::GET_URL]);
            hash_avm1_str(h, url);
            hash_avm1_str(h, target);
        }
        Action::WaitForFrame { frame, skip_count } => {
            h.update(&[avm1_op::WAIT_FOR_FRAME]);
            h.update(&frame.to_le_bytes());
            h.update(&[*skip_count]);
        }
        Action::SetTarget(s) => {
            h.update(&[avm1_op::SET_TARGET]);
            hash_avm1_str(h, s);
        }
        Action::GotoLabel(s) => {
            h.update(&[avm1_op::GOTO_LABEL]);
            hash_avm1_str(h, s);
        }
        Action::Add => put_op(h, avm1_op::ADD),
        Action::Subtract => put_op(h, avm1_op::SUBTRACT),
        Action::Multiply => put_op(h, avm1_op::MULTIPLY),
        Action::Divide => put_op(h, avm1_op::DIVIDE),
        Action::Equals => put_op(h, avm1_op::EQUALS),
        Action::Less => put_op(h, avm1_op::LESS),
        Action::And => put_op(h, avm1_op::AND),
        Action::Or => put_op(h, avm1_op::OR),
        Action::Not => put_op(h, avm1_op::NOT),
        Action::StringEquals => put_op(h, avm1_op::STRING_EQUALS),
        Action::StringLength => put_op(h, avm1_op::STRING_LENGTH),
        Action::StringExtract => put_op(h, avm1_op::STRING_EXTRACT),
        Action::Pop => put_op(h, avm1_op::POP),
        Action::ToInteger => put_op(h, avm1_op::TO_INTEGER),
        Action::GetVariable => put_op(h, avm1_op::GET_VARIABLE),
        Action::SetVariable => put_op(h, avm1_op::SET_VARIABLE),
        Action::SetTarget2 => put_op(h, avm1_op::SET_TARGET2),
        Action::StringAdd => put_op(h, avm1_op::STRING_ADD),
        Action::GetProperty => put_op(h, avm1_op::GET_PROPERTY),
        Action::SetProperty => put_op(h, avm1_op::SET_PROPERTY),
        Action::CloneSprite => put_op(h, avm1_op::CLONE_SPRITE),
        Action::RemoveSprite => put_op(h, avm1_op::REMOVE_SPRITE),
        Action::Trace => put_op(h, avm1_op::TRACE),
        Action::StartDrag => put_op(h, avm1_op::START_DRAG),
        Action::EndDrag => put_op(h, avm1_op::END_DRAG),
        Action::StringLess => put_op(h, avm1_op::STRING_LESS),
        Action::RandomNumber => put_op(h, avm1_op::RANDOM_NUMBER),
        Action::MbStringLength => put_op(h, avm1_op::MB_STRING_LENGTH),
        Action::CharToAscii => put_op(h, avm1_op::CHAR_TO_ASCII),
        Action::AsciiToChar => put_op(h, avm1_op::ASCII_TO_CHAR),
        Action::GetTime => put_op(h, avm1_op::GET_TIME),
        Action::MbStringExtract => put_op(h, avm1_op::MB_STRING_EXTRACT),
        Action::MbCharToAscii => put_op(h, avm1_op::MB_CHAR_TO_ASCII),
        Action::MbAsciiToChar => put_op(h, avm1_op::MB_ASCII_TO_CHAR),
        Action::WaitForFrame2 { skip_count } => {
            h.update(&[avm1_op::WAIT_FOR_FRAME2, *skip_count]);
        }
        Action::Push(vals) => {
            h.update(&[avm1_op::PUSH]);
            h.update(&(vals.len() as u64).to_le_bytes());
            for pv in vals {
                match pv {
                    PushValue::String(s) => {
                        h.update(&[0x00]);
                        hash_avm1_str(h, s);
                    }
                    PushValue::Constant8(idx) => {
                        if let Some(s) = active_cpool.get(usize::from(*idx)) {
                            h.update(&[0x00]);
                            hash_avm1_str(h, s);
                        } else {
                            h.update(&[0xF8, *idx]);
                        }
                    }
                    PushValue::Constant16(idx) => {
                        if let Some(s) = active_cpool.get(usize::from(*idx)) {
                            h.update(&[0x00]);
                            hash_avm1_str(h, s);
                        } else {
                            h.update(&[0xF9]);
                            h.update(&idx.to_le_bytes());
                        }
                    }
                    PushValue::Float(bits) => {
                        h.update(&[0x01]);
                        h.update(&bits.to_le_bytes());
                    }
                    PushValue::Null => put_op(h, 0x02),
                    PushValue::Undefined => put_op(h, 0x03),
                    PushValue::Register(r) => {
                        h.update(&[0x04, *r]);
                    }
                    PushValue::Boolean(b) => {
                        h.update(&[0x05, u8::from(*b)]);
                    }
                    PushValue::Double(bits) => {
                        h.update(&[0x06]);
                        h.update(&bits.to_le_bytes());
                    }
                    PushValue::Int(v) => {
                        h.update(&[0x07]);
                        h.update(&v.to_le_bytes());
                    }
                }
            }
        }
        Action::Jump(delta) => {
            h.update(&[avm1_op::JUMP]);
            let tgt = (i64::from(end_offset) + i64::from(*delta)).max(0) as u32;
            h.update(&resolve_ord(tgt).to_le_bytes());
        }
        Action::GetUrl2(flags) => {
            h.update(&[avm1_op::GET_URL2, flags.0]);
        }
        Action::If(delta) => {
            h.update(&[avm1_op::IF]);
            let tgt = (i64::from(end_offset) + i64::from(*delta)).max(0) as u32;
            h.update(&resolve_ord(tgt).to_le_bytes());
        }
        Action::Call => put_op(h, avm1_op::CALL),
        Action::GotoFrame2 { flags, scene_bias } => {
            h.update(&[avm1_op::GOTO_FRAME2, *flags, u8::from(scene_bias.is_some())]);
            if let Some(sb) = scene_bias {
                h.update(&sb.to_le_bytes());
            }
        }
        Action::Delete => put_op(h, avm1_op::DELETE),
        Action::Delete2 => put_op(h, avm1_op::DELETE2),
        Action::DefineLocal => put_op(h, avm1_op::DEFINE_LOCAL),
        Action::CallFunction => put_op(h, avm1_op::CALL_FUNCTION),
        Action::Return => put_op(h, avm1_op::RETURN),
        Action::Modulo => put_op(h, avm1_op::MODULO),
        Action::NewObject => put_op(h, avm1_op::NEW_OBJECT),
        Action::DefineLocal2 => put_op(h, avm1_op::DEFINE_LOCAL2),
        Action::InitArray => put_op(h, avm1_op::INIT_ARRAY),
        Action::InitObject => put_op(h, avm1_op::INIT_OBJECT),
        Action::TypeOf => put_op(h, avm1_op::TYPE_OF),
        Action::TargetPath => put_op(h, avm1_op::TARGET_PATH),
        Action::Enumerate => put_op(h, avm1_op::ENUMERATE),
        Action::Add2 => put_op(h, avm1_op::ADD2),
        Action::Less2 => put_op(h, avm1_op::LESS2),
        Action::Equals2 => put_op(h, avm1_op::EQUALS2),
        Action::ToNumber => put_op(h, avm1_op::TO_NUMBER),
        Action::ToString => put_op(h, avm1_op::TO_STRING),
        Action::PushDuplicate => put_op(h, avm1_op::PUSH_DUPLICATE),
        Action::StackSwap => put_op(h, avm1_op::STACK_SWAP),
        Action::GetMember => put_op(h, avm1_op::GET_MEMBER),
        Action::SetMember => put_op(h, avm1_op::SET_MEMBER),
        Action::Increment => put_op(h, avm1_op::INCREMENT),
        Action::Decrement => put_op(h, avm1_op::DECREMENT),
        Action::CallMethod => put_op(h, avm1_op::CALL_METHOD),
        Action::NewMethod => put_op(h, avm1_op::NEW_METHOD),
        Action::BitAnd => put_op(h, avm1_op::BIT_AND),
        Action::BitOr => put_op(h, avm1_op::BIT_OR),
        Action::BitXor => put_op(h, avm1_op::BIT_XOR),
        Action::BitLShift => put_op(h, avm1_op::BIT_LSHIFT),
        Action::BitRShift => put_op(h, avm1_op::BIT_RSHIFT),
        Action::BitURShift => put_op(h, avm1_op::BIT_URSHIFT),
        Action::StoreRegister(r) => {
            h.update(&[avm1_op::STORE_REGISTER, *r]);
        }
        Action::StrictMode(m) => {
            h.update(&[avm1_op::STRICT_MODE, *m]);
        }
        Action::With { size } => {
            h.update(&[avm1_op::WITH]);
            let body_end = end_offset.saturating_add(u32::from(*size));
            h.update(&resolve_ord(body_end).to_le_bytes());
        }
        Action::DefineFunction {
            name,
            params,
            code_size,
        } => {
            h.update(&[avm1_op::DEFINE_FUNCTION]);
            hash_avm1_str(h, name);
            h.update(&(params.len() as u64).to_le_bytes());
            for p in params {
                hash_avm1_str(h, p);
            }
            let body_end = end_offset.saturating_add(u32::from(*code_size));
            h.update(&resolve_ord(body_end).to_le_bytes());
        }
        Action::InstanceOf => put_op(h, avm1_op::INSTANCE_OF),
        Action::Enumerate2 => put_op(h, avm1_op::ENUMERATE2),
        Action::StrictEquals => put_op(h, avm1_op::STRICT_EQUALS),
        Action::Greater => put_op(h, avm1_op::GREATER),
        Action::StringGreater => put_op(h, avm1_op::STRING_GREATER),
        Action::Throw => put_op(h, avm1_op::THROW),
        Action::CastOp => put_op(h, avm1_op::CAST_OP),
        Action::ImplementsOp => put_op(h, avm1_op::IMPLEMENTS_OP),
        Action::FsCommand2 => put_op(h, avm1_op::FS_COMMAND2),
        Action::Extends => put_op(h, avm1_op::EXTENDS),
        Action::DefineFunction2(hdr) => {
            h.update(&[avm1_op::DEFINE_FUNCTION2]);
            hash_avm1_str(h, &hdr.name);
            h.update(&[hdr.register_count]);
            h.update(&hdr.flags.to_raw().to_le_bytes());
            h.update(&(hdr.params.len() as u64).to_le_bytes());
            for p in &hdr.params {
                h.update(&[p.register]);
                hash_avm1_str(h, &p.name);
            }
            let body_end = end_offset.saturating_add(u32::from(hdr.code_size));
            h.update(&resolve_ord(body_end).to_le_bytes());
        }
        Action::Try(thdr) => {
            h.update(&[
                avm1_op::TRY,
                thdr.reserved_flags,
                u8::from(thdr.has_catch),
                u8::from(thdr.has_finally),
            ]);
            match &thdr.catch_target {
                TryCatchTarget::Variable(v) => {
                    h.update(&[1]);
                    hash_avm1_str(h, v);
                }
                TryCatchTarget::Register(r) => {
                    h.update(&[2, *r]);
                }
            }
            let try_end = end_offset.saturating_add(u32::from(thdr.try_size));
            let catch_end = try_end.saturating_add(if thdr.has_catch {
                u32::from(thdr.catch_size)
            } else {
                0
            });
            let finally_end = catch_end.saturating_add(if thdr.has_finally {
                u32::from(thdr.finally_size)
            } else {
                0
            });
            h.update(&resolve_ord(try_end).to_le_bytes());
            h.update(&resolve_ord(catch_end).to_le_bytes());
            h.update(&resolve_ord(finally_end).to_le_bytes());
        }
        Action::Unknown { opcode, payload } => {
            h.update(&[0xFF, *opcode]);
            h.update(&(payload.len() as u64).to_le_bytes());
            h.update(payload);
        }
    }
}

// ============================================================================
// 3. Stage, SymbolCard, TimelineTrack, Timeline, ScalingGrid, Visual & Asset Fingerprints
// ============================================================================

/// Canonical 64-hex `blake3` fingerprint of an optional `DefineScalingGrid` splitter rectangle.
pub fn canonical_scaling_grid_fingerprint(grid: Option<Rect>) -> String {
    let mut h = Hasher::new();
    h.update(b"afdec.canon.scaling_grid.v1:");
    hash_scaling_grid_into(&mut h, grid);
    h.finalize().to_hex().to_string()
}

fn hash_scaling_grid_into(h: &mut Hasher, grid: Option<Rect>) {
    match grid {
        Some(r) => {
            h.update(&[1]);
            h.update(&r.x_min.0.to_le_bytes());
            h.update(&r.x_max.0.to_le_bytes());
            h.update(&r.y_min.0.to_le_bytes());
            h.update(&r.y_max.0.to_le_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
}

/// Canonical 64-hex `blake3` fingerprint of a single [`TimelineTrack`]'s persisted properties
/// (excluding transient `TrackId` allocation numbers).
pub fn canonical_timeline_track_fingerprint(track: &TimelineTrack) -> String {
    let mut h = Hasher::new();
    h.update(b"afdec.canon.timeline_track.v1:");
    hash_timeline_track_into(&mut h, track);
    h.finalize().to_hex().to_string()
}

fn hash_json_or_debug<T: serde::Serialize + std::fmt::Debug>(h: &mut Hasher, val: &T) {
    if serde_json::to_writer(&mut *h, val).is_err() {
        use std::io::Write;
        let _ = write!(h, "nonfinite_json_fallback:{val:?}");
    }
}

fn hash_timeline_track_into(h: &mut Hasher, tr: &TimelineTrack) {
    hash_json_or_debug(
        h,
        &(
            tr.depth,
            tr.character_id,
            &tr.class_name,
            tr.has_image,
            &tr.instance_name,
            tr.start_frame,
            tr.end_frame,
            tr.clip_depth,
            &tr.clip_actions,
            &tr.keyframes,
        ),
    );
}

/// Canonical 64-hex `blake3` fingerprint of a [`TimelineModel`]'s persisted structure
/// (`frame_count`, `labels`, `frame_scripts` without transient `TagSlotId`, and all persisted tracks).
pub fn canonical_timeline_fingerprint(timeline: &TimelineModel) -> String {
    let mut h = Hasher::new();
    h.update(b"afdec.canon.timeline.v1:");
    hash_timeline_into(&mut h, timeline);
    h.finalize().to_hex().to_string()
}

fn hash_timeline_into(h: &mut Hasher, tl: &TimelineModel) {
    h.update(&tl.owner.0.to_le_bytes());
    h.update(&tl.frame_count.to_le_bytes());
    hash_json_or_debug(h, &tl.labels);
    let persisted_scripts: Vec<(u16, u32, String)> = tl
        .frame_scripts
        .iter()
        .map(|fs| (fs.frame, fs.action_index, fs.uri.to_string()))
        .collect();
    hash_json_or_debug(h, &persisted_scripts);
    h.update(&(tl.tracks.len() as u64).to_le_bytes());
    for tr in &tl.tracks {
        hash_timeline_track_into(h, tr);
    }
}

/// Canonical 64-hex `blake3` fingerprint of an `Afdec-VG` editable visual symbol (`Shape`,
/// `MorphShape`, `EditText`, or `Button`), including its `DefineScalingGrid` and `DefineButton2`
/// condition masks.
pub fn canonical_visual_fingerprint(
    graph: &WorkspaceGraph,
    uri: &SymbolUri,
) -> Result<String, GraphError> {
    let movie = graph.movie_by_alias(&uri.movie)?;
    let cid = movie.resolve_symbol_target(&uri.target)?;
    let mut h = Hasher::new();
    h.update(b"afdec.canon.visual.v1:");

    match graph.read_vg_formatted(uri, VgFormat::AfdecVg) {
        Ok(out) => {
            h.update(&[1]);
            hash_json_or_debug(&mut h, &(&out.spec, &out.bounds_px, &out.scaling_grid_px));
            // Include DefineButton2 condition bitmasks (if Button) so condition edits participate.
            if let Some(ent) = movie.symbols.get(&cid) {
                if let Some(slot) = movie.container.tags.get(ent.tag_index) {
                    if let TagPayload::Parsed(ref typed) = slot.payload {
                        if let TypedTag::DefineButton2(ref btn) = **typed {
                            h.update(&(btn.actions.len() as u64).to_le_bytes());
                            for cond in &btn.actions {
                                h.update(&cond.conditions.to_le_bytes());
                            }
                        }
                    }
                }
            }
        }
        Err(_) => {
            // Opaque visual tag fallback
            h.update(&[0]);
            if let Some(asset_fp) = canonical_asset_fingerprint(movie, cid) {
                h.update(asset_fp.as_bytes());
            }
        }
    }

    Ok(h.finalize().to_hex().to_string())
}

/// Canonical 64-hex `blake3` fingerprint of a binary/media/font/text/imported asset symbol
/// (normalizing `DefineBitsLossless` pixel data across Zlib compression levels).
pub fn canonical_asset_fingerprint(movie: &MovieSnapshot, char_id: CharacterId) -> Option<String> {
    let entry = movie.symbols.get(&char_id)?;
    let slot = movie.container.tags.get(entry.tag_index)?;
    let raw = movie.container.raw.as_slice();

    let mut h = Hasher::new();
    h.update(b"afdec.canon.asset.v1:");
    h.update(&char_id.0.to_le_bytes());
    hash_json_or_debug(&mut h, &entry.kind);

    match &slot.payload {
        TagPayload::Parsed(typed) => match &**typed {
            TypedTag::DefineBitsLossless(b) => {
                h.update(b"lossless:");
                h.update(&[u8::from(b.has_alpha), b.bitmap_format]);
                h.update(&b.width.to_le_bytes());
                h.update(&b.height.to_le_bytes());
                h.update(&[
                    u8::from(b.bitmap_color_table_size.is_some()),
                    b.bitmap_color_table_size.unwrap_or(0),
                ]);
                let comp = b.zlib_bitmap_data.as_slice(raw);
                let expected_uncompressed = expected_lossless_byte_len(
                    b.has_alpha,
                    b.bitmap_format,
                    b.width,
                    b.height,
                    b.bitmap_color_table_size,
                );
                if expected_uncompressed > 0 {
                    if let Ok(pixels) = decompress_zlib_payload(comp, expected_uncompressed) {
                        if pixels.len() == expected_uncompressed {
                            h.update(&[1]);
                            h.update(&(pixels.len() as u64).to_le_bytes());
                            h.update(&pixels);
                        } else {
                            h.update(&[0]);
                            h.update(&(comp.len() as u64).to_le_bytes());
                            h.update(comp);
                        }
                    } else {
                        h.update(&[0]);
                        h.update(&(comp.len() as u64).to_le_bytes());
                        h.update(comp);
                    }
                } else {
                    h.update(&[0]);
                    h.update(&(comp.len() as u64).to_le_bytes());
                    h.update(comp);
                }
            }
            TypedTag::DefineBinaryData(bd) => {
                h.update(b"binary:");
                h.update(&bd.reserved.to_le_bytes());
                let data = bd.data.as_slice(raw);
                h.update(&(data.len() as u64).to_le_bytes());
                h.update(data);
            }
            TypedTag::ImportAssets(ia) => {
                h.update(b"import:");
                if let Some((url, exp)) = movie.imports.get(&char_id) {
                    h.update(&(url.len() as u64).to_le_bytes());
                    h.update(url.as_bytes());
                    h.update(&(exp.len() as u64).to_le_bytes());
                    h.update(exp.as_bytes());
                } else {
                    h.update(ia.url.raw_bytes());
                }
            }
            other => {
                h.update(&slot.code.to_le_bytes());
                let mut encoded = Vec::new();
                let _ = afdec_swf::tag::encode::encode_typed_tag_body(
                    other,
                    raw,
                    movie.container.header.version,
                    &mut encoded,
                );
                h.update(&(encoded.len() as u64).to_le_bytes());
                h.update(&encoded);
            }
        },
        TagPayload::Opaque { span, owned, .. } => {
            h.update(&slot.code.to_le_bytes());
            let bytes = owned.as_deref().unwrap_or_else(|| span.slice(raw));
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        }
    }

    hash_scaling_grid_into(&mut h, movie.scaling_grids.get(&char_id).copied());
    if let Some(fn_name) = movie.font_names.get(&char_id) {
        h.update(b"font_name:");
        h.update(&(fn_name.len() as u64).to_le_bytes());
        h.update(fn_name.as_bytes());
    }
    if let Some(codes) = movie.font_code_tables.get(&char_id) {
        h.update(b"font_codes:");
        h.update(&(codes.len() as u64).to_le_bytes());
        for &c in codes {
            h.update(&c.to_le_bytes());
        }
    }

    Some(h.finalize().to_hex().to_string())
}

fn expected_lossless_byte_len(
    has_alpha: bool,
    bitmap_format: u8,
    width: u16,
    height: u16,
    color_table_size: Option<u8>,
) -> usize {
    let w = usize::from(width);
    let h = usize::from(height);
    if w == 0 || h == 0 {
        return 0;
    }
    match bitmap_format {
        3 => {
            let palette_entries = usize::from(color_table_size.unwrap_or(0)) + 1;
            let entry_bytes = if has_alpha { 4 } else { 3 };
            let row_stride = (w + 3) & !3;
            palette_entries
                .saturating_mul(entry_bytes)
                .saturating_add(row_stride.saturating_mul(h))
        }
        4 if !has_alpha => {
            let row_stride = (w.saturating_mul(2) + 3) & !3;
            row_stride.saturating_mul(h)
        }
        5 => w.saturating_mul(h).saturating_mul(4),
        _ => 0,
    }
}

/// Canonical 64-hex `blake3` fingerprint of a movie's root `Stage` (`header`, `SetBackgroundColor`,
/// document class binding, and persisted Stage [`TimelineModel`]).
pub fn canonical_stage_fingerprint(movie: &MovieSnapshot) -> String {
    let mut h = Hasher::new();
    h.update(b"afdec.canon.stage.v1:");
    h.update(&[movie.container.header.version]);
    h.update(&movie.container.header.frame_rate_fixed8.to_le_bytes());
    h.update(&movie.container.header.frame_size.x_min.0.to_le_bytes());
    h.update(&movie.container.header.frame_size.x_max.0.to_le_bytes());
    h.update(&movie.container.header.frame_size.y_min.0.to_le_bytes());
    h.update(&movie.container.header.frame_size.y_max.0.to_le_bytes());
    h.update(&movie.container.header.frame_count.to_le_bytes());

    let mut bg: Option<[u8; 3]> = None;
    for slot in &movie.container.tags {
        if let TagPayload::Parsed(ref t) = slot.payload {
            if let TypedTag::SetBackgroundColor(rgb) = &**t {
                bg = Some([rgb.r, rgb.g, rgb.b]);
                break;
            }
        }
    }
    match bg {
        Some(rgb) => {
            h.update(&[1]);
            h.update(&rgb);
        }
        None => {
            h.update(&[0]);
        }
    }

    match movie.as3_symbol_bindings.get(&CharacterId::STAGE) {
        Some(cls) => {
            h.update(&[1]);
            h.update(&(cls.len() as u64).to_le_bytes());
            h.update(cls.as_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }

    if let Some(tl) = movie.timelines.get(&CharacterId::STAGE) {
        h.update(&[1]);
        hash_timeline_into(&mut h, tl);
    } else {
        h.update(&[0]);
    }

    h.finalize().to_hex().to_string()
}

/// Canonical 64-hex `blake3` fingerprint of a unified [`SymbolCard`](crate::symbol::SymbolCard)
/// (normalizing `xref_summary` peer order and excluding raw non-canonical `content_hash`).
pub fn canonical_symbol_card_fingerprint(
    graph: &WorkspaceGraph,
    uri: &SymbolUri,
) -> Result<String, GraphError> {
    let card = graph.symbol_card(uri)?;
    let mut h = Hasher::new();
    h.update(b"afdec.canon.symbol_card.v1:");

    let mut incoming: Vec<(&str, crate::xref::XrefEdgeKind, Option<&str>)> = card
        .xref_summary
        .incoming
        .iter()
        .map(|p| (p.peer.as_str(), p.kind, p.location_hint.as_deref()))
        .collect();
    incoming.sort();

    let mut outgoing: Vec<(&str, crate::xref::XrefEdgeKind, Option<&str>)> = card
        .xref_summary
        .outgoing
        .iter()
        .map(|p| (p.peer.as_str(), p.kind, p.location_hint.as_deref()))
        .collect();
    outgoing.sort();

    hash_json_or_debug(
        &mut h,
        &(
            &card.uri,
            card.character_id,
            card.kind,
            &card.bounds_twips,
            &card.scaling_grid_twips,
            &card.bindings,
            &card.children,
        ),
    );
    hash_json_or_debug(
        &mut h,
        &(
            &card.text_info,
            &card.attached_code,
            card.xref_summary.incoming_count,
            card.xref_summary.outgoing_count,
            &incoming,
            &outgoing,
        ),
    );

    // Also bind underlying visual/timeline/asset payload fingerprint so internal vertex/pixel
    // edits that keep outer bounding box unchanged still produce a distinct canonical card hash.
    if card.character_id.is_stage() {
        let movie = graph.movie_by_alias(&uri.movie)?;
        h.update(canonical_stage_fingerprint(movie).as_bytes());
    } else if card.kind == SymbolKind::Sprite {
        let movie = graph.movie_by_alias(&uri.movie)?;
        if let Some(tl) = movie.timelines.get(&card.character_id) {
            hash_timeline_into(&mut h, tl);
        }
    } else if card.is_visual_vg_editable() {
        h.update(canonical_visual_fingerprint(graph, uri)?.as_bytes());
    } else {
        let movie = graph.movie_by_alias(&uri.movie)?;
        if let Some(afp) = canonical_asset_fingerprint(movie, card.character_id) {
            h.update(afp.as_bytes());
        }
    }

    Ok(h.finalize().to_hex().to_string())
}

/// Collects canonical semantic fingerprints for every addressable entity (`Stage`, `Symbol`,
/// `As2Unit`, `As3Class`, `As3Method`) in `movie_id`.
pub fn collect_movie_canonical_fingerprints(
    graph: &WorkspaceGraph,
    movie_id: MovieId,
) -> Result<BTreeMap<AfdecUri, CanonicalEntityFingerprint>, GraphError> {
    let movie = graph.movies.get(&movie_id).ok_or_else(|| GraphError::UriNotFound {
        uri: format!("swf://movie_{}", movie_id.0),
        suggestions: Vec::new(),
    })?;
    let mut out = BTreeMap::new();

    // 1. Stage
    let stage_uri = AfdecUri::stage(&movie.alias);
    out.insert(
        stage_uri.clone(),
        CanonicalEntityFingerprint {
            uri: stage_uri,
            kind: EntityFingerprintKind::Stage,
            canonical_hash: canonical_stage_fingerprint(movie),
        },
    );

    // 2. Symbols
    let mut cids: Vec<CharacterId> = movie.symbols.keys().copied().collect();
    cids.sort_unstable();
    for cid in cids {
        let sym_uri = SymbolUri::from_id(&movie.alias, cid);
        let afdec_uri = AfdecUri::symbol_id(&movie.alias, cid);
        let canonical_hash = canonical_symbol_card_fingerprint(graph, &sym_uri)?;
        out.insert(
            afdec_uri.clone(),
            CanonicalEntityFingerprint {
                uri: afdec_uri,
                kind: EntityFingerprintKind::Symbol,
                canonical_hash,
            },
        );
    }

    // 3. AS2 Units
    for unit in &movie.as2_units {
        if let Some(fp) = canonical_as2_unit_fingerprint(movie, unit.unit_id) {
            let uri: AfdecUri = unit.uri.clone().into();
            out.insert(
                uri.clone(),
                CanonicalEntityFingerprint {
                    uri,
                    kind: EntityFingerprintKind::As2Unit,
                    canonical_hash: fp,
                },
            );
        }
    }

    // 4. AS3 Classes & Methods (using constant-pool-order-insensitive disambiguation on collisions)
    for abc in &movie.abcs {
        collect_abc_canonical_code_entries(&movie.alias, abc, &mut out);
    }

    Ok(out)
}

/// Collects canonical semantic fingerprints across all mounted movies in `graph`.
pub fn collect_workspace_canonical_fingerprints(
    graph: &WorkspaceGraph,
) -> Result<BTreeMap<AfdecUri, CanonicalEntityFingerprint>, GraphError> {
    let mut all = BTreeMap::new();
    for &mid in &graph.movie_order {
        all.extend(collect_movie_canonical_fingerprints(graph, mid)?);
    }
    Ok(all)
}

fn collect_abc_canonical_code_entries(
    movie_alias: &str,
    abc: &AbcFileSnapshot,
    out: &mut BTreeMap<AfdecUri, CanonicalEntityFingerprint>,
) {
    let limit = abc.instances.len().min(abc.classes.len());
    for cidx in 0..limit {
        let inst = &abc.instances[cidx];
        let cls = &abc.classes[cidx];
        let (ns_uri, cname, _) = extract_qname_parts(abc, inst.name);
        let qname = if ns_uri.is_empty() {
            cname.as_str().to_owned()
        } else {
            format!("{ns_uri}.{cname}")
        };

        if let Some(cls_fp) = canonical_as3_class_fingerprint(abc, cidx) {
            let cls_uri = AfdecUri::as3(movie_alias, &qname, None);
            out.insert(
                cls_uri.clone(),
                CanonicalEntityFingerprint {
                    uri: cls_uri,
                    kind: EntityFingerprintKind::As3Class,
                    canonical_hash: cls_fp,
                },
            );
        }

        let iinit_uri = AfdecUri::as3(movie_alias, &qname, Some("constructor".to_owned()));
        out.insert(
            iinit_uri.clone(),
            CanonicalEntityFingerprint {
                uri: iinit_uri,
                kind: EntityFingerprintKind::As3Method,
                canonical_hash: canonical_as3_method_fingerprint(abc, inst.iinit),
            },
        );

        let cinit_uri = AfdecUri::as3(movie_alias, &qname, Some("cinit".to_owned()));
        out.insert(
            cinit_uri.clone(),
            CanonicalEntityFingerprint {
                uri: cinit_uri,
                kind: EntityFingerprintKind::As3Method,
                canonical_hash: canonical_as3_method_fingerprint(abc, cls.cinit),
            },
        );

        // Detect namespace collisions on local trait names using pool-order-independent tags
        let mut name_ns_set: FxHashMap<String, FxHashSet<u32>> = FxHashMap::default();
        for tr in inst.traits.iter().chain(cls.traits.iter()) {
            let (_, lname, ns_idx) = extract_qname_parts(abc, tr.name);
            name_ns_set
                .entry(lname.as_str().to_owned())
                .or_default()
                .insert(ns_idx);
        }
        let mut pns_anchor_norm = PrivateNsNormalizer::default();

        for tr in inst.traits.iter().chain(cls.traits.iter()) {
            let (tns, lname, ns_idx) = extract_qname_parts(abc, tr.name);
            let collided = name_ns_set
                .get(lname.as_str())
                .is_some_and(|s| s.len() > 1);
            let anchor = if collided {
                let ns_tag = match abc.cpool.get_namespace(ns_idx).ok().flatten() {
                    Some(ns) if ns.kind == NamespaceKind::PrivateNs => {
                        format!("priv{}", pns_anchor_norm.ordinal(ns_idx))
                    }
                    Some(ns) => format!("k{}_{}", ns.kind as u8, sanitize_anchor_ns(tns.as_str())),
                    None => "ns0".to_owned(),
                };
                format!("{lname}@{ns_tag}")
            } else {
                lname.as_str().to_owned()
            };

            match tr.data {
                TraitData::Method { method, .. } => {
                    let muri = AfdecUri::as3(movie_alias, &qname, Some(anchor));
                    out.insert(
                        muri.clone(),
                        CanonicalEntityFingerprint {
                            uri: muri,
                            kind: EntityFingerprintKind::As3Method,
                            canonical_hash: canonical_as3_method_fingerprint(abc, method),
                        },
                    );
                }
                TraitData::Getter { method, .. } => {
                    let mfp = canonical_as3_method_fingerprint(abc, method);
                    let get_uri =
                        AfdecUri::as3(movie_alias, &qname, Some(format!("get:{anchor}")));
                    out.insert(
                        get_uri.clone(),
                        CanonicalEntityFingerprint {
                            uri: get_uri,
                            kind: EntityFingerprintKind::As3Method,
                            canonical_hash: mfp.clone(),
                        },
                    );
                    let bare_uri = AfdecUri::as3(movie_alias, &qname, Some(anchor));
                    out.insert(
                        bare_uri.clone(),
                        CanonicalEntityFingerprint {
                            uri: bare_uri,
                            kind: EntityFingerprintKind::As3Method,
                            canonical_hash: mfp,
                        },
                    );
                }
                TraitData::Setter { method, .. } => {
                    let mfp = canonical_as3_method_fingerprint(abc, method);
                    let set_uri =
                        AfdecUri::as3(movie_alias, &qname, Some(format!("set:{anchor}")));
                    out.insert(
                        set_uri.clone(),
                        CanonicalEntityFingerprint {
                            uri: set_uri,
                            kind: EntityFingerprintKind::As3Method,
                            canonical_hash: mfp.clone(),
                        },
                    );
                    let get_uri =
                        AfdecUri::as3(movie_alias, &qname, Some(format!("get:{anchor}")));
                    if !out.contains_key(&get_uri) {
                        let bare_uri = AfdecUri::as3(movie_alias, &qname, Some(anchor));
                        out.insert(
                            bare_uri.clone(),
                            CanonicalEntityFingerprint {
                                uri: bare_uri,
                                kind: EntityFingerprintKind::As3Method,
                                canonical_hash: mfp,
                            },
                        );
                    }
                }
                TraitData::Function { function, .. } => {
                    let muri = AfdecUri::as3(movie_alias, &qname, Some(anchor));
                    out.insert(
                        muri.clone(),
                        CanonicalEntityFingerprint {
                            uri: muri,
                            kind: EntityFingerprintKind::As3Method,
                            canonical_hash: canonical_as3_method_fingerprint(abc, function),
                        },
                    );
                }
                TraitData::Slot { .. } | TraitData::Const { .. } | TraitData::Class { .. } => {}
            }
        }
    }
}

fn sanitize_anchor_ns(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

// ============================================================================
// 4. Independent `emit_swf -> re-parse -> semantic graph compare` Verifier
// ============================================================================

/// Executes an independent in-memory `emit_swf -> MovieSnapshot::from_swf_bytes -> WorkspaceGraph`
/// round-trip across every mounted movie in `graph`, comparing:
/// 1. Movie headers, `VmKind`, and root `Stage` bindings,
/// 2. Symbol tables (`CharacterId`, `SymbolKind`, `ExportAssets`, `SymbolClass`, `DefineScalingGrid`, `ImportAssets`),
/// 3. Visual (`Afdec-VG`) and Asset payloads,
/// 4. Persisted [`TimelineModel`] structures (`frame_count`, `labels`, `frame_scripts`, per-track keyframes/filters/blend modes),
/// 5. Constant-pool-order-insensitive canonical semantic fingerprints of every AS3 Class, AS3 Method, AS3 Script, and AS2 Unit,
/// 6. Global [`XrefGraph`](crate::xref::XrefGraph) directed edge sets and cross-SWF `resolved_imports`.
pub fn verify_roundtrip_equivalence(
    graph: &WorkspaceGraph,
) -> Result<RoundtripEquivalenceReport, GraphError> {
    verify_roundtrip_equivalence_with_options(graph, &EmitOptions::default(), false)
}

/// Variant of [`verify_roundtrip_equivalence`] supporting custom [`EmitOptions`] and optional
/// AVM2 constant-pool mark-and-sweep GC compaction (`compact_abc_pools: true`) prior to SWF
/// emission (useful for stress-testing `u30` constant-pool reordering invariance end-to-end).
pub fn verify_roundtrip_equivalence_with_options(
    graph: &WorkspaceGraph,
    emit_opts: &EmitOptions,
    compact_abc_pools: bool,
) -> Result<RoundtripEquivalenceReport, GraphError> {
    let mut reparsed_snapshots = Vec::with_capacity(graph.movie_order.len());
    let mut mismatches = Vec::new();

    for &mid in &graph.movie_order {
        let orig = graph.movies.get(&mid).ok_or_else(|| GraphError::UriNotFound {
            uri: format!("swf://movie_{}", mid.0),
            suggestions: Vec::new(),
        })?;
        let emitted_bytes = if compact_abc_pools && !orig.abcs.is_empty() {
            let mut container_copy = orig.container.clone();
            let compact_opts = AbcEmitOptions {
                compact_pools: true,
            };
            for abc in &orig.abcs {
                write_abc_to_swf(&mut container_copy, abc, &compact_opts)?;
            }
            let (bytes, _) = emit_swf(&container_copy, emit_opts)?;
            bytes
        } else {
            let (bytes, _) = emit_swf(&orig.container, emit_opts)?;
            bytes
        };

        let re_snap = MovieSnapshot::from_swf_bytes(
            mid,
            orig.alias.clone(),
            orig.rel_path.clone(),
            &emitted_bytes,
        )?;
        let verify_rep = verify_container(&re_snap.container, &re_snap.alias);
        if !verify_rep.ok {
            mismatches.push(RoundtripMismatch {
                uri: format!("swf://{}", orig.alias),
                field: "container.verify".to_owned(),
                category: RoundtripMismatchCategory::MovieHeader,
                expected: "verify_container.ok == true".to_owned(),
                actual: format!("diagnostics={:?}", verify_rep.diagnostics),
            });
        }
        reparsed_snapshots.push(re_snap);
    }

    let reparsed = WorkspaceGraph::assemble_with_id(
        graph.workspace_id,
        graph.root_path.clone(),
        reparsed_snapshots,
        graph.sidecar_files.clone(),
    );

    let mut checked_movies = 0usize;
    let mut checked_symbols = 0usize;
    let mut checked_timelines = 0usize;
    let mut checked_code_units = 0usize;

    for &mid in &graph.movie_order {
        let Some(orig_m) = graph.movies.get(&mid) else {
            continue;
        };
        let Some(re_m) = reparsed.movies.get(&mid) else {
            mismatches.push(RoundtripMismatch {
                uri: format!("swf://{}", orig_m.alias),
                field: "movie.presence".to_owned(),
                category: RoundtripMismatchCategory::MovieHeader,
                expected: "mounted".to_owned(),
                actual: "missing".to_owned(),
            });
            continue;
        };
        checked_movies += 1;
        let alias = &orig_m.alias;
        let stage_uri_str = format!("swf://{alias}/stage");

        // 1. Movie Header & Stage-level Bindings
        check_eq(
            &mut mismatches,
            &stage_uri_str,
            "header.version",
            RoundtripMismatchCategory::MovieHeader,
            &orig_m.container.header.version,
            &re_m.container.header.version,
        );
        check_eq(
            &mut mismatches,
            &stage_uri_str,
            "header.frame_size",
            RoundtripMismatchCategory::MovieHeader,
            &orig_m.container.header.frame_size,
            &re_m.container.header.frame_size,
        );
        check_eq(
            &mut mismatches,
            &stage_uri_str,
            "header.frame_rate_fixed8",
            RoundtripMismatchCategory::MovieHeader,
            &orig_m.container.header.frame_rate_fixed8,
            &re_m.container.header.frame_rate_fixed8,
        );
        check_eq(
            &mut mismatches,
            &stage_uri_str,
            "header.frame_count",
            RoundtripMismatchCategory::MovieHeader,
            &orig_m.container.header.frame_count,
            &re_m.container.header.frame_count,
        );
        check_eq(
            &mut mismatches,
            &stage_uri_str,
            "movie.vm",
            RoundtripMismatchCategory::MovieHeader,
            &orig_m.vm,
            &re_m.vm,
        );
        check_eq(
            &mut mismatches,
            &stage_uri_str,
            "stage.as3_class",
            RoundtripMismatchCategory::SymbolTable,
            &orig_m.as3_symbol_bindings.get(&CharacterId::STAGE),
            &re_m.as3_symbol_bindings.get(&CharacterId::STAGE),
        );
        check_eq(
            &mut mismatches,
            &stage_uri_str,
            "stage.canonical_fingerprint",
            RoundtripMismatchCategory::Timeline,
            &canonical_stage_fingerprint(orig_m),
            &canonical_stage_fingerprint(re_m),
        );

        // 2. Symbol Table (ID, Kind, ExportAssets, SymbolClass, DefineScalingGrid, ImportAssets)
        //    + Visual / Asset Payload Canonical Fingerprints
        let all_cids: BTreeSet<CharacterId> = orig_m
            .symbols
            .keys()
            .chain(re_m.symbols.keys())
            .copied()
            .collect();
        for cid in all_cids {
            checked_symbols += 1;
            let sym_uri = SymbolUri::from_id(alias, cid);
            let sym_uri_str = sym_uri.to_string();
            match (orig_m.symbols.get(&cid), re_m.symbols.get(&cid)) {
                (Some(oe), None) => {
                    mismatches.push(RoundtripMismatch {
                        uri: sym_uri_str,
                        field: "symbol.presence".to_owned(),
                        category: RoundtripMismatchCategory::SymbolTable,
                        expected: format!("present ({:?})", oe.kind),
                        actual: "missing".to_owned(),
                    });
                }
                (None, Some(re)) => {
                    mismatches.push(RoundtripMismatch {
                        uri: sym_uri_str,
                        field: "symbol.presence".to_owned(),
                        category: RoundtripMismatchCategory::SymbolTable,
                        expected: "absent".to_owned(),
                        actual: format!("present ({:?})", re.kind),
                    });
                }
                (Some(oe), Some(re)) => {
                    check_eq(
                        &mut mismatches,
                        &sym_uri_str,
                        "symbol.kind",
                        RoundtripMismatchCategory::SymbolTable,
                        &oe.kind,
                        &re.kind,
                    );
                    check_eq(
                        &mut mismatches,
                        &sym_uri_str,
                        "symbol.as2_exports",
                        RoundtripMismatchCategory::SymbolTable,
                        &orig_m.as2_exports.get(&cid),
                        &re_m.as2_exports.get(&cid),
                    );
                    check_eq(
                        &mut mismatches,
                        &sym_uri_str,
                        "symbol.as3_class",
                        RoundtripMismatchCategory::SymbolTable,
                        &orig_m.as3_symbol_bindings.get(&cid),
                        &re_m.as3_symbol_bindings.get(&cid),
                    );
                    check_eq(
                        &mut mismatches,
                        &sym_uri_str,
                        "symbol.scaling_grid",
                        RoundtripMismatchCategory::SymbolTable,
                        &orig_m.scaling_grids.get(&cid),
                        &re_m.scaling_grids.get(&cid),
                    );
                    check_eq(
                        &mut mismatches,
                        &sym_uri_str,
                        "symbol.imports",
                        RoundtripMismatchCategory::SymbolTable,
                        &orig_m.imports.get(&cid),
                        &re_m.imports.get(&cid),
                    );
                    check_eq(
                        &mut mismatches,
                        &sym_uri_str,
                        "symbol.resolved_import",
                        RoundtripMismatchCategory::SymbolTable,
                        &graph.resolved_imports.get(&(mid, cid)),
                        &reparsed.resolved_imports.get(&(mid, cid)),
                    );

                    if oe.kind == re.kind {
                        if matches!(
                            oe.kind,
                            SymbolKind::Shape
                                | SymbolKind::MorphShape
                                | SymbolKind::EditText
                                | SymbolKind::Button
                        ) {
                            let orig_vfp = canonical_visual_fingerprint(graph, &sym_uri)?;
                            let re_vfp = canonical_visual_fingerprint(&reparsed, &sym_uri)?;
                            check_eq(
                                &mut mismatches,
                                &sym_uri_str,
                                "visual.canonical_fingerprint",
                                RoundtripMismatchCategory::VisualOrAsset,
                                &orig_vfp,
                                &re_vfp,
                            );
                        } else if !matches!(oe.kind, SymbolKind::Sprite | SymbolKind::Stage) {
                            let orig_afp = canonical_asset_fingerprint(orig_m, cid);
                            let re_afp = canonical_asset_fingerprint(re_m, cid);
                            check_eq(
                                &mut mismatches,
                                &sym_uri_str,
                                "asset.canonical_fingerprint",
                                RoundtripMismatchCategory::VisualOrAsset,
                                &orig_afp,
                                &re_afp,
                            );
                        }
                    }
                }
                (None, None) => {}
            }
        }
        // Check orphan scaling_grids / bindings / exports pointing to non-existent CharacterIds
        for (&cid, grid) in &orig_m.scaling_grids {
            if !orig_m.symbols.contains_key(&cid) && !cid.is_stage() {
                check_eq(
                    &mut mismatches,
                    &SymbolUri::from_id(alias, cid).to_string(),
                    "symbol.scaling_grid",
                    RoundtripMismatchCategory::SymbolTable,
                    &Some(*grid),
                    &re_m.scaling_grids.get(&cid).copied(),
                );
            }
        }
        for (&cid, cls) in &orig_m.as3_symbol_bindings {
            if !orig_m.symbols.contains_key(&cid) && !cid.is_stage() {
                check_eq(
                    &mut mismatches,
                    &SymbolUri::from_id(alias, cid).to_string(),
                    "symbol.as3_class",
                    RoundtripMismatchCategory::SymbolTable,
                    &Some(cls),
                    &re_m.as3_symbol_bindings.get(&cid),
                );
            }
        }
        for (&cid, exps) in &orig_m.as2_exports {
            if !orig_m.symbols.contains_key(&cid) && !cid.is_stage() {
                check_eq(
                    &mut mismatches,
                    &SymbolUri::from_id(alias, cid).to_string(),
                    "symbol.as2_exports",
                    RoundtripMismatchCategory::SymbolTable,
                    &Some(exps),
                    &re_m.as2_exports.get(&cid),
                );
            }
        }

        // 3. Persisted Timeline Models (Stage + all DefineSprite symbols)
        let all_tl_owners: BTreeSet<CharacterId> = orig_m
            .timelines
            .keys()
            .chain(re_m.timelines.keys())
            .copied()
            .collect();
        for owner in all_tl_owners {
            checked_timelines += 1;
            let tl_uri = if owner.is_stage() {
                stage_uri_str.clone()
            } else {
                SymbolUri::from_id(alias, owner).to_string()
            };
            match (orig_m.timelines.get(&owner), re_m.timelines.get(&owner)) {
                (Some(_), None) => mismatches.push(RoundtripMismatch {
                    uri: tl_uri,
                    field: "timeline.presence".to_owned(),
                    category: RoundtripMismatchCategory::Timeline,
                    expected: "present".to_owned(),
                    actual: "missing".to_owned(),
                }),
                (None, Some(_)) => mismatches.push(RoundtripMismatch {
                    uri: tl_uri,
                    field: "timeline.presence".to_owned(),
                    category: RoundtripMismatchCategory::Timeline,
                    expected: "absent".to_owned(),
                    actual: "present".to_owned(),
                }),
                (Some(otl), Some(rtl)) => {
                    compare_persisted_timelines(&mut mismatches, &tl_uri, otl, rtl);
                }
                (None, None) => {}
            }
        }

        // 4. Code Unit Canonical Fingerprints (AS3 Classes, AS3 Methods, AS3 Scripts, AS2 Units)
        let mut orig_code = BTreeMap::new();
        let mut re_code = BTreeMap::new();
        collect_movie_code_fingerprints(orig_m, &mut orig_code);
        collect_movie_code_fingerprints(re_m, &mut re_code);

        let all_code_uris: BTreeSet<String> =
            orig_code.keys().chain(re_code.keys()).cloned().collect();
        for curi in all_code_uris {
            checked_code_units += 1;
            match (orig_code.get(&curi), re_code.get(&curi)) {
                (Some(ofp), None) => mismatches.push(RoundtripMismatch {
                    uri: curi,
                    field: "code.presence".to_owned(),
                    category: RoundtripMismatchCategory::CodeFingerprint,
                    expected: format!("present ({ofp})"),
                    actual: "missing".to_owned(),
                }),
                (None, Some(rfp)) => mismatches.push(RoundtripMismatch {
                    uri: curi,
                    field: "code.presence".to_owned(),
                    category: RoundtripMismatchCategory::CodeFingerprint,
                    expected: "absent".to_owned(),
                    actual: format!("present ({rfp})"),
                }),
                (Some(ofp), Some(rfp)) => {
                    check_eq(
                        &mut mismatches,
                        &curi,
                        "code.canonical_fingerprint",
                        RoundtripMismatchCategory::CodeFingerprint,
                        ofp,
                        rfp,
                    );
                }
                (None, None) => {}
            }
        }
    }

    // 5. Global `XrefGraph` Directed Edge Set Consistency
    let orig_edges_by_from = group_xref_edges_by_from(&graph.xref);
    let re_edges_by_from = group_xref_edges_by_from(&reparsed.xref);
    let checked_xref_edges = graph.xref.edge_count().max(reparsed.xref.edge_count());

    let all_from_nodes: BTreeSet<XrefNodeId> = orig_edges_by_from
        .keys()
        .chain(re_edges_by_from.keys())
        .cloned()
        .collect();
    for from_node in all_from_nodes {
        let orig_set = orig_edges_by_from.get(&from_node);
        let re_set = re_edges_by_from.get(&from_node);
        if orig_set != re_set {
            let owner_uri = graph.format_xref_node(&from_node);
            let fmt_set = |s: Option<&BTreeSet<ComparableXrefEdge>>, ws: &WorkspaceGraph| -> String {
                let Some(set) = s else {
                    return "[]".to_owned();
                };
                let items: Vec<String> = set
                    .iter()
                    .map(|e| {
                        format!(
                            "{:?} -> {} ({:?})",
                            e.0.kind,
                            ws.format_xref_node(&e.0.to),
                            e.0.location_hint
                        )
                    })
                    .collect();
                format!("[{}]", items.join(", "))
            };
            mismatches.push(RoundtripMismatch {
                uri: owner_uri,
                field: "xref.outgoing_edges".to_owned(),
                category: RoundtripMismatchCategory::XrefEdgeSet,
                expected: fmt_set(orig_set, graph),
                actual: fmt_set(re_set, &reparsed),
            });
        }
    }

    // Also verify cross-SWF external URL resolution parity across all movies
    for &mid in &graph.movie_order {
        if let Some(m) = graph.movies.get(&mid) {
            for (raw_url, _) in m.imports.values() {
                let orig_res = graph.resolve_external_url(Some(mid), raw_url);
                let re_res = reparsed.resolve_external_url(Some(mid), raw_url);
                if matches!(orig_res, ExternalUrlResolution::Resolved(_)) && orig_res != re_res {
                    mismatches.push(RoundtripMismatch {
                        uri: format!("swf://{}", m.alias),
                        field: format!("imports.url_resolution({raw_url})"),
                        category: RoundtripMismatchCategory::SymbolTable,
                        expected: format!("{orig_res:?}"),
                        actual: format!("{re_res:?}"),
                    });
                }
            }
        }
    }

    Ok(RoundtripEquivalenceReport {
        ok: mismatches.is_empty(),
        checked_movies,
        checked_symbols,
        checked_timelines,
        checked_code_units,
        checked_xref_edges,
        mismatches,
    })
}

fn check_eq<T: PartialEq + std::fmt::Debug>(
    mismatches: &mut Vec<RoundtripMismatch>,
    uri: &str,
    field: &str,
    category: RoundtripMismatchCategory,
    expected: &T,
    actual: &T,
) {
    if expected != actual {
        mismatches.push(RoundtripMismatch {
            uri: uri.to_owned(),
            field: field.to_owned(),
            category,
            expected: format!("{expected:?}"),
            actual: format!("{actual:?}"),
        });
    }
}

fn compare_persisted_timelines(
    mismatches: &mut Vec<RoundtripMismatch>,
    uri: &str,
    otl: &TimelineModel,
    rtl: &TimelineModel,
) {
    check_eq(
        mismatches,
        uri,
        "timeline.frame_count",
        RoundtripMismatchCategory::Timeline,
        &otl.frame_count,
        &rtl.frame_count,
    );
    check_eq(
        mismatches,
        uri,
        "timeline.labels",
        RoundtripMismatchCategory::Timeline,
        &otl.labels,
        &rtl.labels,
    );

    let orig_scripts: Vec<(u16, u32, String)> = otl
        .frame_scripts
        .iter()
        .map(|s| (s.frame, s.action_index, s.uri.to_string()))
        .collect();
    let re_scripts: Vec<(u16, u32, String)> = rtl
        .frame_scripts
        .iter()
        .map(|s| (s.frame, s.action_index, s.uri.to_string()))
        .collect();
    check_eq(
        mismatches,
        uri,
        "timeline.frame_scripts",
        RoundtripMismatchCategory::Timeline,
        &orig_scripts,
        &re_scripts,
    );

    check_eq(
        mismatches,
        uri,
        "timeline.track_count",
        RoundtripMismatchCategory::Timeline,
        &otl.tracks.len(),
        &rtl.tracks.len(),
    );

    let pair_len = otl.tracks.len().min(rtl.tracks.len());
    for i in 0..pair_len {
        let otr = &otl.tracks[i];
        let rtr = &rtl.tracks[i];
        if canonical_timeline_track_fingerprint(otr) == canonical_timeline_track_fingerprint(rtr) {
            continue;
        }
        let prefix = format!(
            "timeline.tracks[{i}](depth={},frames={}..={})",
            otr.depth, otr.start_frame, otr.end_frame
        );
        check_eq(
            mismatches,
            uri,
            &format!("{prefix}.depth"),
            RoundtripMismatchCategory::Timeline,
            &otr.depth,
            &rtr.depth,
        );
        check_eq(
            mismatches,
            uri,
            &format!("{prefix}.character_id"),
            RoundtripMismatchCategory::Timeline,
            &otr.character_id,
            &rtr.character_id,
        );
        check_eq(
            mismatches,
            uri,
            &format!("{prefix}.class_name"),
            RoundtripMismatchCategory::Timeline,
            &otr.class_name,
            &rtr.class_name,
        );
        check_eq(
            mismatches,
            uri,
            &format!("{prefix}.has_image"),
            RoundtripMismatchCategory::Timeline,
            &otr.has_image,
            &rtr.has_image,
        );
        check_eq(
            mismatches,
            uri,
            &format!("{prefix}.instance_name"),
            RoundtripMismatchCategory::Timeline,
            &otr.instance_name,
            &rtr.instance_name,
        );
        check_eq(
            mismatches,
            uri,
            &format!("{prefix}.frame_span"),
            RoundtripMismatchCategory::Timeline,
            &(otr.start_frame, otr.end_frame),
            &(rtr.start_frame, rtr.end_frame),
        );
        check_eq(
            mismatches,
            uri,
            &format!("{prefix}.clip_depth"),
            RoundtripMismatchCategory::Timeline,
            &otr.clip_depth,
            &rtr.clip_depth,
        );
        check_eq(
            mismatches,
            uri,
            &format!("{prefix}.clip_actions"),
            RoundtripMismatchCategory::Timeline,
            &otr.clip_actions,
            &rtr.clip_actions,
        );
        check_eq(
            mismatches,
            uri,
            &format!("{prefix}.keyframes"),
            RoundtripMismatchCategory::Timeline,
            &otr.keyframes,
            &rtr.keyframes,
        );
    }
}

fn collect_movie_code_fingerprints(movie: &MovieSnapshot, out: &mut BTreeMap<String, String>) {
    for unit in &movie.as2_units {
        if let Some(fp) = canonical_as2_unit_fingerprint(movie, unit.unit_id) {
            out.insert(unit.uri.to_string(), fp);
        }
    }

    let mut abc_entries = BTreeMap::new();
    for (abc_pos, abc) in movie.abcs.iter().enumerate() {
        collect_abc_canonical_code_entries(&movie.alias, abc, &mut abc_entries);
        for sidx in 0..abc.scripts.len() {
            if let Some(sfp) = canonical_as3_script_fingerprint(abc, sidx) {
                out.insert(
                    format!("swf://{}/as3/<abc{abc_pos}_script{sidx}>", movie.alias),
                    sfp,
                );
            }
        }
    }
    for (uri, entry) in abc_entries {
        out.insert(uri.to_string(), entry.canonical_hash);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ComparableXrefEdge(XrefEdge);

impl PartialOrd for ComparableXrefEdge {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ComparableXrefEdge {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (&self.0.from, &self.0.to, self.0.kind, &self.0.location_hint).cmp(&(
            &other.0.from,
            &other.0.to,
            other.0.kind,
            &other.0.location_hint,
        ))
    }
}

fn group_xref_edges_by_from(
    xref: &crate::xref::XrefGraph,
) -> BTreeMap<XrefNodeId, BTreeSet<ComparableXrefEdge>> {
    let mut map: BTreeMap<XrefNodeId, BTreeSet<ComparableXrefEdge>> = BTreeMap::new();
    for edge in xref.all_edges() {
        map.entry(edge.from.clone())
            .or_default()
            .insert(ComparableXrefEdge(edge.clone()));
    }
    map
}
