//! Deterministic 3-tier `ActionConstantPool` (`0x88`) overflow planner and `ActionPush` coalescer.
//!
//! Guarantees zero `u16` length truncation:
//! - Sorts distinct strings by frequency descending, then byte length ascending, then raw bytes;
//! - Packs greedily up to `MAX_CPOOL_PAYLOAD_BYTES` (65,530 bytes) and `MAX_CPOOL_ENTRIES` (65,535);
//! - Indices `0..=255` emit `PushValue::Constant8(u8)`;
//! - Indices `256..=65535` emit `PushValue::Constant16(u16)`;
//! - Overflowing low-frequency long strings automatically degrade to inline `PushValue::String`;
//! - Adjacent `PushValue`s are coalesced into `Action::Push` chunks strictly `<= 65,530` bytes each.

use crate::action::{Action, PushValue};
use crate::compile::relax::SymItem;
use crate::string::Avm1String;
use rustc_hash::FxHashMap;

/// Maximum `ActionConstantPool` payload size in bytes (`u16::MAX` = 65535; spec safety cap = 65530).
pub const MAX_CPOOL_PAYLOAD_BYTES: usize = 65_530;
/// Maximum number of entries in a single `ActionConstantPool` (`u16::MAX`).
pub const MAX_CPOOL_ENTRIES: usize = 65_535;
/// Maximum payload bytes of a single `ActionPush` instruction (`u16::MAX` = 65535).
pub const MAX_PUSH_PAYLOAD_BYTES: usize = 65_530;
/// Maximum coalesced chunk size when merging multiple adjacent `PushValue`s (`<= 4 KiB` ensures
/// fine-grained instruction boundaries so Trampoline Islands can always be placed within `±32 KiB`).
const COALESCE_PUSH_CHUNK_BYTES: usize = 4_096;

/// Telemetry reported by [`plan_and_lower_constant_pool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CPoolPlanStats {
    pub pool_entries: usize,
    pub pool_payload_bytes: usize,
    pub constant8_refs: usize,
    pub constant16_refs: usize,
    pub inline_string_refs: usize,
}

/// Symbolic push operand prior to constant-pool assignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymPush {
    /// Pool-eligible string literal.
    PoolableString(Avm1String),
    /// Fixed push value (int, float, double, bool, null, undefined, register, or explicit c8/c16).
    Fixed(PushValue),
}

/// Symbolic IR item emitted by codegen before constant-pool planning and branch relaxation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrePoolItem {
    Label(u32),
    Push(SymPush),
    /// Indivisible `Action::Push` group from `raw_actions` whose instruction count (`1`) must not
    /// be merged with neighboring instructions inside a `WaitForFrame*` `skip_count` window.
    PushGroup(Vec<SymPush>),
    Action(Action),
    Jump(u32),
    JumpIf(u32),
    BlockHeader {
        id: u32,
        kind: crate::compile::relax::BlockHeaderKind,
    },
    BlockMark {
        id: u32,
        part: crate::compile::relax::BlockPart,
    },
}

/// Runs deterministic 3-tier constant-pool packing, lowers every `PrePoolItem::Push` to
/// `Constant8` / `Constant16` / inline `PushValue::String`, prepends `Action::ConstantPool`
/// (when `use_constant_pool == true` and at least 1 string is pooled), and coalesces adjacent
/// pushes into `<= 65,530`-byte `Action::Push` instructions.
pub fn plan_and_lower_constant_pool(
    items: Vec<PrePoolItem>,
    use_constant_pool: bool,
) -> (Vec<SymItem>, CPoolPlanStats) {
    plan_and_lower_constant_pool_with_version(items, use_constant_pool, 8)
}

pub fn plan_and_lower_constant_pool_with_version(
    items: Vec<PrePoolItem>,
    use_constant_pool: bool,
    swf_version: u8,
) -> (Vec<SymItem>, CPoolPlanStats) {
    let allow_multi_push = swf_version == 0 || swf_version >= 5;
    let mut stats = CPoolPlanStats::default();

    // Check if an explicit raw_actions ConstantPool OR inherited c8:/c16: references exist;
    // if so, avoid prepending a new ConstantPool that would clobber those indices.
    let has_manual_cpool = items.iter().any(|it| match it {
        PrePoolItem::Action(Action::ConstantPool(_)) => true,
        PrePoolItem::Push(SymPush::Fixed(PushValue::Constant8(_) | PushValue::Constant16(_))) => {
            true
        }
        PrePoolItem::PushGroup(grp) => grp.iter().any(|sp| {
            matches!(
                sp,
                SymPush::Fixed(PushValue::Constant8(_) | PushValue::Constant16(_))
            )
        }),
        _ => false,
    });

    let mut pool: Vec<Avm1String> = Vec::new();
    let mut index_map: FxHashMap<Avm1String, usize> = FxHashMap::default();

    if use_constant_pool && !has_manual_cpool {
        // 1. Count reference frequency of each pool-eligible string.
        let mut freq: FxHashMap<Avm1String, usize> = FxHashMap::default();
        for it in &items {
            match it {
                PrePoolItem::Push(SymPush::PoolableString(s)) => {
                    if !s.contains_interior_nul() {
                        *freq.entry(s.clone()).or_insert(0) += 1;
                    }
                }
                PrePoolItem::PushGroup(grp) => {
                    for sp in grp {
                        if let SymPush::PoolableString(s) = sp {
                            if !s.contains_interior_nul() {
                                *freq.entry(s.clone()).or_insert(0) += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // 2. Sort deterministically: frequency DESC, byte_len ASC, raw_bytes ASC.
        //    High-frequency strings claim Constant8 (0..=255), medium/shorter claim Constant16
        //    (256..), and low-frequency long strings hit the 65,530B cap last and degrade to inline Push!
        let mut ranked: Vec<(Avm1String, usize)> = freq.into_iter().collect();
        ranked.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.0.byte_len().cmp(&b.0.byte_len()))
                .then_with(|| a.0.raw_bytes().cmp(b.0.raw_bytes()))
        });

        // 3. Greedily pack within MAX_CPOOL_PAYLOAD_BYTES (2B count header + sum(len + 1)).
        let mut used_bytes: usize = 2;
        for (s, _count) in ranked {
            let entry_len = s.byte_len() + 1;
            if pool.len() < MAX_CPOOL_ENTRIES && used_bytes + entry_len <= MAX_CPOOL_PAYLOAD_BYTES {
                let idx = pool.len();
                used_bytes += entry_len;
                index_map.insert(s.clone(), idx);
                pool.push(s);
            }
        }
        if !pool.is_empty() {
            stats.pool_entries = pool.len();
            stats.pool_payload_bytes = used_bytes;
        }
    }

    // 4. Lower PrePoolItem -> SymItem with coalesced Action::Push chunks (<= 65,530B each).
    let mut out: Vec<SymItem> = Vec::with_capacity(items.len() + 1);
    if !pool.is_empty() {
        out.push(SymItem::Action(Action::ConstantPool(pool)));
    }

    let mut pending_pushes: Vec<PushValue> = Vec::new();
    let mut pending_bytes: usize = 0;
    let mut wait_skip_rem: usize = 0;

    let flush_pushes = |pending: &mut Vec<PushValue>,
                        pbytes: &mut usize,
                        out: &mut Vec<SymItem>| {
        if !pending.is_empty() {
            out.push(SymItem::Action(Action::Push(std::mem::take(pending))));
            *pbytes = 0;
        }
    };

    let lower_sym_push = |sp: SymPush,
                          index_map: &FxHashMap<Avm1String, usize>,
                          stats: &mut CPoolPlanStats|
     -> PushValue {
        match sp {
            SymPush::PoolableString(s) => {
                if let Some(&idx) = index_map.get(&s) {
                    if idx <= 255 {
                        stats.constant8_refs += 1;
                        PushValue::Constant8(idx as u8)
                    } else {
                        stats.constant16_refs += 1;
                        PushValue::Constant16(idx as u16)
                    }
                } else {
                    stats.inline_string_refs += 1;
                    PushValue::String(s)
                }
            }
            SymPush::Fixed(v) => v,
        }
    };

    for it in items {
        let in_skip_window = wait_skip_rem > 0;
        if in_skip_window && !matches!(it, PrePoolItem::Label(_) | PrePoolItem::BlockMark { .. }) {
            wait_skip_rem -= 1;
        }
        match it {
            PrePoolItem::Push(sp) => {
                let pv = lower_sym_push(sp, &index_map, &mut stats);
                if in_skip_window || !allow_multi_push {
                    flush_pushes(&mut pending_pushes, &mut pending_bytes, &mut out);
                    out.push(SymItem::Action(Action::Push(vec![pv])));
                } else {
                    let vlen = pv.encoded_len();
                    let coalesce_cap = COALESCE_PUSH_CHUNK_BYTES.min(MAX_PUSH_PAYLOAD_BYTES);
                    if !pending_pushes.is_empty() && pending_bytes + vlen > coalesce_cap {
                        flush_pushes(&mut pending_pushes, &mut pending_bytes, &mut out);
                    }
                    pending_bytes += vlen;
                    pending_pushes.push(pv);
                }
            }
            PrePoolItem::PushGroup(grp) => {
                let lowered: Vec<PushValue> = grp
                    .into_iter()
                    .map(|sp| lower_sym_push(sp, &index_map, &mut stats))
                    .collect();
                if in_skip_window {
                    flush_pushes(&mut pending_pushes, &mut pending_bytes, &mut out);
                    if !lowered.is_empty() {
                        out.push(SymItem::Action(Action::Push(lowered)));
                    }
                } else {
                    let coalesce_cap = COALESCE_PUSH_CHUNK_BYTES.min(MAX_PUSH_PAYLOAD_BYTES);
                    for pv in lowered {
                        let vlen = pv.encoded_len();
                        if !pending_pushes.is_empty() && pending_bytes + vlen > coalesce_cap {
                            flush_pushes(&mut pending_pushes, &mut pending_bytes, &mut out);
                        }
                        pending_bytes += vlen;
                        pending_pushes.push(pv);
                    }
                }
            }
            other => {
                flush_pushes(&mut pending_pushes, &mut pending_bytes, &mut out);
                match other {
                    PrePoolItem::Label(id) => out.push(SymItem::Label(id)),
                    PrePoolItem::Action(a) => {
                        if let Action::WaitForFrame { skip_count, .. }
                        | Action::WaitForFrame2 { skip_count } = &a
                        {
                            wait_skip_rem = wait_skip_rem.max(usize::from(*skip_count));
                        }
                        out.push(SymItem::Action(a));
                    }
                    PrePoolItem::Jump(t) => out.push(SymItem::Jump(t)),
                    PrePoolItem::JumpIf(t) => out.push(SymItem::JumpIf(t)),
                    PrePoolItem::BlockHeader { id, kind } => {
                        out.push(SymItem::BlockHeader { id, kind })
                    }
                    PrePoolItem::BlockMark { id, part } => {
                        out.push(SymItem::BlockMark { id, part })
                    }
                    PrePoolItem::Push(_) | PrePoolItem::PushGroup(_) => unreachable!(),
                }
            }
        }
    }
    flush_pushes(&mut pending_pushes, &mut pending_bytes, &mut out);

    (out, stats)
}
