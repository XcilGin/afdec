//! Iterative 16-bit signed branch relaxation (`ActionIf` -> `Not; If +5; Jump`),
//! Safe-Gap & Self-Guarded **Trampoline Island** synthesis for >32 KB jumps, and exact `u16`
//! nested block size resolution (`DefineFunction`, `DefineFunction2`, `With`, `Try`).

use crate::action::{encode_action, Action, DefineFunction2Header, TryHeader};
use crate::error::As2DialectError;
use crate::string::Avm1String;
use rustc_hash::FxHashMap;

/// Target hop stride for synthesized Trampoline Islands (well inside `i16::MAX = 32767`).
const TRAMPOLINE_STRIDE_BYTES: i64 = 26_000;
const TRAMPOLINE_MIN_STEP: i64 = 12_000;
const TRAMPOLINE_MAX_STEP: i64 = 29_000;
const BASE_MAX_RELAX_PASSES: usize = 2_048;

/// Nested block header kind whose `u16` byte size(s) are resolved from final relaxed layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockHeaderKind {
    DefineFunction {
        name: Avm1String,
        params: Vec<Avm1String>,
    },
    DefineFunction2(DefineFunction2Header),
    With,
    Try(TryHeader),
}

impl BlockHeaderKind {
    /// Exact encoded byte length of this header action itself (independent of body size!).
    pub fn header_encoded_len(&self) -> usize {
        match self {
            Self::DefineFunction { name, params } => Action::DefineFunction {
                name: name.clone(),
                params: params.clone(),
                code_size: 0,
            }
            .encoded_len(),
            Self::DefineFunction2(h) => Action::DefineFunction2(h.clone()).encoded_len(),
            Self::With => Action::With { size: 0 }.encoded_len(),
            Self::Try(h) => Action::Try(h.clone()).encoded_len(),
        }
    }

    pub fn is_function(&self) -> bool {
        matches!(self, Self::DefineFunction { .. } | Self::DefineFunction2(_))
    }
}

/// Boundary marker paired with a [`BlockHeaderKind`] by `id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockPart {
    TryEnd,
    CatchEnd,
    BodyEnd,
}

/// Post-constant-pool symbolic instruction item fed into [`relax_and_encode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymItem {
    Label(u32),
    Action(Action),
    Jump(u32),
    JumpIf(u32),
    BlockHeader { id: u32, kind: BlockHeaderKind },
    BlockMark { id: u32, part: BlockPart },
}

impl SymItem {
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Label(_) | Self::BlockMark { .. } => 0,
            Self::Action(a) => a.encoded_len(),
            Self::Jump(_) | Self::JumpIf(_) => 5,
            Self::BlockHeader { kind, .. } => kind.header_encoded_len(),
        }
    }

    #[inline]
    fn is_unconditional_terminator(&self) -> bool {
        matches!(
            self,
            Self::Jump(_) | Self::Action(Action::Return | Action::Throw | Action::End)
        )
    }
}

/// Output of [`relax_and_encode`].
#[derive(Debug, Clone)]
pub struct RelaxOutput {
    pub bytes: Vec<u8>,
    pub relaxed_ifs: usize,
    pub trampolines_inserted: usize,
    pub passes: usize,
}

/// Relaxes all out-of-range `JumpIf` and `Jump` branches (inserting Safe-Gap or Self-Guarded
/// Trampoline Islands when a jump spans `> ±32767` bytes), resolves exact `u16` block sizes,
/// and encodes the final verified-layout AVM1 bytecode vector.
pub fn relax_and_encode(mut items: Vec<SymItem>) -> Result<RelaxOutput, As2DialectError> {
    let mut next_synth_label: u32 = items
        .iter()
        .filter_map(|it| match it {
            SymItem::Label(id) | SymItem::Jump(id) | SymItem::JumpIf(id) => Some(*id),
            _ => None,
        })
        .max()
        .unwrap_or(0)
        .saturating_add(1);

    let mut relaxed_ifs = 0usize;
    let mut trampolines_inserted = 0usize;
    let mut passes = 0usize;
    let max_passes = items.len().saturating_mul(4).max(BASE_MAX_RELAX_PASSES);

    loop {
        passes += 1;
        if passes > max_passes {
            return Err(As2DialectError::Compile {
                span: None,
                message: "AVM1 branch relaxation exceeded maximum convergence passes".to_owned(),
            });
        }

        // 1. Compute exact byte offset of every item, every label, enclosing scope tuple
        //    `(fn_id, try_part_scope, with_id)`, and `WaitForFrame*` action-count skip windows.
        let mut offsets: Vec<i64> = Vec::with_capacity(items.len() + 1);
        let mut label_offsets: FxHashMap<u32, i64> = FxHashMap::default();
        let mut scope_owner: Vec<(u32, u32, u32)> = Vec::with_capacity(items.len());
        let mut in_wait_skip_window: Vec<bool> = vec![false; items.len()];
        let mut fn_stack: Vec<u32> = Vec::new();
        let mut try_stack: Vec<(u32, u8)> = Vec::new();
        let mut with_stack: Vec<u32> = Vec::new();
        let mut block_kinds: FxHashMap<u32, u8> = FxHashMap::default(); // 1=fn, 2=try, 3=with
        let mut wait_skip_rem: usize = 0;

        let mut cursor: i64 = 0;
        for (idx, it) in items.iter().enumerate() {
            offsets.push(cursor);
            let cur_fn = fn_stack.last().copied().unwrap_or(0);
            let cur_try = try_stack
                .last()
                .map(|&(id, part)| (id << 2) | u32::from(part))
                .unwrap_or(0);
            let cur_with = with_stack.last().copied().unwrap_or(0);
            scope_owner.push((cur_fn, cur_try, cur_with));

            if wait_skip_rem > 0 {
                in_wait_skip_window[idx] = true;
                if !matches!(it, SymItem::Label(_) | SymItem::BlockMark { .. }) {
                    wait_skip_rem -= 1;
                }
            }

            match it {
                SymItem::Label(id) => {
                    label_offsets.insert(*id, cursor);
                }
                SymItem::Action(
                    Action::WaitForFrame { skip_count, .. }
                    | Action::WaitForFrame2 { skip_count },
                ) => {
                    in_wait_skip_window[idx] = true;
                    wait_skip_rem = wait_skip_rem.max(usize::from(*skip_count));
                }
                SymItem::BlockHeader { id, kind } => match kind {
                    BlockHeaderKind::DefineFunction { .. }
                    | BlockHeaderKind::DefineFunction2(_) => {
                        block_kinds.insert(*id, 1);
                        fn_stack.push(*id);
                    }
                    BlockHeaderKind::Try(_) => {
                        block_kinds.insert(*id, 2);
                        try_stack.push((*id, 0));
                    }
                    BlockHeaderKind::With => {
                        block_kinds.insert(*id, 3);
                        with_stack.push(*id);
                    }
                },
                SymItem::BlockMark { id, part } => match (block_kinds.get(id).copied(), part) {
                    (Some(1), BlockPart::BodyEnd) => {
                        fn_stack.pop();
                    }
                    (Some(2), BlockPart::TryEnd) => {
                        if let Some(top) = try_stack.last_mut() {
                            top.1 = 1;
                        }
                    }
                    (Some(2), BlockPart::CatchEnd) => {
                        if let Some(top) = try_stack.last_mut() {
                            top.1 = 2;
                        }
                    }
                    (Some(2), BlockPart::BodyEnd) => {
                        try_stack.pop();
                    }
                    (Some(3), BlockPart::BodyEnd) => {
                        with_stack.pop();
                    }
                    _ => {}
                },
                _ => {}
            }
            cursor += it.byte_len() as i64;
        }
        offsets.push(cursor);

        // 2. Step A: Relax any out-of-range `JumpIf(target)` into `Not; If(+5 -> skip); Jump(target); skip:`.
        let mut did_relax_if = false;
        let mut rebuilt: Vec<SymItem> = Vec::with_capacity(items.len());
        for (idx, it) in items.iter().enumerate() {
            if let SymItem::JumpIf(tgt) = *it {
                let target_off = *label_offsets.get(&tgt).ok_or_else(|| {
                    As2DialectError::Compile {
                        span: None,
                        message: format!("undefined branch label {tgt}"),
                    }
                })?;
                let delta = target_off - (offsets[idx] + 5);
                if delta < i64::from(i16::MIN) || delta > i64::from(i16::MAX) {
                    let skip_lbl = next_synth_label;
                    next_synth_label = next_synth_label.saturating_add(1);
                    rebuilt.push(SymItem::Action(Action::Not));
                    rebuilt.push(SymItem::JumpIf(skip_lbl));
                    rebuilt.push(SymItem::Jump(tgt));
                    rebuilt.push(SymItem::Label(skip_lbl));
                    relaxed_ifs += 1;
                    did_relax_if = true;
                    continue;
                }
            }
            rebuilt.push(it.clone());
        }
        if did_relax_if {
            items = rebuilt;
            continue;
        }

        // 3. Step B: Synthesize a Trampoline Island for the first out-of-range unconditional `Jump(target)`.
        let mut bad_jump: Option<(usize, u32, i64)> = None;
        for (idx, it) in items.iter().enumerate() {
            if let SymItem::Jump(tgt) = *it {
                let target_off = *label_offsets.get(&tgt).ok_or_else(|| {
                    As2DialectError::Compile {
                        span: None,
                        message: format!("undefined jump label {tgt}"),
                    }
                })?;
                let delta = target_off - (offsets[idx] + 5);
                if delta < i64::from(i16::MIN) || delta > i64::from(i16::MAX) {
                    bad_jump = Some((idx, tgt, delta));
                    break;
                }
            }
        }

        if let Some((j_idx, tgt, delta)) = bad_jump {
            let src_end = offsets[j_idx] + 5;
            let src_scope = scope_owner[j_idx];
            let forward = delta > 0;
            let desired_off = if forward {
                src_end + TRAMPOLINE_STRIDE_BYTES
            } else {
                src_end - TRAMPOLINE_STRIDE_BYTES
            };
            let (win_lo, win_hi) = if forward {
                (src_end + TRAMPOLINE_MIN_STEP, src_end + TRAMPOLINE_MAX_STEP)
            } else {
                (src_end - TRAMPOLINE_MAX_STEP, src_end - TRAMPOLINE_MIN_STEP)
            };

            // Candidate insertion point `k` must share the same enclosing `(fn, try_part, with)`
            // scope, must NEVER land inside a `WaitForFrame*` `skip_count` window, and must lie
            // strictly within reachable i16 range of `src_end`.
            let mut best_gap: Option<(usize, i64)> = None;
            let mut best_guarded: Option<(usize, i64)> = None;

            for k in 1..items.len() {
                let same_try_or_later_part = scope_owner[k].1 == src_scope.1
                    || (src_scope.1 != 0
                        && (scope_owner[k].1 >> 2) == (src_scope.1 >> 2)
                        && (scope_owner[k].1 & 3) > (src_scope.1 & 3));
                if scope_owner[k].0 != src_scope.0
                    || scope_owner[k].2 != src_scope.2
                    || !same_try_or_later_part
                    || in_wait_skip_window[k]
                {
                    continue;
                }
                let off = offsets[k];
                let step = off - src_end;
                let within_hard_limit = if forward {
                    (1..=31_000).contains(&step)
                } else {
                    (-31_000..0).contains(&step)
                };
                if !within_hard_limit {
                    continue;
                }
                let dist = (off - desired_off).abs();
                let in_pref_window = off >= win_lo && off <= win_hi;

                // Safe Gap (0 fallthrough cost): immediately after an unconditional terminator!
                if items[k - 1].is_unconditional_terminator()
                    && in_pref_window
                    && best_gap.map_or(true, |(_, d)| dist < d)
                {
                    best_gap = Some((k, dist));
                }
                // Self-Guarded Island: valid at ANY same-scope non-WaitForFrame instruction boundary!
                if !matches!(items[k - 1], SymItem::BlockHeader { .. }) {
                    let score = if in_pref_window { dist } else { dist + 100_000 };
                    if best_guarded.map_or(true, |(_, d)| score < d) {
                        best_guarded = Some((k, score));
                    }
                }
            }

            let hop_lbl = next_synth_label;
            next_synth_label = next_synth_label.saturating_add(1);

            if let Some((ins_idx, _)) = best_gap {
                items[j_idx] = SymItem::Jump(hop_lbl);
                items.splice(
                    ins_idx..ins_idx,
                    [SymItem::Label(hop_lbl), SymItem::Jump(tgt)],
                );
            } else if let Some((ins_idx, _)) = best_guarded {
                let around_lbl = next_synth_label;
                next_synth_label = next_synth_label.saturating_add(1);
                items[j_idx] = SymItem::Jump(hop_lbl);
                items.splice(
                    ins_idx..ins_idx,
                    [
                        SymItem::Jump(around_lbl),
                        SymItem::Label(hop_lbl),
                        SymItem::Jump(tgt),
                        SymItem::Label(around_lbl),
                    ],
                );
            } else {
                return Err(As2DialectError::Compile {
                    span: None,
                    message: format!(
                        "unable to place Trampoline Island for out-of-range branch (delta={delta})"
                    ),
                });
            }

            trampolines_inserted += 1;
            continue;
        }

        // 4. All branches are strictly within i16::MIN..=i16::MAX! Resolve exact u16 block sizes and emit bytes.
        let mut block_starts: FxHashMap<u32, i64> = FxHashMap::default();
        let mut block_try_ends: FxHashMap<u32, i64> = FxHashMap::default();
        let mut block_catch_ends: FxHashMap<u32, i64> = FxHashMap::default();
        let mut block_body_ends: FxHashMap<u32, i64> = FxHashMap::default();

        for (idx, it) in items.iter().enumerate() {
            match it {
                SymItem::BlockHeader { id, kind } => {
                    block_starts.insert(*id, offsets[idx] + kind.header_encoded_len() as i64);
                }
                SymItem::BlockMark { id, part } => match part {
                    BlockPart::TryEnd => {
                        block_try_ends.insert(*id, offsets[idx]);
                    }
                    BlockPart::CatchEnd => {
                        block_catch_ends.insert(*id, offsets[idx]);
                    }
                    BlockPart::BodyEnd => {
                        block_body_ends.insert(*id, offsets[idx]);
                    }
                },
                _ => {}
            }
        }

        let mut bytes = Vec::with_capacity(cursor.max(0) as usize);
        for (idx, it) in items.iter().enumerate() {
            match it {
                SymItem::Label(_) | SymItem::BlockMark { .. } => {}
                SymItem::Action(a) => {
                    encode_action(a, &mut bytes)?;
                }
                SymItem::Jump(tgt) => {
                    let target_off = label_offsets[tgt];
                    let delta = target_off - (offsets[idx] + 5);
                    let off = i16::try_from(delta)
                        .map_err(|_| crate::error::Avm1Error::BranchOffsetOverflow(delta))?;
                    encode_action(&Action::Jump(off), &mut bytes)?;
                }
                SymItem::JumpIf(tgt) => {
                    let target_off = label_offsets[tgt];
                    let delta = target_off - (offsets[idx] + 5);
                    let off = i16::try_from(delta)
                        .map_err(|_| crate::error::Avm1Error::BranchOffsetOverflow(delta))?;
                    encode_action(&Action::If(off), &mut bytes)?;
                }
                SymItem::BlockHeader { id, kind } => {
                    let start = block_starts[id];
                    let end = *block_body_ends.get(id).ok_or_else(|| {
                        As2DialectError::Compile {
                            span: None,
                            message: format!("missing BodyEnd marker for block {id}"),
                        }
                    })?;
                    match kind {
                        BlockHeaderKind::DefineFunction { name, params } => {
                            let sz = checked_u16_span(start, end)?;
                            encode_action(
                                &Action::DefineFunction {
                                    name: name.clone(),
                                    params: params.clone(),
                                    code_size: sz,
                                },
                                &mut bytes,
                            )?;
                        }
                        BlockHeaderKind::DefineFunction2(hdr) => {
                            let sz = checked_u16_span(start, end)?;
                            let mut h = hdr.clone();
                            h.code_size = sz;
                            encode_action(&Action::DefineFunction2(h), &mut bytes)?;
                        }
                        BlockHeaderKind::With => {
                            let sz = checked_u16_span(start, end)?;
                            encode_action(&Action::With { size: sz }, &mut bytes)?;
                        }
                        BlockHeaderKind::Try(hdr) => {
                            let try_end = *block_try_ends.get(id).unwrap_or(&end);
                            let catch_end = *block_catch_ends.get(id).unwrap_or(&try_end);
                            let try_size = checked_u16_span(start, try_end)?;
                            let catch_size = if hdr.has_catch {
                                checked_u16_span(try_end, catch_end)?
                            } else {
                                0
                            };
                            let finally_size = if hdr.has_finally {
                                checked_u16_span(catch_end, end)?
                            } else {
                                0
                            };
                            let mut h = hdr.clone();
                            h.try_size = try_size;
                            h.catch_size = catch_size;
                            h.finally_size = finally_size;
                            encode_action(&Action::Try(h), &mut bytes)?;
                        }
                    }
                }
            }
        }

        return Ok(RelaxOutput {
            bytes,
            relaxed_ifs,
            trampolines_inserted,
            passes,
        });
    }
}

fn checked_u16_span(start: i64, end: i64) -> Result<u16, As2DialectError> {
    let diff = end - start;
    if diff < 0 || diff > i64::from(u16::MAX) {
        return Err(As2DialectError::Compile {
            span: None,
            message: format!(
                "AVM1 scoped block size {diff} bytes exceeds 16-bit limit (0..=65535)"
            ),
        });
    }
    Ok(diff as u16)
}
