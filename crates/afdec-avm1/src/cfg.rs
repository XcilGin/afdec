//! Multi-entry anti-obfuscation AVM1 CFG decoder with abstract constant-stack propagation,
//! SWF-version-aware predicate folding, pure obfuscator helper evaluation, DoSWF control-flow
//! dispatcher tracing, nested region tracking, and `UnreachableJunkSpan` isolation.

use crate::action::{clip_event, decode_action_at, Action, DecodedAction, PushValue};
use crate::error::Avm1Error;
use crate::string::Avm1String;
use crate::version::{ScalarConst, SwfVersionRules};
use afdec_core::{As2Target, ByteSpan, CharacterId, TagSlotId};
use afdec_swf::tag::encode::write_record_header;
use afdec_swf::{
    tag_code, HeaderEncoding, PayloadSlice, SwfContainer, TagPayload, TagSlot, TypedTag,
};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

/// Maximum abstract exploration states per entry before conservatively widening to `Unknown`.
const MAX_ABS_STATES_PER_ENTRY: usize = 16_384;
/// Maximum bytecode steps when evaluating a pure zero-arg obfuscator constant helper function.
const MAX_PURE_FN_STEPS: usize = 96;
/// Maximum tracked abstract operand stack depth (older items are evicted).
const MAX_ABS_STACK: usize = 8;

/// Returns `true` if `code` is a standard SWF v19 Tier-2 non-code media/metadata opaque tag.
pub const fn is_known_non_code_opaque_tag(code: u16) -> bool {
    matches!(
        code,
        tag_code::FREE_CHARACTER
            | tag_code::DEFINE_SOUND
            | tag_code::START_SOUND
            | tag_code::SOUND_STREAM_HEAD
            | tag_code::SOUND_STREAM_BLOCK
            | tag_code::PROTECT
            | tag_code::DEFINE_VIDEO
            | tag_code::NAME_CHARACTER
            | tag_code::DEFINE_TEXT_FORMAT
            | tag_code::SOUND_STREAM_HEAD2
            | tag_code::DEFINE_VIDEO_STREAM
            | tag_code::VIDEO_FRAME
            | tag_code::DEFINE_SCENE_AND_FRAME_LABEL_DATA
            | tag_code::START_SOUND2
            | tag_code::DEFINE_FONT4
    )
}

/// Returns `true` if `slot` is an unknown/private `Opaque` tag eligible as a cross-tag code container
/// (such as commercial protector `Tag 253`).
pub fn is_unknown_opaque_code_tag(slot: &TagSlot) -> bool {
    matches!(slot.payload, TagPayload::Opaque { .. }) && !is_known_non_code_opaque_tag(slot.code)
}

/// Classification of an official AVM1 script entrypoint inside a timeline tag.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ClusterEntryKind {
    DoAction {
        frame: u16,
        action_index: u32,
    },
    DoInitAction {
        sprite_id: CharacterId,
    },
    ClipAction {
        depth: u16,
        record_index: usize,
        event_flags: u32,
        key_code: Option<u8>,
    },
    ButtonAction {
        button_id: CharacterId,
        cond_index: usize,
        conditions: u16,
        is_button2: bool,
    },
}

/// An official script entrypoint inside a [`crate::cluster::TimelineCodeCluster`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterEntry {
    pub target: As2Target,
    pub owning_slot: TagSlotId,
    pub kind: ClusterEntryKind,
    /// Virtual byte offset where execution of this entrypoint starts.
    pub entry_offset: u32,
    /// Virtual byte span of this entrypoint's own declared action payload.
    pub declared_span: ByteSpan,
}

/// A dead / unreachable byte span inside a participating code tag (e.g., garbage opcodes hidden
/// after `Push true; If +N` or after unconditional `ActionJump`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnreachableJunkSpan {
    pub owning_slot: TagSlotId,
    pub span: ByteSpan,
}

/// Summary of obfuscation / protection signals detected while decoding a cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProtectionSignals {
    pub has_cross_tag_jumps: bool,
    pub has_tag253: bool,
    pub has_opaque_predicates: bool,
    pub has_junk_spans: bool,
    pub has_control_flow_flattening: bool,
    pub folded_branch_count: u32,
}

/// Nested scoped code region embedded inline inside an AVM1 instruction stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NestedRegionKind {
    Function {
        name: Avm1String,
        params: Vec<Avm1String>,
    },
    Function2(crate::action::DefineFunction2Header),
    With,
    Try(crate::action::TryHeader),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NestedCodeRegion {
    pub header_offset: u32,
    pub body_start: u32,
    pub body_end: u32,
    pub kind: NestedRegionKind,
}

/// Basic block identifier inside [`Avm1Cfg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Avm1BlockId(pub u32);

/// Control-flow terminator of an [`Avm1BasicBlock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avm1Terminator {
    End,
    Return,
    Throw,
    Fallthrough(u32),
    Jump(u32),
    Branch {
        taken: u32,
        fallthrough: u32,
    },
    /// Branch target landed outside valid code space (e.g., wild SWF >32KB wrap or booby-trap).
    InvalidTarget(i64),
}

/// A single basic block in an [`Avm1Cfg`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Avm1BasicBlock {
    pub id: Avm1BlockId,
    pub start_offset: u32,
    pub end_offset: u32,
    pub owning_slot: TagSlotId,
    pub instr_offsets: Vec<u32>,
    pub terminator: Avm1Terminator,
    pub preds: SmallVec<[Avm1BlockId; 2]>,
    pub succs: SmallVec<[Avm1BlockId; 2]>,
}

/// Clean de-flattened execution step for DoSWF control-flow-flattened scripts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeflattenedEntryTrace {
    pub entry_offset: u32,
    /// Active constant pools encountered before entering real code.
    pub initial_cpool: Vec<Avm1String>,
    /// Virtual start offsets of real payload code blocks (excluding synthetic dispatcher states).
    pub real_entry_offsets: Vec<u32>,
    /// Reachable instruction offsets belonging to real game logic (excluding dispatcher shell).
    pub real_instr_offsets: BTreeSet<u32>,
}

/// Complete anti-obfuscation CFG built for a `TimelineCodeCluster` or standalone action buffer.
#[derive(Debug, Clone)]
pub struct Avm1Cfg {
    pub swf_version: u8,
    pub instructions: BTreeMap<u32, DecodedAction>,
    pub instr_slots: FxHashMap<u32, TagSlotId>,
    pub blocks: Vec<Avm1BasicBlock>,
    pub offset_to_block: FxHashMap<u32, Avm1BlockId>,
    pub nested_regions: Vec<NestedCodeRegion>,
    pub junk_spans: Vec<UnreachableJunkSpan>,
    /// Reachable outgoing edges per instruction offset (after constant-stack branch folding).
    pub folded_edges: FxHashMap<u32, SmallVec<[u32; 2]>>,
    /// Branch instructions (`ActionIf`) whose condition was statically folded to a single target.
    pub folded_ifs: FxHashMap<u32, u32>,
    /// Invalid / out-of-code jump targets encountered during decoding (never decoded as code).
    pub invalid_targets: FxHashMap<u32, i64>,
    /// Optional de-flattened trace per entry when DoSWF control-flow flattening was detected.
    pub deflattened_entries: FxHashMap<u32, DeflattenedEntryTrace>,
    pub protection: ProtectionSignals,
}

impl Avm1Cfg {
    #[inline]
    pub fn block(&self, id: Avm1BlockId) -> Option<&Avm1BasicBlock> {
        self.blocks.get(id.0 as usize)
    }
}

/// Virtual byte layout of a single `TagSlot` within a timeline view.
#[derive(Debug, Clone)]
pub(crate) struct VirtualTagSpan {
    pub slot_id: TagSlotId,
    pub code: u16,
    pub header_span: ByteSpan,
    pub body_span: ByteSpan,
    pub is_opaque_code_container: bool,
    pub entries: Vec<ClusterEntry>,
}

/// Backing virtual byte buffer for an entire timeline (root or `DefineSprite`).
pub(crate) struct TimelineVirtualView<'a> {
    pub swf_version: u8,
    pub owned_buf: Option<Vec<u8>>,
    pub raw_slice: &'a [u8],
    pub tag_spans: Vec<VirtualTagSpan>,
}

impl<'a> TimelineVirtualView<'a> {
    /// Builds a virtual memory view over `tags` (zero-copy against `container.raw` whenever all
    /// slots carry `origin: Some(...)` and `!slot.dirty`; otherwise synthesizes a contiguous buffer).
    pub fn from_timeline(
        container: &'a SwfContainer,
        owner: CharacterId,
        tags: &'a [TagSlot],
    ) -> Result<Self, Avm1Error> {
        let swf_version = container.header.version;
        let raw = container.raw.as_slice();
        let all_clean_with_origin = tags
            .iter()
            .all(|t| t.origin.is_some() && !t.needs_reencode_in(raw));

        if all_clean_with_origin {
            let mut tag_spans = Vec::with_capacity(tags.len());
            let mut frame: u16 = 1;
            let mut frame_action_idx: u32 = 0;
            let mut used_targets: FxHashSet<As2Target> = FxHashSet::default();

            for slot in tags.iter() {
                let origin = slot.origin.expect("checked origin");
                let entries = extract_slot_entries(
                    owner,
                    slot,
                    origin.body_span,
                    raw,
                    frame,
                    &mut frame_action_idx,
                    &mut used_targets,
                );
                if slot.code == tag_code::SHOW_FRAME {
                    frame = frame.saturating_add(1);
                    frame_action_idx = 0;
                }
                tag_spans.push(VirtualTagSpan {
                    slot_id: slot.slot_id,
                    code: slot.code,
                    header_span: origin.header_span,
                    body_span: origin.body_span,
                    is_opaque_code_container: is_unknown_opaque_code_tag(slot),
                    entries,
                });
            }

            Ok(Self {
                swf_version,
                owned_buf: None,
                raw_slice: raw,
                tag_spans,
            })
        } else {
            // Synthesize contiguous virtual stream matching exact SWF emission layout
            // (including exact 2-byte vs 6-byte RecordHeaders and dirty DefineSprite bodies).
            let mut buf = Vec::new();
            let mut tag_spans = Vec::with_capacity(tags.len());
            let mut frame: u16 = 1;
            let mut frame_action_idx: u32 = 0;
            let mut used_targets: FxHashSet<As2Target> = FxHashSet::default();

            for slot in tags.iter() {
                let hdr_start = buf.len() as u32;
                if !slot.needs_reencode_in(raw) {
                    let orig = slot.origin.expect("clean slot must have TagOrigin");
                    buf.extend_from_slice(orig.header_span.slice(raw));
                    let body_start = buf.len() as u32;
                    buf.extend_from_slice(orig.body_span.slice(raw));
                    let body_end = buf.len() as u32;
                    let header_span = ByteSpan::new(hdr_start, body_start);
                    let body_span = ByteSpan::new(body_start, body_end);
                    let entries = extract_slot_entries_synthesized(
                        owner,
                        slot,
                        body_span,
                        &buf,
                        swf_version,
                        frame,
                        &mut frame_action_idx,
                        &mut used_targets,
                    );
                    if slot.code == tag_code::SHOW_FRAME {
                        frame = frame.saturating_add(1);
                        frame_action_idx = 0;
                    }
                    tag_spans.push(VirtualTagSpan {
                        slot_id: slot.slot_id,
                        code: slot.code,
                        header_span,
                        body_span,
                        is_opaque_code_container: is_unknown_opaque_code_tag(slot),
                        entries,
                    });
                    continue;
                }

                let mut body_buf = Vec::new();
                match &slot.payload {
                    TagPayload::Parsed(typed) => {
                        afdec_swf::tag::encode::encode_typed_tag_body(
                            typed,
                            raw,
                            swf_version,
                            &mut body_buf,
                        )?;
                    }
                    TagPayload::Opaque { span, owned, .. } => {
                        let bytes = owned.as_deref().unwrap_or_else(|| span.slice(raw));
                        body_buf.extend_from_slice(bytes);
                    }
                }
                write_record_header(&mut buf, slot.code, body_buf.len(), slot.header_encoding)?;
                let body_start = buf.len() as u32;
                buf.extend_from_slice(&body_buf);
                let body_end = buf.len() as u32;
                let header_span = ByteSpan::new(hdr_start, body_start);
                let body_span = ByteSpan::new(body_start, body_end);

                // Recompute entry spans relative to the synthesized body_span!
                let entries = extract_slot_entries_synthesized(
                    owner,
                    slot,
                    body_span,
                    &buf,
                    swf_version,
                    frame,
                    &mut frame_action_idx,
                    &mut used_targets,
                );
                if slot.code == tag_code::SHOW_FRAME {
                    frame = frame.saturating_add(1);
                    frame_action_idx = 0;
                }
                tag_spans.push(VirtualTagSpan {
                    slot_id: slot.slot_id,
                    code: slot.code,
                    header_span,
                    body_span,
                    is_opaque_code_container: is_unknown_opaque_code_tag(slot),
                    entries,
                });
            }

            Ok(Self {
                swf_version,
                owned_buf: Some(buf),
                raw_slice: &[],
                tag_spans,
            })
        }
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        match &self.owned_buf {
            Some(v) => v.as_slice(),
            None => self.raw_slice,
        }
    }

    /// Binary searches `tag_spans` for the tag whose `[header_span.start, body_span.end)` contains `offset`.
    pub fn find_tag_index(&self, offset: u32) -> Option<usize> {
        let mut lo = 0usize;
        let mut hi = self.tag_spans.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let t = &self.tag_spans[mid];
            if offset < t.header_span.start {
                hi = mid;
            } else if offset >= t.body_span.end {
                lo = mid + 1;
            } else {
                return Some(mid);
            }
        }
        None
    }

    /// Checks whether `target_offset` is a legal executable address when jumped to from `entry_tag_idx`.
    /// Returns `Some((target_tag_idx, decode_limit_end))` if legal.
    pub fn resolve_code_target(
        &self,
        entry_tag_idx: usize,
        target_offset: u32,
    ) -> Option<(usize, usize)> {
        let t_idx = self.find_tag_index(target_offset)?;
        let ts = &self.tag_spans[t_idx];
        // Never execute inside a SWF RecordHeader.
        if target_offset < ts.body_span.start || target_offset >= ts.body_span.end {
            return None;
        }
        if t_idx == entry_tag_idx {
            // Inside the entry tag itself: ensure we stay within the tag body (and for PlaceObject2/3
            // or DefineButton/2, inside an action payload region).
            if matches!(
                ts.code,
                tag_code::DO_ACTION | tag_code::DO_INIT_ACTION
            ) {
                let min_off = if ts.code == tag_code::DO_INIT_ACTION {
                    ts.body_span.start.saturating_add(2)
                } else {
                    ts.body_span.start
                };
                if target_offset >= min_off {
                    return Some((t_idx, ts.body_span.end as usize));
                }
                return None;
            }
            for e in &ts.entries {
                if target_offset >= e.declared_span.start && target_offset < e.declared_span.end {
                    return Some((t_idx, ts.body_span.end as usize));
                }
            }
            return None;
        }

        // Cross-tag target: ONLY allowed into unknown private opaque code tags (e.g. Tag 253)
        // or sibling DoAction / DoInitAction action bodies on the SAME timeline!
        if ts.is_opaque_code_container {
            return Some((t_idx, ts.body_span.end as usize));
        }
        if ts.code == tag_code::DO_ACTION {
            return Some((t_idx, ts.body_span.end as usize));
        }
        if ts.code == tag_code::DO_INIT_ACTION
            && target_offset >= ts.body_span.start.saturating_add(2)
        {
            return Some((t_idx, ts.body_span.end as usize));
        }
        None
    }
}

fn unique_clip_target(
    owner: CharacterId,
    depth: u16,
    base_event: String,
    used: &mut FxHashSet<As2Target>,
) -> As2Target {
    let make = |ev: String| {
        if owner.is_stage() {
            As2Target::RootClipEvent { depth, event: ev }
        } else {
            As2Target::SymbolClipEvent {
                symbol: owner,
                depth,
                event: ev,
            }
        }
    };
    let candidate = make(base_event.clone());
    if used.insert(candidate.clone()) {
        return candidate;
    }
    let mut suffix = 1u32;
    loop {
        let alt = make(format!("{base_event}_{suffix}"));
        if used.insert(alt.clone()) {
            return alt;
        }
        suffix += 1;
    }
}

fn extract_slot_entries(
    owner: CharacterId,
    slot: &TagSlot,
    body_span: ByteSpan,
    _raw: &[u8],
    frame: u16,
    frame_action_idx: &mut u32,
    used_targets: &mut FxHashSet<As2Target>,
) -> Vec<ClusterEntry> {
    let mut out = Vec::new();
    let TagPayload::Parsed(ref typed) = slot.payload else {
        return out;
    };
    match &**typed {
        TypedTag::DoAction(_) => {
            let span = body_span;
            let idx = *frame_action_idx;
            *frame_action_idx += 1;
            let target = if owner.is_stage() {
                As2Target::RootFrameAction {
                    frame,
                    action_index: idx,
                }
            } else {
                As2Target::SymbolFrameAction {
                    symbol: owner,
                    frame,
                    action_index: idx,
                }
            };
            used_targets.insert(target.clone());
            out.push(ClusterEntry {
                target,
                owning_slot: slot.slot_id,
                kind: ClusterEntryKind::DoAction {
                    frame,
                    action_index: idx,
                },
                entry_offset: span.start,
                declared_span: span,
            });
        }
        TypedTag::DoInitAction(init) => {
            let span = ByteSpan::new(body_span.start.saturating_add(2), body_span.end);
            let target = As2Target::SymbolInit {
                symbol: init.sprite_id,
            };
            used_targets.insert(target.clone());
            out.push(ClusterEntry {
                target,
                owning_slot: slot.slot_id,
                kind: ClusterEntryKind::DoInitAction {
                    sprite_id: init.sprite_id,
                },
                entry_offset: span.start,
                declared_span: span,
            });
        }
        TypedTag::PlaceObject2(p) => {
            if let Some(ref ca) = p.clip_actions {
                for (ri, rec) in ca.records.iter().enumerate() {
                    if let PayloadSlice::Span(span) = rec.action_bytes {
                        let ev = clip_event::format_uri_event(rec.event_flags, rec.key_code);
                        let target = unique_clip_target(owner, p.depth, ev, used_targets);
                        out.push(ClusterEntry {
                            target,
                            owning_slot: slot.slot_id,
                            kind: ClusterEntryKind::ClipAction {
                                depth: p.depth,
                                record_index: ri,
                                event_flags: rec.event_flags,
                                key_code: rec.key_code,
                            },
                            entry_offset: span.start,
                            declared_span: span,
                        });
                    }
                }
            }
        }
        TypedTag::PlaceObject3(p)
        | TypedTag::PlaceObject4(afdec_swf::tag::PlaceObject4Tag { base: p, .. }) => {
            if let Some(ref ca) = p.clip_actions {
                for (ri, rec) in ca.records.iter().enumerate() {
                    if let PayloadSlice::Span(span) = rec.action_bytes {
                        let ev = clip_event::format_uri_event(rec.event_flags, rec.key_code);
                        let target = unique_clip_target(owner, p.depth, ev, used_targets);
                        out.push(ClusterEntry {
                            target,
                            owning_slot: slot.slot_id,
                            kind: ClusterEntryKind::ClipAction {
                                depth: p.depth,
                                record_index: ri,
                                event_flags: rec.event_flags,
                                key_code: rec.key_code,
                            },
                            entry_offset: span.start,
                            declared_span: span,
                        });
                    }
                }
            }
        }
        TypedTag::DefineButton(b) => {
            if let PayloadSlice::Span(span) = b.actions {
                if !span.is_empty() {
                    let target = As2Target::ButtonCond {
                        button: b.id,
                        cond_index: 0,
                    };
                    used_targets.insert(target.clone());
                    out.push(ClusterEntry {
                        target,
                        owning_slot: slot.slot_id,
                        kind: ClusterEntryKind::ButtonAction {
                            button_id: b.id,
                            cond_index: 0,
                            conditions: crate::action::button_cond::OVER_DOWN_TO_OVER_UP,
                            is_button2: false,
                        },
                        entry_offset: span.start,
                        declared_span: span,
                    });
                }
            }
        }
        TypedTag::DefineButton2(b) => {
            for (ci, cond) in b.actions.iter().enumerate() {
                if let PayloadSlice::Span(span) = cond.action_bytes {
                    let target = As2Target::ButtonCond {
                        button: b.id,
                        cond_index: ci as u32,
                    };
                    used_targets.insert(target.clone());
                    out.push(ClusterEntry {
                        target,
                        owning_slot: slot.slot_id,
                        kind: ClusterEntryKind::ButtonAction {
                            button_id: b.id,
                            cond_index: ci,
                            conditions: cond.conditions,
                            is_button2: true,
                        },
                        entry_offset: span.start,
                        declared_span: span,
                    });
                }
            }
        }
        _ => {}
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn extract_slot_entries_synthesized(
    owner: CharacterId,
    slot: &TagSlot,
    body_span: ByteSpan,
    synth_buf: &[u8],
    swf_version: u8,
    frame: u16,
    frame_action_idx: &mut u32,
    used_targets: &mut FxHashSet<As2Target>,
) -> Vec<ClusterEntry> {
    // Re-parse PlaceObject2/3 and DefineButton/2 from synth_buf so spans point into synth_buf.
    if matches!(
        slot.code,
        tag_code::PLACE_OBJECT2
            | tag_code::PLACE_OBJECT3
            | tag_code::PLACE_OBJECT4
            | tag_code::DEFINE_BUTTON
            | tag_code::DEFINE_BUTTON2
    ) {
        let mut temp_tags = Vec::new();
        let hdr_start = if body_span.start >= 6 {
            // Re-parse only the single tag body directly using parse_tag_stream on a tiny header+body,
            // or simpler: locate via BitReader on body_span.
            body_span.start
        } else {
            body_span.start
        };
        let _ = hdr_start;
        // Build a minimal 1-tag slice from synth_buf to reuse afdec-swf's exact span parser!
        let mut fake = Vec::with_capacity(6 + body_span.len() as usize);
        let _ = write_record_header(
            &mut fake,
            slot.code,
            body_span.len() as usize,
            HeaderEncoding::ForcedLong,
        );
        let body_delta = body_span.start as i64 - 6i64;
        fake.extend_from_slice(body_span.slice(synth_buf));
        if let Ok(parsed) =
            afdec_swf::tag::decode::parse_tag_stream(&fake, 0, fake.len(), swf_version)
        {
            if let Some(parsed_slot) = parsed.tags.into_iter().next() {
                let mut tmp_slot = parsed_slot;
                tmp_slot.slot_id = slot.slot_id;
                let mut entries = extract_slot_entries(
                    owner,
                    &tmp_slot,
                    body_span,
                    &fake,
                    frame,
                    frame_action_idx,
                    used_targets,
                );
                for e in &mut entries {
                    e.entry_offset = (e.entry_offset as i64 + body_delta) as u32;
                    e.declared_span = ByteSpan::new(
                        (e.declared_span.start as i64 + body_delta) as u32,
                        (e.declared_span.end as i64 + body_delta) as u32,
                    );
                }
                temp_tags = entries;
            }
        }
        return temp_tags;
    }

    extract_slot_entries(
        owner,
        slot,
        body_span,
        synth_buf,
        frame,
        frame_action_idx,
        used_targets,
    )
}

// ============================================================================
// Abstract Constant-Stack & Pure Obfuscator Dispatcher Evaluator
// ============================================================================

/// Hashable canonical abstract value for constant-stack & obfuscator dispatcher evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum AbsVal {
    Unknown,
    Undefined,
    Null,
    Bool(bool),
    /// Canonical IEEE-754 `f64` bits (`-0.0` normalized to `+0.0`, all `NaN`s canonicalized).
    Num(u64),
    Str(Avm1String),
}

impl AbsVal {
    #[inline]
    fn from_f64(v: f64) -> Self {
        if v.is_nan() {
            Self::Num(0x7FF8_0000_0000_0000)
        } else if v == 0.0 {
            Self::Num(0)
        } else {
            Self::Num(v.to_bits())
        }
    }

    fn to_scalar(&self) -> Option<ScalarConst> {
        match self {
            Self::Unknown => None,
            Self::Undefined => Some(ScalarConst::Undefined),
            Self::Null => Some(ScalarConst::Null),
            Self::Bool(b) => Some(ScalarConst::Bool(*b)),
            Self::Num(bits) => Some(ScalarConst::Number(f64::from_bits(*bits))),
            Self::Str(s) => Some(ScalarConst::String(s.clone())),
        }
    }

    fn from_scalar(sc: ScalarConst) -> Self {
        match sc {
            ScalarConst::Undefined => Self::Undefined,
            ScalarConst::Null => Self::Null,
            ScalarConst::Bool(b) => Self::Bool(b),
            ScalarConst::Number(n) => Self::from_f64(n),
            ScalarConst::String(s) => Self::Str(s),
        }
    }

    fn to_bool(&self, rules: SwfVersionRules) -> Option<bool> {
        self.to_scalar().map(|sc| rules.to_bool(&sc))
    }

    fn to_num(&self, rules: SwfVersionRules) -> Option<f64> {
        self.to_scalar().map(|sc| rules.to_number(&sc))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AbsState {
    pc: u32,
    stack: SmallVec<[AbsVal; MAX_ABS_STACK]>,
    ctrl_vars: SmallVec<[(Avm1String, AbsVal); 4]>,
    pure_fns: SmallVec<[(Avm1String, AbsVal); 2]>,
    cpool_id: u32,
}

impl AbsState {
    fn empty_at(pc: u32, cpool_id: u32) -> Self {
        Self {
            pc,
            stack: SmallVec::new(),
            ctrl_vars: SmallVec::new(),
            pure_fns: SmallVec::new(),
            cpool_id,
        }
    }

    #[inline]
    fn push(&mut self, v: AbsVal) {
        if self.stack.len() >= MAX_ABS_STACK {
            self.stack.remove(0);
        }
        self.stack.push(v);
    }

    #[inline]
    fn pop(&mut self) -> AbsVal {
        self.stack.pop().unwrap_or(AbsVal::Unknown)
    }

    fn set_ctrl_var(&mut self, name: Avm1String, val: AbsVal) {
        if matches!(val, AbsVal::Unknown) {
            self.ctrl_vars.retain(|(k, _)| k != &name);
            return;
        }
        if let Some((_, slot)) = self.ctrl_vars.iter_mut().find(|(k, _)| k == &name) {
            *slot = val;
        } else if self.ctrl_vars.len() < 8 {
            self.ctrl_vars.push((name, val));
            self.ctrl_vars.sort_by(|a, b| a.0.cmp(&b.0));
        }
    }

    fn get_ctrl_var(&self, name: &Avm1String) -> Option<&AbsVal> {
        self.ctrl_vars
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
    }

    fn set_pure_fn(&mut self, name: Avm1String, val: AbsVal) {
        if let Some((_, slot)) = self.pure_fns.iter_mut().find(|(k, _)| k == &name) {
            *slot = val;
        } else if self.pure_fns.len() < 4 {
            self.pure_fns.push((name, val));
            self.pure_fns.sort_by(|a, b| a.0.cmp(&b.0));
        }
    }

    fn get_pure_fn(&self, name: &Avm1String) -> Option<&AbsVal> {
        self.pure_fns
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
    }
}

/// Evaluates a tiny pure zero-arg obfuscator helper function (e.g. DoSWF's `\x04\x05()`) up to
/// [`MAX_PURE_FN_STEPS`] steps. Returns `Some(AbsVal)` iff the function deterministically returns
/// a constant value with zero external side effects.
fn eval_pure_helper_fn(
    buf: &[u8],
    body_start: usize,
    body_end: usize,
    rules: SwfVersionRules,
    cpool: Option<&[Avm1String]>,
) -> Option<AbsVal> {
    let mut pc = body_start;
    let mut stack: SmallVec<[AbsVal; 16]> = SmallVec::new();
    let mut env: FxHashMap<Avm1String, AbsVal> = FxHashMap::default();

    for _ in 0..MAX_PURE_FN_STEPS {
        if pc < body_start || pc >= body_end {
            return None;
        }
        let dec = decode_action_at(buf, pc, body_end, 0).ok()?;
        let epc = pc + dec.byte_len as usize;
        match dec.action {
            Action::End => return Some(AbsVal::Undefined),
            Action::Push(vals) => {
                for pv in vals {
                    stack.push(push_val_to_abs(&pv, cpool));
                }
                pc = epc;
            }
            Action::Pop => {
                stack.pop();
                pc = epc;
            }
            Action::PushDuplicate => {
                let top = stack.last().cloned().unwrap_or(AbsVal::Unknown);
                stack.push(top);
                pc = epc;
            }
            Action::Add | Action::Add2 => {
                let b = stack.pop()?;
                let a = stack.pop()?;
                if dec.action == Action::Add2 {
                    let v = match (a.to_scalar(), b.to_scalar()) {
                        (Some(sa), Some(sb)) => AbsVal::from_scalar(rules.eval_add2(&sa, &sb)),
                        _ => AbsVal::Unknown,
                    };
                    stack.push(v);
                } else {
                    let v = match (a.to_num(rules), b.to_num(rules)) {
                        (Some(na), Some(nb)) => AbsVal::from_f64(na + nb),
                        _ => AbsVal::Unknown,
                    };
                    stack.push(v);
                }
                pc = epc;
            }
            Action::Subtract => {
                let b = stack.pop()?.to_num(rules)?;
                let a = stack.pop()?.to_num(rules)?;
                stack.push(AbsVal::from_f64(a - b));
                pc = epc;
            }
            Action::Multiply => {
                let b = stack.pop()?.to_num(rules)?;
                let a = stack.pop()?.to_num(rules)?;
                stack.push(AbsVal::from_f64(a * b));
                pc = epc;
            }
            Action::Divide => {
                let b = stack.pop()?.to_num(rules)?;
                let a = stack.pop()?.to_num(rules)?;
                stack.push(AbsVal::from_f64(a / b));
                pc = epc;
            }
            Action::Modulo => {
                let b = stack.pop()?.to_num(rules)?;
                let a = stack.pop()?.to_num(rules)?;
                if b == 0.0 {
                    stack.push(AbsVal::from_f64(f64::NAN));
                } else {
                    stack.push(AbsVal::from_f64(a % b));
                }
                pc = epc;
            }
            Action::BitAnd | Action::BitOr | Action::BitXor => {
                let b = stack.pop()?.to_num(rules)? as i32;
                let a = stack.pop()?.to_num(rules)? as i32;
                let r = match dec.action {
                    Action::BitAnd => a & b,
                    Action::BitOr => a | b,
                    _ => a ^ b,
                };
                stack.push(AbsVal::from_f64(f64::from(r)));
                pc = epc;
            }
            Action::Not => {
                let b = stack.pop()?.to_bool(rules)?;
                stack.push(AbsVal::Bool(!b));
                pc = epc;
            }
            Action::SetVariable | Action::DefineLocal => {
                let val = stack.pop()?;
                let name = match stack.pop()? {
                    AbsVal::Str(s) => s,
                    _ => return None,
                };
                env.insert(name, val);
                pc = epc;
            }
            Action::GetVariable => {
                let name = match stack.pop()? {
                    AbsVal::Str(s) => s,
                    _ => return None,
                };
                let val = env.get(&name).cloned().unwrap_or(AbsVal::Unknown);
                stack.push(val);
                pc = epc;
            }
            Action::Jump(off) => {
                let tgt = (epc as i64) + i64::from(off);
                if tgt < body_start as i64 || tgt >= body_end as i64 {
                    return None;
                }
                pc = tgt as usize;
            }
            Action::If(off) => {
                let b = stack.pop()?.to_bool(rules)?;
                if b {
                    let tgt = (epc as i64) + i64::from(off);
                    if tgt < body_start as i64 || tgt >= body_end as i64 {
                        return None;
                    }
                    pc = tgt as usize;
                } else {
                    pc = epc;
                }
            }
            Action::Return => {
                let ret = stack.pop().unwrap_or(AbsVal::Undefined);
                return if matches!(ret, AbsVal::Unknown) {
                    None
                } else {
                    Some(ret)
                };
            }
            _ => return None,
        }
    }
    None
}

fn push_val_to_abs(pv: &PushValue, cpool: Option<&[Avm1String]>) -> AbsVal {
    match pv {
        PushValue::String(s) => AbsVal::Str(s.clone()),
        PushValue::Float(bits) => AbsVal::from_f64(f64::from(f32::from_bits(*bits))),
        PushValue::Null => AbsVal::Null,
        PushValue::Undefined => AbsVal::Undefined,
        PushValue::Register(_) => AbsVal::Unknown,
        PushValue::Boolean(b) => AbsVal::Bool(*b),
        PushValue::Double(bits) => AbsVal::from_f64(f64::from_bits(*bits)),
        PushValue::Int(i) => AbsVal::from_f64(f64::from(*i)),
        PushValue::Constant8(idx) => cpool
            .and_then(|p| p.get(usize::from(*idx)))
            .map(|s| AbsVal::Str(s.clone()))
            .unwrap_or(AbsVal::Unknown),
        PushValue::Constant16(idx) => cpool
            .and_then(|p| p.get(usize::from(*idx)))
            .map(|s| AbsVal::Str(s.clone()))
            .unwrap_or(AbsVal::Unknown),
    }
}

/// Result of tracing a single entrypoint within a [`TimelineVirtualView`].
pub(crate) struct EntryExploreResult {
    pub touched_tag_indices: BTreeSet<usize>,
    pub instructions: BTreeMap<u32, DecodedAction>,
    pub instr_slots: FxHashMap<u32, TagSlotId>,
    pub nested_regions: Vec<NestedCodeRegion>,
    pub edges: FxHashMap<u32, SmallVec<[u32; 2]>>,
    pub folded_ifs: FxHashMap<u32, u32>,
    pub invalid_targets: FxHashMap<u32, i64>,
    pub protection: ProtectionSignals,
    pub deflattened: Option<DeflattenedEntryTrace>,
}

/// Traces a single entrypoint using multi-state BFS + abstract constant-stack + pure obfuscator
/// dispatcher evaluation. Never decodes non-code tags or crosses timeline boundaries.
pub(crate) fn explore_entry_in_timeline(
    view: &TimelineVirtualView<'_>,
    entry_tag_idx: usize,
    entry: &ClusterEntry,
) -> EntryExploreResult {
    let rules = SwfVersionRules::new(view.swf_version);
    let buf = view.bytes();

    let mut touched_tag_indices = BTreeSet::new();
    touched_tag_indices.insert(entry_tag_idx);

    let mut instructions: BTreeMap<u32, DecodedAction> = BTreeMap::new();
    let mut instr_slots: FxHashMap<u32, TagSlotId> = FxHashMap::default();
    let mut nested_regions: Vec<NestedCodeRegion> = Vec::new();
    let mut seen_region_headers: FxHashSet<u32> = FxHashSet::default();
    let mut edges: FxHashMap<u32, SmallVec<[u32; 2]>> = FxHashMap::default();
    let mut if_targets_seen: FxHashMap<u32, (bool, bool, u32, u32)> = FxHashMap::default();
    let mut invalid_targets: FxHashMap<u32, i64> = FxHashMap::default();
    let mut protection = ProtectionSignals::default();

    // Interned constant pools: id 0 = None
    let mut cpools: Vec<Option<Arc<Vec<Avm1String>>>> = vec![None];
    let mut cpool_lookup: FxHashMap<u32, u32> = FxHashMap::default(); // cpool_instr_offset -> cpool_id

    let mut queue: VecDeque<AbsState> = VecDeque::new();
    let mut visited_states: FxHashSet<AbsState> = FxHashSet::default();
    let mut visited_pcs: FxHashSet<u32> = FxHashSet::default();

    // Track whether DoSWF flattening was triggered (control-char vars + Tag 253 or helper fn)
    let mut saw_ctrl_var_write = false;
    let mut real_tag253_entries: Vec<u32> = Vec::new();
    let mut real_tag253_pcs: BTreeSet<u32> = BTreeSet::new();
    let mut seen_tag253_entries: FxHashSet<u32> = FxHashSet::default();
    let mut last_cpool_before_tag253: Vec<Avm1String> = Vec::new();

    queue.push_back(AbsState::empty_at(entry.entry_offset, 0));

    let add_edge = |edges: &mut FxHashMap<u32, SmallVec<[u32; 2]>>, from: u32, to: u32| {
        let entry_vec = edges.entry(from).or_default();
        if !entry_vec.contains(&to) {
            entry_vec.push(to);
        }
    };

    while let Some(mut state) = queue.pop_front() {
        let pc = state.pc;
        if visited_states.len() >= MAX_ABS_STATES_PER_ENTRY {
            // Widened fallback: only continue visiting previously unseen PCs with empty abstract state.
            if visited_pcs.contains(&pc) {
                continue;
            }
            state = AbsState::empty_at(pc, state.cpool_id);
        } else if !visited_states.insert(state.clone()) {
            continue;
        }

        let Some((t_idx, decode_limit)) = view.resolve_code_target(entry_tag_idx, pc) else {
            continue;
        };
        let t_span = &view.tag_spans[t_idx];
        touched_tag_indices.insert(t_idx);
        if t_idx != entry_tag_idx {
            protection.has_cross_tag_jumps = true;
            if t_span.code == 253 {
                protection.has_tag253 = true;
                real_tag253_pcs.insert(pc);
            }
        }

        let dec = if let Some(existing) = instructions.get(&pc) {
            existing.clone()
        } else {
            let Ok(d) = decode_action_at(buf, pc as usize, decode_limit, 0) else {
                continue;
            };
            instructions.insert(pc, d.clone());
            instr_slots.insert(pc, t_span.slot_id);
            d
        };
        visited_pcs.insert(pc);

        let epc = dec.end_offset();
        let active_cpool = cpools
            .get(state.cpool_id as usize)
            .and_then(|o| o.as_deref())
            .map(Vec::as_slice);

        let mut next_cpool_id = state.cpool_id;

        match &dec.action {
            Action::End | Action::Return | Action::Throw => {}
            Action::ConstantPool(pool) => {
                let cid = *cpool_lookup.entry(pc).or_insert_with(|| {
                    let id = cpools.len() as u32;
                    cpools.push(Some(Arc::new(pool.clone())));
                    id
                });
                next_cpool_id = cid;
                if last_cpool_before_tag253.is_empty() || t_idx == entry_tag_idx {
                    last_cpool_before_tag253 = pool.clone();
                }
                let mut next = state;
                next.pc = epc;
                next.cpool_id = next_cpool_id;
                add_edge(&mut edges, pc, epc);
                queue.push_back(next);
            }
            Action::Push(vals) => {
                for pv in vals {
                    let av = push_val_to_abs(pv, active_cpool);
                    state.push(av);
                }
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::Pop => {
                state.pop();
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::PushDuplicate => {
                let top = state.stack.last().cloned().unwrap_or(AbsVal::Unknown);
                state.push(top);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::StackSwap => {
                let a = state.pop();
                let b = state.pop();
                state.push(a);
                state.push(b);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::StoreRegister(_) => {
                // CRITICAL: StoreRegister peeks without popping!
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::Not => {
                let v = state.pop();
                let res = v.to_bool(rules).map(|b| AbsVal::Bool(!b)).unwrap_or(AbsVal::Unknown);
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::And | Action::Or => {
                let b = state.pop();
                let a = state.pop();
                let res = match (a.to_bool(rules), b.to_bool(rules)) {
                    (Some(ba), Some(bb)) => AbsVal::Bool(if matches!(dec.action, Action::And) {
                        ba && bb
                    } else {
                        ba || bb
                    }),
                    _ => AbsVal::Unknown,
                };
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::Add => {
                let b = state.pop();
                let a = state.pop();
                let res = match (a.to_num(rules), b.to_num(rules)) {
                    (Some(na), Some(nb)) => AbsVal::from_f64(na + nb),
                    _ => AbsVal::Unknown,
                };
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::Add2 => {
                let b = state.pop();
                let a = state.pop();
                let res = match (a.to_scalar(), b.to_scalar()) {
                    (Some(sa), Some(sb)) => AbsVal::from_scalar(rules.eval_add2(&sa, &sb)),
                    _ => AbsVal::Unknown,
                };
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::Subtract | Action::Multiply | Action::Divide | Action::Modulo => {
                let b = state.pop();
                let a = state.pop();
                let res = match (a.to_num(rules), b.to_num(rules)) {
                    (Some(na), Some(nb)) => AbsVal::from_f64(match dec.action {
                        Action::Subtract => na - nb,
                        Action::Multiply => na * nb,
                        Action::Divide => na / nb,
                        Action::Modulo => {
                            if nb == 0.0 {
                                f64::NAN
                            } else {
                                na % nb
                            }
                        }
                        _ => unreachable!(),
                    }),
                    _ => AbsVal::Unknown,
                };
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::Increment | Action::Decrement => {
                let a = state.pop();
                let res = a
                    .to_num(rules)
                    .map(|n| {
                        AbsVal::from_f64(if matches!(dec.action, Action::Increment) {
                            n + 1.0
                        } else {
                            n - 1.0
                        })
                    })
                    .unwrap_or(AbsVal::Unknown);
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::Equals | Action::Equals2 | Action::StrictEquals => {
                let b = state.pop();
                let a = state.pop();
                let res = match (&dec.action, a.to_scalar(), b.to_scalar()) {
                    (Action::Equals, Some(sa), Some(sb)) => {
                        AbsVal::Bool(rules.to_number(&sa) == rules.to_number(&sb))
                    }
                    (Action::Equals2, Some(sa), Some(sb)) => {
                        AbsVal::Bool(rules.eval_equals2(&sa, &sb))
                    }
                    (Action::StrictEquals, Some(sa), Some(sb)) => {
                        AbsVal::Bool(rules.eval_strict_equals(&sa, &sb))
                    }
                    _ => AbsVal::Unknown,
                };
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::Less | Action::Less2 | Action::Greater => {
                let b = state.pop();
                let a = state.pop();
                let res = match (&dec.action, a.to_scalar(), b.to_scalar()) {
                    (Action::Less, Some(sa), Some(sb)) => {
                        AbsVal::Bool(rules.to_number(&sa) < rules.to_number(&sb))
                    }
                    (Action::Less2, Some(sa), Some(sb)) => {
                        AbsVal::from_scalar(rules.eval_less2(&sa, &sb))
                    }
                    (Action::Greater, Some(sa), Some(sb)) => {
                        AbsVal::from_scalar(rules.eval_less2(&sb, &sa))
                    }
                    _ => AbsVal::Unknown,
                };
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::BitAnd
            | Action::BitOr
            | Action::BitXor
            | Action::BitLShift
            | Action::BitRShift
            | Action::BitURShift => {
                let b = state.pop();
                let a = state.pop();
                let res = match (a.to_num(rules), b.to_num(rules)) {
                    (Some(na), Some(nb)) => {
                        let ia = na as i32;
                        let ib = nb as i32;
                        let v = match dec.action {
                            Action::BitAnd => f64::from(ia & ib),
                            Action::BitOr => f64::from(ia | ib),
                            Action::BitXor => f64::from(ia ^ ib),
                            Action::BitLShift => f64::from(ia.wrapping_shl((ib as u32) & 31)),
                            Action::BitRShift => f64::from(ia.wrapping_shr((ib as u32) & 31)),
                            Action::BitURShift => {
                                f64::from((ia as u32).wrapping_shr((ib as u32) & 31))
                            }
                            _ => unreachable!(),
                        };
                        AbsVal::from_f64(v)
                    }
                    _ => AbsVal::Unknown,
                };
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::ToNumber => {
                let v = state.pop();
                let res = v
                    .to_num(rules)
                    .map(AbsVal::from_f64)
                    .unwrap_or(AbsVal::Unknown);
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::ToString => {
                let v = state.pop();
                let res = v
                    .to_scalar()
                    .map(|sc| AbsVal::Str(rules.to_string(&sc)))
                    .unwrap_or(AbsVal::Unknown);
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::ToInteger => {
                let v = state.pop();
                let res = v
                    .to_num(rules)
                    .map(|n| AbsVal::from_f64(n.trunc()))
                    .unwrap_or(AbsVal::Unknown);
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::SetVariable | Action::DefineLocal => {
                let val = state.pop();
                let name = state.pop();
                if let AbsVal::Str(ref nm) = name {
                    if nm.is_obfuscator_control_ident() {
                        saw_ctrl_var_write = true;
                        state.set_ctrl_var(nm.clone(), val);
                    }
                }
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::GetVariable => {
                let name = state.pop();
                let res = if let AbsVal::Str(ref nm) = name {
                    state.get_ctrl_var(nm).cloned().unwrap_or(AbsVal::Unknown)
                } else {
                    AbsVal::Unknown
                };
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::CallFunction => {
                let fn_name = state.pop();
                let nargs = state.pop().to_num(rules);
                if let Some(n) = nargs {
                    let count = (n as isize).clamp(0, MAX_ABS_STACK as isize) as usize;
                    for _ in 0..count {
                        state.pop();
                    }
                } else {
                    state.stack.clear();
                }
                let res = if let AbsVal::Str(ref nm) = fn_name {
                    state.get_pure_fn(nm).cloned().unwrap_or(AbsVal::Unknown)
                } else {
                    AbsVal::Unknown
                };
                state.push(res);
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
            Action::Jump(off) => {
                let raw_tgt = i64::from(epc) + i64::from(*off);
                if raw_tgt >= 0 && raw_tgt <= i64::from(u32::MAX) {
                    let tgt = raw_tgt as u32;
                    if let Some((tgt_ti, _)) = view.resolve_code_target(entry_tag_idx, tgt) {
                        if t_idx == entry_tag_idx
                            && tgt_ti != entry_tag_idx
                            && view.tag_spans[tgt_ti].code == 253
                            && seen_tag253_entries.insert(tgt)
                        {
                            real_tag253_entries.push(tgt);
                        }
                        add_edge(&mut edges, pc, tgt);
                        state.pc = tgt;
                        queue.push_back(state);
                    } else {
                        invalid_targets.insert(pc, raw_tgt);
                    }
                } else {
                    invalid_targets.insert(pc, raw_tgt);
                }
            }
            Action::If(off) => {
                let cond = state.pop().to_bool(rules);
                let raw_taken = i64::from(epc) + i64::from(*off);
                let taken_valid = if raw_taken >= 0 && raw_taken <= i64::from(u32::MAX) {
                    let tgt = raw_taken as u32;
                    view.resolve_code_target(entry_tag_idx, tgt).map(|_| tgt)
                } else {
                    None
                };

                let entry_rec = if_targets_seen.entry(pc).or_insert((
                    false,
                    false,
                    taken_valid.unwrap_or(epc),
                    epc,
                ));

                match cond {
                    Some(true) => {
                        entry_rec.0 = true;
                        if let Some(tgt) = taken_valid {
                            add_edge(&mut edges, pc, tgt);
                            state.pc = tgt;
                            queue.push_back(state);
                        } else {
                            invalid_targets.insert(pc, raw_taken);
                        }
                    }
                    Some(false) => {
                        entry_rec.1 = true;
                        add_edge(&mut edges, pc, epc);
                        state.pc = epc;
                        queue.push_back(state);
                    }
                    None => {
                        entry_rec.0 = true;
                        entry_rec.1 = true;
                        let mut fall = state.clone();
                        fall.pc = epc;
                        add_edge(&mut edges, pc, epc);
                        queue.push_back(fall);
                        if let Some(tgt) = taken_valid {
                            add_edge(&mut edges, pc, tgt);
                            state.pc = tgt;
                            queue.push_back(state);
                        } else {
                            invalid_targets.insert(pc, raw_taken);
                        }
                    }
                }
            }
            Action::DefineFunction {
                name,
                params,
                code_size,
            } => {
                let body_start = epc;
                let body_end = body_start.saturating_add(u32::from(*code_size));
                if seen_region_headers.insert(pc) {
                    nested_regions.push(NestedCodeRegion {
                        header_offset: pc,
                        body_start,
                        body_end,
                        kind: NestedRegionKind::Function {
                            name: name.clone(),
                            params: params.clone(),
                        },
                    });
                }
                if name.is_obfuscator_control_ident() && params.is_empty() {
                    if let Some(res) = eval_pure_helper_fn(
                        buf,
                        body_start as usize,
                        (body_end as usize).min(decode_limit),
                        rules,
                        active_cpool,
                    ) {
                        state.set_pure_fn(name.clone(), res);
                        saw_ctrl_var_write = true;
                    }
                }
                // Decode inner function body independently (inheriting active constant pool).
                if body_start < body_end {
                    queue.push_back(AbsState::empty_at(body_start, next_cpool_id));
                }
                if name.is_empty() {
                    state.push(AbsVal::Unknown);
                }
                state.pc = body_end;
                add_edge(&mut edges, pc, body_end);
                queue.push_back(state);
            }
            Action::DefineFunction2(hdr) => {
                let body_start = epc;
                let body_end = body_start.saturating_add(u32::from(hdr.code_size));
                if seen_region_headers.insert(pc) {
                    nested_regions.push(NestedCodeRegion {
                        header_offset: pc,
                        body_start,
                        body_end,
                        kind: NestedRegionKind::Function2(hdr.clone()),
                    });
                }
                if body_start < body_end {
                    queue.push_back(AbsState::empty_at(body_start, next_cpool_id));
                }
                if hdr.name.is_empty() {
                    state.push(AbsVal::Unknown);
                }
                state.pc = body_end;
                add_edge(&mut edges, pc, body_end);
                queue.push_back(state);
            }
            Action::With { size } => {
                state.pop();
                let body_start = epc;
                let body_end = body_start.saturating_add(u32::from(*size));
                if seen_region_headers.insert(pc) {
                    nested_regions.push(NestedCodeRegion {
                        header_offset: pc,
                        body_start,
                        body_end,
                        kind: NestedRegionKind::With,
                    });
                }
                let mut inner = state.clone();
                inner.pc = body_start;
                add_edge(&mut edges, pc, body_start);
                queue.push_back(inner);

                state.pc = body_end;
                add_edge(&mut edges, pc, body_end);
                queue.push_back(state);
            }
            Action::Try(hdr) => {
                let try_start = epc;
                let catch_start = try_start.saturating_add(u32::from(hdr.try_size));
                let finally_start = if hdr.has_catch {
                    catch_start.saturating_add(u32::from(hdr.catch_size))
                } else {
                    catch_start
                };
                let after_try = if hdr.has_finally {
                    finally_start.saturating_add(u32::from(hdr.finally_size))
                } else {
                    finally_start
                };
                if seen_region_headers.insert(pc) {
                    nested_regions.push(NestedCodeRegion {
                        header_offset: pc,
                        body_start: try_start,
                        body_end: after_try,
                        kind: NestedRegionKind::Try(hdr.clone()),
                    });
                }
                let mut s_try = state.clone();
                s_try.stack.clear();
                s_try.pc = try_start;
                add_edge(&mut edges, pc, try_start);
                queue.push_back(s_try);

                if hdr.has_catch {
                    let mut s_catch = state.clone();
                    s_catch.stack.clear();
                    s_catch.pc = catch_start;
                    add_edge(&mut edges, pc, catch_start);
                    queue.push_back(s_catch);
                }
                if hdr.has_finally {
                    let mut s_fin = state.clone();
                    s_fin.stack.clear();
                    s_fin.pc = finally_start;
                    add_edge(&mut edges, pc, finally_start);
                    queue.push_back(s_fin);
                }
                state.stack.clear();
                state.pc = after_try;
                add_edge(&mut edges, pc, after_try);
                queue.push_back(state);
            }
            Action::WaitForFrame { skip_count, .. } | Action::WaitForFrame2 { skip_count } => {
                if matches!(dec.action, Action::WaitForFrame2 { .. }) {
                    state.pop();
                }
                // Fallthrough executes the skipped instructions; loaded path skips `skip_count` actions.
                let mut skip_pc = epc as usize;
                for _ in 0..*skip_count {
                    if let Ok(skipped) = decode_action_at(buf, skip_pc, decode_limit, 0) {
                        skip_pc += skipped.byte_len as usize;
                    } else {
                        break;
                    }
                }
                let skip_target = skip_pc as u32;
                let mut s1 = state.clone();
                s1.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(s1);
                if skip_target != epc && view.resolve_code_target(entry_tag_idx, skip_target).is_some()
                {
                    state.pc = skip_target;
                    add_edge(&mut edges, pc, skip_target);
                    queue.push_back(state);
                }
            }
            _ => {
                // Any other opcode: conservatively clear operand stack (preserve ctrl_vars & pure_fns).
                state.stack.clear();
                state.pc = epc;
                add_edge(&mut edges, pc, epc);
                queue.push_back(state);
            }
        }
    }

    // Identify ActionIf instructions whose condition was statically folded to exactly 1 branch.
    let mut folded_ifs = FxHashMap::default();
    for (if_pc, (took_taken, took_fall, taken_tgt, fall_tgt)) in if_targets_seen {
        if took_taken && !took_fall {
            folded_ifs.insert(if_pc, taken_tgt);
            protection.has_opaque_predicates = true;
            protection.folded_branch_count = protection.folded_branch_count.saturating_add(1);
        } else if !took_taken && took_fall {
            folded_ifs.insert(if_pc, fall_tgt);
            protection.has_opaque_predicates = true;
            protection.folded_branch_count = protection.folded_branch_count.saturating_add(1);
        }
    }

    let deflattened = if saw_ctrl_var_write && !real_tag253_pcs.is_empty() {
        protection.has_control_flow_flattening = true;
        Some(DeflattenedEntryTrace {
            entry_offset: entry.entry_offset,
            initial_cpool: last_cpool_before_tag253,
            real_entry_offsets: real_tag253_entries,
            real_instr_offsets: real_tag253_pcs,
        })
    } else {
        if saw_ctrl_var_write {
            protection.has_control_flow_flattening = true;
        }
        None
    };

    EntryExploreResult {
        touched_tag_indices,
        instructions,
        instr_slots,
        nested_regions,
        edges,
        folded_ifs,
        invalid_targets,
        protection,
        deflattened,
    }
}

/// Builds a complete [`Avm1Cfg`] from merged exploration results across a cluster's entries
/// and computes exact [`UnreachableJunkSpan`]s inside every participating code slot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_cluster_cfg(
    swf_version: u8,
    entries: &[ClusterEntry],
    participating_code_spans: &[(TagSlotId, ByteSpan, bool)], // (slot_id, span, is_tag253)
    instructions: BTreeMap<u32, DecodedAction>,
    instr_slots: FxHashMap<u32, TagSlotId>,
    nested_regions: Vec<NestedCodeRegion>,
    folded_edges: FxHashMap<u32, SmallVec<[u32; 2]>>,
    folded_ifs: FxHashMap<u32, u32>,
    invalid_targets: FxHashMap<u32, i64>,
    deflattened_entries: FxHashMap<u32, DeflattenedEntryTrace>,
    mut protection: ProtectionSignals,
) -> Avm1Cfg {
    // 1. Identify basic block leaders.
    let mut leaders: BTreeSet<u32> = BTreeSet::new();
    for e in entries {
        if instructions.contains_key(&e.entry_offset) {
            leaders.insert(e.entry_offset);
        }
    }
    for region in &nested_regions {
        if instructions.contains_key(&region.body_start) {
            leaders.insert(region.body_start);
        }
        if instructions.contains_key(&region.body_end) {
            leaders.insert(region.body_end);
        }
    }
    for (&pc, dec) in &instructions {
        let epc = dec.end_offset();
        let is_branch_or_term = matches!(
            dec.action,
            Action::End
                | Action::Return
                | Action::Throw
                | Action::Jump(_)
                | Action::If(_)
                | Action::DefineFunction { .. }
                | Action::DefineFunction2(_)
                | Action::With { .. }
                | Action::Try(_)
                | Action::WaitForFrame { .. }
                | Action::WaitForFrame2 { .. }
        );
        if is_branch_or_term {
            if let Some(succs) = folded_edges.get(&pc) {
                for &s in succs {
                    if instructions.contains_key(&s) {
                        leaders.insert(s);
                    }
                }
            }
            if instructions.contains_key(&epc) {
                leaders.insert(epc);
            }
        }
    }
    // Any instruction with incoming edge from non-contiguous predecessor is also a leader.
    for (&from_pc, succs) in &folded_edges {
        if let Some(dec) = instructions.get(&from_pc) {
            let epc = dec.end_offset();
            for &s in succs {
                if s != epc && instructions.contains_key(&s) {
                    leaders.insert(s);
                }
            }
        }
    }

    // 2. Slice instructions into basic blocks.
    let mut blocks: Vec<Avm1BasicBlock> = Vec::new();
    let mut offset_to_block: FxHashMap<u32, Avm1BlockId> = FxHashMap::default();
    let mut visited_in_block: FxHashSet<u32> = FxHashSet::default();

    let all_offsets: Vec<u32> = instructions.keys().copied().collect();
    for &start in &all_offsets {
        if visited_in_block.contains(&start) {
            continue;
        }
        if !leaders.contains(&start) && !blocks.is_empty() {
            // Unreachable-from-leader instruction (e.g. mid-stream); still start a block so nothing is lost.
            leaders.insert(start);
        }
        let bid = Avm1BlockId(blocks.len() as u32);
        let owning_slot = instr_slots
            .get(&start)
            .copied()
            .unwrap_or(TagSlotId(0));
        let mut instr_offsets = Vec::new();
        let mut cur = start;
        let mut end_offset = start;
        let mut terminator = Avm1Terminator::End;

        while let Some(dec) = instructions.get(&cur) {
            if !instr_offsets.is_empty() && leaders.contains(&cur) {
                terminator = Avm1Terminator::Fallthrough(cur);
                break;
            }
            if !visited_in_block.insert(cur) {
                terminator = Avm1Terminator::Fallthrough(cur);
                break;
            }
            instr_offsets.push(cur);
            end_offset = dec.end_offset();

            match &dec.action {
                Action::End => {
                    terminator = Avm1Terminator::End;
                    break;
                }
                Action::Return => {
                    terminator = Avm1Terminator::Return;
                    break;
                }
                Action::Throw => {
                    terminator = Avm1Terminator::Throw;
                    break;
                }
                Action::Jump(_) => {
                    if let Some(succs) = folded_edges.get(&cur) {
                        if let Some(&t) = succs.first() {
                            terminator = Avm1Terminator::Jump(t);
                        } else if let Some(&bad) = invalid_targets.get(&cur) {
                            terminator = Avm1Terminator::InvalidTarget(bad);
                        }
                    } else if let Some(&bad) = invalid_targets.get(&cur) {
                        terminator = Avm1Terminator::InvalidTarget(bad);
                    }
                    break;
                }
                Action::If(_) => {
                    if let Some(&sole) = folded_ifs.get(&cur) {
                        terminator = Avm1Terminator::Jump(sole);
                    } else if let Some(succs) = folded_edges.get(&cur) {
                        if succs.len() >= 2 {
                            let fall = end_offset;
                            let taken = succs
                                .iter()
                                .copied()
                                .find(|&s| s != fall)
                                .unwrap_or(fall);
                            terminator = Avm1Terminator::Branch {
                                taken,
                                fallthrough: fall,
                            };
                        } else if let Some(&only) = succs.first() {
                            terminator = Avm1Terminator::Jump(only);
                        }
                    }
                    break;
                }
                Action::DefineFunction { code_size, .. } => {
                    let after = end_offset.saturating_add(u32::from(*code_size));
                    terminator = Avm1Terminator::Fallthrough(after);
                    break;
                }
                Action::DefineFunction2(h) => {
                    let after = end_offset.saturating_add(u32::from(h.code_size));
                    terminator = Avm1Terminator::Fallthrough(after);
                    break;
                }
                Action::With { size } => {
                    let after = end_offset.saturating_add(u32::from(*size));
                    terminator = Avm1Terminator::Fallthrough(after);
                    break;
                }
                Action::Try(h) => {
                    let mut after = end_offset.saturating_add(u32::from(h.try_size));
                    if h.has_catch {
                        after = after.saturating_add(u32::from(h.catch_size));
                    }
                    if h.has_finally {
                        after = after.saturating_add(u32::from(h.finally_size));
                    }
                    terminator = Avm1Terminator::Fallthrough(after);
                    break;
                }
                Action::WaitForFrame { .. } | Action::WaitForFrame2 { .. } => {
                    terminator = Avm1Terminator::Fallthrough(end_offset);
                    break;
                }
                _ => {
                    if instructions.contains_key(&end_offset) {
                        cur = end_offset;
                    } else {
                        terminator = Avm1Terminator::End;
                        break;
                    }
                }
            }
        }

        offset_to_block.insert(start, bid);
        blocks.push(Avm1BasicBlock {
            id: bid,
            start_offset: start,
            end_offset,
            owning_slot,
            instr_offsets,
            terminator,
            preds: SmallVec::new(),
            succs: SmallVec::new(),
        });
    }

    // 3. Wire block predecessor/successor edges.
    let block_count = blocks.len();
    for i in 0..block_count {
        let mut succs: SmallVec<[Avm1BlockId; 2]> = SmallVec::new();
        let term = blocks[i].terminator.clone();
        match term {
            Avm1Terminator::Fallthrough(t) | Avm1Terminator::Jump(t) => {
                if let Some(&tb) = offset_to_block.get(&t) {
                    succs.push(tb);
                }
            }
            Avm1Terminator::Branch { taken, fallthrough } => {
                if let Some(&fb) = offset_to_block.get(&fallthrough) {
                    succs.push(fb);
                }
                if let Some(&tb) = offset_to_block.get(&taken) {
                    if !succs.contains(&tb) {
                        succs.push(tb);
                    }
                }
            }
            Avm1Terminator::End
            | Avm1Terminator::Return
            | Avm1Terminator::Throw
            | Avm1Terminator::InvalidTarget(_) => {}
        }
        blocks[i].succs = succs.clone();
        let src_id = Avm1BlockId(i as u32);
        for sb in succs {
            let preds = &mut blocks[sb.0 as usize].preds;
            if !preds.contains(&src_id) {
                preds.push(src_id);
            }
        }
    }

    // 4. Compute exact UnreachableJunkSpans across every participating code span.
    let mut covered: Vec<(u32, u32)> = instructions
        .values()
        .map(|d| (d.offset, d.end_offset()))
        .collect();
    covered.sort_unstable();
    let mut merged_covered: Vec<(u32, u32)> = Vec::with_capacity(covered.len());
    for (s, e) in covered {
        if let Some(last) = merged_covered.last_mut() {
            if s <= last.1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        merged_covered.push((s, e));
    }

    let mut junk_spans = Vec::new();
    for &(slot_id, raw_span, is_tag253) in participating_code_spans {
        let mut cursor = if is_tag253 && raw_span.len() >= 4 {
            // Skip Tag 253's 4-byte `fc 00 00 00` header prefix when scanning for junk gaps.
            raw_span.start + 4
        } else {
            raw_span.start
        };
        let span_end = raw_span.end;
        if cursor >= span_end {
            continue;
        }
        for &(cs, ce) in &merged_covered {
            if ce <= cursor {
                continue;
            }
            if cs >= span_end {
                break;
            }
            if cs > cursor {
                junk_spans.push(UnreachableJunkSpan {
                    owning_slot: slot_id,
                    span: ByteSpan::new(cursor, cs.min(span_end)),
                });
            }
            cursor = cursor.max(ce);
            if cursor >= span_end {
                break;
            }
        }
        if cursor < span_end {
            junk_spans.push(UnreachableJunkSpan {
                owning_slot: slot_id,
                span: ByteSpan::new(cursor, span_end),
            });
        }
    }

    if !junk_spans.is_empty() {
        protection.has_junk_spans = true;
    }

    Avm1Cfg {
        swf_version,
        instructions,
        instr_slots,
        blocks,
        offset_to_block,
        nested_regions,
        junk_spans,
        folded_edges,
        folded_ifs,
        invalid_targets,
        deflattened_entries,
        protection,
    }
}

/// Builds an anti-obfuscation [`Avm1Cfg`] for a standalone AVM1 action byte buffer.
pub fn build_standalone_cfg(actions: &[u8], swf_version: u8) -> Avm1Cfg {
    let slot_id = TagSlotId(0);
    let span = ByteSpan::new(0, actions.len() as u32);
    let entry = ClusterEntry {
        target: As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
        owning_slot: slot_id,
        kind: ClusterEntryKind::DoAction {
            frame: 1,
            action_index: 0,
        },
        entry_offset: 0,
        declared_span: span,
    };
    let view = TimelineVirtualView {
        swf_version,
        owned_buf: None,
        raw_slice: actions,
        tag_spans: vec![VirtualTagSpan {
            slot_id,
            code: tag_code::DO_ACTION,
            header_span: ByteSpan::EMPTY,
            body_span: span,
            is_opaque_code_container: false,
            entries: vec![entry.clone()],
        }],
    };
    let res = explore_entry_in_timeline(&view, 0, &entry);
    let mut deflattened_entries = FxHashMap::default();
    if let Some(df) = res.deflattened {
        deflattened_entries.insert(0, df);
    }
    finalize_cluster_cfg(
        swf_version,
        &[entry],
        &[(slot_id, span, false)],
        res.instructions,
        res.instr_slots,
        res.nested_regions,
        res.edges,
        res.folded_ifs,
        res.invalid_targets,
        deflattened_entries,
        res.protection,
    )
}
