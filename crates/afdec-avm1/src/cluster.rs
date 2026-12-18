//! Cross-tag `TimelineCodeCluster` extraction, Layer 0 topological locking, and all three
//! writeback paths:
//! 1. Untouched Zero-Ripple verbatim byte passthrough;
//! 2. Local Relocation (`deobfuscate: false`) with fixed-point `RecordHeader` + cross-tag `i16` relocation;
//! 3. Deobfuscate & Collapse (`deobfuscate: true`) purging `UnreachableJunkSpan`s and parasitic
//!    `Tag 253` opaque slots into a single clean `DoAction` (or owning entry) tag.

use crate::action::{button_cond, clip_event, encode_action, encode_actions, Action};
use crate::ast::{EventSpec, EventTrigger};
use crate::cfg::{
    explore_entry_in_timeline, finalize_cluster_cfg, is_unknown_opaque_code_tag, Avm1Cfg,
    ClusterEntry, ClusterEntryKind, ProtectionSignals, TimelineVirtualView,
};
use crate::error::Avm1Error;
use afdec_core::{As2Target, ByteSpan, CharacterId, ClusterId, TagSlotId};
use afdec_swf::{
    tag_code, HeaderEncoding, PayloadSlice, SwfContainer, TagPayload, TagSlot, TypedTag,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Atomic AVM1 execution cluster spanning one or more contiguous `TagSlot`s on a timeline.
#[derive(Debug, Clone)]
pub struct TimelineCodeCluster {
    pub cluster_id: ClusterId,
    /// `CharacterId::STAGE` (0) for root timeline, or the owning `DefineSprite` ID.
    pub timeline_owner: CharacterId,
    /// Contiguous `TagSlotId`s forming this cluster (e.g. `[Tag 253, DoAction]`).
    pub member_slots: Vec<TagSlotId>,
    /// Start virtual byte offset in the owning timeline's uncompressed view.
    pub base_offset: u32,
    /// Total virtual byte length spanning `member_slots` (including intermediate tag headers).
    pub total_len: u32,
    /// Official script entrypoints (`DoAction`, `DoInitAction`, `ClipAction`, `ButtonCond`) inside this cluster.
    pub entries: Vec<ClusterEntry>,
    /// Anti-obfuscation CFG built across all member slots.
    pub cfg: Option<Arc<Avm1Cfg>>,
    pub protection: ProtectionSignals,
    pub dirty: bool,
}

impl TimelineCodeCluster {
    /// Returns `true` if this cluster spans multiple contiguous tags (e.g., `DoAction` + `Tag 253`).
    #[inline]
    pub fn is_cross_tag(&self) -> bool {
        self.member_slots.len() > 1
    }

    /// Computes a deterministic BLAKE3 fingerprint over the cluster's raw bytes inside `container`.
    pub fn content_hash(&self, container: &SwfContainer) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        let tags = timeline_tags_ref(container, self.timeline_owner);
        let raw = container.raw.as_slice();
        for sid in &self.member_slots {
            let slot_opt = tags
                .get(sid.0 as usize)
                .filter(|t| t.slot_id == *sid)
                .or_else(|| {
                    tags.binary_search_by_key(sid, |t| t.slot_id)
                        .ok()
                        .map(|idx| &tags[idx])
                })
                .or_else(|| tags.iter().find(|t| t.slot_id == *sid));
            if let Some(slot) = slot_opt {
                hasher.update(&slot.code.to_le_bytes());
                if !slot.needs_reencode() {
                    if let Some(orig) = slot.origin {
                        hasher.update(orig.header_span.slice(raw));
                        hasher.update(orig.body_span.slice(raw));
                        continue;
                    }
                }
                match &slot.payload {
                    TagPayload::Opaque { span, owned, .. } => {
                        let b = owned.as_deref().unwrap_or_else(|| span.slice(raw));
                        hasher.update(b);
                    }
                    TagPayload::Parsed(typed) => {
                        let mut tmp = Vec::new();
                        let _ = afdec_swf::tag::encode::encode_typed_tag_body(
                            typed,
                            raw,
                            container.header.version,
                            &mut tmp,
                        );
                        hasher.update(&tmp);
                    }
                }
            }
        }
        *hasher.finalize().as_bytes()
    }
}

/// Options controlling how a modified [`TimelineCodeCluster`] is written back into [`SwfContainer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WritebackOptions {
    /// When `false` (default): **Local Relocation** — preserves multi-slot cluster layout and
    /// relocates cross-tag offsets in place without touching unrelated slots.
    /// When `true`: **Deobfuscate Collapse** — purges `UnreachableJunkSpan`s and parasitic `Tag 253`
    /// opaque slots, collapsing the cluster into a single clean `DoAction` (or owning entry) tag.
    pub deobfuscate: bool,
}

/// Symbolic instruction item for multi-slot cluster local relocation (`relocate_multi_slot_cluster`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClusterSymItem {
    Label(u32),
    Action(Action),
    Jump(u32),
    JumpIf(u32),
}

/// A single slot's symbolic payload in a multi-slot cluster relocation.
#[derive(Debug, Clone)]
pub struct ClusterSlotSegment {
    pub slot_id: TagSlotId,
    /// Non-action prefix bytes preserved at the start of the slot's body (e.g. `b"\xfc\x00\x00\x00"`
    /// for `Tag 253` or 2-byte `sprite_id` for `DoInitAction`).
    pub prefix_bytes: Vec<u8>,
    pub items: Vec<ClusterSymItem>,
}

/// Extracts all AVM1 [`TimelineCodeCluster`]s across the root timeline and every `DefineSprite`
/// in `container`, automatically merging cross-tag jump spans (such as `DoAction`/`PlaceObject2`/
/// `DefineButton2` <-> `Tag 253`) and registering multi-slot `ClusterConstraint`s on `container`.
pub fn extract_clusters_from_swf(
    container: &mut SwfContainer,
) -> Result<Vec<TimelineCodeCluster>, Avm1Error> {
    let clusters = inspect_clusters_from_swf(container)?;

    // Register Layer 0 indivisibility constraints for all multi-slot clusters.
    for cl in &clusters {
        if cl.member_slots.len() >= 2 {
            container.register_timeline_cluster(
                cl.cluster_id,
                cl.timeline_owner,
                cl.member_slots.clone(),
            )?;
        }
    }

    Ok(clusters)
}

/// Read-only cluster extraction (does not mutate `container.cluster_constraints`).
pub fn inspect_clusters_from_swf(
    container: &SwfContainer,
) -> Result<Vec<TimelineCodeCluster>, Avm1Error> {
    let mut clusters = Vec::new();
    let mut next_cluster_id: u32 = 1;

    extract_timeline_clusters_for_owner(
        container,
        CharacterId::STAGE,
        &container.tags,
        &mut next_cluster_id,
        &mut clusters,
    )?;

    for slot in &container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::DefineSprite(ref sp) = **typed {
                extract_timeline_clusters_for_owner(
                    container,
                    sp.id,
                    &sp.sub_tags,
                    &mut next_cluster_id,
                    &mut clusters,
                )?;
            }
        }
    }

    Ok(clusters)
}

fn timeline_tags_ref(container: &SwfContainer, owner: CharacterId) -> &[TagSlot] {
    if owner.is_stage() {
        &container.tags
    } else {
        container
            .sprite(owner)
            .map(|sp| sp.sub_tags.as_slice())
            .unwrap_or(&[])
    }
}

fn extract_timeline_clusters_for_owner(
    container: &SwfContainer,
    owner: CharacterId,
    tags: &[TagSlot],
    next_cluster_id: &mut u32,
    out: &mut Vec<TimelineCodeCluster>,
) -> Result<(), Avm1Error> {
    // The caller already holds the sprite. Looking it up by ID here would scan
    // the entire root tag stream once per sprite on large AVM1 movies.
    if !tags.iter().any(|slot| matches!(slot.code,
        tag_code::DO_ACTION | tag_code::DO_INIT_ACTION | tag_code::PLACE_OBJECT2
        | tag_code::PLACE_OBJECT3 | tag_code::DEFINE_BUTTON | tag_code::DEFINE_BUTTON2
    )) {
        return Ok(());
    }

    let view = TimelineVirtualView::from_timeline(container, owner, tags)?;

    // Explore every official script entrypoint on this timeline.
    struct TracedEntry {
        min_tag_idx: usize,
        max_tag_idx: usize,
        entry: ClusterEntry,
        res: crate::cfg::EntryExploreResult,
    }

    let mut traced: Vec<TracedEntry> = Vec::new();
    for (ti, ts) in view.tag_spans.iter().enumerate() {
        if ts.entries.is_empty() {
            continue;
        }
        for entry in &ts.entries {
            let res = explore_entry_in_timeline(&view, ti, entry);
            let min_ti = res.touched_tag_indices.first().copied().unwrap_or(ti);
            let max_ti = res.touched_tag_indices.last().copied().unwrap_or(ti);
            traced.push(TracedEntry {
                min_tag_idx: min_ti,
                max_tag_idx: max_ti,
                entry: entry.clone(),
                res,
            });
        }
    }

    if traced.is_empty() {
        return Ok(());
    }

    // Sort by interval start and merge overlapping tag-index intervals into atomic clusters.
    traced.sort_by_key(|t| (t.min_tag_idx, t.max_tag_idx, t.entry.entry_offset));

    let mut groups: Vec<(usize, usize, Vec<TracedEntry>)> = Vec::new();
    for item in traced {
        if let Some(last) = groups.last_mut() {
            if item.min_tag_idx <= last.1 {
                if item.max_tag_idx > last.1 {
                    last.1 = item.max_tag_idx;
                }
                last.2.push(item);
                continue;
            }
        }
        groups.push((item.min_tag_idx, item.max_tag_idx, vec![item]));
    }

    for (min_idx, max_idx, items) in groups {
        let cluster_id = ClusterId(*next_cluster_id);
        *next_cluster_id = next_cluster_id.saturating_add(1);

        let member_slots: Vec<TagSlotId> = view.tag_spans[min_idx..=max_idx]
            .iter()
            .map(|t| t.slot_id)
            .collect();
        let base_offset = view.tag_spans[min_idx].header_span.start;
        let end_offset = view.tag_spans[max_idx].body_span.end;
        let total_len = end_offset.saturating_sub(base_offset);

        let mut entries = Vec::with_capacity(items.len());
        let mut instructions = BTreeMap::new();
        let mut instr_slots = FxHashMap::default();
        let mut nested_regions = Vec::new();
        let mut seen_region_hdrs = FxHashSet::default();
        let mut folded_edges: FxHashMap<u32, smallvec::SmallVec<[u32; 2]>> = FxHashMap::default();
        let mut folded_ifs = FxHashMap::default();
        let mut invalid_targets = FxHashMap::default();
        let mut deflattened_entries = FxHashMap::default();
        let mut protection = ProtectionSignals::default();
        let mut touched_slots = BTreeSet::new();

        for te in items {
            let entry_off = te.entry.entry_offset;
            entries.push(te.entry);
            touched_slots.extend(te.res.touched_tag_indices);
            instructions.extend(te.res.instructions);
            instr_slots.extend(te.res.instr_slots);
            for reg in te.res.nested_regions {
                if seen_region_hdrs.insert(reg.header_offset) {
                    nested_regions.push(reg);
                }
            }
            for (k, v) in te.res.edges {
                let dst = folded_edges.entry(k).or_default();
                for tgt in v {
                    if !dst.contains(&tgt) {
                        dst.push(tgt);
                    }
                }
            }
            folded_ifs.extend(te.res.folded_ifs);
            invalid_targets.extend(te.res.invalid_targets);
            if let Some(df) = te.res.deflattened {
                deflattened_entries.insert(entry_off, df);
            }
            protection.has_cross_tag_jumps |= te.res.protection.has_cross_tag_jumps;
            protection.has_tag253 |= te.res.protection.has_tag253;
            protection.has_opaque_predicates |= te.res.protection.has_opaque_predicates;
            protection.has_control_flow_flattening |= te.res.protection.has_control_flow_flattening;
            protection.folded_branch_count = protection
                .folded_branch_count
                .saturating_add(te.res.protection.folded_branch_count);
        }

        // Collect code spans participating in junk-span scanning (entries' declared spans + touched Tag 253 bodies).
        let mut code_spans: Vec<(TagSlotId, ByteSpan, bool)> = Vec::new();
        for e in &entries {
            code_spans.push((e.owning_slot, e.declared_span, false));
        }
        for &ti in &touched_slots {
            let ts = &view.tag_spans[ti];
            if ts.is_opaque_code_container {
                code_spans.push((ts.slot_id, ts.body_span, ts.code == 253));
            }
        }

        let cfg = finalize_cluster_cfg(
            view.swf_version,
            &entries,
            &code_spans,
            instructions,
            instr_slots,
            nested_regions,
            folded_edges,
            folded_ifs,
            invalid_targets,
            deflattened_entries,
            protection,
        );
        let final_prot = cfg.protection;

        out.push(TimelineCodeCluster {
            cluster_id,
            timeline_owner: owner,
            member_slots,
            base_offset,
            total_len,
            entries,
            cfg: Some(Arc::new(cfg)),
            protection: final_prot,
            dirty: false,
        });
    }

    Ok(())
}

/// Writes compiled self-contained AVM1 bytecode into a specific [`ClusterEntry`] inside
/// `container`, honoring [`WritebackOptions`]:
/// - `deobfuscate: false` (**Local Relocation**): replaces the entry's bytecode in its owning
///   `TagSlot` while keeping `Tag 253` and cluster constraints intact.
/// - `deobfuscate: true` (**Deobfuscate Collapse**): purges parasitic unknown `Opaque` (`Tag 253`)
///   slots belonging to `cluster`, unregisters obsolete multi-slot `ClusterConstraint`, and
///   collapses the cluster into a single clean `DoAction` (or owning entry) tag.
pub fn write_entry_bytes_to_swf(
    container: &mut SwfContainer,
    cluster: &mut TimelineCodeCluster,
    target: &As2Target,
    new_action_bytes: Vec<u8>,
    options: WritebackOptions,
) -> Result<(), Avm1Error> {
    write_entry_bytes_with_trigger_to_swf(
        container,
        cluster,
        target,
        new_action_bytes,
        None,
        options,
    )
}

/// Writes compiled self-contained AVM1 bytecode (and optional updated `on`/`onClipEvent` trigger
/// flags) into `target`, automatically relocating any untouched sibling entries' cross-tag `i16`
/// branches across resized intermediate `TagSlot`s and `RecordHeader`s (2B vs 6B), and refreshing
/// `cluster` in-place.
pub(crate) fn write_entry_bytes_with_trigger_to_swf(
    container: &mut SwfContainer,
    cluster: &mut TimelineCodeCluster,
    target: &As2Target,
    new_action_bytes: Vec<u8>,
    event_trigger: Option<&EventTrigger>,
    options: WritebackOptions,
) -> Result<(), Avm1Error> {
    let entry = cluster
        .entries
        .iter()
        .find(|e| &e.target == target)
        .cloned()
        .ok_or_else(|| Avm1Error::EntryNotFound(target.clone()))?;

    let owner = cluster.timeline_owner;
    let other_entries: Vec<ClusterEntry> = cluster
        .entries
        .iter()
        .filter(|e| &e.target != target)
        .cloned()
        .collect();

    // 0. If this is a multi-slot cluster with other untouched entries, snapshot pre-edit virtual
    //    layout and trace all reachable cross-slot branches & required slots of sibling entries.
    #[derive(Clone, Copy)]
    struct SavedSiblingBranch {
        old_pc: u32,
        old_target: u32,
    }

    let mut pre_edit_spans: Vec<(TagSlotId, ByteSpan, Vec<ByteSpan>)> = Vec::new();
    let mut still_needed_slots: FxHashSet<TagSlotId> = FxHashSet::default();
    let mut saved_branches: Vec<SavedSiblingBranch> = Vec::new();

    if !other_entries.is_empty() && cluster.member_slots.len() > 1 {
        let old_view =
            TimelineVirtualView::from_timeline(container, owner, timeline_tags_ref(container, owner))?;
        for ts in &old_view.tag_spans {
            pre_edit_spans.push((
                ts.slot_id,
                ts.body_span,
                ts.entries.iter().map(|e| e.declared_span).collect(),
            ));
        }
        let mut seen_branch_pcs: FxHashSet<u32> = FxHashSet::default();
        for oe in &other_entries {
            still_needed_slots.insert(oe.owning_slot);
            if let Some(oe_ti) = old_view
                .tag_spans
                .iter()
                .position(|ts| ts.slot_id == oe.owning_slot)
            {
                let res = explore_entry_in_timeline(&old_view, oe_ti, oe);
                for ti in res.touched_tag_indices {
                    still_needed_slots.insert(old_view.tag_spans[ti].slot_id);
                }
                for (&old_pc, dec) in &res.instructions {
                    if oe.owning_slot == entry.owning_slot
                        && old_pc >= entry.declared_span.start
                        && old_pc < entry.declared_span.end
                    {
                        continue;
                    }
                    if res.invalid_targets.contains_key(&old_pc) {
                        continue;
                    }
                    if let Action::Jump(off) | Action::If(off) = dec.action {
                        let raw_tgt = i64::from(dec.end_offset()) + i64::from(off);
                        if raw_tgt >= 0
                            && raw_tgt <= i64::from(u32::MAX)
                            && seen_branch_pcs.insert(old_pc)
                        {
                            saved_branches.push(SavedSiblingBranch {
                                old_pc,
                                old_target: raw_tgt as u32,
                            });
                        }
                    }
                }
            }
        }
    }

    let owned_slice = PayloadSlice::from_owned(new_action_bytes);

    // 1. Apply bytecode (and optional event trigger) update to the target entry's owning TagSlot.
    {
        let tags = timeline_tags_mut(container, owner)?;
        let slot = tags
            .iter_mut()
            .find(|t| t.slot_id == entry.owning_slot)
            .ok_or(Avm1Error::SwfSlotNotFound(entry.owning_slot))?;
        apply_entry_bytes_to_slot(slot, &entry.kind, owned_slice, event_trigger)?;
        slot.dirty = true;
    }

    if !owner.is_stage() {
        container.mark_sprite_dirty(owner);
    }

    // 2. If `deobfuscate: true`, purge parasitic unknown opaque slots (e.g. Tag 253) that are NOT
    //    still referenced by any un-deobfuscated sibling entry in the cluster.
    if options.deobfuscate && cluster.member_slots.len() > 1 {
        let member_set: FxHashSet<TagSlotId> = cluster.member_slots.iter().copied().collect();
        let entry_owner_slot = entry.owning_slot;
        let is_do_action_entry = matches!(entry.kind, ClusterEntryKind::DoAction { .. });
        let other_entry_slots: FxHashSet<TagSlotId> =
            other_entries.iter().map(|e| e.owning_slot).collect();

        container.unregister_cluster(cluster.cluster_id);

        let tags = timeline_tags_mut(container, owner)?;
        let mut removed_slots: FxHashSet<TagSlotId> = FxHashSet::default();
        tags.retain(|slot| {
            if !member_set.contains(&slot.slot_id)
                || slot.slot_id == entry_owner_slot
                || still_needed_slots.contains(&slot.slot_id)
            {
                return true;
            }
            if is_unknown_opaque_code_tag(slot) {
                removed_slots.insert(slot.slot_id);
                return false;
            }
            if is_do_action_entry
                && slot.code == tag_code::DO_ACTION
                && !other_entry_slots.contains(&slot.slot_id)
            {
                removed_slots.insert(slot.slot_id);
                return false;
            }
            true
        });

        cluster
            .member_slots
            .retain(|sid| !removed_slots.contains(sid));
        if cluster.member_slots.len() >= 2 {
            container.register_timeline_cluster(
                cluster.cluster_id,
                owner,
                cluster.member_slots.clone(),
            )?;
        }
        if !owner.is_stage() {
            container.mark_sprite_dirty(owner);
        }
    }

    // 3. Relocate any untouched sibling cross-tag branches whose relative virtual offset changed
    //    due to intermediate slot payload or 2B <-> 6B RecordHeader resizing.
    if !saved_branches.is_empty() && cluster.member_slots.len() > 1 {
        let post_spans: Vec<(TagSlotId, ByteSpan, Vec<ByteSpan>)> = {
            let new_view = TimelineVirtualView::from_timeline(
                container,
                owner,
                timeline_tags_ref(container, owner),
            )?;
            new_view
                .tag_spans
                .iter()
                .map(|ts| {
                    (
                        ts.slot_id,
                        ts.body_span,
                        ts.entries.iter().map(|e| e.declared_span).collect(),
                    )
                })
                .collect()
        };
        let post_by_slot: FxHashMap<TagSlotId, &(TagSlotId, ByteSpan, Vec<ByteSpan>)> =
            post_spans.iter().map(|s| (s.0, s)).collect();

        let map_voff = |old_voff: u32| -> Option<(TagSlotId, Option<usize>, u32)> {
            for (sid, old_body, old_subs) in &pre_edit_spans {
                if old_voff >= old_body.start && old_voff <= old_body.end {
                    let post = post_by_slot.get(sid)?;
                    if *sid == entry.owning_slot
                        && !old_subs.is_empty()
                        && old_subs.len() == post.2.len()
                    {
                        for (ei, osub) in old_subs.iter().enumerate() {
                            if old_voff >= osub.start && old_voff <= osub.end {
                                let rel = old_voff - osub.start;
                                return Some((*sid, Some(ei), post.2[ei].start + rel));
                            }
                        }
                        return None;
                    }
                    let rel = old_voff - old_body.start;
                    return Some((*sid, None, post.1.start + rel));
                }
            }
            None
        };

        // Collect all required 2-byte i16 operand patches before mutating container.
        struct PendingBranchPatch {
            slot_id: TagSlotId,
            sub_entry_idx: Option<usize>,
            rel_op_offset: usize,
            new_off: i16,
        }
        let mut patches: Vec<PendingBranchPatch> = Vec::new();
        for sb in &saved_branches {
            let Some((b_slot, b_sub, new_pc)) = map_voff(sb.old_pc) else {
                continue;
            };
            let Some((_, _, new_target)) = map_voff(sb.old_target) else {
                continue;
            };
            let old_delta = i64::from(sb.old_target) - i64::from(sb.old_pc + 5);
            let new_delta = i64::from(new_target) - i64::from(new_pc + 5);
            if new_delta != old_delta {
                let new_off = i16::try_from(new_delta)
                    .map_err(|_| Avm1Error::BranchOffsetOverflow(new_delta))?;
                let post = post_by_slot[&b_slot];
                let (eff_sub, rel_op_offset) = if let Some(ei) = b_sub {
                    (Some(ei), (new_pc - post.2[ei].start) as usize)
                } else if !post.2.is_empty()
                    && !(post.2.len() == 1 && post.1.start == post.2[0].start)
                {
                    if let Some((ei, sub_span)) = post
                        .2
                        .iter()
                        .enumerate()
                        .find(|(_, sp)| new_pc >= sp.start && new_pc < sp.end)
                    {
                        (Some(ei), (new_pc - sub_span.start) as usize)
                    } else {
                        (None, (new_pc - post.1.start) as usize)
                    }
                } else {
                    (None, (new_pc - post.1.start) as usize)
                };
                patches.push(PendingBranchPatch {
                    slot_id: b_slot,
                    sub_entry_idx: eff_sub,
                    rel_op_offset,
                    new_off,
                });
            }
        }

        if !patches.is_empty() {
            let raw_arc = container.raw.clone();
            let raw = raw_arc.as_slice();
            let tags = timeline_tags_mut(container, owner)?;
            for p in patches {
                let slot = tags
                    .iter_mut()
                    .find(|t| t.slot_id == p.slot_id)
                    .ok_or(Avm1Error::SwfSlotNotFound(p.slot_id))?;
                patch_branch_i16_in_slot(
                    slot,
                    raw,
                    p.sub_entry_idx,
                    p.rel_op_offset,
                    p.new_off,
                )?;
                slot.dirty = true;
            }
            if !owner.is_stage() {
                container.mark_sprite_dirty(owner);
            }
        }
    }

    refresh_cluster_in_place(container, cluster)?;
    cluster.dirty = true;
    Ok(())
}

/// Performs **exact multi-slot fixed-point Local Relocation** across a cross-tag
/// [`TimelineCodeCluster`] (e.g. `[DoAction, Tag 253]` or `[Tag 253, DoAction]`), computing exact
/// 2-byte vs 6-byte SWF `RecordHeader` boundaries between consecutive slots and relocating every
/// intra-slot and cross-slot `ActionJump` / `ActionIf` `i16` offset to a fixed point!
pub fn relocate_multi_slot_cluster(
    container: &mut SwfContainer,
    cluster: &mut TimelineCodeCluster,
    segments: &[ClusterSlotSegment],
) -> Result<(), Avm1Error> {
    if segments.is_empty() {
        return Ok(());
    }
    let owner = cluster.timeline_owner;

    // Gather slot metadata (code + current HeaderEncoding) in cluster order.
    let mut slot_meta: Vec<(TagSlotId, u16, HeaderEncoding)> = Vec::new();
    {
        let tags = timeline_tags_ref(container, owner);
        for &sid in &cluster.member_slots {
            let slot = tags
                .iter()
                .find(|t| t.slot_id == sid)
                .ok_or(Avm1Error::SwfSlotNotFound(sid))?;
            slot_meta.push((sid, slot.code, slot.header_encoding));
        }
    }

    let seg_map: FxHashMap<TagSlotId, &ClusterSlotSegment> =
        segments.iter().map(|s| (s.slot_id, s)).collect();

    // Clone items so branch relaxation (JumpIf > i16 -> Not; If +5; Jump) can operate if needed.
    let mut working_items: Vec<(TagSlotId, Vec<u8>, Vec<ClusterSymItem>)> = Vec::new();
    let raw = container.raw.as_slice();
    {
        let tags = timeline_tags_ref(container, owner);
        for &(sid, _code, _enc) in &slot_meta {
            if let Some(seg) = seg_map.get(&sid) {
                working_items.push((sid, seg.prefix_bytes.clone(), seg.items.clone()));
            } else {
                // Untouched passthrough slot inside cluster: preserve raw body bytes as prefix.
                let slot = tags
                    .iter()
                    .find(|t| t.slot_id == sid)
                    .ok_or(Avm1Error::SwfSlotNotFound(sid))?;
                let mut body = Vec::new();
                if let Some(orig) = slot.origin {
                    if !slot.needs_reencode() {
                        body.extend_from_slice(orig.body_span.slice(raw));
                    }
                }
                if body.is_empty() {
                    match &slot.payload {
                        TagPayload::Opaque { span, owned, .. } => {
                            body.extend_from_slice(owned.as_deref().unwrap_or_else(|| span.slice(raw)));
                        }
                        TagPayload::Parsed(typed) => {
                            afdec_swf::tag::encode::encode_typed_tag_body(
                                typed,
                                raw,
                                container.header.version,
                                &mut body,
                            )?;
                        }
                    }
                }
                working_items.push((sid, body, Vec::new()));
            }
        }
    }

    // Fixed-point layout & cross-tag relocation loop (with Trampoline Island support for >32KB jumps).
    let mut next_synth_label: u32 = 0xF000_0000;
    let mut encoded_bodies: Vec<(TagSlotId, Vec<u8>)> = Vec::new();
    let mut converged = false;
    let total_initial_items: usize = working_items.iter().map(|(_, _, it)| it.len()).sum();
    let max_passes = 64usize.saturating_add(total_initial_items / 4).min(512);

    for _pass in 0..max_passes {
        let mut label_voff: FxHashMap<u32, i64> = FxHashMap::default();
        let mut cursor: i64 = 0;

        // Pass A: compute virtual offsets of every label across all slots including exact RecordHeader sizes.
        for (i, (_sid, prefix, items)) in working_items.iter().enumerate() {
            let items_len: usize = items.iter().map(cluster_sym_len).sum();
            let body_len = prefix.len() + items_len;
            let hdr_len: i64 = if slot_meta[i].2 == HeaderEncoding::Short && body_len < 63 {
                2
            } else {
                6
            };
            cursor += hdr_len;
            cursor += prefix.len() as i64;
            for item in items {
                match item {
                    ClusterSymItem::Label(id) => {
                        label_voff.insert(*id, cursor);
                    }
                    other => {
                        cursor += cluster_sym_len(other) as i64;
                    }
                }
            }
        }

        // Pass B1: check if any JumpIf exceeds i16 range and relax to Not; If +5; Jump.
        let mut relaxed_any = false;
        let mut check_cursor: i64 = 0;
        for (i, (_sid, prefix, items)) in working_items.iter_mut().enumerate() {
            let items_len: usize = items.iter().map(cluster_sym_len).sum();
            let body_len = prefix.len() + items_len;
            let hdr_len: i64 = if slot_meta[i].2 == HeaderEncoding::Short && body_len < 63 {
                2
            } else {
                6
            };
            check_cursor += hdr_len + prefix.len() as i64;

            let mut new_items = Vec::with_capacity(items.len());
            for item in items.iter() {
                match item {
                    ClusterSymItem::Label(_) => new_items.push(item.clone()),
                    ClusterSymItem::JumpIf(tgt) => {
                        let end_voff = check_cursor + 5;
                        let target_voff = *label_voff.get(tgt).ok_or_else(|| {
                            Avm1Error::InvalidRelocationTarget(format!(
                                "undefined cluster label {tgt}"
                            ))
                        })?;
                        let delta = target_voff - end_voff;
                        if delta < i64::from(i16::MIN) || delta > i64::from(i16::MAX) {
                            let skip = next_synth_label;
                            next_synth_label = next_synth_label.wrapping_add(1);
                            new_items.push(ClusterSymItem::Action(Action::Not));
                            new_items.push(ClusterSymItem::JumpIf(skip));
                            new_items.push(ClusterSymItem::Jump(*tgt));
                            new_items.push(ClusterSymItem::Label(skip));
                            relaxed_any = true;
                        } else {
                            new_items.push(item.clone());
                        }
                        check_cursor = end_voff;
                    }
                    other => {
                        check_cursor += cluster_sym_len(other) as i64;
                        new_items.push(item.clone());
                    }
                }
            }
            *items = new_items;
        }
        if relaxed_any {
            continue;
        }

        // Pass B2: check if any unconditional Jump exceeds i16 range and insert a self-guarded
        // Trampoline Island (`Jump(around); hop: Jump(tgt); around:`) within ±31 KB.
        let mut bad_jump: Option<(usize, usize, u32, i64, i64)> = None;
        let mut slot_item_voffs: Vec<Vec<i64>> = Vec::with_capacity(working_items.len());
        let mut scan_cursor: i64 = 0;
        for (si, (_sid, prefix, items)) in working_items.iter().enumerate() {
            let items_len: usize = items.iter().map(cluster_sym_len).sum();
            let body_len = prefix.len() + items_len;
            let hdr_len: i64 = if slot_meta[si].2 == HeaderEncoding::Short && body_len < 63 {
                2
            } else {
                6
            };
            scan_cursor += hdr_len + prefix.len() as i64;
            let mut voffs = Vec::with_capacity(items.len() + 1);
            for (ii, item) in items.iter().enumerate() {
                voffs.push(scan_cursor);
                if bad_jump.is_none() {
                    if let ClusterSymItem::Jump(tgt) = *item {
                        let end_voff = scan_cursor + 5;
                        let target_voff = *label_voff.get(&tgt).ok_or_else(|| {
                            Avm1Error::InvalidRelocationTarget(format!(
                                "undefined cluster label {tgt}"
                            ))
                        })?;
                        let delta = target_voff - end_voff;
                        if delta < i64::from(i16::MIN) || delta > i64::from(i16::MAX) {
                            bad_jump = Some((si, ii, tgt, end_voff, delta));
                        }
                    }
                }
                scan_cursor += cluster_sym_len(item) as i64;
            }
            voffs.push(scan_cursor);
            slot_item_voffs.push(voffs);
        }

        if let Some((j_si, j_ii, tgt, src_end, delta)) = bad_jump {
            let forward = delta > 0;
            let desired_voff = if forward {
                src_end + 28_000
            } else {
                src_end - 28_000
            };
            let mut best: Option<(usize, usize, i64)> = None;
            for (si, (_sid, _prefix, items)) in working_items.iter().enumerate() {
                if items.is_empty() {
                    continue;
                }
                for k in 0..=items.len() {
                    if si == j_si && k == j_ii {
                        continue;
                    }
                    let voff = slot_item_voffs[si][k];
                    let step = voff - src_end;
                    let reachable = if forward {
                        (1..=31_000).contains(&step)
                    } else {
                        (-31_000..0).contains(&step)
                    };
                    if !reachable {
                        continue;
                    }
                    let dist = (voff - desired_voff).abs();
                    if best.map_or(true, |(_, _, bd)| dist < bd) {
                        best = Some((si, k, dist));
                    }
                }
            }
            if let Some((ins_si, ins_k, _)) = best {
                let hop_lbl = next_synth_label;
                next_synth_label = next_synth_label.wrapping_add(1);
                let around_lbl = next_synth_label;
                next_synth_label = next_synth_label.wrapping_add(1);
                working_items[j_si].2[j_ii] = ClusterSymItem::Jump(hop_lbl);
                working_items[ins_si].2.splice(
                    ins_k..ins_k,
                    [
                        ClusterSymItem::Jump(around_lbl),
                        ClusterSymItem::Label(hop_lbl),
                        ClusterSymItem::Jump(tgt),
                        ClusterSymItem::Label(around_lbl),
                    ],
                );
                continue;
            }
        }

        // Pass C: encode each slot's body using resolved cross-slot offsets!
        encoded_bodies.clear();
        let mut emit_cursor: i64 = 0;
        for (i, (sid, prefix, items)) in working_items.iter().enumerate() {
            let items_len: usize = items.iter().map(cluster_sym_len).sum();
            let body_len = prefix.len() + items_len;
            let hdr_len: i64 = if slot_meta[i].2 == HeaderEncoding::Short && body_len < 63 {
                2
            } else {
                6
            };
            emit_cursor += hdr_len;

            let mut body = Vec::with_capacity(body_len);
            body.extend_from_slice(prefix);
            emit_cursor += prefix.len() as i64;

            for item in items {
                match item {
                    ClusterSymItem::Label(_) => {}
                    ClusterSymItem::Action(act) => {
                        encode_action(act, &mut body)?;
                        emit_cursor += act.encoded_len() as i64;
                    }
                    ClusterSymItem::Jump(tgt) => {
                        let end_voff = emit_cursor + 5;
                        let target_voff = *label_voff.get(tgt).ok_or_else(|| {
                            Avm1Error::InvalidRelocationTarget(format!(
                                "undefined cluster label {tgt}"
                            ))
                        })?;
                        let delta = target_voff - end_voff;
                        let off = i16::try_from(delta)
                            .map_err(|_| Avm1Error::BranchOffsetOverflow(delta))?;
                        encode_action(&Action::Jump(off), &mut body)?;
                        emit_cursor = end_voff;
                    }
                    ClusterSymItem::JumpIf(tgt) => {
                        let end_voff = emit_cursor + 5;
                        let target_voff = *label_voff.get(tgt).ok_or_else(|| {
                            Avm1Error::InvalidRelocationTarget(format!(
                                "undefined cluster label {tgt}"
                            ))
                        })?;
                        let delta = target_voff - end_voff;
                        let off = i16::try_from(delta)
                            .map_err(|_| Avm1Error::BranchOffsetOverflow(delta))?;
                        encode_action(&Action::If(off), &mut body)?;
                        emit_cursor = end_voff;
                    }
                }
            }
            encoded_bodies.push((*sid, body));
        }
        converged = true;
        break;
    }

    if !converged {
        return Err(Avm1Error::InvalidRelocationTarget(
            "multi-slot cluster relocation failed to converge within 64 passes".to_owned(),
        ));
    }

    // Write relocated slot bodies back into container (only marking modified slots dirty).
    {
        let tags = timeline_tags_mut(container, owner)?;
        for (sid, body) in encoded_bodies {
            if !seg_map.contains_key(&sid) {
                continue;
            }
            let slot = tags
                .iter_mut()
                .find(|t| t.slot_id == sid)
                .ok_or(Avm1Error::SwfSlotNotFound(sid))?;
            match &mut slot.payload {
                TagPayload::Parsed(typed) => match Arc::make_mut(typed) {
                    TypedTag::DoAction(slice) => {
                        *slice = PayloadSlice::from_owned(body);
                    }
                    TypedTag::DoInitAction(init) => {
                        if body.len() >= 2 {
                            init.actions = PayloadSlice::from_owned(body[2..].to_vec());
                        } else {
                            init.actions = PayloadSlice::from_owned(body);
                        }
                    }
                    _ => {
                        return Err(Avm1Error::InvalidRelocationTarget(format!(
                            "slot {} (code {}) cannot be directly replaced as raw action body",
                            sid, slot.code
                        )));
                    }
                },
                TagPayload::Opaque { owned, .. } => {
                    *owned = Some(Arc::from(body));
                }
            }
            slot.dirty = true;
        }
    }

    if !owner.is_stage() {
        container.mark_sprite_dirty(owner);
    }
    refresh_cluster_in_place(container, cluster)?;
    cluster.dirty = true;
    Ok(())
}

/// Helper: writes clean compiled [`Action`] slice into a cluster entry using [`write_entry_bytes_to_swf`].
pub fn write_entry_actions_to_swf(
    container: &mut SwfContainer,
    cluster: &mut TimelineCodeCluster,
    target: &As2Target,
    actions: &[Action],
    options: WritebackOptions,
) -> Result<(), Avm1Error> {
    let bytes = encode_actions(actions)?;
    write_entry_bytes_to_swf(container, cluster, target, bytes, options)
}

fn cluster_sym_len(item: &ClusterSymItem) -> usize {
    match item {
        ClusterSymItem::Label(_) => 0,
        ClusterSymItem::Action(a) => a.encoded_len(),
        ClusterSymItem::Jump(_) | ClusterSymItem::JumpIf(_) => 5,
    }
}

fn timeline_tags_mut(
    container: &mut SwfContainer,
    owner: CharacterId,
) -> Result<&mut Vec<TagSlot>, Avm1Error> {
    if owner.is_stage() {
        Ok(&mut container.tags)
    } else {
        container
            .sprite_mut(owner)
            .map(|sp| &mut sp.sub_tags)
            .ok_or_else(|| {
                Avm1Error::InvalidRelocationTarget(format!(
                    "DefineSprite({}) not found in container",
                    owner.0
                ))
            })
    }
}

fn apply_entry_bytes_to_slot(
    slot: &mut TagSlot,
    kind: &ClusterEntryKind,
    owned_slice: PayloadSlice,
    event_trigger: Option<&EventTrigger>,
) -> Result<(), Avm1Error> {
    let TagPayload::Parsed(ref mut typed) = slot.payload else {
        return Err(Avm1Error::InvalidRelocationTarget(format!(
            "slot {} is opaque and cannot host a typed script entry",
            slot.slot_id
        )));
    };
    match (Arc::make_mut(typed), kind) {
        (TypedTag::DoAction(slice), ClusterEntryKind::DoAction { .. }) => {
            *slice = owned_slice;
            Ok(())
        }
        (TypedTag::DoInitAction(init), ClusterEntryKind::DoInitAction { .. }) => {
            init.actions = owned_slice;
            Ok(())
        }
        (TypedTag::PlaceObject2(p), ClusterEntryKind::ClipAction { record_index, .. }) => {
            let ca = p.clip_actions.as_mut().ok_or_else(|| {
                Avm1Error::InvalidRelocationTarget("PlaceObject2 has no ClipActions".to_owned())
            })?;
            let rec = ca.records.get_mut(*record_index).ok_or_else(|| {
                Avm1Error::InvalidRelocationTarget(format!(
                    "ClipActionRecord index {record_index} out of bounds"
                ))
            })?;
            rec.action_bytes = owned_slice;
            if let Some(EventTrigger::ClipEvent(specs)) = event_trigger {
                let (flags, kc) = encode_clip_event_specs(specs);
                if flags != 0 {
                    rec.event_flags = (rec.event_flags & !clip_event::KNOWN_MASK) | flags;
                    rec.key_code = kc;
                }
            }
            ca.all_event_flags = ca.records.iter().fold(0u32, |acc, r| acc | r.event_flags);
            Ok(())
        }
        (
            TypedTag::PlaceObject3(p)
            | TypedTag::PlaceObject4(afdec_swf::tag::PlaceObject4Tag { base: p, .. }),
            ClusterEntryKind::ClipAction { record_index, .. },
        ) => {
            let ca = p.clip_actions.as_mut().ok_or_else(|| {
                Avm1Error::InvalidRelocationTarget("PlaceObject3 has no ClipActions".to_owned())
            })?;
            let rec = ca.records.get_mut(*record_index).ok_or_else(|| {
                Avm1Error::InvalidRelocationTarget(format!(
                    "ClipActionRecord index {record_index} out of bounds"
                ))
            })?;
            rec.action_bytes = owned_slice;
            if let Some(EventTrigger::ClipEvent(specs)) = event_trigger {
                let (flags, kc) = encode_clip_event_specs(specs);
                if flags != 0 {
                    rec.event_flags = (rec.event_flags & !clip_event::KNOWN_MASK) | flags;
                    rec.key_code = kc;
                }
            }
            ca.all_event_flags = ca.records.iter().fold(0u32, |acc, r| acc | r.event_flags);
            Ok(())
        }
        (TypedTag::DefineButton(b), ClusterEntryKind::ButtonAction { .. }) => {
            b.actions = owned_slice;
            Ok(())
        }
        (TypedTag::DefineButton2(b), ClusterEntryKind::ButtonAction { cond_index, .. }) => {
            let cond = b.actions.get_mut(*cond_index).ok_or_else(|| {
                Avm1Error::InvalidRelocationTarget(format!(
                    "ButtonCondAction index {cond_index} out of bounds"
                ))
            })?;
            cond.action_bytes = owned_slice;
            if let Some(EventTrigger::ButtonCond(specs)) = event_trigger {
                let bits = encode_button_cond_specs(specs);
                if bits != 0 {
                    cond.conditions = bits;
                }
            }
            Ok(())
        }
        _ => Err(Avm1Error::InvalidRelocationTarget(format!(
            "tag code {} does not match entry kind {:?}",
            slot.code, kind
        ))),
    }
}

fn encode_clip_event_specs(specs: &[EventSpec]) -> (u32, Option<u8>) {
    let mut flags = 0u32;
    let mut key_code = None;
    for sp in specs {
        match sp {
            EventSpec::Named(name) => {
                if let Some(mask) = clip_event::parse_flag_name(name) {
                    flags |= mask;
                }
            }
            EventSpec::KeyPress(kc) => {
                flags |= clip_event::KEY_PRESS;
                key_code = Some(*kc);
            }
        }
    }
    (flags, key_code)
}

fn encode_button_cond_specs(specs: &[EventSpec]) -> u16 {
    let mut cond = 0u16;
    for sp in specs {
        match sp {
            EventSpec::Named(name) => {
                if let Some(mask) = button_cond::parse_flag_name(name) {
                    cond |= mask;
                }
            }
            EventSpec::KeyPress(kc) => {
                cond = (cond & 0x01FF) | ((u16::from(*kc) & 0x7F) << 9);
            }
        }
    }
    cond
}

fn patch_branch_i16_in_slice(
    slice: &mut PayloadSlice,
    raw: &[u8],
    rel_op_offset: usize,
    new_off: i16,
) -> Result<(), Avm1Error> {
    let mut buf = slice.as_slice(raw).to_vec();
    patch_branch_i16_in_vec(&mut buf, rel_op_offset, new_off)?;
    *slice = PayloadSlice::from_owned(buf);
    Ok(())
}

fn patch_branch_i16_in_vec(
    buf: &mut [u8],
    rel_op_offset: usize,
    new_off: i16,
) -> Result<(), Avm1Error> {
    if rel_op_offset + 5 > buf.len()
        || !matches!(buf[rel_op_offset], 0x99 | 0x9D)
        || buf[rel_op_offset + 1..rel_op_offset + 3] != [0x02, 0x00]
    {
        return Err(Avm1Error::InvalidRelocationTarget(format!(
            "cross-tag branch relocation offset {rel_op_offset} does not point to 5-byte Jump/If"
        )));
    }
    buf[rel_op_offset + 3..rel_op_offset + 5].copy_from_slice(&new_off.to_le_bytes());
    Ok(())
}

fn patch_branch_i16_in_slot(
    slot: &mut TagSlot,
    raw: &[u8],
    sub_entry_idx: Option<usize>,
    rel_op_offset: usize,
    new_off: i16,
) -> Result<(), Avm1Error> {
    match &mut slot.payload {
        TagPayload::Opaque { span, owned, .. } => {
            let mut buf = owned
                .as_deref()
                .unwrap_or_else(|| span.slice(raw))
                .to_vec();
            patch_branch_i16_in_vec(&mut buf, rel_op_offset, new_off)?;
            *owned = Some(Arc::from(buf));
            Ok(())
        }
        TagPayload::Parsed(typed) => match Arc::make_mut(typed) {
            TypedTag::DoAction(slice) => {
                patch_branch_i16_in_slice(slice, raw, rel_op_offset, new_off)
            }
            TypedTag::DoInitAction(init) => {
                let adj = rel_op_offset.checked_sub(2).ok_or_else(|| {
                    Avm1Error::InvalidRelocationTarget(
                        "DoInitAction branch offset precedes 2-byte sprite_id".to_owned(),
                    )
                })?;
                patch_branch_i16_in_slice(&mut init.actions, raw, adj, new_off)
            }
            TypedTag::PlaceObject2(p) => {
                let idx = sub_entry_idx.unwrap_or(0);
                let rec = p
                    .clip_actions
                    .as_mut()
                    .and_then(|ca| ca.records.get_mut(idx))
                    .ok_or_else(|| {
                        Avm1Error::InvalidRelocationTarget(
                            "PlaceObject2 ClipActionRecord missing during relocation".to_owned(),
                        )
                    })?;
                patch_branch_i16_in_slice(&mut rec.action_bytes, raw, rel_op_offset, new_off)
            }
            TypedTag::PlaceObject3(p)
            | TypedTag::PlaceObject4(afdec_swf::tag::PlaceObject4Tag { base: p, .. }) => {
                let idx = sub_entry_idx.unwrap_or(0);
                let rec = p
                    .clip_actions
                    .as_mut()
                    .and_then(|ca| ca.records.get_mut(idx))
                    .ok_or_else(|| {
                        Avm1Error::InvalidRelocationTarget(
                            "PlaceObject3 ClipActionRecord missing during relocation".to_owned(),
                        )
                    })?;
                patch_branch_i16_in_slice(&mut rec.action_bytes, raw, rel_op_offset, new_off)
            }
            TypedTag::DefineButton(b) => {
                patch_branch_i16_in_slice(&mut b.actions, raw, rel_op_offset, new_off)
            }
            TypedTag::DefineButton2(b) => {
                let idx = sub_entry_idx.unwrap_or(0);
                let cond = b.actions.get_mut(idx).ok_or_else(|| {
                    Avm1Error::InvalidRelocationTarget(
                        "DefineButton2 CondAction missing during relocation".to_owned(),
                    )
                })?;
                patch_branch_i16_in_slice(&mut cond.action_bytes, raw, rel_op_offset, new_off)
            }
            _ => Err(Avm1Error::InvalidRelocationTarget(format!(
                "slot {} (code {}) cannot contain AVM1 branch instructions",
                slot.slot_id, slot.code
            ))),
        },
    }
}

/// Rebuilds `cluster`'s virtual offsets, `entries`, `cfg`, and `protection` in-place from the
/// current `SwfContainer` state over `cluster.member_slots`.
fn refresh_cluster_in_place(
    container: &SwfContainer,
    cluster: &mut TimelineCodeCluster,
) -> Result<(), Avm1Error> {
    let tags = timeline_tags_ref(container, cluster.timeline_owner);
    if tags.is_empty() || cluster.member_slots.is_empty() {
        return Ok(());
    }
    let view = TimelineVirtualView::from_timeline(container, cluster.timeline_owner, tags)?;
    let member_set: FxHashSet<TagSlotId> = cluster.member_slots.iter().copied().collect();

    let mut matched_indices: Vec<usize> = Vec::new();
    for (ti, ts) in view.tag_spans.iter().enumerate() {
        if member_set.contains(&ts.slot_id) {
            matched_indices.push(ti);
        }
    }
    let (Some(&min_idx), Some(&max_idx)) = (matched_indices.first(), matched_indices.last()) else {
        return Ok(());
    };

    cluster.base_offset = view.tag_spans[min_idx].header_span.start;
    cluster.total_len = view.tag_spans[max_idx]
        .body_span
        .end
        .saturating_sub(cluster.base_offset);

    let mut entries = Vec::new();
    let mut instructions = BTreeMap::new();
    let mut instr_slots = FxHashMap::default();
    let mut nested_regions = Vec::new();
    let mut seen_region_hdrs = FxHashSet::default();
    let mut folded_edges: FxHashMap<u32, smallvec::SmallVec<[u32; 2]>> = FxHashMap::default();
    let mut folded_ifs = FxHashMap::default();
    let mut invalid_targets = FxHashMap::default();
    let mut deflattened_entries = FxHashMap::default();
    let mut protection = ProtectionSignals::default();
    let mut touched_slots = BTreeSet::new();

    for &ti in &matched_indices {
        let ts = &view.tag_spans[ti];
        for entry in &ts.entries {
            let res = explore_entry_in_timeline(&view, ti, entry);
            let entry_off = entry.entry_offset;
            entries.push(entry.clone());
            touched_slots.extend(res.touched_tag_indices);
            instructions.extend(res.instructions);
            instr_slots.extend(res.instr_slots);
            for reg in res.nested_regions {
                if seen_region_hdrs.insert(reg.header_offset) {
                    nested_regions.push(reg);
                }
            }
            for (k, v) in res.edges {
                let dst = folded_edges.entry(k).or_default();
                for tgt in v {
                    if !dst.contains(&tgt) {
                        dst.push(tgt);
                    }
                }
            }
            folded_ifs.extend(res.folded_ifs);
            invalid_targets.extend(res.invalid_targets);
            if let Some(df) = res.deflattened {
                deflattened_entries.insert(entry_off, df);
            }
            protection.has_cross_tag_jumps |= res.protection.has_cross_tag_jumps;
            protection.has_tag253 |= res.protection.has_tag253;
            protection.has_opaque_predicates |= res.protection.has_opaque_predicates;
            protection.has_control_flow_flattening |= res.protection.has_control_flow_flattening;
            protection.folded_branch_count = protection
                .folded_branch_count
                .saturating_add(res.protection.folded_branch_count);
        }
    }

    let mut code_spans: Vec<(TagSlotId, ByteSpan, bool)> = Vec::new();
    for e in &entries {
        code_spans.push((e.owning_slot, e.declared_span, false));
    }
    for &ti in &touched_slots {
        let ts = &view.tag_spans[ti];
        if ts.is_opaque_code_container {
            code_spans.push((ts.slot_id, ts.body_span, ts.code == 253));
        }
    }

    let cfg = finalize_cluster_cfg(
        view.swf_version,
        &entries,
        &code_spans,
        instructions,
        instr_slots,
        nested_regions,
        folded_edges,
        folded_ifs,
        invalid_targets,
        deflattened_entries,
        protection,
    );
    cluster.protection = cfg.protection;
    cluster.entries = entries;
    cluster.cfg = Some(Arc::new(cfg));
    Ok(())
}
