//! SWF structural and topological invariant verifier (`docs/spec/01` §5.1).

use crate::container::{ClusterConstraint, SwfContainer};
use crate::tag::{tag_code, TagPayload, TagSlot, TypedTag};
use afdec_core::{AfdecUri, CharacterId, ClusterId, Diagnostic, VerifyReport};
use rustc_hash::{FxHashMap, FxHashSet};
use std::time::Instant;

/// Verifies all five SWF Layer 0 structural invariants on `container`:
/// 1. `FileAttributes(69)` must occupy root slot index `0` if present;
/// 2. Global `CharacterId` uniqueness (`1..=65535`) and strict Define-Before-Use (`SymbolClass(0)` allowed);
/// 3. `TimelineCodeCluster` contiguous indivisibility;
/// 4. Root and `DefineSprite` `ShowFrame(1)` count alignment (allowing Flash IDE's empty 1-frame sprite);
/// 5. Terminal `End(0)` terminator with no premature `End(0)` tags.
pub fn verify_container(container: &SwfContainer, movie_alias: &str) -> VerifyReport {
    let started = Instant::now();
    let stage_uri = AfdecUri::stage(movie_alias);
    let mut diagnostics = Vec::new();
    let mut checked_units: u32 = 1;

    // Invariant 1: FileAttributes(69) at root slot 0
    for (idx, slot) in container.tags.iter().enumerate() {
        if slot.code == tag_code::FILE_ATTRIBUTES && idx != 0 {
            diagnostics.push(
                Diagnostic::error(
                    "SWF_FILE_ATTRIBUTES_NOT_FIRST",
                    stage_uri.clone(),
                    format!("FileAttributes(69) found at root tag index {idx}; must be at index 0"),
                )
                .with_fix_hint("Move FileAttributes(69) to slot index 0 before all other tags."),
            );
        }
    }

    // Invariant 2: Global CharacterId uniqueness and Define-Before-Use
    let mut defined: FxHashMap<CharacterId, usize> = FxHashMap::default();
    for (idx, slot) in container.tags.iter().enumerate() {
        let slot_uri = slot
            .defined_id()
            .map(|id| AfdecUri::symbol_id(movie_alias, id))
            .unwrap_or_else(|| stage_uri.clone());

        // Check referenced IDs BEFORE inserting this tag's defined IDs (prevents self-reference cycles).
        for ref_id in slot.referenced_ids() {
            if !defined.contains_key(&ref_id) {
                diagnostics.push(
                    Diagnostic::error(
                        "SWF_USE_BEFORE_DEFINE",
                        slot_uri.clone(),
                        format!(
                            "tag {} at root slot {idx} references CharacterId({}) before its definition",
                            slot.code, ref_id.0
                        ),
                    )
                    .with_fix_hint(format!(
                        "Ensure Define*/ImportAssets* for CharacterId({}) appears before slot {idx}.",
                        ref_id.0
                    )),
                );
            }
        }

        // Check DefineShape / DefineMorphShape bitmap fill references:
        // - Hard Error on dirty/newly authored shapes;
        // - Warning on untouched pre-existing shapes (wild commercial SWFs occasionally retain stale unused fill entries).
        for &bitmap_id in slot.shape_bitmap_refs() {
            if !defined.contains_key(&bitmap_id) {
                if slot.dirty || slot.origin.is_none() {
                    diagnostics.push(
                        Diagnostic::error(
                            "SWF_USE_BEFORE_DEFINE",
                            slot_uri.clone(),
                            format!(
                                "mutated/new shape tag {} at root slot {idx} references bitmap CharacterId({}) before its definition",
                                slot.code, bitmap_id.0
                            ),
                        )
                        .with_fix_hint(format!(
                            "Define bitmap CharacterId({}) before shape slot {idx}.",
                            bitmap_id.0
                        )),
                    );
                } else {
                    diagnostics.push(Diagnostic::warning(
                        "SWF_STALE_SHAPE_BITMAP_REF",
                        slot_uri.clone(),
                        format!(
                            "untouched shape tag {} at root slot {idx} contains stale fill bitmap reference CharacterId({})",
                            slot.code, bitmap_id.0
                        ),
                    ));
                }
            }
        }

        // Register defined IDs
        for def_id in slot.defined_ids() {
            if def_id.is_stage() {
                diagnostics.push(Diagnostic::error(
                    "SWF_INVALID_CHARACTER_ID_ZERO",
                    stage_uri.clone(),
                    format!("tag {} at root slot {idx} illegally defines reserved CharacterId(0)", slot.code),
                ));
            } else if let Some(prev_idx) = defined.insert(def_id, idx) {
                diagnostics.push(
                    Diagnostic::error(
                        "SWF_DUPLICATE_CHARACTER_ID",
                        AfdecUri::symbol_id(movie_alias, def_id),
                        format!(
                            "duplicate definition of CharacterId({}) at root slot {idx} (previously defined at slot {prev_idx})",
                            def_id.0
                        ),
                    )
                    .with_fix_hint("Allocate a fresh CharacterId via CharacterIdAllocator."),
                );
            }
        }

        // Recursive DefineSprite checks (Invariant 2 nested-def prohibition, Invariant 3, 4, 5)
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::DefineSprite(ref sprite) = **typed {
                verify_sprite_timeline(
                    sprite,
                    movie_alias,
                    &container.cluster_constraints,
                    &mut checked_units,
                    &mut diagnostics,
                );
            }
        }
    }

    // Invariant 3: Root TimelineCodeCluster indivisibility
    verify_clusters(
        &container.tags,
        CharacterId::STAGE,
        &container.cluster_constraints,
        &stage_uri,
        &mut diagnostics,
    );

    // Invariant 4: Root ShowFrame count alignment
    let root_show_frames = container
        .tags
        .iter()
        .filter(|t| t.code == tag_code::SHOW_FRAME)
        .count();
    if root_show_frames != usize::from(container.header.frame_count) {
        diagnostics.push(
            Diagnostic::error(
                "SWF_FRAME_COUNT_MISMATCH",
                stage_uri.clone(),
                format!(
                    "SWF header declares frame_count={} but root stream contains {} ShowFrame(1) tags",
                    container.header.frame_count, root_show_frames
                ),
            )
            .with_fix_hint("Update SwfHeader.frame_count to match the root ShowFrame(1) count."),
        );
    }

    // Invariant 5: Root End(0) terminator
    verify_end_terminator(&container.tags, &stage_uri, &mut diagnostics);

    let duration_ms = started.elapsed().as_millis() as u64;
    VerifyReport::from_diagnostics(checked_units, duration_ms, diagnostics)
}

fn verify_sprite_timeline(
    sprite: &crate::tag::DefineSpriteTag,
    movie_alias: &str,
    constraints: &[ClusterConstraint],
    checked_units: &mut u32,
    diagnostics: &mut Vec<Diagnostic>,
) {
    *checked_units = checked_units.saturating_add(1);
    let sprite_uri = AfdecUri::symbol_id(movie_alias, sprite.id);

    for (sub_idx, sub) in sprite.sub_tags.iter().enumerate() {
        if !sub.defined_ids().is_empty() {
            diagnostics.push(Diagnostic::error(
                "SWF_ILLEGAL_TAG_IN_SPRITE",
                sprite_uri.clone(),
                format!(
                    "DefineSprite({}) sub-tag {sub_idx} (code {}) illegally defines a CharacterId inside a sprite timeline",
                    sprite.id.0, sub.code
                ),
            ));
        }
        if let TagPayload::Parsed(ref inner_typed) = sub.payload {
            if let TypedTag::DefineSprite(ref inner_sprite) = **inner_typed {
                verify_sprite_timeline(
                    inner_sprite,
                    movie_alias,
                    constraints,
                    checked_units,
                    diagnostics,
                );
            }
        }
    }

    verify_end_terminator(&sprite.sub_tags, &sprite_uri, diagnostics);

    let show_frames = sprite
        .sub_tags
        .iter()
        .filter(|t| t.code == tag_code::SHOW_FRAME)
        .count();
    let is_canonical_empty_sprite = sprite.frame_count == 1
        && show_frames == 0
        && sprite.sub_tags.len() == 1
        && sprite.sub_tags[0].code == tag_code::END;
    if show_frames != usize::from(sprite.frame_count) && !is_canonical_empty_sprite {
        diagnostics.push(
            Diagnostic::error(
                "SWF_SPRITE_FRAME_COUNT_MISMATCH",
                sprite_uri.clone(),
                format!(
                    "DefineSprite({}) declares frame_count={} but contains {} ShowFrame(1) tags",
                    sprite.id.0, sprite.frame_count, show_frames
                ),
            )
            .with_fix_hint("Align DefineSprite.frame_count with the exact count of ShowFrame(1) sub-tags."),
        );
    }

    verify_clusters(
        &sprite.sub_tags,
        sprite.id,
        constraints,
        &sprite_uri,
        diagnostics,
    );
}

fn verify_end_terminator(tags: &[TagSlot], uri: &AfdecUri, diagnostics: &mut Vec<Diagnostic>) {
    if tags.last().map(|t| t.code) != Some(tag_code::END) {
        diagnostics.push(
            Diagnostic::error(
                "SWF_MISSING_END_TAG",
                uri.clone(),
                "tag stream does not terminate with End(0)",
            )
            .with_fix_hint("Append an End(0) tag slot at the end of the tag stream."),
        );
    }
    if tags.len() > 1 {
        for (idx, slot) in tags[..tags.len() - 1].iter().enumerate() {
            if slot.code == tag_code::END {
                diagnostics.push(
                    Diagnostic::error(
                        "SWF_PREMATURE_END_TAG",
                        uri.clone(),
                        format!("unexpected End(0) tag at non-terminal slot index {idx}"),
                    )
                    .with_fix_hint("Remove tags after End(0) or remove premature End(0) slots."),
                );
            }
        }
    }
}

fn verify_clusters(
    tags: &[TagSlot],
    owner: CharacterId,
    constraints: &[ClusterConstraint],
    uri: &AfdecUri,
    diagnostics: &mut Vec<Diagnostic>,
) {
    // 1. Verify inline slot.cluster_id contiguity (no cluster may be interrupted and resumed).
    let mut closed_clusters: FxHashSet<ClusterId> = FxHashSet::default();
    let mut active_cluster: Option<ClusterId> = None;

    for (idx, slot) in tags.iter().enumerate() {
        if slot.cluster_id != active_cluster {
            if let Some(prev) = active_cluster {
                closed_clusters.insert(prev);
            }
            if let Some(curr) = slot.cluster_id {
                if closed_clusters.contains(&curr) {
                    diagnostics.push(
                        Diagnostic::error(
                            "SWF_CODE_CLUSTER_SPLIT",
                            uri.clone(),
                            format!(
                                "TimelineCodeCluster({}) is split across non-contiguous tag slots (resumed at index {idx})",
                                curr.0
                            ),
                        )
                        .with_fix_hint(
                            "Insert new Define* tags strictly before or after the entire TimelineCodeCluster.",
                        ),
                    );
                }
            }
            active_cluster = slot.cluster_id;
        }
    }

    // 2. Verify explicit registered ClusterConstraints appear contiguously in exact slot order
    //    and match the exact set of slots carrying Some(constraint.cluster_id) in O(T + C).
    let mut slot_pos: FxHashMap<afdec_core::TagSlotId, usize> =
        FxHashMap::with_capacity_and_hasher(tags.len(), Default::default());
    let mut cluster_counts: FxHashMap<ClusterId, usize> = FxHashMap::default();
    for (idx, slot) in tags.iter().enumerate() {
        slot_pos.entry(slot.slot_id).or_insert(idx);
        if let Some(cid) = slot.cluster_id {
            *cluster_counts.entry(cid).or_insert(0) += 1;
        }
    }

    for constraint in constraints.iter().filter(|c| c.timeline_owner == owner) {
        if constraint.expected_slots.is_empty() {
            continue;
        }
        let first_id = constraint.expected_slots[0];
        let start_pos = slot_pos.get(&first_id).copied();
        let tagged_count = cluster_counts
            .get(&constraint.cluster_id)
            .copied()
            .unwrap_or(0);
        let intact = match start_pos {
            Some(start) if start + constraint.expected_slots.len() <= tags.len() => {
                tagged_count == constraint.expected_slots.len()
                    && constraint
                        .expected_slots
                        .iter()
                        .enumerate()
                        .all(|(offset, expected_sid)| {
                            let slot = &tags[start + offset];
                            slot.slot_id == *expected_sid
                                && slot.cluster_id == Some(constraint.cluster_id)
                        })
            }
            _ => false,
        };
        if !intact {
            diagnostics.push(
                Diagnostic::error(
                    "SWF_CODE_CLUSTER_SPLIT",
                    uri.clone(),
                    format!(
                        "registered TimelineCodeCluster({}) member slots {:?} are no longer contiguous in exact order",
                        constraint.cluster_id.0, constraint.expected_slots
                    ),
                )
                .with_fix_hint(
                    "Keep all member slots of an AVM1 TimelineCodeCluster strictly adjacent and in original order.",
                ),
            );
        }
    }
}
