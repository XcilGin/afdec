//! Top-level `SwfContainer` holding the immutable `RawSwfBuffer`, `SwfHeader`, `TagSlot` stream,
//! `TimelineCodeCluster` constraints, and `CharacterIdAllocator`.

use crate::allocator::CharacterIdAllocator;
use crate::bitstream::BitReader;
use crate::buffer::{PayloadSlice, RawSwfBuffer};
use crate::codepage::{detect_container_codepage, SwfCodepage};
use crate::compression::decompress_swf_container;
use crate::error::SwfError;
use crate::header::SwfHeader;
use crate::tag::decode::parse_tag_stream;
use crate::tag::{tag_code, TagPayload, TagSlot, TypedTag};
use afdec_core::{ByteSpan, CharacterId, ClusterId, TagSlotId};
use rustc_hash::FxHashSet;

/// Contiguity constraint registered by Layer 2 (`afdec-avm1`) for a cross-tag `TimelineCodeCluster`.
///
/// The topological inserter and structural verifier guarantee that `expected_slots` remain strictly
/// adjacent in exact order within `timeline_owner` (`CharacterId::STAGE` or a `DefineSprite` ID).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterConstraint {
    pub cluster_id: ClusterId,
    pub timeline_owner: CharacterId,
    pub expected_slots: Vec<TagSlotId>,
}

/// Lossless, span-preserving SWF container (`Send + Sync`, zero internal mutable locks).
#[derive(Debug, Clone)]
pub struct SwfContainer {
    pub header: SwfHeader,
    pub raw: RawSwfBuffer,
    pub tags: Vec<TagSlot>,
    pub cluster_constraints: Vec<ClusterConstraint>,
    /// Optional non-standard bytes after root `End(0)` preserved when `preserve_trailing_bytes == true`.
    pub trailing_bytes: Option<PayloadSlice>,
    pub allocator: CharacterIdAllocator,
}

impl SwfContainer {
    /// Parses a raw `.swf` byte slice (`FWS` / `CWS` / `ZWS`) into a lossless [`SwfContainer`].
    pub fn parse(raw_file: &[u8]) -> Result<Self, SwfError> {
        let (compression, version, declared_len, body_bytes) = decompress_swf_container(raw_file)?;
        let raw = RawSwfBuffer::new(body_bytes);

        let mut reader = BitReader::new(raw.as_slice(), 0);
        let rect_start = reader.pos() as u32;
        let frame_size = reader.read_rect()?;
        let rect_end = reader.pos() as u32;
        let frame_rate_fixed8 = reader.read_u16()?;
        let frame_count = reader.read_u16()?;
        let tags_start = reader.pos();

        let header = SwfHeader {
            compression,
            version,
            frame_size,
            raw_frame_size_span: Some(ByteSpan::new(rect_start, rect_end)),
            frame_rate_fixed8,
            frame_count,
            dirty: false,
        };

        let declared_body_end = (declared_len.saturating_sub(8) as usize).min(raw.len());
        if declared_body_end < tags_start {
            return Err(SwfError::ContainerCorrupt {
                byte_offset: tags_start as u32,
                detail: format!(
                    "declared SWF file length {declared_len} is smaller than header size {}",
                    tags_start + 8
                ),
            });
        }
        let parsed = parse_tag_stream(raw.as_slice(), tags_start, declared_body_end, version)?;
        let trailing_bytes = match parsed.trailing_bytes {
            Some(PayloadSlice::Span(sp)) => Some(PayloadSlice::from_span(ByteSpan::new(
                sp.start,
                raw.len() as u32,
            ))),
            Some(owned) => Some(owned),
            None if declared_body_end < raw.len() => Some(PayloadSlice::from_span(ByteSpan::new(
                declared_body_end as u32,
                raw.len() as u32,
            ))),
            None => None,
        };
        let mut allocator = CharacterIdAllocator::new();
        for slot in &parsed.tags {
            for id in slot.defined_ids() {
                allocator.mark_used(id);
            }
        }

        Ok(Self {
            header,
            raw,
            tags: parsed.tags,
            cluster_constraints: Vec::new(),
            trailing_bytes,
            allocator,
        })
    }

    /// Rebuilds [`CharacterIdAllocator`] from the current root `tags` vector.
    pub fn rebuild_allocator(&mut self) {
        let mut allocator = CharacterIdAllocator::new();
        for slot in &self.tags {
            for id in slot.defined_ids() {
                allocator.mark_used(id);
            }
        }
        self.allocator = allocator;
    }

    /// Allocates the next available `TagSlotId` on the root timeline.
    pub fn next_root_slot_id(&self) -> TagSlotId {
        let max = self.tags.iter().map(|t| t.slot_id.0).max().unwrap_or(0);
        TagSlotId(max.saturating_add(1))
    }

    /// Registers an indivisible `TimelineCodeCluster` spanning the contiguous root slots `slot_ids`
    /// and tags each participating `TagSlot` with `Some(cluster_id)`.
    pub fn register_root_cluster(
        &mut self,
        cluster_id: ClusterId,
        slot_ids: Vec<TagSlotId>,
    ) -> Result<(), SwfError> {
        self.register_timeline_cluster(cluster_id, CharacterId::STAGE, slot_ids)
    }

    /// Registers an indivisible `TimelineCodeCluster` spanning the contiguous slots `slot_ids`
    /// on either the root timeline (`CharacterId::STAGE`) or a `DefineSprite` timeline.
    pub fn register_timeline_cluster(
        &mut self,
        cluster_id: ClusterId,
        timeline_owner: CharacterId,
        slot_ids: Vec<TagSlotId>,
    ) -> Result<(), SwfError> {
        if slot_ids.is_empty() {
            return Err(SwfError::TopologyViolation(
                "cannot register empty TimelineCodeCluster".to_owned(),
            ));
        }

        let slot_set: FxHashSet<TagSlotId> = slot_ids.iter().copied().collect();
        let superseded_ids: FxHashSet<ClusterId> = self
            .cluster_constraints
            .iter()
            .filter(|c| {
                c.cluster_id == cluster_id
                    || (c.timeline_owner == timeline_owner
                        && c.expected_slots.iter().any(|s| slot_set.contains(s)))
            })
            .map(|c| c.cluster_id)
            .collect();

        let mut clear_set = superseded_ids.clone();
        clear_set.insert(cluster_id);

        if timeline_owner.is_stage() {
            let existing: FxHashSet<TagSlotId> = self.tags.iter().map(|t| t.slot_id).collect();
            for sid in &slot_ids {
                if !existing.contains(sid) {
                    return Err(SwfError::TopologyViolation(format!(
                        "root slot {sid} not found while registering cluster {cluster_id}"
                    )));
                }
            }
            clear_clusters_in_tags(&mut self.tags, &clear_set);
            for slot in &mut self.tags {
                if slot_set.contains(&slot.slot_id) {
                    slot.cluster_id = Some(cluster_id);
                }
            }
        } else {
            {
                let sprite = self.sprite(timeline_owner).ok_or_else(|| {
                    SwfError::TopologyViolation(format!(
                        "DefineSprite({}) not found while registering cluster {cluster_id}",
                        timeline_owner.0
                    ))
                })?;
                let existing: FxHashSet<TagSlotId> =
                    sprite.sub_tags.iter().map(|t| t.slot_id).collect();
                for sid in &slot_ids {
                    if !existing.contains(sid) {
                        return Err(SwfError::TopologyViolation(format!(
                            "sprite {} slot {sid} not found while registering cluster {cluster_id}",
                            timeline_owner.0
                        )));
                    }
                }
            }
            clear_clusters_in_tags(&mut self.tags, &clear_set);
            if let Some(sprite) = self.sprite_mut(timeline_owner) {
                for slot in &mut sprite.sub_tags {
                    if slot_set.contains(&slot.slot_id) {
                        slot.cluster_id = Some(cluster_id);
                    }
                }
            }
        }

        self.cluster_constraints
            .retain(|c| !clear_set.contains(&c.cluster_id));
        self.cluster_constraints.push(ClusterConstraint {
            cluster_id,
            timeline_owner,
            expected_slots: slot_ids,
        });
        Ok(())
    }

    /// Unregisters a `TimelineCodeCluster`, clearing `cluster_id` on all participating root or
    /// sprite slots and removing its `ClusterConstraint`.
    pub fn unregister_cluster(&mut self, cluster_id: ClusterId) {
        let mut set = FxHashSet::default();
        set.insert(cluster_id);
        clear_clusters_in_tags(&mut self.tags, &set);
        self.cluster_constraints
            .retain(|c| c.cluster_id != cluster_id);
    }

    /// Detects the legacy fallback codepage (`Gbk`, `Big5`, `ShiftJis`, `Windows1252`, or `Utf8`)
    /// from font language codes and raw string payloads across this container.
    pub fn detect_legacy_codepage(&self) -> SwfCodepage {
        let mut lang_codes = Vec::new();
        let mut shift_jis = false;
        let mut samples: Vec<&[u8]> = Vec::new();
        collect_codepage_samples(&self.tags, &mut lang_codes, &mut shift_jis, &mut samples);
        detect_container_codepage(self.header.version, &lang_codes, shift_jis, samples)
    }

    /// Inserts a root tag near `preferred_index` without splitting any `TimelineCodeCluster`,
    /// without displacing `FileAttributes(69)` from slot 0, and before the terminal `End(0)` tag.
    pub fn insert_tag_respecting_clusters(&mut self, mut preferred_index: usize, tag: TagSlot) {
        let end_idx = if self.tags.last().map(|t| t.code) == Some(tag_code::END) {
            self.tags.len() - 1
        } else {
            self.tags.len()
        };
        preferred_index = preferred_index.min(end_idx);

        // Never insert before FileAttributes(69) at slot 0.
        if preferred_index == 0
            && self.tags.first().map(|t| t.code) == Some(tag_code::FILE_ATTRIBUTES)
            && tag.code != tag_code::FILE_ATTRIBUTES
        {
            preferred_index = 1.min(end_idx);
        }

        // If preferred_index falls strictly inside a contiguous TimelineCodeCluster,
        // retreat to the first slot of that cluster so the cluster stays indivisible.
        if preferred_index > 0 && preferred_index < self.tags.len() {
            if let (Some(prev_c), Some(curr_c)) = (
                self.tags[preferred_index - 1].cluster_id,
                self.tags[preferred_index].cluster_id,
            ) {
                if prev_c == curr_c {
                    while preferred_index > 0
                        && self.tags[preferred_index - 1].cluster_id == Some(curr_c)
                    {
                        preferred_index -= 1;
                    }
                    if preferred_index == 0
                        && self.tags.first().map(|t| t.code) == Some(tag_code::FILE_ATTRIBUTES)
                        && tag.code != tag_code::FILE_ATTRIBUTES
                    {
                        if self.tags[0].cluster_id == Some(curr_c) {
                            while preferred_index < end_idx
                                && self.tags[preferred_index].cluster_id == Some(curr_c)
                            {
                                preferred_index += 1;
                            }
                        } else {
                            preferred_index = 1.min(end_idx);
                        }
                    }
                }
            }
        }

        for id in tag.defined_ids() {
            self.allocator.mark_used(id);
        }
        self.tags.insert(preferred_index, tag);
    }

    /// Returns a shared reference to the `DefineSpriteTag` with `id`, if present.
    pub fn sprite(&self, id: CharacterId) -> Option<&crate::tag::DefineSpriteTag> {
        for slot in &self.tags {
            if let TagPayload::Parsed(ref typed) = slot.payload {
                if let TypedTag::DefineSprite(ref sp) = **typed {
                    if sp.id == id {
                        return Some(sp);
                    }
                }
            }
        }
        None
    }

    /// Returns a mutable reference to the `DefineSpriteTag` with `id`, if present.
    pub fn sprite_mut(&mut self, id: CharacterId) -> Option<&mut crate::tag::DefineSpriteTag> {
        for slot in &mut self.tags {
            if let TagPayload::Parsed(ref mut typed) = slot.payload {
                if matches!(&**typed, TypedTag::DefineSprite(sp) if sp.id == id) {
                    if let TypedTag::DefineSprite(ref mut sp) = *std::sync::Arc::make_mut(typed) {
                        return Some(sp);
                    }
                }
            }
        }
        None
    }

    /// Explicitly marks both `DefineSpriteTag.sub_tags_dirty` AND its enclosing root `TagSlot.dirty`
    /// as `true` so outer container dirty flags and `emit_swf` stay 100% synchronized.
    pub fn mark_sprite_dirty(&mut self, id: CharacterId) -> bool {
        for slot in &mut self.tags {
            if let TagPayload::Parsed(ref mut typed) = slot.payload {
                if matches!(&**typed, TypedTag::DefineSprite(sp) if sp.id == id) {
                    if let TypedTag::DefineSprite(ref mut sp) = *std::sync::Arc::make_mut(typed) {
                        sp.sub_tags_dirty = true;
                        slot.dirty = true;
                        return true;
                    }
                }
            }
        }
        false
    }
}

fn sprite_contains_any_cluster(tags: &[TagSlot], cluster_ids: &FxHashSet<ClusterId>) -> bool {
    for slot in tags {
        if slot.cluster_id.is_some_and(|cid| cluster_ids.contains(&cid)) {
            return true;
        }
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::DefineSprite(ref sprite) = **typed {
                if sprite_contains_any_cluster(&sprite.sub_tags, cluster_ids) {
                    return true;
                }
            }
        }
    }
    false
}

fn clear_clusters_in_tags(tags: &mut [TagSlot], cluster_ids: &FxHashSet<ClusterId>) {
    for slot in tags {
        if slot.cluster_id.is_some_and(|cid| cluster_ids.contains(&cid)) {
            slot.cluster_id = None;
        }
        if let TagPayload::Parsed(ref mut typed) = slot.payload {
            let needs_clear = matches!(
                &**typed,
                TypedTag::DefineSprite(sprite) if sprite_contains_any_cluster(&sprite.sub_tags, cluster_ids)
            );
            if needs_clear {
                if let TypedTag::DefineSprite(ref mut sprite) = *std::sync::Arc::make_mut(typed) {
                    clear_clusters_in_tags(&mut sprite.sub_tags, cluster_ids);
                }
            }
        }
    }
}

fn collect_codepage_samples<'a>(
    tags: &'a [TagSlot],
    lang_codes: &mut Vec<u8>,
    shift_jis: &mut bool,
    samples: &mut Vec<&'a [u8]>,
) {
    for slot in tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            match &**typed {
                TypedTag::DefineFont2(f) => {
                    if f.language_code != 0 {
                        lang_codes.push(f.language_code);
                    }
                    if (f.flags & 0x40) != 0 {
                        *shift_jis = true;
                    }
                    samples.push(&f.font_name_bytes);
                }
                TypedTag::DefineFontInfo(f) => {
                    if let Some(lc) = f.language_code {
                        if lc != 0 {
                            lang_codes.push(lc);
                        }
                    }
                    if (f.flags & 0x10) != 0 {
                        *shift_jis = true;
                    }
                    samples.push(&f.font_name_bytes);
                }
                TypedTag::DefineFontName(f) => {
                    samples.push(f.font_name.raw_bytes());
                }
                TypedTag::FrameLabel(fl) => {
                    samples.push(fl.name.raw_bytes());
                }
                TypedTag::DefineEditText(et) => {
                    if let Some(ref t) = et.initial_text {
                        samples.push(t.raw_bytes());
                    }
                    samples.push(et.variable_name.raw_bytes());
                }
                TypedTag::ExportAssets(e) => {
                    for item in &e.exports {
                        samples.push(item.name.raw_bytes());
                    }
                }
                TypedTag::PlaceObject2(p) => {
                    if let Some(ref n) = p.name {
                        samples.push(n.raw_bytes());
                    }
                }
                TypedTag::PlaceObject3(p) => {
                    if let Some(ref n) = p.name {
                        samples.push(n.raw_bytes());
                    }
                }
                TypedTag::PlaceObject4(p) => {
                    if let Some(ref n) = p.base.name {
                        samples.push(n.raw_bytes());
                    }
                }
                TypedTag::DefineSceneAndFrameLabelData(sc) => {
                    for s in &sc.scenes {
                        samples.push(s.name.raw_bytes());
                    }
                    for l in &sc.frame_labels {
                        samples.push(l.label.raw_bytes());
                    }
                }
                TypedTag::DefineSprite(sp) => {
                    collect_codepage_samples(&sp.sub_tags, lang_codes, shift_jis, samples);
                }
                _ => {}
            }
        }
    }
}
