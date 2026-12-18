//! Single-SWF semantic snapshot (`MovieSnapshot`), symbol indexing, fast deterministic `blake3`
//! entity fingerprinting, URI resolution, and static `ProtectionSignal` detection.

use crate::abc_hash;
use crate::diff::{EntityFingerprint, EntityFingerprintKind};
use crate::error::GraphError;
use crate::overview::{MovieOverview, ProtectionSignal};
use crate::symbol::{compute_symbol_content_hash, SymbolKind};
use crate::timeline::{TimelineLifter, TimelineModel};
use crate::xref::extract_var_leaf;
use afdec_avm1::cluster::{extract_clusters_from_swf, TimelineCodeCluster};
use afdec_avm2::codec::extract_abcs_from_swf;
use afdec_avm2::lift::extract_qname_parts;
use afdec_avm2::{AbcFileSnapshot, TraitData};
use afdec_core::{
    AfdecUri, As2Target, As2UnitId, CharacterId, CodeUri, EntityTarget, MovieId, Rect,
    SymbolSelector, SymbolTarget, TagSlotId,
};
use afdec_swf::tag::{DefineSpriteTag, OpaqueTagMeta};
use afdec_swf::{
    parse_swf, tag_code, SwfCodepage, SwfContainer, SwfString, TagPayload, TagSlot, TypedTag,
};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Virtual machine execution model detected for a SWF movie.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VmKind {
    Avm1,
    Avm2,
    Hybrid,
}

/// Tag-table locator for a defined or imported symbol inside a [`MovieSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymbolEntry {
    pub kind: SymbolKind,
    pub tag_index: usize,
    pub slot_id: TagSlotId,
}

/// Indexed AVM1 script entrypoint inside a [`MovieSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct As2UnitEntry {
    pub unit_id: As2UnitId,
    pub cluster_idx: usize,
    pub entry_idx: usize,
    pub target: As2Target,
    pub uri: CodeUri,
    pub content_hash: String,
}

/// Complete, deterministic, `Send + Sync` semantic snapshot of a single SWF file.
#[derive(Debug, Clone)]
pub struct MovieSnapshot {
    pub movie_id: MovieId,
    pub alias: String,
    pub rel_path: Option<String>,
    pub size_bytes: usize,
    pub container: SwfContainer,
    pub legacy_codepage: SwfCodepage,
    pub vm: VmKind,
    pub abcs: Vec<AbcFileSnapshot>,
    pub avm1_clusters: Vec<TimelineCodeCluster>,
    pub timelines: Arc<FxHashMap<CharacterId, TimelineModel>>,
    pub symbols: FxHashMap<CharacterId, SymbolEntry>,
    pub scaling_grids: FxHashMap<CharacterId, Rect>,
    pub as3_symbol_bindings: FxHashMap<CharacterId, String>,
    pub as3_all_symbol_bindings: FxHashMap<CharacterId, Vec<String>>,
    pub as2_exports: FxHashMap<CharacterId, Vec<String>>,
    pub imports: FxHashMap<CharacterId, (String, String)>,
    pub font_code_tables: Arc<FxHashMap<CharacterId, Vec<u16>>>,
    pub font_names: FxHashMap<CharacterId, String>,
    pub font_is_ansi_or_shiftjis: FxHashSet<CharacterId>,
    pub button_sounds: FxHashMap<CharacterId, Vec<CharacterId>>,
    /// `(1-based_frame, label_or_scene_name)` from `DefineSceneAndFrameLabelData(86)`
    pub scene_frame_labels: Vec<(u16, String)>,
    /// `(edit_text_char_id, raw_variable_name, leaf_variable_name)`
    pub edit_text_vars: Vec<(CharacterId, String, String)>,
    pub as2_units: Vec<As2UnitEntry>,
    pub as2_target_to_unit: FxHashMap<As2Target, As2UnitId>,
    pub entity_hashes: Arc<FxHashMap<AfdecUri, Arc<EntityFingerprint>>>,
    pub protection_signals: Vec<ProtectionSignal>,
}

impl MovieSnapshot {
    /// Parses raw SWF bytes into a complete semantic [`MovieSnapshot`].
    pub fn from_swf_bytes(
        movie_id: MovieId,
        alias: String,
        rel_path: Option<String>,
        raw_bytes: &[u8],
    ) -> Result<Self, GraphError> {
        let size_bytes = raw_bytes.len();
        let container = parse_swf(raw_bytes)?;
        Self::from_container(movie_id, alias, rel_path, size_bytes, container)
    }

    /// Builds a complete semantic [`MovieSnapshot`] from an already-parsed [`SwfContainer`].
    pub fn from_container(
        movie_id: MovieId,
        alias: String,
        rel_path: Option<String>,
        size_bytes: usize,
        mut container: SwfContainer,
    ) -> Result<Self, GraphError> {
        let abcs = extract_abcs_from_swf(&container)?;
        let avm1_clusters = extract_clusters_from_swf(&mut container)?;
        Self::from_parts(
            movie_id,
            alias,
            rel_path,
            size_bytes,
            container,
            abcs,
            avm1_clusters,
        )
    }

    /// Reconstructs semantic indices from an updated `(container, abcs, avm1_clusters)` triple.
    pub(crate) fn from_parts(
        movie_id: MovieId,
        alias: String,
        rel_path: Option<String>,
        size_bytes: usize,
        container: SwfContainer,
        abcs: Vec<AbcFileSnapshot>,
        avm1_clusters: Vec<TimelineCodeCluster>,
    ) -> Result<Self, GraphError> {
        let mut symbols: FxHashMap<CharacterId, SymbolEntry> = FxHashMap::default();
        let mut scaling_grids: FxHashMap<CharacterId, Rect> = FxHashMap::default();
        let mut as3_symbol_bindings: FxHashMap<CharacterId, String> = FxHashMap::default();
        let mut as3_all_symbol_bindings: FxHashMap<CharacterId, Vec<String>> = FxHashMap::default();
        let mut as2_exports: FxHashMap<CharacterId, Vec<String>> = FxHashMap::default();
        let mut imports: FxHashMap<CharacterId, (String, String)> = FxHashMap::default();
        let mut font_code_tables: FxHashMap<CharacterId, Vec<u16>> = FxHashMap::default();
        let mut font_names: FxHashMap<CharacterId, String> = FxHashMap::default();
        let mut font_is_ansi_or_shiftjis: FxHashSet<CharacterId> = FxHashSet::default();
        let mut button_sounds: FxHashMap<CharacterId, Vec<CharacterId>> = FxHashMap::default();
        let mut scene_frame_labels: Vec<(u16, String)> = Vec::new();
        let mut edit_text_vars: Vec<(CharacterId, String, String)> = Vec::new();
        let mut timelines: FxHashMap<CharacterId, TimelineModel> = FxHashMap::default();
        let mut sprites_to_lift: Vec<(CharacterId, usize)> = Vec::new();
        let mut nested_sprites_to_lift: Vec<DefineSpriteTag> = Vec::new();
        let mut signals_set: BTreeSet<ProtectionSignal> = BTreeSet::new();

        let mut has_as3_attr = false;
        let swf_version = container.header.version;
        let legacy_codepage = container.detect_legacy_codepage();
        let raw = container.raw.as_slice();

        // Lift root stage timeline with container codepage
        let stage_tl = TimelineLifter::lift_stage_with_codepage(&container, &alias, legacy_codepage);
        timelines.insert(CharacterId::STAGE, stage_tl);

        // Single-pass indexing of all top-level tags + recursive inspection of nested DefineSprite sub_tags
        for (tag_idx, slot) in container.tags.iter().enumerate() {
            if slot.code == tag_code::END {
                break;
            }
            index_tag_slot_for_snapshot(
                slot,
                tag_idx,
                true,
                swf_version,
                legacy_codepage,
                raw,
                &mut has_as3_attr,
                &mut symbols,
                &mut scaling_grids,
                &mut as3_symbol_bindings,
                &mut as3_all_symbol_bindings,
                &mut as2_exports,
                &mut imports,
                &mut font_code_tables,
                &mut font_names,
                &mut font_is_ansi_or_shiftjis,
                &mut button_sounds,
                &mut scene_frame_labels,
                &mut edit_text_vars,
                &mut sprites_to_lift,
                &mut nested_sprites_to_lift,
                &mut signals_set,
            );
        }

        // Lift all top-level DefineSprite timelines in parallel while preserving deterministic map keys
        let lifted_sprites: Vec<(CharacterId, TimelineModel)> = sprites_to_lift
            .par_iter()
            .filter_map(|&(cid, tag_idx)| {
                if let TagPayload::Parsed(ref typed) = container.tags[tag_idx].payload {
                    if let TypedTag::DefineSprite(ref sp) = **typed {
                        return Some((
                            cid,
                            TimelineLifter::lift_sprite_with_codepage(
                                sp,
                                &alias,
                                swf_version,
                                legacy_codepage,
                            ),
                        ));
                    }
                }
                None
            })
            .collect();
        for (cid, tl) in lifted_sprites {
            timelines.insert(cid, tl);
        }
        // Lift any nested DefineSprite definitions encountered inside sub_tags
        for sp in &nested_sprites_to_lift {
            timelines.entry(sp.id).or_insert_with(|| {
                TimelineLifter::lift_sprite_with_codepage(sp, &alias, swf_version, legacy_codepage)
            });
        }

        // Determine VM kind
        let has_avm2 = !abcs.is_empty() || has_as3_attr;
        let has_avm1 = !avm1_clusters.is_empty();
        let vm = match (has_avm1, has_avm2) {
            (true, true) => VmKind::Hybrid,
            (false, true) => VmKind::Avm2,
            _ => VmKind::Avm1,
        };

        // Collect AVM1 cluster signals & build As2Unit index with O(1) slot lookup
        let slot_lookup = (!avm1_clusters.is_empty()).then(|| build_slot_lookup(&container));
        let mut as2_units: Vec<As2UnitEntry> = Vec::new();
        let mut as2_target_to_unit: FxHashMap<As2Target, As2UnitId> = FxHashMap::default();

        for (cl_idx, cl) in avm1_clusters.iter().enumerate() {
            if cl.protection.has_tag253 {
                signals_set.insert(ProtectionSignal::Tag253Cluster);
            }
            if cl.protection.has_cross_tag_jumps {
                signals_set.insert(ProtectionSignal::CrossTagJumps);
            }
            if cl.protection.has_opaque_predicates {
                signals_set.insert(ProtectionSignal::OpaquePredicates);
            }
            if cl.protection.has_control_flow_flattening {
                signals_set.insert(ProtectionSignal::ControlFlowFlattening);
            }
            if cl.protection.has_junk_spans {
                signals_set.insert(ProtectionSignal::UnreachableJunkBytes);
            }

            let cluster_hash = OnceCell::new();
            for (entry_idx, entry) in cl.entries.iter().enumerate() {
                let unit_id = As2UnitId(as2_units.len() as u32);
                let uri = CodeUri::as2(&alias, entry.target.clone());
                let content_hash =
                    hash_as2_entry(&container, slot_lookup.as_ref(), cl, entry_idx, &cluster_hash);
                as2_target_to_unit.insert(entry.target.clone(), unit_id);
                as2_units.push(As2UnitEntry {
                    unit_id,
                    cluster_idx: cl_idx,
                    entry_idx,
                    target: entry.target.clone(),
                    uri,
                    content_hash,
                });
            }
        }

        // Detect AVM2 protection signals (ns_collision, non_printable_identifiers)
        detect_avm2_protection_signals(&abcs, &mut signals_set);

        let protection_signals: Vec<ProtectionSignal> = signals_set.into_iter().collect();

        let mut snapshot = Self {
            movie_id,
            alias,
            rel_path,
            size_bytes,
            container,
            legacy_codepage,
            vm,
            abcs,
            avm1_clusters,
            timelines: Arc::new(timelines),
            symbols,
            scaling_grids,
            as3_symbol_bindings,
            as3_all_symbol_bindings,
            as2_exports,
            imports,
            font_code_tables: Arc::new(font_code_tables),
            font_names,
            font_is_ansi_or_shiftjis,
            button_sounds,
            scene_frame_labels,
            edit_text_vars,
            as2_units,
            as2_target_to_unit,
            entity_hashes: Arc::new(FxHashMap::default()),
            protection_signals,
        };

        snapshot.recompute_all_entity_hashes();
        Ok(snapshot)
    }

    /// Computes and stores deterministic `blake3` fingerprints for Stage, every Symbol,
    /// every AS3 Class & Method, and every AS2 Unit.
    pub fn recompute_all_entity_hashes(&mut self) {
        let mut hashes: FxHashMap<AfdecUri, Arc<EntityFingerprint>> = FxHashMap::default();

        // 1. Stage
        let stage_uri = AfdecUri::stage(&self.alias);
        let stage_hash = compute_symbol_content_hash(self, CharacterId::STAGE);
        hashes.insert(
            stage_uri.clone(),
            Arc::new(EntityFingerprint {
                uri: stage_uri,
                kind: EntityFingerprintKind::Stage,
                content_hash: stage_hash,
            }),
        );

        // 2. Symbols (multi-core blake3 hashing preserving deterministic order)
        let mut cids: Vec<CharacterId> = self.symbols.keys().copied().collect();
        cids.sort_unstable();
        let sym_hashes: Vec<(CharacterId, String)> = cids
            .par_iter()
            .map(|&cid| (cid, compute_symbol_content_hash(self, cid)))
            .collect();
        for (cid, sym_hash) in sym_hashes {
            let sym_uri = AfdecUri::symbol_id(&self.alias, cid);
            hashes.insert(
                sym_uri.clone(),
                Arc::new(EntityFingerprint {
                    uri: sym_uri,
                    kind: EntityFingerprintKind::Symbol,
                    content_hash: sym_hash,
                }),
            );
        }

        // 3. AS2 Units
        for unit in &self.as2_units {
            let uri: AfdecUri = unit.uri.clone().into();
            hashes.insert(
                uri.clone(),
                Arc::new(EntityFingerprint {
                    uri,
                    kind: EntityFingerprintKind::As2Unit,
                    content_hash: unit.content_hash.clone(),
                }),
            );
        }

        // 4. AS3 Classes & Methods
        for abc in &self.abcs {
            insert_abc_entity_hashes(&self.alias, abc, &mut hashes);
        }

        self.entity_hashes = Arc::new(hashes);
    }

    /// Updates the cached `blake3` fingerprint of a single symbol (or Stage) after a timeline mutation.
    pub fn refresh_symbol_hash(&mut self, char_id: CharacterId) {
        let (uri, kind) = if char_id.is_stage() {
            (AfdecUri::stage(&self.alias), EntityFingerprintKind::Stage)
        } else {
            (
                AfdecUri::symbol_id(&self.alias, char_id),
                EntityFingerprintKind::Symbol,
            )
        };
        let content_hash = compute_symbol_content_hash(self, char_id);
        Arc::make_mut(&mut self.entity_hashes).insert(
            uri.clone(),
            Arc::new(EntityFingerprint {
                uri,
                kind,
                content_hash,
            }),
        );
    }

    /// Re-hashes all classes and methods in `abcs[abc_idx]` into `entity_hashes`.
    pub fn refresh_abc_hashes(&mut self, abc_idx: usize) {
        if let Some(abc) = self.abcs.get(abc_idx) {
            let hashes = Arc::make_mut(&mut self.entity_hashes);
            insert_abc_entity_hashes(&self.alias, abc, hashes);
        }
    }

    /// Surgically updates `blake3` entity fingerprints ONLY for `class_indices` inside `abcs[abc_idx]`
    /// (cleaning up any removed trait URIs on those classes via `prev_abc`), avoiding rehashing
    /// untouched classes or untouched ABC blocks.
    pub fn refresh_abc_classes_hashes(
        &mut self,
        abc_idx: usize,
        class_indices: &[usize],
        prev_abc: Option<&AbcFileSnapshot>,
    ) {
        if !self.abcs.is_empty() && self.vm == VmKind::Avm1 {
            self.vm = if self.avm1_clusters.is_empty() {
                VmKind::Avm2
            } else {
                VmKind::Hybrid
            };
        }
        let Some(abc) = self.abcs.get(abc_idx) else {
            return;
        };
        if class_indices.is_empty() {
            return;
        }

        let mut sorted_indices: Vec<usize> = class_indices.to_vec();
        sorted_indices.sort_unstable();
        sorted_indices.dedup();

        let mut touched_qnames: FxHashSet<String> = FxHashSet::default();
        for &cidx in &sorted_indices {
            if let Some(q) = extract_abc_class_qname(abc, cidx) {
                touched_qnames.insert(q);
            }
            if let Some(prev) = prev_abc {
                if let Some(pq) = extract_abc_class_qname(prev, cidx) {
                    touched_qnames.insert(pq);
                }
            }
        }

        // Check if any OTHER class in this movie shares one of `touched_qnames` (obfuscated collision fallback).
        let mut has_collision = false;
        'scan: for (ai, other_abc) in self.abcs.iter().enumerate() {
            let limit = other_abc.instances.len().min(other_abc.classes.len());
            for ci in 0..limit {
                if ai == abc_idx && sorted_indices.binary_search(&ci).is_ok() {
                    continue;
                }
                if let Some(oq) = extract_abc_class_qname(other_abc, ci) {
                    if touched_qnames.contains(&oq) {
                        has_collision = true;
                        break 'scan;
                    }
                }
            }
        }

        let hashes = Arc::make_mut(&mut self.entity_hashes);
        if has_collision {
            hashes.retain(|_, fp| {
                !matches!(
                    fp.kind,
                    EntityFingerprintKind::As3Class | EntityFingerprintKind::As3Method
                )
            });
            for a in &self.abcs {
                insert_abc_entity_hashes(&self.alias, a, hashes);
            }
            return;
        }

        hashes.retain(|uri, _| {
            !matches!(
                &uri.entity,
                EntityTarget::As3 { class_name, .. } if touched_qnames.contains(class_name)
            )
        });
        let limit = abc.instances.len().min(abc.classes.len());
        for &cidx in &sorted_indices {
            if cidx < limit {
                insert_single_abc_class_hashes(&self.alias, abc, cidx, hashes, None);
            }
        }
    }

    /// Decodes an [`SwfString`] honoring legacy local codepage bytes in SWF `<= 5` (and falling
    /// back cleanly to `self.legacy_codepage` if non-UTF-8 bytes appear in SWF `>= 6`).
    #[inline]
    pub fn decode_swf_string(&self, s: &SwfString) -> String {
        decode_swf_str_with_version(s, self.container.header.version, self.legacy_codepage)
    }

    /// Re-scans `SymbolClass` tags into `self.as3_symbol_bindings` and `self.as3_all_symbol_bindings`
    /// without rehashing untouched ABCs.
    pub fn rescan_as3_symbol_bindings(&mut self) {
        self.as3_symbol_bindings.clear();
        self.as3_all_symbol_bindings.clear();
        for slot in &self.container.tags {
            if let TagPayload::Parsed(ref typed) = slot.payload {
                if let TypedTag::SymbolClass(sc) = &**typed {
                    for sym in &sc.symbols {
                        let cls = sym.name.as_str().trim();
                        if !cls.is_empty() {
                            self.as3_symbol_bindings.insert(sym.id, cls.to_owned());
                            let all = self.as3_all_symbol_bindings.entry(sym.id).or_default();
                            if !all.iter().any(|existing| existing == cls) {
                                all.push(cls.to_owned());
                            }
                        }
                    }
                }
            }
        }
    }

    /// Surgically updates the `blake3` fingerprint of a single modified AVM2 method and its owning
    /// class in $O(\text{traits of 1 class})$, reusing cached hashes for all untouched sibling methods.
    pub fn refresh_as3_method_hash(
        &mut self,
        abc_idx: usize,
        class_idx: usize,
        method_idx: u32,
    ) {
        let Some(abc) = self.abcs.get(abc_idx) else {
            return;
        };
        if class_idx < abc.instances.len() && class_idx < abc.classes.len() {
            let hashes = Arc::make_mut(&mut self.entity_hashes);
            insert_single_abc_class_hashes(
                &self.alias,
                abc,
                class_idx,
                hashes,
                Some(method_idx),
            );
        } else {
            self.refresh_abc_hashes(abc_idx);
        }
    }

    /// Re-indexes `as2_units`, `as2_target_to_unit`, timelines (for `owner_opt`), and entity hashes
    /// after an AVM1 micro-patch.
    pub fn refresh_after_avm1_mutation(&mut self, touched_owner: Option<CharacterId>) {
        // Re-lift affected timeline if a new DoAction was injected
        if let Some(owner) = touched_owner {
            if owner.is_stage() {
                let tl = TimelineLifter::lift_stage_with_codepage(
                    &self.container,
                    &self.alias,
                    self.legacy_codepage,
                );
                Arc::make_mut(&mut self.timelines).insert(CharacterId::STAGE, tl);
            } else if let Some(sp) = self.container.sprite(owner) {
                let tl = TimelineLifter::lift_sprite_with_codepage(
                    sp,
                    &self.alias,
                    self.container.header.version,
                    self.legacy_codepage,
                );
                Arc::make_mut(&mut self.timelines).insert(owner, tl);
            }
        }

        // Remove stale As2Unit entity hashes before rebuilding
        Arc::make_mut(&mut self.entity_hashes)
            .retain(|_, fp| fp.kind != EntityFingerprintKind::As2Unit);

        self.as2_units.clear();
        self.as2_target_to_unit.clear();

        let slot_lookup =
            (!self.avm1_clusters.is_empty()).then(|| build_slot_lookup(&self.container));
        for (cl_idx, cl) in self.avm1_clusters.iter().enumerate() {
            let cluster_hash = OnceCell::new();
            for (entry_idx, entry) in cl.entries.iter().enumerate() {
                let unit_id = As2UnitId(self.as2_units.len() as u32);
                let uri = CodeUri::as2(&self.alias, entry.target.clone());
                let content_hash = hash_as2_entry(
                    &self.container,
                    slot_lookup.as_ref(),
                    cl,
                    entry_idx,
                    &cluster_hash,
                );
                let afdec_uri: AfdecUri = uri.clone().into();
                Arc::make_mut(&mut self.entity_hashes).insert(
                    afdec_uri.clone(),
                    Arc::new(EntityFingerprint {
                        uri: afdec_uri,
                        kind: EntityFingerprintKind::As2Unit,
                        content_hash: content_hash.clone(),
                    }),
                );
                self.as2_target_to_unit.insert(entry.target.clone(), unit_id);
                self.as2_units.push(As2UnitEntry {
                    unit_id,
                    cluster_idx: cl_idx,
                    entry_idx,
                    target: entry.target.clone(),
                    uri,
                    content_hash,
                });
            }
        }

        if let Some(owner) = touched_owner {
            self.refresh_symbol_hash(owner);
        }
    }

    /// Re-indexes `SymbolClass` bindings, ABC hashes, and VM kind after an AVM2 micro-patch
    /// (including `inject_frame_script` which may synthesize a `SymbolClass` + `DoABC2` tag).
    pub fn refresh_after_avm2_mutation(&mut self, touched_symbol: Option<CharacterId>) {
        self.rescan_as3_symbol_bindings();

        if !self.abcs.is_empty() && self.vm == VmKind::Avm1 {
            self.vm = if self.avm1_clusters.is_empty() {
                VmKind::Avm2
            } else {
                VmKind::Hybrid
            };
        }

        // Remove stale AS3 hashes and recompute all ABC hashes
        let hashes = Arc::make_mut(&mut self.entity_hashes);
        hashes.retain(|_, fp| {
            !matches!(
                fp.kind,
                EntityFingerprintKind::As3Class | EntityFingerprintKind::As3Method
            )
        });
        for abc in &self.abcs {
            insert_abc_entity_hashes(&self.alias, abc, hashes);
        }
        if let Some(cid) = touched_symbol {
            self.refresh_symbol_hash(cid);
        }
    }

    /// Resolves a [`SymbolTarget`] (`Stage`, `Id(cid)`, or `Name(export_or_class)`) deterministically.
    pub fn resolve_symbol_target(&self, target: &SymbolTarget) -> Result<CharacterId, GraphError> {
        match target {
            SymbolTarget::Stage => Ok(CharacterId::STAGE),
            SymbolTarget::Symbol(SymbolSelector::Id(cid)) => {
                if cid.is_stage() || self.symbols.contains_key(cid) {
                    Ok(*cid)
                } else {
                    Err(GraphError::UriNotFound {
                        uri: AfdecUri::symbol_id(&self.alias, *cid).to_string(),
                        suggestions: Vec::new(),
                    })
                }
            }
            SymbolTarget::Symbol(SymbolSelector::Name(name)) => {
                let mut matches: Vec<CharacterId> = Vec::new();
                // 1. Exact AS3 SymbolClass binding match (across all multi-class SymbolClass bindings)
                for (&cid, classes) in &self.as3_all_symbol_bindings {
                    if classes.iter().any(|c| c == name) && !matches.contains(&cid) {
                        matches.push(cid);
                    }
                }
                for (&cid, cls) in &self.as3_symbol_bindings {
                    if cls == name && !matches.contains(&cid) {
                        matches.push(cid);
                    }
                }
                // 2. Exact AS2 ExportAssets match
                for (&cid, exps) in &self.as2_exports {
                    if exps.iter().any(|e| e == name) && !matches.contains(&cid) {
                        matches.push(cid);
                    }
                }
                // 3. Exact ImportAssets export-name match
                for (&cid, (_, exp_name)) in &self.imports {
                    if exp_name == name && !matches.contains(&cid) {
                        matches.push(cid);
                    }
                }
                matches.sort_unstable();
                match matches.len() {
                    1 => Ok(matches[0]),
                    n if n > 1 => Err(GraphError::AmbiguousUri {
                        query: AfdecUri::symbol_name(&self.alias, name).to_string(),
                        candidates: matches
                            .into_iter()
                            .map(|cid| {
                                if cid.is_stage() {
                                    AfdecUri::stage(&self.alias)
                                } else {
                                    AfdecUri::symbol_id(&self.alias, cid)
                                }
                            })
                            .collect(),
                    }),
                    _ => {
                        // Collect up to 5 case-insensitive substring suggestions
                        let needle = name.to_ascii_lowercase();
                        let mut suggestions: Vec<String> = Vec::new();
                        for classes in self.as3_all_symbol_bindings.values() {
                            for cls in classes {
                                if cls.to_ascii_lowercase().contains(&needle) {
                                    suggestions
                                        .push(AfdecUri::symbol_name(&self.alias, cls).to_string());
                                }
                            }
                        }
                        for exps in self.as2_exports.values() {
                            for e in exps {
                                if e.to_ascii_lowercase().contains(&needle) {
                                    suggestions.push(AfdecUri::symbol_name(&self.alias, e).to_string());
                                }
                            }
                        }
                        suggestions.sort();
                        suggestions.dedup();
                        suggestions.truncate(5);
                        Err(GraphError::UriNotFound {
                            uri: AfdecUri::symbol_name(&self.alias, name).to_string(),
                            suggestions,
                        })
                    }
                }
            }
        }
    }

    /// Finds `(abc_idx, class_idx)` for an AVM2 class QName in this movie.
    pub fn find_as3_class(&self, class_qname: &str) -> Option<(usize, usize)> {
        for (abc_idx, abc) in self.abcs.iter().enumerate() {
            if let Some(cidx) = afdec_avm2::find_class_by_qname(abc, class_qname) {
                return Some((abc_idx, cidx));
            }
        }
        None
    }

    /// Parses an AS3 `#member[@ns<idx>|@ns#<idx>|@ns(<idx>)]` anchor into `(member_name, Option<ns_idx>)`.
    pub fn parse_member_anchor(anchor: &str) -> (&str, Option<u32>) {
        if let Some((name, rest)) = anchor.rsplit_once("@ns") {
            let digits = rest
                .strip_prefix('#')
                .or_else(|| rest.strip_prefix('(').and_then(|s| s.strip_suffix(')')))
                .unwrap_or(rest);
            if let Ok(ns_idx) = digits.parse::<u32>() {
                return (name, Some(ns_idx));
            }
        }
        (anchor, None)
    }

    /// Finds `(abc_idx, script_idx)` for a standalone AS3 script pseudo-class `__script_<abc>_<idx>`
    /// or for a top-level package function/variable QName.
    pub fn find_as3_script(&self, script_or_global_qname: &str) -> Option<(usize, usize)> {
        if let Some(rest) = script_or_global_qname.strip_prefix("__script_") {
            if let Some((abc_str, sidx_str)) = rest.split_once('_') {
                if let (Ok(want_abc_id), Ok(sidx)) =
                    (abc_str.parse::<u32>(), sidx_str.parse::<usize>())
                {
                    for (abc_idx, abc) in self.abcs.iter().enumerate() {
                        if (abc.abc_id.0 == want_abc_id || abc_idx as u32 == want_abc_id)
                            && sidx < abc.scripts.len()
                        {
                            return Some((abc_idx, sidx));
                        }
                    }
                }
            }
        }
        // Check non-class script traits matching `pkg.fnName` or `fnName`
        for (abc_idx, abc) in self.abcs.iter().enumerate() {
            for (sidx, script) in abc.scripts.iter().enumerate() {
                for tr in &script.traits {
                    if matches!(tr.data, TraitData::Class { .. }) {
                        continue;
                    }
                    let (ns_uri, lname, _) = extract_qname_parts(abc, tr.name);
                    let qname = if ns_uri.is_empty() {
                        lname.as_str().to_owned()
                    } else {
                        format!("{ns_uri}.{lname}")
                    };
                    if qname == script_or_global_qname {
                        return Some((abc_idx, sidx));
                    }
                }
            }
        }
        None
    }

    /// Resolves `(abc_idx, class_idx, method_idx)` for an AS3 class + member anchor
    /// (also supporting standalone script pseudo-classes `__script_<abc>_<sidx>` and top-level
    /// package functions, plus `#get_prop` / `#set_prop` / `#$cinit` / `#$init` aliases).
    pub fn resolve_as3_method(
        &self,
        class_qname: &str,
        member_anchor: Option<&str>,
    ) -> Option<(usize, usize, u32)> {
        if let Some((abc_idx, cidx)) = self.find_as3_class(class_qname) {
            let abc = &self.abcs[abc_idx];
            let anchor = member_anchor?;
            let (member_name, ns_filter) = Self::parse_member_anchor(anchor);

            if matches!(member_name, "constructor" | "$init" | "iinit") {
                return Some((abc_idx, cidx, abc.instances[cidx].iinit));
            }
            if matches!(member_name, "cinit" | "$cinit" | "static_init") {
                return Some((abc_idx, cidx, abc.classes[cidx].cinit));
            }

            let (acc_kind, raw_member) = if let Some(rest) = member_name.strip_prefix("get:") {
                (Some(true), rest)
            } else if let Some(rest) = member_name.strip_prefix("set:") {
                (Some(false), rest)
            } else {
                (None, member_name)
            };

            let resolve_on_class = |kind: Option<bool>, name: &str| -> Option<(usize, usize, u32)> {
                let mut setter = None;
                for traits in [&abc.instances[cidx].traits, &abc.classes[cidx].traits] {
                    for tr in traits {
                        let (_, lname, ns_idx) = extract_qname_parts(abc, tr.name);
                        if lname.as_str() != name {
                            continue;
                        }
                        if ns_filter.is_some_and(|want| want != ns_idx) {
                            continue;
                        }
                        match (kind, &tr.data) {
                            (None, TraitData::Method { method, .. }) => {
                                return Some((abc_idx, cidx, *method));
                            }
                            (None | Some(true), TraitData::Getter { method, .. }) => {
                                return Some((abc_idx, cidx, *method));
                            }
                            (None, TraitData::Setter { method, .. }) => {
                                setter.get_or_insert((abc_idx, cidx, *method));
                            }
                            (Some(false), TraitData::Setter { method, .. }) => {
                                return Some((abc_idx, cidx, *method));
                            }
                            (None, TraitData::Function { function, .. }) => {
                                return Some((abc_idx, cidx, *function));
                            }
                            _ => {}
                        }
                    }
                }
                setter
            };

            if let Some(found) = resolve_on_class(acc_kind, raw_member) {
                return Some(found);
            }
            // Fallback: accept `#get_prop` / `#set_prop` alias when no literal `get_prop` method exists!
            if acc_kind.is_none() {
                if let Some(rest) = member_name.strip_prefix("get_") {
                    if let Some(found) = resolve_on_class(Some(true), rest) {
                        return Some(found);
                    }
                } else if let Some(rest) = member_name.strip_prefix("set_") {
                    if let Some(found) = resolve_on_class(Some(false), rest) {
                        return Some(found);
                    }
                }
            }
            return None;
        }

        // Fallback: standalone script unit `__script_<abc>_<sidx>` or top-level package function
        let (abc_idx, sidx) = self.find_as3_script(class_qname)?;
        let abc = &self.abcs[abc_idx];
        let script = abc.scripts.get(sidx)?;
        match member_anchor {
            None | Some("sinit" | "$sinit" | "init") => {
                // If `class_qname` itself was a top-level package function QName, prefer its trait method!
                if !class_qname.starts_with("__script_") {
                    for tr in &script.traits {
                        let (ns_uri, lname, _) = extract_qname_parts(abc, tr.name);
                        let qname = if ns_uri.is_empty() {
                            lname.as_str().to_owned()
                        } else {
                            format!("{ns_uri}.{lname}")
                        };
                        if qname == class_qname {
                            match tr.data {
                                TraitData::Method { method, .. }
                                | TraitData::Getter { method, .. }
                                | TraitData::Setter { method, .. } => {
                                    return Some((abc_idx, usize::MAX, method));
                                }
                                TraitData::Function { function, .. } => {
                                    return Some((abc_idx, usize::MAX, function));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Some((abc_idx, usize::MAX, script.init))
            }
            Some(anchor) => {
                let (mname, ns_filter) = Self::parse_member_anchor(anchor);
                let (acc_kind, raw_m) = if let Some(r) = mname.strip_prefix("get:") {
                    (Some(true), r)
                } else if let Some(r) = mname.strip_prefix("set:") {
                    (Some(false), r)
                } else {
                    (None, mname)
                };
                for tr in &script.traits {
                    let (_, lname, ns_idx) = extract_qname_parts(abc, tr.name);
                    if lname.as_str() != raw_m {
                        continue;
                    }
                    if ns_filter.is_some_and(|want| want != ns_idx) {
                        continue;
                    }
                    match (acc_kind, &tr.data) {
                        (None, TraitData::Method { method, .. }) => {
                            return Some((abc_idx, usize::MAX, *method));
                        }
                        (None | Some(true), TraitData::Getter { method, .. }) => {
                            return Some((abc_idx, usize::MAX, *method));
                        }
                        (None | Some(false), TraitData::Setter { method, .. }) => {
                            return Some((abc_idx, usize::MAX, *method));
                        }
                        (None, TraitData::Function { function, .. }) => {
                            return Some((abc_idx, usize::MAX, *function));
                        }
                        _ => {}
                    }
                }
                None
            }
        }
    }

    /// Builds a high-density [`MovieOverview`] for this movie.
    pub fn build_overview(&self, extra_signals: &[ProtectionSignal]) -> MovieOverview {
        let mut symbol_counts_by_kind: BTreeMap<SymbolKind, usize> = BTreeMap::new();
        for entry in self.symbols.values() {
            *symbol_counts_by_kind.entry(entry.kind).or_insert(0) += 1;
        }

        let as3_class_count: usize = self.abcs.iter().map(|a| a.classes.len()).sum();

        // Top packages (for AS3) or top export/cluster labels (for AS2)
        let mut pkg_counts: FxHashMap<String, usize> = FxHashMap::default();
        for abc in &self.abcs {
            for inst in &abc.instances {
                let (ns_uri, _, _) = extract_qname_parts(abc, inst.name);
                let pkg = if ns_uri.is_empty() {
                    "<root>".to_owned()
                } else {
                    ns_uri.as_str().to_owned()
                };
                *pkg_counts.entry(pkg).or_insert(0) += 1;
            }
        }
        let mut top_packages: Vec<(String, usize)> = pkg_counts.into_iter().collect();
        top_packages.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut top_packages_or_clusters: Vec<String> = top_packages
            .into_iter()
            .map(|(pkg, cnt)| format!("{pkg} ({cnt})"))
            .collect();

        if top_packages_or_clusters.is_empty() && !self.avm1_clusters.is_empty() {
            let mut exports: Vec<String> = self
                .as2_exports
                .values()
                .flat_map(|v| v.iter().cloned())
                .collect();
            exports.sort();
            exports.dedup();
            top_packages_or_clusters.extend(exports);
        }

        let mut sigs: BTreeSet<ProtectionSignal> = self.protection_signals.iter().copied().collect();
        for &s in extra_signals {
            sigs.insert(s);
        }

        MovieOverview {
            movie_id: self.movie_id,
            alias: self.alias.clone(),
            rel_path: self.rel_path.clone(),
            vm: self.vm,
            swf_version: self.container.header.version,
            stage_size_px: self.container.header.frame_size.to_px(),
            fps: self.container.header.fps(),
            frame_count: self.container.header.frame_count,
            size_bytes: self.size_bytes,
            document_class: self.as3_symbol_bindings.get(&CharacterId::STAGE).cloned(),
            symbol_counts_by_kind,
            as3_class_count,
            as2_cluster_count: self.avm1_clusters.len(),
            as2_unit_count: self.as2_units.len(),
            top_packages_or_clusters,
            protection_signals: sigs.into_iter().collect(),
        }
    }

    /// Synchronizes `self.symbols[cid].tag_index` and `slot_id` against `self.container.tags`.
    pub fn sync_symbol_tag_indices(&mut self) {
        for (idx, slot) in self.container.tags.iter().enumerate() {
            for cid in slot.defined_ids() {
                if let Some(entry) = self.symbols.get_mut(&cid) {
                    entry.tag_index = idx;
                    entry.slot_id = slot.slot_id;
                }
            }
        }
    }

    /// Enforces the SWF `Define-Before-Use` topological invariant for `target_id` (or root Stage
    /// placement tags when `target_id == CharacterId::STAGE`) by backward-hoisting the transitive
    /// dependency closure of any out-of-order referenced definitions immediately before their first
    /// use, while preserving `FileAttributes(69)` at slot 0, keeping companion `DefineScalingGrid`
    /// tags attached, and never splitting any indivisible AVM1 `TimelineCodeCluster`.
    pub fn ensure_define_before_use(&mut self, target_id: CharacterId) -> Result<(), GraphError> {
        self.sync_symbol_tag_indices();
        if target_id.is_stage() {
            return self.ensure_root_timeline_define_before_use();
        }
        let Some(entry) = self.symbols.get(&target_id).copied() else {
            return Ok(());
        };
        let anchor_idx = if self
            .container
            .tags
            .get(entry.tag_index)
            .is_some_and(|s| s.slot_id == entry.slot_id)
        {
            entry.tag_index
        } else {
            match self
                .container
                .tags
                .iter()
                .position(|s| s.slot_id == entry.slot_id)
            {
                Some(p) => p,
                None => return Ok(()),
            }
        };

        let insert_pos = cluster_safe_hoist_pos(&self.container.tags, anchor_idx);
        let refs = all_slot_referenced_ids(&self.container.tags[anchor_idx]);
        let mut needs_hoist = false;
        for &dep in &refs {
            if dep == target_id {
                return Err(GraphError::TopologyViolation(format!(
                    "circular symbol dependency: CharacterId({}) cannot reference itself",
                    target_id.0
                )));
            }
            if self
                .symbols
                .get(&dep)
                .is_some_and(|e| e.tag_index >= insert_pos)
            {
                needs_hoist = true;
            }
        }
        if !needs_hoist {
            return Ok(());
        }
        hoist_transitive_deps_before_index(self, anchor_idx, insert_pos, Some(target_id))
    }

    /// Scans root non-definition tags (such as Stage `PlaceObject*`) and backward-hoists any
    /// transitively referenced definitions that currently appear later in `container.tags`.
    pub fn ensure_root_timeline_define_before_use(&mut self) -> Result<(), GraphError> {
        self.sync_symbol_tag_indices();
        let max_iters = self.container.tags.len().saturating_add(1);
        for _ in 0..max_iters {
            let mut violation: Option<(usize, usize)> = None;
            for (idx, slot) in self.container.tags.iter().enumerate() {
                if !slot.defined_ids().is_empty() {
                    continue;
                }
                let ins_pos = cluster_safe_hoist_pos(&self.container.tags, idx);
                if all_slot_referenced_ids(slot).iter().any(|dep| {
                    self.symbols
                        .get(dep)
                        .is_some_and(|e| e.tag_index >= ins_pos)
                }) {
                    violation = Some((idx, ins_pos));
                    break;
                }
            }
            match violation {
                Some((anchor_idx, ins_pos)) => {
                    hoist_transitive_deps_before_index(self, anchor_idx, ins_pos, None)?;
                }
                None => return Ok(()),
            }
        }
        Ok(())
    }
}

fn all_slot_referenced_ids(slot: &TagSlot) -> Vec<CharacterId> {
    let mut refs = slot.referenced_ids();
    for &bmp_id in slot.shape_bitmap_refs() {
        if bmp_id != CharacterId(0xFFFF) && !refs.contains(&bmp_id) {
            refs.push(bmp_id);
        }
    }
    refs
}

fn cluster_safe_hoist_pos(tags: &[TagSlot], anchor_idx: usize) -> usize {
    let mut pos = anchor_idx;
    if pos > 0 && pos < tags.len() {
        if let (Some(prev_c), Some(curr_c)) = (tags[pos - 1].cluster_id, tags[pos].cluster_id) {
            if prev_c == curr_c {
                while pos > 0 && tags[pos - 1].cluster_id == Some(curr_c) {
                    pos -= 1;
                }
            }
        }
    }
    if pos == 0 && tags.first().map(|t| t.code) == Some(tag_code::FILE_ATTRIBUTES) {
        pos = 1.min(tags.len());
    }
    pos
}

fn hoist_transitive_deps_before_index(
    movie: &mut MovieSnapshot,
    anchor_idx: usize,
    insert_pos: usize,
    disallow_cycle_with: Option<CharacterId>,
) -> Result<(), GraphError> {
    let mut def_pos: FxHashMap<CharacterId, usize> = FxHashMap::default();
    let mut scaling_grid_pos: FxHashMap<CharacterId, usize> = FxHashMap::default();
    let mut init_action_pos: FxHashMap<CharacterId, Vec<usize>> = FxHashMap::default();
    for (idx, slot) in movie.container.tags.iter().enumerate() {
        for cid in slot.defined_ids() {
            def_pos.entry(cid).or_insert(idx);
        }
        if slot.cluster_id.is_none() {
            if let TagPayload::Parsed(ref typed) = slot.payload {
                match &**typed {
                    TypedTag::DefineScalingGrid(ref sg) => {
                        scaling_grid_pos.insert(sg.character_id, idx);
                    }
                    TypedTag::DoInitAction(ref ia) => {
                        init_action_pos.entry(ia.sprite_id).or_default().push(idx);
                    }
                    _ => {}
                }
            }
        }
    }

    struct HoistDfs<'a> {
        tags: &'a [TagSlot],
        def_pos: &'a FxHashMap<CharacterId, usize>,
        scaling_grid_pos: &'a FxHashMap<CharacterId, usize>,
        init_action_pos: &'a FxHashMap<CharacterId, Vec<usize>>,
        anchor_idx: usize,
        insert_pos: usize,
        visiting: FxHashSet<CharacterId>,
        visited_defs: FxHashSet<CharacterId>,
        extracted_set: FxHashSet<usize>,
        extract_indices: Vec<usize>,
    }

    impl<'a> HoistDfs<'a> {
        fn visit(&mut self, u: CharacterId) -> Result<(), GraphError> {
            if self.visiting.contains(&u) {
                return Err(GraphError::TopologyViolation(format!(
                    "circular symbol dependency detected involving CharacterId({})",
                    u.0
                )));
            }
            let Some(&u_pos) = self.def_pos.get(&u) else {
                return Ok(());
            };
            if u_pos < self.insert_pos || self.visited_defs.contains(&u) {
                return Ok(());
            }

            let (span_start, span_end) = if let Some(cl_id) = self.tags[u_pos].cluster_id {
                let mut s = u_pos;
                while s > 0 && self.tags[s - 1].cluster_id == Some(cl_id) {
                    s -= 1;
                }
                let mut e = u_pos;
                while e + 1 < self.tags.len() && self.tags[e + 1].cluster_id == Some(cl_id) {
                    e += 1;
                }
                if s <= self.anchor_idx && self.anchor_idx <= e {
                    return Err(GraphError::TopologyViolation(format!(
                        "cannot hoist CharacterId({}) before slot inside indivisible AVM1 TimelineCodeCluster #{cl_id}",
                        u.0
                    )));
                }
                (s, e)
            } else {
                (u_pos, u_pos)
            };

            let mut span_defined: Vec<CharacterId> = Vec::new();
            for slot in &self.tags[span_start..=span_end] {
                for cid in slot.defined_ids() {
                    if !span_defined.contains(&cid) {
                        span_defined.push(cid);
                    }
                }
            }
            for &cid in &span_defined {
                self.visiting.insert(cid);
            }

            for slot in &self.tags[span_start..=span_end] {
                for dep in all_slot_referenced_ids(slot) {
                    if !span_defined.contains(&dep) {
                        self.visit(dep)?;
                    }
                }
            }

            for &cid in &span_defined {
                self.visiting.remove(&cid);
                self.visited_defs.insert(cid);
            }

            for idx in span_start..=span_end {
                if self.extracted_set.insert(idx) {
                    self.extract_indices.push(idx);
                }
            }
            for &cid in &span_defined {
                if let Some(&sg_idx) = self.scaling_grid_pos.get(&cid) {
                    if sg_idx > self.anchor_idx && self.extracted_set.insert(sg_idx) {
                        self.extract_indices.push(sg_idx);
                    }
                }
                if let Some(ia_indices) = self.init_action_pos.get(&cid) {
                    for &ia_idx in ia_indices {
                        if ia_idx > self.anchor_idx && self.extracted_set.insert(ia_idx) {
                            self.extract_indices.push(ia_idx);
                        }
                    }
                }
            }
            Ok(())
        }
    }

    let seeds = all_slot_referenced_ids(&movie.container.tags[anchor_idx]);
    let mut dfs = HoistDfs {
        tags: &movie.container.tags,
        def_pos: &def_pos,
        scaling_grid_pos: &scaling_grid_pos,
        init_action_pos: &init_action_pos,
        anchor_idx,
        insert_pos,
        visiting: FxHashSet::default(),
        visited_defs: FxHashSet::default(),
        extracted_set: FxHashSet::default(),
        extract_indices: Vec::new(),
    };
    if let Some(self_cid) = disallow_cycle_with {
        dfs.visiting.insert(self_cid);
    }
    for dep in seeds {
        dfs.visit(dep)?;
    }

    let extract_indices = dfs.extract_indices;
    let extracted_set = dfs.extracted_set;
    if extract_indices.is_empty() {
        return Ok(());
    }

    let old_tags = &movie.container.tags;
    let mut new_tags = Vec::with_capacity(old_tags.len());
    for (idx, slot) in old_tags.iter().enumerate().take(insert_pos) {
        if !extracted_set.contains(&idx) {
            new_tags.push(slot.clone());
        }
    }
    for &idx in &extract_indices {
        new_tags.push(old_tags[idx].clone());
    }
    for (idx, slot) in old_tags.iter().enumerate().skip(insert_pos) {
        if !extracted_set.contains(&idx) {
            new_tags.push(slot.clone());
        }
    }
    movie.container.tags = new_tags;
    movie.sync_symbol_tag_indices();
    Ok(())
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn decode_swf_str_with_version(
    s: &SwfString,
    swf_version: u8,
    legacy_codepage: SwfCodepage,
) -> String {
    let bytes = s.raw_bytes();
    if swf_version <= 5 {
        legacy_codepage.decode_display(bytes)
    } else {
        match std::str::from_utf8(bytes) {
            Ok(utf8) => utf8.to_owned(),
            Err(_) => legacy_codepage.decode_display(bytes),
        }
    }
}

fn decode_font_name_bytes(bytes: &[u8], legacy_codepage: SwfCodepage) -> String {
    let trimmed = match bytes.iter().position(|&b| b == 0) {
        Some(pos) => &bytes[..pos],
        None => bytes,
    };
    let decoded = match std::str::from_utf8(trimmed) {
        Ok(s) => s.to_owned(),
        Err(_) => legacy_codepage.decode_display(trimmed),
    };
    decoded.trim().to_owned()
}

/// Parses `DefineButtonSound(17)` payload bytes (`ButtonId: UI16`, followed by up to 4
/// `(ButtonSoundChar: UI16, ButtonSoundInfo: SOUNDINFO)` entries) to extract referenced Sound IDs.
fn parse_define_button_sound_refs(bytes: &[u8]) -> Option<(CharacterId, Vec<CharacterId>)> {
    if bytes.len() < 4 {
        return None;
    }
    let button_id = CharacterId(u16::from_le_bytes([bytes[0], bytes[1]]));
    let mut pos = 2usize;
    let mut sounds = Vec::new();
    for _ in 0..4 {
        if pos + 2 > bytes.len() {
            break;
        }
        let sound_cid = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
        pos += 2;
        if sound_cid == 0 {
            continue;
        }
        let cid = CharacterId(sound_cid);
        if !sounds.contains(&cid) {
            sounds.push(cid);
        }
        if pos >= bytes.len() {
            break;
        }
        let flags = bytes[pos];
        pos += 1;
        if (flags & 0x01) != 0 {
            pos = pos.saturating_add(4); // InPoint: UI32
        }
        if (flags & 0x02) != 0 {
            pos = pos.saturating_add(4); // OutPoint: UI32
        }
        if (flags & 0x04) != 0 {
            pos = pos.saturating_add(2); // LoopCount: UI16
        }
        if (flags & 0x08) != 0 {
            if pos >= bytes.len() {
                break;
            }
            let env_points = usize::from(bytes[pos]);
            pos = pos.saturating_add(1 + env_points.saturating_mul(8));
        }
    }
    Some((button_id, sounds))
}

#[allow(clippy::too_many_arguments)]
fn index_tag_slot_for_snapshot(
    slot: &TagSlot,
    tag_idx: usize,
    is_top_level: bool,
    swf_version: u8,
    legacy_codepage: SwfCodepage,
    raw: &[u8],
    has_as3_attr: &mut bool,
    symbols: &mut FxHashMap<CharacterId, SymbolEntry>,
    scaling_grids: &mut FxHashMap<CharacterId, Rect>,
    as3_symbol_bindings: &mut FxHashMap<CharacterId, String>,
    as3_all_symbol_bindings: &mut FxHashMap<CharacterId, Vec<String>>,
    as2_exports: &mut FxHashMap<CharacterId, Vec<String>>,
    imports: &mut FxHashMap<CharacterId, (String, String)>,
    font_code_tables: &mut FxHashMap<CharacterId, Vec<u16>>,
    font_names: &mut FxHashMap<CharacterId, String>,
    font_is_ansi_or_shiftjis: &mut FxHashSet<CharacterId>,
    button_sounds: &mut FxHashMap<CharacterId, Vec<CharacterId>>,
    scene_frame_labels: &mut Vec<(u16, String)>,
    edit_text_vars: &mut Vec<(CharacterId, String, String)>,
    sprites_to_lift: &mut Vec<(CharacterId, usize)>,
    nested_sprites_to_lift: &mut Vec<DefineSpriteTag>,
    signals_set: &mut BTreeSet<ProtectionSignal>,
) {
    if slot.code == tag_code::PROTECT {
        signals_set.insert(ProtectionSignal::SwfProtectTag);
    }
    if slot.code == 253 {
        signals_set.insert(ProtectionSignal::Tag253Cluster);
    }

    match &slot.payload {
        TagPayload::Parsed(typed) => match &**typed {
            TypedTag::FileAttributes(fa) => {
                if fa.action_script_3 {
                    *has_as3_attr = true;
                }
            }
            TypedTag::DefineShape(s) => {
                symbols.insert(
                    s.id,
                    SymbolEntry {
                        kind: SymbolKind::Shape,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineMorphShape(m) => {
                symbols.insert(
                    m.id,
                    SymbolEntry {
                        kind: SymbolKind::MorphShape,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineSprite(sp) => {
                symbols.insert(
                    sp.id,
                    SymbolEntry {
                        kind: SymbolKind::Sprite,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
                if is_top_level {
                    sprites_to_lift.push((sp.id, tag_idx));
                } else {
                    nested_sprites_to_lift.push(sp.clone());
                }
                for sub in &sp.sub_tags {
                    if sub.code == tag_code::END {
                        break;
                    }
                    index_tag_slot_for_snapshot(
                        sub,
                        tag_idx,
                        false,
                        swf_version,
                        legacy_codepage,
                        raw,
                        has_as3_attr,
                        symbols,
                        scaling_grids,
                        as3_symbol_bindings,
                        as3_all_symbol_bindings,
                        as2_exports,
                        imports,
                        font_code_tables,
                        font_names,
                        font_is_ansi_or_shiftjis,
                        button_sounds,
                        scene_frame_labels,
                        edit_text_vars,
                        sprites_to_lift,
                        nested_sprites_to_lift,
                        signals_set,
                    );
                }
            }
            TypedTag::DefineButton(b) => {
                symbols.insert(
                    b.id,
                    SymbolEntry {
                        kind: SymbolKind::Button,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineButton2(b) => {
                symbols.insert(
                    b.id,
                    SymbolEntry {
                        kind: SymbolKind::Button,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineEditText(e) => {
                symbols.insert(
                    e.id,
                    SymbolEntry {
                        kind: SymbolKind::EditText,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
                let decoded_var =
                    decode_swf_str_with_version(&e.variable_name, swf_version, legacy_codepage);
                let raw_var = decoded_var.trim();
                if !raw_var.is_empty() {
                    let leaf = extract_var_leaf(raw_var);
                    if !leaf.is_empty() {
                        edit_text_vars.push((e.id, raw_var.to_owned(), leaf.to_owned()));
                    }
                }
            }
            TypedTag::DefineText(t) => {
                symbols.insert(
                    t.id,
                    SymbolEntry {
                        kind: SymbolKind::StaticText,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineBits(b) => {
                symbols.insert(
                    b.id,
                    SymbolEntry {
                        kind: SymbolKind::Bitmap,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineBitsJpeg2(b) => {
                symbols.insert(
                    b.id,
                    SymbolEntry {
                        kind: SymbolKind::Bitmap,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineBitsJpeg3(b) => {
                symbols.insert(
                    b.id,
                    SymbolEntry {
                        kind: SymbolKind::Bitmap,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineBitsJpeg4(b) => {
                symbols.insert(
                    b.id,
                    SymbolEntry {
                        kind: SymbolKind::Bitmap,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineBitsLossless(b) => {
                symbols.insert(
                    b.id,
                    SymbolEntry {
                        kind: SymbolKind::Bitmap,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineFont(f) => {
                symbols.insert(
                    f.id,
                    SymbolEntry {
                        kind: SymbolKind::Font,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
            }
            TypedTag::DefineFont2(f) => {
                symbols.insert(
                    f.id,
                    SymbolEntry {
                        kind: SymbolKind::Font,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
                // FontFlagsShiftJIS (0x40) or FontFlagsANSI (0x10)
                if (f.flags & 0x50) != 0 {
                    font_is_ansi_or_shiftjis.insert(f.id);
                }
                if !f.code_table.is_empty() {
                    font_code_tables.insert(f.id, f.code_table.clone());
                }
                let name = decode_font_name_bytes(&f.font_name_bytes, legacy_codepage);
                if !name.is_empty() {
                    font_names.insert(f.id, name);
                }
            }
            TypedTag::DefineFontInfo(fi) => {
                // FontInfoFlagsShiftJIS (0x10) or FontInfoFlagsANSI (0x08)
                if (fi.flags & 0x18) != 0 {
                    font_is_ansi_or_shiftjis.insert(fi.font_id);
                }
                if !fi.code_table.is_empty() {
                    font_code_tables.insert(fi.font_id, fi.code_table.clone());
                }
                let name = decode_font_name_bytes(&fi.font_name_bytes, legacy_codepage);
                if !name.is_empty() {
                    font_names.entry(fi.font_id).or_insert(name);
                }
            }
            TypedTag::DefineFontName(fnm) => {
                let decoded =
                    decode_swf_str_with_version(&fnm.font_name, swf_version, legacy_codepage);
                let name = decoded.trim();
                if !name.is_empty() {
                    font_names.insert(fnm.font_id, name.to_owned());
                }
            }
            TypedTag::DefineBinaryData(bd) => {
                symbols.insert(
                    bd.id,
                    SymbolEntry {
                        kind: SymbolKind::BinaryData,
                        tag_index: tag_idx,
                        slot_id: slot.slot_id,
                    },
                );
                let payload = bd.data.as_slice(raw);
                if payload.len() >= 8 && matches!(&payload[0..3], b"FWS" | b"CWS" | b"ZWS") {
                    signals_set.insert(ProtectionSignal::EmbeddedSwfPayload);
                }
            }
            TypedTag::DefineScalingGrid(grid) => {
                scaling_grids.insert(grid.character_id, grid.splitter);
            }
            TypedTag::SymbolClass(sc) => {
                for sym in &sc.symbols {
                    let decoded =
                        decode_swf_str_with_version(&sym.name, swf_version, legacy_codepage);
                    let cls = decoded.trim();
                    if !cls.is_empty() {
                        as3_symbol_bindings.insert(sym.id, cls.to_owned());
                        let all = as3_all_symbol_bindings.entry(sym.id).or_default();
                        if !all.iter().any(|existing| existing == cls) {
                            all.push(cls.to_owned());
                        }
                    }
                }
            }
            TypedTag::ExportAssets(ea) => {
                for exp in &ea.exports {
                    let name =
                        decode_swf_str_with_version(&exp.name, swf_version, legacy_codepage);
                    if has_non_printable_chars(&name) {
                        signals_set.insert(ProtectionSignal::NonPrintableIdentifiers);
                    }
                    let bucket = as2_exports.entry(exp.id).or_default();
                    if !bucket.contains(&name) {
                        bucket.push(name);
                    }
                }
            }
            TypedTag::ImportAssets(ia) => {
                let url = decode_swf_str_with_version(&ia.url, swf_version, legacy_codepage);
                for imp in &ia.imports {
                    let exp_name =
                        decode_swf_str_with_version(&imp.name, swf_version, legacy_codepage);
                    symbols.insert(
                        imp.id,
                        SymbolEntry {
                            kind: SymbolKind::ImportedExternal,
                            tag_index: tag_idx,
                            slot_id: slot.slot_id,
                        },
                    );
                    imports.insert(imp.id, (url.clone(), exp_name));
                }
            }
            TypedTag::DefineSceneAndFrameLabelData(sd) => {
                for sc in &sd.scenes {
                    let f1 = sc.frame_offset.saturating_add(1).min(u32::from(u16::MAX)) as u16;
                    let nm = decode_swf_str_with_version(&sc.name, swf_version, legacy_codepage);
                    if !nm.is_empty() {
                        scene_frame_labels.push((f1, nm));
                    }
                }
                for fl in &sd.frame_labels {
                    let f1 = fl.frame_num.saturating_add(1).min(u32::from(u16::MAX)) as u16;
                    let nm = decode_swf_str_with_version(&fl.label, swf_version, legacy_codepage);
                    if !nm.is_empty() {
                        scene_frame_labels.push((f1, nm));
                    }
                }
            }
            _ => {}
        },
        TagPayload::Opaque { span, owned, .. } => {
            let bytes = owned.as_deref().unwrap_or_else(|| span.slice(raw));
            if slot.code == tag_code::DEFINE_BUTTON_SOUND {
                if let Some((btn_id, sids)) = parse_define_button_sound_refs(bytes) {
                    if !sids.is_empty() {
                        let entry = button_sounds.entry(btn_id).or_default();
                        for sid in sids {
                            if !entry.contains(&sid) {
                                entry.push(sid);
                            }
                        }
                    }
                }
            } else if let Some(meta) = OpaqueTagMeta::inspect(slot.code, bytes) {
                match meta {
                    OpaqueTagMeta::DefineSound { id, .. } => {
                        symbols.insert(
                            id,
                            SymbolEntry {
                                kind: SymbolKind::Sound,
                                tag_index: tag_idx,
                                slot_id: slot.slot_id,
                            },
                        );
                    }
                    OpaqueTagMeta::DefineVideoStream { id, .. } => {
                        symbols.insert(
                            id,
                            SymbolEntry {
                                kind: SymbolKind::Video,
                                tag_index: tag_idx,
                                slot_id: slot.slot_id,
                            },
                        );
                    }
                    OpaqueTagMeta::DefineFont4 { id, name, .. } => {
                        symbols.insert(
                            id,
                            SymbolEntry {
                                kind: SymbolKind::Font,
                                tag_index: tag_idx,
                                slot_id: slot.slot_id,
                            },
                        );
                        let decoded =
                            decode_swf_str_with_version(&name, swf_version, legacy_codepage);
                        let s = decoded.trim();
                        if !s.is_empty() {
                            font_names.insert(id, s.to_owned());
                        }
                    }
                }
            }
        }
    }
}

fn has_non_printable_chars(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7F)
}

fn build_slot_lookup(container: &SwfContainer) -> FxHashMap<(CharacterId, TagSlotId), &TagSlot> {
    let mut map = FxHashMap::default();
    for slot in &container.tags {
        map.insert((CharacterId::STAGE, slot.slot_id), slot);
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::DefineSprite(ref sp) = **typed {
                for sub in &sp.sub_tags {
                    map.insert((sp.id, sub.slot_id), sub);
                }
            }
        }
    }
    map
}

fn hash_as2_entry(
    container: &SwfContainer,
    slot_lookup: Option<&FxHashMap<(CharacterId, TagSlotId), &TagSlot>>,
    cluster: &TimelineCodeCluster,
    entry_idx: usize,
    cluster_hash: &OnceCell<[u8; 32]>,
) -> String {
    // Most entries hash one already-indexed action. Only cross-tag entries or
    // opaque fallbacks need the entire cluster, which requires a sprite lookup.
    let full_hash = || cluster_hash.get_or_init(|| cluster.content_hash(container));
    let entry = &cluster.entries[entry_idx];
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"afdec.as2.v1:");
    hasher.update(entry.target.to_string().as_bytes());
    hasher.update(&[0]);

    if cluster.is_cross_tag() {
        // Cross-tag cluster: execution semantics depend on the whole cluster + entry offset
        hasher.update(full_hash());
        hasher.update(
            &entry
                .entry_offset
                .saturating_sub(cluster.base_offset)
                .to_le_bytes(),
        );
    } else {
        // Standalone slot: hash exact slot bytes (or declared span)
        let raw = container.raw.as_slice();
        let found_slot: Option<&TagSlot> = slot_lookup
            .and_then(|m| m.get(&(cluster.timeline_owner, entry.owning_slot)).copied())
            .or_else(|| {
                let tags: &[TagSlot] = if cluster.timeline_owner.is_stage() {
                    &container.tags
                } else {
                    container
                        .sprite(cluster.timeline_owner)
                        .map(|s| s.sub_tags.as_slice())
                        .unwrap_or(&[])
                };
                tags.iter().find(|t| t.slot_id == entry.owning_slot)
            });
        if let Some(slot) = found_slot {
            hasher.update(&slot.code.to_le_bytes());
            match &slot.payload {
                TagPayload::Parsed(typed) => match &**typed {
                    TypedTag::DoAction(slice) => {
                        hasher.update(slice.as_slice(raw));
                    }
                    TypedTag::DoInitAction(d) => {
                        hasher.update(d.actions.as_slice(raw));
                    }
                    TypedTag::PlaceObject2(p) => {
                        if let Some(ref ca) = p.clip_actions {
                            if let afdec_avm1::cfg::ClusterEntryKind::ClipAction {
                                record_index,
                                ..
                            } = entry.kind
                            {
                                if let Some(rec) = ca.records.get(record_index) {
                                    hasher.update(&rec.event_flags.to_le_bytes());
                                    hasher.update(rec.action_bytes.as_slice(raw));
                                }
                            }
                        }
                    }
                    TypedTag::PlaceObject3(p)
                    | TypedTag::PlaceObject4(afdec_swf::tag::PlaceObject4Tag { base: p, .. }) => {
                        if let Some(ref ca) = p.clip_actions {
                            if let afdec_avm1::cfg::ClusterEntryKind::ClipAction {
                                record_index,
                                ..
                            } = entry.kind
                            {
                                if let Some(rec) = ca.records.get(record_index) {
                                    hasher.update(&rec.event_flags.to_le_bytes());
                                    hasher.update(rec.action_bytes.as_slice(raw));
                                }
                            }
                        }
                    }
                    TypedTag::DefineButton(b) => {
                        hasher.update(b.actions.as_slice(raw));
                    }
                    TypedTag::DefineButton2(b) => {
                        if let afdec_avm1::cfg::ClusterEntryKind::ButtonAction {
                            cond_index, ..
                        } = entry.kind
                        {
                            if let Some(cond) = b.actions.get(cond_index) {
                                hasher.update(&cond.conditions.to_le_bytes());
                                hasher.update(cond.action_bytes.as_slice(raw));
                            }
                        }
                    }
                    _ => {
                        hasher.update(full_hash());
                    }
                },
                TagPayload::Opaque { .. } => {
                    hasher.update(full_hash());
                }
            }
        } else {
            hasher.update(full_hash());
        }
    }

    hasher.finalize().to_hex().to_string()
}

fn extract_abc_class_qname(abc: &AbcFileSnapshot, class_idx: usize) -> Option<String> {
    let inst = abc.instances.get(class_idx)?;
    let (ns_uri, cname, _) = extract_qname_parts(abc, inst.name);
    if ns_uri.is_empty() {
        Some(cname.as_str().to_owned())
    } else {
        Some(format!("{ns_uri}.{cname}"))
    }
}

fn insert_abc_entity_hashes(
    movie_alias: &str,
    abc: &AbcFileSnapshot,
    hashes: &mut FxHashMap<AfdecUri, Arc<EntityFingerprint>>,
) {
    for class_idx in 0..abc.instances.len().min(abc.classes.len()) {
        insert_single_abc_class_hashes(movie_alias, abc, class_idx, hashes, None);
    }
    // Also index standalone script initializers / package-level functions & slots!
    for (sidx, script) in abc.scripts.iter().enumerate() {
        let has_non_class_trait = script
            .traits
            .iter()
            .any(|t| !matches!(t.data, TraitData::Class { .. }));
        if has_non_class_trait || abc.scripts.len() == 1 && abc.instances.is_empty() {
            let pseudo_cls = format!("__script_{}_{}", abc.abc_id.0, sidx);
            let sinit_hash = abc_hash::method(abc, script.init);
            let script_uri = AfdecUri::as3(movie_alias, &pseudo_cls, None);
            hashes.insert(
                script_uri.clone(),
                Arc::new(EntityFingerprint {
                    uri: script_uri,
                    kind: EntityFingerprintKind::As3Method,
                    content_hash: sinit_hash,
                }),
            );
            for tr in &script.traits {
                let (ns_uri, lname, _) = extract_qname_parts(abc, tr.name);
                match tr.data {
                    TraitData::Method { method, .. }
                    | TraitData::Getter { method, .. }
                    | TraitData::Setter { method, .. } => {
                        let qname = if ns_uri.is_empty() {
                            lname.as_str().to_owned()
                        } else {
                            format!("{ns_uri}.{lname}")
                        };
                        let mhash = abc_hash::method(abc, method);
                        let fn_uri = AfdecUri::as3(movie_alias, &qname, None);
                        hashes.entry(fn_uri.clone()).or_insert_with(|| {
                            Arc::new(EntityFingerprint {
                                uri: fn_uri,
                                kind: EntityFingerprintKind::As3Method,
                                content_hash: mhash,
                            })
                        });
                    }
                    TraitData::Function { function, .. } => {
                        let qname = if ns_uri.is_empty() {
                            lname.as_str().to_owned()
                        } else {
                            format!("{ns_uri}.{lname}")
                        };
                        let mhash = abc_hash::method(abc, function);
                        let fn_uri = AfdecUri::as3(movie_alias, &qname, None);
                        hashes.entry(fn_uri.clone()).or_insert_with(|| {
                            Arc::new(EntityFingerprint {
                                uri: fn_uri,
                                kind: EntityFingerprintKind::As3Method,
                                content_hash: mhash,
                            })
                        });
                    }
                    _ => {}
                }
            }
        }
    }
}

fn insert_single_abc_class_hashes(
    movie_alias: &str,
    abc: &AbcFileSnapshot,
    class_idx: usize,
    hashes: &mut FxHashMap<AfdecUri, Arc<EntityFingerprint>>,
    only_rehash_method: Option<u32>,
) {
    let inst = &abc.instances[class_idx];
    let cls = &abc.classes[class_idx];

    let (ns_uri, cname, _) = extract_qname_parts(abc, inst.name);
    let qname = if ns_uri.is_empty() {
        cname.as_str().to_owned()
    } else {
        format!("{ns_uri}.{cname}")
    };

    // Detect namespace collisions within this class so method URIs stay bijective
    let mut name_ns_set: FxHashMap<String, FxHashSet<u32>> = FxHashMap::default();
    for tr in inst.traits.iter().chain(cls.traits.iter()) {
        let (_, lname, ns_idx) = extract_qname_parts(abc, tr.name);
        name_ns_set
            .entry(lname.as_str().to_owned())
            .or_default()
            .insert(ns_idx);
    }

    let resolve_method_hash =
        |uri: &AfdecUri,
         method_idx: u32,
         hashes: &mut FxHashMap<AfdecUri, Arc<EntityFingerprint>>|
         -> String {
            if let Some(dirty_m) = only_rehash_method {
                if dirty_m != method_idx {
                    if let Some(existing) = hashes.get(uri) {
                        return existing.content_hash.clone();
                    }
                }
            }
            let mhash = abc_hash::method(abc, method_idx);
            hashes.insert(
                uri.clone(),
                Arc::new(EntityFingerprint {
                    uri: uri.clone(),
                    kind: EntityFingerprintKind::As3Method,
                    content_hash: mhash.clone(),
                }),
            );
            mhash
        };

    let mut cls_hasher = blake3::Hasher::new();
    cls_hasher.update(b"afdec.as3.class.v2:");
    cls_hasher.update(qname.as_bytes());
    cls_hasher.update(&[inst.flags.0]);
    abc_hash::multiname(&mut cls_hasher, &abc.cpool, inst.super_name);
    for &iface in &inst.interfaces {
        abc_hash::multiname(&mut cls_hasher, &abc.cpool, iface);
    }

    // Constructor & cinit hashes
    let iinit_uri = AfdecUri::as3(movie_alias, &qname, Some("constructor".to_owned()));
    let iinit_hash = resolve_method_hash(&iinit_uri, inst.iinit, hashes);
    cls_hasher.update(b"iinit:");
    cls_hasher.update(iinit_hash.as_bytes());

    let cinit_uri = AfdecUri::as3(movie_alias, &qname, Some("cinit".to_owned()));
    let cinit_hash = resolve_method_hash(&cinit_uri, cls.cinit, hashes);
    cls_hasher.update(b"cinit:");
    cls_hasher.update(cinit_hash.as_bytes());

    for (is_static, traits) in [(false, &inst.traits), (true, &cls.traits)] {
        for tr in traits {
            let (tns, lname, ns_idx) = extract_qname_parts(abc, tr.name);
            cls_hasher.update(&[u8::from(is_static), tr.data.kind_nibble(), tr.attr.0]);
            cls_hasher.update(tns.raw_bytes());
            cls_hasher.update(&[0]);
            cls_hasher.update(lname.raw_bytes());
            cls_hasher.update(&[0]);
            cls_hasher.update(&ns_idx.to_le_bytes());

            let collided = name_ns_set
                .get(lname.as_str())
                .is_some_and(|s| s.len() > 1);
            let anchor_name = if collided {
                format!("{lname}@ns{ns_idx}")
            } else {
                lname.as_str().to_owned()
            };

            match tr.data {
                TraitData::Method { method, .. } => {
                    let muri = AfdecUri::as3(movie_alias, &qname, Some(anchor_name));
                    let mhash = resolve_method_hash(&muri, method, hashes);
                    cls_hasher.update(mhash.as_bytes());
                }
                TraitData::Getter { method, .. } => {
                    let get_uri =
                        AfdecUri::as3(movie_alias, &qname, Some(format!("get:{anchor_name}")));
                    let mhash = resolve_method_hash(&get_uri, method, hashes);
                    cls_hasher.update(mhash.as_bytes());
                    let bare_uri = AfdecUri::as3(movie_alias, &qname, Some(anchor_name));
                    if only_rehash_method.is_none() || only_rehash_method == Some(method) {
                        hashes.insert(
                            bare_uri.clone(),
                            Arc::new(EntityFingerprint {
                                uri: bare_uri,
                                kind: EntityFingerprintKind::As3Method,
                                content_hash: mhash,
                            }),
                        );
                    } else {
                        hashes.entry(bare_uri.clone()).or_insert_with(|| {
                            Arc::new(EntityFingerprint {
                                uri: bare_uri,
                                kind: EntityFingerprintKind::As3Method,
                                content_hash: mhash,
                            })
                        });
                    }
                }
                TraitData::Setter { method, .. } => {
                    let set_uri =
                        AfdecUri::as3(movie_alias, &qname, Some(format!("set:{anchor_name}")));
                    let mhash = resolve_method_hash(&set_uri, method, hashes);
                    cls_hasher.update(mhash.as_bytes());
                    let getter =
                        AfdecUri::as3(movie_alias, &qname, Some(format!("get:{anchor_name}")));
                    let bare_uri = AfdecUri::as3(movie_alias, &qname, Some(anchor_name));
                    if !hashes.contains_key(&getter) {
                        hashes.insert(
                            bare_uri.clone(),
                            Arc::new(EntityFingerprint {
                                uri: bare_uri,
                                kind: EntityFingerprintKind::As3Method,
                                content_hash: mhash,
                            }),
                        );
                    } else {
                        hashes.entry(bare_uri.clone()).or_insert_with(|| {
                            Arc::new(EntityFingerprint {
                                uri: bare_uri,
                                kind: EntityFingerprintKind::As3Method,
                                content_hash: mhash,
                            })
                        });
                    }
                }
                TraitData::Function { function, slot_id } => {
                    let muri = AfdecUri::as3(movie_alias, &qname, Some(anchor_name));
                    let mhash = resolve_method_hash(&muri, function, hashes);
                    cls_hasher.update(&slot_id.to_le_bytes());
                    cls_hasher.update(mhash.as_bytes());
                }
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
                    cls_hasher.update(&slot_id.to_le_bytes());
                    abc_hash::multiname(&mut cls_hasher, &abc.cpool, type_name);
                    cls_hasher.update(&[u8::from(vkind.is_some())]);
                    if let Some(vk) = vkind {
                        abc_hash::constant(&mut cls_hasher, &abc.cpool, vk, vindex);
                    }
                }
                TraitData::Class { slot_id, class_idx } => {
                    cls_hasher.update(&slot_id.to_le_bytes());
                    cls_hasher.update(&class_idx.to_le_bytes());
                }
            }
        }
    }

    let cls_uri = AfdecUri::as3(movie_alias, &qname, None);
    hashes.insert(
        cls_uri.clone(),
        Arc::new(EntityFingerprint {
            uri: cls_uri,
            kind: EntityFingerprintKind::As3Class,
            content_hash: cls_hasher.finalize().to_hex().to_string(),
        }),
    );
}

fn detect_avm2_protection_signals(
    abcs: &[AbcFileSnapshot],
    signals: &mut BTreeSet<ProtectionSignal>,
) {
    for abc in abcs {
        for (inst, cls) in abc.instances.iter().zip(abc.classes.iter()) {
            let (ns_uri, cname, _) = extract_qname_parts(abc, inst.name);
            if has_non_printable_chars(ns_uri.as_str()) || has_non_printable_chars(cname.as_str()) {
                signals.insert(ProtectionSignal::NonPrintableIdentifiers);
            }

            for traits in [&inst.traits, &cls.traits] {
                let mut seen: FxHashMap<String, FxHashSet<u32>> = FxHashMap::default();
                for tr in traits {
                    let (_, lname, ns_idx) = extract_qname_parts(abc, tr.name);
                    if has_non_printable_chars(lname.as_str()) {
                        signals.insert(ProtectionSignal::NonPrintableIdentifiers);
                    }
                    let ns_set = seen.entry(lname.as_str().to_owned()).or_default();
                    ns_set.insert(ns_idx);
                    if ns_set.len() > 1 {
                        signals.insert(ProtectionSignal::NsCollision);
                    }
                }
            }
        }
    }
}
