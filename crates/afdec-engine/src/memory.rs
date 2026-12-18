//! Pointer-deduplicated resident memory accounting across CoW [`RevisionSnapshot`](crate::RevisionSnapshot)s
//! and concurrent [`TransactionBuffer`](crate::TransactionBuffer)s, plus zero-`unsafe` process RSS sampling
//! (`docs/review-2026-12-13.md` P0-2).

use crate::engine::WorkspaceState;
use crate::types::WorkspaceMemoryBreakdown;
use afdec_avm2::{
    AbcFileSnapshot, AbcString, ClassInfo, ExceptionInfo, InstanceInfo, MetadataInfo,
    MethodBodySlot, MethodCodeStorage, MethodInfo, MultinameInfo, NamespaceInfo, NsSet, ScriptInfo,
    TraitInfo,
};
use afdec_core::{AfdecUri, CharacterId};
use afdec_graph::{
    EntityFingerprint, FrameLabelEntry, FrameScriptBinding, MovieSnapshot, SymbolEntry,
    TimelineModel, TimelineTrack, TrackKeyframe, WorkspaceGraph, XrefEdge,
};
use afdec_swf::{PayloadSlice, TagPayload, TagSlot, TypedTag};
use rustc_hash::FxHashSet;
use std::mem::size_of;
use std::sync::Arc;

#[derive(Default)]
struct MemoryDeduplicator {
    seen_graphs: FxHashSet<usize>,
    seen_movies: FxHashSet<usize>,
    seen_raw_bufs: FxHashSet<(usize, usize)>,
    seen_owned_slices: FxHashSet<(usize, usize)>,
    seen_typed_tags: FxHashSet<usize>,
    seen_cpools: FxHashSet<usize>,
    seen_base_cpools: FxHashSet<(usize, usize, u32)>,
    seen_abc_methods: FxHashSet<usize>,
    seen_abc_meta: FxHashSet<usize>,
    seen_abc_insts: FxHashSet<usize>,
    seen_abc_classes: FxHashSet<usize>,
    seen_abc_scripts: FxHashSet<usize>,
    seen_abc_bodies: FxHashSet<usize>,
    seen_avm1_cfgs: FxHashSet<usize>,
    seen_timelines: FxHashSet<usize>,
    seen_font_tables: FxHashSet<usize>,
    seen_entity_hash_maps: FxHashSet<usize>,
    seen_entity_fps: FxHashSet<usize>,
    seen_xrefs: FxHashSet<usize>,
    seen_xref_edges: FxHashSet<usize>,
    seen_domains: FxHashSet<usize>,

    shared_raw_swf_bytes: usize,
    exclusive_dirty_bytes: usize,
    semantic_index_bytes: usize,
}

impl MemoryDeduplicator {
    #[inline]
    fn record_raw_slice(&mut self, slice: &[u8]) {
        if !slice.is_empty()
            && self
                .seen_raw_bufs
                .insert((slice.as_ptr() as usize, slice.len()))
        {
            self.shared_raw_swf_bytes = self.shared_raw_swf_bytes.saturating_add(slice.len());
        }
    }

    #[inline]
    fn record_owned_slice(&mut self, slice: &[u8]) {
        if !slice.is_empty()
            && self
                .seen_owned_slices
                .insert((slice.as_ptr() as usize, slice.len()))
        {
            self.exclusive_dirty_bytes = self.exclusive_dirty_bytes.saturating_add(slice.len());
        }
    }

    #[inline]
    fn record_payload_slice(&mut self, ps: &PayloadSlice) {
        if let PayloadSlice::Owned(ref arc_bytes) = *ps {
            self.record_owned_slice(arc_bytes);
        }
    }

    fn visit_graph(&mut self, graph: &WorkspaceGraph) {
        if !self.seen_graphs.insert(std::ptr::from_ref(graph) as usize) {
            return;
        }

        // 1. Global XrefGraph (`Arc`-shared outer graph + `Arc<Vec<XrefEdge>>` per-owner vectors)
        let xref_ptr = Arc::as_ptr(&graph.xref) as usize;
        if self.seen_xrefs.insert(xref_ptr) {
            self.semantic_index_bytes = self
                .semantic_index_bytes
                .saturating_add(graph.xref.owner_count().saturating_mul(64));
            for edge in graph.xref.all_edges() {
                if self.seen_xref_edges.insert(std::ptr::from_ref(edge) as usize) {
                    let hint_len = edge.location_hint.as_ref().map_or(0, String::len);
                    self.semantic_index_bytes = self
                        .semantic_index_bytes
                        .saturating_add(size_of::<XrefEdge>().saturating_add(hint_len));
                }
            }
        }

        // 2. Global ApplicationDomainIndex (`Arc`-shared across revisions when structure unchanged)
        let dom_ptr = Arc::as_ptr(&graph.app_domains) as usize;
        if self.seen_domains.insert(dom_ptr) {
            self.semantic_index_bytes = self
                .semantic_index_bytes
                .saturating_add(graph.app_domains.class_count().saturating_mul(256));
        }

        // 3. Per-movie snapshots (`Arc<MovieSnapshot>`)
        for movie_arc in graph.movies.values() {
            self.visit_movie(movie_arc);
        }
    }

    fn visit_movie(&mut self, movie_arc: &Arc<MovieSnapshot>) {
        if !self.seen_movies.insert(Arc::as_ptr(movie_arc) as usize) {
            return;
        }
        let movie = movie_arc.as_ref();

        // Shared raw uncompressed SWF backing buffer (deduplicated by underlying slice pointer!)
        self.record_raw_slice(movie.container.raw.as_slice());

        if let Some(ref trailing) = movie.container.trailing_bytes {
            self.record_payload_slice(trailing);
        }

        // Root & nested DefineSprite tag slots (deduplicated by `Arc<TypedTag>` & owned buffer pointers)
        self.visit_tag_slots(&movie.container.tags);

        // AVM2 ABC snapshots (shared backing bytes, BasePool + AppendOverlay, and `Arc<MethodBodySlot>`)
        for abc in &movie.abcs {
            self.visit_abc(abc);
        }

        // AVM1 clusters (deduplicate `Arc<Avm1Cfg>` across CoW clones)
        for cl in &movie.avm1_clusters {
            self.semantic_index_bytes = self
                .semantic_index_bytes
                .saturating_add(cl.member_slots.len().saturating_mul(4))
                .saturating_add(cl.entries.len().saturating_mul(48));
            if let Some(ref cfg_arc) = cl.cfg {
                if self.seen_avm1_cfgs.insert(Arc::as_ptr(cfg_arc) as usize) {
                    self.semantic_index_bytes = self
                        .semantic_index_bytes
                        .saturating_add((cl.total_len as usize).min(65_536));
                }
            }
        }

        // Symbol tables & linkage maps owned directly by this `MovieSnapshot` instance
        let sym_entry_bytes = size_of::<CharacterId>() + size_of::<SymbolEntry>() + 8;
        self.semantic_index_bytes = self
            .semantic_index_bytes
            .saturating_add(movie.symbols.len().saturating_mul(sym_entry_bytes))
            .saturating_add(movie.scaling_grids.len().saturating_mul(24))
            .saturating_add(
                movie
                    .as3_symbol_bindings
                    .values()
                    .map(|s| 24 + s.len())
                    .sum::<usize>(),
            )
            .saturating_add(
                movie
                    .as2_exports
                    .values()
                    .map(|v| 24 + v.iter().map(|s| 24 + s.len()).sum::<usize>())
                    .sum::<usize>(),
            )
            .saturating_add(
                movie
                    .imports
                    .values()
                    .map(|(u, n)| 32 + u.len() + n.len())
                    .sum::<usize>(),
            )
            .saturating_add(movie.as2_units.len().saturating_mul(128));

        // `Arc`-shared `timelines` map
        if self
            .seen_timelines
            .insert(Arc::as_ptr(&movie.timelines) as usize)
        {
            for tl in movie.timelines.values() {
                self.semantic_index_bytes = self
                    .semantic_index_bytes
                    .saturating_add(estimate_timeline_bytes(tl));
            }
        }

        // `Arc`-shared `font_code_tables`
        if self
            .seen_font_tables
            .insert(Arc::as_ptr(&movie.font_code_tables) as usize)
        {
            for table in movie.font_code_tables.values() {
                self.semantic_index_bytes = self
                    .semantic_index_bytes
                    .saturating_add(24 + table.len().saturating_mul(size_of::<u16>()));
            }
        }

        // `Arc`-shared `entity_hashes` outer table + individually `Arc`-shared `EntityFingerprint` entries
        if self
            .seen_entity_hash_maps
            .insert(Arc::as_ptr(&movie.entity_hashes) as usize)
        {
            let bucket_bytes = size_of::<AfdecUri>() + size_of::<usize>() + 8;
            self.semantic_index_bytes = self
                .semantic_index_bytes
                .saturating_add(movie.entity_hashes.len().saturating_mul(bucket_bytes));
            for fp_arc in movie.entity_hashes.values() {
                if self
                    .seen_entity_fps
                    .insert(Arc::as_ptr(fp_arc) as usize)
                {
                    let fp_bytes = size_of::<EntityFingerprint>()
                        .saturating_add(fp_arc.content_hash.len())
                        .saturating_add(fp_arc.uri.movie.len());
                    self.semantic_index_bytes =
                        self.semantic_index_bytes.saturating_add(fp_bytes);
                }
            }
        }
    }

    fn visit_tag_slots(&mut self, slots: &[TagSlot]) {
        for slot in slots {
            match &slot.payload {
                TagPayload::Opaque { owned, .. } => {
                    if let Some(ref arc_bytes) = owned {
                        self.record_owned_slice(arc_bytes);
                    }
                }
                TagPayload::Parsed(typed_arc) => {
                    if !self
                        .seen_typed_tags
                        .insert(Arc::as_ptr(typed_arc) as usize)
                    {
                        continue;
                    }
                    self.visit_typed_tag(slot, typed_arc);
                }
            }
        }
    }

    fn visit_typed_tag(&mut self, slot: &TagSlot, typed: &TypedTag) {
        let mut has_payload_slice = true;
        match typed {
            TypedTag::DefineShape(s) => self.record_payload_slice(&s.shape_with_style),
            TypedTag::DefineMorphShape(m) => self.record_payload_slice(&m.morph_data),
            TypedTag::DefineFont(f) => self.record_payload_slice(&f.glyph_shapes_data),
            TypedTag::DefineFont2(f) => self.record_payload_slice(&f.glyph_shapes_data),
            TypedTag::DefineSprite(sp) => {
                if let Some(ref tb) = sp.trailing_bytes {
                    self.record_payload_slice(tb);
                }
                self.visit_tag_slots(&sp.sub_tags);
            }
            TypedTag::DefineButton(b) => self.record_payload_slice(&b.actions),
            TypedTag::DefineButton2(b) => {
                for act in &b.actions {
                    self.record_payload_slice(&act.action_bytes);
                }
            }
            TypedTag::PlaceObject2(p) => {
                if let Some(ref ca) = p.clip_actions {
                    for rec in &ca.records {
                        self.record_payload_slice(&rec.action_bytes);
                    }
                } else {
                    has_payload_slice = false;
                }
            }
            TypedTag::PlaceObject3(p) => {
                if let Some(ref ca) = p.clip_actions {
                    for rec in &ca.records {
                        self.record_payload_slice(&rec.action_bytes);
                    }
                } else {
                    has_payload_slice = false;
                }
            }
            TypedTag::PlaceObject4(p) => {
                let mut recorded = false;
                if let Some(ref ca) = p.base.clip_actions {
                    for rec in &ca.records {
                        self.record_payload_slice(&rec.action_bytes);
                        recorded = true;
                    }
                }
                if let Some(ref amf) = p.amf_data {
                    self.record_payload_slice(amf);
                    recorded = true;
                }
                if !recorded {
                    has_payload_slice = false;
                }
            }
            TypedTag::DefineBinaryData(b) => self.record_payload_slice(&b.data),
            TypedTag::JpegTables(ps) => self.record_payload_slice(ps),
            TypedTag::DefineBits(b) => self.record_payload_slice(&b.jpeg_data),
            TypedTag::DefineBitsJpeg2(b) => self.record_payload_slice(&b.image_data),
            TypedTag::DefineBitsJpeg3(b) => {
                self.record_payload_slice(&b.image_data);
                self.record_payload_slice(&b.bitmap_alpha_data);
            }
            TypedTag::DefineBitsJpeg4(b) => {
                self.record_payload_slice(&b.image_data);
                self.record_payload_slice(&b.bitmap_alpha_data);
            }
            TypedTag::DefineBitsLossless(b) => self.record_payload_slice(&b.zlib_bitmap_data),
            TypedTag::DoAction(ps) => self.record_payload_slice(ps),
            TypedTag::DoInitAction(a) => self.record_payload_slice(&a.actions),
            TypedTag::DoAbc(ps) => self.record_payload_slice(ps),
            TypedTag::DoAbc2(d) => self.record_payload_slice(&d.abc_data),
            _ => {
                has_payload_slice = false;
            }
        }
        if !has_payload_slice && (slot.dirty || slot.origin.is_none()) {
            self.exclusive_dirty_bytes = self
                .exclusive_dirty_bytes
                .saturating_add(size_of::<TypedTag>());
        }
    }

    fn visit_abc(&mut self, abc: &AbcFileSnapshot) {
        // Deduplicate ABC backing buffer (usually identical pointer to `SwfContainer.raw`)
        self.record_raw_slice(&abc.backing_bytes);

        let cpool = &abc.cpool;
        let backing_key = (
            abc.backing_bytes.as_ptr() as usize,
            abc.backing_bytes.len(),
            abc.abc_id.0,
        );
        if self.seen_base_cpools.insert(backing_key) {
            let base_cpool_bytes = (cpool.orig_int_count() as usize * 8)
                .saturating_add(cpool.orig_uint_count() as usize * 8)
                .saturating_add(cpool.orig_double_count() as usize * 16)
                .saturating_add(
                    cpool.orig_string_count() as usize * (size_of::<AbcString>() + 16),
                )
                .saturating_add(
                    cpool.orig_ns_count() as usize * (size_of::<NamespaceInfo>() + 8),
                )
                .saturating_add(cpool.orig_ns_set_count() as usize * (size_of::<NsSet>() + 16))
                .saturating_add(
                    cpool.orig_multiname_count() as usize * (size_of::<MultinameInfo>() + 8),
                );
            self.semantic_index_bytes =
                self.semantic_index_bytes.saturating_add(base_cpool_bytes);
        }

        // Appended constant-pool overlay entries -> `exclusive_dirty_bytes`
        if self.seen_cpools.insert(Arc::as_ptr(cpool) as usize) && cpool.is_appended() {
            let add_ints = cpool.int_len().saturating_sub(cpool.orig_int_count()) as usize;
            let add_uints = cpool.uint_len().saturating_sub(cpool.orig_uint_count()) as usize;
            let add_doubles =
                cpool.double_len().saturating_sub(cpool.orig_double_count()) as usize;
            let add_ns = cpool
                .namespace_len()
                .saturating_sub(cpool.orig_ns_count()) as usize;
            let add_mn = cpool
                .multiname_len()
                .saturating_sub(cpool.orig_multiname_count()) as usize;

            self.exclusive_dirty_bytes = self
                .exclusive_dirty_bytes
                .saturating_add(add_ints.saturating_mul(8))
                .saturating_add(add_uints.saturating_mul(8))
                .saturating_add(add_doubles.saturating_mul(16))
                .saturating_add(add_ns.saturating_mul(size_of::<NamespaceInfo>() + 8))
                .saturating_add(add_mn.saturating_mul(size_of::<MultinameInfo>() + 8));

            for sidx in (cpool.orig_string_count() + 1)..=cpool.string_len() {
                if let Ok(Some(s)) = cpool.get_string(sidx) {
                    self.record_owned_slice(s.raw_bytes());
                    self.exclusive_dirty_bytes = self
                        .exclusive_dirty_bytes
                        .saturating_add(size_of::<AbcString>());
                }
            }
            for nset_idx in (cpool.orig_ns_set_count() + 1)..=cpool.ns_set_len() {
                if let Ok(Some(ns_set)) = cpool.get_ns_set(nset_idx) {
                    self.exclusive_dirty_bytes = self
                        .exclusive_dirty_bytes
                        .saturating_add(size_of::<NsSet>())
                        .saturating_add(ns_set.as_slice().len().saturating_mul(4));
                }
            }
        }

        // Structural ABC `Arc` tables (`methods`, `metadata`, `instances`, `classes`, `scripts`, `bodies`)
        for m in &abc.methods {
            if self.seen_abc_methods.insert(Arc::as_ptr(m) as usize) {
                self.semantic_index_bytes = self
                    .semantic_index_bytes
                    .saturating_add(size_of::<MethodInfo>())
                    .saturating_add(m.param_types.len().saturating_mul(4));
            }
        }
        for md in &abc.metadata {
            if self.seen_abc_meta.insert(Arc::as_ptr(md) as usize) {
                self.semantic_index_bytes = self
                    .semantic_index_bytes
                    .saturating_add(size_of::<MetadataInfo>())
                    .saturating_add(md.items.len().saturating_mul(8));
            }
        }
        for inst in &abc.instances {
            if self.seen_abc_insts.insert(Arc::as_ptr(inst) as usize) {
                self.semantic_index_bytes = self
                    .semantic_index_bytes
                    .saturating_add(size_of::<InstanceInfo>())
                    .saturating_add(inst.traits.len().saturating_mul(size_of::<TraitInfo>()));
            }
        }
        for cls in &abc.classes {
            if self.seen_abc_classes.insert(Arc::as_ptr(cls) as usize) {
                self.semantic_index_bytes = self
                    .semantic_index_bytes
                    .saturating_add(size_of::<ClassInfo>())
                    .saturating_add(cls.traits.len().saturating_mul(size_of::<TraitInfo>()));
            }
        }
        for sc in &abc.scripts {
            if self.seen_abc_scripts.insert(Arc::as_ptr(sc) as usize) {
                self.semantic_index_bytes = self
                    .semantic_index_bytes
                    .saturating_add(size_of::<ScriptInfo>())
                    .saturating_add(sc.traits.len().saturating_mul(size_of::<TraitInfo>()));
            }
        }
        for body in &abc.bodies {
            if self.seen_abc_bodies.insert(Arc::as_ptr(body) as usize) {
                self.semantic_index_bytes = self
                    .semantic_index_bytes
                    .saturating_add(size_of::<MethodBodySlot>())
                    .saturating_add(
                        body.exceptions
                            .len()
                            .saturating_mul(size_of::<ExceptionInfo>()),
                    )
                    .saturating_add(body.traits.len().saturating_mul(size_of::<TraitInfo>()));
                if let MethodCodeStorage::Compiled(ref compiled_bytes) = body.code {
                    self.record_owned_slice(compiled_bytes);
                }
            }
        }
    }
}

fn estimate_timeline_bytes(tl: &TimelineModel) -> usize {
    let mut bytes = size_of::<TimelineModel>()
        .saturating_add(tl.labels.len().saturating_mul(size_of::<FrameLabelEntry>() + 16))
        .saturating_add(
            tl.frame_scripts
                .len()
                .saturating_mul(size_of::<FrameScriptBinding>()),
        );
    for tr in &tl.tracks {
        bytes = bytes
            .saturating_add(size_of::<TimelineTrack>())
            .saturating_add(tr.keyframes.len().saturating_mul(size_of::<TrackKeyframe>()));
    }
    bytes
}

/// Computes the exact pointer-deduplicated [`WorkspaceMemoryBreakdown`] across all resident
/// [`RevisionSnapshot`](crate::RevisionSnapshot)s and uncommitted [`TransactionBuffer`](crate::TransactionBuffer)s
/// in `state`.
pub(crate) fn compute_workspace_memory_breakdown(
    state: &WorkspaceState,
    render_cache_bytes: usize,
) -> WorkspaceMemoryBreakdown {
    let mut dedup = MemoryDeduplicator::default();
    for snap in state.revisions.values() {
        dedup.visit_graph(&snap.graph);
    }
    for tx in state.transactions.values() {
        dedup.visit_graph(&tx.staged_graph);
    }
    WorkspaceMemoryBreakdown {
        shared_raw_swf_bytes: dedup.shared_raw_swf_bytes,
        exclusive_dirty_bytes: dedup.exclusive_dirty_bytes,
        semantic_index_bytes: dedup.semantic_index_bytes,
        render_cache_bytes,
    }
}

/// Samples the current OS process Resident Set Size (RSS) in bytes using strictly safe Rust
/// (`#![forbid(unsafe_code)]`) and zero external dependencies:
/// - **Linux**: parses `VmRSS:` (KiB * 1024) from `/proc/self/status`, falling back to `/proc/self/statm`.
/// - **macOS**: executes `ps -o rss= -p <pid>` and converts KiB * 1024.
/// - **Other platforms / failure**: gracefully returns `None`.
pub fn sample_process_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(tok) = rest.split_whitespace().next() {
                        if let Ok(kib) = tok.parse::<u64>() {
                            return kib.checked_mul(1024);
                        }
                    }
                }
            }
        }
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            if let Some(resident_pages_str) = statm.split_whitespace().nth(1) {
                if let Ok(pages) = resident_pages_str.parse::<u64>() {
                    return pages.checked_mul(4096);
                }
            }
        }
        None
    }

    #[cfg(target_os = "macos")]
    {
        let pid = std::process::id().to_string();
        let output = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let text = std::str::from_utf8(&output.stdout).ok()?;
        let kib: u64 = text.trim().parse().ok()?;
        kib.checked_mul(1024)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}
