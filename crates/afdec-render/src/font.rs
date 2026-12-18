//! Embedded SWF font (`DefineFont`/`DefineFont2`/`DefineFont3`) outline extraction, host system
//! CJK/Latin TrueType/OpenType font discovery (`ttf-parser` + `ab_glyph`), `DefineText1/2` static
//! text rendering, and `DefineEditText` dynamic text layout, rendering, and overflow measurement.

use crate::types::RenderCacheBudget;
use afdec_core::{CharacterId, Matrix2D, MovieId, RectPx, Rgba};
use afdec_graph::MovieSnapshot;
use afdec_swf::tag::{DefineEditTextTag, DefineTextTag};
use afdec_swf::{PayloadSlice, SwfCodepage, TagPayload, TypedTag};
use afdec_vg::{extract_glyph_contours, QuadEdgeI32, TextAlign};
use rustc_hash::FxHashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use tiny_skia::{
    Color, FillRule, Mask, Paint, Path as SkiaPath, PathBuilder, Pixmap, Point as SkiaPoint,
    Rect as SkiaRect, Stroke, Transform,
};

#[derive(Debug, Clone)]
struct CachedGlyphPathEntry {
    path: Option<Arc<SkiaPath>>,
    heap_bytes: usize,
    last_used_tick: u64,
}

#[inline]
fn estimate_skia_path_bytes(verb_count: usize, point_count: usize) -> usize {
    std::mem::size_of::<SkiaPath>()
        + verb_count
        + point_count * std::mem::size_of::<SkiaPoint>()
}

// ============================================================================
// Embedded SWF Font Cache (DefineFont / DefineFont2 / DefineFont3)
// ============================================================================

#[derive(Debug)]
pub struct EmbeddedFont {
    pub em_square: f32,
    pub font_name: String,
    pub bold: bool,
    pub italic: bool,
    pub code_to_glyph: FxHashMap<u16, usize>,
    pub char_to_glyph: FxHashMap<char, usize>,
    pub glyph_to_code: Vec<u16>,
    pub glyph_to_char: Vec<Option<char>>,
    pub advances_em: Vec<f32>,
    pub ascent_em: f32,
    pub descent_em: f32,
    pub leading_em: f32,
    pub kerning_em: FxHashMap<(u16, u16), f32>,
    pub char_kerning_em: FxHashMap<(char, char), f32>,
    glyph_shapes: PayloadSlice,
    glyph_ranges: Vec<(usize, usize)>,
    glyph_paths: FxHashMap<usize, CachedGlyphPathEntry>,
    access_clock: u64,
}

impl EmbeddedFont {
    /// Lazily extracts and caches the normalized `1.0`-EM outline path for `glyph_idx`.
    pub fn glyph_path(&mut self, glyph_idx: usize, raw_swf: &[u8]) -> Option<Arc<SkiaPath>> {
        self.access_clock = self.access_clock.wrapping_add(1);
        let tick = self.access_clock;
        if let Some(cached) = self.glyph_paths.get_mut(&glyph_idx) {
            cached.last_used_tick = tick;
            return cached.path.clone();
        }
        let built = self.glyph_ranges.get(glyph_idx).and_then(|&(start, end)| {
            let shapes = self.glyph_shapes.as_slice(raw_swf);
            let slice = shapes.get(start..end)?;
            if slice.is_empty() {
                return None;
            }
            let contours = extract_glyph_contours(slice).ok()?;
            build_normalized_glyph_path(&contours, self.em_square)
                .map(|(p, bytes)| (Arc::new(p), bytes))
        });
        let (path, heap_bytes) = match built {
            Some((p, b)) => (Some(p), b),
            None => (None, 0),
        };
        self.glyph_paths.insert(
            glyph_idx,
            CachedGlyphPathEntry {
                path: path.clone(),
                heap_bytes,
                last_used_tick: tick,
            },
        );
        path
    }

    #[inline]
    pub fn cached_glyph_count(&self) -> usize {
        self.glyph_paths.len()
    }

    pub fn glyph_cache_bytes(&self) -> usize {
        if self.glyph_paths.capacity() == 0 {
            return 0;
        }
        let table = self.glyph_paths.capacity() * std::mem::size_of::<(usize, CachedGlyphPathEntry)>();
        let paths: usize = self.glyph_paths.values().map(|e| e.heap_bytes).sum();
        table + paths
    }

    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.font_name.capacity()
            + self.code_to_glyph.capacity() * std::mem::size_of::<(u16, usize)>()
            + self.char_to_glyph.capacity() * std::mem::size_of::<(char, usize)>()
            + self.glyph_to_code.capacity() * std::mem::size_of::<u16>()
            + self.glyph_to_char.capacity() * std::mem::size_of::<Option<char>>()
            + self.advances_em.capacity() * std::mem::size_of::<f32>()
            + self.kerning_em.capacity() * std::mem::size_of::<((u16, u16), f32)>()
            + self.char_kerning_em.capacity() * std::mem::size_of::<((char, char), f32)>()
            + self.glyph_ranges.capacity() * std::mem::size_of::<(usize, usize)>()
    }

    #[inline]
    pub fn glyph_index_for_char(&self, ch: char) -> Option<usize> {
        if let Some(&idx) = self.char_to_glyph.get(&ch) {
            return Some(idx);
        }
        let code = u16::try_from(ch as u32).ok()?;
        self.code_to_glyph.get(&code).copied()
    }

    #[inline]
    pub fn char_for_glyph_index(&self, glyph_idx: usize) -> Option<char> {
        if let Some(&Some(ch)) = self.glyph_to_char.get(glyph_idx) {
            return Some(ch);
        }
        let &code = self.glyph_to_code.get(glyph_idx)?;
        char::from_u32(u32::from(code))
    }

    #[inline]
    pub fn advance_em(&self, glyph_idx: usize) -> Option<f32> {
        self.advances_em.get(glyph_idx).copied()
    }

    #[inline]
    pub fn kerning_em(&self, c1: char, c2: char) -> f32 {
        if let Some(&adj) = self.char_kerning_em.get(&(c1, c2)) {
            return adj;
        }
        let (Ok(k1), Ok(k2)) = (u16::try_from(c1 as u32), u16::try_from(c2 as u32)) else {
            return 0.0;
        };
        self.kerning_em.get(&(k1, k2)).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn has_embedded_outlines(&self) -> bool {
        !self.glyph_ranges.is_empty()
    }
}

/// Per-renderer cache of parsed SWF embedded fonts keyed by `(MovieId, CharacterId)`.
#[derive(Debug, Default)]
pub struct EmbeddedFontCache {
    fonts: FxHashMap<(MovieId, CharacterId), Option<EmbeddedFont>>,
}

impl EmbeddedFontCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a mutable reference to the lazily parsed [`EmbeddedFont`], if `font_id` is defined.
    pub fn get_or_load(
        &mut self,
        movie: &MovieSnapshot,
        font_id: CharacterId,
    ) -> Option<&mut EmbeddedFont> {
        let key = (movie.movie_id, font_id);
        self.fonts
            .entry(key)
            .or_insert_with(|| load_embedded_font(movie, font_id))
            .as_mut()
    }

    pub fn glyph_entry_count(&self) -> usize {
        self.fonts
            .values()
            .flatten()
            .map(EmbeddedFont::cached_glyph_count)
            .sum()
    }

    pub fn glyph_cache_bytes(&self) -> usize {
        self.fonts
            .values()
            .flatten()
            .map(EmbeddedFont::glyph_cache_bytes)
            .sum()
    }

    pub fn metadata_bytes(&self) -> usize {
        if self.fonts.capacity() == 0 {
            return 0;
        }
        let table = self.fonts.capacity()
            * std::mem::size_of::<((MovieId, CharacterId), Option<EmbeddedFont>)>();
        let entries: usize = self
            .fonts
            .values()
            .flatten()
            .map(EmbeddedFont::metadata_bytes)
            .sum();
        table + entries
    }

    pub fn enforce_max_glyph_entries(&mut self, max_entries: usize) {
        if max_entries == 0 {
            for ef in self.fonts.values_mut().flatten() {
                ef.glyph_paths = FxHashMap::default();
            }
            return;
        }
        let total = self.glyph_entry_count();
        if total <= max_entries {
            return;
        }
        let mut all_keys: Vec<((MovieId, CharacterId), usize, u64)> = Vec::with_capacity(total);
        for (&fkey, opt_ef) in &self.fonts {
            if let Some(ref ef) = opt_ef {
                for (&gidx, entry) in &ef.glyph_paths {
                    all_keys.push((fkey, gidx, entry.last_used_tick));
                }
            }
        }
        all_keys.sort_by(|a, b| {
            a.2.cmp(&b.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        let to_evict = total - max_entries;
        for (fkey, gidx, _) in all_keys.into_iter().take(to_evict) {
            if let Some(Some(ef)) = self.fonts.get_mut(&fkey) {
                ef.glyph_paths.remove(&gidx);
            }
        }
        for ef in self.fonts.values_mut().flatten() {
            if ef.glyph_paths.is_empty() {
                ef.glyph_paths = FxHashMap::default();
            } else if ef.glyph_paths.capacity() > ef.glyph_paths.len().saturating_mul(2) {
                ef.glyph_paths.shrink_to_fit();
            }
        }
    }

    /// Evicts cached embedded SWF fonts belonging to `movie_id`.
    pub fn invalidate_movie(&mut self, movie_id: MovieId) {
        self.fonts.retain(|&(mid, _), _| mid != movie_id);
        if self.fonts.is_empty() {
            self.fonts = FxHashMap::default();
        }
    }
}

fn load_embedded_font(movie: &MovieSnapshot, font_id: CharacterId) -> Option<EmbeddedFont> {
    let entry = movie.symbols.get(&font_id)?;
    let slot = movie.container.tags.get(entry.tag_index)?;
    let raw = movie.container.raw.as_slice();

    let TagPayload::Parsed(ref typed) = slot.payload else {
        return None;
    };

    match &**typed {
        TypedTag::DefineFont(f) => {
            let em_square = 1024.0f32;
            let shapes_len = f.glyph_shapes_data.as_slice(raw).len();
            let base = usize::from(*f.offset_table.first().unwrap_or(&0));
            let mut glyph_ranges = Vec::with_capacity(f.offset_table.len());
            for (i, &off) in f.offset_table.iter().enumerate() {
                let start = (usize::from(off)).saturating_sub(base).min(shapes_len);
                let end = f
                    .offset_table
                    .get(i + 1)
                    .map(|&next| usize::from(next).saturating_sub(base))
                    .unwrap_or(shapes_len)
                    .min(shapes_len);
                if end >= start {
                    glyph_ranges.push((start, end));
                } else {
                    glyph_ranges.push((0, 0));
                }
            }

            let glyph_to_code = movie
                .font_code_tables
                .get(&font_id)
                .cloned()
                .unwrap_or_default();
            let (font_cp, is_legacy_coded) = detect_define_font_info_codepage(movie, font_id);
            let mut code_to_glyph = FxHashMap::default();
            let mut char_to_glyph = FxHashMap::default();
            let mut glyph_to_char = Vec::with_capacity(glyph_to_code.len());
            for (idx, &code) in glyph_to_code.iter().enumerate() {
                code_to_glyph.entry(code).or_insert(idx);
                let decoded_ch = font_cp.decode_font_code_u16(code, is_legacy_coded);
                if let Some(ch) = decoded_ch {
                    char_to_glyph.entry(ch).or_insert(idx);
                }
                if let Some(bmp_ch) = char::from_u32(u32::from(code)) {
                    char_to_glyph.entry(bmp_ch).or_insert(idx);
                }
                glyph_to_char.push(decoded_ch);
            }
            let font_name = movie
                .font_names
                .get(&font_id)
                .cloned()
                .unwrap_or_default();

            Some(EmbeddedFont {
                em_square,
                font_name,
                bold: false,
                italic: false,
                code_to_glyph,
                char_to_glyph,
                glyph_to_code,
                glyph_to_char,
                advances_em: Vec::new(),
                ascent_em: 0.85,
                descent_em: 0.15,
                leading_em: 0.0,
                kerning_em: FxHashMap::default(),
                char_kerning_em: FxHashMap::default(),
                glyph_shapes: f.glyph_shapes_data.clone(),
                glyph_ranges,
                glyph_paths: FxHashMap::default(),
                access_clock: 0,
            })
        }
        TypedTag::DefineFont2(f) => {
            let em_square = if f.is_v3 { 20480.0f32 } else { 1024.0f32 };
            let shapes_len = f.glyph_shapes_data.as_slice(raw).len();
            let ng = usize::from(f.num_glyphs);
            let entry_bytes = if (f.flags & 0x08) != 0 { 4usize } else { 2usize };
            let header_tbl_bytes = (ng + 1) * entry_bytes;
            let base = (f.code_table_offset as usize)
                .checked_sub(shapes_len)
                .unwrap_or_else(|| {
                    f.offset_table
                        .first()
                        .map(|&o| (o as usize).min(header_tbl_bytes))
                        .unwrap_or(header_tbl_bytes)
                });

            let mut glyph_ranges = Vec::with_capacity(f.offset_table.len());
            for (i, &off) in f.offset_table.iter().enumerate() {
                let start = (off as usize).saturating_sub(base).min(shapes_len);
                let raw_end = f
                    .offset_table
                    .get(i + 1)
                    .copied()
                    .unwrap_or(f.code_table_offset) as usize;
                let end = raw_end.saturating_sub(base).min(shapes_len);
                if end >= start {
                    glyph_ranges.push((start, end));
                } else {
                    glyph_ranges.push((0, 0));
                }
            }

            let glyph_to_code = if !f.code_table.is_empty() {
                f.code_table.clone()
            } else {
                movie
                    .font_code_tables
                    .get(&font_id)
                    .cloned()
                    .unwrap_or_default()
            };
            let font_cp = if (f.flags & 0x40) != 0 {
                SwfCodepage::ShiftJis
            } else {
                SwfCodepage::from_language_code(f.language_code).unwrap_or(movie.legacy_codepage)
            };
            // DefineFont2 flags: 0x40 = ShiftJIS, 0x20 = Unicode, 0x10 = ANSI
            let is_legacy_coded = (f.flags & 0x50) != 0
                || (movie.container.header.version <= 5 && (f.flags & 0x20) == 0);
            let mut code_to_glyph = FxHashMap::default();
            let mut char_to_glyph = FxHashMap::default();
            let mut glyph_to_char = Vec::with_capacity(glyph_to_code.len());
            for (idx, &code) in glyph_to_code.iter().enumerate() {
                code_to_glyph.entry(code).or_insert(idx);
                let decoded_ch = font_cp.decode_font_code_u16(code, is_legacy_coded);
                if let Some(ch) = decoded_ch {
                    char_to_glyph.entry(ch).or_insert(idx);
                }
                if let Some(bmp_ch) = char::from_u32(u32::from(code)) {
                    char_to_glyph.entry(bmp_ch).or_insert(idx);
                }
                glyph_to_char.push(decoded_ch);
            }

            let font_name = movie
                .font_names
                .get(&font_id)
                .cloned()
                .unwrap_or_else(|| decode_font_name_bytes(&f.font_name_bytes, font_cp));

            let (advances_em, ascent_em, descent_em, leading_em, kerning_em, char_kerning_em) =
                if let Some(ref lay) = f.layout {
                    let adv: Vec<f32> = lay
                        .advance_table
                        .iter()
                        .map(|&a| f32::from(a) / em_square)
                        .collect();
                    let asc = (f32::from(lay.ascent) / em_square).max(0.0);
                    let desc = (f32::from(lay.descent) / em_square).abs();
                    let lead = f32::from(lay.leading) / em_square;
                    let mut kern = FxHashMap::default();
                    let mut char_kern = FxHashMap::default();
                    for kr in &lay.kerning_table {
                        let adj = f32::from(kr.adjustment) / em_square;
                        kern.insert((kr.code1, kr.code2), adj);
                        if let (Some(c1), Some(c2)) = (
                            font_cp.decode_font_code_u16(kr.code1, is_legacy_coded),
                            font_cp.decode_font_code_u16(kr.code2, is_legacy_coded),
                        ) {
                            char_kern.insert((c1, c2), adj);
                        }
                    }
                    let (asc, desc) = if asc + desc < 0.1 {
                        (0.85, 0.15)
                    } else {
                        (asc, desc)
                    };
                    (adv, asc, desc, lead, kern, char_kern)
                } else {
                    (
                        Vec::new(),
                        0.85,
                        0.15,
                        0.0,
                        FxHashMap::default(),
                        FxHashMap::default(),
                    )
                };

            Some(EmbeddedFont {
                em_square,
                font_name,
                bold: (f.flags & 0x01) != 0,
                italic: (f.flags & 0x02) != 0,
                code_to_glyph,
                char_to_glyph,
                glyph_to_code,
                glyph_to_char,
                advances_em,
                ascent_em,
                descent_em,
                leading_em,
                kerning_em,
                char_kerning_em,
                glyph_shapes: f.glyph_shapes_data.clone(),
                glyph_ranges,
                glyph_paths: FxHashMap::default(),
                access_clock: 0,
            })
        }
        _ => None,
    }
}

fn detect_define_font_info_codepage(movie: &MovieSnapshot, font_id: CharacterId) -> (SwfCodepage, bool) {
    for slot in &movie.container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::DefineFontInfo(ref fi) = **typed {
                if fi.font_id == font_id {
                    // DefineFontInfo flags: 0x20 = SmallText, 0x10 = ShiftJIS, 0x08 = ANSI
                    let cp = if (fi.flags & 0x10) != 0 {
                        SwfCodepage::ShiftJis
                    } else {
                        fi.language_code
                            .and_then(SwfCodepage::from_language_code)
                            .unwrap_or(movie.legacy_codepage)
                    };
                    let is_legacy =
                        (fi.flags & 0x18) != 0 || movie.container.header.version <= 5;
                    return (cp, is_legacy);
                }
            }
        }
    }
    (movie.legacy_codepage, movie.container.header.version <= 5)
}

fn decode_font_name_bytes(bytes: &[u8], codepage: SwfCodepage) -> String {
    let trimmed = match bytes.iter().position(|&b| b == 0) {
        Some(pos) => &bytes[..pos],
        None => bytes,
    };
    codepage.decode_display(trimmed).trim().to_owned()
}

fn build_normalized_glyph_path(
    contours: &[afdec_vg::ContourWithHoles],
    em_square: f32,
) -> Option<(SkiaPath, usize)> {
    if contours.is_empty() || em_square <= 0.0 {
        return None;
    }
    let inv_em = 1.0 / em_square;
    let mut pb = PathBuilder::new();
    let mut has_edges = false;
    let mut verbs = 0usize;
    let mut points = 0usize;

    let mut append_ring = |edges: &[QuadEdgeI32]| {
        if edges.is_empty() {
            return;
        }
        has_edges = true;
        let s = edges[0].start();
        pb.move_to(s.0 as f32 * inv_em, s.1 as f32 * inv_em);
        verbs += 1;
        points += 1;
        for &e in edges {
            match e {
                QuadEdgeI32::Line { p1, .. } => {
                    pb.line_to(p1.0 as f32 * inv_em, p1.1 as f32 * inv_em);
                    verbs += 1;
                    points += 1;
                }
                QuadEdgeI32::Quad { ctrl, p1, .. } => {
                    pb.quad_to(
                        ctrl.0 as f32 * inv_em,
                        ctrl.1 as f32 * inv_em,
                        p1.0 as f32 * inv_em,
                        p1.1 as f32 * inv_em,
                    );
                    verbs += 1;
                    points += 2;
                }
            }
        }
        pb.close();
        verbs += 1;
    };

    for ch in contours {
        append_ring(&ch.outer);
        for hole in &ch.holes {
            append_ring(hole);
        }
    }

    if !has_edges {
        return None;
    }
    pb.finish()
        .map(|p| (p, estimate_skia_path_bytes(verbs, points)))
}

// ============================================================================
// Host System Font Registry & Outline Cache (`ttf-parser` + `ab_glyph`)
// ============================================================================

// A collection may have several faces, all sharing the same outline data.
// Keep the file off the heap until a visible glyph actually needs its outlines,
// and support thread-safe unloading & transparent on-demand re-reading under memory budgets.
#[derive(Debug)]
enum OutlineLoadState {
    Unloaded,
    Loaded(Arc<[u8]>),
    Failed,
}

#[derive(Debug)]
struct SystemFontFile {
    path: &'static Path,
    state: RwLock<OutlineLoadState>,
    last_access_tick: AtomicU64,
}

impl SystemFontFile {
    fn new(path: &'static Path) -> Self {
        Self {
            path,
            state: RwLock::new(OutlineLoadState::Unloaded),
            last_access_tick: AtomicU64::new(0),
        }
    }

    fn load_or_get(&self, tick: u64) -> Option<Arc<[u8]>> {
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            match &*guard {
                OutlineLoadState::Loaded(bytes) => {
                    self.last_access_tick.store(tick, Ordering::Relaxed);
                    return Some(Arc::clone(bytes));
                }
                OutlineLoadState::Failed => return None,
                OutlineLoadState::Unloaded => {}
            }
        }
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            OutlineLoadState::Loaded(bytes) => {
                self.last_access_tick.store(tick, Ordering::Relaxed);
                return Some(Arc::clone(bytes));
            }
            OutlineLoadState::Failed => return None,
            OutlineLoadState::Unloaded => {}
        }
        match fs::read(self.path) {
            Ok(vec) => {
                let arc: Arc<[u8]> = Arc::from(vec);
                self.last_access_tick.store(tick, Ordering::Relaxed);
                *guard = OutlineLoadState::Loaded(Arc::clone(&arc));
                Some(arc)
            }
            Err(_) => {
                *guard = OutlineLoadState::Failed;
                None
            }
        }
    }

    fn loaded_bytes_len(&self) -> Option<usize> {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            OutlineLoadState::Loaded(bytes) => Some(bytes.len()),
            OutlineLoadState::Unloaded | OutlineLoadState::Failed => None,
        }
    }

    #[cfg(test)]
    fn is_loaded(&self) -> bool {
        self.loaded_bytes_len().is_some()
    }

    fn unload_if_unpinned(&self) -> usize {
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            OutlineLoadState::Loaded(bytes) if Arc::strong_count(bytes) == 1 => {
                let freed = bytes.len();
                *guard = OutlineLoadState::Unloaded;
                freed
            }
            _ => 0,
        }
    }

    fn unload(&self) -> usize {
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            OutlineLoadState::Loaded(bytes) => {
                let freed = bytes.len();
                *guard = OutlineLoadState::Unloaded;
                freed
            }
            OutlineLoadState::Unloaded | OutlineLoadState::Failed => 0,
        }
    }
}

#[derive(Debug, Default)]
struct FontMetricsTables {
    head: Vec<u8>,
    hhea: Vec<u8>,
    maxp: Vec<u8>,
    os2: Vec<u8>,
    name: Vec<u8>,
    cmap: Vec<u8>,
    hmtx: Vec<u8>,
}

impl FontMetricsTables {
    fn heap_bytes(&self) -> usize {
        self.head.capacity()
            + self.hhea.capacity()
            + self.maxp.capacity()
            + self.os2.capacity()
            + self.name.capacity()
            + self.cmap.capacity()
            + self.hmtx.capacity()
    }

    fn read(file: &mut fs::File, directory: &ttf_parser::RawFace<'_>) -> Option<Self> {
        let mut tables = Self::default();
        let file_len = file.metadata().ok()?.len();
        for record in directory.table_records {
            let dst = match &record.tag.to_bytes() {
                b"head" => &mut tables.head,
                b"hhea" => &mut tables.hhea,
                b"maxp" => &mut tables.maxp,
                b"OS/2" => &mut tables.os2,
                b"name" => &mut tables.name,
                b"cmap" => &mut tables.cmap,
                b"hmtx" => &mut tables.hmtx,
                _ => continue,
            };
            let offset = u64::from(record.offset);
            if offset + u64::from(record.length) > file_len {
                return None;
            }
            file.seek(SeekFrom::Start(offset)).ok()?;
            dst.resize(record.length as usize, 0);
            file.read_exact(dst).ok()?;
        }
        Some(tables)
    }

    fn face(&self) -> Option<ttf_parser::Face<'_>> {
        ttf_parser::Face::from_raw_tables(ttf_parser::RawFaceTables {
            head: &self.head,
            hhea: &self.hhea,
            maxp: &self.maxp,
            os2: Some(&self.os2),
            name: Some(&self.name),
            cmap: Some(&self.cmap),
            hmtx: Some(&self.hmtx),
            ..Default::default()
        })
        .ok()
    }
}

#[derive(Debug)]
struct SystemFontEntry {
    family_lower: String,
    is_cjk: bool,
    is_bold: bool,
    is_italic: bool,
    source: Arc<SystemFontFile>,
    metrics: FontMetricsTables,
    validated: OnceLock<bool>,
    face_index: u32,
    units_per_em: f32,
    ascent_em: f32,
    descent_em: f32,
    line_gap_em: f32,
}

impl SystemFontEntry {
    fn load_validated_outline_bytes(&self, tick: u64) -> Option<Arc<[u8]>> {
        let bytes = self.source.load_or_get(tick)?;
        // Cross-check the complete face once against the lightweight metrics index.
        let valid = *self.validated.get_or_init(|| {
            ab_glyph::FontRef::try_from_slice_and_index(&bytes, self.face_index).is_ok_and(|font| {
                ab_glyph::Font::units_per_em(&font).map_or(true, |em| em == self.units_per_em)
            })
        });
        if !valid {
            return None;
        }
        Some(bytes)
    }
}

#[derive(Debug)]
struct IndexedSystemFonts {
    files: Vec<Arc<SystemFontFile>>,
    entries: Vec<SystemFontEntry>,
    metrics_table_bytes: usize,
}

/// Lazy, `Send + Sync` registry of host Latin & CJK system fonts.
/// Owned inside [`crate::HeadlessRenderer`] (zero global mutable static state).
#[derive(Debug)]
pub struct SystemFontRegistry {
    fonts: OnceLock<IndexedSystemFonts>,
    access_clock: AtomicU64,
}

impl SystemFontRegistry {
    /// Defer discovery until the first request for host font metrics or fallback.
    pub fn discover_host_fonts() -> Self {
        Self {
            fonts: OnceLock::new(),
            access_clock: AtomicU64::new(1),
        }
    }

    #[inline]
    fn next_tick(&self) -> u64 {
        self.access_clock.fetch_add(1, Ordering::Relaxed)
    }

    fn fonts(&self) -> &[SystemFontEntry] {
        &self.fonts.get_or_init(Self::index_fonts).entries
    }

    fn index_fonts() -> IndexedSystemFonts {
        let candidate_paths: &[&'static str] = &[
            // macOS Latin & CJK system fonts
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Supplemental/PingFang.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Supplemental/Songti.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
            // Linux Latin & CJK system fonts
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            // Windows Latin & CJK system fonts
            "C:\\Windows\\Fonts\\arial.ttf",
            "C:\\Windows\\Fonts\\msyh.ttc",
            "C:\\Windows\\Fonts\\simhei.ttf",
            "C:\\Windows\\Fonts\\simsun.ttc",
        ];

        let mut files = Vec::new();
        let mut entries = Vec::new();
        for &path_str in candidate_paths {
            let p = Path::new(path_str);
            let Ok(mut file) = fs::File::open(p) else {
                continue;
            };
            // Most SFNT/TTC files put every table directory at the start.
            // Collections with a distant directory fall back to reading the file.
            let mut header = Vec::new();
            if Read::by_ref(&mut file)
                .take(16384)
                .read_to_end(&mut header)
                .is_err()
            {
                continue;
            }
            let count = ttf_parser::fonts_in_collection(&header).unwrap_or(1).min(32);
            if count > 0 && ttf_parser::RawFace::parse(&header, count - 1).is_err() {
                let Ok(full) = fs::read(p) else { continue };
                header = full;
            }
            let source = Arc::new(SystemFontFile::new(p));
            let before_len = entries.len();
            for face_index in 0..count {
                let Ok(directory) = ttf_parser::RawFace::parse(&header, face_index) else {
                    continue;
                };
                let Some(metrics) = FontMetricsTables::read(&mut file, &directory) else {
                    continue;
                };
                let Some(face) = metrics.face() else {
                    continue;
                };
                let upem = f32::from(face.units_per_em()).max(1.0);
                let asc = (f32::from(face.ascender()) / upem).max(0.0);
                let desc = (-f32::from(face.descender()) / upem).max(0.0);
                let gap = (f32::from(face.line_gap()) / upem).max(0.0);
                let (ascent_em, descent_em) = if asc + desc < 0.1 {
                    (0.85, 0.15)
                } else {
                    (asc, desc)
                };

                let family = extract_face_family_name(&face)
                    .unwrap_or_else(|| {
                        p.file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("sans")
                            .to_owned()
                    })
                    .to_ascii_lowercase();
                let is_cjk = face.glyph_index('中').is_some() && face.glyph_index('文').is_some();

                entries.push(SystemFontEntry {
                    family_lower: family,
                    is_cjk,
                    is_bold: face.is_bold(),
                    is_italic: face.is_italic(),
                    source: Arc::clone(&source),
                    metrics,
                    validated: OnceLock::new(),
                    face_index,
                    units_per_em: upem,
                    ascent_em,
                    descent_em,
                    line_gap_em: gap,
                });
            }
            if entries.len() > before_len {
                files.push(source);
            }
        }

        let metrics_table_bytes = files.capacity()
            * (std::mem::size_of::<Arc<SystemFontFile>>() + std::mem::size_of::<SystemFontFile>())
            + entries.capacity() * std::mem::size_of::<SystemFontEntry>()
            + entries
                .iter()
                .map(|e| e.family_lower.capacity() + e.metrics.heap_bytes())
                .sum::<usize>();

        IndexedSystemFonts {
            files,
            entries,
            metrics_table_bytes,
        }
    }

    /// Returns exact resident heap bytes of lightweight SFNT metric/cmap tables (`0` before discovery).
    pub fn font_metrics_table_bytes(&self) -> usize {
        self.fonts.get().map_or(0, |idx| idx.metrics_table_bytes)
    }

    /// Returns exact total bytes of resident full `.ttf` / `.ttc` outline buffers (deduplicated per file).
    pub fn loaded_font_outline_bytes(&self) -> usize {
        let Some(indexed) = self.fonts.get() else {
            return 0;
        };
        indexed
            .files
            .iter()
            .filter_map(|f| f.loaded_bytes_len())
            .sum()
    }

    /// Returns the number of distinct host font files whose full outline bytes are currently resident.
    pub fn loaded_font_file_count(&self) -> usize {
        let Some(indexed) = self.fonts.get() else {
            return 0;
        };
        indexed
            .files
            .iter()
            .filter(|f| f.loaded_bytes_len().is_some())
            .count()
    }

    /// Releases all idle loaded host font `.ttf` / `.ttc` outline buffers while keeping lightweight
    /// `FontMetricsTables` and already-compiled `SkiaPath` glyph caches resident. Returns freed bytes.
    pub fn purge_unused_font_outlines(&self) -> usize {
        let Some(indexed) = self.fonts.get() else {
            return 0;
        };
        indexed.files.iter().map(|f| f.unload_if_unpinned()).sum()
    }

    /// Evicts least-recently-used loaded `.ttf` / `.ttc` outline buffers until total resident outline
    /// bytes are at or below `max_outline_bytes`. Returns freed bytes.
    pub fn enforce_outline_budget(&self, max_outline_bytes: usize) -> usize {
        self.enforce_outline_budget_inner(max_outline_bytes, None)
    }

    fn enforce_outline_budget_inner(
        &self,
        max_outline_bytes: usize,
        pinned_path: Option<&Path>,
    ) -> usize {
        let Some(indexed) = self.fonts.get() else {
            return 0;
        };
        let mut loaded: Vec<(usize, usize, u64, bool)> = indexed
            .files
            .iter()
            .enumerate()
            .filter_map(|(i, f)| {
                let len = f.loaded_bytes_len()?;
                let tick = f.last_access_tick.load(Ordering::Relaxed);
                let is_pinned = pinned_path.is_some_and(|p| p == f.path);
                Some((i, len, tick, is_pinned))
            })
            .collect();

        let mut current_bytes: usize = loaded.iter().map(|c| c.1).sum();
        if current_bytes <= max_outline_bytes {
            return 0;
        }

        // Evict non-pinned least-recently-used files first; only unload a pinned file when pinned_path is None.
        loaded.sort_by(|a, b| {
            a.3.cmp(&b.3)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut total_freed = 0usize;
        for (file_idx, _, _, is_pinned) in loaded {
            if current_bytes <= max_outline_bytes || is_pinned {
                break;
            }
            let freed = indexed.files[file_idx].unload();
            total_freed += freed;
            current_bytes = current_bytes.saturating_sub(freed);
        }
        total_freed
    }

    /// Returns the number of discovered host font faces.
    #[inline]
    pub fn face_count(&self) -> usize {
        self.fonts().len()
    }

    /// Returns `true` if at least one discovered host font supports CJK ideographs.
    #[inline]
    pub fn has_cjk_support(&self) -> bool {
        self.fonts().iter().any(|f| f.is_cjk)
    }

    /// Returns representative `(ascent_em, descent_em, line_gap_em)` for `preferred_family`.
    pub fn metrics_for_family(&self, preferred_family: &str, cjk_hint: bool) -> (f32, f32, f32) {
        if let Some(idx) = self.pick_best_font_idx(preferred_family, false, false, cjk_hint) {
            let f = &self.fonts()[idx];
            return (f.ascent_em, f.descent_em, f.line_gap_em);
        }
        (0.85, 0.15, 0.05)
    }

    fn pick_best_font_idx(
        &self,
        preferred_family: &str,
        bold: bool,
        italic: bool,
        cjk_hint: bool,
    ) -> Option<usize> {
        if self.fonts().is_empty() {
            return None;
        }
        let target = normalize_font_family_alias(preferred_family);
        let mut best: Option<(usize, i32)> = None;
        for (idx, f) in self.fonts().iter().enumerate() {
            let mut score = 0i32;
            if !target.is_empty() && f.family_lower.contains(target) {
                score += 100;
            }
            if cjk_hint && f.is_cjk {
                score += 40;
            } else if !cjk_hint && !f.is_cjk {
                score += 20;
            }
            if f.is_bold == bold {
                score += 10;
            }
            if f.is_italic == italic {
                score += 5;
            }
            if best.map_or(true, |(_, bs)| score > bs) {
                best = Some((idx, score));
            }
        }
        best.map(|(idx, _)| idx)
    }

    fn ordered_candidate_indices(
        &self,
        preferred_family: &str,
        bold: bool,
        italic: bool,
        ch: char,
    ) -> Vec<usize> {
        let want_cjk = is_cjk_char(ch);
        let target = normalize_font_family_alias(preferred_family);
        let mut scored: Vec<(usize, i32)> = self
            .fonts()
            .iter()
            .enumerate()
            .map(|(idx, f)| {
                let mut score = 0i32;
                if !target.is_empty() && f.family_lower.contains(target) {
                    score += 100;
                }
                if want_cjk {
                    if f.is_cjk {
                        score += 60;
                    }
                } else if !f.is_cjk {
                    score += 30;
                }
                if f.is_bold == bold {
                    score += 10;
                }
                if f.is_italic == italic {
                    score += 5;
                }
                (idx, score)
            })
            .collect();
        scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.into_iter().map(|(i, _)| i).collect()
    }
}

/// Per-renderer cache of normalized `1.0`-EM TrueType/OpenType glyph paths & horizontal advances
/// with deterministic LRU eviction under [`RenderCacheBudget`].
#[derive(Debug)]
pub struct SystemGlyphCache {
    /// `(font_idx, glyph_id) -> normalized 1.0-EM Y-down tiny_skia::Path`
    paths: FxHashMap<(usize, u16), CachedGlyphPathEntry>,
    /// `(font_idx, char) -> (Option<(glyph_id, advance_em)>, last_used_tick)`
    char_metrics: FxHashMap<(usize, char), (Option<(u16, f32)>, u64)>,
    clock: u64,
    max_glyph_entries: usize,
    max_outline_bytes: usize,
}

impl Default for SystemGlyphCache {
    fn default() -> Self {
        Self::with_budget(RenderCacheBudget::default())
    }
}

impl SystemGlyphCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_budget(budget: RenderCacheBudget) -> Self {
        Self {
            paths: FxHashMap::default(),
            char_metrics: FxHashMap::default(),
            clock: 0,
            max_glyph_entries: budget.max_glyph_entries,
            max_outline_bytes: budget.max_outline_bytes,
        }
    }

    pub fn set_budget(&mut self, budget: RenderCacheBudget) {
        self.max_glyph_entries = budget.max_glyph_entries;
        self.max_outline_bytes = budget.max_outline_bytes;
        self.enforce_max_entries(self.max_glyph_entries);
    }

    #[inline]
    pub fn glyph_entry_count(&self) -> usize {
        self.paths.len()
    }

    pub fn glyph_cache_bytes(&self) -> usize {
        let path_table = if self.paths.capacity() == 0 {
            0
        } else {
            self.paths.capacity() * std::mem::size_of::<((usize, u16), CachedGlyphPathEntry)>()
                + self.paths.values().map(|e| e.heap_bytes).sum::<usize>()
        };
        let metric_table = if self.char_metrics.capacity() == 0 {
            0
        } else {
            self.char_metrics.capacity()
                * std::mem::size_of::<((usize, char), (Option<(u16, f32)>, u64))>()
        };
        path_table + metric_table
    }

    pub fn enforce_max_entries(&mut self, max_entries: usize) {
        if max_entries == 0 {
            self.paths = FxHashMap::default();
            self.char_metrics = FxHashMap::default();
            return;
        }

        if self.paths.len() > max_entries {
            let mut entries: Vec<((usize, u16), u64)> = self
                .paths
                .iter()
                .map(|(&k, v)| (k, v.last_used_tick))
                .collect();
            entries.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let to_remove = self.paths.len() - max_entries;
            for (k, _) in entries.into_iter().take(to_remove) {
                self.paths.remove(&k);
            }
            if self.paths.capacity() > self.paths.len().saturating_mul(2) {
                self.paths.shrink_to_fit();
            }
        }

        let max_metrics = max_entries.saturating_mul(4).max(64);
        if self.char_metrics.len() > max_metrics {
            let mut entries: Vec<((usize, char), u64)> = self
                .char_metrics
                .iter()
                .map(|(&k, &(_, tick))| (k, tick))
                .collect();
            entries.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let to_remove = self.char_metrics.len() - max_metrics;
            for (k, _) in entries.into_iter().take(to_remove) {
                self.char_metrics.remove(&k);
            }
            if self.char_metrics.capacity() > self.char_metrics.len().saturating_mul(2) {
                self.char_metrics.shrink_to_fit();
            }
        }
    }

    /// Resolves `(font_idx, glyph_id, advance_em)` for `ch` using `registry` with family + CJK fallback.
    pub fn resolve_glyph(
        &mut self,
        registry: &SystemFontRegistry,
        preferred_family: &str,
        bold: bool,
        italic: bool,
        ch: char,
    ) -> Option<(usize, u16, f32)> {
        let order = registry.ordered_candidate_indices(preferred_family, bold, italic, ch);
        for font_idx in order {
            let entry = &registry.fonts()[font_idx];
            let key = (font_idx, ch);
            self.clock = self.clock.wrapping_add(1);
            let tick = self.clock;
            let metric = if let Some(cached) = self.char_metrics.get_mut(&key) {
                cached.1 = tick;
                cached.0
            } else {
                let computed = (|| {
                    let face = entry.metrics.face()?;
                    let gid = face.glyph_index(ch)?;
                    let adv = face
                        .glyph_hor_advance(gid)
                        .map(|a| f32::from(a) / entry.units_per_em)
                        .unwrap_or_else(|| if is_cjk_char(ch) { 1.0 } else { 0.55 });
                    Some((gid.0, adv))
                })();
                if self.max_glyph_entries > 0 {
                    self.char_metrics.insert(key, (computed, tick));
                    let max_metrics = self.max_glyph_entries.saturating_mul(4).max(64);
                    if self.char_metrics.len() > max_metrics {
                        self.enforce_max_entries(self.max_glyph_entries);
                    }
                }
                computed
            };
            if let Some((gid, adv)) = metric {
                return Some((font_idx, gid, adv));
            }
        }
        None
    }

    /// Returns the cached normalized `1.0`-EM Y-down [`SkiaPath`] for `(font_idx, glyph_id)`.
    pub fn glyph_path(
        &mut self,
        registry: &SystemFontRegistry,
        font_idx: usize,
        glyph_id: u16,
    ) -> Option<Arc<SkiaPath>> {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        let key = (font_idx, glyph_id);
        if let Some(cached) = self.paths.get_mut(&key) {
            cached.last_used_tick = tick;
            return cached.path.clone();
        }
        let entry = registry.fonts().get(font_idx)?;
        let (path, heap_bytes) = {
            let outline_bytes = entry.load_validated_outline_bytes(registry.next_tick())?;
            let face = ttf_parser::Face::parse(&outline_bytes, entry.face_index).ok()?;
            let mut builder = TtfToSkiaBuilder {
                pb: PathBuilder::new(),
                inv_upem: 1.0 / entry.units_per_em,
                has_points: false,
                verbs: 0,
                points: 0,
            };
            face.outline_glyph(ttf_parser::GlyphId(glyph_id), &mut builder);
            if builder.has_points {
                match builder.pb.finish() {
                    Some(p) => (
                        Some(Arc::new(p)),
                        estimate_skia_path_bytes(builder.verbs, builder.points),
                    ),
                    None => (None, 0),
                }
            } else {
                (None, 0)
            }
        };
        // Evict any older loaded outline buffers if resident bytes exceed `max_outline_bytes`
        registry.enforce_outline_budget_inner(self.max_outline_bytes, Some(entry.source.path));

        if self.max_glyph_entries > 0 {
            if self.paths.len() >= self.max_glyph_entries {
                self.enforce_max_entries(self.max_glyph_entries.saturating_sub(1));
            }
            self.paths.insert(
                key,
                CachedGlyphPathEntry {
                    path: path.clone(),
                    heap_bytes,
                    last_used_tick: tick,
                },
            );
        }
        path
    }
}

#[test]
fn glyph_measurement_keeps_host_outlines_off_the_heap() {
    let registry = SystemFontRegistry::discover_host_fonts();
    assert!(registry.fonts.get().is_none());
    assert_eq!(registry.font_metrics_table_bytes(), 0);
    assert_eq!(registry.loaded_font_outline_bytes(), 0);
    assert_eq!(registry.loaded_font_file_count(), 0);
    let mut cache = SystemGlyphCache::new();
    for ch in ['A', '中'] {
        let _ = cache.resolve_glyph(&registry, "_sans", false, false, ch);
    }
    assert!(registry
        .fonts()
        .iter()
        .all(|font| !font.source.is_loaded()));
    assert_eq!(registry.loaded_font_outline_bytes(), 0);
    assert_eq!(registry.loaded_font_file_count(), 0);
}

struct TtfToSkiaBuilder {
    pb: PathBuilder,
    inv_upem: f32,
    has_points: bool,
    verbs: usize,
    points: usize,
}

impl ttf_parser::OutlineBuilder for TtfToSkiaBuilder {
    fn move_to(&mut self, x: f32, y: f32) {
        self.has_points = true;
        self.verbs += 1;
        self.points += 1;
        // Negate Y: TrueType is Y-up, SWF/tiny-skia is Y-down
        self.pb.move_to(x * self.inv_upem, -y * self.inv_upem);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.has_points = true;
        self.verbs += 1;
        self.points += 1;
        self.pb.line_to(x * self.inv_upem, -y * self.inv_upem);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.has_points = true;
        self.verbs += 1;
        self.points += 2;
        self.pb.quad_to(
            x1 * self.inv_upem,
            -y1 * self.inv_upem,
            x * self.inv_upem,
            -y * self.inv_upem,
        );
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.has_points = true;
        self.verbs += 1;
        self.points += 3;
        self.pb.cubic_to(
            x1 * self.inv_upem,
            -y1 * self.inv_upem,
            x2 * self.inv_upem,
            -y2 * self.inv_upem,
            x * self.inv_upem,
            -y * self.inv_upem,
        );
    }

    fn close(&mut self) {
        self.verbs += 1;
        self.pb.close();
    }
}

fn extract_face_family_name(face: &ttf_parser::Face<'_>) -> Option<String> {
    let mut fallback = None;
    for name in face.names() {
        if name.name_id == ttf_parser::name_id::FAMILY
            || name.name_id == ttf_parser::name_id::FULL_NAME
        {
            if let Some(s) = name.to_string() {
                if !s.trim().is_empty() {
                    if name.name_id == ttf_parser::name_id::FAMILY && name.is_unicode() {
                        return Some(s);
                    }
                    if fallback.is_none() {
                        fallback = Some(s);
                    }
                }
            }
        }
    }
    fallback
}

fn normalize_font_family_alias(raw: &str) -> &str {
    let lower = raw.trim();
    if lower.is_empty() {
        return "";
    }
    if lower.eq_ignore_ascii_case("_sans")
        || lower.eq_ignore_ascii_case("sans-serif")
        || lower.eq_ignore_ascii_case("arial")
    {
        return "arial";
    }
    if lower.eq_ignore_ascii_case("_serif") || lower.eq_ignore_ascii_case("times new roman") {
        return "songti";
    }
    if lower.contains("宋体")
        || lower.eq_ignore_ascii_case("simsun")
        || lower.eq_ignore_ascii_case("nsimsun")
    {
        return "songti";
    }
    if lower.contains("苹方") || lower.eq_ignore_ascii_case("pingfang sc") || lower.eq_ignore_ascii_case("pingfang") {
        return "pingfang";
    }
    if lower.contains("黑体")
        || lower.contains("微软雅黑")
        || lower.contains("雅黑")
        || lower.eq_ignore_ascii_case("simhei")
        || lower.eq_ignore_ascii_case("microsoft yahei")
    {
        return "heiti";
    }
    lower
}

#[inline]
pub fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x2E80..=0x9FFF | 0xF900..=0xFAFF | 0xFE30..=0xFE4F | 0xFF00..=0xFFEF | 0x20000..=0x2FA1F
    )
}

// ============================================================================
// DefineText / DefineText2 Static Text Renderer
// ============================================================================

#[inline]
fn matrix_to_skia_px(m: &Matrix2D) -> Transform {
    Transform::from_row(
        m.a.to_f32(),
        m.b.to_f32(),
        m.c.to_f32(),
        m.d.to_f32(),
        m.tx.to_px_f32(),
        m.ty.to_px_f32(),
    )
}

/// Renders a `DefineText` / `DefineText2` character onto `pixmap` using embedded SWF font
/// outlines (with automatic host system font fallback if outlines are missing).
#[allow(clippy::too_many_arguments)]
pub fn render_define_text(
    pixmap: &mut Pixmap,
    movie: &MovieSnapshot,
    tag: &DefineTextTag,
    world_ts: Transform,
    cx: afdec_core::ColorTransform,
    mask: Option<&Mask>,
    force_opaque_mask: bool,
    embedded_fonts: &mut EmbeddedFontCache,
    sys_registry: &SystemFontRegistry,
    sys_glyphs: &mut SystemGlyphCache,
) {
    let raw = movie.container.raw.as_slice();
    let text_ts = world_ts.pre_concat(matrix_to_skia_px(&tag.matrix));

    let mut cur_font_id: Option<CharacterId> = None;
    let mut cur_color = Rgba::OPAQUE_BLACK;
    let mut cur_height_px = 12.0f32;
    let mut pen_x_px = 0.0f32;
    let mut pen_y_px = 0.0f32;

    for rec in &tag.records {
        if let Some(fid) = rec.font_id {
            cur_font_id = Some(fid);
        }
        if let Some(c) = rec.color {
            cur_color = c;
        }
        if let Some(xo) = rec.x_offset {
            pen_x_px = f32::from(xo) / 20.0;
        }
        if let Some(yo) = rec.y_offset {
            pen_y_px = f32::from(yo) / 20.0;
        }
        if let Some(h) = rec.text_height {
            cur_height_px = f32::from(h) / 20.0;
        }

        let draw_color = if force_opaque_mask {
            Rgba::new(cur_color.r, cur_color.g, cur_color.b, 255)
        } else {
            cx.apply(cur_color)
        };
        if draw_color.a == 0 || cur_height_px <= 0.0 {
            for ge in &rec.glyphs {
                pen_x_px += ge.glyph_advance as f32 / 20.0;
            }
            continue;
        }

        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba8(
            draw_color.r,
            draw_color.g,
            draw_color.b,
            draw_color.a,
        ));
        paint.anti_alias = true;

        for ge in &rec.glyphs {
            let gidx = ge.glyph_index as usize;
            let mut glyph_path: Option<Arc<SkiaPath>> = None;
            let mut fallback_ch: Option<char> = None;
            let mut fallback_family = String::new();
            let mut fallback_bold = false;
            let mut fallback_italic = false;

            if let Some(fid) = cur_font_id {
                if let Some(ef) = embedded_fonts.get_or_load(movie, fid) {
                    glyph_path = ef.glyph_path(gidx, raw);
                    if glyph_path.is_none() {
                        fallback_ch = ef.char_for_glyph_index(gidx);
                        fallback_family = ef.font_name.clone();
                        fallback_bold = ef.bold;
                        fallback_italic = ef.italic;
                    }
                }
            }

            // SWF v19 DefineFont/2/3 glyph outlines always use Non-Zero Winding Rule
            let fill_rule = FillRule::Winding;
            if glyph_path.is_none() {
                if let Some(ch) = fallback_ch {
                    if !ch.is_whitespace() {
                        if let Some((fidx, gid, _)) = sys_glyphs.resolve_glyph(
                            sys_registry,
                            &fallback_family,
                            fallback_bold,
                            fallback_italic,
                            ch,
                        ) {
                            glyph_path = sys_glyphs.glyph_path(sys_registry, fidx, gid);
                        }
                    }
                }
            }

            if let Some(path) = glyph_path {
                let gts = text_ts.pre_concat(Transform::from_row(
                    cur_height_px,
                    0.0,
                    0.0,
                    cur_height_px,
                    pen_x_px,
                    pen_y_px,
                ));
                pixmap.fill_path(&path, &paint, fill_rule, gts, mask);
            }

            pen_x_px += ge.glyph_advance as f32 / 20.0;
        }
    }
}

// ============================================================================
// DefineEditText Dynamic Layout, Overflow Measurement & Rendering
// ============================================================================

/// Result of laying out and measuring a `DefineEditText` field (`visual.measure_bounds`).
#[derive(Debug, Clone, PartialEq)]
pub struct TextMeasureResult {
    pub lines: u32,
    pub measured_width_px: f32,
    pub measured_height_px: f32,
    pub overflows_box: bool,
}

#[derive(Debug, Clone)]
struct StyledRun {
    text: String,
    color: Rgba,
    size_px: f32,
    family: String,
    bold: bool,
    italic: bool,
}

#[derive(Debug, Clone)]
struct StyledParagraph {
    align: TextAlign,
    runs: Vec<StyledRun>,
}

#[derive(Debug, Clone)]
struct PlacedGlyph {
    ch: char,
    x_px: f32,
    baseline_y_px: f32,
    size_px: f32,
    color: Rgba,
    embedded_glyph_idx: Option<usize>,
    sys_glyph: Option<(usize, u16)>,
}

struct EditTextLayoutOutput {
    glyphs: Vec<PlacedGlyph>,
    measure: TextMeasureResult,
}

/// Measures a `DefineEditTextTag` (optionally replacing its initial text with `override_text`).
pub fn measure_edit_text(
    movie: &MovieSnapshot,
    tag: &DefineEditTextTag,
    override_text: Option<&str>,
    embedded_fonts: &mut EmbeddedFontCache,
    sys_registry: &SystemFontRegistry,
    sys_glyphs: &mut SystemGlyphCache,
) -> TextMeasureResult {
    layout_edit_text(
        movie,
        tag,
        override_text,
        embedded_fonts,
        sys_registry,
        sys_glyphs,
    )
    .measure
}

/// Renders a `DefineEditTextTag` onto `pixmap` (with embedded outlines or host CJK/Latin fallback).
#[allow(clippy::too_many_arguments)]
pub fn render_edit_text(
    pixmap: &mut Pixmap,
    movie: &MovieSnapshot,
    tag: &DefineEditTextTag,
    world_ts: Transform,
    cx: afdec_core::ColorTransform,
    mask: Option<&Mask>,
    force_opaque_mask: bool,
    embedded_fonts: &mut EmbeddedFontCache,
    sys_registry: &SystemFontRegistry,
    sys_glyphs: &mut SystemGlyphCache,
) {
    let bounds = RectPx::from_rect_twips(tag.bounds);
    let raw = movie.container.raw.as_slice();

    // 1. Optional Flash TextField border + opaque white background
    if tag.border {
        if let Some(sk_rect) = SkiaRect::from_xywh(bounds.x, bounds.y, bounds.w, bounds.h) {
            let rect_path = PathBuilder::from_rect(sk_rect);
            let bg_c = if force_opaque_mask {
                Rgba::OPAQUE_WHITE
            } else {
                cx.apply(Rgba::OPAQUE_WHITE)
            };
            if bg_c.a > 0 {
                let mut bg_paint = Paint::default();
                bg_paint.set_color(Color::from_rgba8(bg_c.r, bg_c.g, bg_c.b, bg_c.a));
                bg_paint.anti_alias = true;
                pixmap.fill_path(&rect_path, &bg_paint, FillRule::Winding, world_ts, mask);
            }

            let bd_c = if force_opaque_mask {
                Rgba::OPAQUE_BLACK
            } else {
                cx.apply(Rgba::OPAQUE_BLACK)
            };
            if bd_c.a > 0 {
                let mut border_paint = Paint::default();
                border_paint.set_color(Color::from_rgba8(bd_c.r, bd_c.g, bd_c.b, bd_c.a));
                border_paint.anti_alias = true;
                let stroke = Stroke {
                    width: 1.0,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&rect_path, &border_paint, &stroke, world_ts, mask);
            }
        }
    }

    let laid = layout_edit_text(movie, tag, None, embedded_fonts, sys_registry, sys_glyphs);
    if laid.glyphs.is_empty() {
        return;
    }

    // 2. Clip glyphs to EditText bounds unless auto_size is enabled
    let clip_mask_owned = if !tag.auto_size && bounds.w > 0.0 && bounds.h > 0.0 {
        build_rect_clip_mask(pixmap.width(), pixmap.height(), bounds, world_ts, mask)
    } else {
        None
    };
    let active_mask = clip_mask_owned.as_ref().or(mask);

    for g in &laid.glyphs {
        if g.ch.is_whitespace() {
            continue;
        }
        let draw_c = if force_opaque_mask {
            Rgba::new(g.color.r, g.color.g, g.color.b, 255)
        } else {
            cx.apply(g.color)
        };
        if draw_c.a == 0 {
            continue;
        }
        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba8(draw_c.r, draw_c.g, draw_c.b, draw_c.a));
        paint.anti_alias = true;

        let mut path_and_rule: Option<(Arc<SkiaPath>, FillRule)> = None;
        if let (Some(fid), Some(gidx)) = (tag.font_id, g.embedded_glyph_idx) {
            if let Some(ef) = embedded_fonts.get_or_load(movie, fid) {
                if let Some(p) = ef.glyph_path(gidx, raw) {
                    // SWF v19 DefineFont/2/3 glyph outlines always use Non-Zero Winding Rule
                    path_and_rule = Some((p, FillRule::Winding));
                }
            }
        }
        if path_and_rule.is_none() {
            if let Some((fidx, gid)) = g.sys_glyph {
                if let Some(p) = sys_glyphs.glyph_path(sys_registry, fidx, gid) {
                    path_and_rule = Some((p, FillRule::Winding));
                }
            }
        }

        let gts = world_ts.pre_concat(Transform::from_row(
            g.size_px,
            0.0,
            0.0,
            g.size_px,
            g.x_px,
            g.baseline_y_px,
        ));

        if let Some((path, rule)) = path_and_rule {
            pixmap.fill_path(&path, &paint, rule, gts, active_mask);
        } else {
            // Ultra-minimal container fallback (no system font & no embedded outline): crisp tofu box
            if let Some(box_rect) = SkiaRect::from_xywh(0.08, -0.75, 0.55, 0.72) {
                let p = PathBuilder::from_rect(box_rect);
                let stroke = Stroke {
                    width: 0.08,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&p, &paint, &stroke, gts, active_mask);
            }
        }
    }
}

fn build_rect_clip_mask(
    width: u32,
    height: u32,
    bounds: RectPx,
    world_ts: Transform,
    parent_mask: Option<&Mask>,
) -> Option<Mask> {
    let mut m = Mask::new(width, height)?;
    let sk_rect = SkiaRect::from_xywh(bounds.x, bounds.y, bounds.w, bounds.h)?;
    let path = PathBuilder::from_rect(sk_rect);
    m.fill_path(&path, FillRule::Winding, false, world_ts);
    if let Some(pm) = parent_mask {
        let pdata = pm.data();
        for (dst, &src) in m.data_mut().iter_mut().zip(pdata.iter()) {
            *dst = ((u16::from(*dst) * u16::from(src) + 127) / 255) as u8;
        }
    }
    Some(m)
}

fn layout_edit_text(
    movie: &MovieSnapshot,
    tag: &DefineEditTextTag,
    override_text: Option<&str>,
    embedded_fonts: &mut EmbeddedFontCache,
    sys_registry: &SystemFontRegistry,
    sys_glyphs: &mut SystemGlyphCache,
) -> EditTextLayoutOutput {
    let bounds = RectPx::from_rect_twips(tag.bounds);
    let base_size_px = f32::from(tag.font_height.unwrap_or(240)).max(20.0) / 20.0;
    let base_color = tag.text_color.unwrap_or(Rgba::OPAQUE_BLACK);
    let (base_align, left_margin, right_margin, indent, leading_px) = match tag.layout {
        Some(lay) => (
            TextAlign::from_u8(lay.align),
            f32::from(lay.left_margin) / 20.0,
            f32::from(lay.right_margin) / 20.0,
            f32::from(lay.indent) / 20.0,
            f32::from(lay.leading) / 20.0,
        ),
        None => (TextAlign::Left, 0.0, 0.0, 0.0, 0.0),
    };

    // Determine preferred font family & baseline metrics
    let (mut base_family, mut base_bold, mut base_italic, mut ascent_em, mut descent_em, mut font_leading_em) =
        (String::new(), false, false, 0.85f32, 0.15f32, 0.05f32);

    if let Some(ref fc) = tag.font_class {
        base_family = movie.decode_swf_string(fc);
    }
    let has_embedded = if let Some(fid) = tag.font_id {
        if let Some(ef) = embedded_fonts.get_or_load(movie, fid) {
            if base_family.is_empty() {
                base_family = ef.font_name.clone();
            }
            base_bold = ef.bold;
            base_italic = ef.italic;
            ascent_em = ef.ascent_em;
            descent_em = ef.descent_em;
            font_leading_em = ef.leading_em;
            ef.has_embedded_outlines()
        } else {
            false
        }
    } else {
        false
    };

    let decoded_initial;
    let raw_text = match override_text {
        Some(t) => t,
        None => match tag.initial_text.as_ref() {
            Some(s) => {
                decoded_initial = movie.decode_swf_string(s);
                decoded_initial.as_str()
            }
            None => "",
        },
    };

    if raw_text.is_empty() {
        return EditTextLayoutOutput {
            glyphs: Vec::new(),
            measure: TextMeasureResult {
                lines: 0,
                measured_width_px: 0.0,
                measured_height_px: 0.0,
                overflows_box: false,
            },
        };
    }

    let cjk_hint = raw_text.chars().any(is_cjk_char);
    if !has_embedded {
        let (a, d, g) = sys_registry.metrics_for_family(&base_family, cjk_hint);
        ascent_em = a;
        descent_em = d;
        font_leading_em = g;
    }

    let mut paragraphs = if tag.html {
        parse_flash_html(
            raw_text,
            base_align,
            base_color,
            base_size_px,
            &base_family,
            base_bold,
            base_italic,
        )
    } else {
        parse_plain_paragraphs(
            raw_text,
            tag.multiline,
            base_align,
            base_color,
            base_size_px,
            &base_family,
            base_bold,
            base_italic,
        )
    };

    if tag.password {
        for p in &mut paragraphs {
            for run in &mut p.runs {
                run.text = "*".repeat(run.text.chars().count());
            }
        }
    }

    // Flash TextField has a 2.0 px inner gutter on each edge
    let gutter = 2.0f32;
    let avail_w = (bounds.w - gutter * 2.0 - left_margin - right_margin).max(1.0);
    let avail_h = (bounds.h - gutter * 2.0).max(1.0);
    let content_x0 = bounds.x + gutter + left_margin;
    let mut cur_y = bounds.y + gutter;

    let mut placed_glyphs = Vec::new();
    let mut total_lines = 0u32;
    let mut max_line_width = 0.0f32;

    #[derive(Clone)]
    struct MeasuredChar {
        ch: char,
        adv_px: f32,
        size_px: f32,
        color: Rgba,
        embedded_glyph_idx: Option<usize>,
        sys_glyph: Option<(usize, u16)>,
    }

    let use_embedded_pref = tag.use_outlines || has_embedded;

    for para in paragraphs {
        // Measure all characters in this paragraph
        let mut chars: Vec<MeasuredChar> = Vec::new();
        let mut prev_ch: Option<char> = None;
        for run in para.runs {
            for ch in run.text.chars() {
                if ch == '\r' || ch == '\n' {
                    continue;
                }
                let mut embedded_glyph_idx = None;
                let mut sys_glyph = None;
                let mut adv_em: Option<f32> = None;

                if use_embedded_pref {
                    if let Some(fid) = tag.font_id {
                        if let Some(ef) = embedded_fonts.get_or_load(movie, fid) {
                            if let Some(gidx) = ef.glyph_index_for_char(ch) {
                                embedded_glyph_idx = Some(gidx);
                                let mut a = ef.advance_em(gidx).unwrap_or_else(|| {
                                    if ch == ' ' {
                                        0.33
                                    } else if is_cjk_char(ch) {
                                        1.0
                                    } else {
                                        0.55
                                    }
                                });
                                if let Some(prev) = prev_ch {
                                    a += ef.kerning_em(prev, ch);
                                }
                                adv_em = Some(a.max(0.0));
                            }
                        }
                    }
                }

                if embedded_glyph_idx.is_none() || adv_em.is_none() {
                    if let Some((fidx, gid, a)) = sys_glyphs.resolve_glyph(
                        sys_registry,
                        &run.family,
                        run.bold,
                        run.italic,
                        ch,
                    ) {
                        sys_glyph = Some((fidx, gid));
                        if adv_em.is_none() {
                            adv_em = Some(a);
                        }
                    }
                }

                let final_adv_em = adv_em.unwrap_or_else(|| {
                    if ch == ' ' {
                        0.33
                    } else if is_cjk_char(ch) {
                        1.0
                    } else {
                        0.56
                    }
                });
                chars.push(MeasuredChar {
                    ch,
                    adv_px: final_adv_em * run.size_px,
                    size_px: run.size_px,
                    color: run.color,
                    embedded_glyph_idx,
                    sys_glyph,
                });
                prev_ch = Some(ch);
            }
        }

        // Split paragraph into visual lines (word wrapping if tag.word_wrap)
        let mut lines: Vec<(Vec<MeasuredChar>, f32, bool)> = Vec::new();
        if chars.is_empty() {
            lines.push((Vec::new(), 0.0, true));
        } else if !tag.word_wrap {
            let w: f32 = chars.iter().map(|c| c.adv_px).sum();
            lines.push((chars, w, true));
        } else {
            let mut idx = 0usize;
            let mut is_first_line = true;
            while idx < chars.len() {
                let line_limit = if is_first_line {
                    (avail_w - indent).max(1.0)
                } else {
                    avail_w
                };
                let mut cur_line: Vec<MeasuredChar> = Vec::new();
                let mut cur_w = 0.0f32;
                let mut last_break_len: Option<usize> = None;

                while idx < chars.len() {
                    let mc = &chars[idx];
                    if !cur_line.is_empty() && cur_w + mc.adv_px > line_limit {
                        // Prefer breaking at last whitespace or CJK boundary
                        if let Some(br) = last_break_len {
                            let rewind = cur_line.len() - br;
                            cur_line.truncate(br);
                            idx -= rewind;
                            // Trim trailing spaces on wrapped line
                            while cur_line.last().is_some_and(|c| c.ch == ' ') {
                                cur_line.pop();
                            }
                            while idx < chars.len() && chars[idx].ch == ' ' {
                                idx += 1;
                            }
                        }
                        break;
                    }
                    cur_w += mc.adv_px;
                    cur_line.push(mc.clone());
                    if mc.ch.is_whitespace()
                        || mc.ch == '-'
                        || is_cjk_char(mc.ch)
                        || matches!(mc.ch, '，' | '。' | '、' | '；' | '：' | '！' | '？')
                    {
                        last_break_len = Some(cur_line.len());
                    }
                    idx += 1;
                }

                // Always make forward progress even on tiny 1px boxes
                if cur_line.is_empty() && idx < chars.len() {
                    cur_line.push(chars[idx].clone());
                    idx += 1;
                }

                let actual_w: f32 = cur_line.iter().map(|c| c.adv_px).sum();
                let is_last = idx >= chars.len();
                lines.push((cur_line, actual_w, is_last));
                is_first_line = false;
            }
        }

        for (line_idx, (line_chars, line_w, is_last_line)) in lines.into_iter().enumerate() {
            let line_size = line_chars
                .iter()
                .map(|c| c.size_px)
                .fold(base_size_px, f32::max);
            let line_ascent = line_size * ascent_em;
            let line_descent = line_size * descent_em;
            let line_step = (line_ascent + line_descent + line_size * font_leading_em + leading_px)
                .max(line_size * 0.8);

            let line_indent = if line_idx == 0 { indent } else { 0.0 };
            let eff_w = (avail_w - line_indent).max(1.0);
            let total_w = line_indent + line_w;
            if total_w > max_line_width {
                max_line_width = total_w;
            }

            let start_x = match para.align {
                TextAlign::Left | TextAlign::Justify => content_x0 + line_indent,
                TextAlign::Center => content_x0 + line_indent + (eff_w - line_w) * 0.5,
                TextAlign::Right => content_x0 + line_indent + (eff_w - line_w),
            };

            let extra_space_px = if para.align == TextAlign::Justify && !is_last_line {
                let space_cnt = line_chars.iter().filter(|c| c.ch == ' ').count();
                if space_cnt > 0 && eff_w > line_w {
                    (eff_w - line_w) / space_cnt as f32
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let baseline_y = cur_y + line_ascent;
            let mut pen_x = start_x;
            for mc in line_chars {
                placed_glyphs.push(PlacedGlyph {
                    ch: mc.ch,
                    x_px: pen_x,
                    baseline_y_px: baseline_y,
                    size_px: mc.size_px,
                    color: mc.color,
                    embedded_glyph_idx: mc.embedded_glyph_idx,
                    sys_glyph: mc.sys_glyph,
                });
                pen_x += mc.adv_px + if mc.ch == ' ' { extra_space_px } else { 0.0 };
            }

            cur_y += line_step;
            total_lines += 1;
            if !tag.multiline {
                break;
            }
        }
        if !tag.multiline {
            break;
        }
    }

    let measured_height_px = (cur_y - (bounds.y + gutter)).max(0.0);
    let overflows_box =
        max_line_width > avail_w + 0.5 || measured_height_px > avail_h + 0.5;

    EditTextLayoutOutput {
        glyphs: placed_glyphs,
        measure: TextMeasureResult {
            lines: total_lines,
            measured_width_px: max_line_width,
            measured_height_px,
            overflows_box,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_plain_paragraphs(
    raw: &str,
    multiline: bool,
    align: TextAlign,
    color: Rgba,
    size_px: f32,
    family: &str,
    bold: bool,
    italic: bool,
) -> Vec<StyledParagraph> {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    if !multiline {
        let single = normalized.replace('\n', " ");
        return vec![StyledParagraph {
            align,
            runs: vec![StyledRun {
                text: single,
                color,
                size_px,
                family: family.to_owned(),
                bold,
                italic,
            }],
        }];
    }
    normalized
        .split('\n')
        .map(|line| StyledParagraph {
            align,
            runs: vec![StyledRun {
                text: line.to_owned(),
                color,
                size_px,
                family: family.to_owned(),
                bold,
                italic,
            }],
        })
        .collect()
}

/// Lightweight, panic-free Flash HTML subset parser (`<p>`, `<br>`, `<font>`, `<b>`, `<i>`, entities).
fn parse_flash_html(
    raw: &str,
    base_align: TextAlign,
    base_color: Rgba,
    base_size_px: f32,
    base_family: &str,
    base_bold: bool,
    base_italic: bool,
) -> Vec<StyledParagraph> {
    #[derive(Clone)]
    struct StyleFrame {
        color: Rgba,
        size_px: f32,
        family: String,
        bold: bool,
        italic: bool,
    }

    let mut stack = vec![StyleFrame {
        color: base_color,
        size_px: base_size_px,
        family: base_family.to_owned(),
        bold: base_bold,
        italic: base_italic,
    }];

    let mut paragraphs: Vec<StyledParagraph> = Vec::new();
    let mut cur_para = StyledParagraph {
        align: base_align,
        runs: Vec::new(),
    };
    let mut text_buf = String::new();

    let flush_text = |buf: &mut String, para: &mut StyledParagraph, st: &StyleFrame| {
        if !buf.is_empty() {
            para.runs.push(StyledRun {
                text: decode_html_entities(buf),
                color: st.color,
                size_px: st.size_px,
                family: st.family.clone(),
                bold: st.bold,
                italic: st.italic,
            });
            buf.clear();
        }
    };

    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(rel_end) = raw[i + 1..].find('>') {
                let tag_str = raw[i + 1..i + 1 + rel_end].trim();
                let st = stack.last().cloned().unwrap();
                flush_text(&mut text_buf, &mut cur_para, &st);

                let lower = tag_str.to_ascii_lowercase();
                if lower.starts_with("br") {
                    paragraphs.push(cur_para);
                    cur_para = StyledParagraph {
                        align: base_align,
                        runs: Vec::new(),
                    };
                } else if lower.starts_with('p')
                    && (lower.len() == 1 || lower.as_bytes()[1].is_ascii_whitespace())
                {
                    if !cur_para.runs.is_empty() {
                        paragraphs.push(cur_para);
                    }
                    let align = extract_html_attr(tag_str, "align")
                        .map(|a| match a.to_ascii_lowercase().as_str() {
                            "center" => TextAlign::Center,
                            "right" => TextAlign::Right,
                            "justify" => TextAlign::Justify,
                            _ => TextAlign::Left,
                        })
                        .unwrap_or(base_align);
                    cur_para = StyledParagraph {
                        align,
                        runs: Vec::new(),
                    };
                } else if lower == "/p" {
                    paragraphs.push(cur_para);
                    cur_para = StyledParagraph {
                        align: base_align,
                        runs: Vec::new(),
                    };
                } else if lower == "b" || lower == "strong" {
                    let mut next = st;
                    next.bold = true;
                    stack.push(next);
                } else if lower == "i" || lower == "em" {
                    let mut next = st;
                    next.italic = true;
                    stack.push(next);
                } else if lower.starts_with("font") {
                    let mut next = st;
                    if let Some(col_str) = extract_html_attr(tag_str, "color") {
                        if let Some(parsed) = parse_html_hex_color(&col_str) {
                            next.color = parsed;
                        }
                    }
                    if let Some(sz_str) = extract_html_attr(tag_str, "size") {
                        if let Ok(sz) = sz_str.trim().parse::<f32>() {
                            if sz > 1.0 && sz < 512.0 {
                                next.size_px = sz;
                            }
                        }
                    }
                    if let Some(face_str) = extract_html_attr(tag_str, "face") {
                        next.family = face_str;
                    }
                    stack.push(next);
                } else if (lower == "/font"
                    || lower == "/b"
                    || lower == "/strong"
                    || lower == "/i"
                    || lower == "/em")
                    && stack.len() > 1
                {
                    stack.pop();
                }

                i += rel_end + 2;
                continue;
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        if ch == '\n' {
            let st = stack.last().cloned().unwrap();
            flush_text(&mut text_buf, &mut cur_para, &st);
            paragraphs.push(cur_para);
            cur_para = StyledParagraph {
                align: base_align,
                runs: Vec::new(),
            };
        } else if ch != '\r' {
            text_buf.push(ch);
        }
        i += ch.len_utf8();
    }

    let st = stack.last().cloned().unwrap();
    flush_text(&mut text_buf, &mut cur_para, &st);
    if !cur_para.runs.is_empty() || paragraphs.is_empty() {
        paragraphs.push(cur_para);
    }
    paragraphs
}

fn extract_html_attr(tag_str: &str, attr_name: &str) -> Option<String> {
    let lower = tag_str.to_ascii_lowercase();
    let needle = format!("{attr_name}=");
    let pos = lower.find(&needle)?;
    let rest = tag_str[pos + needle.len()..].trim_start();
    if let Some(stripped) = rest.strip_prefix('"') {
        let end = stripped.find('"')?;
        Some(stripped[..end].to_owned())
    } else if let Some(stripped) = rest.strip_prefix('\'') {
        let end = stripped.find('\'')?;
        Some(stripped[..end].to_owned())
    } else {
        let end = rest
            .find(|c: char| c.is_ascii_whitespace() || c == '/' || c == '>')
            .unwrap_or(rest.len());
        Some(rest[..end].to_owned())
    }
}

fn parse_html_hex_color(s: &str) -> Option<Rgba> {
    let hex = s.trim().trim_start_matches('#');
    if !hex.is_ascii() {
        return None;
    }
    if hex.len() == 6 {
        let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
        let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
        let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
        Some(Rgba::new(r, g, b, 255))
    } else if hex.len() == 3 {
        let r = u8::from_str_radix(&hex[0..1], 16).ok()?;
        let g = u8::from_str_radix(&hex[1..2], 16).ok()?;
        let b = u8::from_str_radix(&hex[2..3], 16).ok()?;
        Some(Rgba::new(r * 17, g * 17, b * 17, 255))
    } else {
        None
    }
}

fn decode_html_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < s.len() {
        if s.as_bytes()[i] == b'&' {
            if let Some(semi) = s[i + 1..].find(';') {
                let ent = &s[i + 1..i + 1 + semi];
                let decoded = match ent {
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "amp" => Some('&'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "nbsp" => Some(' '),
                    _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                        u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
                    }
                    _ if ent.starts_with('#') => {
                        ent[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(ch) = decoded {
                    out.push(ch);
                    i += semi + 2;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Decodes static `DefineText` / `DefineText2` glyph runs into `(text, font_name, font_size_px, color, lines, width_px, height_px)`.
pub(crate) fn extract_static_text_details(
    movie: &MovieSnapshot,
    tag: &DefineTextTag,
    embedded_fonts: &mut EmbeddedFontCache,
) -> (
    String,
    Option<String>,
    Option<f32>,
    Option<Rgba>,
    u32,
    f32,
    f32,
) {
    let mut cur_font: Option<CharacterId> = None;
    let mut first_font: Option<CharacterId> = None;
    let mut first_size_px: Option<f32> = None;
    let mut first_color: Option<Rgba> = None;
    let mut cur_size_px = 12.0f32;
    let mut pen_x_px = 0.0f32;
    let mut last_y_twips: Option<i16> = None;
    let mut lines = 0u32;
    let mut max_x_px = 0.0f32;
    let mut min_x_px = f32::INFINITY;
    let mut decoded = String::new();

    for rec in &tag.records {
        if let Some(fid) = rec.font_id {
            cur_font = Some(fid);
            if first_font.is_none() {
                first_font = Some(fid);
            }
        }
        if let Some(c) = rec.color {
            if first_color.is_none() {
                first_color = Some(c);
            }
        }
        if let Some(h) = rec.text_height {
            cur_size_px = f32::from(h) / 20.0;
            if first_size_px.is_none() {
                first_size_px = Some(cur_size_px);
            }
        }
        if let Some(xo) = rec.x_offset {
            pen_x_px = f32::from(xo) / 20.0;
        }
        if let Some(yo) = rec.y_offset {
            if last_y_twips != Some(yo) {
                if !decoded.is_empty() && !decoded.ends_with('\n') {
                    decoded.push('\n');
                }
                lines += 1;
                last_y_twips = Some(yo);
            }
        } else if lines == 0 && !rec.glyphs.is_empty() {
            lines = 1;
        }

        if !rec.glyphs.is_empty() {
            min_x_px = min_x_px.min(pen_x_px);
        }
        for ge in &rec.glyphs {
            let gidx = ge.glyph_index as usize;
            let mut ch_opt = None;
            if let Some(fid) = cur_font {
                if let Some(ef) = embedded_fonts.get_or_load(movie, fid) {
                    ch_opt = ef.char_for_glyph_index(gidx);
                }
                if ch_opt.is_none() {
                    if let Some(tbl) = movie.font_code_tables.get(&fid) {
                        if let Some(&code) = tbl.get(gidx) {
                            ch_opt = char::from_u32(u32::from(code));
                        }
                    }
                }
            }
            if let Some(ch) = ch_opt {
                decoded.push(ch);
            }
            pen_x_px += ge.glyph_advance as f32 / 20.0;
            max_x_px = max_x_px.max(pen_x_px);
        }
    }

    let font_name = first_font.and_then(|fid| {
        movie.font_names.get(&fid).cloned().or_else(|| {
            embedded_fonts
                .get_or_load(movie, fid)
                .map(|ef| ef.font_name.clone())
                .filter(|s| !s.is_empty())
        })
    });
    let bounds = RectPx::from_rect_twips(tag.bounds);
    let measured_w = if min_x_px.is_finite() && max_x_px >= min_x_px {
        (max_x_px - min_x_px).max(bounds.w)
    } else {
        bounds.w.max(0.0)
    };
    let measured_h = bounds.h.max(cur_size_px * lines.max(1) as f32);
    if lines == 0 && !decoded.is_empty() {
        lines = 1;
    }

    (
        decoded,
        font_name,
        first_size_px,
        first_color,
        lines,
        measured_w,
        measured_h,
    )
}
