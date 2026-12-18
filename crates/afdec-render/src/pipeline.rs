//! Deterministic headless CPU rasterization pipeline (`tiny-skia`) and `measure_bounds` engine
//! (`docs/spec/04` §3 & `docs/spec/05` §4.5 #23–#24).

use crate::bitmap::BitmapCache;
use crate::error::RenderError;
use crate::filter::{
    apply_color_transform_pixmap, apply_swf_filters, composite_pixmap, concat_color_transform,
    estimate_filter_margin_px,
};
use crate::font::{
    measure_edit_text, render_define_text, render_edit_text, EmbeddedFontCache, SystemFontRegistry,
    SystemGlyphCache,
};
use crate::overlay::{draw_debug_overlay, OverlayViewport};
use crate::types::{
    ButtonStateKind, ChildBoxInfo, MeasureBoundsOutput, MeasureBoundsRequest, RenderCacheBudget,
    RenderMemoryStats, RenderOutput, RenderRequest, RenderTarget, MAX_RENDER_DIMENSION,
};
use afdec_core::{
    CharacterId, ColorTransform, Matrix2D, MovieId, RectPx, Rgba, SymbolSelector, SymbolTarget,
    SymbolUri,
};
use afdec_graph::{EffectiveFrameInstance, MovieSnapshot, SymbolKind, WorkspaceGraph};
use afdec_swf::tag::{BlendMode as SwfBlendMode, SwfFilter};
use afdec_swf::{TagPayload, TypedTag};
use afdec_vg::{
    decode_morph_shape_data, extract_layers_from_swf_shape, extract_shape_spec,
    interpolate_morph_shape, primitive_to_quad_contours, CoordUnit, LineCap, LineJoin,
    QuadSegmentF64, SpreadMode as VgSpreadMode, SwfMorphShapeData, VgFill, VgLayer, VgShapeSpec,
    VgStroke,
};
use rustc_hash::FxHashMap;
use std::io::Cursor;
use std::sync::Arc;
use std::time::Instant;
use tiny_skia::{
    Color, FillRule, FilterQuality, GradientStop as SkiaGradientStop, LineCap as SkiaLineCap,
    LineJoin as SkiaLineJoin, LinearGradient, Mask, MaskType, Paint, Path as SkiaPath, PathBuilder,
    Pattern, Pixmap, Point as SkiaPoint, RadialGradient, Rect as SkiaRect, Shader,
    SpreadMode as SkiaSpreadMode, Stroke, Transform,
};

/// Maximum display-tree recursion depth (guards against cyclic `DefineSprite` / `ImportAssets`).
pub(crate) const MAX_DISPLAY_DEPTH: usize = 64;

/// Outward endpoint & unit tangent direction for rendering mixed `start_cap != end_cap` strokes.
#[derive(Debug, Clone, Copy)]
struct OpenStrokeEndpoints {
    start_x: f32,
    start_y: f32,
    start_dx: f32,
    start_dy: f32,
    end_x: f32,
    end_y: f32,
    end_dx: f32,
    end_dy: f32,
}

/// Cached pre-compiled `tiny_skia` layer for fast repeated renders of `DefineShape1..4`.
#[derive(Debug)]
struct CachedLayer {
    fill: Option<VgFill>,
    stroke: Option<VgStroke>,
    path: Option<SkiaPath>,
    open_endpoints: Vec<OpenStrokeEndpoints>,
}

#[derive(Debug)]
struct CachedShape {
    uses_fill_winding: bool,
    bounds_px: RectPx,
    layers: Vec<CachedLayer>,
    heap_bytes: usize,
}

#[inline]
fn vec_alloc_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * std::mem::size_of::<T>()
}

/// Deterministic, synchronous, `Send + Sync` headless SWF rasterizer backed by `tiny-skia`.
///
/// Owns all font/bitmap/vector caches internally (zero global mutable static state).
#[derive(Debug)]
pub struct HeadlessRenderer {
    pub(crate) sys_fonts: Arc<SystemFontRegistry>,
    pub(crate) sys_glyphs: SystemGlyphCache,
    pub(crate) bitmaps: BitmapCache,
    pub(crate) embedded_fonts: EmbeddedFontCache,
    shapes: FxHashMap<(MovieId, CharacterId), Option<Arc<CachedShape>>>,
    morphs: FxHashMap<(MovieId, CharacterId), Option<Arc<SwfMorphShapeData>>>,
    movie_tokens: FxHashMap<MovieId, (usize, usize, u64)>,
    budget: RenderCacheBudget,
}

impl Default for HeadlessRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl HeadlessRenderer {
    /// Creates a new [`HeadlessRenderer`] with on-demand Latin/CJK font discovery.
    pub fn new() -> Self {
        Self::with_cache_budget(RenderCacheBudget::default())
    }

    /// Creates a new [`HeadlessRenderer`] configured with an explicit [`RenderCacheBudget`].
    pub fn with_cache_budget(budget: RenderCacheBudget) -> Self {
        Self {
            sys_fonts: Arc::new(SystemFontRegistry::discover_host_fonts()),
            sys_glyphs: SystemGlyphCache::with_budget(budget),
            bitmaps: BitmapCache::new(),
            embedded_fonts: EmbeddedFontCache::new(),
            shapes: FxHashMap::default(),
            morphs: FxHashMap::default(),
            movie_tokens: FxHashMap::default(),
            budget,
        }
    }

    /// Returns the active [`RenderCacheBudget`].
    #[inline]
    pub fn cache_budget(&self) -> RenderCacheBudget {
        self.budget
    }

    /// Updates the active [`RenderCacheBudget`] and immediately evicts surplus glyph/outline entries.
    pub fn set_cache_budget(&mut self, budget: RenderCacheBudget) {
        self.budget = budget;
        self.sys_glyphs.set_budget(budget);
        self.enforce_cache_budget();
    }

    /// Enforces [`RenderCacheBudget`] limits across glyph caches and loaded host font outline files.
    pub fn enforce_cache_budget(&mut self) {
        let max_g = self.budget.max_glyph_entries;
        if max_g == 0 {
            self.embedded_fonts.enforce_max_glyph_entries(0);
            self.sys_glyphs.enforce_max_entries(0);
        } else {
            let emb = self.embedded_fonts.glyph_entry_count();
            let sys = self.sys_glyphs.glyph_entry_count();
            if emb + sys > max_g {
                if sys == 0 {
                    self.embedded_fonts.enforce_max_glyph_entries(max_g);
                } else if emb == 0 {
                    self.sys_glyphs.enforce_max_entries(max_g);
                } else {
                    let emb_cap = emb.min(max_g / 2);
                    let sys_cap = max_g - emb_cap;
                    self.embedded_fonts.enforce_max_glyph_entries(emb_cap);
                    self.sys_glyphs.enforce_max_entries(sys_cap);
                }
            }
        }
        self.sys_fonts
            .enforce_outline_budget(self.budget.max_outline_bytes);
    }

    /// Unloads all idle resident `.ttf` / `.ttc` outline file buffers from memory while preserving
    /// lightweight font metrics tables and already-compiled `SkiaPath` glyph outlines.
    pub fn purge_unused_font_outlines(&self) -> usize {
        self.sys_fonts.purge_unused_font_outlines()
    }

    /// Returns exact resident memory breakdown across font tables, outline files, glyph caches,
    /// decoded bitmaps, and compiled vector shapes (`P0-2`).
    pub fn memory_stats(&self) -> RenderMemoryStats {
        let font_metrics_table_bytes = self.sys_fonts.font_metrics_table_bytes();
        let loaded_font_outline_bytes = self.sys_fonts.loaded_font_outline_bytes();
        let loaded_font_file_count = self.sys_fonts.loaded_font_file_count();
        let glyph_cache_entries =
            self.sys_glyphs.glyph_entry_count() + self.embedded_fonts.glyph_entry_count();
        let glyph_cache_bytes =
            self.sys_glyphs.glyph_cache_bytes() + self.embedded_fonts.glyph_cache_bytes();

        let total_bytes = font_metrics_table_bytes
            + loaded_font_outline_bytes
            + glyph_cache_bytes
            + self.embedded_fonts.metadata_bytes()
            + self.bitmaps.resident_bytes()
            + self.shape_cache_bytes()
            + self.morph_cache_bytes();

        RenderMemoryStats {
            font_metrics_table_bytes,
            loaded_font_outline_bytes,
            loaded_font_file_count,
            glyph_cache_entries,
            glyph_cache_bytes,
            total_bytes,
        }
    }

    /// Returns total resident cache bytes currently held by this [`HeadlessRenderer`].
    #[inline]
    pub fn resident_cache_bytes(&self) -> usize {
        self.memory_stats().total_bytes
    }

    fn shape_cache_bytes(&self) -> usize {
        if self.shapes.capacity() == 0 {
            return 0;
        }
        let table = self.shapes.capacity()
            * std::mem::size_of::<((MovieId, CharacterId), Option<Arc<CachedShape>>)>();
        let entries: usize = self
            .shapes
            .values()
            .flatten()
            .map(|s| s.heap_bytes)
            .sum();
        table + entries
    }

    fn morph_cache_bytes(&self) -> usize {
        if self.morphs.capacity() == 0 {
            return 0;
        }
        let table = self.morphs.capacity()
            * std::mem::size_of::<((MovieId, CharacterId), Option<Arc<SwfMorphShapeData>>)>();
        let entries: usize = self
            .morphs
            .values()
            .flatten()
            .map(|m| {
                std::mem::size_of::<SwfMorphShapeData>()
                    + vec_alloc_bytes(&m.fill_styles)
                    + vec_alloc_bytes(&m.line_styles)
                    + vec_alloc_bytes(&m.start_edges)
                    + vec_alloc_bytes(&m.end_edges)
            })
            .sum();
        table + entries
    }

    /// Returns a reference to the discovered host [`SystemFontRegistry`].
    pub fn system_fonts(&self) -> &SystemFontRegistry {
        &self.sys_fonts
    }

    /// Clears cached shapes/bitmaps/fonts/glyphs and unloads resident host font outline buffers
    /// (call after mutating a workspace if reusing the same renderer, or to reclaim render memory).
    pub fn clear_caches(&mut self) {
        self.sys_glyphs = SystemGlyphCache::with_budget(self.budget);
        self.bitmaps = BitmapCache::new();
        self.embedded_fonts = EmbeddedFontCache::new();
        self.shapes = FxHashMap::default();
        self.morphs = FxHashMap::default();
        self.movie_tokens = FxHashMap::default();
        self.sys_fonts.purge_unused_font_outlines();
    }

    /// Synchronizes per-movie SWF symbol caches against `ws`, invalidating only `MovieId`s whose
    /// [`MovieSnapshot`] changed while keeping host `sys_fonts` and `sys_glyphs` warm.
    pub(crate) fn sync_workspace_caches(&mut self, ws: &WorkspaceGraph) {
        let stale_removed: Vec<MovieId> = self
            .movie_tokens
            .keys()
            .copied()
            .filter(|mid| !ws.movies.contains_key(mid))
            .collect();
        for mid in stale_removed {
            self.invalidate_movie_caches(mid);
            self.movie_tokens.remove(&mid);
        }
        for (&mid, movie_arc) in &ws.movies {
            let mut hash_mix =
                (movie_arc.size_bytes as u64) ^ ((movie_arc.symbols.len() as u64) << 32);
            for fp in movie_arc.entity_hashes.values() {
                let b = fp.content_hash.as_bytes();
                if b.len() >= 8 {
                    hash_mix ^= u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                }
            }
            let token = (
                Arc::as_ptr(movie_arc) as usize,
                Arc::as_ptr(&movie_arc.entity_hashes) as usize,
                hash_mix,
            );
            if self.movie_tokens.get(&mid).copied() != Some(token) {
                if self.movie_tokens.contains_key(&mid) {
                    self.invalidate_movie_caches(mid);
                }
                self.movie_tokens.insert(mid, token);
            }
        }
    }

    fn invalidate_movie_caches(&mut self, movie_id: MovieId) {
        self.bitmaps.invalidate_movie(movie_id);
        self.embedded_fonts.invalidate_movie(movie_id);
        self.shapes.retain(|&(mid, _), _| mid != movie_id);
        if self.shapes.is_empty() {
            self.shapes = FxHashMap::default();
        }
        self.morphs.retain(|&(mid, _), _| mid != movie_id);
        if self.morphs.is_empty() {
            self.morphs = FxHashMap::default();
        }
    }

    /// Evaluates the logical world viewport [`RectPx`] that [`Self::render`] would target for `req`.
    pub(crate) fn compute_request_world_bounds(
        &mut self,
        ws: &WorkspaceGraph,
        req: &RenderRequest,
    ) -> Result<RectPx, RenderError> {
        let padding = if req.padding_px.is_finite() {
            req.padding_px.max(0.0)
        } else {
            4.0
        };
        let resolved_root = resolve_render_root(ws, &req.target)?;
        let isolated = if let Some(ref path_str) = req.isolate_child_path {
            let trimmed = path_str.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(self.resolve_isolated_child(ws, &resolved_root, trimmed)?)
            }
        } else {
            None
        };

        let world_bounds = if let Some(explicit) = req.region_px {
            normalize_rect_px(explicit)
        } else if let Some(ref iso) = isolated {
            let raw = self
                .measure_character_world_bounds(
                    ws,
                    iso.movie_id,
                    iso.char_id,
                    iso.frame,
                    iso.ratio,
                    iso.button_state,
                    iso.world_ts,
                    0,
                )
                .unwrap_or_else(|| RectPx::new(0.0, 0.0, 64.0, 64.0));
            expand_rect_px(raw, padding)
        } else {
            match &resolved_root {
                ResolvedRoot::Stage { movie_id, frame } => {
                    let movie = &ws.movies[movie_id];
                    let stage_rect = RectPx::from_rect_twips(movie.container.header.frame_size);
                    if stage_rect.w > 0.5 && stage_rect.h > 0.5 {
                        stage_rect
                    } else {
                        let raw = self
                            .measure_timeline_bounds(
                                ws,
                                *movie_id,
                                CharacterId::STAGE,
                                *frame,
                                Transform::identity(),
                                0,
                            )
                            .unwrap_or_else(|| RectPx::new(0.0, 0.0, 550.0, 400.0));
                        expand_rect_px(raw, padding)
                    }
                }
                ResolvedRoot::Symbol {
                    movie_id,
                    char_id,
                    frame,
                } => {
                    let raw = self
                        .measure_character_world_bounds(
                            ws,
                            *movie_id,
                            *char_id,
                            *frame,
                            None,
                            None,
                            Transform::identity(),
                            0,
                        )
                        .unwrap_or_else(|| RectPx::new(0.0, 0.0, 64.0, 64.0));
                    expand_rect_px(raw, padding)
                }
                ResolvedRoot::ButtonState {
                    movie_id,
                    char_id,
                    state,
                } => {
                    let raw = self
                        .measure_character_world_bounds(
                            ws,
                            *movie_id,
                            *char_id,
                            1,
                            None,
                            Some(*state),
                            Transform::identity(),
                            0,
                        )
                        .unwrap_or_else(|| RectPx::new(0.0, 0.0, 64.0, 64.0));
                    expand_rect_px(raw, padding)
                }
            }
        };
        Ok(world_bounds)
    }

    /// Deterministically rasterizes `req` against `ws` into an RGBA8 PNG + structured `child_boxes`.
    pub fn render(
        &mut self,
        ws: &WorkspaceGraph,
        req: &RenderRequest,
    ) -> Result<RenderOutput, RenderError> {
        let t0 = Instant::now();
        self.sync_workspace_caches(ws);
        let scale = if req.scale.is_finite() {
            req.scale.clamp(0.05, 16.0)
        } else {
            1.0
        };
        let padding = if req.padding_px.is_finite() {
            req.padding_px.max(0.0)
        } else {
            4.0
        };

        // 1. Resolve root render target (Stage, Symbol, or ButtonState)
        let resolved_root = resolve_render_root(ws, &req.target)?;

        // 2. If `isolate_child_path` is provided, locate the exact isolated child subtree
        let isolated = if let Some(ref path_str) = req.isolate_child_path {
            let trimmed = path_str.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(self.resolve_isolated_child(ws, &resolved_root, trimmed)?)
            }
        } else {
            None
        };

        // 3. Determine logical world bounds
        let world_bounds = if let Some(explicit) = req.region_px {
            normalize_rect_px(explicit)
        } else if let Some(ref iso) = isolated {
            let raw = self
                .measure_character_world_bounds(
                    ws,
                    iso.movie_id,
                    iso.char_id,
                    iso.frame,
                    iso.ratio,
                    iso.button_state,
                    iso.world_ts,
                    0,
                )
                .unwrap_or_else(|| RectPx::new(0.0, 0.0, 64.0, 64.0));
            expand_rect_px(raw, padding)
        } else {
            match &resolved_root {
                ResolvedRoot::Stage { movie_id, frame } => {
                    let movie = &ws.movies[movie_id];
                    let stage_rect = RectPx::from_rect_twips(movie.container.header.frame_size);
                    if stage_rect.w > 0.5 && stage_rect.h > 0.5 {
                        stage_rect
                    } else {
                        let raw = self
                            .measure_timeline_bounds(
                                ws,
                                *movie_id,
                                CharacterId::STAGE,
                                *frame,
                                Transform::identity(),
                                0,
                            )
                            .unwrap_or_else(|| RectPx::new(0.0, 0.0, 550.0, 400.0));
                        expand_rect_px(raw, padding)
                    }
                }
                ResolvedRoot::Symbol {
                    movie_id,
                    char_id,
                    frame,
                } => {
                    let raw = self
                        .measure_character_world_bounds(
                            ws,
                            *movie_id,
                            *char_id,
                            *frame,
                            None,
                            None,
                            Transform::identity(),
                            0,
                        )
                        .unwrap_or_else(|| RectPx::new(0.0, 0.0, 64.0, 64.0));
                    expand_rect_px(raw, padding)
                }
                ResolvedRoot::ButtonState {
                    movie_id,
                    char_id,
                    state,
                } => {
                    let raw = self
                        .measure_character_world_bounds(
                            ws,
                            *movie_id,
                            *char_id,
                            1,
                            None,
                            Some(*state),
                            Transform::identity(),
                            0,
                        )
                        .unwrap_or_else(|| RectPx::new(0.0, 0.0, 64.0, 64.0));
                    expand_rect_px(raw, padding)
                }
            }
        };

        let width_px = ((world_bounds.w * scale).ceil() as u32).max(1);
        let height_px = ((world_bounds.h * scale).ceil() as u32).max(1);
        if width_px > MAX_RENDER_DIMENSION || height_px > MAX_RENDER_DIMENSION {
            return Err(RenderError::DimensionsExceeded {
                width: width_px,
                height: height_px,
                max_dim: MAX_RENDER_DIMENSION,
            });
        }

        let mut pixmap = Pixmap::new(width_px, height_px).ok_or_else(|| {
            RenderError::RenderFailed {
                target: format!("{:?}", req.target),
                reason: format!("failed to allocate {width_px}x{height_px} Pixmap"),
            }
        })?;

        if let Some(bg) = req.background {
            pixmap.fill(Color::from_rgba8(bg.0.r, bg.0.g, bg.0.b, bg.0.a));
        }

        // Viewport transform: maps world logical px -> output PNG image px
        let viewport_ts =
            Transform::from_scale(scale, scale).pre_translate(-world_bounds.x, -world_bounds.y);
        let vp_info = OverlayViewport {
            world_x_px: world_bounds.x,
            world_y_px: world_bounds.y,
            scale,
        };

        let mut child_boxes = Vec::new();

        // 4. Execute rasterization
        if let Some(ref iso) = isolated {
            let full_ts = viewport_ts.pre_concat(iso.world_ts);
            self.render_instance_with_effects(
                ws,
                &mut pixmap,
                iso.movie_id,
                iso.char_id,
                iso.frame,
                iso.ratio,
                iso.button_state,
                full_ts,
                scale,
                ColorTransform::IDENTITY,
                iso.color_transform,
                iso.blend_mode,
                &iso.filters,
                None,
                None,
                false,
                0,
            );
            let wb = self
                .measure_character_world_bounds(
                    ws,
                    iso.movie_id,
                    iso.char_id,
                    iso.frame,
                    iso.ratio,
                    iso.button_state,
                    iso.world_ts,
                    0,
                )
                .unwrap_or(world_bounds);
            let movie = &ws.movies[&iso.movie_id];
            child_boxes.push(ChildBoxInfo {
                depth: iso.depth,
                character_id: iso.char_id,
                uri: symbol_uri_for(movie, iso.char_id),
                kind: movie.symbols.get(&iso.char_id).map(|e| e.kind),
                instance_name: iso.instance_name.clone(),
                bounds_world_px: wb,
                bounds_image_px: world_rect_to_image(wb, &vp_info),
                clipped_by_depth: None,
            });
        } else {
            match &resolved_root {
                ResolvedRoot::Stage { movie_id, frame } => {
                    self.render_timeline(
                        ws,
                        &mut pixmap,
                        *movie_id,
                        CharacterId::STAGE,
                        *frame,
                        viewport_ts,
                        scale,
                        ColorTransform::IDENTITY,
                        None,
                        None,
                        false,
                        0,
                        Some((&vp_info, &mut child_boxes)),
                    );
                }
                ResolvedRoot::Symbol {
                    movie_id,
                    char_id,
                    frame,
                } => {
                    self.render_character(
                        ws,
                        &mut pixmap,
                        *movie_id,
                        *char_id,
                        *frame,
                        None,
                        None,
                        viewport_ts,
                        scale,
                        ColorTransform::IDENTITY,
                        None,
                        None,
                        false,
                        0,
                        Some((&vp_info, &mut child_boxes)),
                    );
                }
                ResolvedRoot::ButtonState {
                    movie_id,
                    char_id,
                    state,
                } => {
                    self.render_button(
                        ws,
                        &mut pixmap,
                        *movie_id,
                        *char_id,
                        *state,
                        viewport_ts,
                        scale,
                        ColorTransform::IDENTITY,
                        None,
                        None,
                        false,
                        0,
                        Some((&vp_info, &mut child_boxes)),
                    );
                }
            }
        }

        // 5. Optional AI multimodal debug_overlay
        if let Some(ref overlay_opts) = req.debug_overlay {
            draw_debug_overlay(&mut pixmap, overlay_opts, &vp_info, &child_boxes);
        }

        // 6. Demultiply premultiplied Pixmap -> straight RGBA8 & encode standard PNG
        let rgba_pixels = demultiply_pixmap(&pixmap);
        let png_bytes = encode_rgba8_png(width_px, height_px, &rgba_pixels)?;
        self.enforce_cache_budget();

        Ok(RenderOutput {
            width_px,
            height_px,
            world_bounds_px: world_bounds,
            child_boxes,
            rgba_pixels,
            png_bytes,
            render_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Evaluates tight logical bounds, top-level child boxes, and `DefineEditText` text overflow
    /// diagnostics (`visual.measure_bounds`, `docs/spec/05` §4.5 #24).
    pub fn measure_bounds(
        &mut self,
        ws: &WorkspaceGraph,
        req: &MeasureBoundsRequest,
    ) -> Result<MeasureBoundsOutput, RenderError> {
        self.sync_workspace_caches(ws);
        let movie_id = ws.movie_id_by_alias(&req.uri.movie)?;
        let movie = &ws.movies[&movie_id];
        let char_id = movie.resolve_symbol_target(&req.uri.target)?;
        let frame = req.frame.unwrap_or(1).max(1);

        let (eff_mid, eff_cid) = resolve_import_chain(ws, movie_id, char_id, 0);
        let eff_movie = &ws.movies[&eff_mid];

        // Check if target is a DefineEditText for text layout & overflow diagnostics
        let mut text_lines = None;
        let mut text_measured_width_px = None;
        let mut text_measured_height_px = None;
        let mut text_overflows_box = None;

        if let Some(entry) = eff_movie.symbols.get(&eff_cid) {
            if let Some(slot) = eff_movie.container.tags.get(entry.tag_index) {
                if let TagPayload::Parsed(ref typed) = slot.payload {
                    if let TypedTag::DefineEditText(ref et) = **typed {
                        let m = measure_edit_text(
                            eff_movie,
                            et,
                            req.override_text.as_deref(),
                            &mut self.embedded_fonts,
                            &self.sys_fonts,
                            &mut self.sys_glyphs,
                        );
                        text_lines = Some(m.lines);
                        text_measured_width_px = Some(m.measured_width_px);
                        text_measured_height_px = Some(m.measured_height_px);
                        text_overflows_box = Some(m.overflows_box);
                    }
                }
            }
        }

        let bounds_px = if eff_cid.is_stage() {
            let sr = RectPx::from_rect_twips(eff_movie.container.header.frame_size);
            if sr.w > 0.5 && sr.h > 0.5 {
                sr
            } else {
                self.measure_timeline_bounds(
                    ws,
                    eff_mid,
                    CharacterId::STAGE,
                    frame,
                    Transform::identity(),
                    0,
                )
                .unwrap_or_else(|| RectPx::new(0.0, 0.0, 0.0, 0.0))
            }
        } else {
            self.measure_character_world_bounds(
                ws,
                eff_mid,
                eff_cid,
                frame,
                None,
                None,
                Transform::identity(),
                0,
            )
            .unwrap_or_else(|| RectPx::new(0.0, 0.0, 0.0, 0.0))
        };

        let vp = OverlayViewport {
            world_x_px: bounds_px.x,
            world_y_px: bounds_px.y,
            scale: 1.0,
        };
        let mut child_boxes = Vec::new();
        if let Some(tl) = eff_movie.timelines.get(&eff_cid) {
            let eval = tl.evaluate_frame(clamp_frame(frame, tl.frame_count));
            let mut active_clips: Vec<(u16, Option<RectPx>)> = Vec::new();
            for (&depth, inst) in &eval {
                while active_clips.last().is_some_and(|(cd, _)| *cd < depth) {
                    active_clips.pop();
                }
                let child_ts = matrix_to_skia_px(&inst.matrix);
                let child_frame = compute_nested_sprite_frame(ws, eff_mid, inst, tl, frame);
                if let Some(cd) = inst.clip_depth.filter(|&c| c > 0 && c >= depth) {
                    let mut mask_wb = self.measure_character_world_bounds(
                        ws,
                        eff_mid,
                        inst.character_id,
                        child_frame,
                        inst.ratio,
                        None,
                        child_ts,
                        1,
                    );
                    if let Some((_, Some(prev_wb))) = active_clips.last() {
                        mask_wb = mask_wb.and_then(|mb| intersect_rect_px(*prev_wb, mb));
                    }
                    active_clips.push((cd, mask_wb));
                    continue;
                }
                if inst.visible == Some(false) {
                    continue;
                }
                let mut wb = self
                    .measure_character_world_bounds(
                        ws,
                        eff_mid,
                        inst.character_id,
                        child_frame,
                        inst.ratio,
                        None,
                        child_ts,
                        1,
                    )
                    .unwrap_or_else(|| RectPx::new(inst.matrix.tx.to_px_f32(), inst.matrix.ty.to_px_f32(), 0.0, 0.0));
                if let Some(ref flt) = inst.filters {
                    let swf_flt: Vec<SwfFilter> = flt.iter().map(SwfFilter::from).collect();
                    let margin = estimate_filter_margin_px(&swf_flt, 1.0) as f32;
                    if margin > 0.0 {
                        wb = expand_rect_px(wb, margin);
                    }
                }
                if let Some((_, Some(clip_wb))) = active_clips.last() {
                    wb = intersect_rect_px(wb, *clip_wb)
                        .unwrap_or_else(|| RectPx::new(wb.x, wb.y, 0.0, 0.0));
                }
                child_boxes.push(ChildBoxInfo {
                    depth,
                    character_id: inst.character_id,
                    uri: symbol_uri_for(eff_movie, inst.character_id),
                    kind: eff_movie.symbols.get(&inst.character_id).map(|e| e.kind),
                    instance_name: inst.instance_name.clone(),
                    bounds_world_px: wb,
                    bounds_image_px: world_rect_to_image(wb, &vp),
                    clipped_by_depth: active_clips.last().map(|(cd, _)| *cd),
                });
            }
        }

        self.enforce_cache_budget();

        Ok(MeasureBoundsOutput {
            bounds_px,
            text_lines,
            text_measured_width_px,
            text_measured_height_px,
            text_overflows_box,
            child_boxes,
        })
    }

    // ========================================================================
    // Isolate Child Path Resolution
    // ========================================================================

    pub(crate) fn resolve_isolated_child(
        &self,
        ws: &WorkspaceGraph,
        root: &ResolvedRoot,
        path_str: &str,
    ) -> Result<IsolatedChild, RenderError> {
        let segments: Vec<&str> = path_str
            .split('/')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if segments.is_empty() {
            return Err(RenderError::RenderFailed {
                target: path_str.to_owned(),
                reason: "empty isolate_child_path".to_owned(),
            });
        }

        let (mut cur_mid, mut cur_cid, mut cur_frame, mut cur_button) = match *root {
            ResolvedRoot::Stage { movie_id, frame } => (movie_id, CharacterId::STAGE, frame, None),
            ResolvedRoot::Symbol {
                movie_id,
                char_id,
                frame,
            } => (movie_id, char_id, frame, None),
            ResolvedRoot::ButtonState {
                movie_id,
                char_id,
                state,
            } => (movie_id, char_id, 1, Some(state)),
        };

        let mut acc_ts = Transform::identity();
        let mut acc_cx = ColorTransform::IDENTITY;
        let mut last_depth = 0u16;
        let mut last_name: Option<String> = None;
        let mut last_ratio: Option<u16> = None;
        let mut last_blend = SwfBlendMode::Normal;
        let mut last_filters: Vec<SwfFilter> = Vec::new();

        for seg in segments {
            let (eff_mid, eff_cid) = resolve_import_chain(ws, cur_mid, cur_cid, 0);
            let movie = &ws.movies[&eff_mid];

            if let Some(bstate) = cur_button.take() {
                let records = collect_button_state_records(movie, eff_cid, bstate);
                let matched = records
                    .into_iter()
                    .find(|rec| button_record_matches_segment(movie, rec, seg))
                    .ok_or_else(|| RenderError::RenderFailed {
                        target: path_str.to_owned(),
                        reason: format!(
                            "button child `{seg}` not found in symbol #{} ({bstate:?})",
                            eff_cid.0
                        ),
                    })?;
                acc_ts = acc_ts.pre_concat(matrix_to_skia_px(&matched.matrix));
                acc_cx = concat_color_transform(acc_cx, matched.color_transform);
                last_depth = matched.depth;
                last_name = None;
                last_ratio = None;
                last_blend = matched.blend_mode;
                last_filters = matched.filters;
                cur_mid = eff_mid;
                cur_cid = matched.character_id;
                cur_frame = 1;
                continue;
            }

            let tl = movie.timelines.get(&eff_cid).ok_or_else(|| {
                RenderError::RenderFailed {
                    target: path_str.to_owned(),
                    reason: format!("symbol #{} does not own a timeline to search `{seg}`", eff_cid.0),
                }
            })?;
            let eval = tl.evaluate_frame(clamp_frame(cur_frame, tl.frame_count));
            let inst = eval
                .values()
                .find(|inst| instance_matches_segment(movie, inst, seg))
                .ok_or_else(|| RenderError::RenderFailed {
                    target: path_str.to_owned(),
                    reason: format!(
                        "child `{seg}` not found on frame {cur_frame} of symbol #{}",
                        eff_cid.0
                    ),
                })?;

            acc_ts = acc_ts.pre_concat(matrix_to_skia_px(&inst.matrix));
            acc_cx = concat_color_transform(acc_cx, inst.color_transform);
            last_depth = inst.depth;
            last_name = inst.instance_name.clone();
            last_ratio = inst.ratio;
            last_blend = inst
                .blend_mode
                .map(SwfBlendMode::from)
                .unwrap_or(SwfBlendMode::Normal);
            last_filters = inst
                .filters
                .as_ref()
                .map(|fl| fl.iter().map(SwfFilter::from).collect())
                .unwrap_or_default();
            cur_frame = compute_nested_sprite_frame(ws, eff_mid, inst, tl, cur_frame);
            cur_mid = eff_mid;
            cur_cid = inst.character_id;
        }

        Ok(IsolatedChild {
            movie_id: cur_mid,
            char_id: cur_cid,
            frame: cur_frame,
            ratio: last_ratio,
            button_state: None,
            depth: last_depth,
            instance_name: last_name,
            world_ts: acc_ts,
            color_transform: acc_cx,
            blend_mode: last_blend,
            filters: last_filters,
        })
    }

    // ========================================================================
    // World Bounds Evaluator
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn measure_character_world_bounds(
        &mut self,
        ws: &WorkspaceGraph,
        movie_id: MovieId,
        char_id: CharacterId,
        frame: u16,
        ratio: Option<u16>,
        button_state: Option<ButtonStateKind>,
        world_ts: Transform,
        depth: usize,
    ) -> Option<RectPx> {
        if depth >= MAX_DISPLAY_DEPTH {
            return None;
        }
        let (eff_mid, eff_cid) = resolve_import_chain(ws, movie_id, char_id, 0);
        let movie = ws.movies.get(&eff_mid)?;

        if eff_cid.is_stage() {
            return self.measure_timeline_bounds(ws, eff_mid, eff_cid, frame, world_ts, depth);
        }

        let entry = movie.symbols.get(&eff_cid)?;
        let slot = movie.container.tags.get(entry.tag_index)?;
        let TagPayload::Parsed(ref typed) = slot.payload else {
            return None;
        };

        match &**typed {
            TypedTag::DefineShape(s) => {
                let local = RectPx::from_rect_twips(s.shape_bounds);
                if local.w > 0.0 || local.h > 0.0 {
                    Some(transform_rect_px(local, world_ts))
                } else {
                    let cached = self.get_or_load_shape(movie, eff_cid)?;
                    Some(transform_rect_px(cached.bounds_px, world_ts))
                }
            }
            TypedTag::DefineMorphShape(m) => {
                let t = f32::from(ratio.unwrap_or(0)) / 65535.0;
                let sb = RectPx::from_rect_twips(m.start_bounds);
                let eb = RectPx::from_rect_twips(m.end_bounds);
                let min_x = sb.x + (eb.x - sb.x) * t;
                let min_y = sb.y + (eb.y - sb.y) * t;
                let max_x = (sb.x + sb.w) + ((eb.x + eb.w) - (sb.x + sb.w)) * t;
                let max_y = (sb.y + sb.h) + ((eb.y + eb.h) - (sb.y + sb.h)) * t;
                Some(transform_rect_px(
                    RectPx::new(min_x, min_y, (max_x - min_x).max(0.0), (max_y - min_y).max(0.0)),
                    world_ts,
                ))
            }
            TypedTag::DefineSprite(_) => {
                self.measure_timeline_bounds(ws, eff_mid, eff_cid, frame, world_ts, depth + 1)
            }
            TypedTag::DefineButton(_) | TypedTag::DefineButton2(_) => {
                let state = button_state.unwrap_or(ButtonStateKind::Up);
                let records = collect_button_state_records(movie, eff_cid, state);
                let mut acc: Option<RectPx> = None;
                for rec in records {
                    let child_ts = world_ts.pre_concat(matrix_to_skia_px(&rec.matrix));
                    if let Some(mut b) = self.measure_character_world_bounds(
                        ws,
                        eff_mid,
                        rec.character_id,
                        1,
                        None,
                        None,
                        child_ts,
                        depth + 1,
                    ) {
                        let margin = estimate_filter_margin_px(&rec.filters, 1.0) as f32;
                        if margin > 0.0 {
                            b = expand_rect_px(b, margin);
                        }
                        acc = Some(acc.map_or(b, |p| union_rect_px(p, b)));
                    }
                }
                acc
            }
            TypedTag::DefineText(t) => {
                let local = RectPx::from_rect_twips(t.bounds);
                Some(transform_rect_px(local, world_ts))
            }
            TypedTag::DefineEditText(t) => {
                let local = RectPx::from_rect_twips(t.bounds);
                Some(transform_rect_px(local, world_ts))
            }
            TypedTag::DefineBits(_)
            | TypedTag::DefineBitsJpeg2(_)
            | TypedTag::DefineBitsJpeg3(_)
            | TypedTag::DefineBitsJpeg4(_)
            | TypedTag::DefineBitsLossless(_) => {
                let pix = self.bitmaps.get_or_decode(movie, eff_cid)?;
                let local = RectPx::new(0.0, 0.0, pix.width() as f32, pix.height() as f32);
                Some(transform_rect_px(local, world_ts))
            }
            _ => None,
        }
    }

    pub(crate) fn measure_timeline_bounds(
        &mut self,
        ws: &WorkspaceGraph,
        movie_id: MovieId,
        owner_id: CharacterId,
        frame: u16,
        world_ts: Transform,
        depth: usize,
    ) -> Option<RectPx> {
        if depth >= MAX_DISPLAY_DEPTH {
            return None;
        }
        let movie = ws.movies.get(&movie_id)?;
        let tl = movie.timelines.get(&owner_id)?;
        let eval = tl.evaluate_frame(clamp_frame(frame, tl.frame_count));

        let mut acc: Option<RectPx> = None;
        let mut active_clips: Vec<(u16, Option<RectPx>)> = Vec::new();
        for (&inst_depth, inst) in &eval {
            while active_clips.last().is_some_and(|(cd, _)| *cd < inst_depth) {
                active_clips.pop();
            }
            let child_ts = world_ts.pre_concat(matrix_to_skia_px(&inst.matrix));
            let child_frame = compute_nested_sprite_frame(ws, movie_id, inst, tl, frame);
            if let Some(cd) = inst.clip_depth.filter(|&c| c > 0 && c >= inst_depth) {
                let mut mask_b = self.measure_character_world_bounds(
                    ws,
                    movie_id,
                    inst.character_id,
                    child_frame,
                    inst.ratio,
                    None,
                    child_ts,
                    depth + 1,
                );
                if let Some((_, Some(prev_b))) = active_clips.last() {
                    mask_b = mask_b.and_then(|mb| intersect_rect_px(*prev_b, mb));
                }
                active_clips.push((cd, mask_b));
                continue;
            }
            if inst.visible == Some(false) {
                continue;
            }
            if let Some(mut b) = self.measure_character_world_bounds(
                ws,
                movie_id,
                inst.character_id,
                child_frame,
                inst.ratio,
                None,
                child_ts,
                depth + 1,
            ) {
                if let Some(ref flt) = inst.filters {
                    let swf_flt: Vec<SwfFilter> = flt.iter().map(SwfFilter::from).collect();
                    let margin = estimate_filter_margin_px(&swf_flt, 1.0) as f32;
                    if margin > 0.0 {
                        b = expand_rect_px(b, margin);
                    }
                }
                if let Some((_, Some(clip_b))) = active_clips.last() {
                    if let Some(clipped) = intersect_rect_px(b, *clip_b) {
                        acc = Some(acc.map_or(clipped, |p| union_rect_px(p, clipped)));
                    }
                } else {
                    acc = Some(acc.map_or(b, |p| union_rect_px(p, b)));
                }
            }
        }
        acc
    }

    // ========================================================================
    // Recursive Display-Tree Rasterizer
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn render_timeline(
        &mut self,
        ws: &WorkspaceGraph,
        pixmap: &mut Pixmap,
        movie_id: MovieId,
        owner_id: CharacterId,
        frame: u16,
        world_ts: Transform,
        canvas_scale: f32,
        parent_cx: ColorTransform,
        scale9: Option<ActiveScale9>,
        parent_mask: Option<&Mask>,
        force_opaque_mask: bool,
        depth: usize,
        mut record_boxes: Option<(&OverlayViewport, &mut Vec<ChildBoxInfo>)>,
    ) {
        if depth >= MAX_DISPLAY_DEPTH {
            return;
        }
        let Some(movie) = ws.movies.get(&movie_id).cloned() else {
            return;
        };
        let Some(tl) = movie.timelines.get(&owner_id) else {
            return;
        };
        let eval = tl.evaluate_frame(clamp_frame(frame, tl.frame_count));

        // Active SWF clip_depth mask stack: `(clip_depth_end, combined_mask, mask_world_bounds)`
        let mut active_clips: Vec<(u16, Mask, Option<RectPx>)> = Vec::new();

        for (&inst_depth, inst) in &eval {
            while active_clips.last().is_some_and(|(cd, _, _)| *cd < inst_depth) {
                active_clips.pop();
            }

            let child_ts = world_ts.pre_concat(matrix_to_skia_px(&inst.matrix));
            let child_frame = compute_nested_sprite_frame(ws, movie_id, inst, tl, frame);

            // Mask layer: rasterize into an alpha mask with opaque fills, do NOT paint onto main pixmap
            if let Some(cd) = inst.clip_depth.filter(|&c| c > 0 && c >= inst_depth) {
                if let Some(mut mask_pix) = Pixmap::new(pixmap.width(), pixmap.height()) {
                    self.render_character(
                        ws,
                        &mut mask_pix,
                        movie_id,
                        inst.character_id,
                        child_frame,
                        inst.ratio,
                        None,
                        child_ts,
                        canvas_scale,
                        ColorTransform::IDENTITY,
                        scale9,
                        None,
                        true,
                        depth + 1,
                        None,
                    );
                    let mut new_mask =
                        Mask::from_pixmap(mask_pix.as_ref(), MaskType::Alpha);
                    // Intersect with any outer active clip mask (or parent_mask)
                    let prev_mask =
                        active_clips.last().map(|(_, m, _)| m).or(parent_mask);
                    if let Some(pm) = prev_mask {
                        intersect_masks(&mut new_mask, pm);
                    }
                    let mask_wb = if record_boxes.is_some() {
                        let local_ts = matrix_to_skia_px(&inst.matrix);
                        let mut mwb = self.measure_character_world_bounds(
                            ws,
                            movie_id,
                            inst.character_id,
                            child_frame,
                            inst.ratio,
                            None,
                            local_ts,
                            depth + 1,
                        );
                        if let Some((_, _, Some(prev_wb))) = active_clips.last() {
                            mwb = mwb.and_then(|mb| intersect_rect_px(*prev_wb, mb));
                        }
                        mwb
                    } else {
                        None
                    };
                    active_clips.push((cd, new_mask, mask_wb));
                }
                continue;
            }

            if inst.visible == Some(false) {
                continue;
            }

            let effective_mask = active_clips.last().map(|(_, m, _)| m).or(parent_mask);
            let blend_mode = inst
                .blend_mode
                .map(SwfBlendMode::from)
                .unwrap_or(SwfBlendMode::Normal);
            let filters: Vec<SwfFilter> = inst
                .filters
                .as_ref()
                .map(|fl| fl.iter().map(SwfFilter::from).collect())
                .unwrap_or_default();

            self.render_instance_with_effects(
                ws,
                pixmap,
                movie_id,
                inst.character_id,
                child_frame,
                inst.ratio,
                None,
                child_ts,
                canvas_scale,
                parent_cx,
                inst.color_transform,
                blend_mode,
                &filters,
                scale9,
                effective_mask,
                force_opaque_mask,
                depth + 1,
            );

            if let Some((vp, ref mut boxes)) = record_boxes {
                let local_ts = matrix_to_skia_px(&inst.matrix);
                let mut wb = self
                    .measure_character_world_bounds(
                        ws,
                        movie_id,
                        inst.character_id,
                        child_frame,
                        inst.ratio,
                        None,
                        local_ts,
                        depth + 1,
                    )
                    .unwrap_or_else(|| {
                        RectPx::new(
                            inst.matrix.tx.to_px_f32(),
                            inst.matrix.ty.to_px_f32(),
                            0.0,
                            0.0,
                        )
                    });
                if !filters.is_empty() {
                    let margin = estimate_filter_margin_px(&filters, 1.0) as f32;
                    if margin > 0.0 {
                        wb = expand_rect_px(wb, margin);
                    }
                }
                if let Some((_, _, Some(clip_wb))) = active_clips.last() {
                    wb = intersect_rect_px(wb, *clip_wb)
                        .unwrap_or_else(|| RectPx::new(wb.x, wb.y, 0.0, 0.0));
                }
                boxes.push(ChildBoxInfo {
                    depth: inst_depth,
                    character_id: inst.character_id,
                    uri: symbol_uri_for(&movie, inst.character_id),
                    kind: movie.symbols.get(&inst.character_id).map(|e| e.kind),
                    instance_name: inst.instance_name.clone(),
                    bounds_world_px: wb,
                    bounds_image_px: world_rect_to_image(wb, vp),
                    clipped_by_depth: active_clips.last().map(|(cd, _, _)| *cd),
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_button(
        &mut self,
        ws: &WorkspaceGraph,
        pixmap: &mut Pixmap,
        movie_id: MovieId,
        char_id: CharacterId,
        state: ButtonStateKind,
        world_ts: Transform,
        canvas_scale: f32,
        parent_cx: ColorTransform,
        scale9: Option<ActiveScale9>,
        mask: Option<&Mask>,
        force_opaque_mask: bool,
        depth: usize,
        mut record_boxes: Option<(&OverlayViewport, &mut Vec<ChildBoxInfo>)>,
    ) {
        if depth >= MAX_DISPLAY_DEPTH {
            return;
        }
        let Some(movie) = ws.movies.get(&movie_id).cloned() else {
            return;
        };
        let records = collect_button_state_records(&movie, char_id, state);
        for rec in records {
            let child_ts = world_ts.pre_concat(matrix_to_skia_px(&rec.matrix));
            self.render_instance_with_effects(
                ws,
                pixmap,
                movie_id,
                rec.character_id,
                1,
                None,
                None,
                child_ts,
                canvas_scale,
                parent_cx,
                rec.color_transform,
                rec.blend_mode,
                &rec.filters,
                scale9,
                mask,
                force_opaque_mask,
                depth + 1,
            );
            if let Some((vp, ref mut boxes)) = record_boxes {
                let local_ts = matrix_to_skia_px(&rec.matrix);
                let wb = self
                    .measure_character_world_bounds(
                        ws,
                        movie_id,
                        rec.character_id,
                        1,
                        None,
                        None,
                        local_ts,
                        depth + 1,
                    )
                    .unwrap_or_else(|| {
                        RectPx::new(
                            rec.matrix.tx.to_px_f32(),
                            rec.matrix.ty.to_px_f32(),
                            0.0,
                            0.0,
                        )
                    });
                boxes.push(ChildBoxInfo {
                    depth: rec.depth,
                    character_id: rec.character_id,
                    uri: symbol_uri_for(&movie, rec.character_id),
                    kind: movie.symbols.get(&rec.character_id).map(|e| e.kind),
                    instance_name: None,
                    bounds_world_px: wb,
                    bounds_image_px: world_rect_to_image(wb, vp),
                    clipped_by_depth: None,
                });
            }
        }
    }

    /// Renders a child instance, cascading `ColorTransform` directly to leaf primitives when
    /// `blend_mode == Normal && filters.is_empty()` (matching Flash Player 32 without false
    /// group-opacity isolation), and allocating a tight offscreen buffer only when non-normal
    /// `BlendMode` or `SwfFilter`s require layer compositing.
    #[allow(clippy::too_many_arguments)]
    fn render_instance_with_effects(
        &mut self,
        ws: &WorkspaceGraph,
        pixmap: &mut Pixmap,
        movie_id: MovieId,
        char_id: CharacterId,
        frame: u16,
        ratio: Option<u16>,
        button_state: Option<ButtonStateKind>,
        world_ts: Transform,
        canvas_scale: f32,
        parent_cx: ColorTransform,
        cx: ColorTransform,
        blend_mode: SwfBlendMode,
        filters: &[SwfFilter],
        scale9: Option<ActiveScale9>,
        mask: Option<&Mask>,
        force_opaque_mask: bool,
        depth: usize,
    ) {
        let effective_cx = concat_color_transform(parent_cx, cx);
        let needs_offscreen = !force_opaque_mask
            && (!matches!(blend_mode, SwfBlendMode::Normal | SwfBlendMode::Raw(0))
                || !filters.is_empty());

        if !needs_offscreen {
            self.render_character(
                ws,
                pixmap,
                movie_id,
                char_id,
                frame,
                ratio,
                button_state,
                world_ts,
                canvas_scale,
                effective_cx,
                scale9,
                mask,
                force_opaque_mask,
                depth,
                None,
            );
            return;
        }

        // Compute tight clipped offscreen region in canvas pixel coordinates
        let canvas_w = pixmap.width() as i32;
        let canvas_h = pixmap.height() as i32;
        let approx_scale = transform_approx_scale(world_ts);
        let filter_margin = estimate_filter_margin_px(filters, approx_scale) + 2;

        let (off_x, off_y, off_w, off_h) = if let Some(img_bounds) =
            self.measure_character_world_bounds(
                ws,
                movie_id,
                char_id,
                frame,
                ratio,
                button_state,
                world_ts,
                depth,
            ) {
            let x0 = (img_bounds.x.floor() as i32 - filter_margin).clamp(0, canvas_w);
            let y0 = (img_bounds.y.floor() as i32 - filter_margin).clamp(0, canvas_h);
            let x1 = ((img_bounds.x + img_bounds.w).ceil() as i32 + filter_margin)
                .clamp(0, canvas_w);
            let y1 = ((img_bounds.y + img_bounds.h).ceil() as i32 + filter_margin)
                .clamp(0, canvas_h);
            if x1 <= x0 || y1 <= y0 {
                return;
            }
            (x0, y0, (x1 - x0) as u32, (y1 - y0) as u32)
        } else {
            (0, 0, pixmap.width(), pixmap.height())
        };

        let Some(mut off) = Pixmap::new(off_w, off_h) else {
            return;
        };
        let shifted_ts = world_ts.post_translate(-(off_x as f32), -(off_y as f32));
        let shifted_s9 = scale9.and_then(|s9| s9.translated(-(off_x as f32), -(off_y as f32)));

        self.render_character(
            ws,
            &mut off,
            movie_id,
            char_id,
            frame,
            ratio,
            button_state,
            shifted_ts,
            canvas_scale,
            ColorTransform::IDENTITY,
            shifted_s9,
            None,
            false,
            depth,
            None,
        );

        if effective_cx != ColorTransform::IDENTITY {
            apply_color_transform_pixmap(&mut off, effective_cx);
        }
        if !filters.is_empty() {
            apply_swf_filters(&mut off, filters, approx_scale);
        }
        composite_pixmap(pixmap, off_x, off_y, &off, blend_mode, mask);
    }

    #[allow(clippy::too_many_arguments)]
    fn render_character(
        &mut self,
        ws: &WorkspaceGraph,
        pixmap: &mut Pixmap,
        movie_id: MovieId,
        char_id: CharacterId,
        frame: u16,
        ratio: Option<u16>,
        button_state: Option<ButtonStateKind>,
        world_ts: Transform,
        canvas_scale: f32,
        effective_cx: ColorTransform,
        scale9: Option<ActiveScale9>,
        mask: Option<&Mask>,
        force_opaque_mask: bool,
        depth: usize,
        record_boxes: Option<(&OverlayViewport, &mut Vec<ChildBoxInfo>)>,
    ) {
        if depth >= MAX_DISPLAY_DEPTH {
            return;
        }
        let (eff_mid, eff_cid) = resolve_import_chain(ws, movie_id, char_id, 0);
        let Some(movie) = ws.movies.get(&eff_mid).cloned() else {
            return;
        };

        if eff_cid.is_stage() {
            self.render_timeline(
                ws,
                pixmap,
                eff_mid,
                CharacterId::STAGE,
                frame,
                world_ts,
                canvas_scale,
                effective_cx,
                scale9,
                mask,
                force_opaque_mask,
                depth,
                record_boxes,
            );
            return;
        }

        let Some(entry) = movie.symbols.get(&eff_cid) else {
            return;
        };
        let Some(slot) = movie.container.tags.get(entry.tag_index) else {
            return;
        };
        let TagPayload::Parsed(ref typed) = slot.payload else {
            return;
        };

        match &**typed {
            TypedTag::DefineShape(s) => {
                if let Some(s9) = scale9 {
                    let local_to_sprite = s9.inv_sprite_to_world_ts.pre_concat(world_ts);
                    if let Ok(spec) =
                        extract_shape_spec(s, movie.container.raw.as_slice(), None, CoordUnit::Px)
                    {
                        let warped = compile_vg_shape_scale9(&spec, local_to_sprite, s9);
                        self.render_cached_shape(
                            &movie,
                            &warped,
                            pixmap,
                            s9.sprite_to_world_ts,
                            effective_cx,
                            mask,
                            force_opaque_mask,
                        );
                        return;
                    }
                }
                if let Some(cached) = self.get_or_load_shape(&movie, eff_cid) {
                    self.render_cached_shape(
                        &movie,
                        &cached,
                        pixmap,
                        world_ts,
                        effective_cx,
                        mask,
                        force_opaque_mask,
                    );
                }
            }
            TypedTag::DefineMorphShape(m) => {
                let r = ratio.unwrap_or(0);
                if let Some(morph_data) = self.get_or_load_morph(&movie, eff_cid, m) {
                    let interp = interpolate_morph_shape(&morph_data, r);
                    let layers = extract_layers_from_swf_shape(&interp, false, CoordUnit::Px);
                    let uses_non_scaling = (m.morph2_flags.unwrap_or(0) & 0x02) != 0;
                    let spec = VgShapeSpec {
                        coordinate_unit: CoordUnit::Px,
                        scaling_grid: None,
                        uses_non_scaling_strokes: uses_non_scaling,
                        uses_fill_winding: false,
                        layers,
                    };
                    let compiled = compile_vg_shape_to_cached(&spec, RectPx::new(0.0, 0.0, 0.0, 0.0));
                    self.render_cached_shape(
                        &movie,
                        &compiled,
                        pixmap,
                        world_ts,
                        effective_cx,
                        mask,
                        force_opaque_mask,
                    );
                }
            }
            TypedTag::DefineSprite(_) => {
                let child_scale9 = if scale9.is_some() {
                    scale9
                } else if let Some(&grid_twips) = movie.scaling_grids.get(&eff_cid) {
                    let sx = (world_ts.sx.hypot(world_ts.ky) / canvas_scale.max(1e-4)).max(1e-3);
                    let sy = (world_ts.kx.hypot(world_ts.sy) / canvas_scale.max(1e-4)).max(1e-3);
                    if (sx - 1.0).abs() > 1e-3 || (sy - 1.0).abs() > 1e-3 {
                        let grid_px = RectPx::from_rect_twips(grid_twips);
                        let local_bounds = self.measure_timeline_bounds(
                            ws,
                            eff_mid,
                            eff_cid,
                            frame,
                            Transform::identity(),
                            depth,
                        );
                        match (local_bounds, world_ts.invert()) {
                            (Some(sb), Some(inv_ts)) if sb.w > 0.5 && sb.h > 0.5 => {
                                Some(ActiveScale9 {
                                    grid_px,
                                    sprite_bounds_px: sb,
                                    sprite_to_world_ts: world_ts,
                                    inv_sprite_to_world_ts: inv_ts,
                                    sx,
                                    sy,
                                })
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                self.render_timeline(
                    ws,
                    pixmap,
                    eff_mid,
                    eff_cid,
                    frame,
                    world_ts,
                    canvas_scale,
                    effective_cx,
                    child_scale9,
                    mask,
                    force_opaque_mask,
                    depth,
                    record_boxes,
                );
            }
            TypedTag::DefineButton(_) | TypedTag::DefineButton2(_) => {
                self.render_button(
                    ws,
                    pixmap,
                    eff_mid,
                    eff_cid,
                    button_state.unwrap_or(ButtonStateKind::Up),
                    world_ts,
                    canvas_scale,
                    effective_cx,
                    scale9,
                    mask,
                    force_opaque_mask,
                    depth,
                    record_boxes,
                );
            }
            TypedTag::DefineText(t) => {
                render_define_text(
                    pixmap,
                    &movie,
                    t,
                    world_ts,
                    effective_cx,
                    mask,
                    force_opaque_mask,
                    &mut self.embedded_fonts,
                    &self.sys_fonts,
                    &mut self.sys_glyphs,
                );
            }
            TypedTag::DefineEditText(t) => {
                render_edit_text(
                    pixmap,
                    &movie,
                    t,
                    world_ts,
                    effective_cx,
                    mask,
                    force_opaque_mask,
                    &mut self.embedded_fonts,
                    &self.sys_fonts,
                    &mut self.sys_glyphs,
                );
            }
            TypedTag::DefineBits(_)
            | TypedTag::DefineBitsJpeg2(_)
            | TypedTag::DefineBitsJpeg3(_)
            | TypedTag::DefineBitsJpeg4(_)
            | TypedTag::DefineBitsLossless(_) => {
                if let Some(bmp) = self.bitmaps.get_or_decode(&movie, eff_cid) {
                    if force_opaque_mask {
                        if let Some(rect) =
                            SkiaRect::from_xywh(0.0, 0.0, bmp.width() as f32, bmp.height() as f32)
                        {
                            let p = PathBuilder::from_rect(rect);
                            let mut paint = Paint::default();
                            paint.set_color(Color::from_rgba8(255, 255, 255, 255));
                            pixmap.fill_path(&p, &paint, FillRule::Winding, world_ts, mask);
                        }
                    } else if effective_cx == ColorTransform::IDENTITY {
                        let paint = tiny_skia::PixmapPaint {
                            opacity: 1.0,
                            blend_mode: tiny_skia::BlendMode::SourceOver,
                            quality: FilterQuality::Bilinear,
                        };
                        pixmap.draw_pixmap(0, 0, (*bmp).as_ref(), &paint, world_ts, mask);
                    } else if let Some(opacity) = pure_alpha_mult(effective_cx) {
                        if opacity > 0.0 {
                            let paint = tiny_skia::PixmapPaint {
                                opacity,
                                blend_mode: tiny_skia::BlendMode::SourceOver,
                                quality: FilterQuality::Bilinear,
                            };
                            pixmap.draw_pixmap(0, 0, (*bmp).as_ref(), &paint, world_ts, mask);
                        }
                    } else {
                        let mut tinted = (*bmp).as_ref().to_owned();
                        apply_color_transform_pixmap(&mut tinted, effective_cx);
                        let paint = tiny_skia::PixmapPaint {
                            opacity: 1.0,
                            blend_mode: tiny_skia::BlendMode::SourceOver,
                            quality: FilterQuality::Bilinear,
                        };
                        pixmap.draw_pixmap(0, 0, tinted.as_ref(), &paint, world_ts, mask);
                    }
                }
            }
            _ => {}
        }
    }

    // ========================================================================
    // Vector Shape Caching & Shader Rasterization
    // ========================================================================

    fn get_or_load_shape(
        &mut self,
        movie: &MovieSnapshot,
        char_id: CharacterId,
    ) -> Option<Arc<CachedShape>> {
        let key = (movie.movie_id, char_id);
        if let Some(cached) = self.shapes.get(&key) {
            return cached.clone();
        }
        let loaded = (|| {
            let entry = movie.symbols.get(&char_id)?;
            let slot = movie.container.tags.get(entry.tag_index)?;
            let TagPayload::Parsed(ref typed) = slot.payload else {
                return None;
            };
            let TypedTag::DefineShape(ref s) = **typed else {
                return None;
            };
            let spec =
                extract_shape_spec(s, movie.container.raw.as_slice(), None, CoordUnit::Px).ok()?;
            let bounds_px = RectPx::from_rect_twips(s.shape_bounds);
            Some(Arc::new(compile_vg_shape_to_cached(&spec, bounds_px)))
        })();
        self.shapes.insert(key, loaded.clone());
        loaded
    }

    fn get_or_load_morph(
        &mut self,
        movie: &MovieSnapshot,
        char_id: CharacterId,
        tag: &afdec_swf::tag::DefineMorphShapeTag,
    ) -> Option<Arc<SwfMorphShapeData>> {
        let key = (movie.movie_id, char_id);
        if let Some(cached) = self.morphs.get(&key) {
            return cached.clone();
        }
        let loaded = decode_morph_shape_data(
            tag.morph_data.as_slice(movie.container.raw.as_slice()),
            tag.end_edges_offset,
            tag.is_v2,
        )
        .ok()
        .map(Arc::new);
        self.morphs.insert(key, loaded.clone());
        loaded
    }

    #[allow(clippy::too_many_arguments)]
    fn render_cached_shape(
        &mut self,
        movie: &MovieSnapshot,
        shape: &CachedShape,
        pixmap: &mut Pixmap,
        world_ts: Transform,
        effective_cx: ColorTransform,
        mask: Option<&Mask>,
        force_opaque_mask: bool,
    ) {
        let fill_rule = if shape.uses_fill_winding {
            FillRule::Winding
        } else {
            FillRule::EvenOdd
        };
        let approx_scale = transform_approx_scale(world_ts).max(0.05);

        for layer in &shape.layers {
            let Some(ref path) = layer.path else {
                continue;
            };

            if let Some(ref fill) = layer.fill {
                if force_opaque_mask {
                    let mut paint = Paint::default();
                    paint.set_color(Color::from_rgba8(255, 255, 255, 255));
                    paint.anti_alias = true;
                    pixmap.fill_path(path, &paint, fill_rule, world_ts, mask);
                } else {
                    self.with_fill_paint(movie, fill, effective_cx, |paint| {
                        pixmap.fill_path(path, paint, fill_rule, world_ts, mask);
                    });
                }
            }

            if let Some(ref stroke) = layer.stroke {
                let mut sk_stroke = vg_stroke_to_skia(stroke);
                let sx = world_ts.sx.hypot(world_ts.ky).max(0.05);
                let sy = world_ts.kx.hypot(world_ts.sy).max(0.05);
                // Hairline (`width_px == 0.0`) or per-stroke `no_hscale`/`no_vscale`:
                if stroke.width_px <= 0.0 {
                    sk_stroke.width = 1.0 / approx_scale;
                } else if stroke.no_hscale && stroke.no_vscale {
                    sk_stroke.width = (stroke.width_px / approx_scale).max(0.5 / approx_scale);
                } else if stroke.no_hscale {
                    sk_stroke.width = (stroke.width_px / sx).max(0.5 / sx);
                } else if stroke.no_vscale {
                    sk_stroke.width = (stroke.width_px / sy).max(0.5 / sy);
                }

                let mixed_caps = stroke.start_cap != stroke.end_cap && !layer.open_endpoints.is_empty();
                if mixed_caps {
                    sk_stroke.line_cap = SkiaLineCap::Butt;
                }

                if force_opaque_mask {
                    let mut paint = Paint::default();
                    paint.set_color(Color::from_rgba8(255, 255, 255, 255));
                    paint.anti_alias = true;
                    pixmap.stroke_path(path, &paint, &sk_stroke, world_ts, mask);
                    if mixed_caps {
                        stamp_mixed_end_caps(
                            pixmap,
                            &paint,
                            sk_stroke.width,
                            stroke.start_cap,
                            stroke.end_cap,
                            &layer.open_endpoints,
                            world_ts,
                            mask,
                        );
                    }
                } else {
                    self.with_fill_paint(movie, &stroke.fill, effective_cx, |paint| {
                        pixmap.stroke_path(path, paint, &sk_stroke, world_ts, mask);
                        if mixed_caps {
                            stamp_mixed_end_caps(
                                pixmap,
                                paint,
                                sk_stroke.width,
                                stroke.start_cap,
                                stroke.end_cap,
                                &layer.open_endpoints,
                                world_ts,
                                mask,
                            );
                        }
                    });
                }
            }
        }
    }

    fn with_fill_paint<F>(
        &mut self,
        movie: &MovieSnapshot,
        fill: &VgFill,
        effective_cx: ColorTransform,
        draw: F,
    ) where
        F: FnOnce(&Paint<'_>),
    {
        match fill {
            VgFill::Solid { color } => {
                let c = effective_cx.apply(color.0);
                if c.a == 0 {
                    return;
                }
                let mut paint = Paint::default();
                paint.set_color(Color::from_rgba8(c.r, c.g, c.b, c.a));
                paint.anti_alias = true;
                draw(&paint);
            }
            VgFill::LinearGradient {
                matrix,
                spread,
                linear_rgb,
                stops,
            } => {
                let Some((sk_stops, fallback_color)) =
                    convert_gradient_stops(stops, *linear_rgb, effective_cx)
                else {
                    return;
                };
                let grad_ts = matrix_to_skia_px(matrix);
                let shader = LinearGradient::new(
                    SkiaPoint::from_xy(-819.2, 0.0),
                    SkiaPoint::from_xy(819.2, 0.0),
                    sk_stops,
                    map_spread(*spread),
                    grad_ts,
                )
                .unwrap_or(Shader::SolidColor(fallback_color));
                let paint = Paint {
                    shader,
                    anti_alias: true,
                    ..Paint::default()
                };
                draw(&paint);
            }
            VgFill::RadialGradient {
                matrix,
                spread,
                linear_rgb,
                stops,
            } => {
                let Some((sk_stops, fallback_color)) =
                    convert_gradient_stops(stops, *linear_rgb, effective_cx)
                else {
                    return;
                };
                let grad_ts = matrix_to_skia_px(matrix);
                let shader = RadialGradient::new(
                    SkiaPoint::from_xy(0.0, 0.0),
                    0.0,
                    SkiaPoint::from_xy(0.0, 0.0),
                    819.2,
                    sk_stops,
                    map_spread(*spread),
                    grad_ts,
                )
                .unwrap_or(Shader::SolidColor(fallback_color));
                let paint = Paint {
                    shader,
                    anti_alias: true,
                    ..Paint::default()
                };
                draw(&paint);
            }
            VgFill::FocalGradient {
                matrix,
                focal_point,
                spread,
                linear_rgb,
                stops,
            } => {
                let Some((sk_stops, fallback_color)) =
                    convert_gradient_stops(stops, *linear_rgb, effective_cx)
                else {
                    return;
                };
                let grad_ts = matrix_to_skia_px(matrix);
                let fx = focal_point.clamp(-0.995, 0.995) * 819.2;
                let shader = RadialGradient::new(
                    SkiaPoint::from_xy(fx, 0.0),
                    0.0,
                    SkiaPoint::from_xy(0.0, 0.0),
                    819.2,
                    sk_stops,
                    map_spread(*spread),
                    grad_ts,
                )
                .unwrap_or(Shader::SolidColor(fallback_color));
                let paint = Paint {
                    shader,
                    anti_alias: true,
                    ..Paint::default()
                };
                draw(&paint);
            }
            VgFill::Bitmap {
                bitmap_char_id,
                matrix,
                repeat,
                smoothed,
            } => {
                if bitmap_char_id.is_stage()
                    || *bitmap_char_id == CharacterId::INVALID_BITMAP_SENTINEL
                {
                    return;
                }
                let Some(bmp) = self.bitmaps.get_or_decode(movie, *bitmap_char_id) else {
                    return;
                };
                // SWF bitmap matrix maps bitmap pixels -> shape twips (1:1 = 20.0 scale)
                let pat_ts = Transform::from_row(
                    matrix.a.to_f32() / 20.0,
                    matrix.b.to_f32() / 20.0,
                    matrix.c.to_f32() / 20.0,
                    matrix.d.to_f32() / 20.0,
                    matrix.tx.to_px_f32(),
                    matrix.ty.to_px_f32(),
                );
                let spread = if *repeat {
                    SkiaSpreadMode::Repeat
                } else {
                    SkiaSpreadMode::Pad
                };
                let quality = if *smoothed {
                    FilterQuality::Bilinear
                } else {
                    FilterQuality::Nearest
                };
                if effective_cx == ColorTransform::IDENTITY {
                    let shader = Pattern::new((*bmp).as_ref(), spread, quality, 1.0, pat_ts);
                    let paint = Paint {
                        shader,
                        anti_alias: true,
                        ..Paint::default()
                    };
                    draw(&paint);
                } else if let Some(opacity) = pure_alpha_mult(effective_cx) {
                    if opacity > 0.0 {
                        let shader =
                            Pattern::new((*bmp).as_ref(), spread, quality, opacity, pat_ts);
                        let paint = Paint {
                            shader,
                            anti_alias: true,
                            ..Paint::default()
                        };
                        draw(&paint);
                    }
                } else {
                    let mut tinted = (*bmp).as_ref().to_owned();
                    apply_color_transform_pixmap(&mut tinted, effective_cx);
                    let shader = Pattern::new(tinted.as_ref(), spread, quality, 1.0, pat_ts);
                    let paint = Paint {
                        shader,
                        anti_alias: true,
                        ..Paint::default()
                    };
                    draw(&paint);
                }
            }
        }
    }
}

// ============================================================================
// Pure Helper Functions
// ============================================================================

pub(crate) enum ResolvedRoot {
    Stage {
        movie_id: MovieId,
        frame: u16,
    },
    Symbol {
        movie_id: MovieId,
        char_id: CharacterId,
        frame: u16,
    },
    ButtonState {
        movie_id: MovieId,
        char_id: CharacterId,
        state: ButtonStateKind,
    },
}

pub(crate) struct IsolatedChild {
    pub(crate) movie_id: MovieId,
    pub(crate) char_id: CharacterId,
    pub(crate) frame: u16,
    pub(crate) ratio: Option<u16>,
    pub(crate) button_state: Option<ButtonStateKind>,
    pub(crate) depth: u16,
    pub(crate) instance_name: Option<String>,
    pub(crate) world_ts: Transform,
    pub(crate) color_transform: ColorTransform,
    pub(crate) blend_mode: SwfBlendMode,
    pub(crate) filters: Vec<SwfFilter>,
}

pub(crate) struct ResolvedButtonRecord {
    pub(crate) depth: u16,
    pub(crate) character_id: CharacterId,
    pub(crate) matrix: Matrix2D,
    pub(crate) color_transform: ColorTransform,
    pub(crate) filters: Vec<SwfFilter>,
    pub(crate) blend_mode: SwfBlendMode,
}

pub(crate) fn resolve_render_root(
    ws: &WorkspaceGraph,
    target: &RenderTarget,
) -> Result<ResolvedRoot, RenderError> {
    match target {
        RenderTarget::Stage { movie, frame } => {
            let mid = ws.movie_id_by_alias(movie)?;
            Ok(ResolvedRoot::Stage {
                movie_id: mid,
                frame: (*frame).max(1),
            })
        }
        RenderTarget::Symbol { uri, frame } => {
            let mid = ws.movie_id_by_alias(&uri.movie)?;
            let movie = &ws.movies[&mid];
            let cid = movie.resolve_symbol_target(&uri.target)?;
            if cid.is_stage() {
                Ok(ResolvedRoot::Stage {
                    movie_id: mid,
                    frame: (*frame).max(1),
                })
            } else {
                Ok(ResolvedRoot::Symbol {
                    movie_id: mid,
                    char_id: cid,
                    frame: (*frame).max(1),
                })
            }
        }
        RenderTarget::ButtonState { uri, state } => {
            let mid = ws.movie_id_by_alias(&uri.movie)?;
            let movie = &ws.movies[&mid];
            let cid = movie.resolve_symbol_target(&uri.target)?;
            Ok(ResolvedRoot::ButtonState {
                movie_id: mid,
                char_id: cid,
                state: *state,
            })
        }
    }
}

pub(crate) fn resolve_import_chain(
    ws: &WorkspaceGraph,
    movie_id: MovieId,
    char_id: CharacterId,
    hops: usize,
) -> (MovieId, CharacterId) {
    if hops >= 8 {
        return (movie_id, char_id);
    }
    if let Some(ext) = ws.resolved_imports.get(&(movie_id, char_id)) {
        return resolve_import_chain(ws, ext.target_movie, ext.target_char_id, hops + 1);
    }
    (movie_id, char_id)
}

pub(crate) fn collect_button_state_records(
    movie: &MovieSnapshot,
    char_id: CharacterId,
    state: ButtonStateKind,
) -> Vec<ResolvedButtonRecord> {
    let Some(entry) = movie.symbols.get(&char_id) else {
        return Vec::new();
    };
    let Some(slot) = movie.container.tags.get(entry.tag_index) else {
        return Vec::new();
    };
    let TagPayload::Parsed(ref typed) = slot.payload else {
        return Vec::new();
    };
    let bit = state.swf_flag_bit();

    let mut out = Vec::new();
    match &**typed {
        TypedTag::DefineButton(b) => {
            // Optional DefineButtonCxform companion tag for DefineButton (Tag 7)
            let cxforms: Option<&[ColorTransform]> = movie.container.tags.iter().find_map(|s| {
                if let TagPayload::Parsed(ref t) = s.payload {
                    if let TypedTag::DefineButtonCxform(ref c) = **t {
                        if c.button_id == char_id {
                            return Some(c.color_transforms.as_slice());
                        }
                    }
                }
                None
            });
            for (idx, rec) in b.characters.iter().enumerate() {
                if (rec.flags & bit) != 0 {
                    out.push(ResolvedButtonRecord {
                        depth: rec.depth,
                        character_id: rec.character_id,
                        matrix: rec.matrix,
                        color_transform: cxforms
                            .and_then(|arr| arr.get(idx).copied())
                            .unwrap_or(ColorTransform::IDENTITY),
                        filters: Vec::new(),
                        blend_mode: SwfBlendMode::Normal,
                    });
                }
            }
        }
        TypedTag::DefineButton2(b) => {
            for rec in &b.characters {
                if (rec.flags & bit) != 0 {
                    out.push(ResolvedButtonRecord {
                        depth: rec.depth,
                        character_id: rec.character_id,
                        matrix: rec.matrix,
                        color_transform: rec.color_transform,
                        filters: rec.filter_list.clone().unwrap_or_default(),
                        blend_mode: rec.blend_mode.unwrap_or(SwfBlendMode::Normal),
                    });
                }
            }
        }
        _ => {}
    }
    out.sort_by_key(|r| r.depth);
    out
}

fn instance_matches_segment(
    movie: &MovieSnapshot,
    inst: &EffectiveFrameInstance,
    seg: &str,
) -> bool {
    if let Some(id_str) = seg.strip_prefix('#') {
        if let Ok(id) = id_str.parse::<u16>() {
            return inst.character_id == CharacterId(id);
        }
    }
    if let Some(d_str) = seg.strip_prefix("depth:") {
        if let Ok(d) = d_str.parse::<u16>() {
            return inst.depth == d;
        }
    }
    if inst.instance_name.as_deref() == Some(seg) {
        return true;
    }
    if movie.as3_symbol_bindings.get(&inst.character_id).map(String::as_str) == Some(seg) {
        return true;
    }
    if movie
        .as2_exports
        .get(&inst.character_id)
        .is_some_and(|exps| exps.iter().any(|e| e == seg))
    {
        return true;
    }
    false
}

fn button_record_matches_segment(
    movie: &MovieSnapshot,
    rec: &ResolvedButtonRecord,
    seg: &str,
) -> bool {
    if let Some(id_str) = seg.strip_prefix('#') {
        if let Ok(id) = id_str.parse::<u16>() {
            return rec.character_id == CharacterId(id);
        }
    }
    if let Some(d_str) = seg.strip_prefix("depth:") {
        if let Ok(d) = d_str.parse::<u16>() {
            return rec.depth == d;
        }
    }
    if movie.as3_symbol_bindings.get(&rec.character_id).map(String::as_str) == Some(seg) {
        return true;
    }
    if movie
        .as2_exports
        .get(&rec.character_id)
        .is_some_and(|exps| exps.iter().any(|e| e == seg))
    {
        return true;
    }
    false
}

pub(crate) fn compute_nested_sprite_frame(
    ws: &WorkspaceGraph,
    movie_id: MovieId,
    inst: &EffectiveFrameInstance,
    parent_tl: &afdec_graph::TimelineModel,
    parent_frame: u16,
) -> u16 {
    let (eff_mid, eff_cid) = resolve_import_chain(ws, movie_id, inst.character_id, 0);
    let Some(child_movie) = ws.movies.get(&eff_mid) else {
        return 1;
    };
    let Some(child_tl) = child_movie.timelines.get(&eff_cid) else {
        return 1;
    };
    let child_fc = child_tl.frame_count.max(1);
    let start_frame = parent_tl
        .tracks
        .iter()
        .find(|t| t.track_id == inst.track_id)
        .map(|t| t.start_frame)
        .unwrap_or(1);
    let elapsed = parent_frame.saturating_sub(start_frame);
    (elapsed % child_fc) + 1
}

#[inline]
pub(crate) fn clamp_frame(frame: u16, frame_count: u16) -> u16 {
    frame.clamp(1, frame_count.max(1))
}

#[inline]
pub(crate) fn matrix_to_skia_px(m: &Matrix2D) -> Transform {
    Transform::from_row(
        m.a.to_f32(),
        m.b.to_f32(),
        m.c.to_f32(),
        m.d.to_f32(),
        m.tx.to_px_f32(),
        m.ty.to_px_f32(),
    )
}

#[inline]
fn transform_approx_scale(ts: Transform) -> f32 {
    let sx = ts.sx.hypot(ts.ky);
    let sy = ts.kx.hypot(ts.sy);
    ((sx + sy) * 0.5).max(0.01)
}

fn compile_vg_shape_to_cached(spec: &VgShapeSpec, fallback_bounds: RectPx) -> CachedShape {
    let mut layers = Vec::with_capacity(spec.layers.len());
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut total_path_bytes = 0usize;

    for layer in &spec.layers {
        let (path, path_bytes, open_endpoints) =
            match build_layer_skia_path(layer, spec.coordinate_unit) {
                Some((p, b, ep)) => (Some(p), b, ep),
                None => (None, 0, Vec::new()),
            };
        total_path_bytes +=
            path_bytes + open_endpoints.capacity() * std::mem::size_of::<OpenStrokeEndpoints>();
        if let Some(ref p) = path {
            let b = p.bounds();
            let half_sw = layer
                .stroke
                .as_ref()
                .map(|s| s.width_px.max(1.0) * 0.5)
                .unwrap_or(0.0);
            min_x = min_x.min(b.left() - half_sw);
            min_y = min_y.min(b.top() - half_sw);
            max_x = max_x.max(b.right() + half_sw);
            max_y = max_y.max(b.bottom() + half_sw);
        }
        layers.push(CachedLayer {
            fill: layer.fill.clone(),
            stroke: layer.stroke.clone(),
            path,
            open_endpoints,
        });
    }

    let bounds_px = if min_x.is_finite() && max_x >= min_x && max_y >= min_y {
        RectPx::new(min_x, min_y, max_x - min_x, max_y - min_y)
    } else {
        fallback_bounds
    };

    let heap_bytes = std::mem::size_of::<CachedShape>()
        + layers.capacity() * std::mem::size_of::<CachedLayer>()
        + total_path_bytes;

    CachedShape {
        uses_fill_winding: spec.uses_fill_winding,
        bounds_px,
        layers,
        heap_bytes,
    }
}

fn build_layer_skia_path(
    layer: &VgLayer,
    unit: CoordUnit,
) -> Option<(SkiaPath, usize, Vec<OpenStrokeEndpoints>)> {
    let mut pb = PathBuilder::new();
    let mut has_segments = false;
    let mut verbs = 0usize;
    let mut points = 0usize;
    let mut open_endpoints = Vec::new();
    let suppress_close =
        layer.fill.is_none() && layer.stroke.as_ref().is_some_and(|s| s.no_close);
    let track_caps = layer
        .stroke
        .as_ref()
        .is_some_and(|s| s.start_cap != s.end_cap);

    for prim in &layer.primitives {
        let Ok(contours) = primitive_to_quad_contours(prim, unit, 0.25) else {
            continue;
        };
        for c in contours {
            if c.segments.is_empty() {
                continue;
            }
            has_segments = true;
            let s = c.segments[0].start();
            pb.move_to((s.x / 20.0) as f32, (s.y / 20.0) as f32);
            verbs += 1;
            points += 1;
            for seg in &c.segments {
                match *seg {
                    QuadSegmentF64::Line { p1, .. } => {
                        pb.line_to((p1.x / 20.0) as f32, (p1.y / 20.0) as f32);
                        verbs += 1;
                        points += 1;
                    }
                    QuadSegmentF64::Quad { ctrl, p1, .. } => {
                        pb.quad_to(
                            (ctrl.x / 20.0) as f32,
                            (ctrl.y / 20.0) as f32,
                            (p1.x / 20.0) as f32,
                            (p1.y / 20.0) as f32,
                        );
                        verbs += 1;
                        points += 2;
                    }
                }
            }
            if c.closed && !suppress_close {
                pb.close();
                verbs += 1;
            } else if track_caps {
                if let Some(ep) = extract_contour_open_endpoints(&c.segments) {
                    open_endpoints.push(ep);
                }
            }
        }
    }

    if !has_segments {
        return None;
    }
    let path_bytes =
        std::mem::size_of::<SkiaPath>() + verbs + points * std::mem::size_of::<SkiaPoint>();
    pb.finish().map(|p| (p, path_bytes, open_endpoints))
}

fn extract_contour_open_endpoints(segments: &[QuadSegmentF64]) -> Option<OpenStrokeEndpoints> {
    let first = segments.first()?;
    let last = segments.last()?;
    let s0 = first.start();
    let s1 = match *first {
        QuadSegmentF64::Line { p1, .. } => p1,
        QuadSegmentF64::Quad { ctrl, p1, .. } => {
            if (ctrl.x - s0.x).hypot(ctrl.y - s0.y) > 1e-4 {
                ctrl
            } else {
                p1
            }
        }
    };
    let e1 = last.end();
    let e0 = match *last {
        QuadSegmentF64::Line { p0, .. } => p0,
        QuadSegmentF64::Quad { p0, ctrl, .. } => {
            if (e1.x - ctrl.x).hypot(e1.y - ctrl.y) > 1e-4 {
                ctrl
            } else {
                p0
            }
        }
    };
    let slen = (s1.x - s0.x).hypot(s1.y - s0.y);
    let elen = (e1.x - e0.x).hypot(e1.y - e0.y);
    if slen <= 1e-5 || elen <= 1e-5 {
        return None;
    }
    Some(OpenStrokeEndpoints {
        start_x: (s0.x / 20.0) as f32,
        start_y: (s0.y / 20.0) as f32,
        // Outward direction at start points opposite to initial forward tangent
        start_dx: -((s1.x - s0.x) / slen) as f32,
        start_dy: -((s1.y - s0.y) / slen) as f32,
        end_x: (e1.x / 20.0) as f32,
        end_y: (e1.y / 20.0) as f32,
        end_dx: ((e1.x - e0.x) / elen) as f32,
        end_dy: ((e1.y - e0.y) / elen) as f32,
    })
}

#[allow(clippy::too_many_arguments)]
fn stamp_mixed_end_caps(
    pixmap: &mut Pixmap,
    paint: &Paint<'_>,
    stroke_width: f32,
    start_cap: LineCap,
    end_cap: LineCap,
    endpoints: &[OpenStrokeEndpoints],
    world_ts: Transform,
    mask: Option<&Mask>,
) {
    let r = stroke_width * 0.5;
    if r <= 0.05 {
        return;
    }
    let stamp_one = |pixmap: &mut Pixmap, x: f32, y: f32, dx: f32, dy: f32, cap: LineCap| {
        match cap {
            LineCap::Butt => {}
            LineCap::Round => {
                if let Some(circle) = PathBuilder::from_circle(x, y, r) {
                    pixmap.fill_path(&circle, paint, FillRule::Winding, world_ts, mask);
                }
            }
            LineCap::Square => {
                let nx = -dy * r;
                let ny = dx * r;
                let ex = dx * r;
                let ey = dy * r;
                let mut pb = PathBuilder::new();
                pb.move_to(x + nx, y + ny);
                pb.line_to(x + ex + nx, y + ey + ny);
                pb.line_to(x + ex - nx, y + ey - ny);
                pb.line_to(x - nx, y - ny);
                pb.close();
                if let Some(quad) = pb.finish() {
                    pixmap.fill_path(&quad, paint, FillRule::Winding, world_ts, mask);
                }
            }
        }
    };
    for ep in endpoints {
        stamp_one(pixmap, ep.start_x, ep.start_y, ep.start_dx, ep.start_dy, start_cap);
        stamp_one(pixmap, ep.end_x, ep.end_y, ep.end_dx, ep.end_dy, end_cap);
    }
}

fn vg_stroke_to_skia(s: &VgStroke) -> Stroke {
    let line_cap = match s.start_cap {
        LineCap::Round => SkiaLineCap::Round,
        LineCap::Butt => SkiaLineCap::Butt,
        LineCap::Square => SkiaLineCap::Square,
    };
    let line_join = match s.join {
        LineJoin::Round => SkiaLineJoin::Round,
        LineJoin::Bevel => SkiaLineJoin::Bevel,
        LineJoin::Miter => SkiaLineJoin::Miter,
    };
    Stroke {
        width: s.width_px.max(0.0),
        miter_limit: s.miter_limit.max(1.0),
        line_cap,
        line_join,
        dash: None,
    }
}

#[derive(Debug, Clone, Copy)]
struct ActiveScale9 {
    grid_px: RectPx,
    sprite_bounds_px: RectPx,
    sprite_to_world_ts: Transform,
    inv_sprite_to_world_ts: Transform,
    sx: f32,
    sy: f32,
}

impl ActiveScale9 {
    fn translated(self, dx: f32, dy: f32) -> Option<Self> {
        let shifted = self.sprite_to_world_ts.post_translate(dx, dy);
        Some(Self {
            sprite_to_world_ts: shifted,
            inv_sprite_to_world_ts: shifted.invert()?,
            ..self
        })
    }

    #[inline]
    fn warp_point(&self, px: f32, py: f32) -> (f32, f32) {
        let b = self.sprite_bounds_px;
        let g = self.grid_px;
        let wx = warp_scale9_axis(px, b.x, g.x, g.x + g.w, b.x + b.w, self.sx);
        let wy = warp_scale9_axis(py, b.y, g.y, g.y + g.h, b.y + b.h, self.sy);
        (wx, wy)
    }
}

#[inline]
fn warp_scale9_axis(u: f32, x0: f32, g1: f32, g2: f32, x3: f32, scale: f32) -> f32 {
    let s = scale.max(1e-4);
    let g1c = g1.clamp(x0, x3);
    let g2c = g2.clamp(g1c, x3);
    let left_w = (g1c - x0).max(0.0);
    let right_w = (x3 - g2c).max(0.0);
    let total_scaled = (x3 - x0) * s;
    let out_start = x0 * s;
    let out_end = x3 * s;

    let out_x = if left_w + right_w <= total_scaled {
        let out_g1 = out_start + left_w;
        let out_g2 = out_end - right_w;
        if u <= g1c {
            out_start + (u - x0)
        } else if u >= g2c {
            out_g2 + (u - g2c)
        } else {
            let t = if (g2c - g1c).abs() > 1e-5 {
                (u - g1c) / (g2c - g1c)
            } else {
                0.5
            };
            out_g1 + t * (out_g2 - out_g1)
        }
    } else {
        // Compressed smaller than combined corner widths: proportionally shrink corners
        let corner_sum = (left_w + right_w).max(1e-5);
        let out_mid = out_start + total_scaled * (left_w / corner_sum);
        if u <= g1c {
            let t = if left_w > 1e-5 { (u - x0) / left_w } else { 0.0 };
            out_start + t * (out_mid - out_start)
        } else if u >= g2c {
            let t = if right_w > 1e-5 { (u - g2c) / right_w } else { 1.0 };
            out_mid + t * (out_end - out_mid)
        } else {
            out_mid
        }
    };
    out_x / s
}

#[inline]
fn pure_alpha_mult(cx: ColorTransform) -> Option<f32> {
    if cx.r_mult == 256
        && cx.g_mult == 256
        && cx.b_mult == 256
        && cx.r_add == 0
        && cx.g_add == 0
        && cx.b_add == 0
        && cx.a_add == 0
    {
        Some((f32::from(cx.a_mult) / 256.0).clamp(0.0, 1.0))
    } else {
        None
    }
}

fn compile_vg_shape_scale9(
    spec: &VgShapeSpec,
    local_to_sprite: Transform,
    s9: ActiveScale9,
) -> CachedShape {
    let mut layers = Vec::with_capacity(spec.layers.len());
    let map_pt = |x_tw: f64, y_tw: f64| -> (f32, f32) {
        let mut p = SkiaPoint::from_xy((x_tw / 20.0) as f32, (y_tw / 20.0) as f32);
        local_to_sprite.map_point(&mut p);
        s9.warp_point(p.x, p.y)
    };
    for layer in &spec.layers {
        let mut pb = PathBuilder::new();
        let mut has_segments = false;
        let suppress_close =
            layer.fill.is_none() && layer.stroke.as_ref().is_some_and(|s| s.no_close);
        for prim in &layer.primitives {
            let Ok(contours) = primitive_to_quad_contours(prim, spec.coordinate_unit, 0.25) else {
                continue;
            };
            for c in contours {
                if c.segments.is_empty() {
                    continue;
                }
                has_segments = true;
                let s0 = c.segments[0].start();
                let (mx, my) = map_pt(s0.x, s0.y);
                pb.move_to(mx, my);
                for seg in &c.segments {
                    match *seg {
                        QuadSegmentF64::Line { p1, .. } => {
                            let (nx, ny) = map_pt(p1.x, p1.y);
                            pb.line_to(nx, ny);
                        }
                        QuadSegmentF64::Quad { ctrl, p1, .. } => {
                            let (cx, cy) = map_pt(ctrl.x, ctrl.y);
                            let (nx, ny) = map_pt(p1.x, p1.y);
                            pb.quad_to(cx, cy, nx, ny);
                        }
                    }
                }
                if c.closed && !suppress_close {
                    pb.close();
                }
            }
        }
        let path = if has_segments { pb.finish() } else { None };
        layers.push(CachedLayer {
            fill: layer.fill.clone(),
            stroke: layer.stroke.clone(),
            path,
            open_endpoints: Vec::new(),
        });
    }
    CachedShape {
        uses_fill_winding: spec.uses_fill_winding,
        bounds_px: s9.sprite_bounds_px,
        layers,
        heap_bytes: 0,
    }
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(l: f32) -> u8 {
    let c = l.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn convert_gradient_stops(
    stops: &[afdec_vg::GradientStop],
    linear_rgb: bool,
    effective_cx: ColorTransform,
) -> Option<(Vec<SkiaGradientStop>, Color)> {
    if stops.is_empty() {
        return None;
    }
    let mut sorted: Vec<(f32, Rgba)> = stops
        .iter()
        .map(|s| (s.offset.clamp(0.0, 1.0), effective_cx.apply(s.color.0)))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let first_c = sorted[0].1;
    let fallback = Color::from_rgba8(first_c.r, first_c.g, first_c.b, first_c.a);

    if linear_rgb && sorted.len() >= 2 {
        let mut expanded = Vec::with_capacity(sorted.len() * 8);
        for seg in 0..(sorted.len() - 1) {
            let (p0, c0) = sorted[seg];
            let (p1, c1) = sorted[seg + 1];
            expanded.push(SkiaGradientStop::new(
                p0,
                Color::from_rgba8(c0.r, c0.g, c0.b, c0.a),
            ));
            if p1 - p0 > 1e-3 {
                let lr0 = srgb_u8_to_linear(c0.r);
                let lg0 = srgb_u8_to_linear(c0.g);
                let lb0 = srgb_u8_to_linear(c0.b);
                let la0 = f32::from(c0.a);
                let lr1 = srgb_u8_to_linear(c1.r);
                let lg1 = srgb_u8_to_linear(c1.g);
                let lb1 = srgb_u8_to_linear(c1.b);
                let la1 = f32::from(c1.a);
                for step in 1..8u8 {
                    let t = f32::from(step) / 8.0;
                    let pos = p0 + (p1 - p0) * t;
                    let r = linear_to_srgb_u8(lr0 + (lr1 - lr0) * t);
                    let g = linear_to_srgb_u8(lg0 + (lg1 - lg0) * t);
                    let b = linear_to_srgb_u8(lb0 + (lb1 - lb0) * t);
                    let a = (la0 + (la1 - la0) * t).round().clamp(0.0, 255.0) as u8;
                    expanded.push(SkiaGradientStop::new(pos, Color::from_rgba8(r, g, b, a)));
                }
            }
        }
        let (pn, cn) = sorted[sorted.len() - 1];
        expanded.push(SkiaGradientStop::new(
            pn,
            Color::from_rgba8(cn.r, cn.g, cn.b, cn.a),
        ));
        return Some((expanded, fallback));
    }

    let sk_stops = sorted
        .into_iter()
        .map(|(pos, c)| SkiaGradientStop::new(pos, Color::from_rgba8(c.r, c.g, c.b, c.a)))
        .collect();
    Some((sk_stops, fallback))
}

#[inline]
fn map_spread(s: VgSpreadMode) -> SkiaSpreadMode {
    match s {
        VgSpreadMode::Pad => SkiaSpreadMode::Pad,
        VgSpreadMode::Reflect => SkiaSpreadMode::Reflect,
        VgSpreadMode::Repeat => SkiaSpreadMode::Repeat,
    }
}

fn intersect_masks(target: &mut Mask, other: &Mask) {
    let odata = other.data();
    for (dst, &src) in target.data_mut().iter_mut().zip(odata.iter()) {
        *dst = ((u16::from(*dst) * u16::from(src) + 127) / 255) as u8;
    }
}

fn transform_rect_px(r: RectPx, ts: Transform) -> RectPx {
    let corners = [
        SkiaPoint::from_xy(r.x, r.y),
        SkiaPoint::from_xy(r.x + r.w, r.y),
        SkiaPoint::from_xy(r.x, r.y + r.h),
        SkiaPoint::from_xy(r.x + r.w, r.y + r.h),
    ];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for mut p in corners {
        ts.map_point(&mut p);
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    RectPx::new(min_x, min_y, (max_x - min_x).max(0.0), (max_y - min_y).max(0.0))
}

#[inline]
pub(crate) fn union_rect_px(a: RectPx, b: RectPx) -> RectPx {
    let min_x = a.x.min(b.x);
    let min_y = a.y.min(b.y);
    let max_x = (a.x + a.w).max(b.x + b.w);
    let max_y = (a.y + a.h).max(b.y + b.h);
    RectPx::new(min_x, min_y, (max_x - min_x).max(0.0), (max_y - min_y).max(0.0))
}

#[inline]
pub(crate) fn intersect_rect_px(a: RectPx, b: RectPx) -> Option<RectPx> {
    let min_x = a.x.max(b.x);
    let min_y = a.y.max(b.y);
    let max_x = (a.x + a.w).min(b.x + b.w);
    let max_y = (a.y + a.h).min(b.y + b.h);
    (max_x > min_x && max_y > min_y).then(|| RectPx::new(min_x, min_y, max_x - min_x, max_y - min_y))
}

#[inline]
pub(crate) fn expand_rect_px(r: RectPx, pad: f32) -> RectPx {
    RectPx::new(
        r.x - pad,
        r.y - pad,
        (r.w + pad * 2.0).max(1.0),
        (r.h + pad * 2.0).max(1.0),
    )
}

#[inline]
pub(crate) fn normalize_rect_px(r: RectPx) -> RectPx {
    RectPx::new(r.x, r.y, r.w.max(1.0), r.h.max(1.0))
}

#[inline]
pub(crate) fn world_rect_to_image(r: RectPx, vp: &OverlayViewport) -> RectPx {
    RectPx::new(
        (r.x - vp.world_x_px) * vp.scale,
        (r.y - vp.world_y_px) * vp.scale,
        r.w * vp.scale,
        r.h * vp.scale,
    )
}

pub(crate) fn symbol_uri_for(movie: &MovieSnapshot, char_id: CharacterId) -> SymbolUri {
    if char_id.is_stage() {
        SymbolUri {
            movie: movie.alias.clone(),
            target: SymbolTarget::Stage,
        }
    } else {
        SymbolUri {
            movie: movie.alias.clone(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(char_id)),
        }
    }
}

/// Converts a premultiplied [`Pixmap`] into straight RGBA8 bytes (`width * height * 4`).
pub fn demultiply_pixmap(pixmap: &Pixmap) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixmap.pixels().len() * 4);
    for px in pixmap.pixels() {
        let s = px.demultiply();
        out.push(s.red());
        out.push(s.green());
        out.push(s.blue());
        out.push(s.alpha());
    }
    out
}

/// Encodes straight RGBA8 pixels as a deterministic standard PNG byte stream.
pub fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, RenderError> {
    let mut out = Vec::with_capacity((width as usize * height as usize).min(65536));
    {
        let mut encoder = png::Encoder::new(Cursor::new(&mut out), width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder
            .write_header()
            .map_err(|e| RenderError::PngEncode(e.to_string()))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| RenderError::PngEncode(e.to_string()))?;
    }
    Ok(out)
}

// Keep unused imports clean
#[allow(dead_code)]
const _UNUSED_GUARD: Option<(Rgba, SymbolKind)> = None;
