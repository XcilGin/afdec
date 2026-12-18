//! Structured Component-Level & Pixel-Level Visual Diff Engine (`P1-3`).
//!
//! Combines scene display-tree semantic snapshot extraction, multi-pass stable instance pairing,
//! 5-category component change classification (added/removed, geometry, appearance, text & overflow,
//! sibling z-order & occlusion), aligned pixel diff statistics, and high-contrast multimodal diff
//! annotation PNG synthesis.

use crate::error::RenderError;
use crate::filter::{concat_color_transform, estimate_filter_margin_px};
use crate::font::{extract_static_text_details, measure_edit_text};
use crate::overlay::{
    blend_pixel, draw_rect_outline, draw_text_5x7, fill_rect_blend, measure_text_5x7,
    truncate_ascii, OverlayViewport,
};
use crate::pipeline::{
    clamp_frame, collect_button_state_records, compute_nested_sprite_frame, demultiply_pixmap,
    encode_rgba8_png, expand_rect_px, intersect_rect_px, matrix_to_skia_px, resolve_import_chain,
    resolve_render_root, symbol_uri_for, union_rect_px, world_rect_to_image, HeadlessRenderer,
    ResolvedRoot, MAX_DISPLAY_DEPTH,
};
use crate::types::{ButtonStateKind, RenderRequest};
use afdec_core::{
    AfdecUri, CharacterId, ColorTransform, Fixed16, Matrix2D, MovieId, RectPx, Rgba, RgbaHex,
    SymbolUri, Twips,
};
use afdec_graph::{
    compute_symbol_content_hash, BlendModeSpec, FilterSpec, MovieSnapshot, SymbolKind,
    WorkspaceGraph,
};
use afdec_swf::tag::SwfFilter;
use afdec_swf::{TagPayload, TypedTag};
use rustc_hash::FxHashMap;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::time::Instant;
use tiny_skia::{Pixmap, Transform};

// ============================================================================
// Public Request, Options & Report Schemas
// ============================================================================

/// Configuration thresholds and output controls for [`HeadlessRenderer::diff_renders`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualDiffOptions {
    /// Sub-pixel noise threshold in logical pixels for translation, resize, and overlap checks (default `0.25`).
    #[serde(default = "default_epsilon_px")]
    pub epsilon_px: f32,
    /// Angular noise threshold in degrees for rotation and skew changes (default `0.1`).
    #[serde(default = "default_rotation_epsilon_deg")]
    pub rotation_epsilon_deg: f32,
    /// Normalized `[0.0..=1.0]` opacity change threshold (default `0.002`).
    #[serde(default = "default_alpha_epsilon")]
    pub alpha_epsilon: f32,
    /// Per-channel RGBA8 delta `[0..=255]` above which a pixel is counted as changed (default `0`).
    #[serde(default)]
    pub channel_delta_threshold: u8,
    /// Minimum bounding-box intersection area in square logical pixels (`px^2`) to classify as an active overlap (default `1.0`).
    #[serde(default = "default_min_overlap_area")]
    pub min_overlap_area_px2: f32,
    /// Maximum display-tree recursion depth when extracting component snapshots (default `16`).
    #[serde(default = "default_max_tree_depth")]
    pub max_tree_depth: usize,
    /// Align `before` and `after` renders onto their unified logical world viewport for exact 1:1 pixel diffing (default `true`).
    #[serde(default = "default_true")]
    pub align_viewport: bool,
    /// Encode a high-contrast diff overlay PNG (`diff_png_bytes`) highlighting changed pixels and altered component wireframes (default `false`).
    #[serde(default)]
    pub emit_diff_png: bool,
}

const fn default_epsilon_px() -> f32 {
    0.25
}

const fn default_rotation_epsilon_deg() -> f32 {
    0.1
}

const fn default_alpha_epsilon() -> f32 {
    0.002
}

const fn default_min_overlap_area() -> f32 {
    1.0
}

const fn default_max_tree_depth() -> usize {
    16
}

const fn default_true() -> bool {
    true
}

impl Default for VisualDiffOptions {
    fn default() -> Self {
        Self {
            epsilon_px: default_epsilon_px(),
            rotation_epsilon_deg: default_rotation_epsilon_deg(),
            alpha_epsilon: default_alpha_epsilon(),
            channel_delta_threshold: 0,
            min_overlap_area_px2: default_min_overlap_area(),
            max_tree_depth: default_max_tree_depth(),
            align_viewport: true,
            emit_diff_png: false,
        }
    }
}

/// Bundled visual comparison request pairing `before` and `after` [`RenderRequest`]s with [`VisualDiffOptions`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualDiffRequest {
    pub before: RenderRequest,
    pub after: RenderRequest,
    #[serde(default)]
    pub options: VisualDiffOptions,
}

impl VisualDiffRequest {
    /// Constructs a [`VisualDiffRequest`] with default [`VisualDiffOptions`].
    pub fn new(before: RenderRequest, after: RenderRequest) -> Self {
        Self {
            before,
            after,
            options: VisualDiffOptions::default(),
        }
    }
}

/// Structured & human-readable summary of a single SWF surface filter on an instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FilterSummary {
    pub kind: String,
    pub summary: String,
    pub spec: FilterSpec,
}

/// Static (`DefineText*`) or dynamic (`DefineEditText`) text content, styling, and box-overflow snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComponentTextSnapshot {
    pub is_dynamic: bool,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variable_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_size_px: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_color: Option<RgbaHex>,
    pub lines: u32,
    pub measured_width_px: f32,
    pub measured_height_px: f32,
    pub overflows_box: bool,
}

/// Complete scene-tree snapshot of a single placed display instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComponentSnapshot {
    /// Canonical hierarchical component identifier (e.g. `"panelMain/btnConfirm"`, `"char:#12"`).
    pub component_id: String,
    /// Hierarchical path of the immediate parent container (`""` at target root).
    pub parent_path: String,
    /// Display-list depth within the immediate parent container.
    pub depth: u16,
    /// Full display-list depth chain from the rendered root down to this instance.
    pub depth_chain: Vec<u16>,
    /// Monotonic back-to-front painter's draw index (`0` = earliest background draw).
    pub paint_order: usize,
    /// Effective movie alias owning the resolved symbol definition.
    pub movie: String,
    pub character_id: CharacterId,
    pub symbol_uri: SymbolUri,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol_kind: Option<SymbolKind>,
    /// AS3 bound class name or AS2 linkage export identifier, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub export_or_class_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    /// Intrinsic untransformed local bounding box in logical pixels.
    pub bounds_local_px: RectPx,
    /// Screen/world logical pixel bounding box (after transforms, filter margins, and active clip masks).
    pub bounds_world_px: RectPx,
    /// Output PNG image pixel bounding box under the comparison viewport.
    pub bounds_image_px: RectPx,
    /// Immediate local `PlaceObject*` / `ButtonRecord` 2D affine matrix.
    pub local_matrix: Matrix2D,
    /// Cumulative root-to-instance world 2D affine matrix.
    pub world_matrix: Matrix2D,
    /// Immediate local `ColorTransform`.
    pub local_color_transform: ColorTransform,
    /// Cumulative root-to-instance `ColorTransform`.
    pub world_color_transform: ColorTransform,
    /// Effective cumulative normalized opacity in `[0.0..=1.0]`.
    pub effective_alpha: f32,
    pub blend_mode: BlendModeSpec,
    /// If this instance is a `clip_depth` mask stencil, its ending masked depth.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_depth: Option<u16>,
    /// If this instance is masked by a preceding sibling clip stencil, that clip mask's ending depth.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clipped_by_depth: Option<u16>,
    pub is_clip_mask: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub morph_ratio: Option<u16>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub filters: Vec<FilterSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<ComponentTextSnapshot>,
    /// Deterministic `blake3` fingerprint of the underlying symbol definition.
    pub symbol_content_hash: String,
}

/// Translation, resize/scale, rotation, or skew change on a paired component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GeometryChange {
    pub component_id: String,
    pub parent_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub character_id: CharacterId,
    pub bounds_before_px: RectPx,
    pub bounds_after_px: RectPx,
    pub dx_px: f32,
    pub dy_px: f32,
    pub dw_px: f32,
    pub dh_px: f32,
    pub scale_x_before: f32,
    pub scale_y_before: f32,
    pub scale_x_after: f32,
    pub scale_y_after: f32,
    pub rotation_deg_before: f32,
    pub rotation_deg_after: f32,
    pub delta_rotation_deg: f32,
    pub skew_deg_before: f32,
    pub skew_deg_after: f32,
    pub delta_skew_deg: f32,
    pub translated: bool,
    pub resized: bool,
    pub rotated_or_skewed: bool,
}

/// Opacity, `ColorTransform`, `BlendMode`, surface filter, clip mask, or `CharacterId`/costume change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AppearanceChange {
    pub component_id: String,
    pub parent_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub character_id_before: CharacterId,
    pub character_id_after: CharacterId,
    pub character_changed: bool,
    pub symbol_content_changed: bool,
    pub alpha_before: f32,
    pub alpha_after: f32,
    pub alpha_changed: bool,
    pub color_transform_before: ColorTransform,
    pub color_transform_after: ColorTransform,
    pub color_transform_changed: bool,
    pub blend_mode_before: BlendModeSpec,
    pub blend_mode_after: BlendModeSpec,
    pub blend_mode_changed: bool,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub filters_before: Vec<FilterSummary>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub filters_after: Vec<FilterSummary>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub added_filters: Vec<FilterSummary>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub removed_filters: Vec<FilterSummary>,
    pub filters_changed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clipped_by_depth_before: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clipped_by_depth_after: Option<u16>,
    pub clip_changed: bool,
}

/// Static or dynamic text string, font, size, color, or bounding-box overflow state change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TextChange {
    pub component_id: String,
    pub parent_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    pub character_id: CharacterId,
    pub is_dynamic: bool,
    pub text_before: String,
    pub text_after: String,
    pub text_changed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_name_before: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_name_after: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_size_px_before: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_size_px_after: Option<f32>,
    pub font_size_changed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_before: Option<RgbaHex>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_after: Option<RgbaHex>,
    pub color_changed: bool,
    pub lines_before: u32,
    pub lines_after: u32,
    pub overflows_before: bool,
    pub overflows_after: bool,
    pub overflow_changed: bool,
    pub newly_overflowing: bool,
}

/// Classification of sibling draw-order and bounding-box occlusion relationship changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OcclusionChangeKind {
    /// Overlapping components flipped front/back painter order (e.g. A was above B, now B occludes A).
    OcclusionFlipped,
    /// Previously disjoint components now overlap on screen, creating a new occlusion relationship.
    NewOverlapOcclusion,
    /// Previously overlapping components no longer intersect.
    OverlapResolved,
    /// Disjoint sibling components swapped draw order without overlapping.
    OrderFlippedDisjoint,
}

/// Pairwise draw-order inversion or bounding-box occlusion change between sibling components.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OcclusionAndOrderChange {
    pub kind: OcclusionChangeKind,
    pub parent_path: String,
    pub component_a: String,
    pub component_b: String,
    pub depth_a_before: u16,
    pub depth_a_after: u16,
    pub depth_b_before: u16,
    pub depth_b_after: u16,
    pub paint_order_a_before: usize,
    pub paint_order_a_after: usize,
    pub paint_order_b_before: usize,
    pub paint_order_b_after: usize,
    pub order_flipped: bool,
    pub active_occlusion_changed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occluding_component_before: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occluded_component_before: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occluding_component_after: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occluded_component_after: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlap_bounds_before_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlap_bounds_after_px: Option<RectPx>,
    pub overlap_area_after_px2: f32,
}

/// Complete structured + pixel-level visual comparison report (`P1-3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StructuredVisualDiffReport {
    pub width_px: u32,
    pub height_px: u32,
    pub scale: f32,
    pub viewport_world_bounds_px: RectPx,
    pub identical_pixels: bool,
    pub changed_pixel_count: usize,
    pub total_pixel_count: usize,
    pub changed_ratio: f64,
    pub max_channel_delta: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_bounds_px: Option<RectPx>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_bounds_image_px: Option<RectPx>,
    pub has_structural_changes: bool,
    pub before_components: Vec<ComponentSnapshot>,
    pub after_components: Vec<ComponentSnapshot>,
    pub added_components: Vec<ComponentSnapshot>,
    pub removed_components: Vec<ComponentSnapshot>,
    pub geometry_changes: Vec<GeometryChange>,
    pub appearance_changes: Vec<AppearanceChange>,
    pub text_changes: Vec<TextChange>,
    pub occlusion_and_order_changes: Vec<OcclusionAndOrderChange>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff_png_bytes: Option<Vec<u8>>,
    pub diff_ms: f64,
}

// ============================================================================
// HeadlessRenderer Visual Diff Implementation
// ============================================================================

impl HeadlessRenderer {
    /// Executes a bundled [`VisualDiffRequest`] against `(before_graph, after_graph)`.
    pub fn diff_request(
        &mut self,
        before_graph: &WorkspaceGraph,
        after_graph: &WorkspaceGraph,
        req: &VisualDiffRequest,
    ) -> Result<StructuredVisualDiffReport, RenderError> {
        self.diff_renders(before_graph, &req.before, after_graph, &req.after, &req.options)
    }

    /// Compares two rendered scenes (`before` vs `after`) at both the display-tree component level
    /// and the aligned RGBA8 pixel level (`P1-3`).
    pub fn diff_renders(
        &mut self,
        before_graph: &WorkspaceGraph,
        before_req: &RenderRequest,
        after_graph: &WorkspaceGraph,
        after_req: &RenderRequest,
        opts: &VisualDiffOptions,
    ) -> Result<StructuredVisualDiffReport, RenderError> {
        let t0 = Instant::now();

        let scale = if after_req.scale.is_finite() {
            after_req.scale.clamp(0.25, 4.0)
        } else if before_req.scale.is_finite() {
            before_req.scale.clamp(0.25, 4.0)
        } else {
            1.0
        };

        // 1. Evaluate natural world viewports & align onto a unified world coordinate frame
        self.sync_workspace_caches(before_graph);
        let wb_before = self.compute_request_world_bounds(before_graph, before_req)?;
        self.sync_workspace_caches(after_graph);
        let wb_after = self.compute_request_world_bounds(after_graph, after_req)?;

        let unified_world_bounds = if opts.align_viewport {
            union_rect_px(wb_before, wb_after)
        } else {
            wb_after
        };

        let mut clean_before_req = before_req.clone();
        clean_before_req.debug_overlay = None;
        let mut clean_after_req = after_req.clone();
        clean_after_req.debug_overlay = None;

        if opts.align_viewport {
            clean_before_req.scale = scale;
            clean_before_req.region_px = Some(unified_world_bounds);
            clean_after_req.scale = scale;
            clean_after_req.region_px = Some(unified_world_bounds);
        }

        let before_scale = if clean_before_req.scale.is_finite() {
            clean_before_req.scale.clamp(0.25, 4.0)
        } else {
            1.0
        };
        let after_scale = if clean_after_req.scale.is_finite() {
            clean_after_req.scale.clamp(0.25, 4.0)
        } else {
            1.0
        };

        // 2. Rasterize clean `before` and `after` frames and extract full display-tree snapshots
        let before_render = self.render(before_graph, &clean_before_req)?;
        let vp = OverlayViewport {
            world_x_px: before_render.world_bounds_px.x,
            world_y_px: before_render.world_bounds_px.y,
            scale: before_scale,
        };
        let max_depth = opts.max_tree_depth.clamp(1, MAX_DISPLAY_DEPTH);
        let before_components =
            self.extract_scene_snapshots(before_graph, &clean_before_req, &vp, max_depth)?;

        let after_render = self.render(after_graph, &clean_after_req)?;
        let vp_after = OverlayViewport {
            world_x_px: after_render.world_bounds_px.x,
            world_y_px: after_render.world_bounds_px.y,
            scale: after_scale,
        };
        let after_components =
            self.extract_scene_snapshots(after_graph, &clean_after_req, &vp_after, max_depth)?;

        // 3. Multi-pass stable semantic pairing
        let pairing = pair_component_snapshots(&before_components, &after_components);

        let removed_components: Vec<ComponentSnapshot> = pairing
            .unmatched_before
            .iter()
            .map(|&idx| before_components[idx].clone())
            .collect();
        let added_components: Vec<ComponentSnapshot> = pairing
            .unmatched_after
            .iter()
            .map(|&idx| after_components[idx].clone())
            .collect();

        // 4. Classify component-level differences across paired instances
        let mut geometry_changes = Vec::new();
        let mut appearance_changes = Vec::new();
        let mut text_changes = Vec::new();

        for &(b_idx, a_idx) in &pairing.matched_pairs {
            let b = &before_components[b_idx];
            let a = &after_components[a_idx];

            if let Some(geo) = classify_geometry_change(b, a, opts) {
                geometry_changes.push(geo);
            }
            let txt_change = classify_text_change(b, a);
            if let Some(app) = classify_appearance_change(b, a, txt_change.is_some(), opts) {
                appearance_changes.push(app);
            }
            if let Some(txt) = txt_change {
                text_changes.push(txt);
            }
        }

        // 5. Detect sibling draw-order inversions and bounding-box occlusion changes
        let occlusion_and_order_changes = detect_occlusion_and_order_changes(
            &before_components,
            &after_components,
            &pairing.matched_pairs,
            opts,
        );

        // 6. Compute pixel-level diff metrics & optional high-contrast diff annotation PNG
        let cmp_w = before_render.width_px.max(after_render.width_px);
        let cmp_h = before_render.height_px.max(after_render.height_px);
        let pixel_metrics = compute_pixel_diff_metrics(
            &before_render.rgba_pixels,
            before_render.width_px,
            before_render.height_px,
            &after_render.rgba_pixels,
            after_render.width_px,
            after_render.height_px,
            opts.channel_delta_threshold,
            &vp_after,
        );

        let diff_png_bytes = if opts.emit_diff_png {
            Some(render_diff_overlay_png(
                cmp_w,
                cmp_h,
                &before_render.rgba_pixels,
                before_render.width_px,
                before_render.height_px,
                &after_render.rgba_pixels,
                after_render.width_px,
                after_render.height_px,
                opts.channel_delta_threshold,
                &vp_after,
                &added_components,
                &removed_components,
                &geometry_changes,
                &text_changes,
                &occlusion_and_order_changes,
                &after_components,
            )?)
        } else {
            None
        };

        let has_structural_changes = !added_components.is_empty()
            || !removed_components.is_empty()
            || !geometry_changes.is_empty()
            || !appearance_changes.is_empty()
            || !text_changes.is_empty()
            || !occlusion_and_order_changes.is_empty();

        self.enforce_cache_budget();

        Ok(StructuredVisualDiffReport {
            width_px: cmp_w,
            height_px: cmp_h,
            scale: vp_after.scale,
            viewport_world_bounds_px: after_render.world_bounds_px,
            identical_pixels: pixel_metrics.identical_pixels,
            changed_pixel_count: pixel_metrics.changed_pixel_count,
            total_pixel_count: pixel_metrics.total_pixel_count,
            changed_ratio: pixel_metrics.changed_ratio,
            max_channel_delta: pixel_metrics.max_channel_delta,
            changed_bounds_px: pixel_metrics.changed_bounds_world_px,
            changed_bounds_image_px: pixel_metrics.changed_bounds_image_px,
            has_structural_changes,
            before_components,
            after_components,
            added_components,
            removed_components,
            geometry_changes,
            appearance_changes,
            text_changes,
            occlusion_and_order_changes,
            diff_png_bytes,
            diff_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    // ========================================================================
    // Display-Tree Component Snapshot Extractor
    // ========================================================================

    fn extract_scene_snapshots(
        &mut self,
        ws: &WorkspaceGraph,
        req: &RenderRequest,
        vp: &OverlayViewport,
        max_depth: usize,
    ) -> Result<Vec<ComponentSnapshot>, RenderError> {
        let resolved_root = resolve_render_root(ws, &req.target)?;
        let mut out = Vec::new();
        let mut paint_order = 0usize;

        if let Some(ref path_str) = req.isolate_child_path {
            let trimmed = path_str.trim();
            if !trimmed.is_empty() {
                let iso = self.resolve_isolated_child(ws, &resolved_root, trimmed)?;
                let world_mat = skia_ts_to_matrix2d(iso.world_ts);
                let (eff_mid, eff_cid) = resolve_import_chain(ws, iso.movie_id, iso.char_id, 0);
                let movie = ws.movies[&eff_mid].clone();
                let exp = lookup_export_or_class(&movie, eff_cid);
                let root_id = iso
                    .instance_name
                    .clone()
                    .filter(|s| !s.is_empty())
                    .or_else(|| exp.clone().map(|e| format!("export:{e}")))
                    .unwrap_or_else(|| format!("char:#{}", iso.char_id.0));
                let flt_specs: Vec<FilterSpec> = iso.filters.iter().map(FilterSpec::from).collect();

                let snap = self.build_instance_snapshot(
                    ws,
                    &movie,
                    eff_mid,
                    eff_cid,
                    iso.char_id,
                    iso.frame,
                    iso.ratio,
                    iso.button_state,
                    root_id.clone(),
                    String::new(),
                    iso.depth,
                    vec![iso.depth],
                    &mut paint_order,
                    iso.instance_name.clone(),
                    world_mat,
                    world_mat,
                    iso.world_ts,
                    iso.color_transform,
                    iso.color_transform,
                    BlendModeSpec::from(iso.blend_mode),
                    None,
                    None,
                    false,
                    &flt_specs,
                    &iso.filters,
                    None,
                    vp,
                );
                out.push(snap);

                if max_depth > 1 {
                    self.walk_children_of_character(
                        ws,
                        eff_mid,
                        eff_cid,
                        iso.frame,
                        iso.button_state,
                        &root_id,
                        &[iso.depth],
                        world_mat,
                        iso.world_ts,
                        iso.color_transform,
                        None,
                        1,
                        max_depth,
                        vp,
                        &mut paint_order,
                        &mut out,
                    );
                }
                return Ok(out);
            }
        }

        match resolved_root {
            ResolvedRoot::Stage { movie_id, frame } => {
                self.walk_timeline_snapshots(
                    ws,
                    movie_id,
                    CharacterId::STAGE,
                    frame,
                    "",
                    &[],
                    Matrix2D::IDENTITY,
                    Transform::identity(),
                    ColorTransform::IDENTITY,
                    None,
                    0,
                    max_depth,
                    vp,
                    &mut paint_order,
                    &mut out,
                );
            }
            ResolvedRoot::Symbol {
                movie_id,
                char_id,
                frame,
            } => {
                let (eff_mid, eff_cid) = resolve_import_chain(ws, movie_id, char_id, 0);
                let movie = ws.movies[&eff_mid].clone();
                let kind = movie.symbols.get(&eff_cid).map(|e| e.kind);
                if movie.timelines.contains_key(&eff_cid) {
                    self.walk_timeline_snapshots(
                        ws,
                        eff_mid,
                        eff_cid,
                        frame,
                        "",
                        &[],
                        Matrix2D::IDENTITY,
                        Transform::identity(),
                        ColorTransform::IDENTITY,
                        None,
                        0,
                        max_depth,
                        vp,
                        &mut paint_order,
                        &mut out,
                    );
                } else if kind == Some(SymbolKind::Button) {
                    self.walk_button_snapshots(
                        ws,
                        eff_mid,
                        eff_cid,
                        ButtonStateKind::Up,
                        "",
                        &[],
                        Matrix2D::IDENTITY,
                        Transform::identity(),
                        ColorTransform::IDENTITY,
                        None,
                        0,
                        max_depth,
                        vp,
                        &mut paint_order,
                        &mut out,
                    );
                } else {
                    // Standalone leaf symbol target (Shape, MorphShape, EditText, StaticText, Bitmap)
                    let exp = lookup_export_or_class(&movie, eff_cid);
                    let root_id = exp
                        .map(|e| format!("export:{e}"))
                        .unwrap_or_else(|| format!("root:#{}", eff_cid.0));
                    let snap = self.build_instance_snapshot(
                        ws,
                        &movie,
                        eff_mid,
                        eff_cid,
                        eff_cid,
                        frame,
                        None,
                        None,
                        root_id,
                        String::new(),
                        0,
                        vec![0],
                        &mut paint_order,
                        None,
                        Matrix2D::IDENTITY,
                        Matrix2D::IDENTITY,
                        Transform::identity(),
                        ColorTransform::IDENTITY,
                        ColorTransform::IDENTITY,
                        BlendModeSpec::Normal,
                        None,
                        None,
                        false,
                        &[],
                        &[],
                        None,
                        vp,
                    );
                    out.push(snap);
                }
            }
            ResolvedRoot::ButtonState {
                movie_id,
                char_id,
                state,
            } => {
                let (eff_mid, eff_cid) = resolve_import_chain(ws, movie_id, char_id, 0);
                self.walk_button_snapshots(
                    ws,
                    eff_mid,
                    eff_cid,
                    state,
                    "",
                    &[],
                    Matrix2D::IDENTITY,
                    Transform::identity(),
                    ColorTransform::IDENTITY,
                    None,
                    0,
                    max_depth,
                    vp,
                    &mut paint_order,
                    &mut out,
                );
            }
        }

        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_children_of_character(
        &mut self,
        ws: &WorkspaceGraph,
        eff_mid: MovieId,
        eff_cid: CharacterId,
        frame: u16,
        button_state: Option<ButtonStateKind>,
        parent_path: &str,
        depth_chain: &[u16],
        world_mat: Matrix2D,
        world_ts: Transform,
        world_cx: ColorTransform,
        active_clip_wb: Option<RectPx>,
        tree_depth: usize,
        max_depth: usize,
        vp: &OverlayViewport,
        paint_order: &mut usize,
        out: &mut Vec<ComponentSnapshot>,
    ) {
        if tree_depth >= max_depth {
            return;
        }
        let Some(movie) = ws.movies.get(&eff_mid) else {
            return;
        };
        if movie.timelines.contains_key(&eff_cid) {
            self.walk_timeline_snapshots(
                ws,
                eff_mid,
                eff_cid,
                frame,
                parent_path,
                depth_chain,
                world_mat,
                world_ts,
                world_cx,
                active_clip_wb,
                tree_depth,
                max_depth,
                vp,
                paint_order,
                out,
            );
        } else if movie.symbols.get(&eff_cid).map(|e| e.kind) == Some(SymbolKind::Button) {
            self.walk_button_snapshots(
                ws,
                eff_mid,
                eff_cid,
                button_state.unwrap_or(ButtonStateKind::Up),
                parent_path,
                depth_chain,
                world_mat,
                world_ts,
                world_cx,
                active_clip_wb,
                tree_depth,
                max_depth,
                vp,
                paint_order,
                out,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_timeline_snapshots(
        &mut self,
        ws: &WorkspaceGraph,
        movie_id: MovieId,
        owner_id: CharacterId,
        frame: u16,
        parent_path: &str,
        parent_depths: &[u16],
        parent_world_mat: Matrix2D,
        parent_world_ts: Transform,
        parent_world_cx: ColorTransform,
        inherited_clip_wb: Option<RectPx>,
        tree_depth: usize,
        max_depth: usize,
        vp: &OverlayViewport,
        paint_order: &mut usize,
        out: &mut Vec<ComponentSnapshot>,
    ) {
        if tree_depth >= max_depth || tree_depth >= MAX_DISPLAY_DEPTH {
            return;
        }
        let Some(movie) = ws.movies.get(&movie_id).cloned() else {
            return;
        };
        let Some(tl) = movie.timelines.get(&owner_id) else {
            return;
        };
        let eval = tl.evaluate_frame(clamp_frame(frame, tl.frame_count));

        // Pre-count base semantic tokens among visible siblings for depth-invariant path naming
        let mut base_counts: FxHashMap<String, usize> = FxHashMap::default();
        for inst in eval.values() {
            if inst.visible == Some(false) {
                continue;
            }
            let (emid, ecid) = resolve_import_chain(ws, movie_id, inst.character_id, 0);
            let exp = ws
                .movies
                .get(&emid)
                .and_then(|m| lookup_export_or_class(m, ecid));
            let base = base_segment_token(inst.instance_name.as_deref(), exp.as_deref(), inst.character_id);
            *base_counts.entry(base).or_insert(0) += 1;
        }

        let mut active_clips: Vec<(u16, Option<RectPx>)> = Vec::new();

        for (&inst_depth, inst) in &eval {
            while active_clips.last().is_some_and(|(cd, _)| *cd < inst_depth) {
                active_clips.pop();
            }
            if inst.visible == Some(false) {
                continue;
            }

            let child_world_mat = parent_world_mat.concat(&inst.matrix);
            let child_world_ts = parent_world_ts.pre_concat(matrix_to_skia_px(&inst.matrix));
            let child_world_cx = concat_color_transform(parent_world_cx, inst.color_transform);
            let child_frame = compute_nested_sprite_frame(ws, movie_id, inst, tl, frame);

            let (eff_mid, eff_cid) = resolve_import_chain(ws, movie_id, inst.character_id, 0);
            let Some(eff_movie) = ws.movies.get(&eff_mid).cloned() else {
                continue;
            };
            let exp = lookup_export_or_class(&eff_movie, eff_cid);
            let base = base_segment_token(inst.instance_name.as_deref(), exp.as_deref(), inst.character_id);
            let seg = if base_counts.get(&base).copied().unwrap_or(0) > 1 {
                format!("{base}@depth:{inst_depth}")
            } else {
                base
            };
            let comp_id = join_component_path(parent_path, &seg);
            let mut depth_chain = Vec::with_capacity(parent_depths.len() + 1);
            depth_chain.extend_from_slice(parent_depths);
            depth_chain.push(inst_depth);

            let is_mask = inst.clip_depth.is_some_and(|c| c > 0 && c >= inst_depth);
            if is_mask {
                let cd = inst.clip_depth.unwrap();
                let mut mask_wb = self.measure_character_world_bounds(
                    ws,
                    eff_mid,
                    eff_cid,
                    child_frame,
                    inst.ratio,
                    None,
                    child_world_ts,
                    tree_depth + 1,
                );
                let outer_clip = active_clips
                    .last()
                    .and_then(|(_, b)| *b)
                    .or(inherited_clip_wb);
                if let Some(oc) = outer_clip {
                    mask_wb = mask_wb.and_then(|mb| intersect_rect_px(oc, mb));
                }

                let snap = self.build_instance_snapshot(
                    ws,
                    &eff_movie,
                    eff_mid,
                    eff_cid,
                    inst.character_id,
                    child_frame,
                    inst.ratio,
                    None,
                    comp_id,
                    parent_path.to_owned(),
                    inst_depth,
                    depth_chain,
                    paint_order,
                    inst.instance_name.clone(),
                    inst.matrix,
                    child_world_mat,
                    child_world_ts,
                    inst.color_transform,
                    child_world_cx,
                    inst.blend_mode.unwrap_or(BlendModeSpec::Normal),
                    Some(cd),
                    active_clips.last().map(|(c, _)| *c),
                    true,
                    inst.filters.as_deref().unwrap_or(&[]),
                    &[],
                    outer_clip,
                    vp,
                );
                out.push(snap);
                active_clips.push((cd, mask_wb));
                continue;
            }

            let effective_clip_wb = active_clips
                .last()
                .and_then(|(_, b)| *b)
                .or(inherited_clip_wb);
            let clipped_by_depth = active_clips.last().map(|(cd, _)| *cd);
            let flt_specs: &[FilterSpec] = inst.filters.as_deref().unwrap_or(&[]);
            let swf_flts: Vec<SwfFilter> = flt_specs.iter().map(SwfFilter::from).collect();
            let blend_spec = inst.blend_mode.unwrap_or(BlendModeSpec::Normal);

            let snap = self.build_instance_snapshot(
                ws,
                &eff_movie,
                eff_mid,
                eff_cid,
                inst.character_id,
                child_frame,
                inst.ratio,
                None,
                comp_id.clone(),
                parent_path.to_owned(),
                inst_depth,
                depth_chain.clone(),
                paint_order,
                inst.instance_name.clone(),
                inst.matrix,
                child_world_mat,
                child_world_ts,
                inst.color_transform,
                child_world_cx,
                blend_spec,
                None,
                clipped_by_depth,
                false,
                flt_specs,
                &swf_flts,
                effective_clip_wb,
                vp,
            );
            out.push(snap);

            if tree_depth + 1 < max_depth {
                self.walk_children_of_character(
                    ws,
                    eff_mid,
                    eff_cid,
                    child_frame,
                    None,
                    &comp_id,
                    &depth_chain,
                    child_world_mat,
                    child_world_ts,
                    child_world_cx,
                    effective_clip_wb,
                    tree_depth + 1,
                    max_depth,
                    vp,
                    paint_order,
                    out,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_button_snapshots(
        &mut self,
        ws: &WorkspaceGraph,
        movie_id: MovieId,
        button_id: CharacterId,
        state: ButtonStateKind,
        parent_path: &str,
        parent_depths: &[u16],
        parent_world_mat: Matrix2D,
        parent_world_ts: Transform,
        parent_world_cx: ColorTransform,
        inherited_clip_wb: Option<RectPx>,
        tree_depth: usize,
        max_depth: usize,
        vp: &OverlayViewport,
        paint_order: &mut usize,
        out: &mut Vec<ComponentSnapshot>,
    ) {
        if tree_depth >= max_depth || tree_depth >= MAX_DISPLAY_DEPTH {
            return;
        }
        let Some(movie) = ws.movies.get(&movie_id).cloned() else {
            return;
        };
        let records = collect_button_state_records(&movie, button_id, state);
        let mut base_counts: FxHashMap<String, usize> = FxHashMap::default();
        for rec in &records {
            let (emid, ecid) = resolve_import_chain(ws, movie_id, rec.character_id, 0);
            let exp = ws
                .movies
                .get(&emid)
                .and_then(|m| lookup_export_or_class(m, ecid));
            let base = base_segment_token(None, exp.as_deref(), rec.character_id);
            *base_counts.entry(base).or_insert(0) += 1;
        }

        for rec in records {
            let child_world_mat = parent_world_mat.concat(&rec.matrix);
            let child_world_ts = parent_world_ts.pre_concat(matrix_to_skia_px(&rec.matrix));
            let child_world_cx = concat_color_transform(parent_world_cx, rec.color_transform);
            let (eff_mid, eff_cid) = resolve_import_chain(ws, movie_id, rec.character_id, 0);
            let Some(eff_movie) = ws.movies.get(&eff_mid).cloned() else {
                continue;
            };
            let exp = lookup_export_or_class(&eff_movie, eff_cid);
            let base = base_segment_token(None, exp.as_deref(), rec.character_id);
            let seg = if base_counts.get(&base).copied().unwrap_or(0) > 1 {
                format!("{base}@depth:{}", rec.depth)
            } else {
                base
            };
            let comp_id = join_component_path(parent_path, &seg);
            let mut depth_chain = Vec::with_capacity(parent_depths.len() + 1);
            depth_chain.extend_from_slice(parent_depths);
            depth_chain.push(rec.depth);

            let flt_specs: Vec<FilterSpec> = rec.filters.iter().map(FilterSpec::from).collect();
            let snap = self.build_instance_snapshot(
                ws,
                &eff_movie,
                eff_mid,
                eff_cid,
                rec.character_id,
                1,
                None,
                None,
                comp_id.clone(),
                parent_path.to_owned(),
                rec.depth,
                depth_chain.clone(),
                paint_order,
                None,
                rec.matrix,
                child_world_mat,
                child_world_ts,
                rec.color_transform,
                child_world_cx,
                BlendModeSpec::from(rec.blend_mode),
                None,
                None,
                false,
                &flt_specs,
                &rec.filters,
                inherited_clip_wb,
                vp,
            );
            out.push(snap);

            if tree_depth + 1 < max_depth {
                self.walk_children_of_character(
                    ws,
                    eff_mid,
                    eff_cid,
                    1,
                    None,
                    &comp_id,
                    &depth_chain,
                    child_world_mat,
                    child_world_ts,
                    child_world_cx,
                    inherited_clip_wb,
                    tree_depth + 1,
                    max_depth,
                    vp,
                    paint_order,
                    out,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_instance_snapshot(
        &mut self,
        ws: &WorkspaceGraph,
        eff_movie: &MovieSnapshot,
        eff_mid: MovieId,
        eff_cid: CharacterId,
        placed_cid: CharacterId,
        frame: u16,
        ratio: Option<u16>,
        button_state: Option<ButtonStateKind>,
        component_id: String,
        parent_path: String,
        depth: u16,
        depth_chain: Vec<u16>,
        paint_order: &mut usize,
        instance_name: Option<String>,
        local_matrix: Matrix2D,
        world_matrix: Matrix2D,
        world_ts: Transform,
        local_color_transform: ColorTransform,
        world_color_transform: ColorTransform,
        blend_mode: BlendModeSpec,
        clip_depth: Option<u16>,
        clipped_by_depth: Option<u16>,
        is_clip_mask: bool,
        filter_specs: &[FilterSpec],
        swf_filters: &[SwfFilter],
        active_clip_wb: Option<RectPx>,
        vp: &OverlayViewport,
    ) -> ComponentSnapshot {
        let cur_order = *paint_order;
        *paint_order += 1;

        let bounds_local_px = self
            .measure_character_world_bounds(
                ws,
                eff_mid,
                eff_cid,
                frame,
                ratio,
                button_state,
                Transform::identity(),
                1,
            )
            .unwrap_or_else(|| RectPx::new(0.0, 0.0, 0.0, 0.0));

        let mut bounds_world_px = self
            .measure_character_world_bounds(
                ws,
                eff_mid,
                eff_cid,
                frame,
                ratio,
                button_state,
                world_ts,
                1,
            )
            .unwrap_or_else(|| {
                RectPx::new(
                    world_matrix.tx.to_px_f32(),
                    world_matrix.ty.to_px_f32(),
                    0.0,
                    0.0,
                )
            });

        if !swf_filters.is_empty() {
            let margin = estimate_filter_margin_px(swf_filters, 1.0) as f32;
            if margin > 0.0 {
                bounds_world_px = expand_rect_px(bounds_world_px, margin);
            }
        }
        if let Some(clip_wb) = active_clip_wb {
            bounds_world_px = intersect_rect_px(bounds_world_px, clip_wb)
                .unwrap_or_else(|| RectPx::new(bounds_world_px.x, bounds_world_px.y, 0.0, 0.0));
        }

        let bounds_image_px = world_rect_to_image(bounds_world_px, vp);
        let effective_alpha =
            f32::from(world_color_transform.apply(Rgba::OPAQUE_WHITE).a) / 255.0;
        let filters: Vec<FilterSummary> = filter_specs.iter().map(summarize_filter).collect();
        let text = self.extract_text_snapshot(eff_movie, eff_cid);

        let symbol_uri = symbol_uri_for(eff_movie, eff_cid);
        let entity_uri: AfdecUri = symbol_uri.clone().into();
        let symbol_content_hash = eff_movie
            .entity_hashes
            .get(&entity_uri)
            .map(|fp| fp.content_hash.clone())
            .unwrap_or_else(|| compute_symbol_content_hash(eff_movie, eff_cid));

        let symbol_kind = if eff_cid.is_stage() {
            Some(SymbolKind::Stage)
        } else {
            eff_movie.symbols.get(&eff_cid).map(|e| e.kind)
        };
        let export_or_class_name = lookup_export_or_class(eff_movie, eff_cid);

        ComponentSnapshot {
            component_id,
            parent_path,
            depth,
            depth_chain,
            paint_order: cur_order,
            movie: eff_movie.alias.clone(),
            character_id: if placed_cid == CharacterId::STAGE {
                eff_cid
            } else {
                placed_cid
            },
            symbol_uri,
            symbol_kind,
            export_or_class_name,
            instance_name,
            bounds_local_px,
            bounds_world_px,
            bounds_image_px,
            local_matrix,
            world_matrix,
            local_color_transform,
            world_color_transform,
            effective_alpha,
            blend_mode,
            clip_depth,
            clipped_by_depth,
            is_clip_mask,
            morph_ratio: ratio,
            filters,
            text,
            symbol_content_hash,
        }
    }

    fn extract_text_snapshot(
        &mut self,
        movie: &MovieSnapshot,
        char_id: CharacterId,
    ) -> Option<ComponentTextSnapshot> {
        let entry = movie.symbols.get(&char_id)?;
        let slot = movie.container.tags.get(entry.tag_index)?;
        let TagPayload::Parsed(ref typed) = slot.payload else {
            return None;
        };

        match &**typed {
            TypedTag::DefineEditText(ref et) => {
                let m = measure_edit_text(
                    movie,
                    et,
                    None,
                    &mut self.embedded_fonts,
                    &self.sys_fonts,
                    &mut self.sys_glyphs,
                );
                let text = et
                    .initial_text
                    .as_ref()
                    .map(|s| movie.decode_swf_string(s))
                    .unwrap_or_default();
                let variable_name = (!et.variable_name.is_empty())
                    .then(|| movie.decode_swf_string(&et.variable_name));
                let font_name = et
                    .font_id
                    .and_then(|fid| {
                        movie.font_names.get(&fid).cloned().or_else(|| {
                            self.embedded_fonts
                                .get_or_load(movie, fid)
                                .map(|ef| ef.font_name.clone())
                                .filter(|s| !s.is_empty())
                        })
                    })
                    .or_else(|| et.font_class.as_ref().map(|s| movie.decode_swf_string(s)));
                let font_size_px = et.font_height.map(|h| f32::from(h) / 20.0);
                let text_color = et.text_color.map(RgbaHex);

                Some(ComponentTextSnapshot {
                    is_dynamic: true,
                    text,
                    variable_name,
                    font_name,
                    font_size_px,
                    text_color,
                    lines: m.lines,
                    measured_width_px: m.measured_width_px,
                    measured_height_px: m.measured_height_px,
                    overflows_box: m.overflows_box,
                })
            }
            TypedTag::DefineText(ref st) => {
                let (text, font_name, font_size_px, color, lines, mw, mh) =
                    extract_static_text_details(movie, st, &mut self.embedded_fonts);
                Some(ComponentTextSnapshot {
                    is_dynamic: false,
                    text,
                    variable_name: None,
                    font_name,
                    font_size_px,
                    text_color: color.map(RgbaHex),
                    lines,
                    measured_width_px: mw,
                    measured_height_px: mh,
                    overflows_box: false,
                })
            }
            _ => None,
        }
    }
}

// ============================================================================
// Multi-Pass Stable Semantic Instance Pairing
// ============================================================================

struct PairingOutcome {
    matched_pairs: Vec<(usize, usize)>,
    unmatched_before: Vec<usize>,
    unmatched_after: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FullSemanticKey {
    parent_path: String,
    name_or_depth: String,
    char_or_export: String,
}

fn build_full_semantic_key(c: &ComponentSnapshot) -> FullSemanticKey {
    let name_or_depth = match c.instance_name.as_deref().filter(|s| !s.is_empty()) {
        Some(name) => format!("name:{name}"),
        None => format!("depth:{}", c.depth),
    };
    let char_or_export = match c.export_or_class_name.as_deref().filter(|s| !s.is_empty()) {
        Some(exp) => format!("export:{exp}"),
        None => format!("char:#{}", c.character_id.0),
    };
    FullSemanticKey {
        parent_path: c.parent_path.clone(),
        name_or_depth,
        char_or_export,
    }
}

fn char_or_export_token(c: &ComponentSnapshot) -> String {
    match c.export_or_class_name.as_deref().filter(|s| !s.is_empty()) {
        Some(exp) => format!("export:{exp}"),
        None => format!("char:#{}", c.character_id.0),
    }
}

fn pair_component_snapshots(
    before: &[ComponentSnapshot],
    after: &[ComponentSnapshot],
) -> PairingOutcome {
    let mut b_matched = vec![false; before.len()];
    let mut a_matched = vec![false; after.len()];
    let mut matched_pairs: Vec<(usize, usize)> = Vec::new();

    // Pass 1: Primary semantic key `(parent_path, instance_name_or_depth, character_or_export)`
    let mut after_by_full: FxHashMap<FullSemanticKey, Vec<usize>> = FxHashMap::default();
    for (ai, ac) in after.iter().enumerate() {
        after_by_full
            .entry(build_full_semantic_key(ac))
            .or_default()
            .push(ai);
    }
    for (bi, bc) in before.iter().enumerate() {
        let key = build_full_semantic_key(bc);
        if let Some(candidates) = after_by_full.get(&key) {
            if let Some(&ai) = candidates.iter().find(|&&ai| !a_matched[ai]) {
                b_matched[bi] = true;
                a_matched[ai] = true;
                matched_pairs.push((bi, ai));
            }
        }
    }

    // Pass 2: Named instance that switched `CharacterId`/costume (`(parent_path, instance_name)`)
    for (bi, bc) in before.iter().enumerate() {
        if b_matched[bi] {
            continue;
        }
        let Some(b_name) = bc.instance_name.as_deref().filter(|s| !s.is_empty()) else {
            continue;
        };
        if let Some((ai, _)) = after.iter().enumerate().find(|&(ai, ac)| {
            !a_matched[ai]
                && ac.parent_path == bc.parent_path
                && ac.instance_name.as_deref() == Some(b_name)
                && ac.is_clip_mask == bc.is_clip_mask
        }) {
            b_matched[bi] = true;
            a_matched[ai] = true;
            matched_pairs.push((bi, ai));
        }
    }

    // Pass 3: Reordered unnamed siblings sharing `(parent_path, character_or_export)`
    // (picks geometrically closest sibling when multiple unnamed clones were reordered)
    for (bi, bc) in before.iter().enumerate() {
        if b_matched[bi] || bc.instance_name.as_deref().is_some_and(|s| !s.is_empty()) {
            continue;
        }
        let b_tok = char_or_export_token(bc);
        let best_ai = after
            .iter()
            .enumerate()
            .filter(|&(ai, ac)| {
                !a_matched[ai]
                    && ac.instance_name.as_deref().map_or(true, str::is_empty)
                    && ac.parent_path == bc.parent_path
                    && ac.is_clip_mask == bc.is_clip_mask
                    && char_or_export_token(ac) == b_tok
            })
            .min_by(|&(_, a1), &(_, a2)| {
                let d1 = rect_center_dist_sq(bc.bounds_world_px, a1.bounds_world_px);
                let d2 = rect_center_dist_sq(bc.bounds_world_px, a2.bounds_world_px);
                d1.total_cmp(&d2)
            })
            .map(|(ai, _)| ai);

        if let Some(ai) = best_ai {
            b_matched[bi] = true;
            a_matched[ai] = true;
            matched_pairs.push((bi, ai));
        }
    }

    // Pass 4: Unnamed instance at the exact same `(parent_path, depth)` that switched `CharacterId`/costume
    for (bi, bc) in before.iter().enumerate() {
        if b_matched[bi] {
            continue;
        }
        if let Some((ai, _)) = after.iter().enumerate().find(|&(ai, ac)| {
            !a_matched[ai]
                && ac.parent_path == bc.parent_path
                && ac.depth == bc.depth
                && ac.is_clip_mask == bc.is_clip_mask
        }) {
            b_matched[bi] = true;
            a_matched[ai] = true;
            matched_pairs.push((bi, ai));
        }
    }

    matched_pairs.sort_by_key(|&(_, ai)| after[ai].paint_order);

    let unmatched_before = (0..before.len()).filter(|&i| !b_matched[i]).collect();
    let unmatched_after = (0..after.len()).filter(|&i| !a_matched[i]).collect();

    PairingOutcome {
        matched_pairs,
        unmatched_before,
        unmatched_after,
    }
}

// ============================================================================
// Component-Level Structured Diff Classifiers
// ============================================================================

fn classify_geometry_change(
    before: &ComponentSnapshot,
    after: &ComponentSnapshot,
    opts: &VisualDiffOptions,
) -> Option<GeometryChange> {
    let eps = opts.epsilon_px.max(0.0);
    let rot_eps = opts.rotation_epsilon_deg.max(0.0);

    // Attribute geometry changes to the node whose own local matrix or intrinsic local bounds changed
    // (preventing passive internal leaf shapes of a moved parent sprite from spamming duplicate deltas).
    let local_changed = before.parent_path.is_empty()
        || before.local_matrix != after.local_matrix
        || rect_max_delta(before.bounds_local_px, after.bounds_local_px) > eps;
    if !local_changed {
        return None;
    }

    let dx_px = after.bounds_world_px.x - before.bounds_world_px.x;
    let dy_px = after.bounds_world_px.y - before.bounds_world_px.y;
    let dw_px = after.bounds_world_px.w - before.bounds_world_px.w;
    let dh_px = after.bounds_world_px.h - before.bounds_world_px.h;

    let (sx_b, sy_b, rot_b, skew_b) = decompose_matrix(&before.world_matrix);
    let (sx_a, sy_a, rot_a, skew_a) = decompose_matrix(&after.world_matrix);
    let delta_rotation_deg = wrap_angle_deg_180(rot_a - rot_b);
    let delta_skew_deg = wrap_angle_deg_180(skew_a - skew_b);

    let translated = dx_px.abs() > eps || dy_px.abs() > eps;
    let resized = dw_px.abs() > eps || dh_px.abs() > eps;
    let rotated_or_skewed =
        delta_rotation_deg.abs() > rot_eps || delta_skew_deg.abs() > rot_eps;

    if !translated && !resized && !rotated_or_skewed {
        return None;
    }

    Some(GeometryChange {
        component_id: after.component_id.clone(),
        parent_path: after.parent_path.clone(),
        instance_name: after.instance_name.clone().or_else(|| before.instance_name.clone()),
        character_id: after.character_id,
        bounds_before_px: before.bounds_world_px,
        bounds_after_px: after.bounds_world_px,
        dx_px,
        dy_px,
        dw_px,
        dh_px,
        scale_x_before: sx_b,
        scale_y_before: sy_b,
        scale_x_after: sx_a,
        scale_y_after: sy_a,
        rotation_deg_before: rot_b,
        rotation_deg_after: rot_a,
        delta_rotation_deg,
        skew_deg_before: skew_b,
        skew_deg_after: skew_a,
        delta_skew_deg,
        translated,
        resized,
        rotated_or_skewed,
    })
}

fn classify_appearance_change(
    before: &ComponentSnapshot,
    after: &ComponentSnapshot,
    has_text_change: bool,
    opts: &VisualDiffOptions,
) -> Option<AppearanceChange> {
    let character_changed = before.character_id != after.character_id;
    let is_text_symbol = matches!(
        after.symbol_kind,
        Some(SymbolKind::EditText | SymbolKind::StaticText)
    );
    let is_container_symbol = matches!(
        after.symbol_kind,
        Some(SymbolKind::Sprite | SymbolKind::Stage | SymbolKind::Button)
    );
    // Report intrinsic symbol content restyling (e.g. shape fill color or morph ratio change)
    // directly on leaf visual components without duplicating text/container edits.
    let symbol_content_changed = (!is_text_symbol || !has_text_change)
        && !is_container_symbol
        && (before.symbol_content_hash != after.symbol_content_hash
            || before.morph_ratio != after.morph_ratio);

    let local_cx_changed = if before.parent_path.is_empty() {
        before.world_color_transform != after.world_color_transform
    } else {
        before.local_color_transform != after.local_color_transform
    };
    let alpha_changed =
        local_cx_changed && (after.effective_alpha - before.effective_alpha).abs() > opts.alpha_epsilon;
    let color_transform_changed = local_cx_changed;

    let blend_mode_changed = before.blend_mode != after.blend_mode;
    let filters_changed = before.filters != after.filters;
    let clip_changed = before.clipped_by_depth != after.clipped_by_depth
        || before.clip_depth != after.clip_depth;

    if !character_changed
        && !symbol_content_changed
        && !alpha_changed
        && !color_transform_changed
        && !blend_mode_changed
        && !filters_changed
        && !clip_changed
    {
        return None;
    }

    let (added_filters, removed_filters) = if filters_changed {
        diff_filter_lists(&before.filters, &after.filters)
    } else {
        (Vec::new(), Vec::new())
    };

    Some(AppearanceChange {
        component_id: after.component_id.clone(),
        parent_path: after.parent_path.clone(),
        instance_name: after.instance_name.clone().or_else(|| before.instance_name.clone()),
        character_id_before: before.character_id,
        character_id_after: after.character_id,
        character_changed,
        symbol_content_changed,
        alpha_before: before.effective_alpha,
        alpha_after: after.effective_alpha,
        alpha_changed,
        color_transform_before: before.world_color_transform,
        color_transform_after: after.world_color_transform,
        color_transform_changed,
        blend_mode_before: before.blend_mode,
        blend_mode_after: after.blend_mode,
        blend_mode_changed,
        filters_before: before.filters.clone(),
        filters_after: after.filters.clone(),
        added_filters,
        removed_filters,
        filters_changed,
        clipped_by_depth_before: before.clipped_by_depth,
        clipped_by_depth_after: after.clipped_by_depth,
        clip_changed,
    })
}

fn classify_text_change(
    before: &ComponentSnapshot,
    after: &ComponentSnapshot,
) -> Option<TextChange> {
    let (Some(tb), Some(ta)) = (&before.text, &after.text) else {
        return None;
    };

    let text_changed = tb.text != ta.text;
    let font_name_changed = tb.font_name != ta.font_name;
    let font_size_changed = match (tb.font_size_px, ta.font_size_px) {
        (Some(sb), Some(sa)) => (sa - sb).abs() > 0.05,
        (None, None) => false,
        _ => true,
    };
    let color_changed = tb.text_color != ta.text_color;
    let overflow_changed = tb.overflows_box != ta.overflows_box;
    let newly_overflowing = !tb.overflows_box && ta.overflows_box;

    if !text_changed && !font_name_changed && !font_size_changed && !color_changed && !overflow_changed {
        return None;
    }

    Some(TextChange {
        component_id: after.component_id.clone(),
        parent_path: after.parent_path.clone(),
        instance_name: after.instance_name.clone().or_else(|| before.instance_name.clone()),
        character_id: after.character_id,
        is_dynamic: ta.is_dynamic,
        text_before: tb.text.clone(),
        text_after: ta.text.clone(),
        text_changed,
        font_name_before: tb.font_name.clone(),
        font_name_after: ta.font_name.clone(),
        font_size_px_before: tb.font_size_px,
        font_size_px_after: ta.font_size_px,
        font_size_changed,
        color_before: tb.text_color,
        color_after: ta.text_color,
        color_changed,
        lines_before: tb.lines,
        lines_after: ta.lines,
        overflows_before: tb.overflows_box,
        overflows_after: ta.overflows_box,
        overflow_changed,
        newly_overflowing,
    })
}

fn detect_occlusion_and_order_changes(
    before: &[ComponentSnapshot],
    after: &[ComponentSnapshot],
    matched_pairs: &[(usize, usize)],
    opts: &VisualDiffOptions,
) -> Vec<OcclusionAndOrderChange> {
    // Group visible (non-mask) paired components by their immediate parent container
    let mut by_parent: FxHashMap<&str, Vec<(usize, usize)>> = FxHashMap::default();
    for &(bi, ai) in matched_pairs {
        let bc = &before[bi];
        let ac = &after[ai];
        if bc.is_clip_mask || ac.is_clip_mask {
            continue;
        }
        if bc.parent_path == ac.parent_path {
            by_parent.entry(ac.parent_path.as_str()).or_default().push((bi, ai));
        }
    }

    let eps = opts.epsilon_px.max(0.0);
    let min_area = opts.min_overlap_area_px2.max(0.0);
    let mut changes = Vec::new();

    for siblings in by_parent.values_mut() {
        // Canonical order by `before` paint_order so `(A, B)` always has `A` drawn below `B` in `before`
        siblings.sort_by_key(|&(bi, _)| before[bi].paint_order);

        for i in 0..siblings.len() {
            for j in (i + 1)..siblings.len() {
                let (b_a_idx, a_a_idx) = siblings[i];
                let (b_b_idx, a_b_idx) = siblings[j];
                let a_before = &before[b_a_idx];
                let b_before = &before[b_b_idx];
                let a_after = &after[a_a_idx];
                let b_after = &after[a_b_idx];

                let inter_before = significant_intersection(
                    a_before.bounds_world_px,
                    b_before.bounds_world_px,
                    eps,
                    min_area,
                );
                let inter_after = significant_intersection(
                    a_after.bounds_world_px,
                    b_after.bounds_world_px,
                    eps,
                    min_area,
                );

                let a_below_b_before = a_before.paint_order < b_before.paint_order;
                let a_below_b_after = a_after.paint_order < b_after.paint_order;
                let order_flipped = a_below_b_before != a_below_b_after;

                let kind = match (inter_before.is_some(), inter_after.is_some(), order_flipped) {
                    (true, true, true) => OcclusionChangeKind::OcclusionFlipped,
                    (false, true, _) => OcclusionChangeKind::NewOverlapOcclusion,
                    (true, false, _) => OcclusionChangeKind::OverlapResolved,
                    (false, false, true) => OcclusionChangeKind::OrderFlippedDisjoint,
                    _ => continue,
                };

                let active_occlusion_changed = !matches!(kind, OcclusionChangeKind::OrderFlippedDisjoint);
                let (occluding_before, occluded_before) = if inter_before.is_some() {
                    if a_below_b_before {
                        (
                            Some(b_before.component_id.clone()),
                            Some(a_before.component_id.clone()),
                        )
                    } else {
                        (
                            Some(a_before.component_id.clone()),
                            Some(b_before.component_id.clone()),
                        )
                    }
                } else {
                    (None, None)
                };

                let (occluding_after, occluded_after) = if inter_after.is_some() {
                    if a_below_b_after {
                        (
                            Some(b_after.component_id.clone()),
                            Some(a_after.component_id.clone()),
                        )
                    } else {
                        (
                            Some(a_after.component_id.clone()),
                            Some(b_after.component_id.clone()),
                        )
                    }
                } else {
                    (None, None)
                };

                let overlap_area_after_px2 = inter_after.map_or(0.0, |r| r.w * r.h);

                changes.push(OcclusionAndOrderChange {
                    kind,
                    parent_path: a_after.parent_path.clone(),
                    component_a: a_after.component_id.clone(),
                    component_b: b_after.component_id.clone(),
                    depth_a_before: a_before.depth,
                    depth_a_after: a_after.depth,
                    depth_b_before: b_before.depth,
                    depth_b_after: b_after.depth,
                    paint_order_a_before: a_before.paint_order,
                    paint_order_a_after: a_after.paint_order,
                    paint_order_b_before: b_before.paint_order,
                    paint_order_b_after: b_after.paint_order,
                    order_flipped,
                    active_occlusion_changed,
                    occluding_component_before: occluding_before,
                    occluded_component_before: occluded_before,
                    occluding_component_after: occluding_after,
                    occluded_component_after: occluded_after,
                    overlap_bounds_before_px: inter_before,
                    overlap_bounds_after_px: inter_after,
                    overlap_area_after_px2,
                });
            }
        }
    }

    changes.sort_by(|x, y| {
        x.parent_path
            .cmp(&y.parent_path)
            .then_with(|| x.paint_order_a_after.cmp(&y.paint_order_a_after))
            .then_with(|| x.paint_order_b_after.cmp(&y.paint_order_b_after))
    });
    changes
}

// ============================================================================
// Pixel-Level Diff Metrics & Multimodal Diff Visualization PNG
// ============================================================================

struct PixelDiffMetrics {
    identical_pixels: bool,
    changed_pixel_count: usize,
    total_pixel_count: usize,
    changed_ratio: f64,
    max_channel_delta: u8,
    changed_bounds_world_px: Option<RectPx>,
    changed_bounds_image_px: Option<RectPx>,
}

#[inline]
fn premul_channel_delta(bp: [u8; 4], ap: [u8; 4]) -> u8 {
    let prem = |c: u8, a: u8| -> u8 { ((u16::from(c) * u16::from(a) + 127) / 255) as u8 };
    let dr = prem(bp[0], bp[3]).abs_diff(prem(ap[0], ap[3]));
    let dg = prem(bp[1], bp[3]).abs_diff(prem(ap[1], ap[3]));
    let db = prem(bp[2], bp[3]).abs_diff(prem(ap[2], ap[3]));
    let da = bp[3].abs_diff(ap[3]);
    dr.max(dg).max(db).max(da)
}

#[allow(clippy::too_many_arguments)]
fn compute_pixel_diff_metrics(
    before_rgba: &[u8],
    bw: u32,
    bh: u32,
    after_rgba: &[u8],
    aw: u32,
    ah: u32,
    threshold: u8,
    vp: &OverlayViewport,
) -> PixelDiffMetrics {
    let w = bw.max(aw);
    let h = bh.max(ah);
    let total_pixel_count = (w as usize) * (h as usize);

    let mut changed_pixel_count = 0usize;
    let mut max_channel_delta = 0u8;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    for y in 0..h {
        for x in 0..w {
            let bp = sample_rgba(before_rgba, bw, bh, x, y);
            let ap = sample_rgba(after_rgba, aw, ah, x, y);
            let delta = premul_channel_delta(bp, ap);
            if delta > max_channel_delta {
                max_channel_delta = delta;
            }
            if delta > threshold {
                changed_pixel_count += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }

    let identical_pixels = changed_pixel_count == 0 && bw == aw && bh == ah;
    let changed_ratio = if total_pixel_count == 0 {
        0.0
    } else {
        changed_pixel_count as f64 / total_pixel_count as f64
    };

    let (changed_bounds_image_px, changed_bounds_world_px) = if changed_pixel_count > 0 {
        let ix = min_x as f32;
        let iy = min_y as f32;
        let iw = (max_x - min_x + 1) as f32;
        let ih = (max_y - min_y + 1) as f32;
        let img_rect = RectPx::new(ix, iy, iw, ih);
        let inv_s = 1.0 / vp.scale.max(0.01);
        let world_rect = RectPx::new(
            vp.world_x_px + ix * inv_s,
            vp.world_y_px + iy * inv_s,
            iw * inv_s,
            ih * inv_s,
        );
        (Some(img_rect), Some(world_rect))
    } else {
        (None, None)
    };

    PixelDiffMetrics {
        identical_pixels,
        changed_pixel_count,
        total_pixel_count,
        changed_ratio,
        max_channel_delta,
        changed_bounds_world_px,
        changed_bounds_image_px,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_diff_overlay_png(
    w: u32,
    h: u32,
    before_rgba: &[u8],
    bw: u32,
    bh: u32,
    after_rgba: &[u8],
    aw: u32,
    ah: u32,
    threshold: u8,
    vp: &OverlayViewport,
    added: &[ComponentSnapshot],
    removed: &[ComponentSnapshot],
    geometry_changes: &[GeometryChange],
    text_changes: &[TextChange],
    occlusion_changes: &[OcclusionAndOrderChange],
    after_components: &[ComponentSnapshot],
) -> Result<Vec<u8>, RenderError> {
    let mut pixmap = Pixmap::new(w.max(1), h.max(1)).ok_or_else(|| RenderError::RenderFailed {
        target: "visual_diff".to_owned(),
        reason: format!("failed to allocate {w}x{h} diff Pixmap"),
    })?;

    // 1. Base layer: semi-transparent grayscale original scene + vivid color-coded changed pixels
    for y in 0..h {
        for x in 0..w {
            let bp = sample_rgba(before_rgba, bw, bh, x, y);
            let ap = sample_rgba(after_rgba, aw, ah, x, y);
            let delta = premul_channel_delta(bp, ap);

            let rgba = if delta <= threshold {
                if ap[3] == 0 {
                    (20, 24, 32, 36)
                } else {
                    let luma = ((77 * u32::from(ap[0])
                        + 150 * u32::from(ap[1])
                        + 29 * u32::from(ap[2])
                        + 128)
                        >> 8) as u8;
                    let muted_a = ((u16::from(ap[3]) * 115 + 127) / 255).max(40) as u8;
                    (luma, luma, luma, muted_a)
                }
            } else {
                let hi_a = (185 + ((u16::from(delta) * 70) / 255)) as u8;
                if ap[3] > bp[3].saturating_add(16) {
                    // Newly painted / opaque destination pixels -> Crimson-Magenta
                    (255, 42, 104, hi_a)
                } else if bp[3] > ap[3].saturating_add(16) {
                    // Vacated / erased ghost pixels -> Warm Amber-Orange
                    (255, 165, 24, hi_a)
                } else {
                    // In-place color / occlusion / glyph change -> Electric Rose-Red
                    (255, 28, 128, hi_a)
                }
            };
            blend_pixel(&mut pixmap, x as i32, y as i32, rgba);
        }
    }

    let mut occupied_pills: Vec<(i32, i32, i32, i32)> = Vec::new();

    // 2. Removed components (dashed orange-red wireframe) & Added components (lime wireframe)
    for rem in removed {
        draw_world_wireframe(
            &mut pixmap,
            vp,
            rem.bounds_world_px,
            (255, 110, 56, 210),
            true,
            Some(&format!("- {}", short_id(&rem.component_id))),
            &mut occupied_pills,
        );
    }
    for add in added {
        draw_world_wireframe(
            &mut pixmap,
            vp,
            add.bounds_world_px,
            (80, 255, 110, 235),
            false,
            Some(&format!("+ {}", short_id(&add.component_id))),
            &mut occupied_pills,
        );
    }

    // 3. Geometry-changed components (dashed Cyan `before` box -> solid bright Cyan `after` box)
    for geo in geometry_changes {
        draw_world_wireframe(
            &mut pixmap,
            vp,
            geo.bounds_before_px,
            (0, 195, 235, 145),
            true,
            None,
            &mut occupied_pills,
        );
        draw_world_wireframe(
            &mut pixmap,
            vp,
            geo.bounds_after_px,
            (0, 240, 255, 245),
            false,
            Some(&format!("GEO {}", short_id(&geo.component_id))),
            &mut occupied_pills,
        );
    }

    // 4. Text overflow callouts (bright Violet-Magenta frame)
    let after_by_id: FxHashMap<&str, &ComponentSnapshot> = after_components
        .iter()
        .map(|c| (c.component_id.as_str(), c))
        .collect();
    for txt in text_changes.iter().filter(|t| t.overflows_after) {
        if let Some(comp) = after_by_id.get(txt.component_id.as_str()) {
            draw_world_wireframe(
                &mut pixmap,
                vp,
                comp.bounds_world_px,
                (235, 64, 255, 245),
                false,
                Some(&format!("OVF {}", short_id(&txt.component_id))),
                &mut occupied_pills,
            );
        }
    }

    // 5. Occlusion & z-order conflict callouts (vivid Gold double wireframe around overlap region)
    for occ in occlusion_changes.iter().filter(|o| o.active_occlusion_changed) {
        if let Some(ov_rect) = occ.overlap_bounds_after_px.or(occ.overlap_bounds_before_px) {
            let tag = match occ.occluding_component_after.as_deref() {
                Some(top) => format!("OCCL {}", short_id(top)),
                None => "OCCL RESOLVED".to_owned(),
            };
            draw_world_wireframe(
                &mut pixmap,
                vp,
                ov_rect,
                (255, 220, 0, 250),
                false,
                Some(&tag),
                &mut occupied_pills,
            );
        }
    }

    let rgba = demultiply_pixmap(&pixmap);
    encode_rgba8_png(pixmap.width(), pixmap.height(), &rgba)
}

fn draw_world_wireframe(
    pixmap: &mut Pixmap,
    vp: &OverlayViewport,
    world_rect: RectPx,
    color: (u8, u8, u8, u8),
    dashed: bool,
    label: Option<&str>,
    occupied_pills: &mut Vec<(i32, i32, i32, i32)>,
) {
    let w = pixmap.width() as i32;
    let h = pixmap.height() as i32;
    let img = world_rect_to_image(world_rect, vp);
    let x0 = img.x.floor() as i32;
    let y0 = img.y.floor() as i32;
    let x1 = (img.x + img.w).ceil() as i32;
    let y1 = (img.y + img.h).ceil() as i32;
    if x1 <= x0 || y1 <= y0 || x1 <= 0 || x0 >= w || y1 <= 0 || y0 >= h {
        return;
    }

    if dashed {
        draw_dashed_rect_outline(pixmap, x0, y0, x1, y1, color);
    } else {
        draw_rect_outline(pixmap, x0 - 1, y0 - 1, x1 + 1, y1 + 1, (0, 0, 0, 185));
        draw_rect_outline(pixmap, x0, y0, x1, y1, color);
    }

    if let Some(text) = label {
        let clean = truncate_ascii(text, 22);
        let tw = measure_text_5x7(&clean);
        let pill_w = tw + 6;
        let pill_h = 11;
        let mut px = x0.clamp(1, (w - pill_w - 1).max(1));
        let mut py = (y0 - pill_h - 1).max(1).min((h - pill_h - 1).max(1));

        for _ in 0..8 {
            let collides = occupied_pills
                .iter()
                .any(|&(ox0, oy0, ox1, oy1)| px < ox1 && px + pill_w > ox0 && py < oy1 && py + pill_h > oy0);
            if !collides {
                break;
            }
            if py + pill_h + 12 < h {
                py += pill_h + 2;
            } else {
                break;
            }
        }
        px = px.clamp(1, (w - pill_w - 1).max(1));
        py = py.clamp(1, (h - pill_h - 1).max(1));
        occupied_pills.push((px, py, px + pill_w, py + pill_h));

        fill_rect_blend(pixmap, px, py, px + pill_w, py + pill_h, (12, 14, 20, 220));
        draw_rect_outline(pixmap, px, py, px + pill_w, py + pill_h, color);
        draw_text_5x7(pixmap, px + 3, py + 2, &clean, (255, 255, 255, 255));
    }
}

fn draw_dashed_rect_outline(
    pixmap: &mut Pixmap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    rgba: (u8, u8, u8, u8),
) {
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let rx1 = x1 - 1;
    let ry1 = y1 - 1;
    for (step, x) in (x0..=rx1).enumerate() {
        if (step / 3) % 2 == 0 {
            blend_pixel(pixmap, x, y0, rgba);
            blend_pixel(pixmap, x, ry1, rgba);
        }
    }
    for (step, y) in ((y0 + 1)..ry1).enumerate() {
        if (step / 3) % 2 == 0 {
            blend_pixel(pixmap, x0, y, rgba);
            blend_pixel(pixmap, rx1, y, rgba);
        }
    }
}

// ============================================================================
// Pure Geometry, Filter & Token Helpers
// ============================================================================

#[inline]
fn sample_rgba(rgba: &[u8], w: u32, h: u32, x: u32, y: u32) -> [u8; 4] {
    if x >= w || y >= h {
        return [0, 0, 0, 0];
    }
    let o = ((y as usize) * (w as usize) + (x as usize)) * 4;
    if o + 3 < rgba.len() {
        [rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]
    } else {
        [0, 0, 0, 0]
    }
}

fn short_id(component_id: &str) -> &str {
    component_id.rsplit('/').next().unwrap_or(component_id)
}

fn lookup_export_or_class(movie: &MovieSnapshot, char_id: CharacterId) -> Option<String> {
    if let Some(cls) = movie.as3_symbol_bindings.get(&char_id) {
        if !cls.is_empty() {
            return Some(cls.clone());
        }
    }
    if let Some(exports) = movie.as2_exports.get(&char_id) {
        if let Some(first) = exports.first() {
            if !first.is_empty() {
                return Some(first.clone());
            }
        }
    }
    if let Some((_, exp)) = movie.imports.get(&char_id) {
        if !exp.is_empty() {
            return Some(exp.clone());
        }
    }
    None
}

fn base_segment_token(
    instance_name: Option<&str>,
    export_or_class: Option<&str>,
    char_id: CharacterId,
) -> String {
    if let Some(name) = instance_name.map(str::trim).filter(|s| !s.is_empty()) {
        return name.to_owned();
    }
    if let Some(exp) = export_or_class.map(str::trim).filter(|s| !s.is_empty()) {
        return format!("export:{exp}");
    }
    format!("char:#{}", char_id.0)
}

fn join_component_path(parent_path: &str, seg: &str) -> String {
    if parent_path.is_empty() {
        seg.to_owned()
    } else {
        format!("{parent_path}/{seg}")
    }
}

fn skia_ts_to_matrix2d(ts: Transform) -> Matrix2D {
    Matrix2D {
        a: Fixed16::from_f64_clamped(f64::from(ts.sx)),
        b: Fixed16::from_f64_clamped(f64::from(ts.ky)),
        c: Fixed16::from_f64_clamped(f64::from(ts.kx)),
        d: Fixed16::from_f64_clamped(f64::from(ts.sy)),
        tx: Twips::from_px_f32(ts.tx),
        ty: Twips::from_px_f32(ts.ty),
    }
}

/// Decomposes a 2D affine [`Matrix2D`] into `(scale_x, scale_y, rotation_deg, skew_deg)`.
fn decompose_matrix(m: &Matrix2D) -> (f32, f32, f32, f32) {
    let a = m.a.to_f64();
    let b = m.b.to_f64();
    let c = m.c.to_f64();
    let d = m.d.to_f64();

    let sx = a.hypot(b) as f32;
    let det = a * d - b * c;
    let sy_mag = c.hypot(d) as f32;
    let sy = if det < 0.0 { -sy_mag } else { sy_mag };

    let rot_x_deg = if sx > 1e-6 {
        b.atan2(a).to_degrees() as f32
    } else {
        0.0
    };
    let skew_deg = if sx > 1e-6 && sy_mag > 1e-6 {
        // Orthogonal +Y basis vector after pure rotation (+ reflection sign) is `(-sin, cos) * sign(det)`
        let sign = if det < 0.0 { -1.0 } else { 1.0 };
        let y_angle = (d * sign).atan2(c * sign).to_degrees() as f32;
        wrap_angle_deg_180(y_angle - (rot_x_deg + 90.0))
    } else {
        0.0
    };

    (sx, sy, rot_x_deg, skew_deg)
}

#[inline]
fn wrap_angle_deg_180(mut deg: f32) -> f32 {
    while deg > 180.0 {
        deg -= 360.0;
    }
    while deg <= -180.0 {
        deg += 360.0;
    }
    deg
}

#[inline]
fn rect_max_delta(a: RectPx, b: RectPx) -> f32 {
    (a.x - b.x)
        .abs()
        .max((a.y - b.y).abs())
        .max((a.w - b.w).abs())
        .max((a.h - b.h).abs())
}

#[inline]
fn rect_center_dist_sq(a: RectPx, b: RectPx) -> f32 {
    let ax = a.x + a.w * 0.5;
    let ay = a.y + a.h * 0.5;
    let bx = b.x + b.w * 0.5;
    let by = b.y + b.h * 0.5;
    let dx = ax - bx;
    let dy = ay - by;
    dx * dx + dy * dy
}

#[inline]
fn significant_intersection(a: RectPx, b: RectPx, eps: f32, min_area: f32) -> Option<RectPx> {
    let inter = intersect_rect_px(a, b)?;
    if inter.w > eps && inter.h > eps && (inter.w * inter.h) >= min_area {
        Some(inter)
    } else {
        None
    }
}

fn diff_filter_lists(
    before: &[FilterSummary],
    after: &[FilterSummary],
) -> (Vec<FilterSummary>, Vec<FilterSummary>) {
    let mut used_before = vec![false; before.len()];
    let mut added = Vec::new();
    for af in after {
        if let Some((bi, _)) = before
            .iter()
            .enumerate()
            .find(|&(bi, bf)| !used_before[bi] && bf == af)
        {
            used_before[bi] = true;
        } else {
            added.push(af.clone());
        }
    }
    let removed = before
        .iter()
        .enumerate()
        .filter_map(|(bi, bf)| (!used_before[bi]).then(|| bf.clone()))
        .collect();
    (added, removed)
}

fn summarize_filter(spec: &FilterSpec) -> FilterSummary {
    let (kind, summary) = match spec {
        FilterSpec::DropShadow {
            color,
            blur_x,
            blur_y,
            angle,
            distance,
            strength,
            ..
        } => (
            "drop_shadow",
            format!(
                "drop_shadow({}, blur={:.1}x{:.1}, dist={:.1}, angle={:.2}, strength={:.2})",
                RgbaHex(*color).to_hex_rgba8(),
                blur_x.to_f32(),
                blur_y.to_f32(),
                distance.to_f32(),
                angle.to_f32(),
                strength.to_f32()
            ),
        ),
        FilterSpec::Blur {
            blur_x,
            blur_y,
            flags,
        } => (
            "blur",
            format!(
                "blur({:.1}x{:.1}, flags=0x{flags:02X})",
                blur_x.to_f32(),
                blur_y.to_f32()
            ),
        ),
        FilterSpec::Glow {
            color,
            blur_x,
            blur_y,
            strength,
            ..
        } => (
            "glow",
            format!(
                "glow({}, blur={:.1}x{:.1}, strength={:.2})",
                RgbaHex(*color).to_hex_rgba8(),
                blur_x.to_f32(),
                blur_y.to_f32(),
                strength.to_f32()
            ),
        ),
        FilterSpec::Bevel {
            shadow_color,
            highlight_color,
            blur_x,
            blur_y,
            distance,
            ..
        } => (
            "bevel",
            format!(
                "bevel(shadow={}, hi={}, blur={:.1}x{:.1}, dist={:.1})",
                RgbaHex(*shadow_color).to_hex_rgba8(),
                RgbaHex(*highlight_color).to_hex_rgba8(),
                blur_x.to_f32(),
                blur_y.to_f32(),
                distance.to_f32()
            ),
        ),
        FilterSpec::GradientGlow {
            colors,
            blur_x,
            blur_y,
            distance,
            ..
        } => (
            "gradient_glow",
            format!(
                "gradient_glow(stops={}, blur={:.1}x{:.1}, dist={:.1})",
                colors.len(),
                blur_x.to_f32(),
                blur_y.to_f32(),
                distance.to_f32()
            ),
        ),
        FilterSpec::Convolution {
            matrix_x, matrix_y, ..
        } => ("convolution", format!("convolution({matrix_x}x{matrix_y})")),
        FilterSpec::ColorMatrix { .. } => ("color_matrix", "color_matrix(4x5)".to_owned()),
        FilterSpec::GradientBevel {
            colors,
            blur_x,
            blur_y,
            distance,
            ..
        } => (
            "gradient_bevel",
            format!(
                "gradient_bevel(stops={}, blur={:.1}x{:.1}, dist={:.1})",
                colors.len(),
                blur_x.to_f32(),
                blur_y.to_f32(),
                distance.to_f32()
            ),
        ),
    };

    FilterSummary {
        kind: kind.to_owned(),
        summary,
        spec: spec.clone(),
    }
}
