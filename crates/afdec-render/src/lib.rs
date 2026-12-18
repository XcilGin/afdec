//! Layer 3: Deterministic Headless CPU Visual Rasterizer (`tiny-skia`) and Multimodal AI
//! `debug_overlay` Engine (`docs/spec/04` §3).
//!
//! Design axioms: `#![forbid(unsafe_code)]`, 100% synchronous `Send + Sync`, zero GPU/window
//! dependencies, zero global mutable static state.

#![forbid(unsafe_code)]

pub mod art_style;
pub mod bitmap;
pub mod diff;
pub mod error;
pub mod filter;
pub mod font;
pub mod overlay;
pub mod pipeline;
pub mod sheet;
pub mod types;

pub use art_style::{measure_movie_art_style, measure_workspace_art_style};
pub use bitmap::{decode_jpeg_or_image, decode_lossless, decode_movie_bitmap, BitmapCache};
pub use diff::{
    AppearanceChange, ComponentSnapshot, ComponentTextSnapshot, FilterSummary, GeometryChange,
    OcclusionAndOrderChange, OcclusionChangeKind, StructuredVisualDiffReport, TextChange,
    VisualDiffOptions, VisualDiffRequest,
};
pub use error::RenderError;
pub use filter::{
    apply_color_transform_pixmap, apply_swf_filters, composite_pixmap, concat_color_transform,
    estimate_filter_margin_px,
};
pub use font::{
    measure_edit_text, EmbeddedFontCache, SystemFontRegistry, SystemGlyphCache, TextMeasureResult,
};
pub use overlay::{draw_debug_overlay, OverlayViewport};
pub use pipeline::{demultiply_pixmap, encode_rgba8_png, HeadlessRenderer};
pub use sheet::{
    parse_frame_selection, postprocess_single_render_png, render_sprite_sheet, SpriteSheetOutput,
    DEFAULT_SHEET_MAX_SIDE_PX, MAX_SHEET_FRAMES,
};
pub use types::{
    ButtonStateKind, ChildBoxInfo, DebugOverlayOptions, MeasureBoundsOutput, MeasureBoundsRequest,
    RenderCacheBudget, RenderMemoryStats, RenderOutput, RenderRequest, RenderTarget,
    MAX_RENDER_DIMENSION,
};

use afdec_graph::WorkspaceGraph;

/// One-shot convenience wrapper for headless rendering (`visual.render`).
///
/// For batch rendering multiple symbols/frames, prefer constructing a reusable [`HeadlessRenderer`]
/// so host fonts, decoded bitmaps, and compiled vector paths remain cached across calls.
pub fn render_workspace(
    ws: &WorkspaceGraph,
    req: &RenderRequest,
) -> Result<RenderOutput, RenderError> {
    let mut renderer = HeadlessRenderer::new();
    renderer.render(ws, req)
}

/// One-shot convenience wrapper for measuring tight bounds & text overflow (`visual.measure_bounds`).
pub fn measure_workspace_bounds(
    ws: &WorkspaceGraph,
    req: &MeasureBoundsRequest,
) -> Result<MeasureBoundsOutput, RenderError> {
    let mut renderer = HeadlessRenderer::new();
    renderer.measure_bounds(ws, req)
}

/// One-shot convenience wrapper for structured component-level & pixel-level visual comparison (`P1-3`).
pub fn diff_workspace_renders(
    before_graph: &WorkspaceGraph,
    before_req: &RenderRequest,
    after_graph: &WorkspaceGraph,
    after_req: &RenderRequest,
    opts: &VisualDiffOptions,
) -> Result<StructuredVisualDiffReport, RenderError> {
    let mut renderer = HeadlessRenderer::new();
    renderer.diff_renders(before_graph, before_req, after_graph, after_req, opts)
}

// Compile-time verification that `HeadlessRenderer` is strictly `Send + Sync`.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<HeadlessRenderer>();
};
