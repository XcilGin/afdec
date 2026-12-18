//! Request, target, overlay, child-box, and measurement schemas for `afdec-render`
//! (`docs/spec/04` §3.1 & `docs/spec/05` §4.5 #23–#24).

use afdec_core::{CharacterId, RectPx, RgbaHex, SymbolUri};
use afdec_graph::SymbolKind;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Maximum rendered PNG dimension in pixels along either axis (`docs/spec/05` §5 `-32050`).
pub const MAX_RENDER_DIMENSION: u32 = 4096;

/// Interactive `DefineButton` / `DefineButton2` state to render.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ButtonStateKind {
    #[default]
    Up,
    Over,
    Down,
    Hit,
}

impl ButtonStateKind {
    /// Corresponding SWF `ButtonRecord` state bit mask (`0x01 | 0x02 | 0x04 | 0x08`).
    #[inline]
    pub const fn swf_flag_bit(self) -> u8 {
        match self {
            Self::Up => 0x01,
            Self::Over => 0x02,
            Self::Down => 0x04,
            Self::Hit => 0x08,
        }
    }
}

/// Target entity for [`RenderRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RenderTarget {
    Stage { movie: String, frame: u16 },
    Symbol { uri: SymbolUri, frame: u16 },
    ButtonState { uri: SymbolUri, state: ButtonStateKind },
}

/// Multimodal AI visual annotation overlay options (`docs/spec/04` §3.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DebugOverlayOptions {
    /// Draw high-contrast alternating bounding boxes around visible child instances.
    #[serde(default = "default_true")]
    pub show_bounds: bool,
    /// Draw compact coordinate & ID pill labels (`instanceName (#id) [x, y, wxh]`).
    #[serde(default = "default_true")]
    pub show_labels: bool,
    /// Draw high-contrast registration point `(0, 0)` crosshair.
    #[serde(default = "default_true")]
    pub show_origin_crosshair: bool,
    /// Optional pixel grid and coordinate ruler spacing in logical pixels.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub grid_step_px: Option<u32>,
}

const fn default_true() -> bool {
    true
}

impl Default for DebugOverlayOptions {
    fn default() -> Self {
        Self {
            show_bounds: true,
            show_labels: true,
            show_origin_crosshair: true,
            grid_step_px: None,
        }
    }
}

/// Deterministic headless render request (`visual.render`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RenderRequest {
    pub target: RenderTarget,
    /// Output scale factor (`0.05..=16.0`, default `1.0`).
    #[serde(default = "default_scale")]
    pub scale: f32,
    /// Optional explicit world crop region in pixels (`None` auto-fits target bounds + `padding_px`).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub region_px: Option<RectPx>,
    /// Extra margin around auto-fitted bounds in logical pixels (default `4.0`).
    #[serde(default = "default_padding")]
    pub padding_px: f32,
    /// Optional solid background color (`None` produces transparent RGBA8 PNG).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub background: Option<RgbaHex>,
    /// Optional child selector path (`"btnBuy"`, `"#87"`, `"panel/btnBuy"`, `"depth:3"`) to render in isolation.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub isolate_child_path: Option<String>,
    /// Optional AI multimodal debug overlay layer.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub debug_overlay: Option<DebugOverlayOptions>,
}

const fn default_scale() -> f32 {
    1.0
}

const fn default_padding() -> f32 {
    4.0
}

impl RenderRequest {
    /// Creates a default `1.0x` render request for `target`.
    pub fn new(target: RenderTarget) -> Self {
        Self {
            target,
            scale: 1.0,
            region_px: None,
            padding_px: 4.0,
            background: None,
            isolate_child_path: None,
            debug_overlay: None,
        }
    }
}

/// Structured coordinate metadata for a visible child instance inside a rendered frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChildBoxInfo {
    pub depth: u16,
    pub character_id: CharacterId,
    pub uri: SymbolUri,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<SymbolKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_name: Option<String>,
    /// Bounding box in target world logical pixels.
    pub bounds_world_px: RectPx,
    /// Bounding box in output PNG image pixel coordinates.
    pub bounds_image_px: RectPx,
    /// If masked by a `clip_depth` layer, records the clip mask's ending depth.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clipped_by_depth: Option<u16>,
}

/// Complete output of headless rendering (RGBA8 PNG bytes + raw RGBA8 pixels + structured boxes).
#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub width_px: u32,
    pub height_px: u32,
    pub world_bounds_px: RectPx,
    pub child_boxes: Vec<ChildBoxInfo>,
    /// Straight (unpremultiplied) RGBA8 pixel buffer (`width_px * height_px * 4`).
    pub rgba_pixels: Vec<u8>,
    /// Standard RGBA8 PNG file bytes.
    pub png_bytes: Vec<u8>,
    pub render_ms: f64,
}

/// Request for `visual.measure_bounds` (`docs/spec/05` §4.5 #24).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MeasureBoundsRequest {
    pub uri: SymbolUri,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub frame: Option<u16>,
    /// Optional replacement text for testing dynamic `DefineEditText` layout & overflow.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub override_text: Option<String>,
}

/// Output of `visual.measure_bounds` with text line count and overflow diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasureBoundsOutput {
    pub bounds_px: RectPx,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_lines: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_measured_width_px: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_measured_height_px: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_overflows_box: Option<bool>,
    pub child_boxes: Vec<ChildBoxInfo>,
}

/// Configurable LRU capacity and memory budget for [`crate::HeadlessRenderer`] caches (`P0-2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RenderCacheBudget {
    /// Maximum number of compiled glyph outline paths retained across glyph caches.
    pub max_glyph_entries: usize,
    /// Maximum total bytes of loaded host `.ttf` / `.ttc` outline buffers retained in memory.
    pub max_outline_bytes: usize,
}

impl RenderCacheBudget {
    /// Default glyph cache limit (`4,096` distinct glyph outlines).
    pub const DEFAULT_MAX_GLYPH_ENTRIES: usize = 4096;
    /// Default host font outline buffer budget (`128 MiB`).
    pub const DEFAULT_MAX_OUTLINE_BYTES: usize = 128 * 1024 * 1024;

    /// Constructs a new [`RenderCacheBudget`].
    #[inline]
    pub const fn new(max_glyph_entries: usize, max_outline_bytes: usize) -> Self {
        Self {
            max_glyph_entries,
            max_outline_bytes,
        }
    }
}

impl Default for RenderCacheBudget {
    fn default() -> Self {
        Self {
            max_glyph_entries: Self::DEFAULT_MAX_GLYPH_ENTRIES,
            max_outline_bytes: Self::DEFAULT_MAX_OUTLINE_BYTES,
        }
    }
}

/// Exact resident memory accounting across [`crate::HeadlessRenderer`] font, glyph, bitmap, and
/// shape caches (`P0-2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct RenderMemoryStats {
    /// Resident lightweight SFNT metric/cmap tables (`head`, `hhea`, `maxp`, `OS/2`, `name`, `cmap`, `hmtx`).
    pub font_metrics_table_bytes: usize,
    /// Resident full `.ttf` / `.ttc` outline file buffers currently loaded in memory (deduplicated per file).
    pub loaded_font_outline_bytes: usize,
    /// Count of distinct host font files whose full outline bytes are currently resident.
    pub loaded_font_file_count: usize,
    /// Number of compiled glyph outline entries currently cached.
    pub glyph_cache_entries: usize,
    /// Total heap bytes consumed by cached glyph outlines and character metric lookup entries.
    pub glyph_cache_bytes: usize,
    /// Total resident cache bytes owned by the renderer (fonts, outlines, glyphs, bitmaps, and compiled shapes).
    pub total_bytes: usize,
}
