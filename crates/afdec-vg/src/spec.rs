//! `Afdec-VG` Declarative Vector / Morph / EditText / SimpleButton / Filter / BlendMode DSL AST
//! (`docs/spec/04-declarative-visual-dsl-and-renderer.md` §2).

use crate::error::VgError;
use crate::swf_shape::{SwfInterpolationMode, SwfLineCap, SwfLineJoin, SwfSpreadMode};
use afdec_core::{
    CharacterId, ColorTransform, Fixed16, Fixed8, Matrix2D, Matrix2DFloat, RectPx, Rgba, RgbaHex,
};
use afdec_swf::tag::{BlendMode, SwfFilter};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use std::fmt::Write as _;

/// Top-level `Afdec-VG` declarative visual asset specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VisualAssetSpec {
    Shape(VgShapeSpec),
    MorphShape(VgMorphShapeSpec),
    EditText(VgEditTextSpec),
    SimpleButton(VgButtonSpec),
}

/// Coordinate unit used in `VgShapeSpec` / `VgMorphShapeSpec` (default `Px`, `1.0 px = 20 twips`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CoordUnit {
    #[default]
    Px,
    Twips,
}

impl CoordUnit {
    /// Multiplier converting a value in `self` to SWF integer twips (`20.0` for `Px`, `1.0` for `Twips`).
    #[inline]
    pub const fn to_twips_scale(self) -> f64 {
        match self {
            Self::Px => 20.0,
            Self::Twips => 1.0,
        }
    }
}

/// Declarative vector shape specification mapping cleanly to/from `DefineShape1..4` & `DefineScalingGrid`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VgShapeSpec {
    #[serde(default)]
    pub coordinate_unit: CoordUnit,
    /// Optional 9-slice scaling grid (`DefineScalingGrid`, Tag 78) in pixels.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub scaling_grid: Option<RectPx>,
    /// `DefineShape4` flag: whether shape contains non-scaling strokes.
    #[serde(default)]
    pub uses_non_scaling_strokes: bool,
    /// `DefineShape4` flag: non-zero winding rule (`false` = standard SWF Even-Odd).
    #[serde(default)]
    pub uses_fill_winding: bool,
    pub layers: Vec<VgLayer>,
}

impl Default for VgShapeSpec {
    fn default() -> Self {
        Self {
            coordinate_unit: CoordUnit::Px,
            scaling_grid: None,
            uses_non_scaling_strokes: false,
            uses_fill_winding: false,
            layers: Vec::new(),
        }
    }
}

/// A painter's-order vector layer pairing optional fill and/or stroke with one or more primitives.
///
/// Wire JSON deserialization also accepts optional hierarchical `children: Vec<VgLayer>`,
/// `transform: Matrix2DFloat`, and `opacity: f32` directly on a layer object, lowering them
/// seamlessly into `VgPrimitive::Group` while keeping the 3-field Rust struct literal intact.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct VgLayer {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub fill: Option<VgFill>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub stroke: Option<VgStroke>,
    pub primitives: Vec<VgPrimitive>,
}

impl<'de> Deserialize<'de> for VgLayer {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct VgLayerWire {
            #[serde(default)]
            fill: Option<VgFill>,
            #[serde(default)]
            stroke: Option<VgStroke>,
            #[serde(default)]
            primitives: Vec<VgPrimitive>,
            #[serde(default)]
            transform: Option<Matrix2DFloat>,
            #[serde(default)]
            opacity: Option<f32>,
            #[serde(default)]
            children: Vec<VgLayer>,
        }
        let wire = VgLayerWire::deserialize(deserializer)?;
        if wire.transform.is_some() || wire.opacity.is_some() || !wire.children.is_empty() {
            let mut inner_layers = Vec::new();
            if !wire.primitives.is_empty() || wire.fill.is_some() || wire.stroke.is_some() {
                inner_layers.push(VgLayer {
                    fill: wire.fill,
                    stroke: wire.stroke,
                    primitives: wire.primitives,
                });
            }
            inner_layers.extend(wire.children);
            Ok(VgLayer {
                fill: None,
                stroke: None,
                primitives: vec![VgPrimitive::Group {
                    transform: wire.transform,
                    opacity: wire.opacity,
                    layers: inner_layers,
                }],
            })
        } else {
            Ok(VgLayer {
                fill: wire.fill,
                stroke: wire.stroke,
                primitives: wire.primitives,
            })
        }
    }
}

/// Declarative geometric primitive (`Rect`, `RoundedRect`, `Circle`, `Ellipse`, `Line`,
/// `Polyline`, `Polygon`, `Star`, `RegularPolygon`, `Arc`, `Path`, or nested `Group`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VgPrimitive {
    Rect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        #[serde(default)]
        rx: f32,
        #[serde(default)]
        ry: f32,
    },
    /// Rectangle with independent 4-corner radii `[top_left, top_right, bottom_right, bottom_left]`.
    RoundedRect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radii: [f32; 4],
    },
    Circle {
        cx: f32,
        cy: f32,
        r: f32,
    },
    Ellipse {
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
    },
    Line {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
    },
    Polyline {
        points: Vec<[f32; 2]>,
    },
    Polygon {
        points: Vec<[f32; 2]>,
    },
    Star {
        cx: f32,
        cy: f32,
        points: u32,
        outer_r: f32,
        inner_r: f32,
        #[serde(default)]
        rotation_deg: f32,
    },
    RegularPolygon {
        cx: f32,
        cy: f32,
        sides: u32,
        r: f32,
        #[serde(default)]
        rotation_deg: f32,
    },
    Arc {
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        start_deg: f32,
        sweep_deg: f32,
        #[serde(default)]
        pie: bool,
    },
    /// Full SVG Path command string (`M/m, L/l, H/h, V/v, Q/q, T/t, C/c, S/s, A/a, Z/z`).
    Path {
        d: String,
    },
    /// Hierarchical transformed/translucent sub-layer group.
    Group {
        #[serde(skip_serializing_if = "Option::is_none", default)]
        transform: Option<Matrix2DFloat>,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        opacity: Option<f32>,
        layers: Vec<VgLayer>,
    },
}

/// Multiplies `fill` alpha by `opacity` (`0.0..=1.0`), covering both `Solid` colors and all
/// `GradientStop`s on `LinearGradient`, `RadialGradient`, and `FocalGradient`.
pub fn multiply_fill_opacity(fill: &mut VgFill, opacity: f32) {
    let op = opacity.clamp(0.0, 1.0);
    if (op - 1.0).abs() <= 1e-6 {
        return;
    }
    match fill {
        VgFill::Solid { color } => {
            color.0.a = (f32::from(color.0.a) * op).round().clamp(0.0, 255.0) as u8;
        }
        VgFill::LinearGradient { stops, .. }
        | VgFill::RadialGradient { stops, .. }
        | VgFill::FocalGradient { stops, .. } => {
            for st in stops {
                st.color.0.a = (f32::from(st.color.0.a) * op).round().clamp(0.0, 255.0) as u8;
            }
        }
        VgFill::Bitmap { .. } => {}
    }
}

/// Applies a 2D affine matrix `tr` (whose `tx_px`/`ty_px` are in `unit` coordinates!) to a `VgFill` matrix.
pub fn transform_vg_fill_matrix(fill: &mut VgFill, tr: Matrix2DFloat, unit: CoordUnit) {
    let unit_to_px = if unit == CoordUnit::Twips { 1.0 / 20.0 } else { 1.0 };
    let tr_px = Matrix2DFloat {
        a: tr.a,
        b: tr.b,
        c: tr.c,
        d: tr.d,
        tx_px: tr.tx_px * unit_to_px,
        ty_px: tr.ty_px * unit_to_px,
    };
    let compose = |m: &mut Matrix2D| {
        let mf = m.to_float64();
        let out = Matrix2DFloat {
            a: tr_px.a * mf.a + tr_px.c * mf.b,
            b: tr_px.b * mf.a + tr_px.d * mf.b,
            c: tr_px.a * mf.c + tr_px.c * mf.d,
            d: tr_px.b * mf.c + tr_px.d * mf.d,
            tx_px: tr_px.a * mf.tx_px + tr_px.c * mf.ty_px + tr_px.tx_px,
            ty_px: tr_px.b * mf.tx_px + tr_px.d * mf.ty_px + tr_px.ty_px,
        };
        if let Some(conv) = Matrix2D::from_float64_lossless(out) {
            *m = conv;
        }
    };
    match fill {
        VgFill::LinearGradient { matrix, .. }
        | VgFill::RadialGradient { matrix, .. }
        | VgFill::FocalGradient { matrix, .. }
        | VgFill::Bitmap { matrix, .. } => compose(matrix),
        VgFill::Solid { .. } => {}
    }
}

fn is_identity_m_float(m: Matrix2DFloat) -> bool {
    (m.a - 1.0).abs() < 1e-9
        && m.b.abs() < 1e-9
        && m.c.abs() < 1e-9
        && (m.d - 1.0).abs() < 1e-9
        && m.tx_px.abs() < 1e-9
        && m.ty_px.abs() < 1e-9
}

fn concat_m_float(p: Matrix2DFloat, l: Matrix2DFloat) -> Matrix2DFloat {
    Matrix2DFloat {
        a: p.a * l.a + p.c * l.b,
        b: p.b * l.a + p.d * l.b,
        c: p.a * l.c + p.c * l.d,
        d: p.b * l.c + p.d * l.d,
        tx_px: p.a * l.tx_px + p.c * l.ty_px + p.tx_px,
        ty_px: p.b * l.tx_px + p.d * l.ty_px + p.ty_px,
    }
}

fn transform_leaf_primitive(
    prim: &VgPrimitive,
    tr: Matrix2DFloat,
    unit: CoordUnit,
    tol_twips: f64,
) -> Result<VgPrimitive, VgError> {
    if is_identity_m_float(tr) {
        return Ok(prim.clone());
    }
    let scale = unit.to_twips_scale();
    let contours = crate::approx::primitive_to_quad_contours(prim, unit, tol_twips)?;
    let mut d = String::new();
    for c in contours {
        if c.segments.is_empty() {
            continue;
        }
        if !d.is_empty() {
            d.push(' ');
        }
        let s0 = c.segments[0].start();
        let u0x = s0.x / scale;
        let u0y = s0.y / scale;
        let mx = tr.a * u0x + tr.c * u0y + tr.tx_px;
        let my = tr.b * u0x + tr.d * u0y + tr.ty_px;
        let _ = write!(d, "M{mx:.6} {my:.6}");
        for seg in &c.segments {
            match *seg {
                crate::approx::QuadSegmentF64::Line { p1, .. } => {
                    let ux = p1.x / scale;
                    let uy = p1.y / scale;
                    let nx = tr.a * ux + tr.c * uy + tr.tx_px;
                    let ny = tr.b * ux + tr.d * uy + tr.ty_px;
                    let _ = write!(d, " L{nx:.6} {ny:.6}");
                }
                crate::approx::QuadSegmentF64::Quad { ctrl, p1, .. } => {
                    let cux = ctrl.x / scale;
                    let cuy = ctrl.y / scale;
                    let cx = tr.a * cux + tr.c * cuy + tr.tx_px;
                    let cy = tr.b * cux + tr.d * cuy + tr.ty_px;
                    let ux = p1.x / scale;
                    let uy = p1.y / scale;
                    let nx = tr.a * ux + tr.c * uy + tr.tx_px;
                    let ny = tr.b * ux + tr.d * uy + tr.ty_px;
                    let _ = write!(d, " Q{cx:.6} {cy:.6} {nx:.6} {ny:.6}");
                }
            }
        }
        if c.closed {
            d.push_str(" Z");
        }
    }
    Ok(VgPrimitive::Path { d })
}

/// Recursively flattens hierarchical `VgPrimitive::Group` nodes into painter's-order leaf
/// [`VgLayer`]s, composing affine transforms onto geometry, gradient/bitmap matrices, and
/// scaling stroke widths, and multiplying group opacity across fills and strokes.
pub fn flatten_vg_layers(
    layers: &[VgLayer],
    unit: CoordUnit,
    tol_twips: f64,
) -> Result<Vec<VgLayer>, VgError> {
    fn walk(
        layers: &[VgLayer],
        unit: CoordUnit,
        tol_twips: f64,
        cur_tr: Matrix2DFloat,
        cur_op: f32,
        depth: u8,
        out: &mut Vec<VgLayer>,
    ) -> Result<(), VgError> {
        if depth > 32 {
            return Err(VgError::InvalidSvg(
                "nested VgPrimitive::Group depth exceeds maximum (32)".to_owned(),
            ));
        }
        let non_id = !is_identity_m_float(cur_tr);
        let scale_factor = if non_id {
            ((cur_tr.a.hypot(cur_tr.b) + cur_tr.c.hypot(cur_tr.d)) * 0.5) as f32
        } else {
            1.0
        };
        for layer in layers {
            let mut leaf_batch: Vec<VgPrimitive> = Vec::new();
            let flush_batch = |batch: &mut Vec<VgPrimitive>, out: &mut Vec<VgLayer>| {
                if batch.is_empty() {
                    return;
                }
                let mut fill = layer.fill.clone();
                if let Some(ref mut f) = fill {
                    if non_id {
                        transform_vg_fill_matrix(f, cur_tr, unit);
                    }
                    multiply_fill_opacity(f, cur_op);
                }
                let mut stroke = layer.stroke.clone();
                if let Some(ref mut st) = stroke {
                    if non_id {
                        if !st.no_hscale && !st.no_vscale {
                            st.width_px *= scale_factor;
                        }
                        transform_vg_fill_matrix(&mut st.fill, cur_tr, unit);
                    }
                    multiply_fill_opacity(&mut st.fill, cur_op);
                }
                if fill.is_some() || stroke.is_some() {
                    out.push(VgLayer {
                        fill,
                        stroke,
                        primitives: std::mem::take(batch),
                    });
                } else {
                    batch.clear();
                }
            };

            for prim in &layer.primitives {
                if let VgPrimitive::Group {
                    transform,
                    opacity,
                    layers: sub_layers,
                } = prim
                {
                    flush_batch(&mut leaf_batch, out);
                    let next_tr = match transform {
                        Some(lt) => concat_m_float(cur_tr, *lt),
                        None => cur_tr,
                    };
                    let next_op = cur_op * opacity.unwrap_or(1.0).clamp(0.0, 1.0);
                    walk(sub_layers, unit, tol_twips, next_tr, next_op, depth + 1, out)?;
                } else {
                    leaf_batch.push(transform_leaf_primitive(prim, cur_tr, unit, tol_twips)?);
                }
            }
            flush_batch(&mut leaf_batch, out);
        }
        Ok(())
    }

    let has_group = layers.iter().any(|l| {
        l.primitives
            .iter()
            .any(|p| matches!(p, VgPrimitive::Group { .. }))
    });
    if !has_group {
        return Ok(layers.to_vec());
    }
    let mut out = Vec::with_capacity(layers.len());
    walk(
        layers,
        unit,
        tol_twips,
        Matrix2DFloat::default(),
        1.0,
        0,
        &mut out,
    )?;
    Ok(out)
}

/// Gradient spread mode (`Pad`, `Reflect`, `Repeat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpreadMode {
    #[default]
    Pad,
    Reflect,
    Repeat,
}

impl From<SwfSpreadMode> for SpreadMode {
    fn from(v: SwfSpreadMode) -> Self {
        match v {
            SwfSpreadMode::Pad => Self::Pad,
            SwfSpreadMode::Reflect => Self::Reflect,
            SwfSpreadMode::Repeat => Self::Repeat,
        }
    }
}

impl From<SpreadMode> for SwfSpreadMode {
    fn from(v: SpreadMode) -> Self {
        match v {
            SpreadMode::Pad => Self::Pad,
            SpreadMode::Reflect => Self::Reflect,
            SpreadMode::Repeat => Self::Repeat,
        }
    }
}

/// Single gradient color stop (`offset` in `0.0..=1.0`, losslessly injective with SWF `u8` `0..=255`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GradientStop {
    /// Normalized stop position `0.0..=1.0` (`ratio / 255.0`).
    pub offset: f32,
    pub color: RgbaHex,
}

impl GradientStop {
    #[inline]
    pub fn from_ratio(ratio: u8, color: Rgba) -> Self {
        Self {
            offset: f32::from(ratio) / 255.0,
            color: RgbaHex(color),
        }
    }

    #[inline]
    pub fn to_ratio(&self) -> u8 {
        (self.offset.clamp(0.0, 1.0) * 255.0).round() as u8
    }
}

/// Declarative fill style (`Solid`, `LinearGradient`, `RadialGradient`, `FocalGradient`, `Bitmap`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VgFill {
    Solid {
        color: RgbaHex,
    },
    LinearGradient {
        matrix: Matrix2D,
        #[serde(default)]
        spread: SpreadMode,
        #[serde(default)]
        linear_rgb: bool,
        stops: Vec<GradientStop>,
    },
    RadialGradient {
        matrix: Matrix2D,
        #[serde(default)]
        spread: SpreadMode,
        #[serde(default)]
        linear_rgb: bool,
        stops: Vec<GradientStop>,
    },
    FocalGradient {
        matrix: Matrix2D,
        focal_point: f32,
        #[serde(default)]
        spread: SpreadMode,
        #[serde(default)]
        linear_rgb: bool,
        stops: Vec<GradientStop>,
    },
    Bitmap {
        bitmap_char_id: CharacterId,
        matrix: Matrix2D,
        #[serde(default = "default_true")]
        repeat: bool,
        #[serde(default = "default_true")]
        smoothed: bool,
    },
}

const fn default_true() -> bool {
    true
}

const fn default_miter_limit() -> f32 {
    3.0
}

/// Stroke cap style (`Round`, `Butt`, `Square`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LineCap {
    #[default]
    Round,
    Butt,
    Square,
}

impl From<SwfLineCap> for LineCap {
    fn from(v: SwfLineCap) -> Self {
        match v {
            SwfLineCap::Round => Self::Round,
            SwfLineCap::Butt => Self::Butt,
            SwfLineCap::Square => Self::Square,
        }
    }
}

impl From<LineCap> for SwfLineCap {
    fn from(v: LineCap) -> Self {
        match v {
            LineCap::Round => Self::Round,
            LineCap::Butt => Self::Butt,
            LineCap::Square => Self::Square,
        }
    }
}

/// Stroke join style (`Round`, `Bevel`, `Miter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LineJoin {
    #[default]
    Round,
    Bevel,
    Miter,
}

impl From<SwfLineJoin> for LineJoin {
    fn from(v: SwfLineJoin) -> Self {
        match v {
            SwfLineJoin::Round => Self::Round,
            SwfLineJoin::Bevel => Self::Bevel,
            SwfLineJoin::Miter => Self::Miter,
        }
    }
}

impl From<LineJoin> for SwfLineJoin {
    fn from(v: LineJoin) -> Self {
        match v {
            LineJoin::Round => Self::Round,
            LineJoin::Bevel => Self::Bevel,
            LineJoin::Miter => Self::Miter,
        }
    }
}

/// Declarative stroke style supporting full `DefineShape4` `LINESTYLE2` semantics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VgStroke {
    /// Stroke width in pixels (`0.0` = 1px device hairline).
    pub width_px: f32,
    pub fill: VgFill,
    #[serde(default)]
    pub start_cap: LineCap,
    #[serde(default)]
    pub end_cap: LineCap,
    #[serde(default)]
    pub join: LineJoin,
    #[serde(default = "default_miter_limit")]
    pub miter_limit: f32,
    #[serde(default)]
    pub no_hscale: bool,
    #[serde(default)]
    pub no_vscale: bool,
    #[serde(default)]
    pub pixel_hinting: bool,
    #[serde(default)]
    pub no_close: bool,
}

impl VgStroke {
    /// Creates a solid-color stroke with default round cap/join and miter limit `3.0`.
    pub fn solid(width_px: f32, color: RgbaHex) -> Self {
        Self {
            width_px,
            fill: VgFill::Solid { color },
            start_cap: LineCap::Round,
            end_cap: LineCap::Round,
            join: LineJoin::Round,
            miter_limit: 3.0,
            no_hscale: false,
            no_vscale: false,
            pixel_hinting: false,
            no_close: false,
        }
    }
}

/// Declarative `DefineMorphShape` / `DefineMorphShape2` specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VgMorphShapeSpec {
    #[serde(default)]
    pub coordinate_unit: CoordUnit,
    #[serde(default)]
    pub uses_non_scaling_strokes: bool,
    pub start_layers: Vec<VgLayer>,
    pub end_layers: Vec<VgLayer>,
}

/// Font reference in [`VgEditTextSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VgFontRef {
    Embedded { char_id: CharacterId },
    FontClass { class_name: String },
    Device { name: String },
}

/// Paragraph text alignment in `DefineEditText`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TextAlign {
    #[default]
    Left,
    Right,
    Center,
    Justify,
}

impl TextAlign {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Right,
            2 => Self::Center,
            3 => Self::Justify,
            _ => Self::Left,
        }
    }

    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Left => 0,
            Self::Right => 1,
            Self::Center => 2,
            Self::Justify => 3,
        }
    }
}

/// Declarative `DefineEditText` (Tag 37) specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VgEditTextSpec {
    pub bounds_px: RectPx,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub font_ref: Option<VgFontRef>,
    pub font_size_px: f32,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub color: Option<RgbaHex>,
    #[serde(default)]
    pub align: TextAlign,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub initial_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub variable_name: Option<String>,
    #[serde(default)]
    pub html: bool,
    #[serde(default)]
    pub multiline: bool,
    #[serde(default)]
    pub word_wrap: bool,
    #[serde(default = "default_true")]
    pub selectable: bool,
    #[serde(default)]
    pub read_only: bool,
    #[serde(default)]
    pub password: bool,
    #[serde(default)]
    pub border: bool,
    #[serde(default)]
    pub auto_size: bool,
    #[serde(default)]
    pub use_outlines: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub max_length: Option<u16>,
    #[serde(default)]
    pub leading_px: f32,
    #[serde(default)]
    pub indent_px: f32,
    #[serde(default)]
    pub left_margin_px: f32,
    #[serde(default)]
    pub right_margin_px: f32,
}

/// All 14 SWF `BlendMode`s (+ unknown raw byte preservation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VgBlendMode {
    #[default]
    Normal,
    Layer,
    Multiply,
    Screen,
    Lighten,
    Darken,
    Difference,
    Add,
    Subtract,
    Invert,
    Alpha,
    Erase,
    Overlay,
    Hardlight,
    Raw(u8),
}

impl From<BlendMode> for VgBlendMode {
    fn from(v: BlendMode) -> Self {
        match v {
            BlendMode::Normal => Self::Normal,
            BlendMode::Layer => Self::Layer,
            BlendMode::Multiply => Self::Multiply,
            BlendMode::Screen => Self::Screen,
            BlendMode::Lighten => Self::Lighten,
            BlendMode::Darken => Self::Darken,
            BlendMode::Difference => Self::Difference,
            BlendMode::Add => Self::Add,
            BlendMode::Subtract => Self::Subtract,
            BlendMode::Invert => Self::Invert,
            BlendMode::Alpha => Self::Alpha,
            BlendMode::Erase => Self::Erase,
            BlendMode::Overlay => Self::Overlay,
            BlendMode::Hardlight => Self::Hardlight,
            BlendMode::Raw(r) => Self::Raw(r),
        }
    }
}

impl From<VgBlendMode> for BlendMode {
    fn from(v: VgBlendMode) -> Self {
        match v {
            VgBlendMode::Normal => Self::Normal,
            VgBlendMode::Layer => Self::Layer,
            VgBlendMode::Multiply => Self::Multiply,
            VgBlendMode::Screen => Self::Screen,
            VgBlendMode::Lighten => Self::Lighten,
            VgBlendMode::Darken => Self::Darken,
            VgBlendMode::Difference => Self::Difference,
            VgBlendMode::Add => Self::Add,
            VgBlendMode::Subtract => Self::Subtract,
            VgBlendMode::Invert => Self::Invert,
            VgBlendMode::Alpha => Self::Alpha,
            VgBlendMode::Erase => Self::Erase,
            VgBlendMode::Overlay => Self::Overlay,
            VgBlendMode::Hardlight => Self::Hardlight,
            VgBlendMode::Raw(r) => Self::Raw(r),
        }
    }
}

/// All 8 SWF surface filters in AI-friendly pixel/float units with lossless SWF conversion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VgFilter {
    DropShadow {
        color: RgbaHex,
        blur_x: f32,
        blur_y: f32,
        /// Shadow angle in radians (matching SWF `DropShadowFilter.Angle`).
        angle_rad: f32,
        distance: f32,
        strength: f32,
        #[serde(default)]
        inner: bool,
        #[serde(default)]
        knockout: bool,
        #[serde(default = "default_true")]
        composite_source: bool,
        #[serde(default = "default_passes")]
        passes: u8,
    },
    Blur {
        blur_x: f32,
        blur_y: f32,
        #[serde(default = "default_passes")]
        passes: u8,
    },
    Glow {
        color: RgbaHex,
        blur_x: f32,
        blur_y: f32,
        strength: f32,
        #[serde(default)]
        inner: bool,
        #[serde(default)]
        knockout: bool,
        #[serde(default = "default_true")]
        composite_source: bool,
        #[serde(default = "default_passes")]
        passes: u8,
    },
    Bevel {
        shadow_color: RgbaHex,
        highlight_color: RgbaHex,
        blur_x: f32,
        blur_y: f32,
        angle_rad: f32,
        distance: f32,
        strength: f32,
        #[serde(default)]
        inner: bool,
        #[serde(default)]
        knockout: bool,
        #[serde(default = "default_true")]
        composite_source: bool,
        #[serde(default)]
        on_top: bool,
        #[serde(default = "default_passes")]
        passes: u8,
    },
    GradientGlow {
        stops: Vec<GradientStop>,
        blur_x: f32,
        blur_y: f32,
        angle_rad: f32,
        distance: f32,
        strength: f32,
        #[serde(default)]
        inner: bool,
        #[serde(default)]
        knockout: bool,
        #[serde(default = "default_true")]
        composite_source: bool,
        #[serde(default)]
        on_top: bool,
        #[serde(default = "default_passes")]
        passes: u8,
    },
    Convolution {
        matrix_x: u8,
        matrix_y: u8,
        divisor: f32,
        bias: f32,
        matrix: Vec<f32>,
        default_color: RgbaHex,
        #[serde(default = "default_true")]
        clamp: bool,
        #[serde(default = "default_true")]
        preserve_alpha: bool,
    },
    ColorMatrix {
        /// 4x5 row-major matrix (`[r0..r4, g0..g4, b0..b4, a0..a4]`; additive column in `0..255`).
        matrix: [f32; 20],
    },
    GradientBevel {
        stops: Vec<GradientStop>,
        blur_x: f32,
        blur_y: f32,
        angle_rad: f32,
        distance: f32,
        strength: f32,
        #[serde(default)]
        inner: bool,
        #[serde(default)]
        knockout: bool,
        #[serde(default = "default_true")]
        composite_source: bool,
        #[serde(default)]
        on_top: bool,
        #[serde(default = "default_passes")]
        passes: u8,
    },
}

const fn default_passes() -> u8 {
    1
}

impl From<&SwfFilter> for VgFilter {
    fn from(f: &SwfFilter) -> Self {
        match f {
            SwfFilter::DropShadow {
                color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::DropShadow {
                color: RgbaHex(*color),
                blur_x: blur_x.to_f32(),
                blur_y: blur_y.to_f32(),
                angle_rad: angle.to_f32(),
                distance: distance.to_f32(),
                strength: strength.to_f32(),
                inner: (flags & 0x80) != 0,
                knockout: (flags & 0x40) != 0,
                composite_source: (flags & 0x20) != 0,
                passes: flags & 0x1F,
            },
            SwfFilter::Blur {
                blur_x,
                blur_y,
                flags,
            } => Self::Blur {
                blur_x: blur_x.to_f32(),
                blur_y: blur_y.to_f32(),
                passes: flags >> 3,
            },
            SwfFilter::Glow {
                color,
                blur_x,
                blur_y,
                strength,
                flags,
            } => Self::Glow {
                color: RgbaHex(*color),
                blur_x: blur_x.to_f32(),
                blur_y: blur_y.to_f32(),
                strength: strength.to_f32(),
                inner: (flags & 0x80) != 0,
                knockout: (flags & 0x40) != 0,
                composite_source: (flags & 0x20) != 0,
                passes: flags & 0x1F,
            },
            SwfFilter::Bevel {
                shadow_color,
                highlight_color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::Bevel {
                shadow_color: RgbaHex(*shadow_color),
                highlight_color: RgbaHex(*highlight_color),
                blur_x: blur_x.to_f32(),
                blur_y: blur_y.to_f32(),
                angle_rad: angle.to_f32(),
                distance: distance.to_f32(),
                strength: strength.to_f32(),
                inner: (flags & 0x80) != 0,
                knockout: (flags & 0x40) != 0,
                composite_source: (flags & 0x20) != 0,
                on_top: (flags & 0x10) != 0,
                passes: flags & 0x0F,
            },
            SwfFilter::GradientGlow {
                colors,
                ratios,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::GradientGlow {
                stops: colors
                    .iter()
                    .zip(ratios.iter())
                    .map(|(&c, &r)| GradientStop::from_ratio(r, c))
                    .collect(),
                blur_x: blur_x.to_f32(),
                blur_y: blur_y.to_f32(),
                angle_rad: angle.to_f32(),
                distance: distance.to_f32(),
                strength: strength.to_f32(),
                inner: (flags & 0x80) != 0,
                knockout: (flags & 0x40) != 0,
                composite_source: (flags & 0x20) != 0,
                on_top: (flags & 0x10) != 0,
                passes: flags & 0x0F,
            },
            SwfFilter::Convolution {
                matrix_x,
                matrix_y,
                divisor_bits,
                bias_bits,
                matrix_bits,
                default_color,
                flags,
            } => Self::Convolution {
                matrix_x: *matrix_x,
                matrix_y: *matrix_y,
                divisor: f32::from_bits(*divisor_bits),
                bias: f32::from_bits(*bias_bits),
                matrix: matrix_bits.iter().map(|&b| f32::from_bits(b)).collect(),
                default_color: RgbaHex(*default_color),
                clamp: (flags & 0x02) != 0,
                preserve_alpha: (flags & 0x01) != 0,
            },
            SwfFilter::ColorMatrix { matrix_bits } => {
                let mut matrix = [0.0f32; 20];
                for (dst, &bits) in matrix.iter_mut().zip(matrix_bits.iter()) {
                    *dst = f32::from_bits(bits);
                }
                Self::ColorMatrix { matrix }
            }
            SwfFilter::GradientBevel {
                colors,
                ratios,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Self::GradientBevel {
                stops: colors
                    .iter()
                    .zip(ratios.iter())
                    .map(|(&c, &r)| GradientStop::from_ratio(r, c))
                    .collect(),
                blur_x: blur_x.to_f32(),
                blur_y: blur_y.to_f32(),
                angle_rad: angle.to_f32(),
                distance: distance.to_f32(),
                strength: strength.to_f32(),
                inner: (flags & 0x80) != 0,
                knockout: (flags & 0x40) != 0,
                composite_source: (flags & 0x20) != 0,
                on_top: (flags & 0x10) != 0,
                passes: flags & 0x0F,
            },
        }
    }
}

impl From<&VgFilter> for SwfFilter {
    fn from(f: &VgFilter) -> Self {
        let pack_flags5 = |inner: bool, knockout: bool, comp: bool, passes: u8| -> u8 {
            (u8::from(inner) << 7)
                | (u8::from(knockout) << 6)
                | (u8::from(comp) << 5)
                | (passes & 0x1F)
        };
        let pack_flags4 =
            |inner: bool, knockout: bool, comp: bool, on_top: bool, passes: u8| -> u8 {
                (u8::from(inner) << 7)
                    | (u8::from(knockout) << 6)
                    | (u8::from(comp) << 5)
                    | (u8::from(on_top) << 4)
                    | (passes & 0x0F)
            };
        match f {
            VgFilter::DropShadow {
                color,
                blur_x,
                blur_y,
                angle_rad,
                distance,
                strength,
                inner,
                knockout,
                composite_source,
                passes,
            } => Self::DropShadow {
                color: color.0,
                blur_x: Fixed16::from_f64_clamped(f64::from(*blur_x)),
                blur_y: Fixed16::from_f64_clamped(f64::from(*blur_y)),
                angle: Fixed16::from_f64_clamped(f64::from(*angle_rad)),
                distance: Fixed16::from_f64_clamped(f64::from(*distance)),
                strength: Fixed8::from_f32_clamped(*strength),
                flags: pack_flags5(*inner, *knockout, *composite_source, *passes),
            },
            VgFilter::Blur {
                blur_x,
                blur_y,
                passes,
            } => Self::Blur {
                blur_x: Fixed16::from_f64_clamped(f64::from(*blur_x)),
                blur_y: Fixed16::from_f64_clamped(f64::from(*blur_y)),
                flags: (*passes & 0x1F) << 3,
            },
            VgFilter::Glow {
                color,
                blur_x,
                blur_y,
                strength,
                inner,
                knockout,
                composite_source,
                passes,
            } => Self::Glow {
                color: color.0,
                blur_x: Fixed16::from_f64_clamped(f64::from(*blur_x)),
                blur_y: Fixed16::from_f64_clamped(f64::from(*blur_y)),
                strength: Fixed8::from_f32_clamped(*strength),
                flags: pack_flags5(*inner, *knockout, *composite_source, *passes),
            },
            VgFilter::Bevel {
                shadow_color,
                highlight_color,
                blur_x,
                blur_y,
                angle_rad,
                distance,
                strength,
                inner,
                knockout,
                composite_source,
                on_top,
                passes,
            } => Self::Bevel {
                shadow_color: shadow_color.0,
                highlight_color: highlight_color.0,
                blur_x: Fixed16::from_f64_clamped(f64::from(*blur_x)),
                blur_y: Fixed16::from_f64_clamped(f64::from(*blur_y)),
                angle: Fixed16::from_f64_clamped(f64::from(*angle_rad)),
                distance: Fixed16::from_f64_clamped(f64::from(*distance)),
                strength: Fixed8::from_f32_clamped(*strength),
                flags: pack_flags4(*inner, *knockout, *composite_source, *on_top, *passes),
            },
            VgFilter::GradientGlow {
                stops,
                blur_x,
                blur_y,
                angle_rad,
                distance,
                strength,
                inner,
                knockout,
                composite_source,
                on_top,
                passes,
            } => Self::GradientGlow {
                colors: stops.iter().map(|s| s.color.0).collect(),
                ratios: stops.iter().map(GradientStop::to_ratio).collect(),
                blur_x: Fixed16::from_f64_clamped(f64::from(*blur_x)),
                blur_y: Fixed16::from_f64_clamped(f64::from(*blur_y)),
                angle: Fixed16::from_f64_clamped(f64::from(*angle_rad)),
                distance: Fixed16::from_f64_clamped(f64::from(*distance)),
                strength: Fixed8::from_f32_clamped(*strength),
                flags: pack_flags4(*inner, *knockout, *composite_source, *on_top, *passes),
            },
            VgFilter::Convolution {
                matrix_x,
                matrix_y,
                divisor,
                bias,
                matrix,
                default_color,
                clamp,
                preserve_alpha,
            } => Self::Convolution {
                matrix_x: *matrix_x,
                matrix_y: *matrix_y,
                divisor_bits: divisor.to_bits(),
                bias_bits: bias.to_bits(),
                matrix_bits: matrix.iter().map(|v| v.to_bits()).collect(),
                default_color: default_color.0,
                flags: (u8::from(*clamp) << 1) | u8::from(*preserve_alpha),
            },
            VgFilter::ColorMatrix { matrix } => {
                let mut matrix_bits = [0u32; 20];
                for (dst, &v) in matrix_bits.iter_mut().zip(matrix.iter()) {
                    *dst = v.to_bits();
                }
                Self::ColorMatrix { matrix_bits }
            }
            VgFilter::GradientBevel {
                stops,
                blur_x,
                blur_y,
                angle_rad,
                distance,
                strength,
                inner,
                knockout,
                composite_source,
                on_top,
                passes,
            } => Self::GradientBevel {
                colors: stops.iter().map(|s| s.color.0).collect(),
                ratios: stops.iter().map(GradientStop::to_ratio).collect(),
                blur_x: Fixed16::from_f64_clamped(f64::from(*blur_x)),
                blur_y: Fixed16::from_f64_clamped(f64::from(*blur_y)),
                angle: Fixed16::from_f64_clamped(f64::from(*angle_rad)),
                distance: Fixed16::from_f64_clamped(f64::from(*distance)),
                strength: Fixed8::from_f32_clamped(*strength),
                flags: pack_flags4(*inner, *knockout, *composite_source, *on_top, *passes),
            },
        }
    }
}

/// Child placement inside one state of a [`VgButtonSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VgButtonChild {
    pub depth: u16,
    pub character_id: CharacterId,
    #[serde(default)]
    pub matrix: Matrix2D,
    #[serde(default)]
    pub color_transform: ColorTransform,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub filters: Vec<VgFilter>,
    #[serde(default)]
    pub blend_mode: VgBlendMode,
}

/// Declarative `DefineButton2` (Tag 34) four-state specification.
///
/// When `hit` is omitted or empty during compilation, `ButtonEmitter` automatically synthesizes
/// a clickable hit-test region from the `up` state's union bounding box (or reuses `up` children).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct VgButtonSpec {
    #[serde(default)]
    pub track_as_menu: bool,
    #[serde(default)]
    pub up: Vec<VgButtonChild>,
    #[serde(default)]
    pub over: Vec<VgButtonChild>,
    #[serde(default)]
    pub down: Vec<VgButtonChild>,
    #[serde(default)]
    pub hit: Vec<VgButtonChild>,
}

/// Helper converting [`SwfInterpolationMode`] to/from `bool` (`linear_rgb`).
#[inline]
pub const fn interp_to_linear_rgb(mode: SwfInterpolationMode) -> bool {
    matches!(mode, SwfInterpolationMode::LinearRgb)
}

#[inline]
pub const fn linear_rgb_to_interp(linear_rgb: bool) -> SwfInterpolationMode {
    if linear_rgb {
        SwfInterpolationMode::LinearRgb
    } else {
        SwfInterpolationMode::NormalRgb
    }
}
