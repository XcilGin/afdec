//! Writing direction (`ShapeEmitter`, `MorphEmitter`, `EditTextEmitter`, `ButtonEmitter`):
//! compiles `Afdec-VG` specs back into valid `DefineShape3/4`, `DefineMorphShape1/2`,
//! `DefineEditText`, `DefineButton2` (with automatic omitted-`hit` synthesis), and `DefineScalingGrid`.

use crate::approx::{
    primitive_to_quad_contours, quantize_contour_to_twips, PointF64, QuadContourF64, QuadEdgeI32,
    DEFAULT_TOLERANCE_TWIPS,
};
use crate::error::VgError;
use crate::extract::{build_outer_hole_tree, ring_winding_number, ExtractedRing};
use crate::spec::*;
use crate::swf_shape::*;
use afdec_core::{CharacterId, ColorTransform, Fixed8, Matrix2D, Rect, Rgba, RgbaHex, Twips};
use afdec_swf::tag::{
    BlendMode, ButtonCondAction, ButtonRecord2, DefineButton2Tag, DefineEditTextTag,
    DefineMorphShapeTag, DefineScalingGridTag, DefineShapeTag, EditTextLayout, ShapeVersion,
    SwfFilter,
};
use afdec_swf::{PayloadSlice, SwfString};
use rustc_hash::{FxHashMap, FxHashSet};

/// Compilation options for [`emit_shape_spec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapeEmitOptions {
    /// `false` (default): Painter's-Order `StateNewStyles` isolation preventing Even-Odd winding
    /// self-cancellation on overlapping layers.
    /// `true`: Planar subdivision & shared-edge double-sided mesh welding into a single draw group.
    pub planar_weld: bool,
    /// Target SWF version (default `10`; selects `DefineShape4` when `>= 8` or V4 features used).
    pub swf_version: u8,
    /// Max cubic/arc approximation tolerance in twips (default `0.08`, strictly `<= 0.5`).
    pub curve_tolerance_twips: f64,
}

impl Default for ShapeEmitOptions {
    fn default() -> Self {
        Self {
            planar_weld: false,
            swf_version: 10,
            curve_tolerance_twips: DEFAULT_TOLERANCE_TWIPS,
        }
    }
}

/// Output of compiling a [`VgShapeSpec`] into a SWF [`DefineShapeTag`].
#[derive(Debug, Clone)]
pub struct ShapeEmitResult {
    pub tag: DefineShapeTag,
    pub scaling_grid: Option<DefineScalingGridTag>,
    pub quad_curve_count: usize,
    pub straight_edge_count: usize,
}

/// Output of compiling a [`VgButtonSpec`] into a [`DefineButton2Tag`] + optional synthesized `hit` shapes.
#[derive(Debug, Clone)]
pub struct CompiledButton {
    pub button: DefineButton2Tag,
    /// Synthesized helper `DefineShapeTag`s (e.g. auto-generated invisible `hit` bounding rectangle)
    /// that MUST be inserted into the SWF before `button` to satisfy Define-Before-Use.
    pub helper_shapes: Vec<DefineShapeTag>,
}

/// Converts a [`VgFill`] to a SWF [`SwfFillStyle`].
pub fn vg_fill_to_swf(f: &VgFill) -> SwfFillStyle {
    match f {
        VgFill::Solid { color } => SwfFillStyle::Solid(color.0),
        VgFill::LinearGradient {
            matrix,
            spread,
            linear_rgb,
            stops,
        } => SwfFillStyle::LinearGradient {
            matrix: *matrix,
            spread: (*spread).into(),
            interpolation: linear_rgb_to_interp(*linear_rgb),
            stops: clamp_gradient_stops(stops),
        },
        VgFill::RadialGradient {
            matrix,
            spread,
            linear_rgb,
            stops,
        } => SwfFillStyle::RadialGradient {
            matrix: *matrix,
            spread: (*spread).into(),
            interpolation: linear_rgb_to_interp(*linear_rgb),
            stops: clamp_gradient_stops(stops),
        },
        VgFill::FocalGradient {
            matrix,
            focal_point,
            spread,
            linear_rgb,
            stops,
        } => SwfFillStyle::FocalGradient {
            matrix: *matrix,
            spread: (*spread).into(),
            interpolation: linear_rgb_to_interp(*linear_rgb),
            stops: clamp_gradient_stops(stops),
            focal_point: Fixed8::from_f32_clamped(*focal_point),
        },
        VgFill::Bitmap {
            bitmap_char_id,
            matrix,
            repeat,
            smoothed,
        } => SwfFillStyle::Bitmap {
            bitmap_id: *bitmap_char_id,
            matrix: *matrix,
            repeat: *repeat,
            smoothed: *smoothed,
        },
    }
}

fn clamp_gradient_stops(stops: &[GradientStop]) -> Vec<SwfGradientStop> {
    let mut out: Vec<SwfGradientStop> = stops
        .iter()
        .take(15)
        .map(|s| SwfGradientStop {
            ratio: s.to_ratio(),
            color: s.color.0,
        })
        .collect();
    if out.is_empty() {
        out.push(SwfGradientStop {
            ratio: 0,
            color: Rgba::OPAQUE_BLACK,
        });
    }
    out
}

/// Converts a [`VgStroke`] to a SWF [`SwfLineStyle`].
pub fn vg_stroke_to_swf(s: &VgStroke) -> SwfLineStyle {
    let width = (s.width_px.max(0.0) * 20.0).round().clamp(0.0, 65535.0) as u16;
    let miter_limit = (s.miter_limit.max(0.0) * 256.0).round().clamp(0.0, 65535.0) as u16;
    let fill = vg_fill_to_swf(&s.fill);
    let has_fill_flag = !matches!(fill, SwfFillStyle::Solid(_));
    SwfLineStyle {
        width,
        start_cap: s.start_cap.into(),
        end_cap: s.end_cap.into(),
        join: s.join.into(),
        miter_limit,
        no_hscale: s.no_hscale,
        no_vscale: s.no_vscale,
        pixel_hinting: s.pixel_hinting,
        no_close: s.no_close,
        has_fill_flag,
        fill,
    }
}

/// Compiles a [`VgShapeSpec`] into a binary-ready [`DefineShapeTag`] (+ optional `DefineScalingGridTag`).
pub fn emit_shape_spec(
    char_id: CharacterId,
    spec: &VgShapeSpec,
    opts: &ShapeEmitOptions,
) -> Result<ShapeEmitResult, VgError> {
    let tol = opts.curve_tolerance_twips.clamp(1e-3, 0.5);
    let flat_layers = flatten_vg_layers(&spec.layers, spec.coordinate_unit, tol)?;
    let flat_spec = VgShapeSpec {
        coordinate_unit: spec.coordinate_unit,
        scaling_grid: spec.scaling_grid,
        uses_non_scaling_strokes: spec.uses_non_scaling_strokes,
        uses_fill_winding: spec.uses_fill_winding,
        layers: flat_layers,
    };
    let version = choose_shape_version(&flat_spec, opts.swf_version);

    let (swf_shape, edge_bounds, shape_bounds, quad_count, straight_count) = if opts.planar_weld {
        compile_planar_weld(&flat_spec, tol)?
    } else {
        compile_painters_order(&flat_spec, tol)?
    };

    let bytes = encode_shape_with_style(&swf_shape, version)?;
    let initial_bitmap_refs = collect_shape_bitmap_refs(&swf_shape);

    let mut has_scaling_strokes = false;
    let mut has_non_scaling_strokes = flat_spec.uses_non_scaling_strokes;
    for l in &flat_spec.layers {
        if let Some(ref st) = l.stroke {
            if st.no_hscale || st.no_vscale {
                has_non_scaling_strokes = true;
            } else {
                has_scaling_strokes = true;
            }
        }
    }
    let shape4_flags = if version == ShapeVersion::V4 {
        let mut f = 0u8;
        if spec.uses_fill_winding {
            f |= 0x04;
        }
        if has_non_scaling_strokes {
            f |= 0x02;
        }
        if has_scaling_strokes {
            f |= 0x01;
        }
        Some(f)
    } else {
        None
    };

    let tag = DefineShapeTag {
        version,
        id: char_id,
        shape_bounds,
        edge_bounds: (version == ShapeVersion::V4).then_some(edge_bounds),
        shape4_flags,
        shape_with_style: PayloadSlice::from_owned(bytes),
        initial_bitmap_refs,
    };

    let scaling_grid = spec.scaling_grid.map(|grid_px| DefineScalingGridTag {
        character_id: char_id,
        splitter: grid_px.to_rect_twips(),
    });

    Ok(ShapeEmitResult {
        tag,
        scaling_grid,
        quad_curve_count: quad_count,
        straight_edge_count: straight_count,
    })
}

fn choose_shape_version(spec: &VgShapeSpec, swf_version: u8) -> ShapeVersion {
    if swf_version >= 8 || spec.uses_non_scaling_strokes || spec.uses_fill_winding {
        return ShapeVersion::V4;
    }
    for layer in &spec.layers {
        if let Some(ref f) = layer.fill {
            if fill_needs_v4(f) {
                return ShapeVersion::V4;
            }
        }
        if let Some(ref s) = layer.stroke {
            if !matches!(s.fill, VgFill::Solid { .. })
                || s.start_cap != LineCap::Round
                || s.end_cap != LineCap::Round
                || s.join != LineJoin::Round
                || s.no_hscale
                || s.no_vscale
                || s.pixel_hinting
                || s.no_close
            {
                return ShapeVersion::V4;
            }
        }
    }
    ShapeVersion::V3
}

fn fill_needs_v4(f: &VgFill) -> bool {
    match f {
        VgFill::FocalGradient { .. } => true,
        VgFill::LinearGradient {
            spread,
            linear_rgb,
            stops,
            ..
        }
        | VgFill::RadialGradient {
            spread,
            linear_rgb,
            stops,
            ..
        } => *spread != SpreadMode::Pad || *linear_rgb || stops.len() > 8,
        _ => false,
    }
}

// ============================================================================
// Mode 1: Default Painter's-Order StateNewStyles Isolation Compiler
// ============================================================================

struct PendingGroup {
    fill_styles: Vec<SwfFillStyle>,
    line_styles: Vec<SwfLineStyle>,
    fill_bboxes: Vec<Rect>,
    has_strokes: bool,
    cur_f0: u32,
    cur_f1: u32,
    cur_ln: u32,
    records: Vec<ShapeRecord>,
}

impl PendingGroup {
    fn new() -> Self {
        Self {
            fill_styles: Vec::new(),
            line_styles: Vec::new(),
            fill_bboxes: Vec::new(),
            has_strokes: false,
            cur_f0: 0,
            cur_f1: 0,
            cur_ln: 0,
            records: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    fn intern_fill(&mut self, style: SwfFillStyle) -> u32 {
        if let Some(pos) = self.fill_styles.iter().position(|x| x == &style) {
            (pos + 1) as u32
        } else {
            self.fill_styles.push(style);
            self.fill_styles.len() as u32
        }
    }

    fn intern_line(&mut self, style: SwfLineStyle) -> u32 {
        if let Some(pos) = self.line_styles.iter().position(|x| x == &style) {
            (pos + 1) as u32
        } else {
            self.line_styles.push(style);
            self.line_styles.len() as u32
        }
    }

    fn overlaps_any_fill(&self, b: Rect) -> bool {
        self.fill_bboxes.iter().any(|&a| rects_overlap(a, b))
    }
}

#[inline]
fn rects_overlap(a: Rect, b: Rect) -> bool {
    a.x_min.0 <= b.x_max.0
        && a.x_max.0 >= b.x_min.0
        && a.y_min.0 <= b.y_max.0
        && a.y_max.0 >= b.y_min.0
}

fn compile_painters_order(
    spec: &VgShapeSpec,
    tol_twips: f64,
) -> Result<(SwfShapeWithStyle, Rect, Rect, usize, usize), VgError> {
    let mut finished_groups: Vec<PendingGroup> = Vec::new();
    let mut cur = PendingGroup::new();

    let mut edge_bounds: Option<Rect> = None;
    let mut shape_bounds: Option<Rect> = None;
    let mut quad_count = 0usize;
    let mut straight_count = 0usize;

    for layer in &spec.layers {
        let swf_fill_opt = layer.fill.as_ref().map(vg_fill_to_swf);
        let swf_line_opt = layer.stroke.as_ref().map(vg_stroke_to_swf);
        let half_stroke_twips = swf_line_opt
            .as_ref()
            .map(|l| (i32::from(l.width) + 1) / 2)
            .unwrap_or(0);

        // Collect all contours across every primitive in `layer` together so multi-primitive
        // compound shapes (`[OuterRect, HoleCircle]`) in the same layer cut clean holes!
        let mut layer_quantized: Vec<(Vec<QuadEdgeI32>, bool)> = Vec::new();
        let mut layer_bounds: Option<Rect> = None;
        for prim in &layer.primitives {
            let contours_f64 = primitive_to_quad_contours(prim, spec.coordinate_unit, tol_twips)?;
            for c in &contours_f64 {
                let edges = quantize_contour_to_twips(c);
                if edges.is_empty() {
                    continue;
                }
                for &e in &edges {
                    let b = e.tight_bounds();
                    layer_bounds = Some(layer_bounds.map_or(b, |p| p.union(b)));
                }
                layer_quantized.push((edges, c.closed));
            }
        }
        let Some(lb) = layer_bounds else {
            continue;
        };

        if let Some(ref swf_fill) = swf_fill_opt {
            let mut rings = Vec::new();
            for (edges, _) in &layer_quantized {
                let mut closed_edges = edges.clone();
                let first = closed_edges.first().unwrap().start();
                let last = closed_edges.last().unwrap().end();
                if first != last {
                    closed_edges.push(QuadEdgeI32::Line { p0: last, p1: first });
                }
                let mut area2 = 0.0;
                let mut rb = closed_edges[0].tight_bounds();
                for &e in &closed_edges {
                    area2 += e.signed_area_2x();
                    rb = rb.union(e.tight_bounds());
                }
                if area2.abs() >= 0.5 {
                    rings.push(ExtractedRing {
                        edges: closed_edges,
                        signed_area_2x: area2,
                        bounds: rb,
                    });
                }
            }
            if !rings.is_empty() {
                let grouped = build_outer_hole_tree(rings, spec.uses_fill_winding);
                if !grouped.is_empty() {
                    if !cur.is_empty() && (cur.has_strokes || cur.overlaps_any_fill(lb)) {
                        finished_groups.push(cur);
                        cur = PendingGroup::new();
                    }
                    let fill_idx = cur.intern_fill(swf_fill.clone());
                    cur.fill_bboxes.push(lb);

                    for ch in grouped {
                        let f0_opt = (cur.cur_f0 != 0).then_some(0);
                        let f1_opt = (cur.cur_f1 != fill_idx).then_some(fill_idx);
                        let ln_opt = (cur.cur_ln != 0).then_some(0);
                        emit_edge_chain(
                            &mut cur.records,
                            &ch.outer,
                            f0_opt,
                            f1_opt,
                            ln_opt,
                            &mut quad_count,
                            &mut straight_count,
                        );
                        cur.cur_f0 = 0;
                        cur.cur_f1 = fill_idx;
                        cur.cur_ln = 0;
                        for hole in &ch.holes {
                            emit_edge_chain(
                                &mut cur.records,
                                hole,
                                None,
                                None,
                                None,
                                &mut quad_count,
                                &mut straight_count,
                            );
                        }
                    }
                    edge_bounds = Some(edge_bounds.map_or(lb, |e| e.union(lb)));
                    shape_bounds = Some(shape_bounds.map_or(lb, |s| s.union(lb)));
                }
            }
        }

        if let Some(ref swf_line) = swf_line_opt {
            let line_idx = cur.intern_line(swf_line.clone());
            cur.has_strokes = true;
            for (edges, _) in &layer_quantized {
                let f0_opt = (cur.cur_f0 != 0).then_some(0);
                let f1_opt = (cur.cur_f1 != 0).then_some(0);
                let ln_opt = (cur.cur_ln != line_idx).then_some(line_idx);
                emit_edge_chain(
                    &mut cur.records,
                    edges,
                    f0_opt,
                    f1_opt,
                    ln_opt,
                    &mut quad_count,
                    &mut straight_count,
                );
                cur.cur_f0 = 0;
                cur.cur_f1 = 0;
                cur.cur_ln = line_idx;
            }
            let sb = Rect::new(
                Twips(lb.x_min.0.saturating_sub(half_stroke_twips)),
                Twips(lb.x_max.0.saturating_add(half_stroke_twips)),
                Twips(lb.y_min.0.saturating_sub(half_stroke_twips)),
                Twips(lb.y_max.0.saturating_add(half_stroke_twips)),
            );
            edge_bounds = Some(edge_bounds.map_or(lb, |e| e.union(lb)));
            shape_bounds = Some(shape_bounds.map_or(sb, |s| s.union(sb)));
        }
    }

    if !cur.is_empty() {
        finished_groups.push(cur);
    }

    let swf_shape = assemble_groups_to_swf_shape(finished_groups);
    let eb = edge_bounds.unwrap_or_default();
    let sb = shape_bounds.unwrap_or(eb);
    Ok((swf_shape, eb, sb, quad_count, straight_count))
}

fn assemble_groups_to_swf_shape(mut groups: Vec<PendingGroup>) -> SwfShapeWithStyle {
    if groups.is_empty() {
        return SwfShapeWithStyle::default();
    }
    let first = groups.remove(0);
    let mut records = first.records;
    for g in groups {
        records.push(ShapeRecord::StyleChange(StyleChangeRecord {
            move_to: None,
            fill_style_0: None,
            fill_style_1: None,
            line_style: None,
            new_styles: Some((g.fill_styles, g.line_styles)),
        }));
        records.extend(g.records);
    }
    SwfShapeWithStyle {
        fill_styles: first.fill_styles,
        line_styles: first.line_styles,
        records,
    }
}

fn emit_edge_chain(
    out: &mut Vec<ShapeRecord>,
    edges: &[QuadEdgeI32],
    fill0: Option<u32>,
    fill1: Option<u32>,
    line: Option<u32>,
    quad_count: &mut usize,
    straight_count: &mut usize,
) {
    if edges.is_empty() {
        return;
    }
    let start = edges[0].start();
    out.push(ShapeRecord::StyleChange(StyleChangeRecord {
        move_to: Some(start),
        fill_style_0: fill0,
        fill_style_1: fill1,
        line_style: line,
        new_styles: None,
    }));
    let mut pen = start;
    for &e in edges {
        if e.start() != pen {
            out.push(ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: Some(e.start()),
                fill_style_0: None,
                fill_style_1: None,
                line_style: None,
                new_styles: None,
            }));
        }
        match e {
            QuadEdgeI32::Line { p0, p1 } => {
                out.push(ShapeRecord::StraightEdge {
                    dx: p1.0 - p0.0,
                    dy: p1.1 - p0.1,
                });
                *straight_count += 1;
                pen = p1;
            }
            QuadEdgeI32::Quad { p0, ctrl, p1 } => {
                out.push(ShapeRecord::CurvedEdge {
                    control_dx: ctrl.0 - p0.0,
                    control_dy: ctrl.1 - p0.1,
                    anchor_dx: p1.0 - ctrl.0,
                    anchor_dy: p1.1 - ctrl.1,
                });
                *quad_count += 1;
                pen = p1;
            }
        }
    }
}

// ============================================================================
// Mode 2: Planar Weld Shared-Edge Double-Sided Mesh Compiler
// ============================================================================

struct FillRegion {
    layer_z: usize,
    fill_idx: u32,
    is_opaque: bool,
    rings: Vec<ExtractedRing>,
    bounds: Rect,
}

fn swf_fill_is_fully_opaque(f: &SwfFillStyle) -> bool {
    match f {
        SwfFillStyle::Solid(c) => c.a == 255,
        SwfFillStyle::LinearGradient { stops, .. }
        | SwfFillStyle::RadialGradient { stops, .. }
        | SwfFillStyle::FocalGradient { stops, .. } => stops.iter().all(|s| s.color.a == 255),
        SwfFillStyle::Bitmap { .. } => false,
    }
}

fn intern_fill_style(fill_styles: &mut Vec<SwfFillStyle>, style: SwfFillStyle) -> u32 {
    if let Some(pos) = fill_styles.iter().position(|x| x == &style) {
        (pos + 1) as u32
    } else {
        fill_styles.push(style);
        fill_styles.len() as u32
    }
}

fn compile_planar_weld(
    spec: &VgShapeSpec,
    tol_twips: f64,
) -> Result<(SwfShapeWithStyle, Rect, Rect, usize, usize), VgError> {
    let mut fill_styles: Vec<SwfFillStyle> = Vec::new();
    let mut line_styles: Vec<SwfLineStyle> = Vec::new();
    let mut regions: Vec<FillRegion> = Vec::new();
    // `(edge, stroke_style_idx, layer_z)`
    let mut raw_edges: Vec<(QuadEdgeI32, u32, usize)> = Vec::new();

    let mut intern_line = |style: SwfLineStyle| -> u32 {
        if let Some(pos) = line_styles.iter().position(|x| x == &style) {
            (pos + 1) as u32
        } else {
            line_styles.push(style);
            line_styles.len() as u32
        }
    };

    let mut edge_bounds: Option<Rect> = None;
    let mut shape_bounds: Option<Rect> = None;

    for (layer_z, layer) in spec.layers.iter().enumerate() {
        let fill_info = layer.fill.as_ref().map(|f| {
            let sf = vg_fill_to_swf(f);
            let opaque = swf_fill_is_fully_opaque(&sf);
            (intern_fill_style(&mut fill_styles, sf), opaque)
        });
        let line_info = layer.stroke.as_ref().map(|s| {
            let swf_l = vg_stroke_to_swf(s);
            let half = (i32::from(swf_l.width) + 1) / 2;
            (intern_line(swf_l), half)
        });

        let mut layer_rings = Vec::new();
        let mut reg_bounds: Option<Rect> = None;

        for prim in &layer.primitives {
            let contours_f64 = primitive_to_quad_contours(prim, spec.coordinate_unit, tol_twips)?;
            for c in &contours_f64 {
                let edges = quantize_contour_to_twips(c);
                if edges.is_empty() {
                    continue;
                }
                let li = line_info.map_or(0, |(idx, _)| idx);
                for &e in &edges {
                    let b = e.tight_bounds();
                    edge_bounds = Some(edge_bounds.map_or(b, |eb| eb.union(b)));
                    if let Some((_, half)) = line_info {
                        let sb = Rect::new(
                            Twips(b.x_min.0.saturating_sub(half)),
                            Twips(b.x_max.0.saturating_add(half)),
                            Twips(b.y_min.0.saturating_sub(half)),
                            Twips(b.y_max.0.saturating_add(half)),
                        );
                        shape_bounds = Some(shape_bounds.map_or(sb, |prev| prev.union(sb)));
                    } else {
                        shape_bounds = Some(shape_bounds.map_or(b, |prev| prev.union(b)));
                    }
                }

                if fill_info.is_some() {
                    let mut closed = edges.clone();
                    let first = closed.first().unwrap().start();
                    let last = closed.last().unwrap().end();
                    let added_closing = if first != last {
                        let ce = QuadEdgeI32::Line { p0: last, p1: first };
                        closed.push(ce);
                        Some(ce)
                    } else {
                        None
                    };
                    for &e in &edges {
                        raw_edges.push((e, li, layer_z));
                    }
                    if let Some(ce) = added_closing {
                        let close_li = if layer
                            .stroke
                            .as_ref()
                            .is_some_and(|st| !st.no_close && c.closed)
                        {
                            li
                        } else {
                            0
                        };
                        raw_edges.push((ce, close_li, layer_z));
                    }
                    let mut area2 = 0.0;
                    let mut rb = closed[0].tight_bounds();
                    for &e in &closed {
                        area2 += e.signed_area_2x();
                        rb = rb.union(e.tight_bounds());
                    }
                    if area2.abs() >= 0.5 {
                        reg_bounds = Some(reg_bounds.map_or(rb, |p| p.union(rb)));
                        layer_rings.push(ExtractedRing {
                            edges: closed,
                            signed_area_2x: area2,
                            bounds: rb,
                        });
                    }
                } else {
                    for e in edges {
                        raw_edges.push((e, li, layer_z));
                    }
                }
            }
        }

        if let (Some((fi, is_opaque)), Some(rb)) = (fill_info, reg_bounds) {
            if !layer_rings.is_empty() {
                regions.push(FillRegion {
                    layer_z,
                    fill_idx: fi,
                    is_opaque,
                    rings: layer_rings,
                    bounds: rb,
                });
            }
        }
    }

    // 1. Floating-point planarization (collinear overlaps, line-line, line-quad, and quad-quad)
    let f_edges: Vec<(FEdge, u32, usize)> = raw_edges
        .iter()
        .map(|&(e, li, z)| (FEdge::from_i32(e), li, z))
        .collect();
    let split_f_edges = planarize_all_intersections(&f_edges);

    // 2. Snap-rounding hot-pixel T-junction split: collect all snapped integer vertices first,
    //    then split any segment whose open interior passes within `<= 0.5 twip` of a snapped vertex
    //    so snap-rounding never leaves 1-twip T-junction cracks in the DCEL mesh!
    let mut hot_pixels: FxHashSet<(i32, i32)> = FxHashSet::default();
    for (fe, _, _) in &split_f_edges {
        let p0 = fe.eval(0.0).round_twips();
        let p1 = fe.eval(1.0).round_twips();
        hot_pixels.insert(p0);
        hot_pixels.insert(p1);
    }
    let refined_f_edges = split_at_hot_pixels(&split_f_edges, &hot_pixels);

    // 3. Probe left (`fillStyle0`) and right (`fillStyle1`) faces in exact `f64` space BEFORE
    //    direction-invariant integer rounding, compositing translucent overlaps via Porter-Duff
    //    `source-over` and suppressing lower-layer strokes strictly occluded inside higher opaque fills!
    // `(canonical_edge, f0, f1, line_style, stroke_z)`
    let mut styled_edges: Vec<(QuadEdgeI32, u32, u32, u32, usize)> = Vec::new();
    let mut seen: FxHashMap<QuadEdgeI32, usize> = FxHashMap::default();
    for (fe, line_style, stroke_z) in refined_f_edges {
        let mid = fe.eval(0.5);
        let (tx, ty) = fe.tangent_at_mid();
        let len = (tx * tx + ty * ty).sqrt();
        let (raw_f0, raw_f1, stroke_occluded) = if len > 1e-6 {
            let eps = 0.35_f64.min(len * 0.25).max(0.02);
            let nx_r = -ty / len;
            let ny_r = tx / len;
            let p_right = PointF64::new(mid.x + nx_r * eps, mid.y + ny_r * eps);
            let p_left = PointF64::new(mid.x - nx_r * eps, mid.y - ny_r * eps);
            let f_l = effective_fill_at(
                &regions,
                &mut fill_styles,
                p_left,
                spec.uses_fill_winding,
            );
            let f_r = effective_fill_at(
                &regions,
                &mut fill_styles,
                p_right,
                spec.uses_fill_winding,
            );
            let occluded = line_style != 0
                && is_stroke_occluded_by_higher_opaque_fill(
                    &regions,
                    stroke_z,
                    p_left,
                    p_right,
                    spec.uses_fill_winding,
                );
            (f_l, f_r, occluded)
        } else {
            (0, 0, false)
        };

        let eff_line = if stroke_occluded { 0 } else { line_style };
        let snapped = fe.to_i32_direction_invariant();
        if snapped.is_degenerate() {
            continue;
        }
        let (ce, f0, f1) = if snapped.start() <= snapped.end() {
            (snapped, raw_f0, raw_f1)
        } else {
            (snapped.reversed(), raw_f1, raw_f0)
        };
        if let Some(&existing_idx) = seen.get(&ce) {
            if eff_line != 0
                && (styled_edges[existing_idx].3 == 0 || stroke_z >= styled_edges[existing_idx].4)
            {
                styled_edges[existing_idx].3 = eff_line;
                styled_edges[existing_idx].4 = stroke_z;
            }
            continue;
        }
        if f0 == f1 && eff_line == 0 {
            continue;
        }
        let idx = styled_edges.len();
        seen.insert(ce, idx);
        styled_edges.push((ce, f0, f1, eff_line, stroke_z));
    }

    // 4. Greedy DCEL twin half-edge chaining (`pen == next.start()` or `pen == next.end()` reversed)
    //    minimizing `MoveTo` StyleChangeRecords while preserving exact twin `(fill0 <-> fill1)` parity!
    let ordered_edges = chain_dcel_styled_edges(&styled_edges);

    let mut records: Vec<ShapeRecord> = Vec::new();
    let mut quad_count = 0usize;
    let mut straight_count = 0usize;

    let mut pen: Option<(i32, i32)> = None;
    let mut cur_f0 = u32::MAX;
    let mut cur_f1 = u32::MAX;
    let mut cur_ln = u32::MAX;

    for (e, f0, f1, ln) in ordered_edges {
        let need_move = pen != Some(e.start());
        let need_f0 = cur_f0 != f0;
        let need_f1 = cur_f1 != f1;
        let need_ln = cur_ln != ln;
        if need_move || need_f0 || need_f1 || need_ln {
            records.push(ShapeRecord::StyleChange(StyleChangeRecord {
                move_to: need_move.then_some(e.start()),
                fill_style_0: need_f0.then_some(f0),
                fill_style_1: need_f1.then_some(f1),
                line_style: need_ln.then_some(ln),
                new_styles: None,
            }));
            cur_f0 = f0;
            cur_f1 = f1;
            cur_ln = ln;
        }
        match e {
            QuadEdgeI32::Line { p0, p1 } => {
                records.push(ShapeRecord::StraightEdge {
                    dx: p1.0 - p0.0,
                    dy: p1.1 - p0.1,
                });
                straight_count += 1;
                pen = Some(p1);
            }
            QuadEdgeI32::Quad { p0, ctrl, p1 } => {
                records.push(ShapeRecord::CurvedEdge {
                    control_dx: ctrl.0 - p0.0,
                    control_dy: ctrl.1 - p0.1,
                    anchor_dx: p1.0 - ctrl.0,
                    anchor_dy: p1.1 - ctrl.1,
                });
                quad_count += 1;
                pen = Some(p1);
            }
        }
    }

    let eb = edge_bounds.unwrap_or_default();
    let sb = shape_bounds.unwrap_or(eb);
    Ok((
        SwfShapeWithStyle {
            fill_styles,
            line_styles,
            records,
        },
        eb,
        sb,
        quad_count,
        straight_count,
    ))
}

fn region_contains_point(reg: &FillRegion, pt: PointF64, uses_winding: bool) -> bool {
    if pt.x < f64::from(reg.bounds.x_min.0) - 1.0
        || pt.x > f64::from(reg.bounds.x_max.0) + 1.0
        || pt.y < f64::from(reg.bounds.y_min.0) - 1.0
        || pt.y > f64::from(reg.bounds.y_max.0) + 1.0
    {
        return false;
    }
    let mut total_w = 0i32;
    for ring in &reg.rings {
        total_w += ring_winding_number(&ring.edges, pt);
    }
    if uses_winding {
        total_w != 0
    } else {
        (total_w & 1) != 0
    }
}

fn is_stroke_occluded_by_higher_opaque_fill(
    regions: &[FillRegion],
    stroke_z: usize,
    p_left: PointF64,
    p_right: PointF64,
    uses_winding: bool,
) -> bool {
    for reg in regions.iter().rev() {
        if reg.layer_z <= stroke_z {
            break;
        }
        if reg.is_opaque
            && region_contains_point(reg, p_left, uses_winding)
            && region_contains_point(reg, p_right, uses_winding)
        {
            return true;
        }
    }
    false
}

/// Evaluates effective visible fill at `pt` across all covering `FillRegion`s, compositing
/// translucent `Solid` layers over underlying `Solid` layers via exact Porter-Duff `source-over`.
fn effective_fill_at(
    regions: &[FillRegion],
    fill_styles: &mut Vec<SwfFillStyle>,
    pt: PointF64,
    uses_winding: bool,
) -> u32 {
    let mut covering: Vec<u32> = Vec::new();
    for reg in regions.iter().rev() {
        if region_contains_point(reg, pt, uses_winding) {
            covering.push(reg.fill_idx);
            if reg.is_opaque {
                break;
            }
        }
    }
    let Some(&top_idx) = covering.first() else {
        return 0;
    };
    if covering.len() == 1 {
        return top_idx;
    }
    // Check if covering stack consists of Solid colors (or Solid translucent over Solid base)
    let mut solid_stack: Vec<Rgba> = Vec::with_capacity(covering.len());
    for &fi in covering.iter().rev() {
        match fill_styles.get((fi - 1) as usize) {
            Some(SwfFillStyle::Solid(c)) => solid_stack.push(*c),
            _ => return top_idx,
        }
    }
    let mut acc = solid_stack[0];
    for src in &solid_stack[1..] {
        let sa = f64::from(src.a) / 255.0;
        let da = f64::from(acc.a) / 255.0;
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 1e-6 {
            acc = Rgba::TRANSPARENT;
        } else {
            let blend = |sc: u8, dc: u8| -> u8 {
                let v = (f64::from(sc) * sa + f64::from(dc) * da * (1.0 - sa)) / out_a;
                v.round().clamp(0.0, 255.0) as u8
            };
            acc = Rgba::new(
                blend(src.r, acc.r),
                blend(src.g, acc.g),
                blend(src.b, acc.b),
                (out_a * 255.0).round().clamp(0.0, 255.0) as u8,
            );
        }
    }
    intern_fill_style(fill_styles, SwfFillStyle::Solid(acc))
}

fn chain_dcel_styled_edges(
    styled_edges: &[(QuadEdgeI32, u32, u32, u32, usize)],
) -> Vec<(QuadEdgeI32, u32, u32, u32)> {
    if styled_edges.is_empty() {
        return Vec::new();
    }
    let n = styled_edges.len();
    let mut adj: FxHashMap<(i32, i32), Vec<(usize, bool)>> = FxHashMap::default();
    for (idx, &(e, _, _, _, _)) in styled_edges.iter().enumerate() {
        adj.entry(e.start()).or_default().push((idx, false));
        adj.entry(e.end()).or_default().push((idx, true));
    }
    let mut used = vec![false; n];
    let mut out = Vec::with_capacity(n);
    for seed in 0..n {
        if used[seed] {
            continue;
        }
        used[seed] = true;
        let (e0, mut cur_f0, mut cur_f1, mut cur_ln, _) = styled_edges[seed];
        out.push((e0, cur_f0, cur_f1, cur_ln));
        let mut pen = e0.end();
        loop {
            let mut best: Option<(usize, bool, bool)> = None;
            if let Some(cands) = adj.get(&pen) {
                for &(cidx, rev) in cands {
                    if used[cidx] {
                        continue;
                    }
                    let (_, cf0, cf1, cln, _) = styled_edges[cidx];
                    let (ef0, ef1) = if rev { (cf1, cf0) } else { (cf0, cf1) };
                    let exact_style = ef0 == cur_f0 && ef1 == cur_f1 && cln == cur_ln;
                    if exact_style {
                        best = Some((cidx, rev, true));
                        break;
                    } else if best.is_none() {
                        best = Some((cidx, rev, false));
                    }
                }
            }
            let Some((next_idx, rev, _)) = best else {
                break;
            };
            used[next_idx] = true;
            let (ne, nf0, nf1, nln, _) = styled_edges[next_idx];
            let (dir_e, ef0, ef1) = if rev {
                (ne.reversed(), nf1, nf0)
            } else {
                (ne, nf0, nf1)
            };
            cur_f0 = ef0;
            cur_f1 = ef1;
            cur_ln = nln;
            pen = dir_e.end();
            out.push((dir_e, ef0, ef1, nln));
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
enum FEdge {
    Line {
        p0: PointF64,
        p1: PointF64,
    },
    Quad {
        p0: PointF64,
        ctrl: PointF64,
        p1: PointF64,
    },
}

#[derive(Debug, Clone, Copy)]
struct FBBox {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl FBBox {
    #[inline]
    fn overlaps(&self, other: &Self, pad: f64) -> bool {
        self.min_x <= other.max_x + pad
            && self.max_x + pad >= other.min_x
            && self.min_y <= other.max_y + pad
            && self.max_y + pad >= other.min_y
    }

    #[inline]
    fn max_dim(&self) -> f64 {
        (self.max_x - self.min_x).max(self.max_y - self.min_y)
    }
}

impl FEdge {
    #[inline]
    fn from_i32(e: QuadEdgeI32) -> Self {
        match e {
            QuadEdgeI32::Line { p0, p1 } => Self::Line {
                p0: PointF64::new(f64::from(p0.0), f64::from(p0.1)),
                p1: PointF64::new(f64::from(p1.0), f64::from(p1.1)),
            },
            QuadEdgeI32::Quad { p0, ctrl, p1 } => Self::Quad {
                p0: PointF64::new(f64::from(p0.0), f64::from(p0.1)),
                ctrl: PointF64::new(f64::from(ctrl.0), f64::from(ctrl.1)),
                p1: PointF64::new(f64::from(p1.0), f64::from(p1.1)),
            },
        }
    }

    /// Snaps `self` to integer twips such that `e` and `e.reversed()` ALWAYS produce the exact
    /// same integer control point (`ctrl`), eliminating twin half-edge divergence on `0.5` ties!
    #[inline]
    fn to_i32_direction_invariant(self) -> QuadEdgeI32 {
        match self {
            Self::Line { p0, p1 } => QuadEdgeI32::Line {
                p0: p0.round_twips(),
                p1: p1.round_twips(),
            },
            Self::Quad { p0, p1, .. } => {
                let ip0 = p0.round_twips();
                let ip1 = p1.round_twips();
                let (ca, cb) = if ip0 <= ip1 { (ip0, ip1) } else { (ip1, ip0) };
                let mid = self.eval(0.5);
                let ideal_cx = 2.0 * mid.x - 0.5 * f64::from(ca.0 + cb.0);
                let ideal_cy = 2.0 * mid.y - 0.5 * f64::from(ca.1 + cb.1);
                let ic = (ideal_cx.round() as i32, ideal_cy.round() as i32);
                let cross = i64::from(ic.0 - ip0.0) * i64::from(ip1.1 - ip0.1)
                    - i64::from(ic.1 - ip0.1) * i64::from(ip1.0 - ip0.0);
                if cross == 0 && ip0 != ip1 {
                    QuadEdgeI32::Line { p0: ip0, p1: ip1 }
                } else {
                    QuadEdgeI32::Quad {
                        p0: ip0,
                        ctrl: ic,
                        p1: ip1,
                    }
                }
            }
        }
    }

    #[inline]
    fn bbox(self) -> FBBox {
        match self {
            Self::Line { p0, p1 } => FBBox {
                min_x: p0.x.min(p1.x),
                min_y: p0.y.min(p1.y),
                max_x: p0.x.max(p1.x),
                max_y: p0.y.max(p1.y),
            },
            Self::Quad { p0, ctrl, p1 } => FBBox {
                min_x: p0.x.min(ctrl.x).min(p1.x),
                min_y: p0.y.min(ctrl.y).min(p1.y),
                max_x: p0.x.max(ctrl.x).max(p1.x),
                max_y: p0.y.max(ctrl.y).max(p1.y),
            },
        }
    }

    #[inline]
    fn eval(self, t: f64) -> PointF64 {
        match self {
            Self::Line { p0, p1 } => {
                PointF64::new(p0.x + (p1.x - p0.x) * t, p0.y + (p1.y - p0.y) * t)
            }
            Self::Quad { p0, ctrl, p1 } => {
                let u = 1.0 - t;
                PointF64::new(
                    u * u * p0.x + 2.0 * u * t * ctrl.x + t * t * p1.x,
                    u * u * p0.y + 2.0 * u * t * ctrl.y + t * t * p1.y,
                )
            }
        }
    }

    #[inline]
    fn tangent_at_mid(self) -> (f64, f64) {
        match self {
            Self::Line { p0, p1 } => (p1.x - p0.x, p1.y - p0.y),
            Self::Quad { p0, ctrl, p1 } => {
                let dx = p1.x - p0.x;
                let dy = p1.y - p0.y;
                if dx * dx + dy * dy > 1e-12 {
                    (dx, dy)
                } else {
                    (ctrl.x - p0.x, ctrl.y - p0.y)
                }
            }
        }
    }

    #[inline]
    fn sub_segment(self, t0: f64, t1: f64) -> Self {
        match self {
            Self::Line { .. } => Self::Line {
                p0: self.eval(t0),
                p1: self.eval(t1),
            },
            Self::Quad { p0, ctrl, p1 } => {
                let split_at = |a: PointF64, c: PointF64, b: PointF64, s: f64| {
                    let ac = PointF64::new(a.x + (c.x - a.x) * s, a.y + (c.y - a.y) * s);
                    let cb = PointF64::new(c.x + (b.x - c.x) * s, c.y + (b.y - c.y) * s);
                    let m = PointF64::new(ac.x + (cb.x - ac.x) * s, ac.y + (cb.y - ac.y) * s);
                    ((a, ac, m), (m, cb, b))
                };
                let (_, right) = split_at(p0, ctrl, p1, t0);
                let rel = if (1.0 - t0).abs() > 1e-12 {
                    ((t1 - t0) / (1.0 - t0)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let (sub, _) = split_at(right.0, right.1, right.2, rel);
                Self::Quad {
                    p0: sub.0,
                    ctrl: sub.1,
                    p1: sub.2,
                }
            }
        }
    }
}

fn push_interior_param(params: &mut Vec<f64>, t: f64) {
    if t > 1e-5 && t < 1.0 - 1e-5 {
        params.push(t);
    }
}

fn intersect_line_line(
    a0: PointF64,
    a1: PointF64,
    b0: PointF64,
    b1: PointF64,
    splits_a: &mut Vec<f64>,
    splits_b: &mut Vec<f64>,
) {
    let ax = a1.x - a0.x;
    let ay = a1.y - a0.y;
    let bx = b1.x - b0.x;
    let by = b1.y - b0.y;
    let denom = ax * by - ay * bx;
    if denom.abs() > 1e-9 {
        let dx = b0.x - a0.x;
        let dy = b0.y - a0.y;
        let t = (dx * by - dy * bx) / denom;
        let u = (dx * ay - dy * ax) / denom;
        if (-1e-6..=1.0 + 1e-6).contains(&t) && (-1e-6..=1.0 + 1e-6).contains(&u) {
            push_interior_param(splits_a, t);
            push_interior_param(splits_b, u);
        }
        return;
    }

    // Collinear overlap: project each segment's endpoints onto the other segment
    let len_a_sq = ax * ax + ay * ay;
    let len_b_sq = bx * bx + by * by;
    if len_a_sq < 1e-9 || len_b_sq < 1e-9 {
        return;
    }
    let len_a = len_a_sq.sqrt();
    let dist_b0 = ((b0.x - a0.x) * ay - (b0.y - a0.y) * ax).abs() / len_a;
    let dist_b1 = ((b1.x - a0.x) * ay - (b1.y - a0.y) * ax).abs() / len_a;
    if dist_b0 <= 0.05 && dist_b1 <= 0.05 {
        let tb0 = ((b0.x - a0.x) * ax + (b0.y - a0.y) * ay) / len_a_sq;
        let tb1 = ((b1.x - a0.x) * ax + (b1.y - a0.y) * ay) / len_a_sq;
        let ua0 = ((a0.x - b0.x) * bx + (a0.y - b0.y) * by) / len_b_sq;
        let ua1 = ((a1.x - b0.x) * bx + (a1.y - b0.y) * by) / len_b_sq;
        push_interior_param(splits_a, tb0);
        push_interior_param(splits_a, tb1);
        push_interior_param(splits_b, ua0);
        push_interior_param(splits_b, ua1);
    }
}

fn intersect_line_quad(
    p0: PointF64,
    p1: PointF64,
    q0: PointF64,
    ctrl: PointF64,
    q1: PointF64,
    splits_line: &mut Vec<f64>,
    splits_quad: &mut Vec<f64>,
) {
    let lx = p1.x - p0.x;
    let ly = p1.y - p0.y;
    let len_sq = lx * lx + ly * ly;
    if len_sq < 1e-9 {
        return;
    }
    // Normal N = (-ly, lx); solve N · (Q(t) - p0) = A t^2 + B t + C = 0
    let nx = -ly;
    let ny = lx;
    let ax = q0.x - 2.0 * ctrl.x + q1.x;
    let ay = q0.y - 2.0 * ctrl.y + q1.y;
    let bx = 2.0 * (ctrl.x - q0.x);
    let by = 2.0 * (ctrl.y - q0.y);
    let cx = q0.x - p0.x;
    let cy = q0.y - p0.y;

    let qa = nx * ax + ny * ay;
    let qb = nx * bx + ny * by;
    let qc = nx * cx + ny * cy;

    let mut roots = [0.0f64; 2];
    let mut n_roots = 0usize;
    if qa.abs() < 1e-10 {
        if qb.abs() > 1e-10 {
            roots[0] = -qc / qb;
            n_roots = 1;
        }
    } else {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc >= -1e-9 {
            let s = disc.max(0.0).sqrt();
            roots[0] = (-qb - s) / (2.0 * qa);
            roots[1] = (-qb + s) / (2.0 * qa);
            n_roots = 2;
        }
    }

    let q_edge = FEdge::Quad { p0: q0, ctrl, p1: q1 };
    for &t in &roots[..n_roots] {
        if (-1e-5..=1.0 + 1e-5).contains(&t) {
            let pt = q_edge.eval(t.clamp(0.0, 1.0));
            let u = ((pt.x - p0.x) * lx + (pt.y - p0.y) * ly) / len_sq;
            if (-1e-5..=1.0 + 1e-5).contains(&u) {
                push_interior_param(splits_line, u);
                push_interior_param(splits_quad, t);
            }
        }
    }
}

#[inline]
fn pt_dist(a: PointF64, b: PointF64) -> f64 {
    (a.x - b.x).hypot(a.y - b.y)
}

#[allow(clippy::too_many_arguments)]
fn collect_quad_quad_candidates(
    qa: FEdge,
    ta0: f64,
    ta1: f64,
    qb: FEdge,
    tb0: f64,
    tb1: f64,
    depth: u8,
    candidates: &mut Vec<(f64, f64)>,
) {
    if candidates.len() >= 64 {
        return;
    }
    let ba = qa.bbox();
    let bb = qb.bbox();
    if !ba.overlaps(&bb, 0.05) {
        return;
    }
    if depth >= 24 || (ba.max_dim() <= 0.05 && bb.max_dim() <= 0.05) {
        candidates.push((0.5 * (ta0 + ta1), 0.5 * (tb0 + tb1)));
        return;
    }
    if ba.max_dim() >= bb.max_dim() {
        let tm = 0.5 * (ta0 + ta1);
        let q_left = qa.sub_segment(0.0, 0.5);
        let q_right = qa.sub_segment(0.5, 1.0);
        collect_quad_quad_candidates(q_left, ta0, tm, qb, tb0, tb1, depth + 1, candidates);
        collect_quad_quad_candidates(q_right, tm, ta1, qb, tb0, tb1, depth + 1, candidates);
    } else {
        let tm = 0.5 * (tb0 + tb1);
        let q_left = qb.sub_segment(0.0, 0.5);
        let q_right = qb.sub_segment(0.5, 1.0);
        collect_quad_quad_candidates(qa, ta0, ta1, q_left, tb0, tm, depth + 1, candidates);
        collect_quad_quad_candidates(qa, ta0, ta1, q_right, tm, tb1, depth + 1, candidates);
    }
}

fn intersect_quad_quad(
    qa: FEdge,
    qb: FEdge,
    splits_a: &mut Vec<f64>,
    splits_b: &mut Vec<f64>,
) {
    let (
        FEdge::Quad {
            p0: a0,
            ctrl: ac,
            p1: a1,
        },
        FEdge::Quad {
            p0: b0,
            ctrl: bc,
            p1: b1,
        },
    ) = (qa, qb)
    else {
        return;
    };

    // Exclude coincident / reversed shared curved boundaries so planar_weld never shreds them.
    let same_dir = pt_dist(a0, b0) <= 1.0 && pt_dist(ac, bc) <= 1.0 && pt_dist(a1, b1) <= 1.0;
    let rev_dir = pt_dist(a0, b1) <= 1.0 && pt_dist(ac, bc) <= 1.0 && pt_dist(a1, b0) <= 1.0;
    if same_dir || rev_dir {
        return;
    }

    let mut candidates: Vec<(f64, f64)> = Vec::new();
    collect_quad_quad_candidates(qa, 0.0, 1.0, qb, 0.0, 1.0, 0, &mut candidates);

    for (mut t, mut u) in candidates {
        for _ in 0..6 {
            let pa = qa.eval(t);
            let pb = qb.eval(u);
            let err = PointF64::new(pa.x - pb.x, pa.y - pb.y);
            if err.x * err.x + err.y * err.y <= 1e-18 {
                break;
            }
            let dqa = PointF64::new(
                2.0 * (1.0 - t) * (ac.x - a0.x) + 2.0 * t * (a1.x - ac.x),
                2.0 * (1.0 - t) * (ac.y - a0.y) + 2.0 * t * (a1.y - ac.y),
            );
            let dqb = PointF64::new(
                2.0 * (1.0 - u) * (bc.x - b0.x) + 2.0 * u * (b1.x - bc.x),
                2.0 * (1.0 - u) * (bc.y - b0.y) + 2.0 * u * (b1.y - bc.y),
            );
            let det = dqb.x * dqa.y - dqa.x * dqb.y;
            if det.abs() <= 1e-12 {
                break;
            }
            let dt = (err.x * dqb.y - err.y * dqb.x) / det;
            let du = (err.x * dqa.y - err.y * dqa.x) / det;
            t = (t + dt).clamp(-0.01, 1.01);
            u = (u + du).clamp(-0.01, 1.01);
        }

        if (-1e-4..=1.0 + 1e-4).contains(&t) && (-1e-4..=1.0 + 1e-4).contains(&u) {
            let tc = t.clamp(0.0, 1.0);
            let uc = u.clamp(0.0, 1.0);
            let pa = qa.eval(tc);
            let pb = qb.eval(uc);
            if pt_dist(pa, pb) <= 0.15 {
                if tc > 1e-4 && tc < 1.0 - 1e-4 && pt_dist(pa, a0) >= 0.5 && pt_dist(pa, a1) >= 0.5
                {
                    push_interior_param(splits_a, tc);
                }
                if uc > 1e-4 && uc < 1.0 - 1e-4 && pt_dist(pb, b0) >= 0.5 && pt_dist(pb, b1) >= 0.5
                {
                    push_interior_param(splits_b, uc);
                }
            }
        }
    }
}

/// Splits all intersecting/collinear straight & quadratic segments in `f64` space for `planar_weld: true`.
fn planarize_all_intersections(edges: &[(FEdge, u32, usize)]) -> Vec<(FEdge, u32, usize)> {
    let n = edges.len();
    let mut split_params: Vec<Vec<f64>> = vec![Vec::new(); n];
    let bboxes: Vec<FBBox> = edges.iter().map(|(e, _, _)| e.bbox()).collect();

    for i in 0..n {
        for j in (i + 1)..n {
            if !bboxes[i].overlaps(&bboxes[j], 0.1) {
                continue;
            }
            let (left, right) = split_params.split_at_mut(j);
            let sa = &mut left[i];
            let sb = &mut right[0];
            match (edges[i].0, edges[j].0) {
                (
                    FEdge::Line { p0: a0, p1: a1 },
                    FEdge::Line { p0: b0, p1: b1 },
                ) => intersect_line_line(a0, a1, b0, b1, sa, sb),
                (
                    FEdge::Line { p0, p1 },
                    FEdge::Quad {
                        p0: q0,
                        ctrl,
                        p1: q1,
                    },
                ) => intersect_line_quad(p0, p1, q0, ctrl, q1, sa, sb),
                (
                    FEdge::Quad {
                        p0: q0,
                        ctrl,
                        p1: q1,
                    },
                    FEdge::Line { p0, p1 },
                ) => intersect_line_quad(p0, p1, q0, ctrl, q1, sb, sa),
                (qa @ FEdge::Quad { .. }, qb @ FEdge::Quad { .. }) => {
                    intersect_quad_quad(qa, qb, sa, sb);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    for (i, &(edge, stroke_style, layer_z)) in edges.iter().enumerate() {
        if split_params[i].is_empty() {
            out.push((edge, stroke_style, layer_z));
            continue;
        }
        let mut ts = split_params[i].clone();
        ts.sort_by(|a, b| a.total_cmp(b));
        let mut dedup: Vec<f64> = Vec::with_capacity(ts.len());
        for t in ts {
            if dedup.last().is_none_or(|&prev| (t - prev).abs() > 1e-4) {
                dedup.push(t);
            }
        }
        let mut prev_t = 0.0;
        for t in dedup {
            if t - prev_t > 1e-5 {
                out.push((edge.sub_segment(prev_t, t), stroke_style, layer_z));
                prev_t = t;
            }
        }
        if 1.0 - prev_t > 1e-5 {
            out.push((edge.sub_segment(prev_t, 1.0), stroke_style, layer_z));
        }
    }
    out
}

/// Splits segments whose interior passes through any snapped integer vertex ("hot pixel")
/// within `<= 0.5 twip`, preventing 1-twip T-junction cracks after snap-rounding.
fn split_at_hot_pixels(
    edges: &[(FEdge, u32, usize)],
    hot_pixels: &FxHashSet<(i32, i32)>,
) -> Vec<(FEdge, u32, usize)> {
    if hot_pixels.is_empty() || edges.is_empty() {
        return edges.to_vec();
    }
    let hot_list: Vec<(i32, i32)> = hot_pixels.iter().copied().collect();
    let mut out = Vec::with_capacity(edges.len());
    for &(edge, stroke_style, layer_z) in edges {
        let bb = edge.bbox();
        let p0_i = edge.eval(0.0).round_twips();
        let p1_i = edge.eval(1.0).round_twips();
        let mut ts: Vec<f64> = Vec::new();

        for &(hx, hy) in &hot_list {
            if (hx, hy) == p0_i || (hx, hy) == p1_i {
                continue;
            }
            let fx = f64::from(hx);
            let fy = f64::from(hy);
            if fx < bb.min_x - 0.55
                || fx > bb.max_x + 0.55
                || fy < bb.min_y - 0.55
                || fy > bb.max_y + 0.55
            {
                continue;
            }
            match edge {
                FEdge::Line { p0, p1 } => {
                    let dx = p1.x - p0.x;
                    let dy = p1.y - p0.y;
                    let len_sq = dx * dx + dy * dy;
                    if len_sq < 1.0 {
                        continue;
                    }
                    let t = ((fx - p0.x) * dx + (fy - p0.y) * dy) / len_sq;
                    if t > 1e-4 && t < 1.0 - 1e-4 {
                        let proj_x = p0.x + dx * t;
                        let proj_y = p0.y + dy * t;
                        if (proj_x - fx).hypot(proj_y - fy) <= 0.49 {
                            ts.push(t);
                        }
                    }
                }
                FEdge::Quad { .. } => {
                    // Rapid coarse + Newton closest-point projection onto quadratic segment
                    let mut best_t = 0.5;
                    let mut best_d2 = f64::INFINITY;
                    for step in 1..8 {
                        let ct = f64::from(step) / 8.0;
                        let pt = edge.eval(ct);
                        let d2 = (pt.x - fx) * (pt.x - fx) + (pt.y - fy) * (pt.y - fy);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_t = ct;
                        }
                    }
                    if best_d2 <= 16.0 {
                        let FEdge::Quad { p0, ctrl, p1 } = edge else {
                            unreachable!()
                        };
                        let mut t = best_t;
                        for _ in 0..4 {
                            let pt = edge.eval(t);
                            let d1x = 2.0 * (1.0 - t) * (ctrl.x - p0.x) + 2.0 * t * (p1.x - ctrl.x);
                            let d1y = 2.0 * (1.0 - t) * (ctrl.y - p0.y) + 2.0 * t * (p1.y - ctrl.y);
                            let d2x = 2.0 * (p0.x - 2.0 * ctrl.x + p1.x);
                            let d2y = 2.0 * (p0.y - 2.0 * ctrl.y + p1.y);
                            let rx = pt.x - fx;
                            let ry = pt.y - fy;
                            let num = rx * d1x + ry * d1y;
                            let den = d1x * d1x + d1y * d1y + rx * d2x + ry * d2y;
                            if den.abs() <= 1e-12 {
                                break;
                            }
                            t = (t - num / den).clamp(0.0, 1.0);
                        }
                        if t > 1e-3 && t < 1.0 - 1e-3 {
                            let pt = edge.eval(t);
                            if (pt.x - fx).hypot(pt.y - fy) <= 0.45
                                && pt.round_twips() != p0_i
                                && pt.round_twips() != p1_i
                            {
                                ts.push(t);
                            }
                        }
                    }
                }
            }
        }

        if ts.is_empty() {
            out.push((edge, stroke_style, layer_z));
            continue;
        }
        ts.sort_by(|a, b| a.total_cmp(b));
        let mut prev_t = 0.0;
        for t in ts {
            if t - prev_t > 1e-4 {
                out.push((edge.sub_segment(prev_t, t), stroke_style, layer_z));
                prev_t = t;
            }
        }
        if 1.0 - prev_t > 1e-4 {
            out.push((edge.sub_segment(prev_t, 1.0), stroke_style, layer_z));
        }
    }
    out
}

// ============================================================================
// MorphShape, EditText & SimpleButton Emitters
// ============================================================================

/// Compiles a [`VgMorphShapeSpec`] into a [`DefineMorphShapeTag`] (`DefineMorphShape2` by default).
pub fn emit_morph_shape_spec(
    char_id: CharacterId,
    spec: &VgMorphShapeSpec,
    is_v2: bool,
) -> Result<DefineMorphShapeTag, VgError> {
    let mut fill_styles = Vec::new();
    let mut line_styles = Vec::new();
    let mut start_records = Vec::new();
    let mut end_records = Vec::new();

    let mut start_bounds: Option<Rect> = None;
    let mut end_bounds: Option<Rect> = None;
    let mut cur_morph_f1: u32 = 0;
    let mut cur_morph_ln: u32 = 0;

    let flat_start = flatten_vg_layers(&spec.start_layers, spec.coordinate_unit, 0.08)?;
    let flat_end = flatten_vg_layers(&spec.end_layers, spec.coordinate_unit, 0.08)?;
    let pair_count = flat_start.len().min(flat_end.len());
    for idx in 0..pair_count {
        let sl = &flat_start[idx];
        let el = &flat_end[idx];

        let fill_idx = match (&sl.fill, &el.fill) {
            (Some(sf), Some(ef)) => {
                fill_styles.push(pair_morph_fill(&vg_fill_to_swf(sf), &vg_fill_to_swf(ef)));
                fill_styles.len() as u32
            }
            (Some(sf), None) => {
                let s = vg_fill_to_swf(sf);
                fill_styles.push(pair_morph_fill(&s, &s));
                fill_styles.len() as u32
            }
            (None, Some(ef)) => {
                let e = vg_fill_to_swf(ef);
                fill_styles.push(pair_morph_fill(&e, &e));
                fill_styles.len() as u32
            }
            (None, None) => 0,
        };

        let line_idx = match (&sl.stroke, &el.stroke) {
            (Some(ss), Some(es)) => {
                line_styles.push(pair_morph_line(&vg_stroke_to_swf(ss), &vg_stroke_to_swf(es)));
                line_styles.len() as u32
            }
            (Some(ss), None) => {
                let s = vg_stroke_to_swf(ss);
                line_styles.push(pair_morph_line(&s, &s));
                line_styles.len() as u32
            }
            (None, Some(es)) => {
                let e = vg_stroke_to_swf(es);
                line_styles.push(pair_morph_line(&e, &e));
                line_styles.len() as u32
            }
            (None, None) => 0,
        };

        let s_contours = collect_layer_contours(&sl.primitives, spec.coordinate_unit)?;
        let e_contours = collect_layer_contours(&el.primitives, spec.coordinate_unit)?;
        let c_count = s_contours.len().min(e_contours.len());

        for ci in 0..c_count {
            let mut s_edges = quantize_contour_to_twips(&s_contours[ci]);
            let mut e_edges = quantize_contour_to_twips(&e_contours[ci]);
            if s_edges.is_empty() || e_edges.is_empty() {
                continue;
            }
            // Equalize edge counts so StartEdges and EndEdges align 1-to-1
            equalize_edge_counts(&mut s_edges, &mut e_edges);

            for &se in &s_edges {
                let b = se.tight_bounds();
                start_bounds = Some(start_bounds.map_or(b, |p| p.union(b)));
            }
            for &ee in &e_edges {
                let b = ee.tight_bounds();
                end_bounds = Some(end_bounds.map_or(b, |p| p.union(b)));
            }

            let mut q = 0usize;
            let mut s = 0usize;
            emit_edge_chain(
                &mut start_records,
                &s_edges,
                None,
                (cur_morph_f1 != fill_idx).then_some(fill_idx),
                (cur_morph_ln != line_idx).then_some(line_idx),
                &mut q,
                &mut s,
            );
            cur_morph_f1 = fill_idx;
            cur_morph_ln = line_idx;
            emit_edge_chain(&mut end_records, &e_edges, None, None, None, &mut q, &mut s);
        }
    }

    let morph_data_struct = SwfMorphShapeData {
        fill_styles,
        line_styles,
        start_edges: start_records,
        end_edges: end_records,
    };
    let initial_bitmap_refs = collect_morph_bitmap_refs(&morph_data_struct);
    let (morph_bytes, end_edges_offset) = encode_morph_shape_data(&morph_data_struct, is_v2)?;

    let sb = start_bounds.unwrap_or_default();
    let eb = end_bounds.unwrap_or(sb);

    Ok(DefineMorphShapeTag {
        is_v2,
        id: char_id,
        start_bounds: sb,
        end_bounds: eb,
        start_edge_bounds: is_v2.then_some(sb),
        end_edge_bounds: is_v2.then_some(eb),
        morph2_flags: is_v2.then_some(if spec.uses_non_scaling_strokes {
            0x02
        } else {
            0x01
        }),
        end_edges_offset,
        morph_data: PayloadSlice::from_owned(morph_bytes),
        initial_bitmap_refs,
    })
}

fn collect_layer_contours(
    prims: &[VgPrimitive],
    unit: CoordUnit,
) -> Result<Vec<QuadContourF64>, VgError> {
    let mut out = Vec::new();
    for p in prims {
        out.extend(primitive_to_quad_contours(p, unit, DEFAULT_TOLERANCE_TWIPS)?);
    }
    Ok(out)
}

fn equalize_edge_counts(a: &mut Vec<QuadEdgeI32>, b: &mut Vec<QuadEdgeI32>) {
    while a.len() < b.len() {
        subdivide_longest_edge(a);
    }
    while b.len() < a.len() {
        subdivide_longest_edge(b);
    }
}

fn subdivide_longest_edge(edges: &mut Vec<QuadEdgeI32>) {
    if edges.is_empty() {
        return;
    }
    let idx = edges
        .iter()
        .enumerate()
        .max_by_key(|(_, e)| {
            let s = e.start();
            let t = e.end();
            let dx = i64::from(t.0) - i64::from(s.0);
            let dy = i64::from(t.1) - i64::from(s.1);
            dx * dx + dy * dy
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    let (first, second) = match edges[idx] {
        QuadEdgeI32::Line { p0, p1 } => {
            let mid = ((p0.0 + p1.0) / 2, (p0.1 + p1.1) / 2);
            (
                QuadEdgeI32::Line { p0, p1: mid },
                QuadEdgeI32::Line { p0: mid, p1 },
            )
        }
        QuadEdgeI32::Quad { p0, ctrl, p1 } => {
            let q0 = ((p0.0 + ctrl.0) / 2, (p0.1 + ctrl.1) / 2);
            let q1 = ((ctrl.0 + p1.0) / 2, (ctrl.1 + p1.1) / 2);
            let mid = ((q0.0 + q1.0) / 2, (q0.1 + q1.1) / 2);
            (
                QuadEdgeI32::Quad {
                    p0,
                    ctrl: q0,
                    p1: mid,
                },
                QuadEdgeI32::Quad {
                    p0: mid,
                    ctrl: q1,
                    p1,
                },
            )
        }
    };
    edges[idx] = first;
    edges.insert(idx + 1, second);
}

fn pair_morph_fill(s: &SwfFillStyle, e: &SwfFillStyle) -> MorphFillStyle {
    match (s, e) {
        (SwfFillStyle::Solid(sc), SwfFillStyle::Solid(ec)) => MorphFillStyle::Solid {
            start_color: *sc,
            end_color: *ec,
        },
        (
            SwfFillStyle::LinearGradient {
                matrix: sm,
                spread,
                interpolation,
                stops: ss,
            },
            SwfFillStyle::LinearGradient {
                matrix: em,
                stops: es,
                ..
            },
        ) => MorphFillStyle::LinearGradient {
            start_matrix: *sm,
            end_matrix: *em,
            spread: *spread,
            interpolation: *interpolation,
            stops: pair_morph_stops(ss, es),
        },
        (
            SwfFillStyle::RadialGradient {
                matrix: sm,
                spread,
                interpolation,
                stops: ss,
            },
            SwfFillStyle::RadialGradient {
                matrix: em,
                stops: es,
                ..
            },
        ) => MorphFillStyle::RadialGradient {
            start_matrix: *sm,
            end_matrix: *em,
            spread: *spread,
            interpolation: *interpolation,
            stops: pair_morph_stops(ss, es),
        },
        (
            SwfFillStyle::FocalGradient {
                matrix: sm,
                spread,
                interpolation,
                stops: ss,
                focal_point: sf,
            },
            SwfFillStyle::FocalGradient {
                matrix: em,
                stops: es,
                focal_point: ef,
                ..
            },
        ) => MorphFillStyle::FocalGradient {
            start_matrix: *sm,
            end_matrix: *em,
            spread: *spread,
            interpolation: *interpolation,
            stops: pair_morph_stops(ss, es),
            start_focal_point: *sf,
            end_focal_point: *ef,
        },
        (
            SwfFillStyle::Bitmap {
                bitmap_id,
                matrix: sm,
                repeat,
                smoothed,
            },
            SwfFillStyle::Bitmap { matrix: em, .. },
        ) => MorphFillStyle::Bitmap {
            bitmap_id: *bitmap_id,
            start_matrix: *sm,
            end_matrix: *em,
            repeat: *repeat,
            smoothed: *smoothed,
        },
        _ => {
            let sc = match s {
                SwfFillStyle::Solid(c) => *c,
                _ => Rgba::OPAQUE_BLACK,
            };
            let ec = match e {
                SwfFillStyle::Solid(c) => *c,
                _ => sc,
            };
            MorphFillStyle::Solid {
                start_color: sc,
                end_color: ec,
            }
        }
    }
}

fn pair_morph_stops(s: &[SwfGradientStop], e: &[SwfGradientStop]) -> Vec<MorphGradientStop> {
    let n = s.len().max(e.len()).clamp(1, 15);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = s
            .get(i)
            .or_else(|| s.last())
            .copied()
            .unwrap_or(SwfGradientStop {
                ratio: 0,
                color: Rgba::OPAQUE_BLACK,
            });
        let b = e.get(i).or_else(|| e.last()).copied().unwrap_or(a);
        out.push(MorphGradientStop {
            start_ratio: a.ratio,
            start_color: a.color,
            end_ratio: b.ratio,
            end_color: b.color,
        });
    }
    out
}

fn pair_morph_line(s: &SwfLineStyle, e: &SwfLineStyle) -> MorphLineStyle {
    MorphLineStyle {
        start_width: s.width,
        end_width: e.width,
        start_cap: s.start_cap,
        end_cap: s.end_cap,
        join: s.join,
        miter_limit: s.miter_limit,
        no_hscale: s.no_hscale,
        no_vscale: s.no_vscale,
        pixel_hinting: s.pixel_hinting,
        no_close: s.no_close,
        has_fill_flag: s.has_fill_flag || e.has_fill_flag,
        fill: pair_morph_fill(&s.fill, &e.fill),
    }
}

/// Compiles a [`VgEditTextSpec`] into a [`DefineEditTextTag`].
pub fn emit_edit_text_spec(char_id: CharacterId, spec: &VgEditTextSpec) -> DefineEditTextTag {
    let (font_id, font_class) = match &spec.font_ref {
        Some(VgFontRef::Embedded { char_id: fid }) => (Some(*fid), None),
        Some(VgFontRef::FontClass { class_name }) => (None, Some(SwfString::from_utf8(class_name))),
        Some(VgFontRef::Device { name }) => (None, Some(SwfString::from_utf8(name))),
        None => (None, None),
    };
    let font_height = if font_id.is_some() || font_class.is_some() {
        Some((spec.font_size_px.max(1.0) * 20.0).round().clamp(1.0, 65535.0) as u16)
    } else {
        None
    };

    let has_layout = spec.align != TextAlign::Left
        || spec.left_margin_px != 0.0
        || spec.right_margin_px != 0.0
        || spec.indent_px != 0.0
        || spec.leading_px != 0.0;

    let layout = has_layout.then(|| EditTextLayout {
        align: spec.align.to_u8(),
        left_margin: (spec.left_margin_px.max(0.0) * 20.0)
            .round()
            .clamp(0.0, 65535.0) as u16,
        right_margin: (spec.right_margin_px.max(0.0) * 20.0)
            .round()
            .clamp(0.0, 65535.0) as u16,
        indent: (spec.indent_px.max(0.0) * 20.0).round().clamp(0.0, 65535.0) as u16,
        leading: (spec.leading_px * 20.0).round().clamp(-32768.0, 32767.0) as i16,
    });

    DefineEditTextTag {
        id: char_id,
        bounds: spec.bounds_px.to_rect_twips(),
        word_wrap: spec.word_wrap,
        multiline: spec.multiline,
        password: spec.password,
        read_only: spec.read_only,
        auto_size: spec.auto_size,
        no_select: !spec.selectable,
        border: spec.border,
        was_static: false,
        html: spec.html,
        use_outlines: spec.use_outlines,
        font_id,
        font_class,
        font_height,
        text_color: spec.color.map(|c| c.0),
        max_length: spec.max_length,
        layout,
        variable_name: spec
            .variable_name
            .as_deref()
            .map(SwfString::from_utf8)
            .unwrap_or_else(SwfString::empty),
        initial_text: spec.initial_text.as_deref().map(SwfString::from_utf8),
    }
}

/// Compiles a [`VgButtonSpec`] into a [`DefineButton2Tag`] plus any auto-synthesized `hit` shape.
///
/// **AI-Friendly Auto-Hit Rule (`docs/spec/04` §2.1)**:
/// Whenever `spec.hit` is omitted/empty and `spec.up` is non-empty:
/// 1. Computes the union bounding box of `spec.up` children using `resolve_child_bounds`;
/// 2. If non-empty bounds are known, allocates a new `CharacterId` via `alloc_char_id`, synthesizes
///    a solid rectangular `DefineShapeTag` covering that union box, returns it in `helper_shapes`,
///    and attaches a `ButtonRecord2` with `flags = 0x08` (`ButtonStateHitTest`);
/// 3. If no child bounds could be resolved, reuses `spec.up` children directly in the `0x08` hit
///    state so the compiled button is guaranteed to remain clickable.
pub fn compile_button_spec(
    button_id: CharacterId,
    spec: &VgButtonSpec,
    existing_actions: Vec<ButtonCondAction>,
    resolve_child_bounds: impl Fn(CharacterId) -> Option<Rect>,
    mut alloc_char_id: impl FnMut() -> CharacterId,
) -> Result<CompiledButton, VgError> {
    let mut helper_shapes: Vec<DefineShapeTag> = Vec::new();
    let mut effective_hit: Vec<VgButtonChild> = spec.hit.clone();

    if effective_hit.is_empty() && !spec.up.is_empty() {
        let mut union_rect: Option<Rect> = None;
        for ch in &spec.up {
            if let Some(cb) = resolve_child_bounds(ch.character_id) {
                let tb = transform_rect(&ch.matrix, cb);
                union_rect = Some(union_rect.map_or(tb, |acc| acc.union(tb)));
            }
        }
        if let Some(hit_rect) = union_rect.filter(|r| !r.is_empty()) {
            let hit_shape_id = alloc_char_id();
            let hit_px = hit_rect.to_px();
            let hit_vg = VgShapeSpec {
                coordinate_unit: CoordUnit::Px,
                scaling_grid: None,
                uses_non_scaling_strokes: false,
                uses_fill_winding: false,
                layers: vec![VgLayer {
                    fill: Some(VgFill::Solid {
                        color: RgbaHex(Rgba::new(0, 0, 0, 255)),
                    }),
                    stroke: None,
                    primitives: vec![VgPrimitive::Rect {
                        x: hit_px.x,
                        y: hit_px.y,
                        w: hit_px.w,
                        h: hit_px.h,
                        rx: 0.0,
                        ry: 0.0,
                    }],
                }],
            };
            let emitted = emit_shape_spec(hit_shape_id, &hit_vg, &ShapeEmitOptions::default())?;
            helper_shapes.push(emitted.tag);
            effective_hit.push(VgButtonChild {
                depth: 1,
                character_id: hit_shape_id,
                matrix: Matrix2D::IDENTITY,
                color_transform: ColorTransform::IDENTITY,
                filters: Vec::new(),
                blend_mode: VgBlendMode::Normal,
            });
        } else {
            // Fallback: reuse `up` state geometry directly in `hit` state
            effective_hit = spec.up.clone();
        }
    }

    // Coalesce identical records across (up=0x01, over=0x02, down=0x04, hit=0x08)
    let mut records: Vec<ButtonRecord2> = Vec::new();
    let state_lists: [(u8, &[VgButtonChild]); 4] = [
        (0x01, &spec.up),
        (0x02, &spec.over),
        (0x04, &spec.down),
        (0x08, &effective_hit),
    ];

    for (bit, children) in state_lists {
        for ch in children {
            let filter_list: Option<Vec<SwfFilter>> = if ch.filters.is_empty() {
                None
            } else {
                Some(ch.filters.iter().map(SwfFilter::from).collect())
            };
            let blend_mode: Option<BlendMode> = if ch.blend_mode == VgBlendMode::Normal {
                None
            } else {
                Some(ch.blend_mode.into())
            };

            if let Some(existing) = records.iter_mut().find(|r| {
                r.depth == ch.depth
                    && r.character_id == ch.character_id
                    && r.matrix == ch.matrix
                    && r.color_transform == ch.color_transform
                    && r.filter_list == filter_list
                    && r.blend_mode == blend_mode
            }) {
                existing.flags |= bit;
            } else {
                let mut flags = bit;
                if filter_list.is_some() {
                    flags |= 0x10;
                }
                if blend_mode.is_some() {
                    flags |= 0x20;
                }
                records.push(ButtonRecord2 {
                    flags,
                    character_id: ch.character_id,
                    depth: ch.depth,
                    matrix: ch.matrix,
                    color_transform: ch.color_transform,
                    filter_list,
                    blend_mode,
                });
            }
        }
    }

    Ok(CompiledButton {
        button: DefineButton2Tag {
            id: button_id,
            flags: u8::from(spec.track_as_menu),
            characters: records,
            actions: existing_actions,
        },
        helper_shapes,
    })
}

fn transform_rect(m: &Matrix2D, r: Rect) -> Rect {
    let corners = [
        m.transform_point(r.x_min, r.y_min),
        m.transform_point(r.x_max, r.y_min),
        m.transform_point(r.x_min, r.y_max),
        m.transform_point(r.x_max, r.y_max),
    ];
    let mut x_min = corners[0].0.0;
    let mut x_max = corners[0].0.0;
    let mut y_min = corners[0].1.0;
    let mut y_max = corners[0].1.0;
    for &(x, y) in &corners[1..] {
        x_min = x_min.min(x.0);
        x_max = x_max.max(x.0);
        y_min = y_min.min(y.0);
        y_max = y_max.max(y.0);
    }
    Rect::new(Twips(x_min), Twips(x_max), Twips(y_min), Twips(y_max))
}
