//! Reading direction (`ShapeExtractor`, `MorphExtractor`, `EditTextExtractor`, `ButtonExtractor`):
//! converts SWF `DefineShape1..4` planar winged-edge meshes into clean, non-self-crossing
//! `Afdec-VG` closed outer+hole contours and chained stroke paths (`docs/spec/04` §1.2).

use crate::approx::{PointF64, QuadEdgeI32};
use crate::error::VgError;
use crate::spec::*;
use crate::swf_shape::*;
use afdec_core::{ColorTransform, Rect, RectPx, Rgba, RgbaHex, Twips};
use afdec_swf::tag::{
    DefineButton2Tag, DefineButtonTag, DefineEditTextTag, DefineMorphShapeTag, DefineShapeTag,
};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::fmt::Write;

/// A single closed planar ring of integer-twip edges with exact signed area and tight bounds.
#[derive(Debug, Clone)]
pub struct ExtractedRing {
    pub edges: Vec<QuadEdgeI32>,
    pub signed_area_2x: f64,
    pub bounds: Rect,
}

/// Extracted outer contour paired with its direct inner hole contours (normalized: Outer = CW, Hole = CCW).
#[derive(Debug, Clone)]
pub struct ContourWithHoles {
    pub outer: Vec<QuadEdgeI32>,
    pub holes: Vec<Vec<QuadEdgeI32>>,
}

/// Extracts a [`VgShapeSpec`] from a [`DefineShapeTag`] (plus optional `DefineScalingGrid` splitter).
pub fn extract_shape_spec(
    tag: &DefineShapeTag,
    raw_swf: &[u8],
    scaling_grid_twips: Option<Rect>,
    unit: CoordUnit,
) -> Result<VgShapeSpec, VgError> {
    let swf_shape = decode_shape_with_style(tag.shape_with_style.as_slice(raw_swf), tag.version)?;
    let flags = tag.shape4_flags.unwrap_or(0);
    let uses_fill_winding = (flags & 0x04) != 0;
    let uses_non_scaling_strokes = (flags & 0x02) != 0;

    let layers = extract_layers_from_swf_shape(&swf_shape, uses_fill_winding, unit);
    Ok(VgShapeSpec {
        coordinate_unit: unit,
        scaling_grid: scaling_grid_twips.map(RectPx::from_rect_twips),
        uses_non_scaling_strokes,
        uses_fill_winding,
        layers,
    })
}

/// Extracts [`VgLayer`]s directly from an already-decoded [`SwfShapeWithStyle`].
pub fn extract_layers_from_swf_shape(
    shape: &SwfShapeWithStyle,
    uses_fill_winding: bool,
    unit: CoordUnit,
) -> Vec<VgLayer> {
    let groups = split_into_draw_groups(shape);
    let mut layers = Vec::new();

    for group in groups {
        // 1. All filled regions in this Draw Group (rendered before strokes per SWF specification)
        let mut fill_buckets: BTreeMap<usize, Vec<QuadEdgeI32>> = BTreeMap::new();
        let mut stroke_buckets: Vec<(usize, QuadEdgeI32)> = Vec::new();

        for ge in &group.edges {
            if ge.edge.is_degenerate() {
                continue;
            }
            if ge.fill1 > 0 && ge.fill1 != ge.fill0 && ge.fill1 <= group.fill_styles.len() {
                fill_buckets.entry(ge.fill1).or_default().push(ge.edge);
            }
            if ge.fill0 > 0 && ge.fill0 != ge.fill1 && ge.fill0 <= group.fill_styles.len() {
                fill_buckets
                    .entry(ge.fill0)
                    .or_default()
                    .push(ge.edge.reversed());
            }
            if ge.line > 0 && ge.line <= group.line_styles.len() {
                stroke_buckets.push((ge.line, ge.edge));
            }
        }

        for (fill_idx, half_edges) in fill_buckets {
            let rings = extract_closed_rings_from_half_edges(&half_edges);
            let grouped = build_outer_hole_tree(rings, uses_fill_winding);
            if grouped.is_empty() {
                continue;
            }
            let vg_fill = swf_fill_to_vg(&group.fill_styles[fill_idx - 1]);
            let mut primitives = Vec::with_capacity(grouped.len());
            for ch in grouped {
                let d = format_contour_with_holes_svg(&ch, unit);
                if !d.is_empty() {
                    primitives.push(VgPrimitive::Path { d });
                }
            }
            if !primitives.is_empty() {
                layers.push(VgLayer {
                    fill: Some(vg_fill),
                    stroke: None,
                    primitives,
                });
            }
        }

        // 2. All strokes in this Draw Group (chained into continuous open/closed polylines/polycurves)
        if !stroke_buckets.is_empty() {
            let mut stroke_by_style: BTreeMap<usize, Vec<QuadEdgeI32>> = BTreeMap::new();
            for (line_idx, edge) in stroke_buckets {
                stroke_by_style.entry(line_idx).or_default().push(edge);
            }
            for (line_idx, edges) in stroke_by_style {
                let chains = chain_stroke_edges(&edges);
                let swf_line = &group.line_styles[line_idx - 1];
                let d = format_stroke_chains_svg(&chains, !swf_line.no_close, unit);
                if !d.is_empty() {
                    let vg_stroke = swf_line_to_vg(swf_line);
                    layers.push(VgLayer {
                        fill: None,
                        stroke: Some(vg_stroke),
                        primitives: vec![VgPrimitive::Path { d }],
                    });
                }
            }
        }
    }

    layers
}

/// Extracts closed fill contours from a plain SWF glyph `SHAPE` (`DefineFont`/`DefineFont2/3`).
pub fn extract_glyph_contours(glyph_bytes: &[u8]) -> Result<Vec<ContourWithHoles>, VgError> {
    let shape = decode_plain_shape(glyph_bytes)?;
    let mut pen = (0i32, 0i32);
    let mut fill0: u32 = 0;
    let mut fill1: u32 = 0;
    let mut half_edges: Vec<QuadEdgeI32> = Vec::new();

    for rec in &shape.records {
        match rec {
            ShapeRecord::StyleChange(sc) => {
                if let Some((mx, my)) = sc.move_to {
                    pen = (mx, my);
                }
                if let Some(f0) = sc.fill_style_0 {
                    fill0 = f0;
                }
                if let Some(f1) = sc.fill_style_1 {
                    fill1 = f1;
                }
            }
            ShapeRecord::StraightEdge { dx, dy } => {
                let next = (pen.0 + dx, pen.1 + dy);
                let edge = QuadEdgeI32::Line { p0: pen, p1: next };
                if !edge.is_degenerate() {
                    if fill1 > 0 && fill1 != fill0 {
                        half_edges.push(edge);
                    }
                    if fill0 > 0 && fill0 != fill1 {
                        half_edges.push(edge.reversed());
                    }
                }
                pen = next;
            }
            ShapeRecord::CurvedEdge {
                control_dx,
                control_dy,
                anchor_dx,
                anchor_dy,
            } => {
                let ctrl = (pen.0 + control_dx, pen.1 + control_dy);
                let next = (ctrl.0 + anchor_dx, ctrl.1 + anchor_dy);
                let edge = QuadEdgeI32::Quad {
                    p0: pen,
                    ctrl,
                    p1: next,
                };
                if !edge.is_degenerate() {
                    if fill1 > 0 && fill1 != fill0 {
                        half_edges.push(edge);
                    }
                    if fill0 > 0 && fill0 != fill1 {
                        half_edges.push(edge.reversed());
                    }
                }
                pen = next;
            }
        }
    }

    let rings = extract_closed_rings_from_half_edges(&half_edges);
    // SWF v19 DefineFont/2/3 glyph contours strictly use Non-Zero Winding Rule.
    Ok(build_outer_hole_tree(rings, true))
}

// ============================================================================
// Step 1: Draw Group Splitting
// ============================================================================

struct GroupEdge {
    edge: QuadEdgeI32,
    fill0: usize,
    fill1: usize,
    line: usize,
}

struct DrawGroup {
    fill_styles: Vec<SwfFillStyle>,
    line_styles: Vec<SwfLineStyle>,
    edges: Vec<GroupEdge>,
}

fn split_into_draw_groups(shape: &SwfShapeWithStyle) -> Vec<DrawGroup> {
    let mut groups = Vec::new();
    let mut cur = DrawGroup {
        fill_styles: shape.fill_styles.clone(),
        line_styles: shape.line_styles.clone(),
        edges: Vec::new(),
    };

    let mut pen = (0i32, 0i32);
    let mut fill0: usize = 0;
    let mut fill1: usize = 0;
    let mut line: usize = 0;

    for rec in &shape.records {
        match rec {
            ShapeRecord::StyleChange(sc) => {
                if let Some((ref new_fills, ref new_lines)) = sc.new_styles {
                    if !cur.edges.is_empty() {
                        groups.push(cur);
                    }
                    cur = DrawGroup {
                        fill_styles: new_fills.clone(),
                        line_styles: new_lines.clone(),
                        edges: Vec::new(),
                    };
                    fill0 = sc.fill_style_0.map(|v| v as usize).unwrap_or(0);
                    fill1 = sc.fill_style_1.map(|v| v as usize).unwrap_or(0);
                    line = sc.line_style.map(|v| v as usize).unwrap_or(0);
                } else {
                    if let Some(f0) = sc.fill_style_0 {
                        fill0 = f0 as usize;
                    }
                    if let Some(f1) = sc.fill_style_1 {
                        fill1 = f1 as usize;
                    }
                    if let Some(ls) = sc.line_style {
                        line = ls as usize;
                    }
                }
                if let Some((mx, my)) = sc.move_to {
                    pen = (mx, my);
                }
            }
            ShapeRecord::StraightEdge { dx, dy } => {
                let next = (pen.0.saturating_add(*dx), pen.1.saturating_add(*dy));
                cur.edges.push(GroupEdge {
                    edge: QuadEdgeI32::Line { p0: pen, p1: next },
                    fill0,
                    fill1,
                    line,
                });
                pen = next;
            }
            ShapeRecord::CurvedEdge {
                control_dx,
                control_dy,
                anchor_dx,
                anchor_dy,
            } => {
                let ctrl = (
                    pen.0.saturating_add(*control_dx),
                    pen.1.saturating_add(*control_dy),
                );
                let next = (
                    ctrl.0.saturating_add(*anchor_dx),
                    ctrl.1.saturating_add(*anchor_dy),
                );
                cur.edges.push(GroupEdge {
                    edge: QuadEdgeI32::Quad {
                        p0: pen,
                        ctrl,
                        p1: next,
                    },
                    fill0,
                    fill1,
                    line,
                });
                pen = next;
            }
        }
    }

    if !cur.edges.is_empty() {
        groups.push(cur);
    }
    groups
}

// ============================================================================
// Step 2 & 3: Directed Half-Edge Graph + Minimum Right-Turn Polar Loop Extraction
// ============================================================================

/// Extracts simple closed rings from directed half-edges (interior on RIGHT in Y-down screen space)
/// using minimum right-turn tangent polar angle sorting at multi-degree vertices.
pub fn extract_closed_rings_from_half_edges(edges: &[QuadEdgeI32]) -> Vec<ExtractedRing> {
    if edges.is_empty() {
        return Vec::new();
    }

    // Build outgoing adjacency index keyed by start vertex `(x, y)`
    let mut outgoing: FxHashMap<(i32, i32), Vec<usize>> = FxHashMap::default();
    for (idx, e) in edges.iter().enumerate() {
        if !e.is_degenerate() {
            outgoing.entry(e.start()).or_default().push(idx);
        }
    }

    let mut used = vec![false; edges.len()];
    let mut rings = Vec::new();

    for start_idx in 0..edges.len() {
        if used[start_idx] || edges[start_idx].is_degenerate() {
            continue;
        }
        used[start_idx] = true;
        let first_edge = edges[start_idx];
        let start_vertex = first_edge.start();
        let mut chain = vec![first_edge];
        let mut prev_edge = first_edge;

        // Safety bound prevents any infinite loop on pathological graphs
        let max_steps = edges.len().saturating_add(1);
        for _ in 0..max_steps {
            let cur_v = prev_edge.end();
            if cur_v == start_vertex {
                break;
            }

            let next_idx = pick_next_half_edge(cur_v, prev_edge, edges, &outgoing, &used)
                .or_else(|| pick_snapped_half_edge(cur_v, edges, &used, 2));

            let Some(nidx) = next_idx else {
                break;
            };
            used[nidx] = true;
            let next_edge = edges[nidx];
            // If we snapped across a tiny <= 2 twip wild-SWF gap, stitch the gap cleanly
            if next_edge.start() != cur_v {
                chain.push(QuadEdgeI32::Line {
                    p0: cur_v,
                    p1: next_edge.start(),
                });
            }
            chain.push(next_edge);
            prev_edge = next_edge;
        }

        // Close tiny residual wild-SWF gaps if needed
        let end_v = prev_edge.end();
        if end_v != start_vertex && (chain.len() >= 2 || matches!(chain[0], QuadEdgeI32::Quad { .. }))
        {
            chain.push(QuadEdgeI32::Line {
                p0: end_v,
                p1: start_vertex,
            });
        }

        if let Some(ring) = finalize_ring(chain) {
            rings.push(ring);
        }
    }

    rings
}

/// Incoming backward tangent vector pointing FROM `cur_v` back along `e_in`.
#[inline]
fn incoming_backward_tangent(e_in: QuadEdgeI32) -> (f64, f64) {
    match e_in {
        QuadEdgeI32::Line { p0, p1 } => (f64::from(p0.0 - p1.0), f64::from(p0.1 - p1.1)),
        QuadEdgeI32::Quad { p0, ctrl, p1 } => {
            if ctrl != p1 {
                (f64::from(ctrl.0 - p1.0), f64::from(ctrl.1 - p1.1))
            } else {
                (f64::from(p0.0 - p1.0), f64::from(p0.1 - p1.1))
            }
        }
    }
}

/// Outgoing departure tangent vector pointing FROM `cur_v` out along `e_out`.
#[inline]
fn outgoing_forward_tangent(e_out: QuadEdgeI32) -> ((f64, f64), (f64, f64)) {
    match e_out {
        QuadEdgeI32::Line { p0, p1 } => {
            let v = (f64::from(p1.0 - p0.0), f64::from(p1.1 - p0.1));
            (v, v)
        }
        QuadEdgeI32::Quad { p0, ctrl, p1 } => {
            let chord = (f64::from(p1.0 - p0.0), f64::from(p1.1 - p0.1));
            let tan = if ctrl != p0 {
                (f64::from(ctrl.0 - p0.0), f64::from(ctrl.1 - p0.1))
            } else {
                chord
            };
            (tan, chord)
        }
    }
}

/// Right-turn sweep angle in `(0, 2*PI]` from backward ray `b` to forward ray `f` in Y-down space.
#[inline]
fn right_turn_angle_ydown(b: (f64, f64), f: (f64, f64)) -> f64 {
    let cross = b.0 * f.1 - b.1 * f.0;
    let dot = b.0 * f.0 + b.1 * f.1;
    let mut angle = (-cross).atan2(dot); // (-PI, PI]
    if angle <= 1e-12 {
        angle += std::f64::consts::TAU;
    }
    angle
}

fn pick_next_half_edge(
    cur_v: (i32, i32),
    prev_edge: QuadEdgeI32,
    edges: &[QuadEdgeI32],
    outgoing: &FxHashMap<(i32, i32), Vec<usize>>,
    used: &[bool],
) -> Option<usize> {
    let candidates = outgoing.get(&cur_v)?;
    let mut best: Option<(usize, f64, f64)> = None;
    let mut avail_count = 0usize;
    let mut single_idx = 0usize;

    for &idx in candidates {
        if !used[idx] {
            avail_count += 1;
            single_idx = idx;
        }
    }
    if avail_count == 0 {
        return None;
    }
    if avail_count == 1 {
        return Some(single_idx);
    }

    let b = incoming_backward_tangent(prev_edge);
    for &idx in candidates {
        if used[idx] {
            continue;
        }
        let (f_tan, f_chord) = outgoing_forward_tangent(edges[idx]);
        let primary = right_turn_angle_ydown(b, f_tan);
        let secondary = right_turn_angle_ydown(b, f_chord);
        let better = match best {
            None => true,
            Some((_, best_p, best_s)) => {
                primary + 1e-9 < best_p
                    || ((primary - best_p).abs() <= 1e-9 && secondary < best_s)
            }
        };
        if better {
            best = Some((idx, primary, secondary));
        }
    }
    best.map(|(idx, _, _)| idx)
}

fn pick_snapped_half_edge(
    cur_v: (i32, i32),
    edges: &[QuadEdgeI32],
    used: &[bool],
    max_dist_twips: i32,
) -> Option<usize> {
    let max_d2 = i64::from(max_dist_twips) * i64::from(max_dist_twips);
    let mut best: Option<(usize, i64)> = None;
    for (idx, e) in edges.iter().enumerate() {
        if used[idx] || e.is_degenerate() {
            continue;
        }
        let s = e.start();
        let dx = i64::from(s.0) - i64::from(cur_v.0);
        let dy = i64::from(s.1) - i64::from(cur_v.1);
        let d2 = dx * dx + dy * dy;
        if d2 <= max_d2 && best.map_or(true, |(_, bd2)| d2 < bd2) {
            best = Some((idx, d2));
        }
    }
    best.map(|(idx, _)| idx)
}

fn finalize_ring(edges: Vec<QuadEdgeI32>) -> Option<ExtractedRing> {
    if edges.is_empty() {
        return None;
    }
    let mut area2 = 0.0f64;
    let mut bounds = edges[0].tight_bounds();
    for &e in &edges {
        area2 += e.signed_area_2x();
        bounds = bounds.union(e.tight_bounds());
    }
    if area2.abs() < 0.5 {
        return None;
    }
    Some(ExtractedRing {
        edges,
        signed_area_2x: area2,
        bounds,
    })
}

// ============================================================================
// Step 4: Exact Analytical Signed Area & Ray-Cast Outer/Hole Containment Tree
// ============================================================================

/// Builds normalized `OuterContour -> Vec<HoleContour>` groups (Outer = CW, Hole = CCW).
pub fn build_outer_hole_tree(
    rings: Vec<ExtractedRing>,
    uses_fill_winding: bool,
) -> Vec<ContourWithHoles> {
    let n = rings.len();
    if n == 0 {
        return Vec::new();
    }

    // Pick a stable sample point on the longest edge midpoint of each ring (avoids shared pinch vertices)
    let samples: Vec<PointF64> = rings
        .iter()
        .map(|r| {
            let best_edge = r
                .edges
                .iter()
                .max_by(|a, b| {
                    let la = edge_chord_sq(**a);
                    let lb = edge_chord_sq(**b);
                    la.cmp(&lb)
                })
                .copied()
                .unwrap_or(r.edges[0]);
            best_edge.eval(0.5)
        })
        .collect();

    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut depth: Vec<usize> = vec![0; n];
    let mut winding_outside: Vec<i32> = vec![0; n];

    for i in 0..n {
        let mut best_parent: Option<(usize, f64)> = None;
        let sample_i = samples[i];
        let area_i = rings[i].signed_area_2x.abs();

        for j in 0..n {
            if i == j {
                continue;
            }
            let area_j = rings[j].signed_area_2x.abs();
            if area_j <= area_i + 0.5 {
                continue;
            }
            if !rect_contains_rect(rings[j].bounds, rings[i].bounds) {
                continue;
            }
            let w = ring_winding_number(&rings[j].edges, sample_i);
            let inside = if uses_fill_winding {
                w != 0
            } else {
                (w & 1) != 0
            };
            if inside {
                depth[i] += 1;
                winding_outside[i] += w;
                if best_parent.map_or(true, |(_, pa)| area_j < pa) {
                    best_parent = Some((j, area_j));
                }
            }
        }
        parent[i] = best_parent.map(|(idx, _)| idx);
    }

    let is_hole: Vec<bool> = (0..n)
        .map(|i| {
            if uses_fill_winding {
                let own_sign = if rings[i].signed_area_2x >= 0.0 { 1 } else { -1 };
                winding_outside[i] != 0 && (winding_outside[i] + own_sign == 0)
            } else {
                (depth[i] % 2) == 1
            }
        })
        .collect();

    let mut outer_map: FxHashMap<usize, usize> = FxHashMap::default();
    let mut out: Vec<ContourWithHoles> = Vec::new();

    for i in 0..n {
        if !is_hole[i] {
            let edges = orient_ring_edges(&rings[i].edges, rings[i].signed_area_2x, true);
            let out_idx = out.len();
            outer_map.insert(i, out_idx);
            out.push(ContourWithHoles {
                outer: edges,
                holes: Vec::new(),
            });
        }
    }

    for i in 0..n {
        if is_hole[i] {
            let hole_edges = orient_ring_edges(&rings[i].edges, rings[i].signed_area_2x, false);
            if let Some(p_idx) = parent[i] {
                if let Some(&out_idx) = outer_map.get(&p_idx) {
                    out[out_idx].holes.push(hole_edges);
                    continue;
                }
            }
            // Fallback: orphan hole promoted to CW outer so nothing is silently lost
            let cw_edges = orient_ring_edges(&rings[i].edges, rings[i].signed_area_2x, true);
            out.push(ContourWithHoles {
                outer: cw_edges,
                holes: Vec::new(),
            });
        }
    }

    out
}

#[inline]
fn edge_chord_sq(e: QuadEdgeI32) -> i64 {
    let a = e.start();
    let b = e.end();
    let dx = i64::from(b.0) - i64::from(a.0);
    let dy = i64::from(b.1) - i64::from(a.1);
    dx * dx + dy * dy
}

#[inline]
fn rect_contains_rect(outer: Rect, inner: Rect) -> bool {
    outer.x_min.0 <= inner.x_min.0
        && outer.x_max.0 >= inner.x_max.0
        && outer.y_min.0 <= inner.y_min.0
        && outer.y_max.0 >= inner.y_max.0
}

fn orient_ring_edges(edges: &[QuadEdgeI32], signed_area_2x: f64, want_cw: bool) -> Vec<QuadEdgeI32> {
    let is_cw = signed_area_2x >= 0.0;
    if is_cw == want_cw {
        edges.to_vec()
    } else {
        edges.iter().rev().map(|e| e.reversed()).collect()
    }
}

/// Computes exact winding number of closed quadratic-Bézier ring `edges` around point `pt`
/// using `+X` horizontal ray intersection on y-monotonic sub-segments.
pub fn ring_winding_number(edges: &[QuadEdgeI32], pt: PointF64) -> i32 {
    let mut winding = 0i32;
    for &e in edges {
        match e {
            QuadEdgeI32::Line { p0, p1 } => {
                winding += monotonic_line_winding(
                    PointF64::new(f64::from(p0.0), f64::from(p0.1)),
                    PointF64::new(f64::from(p1.0), f64::from(p1.1)),
                    pt,
                );
            }
            QuadEdgeI32::Quad { p0, ctrl, p1 } => {
                let a = PointF64::new(f64::from(p0.0), f64::from(p0.1));
                let c = PointF64::new(f64::from(ctrl.0), f64::from(ctrl.1));
                let b = PointF64::new(f64::from(p1.0), f64::from(p1.1));
                // Split at vertical extremum t* if strictly inside (0, 1)
                let denom = a.y - 2.0 * c.y + b.y;
                if denom.abs() > 1e-12 {
                    let t_ext = (a.y - c.y) / denom;
                    if t_ext > 1e-9 && t_ext < 1.0 - 1e-9 {
                        let q0 = a.lerp(c, t_ext);
                        let q1 = c.lerp(b, t_ext);
                        let m = q0.lerp(q1, t_ext);
                        winding += monotonic_quad_winding(a, q0, m, pt);
                        winding += monotonic_quad_winding(m, q1, b, pt);
                        continue;
                    }
                }
                winding += monotonic_quad_winding(a, c, b, pt);
            }
        }
    }
    winding
}

#[inline]
fn monotonic_line_winding(a: PointF64, b: PointF64, pt: PointF64) -> i32 {
    let (dir, y_lo, y_hi) = if a.y < b.y {
        (1, a.y, b.y)
    } else if b.y < a.y {
        (-1, b.y, a.y)
    } else {
        return 0;
    };
    if pt.y < y_lo || pt.y >= y_hi {
        return 0;
    }
    let t = (pt.y - a.y) / (b.y - a.y);
    let x_hit = a.x + (b.x - a.x) * t;
    if x_hit > pt.x {
        dir
    } else {
        0
    }
}

fn monotonic_quad_winding(a: PointF64, c: PointF64, b: PointF64, pt: PointF64) -> i32 {
    let (dir, y_lo, y_hi) = if a.y < b.y {
        (1, a.y, b.y)
    } else if b.y < a.y {
        (-1, b.y, a.y)
    } else {
        return 0;
    };
    if pt.y < y_lo || pt.y >= y_hi {
        return 0;
    }

    // Solve (a.y - 2*c.y + b.y) * t^2 + 2*(c.y - a.y) * t + (a.y - pt.y) = 0 for unique t in [0, 1]
    let qa = a.y - 2.0 * c.y + b.y;
    let qb = 2.0 * (c.y - a.y);
    let qc = a.y - pt.y;
    let t = if qa.abs() < 1e-12 {
        if qb.abs() < 1e-12 {
            return 0;
        }
        (-qc / qb).clamp(0.0, 1.0)
    } else {
        let disc = (qb * qb - 4.0 * qa * qc).max(0.0).sqrt();
        let t1 = (-qb + disc) / (2.0 * qa);
        let t2 = (-qb - disc) / (2.0 * qa);
        if (-1e-7..=1.0 + 1e-7).contains(&t1) {
            t1.clamp(0.0, 1.0)
        } else {
            t2.clamp(0.0, 1.0)
        }
    };

    let mt = 1.0 - t;
    let x_hit = mt * mt * a.x + 2.0 * mt * t * c.x + t * t * b.x;
    if x_hit > pt.x {
        dir
    } else {
        0
    }
}

// ============================================================================
// Stroke Chaining & SVG Path Formatting
// ============================================================================

fn chain_stroke_edges(edges: &[QuadEdgeI32]) -> Vec<Vec<QuadEdgeI32>> {
    let clean: Vec<QuadEdgeI32> = edges
        .iter()
        .copied()
        .filter(|e| !e.is_degenerate())
        .collect();
    if clean.is_empty() {
        return Vec::new();
    }

    // Build undirected vertex adjacency so out-of-order / reversed planar SWF stroke edges
    // stitch back into continuous polylines and closed loops (preserving miter/round joins).
    let mut adj: FxHashMap<(i32, i32), Vec<usize>> = FxHashMap::default();
    for (idx, e) in clean.iter().enumerate() {
        adj.entry(e.start()).or_default().push(idx);
        if e.end() != e.start() {
            adj.entry(e.end()).or_default().push(idx);
        }
    }

    let mut used = vec![false; clean.len()];
    let mut chains: Vec<Vec<QuadEdgeI32>> = Vec::new();

    for seed in 0..clean.len() {
        if used[seed] {
            continue;
        }
        used[seed] = true;
        let mut deque = std::collections::VecDeque::new();
        deque.push_back(clean[seed]);

        // Extend forward from tail
        loop {
            let tail = deque.back().unwrap().end();
            let head = deque.front().unwrap().start();
            if deque.len() >= 2 && tail == head {
                break;
            }
            let next_opt = adj.get(&tail).and_then(|list| {
                list.iter().copied().find(|&idx| !used[idx])
            });
            let Some(nidx) = next_opt else {
                break;
            };
            used[nidx] = true;
            let cand = clean[nidx];
            if cand.start() == tail {
                deque.push_back(cand);
            } else {
                deque.push_back(cand.reversed());
            }
        }

        // Extend backward from head if still open
        loop {
            let tail = deque.back().unwrap().end();
            let head = deque.front().unwrap().start();
            if deque.len() >= 2 && tail == head {
                break;
            }
            let prev_opt = adj.get(&head).and_then(|list| {
                list.iter().copied().find(|&idx| !used[idx])
            });
            let Some(pidx) = prev_opt else {
                break;
            };
            used[pidx] = true;
            let cand = clean[pidx];
            if cand.end() == head {
                deque.push_front(cand);
            } else {
                deque.push_front(cand.reversed());
            }
        }

        chains.push(deque.into_iter().collect());
    }
    chains
}

pub(crate) fn format_coord(twips: i32, unit: CoordUnit) -> String {
    match unit {
        CoordUnit::Twips => twips.to_string(),
        CoordUnit::Px => {
            if twips % 20 == 0 {
                (twips / 20).to_string()
            } else {
                let s = format!("{:.2}", f64::from(twips) / 20.0);
                let trimmed = s.trim_end_matches('0').trim_end_matches('.');
                if trimmed == "-0" {
                    "0".to_owned()
                } else {
                    trimmed.to_owned()
                }
            }
        }
    }
}

fn append_subpath_svg(out: &mut String, edges: &[QuadEdgeI32], closed: bool, unit: CoordUnit) {
    if edges.is_empty() {
        return;
    }
    if !out.is_empty() {
        out.push(' ');
    }
    let start = edges[0].start();
    let _ = write!(
        out,
        "M{} {}",
        format_coord(start.0, unit),
        format_coord(start.1, unit)
    );
    for &e in edges {
        match e {
            QuadEdgeI32::Line { p1, .. } => {
                let _ = write!(
                    out,
                    " L{} {}",
                    format_coord(p1.0, unit),
                    format_coord(p1.1, unit)
                );
            }
            QuadEdgeI32::Quad { ctrl, p1, .. } => {
                let _ = write!(
                    out,
                    " Q{} {} {} {}",
                    format_coord(ctrl.0, unit),
                    format_coord(ctrl.1, unit),
                    format_coord(p1.0, unit),
                    format_coord(p1.1, unit)
                );
            }
        }
    }
    if closed {
        out.push_str(" Z");
    }
}

pub(crate) fn format_contour_with_holes_svg(ch: &ContourWithHoles, unit: CoordUnit) -> String {
    let mut out = String::new();
    append_subpath_svg(&mut out, &ch.outer, true, unit);
    for hole in &ch.holes {
        append_subpath_svg(&mut out, hole, true, unit);
    }
    out
}

fn format_stroke_chains_svg(
    chains: &[Vec<QuadEdgeI32>],
    allow_close: bool,
    unit: CoordUnit,
) -> String {
    let mut out = String::new();
    for ch in chains {
        if ch.is_empty() {
            continue;
        }
        let closed = allow_close
            && ch.len() >= 2
            && ch.first().unwrap().start() == ch.last().unwrap().end();
        append_subpath_svg(&mut out, ch, closed, unit);
    }
    out
}

// ============================================================================
// SWF Style -> Afdec-VG Style Conversion
// ============================================================================

pub fn swf_fill_to_vg(f: &SwfFillStyle) -> VgFill {
    match f {
        SwfFillStyle::Solid(c) => VgFill::Solid { color: RgbaHex(*c) },
        SwfFillStyle::LinearGradient {
            matrix,
            spread,
            interpolation,
            stops,
        } => VgFill::LinearGradient {
            matrix: *matrix,
            spread: (*spread).into(),
            linear_rgb: interp_to_linear_rgb(*interpolation),
            stops: stops
                .iter()
                .map(|s| GradientStop::from_ratio(s.ratio, s.color))
                .collect(),
        },
        SwfFillStyle::RadialGradient {
            matrix,
            spread,
            interpolation,
            stops,
        } => VgFill::RadialGradient {
            matrix: *matrix,
            spread: (*spread).into(),
            linear_rgb: interp_to_linear_rgb(*interpolation),
            stops: stops
                .iter()
                .map(|s| GradientStop::from_ratio(s.ratio, s.color))
                .collect(),
        },
        SwfFillStyle::FocalGradient {
            matrix,
            spread,
            interpolation,
            stops,
            focal_point,
        } => VgFill::FocalGradient {
            matrix: *matrix,
            focal_point: focal_point.to_f32(),
            spread: (*spread).into(),
            linear_rgb: interp_to_linear_rgb(*interpolation),
            stops: stops
                .iter()
                .map(|s| GradientStop::from_ratio(s.ratio, s.color))
                .collect(),
        },
        SwfFillStyle::Bitmap {
            bitmap_id,
            matrix,
            repeat,
            smoothed,
        } => VgFill::Bitmap {
            bitmap_char_id: *bitmap_id,
            matrix: *matrix,
            repeat: *repeat,
            smoothed: *smoothed,
        },
    }
}

pub fn swf_line_to_vg(l: &SwfLineStyle) -> VgStroke {
    VgStroke {
        width_px: f32::from(l.width) / 20.0,
        fill: swf_fill_to_vg(&l.fill),
        start_cap: l.start_cap.into(),
        end_cap: l.end_cap.into(),
        join: l.join.into(),
        miter_limit: f32::from(l.miter_limit) / 256.0,
        no_hscale: l.no_hscale,
        no_vscale: l.no_vscale,
        pixel_hinting: l.pixel_hinting,
        no_close: l.no_close,
    }
}

// ============================================================================
// MorphShape, EditText & SimpleButton Extractors
// ============================================================================

/// Extracts a [`VgMorphShapeSpec`] from a [`DefineMorphShapeTag`].
pub fn extract_morph_shape_spec(
    tag: &DefineMorphShapeTag,
    raw_swf: &[u8],
    unit: CoordUnit,
) -> Result<VgMorphShapeSpec, VgError> {
    let data =
        decode_morph_shape_data(tag.morph_data.as_slice(raw_swf), tag.end_edges_offset, tag.is_v2)?;
    let start_shape = interpolate_morph_shape(&data, 0);
    let end_shape = interpolate_morph_shape(&data, 65535);
    let uses_non_scaling_strokes = (tag.morph2_flags.unwrap_or(0) & 0x02) != 0;

    Ok(VgMorphShapeSpec {
        coordinate_unit: unit,
        uses_non_scaling_strokes,
        start_layers: extract_layers_from_swf_shape(&start_shape, false, unit),
        end_layers: extract_layers_from_swf_shape(&end_shape, false, unit),
    })
}

/// Extracts a [`VgEditTextSpec`] from a [`DefineEditTextTag`].
pub fn extract_edit_text_spec(tag: &DefineEditTextTag) -> VgEditTextSpec {
    let font_ref = if let Some(cid) = tag.font_id {
        Some(VgFontRef::Embedded { char_id: cid })
    } else {
        tag.font_class.as_ref().map(|fc| VgFontRef::FontClass {
            class_name: fc.as_str().to_owned(),
        })
    };
    let (align, left_margin_px, right_margin_px, indent_px, leading_px) = match tag.layout {
        Some(lay) => (
            TextAlign::from_u8(lay.align),
            f32::from(lay.left_margin) / 20.0,
            f32::from(lay.right_margin) / 20.0,
            f32::from(lay.indent) / 20.0,
            f32::from(lay.leading) / 20.0,
        ),
        None => (TextAlign::Left, 0.0, 0.0, 0.0, 0.0),
    };
    let var_name = tag.variable_name.as_str();
    VgEditTextSpec {
        bounds_px: RectPx::from_rect_twips(tag.bounds),
        font_ref,
        font_size_px: f32::from(tag.font_height.unwrap_or(240)) / 20.0,
        color: tag.text_color.map(RgbaHex),
        align,
        initial_text: tag.initial_text.as_ref().map(|s| s.as_str().to_owned()),
        variable_name: (!var_name.is_empty()).then(|| var_name.to_owned()),
        html: tag.html,
        multiline: tag.multiline,
        word_wrap: tag.word_wrap,
        selectable: !tag.no_select,
        read_only: tag.read_only,
        password: tag.password,
        border: tag.border,
        auto_size: tag.auto_size,
        use_outlines: tag.use_outlines,
        max_length: tag.max_length,
        leading_px,
        indent_px,
        left_margin_px,
        right_margin_px,
    }
}

/// Extracts a [`VgButtonSpec`] from a [`DefineButtonTag`] (Tag 7).
pub fn extract_button1_spec(tag: &DefineButtonTag) -> VgButtonSpec {
    let mut spec = VgButtonSpec::default();
    for rec in &tag.characters {
        let child = VgButtonChild {
            depth: rec.depth,
            character_id: rec.character_id,
            matrix: rec.matrix,
            color_transform: ColorTransform::IDENTITY,
            filters: Vec::new(),
            blend_mode: VgBlendMode::Normal,
        };
        if (rec.flags & 0x01) != 0 {
            spec.up.push(child.clone());
        }
        if (rec.flags & 0x02) != 0 {
            spec.over.push(child.clone());
        }
        if (rec.flags & 0x04) != 0 {
            spec.down.push(child.clone());
        }
        if (rec.flags & 0x08) != 0 {
            spec.hit.push(child);
        }
    }
    spec
}

/// Extracts a [`VgButtonSpec`] from a [`DefineButton2Tag`] (Tag 34).
pub fn extract_button2_spec(tag: &DefineButton2Tag) -> VgButtonSpec {
    let mut spec = VgButtonSpec {
        track_as_menu: (tag.flags & 0x01) != 0,
        ..Default::default()
    };
    for rec in &tag.characters {
        let child = VgButtonChild {
            depth: rec.depth,
            character_id: rec.character_id,
            matrix: rec.matrix,
            color_transform: rec.color_transform,
            filters: rec
                .filter_list
                .as_ref()
                .map(|fl| fl.iter().map(VgFilter::from).collect())
                .unwrap_or_default(),
            blend_mode: rec.blend_mode.map(VgBlendMode::from).unwrap_or_default(),
        };
        if (rec.flags & 0x01) != 0 {
            spec.up.push(child.clone());
        }
        if (rec.flags & 0x02) != 0 {
            spec.over.push(child.clone());
        }
        if (rec.flags & 0x04) != 0 {
            spec.down.push(child.clone());
        }
        if (rec.flags & 0x08) != 0 {
            spec.hit.push(child);
        }
    }
    spec
}

/// Helper: computes tight pixel bounds of a [`VgShapeSpec`] without encoding it.
pub fn compute_vg_shape_bounds_px(spec: &VgShapeSpec) -> Option<RectPx> {
    let flat_layers = crate::spec::flatten_vg_layers(&spec.layers, spec.coordinate_unit, 0.25)
        .unwrap_or_else(|_| spec.layers.clone());
    let mut acc: Option<Rect> = None;
    for layer in &flat_layers {
        let half_stroke = layer
            .stroke
            .as_ref()
            .map(|s| ((s.width_px * 20.0) * 0.5).ceil() as i32)
            .unwrap_or(0);
        for prim in &layer.primitives {
            if let Ok(contours) =
                crate::approx::primitive_to_quad_contours(prim, spec.coordinate_unit, 0.25)
            {
                for c in contours {
                    for e in crate::approx::quantize_contour_to_twips(&c) {
                        let mut b = e.tight_bounds();
                        if half_stroke > 0 {
                            b = Rect::new(
                                Twips(b.x_min.0 - half_stroke),
                                Twips(b.x_max.0 + half_stroke),
                                Twips(b.y_min.0 - half_stroke),
                                Twips(b.y_max.0 + half_stroke),
                            );
                        }
                        acc = Some(acc.map_or(b, |prev| prev.union(b)));
                    }
                }
            }
        }
    }
    acc.map(RectPx::from_rect_twips)
}

/// Unused helper import guard: keeps `Rgba` available if callers inspect default opaque black.
#[allow(dead_code)]
const _DEFAULT_SOLID: Rgba = Rgba::OPAQUE_BLACK;
