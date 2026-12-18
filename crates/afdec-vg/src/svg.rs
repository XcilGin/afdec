//! Bidirectional `Afdec-VG <-> SVG` Bridge with lossless `data-afdec-*` metadata preservation
//! (`docs/spec/04` §2.1).
//!
//! - Export (`shape_to_svg`): emits clean standard `<svg>` with `<defs>` gradients/patterns and
//!   preserves SWF-specific metadata (`scaling_grid`, `uses_non_scaling_strokes`, `uses_fill_winding`,
//!   `coordinate_unit`, focal point, bitmap fill metadata, exact `Matrix2D`, `LINESTYLE2` flags).
//! - Import (`svg_to_shape`): parses both Afdec-exported SVGs (100% metadata roundtrip) AND
//!   general AI/third-party SVGs (`<svg>`, `<defs>`, `<linearGradient>`, `<radialGradient>`,
//!   `<pattern>`, `<g>`, `<path>`, `<rect>`, `<circle>`, `<ellipse>`, `<line>`, `<polyline>`,
//!   `<polygon>`, CSS `style="..."`, `transform="..."`, hex/rgb/rgba/named colors).

use crate::error::VgError;
use crate::extract::compute_vg_shape_bounds_px;
use crate::spec::*;
use afdec_core::{CharacterId, Matrix2D, Matrix2DFloat, RectPx, Rgba, RgbaHex};
use rustc_hash::FxHashMap;
use std::fmt::Write;

// ============================================================================
// Export: VgShapeSpec -> SVG
// ============================================================================

/// Exports a [`VgShapeSpec`] as a standalone `<svg>` document preserving Flash metadata in `data-afdec-*`.
pub fn shape_to_svg(spec: &VgShapeSpec, bounds_override_px: Option<RectPx>) -> String {
    let bounds = bounds_override_px
        .or_else(|| compute_vg_shape_bounds_px(spec))
        .unwrap_or_else(|| RectPx::new(0.0, 0.0, 100.0, 100.0));
    let vb_w = bounds.w.max(1.0);
    let vb_h = bounds.h.max(1.0);

    let mut defs = String::new();
    let mut body = String::new();
    let mut def_counter = 0usize;

    let mut register_fill_paint = |fill: &VgFill| -> (String, Option<f32>) {
        match fill {
            VgFill::Solid { color } => {
                let hex = format!("#{:02X}{:02X}{:02X}", color.0.r, color.0.g, color.0.b);
                let opacity = (color.0.a < 255).then(|| f32::from(color.0.a) / 255.0);
                (hex, opacity)
            }
            VgFill::LinearGradient {
                matrix,
                spread,
                linear_rgb,
                stops,
            } => {
                def_counter += 1;
                let id = format!("afdec_grad_{def_counter}");
                let mf = matrix.to_float64();
                let unit_scale = if spec.coordinate_unit == CoordUnit::Twips {
                    20.0
                } else {
                    1.0
                };
                let grad_box = 819.2 * unit_scale;
                let _ = writeln!(
                    defs,
                    "    <linearGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\" x1=\"-{}\" y1=\"0\" x2=\"{}\" y2=\"0\" spreadMethod=\"{}\" gradientTransform=\"matrix({} {} {} {} {} {})\" data-afdec-linear-rgb=\"{}\" data-afdec-matrix=\"{}\">",
                    fmt_f64(grad_box),
                    fmt_f64(grad_box),
                    spread_to_svg(*spread),
                    fmt_f64(mf.a),
                    fmt_f64(mf.b),
                    fmt_f64(mf.c),
                    fmt_f64(mf.d),
                    fmt_f64(mf.tx_px * unit_scale),
                    fmt_f64(mf.ty_px * unit_scale),
                    linear_rgb,
                    encode_matrix_attr(matrix),
                );
                write_svg_stops(&mut defs, stops);
                defs.push_str("    </linearGradient>\n");
                (format!("url(#{id})"), None)
            }
            VgFill::RadialGradient {
                matrix,
                spread,
                linear_rgb,
                stops,
            } => {
                def_counter += 1;
                let id = format!("afdec_grad_{def_counter}");
                let mf = matrix.to_float64();
                let unit_scale = if spec.coordinate_unit == CoordUnit::Twips {
                    20.0
                } else {
                    1.0
                };
                let grad_box = 819.2 * unit_scale;
                let _ = writeln!(
                    defs,
                    "    <radialGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\" cx=\"0\" cy=\"0\" r=\"{}\" spreadMethod=\"{}\" gradientTransform=\"matrix({} {} {} {} {} {})\" data-afdec-linear-rgb=\"{}\" data-afdec-matrix=\"{}\">",
                    fmt_f64(grad_box),
                    spread_to_svg(*spread),
                    fmt_f64(mf.a),
                    fmt_f64(mf.b),
                    fmt_f64(mf.c),
                    fmt_f64(mf.d),
                    fmt_f64(mf.tx_px * unit_scale),
                    fmt_f64(mf.ty_px * unit_scale),
                    linear_rgb,
                    encode_matrix_attr(matrix),
                );
                write_svg_stops(&mut defs, stops);
                defs.push_str("    </radialGradient>\n");
                (format!("url(#{id})"), None)
            }
            VgFill::FocalGradient {
                matrix,
                focal_point,
                spread,
                linear_rgb,
                stops,
            } => {
                def_counter += 1;
                let id = format!("afdec_grad_{def_counter}");
                let mf = matrix.to_float64();
                let unit_scale = if spec.coordinate_unit == CoordUnit::Twips {
                    20.0
                } else {
                    1.0
                };
                let grad_box = 819.2 * unit_scale;
                let fx = f64::from(*focal_point) * grad_box;
                let _ = writeln!(
                    defs,
                    "    <radialGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\" cx=\"0\" cy=\"0\" r=\"{}\" fx=\"{}\" fy=\"0\" spreadMethod=\"{}\" gradientTransform=\"matrix({} {} {} {} {} {})\" data-afdec-focal=\"{}\" data-afdec-linear-rgb=\"{}\" data-afdec-matrix=\"{}\">",
                    fmt_f64(grad_box),
                    fmt_f64(fx),
                    spread_to_svg(*spread),
                    fmt_f64(mf.a),
                    fmt_f64(mf.b),
                    fmt_f64(mf.c),
                    fmt_f64(mf.d),
                    fmt_f64(mf.tx_px * unit_scale),
                    fmt_f64(mf.ty_px * unit_scale),
                    fmt_f32(*focal_point),
                    linear_rgb,
                    encode_matrix_attr(matrix),
                );
                write_svg_stops(&mut defs, stops);
                defs.push_str("    </radialGradient>\n");
                (format!("url(#{id})"), None)
            }
            VgFill::Bitmap {
                bitmap_char_id,
                matrix,
                repeat,
                smoothed,
            } => {
                def_counter += 1;
                let id = format!("afdec_bmp_{def_counter}");
                let _ = writeln!(
                    defs,
                    "    <pattern id=\"{id}\" patternUnits=\"userSpaceOnUse\" width=\"1\" height=\"1\" data-afdec-bitmap-id=\"{}\" data-afdec-repeat=\"{repeat}\" data-afdec-smoothed=\"{smoothed}\" data-afdec-matrix=\"{}\"/>",
                    bitmap_char_id.0,
                    encode_matrix_attr(matrix),
                );
                (format!("url(#{id})"), None)
            }
        }
    };

    let flat_layers =
        flatten_vg_layers(&spec.layers, spec.coordinate_unit, 0.08).unwrap_or_else(|_| {
            spec.layers.clone()
        });
    for (layer_idx, layer) in flat_layers.iter().enumerate() {
        let mut g_attrs = format!("data-afdec-layer=\"{layer_idx}\"");
        if let Some(ref fill) = layer.fill {
            let (paint, op) = register_fill_paint(fill);
            let _ = write!(g_attrs, " fill=\"{paint}\"");
            if let Some(a) = op {
                let _ = write!(g_attrs, " fill-opacity=\"{}\"", fmt_f32(a));
            }
            let rule = if spec.uses_fill_winding {
                "nonzero"
            } else {
                "evenodd"
            };
            let _ = write!(g_attrs, " fill-rule=\"{rule}\"");
        } else {
            g_attrs.push_str(" fill=\"none\"");
        }

        if let Some(ref st) = layer.stroke {
            let (paint, op) = register_fill_paint(&st.fill);
            let _ = write!(
                g_attrs,
                " stroke=\"{paint}\" stroke-width=\"{}\" stroke-linecap=\"{}\" stroke-linejoin=\"{}\" stroke-miterlimit=\"{}\"",
                fmt_f32(st.width_px),
                cap_to_svg(st.start_cap),
                join_to_svg(st.join),
                fmt_f32(st.miter_limit),
            );
            if let Some(a) = op {
                let _ = write!(g_attrs, " stroke-opacity=\"{}\"", fmt_f32(a));
            }
            if st.end_cap != st.start_cap {
                let _ = write!(g_attrs, " data-afdec-end-cap=\"{}\"", cap_to_svg(st.end_cap));
            }
            if st.no_hscale {
                g_attrs.push_str(" data-afdec-no-hscale=\"true\"");
            }
            if st.no_vscale {
                g_attrs.push_str(" data-afdec-no-vscale=\"true\"");
            }
            if st.pixel_hinting {
                g_attrs.push_str(" data-afdec-pixel-hinting=\"true\"");
            }
            if st.no_close {
                g_attrs.push_str(" data-afdec-no-close=\"true\"");
            }
        }

        let _ = writeln!(body, "  <g {g_attrs}>");
        for prim in &layer.primitives {
            match prim {
                VgPrimitive::Rect {
                    x,
                    y,
                    w,
                    h,
                    rx,
                    ry,
                } => {
                    let _ = write!(
                        body,
                        "    <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"",
                        fmt_f32(*x),
                        fmt_f32(*y),
                        fmt_f32(*w),
                        fmt_f32(*h)
                    );
                    if *rx > 0.0 {
                        let _ = write!(body, " rx=\"{}\"", fmt_f32(*rx));
                    }
                    if *ry > 0.0 {
                        let _ = write!(body, " ry=\"{}\"", fmt_f32(*ry));
                    }
                    body.push_str("/>\n");
                }
                VgPrimitive::Ellipse { cx, cy, rx, ry } => {
                    let _ = writeln!(
                        body,
                        "    <ellipse cx=\"{}\" cy=\"{}\" rx=\"{}\" ry=\"{}\"/>",
                        fmt_f32(*cx),
                        fmt_f32(*cy),
                        fmt_f32(*rx),
                        fmt_f32(*ry)
                    );
                }
                VgPrimitive::Polygon { points } => {
                    body.push_str("    <polygon points=\"");
                    for (i, pt) in points.iter().enumerate() {
                        if i > 0 {
                            body.push(' ');
                        }
                        let _ = write!(body, "{},{}", fmt_f32(pt[0]), fmt_f32(pt[1]));
                    }
                    body.push_str("\"/>\n");
                }
                VgPrimitive::Path { d } => {
                    let _ = writeln!(body, "    <path d=\"{}\"/>", xml_escape(d));
                }
                VgPrimitive::Circle { cx, cy, r } => {
                    let _ = writeln!(
                        body,
                        "    <circle cx=\"{}\" cy=\"{}\" r=\"{}\"/>",
                        fmt_f32(*cx),
                        fmt_f32(*cy),
                        fmt_f32(*r)
                    );
                }
                VgPrimitive::Line { x1, y1, x2, y2 } => {
                    let _ = writeln!(
                        body,
                        "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"/>",
                        fmt_f32(*x1),
                        fmt_f32(*y1),
                        fmt_f32(*x2),
                        fmt_f32(*y2)
                    );
                }
                VgPrimitive::Polyline { points } => {
                    body.push_str("    <polyline points=\"");
                    for (i, pt) in points.iter().enumerate() {
                        if i > 0 {
                            body.push(' ');
                        }
                        let _ = write!(body, "{},{}", fmt_f32(pt[0]), fmt_f32(pt[1]));
                    }
                    body.push_str("\"/>\n");
                }
                other => {
                    if let Ok(VgPrimitive::Path { d }) =
                        transform_primitive_to_path_in_unit(other, Matrix2DFloat::default(), spec.coordinate_unit)
                    {
                        if !d.is_empty() {
                            let _ = writeln!(body, "    <path d=\"{}\"/>", xml_escape(&d));
                        }
                    }
                }
            }
        }
        body.push_str("  </g>\n");
    }

    let mut svg = String::new();
    let unit_str = match spec.coordinate_unit {
        CoordUnit::Px => "px",
        CoordUnit::Twips => "twips",
    };
    let _ = write!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"{} {} {} {}\" width=\"{}\" height=\"{}\" data-afdec-unit=\"{unit_str}\"",
        fmt_f32(bounds.x),
        fmt_f32(bounds.y),
        fmt_f32(vb_w),
        fmt_f32(vb_h),
        fmt_f32(vb_w),
        fmt_f32(vb_h),
    );
    if spec.uses_non_scaling_strokes {
        svg.push_str(" data-afdec-non-scaling-strokes=\"true\"");
    }
    if spec.uses_fill_winding {
        svg.push_str(" data-afdec-fill-winding=\"true\"");
    }
    if let Some(grid) = spec.scaling_grid {
        let _ = write!(
            svg,
            " data-afdec-scaling-grid=\"{},{},{},{}\"",
            fmt_f32(grid.x),
            fmt_f32(grid.y),
            fmt_f32(grid.w),
            fmt_f32(grid.h)
        );
    }
    svg.push_str(">\n");
    if !defs.is_empty() {
        svg.push_str("  <defs>\n");
        svg.push_str(&defs);
        svg.push_str("  </defs>\n");
    }
    svg.push_str(&body);
    svg.push_str("</svg>\n");
    svg
}

fn write_svg_stops(out: &mut String, stops: &[GradientStop]) {
    for st in stops {
        let hex = format!("#{:02X}{:02X}{:02X}", st.color.0.r, st.color.0.g, st.color.0.b);
        let op = f32::from(st.color.0.a) / 255.0;
        let _ = writeln!(
            out,
            "      <stop offset=\"{}\" stop-color=\"{hex}\" stop-opacity=\"{}\"/>",
            fmt_f32(st.offset),
            fmt_f32(op)
        );
    }
}

fn encode_matrix_attr(m: &Matrix2D) -> String {
    format!(
        "{},{},{},{},{},{}",
        m.a.raw(),
        m.b.raw(),
        m.c.raw(),
        m.d.raw(),
        m.tx.0,
        m.ty.0
    )
}

fn decode_matrix_attr(s: &str) -> Option<Matrix2D> {
    let parts: Vec<i32> = s
        .split([',', ' '])
        .filter(|p| !p.is_empty())
        .map(|p| p.parse::<i32>().ok())
        .collect::<Option<Vec<_>>>()?;
    if parts.len() != 6 {
        return None;
    }
    Some(Matrix2D {
        a: afdec_core::Fixed16::from_raw(parts[0]),
        b: afdec_core::Fixed16::from_raw(parts[1]),
        c: afdec_core::Fixed16::from_raw(parts[2]),
        d: afdec_core::Fixed16::from_raw(parts[3]),
        tx: afdec_core::Twips(parts[4]),
        ty: afdec_core::Twips(parts[5]),
    })
}

fn spread_to_svg(s: SpreadMode) -> &'static str {
    match s {
        SpreadMode::Pad => "pad",
        SpreadMode::Reflect => "reflect",
        SpreadMode::Repeat => "repeat",
    }
}

fn cap_to_svg(c: LineCap) -> &'static str {
    match c {
        LineCap::Round => "round",
        LineCap::Butt => "butt",
        LineCap::Square => "square",
    }
}

fn join_to_svg(j: LineJoin) -> &'static str {
    match j {
        LineJoin::Round => "round",
        LineJoin::Bevel => "bevel",
        LineJoin::Miter => "miter",
    }
}

fn fmt_f32(v: f32) -> String {
    let s = format!("{v:.4}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn fmt_f64(v: f64) -> String {
    let s = format!("{v:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

// ============================================================================
// Import: SVG -> VgShapeSpec
// ============================================================================

#[derive(Debug, Clone)]
struct XmlElem {
    name: String,
    attrs: Vec<(String, String)>,
    children: Vec<XmlElem>,
}

impl XmlElem {
    fn attr(&self, key: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    }
}

/// Parses an `<svg>` document (either Afdec-exported or general external/AI SVG) into [`VgShapeSpec`].
pub fn svg_to_shape(svg_xml: &str) -> Result<VgShapeSpec, VgError> {
    let root = parse_svg_root(svg_xml)?;
    if !root.name.eq_ignore_ascii_case("svg") {
        return Err(VgError::InvalidSvg(format!(
            "expected root <svg> element, found <{}>",
            root.name
        )));
    }

    let coordinate_unit = match root.attr("data-afdec-unit") {
        Some("twips") => CoordUnit::Twips,
        _ => CoordUnit::Px,
    };
    let uses_non_scaling_strokes = root
        .attr("data-afdec-non-scaling-strokes")
        .map(|v| v == "true")
        .unwrap_or(false);
    let uses_fill_winding = root
        .attr("data-afdec-fill-winding")
        .map(|v| v == "true")
        .unwrap_or(false);
    let scaling_grid = root
        .attr("data-afdec-scaling-grid")
        .and_then(parse_rect_px_csv);

    let mut defs: FxHashMap<String, SvgPaintDef> = FxHashMap::default();
    let mut elem_defs: FxHashMap<String, XmlElem> = FxHashMap::default();
    collect_defs(&root, coordinate_unit, &mut defs, &mut elem_defs);

    let mut base_style = InheritedStyle::default();
    // Apply W3C root `<svg viewBox="vx vy vw vh" width="W" height="H">` viewport scaling on
    // external SVGs whose explicit `width`/`height` differs from `viewBox` dimensions.
    if root.attr("data-afdec-unit").is_none() {
        if let Some(vb) = root.attr("viewBox").and_then(parse_rect_px_csv) {
            if vb.w > 1e-4 && vb.h > 1e-4 {
                let w_opt = root
                    .attr("width")
                    .filter(|s| !s.trim().ends_with('%'))
                    .and_then(|s| s.trim().trim_end_matches("px").parse::<f64>().ok());
                let h_opt = root
                    .attr("height")
                    .filter(|s| !s.trim().ends_with('%'))
                    .and_then(|s| s.trim().trim_end_matches("px").parse::<f64>().ok());
                if let (Some(w), Some(h)) = (w_opt, h_opt) {
                    if w > 1e-4
                        && h > 1e-4
                        && ((w - f64::from(vb.w)).abs() > 1e-3
                            || (h - f64::from(vb.h)).abs() > 1e-3)
                    {
                        let sx = w / f64::from(vb.w);
                        let sy = h / f64::from(vb.h);
                        base_style.transform = Matrix2DFloat {
                            a: sx,
                            b: 0.0,
                            c: 0.0,
                            d: sy,
                            tx_px: -f64::from(vb.x) * sx,
                            ty_px: -f64::from(vb.y) * sy,
                        };
                    }
                }
            }
        }
    }

    let mut layers: Vec<VgLayer> = Vec::new();
    walk_svg_children(
        &root.children,
        &defs,
        &elem_defs,
        coordinate_unit,
        &base_style,
        0,
        &mut layers,
    )?;

    Ok(VgShapeSpec {
        coordinate_unit,
        scaling_grid,
        uses_non_scaling_strokes,
        uses_fill_winding,
        layers,
    })
}

fn parse_rect_px_csv(s: &str) -> Option<RectPx> {
    let vals: Vec<f32> = s
        .split([',', ' '])
        .filter(|p| !p.is_empty())
        .map(|p| p.parse::<f32>().ok())
        .collect::<Option<Vec<_>>>()?;
    if vals.len() != 4 {
        return None;
    }
    Some(RectPx::new(vals[0], vals[1], vals[2], vals[3]))
}

#[derive(Debug, Clone)]
enum SvgPaintDef {
    Fixed(VgFill),
    LinearBBox {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        grad_transform: Option<Matrix2DFloat>,
        spread: SpreadMode,
        linear_rgb: bool,
        stops: Vec<GradientStop>,
    },
    RadialBBox {
        cx: f64,
        cy: f64,
        r: f64,
        fx: f64,
        fy: f64,
        explicit_focal: Option<f32>,
        grad_transform: Option<Matrix2DFloat>,
        spread: SpreadMode,
        linear_rgb: bool,
        stops: Vec<GradientStop>,
    },
}

fn parse_svg_coord_attr(s: Option<&str>, default_val: f64, pct_is_unit: bool) -> f64 {
    let Some(raw) = s.map(str::trim) else {
        return default_val;
    };
    if let Some(pct) = raw.strip_suffix('%') {
        if let Ok(v) = pct.trim().parse::<f64>() {
            return if pct_is_unit { v / 100.0 } else { v };
        }
    }
    raw.trim_end_matches("px").parse::<f64>().unwrap_or(default_val)
}

fn resolve_paint_def_for_prims(
    def: &SvgPaintDef,
    prims: &[VgPrimitive],
    unit: CoordUnit,
) -> VgFill {
    match def {
        SvgPaintDef::Fixed(f) => f.clone(),
        SvgPaintDef::LinearBBox {
            x1,
            y1,
            x2,
            y2,
            grad_transform,
            spread,
            linear_rgb,
            stops,
        } => {
            let (bx, by, bw, bh) = compute_prims_bbox_px(prims, unit);
            let dx = (x2 - x1) * 0.5 / 819.2;
            let dy = (y2 - y1) * 0.5 / 819.2;
            let mx = (x1 + x2) * 0.5;
            let my = (y1 + y2) * 0.5;
            let base = Matrix2DFloat {
                a: dx,
                b: dy,
                c: -dy,
                d: dx,
                tx_px: mx,
                ty_px: my,
            };
            let in_unit = match grad_transform {
                Some(gt) => concat_matrix_f64(*gt, base),
                None => base,
            };
            let bbox_m = Matrix2DFloat {
                a: bw.max(1e-3),
                b: 0.0,
                c: 0.0,
                d: bh.max(1e-3),
                tx_px: bx,
                ty_px: by,
            };
            let composed = concat_matrix_f64(bbox_m, in_unit);
            let matrix = Matrix2D::from_float64_lossless(composed).unwrap_or(Matrix2D::IDENTITY);
            VgFill::LinearGradient {
                matrix,
                spread: *spread,
                linear_rgb: *linear_rgb,
                stops: stops.clone(),
            }
        }
        SvgPaintDef::RadialBBox {
            cx,
            cy,
            r,
            fx,
            fy,
            explicit_focal,
            grad_transform,
            spread,
            linear_rgb,
            stops,
        } => {
            let (bx, by, bw, bh) = compute_prims_bbox_px(prims, unit);
            let scale = (r / 819.2).max(1e-5);
            let fdx = fx - cx;
            let fdy = fy - cy;
            let fdist = fdx.hypot(fdy);
            let angle = if fdist > 1e-6 { fdy.atan2(fdx) } else { 0.0 };
            let (sin_a, cos_a) = angle.sin_cos();
            let base = Matrix2DFloat {
                a: scale * cos_a,
                b: scale * sin_a,
                c: -scale * sin_a,
                d: scale * cos_a,
                tx_px: *cx,
                ty_px: *cy,
            };
            let in_unit = match grad_transform {
                Some(gt) => concat_matrix_f64(*gt, base),
                None => base,
            };
            let bbox_m = Matrix2DFloat {
                a: bw.max(1e-3),
                b: 0.0,
                c: 0.0,
                d: bh.max(1e-3),
                tx_px: bx,
                ty_px: by,
            };
            let composed = concat_matrix_f64(bbox_m, in_unit);
            let matrix = Matrix2D::from_float64_lossless(composed).unwrap_or(Matrix2D::IDENTITY);
            let computed_fp = explicit_focal.or_else(|| {
                let fp = (fdist / r.max(1e-5)).clamp(0.0, 1.0) as f32;
                (fp > 1e-4).then_some(fp)
            });
            if let Some(fp) = computed_fp {
                VgFill::FocalGradient {
                    matrix,
                    focal_point: fp,
                    spread: *spread,
                    linear_rgb: *linear_rgb,
                    stops: stops.clone(),
                }
            } else {
                VgFill::RadialGradient {
                    matrix,
                    spread: *spread,
                    linear_rgb: *linear_rgb,
                    stops: stops.clone(),
                }
            }
        }
    }
}

fn compute_prims_bbox_px(prims: &[VgPrimitive], unit: CoordUnit) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for prim in prims {
        if let Ok(contours) = crate::approx::primitive_to_quad_contours(prim, unit, 0.25) {
            for c in contours {
                for seg in c.segments {
                    let s = seg.start();
                    let e = seg.end();
                    min_x = min_x.min(s.x / 20.0).min(e.x / 20.0);
                    min_y = min_y.min(s.y / 20.0).min(e.y / 20.0);
                    max_x = max_x.max(s.x / 20.0).max(e.x / 20.0);
                    max_y = max_y.max(s.y / 20.0).max(e.y / 20.0);
                    if let crate::approx::QuadSegmentF64::Quad { ctrl, .. } = seg {
                        min_x = min_x.min(ctrl.x / 20.0);
                        min_y = min_y.min(ctrl.y / 20.0);
                        max_x = max_x.max(ctrl.x / 20.0);
                        max_y = max_y.max(ctrl.y / 20.0);
                    }
                }
            }
        }
    }
    if min_x.is_finite() && max_x >= min_x && max_y >= min_y {
        (min_x, min_y, (max_x - min_x).max(1e-3), (max_y - min_y).max(1e-3))
    } else {
        (0.0, 0.0, 1.0, 1.0)
    }
}

fn collect_defs(
    elem: &XmlElem,
    unit: CoordUnit,
    defs: &mut FxHashMap<String, SvgPaintDef>,
    elem_defs: &mut FxHashMap<String, XmlElem>,
) {
    let user_to_px = if unit == CoordUnit::Twips { 1.0 / 20.0 } else { 1.0 };
    for ch in &elem.children {
        let tag = ch.name.to_ascii_lowercase();
        if let Some(id) = ch.attr("id") {
            if !matches!(
                tag.as_str(),
                "lineargradient" | "radialgradient" | "pattern" | "defs"
            ) {
                elem_defs.insert(id.to_owned(), ch.clone());
            }
        }
        match tag.as_str() {
            "defs" | "g" | "svg" | "symbol" => collect_defs(ch, unit, defs, elem_defs),
            "lineargradient" => {
                if let Some(id) = ch.attr("id") {
                    let spread = parse_spread(ch.attr("spreadMethod"));
                    let linear_rgb = ch
                        .attr("data-afdec-linear-rgb")
                        .map(|v| v == "true")
                        .unwrap_or(false);
                    let stops = parse_svg_stops(&ch.children);
                    if let Some(m) = ch.attr("data-afdec-matrix").and_then(decode_matrix_attr) {
                        defs.insert(
                            id.to_owned(),
                            SvgPaintDef::Fixed(VgFill::LinearGradient {
                                matrix: m,
                                spread,
                                linear_rgb,
                                stops,
                            }),
                        );
                    } else if ch.attr("gradientUnits") == Some("userSpaceOnUse") {
                        let matrix = parse_gradient_matrix(ch, false, user_to_px);
                        defs.insert(
                            id.to_owned(),
                            SvgPaintDef::Fixed(VgFill::LinearGradient {
                                matrix,
                                spread,
                                linear_rgb,
                                stops,
                            }),
                        );
                    } else {
                        // SVG spec default: gradientUnits="objectBoundingBox"
                        let x1 = parse_svg_coord_attr(ch.attr("x1"), 0.0, true);
                        let y1 = parse_svg_coord_attr(ch.attr("y1"), 0.0, true);
                        let x2 = parse_svg_coord_attr(ch.attr("x2"), 1.0, true);
                        let y2 = parse_svg_coord_attr(ch.attr("y2"), 0.0, true);
                        let grad_transform = ch
                            .attr("gradientTransform")
                            .and_then(parse_svg_transform_float);
                        defs.insert(
                            id.to_owned(),
                            SvgPaintDef::LinearBBox {
                                x1,
                                y1,
                                x2,
                                y2,
                                grad_transform,
                                spread,
                                linear_rgb,
                                stops,
                            },
                        );
                    }
                }
            }
            "radialgradient" => {
                if let Some(id) = ch.attr("id") {
                    let spread = parse_spread(ch.attr("spreadMethod"));
                    let linear_rgb = ch
                        .attr("data-afdec-linear-rgb")
                        .map(|v| v == "true")
                        .unwrap_or(false);
                    let stops = parse_svg_stops(&ch.children);
                    let explicit_focal = ch
                        .attr("data-afdec-focal")
                        .and_then(|v| v.parse::<f32>().ok());
                    let is_user_space = ch.attr("data-afdec-matrix").is_some()
                        || ch.attr("gradientUnits") == Some("userSpaceOnUse");
                    if is_user_space {
                        let (mut matrix, computed_focal) =
                            if let Some(m) = ch.attr("data-afdec-matrix").and_then(decode_matrix_attr) {
                                (m, explicit_focal)
                            } else {
                                parse_radial_gradient_matrix_and_focal(
                                    ch,
                                    user_to_px,
                                    explicit_focal,
                                )
                            };
                        let _ = &mut matrix;
                        let fill = if let Some(fp) = computed_focal {
                            VgFill::FocalGradient {
                                matrix,
                                focal_point: fp,
                                spread,
                                linear_rgb,
                                stops,
                            }
                        } else {
                            VgFill::RadialGradient {
                                matrix,
                                spread,
                                linear_rgb,
                                stops,
                            }
                        };
                        defs.insert(id.to_owned(), SvgPaintDef::Fixed(fill));
                    } else {
                        let cx = parse_svg_coord_attr(ch.attr("cx"), 0.5, true);
                        let cy = parse_svg_coord_attr(ch.attr("cy"), 0.5, true);
                        let r = parse_svg_coord_attr(ch.attr("r"), 0.5, true).max(1e-4);
                        let fx = ch
                            .attr("fx")
                            .map(|v| parse_svg_coord_attr(Some(v), cx, true))
                            .unwrap_or(cx);
                        let fy = ch
                            .attr("fy")
                            .map(|v| parse_svg_coord_attr(Some(v), cy, true))
                            .unwrap_or(cy);
                        let grad_transform = ch
                            .attr("gradientTransform")
                            .and_then(parse_svg_transform_float);
                        defs.insert(
                            id.to_owned(),
                            SvgPaintDef::RadialBBox {
                                cx,
                                cy,
                                r,
                                fx,
                                fy,
                                explicit_focal,
                                grad_transform,
                                spread,
                                linear_rgb,
                                stops,
                            },
                        );
                    }
                }
            }
            "pattern" => {
                if let Some(id) = ch.attr("id") {
                    if let Some(cid) = ch
                        .attr("data-afdec-bitmap-id")
                        .and_then(|v| v.parse::<u16>().ok())
                    {
                        let matrix = ch
                            .attr("data-afdec-matrix")
                            .and_then(decode_matrix_attr)
                            .unwrap_or_else(|| {
                                // SWF bitmap matrix maps 1 bitmap pixel -> 20 shape twips (1:1 = 20.0 scale)
                                let base = Matrix2DFloat {
                                    a: 20.0,
                                    b: 0.0,
                                    c: 0.0,
                                    d: 20.0,
                                    tx_px: parse_svg_coord_attr(ch.attr("x"), 0.0, false) * user_to_px,
                                    ty_px: parse_svg_coord_attr(ch.attr("y"), 0.0, false) * user_to_px,
                                };
                                let composed = if let Some(mut pt) = ch
                                    .attr("patternTransform")
                                    .and_then(parse_svg_transform_float)
                                {
                                    pt.tx_px *= user_to_px;
                                    pt.ty_px *= user_to_px;
                                    concat_matrix_f64(pt, base)
                                } else {
                                    base
                                };
                                Matrix2D::from_float64_lossless(composed)
                                    .unwrap_or(Matrix2D::IDENTITY)
                            });
                        let repeat = ch
                            .attr("data-afdec-repeat")
                            .map(|v| v != "false")
                            .unwrap_or(true);
                        let smoothed = ch
                            .attr("data-afdec-smoothed")
                            .map(|v| v != "false")
                            .unwrap_or(true);
                        defs.insert(
                            id.to_owned(),
                            SvgPaintDef::Fixed(VgFill::Bitmap {
                                bitmap_char_id: CharacterId(cid),
                                matrix,
                                repeat,
                                smoothed,
                            }),
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

fn parse_radial_gradient_matrix_and_focal(
    elem: &XmlElem,
    user_to_px: f64,
    explicit_focal: Option<f32>,
) -> (Matrix2D, Option<f32>) {
    let default_box = 819.2 / user_to_px;
    let cx = parse_svg_coord_attr(elem.attr("cx"), 0.0, false) * user_to_px;
    let cy = parse_svg_coord_attr(elem.attr("cy"), 0.0, false) * user_to_px;
    let r = (parse_svg_coord_attr(elem.attr("r"), default_box, false) * user_to_px).max(1e-4);
    let fx = elem
        .attr("fx")
        .map(|v| parse_svg_coord_attr(Some(v), 0.0, false) * user_to_px)
        .unwrap_or(cx);
    let fy = elem
        .attr("fy")
        .map(|v| parse_svg_coord_attr(Some(v), 0.0, false) * user_to_px)
        .unwrap_or(cy);
    let fdx = fx - cx;
    let fdy = fy - cy;
    let fdist = fdx.hypot(fdy);
    let angle = if explicit_focal.is_none() && fdist > 1e-6 {
        fdy.atan2(fdx)
    } else {
        0.0
    };
    let (sin_a, cos_a) = angle.sin_cos();
    let scale = (r / 819.2).max(1e-4);
    let base = Matrix2DFloat {
        a: scale * cos_a,
        b: scale * sin_a,
        c: -scale * sin_a,
        d: scale * cos_a,
        tx_px: cx,
        ty_px: cy,
    };
    let composed = if let Some(mut gt) = elem
        .attr("gradientTransform")
        .and_then(parse_svg_transform_float)
    {
        gt.tx_px *= user_to_px;
        gt.ty_px *= user_to_px;
        concat_matrix_f64(gt, base)
    } else {
        base
    };
    let focal = explicit_focal.or_else(|| {
        let fp = (fdist / r).clamp(0.0, 1.0) as f32;
        (fp > 1e-4).then_some(fp)
    });
    (
        Matrix2D::from_float64_lossless(composed).unwrap_or(Matrix2D::IDENTITY),
        focal,
    )
}

fn parse_gradient_matrix(elem: &XmlElem, is_radial: bool, user_to_px: f64) -> Matrix2D {
    if let Some(m) = elem.attr("data-afdec-matrix").and_then(decode_matrix_attr) {
        return m;
    }
    let default_box = 819.2 / user_to_px;
    let base = if is_radial {
        let cx = parse_svg_coord_attr(elem.attr("cx"), 0.0, false) * user_to_px;
        let cy = parse_svg_coord_attr(elem.attr("cy"), 0.0, false) * user_to_px;
        let r = parse_svg_coord_attr(elem.attr("r"), default_box, false) * user_to_px;
        let scale = (r / 819.2).max(1e-4);
        Matrix2DFloat {
            a: scale,
            b: 0.0,
            c: 0.0,
            d: scale,
            tx_px: cx,
            ty_px: cy,
        }
    } else {
        let x1 = parse_svg_coord_attr(elem.attr("x1"), -default_box, false) * user_to_px;
        let y1 = parse_svg_coord_attr(elem.attr("y1"), 0.0, false) * user_to_px;
        let x2 = parse_svg_coord_attr(elem.attr("x2"), default_box, false) * user_to_px;
        let y2 = parse_svg_coord_attr(elem.attr("y2"), 0.0, false) * user_to_px;
        let dx = (x2 - x1) * 0.5 / 819.2;
        let dy = (y2 - y1) * 0.5 / 819.2;
        let mx = (x1 + x2) * 0.5;
        let my = (y1 + y2) * 0.5;
        Matrix2DFloat {
            a: dx,
            b: dy,
            c: -dy,
            d: dx,
            tx_px: mx,
            ty_px: my,
        }
    };
    let composed = if let Some(mut gt) = elem
        .attr("gradientTransform")
        .and_then(parse_svg_transform_float)
    {
        gt.tx_px *= user_to_px;
        gt.ty_px *= user_to_px;
        concat_matrix_f64(gt, base)
    } else {
        base
    };
    Matrix2D::from_float64_lossless(composed).unwrap_or(Matrix2D::IDENTITY)
}

fn parse_spread(v: Option<&str>) -> SpreadMode {
    match v {
        Some("reflect") => SpreadMode::Reflect,
        Some("repeat") => SpreadMode::Repeat,
        _ => SpreadMode::Pad,
    }
}

fn parse_svg_stops(children: &[XmlElem]) -> Vec<GradientStop> {
    let mut out = Vec::new();
    for ch in children {
        if !ch.name.eq_ignore_ascii_case("stop") {
            continue;
        }
        let style_map = parse_inline_style(ch.attr("style"));
        let offset_str = ch.attr("offset").unwrap_or("0").trim();
        let offset = if let Some(pct) = offset_str.strip_suffix('%') {
            pct.parse::<f32>().unwrap_or(0.0) / 100.0
        } else {
            offset_str.parse::<f32>().unwrap_or(0.0)
        }
        .clamp(0.0, 1.0);
        let color_str = ch
            .attr("stop-color")
            .or_else(|| style_map.get("stop-color").map(String::as_str))
            .unwrap_or("#000000");
        let opacity = ch
            .attr("stop-opacity")
            .or_else(|| style_map.get("stop-opacity").map(String::as_str))
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        let mut rgba = parse_css_color(color_str).unwrap_or(Rgba::OPAQUE_BLACK);
        rgba.a = ((f32::from(rgba.a) * opacity).round()).clamp(0.0, 255.0) as u8;
        out.push(GradientStop {
            offset,
            color: RgbaHex(rgba),
        });
    }
    if out.is_empty() {
        out.push(GradientStop {
            offset: 0.0,
            color: RgbaHex(Rgba::OPAQUE_BLACK),
        });
    }
    out
}

#[derive(Debug, Clone)]
struct InheritedStyle {
    fill: Option<SvgPaintDef>,
    fill_opacity: f32,
    fill_explicit_none: bool,
    stroke: Option<(VgStroke, SvgPaintDef, f32)>,
    transform: Matrix2DFloat,
}

impl Default for InheritedStyle {
    fn default() -> Self {
        Self {
            fill: Some(SvgPaintDef::Fixed(VgFill::Solid {
                color: RgbaHex(Rgba::OPAQUE_BLACK),
            })),
            fill_opacity: 1.0,
            fill_explicit_none: false,
            stroke: None,
            transform: Matrix2DFloat::default(),
        }
    }
}

fn resolve_style(
    elem: &XmlElem,
    defs: &FxHashMap<String, SvgPaintDef>,
    parent: &InheritedStyle,
) -> InheritedStyle {
    let mut cur = parent.clone();
    let inline = parse_inline_style(elem.attr("style"));
    let get = |k: &str| -> Option<&str> {
        elem.attr(k)
            .or_else(|| inline.get(k).map(String::as_str))
    };

    let group_opacity = get("opacity")
        .and_then(|s| s.parse::<f32>().ok())
        .map(|o| o.clamp(0.0, 1.0))
        .unwrap_or(1.0);

    if let Some(tr) = elem.attr("transform") {
        if let Some(local_m) = parse_svg_transform_float(tr) {
            cur.transform = concat_matrix_f64(cur.transform, local_m);
        }
    }

    if let Some(fill_val) = get("fill") {
        let fv = fill_val.trim();
        if fv.eq_ignore_ascii_case("none") {
            cur.fill = None;
            cur.fill_opacity = 1.0;
            cur.fill_explicit_none = true;
        } else if let Some(f) = parse_paint_value(fv, defs) {
            cur.fill = Some(f);
            cur.fill_opacity = get("fill-opacity")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.0)
                .clamp(0.0, 1.0)
                * group_opacity;
            cur.fill_explicit_none = false;
        }
    } else {
        if let Some(op) = get("fill-opacity").and_then(|s| s.parse::<f32>().ok()) {
            cur.fill_opacity *= op.clamp(0.0, 1.0);
        }
        cur.fill_opacity *= group_opacity;
    }

    if let Some(stroke_val) = get("stroke") {
        let sv = stroke_val.trim();
        if sv.eq_ignore_ascii_case("none") {
            cur.stroke = None;
        } else if let Some(f) = parse_paint_value(sv, defs) {
            let stroke_op = get("stroke-opacity")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.0)
                .clamp(0.0, 1.0)
                * group_opacity;
            let width_px = get("stroke-width")
                .and_then(|s| s.trim_end_matches("px").parse::<f32>().ok())
                .unwrap_or(1.0);
            let start_cap = parse_cap(get("stroke-linecap"));
            let end_cap = elem
                .attr("data-afdec-end-cap")
                .map(|v| parse_cap(Some(v)))
                .unwrap_or(start_cap);
            let join = parse_join(get("stroke-linejoin"));
            let miter_limit = get("stroke-miterlimit")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(3.0);
            let placeholder_fill = VgFill::Solid {
                color: RgbaHex(Rgba::OPAQUE_BLACK),
            };
            cur.stroke = Some((
                VgStroke {
                    width_px,
                    fill: placeholder_fill,
                    start_cap,
                    end_cap,
                    join,
                    miter_limit,
                    no_hscale: elem.attr("data-afdec-no-hscale") == Some("true"),
                    no_vscale: elem.attr("data-afdec-no-vscale") == Some("true"),
                    pixel_hinting: elem.attr("data-afdec-pixel-hinting") == Some("true"),
                    no_close: elem.attr("data-afdec-no-close") == Some("true"),
                },
                f,
                stroke_op,
            ));
        }
    } else if let Some((ref mut st, _, ref mut sop)) = cur.stroke {
        if let Some(w) = get("stroke-width").and_then(|s| s.trim_end_matches("px").parse::<f32>().ok())
        {
            st.width_px = w;
        }
        if let Some(op) = get("stroke-opacity").and_then(|s| s.parse::<f32>().ok()) {
            *sop *= op.clamp(0.0, 1.0);
        }
        *sop *= group_opacity;
    }

    cur
}

fn materialize_layer(st: &InheritedStyle, prims: Vec<VgPrimitive>, unit: CoordUnit) -> VgLayer {
    let non_id = !is_identity_f64(st.transform);
    let fill = st.fill.as_ref().map(|def| {
        let mut f = resolve_paint_def_for_prims(def, &prims, unit);
        if non_id && matches!(def, SvgPaintDef::Fixed(_)) {
            transform_vg_fill_matrix(&mut f, st.transform, unit);
        }
        if (st.fill_opacity - 1.0).abs() > 1e-4 {
            apply_opacity_to_fill(&mut f, st.fill_opacity);
        }
        f
    });
    let stroke = st.stroke.as_ref().map(|(base, def, sop)| {
        let mut s = base.clone();
        if non_id && !s.no_hscale && !s.no_vscale {
            let scale_f =
                ((st.transform.a.hypot(st.transform.b) + st.transform.c.hypot(st.transform.d))
                    * 0.5) as f32;
            s.width_px *= scale_f;
        }
        let mut sf = resolve_paint_def_for_prims(def, &prims, unit);
        if non_id && matches!(def, SvgPaintDef::Fixed(_)) {
            transform_vg_fill_matrix(&mut sf, st.transform, unit);
        }
        if (*sop - 1.0).abs() > 1e-4 {
            apply_opacity_to_fill(&mut sf, *sop);
        }
        s.fill = sf;
        s
    });
    VgLayer {
        fill,
        stroke,
        primitives: prims,
    }
}

fn walk_svg_children(
    children: &[XmlElem],
    defs: &FxHashMap<String, SvgPaintDef>,
    elem_defs: &FxHashMap<String, XmlElem>,
    unit: CoordUnit,
    parent_style: &InheritedStyle,
    use_depth: u8,
    layers: &mut Vec<VgLayer>,
) -> Result<(), VgError> {
    for ch in children {
        let tag = ch.name.to_ascii_lowercase();
        if matches!(
            tag.as_str(),
            "defs" | "title" | "desc" | "metadata" | "symbol"
        ) {
            continue;
        }
        let mut st = resolve_style(ch, defs, parent_style);
        if tag == "use" {
            if use_depth < 16 {
                let href = ch.attr("href").or_else(|| ch.attr("xlink:href"));
                if let Some(raw_ref) = href {
                    let ref_id = raw_ref.trim().strip_prefix('#').unwrap_or(raw_ref.trim());
                    if let Some(target) = elem_defs.get(ref_id) {
                        let ux = ch
                            .attr("x")
                            .and_then(|v| v.trim().trim_end_matches("px").parse::<f64>().ok())
                            .unwrap_or(0.0);
                        let uy = ch
                            .attr("y")
                            .and_then(|v| v.trim().trim_end_matches("px").parse::<f64>().ok())
                            .unwrap_or(0.0);
                        if ux.abs() > 1e-9 || uy.abs() > 1e-9 {
                            st.transform = concat_matrix_f64(
                                st.transform,
                                Matrix2DFloat {
                                    tx_px: ux,
                                    ty_px: uy,
                                    ..Default::default()
                                },
                            );
                        }
                        if target.name.eq_ignore_ascii_case("symbol") {
                            walk_svg_children(
                                &target.children,
                                defs,
                                elem_defs,
                                unit,
                                &st,
                                use_depth + 1,
                                layers,
                            )?;
                        } else {
                            walk_svg_children(
                                std::slice::from_ref(target),
                                defs,
                                elem_defs,
                                unit,
                                &st,
                                use_depth + 1,
                                layers,
                            )?;
                        }
                    }
                }
            }
            continue;
        }
        if tag == "g" || tag == "svg" {
            // Preserve grouped layers cleanly when `data-afdec-layer` is present and children are direct primitives
            if ch.attr("data-afdec-layer").is_some()
                && ch.children.iter().all(|c| {
                    matches!(
                        c.name.to_ascii_lowercase().as_str(),
                        "path" | "rect" | "circle" | "ellipse" | "polygon" | "polyline" | "line"
                    ) && c.attr("fill").is_none()
                        && c.attr("stroke").is_none()
                })
            {
                let mut prims = Vec::new();
                for leaf in &ch.children {
                    if let Some(p) = elem_to_primitive(leaf, st.transform, unit)? {
                        prims.push(p);
                    }
                }
                if !prims.is_empty() && (st.fill.is_some() || st.stroke.is_some()) {
                    layers.push(materialize_layer(&st, prims, unit));
                }
            } else {
                walk_svg_children(
                    &ch.children,
                    defs,
                    elem_defs,
                    unit,
                    &st,
                    use_depth,
                    layers,
                )?;
            }
            continue;
        }

        if let Some(prim) = elem_to_primitive(ch, st.transform, unit)? {
            if st.fill.is_some() || st.stroke.is_some() {
                layers.push(materialize_layer(&st, vec![prim], unit));
            }
        }
    }
    Ok(())
}

fn elem_to_primitive(
    elem: &XmlElem,
    tr: Matrix2DFloat,
    unit: CoordUnit,
) -> Result<Option<VgPrimitive>, VgError> {
    let is_id = is_identity_f64(tr);
    let tag = elem.name.to_ascii_lowercase();
    let f = |k: &str, def: f32| -> f32 {
        elem.attr(k)
            .and_then(|v| v.trim().trim_end_matches("px").parse::<f32>().ok())
            .unwrap_or(def)
    };

    match tag.as_str() {
        "rect" => {
            let x = f("x", 0.0);
            let y = f("y", 0.0);
            let w = f("width", 0.0);
            let h = f("height", 0.0);
            let rx = f("rx", 0.0);
            let ry = f("ry", 0.0);
            let prim = VgPrimitive::Rect {
                x,
                y,
                w,
                h,
                rx,
                ry,
            };
            if is_id {
                Ok(Some(prim))
            } else {
                Ok(Some(transform_primitive_to_path_in_unit(&prim, tr, unit)?))
            }
        }
        "circle" => {
            let cx = f("cx", 0.0);
            let cy = f("cy", 0.0);
            let r = f("r", 0.0);
            let prim = VgPrimitive::Ellipse {
                cx,
                cy,
                rx: r,
                ry: r,
            };
            if is_id {
                Ok(Some(prim))
            } else {
                Ok(Some(transform_primitive_to_path_in_unit(&prim, tr, unit)?))
            }
        }
        "ellipse" => {
            let prim = VgPrimitive::Ellipse {
                cx: f("cx", 0.0),
                cy: f("cy", 0.0),
                rx: f("rx", 0.0),
                ry: f("ry", 0.0),
            };
            if is_id {
                Ok(Some(prim))
            } else {
                Ok(Some(transform_primitive_to_path_in_unit(&prim, tr, unit)?))
            }
        }
        "line" => {
            let (x1, y1) = apply_m_f64(tr, f64::from(f("x1", 0.0)), f64::from(f("y1", 0.0)));
            let (x2, y2) = apply_m_f64(tr, f64::from(f("x2", 0.0)), f64::from(f("y2", 0.0)));
            Ok(Some(VgPrimitive::Path {
                d: format!(
                    "M{} {} L{} {}",
                    fmt_f64(x1),
                    fmt_f64(y1),
                    fmt_f64(x2),
                    fmt_f64(y2)
                ),
            }))
        }
        "polygon" => {
            let pts = parse_points_attr(elem.attr("points").unwrap_or(""));
            if pts.len() < 2 {
                return Ok(None);
            }
            let mapped: Vec<[f32; 2]> = pts
                .into_iter()
                .map(|[x, y]| {
                    let (nx, ny) = apply_m_f64(tr, f64::from(x), f64::from(y));
                    [nx as f32, ny as f32]
                })
                .collect();
            Ok(Some(VgPrimitive::Polygon { points: mapped }))
        }
        "polyline" => {
            let pts = parse_points_attr(elem.attr("points").unwrap_or(""));
            if pts.len() < 2 {
                return Ok(None);
            }
            let mut d = String::new();
            for (i, [x, y]) in pts.into_iter().enumerate() {
                let (nx, ny) = apply_m_f64(tr, f64::from(x), f64::from(y));
                let cmd = if i == 0 { "M" } else { " L" };
                let _ = write!(d, "{cmd}{} {}", fmt_f64(nx), fmt_f64(ny));
            }
            Ok(Some(VgPrimitive::Path { d }))
        }
        "path" => {
            let d = elem.attr("d").unwrap_or("").trim();
            if d.is_empty() {
                return Ok(None);
            }
            let prim = VgPrimitive::Path { d: d.to_owned() };
            if is_id {
                Ok(Some(prim))
            } else {
                Ok(Some(transform_primitive_to_path_in_unit(&prim, tr, unit)?))
            }
        }
        _ => Ok(None),
    }
}

fn transform_primitive_to_path_in_unit(
    prim: &VgPrimitive,
    tr: Matrix2DFloat,
    unit: CoordUnit,
) -> Result<VgPrimitive, VgError> {
    let scale = unit.to_twips_scale();
    let contours = crate::approx::primitive_to_quad_contours(prim, unit, 0.08)?;
    let mut d = String::new();
    for c in contours {
        if c.segments.is_empty() {
            continue;
        }
        if !d.is_empty() {
            d.push(' ');
        }
        let s0 = c.segments[0].start();
        let (mx, my) = apply_m_f64(tr, s0.x / scale, s0.y / scale);
        let _ = write!(d, "M{} {}", fmt_f64(mx), fmt_f64(my));
        for seg in &c.segments {
            match *seg {
                crate::approx::QuadSegmentF64::Line { p1, .. } => {
                    let (nx, ny) = apply_m_f64(tr, p1.x / scale, p1.y / scale);
                    let _ = write!(d, " L{} {}", fmt_f64(nx), fmt_f64(ny));
                }
                crate::approx::QuadSegmentF64::Quad { ctrl, p1, .. } => {
                    let (cx, cy) = apply_m_f64(tr, ctrl.x / scale, ctrl.y / scale);
                    let (nx, ny) = apply_m_f64(tr, p1.x / scale, p1.y / scale);
                    let _ = write!(
                        d,
                        " Q{} {} {} {}",
                        fmt_f64(cx),
                        fmt_f64(cy),
                        fmt_f64(nx),
                        fmt_f64(ny)
                    );
                }
            }
        }
        if c.closed {
            d.push_str(" Z");
        }
    }
    Ok(VgPrimitive::Path { d })
}

fn parse_points_attr(s: &str) -> Vec<[f32; 2]> {
    let nums: Vec<f32> = s
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<f32>().ok())
        .collect();
    nums.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
}

fn parse_paint_value(v: &str, defs: &FxHashMap<String, SvgPaintDef>) -> Option<SvgPaintDef> {
    let trimmed = v.trim();
    if let Some(rest) = trimmed.strip_prefix("url(") {
        let inner = rest
            .trim_end_matches(')')
            .trim()
            .trim_matches(|c| c == '\'' || c == '"');
        let id = inner.strip_prefix('#').unwrap_or(inner);
        return defs.get(id).cloned();
    }
    parse_css_color(trimmed).map(|rgba| {
        SvgPaintDef::Fixed(VgFill::Solid {
            color: RgbaHex(rgba),
        })
    })
}

fn apply_opacity_to_fill(fill: &mut VgFill, opacity: f32) {
    multiply_fill_opacity(fill, opacity);
}

fn parse_cap(v: Option<&str>) -> LineCap {
    match v.map(str::trim) {
        Some("butt") => LineCap::Butt,
        Some("square") => LineCap::Square,
        _ => LineCap::Round,
    }
}

fn parse_join(v: Option<&str>) -> LineJoin {
    match v.map(str::trim) {
        Some("bevel") => LineJoin::Bevel,
        Some("miter") => LineJoin::Miter,
        _ => LineJoin::Round,
    }
}

fn parse_inline_style(style: Option<&str>) -> FxHashMap<String, String> {
    let mut map = FxHashMap::default();
    let Some(s) = style else {
        return map;
    };
    for part in s.split(';') {
        if let Some((k, v)) = part.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if !key.is_empty() && !val.is_empty() {
                map.insert(key, val);
            }
        }
    }
    map
}

fn parse_css_color(s: &str) -> Option<Rgba> {
    let t = s.trim();
    if t.starts_with('#') {
        return t.parse::<RgbaHex>().ok().map(|h| h.0);
    }
    let lower = t.to_ascii_lowercase();
    if let Some(inner) = lower
        .strip_prefix("rgb(")
        .and_then(|r| r.strip_suffix(')'))
    {
        let parts: Vec<f32> = inner
            .split([',', ' '])
            .filter(|p| !p.is_empty())
            .filter_map(|p| p.parse::<f32>().ok())
            .collect();
        if parts.len() == 3 {
            return Some(Rgba::new(
                parts[0].clamp(0.0, 255.0) as u8,
                parts[1].clamp(0.0, 255.0) as u8,
                parts[2].clamp(0.0, 255.0) as u8,
                255,
            ));
        }
    }
    if let Some(inner) = lower
        .strip_prefix("rgba(")
        .and_then(|r| r.strip_suffix(')'))
    {
        let parts: Vec<f32> = inner
            .split([',', ' '])
            .filter(|p| !p.is_empty())
            .filter_map(|p| p.parse::<f32>().ok())
            .collect();
        if parts.len() == 4 {
            let a = if parts[3] <= 1.0 {
                (parts[3] * 255.0).round()
            } else {
                parts[3]
            };
            return Some(Rgba::new(
                parts[0].clamp(0.0, 255.0) as u8,
                parts[1].clamp(0.0, 255.0) as u8,
                parts[2].clamp(0.0, 255.0) as u8,
                a.clamp(0.0, 255.0) as u8,
            ));
        }
    }
    match lower.as_str() {
        "black" => Some(Rgba::OPAQUE_BLACK),
        "white" => Some(Rgba::OPAQUE_WHITE),
        "red" => Some(Rgba::new(255, 0, 0, 255)),
        "green" => Some(Rgba::new(0, 128, 0, 255)),
        "lime" => Some(Rgba::new(0, 255, 0, 255)),
        "blue" => Some(Rgba::new(0, 0, 255, 255)),
        "yellow" => Some(Rgba::new(255, 255, 0, 255)),
        "cyan" | "aqua" => Some(Rgba::new(0, 255, 255, 255)),
        "magenta" | "fuchsia" => Some(Rgba::new(255, 0, 255, 255)),
        "gray" | "grey" => Some(Rgba::new(128, 128, 128, 255)),
        "orange" => Some(Rgba::new(255, 165, 0, 255)),
        "transparent" => Some(Rgba::TRANSPARENT),
        _ => None,
    }
}

#[allow(dead_code)]
fn parse_svg_transform(s: &str) -> Option<Matrix2D> {
    let mf = parse_svg_transform_float(s)?;
    Matrix2D::from_float64_lossless(mf)
}

fn parse_svg_transform_float(s: &str) -> Option<Matrix2DFloat> {
    let mut acc = Matrix2DFloat::default();
    let mut rest = s.trim();
    let mut found = false;

    while !rest.is_empty() {
        let open = rest.find('(')?;
        let close = rest[open..].find(')')? + open;
        let name = rest[..open].trim().to_ascii_lowercase();
        let args: Vec<f64> = rest[open + 1..close]
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|t| !t.is_empty())
            .filter_map(|t| t.parse::<f64>().ok())
            .collect();
        let m = match name.as_str() {
            "matrix" if args.len() == 6 => Matrix2DFloat {
                a: args[0],
                b: args[1],
                c: args[2],
                d: args[3],
                tx_px: args[4],
                ty_px: args[5],
            },
            "translate" if !args.is_empty() => Matrix2DFloat {
                tx_px: args[0],
                ty_px: args.get(1).copied().unwrap_or(0.0),
                ..Default::default()
            },
            "scale" if !args.is_empty() => Matrix2DFloat {
                a: args[0],
                d: args.get(1).copied().unwrap_or(args[0]),
                ..Default::default()
            },
            "rotate" if !args.is_empty() => {
                let rad = args[0].to_radians();
                let (sin, cos) = rad.sin_cos();
                let rot = Matrix2DFloat {
                    a: cos,
                    b: sin,
                    c: -sin,
                    d: cos,
                    tx_px: 0.0,
                    ty_px: 0.0,
                };
                if args.len() == 3 {
                    let (cx, cy) = (args[1], args[2]);
                    let t1 = Matrix2DFloat {
                        tx_px: cx,
                        ty_px: cy,
                        ..Default::default()
                    };
                    let t2 = Matrix2DFloat {
                        tx_px: -cx,
                        ty_px: -cy,
                        ..Default::default()
                    };
                    concat_matrix_f64(concat_matrix_f64(t1, rot), t2)
                } else {
                    rot
                }
            }
            "skewx" if args.len() == 1 => Matrix2DFloat {
                c: args[0].to_radians().tan(),
                ..Default::default()
            },
            "skewy" if args.len() == 1 => Matrix2DFloat {
                b: args[0].to_radians().tan(),
                ..Default::default()
            },
            _ => return None,
        };
        acc = concat_matrix_f64(acc, m);
        found = true;
        rest = rest[close + 1..].trim_start_matches(|c: char| c.is_ascii_whitespace() || c == ',');
    }

    found.then_some(acc)
}

#[inline]
fn concat_matrix_f64(p: Matrix2DFloat, l: Matrix2DFloat) -> Matrix2DFloat {
    Matrix2DFloat {
        a: p.a * l.a + p.c * l.b,
        b: p.b * l.a + p.d * l.b,
        c: p.a * l.c + p.c * l.d,
        d: p.b * l.c + p.d * l.d,
        tx_px: p.a * l.tx_px + p.c * l.ty_px + p.tx_px,
        ty_px: p.b * l.tx_px + p.d * l.ty_px + p.ty_px,
    }
}

#[inline]
fn apply_m_f64(m: Matrix2DFloat, x: f64, y: f64) -> (f64, f64) {
    (
        m.a * x + m.c * y + m.tx_px,
        m.b * x + m.d * y + m.ty_px,
    )
}

#[inline]
fn is_identity_f64(m: Matrix2DFloat) -> bool {
    (m.a - 1.0).abs() < 1e-9
        && m.b.abs() < 1e-9
        && m.c.abs() < 1e-9
        && (m.d - 1.0).abs() < 1e-9
        && m.tx_px.abs() < 1e-9
        && m.ty_px.abs() < 1e-9
}

// ============================================================================
// Lightweight Zero-Dependency Safe XML Element Parser
// ============================================================================

fn parse_svg_root(input: &str) -> Result<XmlElem, VgError> {
    let mut p = XmlParser {
        src: input,
        pos: 0,
    };
    loop {
        p.skip_ws_and_misc()?;
        if p.pos >= p.src.len() {
            return Err(VgError::InvalidSvg("empty SVG document".to_owned()));
        }
        if p.starts_with("<") && !p.starts_with("</") {
            return p.parse_element(0);
        }
        if let Some(ch) = p.rest().chars().next() {
            p.pos += ch.len_utf8();
        } else {
            break;
        }
    }
    Err(VgError::InvalidSvg("empty SVG document".to_owned()))
}

struct XmlParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> XmlParser<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn starts_with(&self, s: &str) -> bool {
        self.rest().starts_with(s)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_whitespace() || ch == '\u{FEFF}' {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn skip_ws_and_misc(&mut self) -> Result<(), VgError> {
        loop {
            self.skip_ws();
            if self.starts_with("<!--") {
                let end = self
                    .rest()
                    .find("-->")
                    .ok_or_else(|| VgError::InvalidSvg("unterminated XML comment".to_owned()))?;
                self.pos += end + 3;
            } else if self.starts_with("<?") {
                let end = self
                    .rest()
                    .find("?>")
                    .ok_or_else(|| VgError::InvalidSvg("unterminated XML PI".to_owned()))?;
                self.pos += end + 2;
            } else if self.starts_with("<!") {
                let end = self
                    .rest()
                    .find('>')
                    .ok_or_else(|| VgError::InvalidSvg("unterminated XML doctype".to_owned()))?;
                self.pos += end + 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn read_ident(&mut self) -> Result<String, VgError> {
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | ':' | '.') {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(VgError::InvalidSvg(format!(
                "expected XML identifier at byte {}",
                self.pos
            )));
        }
        Ok(self.src[start..self.pos].to_owned())
    }

    fn parse_element(&mut self, depth: usize) -> Result<XmlElem, VgError> {
        if depth > 64 {
            return Err(VgError::InvalidSvg("SVG nesting exceeds max depth 64".to_owned()));
        }
        if !self.starts_with("<") {
            return Err(VgError::InvalidSvg("expected '<'".to_owned()));
        }
        self.pos += 1;
        let raw_name = self.read_ident()?;
        let name = raw_name
            .rsplit_once(':')
            .map(|(_, local)| local.to_owned())
            .unwrap_or(raw_name);
        let mut attrs = Vec::new();

        loop {
            self.skip_ws();
            if self.pos >= self.src.len() {
                return Err(VgError::InvalidSvg(format!("unclosed tag <{name}>")));
            }
            if self.starts_with("/>") {
                self.pos += 2;
                return Ok(XmlElem {
                    name,
                    attrs,
                    children: Vec::new(),
                });
            }
            if self.starts_with(">") {
                self.pos += 1;
                break;
            }
            let attr_name = self.read_ident()?;
            self.skip_ws();
            if !self.starts_with("=") {
                return Err(VgError::InvalidSvg(format!(
                    "expected '=' after attribute {attr_name}"
                )));
            }
            self.pos += 1;
            self.skip_ws();
            let quote = self
                .rest()
                .chars()
                .next()
                .filter(|&c| c == '"' || c == '\'')
                .ok_or_else(|| {
                    VgError::InvalidSvg(format!("expected quote for attribute {attr_name}"))
                })?;
            self.pos += 1;
            let val_start = self.pos;
            let rel_end = self
                .rest()
                .find(quote)
                .ok_or_else(|| VgError::InvalidSvg(format!("unterminated attribute {attr_name}")))?;
            let raw_val = &self.src[val_start..val_start + rel_end];
            self.pos += rel_end + 1;
            attrs.push((attr_name, xml_unescape(raw_val)));
        }

        let mut children = Vec::new();
        loop {
            self.skip_ws_and_misc()?;
            if self.pos >= self.src.len() {
                return Err(VgError::InvalidSvg(format!("missing closing tag </{name}>")));
            }
            if self.starts_with("</") {
                self.pos += 2;
                let _close_name = self.read_ident()?;
                self.skip_ws();
                if self.starts_with(">") {
                    self.pos += 1;
                }
                break;
            }
            if self.starts_with("<") {
                children.push(self.parse_element(depth + 1)?);
            } else {
                // Skip text nodes between tags
                if let Some(next_lt) = self.rest().find('<') {
                    self.pos += next_lt;
                } else {
                    self.pos = self.src.len();
                }
            }
        }

        Ok(XmlElem {
            name,
            attrs,
            children,
        })
    }
}

fn xml_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}
